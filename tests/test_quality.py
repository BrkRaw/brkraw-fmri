"""Quality check numbers and levels: known truth, edge cases and both sides of every limit."""
import ast
import atexit
import json
import os
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from brkraw_fmri import qc as old_qc
from brkraw_fmri import quality
from brkraw_fmri.quality import Cancelled, common, levels, rest, task


def noise(shape=(4, 5, 3, 40), mean=1000.0, sd=10.0, dtype=np.float32, seed=1):
    return (mean + sd * np.random.default_rng(seed).standard_normal(shape)).astype(dtype)


def full(data):
    return np.ones(data.shape[:3], dtype=bool)


def by_key(items):
    return {item.key: item for item in items}


def row(data_rows):
    """A (voxels, n) array as a 4D series."""
    a = np.asarray(data_rows, dtype=float)
    return a.reshape(a.shape[0], 1, 1, a.shape[1])


# --- package ----------------------------------------------------------------------------------

def test_imports_only_numpy_stdlib_and_itself():
    folder = Path(quality.__file__).parent
    allowed = {"__future__", "dataclasses", "math", "statistics", "sys", "typing", "numpy"}
    for path in sorted(folder.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed, (path.name, alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module.split(".")[0] in allowed, (path.name, node.module)
                else:
                    assert node.level == 1, (path.name, node.module)


def test_import_loads_no_other_module():
    code = ("import sys, brkraw_fmri.quality\n"
            "bad = [m for m in sys.modules if (m.startswith('brkraw_fmri.') and "
            "not m.startswith('brkraw_fmri.quality')) or m.split('.')[0] in "
            "('tkinter', 'brkraw_viewer')]\n"
            "print(bad); sys.exit(bool(bad))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


# --- levels and records -----------------------------------------------------------------------

def test_levels_and_blocks():
    assert [levels.shown(v) for v in (None,) + levels.LEVELS] == [
        "not graded", "pass", "look at it", "look at it", "look at it", "fail"]

    def item(level):
        return common.Item("k", "t", level=level)

    assert levels.block_level([item(None), item(None)]) is None
    assert levels.block_shown([item(None)]) == "not graded"
    assert levels.block_level([item(None), item("none")]) == "none"
    assert levels.block_level([item("severe"), item("mild"), item(None)]) == "severe"
    with pytest.raises(ValueError):
        levels.shown("bad")


def test_record_is_plain_json_with_maps_summarized():
    value = {"map": np.full((2, 2, 2), np.nan), "curve": np.array([np.nan, 1.0]),
             "n": np.int64(3)}
    record = common.Item("k", "t", value, sources=["RAB"]).record()
    text = json.loads(json.dumps(record, allow_nan=False))
    assert text["value"]["curve"] == [None, 1.0]
    assert text["value"]["map"]["shape"] == [2, 2, 2]
    assert text["value"]["map"]["mean"] is None
    assert "decision" not in text


def test_every_source_key_is_listed():
    data = noise()
    items = (common.raw_views(data, full(data)) + common.tsnr(data, full(data))
             + common.global_signal(data, full(data)) + common.motion(np.zeros((5, 6)))
             + [common.dvars(data, full(data)), common.steady_start(data, full(data))])
    for item in items:
        assert set(item.sources) <= set(common.SOURCES)


# --- protocol ---------------------------------------------------------------------------------

PROTOCOL = {"tr": 2.0, "volumes": 100, "matrix": [8, 9], "voxel_size": [0.2, 0.2, 0.5],
            "slices": 4}
AFFINE = np.diag([0.2, 0.2, 0.5, 1.0]).astype(np.float32)


def check(header=None, protocol=PROTOCOL, shape=(8, 9, 4, 100), affine=AFFINE):
    head = dict(PROTOCOL, scan_time=200.0)
    head.update(header or {})
    return common.protocol_check(head, protocol, shape, affine)


@pytest.mark.parametrize("factor, flagged", [(1.0, False), (1.005, False), (1.0099, False),
                                             (1.0101, True), (1.02, True), (0.98, True)])
def test_protocol_tr(factor, flagged):
    item = check({"tr": 2.0 * factor})
    rows = [r for r in item.value if r["field"] == "tr"]
    assert rows[0]["flagged"] is flagged


def test_protocol_pass_and_missing_volume():
    assert check().level == levels.NONE
    item = check(shape=(8, 9, 4, 99))
    assert item.level == levels.MEDIUM and "volumes (data)" in item.reason


def test_protocol_other_values_flag_any_difference():
    assert check(shape=(8, 9, 5, 100)).level == levels.MEDIUM
    assert check(shape=(8, 10, 4, 100)).level == levels.MEDIUM
    assert check(affine=np.diag([0.2, 0.2001, 0.5, 1.0])).level == levels.MEDIUM


def test_protocol_without_values_cannot_check():
    item = check(protocol={})
    assert item.level is None and "cannot check" in item.reason
    item = common.protocol_check({}, {"tr": 2.0}, (8, 9, 4, 100), AFFINE)
    assert item.level is None and item.value is None and "cannot check" in item.reason


@pytest.mark.parametrize("scan_time, flagged", [(200.0 / 1.0099, False), (200.0 / 1.0101, True),
                                                (200.0 / 0.9901, False), (200.0 / 0.9899, True)])
def test_protocol_scan_time_limit(scan_time, flagged):
    item = check({"scan_time": scan_time})
    assert [r for r in item.value if r["field"] == "scan_time"][0]["flagged"] is flagged
    assert item.level == ("medium" if flagged else "none")


@pytest.mark.parametrize("factor, level", [(1 + 5e-7, "none"), (1 + 2e-6, "medium"),
                                           (1 - 5e-7, "none"), (1 - 2e-6, "medium")])
def test_protocol_voxel_size_limit(factor, level):
    affine = np.diag([0.2 * factor, 0.2, 0.5, 1.0])
    assert check(affine=affine).level == level


def test_levels_of_own_choice_say_so():
    data = noise(dtype=np.int16)
    series, fd = with_r(0.5)
    for item in (check(), by_key(common.raw_views(data, full(data), bits=12))["saturation"],
                 rest.link_to_motion(series, fd)):
        assert "own" in item.sources and "own choice" in item.limit_origin


# --- raw views ---------------------------------------------------------------------------------

def test_saturation_share_and_temporal_maps():
    data = noise((5, 5, 4, 8), dtype=np.int16)
    top = np.iinfo(np.int16).max
    data[0, 0, :, 0] = top
    data[1, 0, :, 3] = top
    data[2, 0, :2, 5] = top
    before = data.copy()
    out = by_key(common.raw_views(data, full(data)))
    assert out["saturation"].value == pytest.approx(10.0)  # 10 of 100 voxels
    assert out["saturation"].level is None
    np.testing.assert_allclose(out["temporal_mean"].value, data.mean(axis=3, dtype=float),
                               rtol=1e-6)
    np.testing.assert_array_equal(out["temporal_min"].value, data.min(axis=3))
    np.testing.assert_array_equal(out["temporal_max"].value, data.max(axis=3))
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_temporal_maps_agree_with_loops(dtype):
    data = noise(dtype=dtype)
    before = data.copy()
    out = by_key(common.raw_views(data, full(data)))
    for index in np.ndindex(data.shape[:3]):
        y = [float(v) for v in data[index]]
        assert out["temporal_mean"].value[index] == pytest.approx(sum(y) / len(y), rel=1e-6)
        assert out["temporal_min"].value[index] == min(y)
        assert out["temporal_max"].value[index] == max(y)
    np.testing.assert_array_equal(data, before)


def test_saturation_twelve_bit_both_sides():
    data = np.full((3, 3, 2, 4), 4094, dtype=np.int16)
    assert by_key(common.raw_views(data, full(data), bits=12))["saturation"].level == "none"
    data[0, 0, 0, 1] = 4095
    assert by_key(common.raw_views(data, full(data), bits=12))["saturation"].level == "severe"


def test_saturation_not_computed_for_float():
    data = noise()
    item = by_key(common.raw_views(data, full(data)))["saturation"]
    assert item.value is None and item.level is None and "floating point" in item.reason


def test_empty_mask_refused():
    data = noise()
    with pytest.raises(ValueError, match="empty"):
        common.raw_views(data, np.zeros(data.shape[:3], dtype=bool))


# --- alignment --------------------------------------------------------------------------------

def test_alignment_of_two_boxes():
    a, b = np.zeros((10, 10, 10), bool), np.zeros((10, 10, 10), bool)
    a[0:4] = True
    b[2:8] = True
    item = common.alignment(a, b)
    assert item.value["dice"] == pytest.approx(2 * 200 / 1000)
    assert item.value["coverage"] == pytest.approx(200 / 600)
    assert item.level is None
    with pytest.raises(ValueError, match="template mask is empty"):
        common.alignment(a, np.zeros_like(b))
    with pytest.raises(ValueError, match="subject mask is empty"):
        common.alignment(np.zeros_like(a), b)


# --- motion -----------------------------------------------------------------------------------

def step(size, n=30, at=10, column=0):
    p = np.zeros((n, 6))
    p[at:, column] = size
    return p


BOX = np.zeros((6, 5, 4), bool)
BOX[1:5, 1:4, 1:3] = True
VOX = np.array([[0.2, 0, 0, -0.5], [0, 0.2, 0, -0.4], [0, 0, 0.5, -0.75], [0, 0, 0, 1.0]])


def shifts(sizes, n=30):
    """Transforms that are translated along x by sizes[at] from volume ``at`` on."""
    t = np.tile(np.eye(4), (n, 1, 1))
    for at, size in sizes.items():
        t[at:, 0, 3] += size
    return t


def moved(transforms, params=None, **kw):
    return by_key(common.motion(params, transforms=transforms, affine=VOX, mask=BOX, **kw))


def test_displacement_of_a_translation():
    t = shifts({10: 0.1})
    before = t.copy()
    fd = common.voxel_displacement(t, VOX, BOX)
    assert fd[0] == 0 and fd[10] == pytest.approx(0.1, rel=1e-12)
    assert np.count_nonzero(fd) == 1
    np.testing.assert_array_equal(t, before)


def test_displacement_of_a_rotation_against_a_loop():
    center = (VOX[:3, :3] @ np.argwhere(BOX).T).mean(axis=1) + VOX[:3, 3]
    t = np.tile(np.eye(4), (4, 1, 1))
    for i, (a, b) in enumerate([(0.0, 0.0), (0.05, 0.0), (0.05, -0.08), (-0.02, 0.03)]):
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        r = rz @ rx
        t[i, :3, :3] = r
        t[i, :3, 3] = center - r @ center
    expected = [0.0]
    for i in range(1, 4):
        total, count = 0.0, 0
        for index in np.ndindex(BOX.shape):
            if BOX[index]:
                x = VOX @ np.array(index + (1,), dtype=float)
                total += float(np.linalg.norm((t[i] @ x)[:3] - (t[i - 1] @ x)[:3]))
                count += 1
        expected.append(total / count)
    np.testing.assert_allclose(common.voxel_displacement(t, VOX, BOX), expected, rtol=1e-10)


@pytest.mark.parametrize("bad", [
    lambda: common.voxel_displacement(np.eye(4), VOX, BOX),
    lambda: common.voxel_displacement(shifts({}), VOX, np.zeros_like(BOX)),
    lambda: common.voxel_displacement(shifts({1: np.nan}), VOX, BOX),
    lambda: common.motion(None, transforms=shifts({})),
    lambda: common.motion(np.zeros((29, 6)), transforms=shifts({}), affine=VOX, mask=BOX),
    lambda: moved(shifts({}), dvars_marked=[30]),
])
def test_motion_input_refused(bad):
    with pytest.raises(ValueError):
        bad()


@pytest.mark.parametrize("size, marked", [(0.049999, []), (0.05, [10]), (0.050001, [10])])
def test_displacement_limit(size, marked):
    out = moved(shifts({10: size}))
    assert out["motion_fd"].value["marked"] == marked
    assert out["motion_share_left"].value == pytest.approx(26 / 30 if marked else 1.0)


@pytest.mark.parametrize("at, left", [(1, 26), (29, 28)])
def test_neighbors_at_the_ends_of_the_run(at, left):
    share = moved(shifts({at: 0.1}))["motion_share_left"]
    assert share.value == pytest.approx(left / 30)


def test_dvars_marks_have_no_neighbors():
    out = moved(shifts({10: 0.1}), dvars_marked=[11, 20])
    assert out["motion_share_left"].value == pytest.approx(25 / 30)


@pytest.mark.parametrize("bad, level", [(9, "none"), (10, "none"), (11, "severe")])
def test_share_left_limit(bad, level):
    share = moved(shifts({}), dvars_marked=list(range(1, 1 + bad)))["motion_share_left"]
    assert share.level == level
    assert ("suggested: leave out" in share.reason) == (level == "severe")


def test_power_sum_has_no_limit():
    p = step(1.0)
    before = p.copy()
    out = moved(shifts({}), params=p)
    power = out["motion_fd_power"]
    assert np.isnan(power.value["fd"][0]) and power.value["fd"][10] == pytest.approx(1.0)
    assert power.limit is None and power.level is None and "Power" in power.title
    assert out["motion_share_left"].value == 1.0
    assert len(out["motion_curves"].value) == 6
    np.testing.assert_array_equal(p, before)


def test_without_transforms_the_limit_is_not_applied():
    out = by_key(common.motion(step(1.0), radius_mm=5.0, dvars_marked=[3]))
    assert out["motion_fd_power"].value["fd"][10] == pytest.approx(1.0)
    assert out["motion_fd"].value is None and "no motion transforms" in out["motion_fd"].reason
    share = out["motion_share_left"]
    assert share.value is None and share.level is None and "not applied" in share.reason


def test_fd_rotation_uses_radius_and_matches_present_code():
    p = np.random.default_rng(2).standard_normal((20, 6)) * 0.01
    fd = common._framewise_displacement(p, 7.0)
    np.testing.assert_allclose(fd[1:], old_qc.framewise_displacement(p, 7.0)[1:], rtol=1e-12)
    assert common._framewise_displacement(step(0.01, column=3))[10] == pytest.approx(0.05)


def test_motion_not_computed():
    for item in common.motion(None):
        assert item.value is None and item.level is None and "no motion" in item.reason
    out = by_key(common.motion(np.zeros((1, 6)), transforms=shifts({}, n=1), affine=VOX,
                               mask=BOX))
    assert out["motion_fd"].value is None and "at least 2" in out["motion_fd"].reason
    assert "at least 2" in out["motion_fd_power"].reason
    assert out["motion_share_left"].level is None


def test_displacement_time():
    mask = np.zeros((60, 50, 30), bool)
    mask[:50, :40, :30] = True  # 60000 voxels
    t = np.tile(np.eye(4), (900, 1, 1))
    t[:, :3, 3] = np.random.default_rng(3).normal(0, 0.02, (900, 3))
    start = time.process_time()
    fd = common.voxel_displacement(t, np.diag([0.2, 0.2, 0.5, 1.0]), mask)
    cpu = time.process_time() - start
    atexit.register(print, "quality voxel_displacement, 900 volumes, 60000 voxels: %.2f s CPU"
                    % cpu, file=sys.__stdout__, flush=True)
    assert fd.shape == (900,) and cpu < 5


# --- DVARS ------------------------------------------------------------------------------------

def walk(voxels=20, n=100):
    """Steps of nearly equal size, so no frame stands out."""
    amp = np.linspace(1.0, 1.1, n - 1)
    sign = (-1.0) ** np.arange(n - 1)
    one = 100 + np.concatenate([[0], np.cumsum(amp * sign)])
    return row(np.tile(one, (voxels, 1)))


def of_steps(d):
    """One voxel whose change between volumes has the sizes ``d``."""
    d = np.asarray(d, dtype=float)
    return row([100 + np.concatenate([[0], np.cumsum(d * (-1.0) ** np.arange(d.size))])])


def loop_marks(series, limit=2.5):
    """Volumes marked in ``series`` (voxels, n), and the passes it takes: a z of ``limit`` or
    more, and over the median by more than 5 percent of the variance, both from the kept ones."""
    voxels, n = range(len(series)), len(series[0])
    change = [sum((series[v][t] - series[v][t - 1]) ** 2 for v in voxels) / len(series)
              for t in range(1, n)]
    d = [c ** 0.5 for c in change]
    middle = sorted(change)
    middle = (middle[(n - 2) // 2] + middle[(n - 1) // 2]) / 2
    kept, passes = list(range(n)), 0
    while True:
        rest = [d[t - 1] for t in kept if t > 0]
        mean = sum(rest) / len(rest)
        sd = (sum((x - mean) ** 2 for x in rest) / len(rest)) ** 0.5
        if sd <= 1e-12 * max(d):
            break
        spread = sum(np.var([series[v][t] for t in kept]) for v in voxels) / len(series)
        now = [t for t in kept if t == 0 or (d[t - 1] - mean) / sd < limit
               or 100 * (change[t - 1] - middle) <= 5 * 4 * spread]
        if now == kept:
            break
        kept, passes = now, passes + 1
    return [t for t in range(n) if t not in kept], passes


def test_dvars_spike_marks_two_frames():
    data = walk()
    data[..., 37] += 50
    before = data.copy()
    item = common.dvars(data, full(data))
    assert item.value["marked"] == [37, 38] and item.level is None
    assert np.isnan(item.value["dvars"][0]) and np.isnan(item.value["raw"][0])
    np.testing.assert_array_equal(data, before)


def test_dvars_repeats_until_nothing_changes():
    """A spike 100 times the size of another hides it, in the z and in the variance, until it is
    out itself."""
    data = noise((16, 16, 16, 100), mean=0.0, sd=1.0, dtype=float)
    data[..., 30] += 100.0
    data[..., 70] += 1.0
    marked, passes = loop_marks(data.reshape(-1, 100))
    assert passes > 1 and marked == [30, 31, 70, 71]
    item = common.dvars(data, full(data))
    assert item.value["marked"] == marked
    d = item.value["raw"][1:]
    kept = np.delete(d, np.array(marked) - 1)
    np.testing.assert_allclose(item.value["z"][1:], (d - kept.mean()) / kept.std(), rtol=1e-9)


def test_dvars_z_limit_is_one_sided():
    d = np.tile([10.0, 11.0], 20)
    d[7] = 14.0
    z = (14.0 - d.mean()) / d.std()
    data, mask = of_steps(d), np.ones((1, 1, 1), bool)
    assert 8 in common.dvars(data, mask, z_limit=z * (1 - 1e-9)).value["marked"]
    assert 8 not in common.dvars(data, mask, z_limit=z * (1 + 1e-9)).value["marked"]
    d[7] = 1.0  # a volume that changes less than the others is no spike
    item = common.dvars(of_steps(d), mask)
    assert item.value["z"][8] < -2.5 and item.value["marked"] == []


def many(level=1.0, n=100):
    """Independent noise of variance 1 (before ``level``, one per volume) in 20000 voxels."""
    return noise((40, 25, 20, n), mean=0.0, sd=1.0, dtype=float) * level


def test_dvars_noise_of_slowly_changing_level_marks_nothing():
    t = np.linspace(0.0, 1.0, 100)
    for name, level in (("line", 1.0 + 0.05 * t), ("line down", 1.05 - 0.05 * t),
                        ("late rise", 1.0 + 0.05 * t ** 2),
                        ("dip", 1.0 - 0.05 * np.exp(-((t - 0.5) / 0.08) ** 2))):
        data = many(level=level)
        assert common.dvars(data, full(data)).value["marked"] == [], name


@pytest.mark.parametrize("percent, marked", [(10.0, [50, 51]), (2.0, [])])
def test_dvars_marks_a_spike_by_its_share_of_the_variance(percent, marked):
    """A spike of the size s adds s ** 2 to the mean squared change into and out of its volume;
    its share is that over 4 times the variance. The small one has a large z as well."""
    data = many()
    sign = np.where(np.arange(20000) % 2, 1.0, -1.0).reshape(data.shape[:3])
    data[..., 50] += np.sqrt(4.0 * percent / 100.0) * sign
    value = common.dvars(data, full(data)).value
    assert value["z"][50:52].min() > 2.5
    excess = 100.0 * (value["raw"][50:52] ** 2 - np.nanmedian(value["raw"] ** 2)) / 4.0
    np.testing.assert_allclose(excess, percent, atol=1.5)
    assert value["marked"] == marked


@pytest.mark.parametrize("scale", [1e-6, 0.37, 1e5])
def test_dvars_marks_do_not_depend_on_the_scale(scale):
    data = noise((16, 16, 16, 100), mean=50.0, sd=1.0, dtype=float)
    data[..., 30] += 100.0
    data[..., 70] += 1.0
    plain, scaled = (common.dvars(d, full(data)).value for d in (data, data * scale))
    assert scaled["marked"] == plain["marked"] == [30, 31, 70, 71]
    for name in ("z", "dvars"):
        np.testing.assert_allclose(scaled[name], plain[name], rtol=1e-6)


def test_dvars_spike_in_a_constant_series():
    data = np.full((2, 2, 2, 20), 5.0)
    data[..., 9] = 80.0
    assert common.dvars(data, full(data)).value["marked"] == [9, 10]


def test_dvars_says_how_its_rule_differs_from_the_source():
    item = common.dvars(noise(), full(noise()))
    said = item.limit_origin + " " + " ".join(item.notes)
    assert "two-sided" in said and "one-sided" in said and "5 percent of the variance" in said
    assert "10.1016/j.neuroimage.2017.12.098" in " ".join(quality.SOURCES[k] for k in item.sources)


def test_dvars_equal_values_after_removal():
    d = np.ones(20)
    d[5] = 9.0
    item = common.dvars(of_steps(d), np.ones((1, 1, 1), bool))
    assert item.value["marked"] == [6] and item.value["z"][1] == 0
    assert np.isinf(item.value["z"][6])


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_dvars_agrees_with_loops(dtype):
    data = noise(dtype=dtype)
    mask = full(data)
    d = np.array([np.sqrt(np.mean([(float(v[i]) - float(v[i - 1])) ** 2 for v in data[mask]]))
                  for i in range(1, data.shape[3])])
    value = common.dvars(data, mask).value
    np.testing.assert_allclose(value["raw"][1:], d, rtol=1e-6)
    np.testing.assert_allclose(value["dvars"][1:], d / np.median(d), rtol=1e-6)
    assert value["marked"] == loop_marks(data[mask].astype(float))[0]
    data[..., 12] += 40
    value = common.dvars(data, mask).value
    assert value["marked"] == loop_marks(data[mask].astype(float))[0] == [12, 13]


@pytest.mark.parametrize("data, words", [
    (np.full((2, 2, 2, 20), 5.0), "constant"),
    (row([np.arange(20.0)]), "constant"),
    (np.ones((2, 2, 2, 1)), "at least 2"),
])
def test_dvars_not_computed(data, words):
    item = common.dvars(data, full(data))
    assert item.value is None and words in item.reason


# --- steady start -----------------------------------------------------------------------------

def test_steady_start_of_shortened_data_not_computed():
    data = noise()
    item = common.steady_start(data[..., 4:], full(data), left_out=4)
    assert item.value is None and item.level is None
    assert "not computed" in item.reason and "left out" in item.reason
    assert any("before any volume is left out" in note for note in item.notes)
    with pytest.raises(ValueError):
        common.steady_start(data, full(data), left_out=-1)


def test_steady_start_share():
    data = noise((10, 10, 10, 100), sd=2.0)
    data.reshape(1000, 100)[:600, 0] += 100
    before = data.copy()
    item = common.steady_start(data, full(data))
    assert item.value == pytest.approx(0.6, abs=0.01) and item.level is None
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_steady_start_agrees_with_loops_and_skips_constant(dtype):
    data = noise((3, 3, 2, 25), sd=3.0, dtype=dtype)
    data[..., 0] += 9
    data[0, 0, 0] = 7
    n = data.shape[3]
    q = NormalDist().inv_cdf(1 - 0.001 / n)
    out = []
    t = np.arange(n)
    for y in data.reshape(-1, n).astype(float):
        r = y - np.polyval(np.polyfit(t, y, 1), t)
        m = np.median(r)
        mad = np.median(np.abs(r - m))
        if mad > 1e-6:
            out.append(abs(r[0] - m) > q * np.sqrt(np.pi / 2) * mad)
    item = common.steady_start(data, full(data))
    assert item.value == pytest.approx(np.mean(out))
    assert any("1 voxels not counted" in note for note in item.notes)


def test_steady_start_takes_trend_and_spread_from_the_kept_volumes():
    data = noise((6, 6, 4, 60), sd=2.0) + 3.0 * np.arange(60)
    data[..., 0] += 100.0
    keep = np.ones(60, dtype=bool)
    keep[[0, 20, 21, 50]] = False
    item = common.steady_start(data, full(data), keep=keep)
    assert item.value == pytest.approx(1.0)  # the first volume is judged, censored or not
    data[..., 0] -= 100.0
    first = common.steady_start(data, full(data), keep=keep).value
    data[..., [20, 21, 50]] = 1e5
    assert common.steady_start(data, full(data), keep=keep).value == first < 0.1
    assert common.steady_start(data[..., 1:3], full(data), keep=keep[1:3]).value is None


def test_steady_start_not_computed():
    data = np.ones((2, 2, 2, 20))
    assert "MAD 0" in common.steady_start(data, full(data)).reason
    assert "at least 3" in common.steady_start(data[..., :2], full(data)).reason


# --- tSNR -------------------------------------------------------------------------------------

def test_tsnr_known_value_and_regions():
    data = noise((6, 6, 4, 400), mean=100.0, sd=2.0)
    data[0, 0, 0] = 100.0
    mask = full(data)
    labels = np.ones(data.shape[:3], int)
    labels[3:] = 2
    before = data.copy()
    out = by_key(common.tsnr(data, mask, labels, {1: "left"}))
    vol = out["tsnr_map"].value
    assert np.isnan(vol[0, 0, 0])  # the design: NaN, where the present code gives 0
    assert old_qc.tsnr(data, mask)[0, 0, 0] == 0
    assert np.nanmedian(vol) == pytest.approx(50, rel=0.03)
    first, second = out["tsnr_regions"].value
    assert first["name"] == "left" and second["name"] == "label 2"
    assert first["voxels"] == 72 and first["counted"] == 71
    assert second["median"] == pytest.approx(np.median(vol[3:]))
    assert out["tsnr_map"].level is None
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_tsnr_agrees_with_loops(dtype):
    data = noise(dtype=dtype)
    vol = common.tsnr(data, full(data))[0].value
    t = np.arange(data.shape[3])
    for index in np.ndindex(data.shape[:3]):
        y = data[index].astype(float)
        r = y - np.polyval(np.polyfit(t, y, 1), t)
        assert vol[index] == pytest.approx(y.mean() / r.std(ddof=1), rel=1e-6)


def test_tsnr_of_a_run_with_a_gap():
    """A trend and nothing else but noise of sd 1, with volumes 20 to 39 left out: the trend is one
    line in time, so the gap changes nothing."""
    keep = np.ones(80, bool)
    keep[20:40] = False
    at = np.flatnonzero(keep)
    data = noise((4, 4, 3, 80), mean=500.0, sd=1.0) + 0.5 * np.arange(80)
    vol = common.tsnr(data[..., keep], full(data), times=at)[0].value
    for index in np.ndindex(data.shape[:3]):
        y = data[index][keep]
        r = y - np.polyval(np.polyfit(at, y, 1), at)
        assert vol[index] == pytest.approx(y.mean() / r.std(ddof=1), rel=1e-6)
    assert np.median(vol) == pytest.approx(520, rel=0.05)
    assert np.median(common.tsnr(data[..., keep], full(data))[0].value) < 250  # as if no gap
    np.testing.assert_allclose(common.tsnr(data, full(data), times=2.0 * np.arange(80))[0].value,
                               common.tsnr(data, full(data))[0].value, rtol=1e-9)
    for wrong in (at[:-1], at[::-1], np.zeros(60), np.where(at == 5, np.nan, at)):
        with pytest.raises(ValueError, match="times"):
            common.tsnr(data[..., keep], full(data), times=wrong)


def test_tsnr_not_computed():
    data = np.full((2, 2, 2, 20), 3.0)
    out = common.tsnr(data, full(data))
    assert out[0].value is None and "sd 0" in out[0].reason
    assert "no atlas" in out[1].reason
    assert "at least 3" in common.tsnr(data[..., :2], full(data))[0].reason


# --- degrees of freedom -----------------------------------------------------------------------

def test_dof_counts_a_repeated_column_once():
    x = np.column_stack([np.ones(10), np.arange(10), np.arange(10)])
    item = common.degrees_of_freedom(x)
    assert item.value["dof"] == 8 and item.level is None


def test_dof_and_alignment_leave_inputs_unchanged():
    x = np.column_stack([np.ones(10), np.arange(10)]).astype(np.float32)
    a = np.ones((3, 3, 3), np.int16)
    before_x, before_a = x.copy(), a.copy()
    assert common.degrees_of_freedom(x).value["dof"] == 8
    assert common.alignment(a, a).value["dice"] == 1
    np.testing.assert_array_equal(x, before_x)
    np.testing.assert_array_equal(a, before_a)


def test_dof_fail_both_sides():
    assert common.degrees_of_freedom(np.eye(5)[:, :4]).level is None
    assert common.degrees_of_freedom(np.eye(5)).level == "severe"
    assert common.degrees_of_freedom(np.full((5, 1), np.nan)).level == "severe"


# --- global signal ----------------------------------------------------------------------------

def gcor_of(series, keep=None):
    data = row(series)
    return common.global_signal(data, full(data), keep)


def test_gcor_identical_series():
    y = np.tile(np.arange(20.0) ** 2, (6, 1))
    gcor, gmap = gcor_of(y)
    assert gcor.value == pytest.approx(1) and gcor.level is None
    np.testing.assert_allclose(gmap.value, 1)


def test_gcor_uncorrelated_series_give_one_over_m():
    t = np.arange(64) * 2 * np.pi / 64
    y = [100 + np.sin(f * t) for f in range(1, 9)]
    assert gcor_of(y)[0].value == pytest.approx(1 / 8)


def test_gcor_half_and_half_gives_zero():
    x = np.tile([1.0, -1.0], 10)
    gcor, gmap = gcor_of([x, x, -x, -x])
    assert gcor.value == pytest.approx(0, abs=1e-12)
    assert gmap.value is None and "mean series" in gmap.reason


def test_gcor_with_known_rho():
    rng = np.random.default_rng(5)
    s, rho, m = rng.standard_normal(20000), 0.3, 40
    y = np.sqrt(rho) * s + np.sqrt(1 - rho) * rng.standard_normal((m, 20000))
    assert gcor_of(y)[0].value == pytest.approx(rho + (1 - rho) / m, abs=0.01)


def test_global_map_planted_series_and_constant_voxel():
    rng = np.random.default_rng(6)
    y = rng.standard_normal((400, 500))
    y[:40] += 4 * rng.standard_normal(500)
    y[100] = 2.0
    data = row(y)
    before = data.copy()
    gmap = common.global_signal(data, full(data))[1]
    values = gmap.value.ravel()
    assert np.isnan(values[100])
    assert np.nanmin(values[:40]) > 0.85
    assert np.nanmax(np.abs(values[40:])) < 0.25
    assert any("1 voxels left out" in note for note in gmap.notes)
    np.testing.assert_array_equal(data, before)


def test_global_signal_leaves_out_and_counts_missing_values():
    y = np.random.default_rng(9).standard_normal((5, 30))
    y[2, 4] = np.nan
    gcor, gmap = gcor_of(y)
    assert gcor.value == pytest.approx(gcor_of(np.delete(y, 2, axis=0))[0].value)
    assert np.isnan(gmap.value.ravel()[2]) and np.isfinite(gmap.value.ravel()).sum() == 4
    for item in (gcor, gmap):
        assert any("1 voxels left out" in note for note in item.notes)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_gcor_agrees_with_loops_and_present_code(dtype):
    data = noise(dtype=dtype)
    mask = full(data)
    keep = np.ones(data.shape[3], bool)
    keep[3:6] = False
    y = data[mask][:, keep].astype(float)
    r = np.corrcoef(y)
    gcor, gmap = common.global_signal(data, mask, keep)
    assert gcor.value == pytest.approx(r.mean(), rel=1e-6)
    assert gcor.value == pytest.approx(old_qc.gcor(data[..., keep], mask), rel=1e-6)
    mean = y.mean(axis=0)
    expected = [np.corrcoef(v, mean)[0, 1] for v in y]
    np.testing.assert_allclose(gmap.value[mask], expected, rtol=1e-6)


def test_gcor_not_computed_where_present_code_returns_zero():
    data = np.full((2, 2, 2, 20), 4.0)
    for item in common.global_signal(data, full(data)):
        assert item.value is None and "constant" in item.reason
    assert old_qc.gcor(data, full(data)) == 0.0
    assert gcor_of(np.random.default_rng(1).standard_normal((3, 9)))[0].value is None
    assert gcor_of(np.random.default_rng(1).standard_normal((3, 10)))[0].value is not None


# --- progress and cancel ----------------------------------------------------------------------

def test_chunks_progress_and_cancel(monkeypatch):
    data = noise(dtype=np.int16)
    mask = full(data)
    whole = common.tsnr(data, mask)[0].value
    monkeypatch.setattr(common, "CHUNK", 7)
    seen = []
    parts = common.tsnr(data, mask, progress=lambda label, f: seen.append(f))[0].value
    np.testing.assert_allclose(parts, whole, rtol=1e-12)
    assert seen == sorted(seen) and seen[-1] == 1.0
    event = threading.Event()
    event.set()
    for func in (common.raw_views, common.dvars, common.steady_start, common.tsnr,
                 common.global_signal):
        with pytest.raises(Cancelled):
            func(data, mask, cancel=event)


# --- task -------------------------------------------------------------------------------------

def events(*onsets, duration=5.0):
    return [{"onset": o, "duration": duration, "trial_type": "stim"} for o in onsets]


def test_stimulus_timing_levels():
    ok = task.stimulus_timing(events(10, 199.9), 2.0, 100)
    assert ok.level == "none" and ok.value["kept"] == 2
    for onset in (200.0, 300.0):
        item = task.stimulus_timing(events(10, onset), 2.0, 100)
        assert item.level == "severe" and item.value["dropped"] == 1
    assert task.stimulus_timing([], 2.0, 100).level == "severe"


def test_stimulus_timing_with_left_out_volumes():
    item = task.stimulus_timing(events(20, 8, 4), 2.0, 100, left_out=4)
    assert [e["onset"] for e in item.value["events"]] == [12.0, 0.0, 0.0]
    assert [e["duration"] for e in item.value["events"]] == [5.0, 5.0, 1.0]
    assert task.stimulus_timing(events(1), 2.0, 100, left_out=4).level == "severe"


@pytest.mark.parametrize("duration, kept", [(5.0, 0), (5.1, 1)])
def test_event_over_before_first_kept_volume_both_sides(duration, kept):
    item = task.stimulus_timing(events(3, duration=duration), 2.0, 100, left_out=4)
    assert item.value["kept"] == kept and item.level == ("none" if kept else "severe")


@pytest.mark.parametrize("onset, duration, why", [
    (5.997, 0.0, "over before the first kept volume"), (5.997, 0.006, None),
    (6.0, 0.0, None), (205.997, 5.0, None), (206.0, 5.0, "starts at or after the end of the run"),
])
def test_stimulus_timing_beside_the_ends_of_the_run(onset, duration, why):
    value = task.stimulus_timing(events(onset, duration=duration), 2.0, 100, left_out=3).value
    assert [e["why"] for e in value["dropped_events"]] == ([why] if why else [])
    assert value["kept"] == (why is None)


def test_motion_with_stimulus_uses_kept_volumes_only():
    reg = np.tile([0.0, 0.0, 1.0, 1.0], 10)
    fd = reg.copy()
    fd[5] = 50.0
    keep = np.ones(40, bool)
    keep[5] = False
    item = task.motion_with_stimulus(fd, np.zeros((40, 6)), {"a": reg}, keep)
    assert item.value["largest_abs_r"] == pytest.approx(1)


def test_motion_with_stimulus_known_truth():
    reg = np.tile([0.0, 0.0, 1.0, 1.0], 10)
    fd = reg.copy()
    fd[0] = np.nan
    item = task.motion_with_stimulus(fd, np.zeros((40, 6)), {"a": reg})
    pairs = {r["motion"]: r["r"] for r in item.value["pairs"]}
    assert pairs["fd"] == pytest.approx(1) and np.isnan(pairs["tx"])
    assert item.value["largest_abs_r"] == pytest.approx(1) and item.level is None
    assert any("6 pair(s) not computed" in note for note in item.notes)


def test_motion_with_stimulus_not_computed():
    reg = {"a": np.ones(10)}
    assert "constant" in task.motion_with_stimulus(np.zeros(10), np.zeros((10, 6)), reg).reason
    assert "no motion" in task.motion_with_stimulus(None, None, reg).reason


def test_volumes_lost_half():
    a = np.zeros(20)
    a[4:8] = 1
    a[8] = 0.05  # below 10 percent of the maximum
    keep = np.ones(20, bool)
    keep[4:6] = False
    item = task.volumes_lost({"a": a}, keep)
    assert item.value[0]["percent"] == 50 and item.value[0]["volumes"] == 4
    assert item.level is None
    item = task.volumes_lost({"a": a, "b": np.zeros(20)}, keep)
    assert item.level == "severe" and "b" in item.reason and np.isnan(item.value[1]["percent"])


@pytest.mark.parametrize("height, volumes", [(0.099, 4), (0.101, 5)])
def test_volumes_of_a_condition_start_above_ten_percent(height, volumes):
    a = np.zeros(20)
    a[4:8] = 1
    a[8] = height
    assert task.volumes_lost({"a": a}, None).value[0]["volumes"] == volumes


def test_volumes_lost_without_a_condition():
    item = task.volumes_lost({}, None)
    assert item.value is None and item.level == "severe" and "no task condition" in item.reason


def test_regressor_overlap_constant_on_kept_volumes():
    a, b = np.tile([1.0, 0], 10), np.zeros(20)
    b[0] = 1
    keep = np.ones(20, bool)
    keep[0] = False
    item = task.regressor_overlap({"a": a, "b": b}, keep)
    assert item.value is None and "constant" in item.reason


def test_regressor_overlap():
    a, b = np.tile([1.0, 0, 1, 0], 5), np.tile([1.0, 1, 0, 0], 5)
    assert task.regressor_overlap({"a": a, "b": a.copy()}).value[0]["abs_r"] == pytest.approx(1)
    assert task.regressor_overlap({"a": a, "b": b}).value[0]["abs_r"] == pytest.approx(0, abs=1e-12)
    fir = task.regressor_overlap({"a": np.column_stack([b, a]), "b": a})
    assert fir.value[0]["abs_r"] == pytest.approx(1) and fir.level is None
    one = task.regressor_overlap({"a": a})
    assert one.value is None and "one condition" in one.reason
    with pytest.raises(ValueError, match="zero"):
        task.regressor_overlap({"a": a, "b": np.zeros(20)})


# --- rest -------------------------------------------------------------------------------------

def with_r(r, n=200):
    rng = np.random.default_rng(8)
    fd = np.abs(rng.standard_normal(n))
    a = fd[1:] - fd[1:].mean()
    a /= np.linalg.norm(a)
    b = rng.standard_normal(n - 1)
    b -= b.mean()
    b -= a * (a @ b)
    b /= np.linalg.norm(b)
    y = np.concatenate([[9.0], r * a + np.sqrt(1 - r * r) * b])
    fd[0] = np.nan
    return np.column_stack([y, y]), fd


@pytest.mark.parametrize("r, level", [(0.249, "none"), (0.251, "medium"), (-0.249, "none"),
                                      (-0.251, "medium")])
def test_link_to_motion(r, level):
    series, fd = with_r(r)
    before = series.copy()
    item = rest.link_to_motion(series, fd)
    assert item.value == pytest.approx(r) and item.level == level
    np.testing.assert_array_equal(series, before)


def test_link_to_motion_not_computed():
    series, fd = with_r(0.1)
    assert "missing" in rest.link_to_motion(None, fd).reason
    series[:, 1] = np.nan
    assert "missing" in rest.link_to_motion(series, fd).reason
    item = rest.link_to_motion(series[:, 0], np.zeros(200))
    assert item.value is None and item.level is None and "constant" in item.reason


def test_link_to_motion_uses_kept_volumes_only():
    series, fd = with_r(0.2)
    series = np.vstack([series, [50.0, 50.0]]).astype(np.float32)
    fd = np.append(fd, 40.0)
    keep = np.ones(201, bool)
    keep[200] = False
    assert rest.link_to_motion(series, fd, keep).value == pytest.approx(0.2, abs=1e-6)
    assert rest.link_to_motion(series, fd).value > 0.9


def test_with_without_gsr_without_results():
    item = rest.with_without_gsr({}, {})
    assert item.value is None and item.level is None and "no results" in item.reason


def test_with_without_gsr():
    item = rest.with_without_gsr({"r": 0.5, "x": 1.0}, {"r": 0.2})
    assert item.value[0]["difference"] == pytest.approx(-0.3)
    assert np.isnan(item.value[1]["with_gsr"]) and item.level is None


# --- time and memory --------------------------------------------------------------------------

def test_common_within_time_and_memory():
    rng = np.random.default_rng(0)
    shape = (96, 96, 24, 900)
    data = np.empty(shape, np.int16)
    for k in range(shape[2]):
        data[:, :, k] = rng.normal(1000, 20, shape[:2] + (shape[3],)).astype(np.int16)
    mask = np.zeros(shape[:3], bool)
    mask[24:72, 24:72] = True
    labels = mask.astype(int)
    params = rng.normal(0, 0.005, (shape[3], 6))
    design = np.column_stack([np.ones(shape[3]), np.arange(shape[3]), params])
    header = {"tr": 1.0, "scan_time": 900.0}
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        start = time.process_time()
        # results are kept, as a caller would keep them
        results = [common.protocol_check(header, {"tr": 1.0}, shape, np.eye(4)),
                   common.raw_views(data, mask), common.alignment(mask, mask),
                   common.dvars(data, mask)]
        results += [common.motion(params, dvars_marked=results[-1].value["marked"]),
                    common.steady_start(data, mask), common.tsnr(data, mask, labels),
                    common.degrees_of_freedom(design), common.global_signal(data, mask)]
        cpu = time.process_time() - start
        peak = (tracemalloc.get_traced_memory()[1] - base) / 1e9
    finally:
        tracemalloc.stop()
    # printed when Python exits, so that it is the last line of the log
    atexit.register(print, "quality common.py, 96x96x24x900 int16, mask 1/4: %.1f s CPU, "
                    "%.3f GB beside the input" % (cpu, peak), file=sys.__stdout__, flush=True)
    assert len(results) == 9 and cpu < 60 and peak < 1.0


def test_the_head_radius_in_its_order():
    """S3: typed, the sphere of the brain mask, the species, else no sum of Power and why."""
    affine = np.diag([0.2, 0.2, 0.2, 1.0])
    mask = np.zeros((12, 12, 12), bool)
    mask[1:11, 1:11, 1:11] = True  # 8 mm3
    sphere = (3.0 * 8.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    assert sphere == pytest.approx(1.2407, abs=1e-4)
    params = np.zeros((6, 6))
    params[3:, 3] = 0.01  # one turn of 0.01 rad
    for given, radius, said in (
            (dict(radius_mm=5.0, mask=mask, affine=affine, species="rat"), 5.0, "typed"),
            (dict(mask=mask, affine=affine, species="rat"), sphere, "brain mask"),
            (dict(mask=mask, affine=affine, brain_mask=False, species="rat"), 8.3, "species rat"),
            (dict(species="mouse"), 4.9, "species mouse")):
        power = by_key(common.motion(params, **given))["motion_fd_power"]
        assert power.value["fd"][3] == pytest.approx(0.01 * radius), said
        assert power.notes[0] == "head radius %.3g mm (%s)" % (radius, said)
        assert "sum of Power" in power.title
    power = by_key(common.motion(params, mask=mask, affine=affine, brain_mask=False))[
        "motion_fd_power"]
    assert power.value is None and power.reason == (
        "not computed: the head radius is not known: no brain mask and no species")
    with pytest.raises(ValueError, match="above 0"):
        common.motion(params, radius_mm=0.0)


def test_the_limit_of_fd_says_mouse_data():
    """S2."""
    item = by_key(common.motion(np.zeros((5, 6))))["motion_fd"]
    assert item.limit == 0.05 and "mouse data" in item.limit_origin
