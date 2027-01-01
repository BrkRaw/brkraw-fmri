"""Step 4 (resting state) of the fMRI window: the model on made data with known truth, then with Tk."""
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_window_steps as made
from test_window_lock import LOCKED, STEPS
from test_window_model import FakeApp, visu

from brkraw_fmri import analysis, steps, window_model, window_model_rest
from brkraw_fmri.space import voxel_size
from brkraw_fmri.window_model import FmriModel

try:
    import tkinter as tk

    from test_window_gui import check_layout, finish, open_part, pick, press  # noqa: F401
    from test_window_gui import steps_window, viewer  # noqa: F401
    from test_window_gui import window
except ImportError:
    tk = None

N, TR = 120, 2.0
BOX_1 = (slice(6, 9), slice(8, 11), slice(3, 5))  # low x: the left side in subject_ras
BOX_2 = (slice(14, 17), slice(8, 11), slice(3, 5))  # goes with box 1
BOX_3 = (slice(10, 13), slice(13, 16), slice(3, 5))  # goes with neither
SEED, OTHER, OUTSIDE = (7, 9, 3), (11, 14, 3), (0, 0, 0)
NAMES = {1: "one", 2: "two", 3: "three"}
USUAL = 0.75  # mm, 1.5 times the voxel edge: the voxel, its 6 neighbors and the 12 after them
CHOICES = {"signal": ("keep", "out"), "map": ("seed", "alff", "falff", "reho"),
           "seed": (("crosshair", ""), ("crosshair", "0"), ("crosshair", "1.2"), ("region:1", ""),
                    ("region:3", ""))}


def resting():
    """Box 1 and 2 share a slow signal, box 3 has its own; a weaker one is everywhere; noise."""
    rng = np.random.default_rng(8)
    phase = 2 * np.pi * np.outer(np.arange(N), np.arange(4, 22)) / N  # 0.017 to 0.0875 Hz
    waves = np.hstack([np.cos(phase), np.sin(phase)])
    q = np.linalg.qr(waves @ rng.standard_normal((waves.shape[1], 3)))[0] * np.sqrt(N)
    base = made.notched()
    out = np.repeat(base[..., None], N, axis=3)
    out *= 1.0 + 0.004 * q[:, 2]
    out[BOX_1] *= 1.0 + 0.03 * q[:, 0]
    out[BOX_2] *= 1.0 + 0.03 * q[:, 0]
    out[BOX_3] *= 1.0 + 0.03 * q[:, 1]
    return (out + (base > 0)[..., None] * rng.normal(0.0, 1.0, out.shape)).astype(np.float32)


def own_signals():
    """Every voxel has a slow signal of its own: no place can be taken for another one."""
    rng = np.random.default_rng(3)
    phase = 2 * np.pi * np.outer(np.arange(N), np.arange(4, 22)) / N
    waves = np.hstack([np.cos(phase), np.sin(phase)])
    own = rng.standard_normal(made.SHAPE + (waves.shape[1],)) @ waves.T
    return (made.notched()[..., None] * (1.0 + 0.005 * own)).astype(np.float32)


def ball(mask, voxel, radius):
    """The voxels of ``mask`` around ``voxel`` of a scan as stored."""
    away = (np.indices(mask.shape).T - voxel).T * made.VOXEL
    return mask & (np.sqrt((away ** 2).sum(axis=0)) < radius + 1e-3)


def atlas_labels():
    out = np.zeros(made.SHAPE, dtype=np.int16)
    for label, where in ((1, BOX_1), (2, BOX_2), (3, BOX_3)):
        out[where] = label
    return out


STUDY = {5: made.STUDY[5], 12: visu(slices=8, cycles=N, protocol="EPI rest", uid="u12"),
         15: visu(slices=8, cycles=N, protocol="EPI again", uid="u15")}


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(made, "series", resting)
    monkeypatch.setattr(made, "STUDY", STUDY)
    monkeypatch.setattr(made, "body", made.notched)
    affine = made.AFFINE.copy()
    affine[:3, 3] = (-4.0, -7.0, -1.5)  # off center
    monkeypatch.setattr(made, "AFFINE", affine)


@pytest.fixture
def ready(data, monkeypatch, tmp_path):
    """``ready(space, mask, atlas, **fields of step 2)`` -> (model, api), step 2 done."""
    models = []

    def build(space="subject_ras", mask=False, atlas=False, **fields):
        path = str(tmp_path / "study")
        made.install(monkeypatch, path, tmp_path)
        made.stand_ins(monkeypatch, tmp_path)
        api = made.StepsAPI(path)
        api.view.space = space
        point(api, SEED, emit=False)
        model = FmriModel(FakeApp(api))
        models.append(model)
        model.attach()
        model.wait()
        if mask:
            made.with_mask(model)
        if atlas:
            add_atlas(model, tmp_path)
        prepare(model, **fields)
        return model, api

    yield build
    for model in models:
        model.close()


def add_atlas(model, tmp_path, names=NAMES):
    import nibabel as nib

    file, table = tmp_path / "atlas.nii.gz", tmp_path / "atlas.json"
    nib.save(nib.Nifti1Image(atlas_labels(), made.AFFINE), str(file))
    table.write_text(json.dumps(names))
    made.go(model, "atlas")
    model.choose_atlas("file", str(file), str(table))
    model.wait()
    assert model.atlas() is not None, model.message1


def prepare(model, **fields):
    """From the open first step to the open step 4, as a user goes; mask and atlas stay."""
    made.go(model, "scan")
    model.set_mode("rest")
    made.go(model, "preprocess")
    for name, value in dict({"motion": False, "smooth_on": False}, **fields).items():
        assert model.set_field(name, value) == "", name
    model.run_preprocess()
    model.wait(120)
    assert model.can_show(), model.message2
    made.go(model, "rest")
    assert model._loaded.steps.open_step(model.key) == "rest"


def point(api, voxel, emit=True):
    """The crosshair on a voxel of the scan as it is stored."""
    marked = np.zeros(made.SHAPE, dtype=np.float32)
    marked[voxel] = 1.0
    api.view.crosshair = tuple(int(v) for v in np.argwhere(api.turned(marked)[0] > 0)[0])
    if emit:
        api.events.emit("crosshair_changed")


def settle(model, rest=True):
    """What the poll of the window does, until no seed map is on its way."""
    end = time.monotonic() + 60
    while model._rest_due or model._rest_job is not None:
        assert time.monotonic() < end, model.rest_lines()
        if rest:
            model._rest_time = 0.0
        model.rest_tick()
        model.wait(60)


def run(model):
    model.run_rest()
    model.wait(120)
    kept = model.rest_result()
    assert kept is not None, (model.message4, model.status)
    settle(model)
    return kept


def again(model, **fields):
    """"Reset..." of the step, other fields, and Run."""
    if model.rest_result() is not None:
        assert model.reset("rest") == ""
    for name, value in fields.items():
        assert model.set_rest_field(name, value) == "", name
    return run(model)


def maps(api):
    return [v for v in api.layers.items.values()
            if v["name"].startswith(("Seed map", "ALFF", "fALFF", "ReHo"))]


def by_hand(model, mask):
    """Step 2 without the window, as the user of analysis.py calls it."""
    given = mask if model._loaded.master is not None else None
    return steps.preprocess(resting(), made.AFFINE,
                            steps.PreprocessSettings.from_mapping(model.settings_mapping()),
                            mask=given, keep_unsmoothed=True)


def inside(where):
    out = np.zeros(made.SHAPE, dtype=bool)
    out[where] = True
    return out


# -- pieces ------------------------------------------------------------------------


@pytest.mark.parametrize("both", [False, True])
def test_a_label_signal_is_out_of_every_rest_variant(both):
    """The signal of box 1 goes: box 2 keeps none of it, with and without the global signal."""
    series, mask = resting(), made.notched() > 0
    grid = np.zeros(made.SHAPE, dtype=np.int32)
    grid[BOX_1] = 4
    common = dict(mode="rest", tr=TR, motion=False, spikes=False, smooth_mm=0.0, filter_kind="none")
    result = {}
    for name, more, labels in (("in", {}, None), ("out", {"label_signal": [(4, "box")]}, grid)):
        kept = steps.preprocess(series, made.AFFINE, steps.PreprocessSettings(**common, **more),
                                mask=mask, labels=labels)
        base = analysis._base(kept, made.AFFINE, mask)
        model = analysis._model_of(base, both)
        assert ("label_box" in model.names) == (name == "out")
        assert ("global_signal" in model.names) == both
        found = analysis.run_rest(kept, made.AFFINE, mask, analysis.RestSettings(),
                                  labels=atlas_labels(), table=NAMES)
        result[name] = [m.r[list(m.names).index("one"), list(m.names).index("two")]
                        for m in found.matrices.values()]
    assert min(result["in"]) > 0.8 and max(np.abs(result["out"])) < 0.35, result


def test_region_names_are_not_the_same_twice():
    names = window_model_rest.region_names
    assert names(None, {0: "back", 1: "a", 2: "b", 3: "a"}) == {1: "a (1)", 2: "b", 3: "a (3)"}
    labels = np.array([[[0, 4]], [[2, 4]]])
    assert names(labels, None) == names(labels.astype(float), None) == {2: "label 2", 4: "label 4"}


def write_series(path, data):
    """The int16 form of earlier versions, as they wrote it: a scale of its own for every voxel."""
    stored = np.empty(data.shape, dtype=np.int16)
    scale = np.empty(data.shape[:3] + (2,))  # step and middle
    for x in range(data.shape[0]):
        block = np.asarray(data[x], dtype=float)
        finite = np.isfinite(block)
        some = finite.any(axis=-1)
        low = np.where(some, np.where(finite, block, np.inf).min(axis=-1), 0.0)
        high = np.where(some, np.where(finite, block, -np.inf).max(axis=-1), 0.0)
        step = (high - low) / (2 * 32767)
        step[~(step > 0)] = 1.0
        middle = low + (high - low) / 2.0
        counts = np.rint((np.where(finite, block, 0.0) - middle[..., None]) / step[..., None])
        stored[x] = np.where(finite, np.clip(counts, -32767, 32767), -32768)
        scale[x] = np.stack([step, middle], axis=-1)
    files = [path + ".npy", path + "_scale.npy"]
    for file, values in zip(files, (stored, scale)):
        np.save(file, values)
    return files


def test_a_stored_series_keeps_every_voxel(tmp_path):
    """C10: a weak voxel beside bright ones, a constant one, one with gaps and one without values."""
    course = np.sin(np.arange(50.0))
    data = np.stack([1000.0 + 300.0 * course, 1e-4 + 1e-6 * course, np.full(50, 0.1), course,
                     np.full(50, np.nan)]).astype(np.float32).reshape(5, 1, 1, 50)
    data[3, 0, 0, 7] = np.nan
    files = write_series(str(tmp_path / "x"), data)
    back = window_model_rest._read_series(str(tmp_path / "x"))
    assert len(files) == 2 and back.dtype == np.float32
    assert np.array_equal(np.isfinite(back), np.isfinite(data))
    span = np.nanmax(data[:4], axis=3) - np.nanmin(data[:4], axis=3)
    assert (np.nanmax(np.abs(back - data)[:4], axis=3) <= 2e-5 * span).all()


GRIDS = [((1, 1, 2), 0.234375), ((1, 1, 1), 0.2), ((1, 1, 1), 0.3), ((1, 1, 1), 1 / 3),
         ((1, 1, 2), 0.1), ((2, 1, 1), 1 / 3), ((1, 2, 3), 0.1)]  # voxel edges in units of so many mm


def counted(mask, voxel, edges):
    """The voxels within 1.5 largest edges, in whole numbers: nothing is rounded."""
    away = (np.moveaxis(np.indices(mask.shape), 0, -1) - voxel) * np.array(edges)
    return mask & (4 * (away ** 2).sum(axis=-1) <= 9 * max(edges) ** 2)


@pytest.mark.parametrize("edges, unit", GRIDS)
def test_a_voxel_at_the_radius_counts(edges, unit):
    size = np.array(edges) * unit
    turn = np.linalg.qr(np.random.default_rng(2).standard_normal((3, 3)))[0]
    whole = np.ones((13, 13, 13), dtype=bool)
    for matrix in (np.diag(size), turn @ np.diag(size), np.diag(size).astype(np.float32)):
        affine = np.eye(4)
        affine[:3, :3] = matrix
        radius = 1.5 * max(voxel_size(affine))
        for voxel in ((6, 6, 6), (0, 6, 12)):
            found = window_model_rest.seed_ball(whole, affine, voxel, radius)
            assert np.array_equal(found, counted(whole, voxel, edges))
    if edges == (1, 1, 2):  # by hand: 29 in the plane of the seed, 21 in each one beside it
        assert counted(whole, (6, 6, 6), edges).sum() == 71
    alone = window_model_rest.seed_ball(whole, affine, (6, 6, 6), 0.0)
    assert alone.sum() == 1 and alone[6, 6, 6]


# -- the step ----------------------------------------------------------------------

def test_opening_a_study_does_not_read_a_scan(data, monkeypatch, tmp_path):
    path = str(tmp_path / "study")
    made.install(monkeypatch, path, tmp_path)
    read = []
    monkeypatch.setattr(window_model, "read_image", lambda *args: read.append(args))
    model = FmriModel(FakeApp(made.StepsAPI(path)))
    model.attach()
    model.wait()
    model.set_mode("rest")
    assert model.key is not None and model.rest_fields()["radius"] is None
    assert not read
    model.close()


def test_what_is_missing_and_the_defaults(ready):
    model, _ = ready()
    base = analysis.RestSettings()
    fields = model.rest_fields()
    assert [fields[n] for n in ("alff", "falff", "reho")] == [base.alff, base.falff, base.reho]
    assert (fields["seed"], fields["signal"], fields["map"]) == ("crosshair", "keep", "seed")
    assert model.rest_missing() == ""  # neither a mask nor an atlas
    assert (fields["seed_map"], fields["region_matrix"], fields["specificity"]) == (True, True, False)
    ticked = model._rest_ticked()  # no atlas: the matrix is not in force
    assert (ticked["region_matrix"], ticked["specificity"]) == (False, False)
    assert "Requires" not in model.rest_lines()  # it stands beside what needs the atlas
    assert [v for v, _t in model.rest_options()["seed"]] == ["crosshair"]
    with pytest.raises(ValueError, match="not one of the choices"):
        model.set_rest_field("seed", "region:1")
    assert fields["radius"] == USUAL
    for wrong in ("-1", "nan", "inf", "wide"):
        assert model.set_rest_field("radius", wrong) == "Radius: 0 mm or more"
    assert model.rest_fields()["radius"] == USUAL
    assert model.set_rest_field("radius", "0") == "" and model.rest_fields()["radius"] == 0
    assert model.set_rest_field("radius", " ") == "" and model.rest_fields()["radius"] == USUAL
    assert model.reset("preprocess") == ""
    assert model.rest_missing() == "Requires: 2 Preprocess" and not model.can_change("rest")
    model.run_rest()
    assert model.message4 == model.rest_missing() and model.session.state("seed") == "not done"
    model.choose(model.scans()[1][0])
    assert model.rest_missing() == "Requires: 2 Preprocess"
    model.set_mode("task")
    model.run_rest()
    assert model.message4 == "4  Connectivity is for Resting state mode." and not model.step_busy


def test_a_seed_map_without_a_mask(ready):
    """C2 of the goal: opening, step 2, Run; the seed map of the crosshair is in the viewer."""
    model, api = ready()
    kept = run(model)
    assert "No brain mask: %d voxels with signal" % kept.mask.sum() in model.rest_lines()
    (layer,) = maps(api)
    around = ball(kept.mask, SEED, USUAL)
    assert around.sum() == 19 == kept.seed.voxels
    assert layer["name"] == "Seed map: voxel 7, 9, 3, radius 0.75 mm, 19 voxels"
    assert layer["name"] in model.rest_lines() and layer["window"] == (0.1, 1.0)
    hand = analysis.seed_map(by_hand(model, kept.mask), made.AFFINE, kept.mask, around)
    shown = layer["data"]
    # at the edge of the brain the voxels found hold some that are 0 all the time: no value there
    varies = kept.mask & (np.ptp(resting(), axis=3) > 0)
    assert np.array_equal(np.isfinite(shown), varies) and 0 < (kept.mask & ~varies).sum() < 30
    assert np.allclose(shown[varies], hand.values[varies], atol=0.02)
    assert np.median(shown[BOX_2]) > 0.8 > 0.4 > np.median(shown[BOX_3])


def test_a_seed_map_leaves_with_an_image_of_another(ready):
    """Another program shows its image over the scan; the window shows its own."""
    model, api = ready()
    run(model)
    (before,) = maps(api)
    data, affine = api.layers.get_image()  # the grid of the shown scan
    own = api.layers.add_overlay(np.zeros(data.shape[:3]), affine, name="mine", kind="image")
    api.show_derived(api.data[..., 0], made.AFFINE, name="Template")
    model.changed()
    assert not maps(api) and own in api.layers.items
    api.close_derived()
    (again,) = maps(api)
    assert again["name"] == before["name"] and np.array_equal(again["data"], before["data"],
                                                              equal_nan=True)
    assert own in api.layers.items
    model.show_result()  # the preprocessed series of the window
    assert api.derived_name == "Preprocessed" and len(maps(api)) == 1


def with_grid(monkeypatch, edges, unit):
    affine = made.AFFINE.copy()
    affine[:3, :3] = np.diag(np.array(edges) * unit)
    monkeypatch.setattr(made, "AFFINE", affine)


@pytest.mark.parametrize("edges, unit", GRIDS)
def test_the_voxels_of_the_usual_seed(ready, monkeypatch, edges, unit):
    """C2, C10: the usual radius is not rounded, inside the brain and at its edge."""
    with_grid(monkeypatch, edges, unit)
    model, api = ready()
    kept = run(model)
    assert model.rest_fields()["radius"] == 1.5 * max(voxel_size(made.AFFINE))
    edge = (int(np.argmax(made.notched()[:, 11, 3] > 0)), 11, 3)
    for voxel in (OTHER, edge):
        point(api, voxel)
        settle(model)
        assert kept.seed.place[2] == voxel
        want = counted(kept.mask, voxel, edges)
        assert kept.seed.result.record["seed_voxels"] == np.flatnonzero(want.ravel()).tolist()
        assert kept.seed.voxels == want.sum() > 1
    assert want.sum() < counted(np.ones(made.SHAPE, dtype=bool), edge, edges).sum()


@pytest.mark.parametrize("before", ["keep", "out"])
def test_every_choice_is_that_of_analysis(ready, before):
    """C10: with a mask, an atlas and smoothing; each choice of each field against a call by hand."""
    model, api = ready(mask=True, atlas=True, smooth_on=True, smooth_mm=0.6,
                       global_signal=before == "out")
    assert model.rest_fields()["signal"] == before
    used = model._loaded.master.mask > 0
    pre = by_hand(model, used)
    hand = analysis.run_rest(pre, made.AFFINE, used, analysis.RestSettings(), atlas_labels(), NAMES)
    seen = set()
    for signal in CHOICES["signal"]:
        for seed, radius in CHOICES["seed"]:
            kept = again(model, signal=signal, seed=seed, radius=radius)
            assert kept.masked and np.array_equal(kept.mask, used)
            held = model._loaded.steps.get(model.key, "rest")["result"]
            assert held == {"seed": seed, "signal": signal, "radius": float(radius or USUAL),
                            "voxels": used.sum()}
            for chosen in CHOICES["map"][1:] + ("seed",):
                model.set_rest_view(chosen)
                settle(model)
                (layer,) = maps(api)
                if chosen == "seed":
                    around = ball(used, SEED, float(radius or USUAL))
                    where = around if seed == "crosshair" else NAMES[int(seed[7:])]
                    want = analysis.seed_map(pre, made.AFFINE, used, where, atlas_labels(),
                                             NAMES, global_signal=signal == "out").values
                    seen.add(np.nansum(want))
                    assert layer["name"] == "Seed map: " + (
                        "voxel 7, 9, 3, radius %s mm, %d voxel%s" % (
                            radius or USUAL, around.sum(), "" if radius == "0" else "s")
                        if seed == "crosshair" else where)
                else:
                    want = getattr(hand, chosen)
                    low, high = np.percentile(want[used], (2, 98))
                    assert layer["window"] == pytest.approx((low, high), rel=0.01)
                near = used & (np.abs(want) < (5 if chosen == "seed" else np.inf))
                assert np.allclose(layer["data"][near], want[near], rtol=0.01, atol=0.02), (
                    chosen, signal, seed)
                assert not np.isfinite(layer["data"][~used]).any()
    assert len(seen) == 10  # no two choices give the same map
    matrix = model.rest_matrix()
    assert matrix["names"] == ["one", "two", "three"]
    for mine, variant in (("keep", "without_gsr"), ("out", "with_gsr")):
        assert np.allclose(matrix[mine], hand.matrices[variant].r, atol=0.005)
    assert matrix["keep"][0, 1] > 0.9 and abs(matrix["keep"][0, 2]) < 0.5
    model.pick_pair(0, 1)
    assert model.matrix_line() == "one, two: r %.2f, without global signal %.2f" % (
        matrix["keep"][0, 1], matrix["out"][0, 1])


def test_only_the_ticked_maps_are_made(ready):
    model, _ = ready()
    model.set_rest_view("falff")
    assert model.rest_fields()["map"] == "falff"
    model.set_rest_field("falff", False)
    model.set_rest_field("reho", False)
    assert [v for v, _t in model.rest_options()["map"]] == ["seed", "alff"]
    assert model.rest_fields()["map"] == "seed"
    result = run(model).result
    assert result.alff is not None and result.falff is None and result.reho is None


def test_the_seed_follows_the_crosshair(ready, monkeypatch):
    """C5: after 0.3 s of rest, one layer, and only the last place is computed."""
    model, api = ready()
    run(model)
    asked, real = [], analysis.seed_map
    started, release = threading.Event(), threading.Event()

    def slow(result, affine, mask, where, *args, **kwargs):
        voxel = model._rest_job[0][2]
        assert np.array_equal(where, ball(mask, voxel, USUAL))
        asked.append(voxel)
        started.set()
        release.wait(20)
        return real(result, affine, mask, where, *args, **kwargs)

    monkeypatch.setattr(analysis, "seed_map", slow)
    point(api, OTHER)
    model.rest_tick()
    assert not asked and "is being computed" in model.rest_lines()  # it says so at once
    time.sleep(0.32)
    model.rest_tick()
    assert started.wait(20) and asked == [OTHER] and model.busy == "Computing the seed map..."
    for voxel in ((12, 14, 3), (12, 13, 4), (15, 9, 3)):  # while it runs
        point(api, voxel)
        model._rest_time = 0.0
        model.rest_tick()
    assert len(maps(api)) == 1
    release.set()
    settle(model)
    assert asked == [OTHER, (15, 9, 3)]
    (layer,) = maps(api)
    assert layer["name"].startswith("Seed map: voxel 15, 9, 3,") and np.median(layer["data"][BOX_1]) > 0.8
    assert "being computed" not in model.rest_lines()
    point(api, (15, 9, 3))
    settle(model)
    assert len(asked) == 2  # the same voxel


def test_the_crosshair_outside_or_on_another_image(ready):
    """C6: a voxel counts for the shown scan only."""
    model, api = ready()
    kept = run(model)
    first = kept.seed
    point(api, OUTSIDE)
    settle(model)
    assert "The crosshair is outside the voxels used." in model.rest_lines()
    assert kept.seed is first and "Seed map: voxel 7, 9, 3" in model.rest_lines()
    api.open_nifti("/nowhere/other.nii.gz")
    assert not maps(api)
    api.view.crosshair = OTHER
    api.events.emit("crosshair_changed")
    settle(model)
    assert "Requires: scan 12 in the viewer" in model.rest_lines() and kept.seed is first
    api.look_at(12)
    settle(model)
    assert kept.seed is first and len(maps(api)) == 1
    assert "in the viewer" not in model.rest_lines()  # it is shown again
    model.show_result()
    point(api, (15, 9, 3))
    settle(model)  # the result of step 2 is an image of the scan
    assert kept.seed.place == (False, "voxel", (15, 9, 3), USUAL)


def test_outside_and_back_to_the_place_of_the_return(ready):
    """After another image the map stays; a move out and back is a move to this place."""
    model, api = ready()
    kept = run(model)
    api.look_at(15)
    api.look_at(12)
    api.view.crosshair = OTHER
    settle(model)
    assert kept.seed.place[2] == SEED
    point(api, OUTSIDE)
    settle(model)
    assert "The crosshair is outside the voxels used." in model.rest_lines()
    point(api, OTHER)
    settle(model)
    assert kept.seed.place[2] == OTHER and "outside" not in model.rest_lines()


@pytest.mark.parametrize("space", sorted(made.SPACES))
@pytest.mark.parametrize("radius", ["0", ""])
def test_the_seed_is_the_voxel_under_the_crosshair(ready, monkeypatch, space, radius):
    """C6: against the scan as it is stored, where every voxel has a signal of its own."""
    monkeypatch.setattr(made, "series", own_signals)
    model, api = ready(space)
    model.set_rest_field("radius", radius)
    for turned in [space] + sorted(set(made.SPACES) - {space}):
        api.view.space = turned
        api.events.emit("viewer_ready")
        for voxel in (SEED, (8, 14, 4)):
            point(api, voxel)
            if model.rest_result() is None:
                run(model)
            settle(model)
            the_map_of(model, voxel, float(radius or USUAL), maps(api)[0]["data"],
                       lambda stored: api.turned(stored)[0])


def the_map_of(model, voxel, radius, shown, turned):
    """``shown`` is the seed map of the stored ``voxel``; ``turned`` is what the viewer does."""
    kept = model.rest_result()
    # the grid of a result is that of the viewer at step 2; its places are in subject_ras
    assert np.allclose(kept.affine @ np.append(kept.seed.place[2], 1.0),
                       made.AFFINE @ np.append(voxel, 1.0))
    mask = window_model._regrid(kept.mask, kept.affine, made.SHAPE, made.AFFINE)
    pre = steps.preprocess(own_signals(), made.AFFINE,
                           steps.PreprocessSettings.from_mapping(model.settings_mapping()),
                           keep_unsmoothed=True)
    hand = analysis.seed_map(pre, made.AFFINE, mask, ball(mask, voxel, radius)).values
    # a voxel that is 0 all the time has no value
    want = turned(np.where(np.isfinite(hand), hand, -9.0))
    near = (want > -9.0) & (want < 5)  # r 1 at a seed of one voxel
    assert near.sum() > 500 and np.allclose(shown[near], want[near], atol=0.02)
    seed = ball(mask, voxel, radius)
    # the mean of 19 signals has r 0.23 with each of them; the mirror place has none of it
    assert np.nanmean(hand[seed]) > 0.15 > abs(np.nan_to_num(hand)[seed[::-1]].mean())


@pytest.mark.parametrize("space", sorted(made.SPACES))
def test_left_stays_left(ready, space):
    model, api = ready(space)
    kept = run(model)
    assert kept.seed.place[2] == api.view.crosshair  # of the grid the viewer had at step 2
    first = kept.seed.place[2]
    for turned in (space, "raw" if space != "raw" else "scanner"):  # as run, then another space
        api.view.space = turned
        point(api, OTHER, emit=False)
        api.events.emit("viewer_ready")
        point(api, SEED)
        settle(model)
        assert kept.seed.place[2] == first
        (layer,) = maps(api)
        assert layer["name"].startswith("Seed map: voxel %d, %d, %d," % api.view.crosshair)
        both = api.turned((inside(BOX_1) | inside(BOX_2)).astype(np.float32))[0] > 0
        at = np.unravel_index(np.nanargmax(np.where(both, np.nan, layer["data"])),
                              layer["data"].shape)
        assert layer["data"][api.view.crosshair] > layer["data"][at]
        at = api.view.crosshair
        affine = np.linalg.inv(made.SPACES[turned]) @ api.layers.get_image()[1]
        middle = float((made.AFFINE @ [11.5, 0, 0, 1])[0])
        assert (affine @ np.append(at, 1.0))[0] < middle  # box 1 is on the left
        assert np.nanmedian(layer["data"][api.turned(inside(BOX_2).astype(np.float32))[0] > 0]) > 0.8


def shown_of(model, api, kept):
    return (model.rest_result() is kept, len(maps(api)), model.rest_matrix() is not None,
            model.four_panel(), dict((p.key, w) for p, _t, _c, w in model.parts())["four"])


THERE, GONE = (True, 1, True, True, "done"), (False, 0, False, False, "not done")


def test_a_locked_step_takes_no_change(ready):
    """C8, K2: Run locks the step; every input is locked as long as the result is there."""
    model, api = ready(mask=True, atlas=True)
    kept = run(model)
    assert shown_of(model, api, kept) == THERE
    assert model._loaded.steps.status(model.key, "rest") == LOCKED
    assert not any(model.can_change(s) for s in STEPS)
    before = made.kept_of(model)
    for change in (lambda: model.set_left_out("2", model.key),
                   lambda: model.set_tr("2.5", model.key),
                   lambda: model.set_field("smooth_mm", 1.3),
                   lambda: model.set_field("filter_kind", "none"),
                   lambda: model.set_rest_field("seed", "region:3"),
                   lambda: model.set_rest_field("radius", "1.1"),
                   lambda: model.set_rest_field("signal", "out"),
                   lambda: model.set_rest_field("reho", False)):
        assert "is locked" in change()
    model.set_mode("task")
    model.make_mask("none")
    model.choose_atlas("none")
    model.run_rest()
    assert "4  Connectivity is locked" in model.message4 and not model.step_busy
    assert made.kept_of(model) == before and shown_of(model, api, kept) == THERE


def test_what_only_looks_stays_free(ready, monkeypatch):
    """K2, K3: the map, the crosshair and a cell of the matrix; no step opens or changes."""
    model, api = ready(mask=True, atlas=True)
    kept = run(model)
    held = model._loaded.steps
    before = json.dumps([held._shared, held._scans], sort_keys=True), model.session.states()
    monkeypatch.setattr(analysis, "run_rest", None)
    for chosen, name in (("alff", "ALFF"), ("falff", "fALFF"), ("reho", "ReHo"),
                         ("seed", "Seed map: voxel 7, 9, 3, radius 0.75 mm, 19 voxels")):
        model.set_rest_view(chosen)
        settle(model)
        assert [v["name"] for v in maps(api)] == [name]
    model.set_rest_view("other")  # no such map
    assert model.rest_fields()["map"] == "seed"
    point(api, OTHER)
    settle(model)
    assert kept.seed.place == (False, "voxel", OTHER, USUAL) and len(maps(api)) == 1
    model.pick_pair(0, 2)
    assert model.matrix_line().startswith("one, three: r ")
    after = json.dumps([held._shared, held._scans], sort_keys=True), model.session.states()
    assert model.rest_result() is kept and after == before and held._run is None


@pytest.mark.parametrize("step", ["rest", "preprocess", "atlas", "mask", "scan"])
def test_a_reset_takes_the_result_away(ready, step):
    """K2: the question names it, and nothing old is shown afterwards; the fields stay."""
    model, api = ready(mask=True, atlas=True)
    kept = again(model, radius="1.1", signal="out")
    assert shown_of(model, api, kept) == THERE
    lost = model.lost(step)
    assert "4  Connectivity of %s: removed" % model._loaded.labels[model.key] in lost
    assert step != "rest" or len(lost) == 1
    assert model.reset(step) == ""
    settle(model)
    assert shown_of(model, api, kept) == GONE and not model._loaded.rest
    assert model.session.state("seed") == "not done" and model._rest_ready is None
    assert "Seed map" not in model.rest_lines() and model.can_show() == (step == "rest")
    assert (model.rest_fields()["radius"], model.rest_fields()["signal"]) == (1.1, "out")
    if step == "rest":
        assert again(model, radius="") is not kept and shown_of(model, api, kept)[1:] == THERE[1:]


def test_a_new_atlas_takes_the_result_away(ready, tmp_path):
    model, api = ready(mask=True)
    run(model)
    assert model.rest_matrix() is None
    add_atlas(model, tmp_path)
    assert model.rest_result() is None and not maps(api)


def test_a_reset_while_a_seed_map_is_made(ready, monkeypatch):
    """K3: the late map is dropped, and the step runs again."""
    model, api = ready()
    run(model)
    release, real = threading.Event(), analysis.seed_map

    def slow(*args, **kwargs):
        release.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "seed_map", slow)
    point(api, OTHER)
    model._rest_time = 0.0
    model.rest_tick()
    assert model.busy and model.reset("rest") == ""
    release.set()
    settle(model)
    model.wait(60)
    assert model.rest_result() is None and not maps(api) and model._rest_job is None
    assert run(model).seed.place[2] == OTHER and len(maps(api)) == 1


def test_a_run_ends_while_another_scan_is_shown(ready, monkeypatch):
    model, api = ready()
    first, real, go_on = model.key, analysis.run_rest, threading.Event()

    def held(*args, **kwargs):
        assert go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "run_rest", held)
    model.run_rest()
    assert model.step_busy and model.reset("preprocess") != "" and model.can_show()
    assert "Wait" in model.set_rest_field("radius", "1")
    model.choose(model.scans()[1][0])
    go_on.set()
    model.wait(120)
    settle(model)
    assert model.key != first and model.rest_result() is None and not maps(api)
    model.choose(first)
    settle(model)
    assert model.rest_result().seed is not None and len(maps(api)) == 1
    assert model._loaded.steps.status(first, "rest") == LOCKED


def test_another_scan_and_back(ready, monkeypatch):
    """C9: the same maps without computing, wherever the viewer puts the crosshair."""
    model, api = ready()
    kept, first = run(model), model.key
    seed = kept.seed
    other = model.scans()[1][0]
    model.choose(other)
    assert not maps(api) and model.rest_result() is None
    assert model._rest_ready is None  # the series of one scan are held
    prepare(model)
    second = run(model)
    for name in ("run_rest", "seed_map"):
        real = getattr(analysis, name)
        monkeypatch.setattr(analysis, name, None)
        if name == "seed_map":
            keep = real
    for key, wanted in ((first, kept), (other, second), (first, kept)):
        model.choose(key)
        point(api, OTHER)  # the viewer starts at another place
        settle(model)
        assert model.rest_result() is wanted and len(maps(api)) == 1
    assert kept.seed is seed
    monkeypatch.setattr(analysis, "seed_map", keep)
    point(api, (15, 9, 3))  # from here on it follows; the series are read again
    settle(model)
    assert kept.seed.place[2] == (15, 9, 3) and model._rest_ready[0] is kept


def test_a_late_seed_map_of_another_scan_is_dropped(ready, monkeypatch):
    model, api = ready()
    kept = run(model)
    seed, release, real = kept.seed, threading.Event(), analysis.seed_map

    def slow(*args, **kwargs):
        release.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "seed_map", slow)
    point(api, OTHER)
    model._rest_time = 0.0
    model.rest_tick()
    assert model.busy
    model.choose(model.scans()[1][0])
    release.set()
    settle(model)
    model.wait(60)
    assert kept.seed is seed and not maps(api) and model._rest_job is None


@pytest.mark.parametrize("what", ["run", "seed"])
def test_cancel(ready, monkeypatch, what):
    from brkraw_fmri import Cancelled

    model, api = ready()
    if what == "seed":
        run(model)
    running = threading.Event()

    def asks(*args, cancel=None, **kwargs):
        running.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled("rest")

    monkeypatch.setattr(analysis, "run_rest" if what == "run" else "seed_map", asks)
    if what == "run":
        model.run_rest()
        assert model.session.state("seed") == "running"
    else:
        point(api, OTHER)
        model._rest_time = 0.0
        model.rest_tick()
    assert running.wait(20)
    worker = model._threads[-1]
    model.cancel()
    worker.join(1.0)
    assert not worker.is_alive() and not model.busy
    settle(model)
    if what == "run":
        assert model.session.state("seed") == "not done" and not maps(api)
        assert model.can_change("rest")
    else:
        assert "anceled" in model.rest_lines() and len(maps(api)) == 1
        assert not model.busy  # the same place does not start again


def test_a_failure_is_one_sentence(ready, monkeypatch):
    model, api = ready()
    Path(model.session.step("preprocess")["files"][-1]).unlink()
    model.run_rest()
    model.wait(60)
    assert model.message4 == "Result not readable: run step 2 again"
    assert api.logged.count("The maps were not made: the result of step 2 could not be read; "
                            "press \"Reset...\" of step 2 and run it again.") == 1
    assert model.can_change("rest") and model.message4 in model.rest_lines()
    prepare(model)
    kept = run(model)

    def fails(*args, **kwargs):
        raise ValueError("no such seed")

    monkeypatch.setattr(analysis, "seed_map", fails)
    point(api, OTHER)
    settle(model)
    assert "The seed map was not made: no such seed." in model.rest_lines()
    assert kept.seed.place[2] == SEED and len(maps(api)) == 1


def test_an_atlas_beside_the_scan_keeps_the_maps(ready, monkeypatch):
    model, api = ready(mask=True, atlas=True)

    def refuses(*args, **kwargs):
        raise ValueError("No voxel of the labels lies inside the mask.")

    monkeypatch.setattr(model, "_lay", lambda key: window_model._Laid())  # not step 1
    monkeypatch.setattr(steps, "place_atlas", refuses)
    kept = run(model)
    assert kept.labels is None and model.rest_matrix() is None and len(maps(api)) == 1
    assert "No regions and no matrix: No voxel of the labels" in model.rest_lines()
    again(model, seed="region:2")
    assert "two has no voxel on this scan." in model.rest_lines() and not maps(api)


# -- restrict to mask and the neighbors of ReHo (E1, E2) ----------------------------

def by_modules(model, kept, neighbors=27):
    """The maps and the matrix with the global signal kept, from the modules as before the choices."""
    from brkraw_fmri import clean, metrics, rest

    made_, affine = window_model_rest.read_rest(model.session.step("preprocess")["files"][0])
    made_ = window_model_rest._with_model(made_, affine, kept.mask, False)
    used, s = kept.mask, kept.result.settings
    atlas = kept.labels is not None
    base = analysis._base(made_, affine, used, atlas_labels() if atlas else None,
                          NAMES if atlas else None)
    done = clean.clean(made_.series, analysis._model_of(base, False, filtered=False), mask=used).data
    out = {"alff": metrics.alff(done, TR, *s.band, mask=used, keep=base.keep),
           "falff": metrics.falff(done, TR, *s.band, mask=used, keep=base.keep)}
    done = clean.clean(made_.unsmoothed, made_.model, mask=used).data
    ok = analysis._finite_voxels(done, used, base.keep)
    reho, _ = metrics.reho_map(done, ok, neighbors, source="", fwhm_mm=s.reho_smooth_mm,
                               voxel_size=voxel_size(affine), keep=base.keep)
    out["reho"] = np.where(used & ~ok, np.nan, reho)
    if atlas:
        series, dof, _ = analysis._series_of(base, False, None, None)
        regions = rest.region_series(series, base.labels, analysis._region_names(base), used,
                                     base.keep)
        out["matrix"] = rest.matrix(regions, dof_used=dof, tr=TR).r
    return out


def numbers(kept):
    out = {name: getattr(kept.result, name) for name in ("alff", "falff", "reho")}
    out.update({name: m.r for name, m in kept.result.matrices.items()})
    out.update(mask=kept.mask, seed=kept.seed.result.values)
    return out


def test_the_defaults_of_rest_give_the_numbers_of_before(ready):
    """G1: restricted to the mask of step 1 and 27 neighbors, bit for bit what the modules give."""
    model, _ = ready(mask=True, atlas=True, smooth_on=True, smooth_mm=0.6)
    fields = model.rest_fields()
    assert (fields["restrict_to_mask"], fields["reho_neighbors"]) == (True, 27)
    kept = run(model)
    s = kept.result.settings
    assert s.restrict_to_mask is True and s.reho_neighbors == 27
    assert kept.masked and np.array_equal(kept.mask, model._loaded.master.mask > 0)
    want = by_modules(model, kept)
    for name in ("alff", "falff", "reho"):
        np.testing.assert_array_equal(getattr(kept.result, name), want[name], name)
    np.testing.assert_array_equal(kept.result.matrices["without_gsr"].r, want["matrix"])


def test_not_restricted_is_as_without_a_mask(ready):
    """E1: off gives the same as a run without a mask, bit for bit, and is said and recorded."""
    model, _ = ready(mask=True, atlas=True, smooth_on=True, smooth_mm=0.6)
    off = again(model, restrict_to_mask=False)
    assert not off.masked and off.result.record["voxels_used"]["from"] != "brain mask of step 1"
    assert off.result.settings.restrict_to_mask is False
    assert off.result.record["settings"]["restrict_to_mask"] is False
    assert ("Not restricted to the mask: %d voxels with signal" % off.voxels) in model.rest_lines()
    assert model._loaded.steps.get(model.key, "rest")["result"]["voxels"] == off.voxels
    assert model.reset("rest") == ""
    assert "Not restricted to the mask: voxels with signal" in model.rest_lines()
    master, model._loaded.master = model._loaded.master, None  # as when there is no mask
    try:
        none = again(model, restrict_to_mask=True)
        assert not none.masked and "No brain mask: " in model.rest_lines()
    finally:
        model._loaded.master = master
    before, after = numbers(off), numbers(none)
    assert set(before) == set(after)
    for name, values in before.items():
        np.testing.assert_array_equal(values, after[name], name)


@pytest.mark.parametrize("neighbors", [7, 19, 27])
def test_the_neighbors_of_reho(ready, neighbors):
    """E2: the choice of the window is the setting reho_neighbors of the analysis."""
    model, _ = ready()
    assert model.rest_options()["reho_neighbors"] == [(7, "7"), (19, "19"), (27, "27")]
    kept = again(model, reho_neighbors=neighbors)
    assert kept.result.settings.reho_neighbors == neighbors
    assert kept.result.record["settings"]["reho_neighbors"] == neighbors
    want = by_modules(model, kept, neighbors)["reho"]
    np.testing.assert_array_equal(kept.result.reho, want)
    if neighbors != 27:
        assert not np.array_equal(want, by_modules(model, kept)["reho"], equal_nan=True)
    assert model.set_rest_field("reho_neighbors", 7)  # locked: it says why not
    assert model.rest_fields()["reho_neighbors"] == neighbors
    assert model.reset("rest") == ""
    with pytest.raises(ValueError, match="not one of the choices"):
        model.set_rest_field("reho_neighbors", 9)


@pytest.mark.parametrize("name, value", [("restrict_to_mask", False), ("reho_neighbors", 7)])
def test_a_changed_choice_of_rest_marks_later_steps(ready, name, value):
    """G5: what was saved of the maps needs a new run after another choice."""
    model, _ = ready(mask=True)
    run(model)
    session = model.session
    session.finish(session.start("output"))
    assert session.state("output") == "done"
    again(model, **{name: value})
    assert session.state("seed") == "done" and session.state("output") == "run again"


def test_the_fields_of_rest_settings_keep_their_places():
    s = analysis.RestSettings((), True, "correlation", None, True, True, True, 19, 0.6,
                              None, None, 3, 100, False)
    assert (s.reho_neighbors, s.reho_smooth_mm, s.seed, s.surrogates, s.both) == (
        19, 0.6, 3, 100, False)
    assert s.restrict_to_mask is True


def test_the_settings_of_the_choices_are_checked():
    with pytest.raises(ValueError, match="7, 19 or 27"):
        analysis.RestSettings(reho_neighbors=9)
    with pytest.raises(ValueError, match="restrict_to_mask"):
        analysis.RestSettings(restrict_to_mask="no")


# -- what is computed ---------------------------------------------------------------


def test_the_ticks_at_the_start(ready, tmp_path):
    """C1: the matrix is ticked when there is an atlas, the specificity is not."""
    names = ("seed_map", "alff", "falff", "reho", "region_matrix", "specificity")
    model, _ = ready(mask=True)
    assert [model._rest_ticked()[n] for n in names] == [True, True, True, True, False, False]
    add_atlas(model, tmp_path)
    prepare(model)
    assert [model.rest_fields()[n] for n in names] == [True, True, True, True, True, False]
    kept = run(model)
    assert kept.result.matrices and kept.result.specificity is None
    assert model.rest_specificity() is None and "Not made" not in model.rest_lines()
    assert kept.result.reasons["specificity"] == "not ticked in step 4"


def test_what_is_not_ticked_is_not_computed(ready, monkeypatch):
    """C8: no map, no matrix, no specificity; the seed map is the only map on offer."""
    for name in ("alff", "falff", "reho_map"):
        monkeypatch.setattr(analysis._metrics, name, None)
    monkeypatch.setattr(analysis._rest, "matrix", None)
    model, _ = ready(mask=True, atlas=True)
    kept = again(model, alff=False, falff=False, reho=False, region_matrix=False)
    result = kept.result
    assert result.alff is None and result.falff is None and result.reho is None
    assert not result.matrices and result.specificity is None and kept.seed is not None
    assert model.rest_matrix() is None and model.matrix_line() == ""
    assert model.rest_specificity() is None and "Not made" not in model.rest_lines()
    assert [v for v, _t in model.rest_options()["map"]] == ["seed"]


def test_the_specificity_without_the_matrix(paired, ready):
    """C8: the specificity needs no region matrix to be ticked; none is shown or kept."""
    model, _ = ready(mask=True, atlas=True)
    kept = again(model, specificity=True, region_matrix=False)
    assert kept.result.specificity is not None and model.rest_specificity()["rows"]
    assert not kept.result.matrices and model.rest_matrix() is None
    assert all("matrix" not in kept.result.record["modules"][v]
               for v in ("without_gsr", "with_gsr"))


def test_without_a_seed_map(ready):
    """C6, C8: no seed map is made or offered; the first map there is is shown."""
    model, api = ready()
    assert model.set_rest_field("seed_map", False) == ""
    assert [v for v, _t in model.rest_options()["map"]] == ["alff", "falff", "reho"]
    kept = run(model)
    assert kept.seed is None and model.rest_fields()["map"] == "alff"
    assert [v["name"] for v in maps(api)] == ["ALFF"]
    point(api, OTHER)
    settle(model)
    assert kept.seed is None and "seed map" not in model.rest_lines().lower()


def test_nothing_ticked_does_not_run(ready):
    model, _ = ready()
    for name in ("seed_map", "alff", "falff", "reho"):
        assert model.set_rest_field(name, False) == ""
    assert model.rest_nothing() == "Tick what to compute"
    assert model.rest_options()["map"] == [] and model.rest_fields()["map"] == ""
    model.run_rest()
    model.wait(60)
    assert model.message4 == "Tick what to compute" and model.rest_result() is None


def test_a_band_the_run_cannot_hold(ready, monkeypatch):
    """C7: the others are made; one line says which were not, and why."""
    def cannot(base, settings):
        raise ValueError("band: no frequency")

    monkeypatch.setattr(analysis, "_band", cannot)
    model, api = ready(mask=True, atlas=True)
    model.set_rest_view("alff")
    kept = run(model)
    assert kept.result.alff is None and kept.result.falff is None
    assert kept.result.reho is not None and kept.result.matrices and kept.seed is not None
    (line,) = [t for t in model.rest_lines().split("\n") if t.startswith("Not made: ")]
    assert line.startswith("Not made: ALFF, fALFF (no frequency in the band ")
    assert line.endswith(" Hz with TR 2 s and %d volumes)." % N)
    assert [v for v, _t in model.rest_options()["map"]] == ["seed", "reho"]
    assert model.rest_fields()["map"] == "seed" and len(maps(api)) == 1
    used = model._loaded.master.mask > 0
    with pytest.raises(ValueError, match="no frequency"):  # without keep_going it raises
        analysis.run_rest(by_hand(model, used), made.AFFINE, used)


# -- the specificity ----------------------------------------------------------------

PAIRED = {1: "S1 left", 2: "S1 right", 3: "RSC left", 4: "RSC right", 5: "V1 left", 6: "V1 right"}
ALLEN = {1: "SSp-ul-L", 2: "SSp-ul-R", 3: "RSPd-L", 4: "RSPd-R", 5: "VISp-L", 6: "VISp-R"}
SUFFIX = {1: "S1_L", 2: "S1_R", 3: "RSC_L", 4: "RSC_R", 5: "V1_L", 6: "V1_R"}
PROPOSED = {"pair_a": "S1 left", "pair_b": "S1 right", "against": "RSC left\nRSC right"}


def paired_labels():
    out = np.zeros(made.SHAPE, dtype=np.int16)
    for label, where in ((1, BOX_1), (2, BOX_2), (3, BOX_3)):
        out[where] = label
    out[7:9, 13:15, 3:5], out[8:10, 5:7, 3:5], out[13:15, 5:7, 3:5] = 4, 5, 6
    return out


@pytest.fixture
def paired(monkeypatch):
    """The atlas has S1, RSC and V1 on both sides."""
    monkeypatch.setitem(globals(), "atlas_labels", paired_labels)
    monkeypatch.setattr(add_atlas, "__defaults__", (PAIRED,))


def pair_of(fields):
    return {name: fields[name] for name in PROPOSED}


def close(one, other):
    """The same numbers and texts; the window reads its series with 16 bit a voxel."""
    if isinstance(other, dict):
        assert set(one) == set(other)
        for name in other:
            close(one[name], other[name])
    elif isinstance(other, (list, tuple)):
        assert len(one) == len(other)
        for a, b in zip(one, other):
            close(a, b)
    elif isinstance(other, float):
        assert one == pytest.approx(other, rel=0.01, abs=0.01)
    else:
        assert one == other


def as_by_hand(found, hand):
    """The numbers of the window are those of ``run_rest`` called by hand."""
    result = hand.specificity
    beside = dict(hand.record["modules"]["specificity"])["chosen_left_right"]
    close(found["record"], dict(result.record(), chosen_left_right=beside))
    assert (found["claim"], found["reason"]) == (result.claim, result.reason)
    for side, variant, one in (("keep", "without_gsr", result.without_gsr),
                               ("out", "with_gsr", result.with_gsr)):
        pair, mine = one.pair, found[side]
        for name, value in (("r_connected", pair.connected["r"]),
                            ("r_unconnected", pair.unconnected["r"]),
                            ("n_eff_connected", pair.connected["n_eff"]), ("s", pair.s),
                            ("s_interval", pair.interval), ("s_chance", pair.chance),
                            ("matched", pair.s_matched),
                            ("matched_interval", pair.matched_interval)):
            if value is not None and np.isfinite(value).all():
                assert mine[name] == pytest.approx(value, rel=0.01, abs=0.01), (side, name)
            else:
                assert mine[name] is None, (side, name)
        rows = [((p["left"], p["right"]), p["r"], p["reason"]) for p in beside["variants"][variant]]
        rows += [((p["name"],), None, p["reason"]) for p in beside["without_other_side"]]
        close([(p["names"], p[side], p["reason"]) for p in found["left_right"]], rows)


def check_panel(shown, found, sides):
    """T5: the four rows of the results panel, each for both choices of the global signal."""
    others = found["unconnected"]

    def number(value):
        return "not computed" if value is None else "%.2f" % value

    assert shown["lines"] == [] and [row[0] for row in shown["rows"]] == [
        "Left and right" if sides else "Connected pair",
        "With " + others[0] + (" + %d" % (len(others) - 1) if others[1:] else ""),
        "S [95 %]", "Result"]
    for at, side in enumerate(("keep", "out"), 1):
        one, texts = found[side], [row[at] for row in shown["rows"]]
        assert texts[:2] == [number(one["r_connected"]), number(one["r_unconnected"])]
        assert texts[2] == number(one["s"]) + (
            " [%.2f, %.2f]" % tuple(one["s_interval"]) if one["s_interval"] else "")
        assert texts[3] == ("specific" if found["claim"] else "not shown")


def test_the_four_rows_say_what_is_there():
    """T5: a claim, a pair that is not one region on both sides, a side that was not run."""
    side = {"r_connected": 0.9, "r_unconnected": None, "s": 1.234, "s_interval": [0.5, 2.0]}
    found = {"connected": ("S1 left", "M1 left"), "unconnected": ("V1 left", "V1 right", "RSC left"),
             "left_right": [{"names": ("V1 left", "V1 right")}], "claim": "specific",
             "keep": side, "out": None}
    assert window_model_rest.specificity_panel(found) == [
        ("Connected pair", "0.90", "not run"), ("With V1 left + 2", "not computed", "not run"),
        ("S [95 %]", "1.23 [0.50, 2.00]", "not run"), ("Result", "specific", "not run")]
    found.update(connected=("V1 right", "V1 left"), out=side, claim=None)
    check_panel({"rows": window_model_rest.specificity_panel(found), "lines": []}, found, True)


@pytest.mark.parametrize("names", [PAIRED, ALLEN, SUFFIX])
def test_the_specificity_is_that_of_run_rest(ready, monkeypatch, names):
    """S1, S2, S5, case 1: the proposed pair and one chosen by name, against a call by hand."""
    from brkraw_fmri import specificity

    monkeypatch.setitem(globals(), "atlas_labels", paired_labels)
    monkeypatch.setattr(add_atlas, "__defaults__", (names,))
    model, _ = ready(mask=True, atlas=True)
    assert pair_of(model.rest_fields()) == {
        "pair_a": names[1], "pair_b": names[2], "against": names[3] + "\n" + names[4]}
    assert model.specificity_needs() == ""
    assert model.set_rest_field("specificity", True) == ""
    options = model.rest_options()
    assert [text for _v, text in options["pair_a"]] == [""] + list(names.values())
    assert [text for _v, text in options["against"][:3]] == [
        "", names[3] + ", " + names[4], names[1]]
    used = model._loaded.master.mask > 0
    pre = by_hand(model, used)
    seen = []
    for chosen, connected, unconnected, pairs in (
            ({}, (names[1], names[2]), (names[3], names[4]), ((1, 2), (3, 4))),
            ({"pair_a": names[5], "pair_b": names[6], "against": names[4]},
             (names[5], names[6]), (names[4],), ((3, 4), (5, 6)))):
        kept = again(model, **chosen)
        hand = analysis.run_rest(pre, made.AFFINE, used, analysis.RestSettings(
            connected=connected, unconnected=unconnected), paired_labels(), names)
        found = window_model_rest.specificity_of(kept.result)
        assert (found["connected"], found["unconnected"]) == (connected, unconnected)
        as_by_hand(found, hand)
        assert sorted(p["names"] for p in found["left_right"]) == sorted(
            (names[i], names[j]) for i, j in pairs)
        assert set(found["tsnr"]) == set(connected + unconnected)
        check_panel(model.rest_specificity(), found, len(set(connected)) == 2)
        # all rows and the reason, as the PDF has them
        shown = {"rows": window_model_rest.specificity_rows(found),
                 "lines": window_model_rest.specificity_lines(found)}
        rows = {name: (kept_text, out) for name, kept_text, out in shown["rows"]}
        matrix = model.rest_matrix()
        for at, side in enumerate(("keep", "out")):
            one = found[side]
            assert rows["r of %s and %s" % connected][at] == "%.2f" % one["r_connected"]
            assert rows["Difference S [95 % interval]"][at] == "%.2f [%.2f, %.2f]" % (
                one["s"], *one["s_interval"])
            for i, j in pairs:
                assert rows["Left against right: %s, %s" % (names[i], names[j])][at] == (
                    "%.2f" % matrix[side][i - 1, j - 1])
        assert not any("omotopic" in text for row in shown["rows"] for text in row)
        assert len(shown["lines"]) == 2 and shown["lines"][0].startswith(
            "tSNR: %s " % connected[0])
        assert shown["lines"][1] == ("Claim: " + specificity.CLAIM if hand.specificity.claim
                                     else "Claim: none; %s" % hand.specificity.reason)
        seen.append(found["keep"]["s"])
    assert seen[0] > 1.0 > 0.6 > abs(seen[1])  # S1 shares its signal, V1 has none of its own
    assert found["claim"] is None


def test_the_specificity_needs_an_atlas_and_a_pair(paired, ready, tmp_path):
    """S1, cases 3 and 5: one requirement line; a region is chosen once; no choice computes none."""
    model, _ = ready(mask=True)
    empty = dict.fromkeys(PROPOSED, "")
    assert model.specificity_needs() == "Requires: atlas (step 1)"
    assert pair_of(model.rest_fields()) == empty
    assert all(model.rest_options()[name] == [] for name in PROPOSED)
    assert run(model).result.specificity is None and model.rest_specificity() is None

    add_atlas(model, tmp_path)
    prepare(model)
    assert model.set_rest_field("specificity", True) == ""
    assert pair_of(model.rest_fields()) == PROPOSED
    for name, value in (("pair_b", "S1 left"), ("against", "S1 right"), ("pair_a", "RSC right")):
        assert model.set_rest_field(name, value) == "Region chosen twice"
        assert pair_of(model.rest_fields()) == PROPOSED
    assert model.set_rest_field("against", "") == ""
    assert model.specificity_needs() == "Requires: choose the regions"
    assert run(model).result.specificity is None
    (line,) = model.rest_specificity()["lines"]
    assert line.startswith("Specificity: not computed: ") and not model.rest_specificity()["rows"]


def test_names_without_a_usual_pair(ready):
    """Case 2"""
    model, _ = ready(mask=True, atlas=True)
    assert pair_of(model.rest_fields()) == dict.fromkeys(PROPOSED, "")
    assert model.specificity_needs() == "Requires: choose the regions"
    for name, value in (("pair_a", "one"), ("pair_b", "two"), ("against", "three")):
        assert model.specificity_needs() and model.set_rest_field(name, value) == ""
    assert model.specificity_needs() == ""
    assert model.set_rest_field("specificity", True) == ""
    found = window_model_rest.specificity_of(run(model).result)
    assert found["connected"] == ("one", "two") and found["unconnected"] == ("three",)
    used = model._loaded.master.mask > 0
    as_by_hand(found, analysis.run_rest(
        by_hand(model, used), made.AFFINE, used, analysis.RestSettings(
            connected=("one", "two"), unconnected=("three",)), atlas_labels(), NAMES))
    # two more regions as strong in the global signal are not there: no claim, and it says so
    assert found["claim"] is None
    assert "Claim: none; cannot be judged" in window_model_rest.specificity_lines(found)[-1]
    check_panel(model.rest_specificity(), found, False)


@pytest.mark.parametrize("name, reason", [
    ("PAG", "no region of the same name on the other side in the atlas"),
    ("RSC right", "no value: one side has no voxel with a signal on this scan")])
def test_a_region_without_the_other_side(ready, monkeypatch, name, reason):
    """Case 4: a dash and the reason; not in the atlas, and in it without a voxel on this scan."""
    def cut():
        out = paired_labels()
        out[out == 4] = 0
        out[0, 0, 0] = 4  # outside the brain
        return out

    monkeypatch.setitem(globals(), "atlas_labels", cut)
    monkeypatch.setattr(add_atlas, "__defaults__", ({**PAIRED, 4: name},))
    model, _ = ready(mask=True, atlas=True)
    found = again(model, specificity=True, against="RSC left")
    one = window_model_rest.specificity_of(found.result)
    check_panel(model.rest_specificity(), one, True)
    shown = {"rows": window_model_rest.specificity_rows(one),
             "lines": window_model_rest.specificity_lines(one)}
    rows = {row[0]: row[1:] for row in shown["rows"]}
    alone = "RSC left" if name == "PAG" else "RSC left, RSC right"
    assert rows["Left against right: " + alone] == ("-", "-")
    assert shown["lines"][0] == "%s: %s" % (alone, reason) and len(shown["lines"]) == 3
    for at, side in enumerate(("keep", "out")):
        assert rows["Left against right: S1 left, S1 right"][at] == rows[
            "r of S1 left and S1 right"][at] == "%.2f" % one[side]["r_connected"]


def test_another_atlas_regions_or_preprocessing(paired, ready, monkeypatch, tmp_path):
    """Case 9; a region chosen by hand is never the one with the same label of another atlas."""
    model, _ = ready(mask=True, atlas=True)
    first = again(model, specificity=True, against="V1 left")
    assert model.rest_specificity()["rows"]
    assert "Reset" in model.set_rest_field("against", "V1 right")  # locked: the result stays
    assert model.rest_result() is first and model.rest_fields()["against"] == "V1 left"
    assert model.reset("rest") == ""
    assert model.rest_specificity() is None and model.set_rest_field("against", "V1 right") == ""
    run(model)
    assert model.rest_specificity()["rows"]
    assert model.reset("preprocess") == "" and model.rest_specificity() is None
    prepare(model)
    run(model)
    assert model.rest_specificity()["rows"]
    turned = {1: "V1 left", 2: "V1 right", 3: "S1 left", 4: "S1 right", 5: "RSC left", 6: "RSC right"}
    add_atlas(model, tmp_path, turned)
    assert model.rest_specificity() is None
    prepare(model)
    assert pair_of(model.rest_fields()) == dict(PROPOSED, against="V1 right")
    add_atlas(model, tmp_path, {n: v.replace("V1", "M1") for n, v in turned.items()})
    prepare(model)
    assert pair_of(model.rest_fields()) == PROPOSED


# -- with Tk -----------------------------------------------------------------------

def _display():
    if tk is None:
        return False
    try:
        tk.Tk().destroy()
    except tk.TclError:
        return False
    return True


def until(root, condition, what):
    end = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < end, what()
        root.update()
        time.sleep(0.02)


if tk is not None:
    needs_display = pytest.mark.skipif(not _display(), reason="no display")

    @needs_display
    @pytest.mark.parametrize("scaling", [96.0 / 72.0, 2 * 96.0 / 72.0])
    def test_more_options_of_rest_in_the_window(data, steps_window, scaling):  # noqa: F811
        """G4: under "More options", nothing cut at 100 and 200 %, the panel not wider."""
        root, view, api = steps_window(scaling)
        model = view.model
        point(api, SEED, emit=False)
        prepare(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        body = view.parts["four"]["body"]
        usual = view.names_width + view.rest_choices["map"].box.winfo_reqwidth() + view.px(8)
        assert view.rest_more_button.cget("text") == "\u25b8 More options"
        assert not view.rest_more.winfo_ismapped()
        view.rest_more_button.invoke()
        finish(root, view)
        check_layout(view, body)
        assert view.rest_more.winfo_reqwidth() <= usual
        assert view.rest_more_button.cget("text") == "\u25be More options"
        assert view.rest_restrict_var.get() and view.rest_neighbors.box.get() == "27"
        view.rest_restrict.invoke()
        view.rest_neighbors.box.current(0)
        view.rest_neighbors.box.event_generate("<<ComboboxSelected>>")
        finish(root, view)
        fields = model.rest_fields()
        assert (fields["restrict_to_mask"], fields["reho_neighbors"]) == (False, 7)
        view.rest_checks["reho"].invoke()
        finish(root, view)
        assert not view.rest_neighbors.box.winfo_ismapped()
        root.destroy()

    @needs_display
    def test_the_step_in_the_window(data, steps_window, monkeypatch, tmp_path):  # noqa: F811
        pytest.importorskip("matplotlib")
        root, view, api = steps_window()
        model = view.model
        open_part(root, view, "four")
        assert view.parts["four"]["closed"].cget("text") == "Requires: 2 Preprocess"
        assert not view.rest_form.winfo_ismapped() and not view.glm_form.winfo_ismapped()
        made.with_mask(model)
        add_atlas(model, tmp_path)
        point(api, SEED, emit=False)
        prepare(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        assert view.rest_form.winfo_ismapped() and not view.glm_missing.winfo_ismapped()
        assert not view.glm_form.winfo_ismapped()
        field, looks = view.rest_radius, view.rest_choices["map"].box
        gray = [field.entry, view.rest_run, view.rest_choices["seed"].box,
                view.rest_choices["signal"].box] + list(view.rest_checks.values())
        assert field.var.get() == "0.75" and all(w.instate(["!disabled"]) for w in gray)
        field.var.set("x")
        view.rest_run.invoke()  # not with a radius that is not taken
        root.update()
        assert "Radius: 0 mm or more" in view.rest_text.cget("text") and not model.step_busy
        asked = []
        monkeypatch.setattr(window.messagebox, "askokcancel",
                            lambda title, text, **k: asked.append(text) or len(asked) > 1)
        for typed, voxels in (("0", "radius 0 mm, 1 voxel,"), ("", "radius 0.75 mm, 19 voxels,")):
            field.var.set(typed)
            view.rest_run.invoke()
            until(root, lambda: voxels in view.rest_text.cget("text"),
                  lambda: view.rest_text.cget("text"))
            finish(root, view)
            assert view.parts["four"]["word"].cget("text") == "done" and len(maps(api)) == 1
            # K2: a locked step looks locked, what only looks stays active
            assert all(w.instate(["disabled"]) for w in gray) and looks.instate(["!disabled"])
            if typed:
                press(root, view, "four", "reset")
                assert len(maps(api)) == 1 and "4  Connectivity" in asked[0]  # said no
                press(root, view, "four", "reset")
                assert not maps(api) and all(w.instate(["!disabled"]) for w in gray)
        assert field.var.get() == "0.75" and "or more" not in view.rest_text.cget("text")
        assert "Seed map: voxel 7, 9, 3" in view.rest_text.cget("text")
        for widget in [w for w in view.rest_form.winfo_children() if w.winfo_ismapped()]:
            assert widget.winfo_reqwidth() <= widget.winfo_width()
        point(api, OTHER)
        assert "is being computed" in view.rest_text.cget("text")
        until(root, lambda: "voxel 11, 14, 3" in view.rest_text.cget("text"),
              lambda: view.rest_text.cget("text"))
        assert len(maps(api)) == 1
        # the matrix, and a click on the cell of "one" and "three" in the lower picture
        lower = view.curves_canvas.figure.axes[1]
        assert np.allclose(lower.images[0].get_array(), model.rest_matrix()["out"])
        x, y = lower.transData.transform((2, 0))
        height = view.curves_canvas.figure.bbox.height
        view.curves_canvas.get_tk_widget().event_generate("<Button-1>", x=int(x), y=int(height - y))
        root.update()
        assert view.curves_text.cget("text").startswith("one, three: r ")
        box = view.rest_choices["map"].box
        box.current(3)
        box.event_generate("<<ComboboxSelected>>")
        root.update()
        assert [v["name"] for v in maps(api)] == ["ReHo"]
        press(root, view, "four", "reset")
        assert not maps(api) and view.curves_frame is None and model.can_show()
        root.destroy()
        assert view.closed and not maps(api)

    @needs_display
    def test_the_specificity_in_the_window(paired, data, steps_window, monkeypatch,  # noqa: F811
                                           tmp_path):
        """S1, S2: the lists, and the table above the matrix as long as the result is there."""
        pytest.importorskip("matplotlib")
        monkeypatch.setattr(window.messagebox, "askokcancel", lambda *args, **more: True)
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        prepare(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        boxes = [view.rest_choices[name].box for name in PROPOSED]
        for label in (view.matrix_need, view.specificity_need):
            assert label.winfo_ismapped() and label.cget("text") == "Requires: atlas (step 1)"
        assert view.seed_need.cget("text") == "In a region: Requires: atlas (step 1)"
        for name in ("region_matrix", "specificity"):
            assert view.rest_checks[name].instate(["disabled"]), name
            assert not view.rest_vars[name].get(), name
        assert not any(box.winfo_ismapped() for box in boxes)
        assert "Requires" not in view.rest_text.cget("text")
        add_atlas(model, tmp_path)
        prepare(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        assert view.rest_vars["region_matrix"].get() and not view.rest_vars["specificity"].get()
        assert not view.matrix_need.winfo_ismapped() and not view.seed_need.winfo_ismapped()
        assert not any(box.winfo_ismapped() for box in boxes)
        view.rest_checks["specificity"].invoke()
        finish(root, view)
        assert all(box.winfo_ismapped() for box in boxes)
        check_layout(view, view.parts["four"]["body"])
        assert [box.get() for box in boxes] == ["S1 left", "S1 right", "RSC left, RSC right"]
        assert all(box.instate(["!disabled"]) for box in boxes)
        assert not view.pair_need.winfo_ismapped() and view.pair_table is None
        view.rest_run.invoke()
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        finish(root, view)
        found = model.rest_specificity()
        cells = [w.cget("text") for w in view.pair_table.winfo_children()]
        assert cells == ["Specificity", "global signal kept", "taken out"] + [
            text for row in found["rows"] for text in row] + found["lines"]
        assert view.pair_table.winfo_ismapped() and all(b.instate(["disabled"]) for b in boxes)
        for widget in view.pair_table.winfo_children():
            assert widget.winfo_reqwidth() <= widget.winfo_width(), widget.cget("text")
        # T5: the matrix has at least half of the panel, and nothing of its picture is covered or cut
        assert len(found["rows"]) == 4 and found["lines"] == []
        picture = view.curves_picture  # with its scroll bar and its button
        assert picture.winfo_height() >= view.panel.winfo_height() / 2.0, (
            picture.winfo_height(), view.panel.winfo_height())
        assert picture.winfo_y() + picture.winfo_height() <= view.curves_frame.winfo_height()
        figure = view.curves_canvas.figure
        view.curves_canvas.draw()
        size, pen = figure.bbox, view.curves_canvas.get_renderer()
        upper, lower, bar = figure.axes
        boxes = [text.get_window_extent(pen) for text in (upper.title, lower.title, bar.yaxis.label)]
        boxes += [axes.get_window_extent(pen) for axes in (upper, lower)]
        boxes += [label.get_window_extent(pen) for label in bar.get_yticklabels()
                  if 0 <= label.get_window_extent(pen).y0 <= size.height]
        for number, one in enumerate(boxes):
            assert one.x0 >= 0 and one.y0 >= 0 and one.x1 <= size.width and one.y1 <= size.height, (
                number, one, size)
            for other in boxes[number + 1:]:
                assert not one.overlaps(other), (number, one, other)
        # L3: in a narrower window the panel gives way, and the picture is drawn at its width
        wide, port = view.panel.winfo_width(), view.curves_picture.port
        drawn_at = view.curves_canvas.get_tk_widget().winfo_width()
        root.geometry("%dx%d" % (root.winfo_width() - (wide - view.px(320)), root.winfo_height()))
        for _ in range(5):
            root.update()
        assert view.panel.winfo_width() == view.px(320)
        widget = view.curves_canvas.get_tk_widget()
        assert widget.winfo_width() == port.winfo_width() < drawn_at
        assert abs(figure.bbox.width - widget.winfo_width()) <= 2
        press(root, view, "four", "reset")
        assert view.pair_table is None and view.curves_frame is None

    ODD = 7.123456789  # s, a TR whose text is rounded, and so is the band made from it
    BLOCKS = [{"onset": 100 / 3 + 97.7 * i, "duration": 20 / 3, "trial_type": "a"}
              for i in range(8)]

    def leave_the_fields(root, view):
        """What Return and the loss of the focus do, in every entry, nothing typed."""
        for field in [view.tr_field, view.left_field, view.glm_p, view.rest_radius] + list(
                view.step2_fields.values()):
            field.commit()
            assert not field.error
        finish(root, view)

    @needs_display
    @pytest.mark.parametrize("mode", ["rest", "task"])
    def test_a_default_that_was_only_shown_is_exact(data, steps_window, monkeypatch,  # noqa: F811
                                                    mode):
        """C10: every field of every step shown and left; analysis gets its own defaults."""
        with_grid(monkeypatch, *GRIDS[0])
        monkeypatch.setattr(made.StepsAPI.__init__, "__defaults__", (12, ODD))
        used = {}

        def spy(module, name, at):
            real = getattr(module, name)

            def call(*args, **kwargs):
                if name != "preprocess_files" or "keep_unsmoothed" in kwargs:  # not the estimate
                    used[name] = args[at]
                return real(*args, **kwargs)

            monkeypatch.setattr(module, name, call)

        for module, name, at in ((steps, "preprocess_files", 2), (analysis, "run_rest", 3),
                                 (analysis, "run_task", 3), (analysis, "seed_map", 3)):
            spy(module, name, at)
        root, view, api = steps_window()
        model = view.model
        point(api, SEED, emit=False)
        model.set_mode(mode)
        if mode == "task":
            assert model.set_events(BLOCKS, model.key) == ""
        finish(root, view)
        assert view.tr_field.var.get() == "7.12346 s"
        leave_the_fields(root, view)
        made.go(model, "preprocess")
        if model.open_part != "preprocess":
            open_part(root, view, "preprocess")
        before = model.fields()
        leave_the_fields(root, view)
        assert model.fields() == before and not model._vals().get("pre")
        assert model.session.value("tr") == ODD
        cycle = window_model.longest_cycle(BLOCKS) if mode == "task" else None
        hand = steps.defaults(mode, ODD, N, cycle=cycle)
        rounded = "low" if mode == "task" else "high"
        shown = float(view.step2_fields[rounded].var.get())
        assert shown != getattr(hand, rounded)
        assert shown == pytest.approx(getattr(hand, rounded), rel=1e-5)
        view.run_button.invoke()
        model.wait(120)
        finish(root, view)
        assert model.can_show(), model.message2
        assert used["preprocess_files"].as_dict() == hand.as_dict()
        made.go(model, "glm" if mode == "task" else "rest")
        if model.open_part != "four":
            open_part(root, view, "four")
        leave_the_fields(root, view)
        if mode == "task":
            view.glm_run.invoke()
            model.wait(120)
            assert used["run_task"].as_dict() == analysis.TaskSettings(
                contrasts=model.glm_comparisons()).as_dict()
            return
        view.rest_run.invoke()
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        leave_the_fields(root, view)
        kept = model.rest_result()
        # no atlas, no matrix: "both" is not a field
        assert used["run_rest"].as_dict() == dict(analysis.RestSettings().as_dict(), both=False)
        assert model.rest_fields()["radius"] == 0.703125
        want = counted(kept.mask, SEED, GRIDS[0][0])
        assert np.array_equal(used["seed_map"], want)
        # typed, it is the typed number: the voxels three steps away are outside
        assert model.reset("rest") == ""
        view.rest_radius.var.set("0.7031")
        view.rest_run.invoke()
        assert model.rest_fields()["radius"] == 0.7031
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        kept = model.rest_result()
        assert kept.seed.place[3] == 0.7031 and kept.seed.voxels < want.sum()
        assert model.reset("rest") == ""
        view.rest_radius.var.set("")
        view.rest_radius.commit()
        assert model.rest_fields()["radius"] == 0.703125

    @pytest.fixture
    def long_scan(data, monkeypatch):
        import test_window_gui

        monkeypatch.setattr(made, "series", own_signals)
        monkeypatch.setattr(test_window_gui, "series", own_signals)
        monkeypatch.setattr(test_window_gui, "VOLUMES", N)
        monkeypatch.setattr(test_window_gui, "AFFINE", made.AFFINE)

    @needs_display
    def test_the_map_in_the_real_viewer(long_scan, viewer):  # noqa: F811
        root, model, api = viewer
        assert model.set_tr("2", model.key) == ""
        prepare(model)

        def stored(at):
            """The voxel of the scan as stored at an index of the viewer."""
            shown = np.linalg.inv(made.SPACES[model._space()]) @ api.layers.get_image()[1]
            return np.rint(np.linalg.inv(made.AFFINE) @ shown @ np.append(at, 1.0))[:3].astype(int)

        def layers():
            return [li for li in api.layers.list_layers() if li.name.startswith(("Seed", "ReHo"))]

        def turned(data):
            return window_model._canonical(data, made.SPACES[model._space()] @ made.AFFINE)[0]

        for space in [model._space()] + sorted(set(made.SPACES) - {model._space()}):
            api.view.space = space
            for _ in range(5):
                root.update()
            model.wait()
            model.sync()
            shape = api.layers.get_image()[0].shape[:3]
            for wanted in (SEED, (8, 14, 4)):
                at = next(at for at in np.ndindex(*shape) if tuple(stored(at)) == wanted)
                api.view.crosshair = at
                if model.rest_result() is None:
                    run(model)
                settle(model)
                (layer,) = layers()
                assert layer.name.startswith("Seed map: voxel %d, %d, %d, radius 0.75 mm" % at)
                assert layer.window == (0.1, 1.0)
                the_map_of(model, wanted, USUAL, api.layers.get_overlay_array(layer.id), turned)
        model.set_rest_view("reho")
        assert [li.name for li in layers()] == ["ReHo"]
        model.show_result()
        assert api.derived_name == "Preprocessed" and len(layers()) == 1
        model.close_result()
        assert len(layers()) == 1
        assert model.reset("rest") == "" and not layers()


# -- the height of the matrices and saving a picture ---------------------------

def named(count):
    r = np.eye(count)
    return {"names": ["Region %02d left" % i for i in range(count)], "keep": r, "out": r,
            "limit": 1.0, "regions": count}


def matrices(count, dpi):
    """The figure of the panel for ``count`` regions, as high as it says it has to be."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from brkraw_fmri import window_picture, window_rest

    figure = Figure(figsize=(478 / 96.0, 420 / 96.0), dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    window_picture.plain(figure)
    window_rest.RestBodies._draw_matrix(SimpleNamespace(), figure, named(count))
    figure.set_figheight(max(figure.fmri_need / 72.0, 420 / 96.0))
    figure.fmri_layout()
    canvas.draw()
    return figure, canvas.get_renderer()


@pytest.mark.parametrize("dpi", [96, 192])
@pytest.mark.parametrize("count", [24, 30])
def test_no_name_of_a_region_covers_the_next(count, dpi):
    pytest.importorskip("matplotlib")
    figure, pen = matrices(count, dpi)
    for axes in figure.axes[:2]:
        boxes = [label.get_window_extent(pen) for label in axes.get_yticklabels()]
        assert len(boxes) == count
        for one, other in zip(boxes, boxes[1:]):
            assert not one.overlaps(other), (one, other)


def test_names_beside_the_matrix_keep_both_ends_and_differ():
    pytest.importorskip("matplotlib")
    from io import BytesIO

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    from brkraw_fmri import window_picture, window_rest

    names = ["Primary somatosensory cortex left", "Primary somatosensory cortex right",
             "Primary somatosensory cortex barrel field of the left",
             "Primary somatosensory cortex trunk region of the left"]
    names += ["Region %02d left" % i for i in range(20)]
    r = np.eye(len(names))
    data = {"names": names, "keep": r, "out": r, "limit": 1.0, "regions": len(names)}
    seen = []

    def check(figure, narrow=False):
        pen = figure.canvas.get_renderer()
        for axes in figure.axes[:2]:
            labels = axes.get_yticklabels()
            texts = [label.get_text() for label in labels]
            assert len(texts) == len(names) == len(set(texts)), texts
            assert texts[0].endswith("left") and texts[1].endswith("right"), texts[:2]
            assert texts[0].startswith("Pri"), texts[0]
            assert not narrow or "..." in texts[0], texts[0]
            for text, full in zip(texts, names):
                if text != full:  # cut: both ends of the name are kept, a number may follow
                    head, dots, tail = re.sub(r" \(\d+\)$", "", text).partition("...")
                    assert head and dots and tail, text
                    assert full.startswith(head) and full.endswith(tail), (text, full)
            for label in labels:
                box = label.get_window_extent(pen)
                assert box.x0 >= 0.0 and box.y0 >= 0.0, label.get_text()
                assert box.x1 <= figure.bbox.width, label.get_text()
                assert box.y1 <= figure.bbox.height, label.get_text()
            seen.append(texts[0])

    # the panel on the screen, as wide as it is and wider, then saved pictures
    for width, dpi in ((478, 96), (956, 192), (900, 96)):
        figure = Figure(figsize=(width / float(dpi), 420 / float(dpi)), dpi=dpi)
        canvas = FigureCanvasAgg(figure)
        window_picture.plain(figure)
        window_rest.RestBodies._draw_matrix(SimpleNamespace(), figure, data)
        figure.set_figheight(max(figure.fmri_need / 72.0, 420.0 / dpi))
        figure.fmri_layout()
        canvas.draw()
        check(figure, narrow=width == 478)
    assert len(seen[0]) > 14 and len(seen[-1]) >= len(seen[0])  # the margin is used

    def draw(figure, data):
        window_rest.RestBodies._draw_matrix(SimpleNamespace(), figure, data)
        figure.canvas.draw()
        check(figure)

    for width in ("10", "25"):
        size, _why = window_picture.wanted(width, "25", "150")
        png, why = window_picture.render(draw, data, *size)
        assert why == "" and imread(BytesIO(png), format="png").shape[1] == size[0]


def test_a_saved_picture_has_the_pixels_that_were_asked_for():
    pytest.importorskip("matplotlib")
    from io import BytesIO

    from matplotlib.image import imread

    from brkraw_fmri import window_picture, window_rest

    def draw(figure, data):
        window_rest.RestBodies._draw_matrix(SimpleNamespace(), figure, data)

    for width, height, dpi in (("12.3", "25", "300"), ("10", "22", "97"), ("8", "40", "50")):
        size, why = window_picture.wanted(width, height, dpi)
        assert why == "" and size[:2] == tuple(
            int(round(float(v) / 2.54 * float(dpi))) for v in (width, height))
        png, why = window_picture.render(draw, named(24), *size)
        assert why == "" and imread(BytesIO(png), format="png").shape[:2] == size[1::-1]
    size, _why = window_picture.wanted("12", "5", "100")
    png, why = window_picture.render(draw, named(24), *size)
    assert png is None and why.startswith("Height: ") and "cm or more" in why
    needed = why.split()[1]
    png, why = window_picture.render(draw, named(24), *window_picture.wanted("12", needed, "100")[0])
    assert png is not None and why == ""


@pytest.mark.parametrize("typed, said", [
    (("x", "10", "300"), "Width: "), (("10", "", "300"), "Height: "),
    (("10", "10", "49"), "dpi: "), (("10", "10", "1201"), "dpi: "),
    (("10", "10", "nan"), "dpi: "), (("inf", "10", "300"), "Width: "),
    (("10", "1", "300"), "Height: "), (("43", "10", "1200"), "Width: ")])
def test_a_size_that_cannot_be_saved_is_refused(typed, said):
    from brkraw_fmri import window_picture

    size, why = window_picture.wanted(*typed)
    assert size is None and why.startswith(said) and "\n" not in why


if tk is not None:
    @needs_display
    def test_a_high_matrix_scrolls_takes_clicks_and_is_saved(data, steps_window,  # noqa: F811
                                                             monkeypatch, tmp_path):
        pytest.importorskip("matplotlib")
        from brkraw_fmri import window_picture

        root, view, _api = steps_window()
        open_part(root, view, "four")
        view.toggle_results()
        finish(root, view)
        picked = []
        matrix = named(30)  # the same one at every refresh: drawn once
        monkeypatch.setattr(view.model, "rest_matrix", lambda: matrix)
        monkeypatch.setattr(view.model, "pick_pair", lambda i, j: picked.append((i, j)))
        monkeypatch.setattr(view.model, "four_panel", lambda: True)
        monkeypatch.setattr(view.model, "glm_panel", lambda: False)
        monkeypatch.setattr(view.model, "rest_specificity", lambda: None)
        monkeypatch.setattr(view.model, "matrix_line", lambda: "")
        view.model.set_mode("rest")
        finish(root, view)
        view._refresh_curves()
        root.update()
        holder, widget = view.curves_picture, view.curves_canvas.get_tk_widget()
        assert holder.bar.winfo_ismapped() and holder.button.winfo_ismapped()
        assert widget.winfo_height() > holder.port.winfo_height()
        widget.event_generate("<Button-5>")
        root.update()
        assert holder.port.yview()[0] > 0
        holder.port.yview_moveto(1.0)
        root.update()
        lower = view.curves_canvas.figure.axes[1]
        x, y = lower.transData.transform((3, 28))
        height = view.curves_canvas.figure.bbox.height
        widget.event_generate("<Button-1>", x=int(x), y=int(height - y))
        root.update()
        assert picked == [(28, 3)]
        path = tmp_path / "matrix.png"
        monkeypatch.setattr(window_picture.filedialog, "asksaveasfilename",
                            lambda **options: str(path))
        holder.button.invoke()
        dialog = view.picture_window
        dialog.save()
        assert path.read_bytes()[:4] == b"\x89PNG" and not dialog.winfo_exists()


# -- the form: what to compute, then its options ------------------------------------

FOLLOWS = "After Run, the map follows the crosshair."
SAYS = ("Checks that two regions known to be connected correlate more strongly with each "
        "other than with a third region that is not connected.")
COMPUTE = ("seed_map", "alff", "falff", "reho", "region_matrix", "specificity")


def labeled(widget, text):
    """The one label under ``widget`` that shows ``text``."""
    def walk(parent):
        for child in parent.winfo_children():
            if child.winfo_class() == "TLabel" and str(child.cget("text")) == text:
                yield child
            yield from walk(child)

    (found,) = walk(widget)
    return found


def tick(root, view, **wanted):
    """Click the ticks of "Compute" until they are as ``wanted``."""
    for name, on in wanted.items():
        if view.rest_vars[name].get() != on:
            view.rest_checks[name].invoke()
            finish(root, view)
        assert view.rest_vars[name].get() == on, name


def open_four(root, view):
    if view.model.open_part != "four":
        open_part(root, view, "four")
    finish(root, view)


if tk is not None:
    @needs_display
    def test_a_seed_at_the_crosshair_in_the_window(data, steps_window, tmp_path):  # noqa: F811
        """C3: no atlas is needed, and one line says that the map follows the crosshair."""
        pytest.importorskip("matplotlib")
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        prepare(model)
        open_four(root, view)
        tick(root, view, **dict.fromkeys(COMPUTE[1:4], False))
        assert [view.rest_vars[name].get() for name in COMPUTE] == [True] + [False] * 5
        line = labeled(view.rest_form, FOLLOWS)
        assert line.winfo_ismapped() and view.rest_run.instate(["!disabled"])
        view.rest_run.invoke()
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        finish(root, view)
        assert model.rest_result().seed is not None and line.winfo_ismapped()
        add_atlas(model, tmp_path)
        prepare(model)
        open_four(root, view)
        assert line.winfo_ismapped()
        pick(view.rest_choices["seed"], "one")
        finish(root, view)
        assert model.rest_fields()["seed"] == "region:1" and not line.winfo_ismapped()

    @needs_display
    def test_what_specificity_says_in_the_window(data, steps_window, tmp_path):  # noqa: F811
        """C5: its sentence and the names of its fields stand under the tick, and only then."""
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        add_atlas(model, tmp_path)
        prepare(model)
        open_four(root, view)
        labels = [labeled(view.rest_form, text)
                  for text in (SAYS, "Connected pair", "Not connected to them")]
        assert not view.rest_vars["specificity"].get()
        assert not any(label.winfo_ismapped() for label in labels)
        for on in (True, False):
            tick(root, view, specificity=on)
            assert [bool(label.winfo_ismapped()) for label in labels] == [on] * 3

    @needs_display
    def test_the_options_under_their_ticks_in_the_window(data, steps_window,  # noqa: F811
                                                         tmp_path):
        """C1, C2: the ticks at the start, the options under them, and the global signal below."""
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        prepare(model)
        open_four(root, view)
        usual = FmriModel(FakeApp(api)).rest_fields()  # of a new model: nothing was chosen
        maps_at_start = {name: usual[name] for name in COMPUTE[1:4]}

        def ticks():
            return {name: view.rest_vars[name].get() for name in COMPUTE}

        assert ticks() == dict(maps_at_start, seed_map=True, region_matrix=False,
                               specificity=False)
        add_atlas(model, tmp_path)
        prepare(model)
        open_four(root, view)
        assert ticks() == dict(maps_at_start, seed_map=True, region_matrix=True,
                               specificity=False)

        seed, reho = view.rest_seed_options, view.rest_reho_options
        under = {"seed_map": [seed, labeled(seed, "Seed at"), view.rest_choices["seed"].box,
                              labeled(seed, "Radius"), view.rest_radius.frame],
                 "reho": [reho, labeled(reho, "Neighbors"), view.rest_neighbors.box]}
        for name, widgets in under.items():
            for on in (True, False):
                tick(root, view, **{name: on})
                assert not view.rest_more.winfo_ismapped()  # "More options" is closed
                assert [bool(w.winfo_ismapped()) for w in widgets] == [on] * len(widgets), name

        def bottom(widget):
            return widget.winfo_rooty() + widget.winfo_height()

        tick(root, view, **dict.fromkeys(COMPUTE, True))  # every option is there
        box, note = view.rest_choices["signal"].box, view.signal_note
        title = labeled(view.rest_form, "Global signal")
        for widget in [view.rest_checks[name] for name in COMPUTE] + [
                seed, reho, view.rest_pair_options]:
            assert widget.winfo_ismapped()
            assert min(title.winfo_rooty(), box.winfo_rooty()) >= bottom(widget), widget
        for widget in (title, box, note, view.map_name):
            assert widget.winfo_ismapped(), widget
        assert note.winfo_rooty() >= max(bottom(title), bottom(box))
        assert view.map_name.winfo_rooty() >= bottom(note)

        for others, text in (
                ((), ""),
                (("alff",), "Not for ALFF (as in step 2)."),
                (COMPUTE[1:4], "Not for ALFF, fALFF, ReHo (as in step 2)."),
                (("region_matrix",), "Not for Region matrix (both ways)."),
                (COMPUTE[4:], "Not for Region matrix, Specificity (both ways)."),
                (COMPUTE[1:], "Not for ALFF, fALFF, ReHo (as in step 2); "
                              "Region matrix, Specificity (both ways).")):
            tick(root, view, **{name: name == "seed_map" or name in others for name in COMPUTE})
            assert note.cget("text") == text and bool(note.winfo_ismapped()) == bool(text)
            assert box.instate(["!disabled"]), others
        for others in (COMPUTE[1:], ()):
            tick(root, view, **{name: name in others for name in COMPUTE})
            assert note.cget("text") == "For seed maps only" and note.winfo_ismapped()
            assert box.winfo_ismapped() and box.instate(["disabled"])
            assert view.rest_choices["signal"].tip.text == "keep\nFor seed maps only"

    @needs_display
    def test_the_map_on_the_scan_in_the_window(data, steps_window, monkeypatch,  # noqa: F811
                                               tmp_path):
        """C6: after the options; before a run what is ticked, after it the maps there are."""
        pytest.importorskip("matplotlib")
        monkeypatch.setattr(window.messagebox, "askokcancel", lambda *args, **more: True)

        def cannot(base, settings):
            raise ValueError("band: no frequency")

        monkeypatch.setattr(analysis, "_band", cannot)  # ALFF and fALFF are not made
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        add_atlas(model, tmp_path)
        prepare(model)
        open_four(root, view)
        name, box = view.map_name, view.rest_choices["map"].box
        assert name.cget("text") == "Map on the scan"

        def offered():
            return list(box.cget("values"))

        tick(root, view, **dict.fromkeys(COMPUTE, True))  # every option is there
        above = [view.rest_checks[n] for n in COMPUTE] + [
            view.rest_seed_options, view.rest_reho_options, view.rest_pair_options,
            view.rest_choices["signal"].box]
        for widget in above:
            assert widget.winfo_ismapped()
            assert name.winfo_rooty() >= widget.winfo_rooty() + widget.winfo_height(), widget
        assert name.winfo_ismapped()
        assert box.winfo_rooty() >= name.winfo_rooty() + name.winfo_height()
        tick(root, view, falff=False, region_matrix=False, specificity=False)
        assert offered() == ["Seed map", "ALFF", "ReHo"]
        tick(root, view, falff=True)
        assert offered() == ["Seed map", "ALFF", "fALFF", "ReHo"]
        view.rest_run.invoke()
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        finish(root, view)
        assert view.rest_vars["alff"].get() and view.rest_vars["falff"].get()
        assert offered() == ["Seed map", "ReHo"] and box.winfo_ismapped()
        (line,) = [one for one in view.rest_text.cget("text").split("\n")
                   if one.startswith("Not made: ")]
        assert line.startswith("Not made: ALFF, fALFF (no frequency in the band ")
        assert line.endswith(" Hz with TR 2 s and %d volumes)." % N), line
        assert view.rest_text.winfo_ismapped()
        assert [v["name"].startswith("Seed map") for v in maps(api)] == [True]
        pick(view.rest_choices["map"], "ReHo")
        finish(root, view)
        assert [v["name"] for v in maps(api)] == ["ReHo"]
        press(root, view, "four", "reset")
        tick(root, view, **dict.fromkeys(COMPUTE[:4], False))
        assert not name.winfo_ismapped() and not box.winfo_ismapped()

    @needs_display
    def test_what_is_not_ticked_in_the_window(data, steps_window, monkeypatch,  # noqa: F811
                                              tmp_path):
        """C8: a map that is not ticked is not computed, and not offered after Run."""
        pytest.importorskip("matplotlib")
        called = []
        for module, function in ((analysis._metrics, "falff"), (analysis._metrics, "reho_map"),
                                 (analysis._rest, "matrix")):
            monkeypatch.setattr(module, function,
                                lambda *args, _name=function, **more: called.append(_name))
        root, view, api = steps_window()
        model = view.model
        made.with_mask(model)
        point(api, SEED, emit=False)
        add_atlas(model, tmp_path)
        prepare(model)
        open_four(root, view)
        tick(root, view, falff=False, reho=False, region_matrix=False, specificity=False)
        view.rest_run.invoke()
        until(root, lambda: maps(api), lambda: view.rest_text.cget("text"))
        finish(root, view)
        result = model.rest_result().result
        assert result.alff is not None and result.falff is None and result.reho is None
        assert not result.matrices and result.specificity is None and not called
        assert list(view.rest_choices["map"].box.cget("values")) == ["Seed map", "ALFF"]
        assert "Not made" not in view.rest_text.cget("text")

    @needs_display
    def test_the_ticks_stay_while_a_position_waits(steps_window, monkeypatch):  # noqa: F811
        """The regions are gone while a changed position waits: the choice is not changed."""
        monkeypatch.setattr(window.messagebox, "askokcancel", lambda *args, **more: False)
        root, view, api = steps_window(kind=made.PositionAPI)
        model = view.model
        api.view.space = "scanner"  # the viewer tells nothing of a change there
        api.events.emit("viewer_ready")
        made.position_step_one(model)
        made.position_preprocess(model)
        open_four(root, view)
        names = ("region_matrix", "specificity")
        tick(root, view, **dict.fromkeys(names, True))

        def look():
            view.position_tick()
            view.refresh()
            finish(root, view)
            return [view.rest_vars[name].get() for name in names]

        assert look() == [True, True]
        before = model.rest_fields()
        api.position(made.TRUE)
        look()
        assert model.position_waits() and model.rest_fields() == before
        assert [model._rest_ticked()[name] for name in names] == [False, False]
        api.header()  # taken back
        assert look() == [True, True] and model.rest_fields() == before


def test_without_an_atlas_the_panel_is_not_empty(ready):
    """S5: the facts of the seed map and its curve, and what is missing and why."""
    model, _api = ready()
    kept = run(model)
    assert model.rest_matrix() is None
    said = model.rest_panel_text()
    assert "No region matrix and no specificity: there is no atlas (step 1)." in said
    assert "Seed map: voxel 7, 9, 3, radius 0.75 mm, 19 voxels, global signal kept." in said
    found = model.rest_seed_curve()
    assert found["volume"].size == found["signal"].size == N
    series = by_hand(model, kept.mask).cleaned[ball(kept.mask, SEED, USUAL)]
    series = series[np.ptp(series, axis=1) > 0].mean(axis=0)
    known = np.isfinite(found["signal"])
    assert np.corrcoef(found["signal"][known], series[known])[0, 1] > 0.99
    again(model, seed_map=False)
    assert model.rest_seed_curve() is None
    assert "No seed map: it was not ticked." in model.rest_panel_text()
