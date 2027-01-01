"""The made scan of scan_like is what it says: every fact is measured from the data."""
from __future__ import annotations

import ast
import dataclasses
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import scan_like
from brkraw_fmri import motion, paradigm

SPECIES = ("mouse", "rat")
FORMS = [(s, small) for s in SPECIES for small in (False, True)]
TR = {"mouse": 1.5910009069463404, "rat": 2.0}
VOXEL = {"mouse": (0.234375, 0.234375, 0.46875), "rat": (0.4, 0.4, 0.8)}
BRAIN = {"mouse": (450.0, 500.0), "rat": (2000.0, 2400.0)}
LEFT, RIGHT, THIRD = "cortex_left", "cortex_right", "thalamus"

forms = pytest.mark.parametrize("species, small", FORMS)
every = pytest.mark.parametrize("species, small, mode", [f + (m,) for f in FORMS for m in ("task", "rest")])


def number(s, name):
    return next(k for k, v in s.names.items() if v == name)


def used(s):
    """The volumes of a calculation: not at the start, not around the jump."""
    keep = ~s.truth.censored
    keep[:s.left_out] = False
    return keep


def nuisance(s):
    """Constant, slow drift up to order 2, and the step that the jump leaves in a voxel."""
    x = np.linspace(-1.0, 1.0, s.volumes)
    return np.column_stack([x ** 0, x, x ** 2, np.arange(s.volumes) >= s.truth.jump])


def fit(s, columns, values):
    """Least squares of ``values`` (volumes, k) on the used volumes: weights of the ``columns`` in
    percent of the mean of each voxel, and the residuals."""
    keep = used(s)
    design = np.column_stack([nuisance(s)] + list(columns))[keep]
    weights = np.linalg.lstsq(design, values[keep], rcond=None)[0]
    return (100.0 * weights[design.shape[1] - len(columns):] / values[keep].mean(axis=0),
            values[keep] - design @ weights)


def calm_voxels(s):
    """Voxels of the brain with a signal, in no region and not beside one: the jump moves the
    edge of a region into the voxels beside it."""
    near = s.labels > 0
    for axis in range(3):  # no region touches a face of the volume
        near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)
    return s.mask & ~s.truth.no_signal & ~near


# -- K1 ---------------------------------------------------------------------------------------

def test_the_data_file_stands_alone():
    tree = ast.parse(Path(scan_like.__file__).read_text(encoding="utf-8"))
    found = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    found |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert found == {"__future__", "math", "dataclasses", "functools", "pathlib", "types", "typing",
                     "nibabel", "numpy"}


def arrays_of(thing):
    for f in dataclasses.fields(thing):
        value = getattr(thing, f.name)
        if isinstance(value, np.ndarray):
            yield f.name, value
        elif dataclasses.is_dataclass(value):
            yield from arrays_of(value)
        elif hasattr(value, "values") and f.name != "_made":
            yield from ((f.name, v) for v in value.values() if isinstance(v, np.ndarray))


@every
def test_made_once_and_never_changed(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    assert scan_like.scan(species, mode, 0, small) is s
    assert s.data(np.float32) is s.data("float32")
    arrays = list(arrays_of(s)) + [("float32", s.data()), ("float64", s.data(np.float64))]
    assert len(arrays) >= 16
    for name, a in arrays:
        assert not a.flags.writeable, name
        with pytest.raises(ValueError):
            a.setflags(write=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.tr = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.truth.jump = 1
    with pytest.raises(TypeError):
        s.names[1] = "x"
    if mode == "task":
        with pytest.raises(TypeError):
            s.events[0]["onset"] = 1.0


def test_stored_integers_and_both_floats():
    s = scan_like.scan("mouse", "task", small=True)
    assert s.stored.dtype == np.int16 and s.slope not in (0.0, 1.0) and s.inter != 0.0
    assert s.slope == float(np.float32(s.slope)) and s.inter == float(np.float32(s.inter))
    for dtype in (np.float32, np.float64):
        d = s.data(dtype)
        assert d.dtype == dtype and d.shape == s.stored.shape
        np.testing.assert_allclose(d, s.stored * s.slope + s.inter, rtol=1e-6, atol=1e-3)
    for bad in (np.int16, np.float16):
        with pytest.raises(ValueError, match="float32 or float64"):
            s.data(bad)


def test_seed_gives_other_noise_and_wrong_names_are_refused():
    s, other = (scan_like.scan("mouse", "rest", seed, small=True) for seed in (0, 1))
    assert (s.stored != other.stored).mean() > 0.5
    made_again = scan_like._make.__wrapped__("mouse", "rest", 0, True)
    assert made_again is not s and np.array_equal(made_again.stored, s.stored)
    with pytest.raises(ValueError, match="species"):
        scan_like.scan("Mouse", "task")
    with pytest.raises(ValueError, match="mode"):
        scan_like.scan("mouse", "sleep")


# -- K2 ---------------------------------------------------------------------------------------

@forms
def test_geometry(species, small):
    s = scan_like.scan(species, "task", small=small)
    shape = s.stored.shape[:3]
    assert len(set(shape)) == 3
    if small:
        assert shape == (16, 14, 6)
    else:
        assert np.all(np.abs(np.array(shape) - (48, 40, 16)) <= 2)
    size = np.linalg.norm(s.affine[:3, :3], axis=0)
    np.testing.assert_allclose(size, np.array(VOXEL[species]) * (3.0 if small else 1.0), rtol=1e-12)
    np.testing.assert_allclose(size, s.voxel, rtol=1e-12)
    turn = s.affine[:3, :3] / size
    np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
    assert np.linalg.det(turn) > 0
    assert np.degrees(np.arctan2(turn[1, 0], turn[0, 0])) == pytest.approx(12.0)
    assert np.degrees(np.arcsin(turn[2, 1])) == pytest.approx(7.0)
    middle = s.affine @ np.append((np.array(shape) - 1) / 2.0, 1.0)
    assert np.all(np.abs(middle[:3]) > 0.5)


@every
def test_mask_and_labels(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    low, high = BRAIN[species]
    assert low < s.mask.sum() * abs(np.linalg.det(s.affine[:3, :3])) < high
    assert s.mask.shape == s.labels.shape == s.stored.shape[:3]
    for axis in range(3):
        assert (s.mask != np.flip(s.mask, axis)).sum() > 0.03 * s.mask.sum()
    # the brain of the data is the mask: bright inside, dark outside
    mean = s.data()[..., s.left_out:s.truth.jump].mean(axis=3)
    dark = s.truth.no_signal
    assert ((mean > 500.0) != (s.mask & ~dark)).sum() < (0.1 if small else 0.05) * s.mask.sum()
    # voxels without signal: a few, in the mask, exactly 0 in every volume
    assert 2 <= dark.sum() <= 10 and s.mask[dark].all() and not s.labels[dark].any()
    for dtype in (np.float32, np.float64):
        assert np.array_equal((s.data(dtype) == 0.0).all(axis=3), dark)
    # the regions
    assert set(np.unique(s.labels)) == {0} | set(s.names)
    assert s.mask[s.labels > 0].all()
    assert sorted(s.names.values()) == sorted([LEFT, RIGHT, THIRD])
    x = {name: (s.affine @ np.append(np.argwhere(s.labels == k).mean(axis=0), 1.0))[0]
         for k, name in s.names.items()}
    assert x[LEFT] < x[THIRD] < x[RIGHT]
    core = s.truth.core
    assert np.array_equal(core[core > 0], s.labels[core > 0])
    for k in s.names:
        assert (core == k).sum() >= 0.5 * (s.labels == k).sum() >= 4


# -- K3 ---------------------------------------------------------------------------------------

@every
def test_time(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    assert s.tr == TR[species] and s.left_out == 4
    assert s.volumes == s.stored.shape[3] == 4 + (60 if small else {"task": 160, "rest": 200}[mode])
    nz = s.stored.shape[2]
    assert s.slice_order == tuple(range(0, nz, 2)) + tuple(range(1, nz, 2))
    np.testing.assert_allclose(s.slice_times[list(s.slice_order)], np.arange(nz) * s.tr / nz)
    # brightness of the startup volumes, against the volumes that follow
    whole = s.data(np.float64)[s.mask].mean(axis=0)
    share = whole / whole[4:24].mean()
    assert share[0] == pytest.approx(1.5, abs=0.03)
    assert share[0] > share[1] > share[2] > share[3] > 1.05
    np.testing.assert_allclose(share[:4], s.truth.startup[:4], atol=0.03)
    np.testing.assert_allclose(share[4:24], 1.0, atol=0.03)
    assert np.all(s.truth.startup[4:] == 1.0)
    # drift: its curve is in the brain once, beside the global signal and the step of the jump
    keep = used(s)
    curve = s.data(np.float64)[calm_voxels(s) & (s.truth.baseline > 700.0)].mean(axis=0)
    design = np.column_stack([nuisance(s)[:, [0, 3]], s.truth.global_signal.mean(axis=0),
                              s.truth.drift.mean(axis=0)])[keep]
    weights = np.linalg.lstsq(design, curve[keep], rcond=None)[0]
    assert 100.0 * weights[-1] / weights[0] == pytest.approx(1.0, abs=0.15)
    assert np.ptp(s.truth.drift) > 2.0


@pytest.mark.parametrize("species", SPECIES)
def test_slices_are_taken_at_their_times(species):
    """The global signal of rest is found in each slice at the time of that slice."""
    s = scan_like.scan(species, "rest")
    keep, calm = used(s), calm_voxels(s)
    at = np.arange(s.volumes) * s.tr
    when = (at + s.slice_times[:, None]).ravel()
    order = np.argsort(when)
    fine, curve = when[order], s.truth.global_signal.ravel()[order]
    delays = np.linspace(-1.0, 1.5, 101) * s.tr
    base = nuisance(s)[keep]

    def rest_of(y):
        return y - base @ np.linalg.lstsq(base, y, rcond=None)[0]

    slices = np.arange(2, s.stored.shape[2] - 2)
    found = []
    for z in slices:
        y = rest_of(s.data(np.float64)[:, :, z][calm[:, :, z]].mean(axis=0)[keep])
        r = [np.corrcoef(rest_of(np.interp(at + d, fine, curve)[keep]), y)[0, 1] for d in delays]
        found.append(delays[int(np.argmax(r))])
    found = np.array(found)
    assert np.polyfit(s.slice_times[slices], found, 1)[0] == pytest.approx(1.0, abs=0.35)
    # even slices are taken before odd ones
    assert found[slices % 2 == 0].mean() < found[slices % 2 == 1].mean() - 0.25 * s.tr


# -- K4 ---------------------------------------------------------------------------------------

@every
def test_the_jump_is_the_only_large_motion(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    assert s.motion.shape == (s.volumes, 6)
    points = (np.argwhere(s.mask) - (np.array(s.mask.shape) - 1) / 2.0) * s.voxel
    places = [points @ m[:3, :3].T + m[:3, 3] for m in map(scan_like.rigid, s.motion)]
    moved = np.array([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(places, places[1:])])
    jump = s.truth.jump
    assert (np.flatnonzero(moved >= 0.05) + 1).tolist() == [jump]
    assert moved[jump - 1] > 0.15 and np.delete(moved, jump - 1).max() < 0.04
    assert np.flatnonzero(s.truth.censored).tolist() == [jump - 1, jump, jump + 1, jump + 2]
    step = s.motion[jump] - s.motion[jump - 1]
    np.testing.assert_allclose(step[:3], s.truth.jump_motion[:3], atol=0.02)
    np.testing.assert_allclose(step[3:], s.truth.jump_motion[3:], atol=0.001)


@every
def test_the_image_moves_with_the_parameters(species, small, mode):
    """The center of brightness goes where the motion parameters say."""
    s = scan_like.scan(species, mode, small=small)
    points = (np.indices(s.mask.shape).reshape(3, -1)
              - (np.array(s.mask.shape)[:, None] - 1) / 2.0) * np.array(s.voxel)[:, None]
    dark = np.zeros(s.mask.shape, dtype=bool)  # the four edges along the slices: no brain there
    dark[:2, :2] = dark[:2, -2:] = dark[-2:, :2] = dark[-2:, -2:] = True
    dark &= s.truth.baseline < 1.0

    def center(volumes):
        mean = s.data(np.float64)[..., volumes].mean(axis=3)
        weight = (mean - mean[dark].mean()).ravel()
        weight[(s.truth.baseline < 1.0).ravel()] = 0.0  # noise alone, far from the center
        matrix = np.mean([scan_like.rigid(row) for row in s.motion[volumes]], axis=0)
        return points @ weight / weight.sum(), matrix

    before, first = center(slice(s.left_out, s.truth.jump))
    after, last = center(slice(s.truth.jump, None))
    place = np.linalg.solve(first[:3, :3], before - first[:3, 3])
    expected = last[:3, :3] @ place + last[:3, 3] - before
    assert np.all(np.abs(after - before - expected) < 0.1 * np.array(s.voxel))
    assert np.linalg.norm(after - before) > 0.12


def test_the_convention_of_the_parameters_is_that_of_the_package():
    s = scan_like.scan("rat", "task", small=True)
    for row in (s.motion[0], s.motion[-1], [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]):
        np.testing.assert_allclose(scan_like.rigid(row), motion.rigid_matrix(row), atol=1e-12)


# -- K5 ---------------------------------------------------------------------------------------

@forms
def test_events_as_people_write_them(species, small):
    s = scan_like.scan(species, "task", small=small)
    assert scan_like.scan(species, "rest", small=small).events == ()
    assert {e["trial_type"] for e in s.events} == {"a", "b"}
    onset, duration = (np.array([e[k] for e in s.events]) for k in ("onset", "duration"))
    for values in (onset, duration):
        assert np.array_equal(values, np.round(values, 3))
    assert np.all(np.diff(onset) > 0)
    end = s.volumes * s.tr
    # on a volume, as near as a millisecond can say it
    away = np.abs(onset / s.tr - np.round(onset / s.tr)) * s.tr
    assert (away < 5e-5).sum() == 1 and (away[away >= 5e-5] > 0.05).all()
    # in the startup volumes
    assert ((onset > 0) & (onset < s.left_out * s.tr)).sum() == 1
    # around the jump: from start to end inside the volumes left out
    left_out = np.flatnonzero(s.truth.censored)
    inside = (onset >= left_out[0] * s.tr) & (onset + duration <= (left_out[-1] + 1) * s.tr)
    assert inside.sum() == 1 and duration[inside][0] > 0
    assert (duration == 0.0).sum() == 1
    # over before the end of the scan, but its answer is not
    assert onset[-1] + duration[-1] < end
    t = np.arange(0.0, end + 60.0, 0.01)
    last = scan_like.response([(onset[-1], duration[-1])], t)
    assert last[int(end / 0.01)] > 0.3 * last.max()


# -- K6 ---------------------------------------------------------------------------------------

@forms
def test_the_known_curve_is_a_convolution(species, small):
    """Against a sum over a fine grid that uses nothing but the formula of the HRF."""
    s = scan_like.scan(species, "task", small=small)
    dt = 0.001
    fine = (np.arange(int(80.0 / dt)) + 0.5) * dt
    h = scan_like.hrf(fine)
    assert h.sum() * dt == pytest.approx(1.0, abs=1e-6)
    assert fine[np.argmax(h)] == pytest.approx(5.0, abs=0.05)
    area = np.concatenate([[0.0], np.cumsum(h) * dt])
    at = np.arange(area.size) * dt
    for name, curve in s.truth.curves.items():
        assert curve.shape == (s.stored.shape[2], s.volumes)
        for z in (0, 1, s.stored.shape[2] - 1):
            t = np.arange(s.volumes) * s.tr + s.slice_times[z]
            expected = np.zeros(s.volumes)
            for e in s.events:
                if e["trial_type"] == name:
                    start, stop = e["onset"], e["onset"] + (e["duration"] or s.truth.impulse_s)
                    expected += np.interp(t - start, at, area) - np.interp(t - stop, at, area)
            np.testing.assert_allclose(curve[z], expected, atol=1e-5)


@forms
def test_response_has_its_size_and_its_place(species, small):
    s = scan_like.scan(species, "task", small=small)
    assert dict(s.truth.percent) == {"a": 2.0, "b": 2.0}
    assert dict(s.truth.region) == {"a": LEFT, "b": RIGHT}
    data = s.data(np.float64)
    maps = np.zeros((2,) + s.mask.shape)
    good = s.mask & ~s.truth.no_signal
    for z in range(s.mask.shape[2]):
        if good[:, :, z].any():
            columns = [s.truth.curves[c][z] for c in "ab"] + [s.truth.global_signal[z]]
            maps[:, good[:, :, z], z] = fit(s, columns, data[:, :, z][good[:, :, z]].T)[0][:2]
    core = s.truth.core
    for i, c in enumerate("ab"):
        mine = number(s, s.truth.region[c])
        assert maps[i][core == mine].mean() == pytest.approx(2.0, abs=0.15)
        for k in s.names:
            if k != mine:
                assert maps[i][core == k].mean() == pytest.approx(0.0, abs=0.2)
        assert maps[i][good & (s.labels == 0)].mean() == pytest.approx(0.0, abs=0.1)
        found, true = maps[i] > 1.0, s.labels == mine
        assert 2.0 * (found & true).sum() / (found.sum() + true.sum()) > 0.8


@forms
def test_rest_regions_have_their_r(species, small):
    s = scan_like.scan(species, "rest", small=small)
    assert not s.truth.curves and not s.truth.percent
    data, keep = s.data(np.float64), used(s)
    low, high = s.truth.band
    assert (low, high) == (0.01, 0.1)
    # a plain band-pass: least squares on the cosines and sines of the band, on the used volumes
    length = (s.volumes - s.left_out) * s.tr
    k = np.arange(max(2, np.ceil(low * length)), np.floor(high * length) + 1)
    phase = 2.0 * np.pi * np.outer(np.arange(s.volumes) * s.tr, k) / length
    band = np.column_stack([np.cos(phase), np.sin(phase)])
    base = nuisance(s)
    slices = np.arange(s.mask.shape[2])

    def in_band(where, minus):
        """Mean curve of a region in percent, less ``minus`` (slices, volumes), in the band."""
        y = data[where]
        y = (100.0 * (y / y[:, keep].mean(axis=1, keepdims=True) - 1.0)).mean(axis=0)
        share = np.array([where[:, :, z].sum() for z in slices]) / where.sum()
        y = y - share @ minus
        weights = np.linalg.lstsq(np.column_stack([base, band])[keep], y[keep], rcond=None)[0]
        return (band @ weights[base.shape[1]:])[s.left_out:]

    signal = s.truth.global_signal
    for minus, truth in ((0.0 * signal, s.truth.r_with_global), (signal, s.truth.r)):
        curves = {name: in_band(s.truth.core == number(s, name), minus) for name in s.names.values()}
        assert len(truth) == 3
        for (one, two), r in truth.items():
            assert np.corrcoef(curves[one], curves[two])[0, 1] == pytest.approx(
                r, abs=0.06 if r > 0.5 else 0.15), (one, two)
    assert dict(s.truth.r) == {(LEFT, RIGHT): 0.8, (LEFT, THIRD): 0.0, (RIGHT, THIRD): 0.0}
    # the truth itself: exact over the run in every slice, and in the band only
    for z in slices:
        three = [s.truth.series[name][z, s.left_out:] for name in (LEFT, RIGHT, THIRD)]
        np.testing.assert_allclose(np.corrcoef(three), [[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]], atol=1e-9)
        spectrum = np.abs(np.fft.rfft(three, axis=1))
        hz = np.fft.rfftfreq(s.volumes - s.left_out, s.tr)
        assert spectrum[:, (hz < low) | (hz > high)].max() < 1e-9 * spectrum.max()


@every
def test_global_signal_is_in_the_brain(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    calm = calm_voxels(s)
    y = s.data(np.float64)[calm].mean(axis=0)
    share = np.array([calm[:, :, z].sum() for z in range(calm.shape[2])]) / calm.sum()
    weight = fit(s, [share @ s.truth.global_signal], y[:, None])[0]
    assert weight[0, 0] == pytest.approx(1.0, abs=0.15)
    assert s.truth.global_signal[:, s.left_out:].std() == pytest.approx(0.4, rel=1e-6)


@every
def test_noise_has_its_size_and_smoothness(species, small, mode):
    s = scan_like.scan(species, mode, small=small)
    calm = calm_voxels(s) & (s.truth.baseline > 700.0)
    n = int(used(s).sum())
    residuals = np.full(s.mask.shape + (n,), np.nan)
    for z in range(calm.shape[2]):
        if calm[:, :, z].any():
            values = s.data(np.float64)[:, :, z][calm[:, :, z]].T
            columns = [s.truth.global_signal[z]] + list(s.motion.T)
            residuals[calm[:, :, z], z] = fit(s, columns, values)[1].T
    free = n - nuisance(s).shape[1] - 7
    sd = np.sqrt(np.nanmean(residuals ** 2) * n / free)
    assert sd == pytest.approx(s.truth.noise_sd, rel=0.05)
    for axis in range(3):
        a = np.moveaxis(residuals, axis, 0)
        both = np.isfinite(a[1:]).all(axis=-1) & np.isfinite(a[:-1]).all(axis=-1)
        r = np.corrcoef(a[1:][both].ravel(), a[:-1][both].ravel())[0, 1]
        assert r == pytest.approx(s.truth.noise_neighbor_r, abs=0.05)
    assert 0.2 < s.truth.noise_neighbor_r < 0.8


@forms
def test_baseline_is_the_image_without_the_rest(species, small):
    s = scan_like.scan(species, "rest", small=small)
    keep = used(s) & (np.arange(s.volumes) < s.truth.jump)
    slow = 1.0 + (s.truth.drift + s.truth.global_signal)[:, keep] / 100.0
    calm = calm_voxels(s) & (s.truth.baseline > 700.0)
    mean = (s.data(np.float64)[..., keep] / slow).mean(axis=3)
    np.testing.assert_allclose(mean[calm], s.truth.baseline[calm], rtol=0.03)
    assert not s.truth.baseline[s.truth.no_signal].any()


# -- K7 ---------------------------------------------------------------------------------------

def check_written(w, species, mode, small):
    s = w.scan
    assert (s.species, s.mode, s.small) == (species, mode, small)
    image = nib.load(str(w.image))
    assert image.get_data_dtype() == np.int16
    assert np.array_equal(np.asarray(image.dataobj.get_unscaled()), s.stored)
    assert (image.dataobj.slope, image.dataobj.inter) == (s.slope, s.inter)
    np.testing.assert_allclose(image.get_fdata(), s.data(np.float64), atol=1e-6)
    np.testing.assert_allclose(image.affine, s.affine, atol=1e-5)
    np.testing.assert_allclose(image.get_qform(), s.affine, atol=1e-4)
    np.testing.assert_allclose(image.header.get_zooms(), tuple(s.voxel) + (s.tr,), rtol=1e-6)
    assert image.header.get_xyzt_units() == ("mm", "sec")
    for path, values in ((w.mask, s.mask), (w.labels, s.labels)):
        other = nib.load(str(path))
        assert np.array_equal(np.asarray(other.dataobj), values)
        np.testing.assert_allclose(other.affine, image.affine, atol=1e-6)
    if mode == "rest":
        assert w.events is None
        return
    lines = w.events.read_text(encoding="ascii").splitlines()
    assert lines[0].split("\t") == ["onset", "duration", "trial_type"]
    for line in lines[1:]:
        assert all(len(text.split(".")[1]) == 3 for text in line.split("\t")[:2])
    assert paradigm.read_events(w.events) == [dict(e) for e in s.events]


@forms
def test_write_study(tmp_path, species, small):
    written = scan_like.write_study(tmp_path / "study", species, small=small)
    assert list(written) == [5, 8]
    for n, mode in ((5, "task"), (8, "rest")):
        assert written[n].number == n
        assert written[n].scan is scan_like.scan(species, mode, small=small)
        check_written(written[n], species, mode, small)
    assert len(list((tmp_path / "study").iterdir())) == 7


def test_two_studies_side_by_side(tmp_path):
    both = scan_like.two_studies(tmp_path, small=True)
    assert sorted(both) == sorted(p.name for p in tmp_path.iterdir()) == ["mouse", "rat"]
    assert set(both["mouse"]) == set(both["rat"]) == {5, 8}
    for species, study in both.items():
        for w in study.values():
            assert w.image.parent == tmp_path / species
            check_written(w, species, w.scan.mode, True)
    assert both["mouse"][5].image.name == both["rat"][5].image.name
    assert both["mouse"][5].scan.tr != both["rat"][5].scan.tr


# -- K8 ---------------------------------------------------------------------------------------

@every
def test_making_is_quick(species, small, mode):
    took = []
    for _ in range(3 if small else 1):
        start = time.perf_counter()
        scan_like._make.__wrapped__(species, mode, 0, small)
        took.append(time.perf_counter() - start)
    assert min(took) < (0.3 if small else 3.0)
