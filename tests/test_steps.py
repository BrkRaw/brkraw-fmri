"""Tests of brkraw_fmri.steps (steps 1 and 2 without a window)."""
from __future__ import annotations

import ast
import dataclasses
import functools
import importlib.util
import inspect
import json
import os
import re
import tempfile
import threading
import time

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import (Cancelled, clean, distortion, held, motion, preprocess, resample, rest, slicetiming,
                         space, steps, study_mask)
from brkraw_fmri.quality import common

VOXEL = 0.3
AFFINE = np.diag([VOXEL, VOXEL, VOXEL, 1.0])
TR = 2.0
N = 200
JUMP = 120
SHAPE = (24, 24, 8)


def wave(m, n=N):
    """A cosine of the DCT basis: frequency m / (2 n TR)."""
    return np.cos(np.pi * m * (2 * np.arange(n) + 1) / (2 * n))


def made_motion(n, jump):
    t = np.arange(n) / n
    out = np.zeros((n, 6))
    out[:, 0] = 0.008 * np.sin(2 * np.pi * t)
    out[:, 1] = 0.006 * t
    out[jump:, 0] += 0.15
    out[jump:, 1] += 0.10
    return out


def made_scan(shape=SHAPE, n=N, jump=JUMP, signal=None, seed=1):
    """A smooth textured body that moves; ``signal`` (n,) is added all over the body."""
    signal = np.zeros(n) if signal is None else signal
    params = made_motion(n, jump)
    rng = np.random.default_rng(seed)
    center = (np.array(shape) - 1) / 2.0
    grid = np.indices(shape).reshape(3, -1).astype(float)
    points = (grid - center[:, None]) * VOXEL
    half = np.array(shape) * VOXEL * np.array([0.38, 0.33, 0.42])
    out = np.empty(shape + (n,))
    for t in range(n):
        back = np.linalg.inv(motion.rigid_matrix(params[t]))
        p = back[:3, :3] @ points + back[:3, 3:4]
        radius = np.sqrt(((p / half[:, None]) ** 2).sum(axis=0))
        body = 1.0 / (1.0 + np.exp((radius - 1.0) / 0.08))
        texture = 1.0 + 0.2 * np.sin(2.2 * p[0]) * np.cos(1.9 * p[1]) + 0.1 * np.sin(2.5 * p[2])
        value = body * (1000.0 * texture + signal[t])
        out[..., t] = (value + rng.normal(0.0, 0.5, value.size)).reshape(shape)
    return out


def inner_mask(shape=SHAPE):
    center = (np.array(shape) - 1) / 2.0
    grid = np.indices(shape).astype(float)
    half = np.array(shape) * np.array([0.22, 0.19, 0.25])
    return sum(((grid[i] - center[i]) / half[i]) ** 2 for i in range(3)) <= 1.0


def amplitude(series, reference, keep):
    """Least-squares amplitude of ``reference`` in every row of ``series``, on the kept volumes."""
    design = np.column_stack([reference, np.ones_like(reference)])[keep]
    return np.linalg.lstsq(design, series[:, keep].T, rcond=None)[0][0]


@pytest.fixture(scope="module")
def small():
    data = made_scan((12, 12, 8), 40, 24, signal=10.0 * wave(6, 40))
    data.setflags(write=False)
    mask = inner_mask((12, 12, 8))
    mask.setflags(write=False)
    return data, mask


def everything_on(**changes):
    values = dict(mode="rest", tr=TR, leave_out=2, slice_times=[0.0, 1.0, 0.25, 1.25, 0.5, 1.5, 0.75, 1.75],
                  smooth_mm=0.5, filter_kind="band", low=0.01, high=0.1, regress_motion=6,
                  global_signal=True, spikes=True)
    values.update(changes)
    return steps.PreprocessSettings(**values)


# -- S3 -------------------------------------------------------------------------

def test_defaults_of_the_design():
    task = steps.defaults("task", 1.0, 600, cycle=100.0)
    assert (task.filter_kind, task.low) == ("high", 1.0 / 200.0)
    assert steps.defaults("task", 1.0, 600).low == 1.0 / 128.0
    rest = steps.defaults("rest", 2.0, 200)
    assert (rest.filter_kind, rest.low, rest.high) == ("band", 0.01, 0.1)
    slow = steps.defaults("rest", 8.0, 100)
    assert slow.high < 0.5 / 8.0
    slow.filter.removed(8.0, 100)
    for s in (task, rest):
        assert s.regress_motion == 0 and s.motion and s.spikes and not s.global_signal
        assert (s.smooth_mm, s.fd_limit, s.radius_mm, s.dvars_z, s.before, s.after) == (0.5, 0.05, None, 2.5, 1, 2)


def test_settings_round_trip_and_unknown_keys():
    s = everything_on(notch=[(0.05, 0.01)])
    again = steps.PreprocessSettings.from_mapping(json.loads(json.dumps(s.as_dict())))
    assert again == s
    with pytest.raises(ValueError, match="nonsense"):
        steps.PreprocessSettings.from_mapping(dict(s.as_dict(), nonsense=1))
    for name, mapping in (("tr", {"mode": "rest"}), ("mode", {"tr": TR})):
        with pytest.raises(ValueError, match="^%s:" % name):
            steps.PreprocessSettings.from_mapping(mapping)


# -- S1, S6 ---------------------------------------------------------------------

def test_refusals_before_any_calculation(small, monkeypatch):
    data, mask = small

    def never(*args, **kwargs):
        raise AssertionError("a calculation started")

    for module, name in ((slicetiming, "correct"), (motion, "realign"), (clean, "clean")):
        monkeypatch.setattr(module, name, never)
    cases = [
        ("global_signal", everything_on(), {"mask": None}),
        ("leave_out", everything_on(leave_out=31), {}),
        ("motion_reference", everything_on(motion_reference=38), {}),
        ("slice_times", everything_on(slice_times=[0.0, 1.0]), {}),
        ("regress_motion", everything_on(motion=False), {}),
        ("motion_params", everything_on(), {"motion_params": np.zeros((7, 6))}),
        ("mask", everything_on(), {"mask": mask[:4]}),
        ("mask", everything_on(), {"mask": np.zeros_like(mask)}),
        ("cycle", everything_on(), {"cycle": -1}),
    ]
    for name, settings, changes in cases:
        kwargs = dict(mask=mask)
        kwargs.update(changes)
        with pytest.raises(ValueError, match=name):
            steps.preprocess(data, AFFINE, settings, **kwargs)
    with pytest.raises(ValueError, match="affine"):
        steps.preprocess(data, np.eye(3), everything_on(), mask=mask)


def test_no_degrees_of_freedom_passes_through(small):
    data, mask = small
    with pytest.raises(ValueError, match="degrees of freedom"):
        steps.preprocess(data, AFFINE, everything_on(low=0.1, high=0.12, regress_motion=24), mask=mask)


# -- S14 ------------------------------------------------------------------------

def test_known_truth_at_rest():
    inside, outside = wave(16), wave(120)  # 0.02 Hz and 0.15 Hz with TR 2 s
    drift = np.linspace(-15.0, 15.0, N)
    data = made_scan(signal=10.0 * inside + 10.0 * outside + drift)
    before = data.copy()
    mask = inner_mask()
    # the made body has an edge two voxels outside the mask: with 0.5 mm the errors of the
    # realignment at that edge reach into the mask, so this scan is smoothed with 0.3 mm
    settings = dataclasses.replace(steps.defaults("rest", TR, N), smooth_mm=0.3)
    result = steps.preprocess(data, AFFINE, settings, mask=mask)
    assert np.array_equal(data, before)
    keep = result.censor
    assert not keep[JUMP - 1:JUMP + 3].any()
    assert keep.sum() > 0.9 * N
    assert result.fd[JUMP] > 0.05 and result.motion.shape == (N, 6)
    assert result.n_used == keep.sum() and result.dof_left > 0
    cleaned = result.cleaned[mask].astype(float)
    assert np.abs(amplitude(cleaned, inside, keep) / 10.0 - 1.0).max() < 0.05
    assert np.abs(amplitude(cleaned, outside, keep)).max() < 1.0
    ramp = np.linspace(-1.0, 1.0, N)
    assert np.abs(amplitude(cleaned, ramp, keep)).max() < 1.5  # planted: 15
    assert result.warnings == ()


# -- S16 ------------------------------------------------------------------------

def test_task_series_keeps_the_response():
    response = ((np.arange(N) // 10) % 2).astype(float)  # 20 volumes = 40 s per cycle
    data = made_scan(signal=10.0 * response)
    mask = inner_mask()
    settings = steps.PreprocessSettings("task", TR, filter_kind="high", low=0.05, regress_motion=6,
                                        smooth_mm=0.3)
    result = steps.preprocess(data, AFFINE, settings, mask=mask, cycle=40.0)
    keep = result.censor
    assert np.abs(amplitude(result.series[mask], response, keep) / 10.0 - 1.0).max() < 0.05
    assert np.abs(amplitude(result.cleaned[mask].astype(float), response, keep)).max() < 3.0
    assert any("task cycle" in w for w in result.warnings)


# -- S15 ------------------------------------------------------------------------

CALLS = [(slicetiming, "correct"), (motion, "realign"), (space, "motion_matrices"),
         (preprocess, "intensity_mask"), (common, "dvars"), (common, "motion"), (preprocess, "smooth"),
         (preprocess, "motion_confounds"), (preprocess, "mask_mean"), (clean, "build_model"),
         (clean, "clean")]
ALL_ON = ["correct", "realign", "motion_matrices", "dvars", "motion", "smooth", "motion_confounds",
          "mask_mean", "build_model", "clean"]


def recorded(monkeypatch):
    calls = []

    def wrap(name, function):
        def recorder(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)
        return recorder

    for module, name in CALLS:
        monkeypatch.setattr(module, name, wrap(name, getattr(module, name)))
    return calls


@pytest.mark.parametrize("changes, gone", [
    ({}, []),
    ({"leave_out": 0}, []),
    ({"slice_times": None}, ["correct"]),
    ({"motion": False, "regress_motion": 0}, ["realign", "motion_matrices", "motion", "motion_confounds"]),
    ({"smooth_mm": 0}, ["smooth"]),
    ({"filter_kind": "none", "low": None, "high": None}, []),
    ({"regress_motion": 0}, ["motion_confounds"]),
    ({"global_signal": False}, ["mask_mean"]),
    ({"spikes": False}, ["motion_matrices", "dvars", "motion"]),
])
def test_order_of_calls(small, monkeypatch, changes, gone):
    data, mask = small
    calls = recorded(monkeypatch)
    steps.preprocess(data, AFFINE, everything_on(**changes), mask=mask)
    assert calls == [c for c in ALL_ON if c not in gone]


def test_without_mask_and_with_given_parameters(small, monkeypatch):
    data, _ = small
    calls = recorded(monkeypatch)
    given = made_motion(40, 24)
    result = steps.preprocess(data, AFFINE, everything_on(global_signal=False), motion_params=given)
    assert "realign" not in calls and "intensity_mask" in calls
    assert np.array_equal(result.motion, given[2:])
    assert "intensity_mask" in result.record["mask"]
    assert result.record["motion_params"] == given[2:].tolist()
    assert not result.censor[21:25].any()


def test_equals_the_modules_by_hand(small):
    data, mask = small
    s = everything_on()
    result = steps.preprocess(data, AFFINE, s, mask=mask)
    voxel = space.voxel_size(AFFINE)
    cut = data[..., 2:]
    sliced = slicetiming.correct(cut, list(s.slice_times), TR, axis=2, reference="middle").data
    moved, params = motion.realign(sliced, voxel_size=voxel, reference="mean")
    steps._hold_edges(moved, sliced, params, voxel, None)  # by value in the next test
    transforms = space.motion_matrices(params, AFFINE, data.shape[:3])
    marked = common.dvars(moved, mask, z_limit=2.5).value["marked"]
    items = {i.key: i for i in common.motion(params, radius_mm=5.0, fd_limit=0.05, dvars_marked=marked,
                                             before=1, after=2, transforms=transforms, affine=AFFINE,
                                             mask=mask)}
    keep = items["motion_fd"].value["keep"]
    series = preprocess.smooth(moved, 0.5, voxel)
    model = clean.build_model(38, TR, clean.Filter("band", 0.01, 0.1), drift=None,
                              motion=preprocess.motion_confounds(params, 6),
                              extra={"global_signal": preprocess.mask_mean(series, mask)},
                              leave_out=~keep)
    by_hand = clean.clean(series, model, mask=mask)
    assert np.array_equal(result.series, series)
    assert np.array_equal(result.cleaned, by_hand.data, equal_nan=True)
    assert np.array_equal(result.censor, by_hand.censor)
    assert np.array_equal(result.motion, params)
    assert 0 < keep.sum() < keep.size  # the mean and the global signal are those of the kept volumes
    np.testing.assert_allclose(result.mean, series[..., keep].mean(axis=3, dtype=float), rtol=1e-6)
    column = result.model.columns[:, result.model.names.index("global_signal")]
    np.testing.assert_allclose(column[keep], series[mask].mean(axis=0)[keep], rtol=1e-6)
    np.testing.assert_allclose(column[~keep], column[keep].mean(), rtol=1e-6)


def edge_scan(n=6):
    """A bright body that fills the field of view, and how each volume is moved (mm, rad)."""
    grid = np.indices((9, 8, 6)).astype(float)
    data = np.stack([1000.0 + 40.0 * np.sin(grid[0] + t) + 30.0 * grid[1] + 25.0 * grid[2]
                     for t in range(n)], axis=3)
    params = np.array([[0.0, 0, 0, 0, 0, 0], [0, 0, 0.003, 0, 0, 0], [0, 0, -0.003, 0, 0, 0],
                       [0.1, -0.05, 0.12, 0.02, -0.01, 0.03], [-0.06, 0.09, -0.1, 0, 0.03, -0.02],
                       [0, 0, 1e-12, 0, 0, 0]])
    return data, params


def test_voxels_outside_the_field_of_view_hold_the_nearest_value():
    """As if every face were repeated once more: a slice a hundredth of a voxel outside keeps its
    signal, where realign writes 0. All other values are those of realign, bit for bit."""
    data, params = edge_scan()
    voxel = np.array([0.3, 0.3, 0.4])
    realigned = np.stack([motion.apply_rigid(data[..., t], p, voxel) for t, p in enumerate(params)],
                         axis=3)
    zero = realigned == 0
    assert zero[:, :, -1, 1].all() and zero[:, :, 0, 2].all() and zero[..., 3].sum() > 100
    moved, before = realigned.copy(), data.copy()
    count, near, far = steps._hold_edges(moved, data, params, voxel, None)
    assert np.array_equal(data, before) and count == zero.sum() and not far.any()
    assert np.array_equal(moved[~zero], realigned[~zero])
    for t, p in enumerate(params):
        wide = motion.apply_rigid(np.pad(data[..., t], 1, mode="edge"), p, voxel)
        np.testing.assert_allclose(moved[..., t], wide[1:-1, 1:-1, 1:-1], rtol=1e-12)
    params[4, 2] = -0.25  # 0.6 voxels
    _, near, far = steps._hold_edges(moved, data, params, voxel, None)
    assert sorted(set(np.unravel_index(near[far[:, 4]], data.shape[:3])[2])) == [0]
    assert not far[:, :4].any()
    event = threading.Event()
    event.set()
    with pytest.raises(Cancelled):
        steps._hold_edges(moved, data, params, voxel, event)


def test_no_face_is_lost_without_motion():
    """The rounding of the coordinates alone puts a face of this grid outside for realign."""
    data, voxel, params = np.full((9, 8, 6, 2), 7.0), np.array([0.4, 0.4, 0.8]), np.zeros((2, 6))
    moved = np.stack([motion.apply_rigid(data[..., t], params[t], voxel) for t in (0, 1)], axis=3)
    lost = int((moved == 0).sum())
    assert steps._hold_edges(moved, data, params, voxel, None)[0] == lost
    assert (moved == 7.0).all()


@pytest.mark.parametrize("moved_mm, warned", [(0.02, False), (0.35, True)])
def test_a_brain_at_the_edge_keeps_its_signal(monkeypatch, moved_mm, warned):
    """A brain in every slice, and motion along the slices that no limit marks."""
    n = 40
    params = np.zeros((n, 6))
    params[1::2, 2] = moved_mm
    data = np.random.default_rng(3).normal(1000.0, 5.0, (9, 8, 6, n))

    def realign(series, *, voxel_size, **kwargs):
        return np.stack([motion.apply_rigid(series[..., t], p, voxel_size)
                         for t, p in enumerate(params)], axis=3), params.copy()

    monkeypatch.setattr(motion, "realign", realign)
    s = steps.PreprocessSettings("rest", TR, smooth_mm=0, fd_limit=5.0)
    mask = np.ones((9, 8, 6), dtype=bool)
    result = steps.preprocess(data, np.diag([0.3, 0.3, 0.6, 1.0]), s, mask=mask)
    assert result.series.min() > 950 and result.mean.min() > 980
    outside = result.record["modules"]["motion"]["values_outside"]
    assert outside >= 9 * 8 * n // 2  # and what the rounding of the coordinates takes out
    text = [w for w in result.warnings if "field of view" in w]
    assert len(text) == warned and (not warned or "72 voxels of the mask" in text[0])


def test_series_is_a_copy_when_nothing_is_done(small):
    data, mask = small
    s = steps.PreprocessSettings("rest", TR, motion=False, smooth_mm=0, spikes=False)
    result = steps.preprocess(data, AFFINE, s, mask=mask)
    assert not np.may_share_memory(result.series, data)
    assert np.array_equal(result.series, data)
    assert result.motion is None and result.fd is None and result.dvars is None
    assert result.censor.all()


def test_warning_below_two_thirds(small):
    data, mask = small
    s = everything_on(fd_limit=1e-6, filter_kind="none", low=None, high=None, regress_motion=0,
                      global_signal=False, before=0, after=0)
    jitter = np.zeros((40, 6))
    jitter[1:30:2, 0] = 0.1
    result = steps.preprocess(data, AFFINE, s, mask=mask, motion_params=jitter)
    assert any("fewer than 2/3" in w for w in result.warnings)


def test_notch_outside_the_band_warns(small):
    data, mask = small
    result = steps.preprocess(data, AFFINE, everything_on(notch=[(0.2, 0.02)]), mask=mask)
    assert any("outside the kept band" in w for w in result.warnings)


# -- S17 ------------------------------------------------------------------------

WHOLE = ("motion", "motion_params", "slice_times", "censor_left_out", "global_series")


def longest_list(value):
    if isinstance(value, dict):
        return max([0] + [longest_list(v) for k, v in value.items() if k not in WHOLE])
    if isinstance(value, list):
        here = len(value) if all(isinstance(v, (int, float)) for v in value) else 0
        return max([here] + [longest_list(v) for v in value])
    return 0


def test_record_repeats_the_result():
    data = made_scan((12, 12, 8), 120, 70)
    mask = inner_mask((12, 12, 8))
    first = steps.preprocess(data, AFFINE, everything_on(), mask=mask)
    record = json.loads(json.dumps(first.record, allow_nan=False))
    assert longest_list(record) <= 100
    settings = steps.PreprocessSettings.from_mapping(record["settings"])
    assert settings == everything_on()
    second = steps.preprocess(data, AFFINE, settings, mask=mask)
    assert np.array_equal(first.series, second.series)
    assert np.array_equal(first.cleaned, second.cleaned, equal_nan=True)


def test_cancel_at_each_stage(small):
    data, mask = small
    labels = []
    steps.preprocess(data, AFFINE, everything_on(), mask=mask,
                     progress=lambda text, fraction: labels.append((text, fraction)))
    assert all(0.0 <= f <= 1.0 for _, f in labels)
    stages = list(dict.fromkeys(text for text, _ in labels))[:-1]
    for name in ("leave out", "slice timing", "realign", "spikes", "smoothing", "model", "clean"):
        assert name in stages
    for stage in stages:
        event = threading.Event()

        def progress(text, fraction, stage=stage, event=event):
            if text == stage:
                event.set()

        with pytest.raises(Cancelled):
            steps.preprocess(data, AFFINE, everything_on(), mask=mask, progress=progress, cancel=event)


def test_cancel_of_the_other_functions(small):
    _, mask = small
    event = threading.Event()
    event.set()
    curve = wave(5, 50)
    settings = steps.PreprocessSettings("rest", TR)
    calls = [
        lambda: steps.defaults("rest", TR, 100, cancel=event),
        lambda: steps.preview(curve, settings, cancel=event),
        lambda: steps.find_peaks(curve, TR, cancel=event),
        lambda: steps.place_mask(mask, AFFINE, mask.shape, AFFINE, cancel=event),
        lambda: steps.place_atlas(mask.astype(int), AFFINE, mask.shape, AFFINE, cancel=event),
        lambda: steps.align_atlas(mask, AFFINE, mask, AFFINE, cancel=event),
    ]
    for call in calls:
        with pytest.raises(Cancelled):
            call()


# -- S9 -------------------------------------------------------------------------

def test_preview_uses_the_same_model():
    curve = 100.0 + 5.0 * wave(16) + 5.0 * wave(120)
    keep = np.ones(N, dtype=bool)
    keep[50:54] = False
    s = steps.defaults("rest", TR, N)
    out = steps.preview(curve, s, censor=keep)
    model = clean.build_model(N, TR, s.filter, drift=None, leave_out=~keep)
    assert np.array_equal(out.after, clean.clean(curve[None], model).data[0].astype(float))
    assert np.array_equal(out.before, curve)
    low, high = np.argmin(np.abs(out.freqs - 0.02)), np.argmin(np.abs(out.freqs - 0.15))
    assert out.power_after[high] < 0.05 * out.power_before[high]
    assert out.power_after[low] > 0.8 * out.power_before[low]
    json.dumps(out.record, allow_nan=False)


def test_preview_speed():
    rng = np.random.default_rng(3)
    curve = rng.normal(100.0, 1.0, 1000)
    s = steps.PreprocessSettings("rest", TR, filter_kind="band", low=0.01, high=0.1, regress_motion=24)
    params = rng.normal(0.0, 0.01, (1000, 6))
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        steps.preview(curve, s, motion_params=params)
        best = min(best, time.perf_counter() - start)
    assert best < 0.2


def test_find_peaks_strongest_first():
    n = 256
    rng = np.random.default_rng(5)
    t = np.arange(n)
    curve = 50.0 + 0.05 * t + rng.normal(0.0, 0.1, n)
    curve += 2.0 * np.sin(2 * np.pi * 20 * t / n) + 1.0 * np.sin(2 * np.pi * 60 * t / n)
    peaks = steps.find_peaks(curve, TR)
    assert np.allclose(peaks.freqs[:2], [20 / (n * TR), 60 / (n * TR)])
    assert (np.diff(peaks.power) <= 0).all()
    json.dumps(peaks.record, allow_nan=False)
    assert steps.find_peaks(np.linspace(1.0, 2.0, 100), TR).freqs.size == 0


def test_peak_of_a_small_wave_on_a_large_offset():
    n = 256
    peaks = steps.find_peaks(1e12 + (-1.0) ** np.arange(n), TR)
    assert np.isclose(peaks.freqs[0], 0.5 / TR)


@pytest.mark.parametrize("level", [1.0, 1e4, 1e12])
def test_no_peak_in_a_constant_or_a_straight_line(level):
    n = 256
    for curve in (np.full(n, level), level * (1.0 + np.arange(n) / n), level * (1.0 - np.arange(n) / 7.0)):
        assert steps.find_peaks(curve, TR).freqs.size == 0


# -- S10, S11, S12, S13, S18 ----------------------------------------------------

def oblique_affine():
    return resample.compose(translation=(1.0, -2.0, 0.5), rotation=(0.15, -0.1, 0.3),
                            scale=(0.4, 0.4, 0.5))


def box(shape, low, high):
    out = np.zeros(shape, dtype=np.uint8)
    out[tuple(slice(a, b) for a, b in zip(low, high))] = 1
    return out


def blob():
    """A lopsided body of two boxes."""
    return box((30, 30, 24), (6, 8, 6), (22, 20, 16)) | box((30, 30, 24), (10, 18, 8), (16, 25, 14))


def world_center(mask, affine):
    return affine[:3, :3] @ np.argwhere(mask).mean(axis=0) + affine[:3, 3]


def test_mask_and_atlas_on_an_oblique_scan():
    grid = oblique_affine()
    shape = (20, 20, 12)
    scan_to_anatomy = resample.compose(translation=(0.6, -0.4, 0.3), rotation=(0.0, 0.05, 0.1))
    # anatomy grid: the scan grid carried into the anatomy world, so the truth is known voxel by voxel
    anatomy = scan_to_anatomy @ grid
    truth = box(shape, (4, 5, 2), (15, 16, 9))
    before = truth.copy()
    placed = steps.place_mask(truth, anatomy, shape, grid, scan_to_anatomy=scan_to_anatomy)
    assert np.array_equal(placed.mask, truth) and np.array_equal(truth, before)
    assert len(placed.id) == 12
    json.dumps(placed.record, allow_nan=False)

    atlas = truth.astype(np.int32) * 1
    atlas[10:15, 5:16, 2:9] *= 2
    atlas[19, 19, 11] = 0
    far = np.zeros((40, 20, 12), dtype=np.int32)
    far[:20] = atlas
    far[30:32, 2:4, 2:4] = 3  # beyond the scan
    out = steps.place_atlas(far, anatomy, shape, grid, scan_to_anatomy=scan_to_anatomy,
                            mask=placed.mask, table={1: "front", 2: "back", 3: "tail", 4: "none"})
    assert np.array_equal(out.labels, atlas)
    by_name = {r["name"]: r for r in out.regions}
    assert by_name["front"]["voxels"] == int((atlas == 1).sum()) and not by_name["front"]["lost"]
    assert by_name["tail"]["lost"] and by_name["tail"]["in_atlas"]
    assert by_name["none"]["lost"] and not by_name["none"]["in_atlas"]
    assert "tail" in out.warnings[0]
    assert out.mask_covered == 1.0
    json.dumps(out.record, allow_nan=False)


def test_mask_and_atlas_refusals():
    mask = box((10, 10, 10), (2, 2, 2), (6, 6, 6))
    away = np.eye(4)
    away[:3, 3] = 100.0
    with pytest.raises(ValueError, match="No voxel of the mask"):
        steps.place_mask(mask, AFFINE, mask.shape, AFFINE, scan_to_anatomy=away)
    with pytest.raises(ValueError, match="No voxel of the labels lies on this scan"):
        steps.place_atlas(mask, AFFINE, mask.shape, AFFINE, scan_to_anatomy=away)
    other = box((10, 10, 10), (7, 7, 7), (9, 9, 9))
    with pytest.raises(ValueError, match="inside the mask"):
        steps.place_atlas(mask, AFFINE, mask.shape, AFFINE, mask=other)
    with pytest.raises(ValueError, match="table"):
        steps.place_atlas(mask, AFFINE, mask.shape, AFFINE, table=["a"])


def test_align_there_and_back():
    template = blob()
    template_affine = np.diag([0.4, 0.4, 0.4, 1.0])
    truth = resample.compose(translation=(1.2, -0.8, 0.5), rotation=(0.05, -0.08, 0.2))
    anatomy_affine = truth @ template_affine  # the same voxels, at the true place in the anatomy world
    out = steps.align_atlas(template, anatomy_affine, template, template_affine)
    assert out.partial and out.dice > 0.95
    there = out.template_to_anatomy
    center = world_center(template, template_affine)
    moved = there[:3, :3] @ center + there[:3, 3]
    assert np.allclose(moved, world_center(template, anatomy_affine), atol=0.2)
    back = np.linalg.inv(there)
    assert np.allclose(back[:3, :3] @ moved + back[:3, 3], center)

    # from a start by hand: the returned matrix is still the whole way
    start = resample.compose(translation=(1.0, -0.6, 0.4), rotation=(0.0, 0.0, 0.15))
    again = steps.align_atlas(template, anatomy_affine, template, template_affine, start=start)
    assert again.dice > 0.95
    whole = again.template_to_anatomy
    assert np.allclose(whole[:3, :3] @ center + whole[:3, 3], moved, atol=0.2)

    placed = steps.place_atlas(template, template_affine, template.shape, anatomy_affine,
                               atlas_to_anatomy=there)
    overlap = 2.0 * (placed.labels & template).sum() / (placed.labels.sum() + template.sum())
    assert overlap > 0.95
    json.dumps(again.record, allow_nan=False)


# -- made precise: S2, S9, S1, S11, S13 -----------------------------------------

def from_json(record):
    return json.loads(json.dumps(record, allow_nan=False))


def test_record_keeps_101_slice_times_and_left_out_volumes():
    rng = np.random.default_rng(11)
    data = rng.normal(100.0, 1.0, (4, 4, 101, 300))
    mask = np.ones(data.shape[:3], dtype=bool)
    jitter = np.zeros((300, 6))
    jitter[1:240:2, 0] = 0.1
    s = steps.PreprocessSettings("rest", TR, smooth_mm=0, slice_times=tuple(np.arange(101) * TR / 101),
                                 before=0, after=0)
    first = steps.preprocess(data, AFFINE, s, mask=mask, motion_params=jitter)
    record = from_json(first.record)
    assert len(record["settings"]["slice_times"]) == 101
    assert len(record["censor_left_out"]) > 100
    assert record["censor_left_out"] == np.flatnonzero(~first.censor).tolist()
    settings = steps.PreprocessSettings.from_mapping(record["settings"])
    assert settings == s
    second = steps.preprocess(data, AFFINE, settings, mask=mask,
                              motion_params=np.array(record["motion_params"]))
    assert np.array_equal(first.series, second.series)
    assert np.array_equal(first.cleaned, second.cleaned, equal_nan=True)


def test_preview_repeats_from_the_record():
    rng = np.random.default_rng(12)
    curve = rng.normal(100.0, 1.0, 300)
    signal = rng.normal(100.0, 1.0, 300)
    params = rng.normal(0.0, 0.01, (300, 6))
    keep = np.ones(300, dtype=bool)
    keep[:260:2] = False
    s = steps.PreprocessSettings("rest", TR, filter_kind="high", low=0.01, regress_motion=6,
                                 global_signal=True)
    first = steps.preview(curve, s, motion_params=params, censor=keep, global_series=signal)
    record = from_json(first.record)
    assert len(record["censor_left_out"]) == 130 and len(record["global_series"]) == 300
    censor = np.ones(record["volumes"], dtype=bool)
    censor[record["censor_left_out"]] = False
    second = steps.preview(curve, steps.PreprocessSettings.from_mapping(record["settings"]),
                           motion_params=np.array(record["motion_params"]), censor=censor,
                           global_series=record["global_series"])
    assert np.array_equal(first.after, second.after)
    assert np.array_equal(first.power_after, second.power_after)


def test_preview_refuses_global_signal_without_its_series(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("a calculation started")

    monkeypatch.setattr(clean, "build_model", never)
    s = steps.PreprocessSettings("rest", TR, global_signal=True)
    with pytest.raises(ValueError, match="global_series"):
        steps.preview(wave(5, 50), s)


def test_peak_over_a_zero_median(monkeypatch):
    power = np.zeros((65, 1))
    power[20, 0] = 5.0
    power[40, 0] = 1e-12  # below 1e-9 of the largest power
    freqs = np.fft.rfftfreq(128, d=TR)

    class Made:
        def record(self):
            return {"kind": "made"}

    made = Made()
    made.freqs, made.power = freqs, power
    monkeypatch.setattr(steps._rest, "spectra", lambda series, tr: made)
    peaks = steps.find_peaks(np.random.default_rng(13).normal(0.0, 1.0, 128), TR)
    assert peaks.freqs.tolist() == [freqs[20]] and np.isnan(peaks.ratio).all()
    assert from_json(peaks.record)["peaks"][0]["ratio"] is None


def test_cancel_set_inside_the_last_progress_call(small):
    data, mask = small
    curve = wave(5, 50)
    settings = steps.PreprocessSettings("rest", TR)
    labels = mask.astype(int)
    calls = [
        lambda **kw: steps.defaults("rest", TR, 100, **kw),
        lambda **kw: steps.preprocess(data, AFFINE, everything_on(), mask=mask, **kw),
        lambda **kw: steps.preview(curve, settings, **kw),
        lambda **kw: steps.find_peaks(curve, TR, **kw),
        lambda **kw: steps.place_mask(mask, AFFINE, mask.shape, AFFINE, **kw),
        lambda **kw: steps.place_atlas(labels, AFFINE, mask.shape, AFFINE, **kw),
        lambda **kw: steps.align_atlas(mask, AFFINE, mask, AFFINE, **kw),
    ]
    for call in calls:
        seen = []
        call(progress=lambda text, fraction: seen.append(text))
        event, count = threading.Event(), []

        def progress(text, fraction, last=len(seen), event=event, count=count):
            count.append(text)
            if len(count) == last:
                event.set()

        with pytest.raises(Cancelled):
            call(progress=progress, cancel=event)
        assert len(count) == len(seen)


def test_label_0_in_the_table_is_no_region():
    mask = box((10, 10, 10), (2, 2, 2), (6, 6, 6))
    out = steps.place_atlas(mask, AFFINE, mask.shape, AFFINE, table={0: "background", 1: "body"})
    assert [r["label"] for r in out.regions] == [1]
    assert out.warnings == ()
    assert "background" in steps.place_atlas.__doc__


def test_grid_affines_are_described():
    for function in (steps.preprocess, steps.place_mask, steps.place_atlas, steps.align_atlas):
        assert "voxel to" in " ".join(function.__doc__.split())


# -- made precise after the second review: S1, S2, S7, S9, S17 ------------------

CALCULATIONS = CALLS + [(rest, "spectra"), (study_mask, "scan_mask"), (study_mask, "master_id"),
                        (resample, "labels_on_scan"), (resample, "mask_affine"),
                        (distortion, "correct_file"), (slicetiming, "correct_file"), (motion, "realign_file"),
                        (preprocess, "smooth_file"), (clean, "clean_file")]


def frozen(array):
    array.setflags(write=False)
    return array


@functools.lru_cache(maxsize=None)
def on_disk():
    """Files of the file functions, made once; the folder of them is removed when the run ends."""
    root = tempfile.TemporaryDirectory()
    folder = os.path.join(root.name, "run")
    os.mkdir(folder)
    volumes = np.random.default_rng(21).normal(100.0, 1.0, (6, 6, 4, 40))
    body = made_scan((12, 12, 8), 40, 24, signal=10.0 * wave(6, 40))  # the data of ``small``
    paths = {"root": root, "folder": folder, "out": os.path.join(root.name, "moved.nii")}
    for name, data, affine in (("source", volumes, np.diag([0.3, 0.3, 0.3, 1.0])),
                               ("series", body, AFFINE)):
        paths[name] = os.path.join(root.name, name + ".nii")
        nib.save(nib.Nifti1Image(data, affine), paths[name])
    return paths


def valid_arguments():
    """Arguments that every public function accepts; the arrays are read-only."""
    mask = frozen(box((6, 6, 4), (1, 1, 1), (5, 5, 3)))
    affine = frozen(np.diag([0.3, 0.3, 0.3, 1.0]))
    curve = frozen(100.0 + wave(5, 40))
    on_scan = steps.PreprocessSettings("rest", TR, global_signal=True, label_signal=[(1, "CSF")])
    files = on_disk()
    return {
        "preprocess_files": dict(source=files["source"], affine=affine, settings=on_scan,
                                 folder=files["folder"], mask=mask, motion_params=frozen(np.zeros((40, 6))),
                                 cycle=40.0, keep_unsmoothed=True, labels=mask),
        "realign_held_file": dict(source=files["series"], out=files["out"],
                                  voxel=frozen(np.full(3, VOXEL)), reference="mean"),
        "defaults": dict(mode="rest", tr=TR, n=100, cycle=40.0),
        "preprocess": dict(data=frozen(np.random.default_rng(21).normal(100.0, 1.0, (6, 6, 4, 40))),
                           affine=affine, settings=on_scan, mask=mask, motion_params=frozen(np.zeros((40, 6))),
                           cycle=40.0, keep_unsmoothed=True, labels=mask),
        "preview": dict(series_1d=curve, settings=on_scan, motion_params=frozen(np.zeros((40, 6))),
                        censor=frozen(np.ones(40, dtype=bool)), global_series=curve,
                        label_series=frozen(100.0 + wave(9, 40)[None])),
        "find_peaks": dict(series_1d=curve, tr=TR),
        "motion_corrected": dict(data=frozen(np.random.default_rng(22).normal(100.0, 1.0, (6, 6, 4, 40))),
                                 affine=affine, settings=on_scan, motion=frozen(np.zeros((40, 6)))),
        "place_mask": dict(master=mask, master_affine=affine, shape=mask.shape, affine=affine,
                           scan_to_anatomy=affine_one()),
        "place_atlas": dict(labels=mask, labels_affine=affine, shape=mask.shape, affine=affine,
                            atlas_to_anatomy=affine_one(), scan_to_anatomy=[affine_one()], mask=mask,
                            table={1: "body"}),
        "align_atlas": dict(anatomy_mask=mask, anatomy_affine=affine, template_mask=mask,
                            template_affine=affine, start=affine_one()),
    }


def affine_one():
    return frozen(np.eye(4))


@pytest.mark.parametrize("function", sorted(valid_arguments()))
def test_valid_arguments_are_accepted_and_not_changed(function):
    getattr(steps, function)(**valid_arguments()[function])


def test_records_of_find_peaks_hold_the_modules():
    record = from_json(steps.find_peaks(100.0 + wave(16), TR).record)
    assert set(record["modules"]) == {"clean", "spectra"}
    assert record["modules"]["clean"]["drift"] == 1
    assert record["modules"]["spectra"]["kind"] == "spectra"


def test_peaks_over_a_steep_trend_and_none_in_a_line_or_a_constant():
    n = 256
    t = np.arange(n)
    trend = 1e7 * t / n
    peaks = steps.find_peaks(trend + np.sin(2 * np.pi * 20 * t / n), TR)
    assert np.isclose(peaks.freqs[0], 20 / (n * TR))
    for curve in (trend, np.full(n, 1e7), np.zeros(n)):
        out = steps.find_peaks(curve, TR)
        assert out.freqs.size == 0 and from_json(out.record)["peaks"] == []


def test_records_of_placements_repeat_the_call():
    mask = box((10, 10, 10), (2, 2, 2), (6, 6, 6))
    shift = resample.compose(translation=(0.03, 0.0, 0.0))
    steps_of_the_way = [shift] * 8  # more than 100 numbers
    first = steps.place_atlas(mask, AFFINE, mask.shape, AFFINE, scan_to_anatomy=steps_of_the_way,
                              atlas_to_anatomy=shift, table={1: "body"})
    r = from_json(first.record)
    second = steps.place_atlas(mask, r["labels_affine"], r["shape"], r["affine"],
                               atlas_to_anatomy=r["atlas_to_anatomy"], scan_to_anatomy=r["scan_to_anatomy"],
                               table={int(k): v for k, v in r["table"].items()})
    assert np.array_equal(first.labels, second.labels) and first.regions == second.regions
    placed = steps.place_mask(mask, AFFINE, mask.shape, AFFINE, scan_to_anatomy=shift)
    r = from_json(placed.record)
    again = steps.place_mask(mask, r["master_affine"], r["shape"], r["affine"],
                             scan_to_anatomy=r["scan_to_anatomy"])
    assert np.array_equal(placed.share, again.share)


def test_only_dvars_marks_count_without_motion(small):
    data, mask = small
    result = steps.preprocess(data, AFFINE, everything_on(motion=False, regress_motion=0), mask=mask)
    assert result.fd is None
    slice_timed = slicetiming.correct(data[..., 2:], list(everything_on().slice_times), TR).data
    marked = common.dvars(slice_timed, mask, z_limit=2.5).value["marked"]
    assert np.flatnonzero(~result.censor).tolist() == sorted(marked)


@pytest.mark.parametrize("function", ["place_mask", "place_atlas"])
def test_shape_as_list_or_array(function):
    for shape in ([6, 6, 4], np.array([6, 6, 4])):
        arguments = valid_arguments()[function]
        arguments["shape"] = shape
        assert getattr(steps, function)(**arguments).record["shape"] == [6, 6, 4]


@pytest.mark.parametrize("changes, match", [
    (dict(filter_kind="band", low=0.05, high=0.0501), "^high:.*low.*frequency step"),
    (dict(notch=[(0.5 / TR, 0.02)]), "^notch:.*half the sampling rate"),
])
def test_filter_that_does_not_fit_the_run_is_refused_by_preprocess(small, changes, match):
    data, mask = small
    settings = steps.PreprocessSettings("rest", TR, motion=False, **changes)
    with pytest.raises(ValueError, match=match):
        steps.preprocess(data, AFFINE, settings, mask=mask)


def test_band_with_low_above_high_is_named():
    with pytest.raises(ValueError, match="^low:"):
        steps.PreprocessSettings("rest", TR, filter_kind="band", low=0.1, high=0.05)


def test_empty_automatic_mask_is_refused():
    settings = steps.PreprocessSettings("rest", TR, motion=False)
    with pytest.raises(ValueError, match="^mask:.*empty"):
        steps.preprocess(np.zeros((6, 6, 4, 40)), np.diag([0.3, 0.3, 0.3, 1.0]), settings)


def test_preview_refuses_motion_regression_without_parameters(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("a calculation started")

    monkeypatch.setattr(clean, "build_model", never)
    s = steps.PreprocessSettings("rest", TR, regress_motion=6)
    with pytest.raises(ValueError, match="^regress_motion:"):
        steps.preview(wave(5, 50), s)


@pytest.mark.parametrize("tr, n, limit", [(47.5, 10, "47.5"), (49.0, 10, "47.5"), (50.0, 10, "47.5"),
                                          (49.75, 100, "49.75")])
def test_rest_defaults_name_the_tr_limit_of_the_run_length(tr, n, limit):
    with pytest.raises(ValueError, match=r"^tr: .*allowed: below %s s," % re.escape(limit)):
        steps.defaults("rest", tr, n)


@pytest.mark.parametrize("tr, n", [(47.4, 10), (49.7, 100)])
def test_rest_defaults_accept_a_tr_below_the_limit(tr, n):
    s = steps.defaults("rest", tr, n)
    assert s.low < s.high < 0.5 / tr


@pytest.mark.parametrize("tr", [64.0, 100.0])
def test_task_defaults_refuse_a_tr_without_room_for_the_high_pass(tr):
    with pytest.raises(ValueError, match="^tr:"):
        steps.defaults("task", tr, 100)


# -- S1, S17: every argument and setting of every public entry x every wrong value ---

HUGE = 10 ** 400
FIELDS = [f.name for f in dataclasses.fields(steps.PreprocessSettings)]


def matrix_with(row, column, value):
    out = np.eye(4).tolist()
    out[row][column] = value
    return out


def filled(shape, value):
    """Ones of ``shape`` with ``value`` in the first place."""
    out = np.ones(shape, dtype=np.result_type(float, type(value)))
    out.flat[0] = value
    return out


# Wrong values for every kind; each is made anew for its case (an iterator is read once).
ANY = {
    "none": lambda: None, "text": lambda: "x", "empty_text": lambda: "", "digits": lambda: "1",
    "bytes": lambda: b"1", "empty_bytes": lambda: bytearray(), "true": lambda: True,
    "nan": lambda: np.nan, "inf": lambda: np.inf, "minus_inf": lambda: -np.inf, "huge": lambda: HUGE,
    "complex": lambda: 1j, "numpy_complex": lambda: np.complex128(1 + 2j), "empty_list": lambda: [],
    "empty_mapping": lambda: {}, "mapping": lambda: {0: 1.0, 1: 0.5},
    "iterator": lambda: iter(["a", "b"]),
}
RAGGED = [[1.0, 2.0], [3.0]]


def array_values(shape, short):
    """Wrong values of an array of ``shape``; ``short`` is a shape of the wrong length."""
    return {
        "scalar": lambda: 5.0, "one_dimension_more": lambda: np.ones(shape + (2,)),
        "one_dimension_less": lambda: np.ones(shape[1:]), "wrong_length": lambda: np.ones(short),
        "empty": lambda: np.ones((0,) + shape[1:]), "nan_inside": lambda: np.full(shape, np.nan),
        "inf_inside": lambda: np.full(shape, np.inf), "complex_array": lambda: 1j * np.ones(shape),
        "text_array": lambda: np.full(shape, "1"), "object_array": lambda: np.full(shape, HUGE),
        "ragged": lambda: RAGGED,
    }


AFFINE_VALUES = {
    "3x3": lambda: np.eye(3), "zeros": lambda: np.zeros((4, 4)), "one_row": lambda: np.ones(4),
    "nan_inside": lambda: matrix_with(0, 3, np.nan), "inf_inside": lambda: matrix_with(1, 1, np.inf),
    "huge_inside": lambda: matrix_with(0, 0, HUGE), "text_inside": lambda: matrix_with(0, 0, "1"),
    "complex_inside": lambda: matrix_with(0, 0, 1 + 2j), "complex_array": lambda: np.eye(4) * (1 + 1j),
    "last_row": lambda: matrix_with(3, 0, 1.0), "ragged": lambda: RAGGED,
}
KINDS = {
    "real": {"array": lambda: np.ones(2), "array_of_one": lambda: np.array([1.0]), "list": lambda: [1.0]},
    "whole": {"fraction": lambda: 1.5, "float": lambda: 2.0, "array": lambda: np.array([2])},
    "bool": {"zero": lambda: 0, "one": lambda: 1, "array": lambda: np.array([True])},
    "choice": {"other": lambda: "other", "number": lambda: 0, "array": lambda: np.array(["rest", "task"])},
    "numbers": {"scalar": lambda: 0.5, "nan_inside": lambda: [np.nan], "inf_inside": lambda: [np.inf],
                "huge_inside": lambda: [HUGE], "text_inside": lambda: ["1"], "true_inside": lambda: [True],
                "complex_inside": lambda: [np.complex128(1 + 1j)], "none_inside": lambda: [None],
                "two_dimensions": lambda: [[0.0, 1.0]]},
    "pairs": {"scalar": lambda: 0.05, "not_nested": lambda: [0.05], "one": lambda: [(0.05,)],
              "three": lambda: [(0.05, 0.01, 0.02)], "text_inside": lambda: [("0.05", "0.01")],
              "text_item": lambda: [""], "bytes_item": lambda: [b"ab"], "mapping_item": lambda: [{1: 1, 2: 2}],
              "mapping_of_pairs": lambda: {(0.05, 0.01): 1}, "negative": lambda: [(0.05, -0.01)],
              "zero": lambda: [(0.0, 0.01)], "nan_inside": lambda: [(np.nan, 0.01)],
              "inf_inside": lambda: [(0.05, np.inf)], "huge_inside": lambda: [(HUGE, 0.01)],
              "none_inside": lambda: [(None, 0.01)], "true_inside": lambda: [(True, 0.01)],
              "complex_inside": lambda: [(np.complex128(1 + 1j), 0.01)]},
    "series": dict(array_values((40,), 5), text_array=lambda: np.full(40, "a"),
                   byte_values=lambda: bytearray(range(40))),
    "label_series": array_values((1, 40), (1, 39)),
    "labels": {"number": lambda: [1], "no_name": lambda: [(1,)], "empty_name": lambda: [(1, " ")],
               "name_first": lambda: [("CSF", 1)], "zero": lambda: [(0, "CSF")],
               "below": lambda: [(-1, "CSF")], "fraction": lambda: [(1.5, "CSF")],
               "true_inside": lambda: [(True, "CSF")], "twice": lambda: [(1, "a"), (1, "b")]},
    "word": {"number": lambda: 1, "list": lambda: ["CSF"]},
    "censor": dict(array_values((40,), 39), wrong_length_bool=lambda: np.ones(39, dtype=bool), numbers=lambda: np.ones(40, dtype=int),
                   nothing_kept=lambda: np.zeros(40, dtype=bool)),
    "motion": dict(array_values((40, 6), (39, 6)), five_columns=lambda: np.zeros((40, 5))),
    "data": array_values((6, 6, 4, 40), (6, 6, 4)),
    "mask": dict(array_values((6, 6, 4), (6, 6, 3)), no_voxel=lambda: np.zeros((6, 6, 4)),
                 nan_in_one=lambda: filled((6, 6, 4), np.nan)),
    "affine": AFFINE_VALUES,
    "transform": dict(AFFINE_VALUES, list_with_3x3=lambda: [np.eye(4), np.eye(3)],
                      list_with_nan=lambda: [matrix_with(0, 0, np.nan)]),
    "shape": {"two": lambda: (6, 6), "four": lambda: (6, 6, 4, 1), "zero": lambda: (6, 6, 0),
              "negative": lambda: (6, -6, 4), "fraction": lambda: (6, 6, 2.5), "huge_inside": lambda: (6, HUGE, 4),
              "nan_inside": lambda: (6, np.nan, 4), "true_inside": lambda: (6, True, 4), "scalar": lambda: 6,
              "set": lambda: {4, 5, 6}, "two_dimensions": lambda: np.array([[6, 6, 4]]),
              "floats": lambda: np.array([6.0, 6.0, 4.0])},
    "table": {"list": lambda: ["body"], "background_only": lambda: {0: "background"},
              "negative": lambda: {-1: "body"}, "text_key": lambda: {"1": "body"},
              "true_key": lambda: {True: "body"}, "no_name": lambda: {1: None}},
    "object": {"number": lambda: 1, "settings_as_mapping": lambda: {"mode": "rest", "tr": TR}},
    "source": {"number": lambda: 1, "array": lambda: np.ones((6, 6, 4, 40)),
               "compressed": lambda: "scan.nii.gz"},
    "folder": {"number": lambda: 1, "absent": lambda: os.path.join(on_disk()["folder"], "absent"),
               "a_file": lambda: on_disk()["source"]},
    "out": {"number": lambda: 1, "compressed": lambda: os.path.join(on_disk()["folder"], "a.nii.gz"),
            "no_folder": lambda: os.path.join(on_disk()["folder"], "absent", "a.nii"),
            "the_source": lambda: on_disk()["series"]},
    "voxel": {"scalar": lambda: 0.3, "two": lambda: np.ones(2), "four": lambda: np.ones(4),
              "zero": lambda: [0.0, 0.3, 0.3], "below": lambda: [-0.3, 0.3, 0.3],
              "nan_inside": lambda: [np.nan, 0.3, 0.3], "true_inside": lambda: [True, True, True],
              "text_inside": lambda: ["1", "1", "1"]},
    "hook": {"number": lambda: 1},
}

OPTIONAL = "optional"  # None means "not given"

# A setting: its kind, then what is below and above its range.
SETTINGS = {
    "reversed_scan": ("object", OPTIONAL, {"zero_id": [0, 1], "bad_reco": [2, False], "short": [2]}),
    "mode": ("choice", {}), "tr": ("real", {"zero": 0, "below": -1.0}),
    "leave_out": ("whole", {"below": -1}), "motion": ("bool", {}),
    "motion_reference": ("choice", {"below": -1}), "slice_times": ("numbers", {"below": [-0.1], "above": [TR]}),
    "slice_axis": ("whole", {"below": -1, "above": 3}), "slice_reference": ("choice", {"below": -0.1, "above": TR}),
    "smooth_mm": ("real", {"below": -0.1, "above": 5.1}), "filter_kind": ("choice", {}),
    "low": ("real", {"zero": 0, "below": -0.01, "above": 1.0}),
    "high": ("real", {"zero": 0, "below": -0.01, "above": 0.3}), "notch": ("pairs", {}),
    "regress_motion": ("whole", {"below": -6, "above": 30, "between": 7}), "global_signal": ("bool", {}),
    "spikes": ("bool", {}), "fd_limit": ("real", {"zero": 0, "below": -0.05}),
    "radius_mm": ("real", {"zero": 0, "below": -5.0}), "dvars_z": ("real", {"limit": 1, "below": 0}),
    "before": ("whole", {"below": -1, "above": 6}), "after": ("whole", {"below": -1, "above": 6}),
    "label_signal": ("labels", {}), "label_source": ("word", {}), "normalize": ("choice", {}),
}
HOOKS = {"progress": ("hook", OPTIONAL), "cancel": ("hook", OPTIONAL)}
FUNCTIONS = {
    "defaults": {"mode": ("choice", {}), "tr": ("real", {"zero": 0, "below": -1.0, "above": 100.0}),
                 "n": ("whole", {"below": 9}), "cycle": ("real", OPTIONAL, {"zero": 0, "below": -1.0})},
    "preprocess": {"reversed_series": ("object", OPTIONAL, {"wrong_grid": np.ones((6, 6, 5))}),
                   "phase_axis": ("whole", OPTIONAL, {"below": -1, "above": 3}),
                   "move_mask": ("bool",),
                   "data": ("data",), "affine": ("affine",), "settings": ("object",), "mask": ("mask", OPTIONAL),
                   "motion_params": ("motion", OPTIONAL), "cycle": ("real", OPTIONAL, {"zero": 0, "below": -1.0}),
                   "keep_unsmoothed": ("bool",), "prior": ("object", OPTIONAL), "species": ("word",),
                   "labels": ("mask", {"negative": -np.ones((6, 6, 4)),
                                       "fraction": np.full((6, 6, 4), 1.5)})},
    "preview": {"series_1d": ("series",), "settings": ("object",), "motion_params": ("motion", OPTIONAL),
                "censor": ("censor", OPTIONAL), "global_series": ("series", {"longer": np.ones(41),
                                                                             "shorter": np.ones(39)}),
                "label_series": ("label_series", {"two_labels": np.ones((2, 40))})},
    "find_peaks": {"series_1d": ("series",), "tr": ("real", {"zero": 0, "below": -1.0})},
    "motion_corrected": {"data": ("data",), "affine": ("affine",), "settings": ("object",),
                         "motion": ("motion",)},
    "place_mask": {"master": ("mask",), "master_affine": ("affine",), "shape": ("shape",), "affine": ("affine",),
                   "scan_to_anatomy": ("transform", OPTIONAL)},
    "place_atlas": {"labels": ("mask", {"negative": -np.ones((6, 6, 4)), "fraction": np.full((6, 6, 4), 1.5)}),
                    "labels_affine": ("affine",), "shape": ("shape",), "affine": ("affine",),
                    "atlas_to_anatomy": ("transform", OPTIONAL), "scan_to_anatomy": ("transform", OPTIONAL),
                    "mask": ("mask", OPTIONAL), "table": ("table", OPTIONAL)},
    "align_atlas": {"anatomy_mask": ("mask", {"below": -np.ones((6, 6, 4))}), "anatomy_affine": ("affine",),
                    "template_mask": ("mask", {"below": -np.ones((6, 6, 4))}), "template_affine": ("affine",),
                    "start": ("affine", OPTIONAL)},
    "realign_held_file": {"source": ("source",), "out": ("out",), "voxel": ("voxel",),
                          "reference": ("choice", {"below": -1, "above": 40}),
                          "floating": ("bool",)},
}
# preprocess_files takes the arguments of preprocess with a file in place of the data, and a folder.
FUNCTIONS["preprocess_files"] = dict(
    {name: row for name, row in FUNCTIONS["preprocess"].items() if name != "data"},
    source=("source",), folder=("folder",))
ENTRIES = {name: dict(arguments, **HOOKS) for name, arguments in FUNCTIONS.items()}
ENTRIES["PreprocessSettings"] = ENTRIES["from_mapping settings"] = SETTINGS
ENTRIES["from_mapping"] = {"mapping": ("object",)}


def allowed(entry, name, value):
    """Why the value is right for this argument after all, or None."""
    row = ENTRIES[entry][name]
    kind = row[0]
    if value == "none" and (OPTIONAL in row or name in ("slice_times", "notch", "radius_mm")):
        return "not given, or no notch"
    if entry == "motion_corrected" and name == "motion":
        return "refused by the name of preprocess, motion_params (tested below)"
    if kind == "bool" and value == "true":
        return "a bool setting"
    if name == "notch" and value == "empty_list":
        return "no notch"
    if name == "slice_times" and value == "empty_list":
        return "the number of slices is known to preprocess only, which refuses it (tested below)"
    if name == "label_signal" and value == "empty_list":
        return "no label"
    if name in ("label_source", "species") and value in ("text", "empty_text", "digits"):
        return "a name"
    if kind == "transform" and value == "empty_list":
        return "an empty list of transforms: the same world"
    if (value == "wrong_length" and name in ("master", "labels", "anatomy_mask", "template_mask")
            and entry not in ("preprocess", "preprocess_files")):
        return "a volume of its own grid: any size"
    if value == "number" and name in ("motion_reference", "slice_reference", "reference"):
        return "0 is the first volume, or the time 0 s"
    if value == "settings_as_mapping" and entry == "from_mapping":
        return "a mapping of settings is what from_mapping takes"
    return None


def wrong_values(entry, name):
    row = ENTRIES[entry][name]
    out = dict(ANY, **KINDS[row[0]])
    for part in row[1:]:
        if isinstance(part, dict):
            out.update({key: (lambda v=v: v) for key, v in part.items()})
    return out


def product():
    for entry in sorted(ENTRIES):
        for name in ENTRIES[entry]:
            for value in wrong_values(entry, name):
                if not allowed(entry, name, value):
                    yield pytest.param(entry, name, value, id="%s-%s-%s" % (entry.replace(" ", "_"), name, value))


def test_the_table_names_every_argument_and_setting():
    public = [n for n in steps.__all__ if inspect.isfunction(getattr(steps, n))]
    assert sorted(public) == sorted(FUNCTIONS)
    for name in public:
        assert set(inspect.signature(getattr(steps, name)).parameters) == set(ENTRIES[name]), name
    assert set(SETTINGS) == set(FIELDS)


def call_with(entry, name, value):
    if entry in FUNCTIONS:
        arguments = valid_arguments()[entry]
        arguments[name] = value
        return getattr(steps, entry)(**arguments)
    if entry == "from_mapping":
        return steps.PreprocessSettings.from_mapping(value)
    values = dict(everything_on().as_dict(), **{name: value})
    if entry == "PreprocessSettings":
        return steps.PreprocessSettings(**values)
    return steps.PreprocessSettings.from_mapping(values)


AFFINE_TEXT = "4x4 affine"
MASK_TEXT = "3D array|at least one voxel"
SERIES_TEXT = "1D series"
BOOL_TEXT = "True or False"
# What the message of each argument must say after "allowed:": its range or its kind.
ALLOWED = {
    "mode": "'task', 'rest'", "tr": "seconds above 0|below [0-9.]+ s", "leave_out": "0 to n - 10",
    "motion": BOOL_TEXT, "global_signal": BOOL_TEXT, "spikes": BOOL_TEXT,
    "motion_reference": "'mean', 'first' or a volume index", "slice_times": r"from 0 to below tr \(2 s\)",
    "slice_axis": "0, 1 or 2", "slice_reference": "'first', 'middle' or a time in s from 0",
    "smooth_mm": r"0 \(off\) to 5 mm", "filter_kind": "'none', .*'band'", "low": "in Hz above 0|below high",
    "high": r"in Hz above 0|up to 1/\(2 tr\)", "notch": r"\(center, width\) pairs in Hz above 0",
    "regress_motion": "0, 6, 12 or 24", "fd_limit": "mm above 0", "radius_mm": "mm above 0",
    "dvars_z": "a number above 1", "before": "from 0 to 5", "after": "from 0 to 5", "n": "10 or more",
    "cycle": "s above 0", "settings": "a PreprocessSettings|the keys",
    "data": "4D array", "affine": AFFINE_TEXT, "master_affine": AFFINE_TEXT, "labels_affine": AFFINE_TEXT,
    "anatomy_affine": AFFINE_TEXT, "template_affine": AFFINE_TEXT, "start": AFFINE_TEXT,
    "scan_to_anatomy": AFFINE_TEXT, "atlas_to_anatomy": AFFINE_TEXT, "mask": MASK_TEXT, "master": MASK_TEXT,
    "anatomy_mask": MASK_TEXT, "template_mask": MASK_TEXT, "labels": MASK_TEXT,
    "motion_params": r"shape \([0-9]+, 6\)", "series_1d": SERIES_TEXT, "global_series": SERIES_TEXT,
    "censor": "booleans", "shape": "3 whole numbers above 0", "table": "label",
    "label_signal": "label number above 0, name", "label_source": "a text",
    "normalize": "'none', 'grand-mean', 'percent', 'zscore'", "species": "a text",
    "label_series": "finite values of shape",
    "progress": "callable", "cancel": r"threading\.Event", "keep_unsmoothed": BOOL_TEXT,
    "prior": "a Realigned of this series",
    "reversed_scan": "a scan and reconstruction number", "move_mask": BOOL_TEXT,
    "reversed_series": "3D or 4D array", "phase_axis": "0, 1 or 2",
    "source": "a Held or the path of an uncompressed", "folder": "an existing folder",
    "out": r"a \.nii file in an existing folder", "voxel": "3 sizes in mm above 0",
    "reference": "'mean', 'first' or a volume index", "floating": BOOL_TEXT,
}


@pytest.mark.parametrize("entry, name, value", list(product()))
def test_every_wrong_value_is_named_before_any_calculation(monkeypatch, entry, name, value):
    wrong = wrong_values(entry, name)[value]()
    started = []
    for module, call in CALCULATIONS:
        monkeypatch.setattr(module, call, lambda *a, call=call, **k: started.append(call))
    # an empty mapping has neither of the two keys that must be given
    named = "(mapping|mode|tr|settings)" if entry == "from_mapping" else name
    with pytest.raises(ValueError, match="^%s:" % named) as refusal:
        call_with(entry, name, wrong)
    assert started == []
    text = str(refusal.value)
    expected = "the keys|must be given" if entry == "from_mapping" else ALLOWED[name]
    assert re.search("allowed: .*(%s)" % expected, text, re.S), text


def test_slice_times_of_no_slice_are_refused_by_preprocess(small):
    data, mask = small
    with pytest.raises(ValueError, match="^slice_times:"):
        steps.preprocess(data, AFFINE, everything_on(slice_times=[]), mask=mask)


# -- S17: one refusal of every called module passes through ----------------------

def modules_that_steps_imports():
    """The modules of the package that steps.py imports, as ``quality.common``."""
    found = set()
    for node in ast.walk(ast.parse(inspect.getsource(steps))):
        if isinstance(node, ast.ImportFrom) and node.level:
            for alias in node.names:
                name = ".".join(part for part in (node.module, alias.name) if part)
                if importlib.util.find_spec("brkraw_fmri." + name) is not None:
                    found.add(name)
    return found


def preprocess_small(data, mask, settings=None, affine=AFFINE):
    return steps.preprocess(data, affine, settings or everything_on(), mask=mask)


def align_with_a_thin_product(data, mask):
    # start and the template affine are each regular, their product is singular for resample
    start = np.diag([1.0, 1.0, 1e-5, 1.0])
    return steps.align_atlas(mask, AFFINE, mask, AFFINE @ start, start=start)


def preprocess_with_a_product_that_is_not_affine(data, mask):
    # 1e-12 in the last row is within the tolerance of an affine; times a translation of 1e8 it is not
    affine = np.eye(4)
    affine[3, 0] = 1e-12
    params = np.zeros((data.shape[3], 6))
    params[:, 0] = 1e8
    return steps.preprocess(data, affine, everything_on(), mask=mask, motion_params=params)


# Real inputs that steps.py lets through and the module refuses: (module, function, text, call).
REFUSED_BY_THE_MODULE = [
    (clean, "build_model", "degrees of freedom",
     lambda data, mask: preprocess_small(data, mask, everything_on(low=0.1, high=0.12, regress_motion=24))),
    (resample, "mask_affine", "moving_affine is singular", align_with_a_thin_product),
    # the determinant of so small a voxel underflows to 0
    (space, "voxel_size", "finite, invertible",
     lambda data, mask: preprocess_small(data, mask, affine=np.diag([1e-110, 1e-110, 1e-110, 1.0]))),
    (common, "motion", "last row of every transform", preprocess_with_a_product_that_is_not_affine),
]
# A stand-in of the function refuses here. These cases show that steps.py passes a refusal on; they do
# not show that no real input reaches one.
REFUSED_BY_A_STAND_IN = [
    (distortion, "correct", lambda data, mask: steps.preprocess(
        data, AFFINE, everything_on(reversed_scan=(15, 1)), mask=mask,
        reversed_series=data[..., 0], phase_axis=1)),
    (motion, "realign", preprocess_small),
    (preprocess, "smooth", preprocess_small),
    (slicetiming, "correct", preprocess_small),
    (rest, "spectra", lambda data, mask: steps.find_peaks(100.0 + wave(5, 50), TR)),
    (study_mask, "scan_mask", lambda data, mask: steps.place_mask(mask, AFFINE, mask.shape, AFFINE)),
    (held, "time_stats", lambda data, mask: steps.preprocess_files(
        on_disk()["series"], AFFINE, everything_on(), on_disk()["folder"], mask=mask)),
]


# -- the signal of labels --------------------------------------------------------

LABEL_SHAPE, LABEL_N = (14, 14, 10), 120
CSF, VEIN = 7, 9
CSF_SIGNAL, VEIN_SIGNAL = wave(11, LABEL_N), wave(20, LABEL_N)


def label_grid():
    """CSF of 5 x 5 x 4 voxels, a vein of 12 in one row, which has no inner voxel."""
    out = np.zeros(LABEL_SHAPE, dtype=np.int32)
    out[2:7, 3:8, 3:7] = CSF
    out[1:13, 11, 5] = VEIN
    return out


def label_scan():
    """Noise around 1000; the CSF signal of 20 leaks with 6 into all of the gray matter."""
    grid = label_grid()
    data = 1000.0 + np.random.default_rng(3).normal(0.0, 1.0, LABEL_SHAPE + (LABEL_N,))
    data += 6.0 * CSF_SIGNAL
    data[grid == CSF] += 14.0 * CSF_SIGNAL
    data[grid == VEIN] += 9.0 * VEIN_SIGNAL - 6.0 * CSF_SIGNAL
    return data, grid


def label_settings(mode="rest", **more):
    values = dict(mode=mode, tr=TR, motion=False, spikes=False, smooth_mm=0.0, filter_kind="none")
    return steps.PreprocessSettings(**dict(values, **more))


CHOSEN = dict(label_signal=[(CSF, "CSF"), (VEIN, "vein")], label_source="drawn")


def fitted_out(series, columns):
    """Least squares by hand with a constant and a line: the residual of every voxel and its mean."""
    n = series.shape[-1]
    X = np.column_stack([np.ones(n), np.linspace(-1, 1, n)] + list(columns))
    flat = series.reshape(-1, series.shape[-1]).astype(float)
    beta = np.linalg.lstsq(X, flat.T, rcond=None)[0]
    return (flat - (X @ beta).T + flat.mean(axis=1)[:, None]).reshape(series.shape)


def inner(grid, value):
    """The voxels of a label with the same label at all six faces, written as a loop."""
    out = np.zeros(grid.shape, dtype=bool)
    for at in np.argwhere(grid == value):
        faces = [tuple(at + step) for step in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])]
        out[tuple(at)] = all(all(0 <= v < n for v, n in zip(f, grid.shape)) and grid[f] == value
                             for f in faces)
    return out


@pytest.mark.parametrize("smooth_mm", [0.0, 0.6])
def test_the_signal_of_labels_goes_out_as_by_hand(smooth_mm):
    """L3: one column per label, the mean before smoothing, one fit; the leak goes, or stays."""
    data, grid = label_scan()
    core = inner(grid, CSF)
    assert 10 <= core.sum() < (grid == CSF).sum() and not inner(grid, VEIN).any()
    columns = [data[core].mean(axis=0), data[grid == VEIN].mean(axis=0)]
    result = steps.preprocess(data, AFFINE, label_settings(smooth_mm=smooth_mm, **CHOSEN), labels=grid)
    series = preprocess.smooth(data, smooth_mm, (VOXEL,) * 3) if smooth_mm else data
    np.testing.assert_allclose(result.cleaned, fitted_out(np.asarray(series), columns), atol=2e-2)
    assert list(result.model.names) == ["constant", "drift_1", "label_CSF", "label_vein"]
    gray = grid == 0
    without = steps.preprocess(data, AFFINE, label_settings(smooth_mm=smooth_mm))
    keep = np.ones(LABEL_N, dtype=bool)
    left = amplitude(result.cleaned[gray], CSF_SIGNAL, keep)
    stays = amplitude(without.cleaned[gray], CSF_SIGNAL, keep)
    assert abs(left.mean()) < 0.05 and stays.mean() > 5.5  # of 6
    assert result.dof_left == without.dof_left - 2


def test_the_record_of_the_labels():
    data, grid = label_scan()
    result = steps.preprocess(data, AFFINE, label_settings(**CHOSEN), labels=grid)
    found = from_json(result.record)["label_signal"]
    assert found["source"] == "drawn" and "before smoothing" in found["rule"]
    assert found["model_columns"] == list(result.model.names)
    csf, vein = found["labels"]
    assert (csf["name"], csf["value"], csf["voxels"], csf["used"], csf["smaller"]) == (
        "CSF", CSF, 100, int(inner(grid, CSF).sum()), True)
    assert (vein["name"], vein["voxels"], vein["used"], vein["smaller"]) == ("vein", 12, 12, False)
    for row, value in ((csf, CSF), (vein, VEIN)):
        assert np.array_equal(np.flatnonzero(grid.ravel() == value), row["at"])
    signals = steps.label_series(from_json(result.record))
    np.testing.assert_allclose(signals["label_CSF"], data[inner(grid, CSF)].mean(axis=0))
    again = steps.PreprocessSettings.from_mapping(from_json(result.record)["settings"])
    assert again == label_settings(**CHOSEN)


def test_a_label_touching_another_or_the_edge_is_made_smaller():
    """A voxel beside another label, none, or the end of the scan is left out."""
    data = 1000.0 + np.random.default_rng(5).normal(0.0, 1.0, (8, 8, 8, 40))
    grid = np.full((8, 8, 8), 1)
    grid[4:] = 2
    result = steps.preprocess(data, AFFINE, label_settings(label_signal=[(1, "a"), (2, "b")]), labels=grid)
    rows = result.record["label_signal"]["labels"]
    for row, part in zip(rows, (slice(1, 3), slice(5, 7))):
        assert row["used"] == 2 * 6 * 6 and row["smaller"]
        np.testing.assert_allclose(row["signal"], data[part, 1:7, 1:7].mean(axis=(0, 1, 2)))


def test_too_few_voxels_and_missing_labels_are_refused():
    data, grid = label_scan()
    small = np.where(np.cumsum(grid.ravel() == VEIN).reshape(grid.shape) <= 9, grid, 0)
    for labels, text in ((small, "vein with 9 voxels.*10 or more"), (np.where(grid == CSF, grid, 0),
                                                                    "vein with 0 voxels")):
        with pytest.raises(ValueError, match="^label_signal: got %s" % text):
            steps.preprocess(data, AFFINE, label_settings(**CHOSEN), labels=labels)
    with pytest.raises(ValueError, match="^labels:"):
        steps.preprocess(data, AFFINE, label_settings(**CHOSEN))
    with pytest.raises(ValueError, match="^labels:"):
        steps.preprocess(data, AFFINE, label_settings(), labels=grid)


def test_labels_beside_motion_global_signal_and_spikes(small):
    """All in one fit; what the volumes left out hold does not count."""
    data, mask = small
    grid = np.zeros(mask.shape, dtype=int)
    grid[3:8, 3:8, 2:6] = 3
    s = everything_on(label_signal=[(3, "CSF")])
    result = steps.preprocess(data, AFFINE, s, mask=mask, labels=grid, keep_unsmoothed=True)
    names, keep = list(result.model.names), result.censor
    assert "global_signal" in names and "label_CSF" in names and not keep.all()
    signal = steps.label_series(result.record)["label_CSF"]
    np.testing.assert_allclose(signal[keep], result.unsmoothed[inner(grid, 3)].mean(axis=0)[keep], rtol=1e-6)
    np.testing.assert_allclose(signal[~keep], signal[keep].mean())
    model = clean.build_model(38, TR, s.filter, drift=s.drift, motion=preprocess.motion_confounds(
        result.motion, 6), extra={"global_signal": preprocess.mask_mean(result.series, mask),
                                  "label_CSF": signal}, leave_out=~keep)
    by_hand = clean.clean(result.series, model, mask=mask)
    np.testing.assert_allclose(result.cleaned[mask][:, keep], by_hand.data[mask][:, keep], atol=1e-2)


def test_names_of_label_columns():
    assert steps.label_columns(((1, "CSF"), (2, "vein"))) == ["label_CSF", "label_vein"]
    assert steps.label_columns(((1, "x"), (2, "x"), (3, "x (1)"))) == [
        "label_x (1)", "label_x (2)", "label_x (1)_"]


def test_without_labels_nothing_new_is_recorded(small):
    """L7: the settings, their hash and the record know nothing of an option that is off."""
    data, mask = small
    result = steps.preprocess(data, AFFINE, everything_on(), mask=mask)
    assert "label" not in json.dumps(result.record)
    assert "label" not in json.dumps(everything_on(label_source="x").as_dict())


def test_the_preview_takes_labels_out():
    curve = 100.0 + 5.0 * CSF_SIGNAL + wave(30, LABEL_N)
    s = label_settings(**CHOSEN)
    out = steps.preview(curve, s, label_series=[7.0 + CSF_SIGNAL, VEIN_SIGNAL])
    assert np.allclose(out.after, 100.0 + wave(30, LABEL_N), atol=1e-3)
    json.dumps(out.record, allow_nan=False)


def test_every_called_module_has_a_passed_through_case():
    covered = [case[0].__name__ for case in REFUSED_BY_THE_MODULE + REFUSED_BY_A_STAND_IN]
    assert sorted(covered) == sorted("brkraw_fmri." + name for name in modules_that_steps_imports())


@pytest.mark.parametrize("module, function, text, call", REFUSED_BY_THE_MODULE,
                         ids=[case[0].__name__ for case in REFUSED_BY_THE_MODULE])
def test_refusal_of_a_module_passes_through(small, monkeypatch, module, function, text, call):
    original, raised = getattr(module, function), []

    def spy(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except ValueError as exc:
            raised.append((exc, str(exc)))
            raise

    monkeypatch.setattr(module, function, spy)
    with pytest.raises(ValueError, match=text) as refusal:
        call(*small)
    assert [(refusal.value, str(refusal.value))] == raised


@pytest.mark.parametrize("module, function, call", REFUSED_BY_A_STAND_IN,
                         ids=[case[0].__name__ for case in REFUSED_BY_A_STAND_IN])
def test_refusal_of_a_stand_in_passes_through(small, monkeypatch, module, function, call):
    refused = ValueError("refused by the module")

    def refuse(*args, **kwargs):
        raise refused

    monkeypatch.setattr(module, function, refuse)
    with pytest.raises(ValueError) as refusal:
        call(*small)
    assert refusal.value is refused and type(refusal.value) is ValueError
    assert str(refusal.value) == "refused by the module"


# -- the series before smoothing ------------------------------------------------

@pytest.mark.parametrize("leave_out", [0, 2])
def test_unsmoothed_is_the_series_before_smoothing(small, leave_out):
    data, mask = small
    s = everything_on(leave_out=leave_out)
    plain = steps.preprocess(data, AFFINE, s, mask=mask)
    kept = steps.preprocess(data, AFFINE, s, mask=mask, keep_unsmoothed=True)
    assert plain.unsmoothed is None and "keep_unsmoothed" not in plain.record
    assert kept.record["keep_unsmoothed"] is True
    for name in ("series", "cleaned", "censor", "motion", "fd", "dvars", "mean"):
        np.testing.assert_array_equal(getattr(kept, name), getattr(plain, name))
    # without smoothing the series is the motion corrected one
    none = steps.preprocess(data, AFFINE, everything_on(leave_out=leave_out, smooth_mm=0),
                            mask=mask, keep_unsmoothed=True)
    np.testing.assert_array_equal(none.unsmoothed, none.series)
    np.testing.assert_array_equal(kept.unsmoothed, none.series)
    assert not np.array_equal(kept.unsmoothed, kept.series)
    assert not np.shares_memory(kept.unsmoothed, data)


def test_unsmoothed_never_shares_the_input(small):
    data, mask = small
    s = steps.PreprocessSettings("task", TR, motion=False, spikes=False, smooth_mm=0.5)
    out = steps.preprocess(data, AFFINE, s, mask=mask, keep_unsmoothed=True)
    np.testing.assert_array_equal(out.unsmoothed, data)
    assert not np.shares_memory(out.unsmoothed, data)


# -- normalizing, and the motion corrected series made again ---------------------

METHODS = ["grand-mean", "percent", "zscore"]


def by_the_earlier_tab(series, method, mask, keep):
    """What preprocess.normalise makes of the volumes that are kept."""
    return preprocess.normalise(series[..., keep], method, mask)


@pytest.mark.parametrize("mode", ["rest", "task"])
@pytest.mark.parametrize("method", METHODS)
def test_normalize_is_the_last_step(small, mode, method):
    data, mask = small
    changes = {} if mode == "rest" else {"mode": "task", "filter_kind": "high", "high": None, "notch": ()}
    plain = steps.preprocess(data, AFFINE, everything_on(**changes), mask=mask)
    made = steps.preprocess(data, AFFINE, everything_on(normalize=method, **changes), mask=mask)
    # nothing else of the result changes: the task model, the masks and the means read these
    for name in ("series", "censor", "motion", "fd", "mean"):
        assert np.array_equal(getattr(plain, name), getattr(made, name), equal_nan=True), name
    keep = made.censor
    assert 0 < keep.sum() < keep.size
    wanted = by_the_earlier_tab(plain.cleaned.astype(float), method, mask, keep)
    np.testing.assert_allclose(made.cleaned[mask][:, keep], wanted[mask], rtol=1e-4, atol=1e-4)
    assert made.cleaned.dtype == np.float32
    record = made.record["normalize"]
    assert record["method"] == method and record["units"] == preprocess.NORMALISE_UNITS[method]
    assert record["order"][-1] == "normalize" and "motion correction" in record["order"]
    assert ("model (filter, drift, motion, signals)" in record["order"]) == (mode == "rest")
    assert "normalize" not in plain.record and plain.normalized is None
    if mode == "rest":
        assert made.normalized is None
    else:
        wanted = by_the_earlier_tab(plain.series.astype(float), method, mask, keep)
        np.testing.assert_allclose(made.normalized[..., keep], wanted, rtol=1e-4, atol=1e-4)


def test_normalize_none_is_not_in_the_mapping():
    """A result saved before has no such key; its mapping, and what is made of it, stays the same."""
    plain = everything_on().as_dict()
    assert "normalize" not in plain and steps.PreprocessSettings.from_mapping(plain).normalize == "none"
    chosen = everything_on(normalize="percent")
    assert chosen.as_dict()["normalize"] == "percent"
    assert steps.PreprocessSettings.from_mapping(from_json(chosen.as_dict())) == chosen


def test_normalize_of_a_voxel_without_scale():
    series = np.stack([np.full((2, 2, 1), 7.0), np.full((2, 2, 1), 7.0)], axis=3)
    series[0, 0, 0] = [-1.0, 1.0]  # mean 0
    series[1, 1, 0] = np.nan
    percent, zscore = (steps.normalize(series, how) for how in ("percent", "zscore"))
    assert percent[0, 0, 0].tolist() == [0.0, 0.0] and zscore[0, 0, 0].tolist() == [-1.0, 1.0]
    assert percent[0, 1, 0].tolist() == zscore[0, 1, 0].tolist() == [0.0, 0.0]
    assert np.isnan(percent[1, 1, 0]).all() and np.isnan(zscore[1, 1, 0]).all()
    with pytest.raises(ValueError, match="^normalize: .*a mean above 0"):
        steps.normalize(series - 7.0, "grand-mean")


@pytest.mark.parametrize("changes", [{}, {"slice_times": None}, {"leave_out": 0}])
def test_motion_corrected_series_made_again(small, changes):
    data, mask = small
    settings = everything_on(**changes)
    result = steps.preprocess(data, AFFINE, settings, mask=mask, keep_unsmoothed=True)
    again = steps.motion_corrected(data, AFFINE, settings, result.record["motion"])
    assert np.array_equal(again.astype(result.unsmoothed.dtype), result.unsmoothed)


@pytest.mark.parametrize("motion_", [None, np.zeros((37, 6)), np.full((38, 6), np.nan), "a"])
def test_motion_corrected_refuses_other_parameters(small, motion_):
    with pytest.raises(ValueError, match="^motion_params:"):
        steps.motion_corrected(small[0], AFFINE, everything_on(), motion_)


@pytest.mark.parametrize("radius, species, masked, expected, source", [
    (7.0, "mouse", True, 7.0, "typed"),
    (None, "mouse", True, None, "brain mask"),
    (None, "rat", False, 8.3, "species"),
    (None, "", False, None, "")])
def test_the_head_radius_of_a_run(small, radius, species, masked, expected, source):
    """S3, S4: what a run used and where it is from; the sum of Power follows it."""
    data, mask = small
    s = steps.PreprocessSettings("rest", TR, filter_kind="none", radius_mm=radius)
    result = steps.preprocess(data, AFFINE, s, mask=mask if masked else None, species=species)
    if source == "brain mask":
        volume = np.count_nonzero(mask) * abs(np.linalg.det(AFFINE[:3, :3]))
        expected = (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    assert result.record["head_radius"] == {"mm": pytest.approx(expected), "from": source}
    assert result.record["settings"]["radius_mm"] == radius
    if expected is None:
        assert result.fd_power is None
    else:
        step = np.abs(np.diff(result.motion, axis=0))
        assert result.fd_power[1:] == pytest.approx(
            step[:, :3].sum(axis=1) + expected * step[:, 3:].sum(axis=1))


def test_reversed_scan_saved_and_old_settings_are_off(small):
    data, mask = small
    off = steps.PreprocessSettings("task", TR, motion=False, smooth_mm=0, spikes=False)
    legacy = off.as_dict()
    assert "reversed_scan" not in legacy
    old = steps.PreprocessSettings.from_mapping(json.loads(json.dumps(legacy)))
    assert old.reversed_scan is None and old.as_dict() == legacy
    chosen = dataclasses.replace(off, reversed_scan=(15, 1))
    saved = json.loads(json.dumps(chosen.as_dict()))
    assert saved["reversed_scan"] == [15, 1]
    assert steps.PreprocessSettings.from_mapping(saved) == chosen
    back = dataclasses.replace(chosen, reversed_scan=None)
    assert back.as_dict() == legacy
    plain = steps.preprocess(data, AFFINE, old, mask)
    again = steps.preprocess(data, AFFINE, back, mask, reversed_series=None, phase_axis=None)
    np.testing.assert_array_equal(plain.series, data)
    np.testing.assert_array_equal(again.cleaned, plain.cleaned)
    assert "distortion" not in plain.record["modules"]
    for supplied in ({"phase_axis": 1}, {"reversed_series": data[..., 0]}, {}):
        with pytest.raises(ValueError, match="reversed"):
            steps.preprocess(data, AFFINE, chosen, mask, **supplied)


@pytest.mark.parametrize("same_mean", [True, False])
def test_only_this_scans_mean_moves_the_placed_mask_and_labels(small, monkeypatch, same_mean):
    from types import SimpleNamespace

    data, _ = small
    shape = data.shape[:3]
    mask = np.zeros(shape, np.uint8)
    mask[2:10, 3:10, 2:6] = 1
    labels = np.zeros(shape, np.int32)
    labels[3:7, 4:8, 2:5] = 23
    original = mask.copy(), labels.copy()
    selected = steps.PreprocessSettings("task", TR, motion=False, smooth_mm=0, spikes=False,
                                        label_signal=[(23, "tissue")], reversed_scan=(15, 1))

    def correct(normal, partner, axis, **kwargs):
        assert axis == 1 and normal.shape == data.shape
        return SimpleNamespace(corrected=normal.copy(), field=np.full(shape, 0.7),
                               field_range=(0.7, 0.7))

    monkeypatch.setattr(distortion, "correct", correct)
    result = steps.preprocess(data, AFFINE, selected, mask=mask, labels=labels,
                              reversed_series=data[..., 0], phase_axis=1, move_mask=same_mean)
    expected_mask, expected_labels = original
    if same_mean:
        expected_mask = np.roll(mask, -1, axis=1)
        expected_labels = np.roll(labels, -1, axis=1)
    baseline = steps.preprocess(data, AFFINE, dataclasses.replace(selected, reversed_scan=None),
                                mask=expected_mask, labels=expected_labels)
    assert result.record["mask_id"] == baseline.record["mask_id"]
    assert result.record["label_signal"] == baseline.record["label_signal"]
    np.testing.assert_array_equal(mask, original[0])
    np.testing.assert_array_equal(labels, original[1])
