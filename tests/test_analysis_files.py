"""The analyses of series in mapped files against the same series as float64 arrays."""
from __future__ import annotations

import dataclasses
import gc
import os
import sys
import threading
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, analysis, clean, glm, held, metrics, rest, steps
from brkraw_fmri.quality import common as qcommon

TR = 2.0
AFFINE = np.diag([0.3, 0.3, 0.3, 1.0])
SHAPE = (10, 10, 5)
N = 80
NAMES = {1: "A", 2: "B", 3: "C"}
BOXES = {1: (slice(1, 4), slice(1, 4), slice(1, 3)), 2: (slice(6, 9), slice(1, 4), slice(1, 3)),
         3: (slice(3, 6), slice(6, 9), slice(2, 4))}
EVENTS = [{"onset": float(t), "duration": 10.0, "trial_type": name}
          for t, name in ((12, "a"), (40, "b"), (68, "a"), (96, "b"), (124, "a"))]
HOLE = (7, 7, 1, 20)  # a voxel of the mask that is NaN in one volume
NOTE = "brkraw-fmri-clean-"


def _mask(shape):
    out = np.zeros(shape, dtype=bool)
    out[1:-1, 1:-1, :] = True
    return out


def _labels(shape=SHAPE):
    out = np.zeros(shape, dtype=np.int16)
    for label, box in BOXES.items():
        out[box] = label
    return out


def _made(mode, shape=SHAPE, n=N, **changes):
    """A preprocessed scan with censored volumes after a jump of the head."""
    rng = np.random.default_rng(5)
    params = rng.normal(0.0, 0.003, (n, 6))
    params[:, 3:] *= 0.1
    params[n // 2:, 0] += 0.2
    t = np.arange(n) * TR
    raw = rng.normal(0.0, 1.0, shape + (n,)) + 1000.0 + 3.0 * np.linspace(-1, 1, n)
    for i, box in enumerate(BOXES.values()):
        raw[box] += 5.0 * np.sin(2 * np.pi * (0.03 + 0.01 * (i // 2)) * t)
    for event in EVENTS:
        on = (t >= event["onset"] + 4) & (t < event["onset"] + 14)
        raw[BOXES[1 if event["trial_type"] == "a" else 2]] += 10.0 * on
    values = dict(mode=mode, tr=TR, motion=False, smooth_mm=0.0, low=0.01,
                  filter_kind="high" if mode == "task" else "band")
    if mode == "rest":
        values["high"] = 0.1
    values.update(changes)
    return steps.preprocess(raw, AFFINE, steps.PreprocessSettings(**values), mask=_mask(shape),
                            motion_params=params, keep_unsmoothed=True)


def _pair(result, folder, hole=True):
    """``(the result with mapped files, the result with the same series as float64 arrays)``."""
    mapped, arrays = {}, {}
    for name in ("series", "cleaned", "unsmoothed"):
        values = np.array(getattr(result, name), dtype=np.float32)
        if hole:
            values[HOLE] = np.nan
        path = folder / (name + ".nii")
        held._write_float(path, values, AFFINE, TR)
        mapped[name] = held.Held.open(path)._mapped()
        arrays[name] = np.array(mapped[name], dtype=float)
    return dataclasses.replace(result, **mapped), dataclasses.replace(result, **arrays)


def _close(found, expected, path="result"):
    """E6: within 1e-5 relative, or 1e-6 of the largest absolute value of the array."""
    if isinstance(expected, analysis._Residuals):
        found, expected = np.asarray(found), np.asarray(expected)
    if dataclasses.is_dataclass(expected) and not isinstance(expected, type):
        assert type(found) is type(expected), path
        for f in dataclasses.fields(expected):
            _close(getattr(found, f.name), getattr(expected, f.name), path + "." + f.name)
    elif isinstance(expected, dict):
        assert set(found) == set(expected), path
        for key in expected:
            if key != "n_jobs":  # how many worked, not what came out
                _close(found[key], expected[key], "%s[%r]" % (path, key))
    elif isinstance(expected, (list, tuple)):
        assert len(found) == len(expected), path
        for i, (a, b) in enumerate(zip(found, expected)):
            _close(a, b, "%s[%d]" % (path, i))
    elif isinstance(expected, (np.ndarray, float, np.floating)):
        a, b = np.asarray(found), np.asarray(expected)
        assert a.shape == b.shape, path
        if b.dtype.kind != "f":
            np.testing.assert_array_equal(a, b, err_msg=path)
            return
        finite = np.isfinite(b)
        np.testing.assert_array_equal(a[~finite], b[~finite], err_msg=path)
        largest = np.abs(b[finite]).max() if finite.any() else 0.0
        if not b.ndim:  # one number of a record is not a map: 1e-6 absolute near 0
            largest = max(largest, 1.0)
        off = np.abs(a[finite] - b[finite])
        assert (off <= np.maximum(1e-5 * np.abs(b[finite]), 1e-6 * largest)).all(), (path, off.max())
    elif hasattr(expected, "__dict__") and not callable(expected):
        _close(vars(found), vars(expected), path)
    else:
        assert found == expected, (path, found, expected)


@pytest.fixture
def folder(tmp_path):
    out = tmp_path / "scratch"
    out.mkdir()
    (out / "other.nii").write_bytes(b"not ours")
    return out


@pytest.fixture
def seen(folder, monkeypatch):
    """How many cleaned files were there whenever a map read its series."""
    counts = []

    def watch(module, name):
        real = getattr(module, name)

        def look(*args, **kwargs):
            counts.append(sum(f.startswith(NOTE) for f in _left(folder)))
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, look)

    for module, name in ((metrics, "alff"), (metrics, "reho_map"), (rest, "region_series"),
                         (rest, "seed_maps"), (qcommon, "global_signal")):
        watch(module, name)
    return counts


def _kept():
    """The names of the cleaned files that wait for a later cleaning, after one try to remove them.

    Windows keeps a file while it is mapped (``analysis._LEFT``); elsewhere none may wait.
    """
    if sys.platform != "win32":
        assert not analysis._LEFT
        return set()
    gc.collect()
    analysis._remove_left()
    return {path.name for path in analysis._LEFT}


def _left(folder):
    kept = _kept()
    return sorted(name for name in os.listdir(folder) if name not in kept)


def _upward():
    fractions = []

    def progress(_label, fraction):
        assert not fractions or fraction >= fractions[-1] - 1e-9, (_label, fraction, fractions[-1])
        fractions.append(fraction)

    return progress


REST = dict(seeds=["A"], connected=("A", "B"), unconnected="C", surrogates=20)


@pytest.mark.parametrize("normalize", ["none", "grand-mean"])
def test_rest_and_seed_map(tmp_path, folder, seen, normalize):
    mapped, arrays = _pair(_made("rest", normalize=normalize), tmp_path)
    settings = analysis.RestSettings(**REST)
    args = (AFFINE, _mask(SHAPE), settings, _labels(), NAMES)
    expected = analysis.run_rest(arrays, *args)
    del seen[:]
    found = analysis.run_rest(mapped, *args, progress=_upward(), scratch=folder)
    assert max(seen) == 1 and _left(folder) == ["other.nii"]
    _close(found, expected)
    for gsr in (False, True):
        one, two = (analysis.seed_map(r, AFFINE, _mask(SHAPE), "A", _labels(), NAMES,
                                      global_signal=gsr, progress=_upward(), scratch=s)
                    for r, s in ((mapped, folder), (arrays, None)))
        _close(one, two)
    assert _left(folder) == ["other.nii"]


def test_rest_without_a_mask(tmp_path, folder):
    mapped, arrays = _pair(_made("rest"), tmp_path)
    settings = analysis.RestSettings(both=False)
    _close(analysis.run_rest(mapped, AFFINE, None, settings, scratch=folder),
           analysis.run_rest(arrays, AFFINE, None, settings))


@pytest.mark.parametrize("mode", ["rest", "task"])
def test_quality(tmp_path, folder, seen, mode):
    result = _made(mode)
    mapped, arrays = _pair(result, tmp_path)
    raw = np.random.default_rng(1).normal(1000.0, 1.0, SHAPE + (N,))
    one, two = (analysis.run_quality(mode, raw, r, AFFINE, _mask(SHAPE), labels=_labels(),
                                     table=NAMES, events=EVENTS if mode == "task" else None,
                                     progress=_upward(), scratch=s)
                for r, s in ((mapped, folder), (arrays, None)))
    _close(one, two)
    assert _left(folder) == ["other.nii"]
    if mode == "rest":
        assert 1 in seen


@pytest.mark.parametrize("changes", [
    {}, {"average": False}, {"averaged": True}, {"ar1": True}, {"global_signal": True}],
    ids=["average", "no-average", "averaged", "ar1", "global-signal"])
def test_task(tmp_path, monkeypatch, changes):
    result = _made("task")
    assert 0 < (~result.censor).sum() < N // 4
    mapped, arrays = _pair(result, tmp_path)
    settings = analysis.TaskSettings(n_sim=50, **changes)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1)  # the average slab by slab
    one, two = (analysis.run_task(r, AFFINE, _mask(SHAPE), settings, EVENTS, _labels(), NAMES,
                                  progress=_upward()) for r in (mapped, arrays))
    _close(one, two)


def test_slabs_give_the_whole_average_and_residuals(tmp_path, monkeypatch):
    arrays = _pair(_made("task"), tmp_path)[1]
    settings = analysis.TaskSettings(n_sim=50, ar1=True)
    args = (arrays, AFFINE, _mask(SHAPE), settings, EVENTS)
    whole = analysis.run_task(*args)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1)
    parts = analysis.run_task(*args)
    _close(parts.average, whole.average)
    fit = glm.fit_glm_4d(arrays.series, _mask(SHAPE), whole.model.X, ar1=True,
                         names=whole.model.names, keep=whole.keep)
    residuals = parts.fit.residuals
    assert residuals.shape == fit.residuals.shape
    for key in (np.s_[:, :], np.s_[:, 5], np.s_[3:9, [2, 7, 40]], np.s_[whole.keep]):
        np.testing.assert_allclose(residuals[key], fit.residuals[key], rtol=0, atol=1e-9)
    np.testing.assert_allclose(residuals ** 2, fit.residuals ** 2, rtol=0, atol=1e-9)
    np.testing.assert_allclose(glm.residual_fwhm(parts.fit, _mask(SHAPE)),
                               glm.residual_fwhm(fit, _mask(SHAPE)), rtol=1e-12)


@pytest.mark.parametrize("call", ["run_task", "run_rest"])
def test_memory_from_files(tmp_path, folder, monkeypatch, call):
    """The matrix of the temporal model grows with the volumes, not with the voxels, so run_rest
    has four times the voxels and less than a quarter of the series as its limit."""
    if held._backend("clean_file") is None:
        pytest.skip("without the compiled module clean_file reads the whole series")
    mode = "task" if call == "run_task" else "rest"
    shape, part = ((8, 8, 64), 2) if mode == "task" else ((16, 16, 64), 4)
    n = 600
    mapped = _pair(_made(mode, shape, n), tmp_path, hole=False)[0]
    for module, name, value in ((metrics, "BLOCK_BYTES", 1), (glm, "_SLAB_BYTES", 1),
                                (rest, "_CHUNK", 64), (rest, "_SEED_CHUNK", 64),
                                (qcommon, "CHUNK", 64), (clean, "_BLOCK_BYTES", 1)):
        monkeypatch.setattr(module, name, value)
    if mode == "task":
        settings = analysis.TaskSettings(min_cluster=1, pre=4.0, post=8.0)
        args = (mapped, AFFINE, np.ones(shape, dtype=bool), settings, EVENTS)
        kwargs = {}
    else:
        settings = analysis.RestSettings(seeds=["A"])
        args = (mapped, AFFINE, np.ones(shape, dtype=bool), settings, _labels(shape), NAMES)
        kwargs = {"scratch": folder}
    tracemalloc.start()
    try:
        getattr(analysis, call)(*args, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * int(np.prod(shape)) * n / part, peak


def test_folder_after_cancel_and_error(tmp_path, folder, monkeypatch):
    mapped = _pair(_made("rest"), tmp_path)[0]
    args = (mapped, AFFINE, _mask(SHAPE), analysis.RestSettings(**REST), _labels(), NAMES)
    cancel = threading.Event()

    def stop(label, _fraction):
        if label == "clean":
            cancel.set()

    with pytest.raises(Cancelled):
        analysis.run_rest(*args, progress=stop, cancel=cancel, scratch=folder)
    assert cancel.is_set() and _left(folder) == ["other.nii"]

    def broken(*_args, **_kwargs):
        assert len(_left(folder)) == 2  # the file that the map reads
        raise RuntimeError("no map")

    for name in ("alff", "reho_map"):
        with monkeypatch.context() as patch:
            patch.setattr(metrics, name, broken)
            with pytest.raises(RuntimeError, match="no map"):
                analysis.run_rest(*args, scratch=folder)
        assert _left(folder) == ["other.nii"]


def test_only_a_whole_mapped_file_is_cleaned_in_a_file(tmp_path, folder):
    mapped, arrays = _pair(_made("rest"), tmp_path)
    assert analysis._mapped_file(mapped.series).path.name == "series.nii"
    for other in (arrays.series, mapped.series[..., 1:], mapped.series[..., :],
                  np.memmap(tmp_path / "series.nii", dtype="<f4", mode="c",
                            offset=mapped.series.offset, shape=mapped.series.shape, order="F")):
        assert analysis._mapped_file(other) is None
    with pytest.raises(ValueError, match="scratch"):
        analysis.seed_map(mapped, AFFINE, _mask(SHAPE), (2, 2, 2), scratch=folder / "absent")
