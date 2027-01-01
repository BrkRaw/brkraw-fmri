"""Resting-state preprocessing.

4D data are (x, y, z, t) float arrays; masks are 3D bool arrays; time is the last axis.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional, Sequence

import numpy as np

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _as4d(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 4:
        raise ValueError("data must be a 4D array (x, y, z, t)")
    return arr


def _check_mask(data: np.ndarray, mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    m = np.asarray(mask).astype(bool)
    if m.shape != data.shape[:3]:
        raise ValueError("mask shape %r does not match data %r" % (m.shape, data.shape[:3]))
    return m


def discard_volumes(data: np.ndarray, n: int) -> np.ndarray:
    """Drop the first ``n`` volumes along the last (time) axis."""
    arr = np.asarray(data)
    if n < 0 or n >= arr.shape[-1]:
        raise ValueError("n must satisfy 0 <= n < number of volumes")
    return arr[..., int(n):].copy()


def _apply_ts(data: np.ndarray, mask: Optional[np.ndarray], func) -> np.ndarray:
    """Apply ``func((n, t)) -> (n, t)`` to masked voxels; others unchanged."""
    arr = _as4d(data)
    m = _check_mask(arr, mask)
    out = arr.copy()
    if m is None:
        flat = arr.reshape(-1, arr.shape[-1])
        out = func(flat).reshape(arr.shape)
    else:
        out[m] = func(arr[m])
    return out


def _regress(ts: np.ndarray, design: np.ndarray, keep_mean: bool = True,
             together: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove the ``design`` columns (an intercept is always fitted) from ts (n, t).

    The ``together`` columns are part of the fit but are not removed.
    """
    t = ts.shape[1]
    full = np.column_stack([np.ones(t), design]) if design.size else np.ones((t, 1))
    removed = full.shape[1]
    if together is not None:
        full = np.column_stack([full, together])
    beta, *_ = np.linalg.lstsq(full, ts.T, rcond=None)
    fitted = full[:, 1:removed] @ beta[1:removed] if design.size else 0.0
    res = ts.T - fitted
    if not keep_mean:
        res = res - beta[0]
    return res.T


def detrend(data: np.ndarray, order: int = 1, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove a polynomial trend of ``order`` from every voxel; the voxel mean is kept."""
    arr = _as4d(data)
    if order < 1:
        raise ValueError("order must be >= 1")
    t = arr.shape[-1]
    x = np.linspace(-1.0, 1.0, t)
    basis = np.column_stack([x ** k for k in range(1, order + 1)])
    return _apply_ts(arr, mask, lambda ts: _regress(ts, basis))


def regress_nuisance(data: np.ndarray, confounds: np.ndarray,
                     mask: Optional[np.ndarray] = None,
                     together: Optional[np.ndarray] = None) -> np.ndarray:
    """Regress confound columns (t, k) out of every voxel; the voxel mean is kept.

    ``together`` holds columns (t, m), for a task the model, that are fitted with the confounds
    but not subtracted, so the confounds do not take the response with them.
    """
    arr = _as4d(data)
    c = np.asarray(confounds, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    if c.shape[0] != arr.shape[-1]:
        raise ValueError("confounds rows (%d) must equal volumes (%d)" % (c.shape[0], arr.shape[-1]))
    c = c - c.mean(axis=0)
    w = None
    if together is not None:
        w = np.asarray(together, dtype=float)
        if w.ndim == 1:
            w = w[:, None]
        if w.ndim != 2 or w.shape[0] != arr.shape[-1]:
            raise ValueError("together must have one row per volume (%d)" % arr.shape[-1])
        w = w - w.mean(axis=0)
    return _apply_ts(arr, mask, lambda ts: _regress(ts, c, together=w))


def _keep_array(keep, n: int) -> np.ndarray:
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (n,):
        raise ValueError("keep must be a boolean array with one entry per volume (%d)" % n)
    if not keep.any():
        raise ValueError("keep leaves no volume")
    return keep


# The fewest kept volumes each calculation accepts when censoring leaves volumes out (the one place
# for these numbers; without a left-out volume nothing is checked). ``fit_glm`` also needs one
# degree of freedom and ``dvars`` two neighbors that are both kept.
MIN_KEPT = {
    "roi_timeseries": 1, "temporal_mean": 1, "carpet": 1, "fit_glm": 1,
    "label_timeseries": 2, "temporal_std": 2, "tsnr": 2, "dvars": 2,
    "alff": 3, "falff": 3, "reho": 3, "fc_strength": 3, "seed_correlation": 3,
    "connectivity_matrix": 3, "fc_matrix": 3, "gcor": 3, "qc_summary": 3, "report": 3,
    # epoch averages: an event or a time without a kept volume is left out or NaN by itself
    "epoch_average": 1, "window_average": 1, "image_epoch_average": 1,
    "region_epoch_average": 1,
}


def used_volumes(keep, n: int, measure: str) -> Optional[np.ndarray]:
    """The volumes ``measure`` uses of ``n``: ``keep`` (boolean, True = used) checked.

    None when no volume is left out (``keep`` None or all True). ValueError for another type or
    length, or for fewer kept volumes than ``MIN_KEPT[measure]``.
    """
    if keep is None:
        return None
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (n,):
        raise ValueError("keep must be a boolean array with one entry per volume (%d), got %s of "
                         "shape %s" % (n, keep.dtype, keep.shape))
    if keep.all():
        return None
    kept = int(keep.sum())
    if kept < MIN_KEPT[measure]:
        raise ValueError("%s needs at least %d kept volumes; keep leaves %d of %d"
                         % (measure, MIN_KEPT[measure], kept, n))
    return keep


def spike_columns(keep: np.ndarray) -> np.ndarray:
    """One regressor (n, left out) per volume that ``keep`` (boolean, n) leaves out."""
    keep = _keep_array(keep, np.asarray(keep).size)
    return np.eye(keep.size)[:, ~keep]


def fill_left_out(values: np.ndarray, keep: np.ndarray) -> tuple:
    """Fill the left-out volumes of (n, m) series by linear interpolation over the kept ones.

    Returns ``(filled, ok)``: ``ok`` marks the series that are finite in every kept volume; the
    others are 0 in ``filled``.
    """
    values = np.asarray(values, dtype=float)
    keep = _keep_array(keep, values.shape[0])
    t = np.arange(values.shape[0])
    filled = np.zeros_like(values)
    ok = np.isfinite(values[keep]).all(axis=0)
    for col in np.nonzero(ok)[0]:
        filled[:, col] = np.interp(t, t[keep], values[keep, col])
    return filled, ok


def motion_confounds(params: np.ndarray, model: int = 6) -> np.ndarray:
    """Motion regressors from (t, 6) parameters: 6, 12 (+ derivatives) or 24 (Friston, + squares)."""
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    if model not in (6, 12, 24):
        raise ValueError("model must be 6, 12 or 24")
    if model == 6:
        return p.copy()
    d = np.vstack([np.zeros((1, 6)), np.diff(p, axis=0)])
    twelve = np.hstack([p, d])
    if model == 12:
        return twelve
    return np.hstack([twelve, twelve ** 2])


def bandpass(data: np.ndarray, tr: float, low: Optional[float] = 0.01,
             high: Optional[float] = 0.1, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """FFT band-pass keeping [low, high] Hz; the voxel mean (DC) is kept. None disables a side."""
    arr = _as4d(data)
    t = arr.shape[-1]
    freqs = np.fft.rfftfreq(t, d=float(tr))
    keep = np.ones(freqs.shape, dtype=bool)
    if low is not None:
        keep &= freqs >= low
    if high is not None:
        keep &= freqs <= high
    keep[0] = True

    def f(ts: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(ts, axis=1)
        spec[:, ~keep] = 0.0
        return np.fft.irfft(spec, n=t, axis=1)

    return _apply_ts(arr, mask, f)


def _gauss_kernel(sigma_vox: float) -> np.ndarray:
    radius = max(1, int(np.ceil(4.0 * sigma_vox)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma_vox) ** 2)
    return k / k.sum()


@lru_cache(maxsize=1)
def _accelerator() -> tuple:
    """``(smooth, version)`` of the Rust module ``brkraw_fmri._accel``, ``(None, "")`` when it is absent.

    The one place that decides which code smooths, once per process. The module is one compiled file
    inside this package; the general wheel and a plain install from source do not have it. A module that
    does not load or has no ``smooth`` counts as absent.
    """
    try:
        from . import _accel

        func, version = _accel.smooth, str(getattr(_accel, "__version__", "?"))
    except Exception:  # noqa: BLE001 - a broken module must not stop the smoothing
        return None, ""
    return (func, version) if callable(func) else (None, "")


def smoothing_code() -> str:
    """What :func:`smooth` runs with: "rust <version>" or "numpy"."""
    func, version = _accelerator()
    return "numpy" if func is None else "rust %s" % version


def _smooth_rust(func, arr: np.ndarray, kernels: list) -> np.ndarray:
    """``arr`` (3D or 4D, float32 or float64, not empty) smoothed by ``func`` of the Rust module."""
    from .motion import _default_jobs

    kind = np.float32 if arr.dtype.itemsize == 4 else np.float64
    ready = np.require(arr, dtype=kind, requirements=["C", "A"])
    if arr.ndim == 3:
        ready = ready[..., None]
    return func(ready, kernels, _default_jobs()).reshape(arr.shape)


def smooth(data: np.ndarray, fwhm_mm: float, voxel_size: Sequence[float]) -> np.ndarray:
    """Separable Gaussian smoothing over x, y, z (FWHM in mm, edges replicated).

    Runs in Rust when the package holds its compiled module ``brkraw_fmri._accel``, else in numpy; the
    values are the same. It also runs in numpy when the module's file is there but does not load or has no
    callable ``smooth``.
    The Rust function takes only a C-contiguous, aligned array and refuses any other with a ValueError;
    any other array given here is copied into that form first.
    Rust does not follow numpy's floating-point error settings (``np.errstate``, ``np.seterr``) and gives
    no RuntimeWarning: infinities of both signs side by side give NaN, as in numpy, without a message.
    """
    func, _version = _accelerator()
    if (func is not None and isinstance(data, np.ndarray) and data.size
            and data.dtype.kind == "f" and data.dtype.itemsize == 4):
        arr = np.asarray(data)  # Rust reads float32 as it is
    else:
        arr = np.asarray(data, dtype=float)
    if arr.ndim not in (3, 4):
        raise ValueError("data must be 3D or 4D")
    vs = list(voxel_size)[:3]
    if len(vs) != 3:
        raise ValueError("voxel_size needs 3 values")
    if fwhm_mm <= 0:
        return arr.copy() if arr.dtype == float else arr.astype(float, order="C")
    if func is not None and arr.size:
        return _smooth_rust(func, arr, [_gauss_kernel(fwhm_mm * _FWHM_TO_SIGMA / float(v))
                                        for v in vs])
    return _smooth_numpy(arr, [_gauss_kernel(fwhm_mm * _FWHM_TO_SIGMA / float(v)) for v in vs])


def _smooth_numpy(arr, kernels):
    out = arr
    for axis, k in enumerate(kernels):
        if len(k) == 1:
            continue
        r = len(k) // 2
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def smooth_file(source, out, fwhm_mm, voxel_size=None, *, n_jobs=None, progress=None, cancel=None,
                floating=False):
    """Smooth a file into the run cache and return its Held handle.

    ``out`` has the number form of the cache by the range of the source, or float32 with
    ``floating``.
    """
    from .held import Held, _backend, _jobs, _report, _series_range

    image = source if isinstance(source, Held) else Held.open(source)
    jobs = _jobs(n_jobs)
    vs = np.linalg.norm(image.affine[:3, :3], axis=0) if voxel_size is None else list(voxel_size)[:3]
    if len(vs) != 3 or not np.all(np.isfinite(vs)) or min(vs) <= 0:
        raise ValueError("voxel_size needs three positive values")
    kernels = ([_gauss_kernel(fwhm_mm * _FWHM_TO_SIGMA / float(v)) for v in vs]
               if fwhm_mm > 0 else [[1.0]] * 3)
    func = _backend("smooth_file")
    if func is not None:
        func(image.path, out, kernels, jobs, _report(progress, cancel, "smooth"), image._first,
             bool(floating))
        return Held.open(out)

    def volume(t):
        return _smooth_numpy(image._volume(t), kernels)

    def writing(label, fraction):
        progress("smooth", fraction)

    report = writing if progress is not None else None
    # The number form comes from the source, as in Rust: smoothing stays inside its range.
    scale = ((0.0, 0.0, 0.0) if floating
             else _series_range(image._volume, image.shape, progress=report, cancel=cancel))
    return Held.write(out, volume, image.affine, image.tr, shape=image.shape, scale=scale,
                      progress=report, cancel=cancel, floating=floating)


def intensity_mask(data: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
    """Brain mask from the temporal mean; default threshold is 20% of its 98th percentile."""
    arr = np.asarray(data, dtype=float)
    mean = arr.mean(axis=-1) if arr.ndim == 4 else arr
    if threshold is None:
        threshold = 0.2 * float(np.percentile(mean, 98))
    return mean > threshold


def mask_mean(data: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Mean time series (t,) over the mask (whole volume when mask is None)."""
    arr = _as4d(data)
    m = _check_mask(arr, mask)
    if m is None:
        return arr.reshape(-1, arr.shape[-1]).mean(axis=0)
    if not m.any():
        raise ValueError("mask is empty")
    return arr[m].mean(axis=0)


NORMALISE_METHODS = ("none", "grand-mean", "percent", "zscore")
NORMALISE_UNITS = {"grand-mean": "grand mean = 100", "percent": "% signal change", "zscore": "z-score"}


def normalise(data: np.ndarray, method: str = "none", mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Signal normalisation. ``grand-mean``: the mean over the mask (default all voxels) and time -> 100
    (SPM); ``percent``: (x - voxel temporal mean) / voxel temporal mean * 100 (0 where the mean is 0);
    ``zscore``: (x - mean) / SD per voxel over time (0 where the SD is 0)."""
    arr = _as4d(data)
    if method == "none":
        return arr.copy()
    if method == "grand-mean":
        m = _check_mask(arr, mask)
        mean = float(arr.mean() if m is None or not m.any() else arr[m].mean())
        if mean == 0:
            raise ValueError("grand-mean scaling: the mean is 0")
        return arr * (100.0 / mean)
    mu = arr.mean(axis=3, keepdims=True)
    if method == "percent":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(mu != 0, 100.0 * (arr - mu) / np.where(mu != 0, mu, 1.0), 0.0)
    if method == "zscore":
        sd = arr.std(axis=3, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, (arr - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    raise ValueError("normalise: got %r, expected one of %s" % (method, ", ".join(NORMALISE_METHODS)))


# Relative run-time weight of each pipeline step on the progress bar. Basis: desk estimate (motion
# correction dominates the run time, the other steps are cheap), to be refined by measurement.
STEP_WEIGHTS = {"motion": 20.0}
DEFAULT_STEP_WEIGHT = 1.0


def step_bounds(steps: list) -> list:
    """(start, end) bar fractions of every step in ``steps``, by ``STEP_WEIGHTS``; spans 0 to 1."""
    w = [float(STEP_WEIGHTS.get(dict(st).get("name"), DEFAULT_STEP_WEIGHT)) for st in steps]
    total = sum(w) or 1.0
    out, acc = [], 0.0
    for x in w:
        out.append((acc / total, (acc + x) / total))
        acc += x
    return out


def run_pipeline(data: np.ndarray, tr: float, steps: list, *, voxel_size: Sequence[float],
                 mask: Optional[np.ndarray] = None,
                 motion: Optional[np.ndarray] = None,
                 progress=None, cancel=None, full_steps: Optional[list] = None,
                 start: int = 0) -> tuple:
    """Run ``steps`` in order; return (data, record).

    Each step is a dict with ``name`` in discard, detrend, regress, bandpass, smooth, mask plus
    its parameters: discard {n}; detrend {order}; regress {motion: 6|12|24, global: bool,
    mask_mean: bool}; bandpass {low, high}; smooth {fwhm_mm}; mask {threshold} (sets the mask
    from intensity when no mask is given). ``record`` lists the applied steps in order.

    normalise {method: none|grand-mean|percent|zscore} (the last step; the record carries its units).

    Also: motion {reference: "mean"|"first"} realigns the series and keeps its parameters for a
    later regress step (and in the record as ``params``); highpass {cutoff_hz}. ``progress``
    (label, fraction) is called per step; ``cancel`` (threading.Event) raises Cancelled.
    The fraction follows ``STEP_WEIGHTS``. For a run of part of a pipeline pass the whole list as
    ``full_steps`` and the index of ``steps[0]`` in it as ``start``: the bar stays continuous
    (the closing "done" tick is sent only when the run reaches the end of ``full_steps``).
    """
    from . import _tick

    cur = _as4d(data)
    cur_mask = _check_mask(cur, mask)
    mot = None if motion is None else np.asarray(motion, dtype=float)
    record: list = []
    whole = list(steps) if full_steps is None else list(full_steps)
    bounds = step_bounds(whole)
    finished = start + len(steps) >= len(whole)
    for i_step, step in enumerate(steps):
        step = dict(step)
        name = step.get("name")
        _tick(progress, cancel, str(name), bounds[start + i_step][0])
        if name == "discard":
            n = int(step["n"])
            cur = discard_volumes(cur, n)
            if mot is not None:
                mot = mot[n:]
        elif name == "detrend":
            cur = detrend(cur, int(step.get("order", 1)), cur_mask)
        elif name == "regress":
            cols = []
            model = step.get("motion")
            if model:
                if mot is None:
                    raise ValueError("regress step needs motion parameters")
                cols.append(motion_confounds(mot, int(model)))
            if step.get("global"):
                cols.append(mask_mean(cur, cur_mask)[:, None])
            if step.get("mask_mean"):
                cols.append(mask_mean(cur, cur_mask)[:, None])
            if not cols:
                raise ValueError("regress step has no confounds")
            cur = regress_nuisance(cur, np.hstack(cols), cur_mask)
        elif name == "bandpass":
            step.setdefault("low", 0.01)
            step.setdefault("high", 0.1)
            cur = bandpass(cur, tr, step["low"], step["high"], cur_mask)
        elif name == "highpass":
            cur = bandpass(cur, tr, float(step["cutoff_hz"]), None, cur_mask)
        elif name == "motion":
            from .motion import realign

            ref = step.get("reference", "mean")
            if ref == "first":
                ref = 0
            elif ref != "mean":
                raise ValueError("motion reference must be 'mean' or 'first'")
            lo, hi = bounds[start + i_step]
            cur, mot = realign(
                cur, voxel_size=voxel_size, reference=ref, mask=cur_mask,
                progress=lambda lab, f, lo=lo, hi=hi: _tick(progress, None, "motion", lo + (hi - lo) * f),
                cancel=cancel)
            step["params"] = mot.tolist()
        elif name == "smooth":
            cur = smooth(cur, float(step["fwhm_mm"]), voxel_size)
        elif name == "normalise":
            method = str(step.get("method", "none"))
            if method not in NORMALISE_METHODS:
                raise ValueError("normalise: got %r, expected one of %s" % (method, ", ".join(NORMALISE_METHODS)))
            cur = normalise(cur, method, cur_mask)
            step["units"] = NORMALISE_UNITS.get(method, "")
        elif name == "mask":
            if cur_mask is None:
                cur_mask = intensity_mask(cur, step.get("threshold"))
            cur = cur * cur_mask[..., None]
        else:
            raise ValueError("unknown step %r" % (name,))
        record.append(step)
    if finished:
        _tick(progress, cancel, "done", 1.0)
    return cur, record
