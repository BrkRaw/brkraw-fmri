"""General linear model for fMRI: HRF, design matrix, OLS/AR(1) fit, contrasts."""
from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import hrf as _hrf
from .hrf import _gamma_pdf
from .preprocess import used_volumes
from .stats import _betacf, f_sf, norm_isf, t_sf, t_to_z
from .timing import volumes_held

__all__ = [
    "GLMResult", "spm_hrf", "hrf_derivatives", "cosine_drift", "design_matrix",
    "fit_glm", "t_contrast", "f_contrast", "fit_glm_4d", "contrast_maps",
    "hrf", "describe_hrf", "describe_model", "fitted", "condition_fit", "result_maps", "MAP_KINDS",
    "fir_contrasts", "condition_models", "percent_effect", "minus_log10_p", "model_maps",
]

MAP_KINDS = ("beta", "se", "t", "F", "z", "p", "-log10p")
MODEL_MAPS = ("model:r2", "model:residual_sd")
# What one slab of a 4D fit holds at one time, in bytes; one slice that needs more is a slab alone.
_SLAB_BYTES = 128 * 1024 * 1024


def _hrf_raw(tr: float, oversampling: int, time_length: float, onset: float,
             delay: float = 6.0, undershoot: float = 16.0, dispersion: float = 1.0,
             u_dispersion: float = 1.0, ratio: float = 1.0 / 6.0) -> np.ndarray:
    dt = tr / oversampling
    t = np.arange(0.0, time_length, dt) - onset
    peak = _gamma_pdf(t / dispersion, delay / dispersion) / dispersion
    under = _gamma_pdf(t / u_dispersion, undershoot / u_dispersion) / u_dispersion
    return peak - ratio * under


def spm_hrf(tr: float, oversampling: int = 16, time_length: float = 32.0,
            onset: float = 0.0) -> np.ndarray:
    """SPM canonical double-gamma HRF sampled every ``tr / oversampling`` s; sums to 1."""
    h = _hrf_raw(tr, oversampling, time_length, onset)
    return h / h.sum()


def hrf(tr: float, *, peak: float = 6.0, undershoot: float = 16.0, ratio: float = 1.0 / 6.0,
        dispersion: float = 1.0, u_dispersion: float = 1.0, length: float = 32.0,
        oversampling: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Double-gamma HRF (peak and undershoot in s); returns (t, h) with h summing to 1."""
    h = _hrf_raw(tr, oversampling, length, 0.0, delay=peak, undershoot=undershoot,
                 dispersion=dispersion, u_dispersion=u_dispersion, ratio=ratio)
    t = np.arange(h.size) * (tr / oversampling)
    return t, h / h.sum()


def describe_hrf(model: Any = "spm", **params: Any) -> str:
    """One line naming the response model and its parameters."""
    spec = _hrf.resolve(model, params)
    if spec.name == "boxcar":
        return "block regressor (boxcar), no HRF convolution"
    if spec.name == "double-gamma":
        p = spec.params
        tol = 1e-3
        canon = all(abs(p[q.name] - q.default) <= tol for q in spec.model.params)
        r = "1/6" if abs(p["ratio"] - 1.0 / 6.0) <= tol else f"{p['ratio']:g}"
        line = f"double-gamma HRF: peak {p['peak']:g} s, undershoot {p['undershoot']:g} s, ratio {r}"
        if p["dispersion"] != 1.0 or p["u_dispersion"] != 1.0:
            line += f", dispersion {p['dispersion']:g}/{p['u_dispersion']:g}"
        return line + (" (SPM canonical)" if canon else " (custom)")
    if spec.name == "fir":
        step = f"{spec.params['step']:g} s" if spec.params["step"] else "one TR"
        return (f"FIR: window {spec.length:g} s, bins of {step}, one regressor per bin from each "
                "event onset (event duration not used)")
    values = ", ".join(f"{k} {v:g}" for k, v in spec.params.items())
    if spec.name == "formula":
        return f"own formula HRF: {spec.formula}" + (f" with {values}" if values else "")
    if spec.name == "curve":
        t = spec.curve[0]
        return f"own curve HRF: {len(t)} points, {t[0]:g} to {t[-1]:g} s, linear interpolation"
    return f"{spec.model.title} HRF: {values} (s)"


def condition_models(conditions: Sequence[str], hrf_model: Any = "spm",
                     hrf_params: Optional[dict] = None) -> dict:
    """{condition: :class:`brkraw_fmri.hrf.HRFSpec`}. ``hrf_model`` is a name, a spec or
    ``{condition: name or spec}`` (others get "spm"); ``hrf_params`` apply to a single model and to
    the names of a mapping."""
    if isinstance(hrf_model, dict):
        unknown = set(hrf_model) - set(conditions)
        if unknown:
            raise ValueError(f"hrf_model names unknown condition(s) {sorted(unknown)}")
        out = {}
        for c in conditions:
            m = hrf_model.get(c, "spm")
            out[c] = m if isinstance(m, _hrf.HRFSpec) else _hrf.make(m, hrf_params)
        return out
    spec = _hrf.resolve(hrf_model, hrf_params)
    return {c: spec for c in conditions}


def hrf_derivatives(tr: float, oversampling: int = 16, hrf_params: Optional[dict] = None,
                    hrf_model: Any = "spm") -> tuple[np.ndarray, np.ndarray]:
    """Time and dispersion derivatives of the HRF (SPM canonical by default)."""
    spec = _hrf.resolve(hrf_model, hrf_params)
    return (spec.derivative("time", tr, int(oversampling)),
            spec.derivative("dispersion", tr, int(oversampling)))


def fir_contrasts(names: Sequence[str], condition: str,
                  bins: Optional[Sequence[int]] = None) -> tuple[np.ndarray, np.ndarray]:
    """For a FIR condition: (t vector of the mean over ``bins`` (numbered from 1; all by default),
    F matrix over all bins)."""
    pattern = re.compile(re.escape(condition) + r"_fir(\d+)")
    matches = ((i, pattern.fullmatch(n)) for i, n in enumerate(names))
    cols = {int(m.group(1)): i for i, m in matches if m}
    if not cols:
        raise ValueError(f"no FIR regressor for condition {condition!r}")
    chosen = list(cols) if bins is None else list(bins)
    if not chosen or any(b not in cols for b in chosen):
        raise ValueError(f"FIR bins must be from 1 to {len(cols)}, got {chosen}")
    vec = np.zeros(len(names))
    vec[[cols[b] for b in chosen]] = 1.0 / len(chosen)
    F = np.zeros((len(cols), len(names)))
    for row, b in enumerate(sorted(cols)):
        F[row, cols[b]] = 1.0
    return vec, F


def _bad(name: str, given: Any, allowed: str) -> ValueError:
    return ValueError("%s: got %s, allowed: %s" % (name, given, allowed))


def _frames(frame_times: Any) -> np.ndarray:
    """The frame times as floats; ValueError when they do not increase or are no finite numbers."""
    allowed = "one list of finite times in s, each above the one before"
    try:
        given = np.asarray(frame_times)
    except (TypeError, ValueError):  # rows of unequal length
        raise _bad("frame_times", type(frame_times).__name__, allowed) from None
    if given.ndim != 1 or given.dtype.kind not in "iuf":
        raise _bad("frame_times", "values of type %s and shape %r" % (given.dtype, given.shape),
                   allowed)
    out = given.astype(float)
    wrong = np.flatnonzero(~np.isfinite(out))
    if wrong.size:
        raise _bad("frame_times", "%g at frame %d (from 0)" % (out[wrong[0]], wrong[0]), allowed)
    back = np.flatnonzero(out[1:] <= out[:-1])
    if back.size:
        at = back[0]
        raise _bad("frame_times", "%g s at frame %d (from 0) after %g s" % (out[at + 1], at + 1,
                                                                             out[at]), allowed)
    return out


def _tr_of(frame_times: np.ndarray, tr: Any) -> float:
    """``tr`` when it is given, else the median step of the frame times (of :func:`_frames`)."""
    allowed = "a finite repetition time in s above 0"
    if tr is None:
        if frame_times.size < 2:
            raise ValueError("tr: got None with %d frame(s), allowed: %s, because a TR is worked "
                             "out from 2 frames or more" % (frame_times.size, allowed))
        with np.errstate(over="ignore"):
            tr = float(np.median(np.diff(frame_times)))  # judged like a given one
    try:
        out = math.nan if isinstance(tr, (bool, np.bool_, str, bytes)) else float(tr)
    except (TypeError, ValueError, OverflowError):
        out = math.nan
    if not (math.isfinite(out) and out > 0):
        raise ValueError("tr: got %r, allowed: %s" % (tr, allowed))
    return out


def _drift_count(n: int, tr: float, cutoff: float) -> int:
    """The number of columns of :func:`cosine_drift` for ``n`` frames."""
    if n < 2 or cutoff <= 0:
        return 0
    # 1e-6 of a column: a cosine at the cutoff counts whatever the rounding of the product
    return max(min(n - 1, int(math.floor(2.0 * n * tr * cutoff + 1e-6))), 0)


def cosine_drift(frame_times: Sequence[float], cutoff: float,
                 tr: Optional[float] = None) -> np.ndarray:
    """Discrete cosine drift basis (n_frames, k) for a high-pass ``cutoff`` in Hz.

    Column k = 1, 2, ... has the frequency k / (2 n TR). The basis holds every column with
    k / (2 n TR) <= ``cutoff``, one exactly at the cutoff included, and at most n - 1 columns;
    it is empty when the first column lies above the cutoff. ``tr`` (s) None: the median step of
    ``frame_times`` (2 frames or more).
    """
    ft = _frames(frame_times)
    n = ft.size
    step = _tr_of(ft, tr)
    idx = np.arange(n)
    cols = [math.sqrt(2.0 / n) * np.cos(math.pi * (idx + 0.5) * k / n)
            for k in range(1, _drift_count(n, step, cutoff) + 1)]
    return np.stack(cols, axis=1) if cols else np.zeros((n, 0))


def _event_rows(events: Any) -> list[tuple[float, float, str]]:
    allowed = ("a list of events, each a mapping with an onset or exactly (onset, duration, "
               "trial_type), with a finite onset (s) and a finite duration of 0 or more (s)")

    def number(value: Any) -> float:
        if isinstance(value, (bool, np.bool_)) or np.ndim(value):
            raise ValueError
        return float(value)

    if isinstance(events, (str, bytes, Mapping)) or not np.iterable(events):
        raise _bad("events", type(events).__name__, allowed)
    rows = []
    for r in events:
        try:
            if isinstance(r, Mapping):
                onset, duration, name = r["onset"], r.get("duration", 0.0), r.get("trial_type", "task")
            elif isinstance(r, (str, bytes)):
                raise ValueError
            else:
                onset, duration, name = r
            onset, duration = number(onset), number(duration)
            if not (math.isfinite(onset) and math.isfinite(duration) and duration >= 0):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise _bad("events", repr(r), allowed) from None
        rows.append((onset, duration, str(name)))
    return rows


def _grid_start(first_frame: float, onsets: Sequence[float], reach: float, dt: float) -> int:
    """Where the fine time grid of one condition begins, in whole steps ``dt`` from time 0: at or
    before the earliest of the first frame, 0 and the first onset. Steps that end more than
    ``reach`` (s) before the first frame are left out, because no response lasts from there into
    the run. Time 0 is thus a point of the grid, and an early event moves no other."""
    start = math.floor(min(first_frame, 0.0, min(onsets)) / dt)
    return max(start, math.floor((first_frame - reach) / dt))


def _boxcar_column(frame_times: np.ndarray, rows: Sequence[tuple], tr: float) -> np.ndarray:
    """1 at every frame whose time lies in [onset, onset + duration) of an event, else 0.
    An event that holds no frame time marks the one frame in whose span it begins.

    Judged by :func:`brkraw_fmri.timing.volumes_held`, not on a time grid."""
    out = np.zeros(frame_times.size)
    for onset, duration, _ in rows:
        first, end = volumes_held(onset, duration, frame_times, tr)
        out[first:end] = 1.0  # empty for -1:0, before the first span, and for one after the last
    return out


def design_matrix(frame_times: Sequence[float], events: Any, *, hrf_model: Any = "spm",
                  drift_cutoff: float = 1.0 / 128.0, derivatives: Sequence[str] = (),
                  confounds: Optional[np.ndarray] = None,
                  confound_names: Optional[Sequence[str]] = None,
                  hrf_params: Optional[dict] = None,
                  tr: Optional[float] = None) -> tuple[np.ndarray, list[str]]:
    """Build the design matrix: conditions (HRF-convolved), confounds, drift, constant.

    ``hrf_model`` is a name of :data:`brkraw_fmri.hrf.MODELS` (or "spm", "none"), a spec from
    :func:`brkraw_fmri.hrf.make`, or ``{condition: model}``. ``derivatives`` may contain "time"
    and/or "dispersion". ``hrf_params`` are the parameters of the model (for "spm" the keyword
    arguments of :func:`hrf`). ``tr`` (s) is the TR of the kernels, the rounding of onsets, the
    drift and the FIR step, and one frame is enough with it; None: the median step of
    ``frame_times`` (2 frames or more). An event, or the part of it, before the first frame counts
    with what its response still has in the run. For the smooth responses onsets and ends are
    rounded to a time grid through time 0, at most half a step (0.0625 s at TR 2 s). A boxcar
    ("none") is 1 at the frames whose time lies in [onset, onset + duration) and 0 elsewhere; an
    event that holds no frame time, whatever its duration, marks the frame in whose span it begins:
    one TR from the frame time minus the time of a frame within its volume, which is the first
    frame time modulo TR.
    A FIR condition gives columns ``<condition>_fir01`` ..., bin j at the frames whose time lies in
    [onset + (j - 1) x step, onset + j x step). For these two :mod:`brkraw_fmri.timing` says which
    frame a time meets.
    Returns (X, names); warns when a response is cut at its end or longer than the time between events.
    """
    ft = _frames(frame_times)
    n = ft.size
    tr = _tr_of(ft, tr)
    if not n:
        raise _bad("frame_times", "no frame", "one frame or more")
    for d in derivatives:
        if d not in ("time", "dispersion"):
            raise ValueError(f"unknown derivative {d!r}")
    rows = _event_rows(events)
    conds = sorted({r[2] for r in rows})
    specs = condition_models(conds, hrf_model, hrf_params)
    onsets = np.unique([r[0] for r in rows])
    min_gap = float(np.diff(onsets).min()) if onsets.size > 1 else None
    messages: list[str] = []
    cols: list[np.ndarray] = []
    names: list[str] = []
    for c in conds:
        spec = specs[c]
        if spec.name == "fir":
            if derivatives:
                raise ValueError("FIR has no derivatives")
            step = spec.fir_step(tr)
            bins = sum(_hrf.fir_bins(ft, onset, spec.length, step, tr)
                       for onset, _, tt in rows if tt == c)
            for j, col in enumerate(bins):
                if not col.any():
                    raise ValueError(f"FIR bin {j + 1} of {c!r} holds no volume; use a longer "
                                     "step or a shorter window")
                cols.append(col)
                names.append(f"{c}_fir{j + 1:02d}")
            continue
        if spec.name == "boxcar":
            for d in derivatives:
                spec.derivative(d, tr)  # refuses: a boxcar has none
            cols.append(_boxcar_column(ft, [r for r in rows if r[2] == c], tr))
            names.append(c)
            continue
        kernels = [("", spec.kernel(tr)[1])]
        for d in derivatives:
            kernels.append(("_derivative" if d == "time" else "_dispersion", spec.derivative(d, tr)))
        dt = tr / spec.samples_per_tr(tr)
        begin = _grid_start(float(ft[0]), [r[0] for r in rows if r[2] == c], spec.length + tr, dt)
        stop = math.ceil((ft[-1] + tr + spec.length) / dt)
        grid = np.arange(begin, stop) * dt
        box = np.zeros(grid.size)
        for onset, dur, tt in rows:
            if tt != c:
                continue
            i0 = int(round(onset / dt)) - begin
            i1 = max(i0 + 1, int(round((onset + dur) / dt)) - begin)
            box[max(i0, 0):max(i1, 0)] = 1.0
        factor = spec.regressor_factor(tr)
        for suffix, k in kernels:
            conv = np.convolve(box, k)[: grid.size] * factor
            cols.append(np.interp(ft, grid, conv))
            names.append(c + suffix)
        messages += [m for m in spec.warnings(tr, min_gap) if m not in messages]
    for m in messages:
        warnings.warn(m, UserWarning, stacklevel=2)
    if confounds is not None:
        cf = np.asarray(confounds, dtype=float)
        if cf.ndim == 1:
            cf = cf[:, None]
        if cf.ndim != 2 or cf.shape[0] != n:
            raise _bad("confounds", "the shape %r" % (cf.shape,), "one row for each of the %d "
                       "frames" % n)
        if confound_names is not None and len(confound_names) != cf.shape[1]:
            raise _bad("confound_names", "%d name(s)" % len(confound_names),
                       "one name for each of the %d confounds" % cf.shape[1])
        for j in range(cf.shape[1]):
            cols.append(cf[:, j])
            names.append(confound_names[j] if confound_names is not None else f"confound{j + 1}")
    drift = cosine_drift(ft, drift_cutoff, tr)
    for j in range(drift.shape[1]):
        cols.append(drift[:, j])
        names.append(f"drift{j + 1}")
    cols.append(np.ones(n))
    names.append("constant")
    return np.stack(cols, axis=1), names


@dataclass
class GLMResult:
    """Fitted GLM: beta (p, n), residuals (t, n), sigma2 (n,), dof, XtX_inv, ar1_rho."""
    beta: np.ndarray
    residuals: Optional[np.ndarray]  # None: not kept, see ``fwhm``
    sigma2: np.ndarray
    dof: float
    XtX_inv: np.ndarray  # (p, p), or (n, p, p) when AR(1) whitening was used
    ar1_rho: Optional[np.ndarray] = None
    X: Optional[np.ndarray] = None
    names: Optional[list] = None
    sst: Optional[np.ndarray] = None  # centred total sum of squares per voxel (raw space)
    ssr: Optional[np.ndarray] = None  # residual sum of squares per voxel (raw space)
    mean: Optional[np.ndarray] = None  # mean of the fitted series per voxel (raw space)
    keep: Optional[np.ndarray] = None  # volumes of the fit; None: all. ``X`` keeps every row.
    fwhm: Optional[np.ndarray] = None  # smoothness of residuals that are not kept, per axis


def _whiten(A: np.ndarray, rho: float, starts: Optional[np.ndarray] = None) -> np.ndarray:
    out = np.empty_like(A)
    out[0] = math.sqrt(1.0 - rho * rho) * A[0]
    out[1:] = A[1:] - rho * A[:-1]
    if starts is not None:  # rows after a gap begin anew, as the first row does
        out[starts] = math.sqrt(1.0 - rho * rho) * A[starts]
    return out


def _check_determined(full: np.ndarray, kept: np.ndarray, names: Optional[Sequence[str]]) -> None:
    """ValueError naming the regressors that all volumes determine and the kept ones do not."""
    finite = full[np.isfinite(full).all(axis=1)]
    rank_full, rank_kept = np.linalg.matrix_rank(finite), np.linalg.matrix_rank(kept)
    if rank_kept >= rank_full:
        return
    row = np.linalg.svd(finite, full_matrices=False)[2][:rank_full].T  # (p, rank_full)
    null = np.linalg.svd(kept @ row, full_matrices=True)[2][rank_kept:].T
    weight = np.abs(row @ null).max(axis=1)
    lost = [str(names[j]) if names is not None else "column %d (from 0)" % j
            for j in np.flatnonzero(weight > 1e-6)]
    raise ValueError(
        "the %d kept volumes of %d no longer determine the regressor(s) %s (rank %d of the design, "
        "%d on all volumes)" % (kept.shape[0], full.shape[0], ", ".join(lost), rank_kept, rank_full))


def fit_glm(Y: np.ndarray, X: np.ndarray, *, ar1: bool = False, names: Optional[Sequence[str]] = None,
            progress: Any = None, cancel: Any = None, keep: Any = None) -> GLMResult:
    """Fit Y (t, n) = X beta by OLS, optionally with AR(1) prewhitening.

    ``keep`` (boolean, one per volume, True = used): the rows of the other volumes leave Y and X,
    so each costs one degree of freedom and needs no column. ``dof`` is the kept volumes minus
    the rank of X on them. ``residuals`` has every volume, NaN at the left-out ones; ``X`` keeps
    every row, so :func:`fitted` gives the model curve of all volumes. AR(1): rho comes from the
    pairs of neighbors that are both kept, scaled to their number (with nothing left out it is
    the usual estimate), and whitening starts anew after a gap. ValueError when the kept volumes
    no longer determine a regressor (named), leave no degree of freedom or, with ``ar1``, hold no
    two neighbors.
    """
    from . import _tick

    _tick(progress, cancel, "glm", 0.0)
    r = _fit(Y, X, ar1, progress, cancel, keep, names)
    r.names = None if names is None else list(names)
    _tick(progress, cancel, "glm", 1.0)
    return r


@dataclass
class _Setup:
    """What a fit takes from the design and ``keep`` alone, the same for every series."""
    X: np.ndarray  # the rows of the kept volumes
    full_X: np.ndarray
    used: Optional[np.ndarray]
    total: int  # volumes
    dof: float
    xtx_inv: np.ndarray
    second: Optional[np.ndarray]  # AR(1) with ``keep``: kept rows whose neighbor before is kept
    starts: Optional[np.ndarray]  # AR(1) with ``keep``: kept rows where whitening begins anew


def _setup(total: int, X: np.ndarray, ar1: bool, keep: Any, names: Optional[Sequence[str]]) -> _Setup:
    """Every check of a fit of ``total`` volumes, and what does not depend on the series."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != total:
        raise _bad("X", "the shape %r" % (X.shape,), "one row for each of the %d volumes of Y"
                   % total)
    if names is not None and len(names) != X.shape[1]:
        raise _bad("names", "%d name(s)" % len(names), "one name for each of the %d columns of X"
                   % X.shape[1])
    used = used_volumes(keep, total, "fit_glm")
    full_X = X
    if used is not None:
        X = X[used]
        _check_determined(full_X, X, names)
    t = X.shape[0]
    rank = int(np.linalg.matrix_rank(X))
    dof = float(t - rank)
    if used is not None and dof < 1:
        raise ValueError("fit_glm needs at least %d kept volumes for a design of rank %d; keep "
                         "leaves %d of %d" % (rank + 1, rank, t, total))
    second = starts = None
    if ar1 and used is not None:
        adjacent = np.concatenate([[False], np.diff(np.flatnonzero(used)) == 1])
        second = np.flatnonzero(adjacent)
        if not second.size:
            raise ValueError("AR(1) needs two neighboring kept volumes; keep leaves %d of %d and "
                             "no two of them are neighbors" % (t, total))
        starts = ~adjacent
    return _Setup(X, full_X, used, total, dof, np.linalg.pinv(X.T @ X), second, starts)


def _binned_rho(res: np.ndarray, setup: _Setup) -> np.ndarray:
    """The AR(1) rho of each series of OLS residuals (kept volumes, series), rounded to 0.01."""
    if setup.second is None:
        num = (res[1:] * res[:-1]).sum(axis=0)
    else:
        second = setup.second
        num = (res[second] * res[second - 1]).sum(axis=0) * ((res.shape[0] - 1) / second.size)
    den = (res ** 2).sum(axis=0)
    rho = np.clip(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), -0.99, 0.99)
    return np.round(rho * 100.0) / 100.0


def _fit_series(Y: np.ndarray, setup: _Setup, ar1: bool, tick: Any,
                shared: Optional[np.ndarray] = None):
    """The fit of Y (kept volumes, series): (beta, residuals, sigma2, XtX_inv per series or None,
    rho or None, sst, ssr, mean). ``shared`` (AR(1), one per series, of a part of a fit): the bin
    of that series holds others in the whole fit; alone here it is solved as two, so its rounding
    is that of the whole fit."""
    X, dof = setup.X, setup.dof
    t, n = Y.shape
    beta = setup.xtx_inv @ X.T @ Y
    res = Y - X @ beta
    sst = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    if not ar1:
        sigma2 = (res ** 2).sum(axis=0) / dof
        return beta, res, sigma2, None, None, sst, (res ** 2).sum(axis=0), Y.mean(axis=0)
    binned = _binned_rho(res, setup)
    beta = np.zeros((X.shape[1], n))
    res = np.zeros((t, n))
    xinv = np.zeros((n, X.shape[1], X.shape[1]))
    bins = np.unique(binned)
    for i_bin, r in enumerate(bins):
        tick(0.1 + 0.9 * i_bin / max(len(bins), 1))
        sel = np.where(binned == r)[0]
        if shared is not None and sel.size == 1 and shared[sel[0]]:
            sel = np.repeat(sel, 2)
        Xw = _whiten(X, float(r), setup.starts)
        Yw = _whiten(Y[:, sel], float(r), setup.starts)
        xi = np.linalg.pinv(Xw.T @ Xw)
        b = xi @ Xw.T @ Yw
        beta[:, sel] = b
        res[:, sel] = Yw - Xw @ b
        xinv[sel] = xi
    sigma2 = (res ** 2).sum(axis=0) / dof
    ssr = ((Y - X @ beta) ** 2).sum(axis=0)
    return beta, res, sigma2, xinv, binned, sst, ssr, Y.mean(axis=0)


def _fit(Y, X, ar1, progress, cancel, keep=None, names=None) -> GLMResult:
    from . import _tick

    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2:
        raise _bad("Y", "the shape %r" % (Y.shape,), "(volumes,) or (volumes, series)")
    setup = _setup(Y.shape[0], X, ar1, keep, names)
    if setup.used is not None:
        Y = Y[setup.used]
    beta, res, sigma2, xinv, rho, sst, ssr, mean = _fit_series(
        Y, setup, ar1, lambda f: _tick(progress, cancel, "glm", f))
    if setup.used is not None:
        every = np.full((setup.total, res.shape[1]), np.nan)
        every[setup.used] = res
        res = every
    return GLMResult(beta, res, sigma2, setup.dof, xinv if ar1 else setup.xtx_inv, rho,
                     setup.full_X, None, sst, ssr, mean, setup.used)


def _slabs(bytes_of_slice: np.ndarray, fixed: int) -> list:
    """(first, end) of runs of slices that hold at most ``_SLAB_BYTES`` together with ``fixed``;
    a slice that alone holds more is a run of its own."""
    out, first, held = [], 0, fixed
    for z, size in enumerate(bytes_of_slice.tolist()):
        if z > first and held + size > _SLAB_BYTES:
            out.append((first, z))
            first, held = z, fixed
        held += size
    if bytes_of_slice.size:
        out.append((first, bytes_of_slice.size))
    return out


class _Smoothness:
    """The estimate of :func:`residual_fwhm`, given the slices of the third axis in their order."""

    def __init__(self) -> None:
        self.total = [0.0, 0.0, 0.0]
        self.pairs = [0, 0, 0]
        self.before = None  # (unit residuals on the grid of the slice before, where they are)

    def _add(self, axis: int, a: np.ndarray, b: np.ndarray, pair: np.ndarray) -> None:
        if pair.any():
            d = ((a - b) ** 2).sum(axis=-1)[pair]
            self.total[axis] += d.sum()
            self.pairs[axis] += d.size

    def add(self, res: np.ndarray, mask: np.ndarray) -> None:
        """``res`` (kept volumes, voxels) of the voxels of ``mask`` (x, y), in its C order."""
        # volume after volume, whatever the layout and the number of voxels: what is left of a
        # constant voxel is rounding, and another order of the sum would give another direction
        mean = np.zeros(res.shape[1])
        for row in res:
            mean += row
        res = res - mean / res.shape[0]
        norm = np.sqrt((res ** 2).sum(axis=0))
        ok = norm > 0
        u = np.zeros_like(res)
        u[:, ok] = res[:, ok] / norm[ok]
        grid = np.zeros(mask.shape + (res.shape[0],))
        grid[mask] = u.T
        valid = np.zeros(mask.shape, dtype=bool)
        valid[mask] = ok
        self._add(0, grid[:-1], grid[1:], valid[:-1] & valid[1:])
        self._add(1, grid[:, :-1], grid[:, 1:], valid[:, :-1] & valid[:, 1:])
        if self.before is not None:
            self._add(2, self.before[0], grid, self.before[1] & valid)
        self.before = grid, valid

    def fwhm(self) -> np.ndarray:
        out = np.zeros(3)
        for ax in range(3):
            if not self.pairs[ax]:
                out[ax] = np.nan
                continue
            r = 1.0 - self.total[ax] / self.pairs[ax] / 2.0
            if r <= 0:
                out[ax] = 0.0
            elif r >= 1:
                out[ax] = np.inf
            else:
                out[ax] = np.sqrt(-1.0 / (4.0 * np.log(r))) * np.sqrt(8.0 * np.log(2.0))
        return out


def _quad(result: GLMResult, c: np.ndarray) -> np.ndarray:
    """c' XtX_inv c per voxel for a contrast row c (p,)."""
    if result.XtX_inv.ndim == 2:
        return np.full(result.beta.shape[1], float(c @ result.XtX_inv @ c))
    return np.einsum("p,npq,q->n", c, result.XtX_inv, c)


def t_contrast(result: GLMResult, c: Sequence[float]) -> dict:
    """t contrast: dict(effect, se, t, p, z, dof); p is one-sided (upper tail)."""
    c = np.asarray(c, dtype=float).ravel()
    effect = c @ result.beta
    se = np.sqrt(result.sigma2 * _quad(result, c))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, effect / np.where(se > 0, se, 1.0), 0.0)
    p = np.asarray(t_sf(t, result.dof))
    z = np.asarray(t_to_z(t, result.dof))
    return {"effect": effect, "se": se, "t": t, "p": p, "z": z, "dof": result.dof}


def f_contrast(result: GLMResult, C: np.ndarray) -> dict:
    """F contrast over the rows of C (q, p): dict(F, p, z, dof1, dof2)."""
    C = np.atleast_2d(np.asarray(C, dtype=float))
    q = C.shape[0]
    n = result.beta.shape[1]
    cb = C @ result.beta  # (q, n)
    F = np.zeros(n)
    for v in range(n):
        xi = result.XtX_inv if result.XtX_inv.ndim == 2 else result.XtX_inv[v]
        m = np.linalg.pinv(C @ xi @ C.T)
        s2 = result.sigma2[v]
        F[v] = (cb[:, v] @ m @ cb[:, v]) / (q * s2) if s2 > 0 else 0.0
    p = np.asarray(f_sf(F, q, result.dof))
    z = np.asarray(norm_isf(p))
    return {"F": F, "p": p, "z": z, "dof1": q, "dof2": result.dof}


def fit_glm_4d(data: np.ndarray, mask: np.ndarray, X: np.ndarray, *, ar1: bool = False,
               names: Optional[Sequence[str]] = None, progress: Any = None,
               cancel: Any = None, keep: Any = None, residuals: bool = True) -> GLMResult:
    """Fit the GLM to the masked voxels of 4D data (x, y, z, t); columns follow C-order of mask.

    ``data`` may be a mapped file; it is read and fitted by slabs of the third axis. ``keep`` is
    that of :func:`fit_glm`. ``residuals=False``: the result holds no residuals and ``fwhm`` holds
    their smoothness (see :func:`residual_fwhm`). AR(1) reads the series twice: the bins of rho
    first."""
    from . import _tick

    mask = np.asarray(mask, dtype=bool)
    if np.ndim(data) != 4:
        raise _bad("data", "the shape %r" % (np.shape(data),), "a 4D array (x, y, z, volumes)")
    if mask.shape != np.shape(data)[:3]:
        raise _bad("mask", "the shape %r" % (mask.shape,), "that of a volume of the data, %r"
                   % (np.shape(data)[:3],))
    data = np.asarray(data)
    _tick(progress, cancel, "glm", 0.0)
    setup = _setup(data.shape[3], X, ar1, keep, names)
    rows = np.arange(setup.total) if setup.used is None else np.flatnonzero(setup.used)
    t, p, n = rows.size, setup.X.shape[1], int(np.count_nonzero(mask))
    index = np.zeros(mask.shape, dtype=np.intp)
    index[mask] = np.arange(n)
    beta = np.zeros((p, n))
    sigma2, sst, ssr, mean = (np.zeros(n) for _ in range(4))
    xinv = np.zeros((n, p, p)) if ar1 else setup.xtx_inv
    rho = np.zeros(n) if ar1 else None
    res = smooth = None
    if residuals:
        res = np.full((setup.total, n), np.nan)
    else:
        smooth = _Smoothness()
    # per voxel: six series at a time and the AR(1) matrices; per slab: the grids of the smoothness
    slabs = _slabs(8 * (6 * t + p * (p + 3)) * mask.sum(axis=(0, 1)),
                   0 if residuals else 5 * 8 * t * mask.shape[0] * mask.shape[1])

    def read(z0, z1):
        """(mask of the slab, its result columns, its series (kept volumes, voxels))"""
        inside = mask[:, :, z0:z1]
        columns = index[:, :, z0:z1][inside]
        values = np.empty((columns.size, t))
        if columns.size:
            for row, volume in enumerate(rows):
                values[:, row] = data[:, :, z0:z1, volume][inside]
        # one series alone is solved as two: its rounding is that of a fit with other series
        if n > 1 and columns.size == 1:
            values = np.repeat(values, 2, axis=0)
        return inside, columns, values.T

    shared = None
    first = 0.0
    if ar1:  # the bins are those of the whole fit: rho of every voxel first
        for k, (z0, z1) in enumerate(slabs):
            _tick(progress, cancel, "glm", 0.1 * k / len(slabs))
            _, columns, Y = read(z0, z1)
            rho[columns] = _binned_rho(Y - setup.X @ (setup.xtx_inv @ setup.X.T @ Y),
                                       setup)[:columns.size]
            del Y
        _, which, counts = np.unique(rho, return_inverse=True, return_counts=True)
        shared = counts[which.reshape(-1)] > 1
        first = 0.1
    for k, (z0, z1) in enumerate(slabs):
        def tick(f, k=k):
            _tick(progress, cancel, "glm", first + (1.0 - first) * (k + f) / len(slabs))

        tick(0.0)
        inside, columns, Y = read(z0, z1)
        own = slice(0, columns.size)
        here = None
        if ar1:
            here = np.resize(shared[columns], Y.shape[1])
        b, e, s2, xi, r, total_ss, residual_ss, average = _fit_series(Y, setup, ar1, tick, here)
        beta[:, columns] = b[:, own]
        sigma2[columns], sst[columns] = s2[own], total_ss[own]
        ssr[columns], mean[columns] = residual_ss[own], average[own]
        if ar1:
            xinv[columns], rho[columns] = xi[own], r[own]
        if residuals:
            res[np.ix_(rows, columns)] = e[:, own]
        else:
            slice_of = np.nonzero(inside)[2]
            for z in range(z1 - z0):
                smooth.add(e[:, own][:, slice_of == z], inside[:, :, z])
        del Y, b, e
    result = GLMResult(beta, res, sigma2, setup.dof, xinv, rho, setup.full_X,
                       None if names is None else list(names), sst, ssr, mean, setup.used,
                       None if residuals else smooth.fwhm())
    _tick(progress, cancel, "glm", 1.0)
    return result


def _mask_of(result: GLMResult, mask: Any) -> np.ndarray:
    """The mask of a fit; ValueError when it does not select one voxel for each fitted series."""
    mask = np.asarray(mask, dtype=bool)
    voxels, series = int(np.count_nonzero(mask)), result.beta.shape[1]
    if voxels != series:
        raise _bad("mask", "%d voxel(s)" % voxels, "the mask of the fit, one voxel for each of "
                   "the %d fitted series" % series)
    return mask


def contrast_maps(result: GLMResult, mask: np.ndarray, c: np.ndarray) -> dict:
    """3D maps for a contrast: a 1D ``c`` gives beta/se/t/z/p; a 2D ``c`` gives F/z/p.

    ``mask`` is the one of the fit."""
    mask = _mask_of(result, mask)
    c = np.asarray(c, dtype=float)
    if c.ndim == 1 or c.shape[0] == 1:
        r = t_contrast(result, c.ravel())
        keys = {"beta": "effect", "se": "se", "t": "t", "z": "z", "p": "p"}
        fill = {"p": 1.0}
    else:
        r = f_contrast(result, c)
        keys = {"F": "F", "z": "z", "p": "p"}
        fill = {"p": 1.0}
    out = {}
    for name, key in keys.items():
        vol = np.full(mask.shape, fill.get(name, 0.0))
        vol[mask] = r[key]
        out[name] = vol
    return out


def percent_effect(result: GLMResult, c: Sequence[float], mask: Optional[np.ndarray] = None) -> dict:
    """The effect of the t contrast ``c`` in percent of the mean of the fitted series.

    Returns ``{"effect", "unit"}``. ``effect`` is NaN where that mean is not above zero; with
    ``mask`` (the one of the fit) it is a 3D map, 0 outside the mask, else one value per series.
    """
    if result.mean is None:
        raise ValueError("the result does not hold the mean of the fitted series")
    value = np.asarray(c, dtype=float).ravel() @ result.beta
    above = result.mean > 0
    effect = np.where(above, 100.0 * value / np.where(above, result.mean, 1.0), np.nan)
    if mask is not None:
        mask = _mask_of(result, mask)
        volume = np.zeros(mask.shape)
        volume[mask] = effect
        effect = volume
    return {"effect": effect, "unit": "percent of the mean of the fitted series"}


def describe_model(names: Sequence[str], *, hrf_params: Optional[dict] = None, hrf_model: Any = "spm",
                   drift_cutoff: Optional[float] = 1.0 / 128.0, ar1: bool = False,
                   derivatives: Sequence[str] = (),
                   confound_names: Optional[Sequence[str]] = None) -> list:
    """Plain-language lines describing every regressor and the model options."""
    names = list(names)
    conf = set(confound_names or ())

    def base(n):
        m = re.fullmatch(r"(.*)_fir\d+", n)
        return m.group(1) if m else n

    conds = list(dict.fromkeys(
        base(n) for n in names
        if n != "constant" and n not in conf and not re.fullmatch(r"drift\d+", n)
        and not (n.endswith("_derivative") and n[: -len("_derivative")] in names)
        and not (n.endswith("_dispersion") and n[: -len("_dispersion")] in names)))
    if isinstance(hrf_model, dict):
        specs = condition_models(conds, hrf_model, hrf_params)
        lines = [f"HRF of {c}: {describe_hrf(specs[c])}" for c in conds]
        used = list(specs.values())
    else:
        spec = _hrf.resolve(hrf_model, hrf_params)
        specs = {c: spec for c in conds}
        lines = [describe_hrf(spec)]
        used = [spec]
    if derivatives:
        lines.append("HRF derivatives: " + ", ".join(derivatives))
    for n in names:
        if n == "constant":
            kind = "constant"
        elif re.fullmatch(r"drift\d+", n):
            kind = "drift cosine"
        elif n in conf:
            kind = "confound"
        elif n.endswith("_derivative") and n[: -len("_derivative")] in names:
            kind = "derivative (time) of " + n[: -len("_derivative")]
        elif n.endswith("_dispersion") and n[: -len("_dispersion")] in names:
            kind = "derivative (dispersion) of " + n[: -len("_dispersion")]
        elif base(n) != n and specs[base(n)].name == "fir":
            kind = f"FIR bin {int(n.rsplit('_fir', 1)[1])} of {base(n)}"
        elif specs[n].name == "boxcar":
            kind = "condition (boxcar)"
        else:
            kind = "condition convolved with HRF"
        lines.append(f"{n}: {kind}")
    if drift_cutoff:
        lines.append(f"drift: cosine high-pass, cutoff {1.0 / drift_cutoff:g} s")
    else:
        lines.append("drift: off")
    lines.append("AR(1) prewhitening: " + ("on" if ar1 else "off"))
    step = ("regressors multiplied by the sample step in s, so they do not depend on TR or "
            "oversampling")
    texts = {"sum": "sum 1", "peak": f"peak 1 ({step})", "none": f"none ({step})"}
    scalings = list(dict.fromkeys(s.scaling for s in used if s.name not in ("boxcar", "fir")))
    if scalings:
        lines.append("HRF scaling: " + "; ".join(texts[s] for s in scalings)
                     + "; the size of beta depends on it")
    return lines


def _column_fit(result: GLMResult, cols: Optional[Sequence[int]], ts, voxel):
    if result.X is None:
        raise ValueError("result has no design matrix")
    if ts is not None:
        beta = fit_glm(np.asarray(ts, dtype=float), result.X, ar1=result.ar1_rho is not None,
                       keep=result.keep).beta[:, 0]
    elif voxel is not None:
        beta = result.beta[:, int(voxel)]
    else:
        beta = result.beta
    X = result.X
    if cols is not None:
        X, beta = X[:, list(cols)], beta[list(cols)]
    return X @ beta


def fitted(result: GLMResult, ts: Optional[np.ndarray] = None, voxel: Optional[int] = None) -> np.ndarray:
    """Fitted model X @ beta: (t,) for ``voxel`` (index into the fitted columns) or for ``ts``
    (a series refit with the same X); all fitted voxels (t, n) when neither is given."""
    return _column_fit(result, None, ts, voxel)


def condition_fit(result: GLMResult, condition: str, ts: Optional[np.ndarray] = None,
                  voxel: Optional[int] = None) -> np.ndarray:
    """The part of the fit due to one condition (its column and derivative or FIR columns @ beta)."""
    names = result.names
    if names is None:
        raise ValueError("result has no regressor names")
    cols = [i for i, n in enumerate(names)
            if n == condition or n in (condition + "_derivative", condition + "_dispersion")
            or re.fullmatch(re.escape(condition) + r"_fir\d+", n)]
    if not cols:
        raise ValueError(f"no regressor for condition {condition!r}")
    return _column_fit(result, cols, ts, voxel)


def _minus_log10_tail(t: float, dof: float, two_sided: bool) -> float:
    """-log10 of the p value of a ``t`` far above 0, all in logarithms: nothing underflows."""
    t = min(t, 1e300)
    a = dof / 2.0
    log_x = math.log(dof) - 2.0 * math.log(t) - math.log1p(dof / t / t)  # x = dof / (dof + t^2)
    x = math.exp(log_x)
    log_p = (math.lgamma(a + 0.5) - math.lgamma(a) - math.lgamma(0.5) + a * log_x
             + 0.5 * math.log1p(-x) + math.log(_betacf(a, 0.5, x) / a))
    return -(log_p if two_sided else log_p - math.log(2.0)) / math.log(10.0)


def minus_log10_p(p: Any, t: Any, dof: float, two_sided: bool = True) -> np.ndarray:
    """-log10 of ``p``, the p values of the ``t`` values; finite for every ``t``.

    Where ``p`` is too small to be held as a number it is worked out from ``t`` (Student's t with
    ``dof``), ``two_sided`` or of the upper tail alone."""
    p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
    size = np.abs(t) if two_sided else t
    far = (p < 1e-30) & (size > 0)
    out = -np.log10(np.where(far, 1.0, p)) + 0.0  # no -0.0
    out[far] = [_minus_log10_tail(float(v), float(dof), two_sided) for v in size[far]]
    return out


def model_maps(result: GLMResult, mask: np.ndarray) -> dict:
    """3D maps of the whole model, 0 outside ``mask`` (the one of the fit): "r2", the share of the
    variance around the mean that the model explains (not without the sums of squares), and
    "residual_sd", the standard deviation of what is left, in the unit of the data."""
    mask = np.asarray(mask, dtype=bool)

    def vol(values):
        v = np.zeros(mask.shape)
        v[mask] = values
        return v

    out = {}
    if result.sst is not None and result.ssr is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(result.sst > 0, 1.0 - result.ssr / np.where(result.sst > 0, result.sst, 1.0), 0.0)
        out["r2"] = vol(r2)
    out["residual_sd"] = vol(np.sqrt(result.sigma2))
    return out


def result_maps(result: GLMResult, mask: np.ndarray, contrasts: dict) -> dict:
    """3D maps keyed "<contrast>:<kind>" plus "model:r2" and "model:residual_sd".

    ``contrasts`` maps a name to a 1D vector (t contrast: beta, se, t, z, p, -log10p) or a 2D
    matrix (F contrast: F, z, p, -log10p).
    """
    mask = np.asarray(mask, dtype=bool)
    out = {}
    for name, c in contrasts.items():
        maps = contrast_maps(result, mask, c)
        for kind in MAP_KINDS:
            if kind == "-log10p":
                p = maps["p"]
                out[f"{name}:{kind}"] = np.where(mask, -np.log10(np.maximum(p, 1e-300)), 0.0)
            elif kind in maps:
                out[f"{name}:{kind}"] = maps[kind]
    out.update(("model:" + name, values) for name, values in model_maps(result, mask).items())
    return out


def residual_fwhm(result: GLMResult, mask: np.ndarray, shape=None) -> np.ndarray:
    """Smoothness (FWHM in voxels per axis) from GLM residuals (Forman/Kiebel estimator).

    Residuals are scaled to unit norm per voxel; for neighbouring voxel pairs inside the mask
    the mean of sum_t (u_a - u_b)^2 equals 2 (1 - r), and for Gaussian-smoothed noise
    r = exp(-1 / (4 s^2)), so s^2 = -1 / (4 ln r) and FWHM = s sqrt(8 ln 2).

    A result without residuals (``fit_glm_4d(..., residuals=False)``) gives the ``fwhm`` that the
    fit worked out; ``mask`` is then the one of the fit.
    """
    mask = np.asarray(mask, dtype=bool)
    if shape is not None and tuple(shape)[:3] != mask.shape:
        raise ValueError("shape does not match mask")
    if result.residuals is None and result.fwhm is None:
        raise ValueError("the result holds neither residuals nor their smoothness (fwhm)")
    res = None if result.residuals is None else np.asarray(result.residuals)  # (t, n)
    series = result.beta.shape[1] if res is None else res.shape[1]
    if series != int(mask.sum()):
        raise ValueError("residual columns do not match the mask")
    if res is None:
        return np.array(result.fwhm, dtype=float)
    rows = np.arange(res.shape[0]) if result.keep is None else np.flatnonzero(result.keep)
    index = np.zeros(mask.shape, dtype=np.intp)
    index[mask] = np.arange(series)
    smooth = _Smoothness()
    for z in range(mask.shape[2]):
        inside = mask[:, :, z]
        smooth.add(np.asarray(res[np.ix_(rows, index[:, :, z][inside])], dtype=float), inside)
    return smooth.fwhm()
