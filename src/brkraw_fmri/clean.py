"""Filtering and nuisance regression of fMRI time series in one linear model.

:func:`clean` works on arrays with numpy; :func:`clean_file` and :func:`normalize_file` work from
file to file (:mod:`brkraw_fmri.held`), in Rust when the compiled module is there.

Without volumes left out every voxel series is fitted once, by least squares, with all of these
columns together: the mean, the removed frequencies (cosines of the type II discrete cosine
transform), drift (polynomials), motion and own columns. The residual is the cleaned series, so no
later step can bring back what an earlier one removed. Time is the last axis; frequencies are in
Hz; ``tr`` is in seconds.

The frequencies of a run of n volumes are f_m = m / (2 n tr), m = 0 .. n - 1, with the column
cos(pi m (2i + 1) / (2n)) over the volumes i.

Volumes left out are censored: a boolean censor mask (True = kept) takes them out of the nuisance
fit, the mean and the SD, so their values never change the result. The output keeps its length and
holds the mean level there: exactly 0 when the mean is removed (``keep_mean`` False, "percent",
"zscore"), else the voxel mean. The mask is returned with the data and written in the record, and
every later calculation on the data must use it. With a filter that removes frequencies, the
volumes left out are handled in four steps: (1) the data and every motion and own column are
interpolated linearly in time over them, from kept volumes only; (2) the mean, the removed
frequencies and drift are taken out of both on all volumes, in one projection; (3) the filtered
motion and own columns (and a constant) are fitted on the kept volumes only and subtracted; (4) the
censor mask is applied again. Interpolated values serve the filter only and are never in the
output. Without a filter there is no interpolation: one fit on the kept volumes.

Each line of step (1) runs between the two volumes at the edges of a gap, from and to the mean of
the kept volumes within 1 s of that edge (the edge volume included; at either end of the run the
gap holds the mean of its one side), our own choice, measured on synthetic noise.

References:
    24-column motion model: Friston KJ, Williams S, Howard R, Frackowiak RSJ, Turner R (1996).
    Movement-related effects in fMRI time-series. Magn Reson Med 35:346-355.
    doi:10.1002/mrm.1910350312
    Censoring in the fit, and interpolation before a filter (there by another method than the
    linear one used here): Power JD, Mitra A, Laumann TO, Snyder AZ, Schlaggar BL, Petersen SE
    (2014). Methods to detect, characterize, and remove motion artifact in resting state fMRI.
    NeuroImage 84:320-341. doi:10.1016/j.neuroimage.2013.08.048
    Censoring in the fit: Lemieux L, Salek-Haddadi A, Lund TE, Laufs H, Carmichael D (2007).
    Modelling large motion events in fMRI studies of patients with epilepsy. Magn Reson Imaging
    25:894-901. doi:10.1016/j.mri.2007.03.009
    Censoring in the fit: Caballero-Gaudes C, Reynolds RC (2017). Methods for cleaning the BOLD
    fMRI signal. NeuroImage 154:128-149. doi:10.1016/j.neuroimage.2016.12.018
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

import numpy as np

from . import __version__, _tick

KINDS = ("none", "high", "low", "band")
SCALES = ("none", "percent", "zscore")
DRIFT_ORDERS = (0, 1, 2, 3)
MOTION_SIZES = (6, 12, 24)
GROUPS = ("mean", "filter", "drift", "motion", "extra", "left_out")

# Size of the float64 voxel block(s) worked on at one time, shared by all jobs. The working
# memory besides the output is a few times this.
_BLOCK_BYTES = 24 * 1024 * 1024
# A unit-length column with less than this left after the earlier columns is collinear.
_COLLINEAR = 1e-6
# Interpolation over volumes left out starts and ends at the mean of the kept volumes this close
# to the edge of a gap.
_EDGE_SECONDS = 1.0


def _edge_volumes(tr: float) -> int:
    """The number m of volumes on each side of a gap whose kept ones are averaged."""
    return max(1, int(round(_EDGE_SECONDS / tr)))


def _number(name: str, value: Any, allowed: str = "a finite number above 0") -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s: got %r, allowed: %s" % (name, value, allowed)) from None
    if not math.isfinite(out) or out <= 0:
        raise ValueError("%s: got %r, allowed: %s" % (name, value, allowed))
    return out


def _run_shape(tr: Any, n: Any) -> tuple:
    step_tr = _number("tr", tr, "a repetition time in seconds above 0")
    if int(n) != n or int(n) < 2:
        raise ValueError("n: got %r, allowed: a whole number of volumes, 2 or more" % (n,))
    return step_tr, int(n)


def _hz(value: float) -> str:
    return "%.3g" % value


def _seconds(hz: float) -> str:
    return "%.3g" % (1.0 / hz)


@dataclass(frozen=True)
class Filter:
    """A frequency filter; ``low`` and ``high`` are the edges (Hz) of what is KEPT.

    ``kind`` "high" needs ``low``, "low" needs ``high``, "band" needs both, "none" takes neither.
    ``notch`` is a list of (center, width) in Hz that is removed, with every kind. The mean of a
    series is never removed.
    """

    kind: str = "none"
    low: Optional[float] = None
    high: Optional[float] = None
    notch: tuple = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError("kind: got %r, allowed: %s" % (self.kind, ", ".join(KINDS)))
        needs = {"none": (), "high": ("low",), "low": ("high",), "band": ("low", "high")}[self.kind]
        for name in ("low", "high"):
            value = getattr(self, name)
            if name in needs:
                allowed = "a frequency in Hz above 0 (kind %r needs it)" % self.kind
                object.__setattr__(self, name, _number(name, value, allowed))
            elif value is not None:
                raise ValueError("%s: got %r, allowed: None (kind %r does not use it)"
                                 % (name, value, self.kind))
        if self.kind == "band" and self.low >= self.high:
            raise ValueError("low: got %r, allowed: below high (%r)" % (self.low, self.high))
        allowed = "a list of (center, width) pairs in Hz"
        try:
            pairs = [tuple(p) for p in (() if self.notch is None else self.notch)]
        except TypeError:
            raise ValueError("notch: got %r, allowed: %s" % (self.notch, allowed)) from None
        if any(len(p) != 2 for p in pairs):
            raise ValueError("notch: got %r, allowed: %s" % (self.notch, allowed))
        object.__setattr__(self, "notch", tuple(
            (_number("notch center", c), _number("notch width", w)) for c, w in pairs))

    def removed(self, tr: float, n: int) -> np.ndarray:
        """Boolean array over the frequencies m / (2 n tr), m = 0 .. n - 1: True is removed.

        Raises ValueError when the filter does not fit a run of ``n`` volumes.
        """
        tr, n = _run_shape(tr, n)
        step = 0.5 / (n * tr)
        half = 0.5 / tr
        tol = step * 1e-6
        for name in ("low", "high"):
            value = getattr(self, name)
            if value is not None and value >= half - tol:
                raise ValueError("%s: got %r Hz, allowed: below half the sampling rate (%s Hz)"
                                 % (name, value, _hz(half)))
        if self.kind == "band" and self.high - self.low < step - tol:
            raise ValueError("high: got %r Hz with low %r Hz, allowed: at least one frequency step "
                             "of the run (%s Hz) above low" % (self.high, self.low, _hz(step)))
        freqs = np.arange(n) * step
        out = np.zeros(freqs.shape, dtype=bool)
        if self.low is not None:
            out |= freqs < self.low - tol
        if self.high is not None:
            out |= freqs > self.high + tol
        for center, width in self.notch:
            if center - width / 2 < -tol or center + width / 2 > half + tol:
                raise ValueError("notch: got (%r, %r) Hz, allowed: center +- width / 2 inside 0 to "
                                 "half the sampling rate (%s Hz)" % (center, width, _hz(half)))
            out |= np.abs(freqs - center) <= width / 2 + tol
        out[0] = False
        return out

    def describe(self, tr: float, n: int) -> str:
        """One sentence: what is kept, how many frequencies of the run, and the frequency step."""
        removed = self.removed(tr, n)[1:]
        if self.kind == "none":
            kept = "all frequencies"
        elif self.kind == "high":
            kept = "%s Hz and above (%s s per cycle or shorter)" % (_hz(self.low), _seconds(self.low))
        elif self.kind == "low":
            kept = "%s Hz and below (%s s per cycle or longer)" % (_hz(self.high), _seconds(self.high))
        else:
            kept = "%s to %s Hz (%s to %s s per cycle)" % (
                _hz(self.low), _hz(self.high), _seconds(self.low), _seconds(self.high))
        notches = []
        for center, width in self.notch:
            lo, hi = max(center - width / 2, 0.0), center + width / 2
            longest = _seconds(lo) if lo > hi * 1e-9 else "any longer"
            notches.append("%s to %s Hz (%s to %s s per cycle)" % (_hz(lo), _hz(hi), longest, _seconds(hi)))
        if notches:
            kept += " except " + " and ".join(notches)
        return ("The filter keeps %s: %d of the %d frequencies of this run are kept and %d removed, "
                "with a frequency step of %s Hz."
                % (kept, int((~removed).sum()), removed.size, int(removed.sum()), _hz(0.5 / (n * tr))))


def response(tr: float, n: int, filter: Optional[Filter] = None) -> tuple:
    """(frequencies in Hz, gain 0 or 1) of ``filter`` at the frequencies m / (2 n tr) of the run."""
    tr, n = _run_shape(tr, n)
    removed = (filter or Filter()).removed(tr, n)
    return np.arange(n) / (2 * n * tr), np.where(removed, 0.0, 1.0)


@dataclass(frozen=True, eq=False)
class Model:
    """The design of one run; made by :func:`build_model`."""

    n: int
    tr: float
    filter: Filter
    drift: Optional[int]
    columns: np.ndarray  # (n, p), full column rank
    names: tuple
    groups: tuple
    rank: int
    dof: int
    left_out: np.ndarray  # (n,) bool
    motion_columns: Optional[int]
    extra_names: tuple
    dropped: tuple  # ({"name", "group", "reason"}, ...)
    warnings: tuple
    basis: np.ndarray = field(repr=False)  # orthonormal columns over the volumes used
    # (n, k) orthonormal mean, filter and drift columns when volumes left out are interpolated for
    # the filter (``basis`` then holds the constant and the filtered motion and own columns)
    filter_basis: Optional[np.ndarray] = field(default=None, repr=False)
    # True: the basis spans what STAYS (a projection onto it), not what is taken out
    basis_keeps: bool = field(default=False, repr=False)
    filter_keeps: bool = field(default=False, repr=False)

    def record(self) -> dict:
        """Every setting and count as plain JSON data; see :func:`from_record`."""
        censored = int(self.left_out.sum())
        if not censored:
            way = "no volumes left out: one fit"
        elif self.filter_basis is None:
            way = "one fit on the kept volumes"
        else:
            way = ("linear interpolation for the filter, from the mean of the kept volumes within "
                   "%g s of each edge, nuisance fit on the kept volumes" % _EDGE_SECONDS)
        return {
            "left_out_way": way,
            "interpolated_volumes": 0 if self.filter_basis is None else censored,
            "edge_volumes": 0 if self.filter_basis is None else _edge_volumes(self.tr),  # m
            "n": self.n,
            "tr": self.tr,
            "filter": {"kind": self.filter.kind, "low": self.filter.low, "high": self.filter.high,
                       "notch": [list(p) for p in self.filter.notch]},
            "description": self.filter.describe(self.tr, self.n),
            "drift": self.drift,
            "motion_columns": self.motion_columns,
            "extra_names": list(self.extra_names),
            "leave_out": [int(i) for i in np.flatnonzero(self.left_out)],
            "censor": [bool(v) for v in ~self.left_out],  # True = kept
            "columns_per_group": {g: self.groups.count(g) for g in GROUPS},
            "dropped": [dict(d) for d in self.dropped],
            "rank": self.rank,
            "degrees_of_freedom": self.dof,
            "warnings": list(self.warnings),
            "versions": {"brkraw_fmri": __version__, "numpy": np.__version__},
        }


def _left_out(leave_out: Any, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    if leave_out is None:
        return out
    arr = np.asarray(leave_out)
    allowed = ("volume indices 0 to %d, a boolean array of length %d, or (%d, k) columns with "
               "a single 1 each" % (n - 1, n, n))
    if arr.ndim == 2 and arr.shape[0] == n:
        if not (np.isin(arr, (0, 1)).all() and (arr.sum(axis=0) == 1).all()):
            raise ValueError("leave_out: got columns that are not one volume each, allowed: " + allowed)
        out |= arr.astype(bool).any(axis=1)
    elif arr.ndim == 1 and arr.dtype == bool and arr.size == n:
        out |= arr
    elif arr.ndim == 1 and (arr.size == 0 or np.issubdtype(arr.dtype, np.integer)):
        if arr.size and (arr.min() < 0 or arr.max() >= n):
            raise ValueError("leave_out: got %r, allowed: %s" % (leave_out, allowed))
        out[arr.astype(np.intp)] = True
    else:
        raise ValueError("leave_out: got %r, allowed: %s" % (leave_out, allowed))
    return out


def _interpolate(values: np.ndarray, used: np.ndarray, near: int) -> np.ndarray:
    """(..., kept volumes) to (..., n): the kept values, and lines over the gaps.

    A line runs between the two edge volumes of a gap, from and to the mean of the kept volumes
    among the ``near`` volumes on that side, the edge volume included. A gap at an end of the run
    holds the mean of its one side.
    """
    at = np.flatnonzero(used)
    t = np.arange(used.size)
    j = np.clip(np.searchsorted(at, t, side="right") - 1, 0, at.size - 2)
    w = np.clip((t - at[j]) / (at[j + 1] - at[j]), 0.0, 1.0)
    out = values[..., j] * (1.0 - w) + values[..., j + 1] * w
    if near == 1:  # the edge volume is the mean: nothing to replace
        return out

    def before(k: int) -> np.ndarray:  # mean at the kept volume k, the last one before a gap
        first = np.searchsorted(at, at[k] - near + 1, side="left")
        return values[..., first:k + 1].mean(axis=-1, keepdims=True)

    def after(k: int) -> np.ndarray:  # mean at the kept volume k, the first one after a gap
        end = np.searchsorted(at, at[k] + near - 1, side="right")
        return values[..., k:end].mean(axis=-1, keepdims=True)

    if at[0] > 0:
        out[..., :at[0]] = after(0)
    if at[-1] < used.size - 1:
        out[..., at[-1] + 1:] = before(at.size - 1)
    for k in np.flatnonzero(np.diff(at) > 1):
        gap = slice(at[k] + 1, at[k + 1])
        out[..., gap] = before(k) * (1.0 - w[gap]) + after(k + 1) * w[gap]
    return out


def _orthogonal(v: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``v`` without its part in the orthonormal ``basis``."""
    for _ in range(2):  # a second pass keeps the basis orthonormal
        v = v - basis @ (basis.T @ v)
    return v


def _table(name: str, value: Any, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError("%s: got shape %r, allowed: (%d, columns), one row per volume"
                         % (name, arr.shape, n))
    return arr


def _motion_names(k: int) -> list:
    base = ["tx", "ty", "tz", "rx", "ry", "rz"]
    if k >= 12:
        base = base + [b + "_diff" for b in base]
    if k == 24:
        base = base + [b + "_sq" for b in base]
    return base


def build_model(n: int, tr: float, filter: Optional[Filter] = None, drift: Optional[int] = 1,
                motion: Any = None, extra: Any = None, leave_out: Any = None) -> Model:
    """Make the one model of a run of ``n`` volumes.

    ``drift`` is the polynomial order 0 to 3, or None; the mean is always in the model, so 0 and
    None give the same columns. ``motion`` is (n, 6 | 12 | 24), for example from
    ``preprocess.motion_confounds``. ``extra`` is (n, k), (n,) or a mapping name -> (n,).
    ``leave_out`` is volume indices, a boolean array of length n, or one column per volume.

    With volumes left out and a filter that removes frequencies, ``clean`` interpolates for the
    filter and fits the filtered motion and own columns on the kept volumes (see the module
    docstring), not ``Model.columns`` in one fit.

    Degrees of freedom are the kept volumes minus the columns used. With volumes left out and such
    a filter they are what mean, filter and drift leave of all ``n`` volumes, times the share of
    kept volumes, rounded down, minus the motion and own columns used; this is an approximation.

    Columns that are constant, collinear with earlier ones or not finite (on the volumes used)
    are not in ``Model.columns``; they are listed in ``Model.dropped`` with the reason. Raises
    ValueError when no degrees of freedom are left.
    """
    tr, n = _run_shape(tr, n)
    filter = filter or Filter()
    if drift is not None and (isinstance(drift, bool) or drift not in DRIFT_ORDERS):
        raise ValueError("drift: got %r, allowed: None, 0, 1, 2 or 3" % (drift,))
    removed = filter.removed(tr, n)
    out_mask = _left_out(leave_out, n)
    used = ~out_mask
    m = int(used.sum())

    phase = np.pi * (2 * np.arange(n) + 1) / (2 * n)
    stop = np.flatnonzero(removed)
    waves = np.cos(np.outer(phase, stop))
    trig: list = [("constant", "mean", np.ones(n))]
    trig += [("cos_%d" % k, "filter", waves[:, j]) for j, k in enumerate(stop)]
    cols: list = []
    if drift:
        poly = np.polynomial.legendre.legvander(np.linspace(-1.0, 1.0, n), int(drift))
        cols += [("drift_%d" % d, "drift", poly[:, d]) for d in range(1, int(drift) + 1)]
    motion_columns = None
    if motion is not None:
        mot = _table("motion", motion, n)
        motion_columns = mot.shape[1]
        if motion_columns not in MOTION_SIZES:
            raise ValueError("motion: got %d columns, allowed: 6, 12 or 24" % motion_columns)
        cols += [(name, "motion", mot[:, j]) for j, name in enumerate(_motion_names(motion_columns))]
    extra_names: tuple = ()
    if extra is not None:
        if isinstance(extra, Mapping):
            extra_names = tuple(str(key) for key in extra)
            values = [np.asarray(v, dtype=float) for v in extra.values()]
            if any(v.shape != (n,) for v in values):
                raise ValueError("extra: got shapes %r, allowed: (%d,) per name"
                                 % ([v.shape for v in values], n))
        else:
            table = _table("extra", extra, n)
            extra_names = tuple("extra_%d" % (j + 1) for j in range(table.shape[1]))
            values = list(table.T)
        cols += [(name, "extra", v) for name, v in zip(extra_names, values)]

    # Orthonormal basis. ``first`` is over the volumes used. To interpolate for the filter it holds
    # mean, filter and drift over all volumes, and ``second`` the filtered other columns over the
    # volumes used. Over all volumes the constant and the cosines are orthogonal already: they are
    # ``fixed``, or, where fewer frequencies are kept than removed, only their complement ``keep``
    # (the cosines of the kept frequencies) is made. Every other column is added one by one, so
    # that a column which adds nothing can be named.
    interpolating = bool(out_mask.any() and removed[1:].any()) and m > 1
    whole = np.ones(n, dtype=bool) if interpolating else used
    size_1 = int(whole.sum())
    fixed = keep = None
    n_fixed = 0
    kept: list = []
    asked = {g: 0 for g in GROUPS}
    asked["left_out"] = n - m
    if size_1 == n:
        n_fixed = len(trig)
        kept = list(trig)
        asked["mean"], asked["filter"] = 1, stop.size
        if n - n_fixed < n_fixed:
            keep = np.cos(np.outer(phase, np.flatnonzero(~removed)[1:])) * math.sqrt(2.0 / n)
        else:
            fixed = np.empty((n, n_fixed))
            fixed[:, 0] = 1.0 / math.sqrt(n)
            fixed[:, 1:] = waves * math.sqrt(2.0 / n)
    else:
        cols = trig + cols
    first = np.empty((size_1, min(size_1 - n_fixed, len(cols))))
    second = np.empty((m, min(m, 1 + len(cols)) if interpolating else 0))
    r1 = r2 = 0
    if interpolating:
        second[:, 0] = 1.0 / math.sqrt(m)
        r2 = 1

    def without_first(v: np.ndarray) -> np.ndarray:
        """``v`` without its part in the constant, the cosines and the columns of ``first``."""
        if keep is not None:
            v = keep @ (keep.T @ v)
        elif fixed is not None:
            v = _orthogonal(v, fixed)
        return _orthogonal(v, first[:, :r1])

    dropped: list = []
    for name, group, values in cols:
        if not np.isfinite(values[used]).all():
            dropped.append({"name": name, "group": group, "reason": "not finite"})
            continue
        nuisance = interpolating and group in ("motion", "extra")
        x = values[used] if nuisance else values[whole]
        v = x - x.mean() if group != "mean" and x.size else x.copy()
        size = np.linalg.norm(v)
        if group != "mean" and size <= 1e-10 * np.linalg.norm(x):
            dropped.append({"name": name, "group": group, "reason": "constant"})
            continue
        asked[group] += 1
        basis, taken = (second, r2) if nuisance else (first, r1)
        if taken == basis.shape[1]:
            dropped.append({"name": name, "group": group, "reason": "collinear"})
            continue
        if nuisance:
            v = _interpolate(v, used, _edge_volumes(tr))
            v = _orthogonal(without_first(v / np.linalg.norm(v))[used], second[:, :r2])
        else:
            v = without_first(v / size)
        left = np.linalg.norm(v)
        if left <= _COLLINEAR:
            dropped.append({"name": name, "group": group, "reason": "collinear"})
            continue
        basis[:, taken] = v / left
        if nuisance:
            r2 += 1
        else:
            r1 += 1
        kept.append((name, group, np.where(np.isfinite(values), values, 0.0)))
    rank = len(kept)
    # what mean, filter and drift leave of all volumes
    free = n - sum(c[1] in ("mean", "filter", "drift") for c in kept)
    others = sum(c[1] in ("motion", "extra") for c in kept)
    dof = free * m // n - others if interpolating else m - rank
    if dof <= 0:
        why = ""
        if interpolating:
            why = (": mean, filter and drift take %d and leave %d, of which the %d kept volumes "
                   "give %d, and motion and own columns take %d"
                   % (n - free, free, m, free * m // n, others))
        raise ValueError("no degrees of freedom left for %d volumes%s; columns asked for: %s"
                         % (n, why, ", ".join("%s %d" % (g, c) for g, c in asked.items() if c)))

    # The basis of the model: ``first`` with what is implied by ``fixed`` or ``keep``
    def whole_basis() -> tuple:
        if keep is not None:  # the columns of ``first`` lie in ``keep``: what stays is the rest
            if not r1:
                return keep, True
            turn = np.linalg.qr(keep.T @ first[:, :r1], mode="complete")[0]
            return keep @ turn[:, r1:], True
        if fixed is not None:
            return np.hstack([fixed, first[:, :r1]]), False
        return first[:, :r1].copy(), False

    basis_1, keeps_1 = whole_basis()
    for v_out in np.flatnonzero(out_mask):
        spike = np.zeros(n)
        spike[v_out] = 1.0
        kept.append(("left_out_%d" % v_out, "left_out", spike))

    warnings = []
    if dof < 0.1 * free or dof < 20:
        warnings.append("only %d degrees of freedom left of %d volumes (below 20, or below 10 %% of "
                        "the %d that mean, filter and drift leave)" % (dof, n, free))
    if dropped:
        shown = ", ".join("%s (%s)" % (d["name"], d["reason"]) for d in dropped[:10])
        more = " and %d more" % (len(dropped) - 10) if len(dropped) > 10 else ""
        warnings.append("%d columns not used: %s%s" % (len(dropped), shown, more))
    freqs = np.arange(n) / (2 * n * tr)
    for center, width in filter.notch:
        if not (np.abs(freqs[1:] - center) <= width / 2 + 0.5e-6 / (n * tr)).any():
            warnings.append("notch (%g, %g) Hz holds no frequency of this run" % (center, width))

    return Model(
        n=n, tr=tr, filter=filter, drift=None if drift is None else int(drift),
        columns=np.column_stack([c[2] for c in kept]), names=tuple(c[0] for c in kept),
        groups=tuple(c[1] for c in kept), rank=len(kept), dof=dof, left_out=out_mask,
        motion_columns=motion_columns, extra_names=extra_names, dropped=tuple(dropped),
        warnings=tuple(warnings),
        basis=second[:, :r2].copy() if interpolating else basis_1,
        filter_basis=basis_1 if interpolating else None,
        basis_keeps=keeps_1 and not interpolating, filter_keeps=keeps_1 and interpolating)


def from_record(record: Mapping, motion: Any = None, extra: Any = None) -> Model:
    """The model of a :meth:`Model.record` (or a ``clean`` record), given the same columns.

    A record without "edge_volumes" was interpolated from one volume at each edge. It is read
    when the TR gives m = 1, and refused when it interpolated and the TR gives more.
    """
    n = record["n"]
    near = _edge_volumes(record["tr"])
    if record.get("interpolated_volumes") and "edge_volumes" not in record and near > 1:
        raise ValueError("record: made by an earlier version that interpolated from one volume at "
                         "each edge; at a TR of %g s this version averages %d, so it cannot "
                         "repeat that result; clean the run again" % (record["tr"], near))
    size = record["motion_columns"]
    given = None if motion is None else _table("motion", motion, n).shape[1]
    if given != size:
        raise ValueError("motion: got %r columns, allowed: %r as in the record" % (given, size))
    names = list(record["extra_names"])
    wrong = "extra: got other columns, allowed: the own columns of the record %r" % (names,)
    if (extra is None) != (not names):
        raise ValueError(wrong)
    if names:
        if not isinstance(extra, Mapping):
            table = _table("extra", extra, n)
            if table.shape[1] != len(names):
                raise ValueError(wrong)
            extra = dict(zip(names, table.T))
        if set(extra) != set(names):
            raise ValueError(wrong)
        extra = {name: extra[name] for name in names}
    flt = record["filter"]
    return build_model(n, record["tr"], Filter(flt["kind"], flt["low"], flt["high"], flt["notch"]),
                       record["drift"], motion, extra, list(record["leave_out"]))


class CleanResult(NamedTuple):
    data: np.ndarray  # float32, the shape of the input
    censor: np.ndarray  # (t,) bool: True = kept; later calculations must use only these
    record: dict


def _nuisance(model: Model) -> tuple:
    """``(q, keeps)``: the residual is (y q) q^T when ``keeps``, else y - (y q) q^T.

    The residual is what lies outside the model: take the model out, or, when fewer columns are
    left than the model has, project onto those that are left (same result, less work).
    """
    q = model.basis
    if not model.basis_keeps and q.shape[0] - q.shape[1] < q.shape[1]:
        return np.linalg.qr(q, mode="complete")[0][:, q.shape[1]:], True
    return q, model.basis_keeps


def _tables(model: Model) -> list:
    """The fit of :func:`clean` as ``(A, B, keeps)`` applied in turn to the series over the volumes
    used, after their mean is taken out: y -> (y A) B^T when ``keeps``, else y - (y A) B^T.
    """
    ops = []
    if model.filter_basis is not None:
        used = ~model.left_out
        # the interpolation over the volumes left out is linear: a matrix (used, n)
        weights = _interpolate(np.eye(int(used.sum())), used, _edge_volumes(model.tr))
        basis = model.filter_basis
        ops.append((weights @ basis, basis[used], model.filter_keeps))
    q, keeps = _nuisance(model)
    ops.append((q, q, keeps))
    return [(np.ascontiguousarray(a, dtype=float), np.ascontiguousarray(b, dtype=float), bool(k))
            for a, b, k in ops]


def clean(data: np.ndarray, model: Model, mask: Optional[np.ndarray] = None, keep_mean: bool = True,
          scale: str = "none", progress=None, cancel=None,
          n_jobs: Optional[int] = None) -> CleanResult:
    """Fit ``model`` to every voxel of (x, y, z, t) or (voxels, t) ``data`` and take it out.

    ``scale``: "none" keeps the units (plus the voxel mean unless ``keep_mean`` is False);
    "percent" is 100 * residual / |mean|; "zscore" is residual / SD. Percent and z-score are
    around 0 whatever ``keep_mean`` is. Mean and SD are over the volumes used; a volume left out
    holds the mean level (exactly 0 when the mean is removed), and the returned ``censor`` mask
    is False there. A voxel that cannot be computed is NaN at every volume: outside
    ``mask``, constant or not finite at the volumes used, or without a scale (mean 0 for
    "percent", nothing left for "zscore"). The record counts them.

    ``n_jobs`` blocks are fitted at one time (None: one, and numpy's own threads do the work).
    ``progress(label, fraction)`` is called and ``cancel`` (threading.Event) checked between
    blocks; a set ``cancel`` raises ``Cancelled``. The input is not changed.
    """
    arr = np.asarray(data)
    if arr.ndim not in (2, 4) or arr.shape[-1] != model.n:
        raise ValueError("data: got shape %r, allowed: (x, y, z, %d) or (voxels, %d)"
                         % (arr.shape, model.n, model.n))
    if scale not in SCALES:
        raise ValueError("scale: got %r, allowed: %s" % (scale, ", ".join(SCALES)))
    jobs = 1 if n_jobs is None else n_jobs
    if int(jobs) != jobs or jobs < 1:
        raise ValueError("n_jobs: got %r, allowed: None or a whole number of 1 or more" % (n_jobs,))
    jobs = int(jobs)
    space = arr.shape[:-1]
    # Walk the voxels in memory order; a Fortran-ordered input is never copied as a whole.
    order = "F" if arr.flags.f_contiguous and not arr.flags.c_contiguous else "C"
    if mask is None:
        voxels = np.arange(int(np.prod(space)))
    else:
        inside = np.asarray(mask).astype(bool)
        if inside.shape != space:
            raise ValueError("mask: got shape %r, allowed: %r" % (inside.shape, space))
        voxels = np.flatnonzero(inside.ravel(order=order))
    out = np.full(arr.shape, np.nan, dtype=np.float32, order=order)
    used = ~model.left_out
    q, onto_rest = _nuisance(model)
    filtered = model.filter_basis
    size = max(1, _BLOCK_BYTES // (8 * model.n * jobs))
    keep = keep_mean and scale == "none"

    def fit(start: int) -> np.ndarray:
        """Fit one block, write it to ``out``; return counts (constant, not finite, no scale)."""
        where = np.unravel_index(voxels[start:start + size], space, order=order)
        y = np.array(arr[where], dtype=float)[:, used]
        finite = np.isfinite(y).all(axis=1)
        y[~finite] = 0.0
        flat = finite & (y.max(axis=1) == y.min(axis=1))
        good = finite & ~flat
        mean = y.mean(axis=1)
        y -= mean[:, None]
        spread = y.std(axis=1)
        if filtered is not None:  # interpolate for the filter only, then mask again
            z = _interpolate(y, used, _edge_volumes(model.tr))
            if model.filter_keeps:
                z = (z @ filtered) @ filtered.T
            else:
                z -= (z @ filtered) @ filtered.T
            y = z[:, used]
        if onto_rest:
            y = (y @ q) @ q.T
        else:
            y -= (y @ q) @ q.T
        no_scale = np.zeros(len(good), dtype=bool)
        if scale != "none":
            if scale == "percent":
                div = np.abs(mean) / 100.0
                no_scale = good & (div == 0)
            else:
                div = y.std(axis=1)
                no_scale = good & (div <= 1e-7 * spread)
            y /= np.where(no_scale | (div == 0), 1.0, div)[:, None]
        level = mean if keep else np.zeros_like(mean)
        series = np.empty((len(good), model.n), dtype=np.float32)
        series[:] = level[:, None]
        series[:, used] = y + level[:, None]
        series[~good | no_scale] = np.nan
        out[where] = series
        return np.array([flat.sum(), (~finite).sum(), no_scale.sum()])

    starts = range(0, voxels.size, size)
    counts = np.zeros(3, dtype=int)
    total = max(len(starts), 1)
    done = 0
    _tick(progress, cancel, "clean", 0.0)
    if jobs == 1:
        for start in starts:
            _tick(progress, cancel, "clean", done / total)
            counts += fit(start)
            done += 1
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            running: set = set()
            waiting = iter(starts)
            while True:
                while len(running) < jobs:
                    start = next(waiting, None)
                    if start is None:
                        break
                    _tick(progress, cancel, "clean", done / total)
                    running.add(pool.submit(fit, start))
                if not running:
                    break
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    counts += future.result()
                    done += 1
    _tick(progress, cancel, "done", 1.0)

    record = model.record()
    record["clean"] = {
        "keep_mean": bool(keep_mean), "scale": scale, "mask": mask is not None, "n_jobs": jobs,
        "voxels": int(np.prod(space)), "voxels_in_mask": int(voxels.size),
        "constant_voxels": int(counts[0]), "not_finite_voxels": int(counts[1]),
        "unscalable_voxels": int(counts[2]),
    }
    return CleanResult(out, ~model.left_out, record)


def _file_source(source):
    from .held import Held

    return source if isinstance(source, Held) else Held.open(source)


def _file_mask(mask, space) -> Optional[np.ndarray]:
    if mask is None:
        return None
    inside = np.asarray(mask).astype(bool)
    if inside.shape != space:
        raise ValueError("mask: got shape %r, allowed: %r" % (inside.shape, space))
    return inside


def _grand_mean(total: float, count: int) -> float:
    """The factor of "grand-mean" for the sum and number of the values; see ``steps.normalize``."""
    mean = total / count if count else 0.0
    if not mean > 0:
        raise ValueError("normalize: got 'grand-mean' for a series with the mean %.4g, allowed: a "
                         "series with a mean above 0" % mean)
    return 100.0 / mean


def _through_rust(func, image, out, ops, used, mask, keep, method, factor, jobs, progress) -> tuple:
    from .held import Held

    header = Held._header(image.shape, image.affine, image.tr, 0.0, 0.0, 0.0, floating=True)[0]
    everywhere = np.ones(image.shape[:3], dtype=bool) if mask is None else mask
    return func(image.path, out, header, ops, used, np.ascontiguousarray(everywhere.ravel(order="F")),
                np.ascontiguousarray(keep), method, factor, jobs, progress, image._first)


def _span(progress, cancel, label: str, start: float, stop: float):
    """The progress of one pass as the part ``start`` to ``stop`` of ``label``."""
    def tick(_label, fraction):
        _tick(progress, cancel, label, start + (stop - start) * fraction)
        _tick(None, cancel, label, fraction)

    return tick if progress is not None or cancel is not None else None


def clean_file(source, out, model: Model, mask: Optional[np.ndarray] = None,
               normalize: str = "none", *, n_jobs: Optional[int] = None, progress=None,
               cancel=None) -> CleanResult:
    """:func:`clean` with ``keep_mean=True`` and ``scale="none"``, then
    ``steps.normalize(cleaned, normalize, mask, censor)``, from file to file.

    ``source`` is a ``held.Held`` or what ``Held.open`` takes; ``out`` is a new .nii file in the
    float32 form of the cache. ``data`` of the result is the ``Held`` of ``out``. ``n_jobs`` None
    uses the usual number of jobs; the values do not depend on it. A cancelled or failed run
    leaves no file.
    """
    from . import held
    from .preprocess import NORMALISE_METHODS

    image = _file_source(source)
    if image.shape[3] != model.n:
        raise ValueError("data: got shape %r, allowed: (x, y, z, %d)" % (image.shape, model.n))
    if normalize not in NORMALISE_METHODS:
        raise ValueError("normalize: got %r, allowed: %s" % (normalize, ", ".join(NORMALISE_METHODS)))
    if n_jobs is not None and (int(n_jobs) != n_jobs or n_jobs < 1):
        raise ValueError("n_jobs: got %r, allowed: None or a whole number of 1 or more" % (n_jobs,))
    jobs = held._jobs(None if n_jobs is None else int(n_jobs))
    mask = _file_mask(mask, image.shape[:3])
    censor = ~model.left_out
    func = held._backend("clean_file")
    if func is None:
        from .steps import normalize as scaled

        done = clean(np.asarray(image), model, mask, keep_mean=True, scale="none",
                     progress=progress, cancel=cancel, n_jobs=jobs)
        data = scaled(done.data, normalize, mask, censor)
        written = held._write_float(out, data, image.affine, image.tr, progress, cancel)
        return CleanResult(written, done.censor, done.record)
    factor, start = 1.0, 0.0
    if normalize == "grand-mean":
        # the mean of a cleaned voxel over the kept volumes is its mean before cleaning
        start = 0.3
        stats = held.time_stats(image, censor, progress=_span(progress, cancel, "clean", 0.0, start))
        good = stats.finite & ~stats.equal
        if mask is not None:
            good &= mask
        factor = _grand_mean(float(stats.mean[good].sum()), int(good.sum()))
    constant, broken = _through_rust(
        func, image, out, _tables(model), np.ascontiguousarray(censor), mask, censor, normalize,
        factor, jobs, held._report(_span(progress, cancel, "clean", start, 1.0), None, "clean"))
    voxels = int(np.prod(image.shape[:3]))
    record = model.record()
    record["clean"] = {
        "keep_mean": True, "scale": "none", "mask": mask is not None, "n_jobs": jobs,
        "voxels": voxels, "voxels_in_mask": voxels if mask is None else int(mask.sum()),
        "constant_voxels": int(constant), "not_finite_voxels": int(broken),
        "unscalable_voxels": 0,
    }
    return CleanResult(held.Held.open(out), censor, record)


def normalize_file(source, out, method: str, mask: Optional[np.ndarray] = None,
                   keep: Optional[np.ndarray] = None, *, n_jobs: Optional[int] = None,
                   progress=None, cancel=None):
    """``steps.normalize`` of a series from file to file; returns the ``held.Held`` of ``out``.

    ``method`` is "grand-mean", "percent" or "zscore"; ``mask`` serves the factor of "grand-mean",
    ``keep`` (boolean, one per volume) names the volumes of the means and the SD.
    """
    from . import held
    from .preprocess import NORMALISE_METHODS

    methods = tuple(m for m in NORMALISE_METHODS if m != "none")
    if method not in methods:
        raise ValueError("method: got %r, allowed: %s (with 'none' there is nothing to write)"
                         % (method, ", ".join(methods)))
    image = _file_source(source)
    mask = _file_mask(mask, image.shape[:3])
    nt = image.shape[3]
    kept = np.ones(nt, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if kept.shape != (nt,):
        raise ValueError("keep: got shape %r, allowed: (%d,)" % (kept.shape, nt))
    jobs = held._jobs(n_jobs)
    func = held._backend("clean_file")
    if func is None:
        from .steps import normalize as scaled

        data = scaled(np.asarray(image), method, mask, kept)
        return held._write_float(out, data, image.affine, image.tr, progress, cancel)
    factor, start = 1.0, 0.0
    if method == "grand-mean":
        start = 0.3
        stats = held.time_stats(image, kept,
                                progress=_span(progress, cancel, "normalize", 0.0, start))
        chosen = stats.count > 0
        if mask is not None:
            chosen &= mask
        number = stats.count[chosen]
        factor = _grand_mean(float((stats.mean[chosen] * number).sum()), int(number.sum()))
    _through_rust(func, image, out, [], None, None, kept, method, factor, jobs,
                  held._report(_span(progress, cancel, "normalize", start, 1.0), None, "normalize"))
    return held.Held.open(out)
