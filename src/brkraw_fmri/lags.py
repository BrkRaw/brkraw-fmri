"""Lag maps of one subject: the delay of each voxel against a reference series (numpy only).

The input is an already cleaned 4D series (x, y, z, n): nothing is filtered or regressed here.
For every whole-volume lag L within ``max_lag`` the Pearson r of ``reference[t]`` with
``voxel[t + L]`` is taken over the volumes t for which both t and t + L are kept, with the means
and norms of exactly these volumes. The highest r, which must be positive, gives the lag; a
parabola through it and its two neighbors refines the lag between volumes. A positive lag means
that the voxel follows the reference.

A global mean reference, and the voxel series with it, must come from data without global signal
regression. That is the duty of the caller; it cannot be checked here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _tick
from .metrics import _mask3
from .rest import _CONSTANT, _UNCHECKED, _keep, _plain, _prepare

__all__ = ["LagMap", "lag_map"]

_CHUNK = 4096  # voxels handled at once
_MIN_COMMON = 10  # volumes a lag needs
_REASONS = ("nan", "constant", "too_few_volumes", "peak_not_positive", "peak_at_end")
GSR_NOTE = ("the mean over the mask must come from data without global signal regression "
            "(the caller's duty, not checked)")


@dataclass
class LagMap:
    """``lag`` (s) and ``peak_r`` are (x, y, z); NaN outside the mask and without a value.

    ``peak_r`` is the highest r at a whole-volume lag (not the top of the parabola). ``counts``
    holds the voxels of the mask without a value, each under one reason.
    """

    lag: np.ndarray
    peak_r: np.ndarray
    counts: dict
    info: dict

    def record(self) -> dict:
        out = dict(self.info)
        out.update(kind="lag_map", voxels_without_value=self.counts)
        return _plain(out)


def _range(tr, max_lag, band):
    """``(max_lag in s, largest lag in volumes, origin)``."""
    if not (tr > 0 and math.isfinite(tr)):
        raise ValueError("tr must be positive")
    if band is not None:
        low, high = (float(v) for v in band)
        if not (0 <= low < high and math.isfinite(high)):
            raise ValueError("band must be (low, high) in Hz with 0 <= low < high")
    if max_lag is not None:
        origin = "typed"
    elif band is not None:
        max_lag, origin = 0.5 / high, "half the period of the upper band edge"
    else:
        raise ValueError("without band, max_lag (s) must be given")
    if not (max_lag > 0 and math.isfinite(max_lag)):
        raise ValueError("max_lag must be positive")
    steps = int(math.floor(max_lag / tr + 1e-9))
    if steps < 1:
        raise ValueError("max_lag %g s is shorter than one volume (TR %g s)" % (max_lag, tr))
    return float(max_lag), steps, origin


def _blocks(data, where):
    for a in range(0, where[0].size, _CHUNK):
        part = tuple(w[a : a + _CHUNK] for w in where)
        yield a, part, data[part]


def _mask_mean(data, where, keep, progress, cancel):
    """Mean series over the voxels of the mask that have a value, and their number."""
    total = np.zeros(keep.size)
    used = 0
    for a, _part, block in _blocks(data, where):
        _tick(progress, cancel, "lag map reference", a / where[0].size)
        _y, _finite, varying = _prepare(block, keep)
        with np.errstate(invalid="ignore"):
            total[keep] += np.asarray(block[varying], dtype=float)[:, keep].sum(axis=0)
        used += int(varying.sum())
    if not used:
        raise ValueError("no voxel of the mask has a value for the reference")
    return total / used, used


def _weights(reference, keep, steps):
    """Per lag, over the volume index of the voxel: which volumes count, the reference centered
    over them (both (n, lags)), their number and the sum of squares of the reference."""
    n, lags = keep.size, 2 * steps + 1
    common = np.zeros((n, lags))
    centered = np.zeros((n, lags))
    count = np.zeros(lags)
    power = np.zeros(lags)
    for col, lag in enumerate(range(-steps, steps + 1)):
        t = np.arange(max(-lag, 0), min(n, n - lag))
        t = t[keep[t] & keep[t + lag]]
        count[col] = t.size
        if t.size < _MIN_COMMON:
            continue
        x = reference[t] - reference[t].mean()
        common[t + lag, col] = 1.0
        centered[t + lag, col] = x
        sxx = float(x @ x)
        if math.sqrt(sxx / t.size) > _CONSTANT * max(abs(float(reference[t].mean())), 1.0):
            power[col] = sxx
    return common, centered, count, power


def _correlate(y, common, centered, count, power):
    """(rows, lags) r of the prepared rows ``y``; NaN where a lag or a row gives no value."""
    total = y @ common
    raw = (y * y) @ common
    syy = raw - total**2 / np.maximum(count, 1.0)
    ok = (power > 0) & (syy > 1e-12 * raw)
    r = (y @ centered) / np.sqrt(np.where(ok, syy * power, 1.0))
    return np.where(ok, np.clip(r, -1.0, 1.0), np.nan)


def _peaks(r, usable):
    """``(lag in volumes from the first column, peak r, reason)`` per row; reason -1 is a value.

    ``usable``: the lags that have enough common volumes.
    """
    rows, lags = r.shape
    at = np.arange(rows)
    filled = np.where(np.isfinite(r), r, -np.inf)
    best = filled.argmax(axis=1)
    top = filled[at, best]
    inner = np.clip(best, 1, lags - 2)
    before, after = r[at, inner - 1], r[at, inner + 1]
    reason = np.full(rows, -1)
    # the first reason that applies is kept, so they are set in reverse order
    reason[~(np.isfinite(before) & np.isfinite(after))] = _REASONS.index("too_few_volumes")
    reason[(best == 0) | (best == lags - 1)] = _REASONS.index("peak_at_end")
    reason[top <= 0] = _REASONS.index("peak_not_positive")
    reason[~np.isfinite(top) | (not usable.any())] = _REASONS.index("too_few_volumes")
    good = reason < 0
    shift = np.zeros(rows)
    curve = before[good] - 2.0 * top[good] + after[good]
    shift[good] = np.where(curve < 0, 0.5 * (before[good] - after[good])
                           / np.where(curve < 0, curve, 1.0), 0.0)
    lag = np.where(good, best + np.clip(shift, -0.5, 0.5), np.nan)
    return lag, np.where(good, top, np.nan), reason


def lag_map(data, reference, tr, mask=None, keep=None, max_lag: Optional[float] = None,
            band=None, progress=None, cancel=None) -> LagMap:
    """Lag (s) and peak r of every voxel of the 4D ``data`` against ``reference``.

    ``reference`` is a series (n,), or None or "mean" for the mean over the mask (over the voxels
    that are finite and not constant in the kept volumes). ``keep`` marks the volumes that count;
    a left-out volume never enters a result. ``max_lag`` (s) limits the lags to whole volumes
    within it; its default is half the period of the upper edge of ``band`` (low, high in Hz),
    so that a lag is not ambiguous, and without ``band`` it must be given. ``band`` only sets
    this default: nothing is filtered. ``progress`` (label, fraction) is called per chunk;
    ``cancel`` (threading.Event) raises :class:`brkraw_fmri.Cancelled`.

    A voxel is NaN and counted when it holds NaN or infinity in a kept volume, is constant, has
    no lag (or no neighbor of its peak) with 10 common volumes, has no positive r, or peaks at
    the end of the range.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    n = data.shape[3]
    keep = _keep(keep, n)
    tr = float(tr)
    max_lag, steps, origin = _range(tr, max_lag, band)
    if steps > n - 1:
        raise ValueError("max_lag is longer than the series")
    where = np.nonzero(m)
    _tick(progress, cancel, "lag map", 0.0)
    info = {
        "method": "Pearson r at whole-volume lags, parabola through the highest positive r and "
                  "its neighbors",
        "sign": "positive lag: the voxel follows the reference",
        "literature": _UNCHECKED,
        "tr": tr, "max_lag": max_lag, "max_lag_volumes": steps, "max_lag_origin": origin,
        "band": None if band is None else [float(v) for v in band],
        "volumes": n, "volumes_kept": int(keep.sum()), "voxels_in_mask": int(where[0].size),
        "min_common_volumes": _MIN_COMMON,
    }
    if reference is None or (isinstance(reference, str) and reference == "mean"):
        reference, used = _mask_mean(data, where, keep, progress, cancel)
        info.update(reference="mean over the mask", reference_voxels=used, note=GSR_NOTE)
    else:
        reference = np.array(reference, dtype=float)
        if reference.shape != (n,):
            raise ValueError("reference must have one value per volume (%d)" % n)
        info["reference"] = "series"
    if not np.isfinite(reference[keep]).all():
        raise ValueError("reference holds NaN or infinity in a kept volume")
    if not _prepare(reference[None], keep)[2][0]:
        raise ValueError("reference is constant")

    common, centered, count, power = _weights(reference, keep, steps)
    lag_out = np.full(data.shape[:3], np.nan)
    r_out = np.full(data.shape[:3], np.nan)
    counts = np.zeros(len(_REASONS), dtype=int)
    for a, part, block in _blocks(data, where):
        _tick(progress, cancel, "lag map", a / where[0].size)
        y, finite, varying = _prepare(block, keep)
        lag, top, reason = _peaks(_correlate(y, common, centered, count, power),
                                  count >= _MIN_COMMON)
        reason[~varying] = _REASONS.index("constant")
        reason[~finite] = _REASONS.index("nan")
        good = reason < 0
        lag_out[part] = np.where(good, (lag - steps) * tr, np.nan)
        r_out[part] = np.where(good, top, np.nan)
        counts += np.bincount(reason[~good], minlength=len(_REASONS))
    _tick(progress, cancel, "lag map", 1.0)
    info["voxels_with_value"] = int(where[0].size - counts.sum())
    return LagMap(lag=lag_out, peak_r=r_out,
                  counts={name: int(c) for name, c in zip(_REASONS, counts)}, info=info)
