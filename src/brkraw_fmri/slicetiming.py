"""Slice timing correction: every slice moved to one acquisition time (numpy only).

Volume ``t`` of a slice acquired ``times[j]`` s after the volume start was sampled at
``t * tr + times[j]``. :func:`correct` estimates the value at ``t * tr + reference``, that
is, at the position ``t + (reference - times[j]) / tr`` of the voxel series in volumes.
The times are given by the caller; the acquisition order is not guessed here.

The interpolation is a Hann-windowed sinc over ``2 * half_width`` volumes with weights
normalized to sum 1. Where that window does not fit at the two ends of the run it is
Catmull-Rom cubic, and linear in the last interval only. The cubic of the first interval
needs a volume before the first one; the straight continuation ``2 x0 - x1`` stands in for
it, which keeps constants and lines. A position before the first or after the last volume
takes the nearest volume. ``half_width`` is 2 or more: with 1 the window moves a straight
line by up to 0.2 volumes. The correction belongs before motion correction, on the
acquisition grid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from . import _tick

__all__ = ["SliceTiming", "correct"]

_CHUNK_VALUES = 1 << 18  # values (voxels x volumes) of one slice handled at once
_NO_SHIFT = 1e-9  # in volumes: below this a slice is already at the reference time
_SLAB_BYTES = 256 * 1024 * 1024  # of the series of one slab of correct_file


@dataclass(frozen=True)
class SliceTiming:
    """Result of :func:`correct`.

    ``data`` is float32 in the shape of the input, ``reference`` the reference time in s,
    ``shift`` the time in s each slice was moved by (reference minus its acquisition time)
    and ``record`` plain JSON data.
    """

    data: np.ndarray
    reference: float
    shift: np.ndarray
    record: Dict[str, Any]


def _check_times(times: Sequence[float], tr: float, n_slices: int) -> np.ndarray:
    values = np.asarray(times, dtype=float)
    if values.shape != (n_slices,):
        raise ValueError(
            "times must hold one acquisition time per slice: %d slices along the slice axis, "
            "got times of shape %s" % (n_slices, values.shape)
        )
    if not np.all((values >= 0) & (values < tr)):
        raise ValueError("every slice time must be from 0 to below tr = %g s, got %s" % (tr, values.tolist()))
    return values


def _reference_time(reference: Union[str, float], times: np.ndarray, tr: float) -> float:
    if isinstance(reference, str):
        if reference == "first":
            return 0.0
        if reference == "middle":
            # fsum: the same value whatever the order of the slices
            return math.fsum(times.tolist()) / times.size
        raise ValueError("reference must be 'first', 'middle' or a time in s, got %r" % reference)
    value = float(reference)
    if not 0 <= value < tr:
        raise ValueError("the reference time must be inside the TR (0 to below %g s), got %r" % (tr, reference))
    return value


def _cubic(f: float) -> tuple:
    """Catmull-Rom weights of the samples at -1, 0, 1, 2 for the position ``f``."""
    f2, f3 = f * f, f * f * f
    return (
        -0.5 * f3 + f2 - 0.5 * f,
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * f3 - 0.5 * f2,
    )


def _taps(out, series, start: int, stop: int, offset: int, first: int, weights) -> None:
    """Interpolate the intervals ``start <= i < stop`` of ``series`` (voxels, volumes).

    The result at interval ``i`` goes to volume ``i - offset`` of ``out``; ``weights``
    belong to the samples ``i + first``, ``i + first + 1``, ... and sum to 1. They are
    applied to the differences from sample ``i``, so that a constant stays exactly.
    """
    if stop <= start:
        return
    base = series[:, start:stop]
    total = np.zeros_like(base)
    for k, weight in enumerate(weights, first):
        if k:
            part = series[:, start + k:stop + k] - base
            part *= np.float32(weight)
            total += part
    total += base
    out[:, start - offset:stop - offset] = total


def _shift_series(series: np.ndarray, shift: float, half_width: int) -> np.ndarray:
    """``series`` (voxels, volumes) at the positions ``t + shift``, -1 < shift < 1."""
    n = series.shape[1]
    offset = math.floor(shift)  # -1 or 0: position t + shift lies in the interval t + offset
    f = shift - offset
    out = series.copy()  # the one volume outside the run keeps the nearest volume, itself

    k = np.arange(1 - half_width, half_width + 1) - f
    sinc = np.sinc(k) * (0.5 + 0.5 * np.cos(np.pi * k / half_width))
    sinc /= sinc.sum()

    # intervals are 0 .. n - 2; the sinc window fits in low <= i < high
    low, high = half_width - 1, n - half_width
    if high > low:
        _taps(out, series, low, high, offset, 1 - half_width, sinc)
    else:
        low = high = n - 2
    cubic = _cubic(f)
    _taps(out, series, 1, min(low, n - 2), offset, -1, cubic)
    _taps(out, series, max(high, 1), n - 2, offset, -1, cubic)
    if low > 0:
        # first interval: the cubic with 2 * x0 - x1 as the sample before x0, folded into x0 and x1
        before, at0, at1, at2 = cubic
        _taps(out, series, 0, 1, offset, 0, (at0 + 2.0 * before, at1 - before, at2))
    if not low <= n - 2 < high:
        _taps(out, series, n - 2, n - 1, offset, 0, (1.0 - f, f))
    return out


def correct(
    data: np.ndarray,
    times: Sequence[float],
    tr: float,
    axis: int = 2,
    reference: Union[str, float] = "middle",
    half_width: int = 8,
    mask: Optional[np.ndarray] = None,
    progress: Any = None,
    cancel: Any = None,
) -> SliceTiming:
    """Move every voxel series of the 4D ``data`` (x, y, z, t) to one time inside the TR.

    ``times`` holds one acquisition time in s per slice along ``axis``, 0 <= time < ``tr``.
    ``reference`` is "first" (0), "middle" (mean of the times) or a time in s inside the TR.
    With ``mask`` (x, y, z) only the voxels inside it are corrected; the others are copied.
    A NaN makes every volume NaN whose window touches it, in its own voxel only. The input
    is not written. ``progress`` (label, fraction) is called per block of voxels, and
    ``cancel`` (an event) raises :class:`~brkraw_fmri.Cancelled`.
    """
    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t), got %d dimensions" % data.ndim)
    if np.iscomplexobj(data):
        raise ValueError("data must be real, not complex")
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2, got %r" % (axis,))
    tr = float(tr)
    if not (math.isfinite(tr) and tr > 0):
        raise ValueError("tr must be a finite number above 0, got %r" % tr)
    n_volumes = data.shape[3]
    if n_volumes < 4:
        raise ValueError("slice timing correction needs at least 4 volumes, got %d" % n_volumes)
    if isinstance(half_width, bool) or not isinstance(half_width, (int, np.integer)) or half_width < 2:
        raise ValueError(
            "half_width must be an integer of 2 or more (with 1 the window moves a straight line by up to "
            "0.2 volumes), got %r" % (half_width,)
        )
    n_slices = data.shape[axis]
    values = _check_times(times, tr, n_slices)
    at = _reference_time(reference, values, tr)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != data.shape[:3]:
            raise ValueError("mask shape %s does not match data %s" % (mask.shape, data.shape[:3]))

    out = np.empty_like(data, dtype=np.float32, subok=False)
    shift = at - values
    label = "slice timing"
    _tick(progress, cancel, label, 0.0)
    _shift_slices(data, out, shift, tr, axis, int(half_width), mask,
                  lambda fraction: _tick(progress, cancel, label, fraction))
    record = _record(values, tr, reference, at, shift, axis, half_width, n_volumes, mask is not None)
    return SliceTiming(data=out, reference=at, shift=shift, record=record)


def correct_file(source, out, times, tr, axis=2, reference="middle", half_width=8, progress=None,
                 cancel=None) -> dict:
    """:func:`correct` of the ``held.Held`` ``source`` into the float32 file ``out``; the record.

    The series is read and written in slabs of slices (third axis), so the whole series is never
    in memory. The arguments are those of :func:`correct`, checked by the caller.
    """
    from .held import _float_file

    shape = source.shape
    tr = float(tr)
    values = _check_times(times, tr, shape[axis])
    at = _reference_time(reference, values, tr)
    shift = at - values
    depth = max(1, _SLAB_BYTES // (shape[0] * shape[1] * shape[3] * 4))
    slabs = [(a, min(a + depth, shape[2])) for a in range(0, shape[2], depth)]
    label = "slice timing"
    _tick(progress, cancel, label, 0.0)
    with _float_file(out, shape, source.affine, source.tr, cancel) as put:
        for number, (start, stop) in enumerate(slabs):
            block = np.empty(shape[:2] + (stop - start, shape[3]), dtype=np.float32, order="F")
            for t in range(shape[3]):
                _tick(progress, cancel, label, number / len(slabs))
                block[..., t] = source._slab(t, start, stop)
            done = np.empty_like(block)
            _shift_slices(block, done, shift[start:stop] if axis == 2 else shift, tr, axis,
                          int(half_width), None,
                          lambda f, i=number: _tick(progress, cancel, label, (i + f) / len(slabs)))
            for t in range(shape[3]):
                put(t, done[..., t], start)
    return _record(values, tr, reference, at, shift, axis, half_width, shape[3], False)


def _shift_slices(data, out, shift, tr, axis, half_width, mask, report) -> None:
    """Every slice of ``data`` along ``axis`` moved by its ``shift`` (s), into ``out``."""
    n_volumes = data.shape[3]
    n_slices = data.shape[axis]
    in_slices = np.moveaxis(data, axis, 0)
    out_slices = np.moveaxis(out, axis, 0)
    mask_slices = None if mask is None else np.moveaxis(mask, axis, 0)
    plane = in_slices.shape[1:3]
    n_voxels = plane[0] * plane[1]
    chunk = max(1, _CHUNK_VALUES // n_volumes)
    for j in range(n_slices):
        volumes = float(shift[j]) / tr
        if abs(volumes) < _NO_SHIFT:
            out_slices[j] = in_slices[j]
        else:
            for start in range(0, n_voxels, chunk):
                report((j + start / n_voxels) / n_slices)
                rows, cols = np.unravel_index(np.arange(start, min(start + chunk, n_voxels)), plane)
                series = np.ascontiguousarray(in_slices[j][rows, cols], dtype=np.float32)
                result = _shift_series(series, volumes, half_width)
                if mask_slices is not None:
                    outside = ~mask_slices[j][rows, cols]
                    result[outside] = series[outside]
                out_slices[j][rows, cols] = result
        report((j + 1) / n_slices)


def _record(values, tr, reference, at, shift, axis, half_width, n_volumes, masked) -> dict:
    # one volume of each series of a moved slice lies outside the run
    edge = [int(abs(float(v) / tr) >= _NO_SHIFT) for v in shift]
    return {
        "step": "slice timing correction",
        "order_in_pipeline": "before motion correction, on the acquisition grid",
        "method": (
            "Hann-windowed sinc; at the ends Catmull-Rom cubic (first interval: 2 x0 - x1 before the first "
            "volume), linear in the last interval; nearest volume outside the run"
        ),
        "times_s": values.tolist(),
        "tr_s": tr,
        "reference": reference if isinstance(reference, str) else "time",
        "reference_s": at,
        "axis": int(axis),
        "half_width": int(half_width),
        "shift_s": shift.tolist(),
        "volumes": int(n_volumes),
        "masked": bool(masked),
        "edge_volumes": {"per_slice": edge, "total": sum(edge)},
    }
