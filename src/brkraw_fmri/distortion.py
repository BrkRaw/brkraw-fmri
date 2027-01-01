"""EPI distortion correction from a pair of scans with opposite phase blips (reversed pair).

The usual model of such a pair (Andersson, Skare and Ashburner 2003; Holland, Kuperman and Dale 2010;
Ruthotto et al. 2012): one field ``d``, in voxels of the normal scan along the phase axis, moves the
signal by ``+d`` in the normal and by ``-d`` in the reversed scan, and the intensity changes with
``1 + dd/dy`` and ``1 - dd/dy``. The estimate and the resampling run in the Rust module
``brkraw_fmri._accel``; there is no numpy version. Motion between the two scans is not corrected.

Images are arrays (x, y, z) or (x, y, z, t); ``axis`` is 0, 1 or 2 (i, j, k). Only
:func:`correct_file` reads and writes files.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np

from . import _tick

__all__ = ["AXES", "SETTINGS", "THREADS", "MISSING", "Result", "compiled", "correct", "correct_file",
           "estimate_field",
           "apply_field", "read_scan", "check_pair", "fitting_scans"]

AXES = "ijk"
THREADS = 4
SIGNAL = 0.15  # of the 99th percentile: the mask of the measures
SETTINGS: Mapping[str, Any] = {
    "sigmas": (4.0, 2.0, 1.0, 0.0),  # smoothing of the images in voxels, coarse to fine
    "smoothness": 0.02,  # weight of the squared differences of neighbors of the field
    "iterations": 12,  # Gauss-Newton steps at each smoothing, at most
    "cg_iterations": 40,  # conjugate gradient steps of each Gauss-Newton step, at most
    "cg_tolerance": 0.05,
    "largest_slope": 0.95,  # largest difference of the field between neighbors on a phase line
}
MISSING = ("distortion correction needs the compiled Rust module brkraw_fmri._accel, which this "
           "installation does not have; install a platform wheel of brkraw-fmri or build the module "
           "with python scripts/build_accel.py.")
_ESTIMATE_SHARE = 0.7  # of the progress bar
_CHECK = 16  # volumes tested for finite values at a time


@dataclass
class Result:
    """What :func:`correct` returns."""

    corrected: np.ndarray  # float32, the shape of the series
    field: np.ndarray  # float32 (x, y, z), voxels of the normal scan
    measures: dict
    field_range: tuple  # (smallest, largest) voxels
    threads: int
    settings: dict


def compiled() -> tuple:
    """``(estimate_field, unwarp, version)`` of the Rust module; ImportError with :data:`MISSING`."""
    try:
        from . import _accel

        return _accel.estimate_field, _accel.unwarp, str(getattr(_accel, "__version__", "?"))
    except Exception:  # noqa: BLE001 - absent, broken and too old are the same to the caller
        raise ImportError(MISSING) from None


def threads_used(threads: int = THREADS) -> int:
    """``threads``, at least 1 and at most the processors there are for this process."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not on macOS and Windows
        cores = os.cpu_count() or 1
    return max(1, min(int(threads), cores))


def _axis(axis: Any) -> int:
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2, got %r" % (axis,))
    return int(axis)


def _series(data: Any, what: str, *, contiguous: bool = True) -> np.ndarray:
    """Finite float32 (x, y, z, t). Only the unwarp kernel requires C order."""
    arr = np.require(data, dtype=np.float32, requirements=["C", "A"] if contiguous else ["A"])
    if arr.ndim == 3:
        arr = arr[..., None]
    if arr.ndim != 4 or not arr.size:
        raise ValueError("%s must be a 3D or 4D image" % what)
    for first in range(0, arr.shape[3], _CHECK):
        if not np.isfinite(arr[..., first:first + _CHECK]).all():
            raise ValueError("%s has a value that is not finite (NaN or infinity)" % what)
    return arr


def _mean(series: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(series.mean(axis=3, dtype=np.float64))


def _part(progress, cancel, label: str, low: float, high: float):
    return lambda f: _tick(progress, cancel, label, low + (high - low) * f)


def estimate_field(first: np.ndarray, second: np.ndarray, axis: int, *, threads: int = THREADS,
                   progress=None, cancel=None) -> np.ndarray:
    """The field (x, y, z), float64, from the mean images of the normal and the reversed scan.

    ``progress`` (label, fraction) is called during the work; ``cancel`` (threading.Event) raises
    :class:`brkraw_fmri.Cancelled`.
    """
    estimate = compiled()[0]
    axis = _axis(axis)
    one = np.require(first, dtype=np.float64, requirements=["C", "A"])
    two = np.require(second, dtype=np.float64, requirements=["C", "A"])
    if one.ndim != 3 or one.shape != two.shape:
        raise ValueError("the two mean images must be 3D and of one shape, got %r and %r"
                         % (one.shape, two.shape))
    if not (np.isfinite(one).all() and np.isfinite(two).all()):
        raise ValueError("an image has a value that is not finite (NaN or infinity)")
    return estimate(one, two, axis, list(SETTINGS["sigmas"]), SETTINGS["smoothness"],
                    SETTINGS["iterations"], SETTINGS["cg_iterations"], SETTINGS["cg_tolerance"],
                    SETTINGS["largest_slope"], threads_used(threads),
                    _part(progress, cancel, "field", 0.0, 1.0))


def apply_field(data: np.ndarray, field: np.ndarray, axis: int, *, sign: int = 1, threads: int = THREADS,
                progress=None, cancel=None) -> np.ndarray:
    """``data`` (3D or 4D) corrected with ``field``, float32 of the same shape.

    ``sign`` is 1 for an image of the normal scan and -1 for one of the reversed scan. Cubic
    interpolation along ``axis`` only, times ``1 + sign * dd/dy``.
    """
    unwarp = compiled()[1]
    axis = _axis(axis)
    if sign not in (1, -1):
        raise ValueError("sign must be 1 or -1")
    ready = _series(data, "the image")
    d = np.require(field, dtype=np.float64, requirements=["C", "A"])
    if d.shape != ready.shape[:3] or not np.isfinite(d).all():
        raise ValueError("the field must be finite and of the shape of the image")
    out = unwarp(ready, d, axis, float(sign), threads_used(threads),
                 _part(progress, cancel, "correct", 0.0, 1.0))
    return out[..., 0] if np.ndim(data) == 3 else out


def _measures(one: np.ndarray, two: np.ndarray, new_one: np.ndarray, new_two: np.ndarray) -> dict:
    """Correlation and relative root mean square difference of the two means, before and after."""
    mask = (one > SIGNAL * np.percentile(one, 99)) & (two > SIGNAL * np.percentile(two, 99))
    if mask.sum() < 2:
        raise ValueError("the two scans share no signal: they are no pair of one object")
    out = {}
    for name, a, b in (("before", one, two), ("after", new_one, new_two)):
        a, b = a[mask], b[mask]
        out["correlation_" + name] = float(np.corrcoef(a, b)[0, 1])
        out["difference_" + name] = float(math.sqrt(np.mean((a - b) ** 2)) / np.mean((a + b) / 2.0))
    return out


def correct(series: np.ndarray, reversed_series: Union[np.ndarray, Callable[[], np.ndarray]],
            axis: int, *, threads: int = THREADS, progress=None, cancel=None) -> Result:
    """Estimate the field of a reversed pair and correct ``series``, volume by volume, intensity included.

    ``series`` is the normal scan (3D or 4D), ``reversed_series`` the reversed one (3D or 4D) on the
    same grid, or a function that reads it on demand. A float32 C-ordered ``series`` is not copied.
    ``progress`` (label, fraction) and ``cancel`` (threading.Event, raises
    :class:`brkraw_fmri.Cancelled`) serve a caller with a window.
    """
    compiled()
    axis = _axis(axis)
    threads = threads_used(threads)
    _tick(progress, cancel, "check", 0.0)
    normal = _series(series, "the series", contiguous=False)
    # A window can defer the read so only the mean survives into field estimation.
    other = _series(reversed_series() if callable(reversed_series) else reversed_series,
                    "the reversed scan", contiguous=False)
    if normal.shape[:3] != other.shape[:3]:
        raise ValueError("the two scans differ in shape: %r and %r" % (normal.shape[:3], other.shape[:3]))
    two = _mean(other)
    del other, reversed_series
    _tick(None, cancel, "check", 0.0)
    one = _mean(normal)
    share = _ESTIMATE_SHARE
    field, measures = _from_means(one, two, axis, threads, progress, cancel)

    def warp_progress(label, fraction):
        _tick(progress, cancel, label, share + (1.0 - share) * fraction)

    if normal.flags.c_contiguous:
        corrected = apply_field(normal, field, axis, sign=1, threads=threads, cancel=cancel,
                                progress=warp_progress)
    else:
        # The viewer often gives a transposed view. Feed the C-order kernel a bounded
        # batch, never another contiguous copy of the entire run beside its output.
        total = normal.shape[3]
        corrected = np.empty(normal.shape, dtype=np.float32)
        for start in range(0, total, _CHECK):
            stop = min(start + _CHECK, total)
            corrected[..., start:stop] = apply_field(
                normal[..., start:stop], field, axis, sign=1, threads=threads, cancel=cancel,
                progress=lambda label, f, a=start, b=stop: warp_progress(label, (a + (b - a) * f) / total))
    _tick(progress, cancel, "done", 1.0)
    if np.ndim(series) == 3:
        corrected = corrected[..., 0]
    return Result(corrected, field.astype(np.float32), measures,
                  (float(field.min()), float(field.max())), threads, dict(SETTINGS))


def _from_means(one: np.ndarray, two: np.ndarray, axis: int, threads: int, progress, cancel) -> tuple:
    """The field and the measures from the mean images of the two scans."""
    share = _ESTIMATE_SHARE
    field = estimate_field(one, two, axis, threads=threads, cancel=cancel,
                           progress=None if progress is None else lambda label, f: progress(label, share * f))
    new_one = apply_field(one, field, axis, sign=1, threads=threads, cancel=cancel)
    new_two = apply_field(two, field, axis, sign=-1, threads=threads, cancel=cancel)
    return field, _measures(one, two, new_one.astype(np.float64), new_two.astype(np.float64))


def correct_file(source, out, reversed_series, axis: int, *, skip: int = 0, threads: int = THREADS,
                 progress=None, cancel=None) -> tuple:
    """:func:`correct` of the ``held.Held`` ``source`` into the float32 file ``out``.

    The field is that of all volumes; ``out`` holds the corrected volumes from ``skip`` on. The
    series is read and written a few volumes at a time. ``reversed_series`` is as in
    :func:`correct`. Returns ``(field, field_range)``.
    """
    from .held import _float_file

    compiled()
    axis = _axis(axis)
    threads = threads_used(threads)
    _tick(progress, cancel, "check", 0.0)
    space, total = source.shape[:3], source.shape[3]
    summed = np.zeros(space)
    for t in range(total):
        _tick(None, cancel, "check", 0.0)
        volume = source._volume(t).astype(np.float32)
        if not np.isfinite(volume).all():
            raise ValueError("the series has a value that is not finite (NaN or infinity)")
        summed += volume
    other = _series(reversed_series() if callable(reversed_series) else reversed_series,
                    "the reversed scan", contiguous=False)
    if space != other.shape[:3]:
        raise ValueError("the two scans differ in shape: %r and %r" % (space, other.shape[:3]))
    two = _mean(other)
    del other, reversed_series
    one = np.ascontiguousarray(summed / total)
    field = _from_means(one, two, axis, threads, progress, cancel)[0]
    share = _ESTIMATE_SHARE
    with _float_file(out, space + (total - skip,), source.affine, source.tr, cancel) as put:
        for start in range(skip, total, _CHECK):
            _tick(progress, cancel, "correct", share + (1.0 - share) * (start - skip) / (total - skip))
            stop = min(start + _CHECK, total)
            batch = np.empty(space + (stop - start,), dtype=np.float32)
            for t in range(start, stop):
                batch[..., t - start] = source._volume(t)
            done = apply_field(batch, field, axis, sign=1, threads=threads, cancel=cancel)
            for t in range(start, stop):
                put(t - skip, done[..., t - start])
    _tick(progress, cancel, "done", 1.0)
    return field.astype(np.float32), (float(field.min()), float(field.max()))


# ---------------------------------------------------------------- headers of a Bruker scan

def _number(value: Any, index: Optional[int] = None) -> Optional[float]:
    if value is None:
        return None
    arr = np.ravel(value)
    at = 0 if index is None else index
    return None if arr.size <= at else float(arr[at])


def read_scan(method: Mapping[str, Any], visu: Mapping[str, Any]) -> dict:
    """What the correction needs from the ``method`` and ``visu_pars`` of one scan; None where absent."""
    encoding = visu.get("VisuAcqGradEncoding")
    names = [] if encoding is None else [str(n).strip() for n in np.ravel(encoding)]
    phase = [i for i, n in enumerate(names) if n == "phase_enc"]
    return {
        "method": str(method.get("Method", "")),
        "axis": phase[0] if len(phase) == 1 and phase[0] < 3 else None,
        "blip": _number(method.get("PVM_EpiBlipOddGrad")),
        "echo_spacing_ms": _number(method.get("PVM_EpiEchoSpacing")),
        "lines": _number(method.get("PVM_EncMatrix"), 1),
        "matrix": _number(method.get("PVM_Matrix"), 1),
        "shots": _number(method.get("PVM_EpiNShots")),
        "acceleration": _number(method.get("PVM_EncPpi"), 1),
    }


def _header(loader, sid: int, reco_id: int) -> dict:
    """Read the same two headers through the study listing or the command's loader."""
    if not hasattr(loader, "get_scan") or isinstance(getattr(loader, "avail", None), Mapping):
        scan = loader.avail[sid]
        visu = scan.avail[reco_id].file_visu_pars
        method = scan.file_method
        facts = read_scan(method, visu)
        if not facts["method"]:
            facts["method"] = str(visu.get("VisuAcqSequenceName", ""))
        return facts
    scan = loader.get_scan(sid)
    return read_scan(scan.method, scan.recos[reco_id].visu_pars)


def _epi(method: str) -> bool:
    name = method.lower()
    return "epi" in name and "sordino" not in name


def fitting_scans(loader, scan_id: int, reco_id: int = 1) -> list:
    """Scan numbers of reversed partners in this study, from headers alone."""
    try:
        normal = _header(loader, scan_id, reco_id)
        if not _epi(normal["method"]) or normal["axis"] is None or not normal["blip"]:
            return []
        ids = list(loader.avail if hasattr(loader, "avail") else loader.scans)
    except Exception:  # a missing or malformed header hides just this choice
        return []
    matches = []
    for number in ids:
        try:
            sid = int(number)
            if sid == int(scan_id):
                continue
            other = _header(loader, sid, reco_id)
            if not _epi(other["method"]):
                continue
            check_pair(normal, other, (scan_id, sid))
        except Exception:  # one unreadable scan never hides the other pairs
            continue
        matches.append(sid)
    return sorted(matches)


def _said(value: Any) -> str:
    return "not given" if value is None else "%g" % value


def check_pair(normal: Mapping[str, Any], other: Mapping[str, Any], ids: tuple,
               axis: Optional[int] = None) -> dict:
    """The facts of a pair of :func:`read_scan` results, or the ValueError that says what differs.

    ``ids`` are the two scan ids. An ``axis`` given by hand replaces the axis of the headers and the
    check of the blips. Returns ``axis``, ``blips`` (None with ``axis``), ``echo_spacing_ms``,
    ``phase_lines`` and ``hz_per_voxel`` (None without an echo spacing).
    """
    a, b = ids

    def differs(what: str, one: str, two: str) -> ValueError:
        return ValueError("no reversed pair: %s %s in scan %s and %s in scan %s." % (what, one, a, two, b))

    for scan, sid in ((normal, a), (other, b)):
        if "sordino" in scan["method"].lower():
            raise ValueError("distortion correction is not for SORDINO (scan %s)." % sid)
    for key, what in (("echo_spacing_ms", "the echo spacing in ms is"),
                      ("lines", "the number of phase lines is")):
        one, two = normal[key], other[key]
        if (one is None) != (two is None) or (one is not None and not math.isclose(one, two, rel_tol=1e-6)):
            raise differs(what, _said(one), _said(two))
    blips = None
    if axis is None:
        for scan, sid in ((normal, a), (other, b)):
            if scan["axis"] is None:
                raise ValueError("the headers of scan %s do not say which axis is the phase axis; "
                                 "give --axis i, j or k." % sid)
        if normal["axis"] != other["axis"]:
            raise differs("the phase axis is", AXES[normal["axis"]], AXES[other["axis"]])
        axis = normal["axis"]
        blips = (normal["blip"], other["blip"])
        if None in blips or not blips[0] * blips[1] < 0:
            raise differs("the blips are not opposite, PVM_EpiBlipOddGrad is",
                          _said(blips[0]), _said(blips[1]))
    hz = None
    spacing, matrix = normal["echo_spacing_ms"], normal["matrix"]
    if spacing and matrix:
        # the time from one phase line to the next: shorter by the shots and the acceleration
        between = spacing / ((normal["shots"] or 1.0) * (normal["acceleration"] or 1.0))
        hz = 1000.0 / (between * matrix)
    return {"axis": _axis(axis), "blips": None if blips is None else list(blips),
            "echo_spacing_ms": spacing, "phase_lines": normal["lines"], "hz_per_voxel": hz}
