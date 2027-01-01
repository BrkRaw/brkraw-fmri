"""The work of steps 1 (mask and atlas) and 2 (preprocessing) without a window.

Arrays, affines and plain settings go in, a result object comes out (:func:`preprocess_files` is the
same step 2 from file to file); the calculations are those of the
other modules of brkraw_fmri, joined in the order of the design (3.1, 3.2, 5.1 to 5.5). No input array
is changed. Every matrix is 4x4 in world millimeters (RAS) and its name says its direction:
``a_to_b`` maps a point of world ``a`` to the same point in world ``b``. Every grid affine maps voxel
indices to world (RAS, mm).

All arguments of a function are checked before its first calculation; a refusal is a ValueError
"name: got ..., allowed: ...". Missing values inside ``data`` are left to the modules (a voxel that
cannot be computed is NaN); everything else must be finite.

Every function takes ``progress(text, fraction)`` and ``cancel`` (threading.Event); a set ``cancel``
raises :class:`brkraw_fmri.Cancelled`, also when it is set inside ``progress``. Every result has
``record``, plain JSON with the settings as used and the records of the modules called. What a call needs
to be made again is kept whole (the settings, motion parameters, the numbers of the volumes left out, the
global series of a preview, the grids, transforms and table of a placement); any other list of more than 100
numbers is replaced by a short summary.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import uuid
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from . import Cancelled, __version__
from . import _tick as _report
from . import clean as _clean
from . import distortion as _distortion
from . import held as _held
from . import motion as _motion
from . import preprocess as _ops
from . import resample as _resample
from . import rest as _rest
from . import slicetiming as _slicetiming
from . import space as _space
from . import study_mask as _study_mask
from .quality import common as _quality

__all__ = ["PreprocessSettings", "defaults", "preprocess", "preprocess_files", "realign_held_file", "preview", "find_peaks", "place_mask",
           "place_atlas", "align_atlas", "motion_corrected", "Realigned",
           "PreprocessResult", "Preview", "Peaks", "MaskPlacement",
           "AtlasPlacement", "Alignment"]

MODES = ("task", "rest")
_MIN_VOLUMES = 10  # volumes that must remain after leaving out the first ones
_SHARE_NEEDED = 2.0 / 3.0
_MAX_NUMBERS = 100
_PEAK_HALF_WINDOW = 10  # bins on each side of the local median
_PEAK_FACTOR = 4.0
_PEAK_FLOOR = 1e-9  # share of the largest power a bin needs where the local median is 0
_PEAK_ROUNDING = 8.0  # x volumes x float64 epsilon x largest input value: the rounding error
_REST_BAND = (0.01, 0.1)  # Hz
_TASK_PERIOD = 128.0  # s, the shortest high-pass period of a task run
NORMALIZE = _ops.NORMALISE_METHODS  # "none", "grand-mean", "percent", "zscore"
LABEL_VOXELS = 10  # a label needs, and must keep when it is made one voxel smaller all around
_LABEL_RULE = ("mean over the voxels of the label of the series after slice timing and motion "
               "correction, before smoothing; without the voxels that touch another label or none by "
               "a face (outside the scan there is none) when %d or more stay, else the whole label"
               % LABEL_VOXELS)
# text, bytes and mappings can be iterated but are never a sequence of values
_NO_SEQUENCE = (str, bytes, bytearray, memoryview, Mapping)


# --------------------------------------------------------------------------- shared pieces

def _tick(progress, cancel, label: str, fraction: float) -> None:
    """Report progress; Cancelled when ``cancel`` is set before or inside the callback."""
    _report(progress, cancel, label, fraction)
    _report(None, cancel, label, fraction)


def _plain(value: Any) -> Any:
    """``value`` as plain JSON: no NaN, long lists of numbers summarized."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        out = [_plain(v) for v in value]
        numbers = _numbers(out)
        if len(numbers) <= _MAX_NUMBERS:
            return out
        if all(isinstance(v, bool) for v in numbers):
            return {"omitted": len(numbers), "true": int(sum(numbers))}
        real = [v for v in numbers if v is not None]
        return {"omitted": len(numbers), "min": min(real) if real else None,
                "max": max(real) if real else None}
    return value


def _numbers(items: list) -> list:
    out: list = []
    for item in items:
        if isinstance(item, list):
            out.extend(_numbers(item))
        elif item is None or isinstance(item, (bool, int, float)):
            out.append(item)
    return out


def _part(progress, start: float, stop: float):
    """``progress`` of one stage, mapped into ``start`` to ``stop`` of the whole."""
    if progress is None:
        return None
    return lambda text, fraction: progress(text, start + (stop - start) * float(fraction))


def _bad(name: str, given: Any, allowed: str) -> ValueError:
    return ValueError("%s: got %r, allowed: %s" % (name, given, allowed))


def _hooks(progress: Any, cancel: Any) -> None:
    if progress is not None and not callable(progress):
        raise _bad("progress", type(progress).__name__, "None or a callable (text, fraction)")
    if cancel is not None and not callable(getattr(cancel, "is_set", None)):
        raise _bad("cancel", type(cancel).__name__, "None or a threading.Event")


def _real(name: str, value: Any, allowed: str, ok) -> float:
    # float() would drop an imaginary part and take an array of one value
    if (isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating))
            or (isinstance(value, np.ndarray) and (value.ndim or value.dtype.kind not in "iuf"))):
        raise _bad(name, value, allowed)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise _bad(name, value, allowed) from None
    if not (math.isfinite(out) and ok(out)):
        raise _bad(name, value, allowed)
    return out


def _whole(name: str, value: Any, allowed: str, ok) -> int:
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or abs(int(value)) > sys.maxsize or not ok(int(value))):
        raise _bad(name, value, allowed)
    return int(value)


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise _bad(name, value, "True or False")
    return bool(value)


def _choice(name: str, value: Any, choices: tuple) -> str:
    if not isinstance(value, str) or value not in choices:
        raise _bad(name, value, ", ".join(repr(c) for c in choices))
    return value


def _array(name: str, value: Any, allowed: str) -> np.ndarray:
    """``value`` as an array of real numbers or booleans; it is not copied when it is one."""
    if isinstance(value, _NO_SEQUENCE):
        raise _bad(name, type(value).__name__, allowed)
    try:
        out = np.asarray(value)
    except (TypeError, ValueError):
        raise _bad(name, type(value).__name__, allowed) from None
    if out.dtype.kind not in "biuf":
        raise _bad(name, "values of type %s" % out.dtype, allowed)
    return out


def _affine(value: Any, name: str) -> np.ndarray:
    allowed = "a finite, invertible 4x4 affine matrix"
    _array(name, value, allowed)  # text and complex numbers would be converted to real ones
    try:
        return _resample._matrix(value, name)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _bad(name, str(exc), allowed) from None


def _transform(value: Any, name: str) -> Optional[list]:
    """None, one 4x4 or a list of them (applied in list order), as plain lists for the record."""
    if value is None:
        return None
    try:
        many = _resample._is_list(value)
    except ValueError:  # items of unequal shape
        many = True
    if many:
        return [_affine(item, name).tolist() for item in value]
    return _affine(value, name).tolist()


def _shape(value: Any) -> Tuple[int, int, int]:
    allowed = "3 whole numbers above 0"
    listed = isinstance(value, (tuple, list)) or (isinstance(value, np.ndarray) and value.ndim == 1)
    if not listed or len(value) != 3:
        raise _bad("shape", value, allowed)
    x, y, z = (_whole("shape", v, allowed, lambda n: n > 0) for v in value)
    return x, y, z


def _notch(value: Any) -> tuple:
    """None or (center, width) pairs, as a tuple of pairs of numbers in Hz above 0."""
    allowed = "a list of (center, width) pairs in Hz above 0"
    if value is None:
        return ()
    if isinstance(value, _NO_SEQUENCE):
        raise _bad("notch", value, allowed)
    try:
        pairs = list(value)
        if any(isinstance(p, _NO_SEQUENCE) for p in pairs):
            raise _bad("notch", value, allowed)
        pairs = [tuple(p) for p in pairs]
    except TypeError:
        raise _bad("notch", value, allowed) from None
    if any(len(p) != 2 for p in pairs):
        raise _bad("notch", value, allowed)
    return tuple(tuple(_real("notch", v, allowed, lambda f: f > 0) for v in p) for p in pairs)


def _chosen_labels(value: Any) -> tuple:
    """(label number, name) pairs, no number twice."""
    allowed = "a list of (label number above 0, name) pairs, no number twice"
    if not isinstance(value, (list, tuple)) or not all(
            isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[1], str) and p[1].strip()
            for p in value):
        raise _bad("label_signal", value, allowed)
    out = tuple((_whole("label_signal", p[0], allowed, lambda v: v > 0), str(p[1])) for p in value)
    if len({number for number, _name in out}) != len(out):
        raise _bad("label_signal", value, allowed)
    return out


def _volume(value: Any, name: str, shape: Optional[tuple] = None) -> np.ndarray:
    """A finite, non-empty 3D array, of ``shape`` when that is given."""
    allowed = "a finite 3D array" if shape is None else "a finite 3D array of shape %r" % (tuple(shape),)
    out = _array(name, value, allowed)
    if out.ndim != 3 or not out.size or (shape is not None and out.shape != tuple(shape)):
        raise _bad(name, out.shape, allowed)
    if out.dtype.kind == "f" and not np.isfinite(out).all():
        raise _bad(name, "missing or infinite values", allowed)
    return out


def _mask3(mask: Any, shape: Optional[tuple] = None, name: str = "mask",
           above_zero: bool = False) -> np.ndarray:
    """The voxels of a 3D mask: those that are not 0, or with ``above_zero`` those above 0."""
    out = _volume(mask, name, shape)
    out = out > 0 if above_zero else out != 0
    if not out.any():
        raise _bad(name, "no voxel", "a mask with at least one voxel%s" % (" above 0" if above_zero else ""))
    return out


def _labels(value: Any) -> None:
    allowed = "a 3D array of whole numbers, 0 (the background) or above, with a label above 0"
    out = _volume(value, "labels")
    if (out < 0).any():
        raise _bad("labels", "a negative label", allowed)
    if out.dtype.kind == "f" and not np.array_equal(out, np.rint(out)):
        raise _bad("labels", "values that are not whole numbers", allowed)
    if not (out > 0).any():
        raise _bad("labels", "no label above 0", allowed)


def _table(table: Any) -> Optional[Dict[int, str]]:
    """The regions of a label table (label above 0 -> name); None without a table."""
    if table is None:
        return None
    allowed = "None or a mapping label number (0, the background, or above) -> name, with a label above 0"
    if not isinstance(table, Mapping):
        raise _bad("table", type(table).__name__, allowed)
    names = {}
    for key, value in table.items():
        if isinstance(key, bool) or not isinstance(key, (int, np.integer)) or key < 0:
            raise _bad("table", key, allowed)
        if not isinstance(value, str):
            raise _bad("table", value, allowed)
        if key:
            names[int(key)] = str(value)
    if not names:
        raise _bad("table", "no label above 0", allowed)
    return names


def _series(name: str, value: Any, length: Optional[int] = None) -> np.ndarray:
    """A copy of a finite 1D series, of ``length`` values when that is given."""
    allowed = "a finite 1D series of %s" % ("%d values or more" % _MIN_VOLUMES if length is None
                                            else "%d values" % length)
    out = np.array(_array(name, value, allowed), dtype=float)
    short = out.size < _MIN_VOLUMES if length is None else out.size != length
    if out.ndim != 1 or short:
        raise _bad(name, out.shape, allowed)
    if not np.isfinite(out).all():
        raise _bad(name, "missing or infinite values", allowed)
    return out


def _censor(value: Any, n: int) -> np.ndarray:
    """A copy of the censor (True = kept); None keeps all ``n`` volumes."""
    if value is None:
        return np.ones(n, dtype=bool)
    allowed = "None or %d booleans with a kept volume" % n
    out = np.array(_array("censor", value, allowed))
    if out.dtype != bool or out.shape != (n,):
        raise _bad("censor", "%s of shape %r" % (out.dtype, out.shape), allowed)
    if not out.any():
        raise _bad("censor", "no kept volume", allowed)
    return out


def _params6(value: Any, rows: int, leave_out: int) -> np.ndarray:
    """Motion parameters (rows, 6); a table that still holds the left-out volumes is cut."""
    allowed = "finite values of shape (%d, 6)" % rows
    if leave_out:
        allowed += " or (%d, 6)" % (rows + leave_out)
    out = np.array(_array("motion_params", value, allowed), dtype=float)
    if out.ndim != 2 or out.shape[1] != 6 or out.shape[0] not in (rows, rows + leave_out):
        raise _bad("motion_params", out.shape, allowed)
    if not np.isfinite(out).all():
        raise _bad("motion_params", "missing or infinite values", allowed)
    return out[out.shape[0] - rows:]


# --------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class PreprocessSettings:
    """Settings of :func:`preprocess`.

    ``leave_out`` counts first volumes. ``motion_reference`` is "mean", "first" or a volume index
    counted after ``leave_out``. ``slice_times`` is None or one time (s) per slice along
    ``slice_axis``. ``filter_kind``, ``low``, ``high``, ``notch`` are those of
    :class:`brkraw_fmri.clean.Filter`. ``fd_limit`` and ``radius_mm`` are in mm;
    ``radius_mm`` None is automatic (:func:`brkraw_fmri.quality.common.head_radius`).
    ``label_signal`` holds (label number, name) of every label whose mean signal is a column of the
    model, and ``label_source`` the name of where the labels are from (for the record only);
    :meth:`as_dict` has neither when no label is chosen. ``normalize`` is one of :data:`NORMALIZE`,
    the last step (:func:`normalize`); :meth:`as_dict` has it when it is not "none".
    """

    mode: str
    tr: float
    leave_out: int = 0
    motion: bool = True
    motion_reference: Any = "mean"
    slice_times: Optional[tuple] = None
    slice_axis: int = 2
    slice_reference: Any = "middle"
    smooth_mm: float = 0.5
    filter_kind: str = "none"
    low: Optional[float] = None
    high: Optional[float] = None
    notch: tuple = ()
    regress_motion: int = 0
    global_signal: bool = False
    spikes: bool = True
    fd_limit: float = 0.05
    radius_mm: Optional[float] = None
    dvars_z: float = 2.5
    before: int = 1
    after: int = 2
    label_signal: tuple = ()
    label_source: str = ""
    normalize: str = "none"
    reversed_scan: Optional[tuple] = None  # (scan, reconstruction), None for Off

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        _choice("mode", self.mode, MODES)
        tr = _real("tr", self.tr, "a repetition time in seconds above 0", lambda v: v > 0)
        put("tr", tr)
        put("leave_out", _whole("leave_out", self.leave_out, "a whole number from 0 to n - 10",
                                lambda v: v >= 0))
        for name in ("motion", "global_signal", "spikes"):
            put(name, _flag(name, getattr(self, name)))
        reference = self.motion_reference
        if not (isinstance(reference, str) and reference in ("mean", "first")):
            put("motion_reference", _whole("motion_reference", reference,
                                           "'mean', 'first' or a volume index of 0 or more",
                                           lambda v: v >= 0))
        inside = "a time in s from 0 to below tr (%g s)" % tr
        if self.slice_times is not None:
            allowed = "None or one " + inside + " per slice"
            if isinstance(self.slice_times, _NO_SEQUENCE) or not np.iterable(self.slice_times):
                raise _bad("slice_times", self.slice_times, allowed)
            put("slice_times", tuple(_real("slice_times", v, allowed, lambda t: 0 <= t < tr)
                                     for v in self.slice_times))
        put("slice_axis", _whole("slice_axis", self.slice_axis, "0, 1 or 2", lambda v: v in (0, 1, 2)))
        at = self.slice_reference
        if not (isinstance(at, str) and at in ("first", "middle")):
            put("slice_reference", _real("slice_reference", at, "'first', 'middle' or " + inside,
                                         lambda t: 0 <= t < tr))
        put("smooth_mm", _real("smooth_mm", self.smooth_mm, "0 (off) to 5 mm", lambda v: 0 <= v <= 5))
        _choice("filter_kind", self.filter_kind, _clean.KINDS)
        for name in ("low", "high"):
            if getattr(self, name) is not None:
                _real(name, getattr(self, name), "None or a frequency in Hz above 0", lambda f: f > 0)
        put("notch", _notch(self.notch))
        flt = self.filter
        for name in ("low", "high", "notch"):
            put(name, getattr(flt, name))
        for name in ("low", "high"):
            value = getattr(flt, name)
            if value is not None and value > 0.5 / tr:
                raise _bad(name, value, "a frequency up to 1/(2 tr) = %g Hz" % (0.5 / tr))
        put("regress_motion", _whole("regress_motion", self.regress_motion, "0, 6, 12 or 24",
                                     lambda v: v in (0, 6, 12, 24)))
        put("fd_limit", _real("fd_limit", self.fd_limit, "a number of mm above 0",
                              lambda v: v > 0))
        if self.radius_mm is not None:
            put("radius_mm", _real("radius_mm", self.radius_mm, "None or a number of mm above 0",
                                   lambda v: v > 0))
        put("dvars_z", _real("dvars_z", self.dvars_z, "a number above 1", lambda v: v > 1))
        for name in ("before", "after"):
            put(name, _whole(name, getattr(self, name), "a whole number from 0 to 5",
                             lambda v: 0 <= v <= 5))
        put("label_signal", _chosen_labels(self.label_signal))
        if not isinstance(self.label_source, str):
            raise _bad("label_source", self.label_source, "a text")
        _choice("normalize", self.normalize, NORMALIZE)
        if self.reversed_scan is not None:
            pair = self.reversed_scan
            allowed = "a scan and reconstruction number above 0"
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise _bad("reversed_scan", pair, allowed)
            put("reversed_scan", tuple(_whole("reversed_scan", i, allowed, lambda v: v > 0)
                                       for i in pair))

    @property
    def filter(self) -> _clean.Filter:
        return _clean.Filter(self.filter_kind, self.low, self.high, self.notch)

    @property
    def drift(self) -> Optional[int]:
        """Design 5.3: one linear column with filter "none" or "low", else the filter removes drift."""
        return 1 if self.filter_kind in ("none", "low") else None

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PreprocessSettings":
        """Settings from the mapping of :meth:`as_dict`; unknown keys are refused."""
        known = [f.name for f in fields(cls)]
        if not isinstance(mapping, Mapping):
            raise _bad("mapping", type(mapping).__name__, "a mapping with the keys " + ", ".join(known))
        unknown = sorted(str(k) for k in mapping if k not in known)
        if unknown:
            raise _bad("settings", unknown, "the keys " + ", ".join(known))
        for name in ("mode", "tr"):
            if name not in mapping:
                raise ValueError("%s: got nothing, allowed: it must be given" % name)
        return cls(**dict(mapping))

    def as_dict(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.slice_times is not None:
            out["slice_times"] = list(self.slice_times)
        out["notch"] = [list(p) for p in self.notch]
        out["label_signal"] = [list(p) for p in self.label_signal]
        if not self.label_signal:  # the same mapping, and hash, as before there was this setting
            del out["label_signal"], out["label_source"]
        if self.normalize == "none":
            del out["normalize"]
        if self.reversed_scan is None:
            del out["reversed_scan"]
        else:
            out["reversed_scan"] = list(self.reversed_scan)
        return out


def defaults(mode: str, tr: float, n: int, cycle: Optional[float] = None,
             progress=None, cancel=None) -> PreprocessSettings:
    """The defaults of design 3.2 for a run of ``n`` volumes; ``cycle`` is the longest task cycle (s).

    Task: high-pass with a period of max(128 s, 2 x cycle). Rest: band-pass 0.01 to 0.10 Hz, the
    high edge lowered to just below 1/(2 tr) when that is not above 0.10 Hz. No motion columns.
    """
    _hooks(progress, cancel)
    _choice("mode", mode, MODES)
    tr = _real("tr", tr, "a repetition time in seconds above 0", lambda v: v > 0)
    n = _whole("n", n, "a whole number of volumes, %d or more" % _MIN_VOLUMES,
               lambda v: v >= _MIN_VOLUMES)
    if cycle is not None:
        cycle = _real("cycle", cycle, "None or a task cycle in s above 0", lambda v: v > 0)
    if mode == "task":
        low = 1.0 / max(_TASK_PERIOD, 2.0 * cycle if cycle is not None else 0.0)
        if low >= 0.5 / tr:
            raise _bad("tr", tr, "below %g s, so that the high-pass at %g Hz fits" % (0.5 / low, low))
        settings = PreprocessSettings(mode, tr, filter_kind="high", low=low)
    else:
        low, high = _REST_BAND
        if 0.5 / tr <= high:  # half a frequency step below 1/(2 tr): nothing is removed at the top
            high = 0.5 / tr - 0.25 / (n * tr)
        if high <= low:
            limit = (0.5 - 0.25 / n) / low  # the tr at which the lowered high edge meets the low one
            raise _bad("tr", tr, "below %g s, so that the rest band above %g Hz fits" % (limit, low))
        settings = PreprocessSettings(mode, tr, filter_kind="band", low=low, high=high)
    _tick(progress, cancel, "defaults", 1.0)
    return settings


# --------------------------------------------------------------------------- the signal of labels

def label_columns(chosen: tuple) -> List[str]:
    """The name in the model of each label of ``settings.label_signal``, no two the same."""
    count = Counter(name for _number, name in chosen)
    out: List[str] = []
    for number, name in chosen:
        column = "label_" + name + ("" if count[name] == 1 else " (%d)" % number)
        while column in out:
            column += "_"
        out.append(column)
    return out


def _one_smaller(labels: np.ndarray) -> np.ndarray:
    """The voxels of all labels whose six neighbors by a face have the same label."""
    out = labels > 0
    for axis in range(3):
        own, here = np.moveaxis(labels, axis, 0), np.moveaxis(out, axis, 0)  # views
        same = own[1:] == own[:-1]
        here[1:] &= same
        here[:-1] &= same
        here[0] = here[-1] = False  # outside the scan there is no label
    return out


def label_signals(series: np.ndarray, labels: np.ndarray, chosen: tuple, censor: np.ndarray,
                  cancel=None) -> List[Dict[str, Any]]:
    """The mean series of each label (number, name) of ``chosen`` by :data:`_LABEL_RULE`.

    One row per label, plain JSON: "value", "name", "column" (its name in the model), "voxels" (how
    many the label has), "used" (how many the mean is of), "smaller" (whether the label was made one
    voxel smaller), "at" (the voxels of the whole label, C order) and "signal". A volume left out
    holds the mean of the others. A voxel without a finite value in a kept volume is not used.
    """
    inner = _one_smaller(labels).ravel()
    flat = labels.ravel()
    out = []
    for (number, name), column in zip(chosen, label_columns(chosen)):
        _tick(None, cancel, "label signal", 0.75)
        at = np.flatnonzero(flat == number)
        values = np.asarray(series[np.unravel_index(at, labels.shape)])[:, censor]
        used, smaller = _label_voxels(name, np.isfinite(values).all(axis=1), inner[at])
        mean = values[used].mean(axis=0, dtype=float)
        out.append(_label_row(number, name, column, at, used, smaller, mean, censor))
    return out


def _file_label_signals(series: _held.Held, labels: np.ndarray, chosen: tuple, censor: np.ndarray,
                        progress=None, cancel=None) -> List[Dict[str, Any]]:
    """:func:`label_signals` of a file: one pass for the finite voxels and one for the means."""
    inner = _one_smaller(labels).ravel()
    flat = labels.ravel()
    finite = _held.time_stats(series, censor, cancel=cancel).finite.ravel()
    regions = np.zeros(flat.size, dtype=np.int32)
    found = []
    for (number, name), column in zip(chosen, label_columns(chosen)):
        _tick(progress, cancel, "label signal", 0.75)
        at = np.flatnonzero(flat == number)
        used, smaller = _label_voxels(name, finite[at], inner[at])
        regions[at[used]] = len(found) + 1
        found.append((number, name, column, at, used, smaller))
    means = _held.signals(series, regions.reshape(labels.shape), cancel=cancel)[0]
    return [_label_row(*row, means[i][censor], censor) for i, row in enumerate(found)]


def _label_voxels(name: str, whole: np.ndarray, inner: np.ndarray) -> tuple:
    """Which voxels of a label give its mean, and whether it is the label made smaller."""
    used = whole & inner
    smaller = int(used.sum()) >= LABEL_VOXELS
    if not smaller:
        used = whole
    count = int(used.sum())
    if count < LABEL_VOXELS:
        raise _few_voxels(name, count)
    return used, smaller


def _label_row(number, name, column, at, used, smaller, mean, censor) -> Dict[str, Any]:
    signal = np.full(censor.size, mean.mean())
    signal[censor] = mean
    return {"value": number, "name": name, "column": column, "voxels": int(at.size),
            "used": int(used.sum()), "smaller": smaller, "at": at.tolist(),
            "signal": signal.tolist()}


def _few_voxels(name: str, count: int) -> ValueError:
    return ValueError("label_signal: got %s with %d voxels, allowed: labels with %d or more voxels "
                      "on the scan" % (name, count, LABEL_VOXELS))


def label_series(record: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """column -> signal of the labels in the record of :func:`preprocess`; {} without any."""
    found = record.get("label_signal")
    return {} if found is None else {row["column"]: np.array(row["signal"], dtype=float)
                                     for row in found["labels"]}


# --------------------------------------------------------------------------- normalizing

def normalize(series: np.ndarray, method: str, mask: Optional[np.ndarray] = None,
              keep: Optional[np.ndarray] = None) -> np.ndarray:
    """``series`` as :func:`brkraw_fmri.preprocess.normalise` scales it, float32.

    "grand-mean": the mean over the mask (else all voxels) and time is 100. "percent": percent change
    from the mean of the voxel. "zscore": (value - mean) / SD of the voxel. The means and the SD are
    those of the volumes ``keep``; a value that is missing stays missing. "none" gives ``series``.
    """
    if method == "none":
        return series
    kept = series if keep is None or keep.all() else series[..., keep]
    if method == "grand-mean":
        values = np.asarray(kept if mask is None else kept[mask], dtype=float)
        values = values[np.isfinite(values)]
        mean = float(values.mean()) if values.size else 0.0
        if not mean > 0:
            raise ValueError("normalize: got 'grand-mean' for a series with the mean %.4g, allowed: a "
                             "series with a mean above 0" % mean)
        return (series * (100.0 / mean)).astype(np.float32)
    mean = kept.mean(axis=3, keepdims=True, dtype=float)
    scale = mean / 100.0 if method == "percent" else kept.std(axis=3, keepdims=True, dtype=float)
    flat = scale == 0
    out = (series - mean) / np.where(flat, 1.0, scale)
    return np.where(flat & np.isfinite(series), 0.0, out).astype(np.float32)


# --------------------------------------------------------------------------- preprocessing

@dataclass(eq=False)
class PreprocessResult:
    """Result of :func:`preprocess`.

    ``series`` is after smoothing and before cleaning (the input of the task model), ``cleaned`` the
    series after the one nuisance model, ``censor`` True for a kept volume, ``motion`` (t, 6), ``fd``
    the mean voxel displacement (mm), ``fd_power`` the sum of Power (mm, reported only), ``dvars``
    DVARS over its median, ``n_used`` the number of kept volumes and ``mean`` the 3D temporal mean
    of ``series`` over the kept volumes. ``unsmoothed`` (only with ``keep_unsmoothed``) is the series
    before smoothing.

    With ``settings.normalize``, ``cleaned`` is normalized after the model, as the last step. A task
    model reads ``series``, which is never normalized, so its % change map, t and z do not depend on
    this choice; for a task ``normalized`` is ``series`` normalized, to be shown and saved.
    """

    series: np.ndarray
    cleaned: np.ndarray
    censor: np.ndarray
    motion: Optional[np.ndarray]
    fd: Optional[np.ndarray]
    fd_power: Optional[np.ndarray]
    dvars: Optional[np.ndarray]
    model: _clean.Model
    dof_left: int
    n_used: int
    mean: np.ndarray
    warnings: tuple
    record: dict
    unsmoothed: Optional[np.ndarray] = None  # with keep_unsmoothed: before smoothing
    normalized: Optional[np.ndarray] = None  # of a task with settings.normalize: series, normalized


def _filter_warnings(settings: PreprocessSettings, cycle: Optional[float]) -> List[str]:
    out = []
    flt = settings.filter
    if cycle is not None:
        f = 1.0 / cycle
        taken = ((flt.low is not None and f < flt.low * (1 - 1e-9))
                 or (flt.high is not None and f > flt.high * (1 + 1e-9))
                 or any(abs(f - c) <= w / 2 for c, w in flt.notch))
        if taken:
            out.append("The filter takes out the task cycle of %g s (%.4g Hz)." % (cycle, f))
    for center, width in flt.notch:
        if ((flt.low is not None and center + width / 2 <= flt.low)
                or (flt.high is not None and center - width / 2 >= flt.high)):
            out.append("The notch at %g Hz is outside the kept band and changes little here." % center)
    return out


def _hold_edges(moved: np.ndarray, source: np.ndarray, params: np.ndarray, voxel: np.ndarray,
                cancel) -> tuple:
    """Give the voxels of ``moved`` that motion took out of the field of view the nearest measured
    value of their volume, in place.

    ``motion.realign`` of ``source`` writes 0 there, also when a voxel of the first or last slice
    lies a hundredth of a voxel outside: its series would jump between the signal and 0. Every
    other value stays. Returns ``(count, near, far)``: the number of values replaced, the C-order
    indices of the voxels that can leave, and for each of them (voxels, volumes) whether it lies
    more than half a voxel (the size of the last one) outside.
    """
    shape = moved.shape[:3]
    points = _motion._grid_mm(shape, voxel)
    matrices = [_motion.rigid_matrix(row) for row in params]
    last = np.array(shape)[:, None] - 1
    # how far, in voxels, a corner moves at most: only voxels as near to a face can leave
    corners = points[:, np.ravel_multi_index(np.indices((2, 2, 2)).reshape(3, 8) * last, shape)]
    reach = np.max([np.abs(m[:3, :3] @ corners + m[:3, 3:] - corners).max(axis=1)
                    for m in matrices], axis=0)[:, None] / voxel[:, None] + 1e-6
    index = np.indices(shape).reshape(3, -1)
    near = np.flatnonzero(((index < reach) | (index > last - reach)).any(axis=0))
    points = points[:, near]
    count, far = 0, np.zeros((near.size, len(matrices)), dtype=bool)
    for t, matrix in enumerate(matrices):
        _report(None, cancel, "motion correction", 0.65)
        at = np.array(_motion._voxel_coords(matrix, points, voxel, shape, np.float64))
        beyond = np.maximum(-at, at - last).max(axis=0)
        out = np.flatnonzero(beyond > 0)
        if out.size:
            moved[np.unravel_index(near[out], shape) + (t,)] = _motion._sample(
                _motion._volume(source, t).ravel(), shape, list(np.clip(at[:, out], 0, last)))
            far[:, t] = beyond > 0.5
            count += int(out.size)
    return count, near, far


def _order(s: PreprocessSettings, moved: bool) -> List[str]:
    """The steps of a run by name, in their order. The model of a task is that of its GLM."""
    return [name for name, on in (
        ("distortion correction", s.reversed_scan is not None),
        ("leave out", s.leave_out), ("slice timing", s.slice_times is not None),
        ("motion correction", moved), ("smoothing", s.smooth_mm > 0),
        ("model (filter, drift, motion, signals)", s.mode == "rest"),
        ("normalize", s.normalize != "none")) if on]


@dataclass(eq=False)
class Realigned:
    """The motion correction of step 2 on one series, kept for a later :func:`preprocess`."""

    series: np.ndarray  # corrected, edges held; float64
    params: np.ndarray  # (volumes, 6)
    voxel: np.ndarray
    reference: Any  # "mean" or a volume index
    held: int  # values replaced at the edges
    near: np.ndarray  # see _hold_edges
    far: np.ndarray
    made_in: str = "step 3 Data quality"  # for the record of a run that takes it


def realign_held(source, voxel, reference="mean", progress=None, cancel=None) -> Realigned:
    """``motion.realign`` of ``source`` (x, y, z, t) and the held edges, as step 2 does it.

    ``voxel`` is the voxel size in mm; ``reference`` is "mean", "first" or a volume index.
    """
    voxel = np.asarray(voxel, dtype=float)
    reference = 0 if reference == "first" else reference
    series, params = _motion.realign(source, voxel_size=voxel, reference=reference,
                                     progress=progress, cancel=cancel)
    held, near, far = _hold_edges(series, source, params, voxel, cancel)
    return Realigned(series, params, voxel, reference, held, near, far)


def motion_corrected(data, affine, settings: PreprocessSettings, motion, progress=None,
                     cancel=None) -> np.ndarray:
    """The series of :func:`preprocess` after motion correction and before smoothing, made again.

    ``data``, ``affine`` and ``settings`` are those of the run and ``motion`` is what it estimated,
    ``result.motion`` or ``record["motion"]``: nothing is estimated here. It is
    ``result.unsmoothed`` of that run, value by value.
    """
    _hooks(progress, cancel)
    if not isinstance(settings, PreprocessSettings):
        raise _bad("settings", type(settings).__name__, "a PreprocessSettings")
    allowed = "a real 4D array (x, y, z, t)"
    data = _array("data", data, allowed)
    if data.ndim != 4 or not data.size:
        raise _bad("data", data.shape, allowed)
    if data.dtype.kind == "f" and not np.isfinite(data).any():
        raise _bad("data", "no finite value", allowed)
    voxel = _space.voxel_size(_affine(affine, "affine"))
    s = settings
    n = data.shape[3] - s.leave_out
    if n < 1:
        raise _bad("leave_out", s.leave_out, "fewer than the %d volumes of the series" % data.shape[3])
    params = _params6(motion, n, 0)
    if s.slice_times is not None and len(s.slice_times) != data.shape[s.slice_axis]:
        raise _bad("slice_times", list(s.slice_times),
                   "one time for each of the %d slices along slice_axis" % data.shape[s.slice_axis])
    _tick(progress, cancel, "motion corrected series", 0.0)
    source = data[..., s.leave_out:]
    if s.slice_times is not None:
        source = _slicetiming.correct(source, list(s.slice_times), s.tr, axis=s.slice_axis,
                                      reference=s.slice_reference,
                                      progress=_part(progress, 0.0, 0.3), cancel=cancel).data
    grid = _motion._grid_mm(source.shape[:3], voxel)
    out = np.empty(source.shape, dtype=np.float64)
    for t, row in enumerate(params):
        _tick(progress, cancel, "motion corrected series", 0.3 + 0.6 * t / n)
        out[..., t] = _motion._resample(_motion._volume(source, t), row, voxel, grid)
    _hold_edges(out, source, params, voxel, cancel)
    _tick(progress, cancel, "motion corrected series done", 1.0)
    return out


def _move_labels(image, field, axis):
    """Pull a placed mask or label image along the normal scan's field, nearest voxel."""
    if image is None:
        return None
    line = [1, 1, 1]
    line[axis] = image.shape[axis]
    at = np.arange(image.shape[axis]).reshape(line) + field
    indices = np.floor(at + 0.5).astype(np.intp)
    np.clip(indices, 0, image.shape[axis] - 1, out=indices)
    return np.take_along_axis(image, indices, axis=axis)


def preprocess(data, affine, settings: PreprocessSettings, mask=None, motion_params=None,
               progress=None, cancel=None, cycle: Optional[float] = None,
               keep_unsmoothed: bool = False, labels=None,
               prior: Optional[Realigned] = None, species: str = "",
               reversed_series=None, phase_axis=None, move_mask: bool = False) -> PreprocessResult:
    """Step 2 on 4D ``data`` (x, y, z, t); ``affine`` maps voxel to world (RAS, mm) of the scan.

    With a reversed scan, give both its 3D or 4D series (or a deferred reader) and the phase
    axis on this grid. Set move_mask when the mask and labels came from this scan's own mean.

    In this order: distortion correction of all volumes, leave out the first volumes,
    slice timing (when ``slice_times`` is given), motion
    correction, smoothing, then one model (filter, drift, motion columns, global signal, spikes) with
    ``mask`` applied there. Slice timing comes before the censoring, which needs its result, so the
    interpolated volumes beside a censored one hold a part of it. A voxel that motion takes out of
    the field of view holds the nearest measured value of that volume; when it lies more than half
    a voxel outside in a kept volume and inside the mask, ``warnings`` says so.

    Given ``motion_params`` (one row per volume, after ``leave_out`` or of the whole series) are used
    as they are and nothing is realigned. ``cycle`` (s) is the longest task cycle and only serves a
    warning. With ``keep_unsmoothed`` the result also has ``unsmoothed``, the series after motion
    correction and before smoothing.

    ``labels`` is the label image of ``settings.label_signal`` on the grid of ``data``. The mean
    series of each label, from before smoothing, is one more column of the model;
    ``record["label_signal"]`` holds the voxels and the signals.

    ``settings.normalize`` is the last step; ``record["normalize"]`` then names the order of the steps.

    ``prior`` is :func:`realign_held` of this series without the left-out volumes: nothing is
    estimated or resampled again, and ``record["motion_made_in"]`` names where it was made. One that
    does not fit the settings (also with slice timing or ``motion_params``) is refused.

    ``mask`` is the brain mask. ``species`` ("mouse", "rat", else "") gives the head radius of the
    sum of Power when ``settings.radius_mm`` is None and there is no mask;
    ``record["head_radius"]`` holds the radius used and where it is from.
    """
    _check_call(progress, cancel, settings, prior)
    if prior is not None and isinstance(prior.series, _held.Held):
        raise _bad("prior", "a motion correction of a file", _FITTING)
    allowed = "a real 4D array (x, y, z, t) with finite values"
    data = _array("data", data, allowed)
    if data.ndim != 4 or not data.size:
        raise _bad("data", data.shape, allowed)
    if data.dtype.kind == "f" and not np.isfinite(data).any():
        raise _bad("data", "no finite value", allowed)
    s = settings
    r = _check_run(data.shape, affine, s, mask, motion_params, cycle, keep_unsmoothed, labels, prior,
                   species, reversed_series, phase_axis, move_mask)
    r.species = species
    voxel, prior, reversed_series = r.voxel, r.prior, r.reversed_series
    inside, grid, given, realigned = r.inside, r.grid, r.given, r.realigned

    called: Dict[str, Any] = {}
    if s.reversed_scan is not None:
        _tick(progress, cancel, "distortion correction", 0.0)
        found = _distortion.correct(data, reversed_series, r.phase_axis,
                                    progress=_part(progress, 0.0, 0.4), cancel=cancel)
        del reversed_series
        r.reversed_series = None
        progress = _part(progress, 0.4, 1.0)
        data = found.corrected
        inside, grid = _after_distortion(r, s, inside, grid, found.field, found.field_range, called)
        del found
    _tick(progress, cancel, "leave out", 0.0)
    shape = data.shape
    series = data[..., s.leave_out:]
    if s.reversed_scan is not None:
        data = None  # only the series view needs to own the corrected array

    if s.slice_times is not None:
        _tick(progress, cancel, "slice timing", 0.02)
        sliced = _slicetiming.correct(series, list(s.slice_times), s.tr, axis=s.slice_axis,
                                      reference=s.slice_reference, progress=_part(progress, 0.02, 0.2),
                                      cancel=cancel)
        series = sliced.data
        called["slice_timing"] = sliced.record
        del sliced

    params = given
    if realigned:
        _tick(progress, cancel, "motion correction", 0.2)
        done = prior if prior is not None else realign_held(
            series, voxel, r.reference, progress=_part(progress, 0.2, 0.65), cancel=cancel)
        series, params, near, far = done.series, done.params.copy(), done.near, done.far
        held = done.held
        if prior is not None and s.smooth_mm == 0:
            series = series.copy()  # the kept series stays as it is
        done = None
        called["motion"] = _motion_called(r.reference, voxel, held)

    def mean_image():
        return series.mean(axis=3, dtype=float)

    warnings: List[str] = []
    found = _censoring(s, r, series, mean_image, params, shape, inside, called, warnings,
                       progress, cancel)
    censor = found.censor

    if realigned:
        _lost_warning(inside, near, far, censor, warnings)

    label_rows: List[Dict[str, Any]] = []
    if grid is not None:
        _tick(progress, cancel, "label signal", 0.75)
        label_rows = label_signals(series, grid, s.label_signal, censor, cancel)

    before_smoothing = series if r.keep_unsmoothed else None
    if s.smooth_mm > 0:
        _tick(progress, cancel, "smoothing", 0.75)
        series = _ops.smooth(series, s.smooth_mm, voxel)
    if data is not None and np.may_share_memory(series, data):
        series = series.copy()
    if before_smoothing is not None:
        if s.smooth_mm == 0:
            before_smoothing = series
        elif data is not None and np.may_share_memory(before_smoothing, data):
            before_smoothing = before_smoothing.copy()

    _tick(progress, cancel, "model", 0.8)
    model = _run_model(s, r, params, censor, lambda: _ops.mask_mean(series, inside), label_rows)
    result = _clean.clean(series, model, mask=inside, progress=_part(progress, 0.8, 0.99), cancel=cancel)
    called["clean"] = result.record
    cleaned, normalized = result.data, None
    if s.normalize != "none":
        _tick(progress, cancel, "normalize", 0.99)
        cleaned = normalize(cleaned, s.normalize, inside, result.censor)
        if s.mode == "task":
            normalized = normalize(series, s.normalize, inside, result.censor)

    kept, record = _run_record(s, r, shape, inside, params, model, result.censor, found, called,
                               warnings, label_rows, species)
    mean = series.mean(axis=3)
    if not censor.all():
        mean = series.mean(axis=3, dtype=float, where=censor).astype(mean.dtype)
    _tick(progress, cancel, "preprocess done", 1.0)
    return PreprocessResult(
        series=series, cleaned=cleaned, censor=result.censor,
        motion=None if params is None else params.copy(), fd=found.fd, fd_power=found.fd_power,
        dvars=found.dvars, model=model, dof_left=model.dof, n_used=kept, mean=mean,
        warnings=tuple(warnings), record=record, unsmoothed=before_smoothing, normalized=normalized)


# --------------------------------------------------------------------------- shared by both ways

_FITTING = "None or a Realigned of this series with these settings"


def _check_call(progress, cancel, settings, prior) -> None:
    _hooks(progress, cancel)
    if not isinstance(settings, PreprocessSettings):
        raise _bad("settings", type(settings).__name__, "a PreprocessSettings")
    if prior is not None and not isinstance(prior, Realigned):
        raise _bad("prior", type(prior).__name__, _FITTING)


def _check_run(shape, affine, s, mask, motion_params, cycle, keep_unsmoothed, labels, prior, species,
               reversed_series, phase_axis, move_mask) -> SimpleNamespace:
    """The checks of a run on a series of ``shape`` (x, y, z, t), and what follows from them."""
    A = _affine(affine, "affine")
    move_mask = _flag("move_mask", move_mask)
    if phase_axis is not None:
        phase_axis = _whole("phase_axis", phase_axis, "0, 1 or 2 with a reversed series",
                            lambda v: v in (0, 1, 2))
    if reversed_series is not None and not callable(reversed_series):
        allowed = "a 3D or 4D array on the same grid with a phase axis"
        reversed_series = _array("reversed_series", reversed_series, allowed)
        if reversed_series.ndim not in (3, 4) or reversed_series.shape[:3] != shape[:3]:
            raise _bad("reversed_series", reversed_series.shape, allowed)
    if (reversed_series is None) != (phase_axis is None):
        name = "phase_axis" if phase_axis is None else "reversed_series"
        raise _bad(name, None, "a reversed series and phase axis together")
    if (s.reversed_scan is None) != (reversed_series is None):
        raise ValueError("The reversed scan setting and the reversed series must be given together.")
    if s.reversed_scan is not None:
        prior = None  # step 3 estimated motion on the uncorrected scan
    total = shape[3]
    if total - s.leave_out < _MIN_VOLUMES:
        raise _bad("leave_out", s.leave_out, "0 to n - %d with n = %d volumes" % (_MIN_VOLUMES, total))
    n = total - s.leave_out
    inside = None if mask is None else _mask3(mask, shape[:3])
    if s.global_signal and inside is None:
        raise ValueError("global_signal: got True without a mask, allowed: True only with a mask")
    grid = None
    if labels is not None:
        _labels(labels)
        grid = np.asarray(labels)
        if grid.shape != shape[:3]:
            raise _bad("labels", grid.shape, "a 3D array of shape %r" % (shape[:3],))
        if not s.label_signal:
            raise _bad("labels", "a label image", "a 3D array only with labels in label_signal")
        for number, name in s.label_signal:
            count = int(np.count_nonzero(grid == number))
            if count < LABEL_VOXELS:
                raise _few_voxels(name, count)
    elif s.label_signal:
        raise _bad("labels", None, "a 3D array with the labels of label_signal")
    given = None if motion_params is None else _params6(motion_params, n, s.leave_out)
    if s.regress_motion and not s.motion and given is None:
        raise _bad("regress_motion", s.regress_motion, "0 when motion is off and no motion_params are given")
    realigned = s.motion and given is None
    reference = 0 if s.motion_reference == "first" else s.motion_reference
    if realigned and reference != "mean" and reference >= n:
        raise _bad("motion_reference", s.motion_reference,
                   "'mean', 'first' or an index from 0 to %d" % (n - 1))
    if s.slice_times is not None and len(s.slice_times) != shape[s.slice_axis]:
        raise _bad("slice_times", list(s.slice_times),
                   "one time for each of the %d slices along slice_axis" % shape[s.slice_axis])
    if cycle is not None:
        cycle = _real("cycle", cycle, "None or a task cycle in s above 0", lambda v: v > 0)
    keep_unsmoothed = _flag("keep_unsmoothed", keep_unsmoothed)
    if not isinstance(species, str):
        raise _bad("species", species, "a text")
    s.filter.removed(s.tr, n)  # a filter that does not fit the run is refused before any calculation
    voxel = _space.voxel_size(A)
    if prior is not None and not (
            realigned and s.slice_times is None and prior.reference == reference
            and prior.series.shape == shape[:3] + (n,) and np.allclose(prior.voxel, voxel)):
        raise _bad("prior", "a motion correction of other data or settings", _FITTING)
    return SimpleNamespace(A=A, move_mask=move_mask, phase_axis=phase_axis,
                           reversed_series=reversed_series, prior=prior, n=n, inside=inside, grid=grid,
                           given=given, realigned=realigned, reference=reference, cycle=cycle,
                           keep_unsmoothed=keep_unsmoothed, voxel=voxel)


def _after_distortion(r, s, inside, grid, field, field_range, called) -> tuple:
    """The mask and the labels after the correction, and its entry in ``called``."""
    if r.move_mask:
        inside = _move_labels(inside, field, r.phase_axis)
        grid = _move_labels(grid, field, r.phase_axis)
    called["distortion"] = {"reversed_scan": list(s.reversed_scan), "axis": r.phase_axis,
                            "max_displacement_voxels": max(map(abs, field_range)),
                            "moved_mask": r.move_mask}
    return inside, grid


def _motion_called(reference, voxel, held: int) -> Dict[str, Any]:
    return {"method": "motion.realign", "reference": reference,
            "voxel_size": [float(v) for v in voxel], "mask": False,
            "outside_field_of_view": "nearest measured value of the volume",
            "values_outside": held}


def _censoring(s, r, series, mean_image, params, shape, inside, called, warnings, progress,
               cancel) -> SimpleNamespace:
    """The volumes kept (DVARS and displacement) of ``series`` (an array or a Held)."""
    censor = np.ones(r.n, dtype=bool)
    fd = fd_power = dvars = None
    head = None
    mask_used = "given" if inside is not None else "none"
    if s.spikes:
        _tick(progress, cancel, "spikes", 0.65)
        brain = inside
        if brain is None:
            mean = mean_image()
            brain = _ops.intensity_mask(np.where(np.isfinite(mean), mean, 0.0))
            mask_used = "preprocess.intensity_mask of the mean image (spikes only)"
            if not brain.any():
                raise ValueError("mask: none given and the intensity mask of the mean image is empty, "
                                 "allowed: give a mask or turn spikes off")
        transforms = None if params is None else _space.motion_matrices(params, r.A, shape[:3])
        try:
            item = _quality.dvars(series, brain, z_limit=s.dvars_z,
                                  progress=_part(progress, 0.65, 0.7), cancel=cancel)
            marked: List[int] = []
            if item.value is None:
                warnings.append("DVARS marked no volume: %s." % item.reason)
            else:
                dvars = np.asarray(item.value["dvars"], dtype=float)
                marked = list(item.value["marked"])
            called["dvars"] = item.record()
            censor[marked] = False
            if params is not None:
                items = {i.key: i for i in _quality.motion(
                    params, radius_mm=s.radius_mm, fd_limit=s.fd_limit, dvars_marked=marked,
                    before=s.before, after=s.after, transforms=transforms, affine=r.A, mask=brain,
                    progress=_part(progress, 0.7, 0.75), cancel=cancel,
                    brain_mask=inside is not None, species=r.species)}
                radius, source = _quality.head_radius(s.radius_mm, inside, r.A, r.species)
                head = {"mm": radius, "from": source}
                called["motion_quality"] = [i.record() for i in items.values()]
                moved = items["motion_fd"].value
                if moved is None:
                    warnings.append("The displacement limit was not applied: %s."
                                    % items["motion_fd"].reason)
                else:
                    fd = np.asarray(moved["fd"], dtype=float)
                    censor = np.array(moved["keep"], dtype=bool)
                if items["motion_fd_power"].value is not None:
                    fd_power = np.asarray(items["motion_fd_power"].value["fd"], dtype=float)
        except _quality.Cancelled as exc:
            raise Cancelled(str(exc)) from None
    return SimpleNamespace(censor=censor, fd=fd, fd_power=fd_power, dvars=dvars, head=head,
                           mask_used=mask_used)


def _lost_warning(inside, near, far, censor, warnings) -> None:
    lost = near[far[:, censor].any(axis=1)]
    lost = int(lost.size if inside is None else np.count_nonzero(inside.ravel()[lost]))
    if lost:
        warnings.append("Motion takes %d voxels of the %s more than half a voxel out of the field of "
                        "view in kept volumes; they hold the nearest measured value there."
                        % (lost, "scan" if inside is None else "mask"))


def _run_model(s, r, params, censor, global_signal, label_rows) -> _clean.Model:
    """The one model of the run; ``global_signal()`` is read only with ``s.global_signal``."""
    columns = _ops.motion_confounds(params, s.regress_motion) if s.regress_motion else None
    extra = None
    if s.global_signal:
        signal = global_signal()
        if censor.any():  # a censored volume is in no column, also where the fit does not read it
            signal[~censor] = signal[censor].mean()
        extra = {"global_signal": signal}
    if label_rows:
        extra = dict(extra or {}, **{row["column"]: np.array(row["signal"]) for row in label_rows})
    return _clean.build_model(r.n, s.tr, s.filter, drift=s.drift, motion=columns, extra=extra,
                              leave_out=~censor)


def _run_record(s, r, shape, inside, params, model, censor, found, called, warnings, label_rows,
                species) -> tuple:
    """``(volumes kept, record)``; the last warnings are added to ``warnings``."""
    A, n, given, realigned = r.A, r.n, r.given, r.realigned
    fd_power, head = found.fd_power, found.head
    kept = int(censor.sum())
    if kept < _SHARE_NEEDED * n - 1e-9:
        warnings.append("Only %d of %d volumes are left, fewer than 2/3." % (kept, n))
    warnings += _filter_warnings(s, r.cycle)
    warnings += list(model.warnings)

    record = _plain({
        "step": "preprocess", "version": __version__, "cycle": r.cycle, "shape": list(shape),
        "affine": A, "mask": found.mask_used,
        "mask_id": None if inside is None else _study_mask.master_id(inside, A),
        "mask_voxels": None if inside is None else int(inside.sum()),
        "motion_from": "motion_params" if given is not None else ("realign" if realigned else "none"),
        "drift": s.drift, "volumes": n, "volumes_kept": kept, "dof_left": model.dof,
        "fd_power_max": None if fd_power is None or not np.isfinite(fd_power).any()
        else float(np.nanmax(fd_power)),
        "warnings": warnings, "modules": called,
    })
    record["settings"] = s.as_dict()
    if species:
        record["species"] = species
    if head is not None:
        record["head_radius"] = head
    if r.prior is not None:
        record["motion_made_in"] = r.prior.made_in
    if r.keep_unsmoothed:
        record["keep_unsmoothed"] = True
    if label_rows:
        record["label_signal"] = {
            "source": s.label_source, "rule": _LABEL_RULE, "labels": label_rows,
            "model_columns": [name for name, group in zip(model.names, model.groups)
                              if group != "left_out"]}
    if s.normalize != "none":
        record["normalize"] = {
            "method": s.normalize, "units": _ops.NORMALISE_UNITS[s.normalize],
            "order": _order(s, realigned), "means_over": "the volumes kept",
            "read_by_the_task_model": False}
    record["censor_left_out"] = np.flatnonzero(~censor).tolist()
    record["motion_params"] = None if given is None else given.tolist()
    record["motion"] = None if params is None else params.tolist()
    return kept, record


# --------------------------------------------------------------------------- from file to file

_FILE_TYPES = (("u", 1), ("i", 2), ("u", 2), ("i", 4), ("f", 4), ("f", 8))
_HEADER_BYTES = 544  # the larger of the two NIfTI headers of the cache


def _file_source(source) -> _held.Held:
    allowed = ("a Held or the path of an uncompressed .nii file with uint8, int16, uint16, int32, "
               "float32 or float64 values")
    if not isinstance(source, _held.Held):
        if not isinstance(source, (str, os.PathLike)):
            raise _bad("source", type(source).__name__, allowed)
        if Path(source).suffix != ".nii":
            raise _bad("source", Path(source).name, allowed)
        source = _held.Held.open(source)
    if (source.dtype.kind, source.dtype.itemsize) not in _FILE_TYPES:
        raise _bad("source", "values of type %s" % source.dtype, allowed)
    return source


def _bytes_needed(shape: tuple, n: int, s: PreprocessSettings, keep_unsmoothed: bool) -> int:
    """The largest size of all files of one run of :func:`preprocess_files` at one time.

    ``shape`` is that of a volume, ``n`` the number of volumes after those left out. Every file is
    counted as float32. A step has at most two files of the series (its input and its output),
    and at the end there are the kept ones, which are never fewer: series, cleaned, and where
    asked for unsmoothed and normalized.
    """
    kept = (2 + int(keep_unsmoothed and s.smooth_mm > 0)
            + int(s.mode == "task" and s.normalize != "none"))
    return kept * (_HEADER_BYTES + 4 * n * math.prod(int(v) for v in shape))


class _Files:
    """The files of one run in its folder, under names of their own."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.made: set = set()

    def new(self, kind: str) -> Path:
        path = self.folder / ("%s-%s.nii" % (kind, uuid.uuid4().hex))
        self.made.add(path)
        return path

    def drop(self, path: Path) -> None:
        """Remove ``path`` when it is a file of this run; every other file stays."""
        if path in self.made:
            path.unlink(missing_ok=True)
            self.made.discard(path)

    def clear(self) -> None:
        for path in list(self.made):
            self.drop(path)


def realign_held_file(source, out, voxel, reference="mean", progress=None, cancel=None,
                      floating=False) -> Realigned:
    """:func:`realign_held` from file to file: ``series`` of the result is the ``held.Held`` of ``out``.

    ``source`` is a ``held.Held`` or the path of an uncompressed NIfTI; for a series without its
    first volumes give ``Held.open(path).after(leave_out)``. ``floating``: ``out`` is float32,
    as a series that ``preprocess_files`` keeps as a result has to be.
    """
    _hooks(progress, cancel)
    image = _file_source(source)
    allowed = "the path of a .nii file in an existing folder that is not the source"
    if not isinstance(out, (str, os.PathLike)):
        raise _bad("out", type(out).__name__, allowed)
    if (Path(out).suffix != ".nii" or not Path(out).parent.is_dir()
            or (os.path.exists(out) and os.path.samefile(out, image.path))):
        raise _bad("out", str(out), allowed)
    allowed = "3 sizes in mm above 0"
    size = _array("voxel", voxel, allowed)
    if size.shape != (3,) or size.dtype.kind not in "iuf" or not np.all(np.isfinite(size) & (size > 0)):
        raise _bad("voxel", size.tolist(), allowed)
    allowed = "'mean', 'first' or a volume index from 0 to %d" % (image.shape[3] - 1)
    if not isinstance(reference, str):
        reference = _whole("reference", reference, allowed, lambda v: 0 <= v < image.shape[3])
    elif reference not in ("mean", "first"):
        raise _bad("reference", reference, allowed)
    return _realign_into(image, out, size, reference, progress, cancel,
                         _flag("floating", floating))


def _realign_into(source, out, voxel, reference, progress, cancel, floating) -> Realigned:
    voxel = np.asarray(voxel, dtype=float)
    reference = 0 if reference == "first" else reference
    found = _motion.realign_file(source, out, voxel, reference=reference, progress=progress,
                                 cancel=cancel, floating=floating)
    return Realigned(_held.Held.open(out), found.params, voxel, reference, found.held, found.near,
                     found.far)


def preprocess_files(source, affine, settings: PreprocessSettings, folder, mask=None,
                     motion_params=None, progress=None, cancel=None, cycle: Optional[float] = None,
                     keep_unsmoothed: bool = False, labels=None, prior: Optional[Realigned] = None,
                     species: str = "", reversed_series=None, phase_axis=None,
                     move_mask: bool = False) -> PreprocessResult:
    """:func:`preprocess` from file to file, without the whole series in memory.

    ``source`` is a ``held.Held`` or the path of an uncompressed NIfTI. The other arguments, the
    checks, warnings, order and record are those of :func:`preprocess`; ``prior`` is one of
    :func:`realign_held_file`, whose file stays as it is. ``series``, ``cleaned``, ``unsmoothed``
    and ``normalized`` of the result are float32 files in the existing ``folder``, opened as
    read-only mapped arrays; without smoothing ``unsmoothed`` is ``series``. Nothing else of the
    run stays in ``folder``, and after an error or a cancel nothing of it.

    Without the compiled module the model and the normalization still read the whole series.
    """
    _check_call(progress, cancel, settings, prior)
    if prior is not None and not isinstance(prior.series, _held.Held):
        raise _bad("prior", "a motion correction of arrays", "None or a Realigned of realign_held_file")
    image = _file_source(source)
    if ((image.dtype.kind == "f" or image._missing)
            and not any(np.isfinite(image._volume(t)).any() for t in range(image.shape[3]))):
        raise _bad("data", "no finite value", "a real 4D array (x, y, z, t) with finite values")
    if not isinstance(folder, (str, os.PathLike)) or not os.path.isdir(folder):
        raise _bad("folder", folder, "an existing folder")
    s = settings
    r = _check_run(image.shape, affine, s, mask, motion_params, cycle, keep_unsmoothed, labels, prior,
                   species, reversed_series, phase_axis, move_mask)
    r.species = species
    needed = _bytes_needed(image.shape[:3], r.n, s, r.keep_unsmoothed)
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise OSError("Preprocessing needs %.3g GB in the cache folder and only %.3g GB are free."
                      % (needed / 1e9, free / 1e9))
    files = _Files(Path(folder))
    try:
        return _run_files(image, s, r, files, progress, cancel)
    except BaseException:
        files.clear()
        raise


def _run_files(image, s, r, files: _Files, progress, cancel) -> PreprocessResult:
    """The steps of :func:`preprocess_files`; ``at`` is the series as it is now."""
    voxel, prior = r.voxel, r.prior
    inside, grid, params, realigned = r.inside, r.grid, r.given, r.realigned
    shape = image.shape
    called: Dict[str, Any] = {}
    at = image
    if s.reversed_scan is not None:
        _tick(progress, cancel, "distortion correction", 0.0)
        out = files.new("distortion")
        field, field_range = _distortion.correct_file(
            image, out, r.reversed_series, r.phase_axis, skip=s.leave_out,
            progress=_part(progress, 0.0, 0.4), cancel=cancel)
        r.reversed_series = None
        progress = _part(progress, 0.4, 1.0)
        inside, grid = _after_distortion(r, s, inside, grid, field, field_range, called)
        at = _held.Held.open(out)
    _tick(progress, cancel, "leave out", 0.0)
    if s.reversed_scan is None:
        at = at.after(s.leave_out)  # the reader starts there; nothing is written for it

    def put(step) -> None:
        """The input of a step is no longer needed when ``step`` has made the next series."""
        nonlocal at
        before, at = at, step
        files.drop(before.path)

    if s.slice_times is not None:
        _tick(progress, cancel, "slice timing", 0.02)
        out = files.new("sliced")
        called["slice_timing"] = _slicetiming.correct_file(
            at, out, list(s.slice_times), s.tr, axis=s.slice_axis, reference=s.slice_reference,
            progress=_part(progress, 0.02, 0.2), cancel=cancel)
        put(_held.Held.open(out))

    if realigned:
        _tick(progress, cancel, "motion correction", 0.2)
        if prior is not None:
            done = prior
        else:
            # float32 when this is a result that is kept
            done = _realign_into(at, files.new("moved"), voxel, r.reference,
                                 _part(progress, 0.2, 0.65), cancel,
                                 s.smooth_mm == 0 or r.keep_unsmoothed)
        put(done.series)
        params, near, far = done.params.copy(), done.near, done.far
        called["motion"] = _motion_called(r.reference, voxel, done.held)

    def mean_image():
        stats = _held.time_stats(at, progress=_part(progress, 0.65, 0.65), cancel=cancel)
        return np.where(stats.finite, stats.mean, np.nan)

    warnings: List[str] = []
    found = _censoring(s, r, at, mean_image, params, shape, inside, called, warnings, progress,
                       cancel)
    censor = found.censor

    if realigned:
        _lost_warning(inside, near, far, censor, warnings)

    label_rows: List[Dict[str, Any]] = []
    if grid is not None:
        _tick(progress, cancel, "label signal", 0.75)
        label_rows = _file_label_signals(at, grid, s.label_signal, censor, cancel=cancel)

    # a result is a file of this run: the source and the file of a prior are never one
    if (s.smooth_mm == 0 or r.keep_unsmoothed) and at.path not in files.made:
        out = files.new("unsmoothed")
        put(_held._copy(at, out, "series", _part(progress, 0.75, 0.75), cancel))
    unsmoothed = at if r.keep_unsmoothed else None
    series = at
    if s.smooth_mm > 0:
        _tick(progress, cancel, "smoothing", 0.75)
        part = _part(progress, 0.75, 0.8)
        series = _ops.smooth_file(
            at, files.new("series"), s.smooth_mm, voxel, floating=True, cancel=cancel,
            progress=None if part is None else lambda _label, f: part("smoothing", f))
        if not r.keep_unsmoothed:
            files.drop(at.path)

    _tick(progress, cancel, "model", 0.8)
    model = _run_model(
        s, r, params, censor,
        lambda: _held.signals(series, inside.astype(np.int32), cancel=cancel)[0][0], label_rows)
    result = _clean.clean_file(series, files.new("cleaned"), model, inside, s.normalize,
                               progress=_part(progress, 0.8, 0.99), cancel=cancel)
    called["clean"] = result.record
    normalized = None
    if s.normalize != "none":
        _tick(progress, cancel, "normalize", 0.99)
        if s.mode == "task":
            normalized = _clean.normalize_file(series, files.new("normalized"), s.normalize, inside,
                                               result.censor, progress=_part(progress, 0.99, 1.0),
                                               cancel=cancel)

    kept, record = _run_record(s, r, shape, inside, params, model, result.censor, found, called,
                               warnings, label_rows, r.species)
    stats = _held.time_stats(series, None if censor.all() else censor, cancel=cancel)
    mean = np.where(stats.finite, stats.mean, np.nan)
    _tick(progress, cancel, "preprocess done", 1.0)
    mapped = series._mapped()
    if unsmoothed is not None:
        unsmoothed = mapped if unsmoothed.path == series.path else unsmoothed._mapped()
    return PreprocessResult(
        series=mapped, cleaned=result.data._mapped(), censor=result.censor,
        motion=None if params is None else params.copy(), fd=found.fd, fd_power=found.fd_power,
        dvars=found.dvars, model=model, dof_left=model.dof, n_used=kept, mean=mean,
        warnings=tuple(warnings), record=record, unsmoothed=unsmoothed,
        normalized=None if normalized is None else normalized._mapped())


# --------------------------------------------------------------------------- preview and peaks

@dataclass(eq=False)
class Preview:
    """One curve ``before`` and ``after`` cleaning and the spectrum of both (``freqs`` in Hz)."""

    before: np.ndarray
    after: np.ndarray
    freqs: np.ndarray
    power_before: np.ndarray
    power_after: np.ndarray
    censor: np.ndarray
    warnings: tuple
    record: dict


def preview(series_1d, settings: PreprocessSettings, motion_params=None, censor=None,
            progress=None, cancel=None, global_series=None, label_series=None) -> Preview:
    """The model of :func:`preprocess` on one curve (a voxel or a region mean, after smoothing).

    ``censor`` (True = kept) is that of a result; the spectra interpolate over the others.
    ``global_series`` is the global signal; ``settings.global_signal`` is refused without it.
    ``label_series`` (labels, volumes) holds the signals of ``settings.label_signal`` in its order.
    """
    _hooks(progress, cancel)
    if not isinstance(settings, PreprocessSettings):
        raise _bad("settings", type(settings).__name__, "a PreprocessSettings")
    s = settings
    y = _series("series_1d", series_1d)
    n = y.size
    keep = _censor(censor, n)
    params = None if motion_params is None else _params6(motion_params, n, s.leave_out)
    if s.regress_motion and params is None:
        raise _bad("regress_motion", s.regress_motion, "0 when no motion_params are given")
    signal = None if global_series is None else _series("global_series", global_series, n)
    if s.global_signal and signal is None:
        raise _bad("global_series", None, "a 1D series, one value per volume (the global signal, "
                                          "needed with global_signal True)")
    extra = {"global_signal": signal} if s.global_signal else None
    if s.label_signal or label_series is not None:
        shape = (len(s.label_signal), n)
        allowed = "None without labels in label_signal, else finite values of shape %r" % (shape,)
        rows = np.array(_array("label_series", label_series, allowed), dtype=float)
        if not s.label_signal or rows.shape != shape or not np.isfinite(rows).all():
            raise _bad("label_series", rows.shape, allowed)
        extra = dict(extra or {}, **dict(zip(label_columns(s.label_signal), rows)))
    s.filter.removed(s.tr, n)  # a filter that does not fit the curve is refused before any calculation
    _tick(progress, cancel, "preview", 0.0)
    columns = _ops.motion_confounds(params, s.regress_motion) if s.regress_motion else None
    model = _clean.build_model(n, s.tr, s.filter, drift=s.drift, motion=columns, extra=extra,
                               leave_out=~keep)
    result = _clean.clean(y[None], model, progress=_part(progress, 0.1, 0.8), cancel=cancel)
    after = np.array(result.data[0], dtype=float)
    _tick(progress, cancel, "spectra", 0.8)
    both = _rest.spectra(np.column_stack([y, after]), s.tr, keep=keep)
    warnings = _filter_warnings(s, None) + list(model.warnings)
    record = _plain({"step": "preview", "version": __version__, "volumes": n, "warnings": warnings,
                     "modules": {"clean": result.record, "spectra": both.record()}})
    record["settings"] = s.as_dict()
    record["motion_params"] = None if params is None else params.tolist()
    record["censor_left_out"] = np.flatnonzero(~keep).tolist()
    record["global_series"] = extra["global_signal"].tolist() if s.global_signal else None
    if s.label_signal:
        record["label_series"] = rows.tolist()
    _tick(progress, cancel, "preview done", 1.0)
    return Preview(before=y, after=after, freqs=both.freqs, power_before=both.power[:, 0],
                   power_after=both.power[:, 1], censor=keep, warnings=tuple(warnings), record=record)


@dataclass(eq=False)
class Peaks:
    """Peaks of a spectrum, strongest first: ``freqs`` (Hz), ``power`` and ``ratio`` to the local median.

    ``ratio`` is NaN (null in the record) where the local median is 0.
    """

    freqs: np.ndarray
    power: np.ndarray
    ratio: np.ndarray
    record: dict


def find_peaks(series_1d, tr: float, progress=None, cancel=None) -> Peaks:
    """Bins of the spectrum above 4 x the local median of the power, after linear drift removal.

    Where the local median is 0, a bin counts when its power is above 1e-9 of the largest power.
    """
    _hooks(progress, cancel)
    y = _series("series_1d", series_1d)
    tr = _real("tr", tr, "a repetition time in seconds above 0", lambda v: v > 0)
    _tick(progress, cancel, "find peaks", 0.0)
    model = _clean.build_model(y.size, tr, drift=1)
    result = _clean.clean(y[None], model, keep_mean=False, progress=_part(progress, 0.1, 0.5),
                          cancel=cancel)
    left = result.data[0].astype(float)
    spectrum = _rest.spectra(left, tr)
    found: List[Tuple[float, float, float]] = []
    # a constant or a straight line leaves the rounding error only, which has no peaks
    rounding = _PEAK_ROUNDING * y.size * np.finfo(float).eps * np.abs(y).max()
    if np.isfinite(left).all() and np.abs(left).max() > rounding:
        freqs, power = spectrum.freqs[1:], spectrum.power[1:, 0]  # without 0 Hz
        floor = _PEAK_FLOOR * float(power.max())
        for i in range(power.size):
            _tick(progress, cancel, "find peaks", 0.5 + 0.5 * i / power.size)
            middle = float(np.median(power[max(i - _PEAK_HALF_WINDOW, 0):i + _PEAK_HALF_WINDOW + 1]))
            if power[i] > (_PEAK_FACTOR * middle if middle > 0 else floor):
                ratio = float(power[i] / middle) if middle > 0 else math.nan
                found.append((float(freqs[i]), float(power[i]), ratio))
    found.sort(key=lambda row: -row[1])
    record = _plain({"step": "find peaks", "version": __version__, "tr": tr, "volumes": y.size,
                     "drift": 1, "factor": _PEAK_FACTOR, "half_window_bins": _PEAK_HALF_WINDOW,
                     "modules": {"clean": result.record, "spectra": spectrum.record()},
                     "peaks": [{"freq_hz": f, "power": p, "ratio": r} for f, p, r in found]})
    _tick(progress, cancel, "find peaks done", 1.0)
    table = np.array(found, dtype=float).reshape(-1, 3)
    return Peaks(freqs=table[:, 0], power=table[:, 1], ratio=table[:, 2], record=record)


# --------------------------------------------------------------------------- mask and atlas

@dataclass(eq=False)
class MaskPlacement:
    """The study mask on one scan: ``mask`` (0 and 1), brain ``share`` per voxel, ``id`` of the master."""

    mask: np.ndarray
    share: np.ndarray
    id: str
    record: dict


def place_mask(master, master_affine, shape, affine, scan_to_anatomy=None,
               progress=None, cancel=None) -> MaskPlacement:
    """The 3D brain mask ``master`` of the anatomy on the scan grid (``shape``, ``affine``).

    ``master_affine`` and ``affine`` map voxel to world (RAS, mm) of the anatomy and of the scan.
    ``scan_to_anatomy`` maps scan world to anatomy world (world RAS in mm); None: the same world.
    """
    _hooks(progress, cancel)
    _mask3(master, name="master")
    M = _affine(master_affine, "master_affine")
    size = _shape(shape)
    G = _affine(affine, "affine")
    transform = _transform(scan_to_anatomy, "scan_to_anatomy")
    _tick(progress, cancel, "place mask", 0.0)
    mask, share, scan_record = _study_mask.scan_mask(master, M, size, G,
                                                     scan_to_anatomy=scan_to_anatomy)
    _tick(progress, cancel, "place mask", 0.8)
    if not mask.any():
        raise ValueError("No voxel of the mask lies on this scan: check scan_to_anatomy and the "
                         "affines of the mask and the scan.")
    name = _study_mask.master_id(master, M)
    record = _plain({"step": "place mask", "version": __version__, "master_id": name,
                     "modules": {"study_mask": scan_record}})
    record.update(shape=list(size), affine=G.tolist(), master_affine=M.tolist(), scan_to_anatomy=transform)
    _tick(progress, cancel, "place mask done", 1.0)
    return MaskPlacement(mask=mask, share=share, id=name, record=record)


@dataclass(eq=False)
class AtlasPlacement:
    """Atlas labels on one scan.

    ``regions``: per region ``label``, ``name``, ``voxels`` on the scan, ``lost`` and ``in_atlas``.
    ``mask_covered``: share of the mask voxels that carry a label (None without a mask).
    """

    labels: np.ndarray
    regions: List[Dict[str, Any]]
    mask_covered: Optional[float]
    warnings: tuple
    record: dict


def place_atlas(labels, labels_affine, shape, affine, atlas_to_anatomy=None, scan_to_anatomy=None,
                mask=None, table=None, progress=None, cancel=None) -> AtlasPlacement:
    """Atlas ``labels`` on the scan grid (``shape``, ``affine``), resampled once from their own grid.

    ``atlas_to_anatomy`` maps atlas world to anatomy world and ``scan_to_anatomy`` maps scan world to
    anatomy world (world RAS in mm); None: the same world. ``labels_affine`` and ``affine`` map voxel to
    world (RAS, mm) of the atlas and of the scan. ``table`` is a mapping label number to region name;
    label 0 is the background: the table may hold it, it is no region. Without a table every label of
    the atlas above 0 is a region.
    """
    _hooks(progress, cancel)
    _labels(labels)
    L = _affine(labels_affine, "labels_affine")
    size = _shape(shape)
    G = _affine(affine, "affine")
    to_anatomy = _transform(atlas_to_anatomy, "atlas_to_anatomy")
    from_scan = _transform(scan_to_anatomy, "scan_to_anatomy")
    inside = None if mask is None else _mask3(mask, size)
    names = _table(table)
    given = None if names is None else {str(k): v for k, v in names.items()}
    _tick(progress, cancel, "place atlas", 0.0)
    placed = _resample.labels_on_scan(labels, L, size, G, atlas_to_anatomy=atlas_to_anatomy,
                                      scan_to_anatomy=scan_to_anatomy)
    _tick(progress, cancel, "place atlas", 0.8)
    labelled = placed.labels != 0
    if inside is None and not labelled.any():
        raise ValueError("No voxel of the labels lies on this scan: check the two transforms and the "
                         "affines.")
    if inside is not None and not (labelled & inside).any():
        raise ValueError("No voxel of the labels lies inside the mask: check the two transforms, the "
                         "affines and the mask.")
    rows = {row["label"]: row for row in placed.table}
    if names is None:
        names = {k: str(k) for k in rows}
    regions = []
    for label in sorted(names):
        voxels = int(rows[label]["voxels_target"]) if label in rows else 0
        regions.append({"label": label, "name": names[label], "voxels": voxels, "lost": voxels == 0,
                        "in_atlas": label in rows})
    covered = None if inside is None else float((labelled & inside).sum()) / float(inside.sum())
    warnings = []
    lost = ["%s (%d)" % (r["name"], r["label"]) for r in regions if r["lost"]]
    if lost:
        warnings.append("Regions without any voxel on this scan: %s." % ", ".join(lost))
    record = _plain({"step": "place atlas", "version": __version__, "regions": regions,
                     "mask_covered": covered, "warnings": warnings,
                     "mask_id": None if inside is None else _study_mask.master_id(inside, G),
                     "modules": {"labels_on_scan": placed.record()}})
    record.update(shape=list(size), affine=G.tolist(), labels_affine=L.tolist(),
                  atlas_to_anatomy=to_anatomy, scan_to_anatomy=from_scan, table=given)
    _tick(progress, cancel, "place atlas done", 1.0)
    return AtlasPlacement(labels=placed.labels, regions=regions, mask_covered=covered,
                          warnings=tuple(warnings), record=record)


@dataclass(eq=False)
class Alignment:
    """``template_to_anatomy`` (template world to anatomy world, RAS mm); ``partial``: affine only."""

    template_to_anatomy: np.ndarray
    dice: float
    partial: bool
    warnings: tuple
    record: dict


def align_atlas(anatomy_mask, anatomy_affine, template_mask, template_affine, start=None,
                progress=None, cancel=None) -> Alignment:
    """Lay the template brain mask on the anatomy brain mask with the built-in affine search.

    The returned matrix maps template world to anatomy world (world RAS in mm); it is the
    ``atlas_to_anatomy`` of :func:`place_atlas` for an atlas in the template world. ``start`` (also
    template world to anatomy world, a correction by hand) is applied first and the search runs from
    there; the returned matrix is the whole way. ``anatomy_affine`` and ``template_affine`` map voxel to
    world (RAS, mm) of the anatomy and of the template.
    """
    _hooks(progress, cancel)
    _mask3(anatomy_mask, name="anatomy_mask", above_zero=True)
    fixed_affine = _affine(anatomy_affine, "anatomy_affine")
    _mask3(template_mask, name="template_mask", above_zero=True)
    moving_affine = _affine(template_affine, "template_affine")
    first = np.eye(4) if start is None else _affine(start, "start")
    _tick(progress, cancel, "align atlas", 0.0)
    found = _resample.mask_affine(template_mask, first @ moving_affine, anatomy_mask, fixed_affine)
    _tick(progress, cancel, "align atlas", 0.9)
    whole = found.matrix @ first
    warnings = tuple("Alignment: %s." % reason for reason in found.reasons)
    record = _plain({"step": "align atlas", "version": __version__, "start": None if start is None else first,
                     "template_to_anatomy": whole, "dice": found.dice_after, "partial": True,
                     "warnings": list(warnings), "modules": {"mask_affine": found.record()}})
    record.update(anatomy_affine=fixed_affine.tolist(), template_affine=moving_affine.tolist())
    _tick(progress, cancel, "align atlas done", 1.0)
    return Alignment(template_to_anatomy=whole, dice=float(found.dice_after), partial=True,
                     warnings=warnings, record=record)
