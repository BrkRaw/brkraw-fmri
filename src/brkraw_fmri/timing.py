"""Volume TR and the time axis of a functional series (numpy only).

A volume TR is worked out from plain values, so the rules need no data:
:func:`scan_parameters` picks those values from a mapping of Bruker parameters and
:func:`volume_tr` applies the rules.

The SORDINO/ZTE family is recognized by the ``method`` file's ``Method``: it names
"sordino" or "zte" (case is ignored; UTE is not of it). Its volume TR is ``NPro`` (spokes per volume)
times ``PVM_RepetitionTime`` (else ``RepetitionTime``, of old scans), in ms. Any other scan uses
``PVM_RepetitionTime`` (else ``VisuAcqRepetitionTime``) as it is, in ms. The cross-check
uses ``VisuAcqScanTime`` (ms) and ``PVM_NRepetitions``.

Which volume an event meets is said by :func:`first_volume` alone, and which volumes it holds by
:func:`volumes_held`. They stand with :func:`event_in_run` in :mod:`brkraw_fmri.quality.task`,
which imports no other part of brkraw_fmri, so that the model and the quality report have one rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .quality.task import SLACK, event_in_run, first_volume, volume_of, volumes_held

__all__ = ["VolumeTR", "scan_parameters", "volume_tr", "SLACK", "first_volume", "volume_of",
           "volumes_held", "whole_steps", "is_family", "MIDDLE", "SLICE_TIMING", "volume_time", "time_axis",
           "shift_events", "event_in_run", "slice_times"]

FROM_SCAN = "from the scan"
FROM_NIFTI = "NIfTI header"
BY_HAND = "changed by hand"
UNKNOWN = "unknown"
MIDDLE = "middle of the volume, no slice timing"
SLICE_TIMING = "time of the slice timing"

CROSS_CHECK_TOLERANCE = 0.01
_NIFTI_UNITS = {"s": 1.0, "sec": 1.0, "ms": 1e-3, "msec": 1e-3, "us": 1e-6, "usec": 1e-6}


def _first(value: Any) -> Any:
    """First element of a scalar or (nested) sequence, or None."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value


def _number(value: Any) -> Optional[float]:
    """``value`` as a finite float above 0, else None."""
    try:
        number = float(_first(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _positive(value: Any, name: str) -> float:
    number = None if isinstance(value, bool) else _number(value)
    if number is None:
        raise ValueError("%s must be a finite number above 0, got %r" % (name, value))
    return number


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("%s must be an integer of 0 or more, got %r" % (name, value))
    return int(value)


@dataclass(frozen=True)
class VolumeTR:
    """A volume TR, where it comes from, and what it was checked against.

    ``value`` is in s (None when unknown). A value given by hand replaces the automatic
    one, which is kept so that :meth:`take_back` can restore it.
    """

    automatic_value: Optional[float]
    automatic_origin: str
    automatic_warnings: Tuple[str, ...] = ()
    hand_value: Optional[float] = None
    scan_time_s: Optional[float] = None
    repetitions: Optional[int] = None

    @property
    def by_hand(self) -> bool:
        return self.hand_value is not None

    @property
    def value(self) -> Optional[float]:
        return self.hand_value if self.by_hand else self.automatic_value

    @property
    def origin(self) -> str:
        return BY_HAND if self.by_hand else self.automatic_origin

    @property
    def per_repetition(self) -> Optional[float]:
        """Scan time / repetitions in s, or None when either is unknown."""
        if self.scan_time_s is None or self.repetitions is None:
            return None
        return self.scan_time_s / self.repetitions

    @property
    def warnings(self) -> list:
        out = [] if self.by_hand else list(self.automatic_warnings)
        value, expected = self.value, self.per_repetition
        if value is not None and expected is not None:
            if abs(value - expected) > CROSS_CHECK_TOLERANCE * expected:
                out.append(
                    "volume TR %g s differs from scan time / repetitions = %g s / %d = %g s"
                    % (value, self.scan_time_s, self.repetitions, expected)
                )
        return out

    def set_by_hand(self, value: Any) -> "VolumeTR":
        """A copy with ``value`` (s) given by hand; ValueError unless finite and above 0."""
        return replace(self, hand_value=_positive(value, "volume TR"))

    def take_back(self) -> "VolumeTR":
        """A copy with the automatic value again."""
        return replace(self, hand_value=None)

    def record(self, left_out: int = 0) -> Dict[str, Any]:
        """Plain JSON data: value, origin, both cross-check numbers, left out volumes."""
        return {
            "value_s": self.value,
            "origin": self.origin,
            "cross_check": {
                "volume_tr_s": self.value,
                "scan_time_per_repetition_s": self.per_repetition,
            },
            "left_out_volumes": _count(left_out, "left_out"),
        }


def scan_parameters(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Keyword arguments for :func:`volume_tr` from Bruker parameters.

    ``params`` maps parameter names (of the method and visu_pars files) to their values;
    missing ones may be left out. See the module docstring for the names.
    """
    method = _first(params.get("Method"))
    method = None if method is None else str(method)
    if is_family(method):
        names = ("PVM_RepetitionTime", "RepetitionTime")
    else:
        names = ("PVM_RepetitionTime", "VisuAcqRepetitionTime")
    tr_ms = next((n for n in (_number(params.get(k)) for k in names) if n is not None), None)
    scan_time_ms = _number(params.get("VisuAcqScanTime"))
    return {
        "method": method,
        "bruker_tr_ms": tr_ms,
        "n_pro": params.get("NPro"),
        "scan_time_s": None if scan_time_ms is None else scan_time_ms / 1000.0,
        "repetitions": params.get("PVM_NRepetitions"),
    }


def is_family(method: Optional[str]) -> bool:
    """Whether ``method`` (``Method``) is of the SORDINO/ZTE family, whose PVM_RepetitionTime
    is that of one spoke."""
    return _family(method) != ""


def _family(method: Optional[str]) -> str:
    name = "" if method is None else str(method).lower()
    return next((kind.upper() for kind in ("sordino", "zte") if kind in name), "")


def _from_nifti(tr: Any, unit: Optional[str]) -> Tuple[Optional[float], str, list]:
    number = _number(tr)
    if number is None:
        return None, UNKNOWN, ["the NIfTI header has no usable TR (%r); give it by hand" % (tr,)]
    name = str(unit).strip().lower() if unit is not None else ""
    if name in ("", "unknown"):
        warning = "the NIfTI header gives no time unit; TR %g is read as seconds, please check" % number
        return number, FROM_NIFTI, [warning]
    if name not in _NIFTI_UNITS:
        return None, UNKNOWN, ["the NIfTI time unit %r is not a time; give the TR by hand" % unit]
    return number * _NIFTI_UNITS[name], FROM_NIFTI, []


def volume_tr(
    *,
    method: Optional[str] = None,
    bruker_tr_ms: Any = None,
    n_pro: Any = None,
    nifti_tr: Any = None,
    nifti_unit: Optional[str] = None,
    scan_time_s: Any = None,
    repetitions: Any = None,
    by_hand: Any = None,
) -> VolumeTR:
    """The volume TR in s with its origin and warnings.

    The Bruker values come first (SORDINO/ZTE: ``n_pro`` spokes times ``bruker_tr_ms``;
    others: ``bruker_tr_ms`` as it is), then the NIfTI header (``nifti_tr`` in
    ``nifti_unit``, as named by ``header.get_xyzt_units()[1]``). A SORDINO/ZTE
    ``bruker_tr_ms`` is a spoke TR and is never used alone. ``scan_time_s`` and
    ``repetitions`` only feed the cross-check, which warns and changes nothing.
    ``by_hand`` (s) overrides the automatic value.
    """
    tr_ms = _number(bruker_tr_ms)
    value: Optional[float] = None
    origin = UNKNOWN
    warnings: list = []
    family = _family(method)
    if family:
        spokes = _number(n_pro)
        if spokes is not None and tr_ms is not None:
            value = spokes * tr_ms / 1000.0
            origin = "%s: %d spokes x %s ms" % (family, round(spokes), round(tr_ms, 6))
        else:
            warnings.append("%s scan without a usable NPro and PVM_RepetitionTime" % family)
    elif tr_ms is not None:
        value, origin = tr_ms / 1000.0, FROM_SCAN

    if value is None:
        if nifti_tr is not None:
            value, origin, more = _from_nifti(nifti_tr, nifti_unit)
            warnings.extend(more)
        else:
            warnings.append("the volume TR is unknown; give it by hand")

    count = _number(repetitions)
    result = VolumeTR(
        automatic_value=value,
        automatic_origin=origin,
        automatic_warnings=tuple(warnings),
        scan_time_s=_number(scan_time_s),
        repetitions=None if count is None else int(round(count)) or None,
    )
    return result if by_hand is None else result.set_by_hand(by_hand)


def whole_steps(length: float, step: float, up: bool = False) -> int:
    """How many steps of ``step`` (s) lie within ``length`` (s, 0 or more); with ``up`` how many
    are needed to reach it. A length written to the millisecond is up to 0.5 ms off."""
    return math.ceil((length - 6e-4) / step) if up else math.floor((length + 6e-4) / step)


def volume_time(tr: float, slice_reference: Optional[float] = None) -> Tuple[float, str]:
    """``(time, why)``: the time of a volume, in s from its start. The one place that decides it.

    ``slice_reference`` is the time that slice timing moved every slice to, None without slice
    timing: then the volume counts at its middle, for 2D slices, which are acquired over the whole
    TR, and for 3D volumes alike."""
    if slice_reference is None:
        return _positive(tr, "tr") / 2.0, MIDDLE
    return float(slice_reference), SLICE_TIMING


def time_axis(n: int, tr: float, left_out: int = 0, reference: float = 0.0) -> np.ndarray:
    """Times (s) of the volumes kept from a series of ``n`` volumes.

    ``left_out`` volumes at the start are removed; the first kept volume is at 0. ``reference``
    (s) is the time of a volume from its start (:func:`volume_time`); it is added.
    """
    n = _count(n, "n")
    left_out = _count(left_out, "left_out")
    tr = _positive(tr, "tr")
    if left_out > n:
        raise ValueError("left_out must not exceed the %d volumes, got %d" % (n, left_out))
    reference = float(reference)
    if not math.isfinite(reference):
        raise ValueError("reference must be a finite number of seconds, got %r" % reference)
    return np.arange(n - left_out) * tr + reference


def shift_events(events: Iterable[Mapping[str, Any]], tr: float, left_out: int,
                 reference: float = 0.0) -> Dict[str, Any]:
    """Move events (``onset``, ``duration`` in s) to a start after ``left_out`` volumes.

    An event that begins before the new start keeps its remaining part; one with nothing
    left is dropped. Returns ``events`` (new rows, other columns kept), ``n_cut`` and
    ``n_dropped``. What lies before the start is judged by the volumes, with the ``reference`` of
    :func:`time_axis`; the times are not rounded.
    """
    volumes = np.arange(_count(left_out, "left_out") + 1) * _positive(tr, "tr")
    rows = []
    n_cut = n_dropped = 0
    for event in events:
        moved, _reason = event_in_run(event, tr, left_out, reference=reference)
        if moved is None:
            n_dropped += 1
            continue
        n_cut += int(volume_of(float(event["onset"]), volumes) < left_out)
        rows.append(moved)
    return {"events": rows, "n_cut": n_cut, "n_dropped": n_dropped}


def slice_times(
    order: Union[str, Sequence[int]], tr: float, packs: int = 1, n_slices: Optional[int] = None
) -> np.ndarray:
    """Acquisition time of each slice in s from the start of the volume.

    Element ``i`` belongs to slice ``i`` (spatial index from 0); the slices are spread
    evenly over ``tr``. ``order`` is "ascending", "descending" or "interleaved"
    (0, 2, 4, ... then 1, 3, 5, ...), each with ``n_slices``, or a list of the slice
    indices in the order they were acquired. Only one slice pack (``packs``) is supported.
    """
    if _count(packs, "packs") != 1:
        raise ValueError(
            "slice times need exactly one slice pack, got %d: several slice packs are not supported" % packs
        )
    tr = _positive(tr, "tr")
    if isinstance(order, str):
        if n_slices is None or _count(n_slices, "n_slices") < 1:
            raise ValueError("order %r needs n_slices of 1 or more, got %r" % (order, n_slices))
        indices = list(range(n_slices))
        if order == "ascending":
            acquired = indices
        elif order == "descending":
            acquired = indices[::-1]
        elif order == "interleaved":
            acquired = indices[0::2] + indices[1::2]
        else:
            raise ValueError("order must be ascending, descending, interleaved or a list, got %r" % order)
    else:
        acquired = list(order)
        expected = len(acquired) if n_slices is None else n_slices
        whole = all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in acquired)
        if not acquired or not whole or sorted(acquired) != list(range(expected)):
            raise ValueError("the slice list must hold each slice from 0 once, got %r" % (acquired,))
    times = np.empty(len(acquired))
    times[acquired] = np.arange(len(acquired)) * (tr / len(acquired))
    return times
