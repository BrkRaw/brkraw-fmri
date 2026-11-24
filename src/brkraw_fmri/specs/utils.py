"""Pure transforms for the brkraw-fmri BIDS sidecar specs."""
from __future__ import annotations

from typing import Any, List, Optional


def _flat(value: Any) -> List[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: List[Any] = []
        for item in value:
            out.extend(_flat(item))
        return out
    return [value]


def _num(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def first_float(value: Any) -> Optional[float]:
    """First element of a scalar or sequence as float, or None."""
    items = _flat(value)
    return _num(items[0]) if items else None


def first_int(value: Any) -> Optional[int]:
    number = first_float(value)
    return None if number is None else int(round(number))


def first_float_or_zero(value: Any) -> float:
    number = first_float(value)
    return 0.0 if number is None else number


def first_int_or_zero(value: Any) -> int:
    number = first_int(value)
    return 0 if number is None else number


def ms_to_s(value: Any) -> Optional[float]:
    """Milliseconds (first element) to seconds."""
    number = first_float(value)
    return None if number is None else number / 1000.0


def positive_float(value: Any) -> Optional[float]:
    """First element as float, only when greater than zero."""
    number = first_float(value)
    return number if number is not None and number > 0 else None


def single_shot_dummy_scans(*, dummy: Any = None, n_shots: Any = None) -> Optional[int]:
    """PVM_DummyScans (TR periods) only for single-shot EPI; otherwise None."""
    if first_int(n_shots) != 1:
        return None
    return first_int(dummy)


def single_shot_repetition_time(*, tr: Any = None, n_shots: Any = None) -> Optional[float]:
    """RepetitionTime in seconds, only for a single-shot acquisition (PVM_EpiNShots == 1).

    Segmented EPI and unknown segmentation return None: their volume repetition time is
    pending research (WI-0048).
    """
    shots = first_int(n_shots)
    if shots != 1:
        return None
    return ms_to_s(tr)
