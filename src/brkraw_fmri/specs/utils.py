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


def _names(grad_encoding: Any) -> List[str]:
    out = []
    for item in _flat(grad_encoding):
        out.append(str(item).strip().strip("<>\"' ").lower())
    return out


def _axis_letter(index: int) -> str:
    return "ijk"[index]


def slice_encoding_direction(grad_encoding: Any) -> Optional[str]:
    """BIDS SliceEncodingDirection (i, j or k) from VisuAcqGradEncoding.

    In a 2D multi-slice acquisition the slice axis is the frame axis (k).
    """
    names = _names(grad_encoding)
    if "slice_enc" in names and len(names) <= 3:
        return _axis_letter(names.index("slice_enc"))
    if len(names) == 2:
        return "k"
    return None


def _pe_matrix(grad_encoding: Any, enc_matrix: Any) -> Optional[float]:
    names = _names(grad_encoding)
    if "phase_enc" not in names:
        return None
    sizes = _flat(enc_matrix)
    idx = names.index("phase_enc")
    if idx >= len(sizes):
        return None
    size = _num(sizes[idx])
    return size if size and size > 1 else None


def effective_echo_spacing(
    *, pixel_bandwidth: Any = None, enc_matrix: Any = None, grad_encoding: Any = None, phase_factor: Any = None
) -> Optional[float]:
    """Effective echo spacing in seconds: pf / (bw * n_pe)."""
    bandwidth = first_float(pixel_bandwidth)
    n_pe = _pe_matrix(grad_encoding, enc_matrix)
    if not bandwidth or bandwidth <= 0 or n_pe is None:
        return None
    factor = first_float(phase_factor)
    if factor is None or factor <= 0:
        factor = n_pe
    return factor / (bandwidth * n_pe)


def total_readout_time(
    *, pixel_bandwidth: Any = None, enc_matrix: Any = None, grad_encoding: Any = None, phase_factor: Any = None
) -> Optional[float]:
    """Total readout time in seconds: effective echo spacing * (n_pe - 1)."""
    spacing = effective_echo_spacing(
        pixel_bandwidth=pixel_bandwidth,
        enc_matrix=enc_matrix,
        grad_encoding=grad_encoding,
        phase_factor=phase_factor,
    )
    n_pe = _pe_matrix(grad_encoding, enc_matrix)
    if spacing is None or n_pe is None:
        return None
    return spacing * (n_pe - 1)


def phase_encoding_direction(*, grad_encoding: Any = None, enc_steps: Any = None) -> Optional[str]:
    """BIDS PhaseEncodingDirection (i, j, k with optional '-'), only when the sign is derivable.

    The sign comes from a strictly monotone phase-encoding step table: ascending gives the
    positive direction, descending the negative one. Anything else returns None.
    """
    names = _names(grad_encoding)
    if "phase_enc" not in names:
        return None
    steps = [_num(item) for item in _flat(enc_steps)]
    if len(steps) < 2 or any(item is None for item in steps):
        return None
    diffs = [b - a for a, b in zip(steps[:-1], steps[1:])]  # type: ignore[operator]
    letter = _axis_letter(names.index("phase_enc"))
    if all(d > 0 for d in diffs):
        return letter
    if all(d < 0 for d in diffs):
        return letter + "-"
    return None
