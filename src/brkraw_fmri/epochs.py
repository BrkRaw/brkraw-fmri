"""Event-locked epoch averaging and block averaging (numpy only).

Frame ``i`` is sampled at time ``i * tr``. An onset maps to the nearest frame.
Epochs that do not fit inside the series are dropped.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["epoch_average", "block_average", "condition_averages"]

Baseline = Optional[Tuple[Optional[float], Optional[float]]]


def _summarise(
    ts: np.ndarray, onsets: Sequence[float], tr: float, n_pre: int, n_post: int, baseline: Baseline
) -> Dict[str, Any]:
    if tr <= 0:
        raise ValueError("tr must be positive")
    arr = np.asarray(ts, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("ts must be (t,) or (t, n)")
    nt = arr.shape[0]
    time = np.arange(-n_pre, n_post + 1) * tr
    eps = []
    for onset in onsets:
        c = int(round(float(onset) / tr))
        if c - n_pre < 0 or c + n_post >= nt:
            continue
        eps.append(arr[c - n_pre : c + n_post + 1])
    shape = (0, len(time)) + arr.shape[1:]
    epochs = np.stack(eps) if eps else np.empty(shape)
    if baseline is not None and len(eps):
        lo = -np.inf if baseline[0] is None else baseline[0]
        hi = np.inf if baseline[1] is None else baseline[1]
        sel = (time >= lo - 1e-9) & ((time <= hi + 1e-9) if hi != 0 else (time < -1e-9))
        if sel.any():
            epochs = epochs - epochs[:, sel].mean(axis=1, keepdims=True)
    n = epochs.shape[0]
    if n:
        mean = epochs.mean(axis=0)
        sem = epochs.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full_like(mean, np.nan)
    else:
        mean = np.full(shape[1:], np.nan)
        sem = np.full(shape[1:], np.nan)
    return {"time": time, "mean": mean, "sem": sem, "epochs": epochs}


def epoch_average(
    ts: np.ndarray,
    onsets: Sequence[float],
    tr: float,
    *,
    pre: float,
    post: float,
    baseline: Baseline = (None, 0.0),
) -> Dict[str, Any]:
    """Average windows [-pre, +post] s around ``onsets`` (s) of ``ts`` ((t,) or (t, n)).

    ``baseline`` is an [start, end] window (inclusive; an end of 0 stops before the onset frame) in seconds relative to the onset
    (None = window edge) whose mean is subtracted per epoch (no frames in it: nothing is subtracted); ``None`` disables it.
    Returns ``time``, ``mean``, ``sem`` (across epochs), ``epochs`` (n_epochs, n_time[, n]).
    """
    if tr <= 0:
        raise ValueError("tr must be positive")
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be >= 0")
    return _summarise(ts, onsets, tr, int(round(pre / tr)), int(round(post / tr)), baseline)


def block_average(
    ts: np.ndarray,
    onsets: Sequence[float],
    tr: float,
    *,
    block_duration: float,
    recovery: float,
    pre: float = 0.0,
    baseline: Baseline = (None, 0.0),
) -> Dict[str, Any]:
    """Average blocks from ``-pre`` to ``block_duration + recovery`` s after each onset.

    Same return value and baseline rule as :func:`epoch_average`; with the default
    ``pre=0`` there are no baseline frames; give ``pre`` > 0 for a pre-block baseline.
    """
    if block_duration <= 0 or recovery < 0 or pre < 0:
        raise ValueError("block_duration must be > 0, recovery and pre >= 0")
    return epoch_average(
        ts, onsets, tr, pre=pre, post=block_duration + recovery, baseline=baseline
    )


def condition_averages(
    ts: np.ndarray, events: Sequence[Mapping[str, Any]], tr: float, **kw: Any
) -> Dict[str, Dict[str, Any]]:
    """Epoch average per ``trial_type`` of ``events`` (rows from paradigm.read_events).

    Keyword arguments go to :func:`epoch_average`; if ``block_duration`` is given they go
    to :func:`block_average` instead.
    """
    groups: Dict[str, list] = {}
    for r in events:
        groups.setdefault(str(r.get("trial_type", "n/a")), []).append(float(r["onset"]))
    fn = block_average if "block_duration" in kw else epoch_average
    return {c: fn(ts, o, tr, **kw) for c, o in groups.items()}
