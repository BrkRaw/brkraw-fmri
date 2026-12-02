"""Event-locked epoch averaging and block averaging (numpy only).

Frame ``i`` is sampled at time ``i * tr``. An onset maps to the nearest frame.
Epochs that do not fit inside the series are dropped.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["epoch_average", "block_average", "condition_averages", "window_average",
           "image_epoch_average", "single_block_events", "region_epoch_average"]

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


def window_average(
    ts: np.ndarray, events: Sequence[Mapping[str, Any]], tr: float, *, pre: float, post: float
) -> Dict[str, Any]:
    """Average windows from ``onset - pre`` to ``onset + duration + post`` (s), aligned at the onset.

    ``events`` are rows with ``onset`` and ``duration`` (s); ``ts`` is (t,) or (t, n). Frame ``i``
    is at ``i * tr``. The window length follows the longest event; a shorter event is padded with
    NaN after its own end, and frames outside the series are NaN too. ``mean`` and ``sem`` use
    nanmean and the NaN-aware standard error (NaN where fewer than 2 events contribute).
    Returns ``time``, ``mean``, ``sem``, ``n`` (events used), ``epochs`` (n, n_time[, n_series]).
    """
    if tr <= 0:
        raise ValueError("tr must be positive")
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be >= 0")
    arr = np.asarray(ts, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("ts must be (t,) or (t, n)")
    nt = arr.shape[0]
    n_pre, n_post = int(round(pre / tr)), int(round(post / tr))
    rows = [(int(round(float(e["onset"]) / tr)), max(0, int(round(float(e.get("duration", 0) or 0) / tr))))
            for e in events]
    max_dur = max((d for _, d in rows), default=0)
    n_time = n_pre + max_dur + n_post + 1
    time = np.arange(-n_pre, n_time - n_pre) * tr
    eps = []
    for c, d in rows:
        ep = np.full((n_time,) + arr.shape[1:], np.nan)
        for k in range(n_pre + d + n_post + 1):  # frames this event owns
            f = c - n_pre + k
            if 0 <= f < nt:
                ep[k] = arr[f]
        if np.isfinite(ep).any():
            eps.append(ep)
    shape = (0, n_time) + arr.shape[1:]
    epochs = np.stack(eps) if eps else np.empty(shape)
    n = epochs.shape[0]
    if n:
        count = np.isfinite(epochs).sum(axis=0)
        safe = np.maximum(count, 1)
        mean = np.where(count > 0, np.nansum(epochs, axis=0) / safe, np.nan)
        dev = np.nansum((epochs - mean) ** 2, axis=0)
        sem = np.where(count > 1, np.sqrt(dev / np.maximum(count - 1, 1)) / np.sqrt(safe), np.nan)
    else:
        mean = np.full(shape[1:], np.nan)
        sem = np.full(shape[1:], np.nan)
    return {"time": time, "mean": mean, "sem": sem, "n": n, "epochs": epochs}


def image_epoch_average(
    data4d: np.ndarray,
    onsets: Sequence[float],
    tr: float,
    *,
    pre: float,
    post: float,
    percent: bool = False,
    subtract: bool = False,
    progress: Any = None,
    cancel: Any = None,
) -> Dict[str, Any]:
    """Voxel-wise mean over events of the windows [onset - pre, onset + post] of a 4D series.

    Returns ``data`` (x, y, z, n_time), ``time`` (s from -pre to +post), ``n_events``,
    ``n_skipped`` (windows outside the run) and ``tr``. With ``percent`` each voxel is the
    percent change from that event's pre-onset mean (``pre`` must be > 0); with ``subtract`` too
    (data already in % signal change) the pre-onset mean is subtracted instead of dividing.
    """
    from . import _tick

    if tr <= 0:
        raise ValueError("tr must be positive")
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be >= 0")
    arr = np.asarray(data4d, dtype=float)
    if arr.ndim != 4:
        raise ValueError("data4d must be 4D (x, y, z, t)")
    n_pre, n_post = int(round(pre / tr)), int(round(post / tr))
    if percent and (pre <= 0 or n_pre < 1):
        raise ValueError("percent needs pre > 0 (at least one pre-onset frame)")
    n_time = n_pre + n_post + 1
    time = np.arange(-n_pre, n_post + 1) * tr
    nt = arr.shape[3]
    acc = np.zeros(arr.shape[:3] + (n_time,))
    m2 = np.zeros_like(acc)
    used = skipped = 0
    total = max(len(onsets), 1)
    _tick(progress, cancel, "epoch average", 0.0)
    for i, onset in enumerate(onsets):
        _tick(progress, cancel, "epoch average", i / total)
        c = int(round(float(onset) / tr))
        start = c - n_pre
        if start < 0 or start + n_time > nt:
            skipped += 1
            continue
        ep = arr[..., start:start + n_time]
        if percent:
            base = ep[..., :n_pre].mean(axis=3, keepdims=True)
            if subtract:
                ep = ep - base
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ep = np.where(base != 0, 100.0 * (ep - base) / np.where(base != 0, base, 1.0), 0.0)
        used += 1
        delta = ep - acc  # Welford: acc holds the running mean
        acc += delta / used
        m2 += delta * (ep - acc)
    out = acc if used else np.full_like(acc, np.nan)
    if used > 1:
        sem = np.sqrt(np.maximum(m2, 0.0) / (used - 1)) / np.sqrt(used)
    else:
        sem = np.full_like(acc, np.nan)
    _tick(progress, cancel, "epoch average", 1.0)
    return {"data": out, "sem": sem, "time": time, "n_events": used, "n_skipped": skipped, "tr": float(tr)}


def region_epoch_average(series_4d, region_mask_or_labels, onsets, tr, *, pre, post, percent=False, subtract=False):
    """Event-locked average of region-mean signals with the SEM across EVENTS.

    ``region_mask_or_labels`` is a 3D bool mask (one region, key 1) or an integer label volume
    (one region per non-zero label). The region mean is taken per frame, windows are cut per
    event, and SEM = SD across events / sqrt(n) of that region-mean signal (NaN below 2 events).
    Returns {label: {"time", "mean", "sem", "n_events", "epochs"}}; ``percent`` gives percent
    change from each event's pre-onset mean (needs pre > 0).
    """
    if tr <= 0:
        raise ValueError("tr must be positive")
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be >= 0")
    arr = np.asarray(series_4d, dtype=float)
    if arr.ndim != 4:
        raise ValueError("series_4d must be 4D (x, y, z, t)")
    reg = np.asarray(region_mask_or_labels)
    if reg.shape != arr.shape[:3]:
        raise ValueError("region volume must match the first three axes")
    labels = reg.astype(np.int64)
    n_pre, n_post = int(round(pre / tr)), int(round(post / tr))
    if percent and n_pre < 1:
        raise ValueError("percent needs pre > 0 (at least one pre-onset frame)")
    n_time = n_pre + n_post + 1
    time = np.arange(-n_pre, n_post + 1) * tr
    nt = arr.shape[3]
    out = {}
    for lab in np.unique(labels):
        if lab == 0:
            continue
        sig = arr[labels == lab].mean(axis=0)
        eps = []
        for onset in onsets:
            start = int(round(float(onset) / tr)) - n_pre
            if start < 0 or start + n_time > nt:
                continue
            ep = sig[start:start + n_time].copy()
            if percent:
                base = ep[:n_pre].mean()
                if subtract:
                    ep = ep - base
                else:
                    ep = 100.0 * (ep - base) / base if base != 0 else np.zeros_like(ep)
            eps.append(ep)
        n = len(eps)
        epochs = np.stack(eps) if n else np.empty((0, n_time))
        mean = epochs.mean(axis=0) if n else np.full(n_time, np.nan)
        sem = epochs.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(n_time, np.nan)
        out[int(lab)] = {"time": time, "mean": mean, "sem": sem, "n_events": n, "epochs": epochs}
    return out


def single_block_events(pre: float, duration: float, trial_type: str = "block") -> list:
    """Events table with one block at onset ``pre`` (s into the averaged series)."""
    return [{"onset": float(pre), "duration": float(duration), "trial_type": trial_type}]
