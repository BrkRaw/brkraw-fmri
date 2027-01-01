"""Event-locked epoch averaging and block averaging (numpy only).

Frame ``i`` is sampled at time ``i * tr``. In the functions other than
:func:`peri_event`, an onset maps to the nearest frame and epochs that do not fit
inside the series are dropped. Only the older viewer tab (``viewer.py``) still uses them; they
go with it.

:func:`peri_event` is the peri-event average of the window and of the command line. It differs
from the other functions here:

- it interpolates linearly in time, so an onset off the volume grid is not rounded,
  and the output step may differ from the TR;
- time is the last axis of every input, (n,), (curves, n) or (x, y, z, n), where
  :func:`epoch_average` and :func:`window_average` take (t, n_series);
- the baseline is all output times before the onset, as percent change, z score or difference
  (:func:`epoch_average` subtracts the mean of a chosen window), and a zero or
  unusable baseline gives NaN (:func:`image_epoch_average` and
  :func:`region_epoch_average` give 0);
- censored volumes are given as ``censored`` (True = do not use), and every event left out is
  counted with its reason.

The other averages take ``keep`` (boolean, one per volume, True = used). A left-out volume is
no sample of its event: it enters neither the mean, the SEM nor the baseline, it is NaN in
``epochs``, and a time without a sample is NaN. An event without a kept volume, or without a
kept baseline volume where a baseline is used, is left out. ``keep`` None or all True leaves
out nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .preprocess import used_volumes
from .timing import SLACK, first_volume, volume_of, whole_steps

__all__ = ["epoch_average", "block_average", "condition_averages", "window_average",
           "image_epoch_average", "single_block_events", "region_epoch_average",
           "peri_event", "PeriEventResult", "ConditionAverage"]

Baseline = Optional[Tuple[Optional[float], Optional[float]]]


def _kept_statistics(epochs: np.ndarray, kept: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and SEM of ``epochs`` (events, times[, series]) over the samples of ``kept``
    (events, times). NaN without a sample; the SEM is NaN below 2."""
    have = kept.reshape(kept.shape + (1,) * (epochs.ndim - 2))
    count = have.sum(axis=0)
    some = np.maximum(count, 1)
    mean = np.where(count > 0, np.where(have, epochs, 0.0).sum(axis=0) / some, np.nan)
    dev = np.where(have, epochs - mean, 0.0)
    spread = np.sqrt((dev ** 2).sum(axis=0) / np.maximum(count - 1, 1)) / np.sqrt(some)
    return mean, np.where(count > 1, spread, np.nan)


def _summarise(
    ts: np.ndarray, onsets: Sequence[float], tr: float, n_pre: int, n_post: int, baseline: Baseline,
    keep: Any = None,
) -> Dict[str, Any]:
    if tr <= 0:
        raise ValueError("tr must be positive")
    arr = np.asarray(ts, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("ts must be (t,) or (t, n)")
    nt = arr.shape[0]
    time = np.arange(-n_pre, n_post + 1) * tr
    used = used_volumes(keep, nt, "epoch_average")
    sel = np.zeros(len(time), dtype=bool)
    if baseline is not None:
        lo = -np.inf if baseline[0] is None else baseline[0]
        hi = np.inf if baseline[1] is None else baseline[1]
        sel = (time >= lo - 1e-9) & ((time <= hi + 1e-9) if hi != 0 else (time < -1e-9))
    eps, kept = [], []
    for onset in onsets:
        c = int(round(float(onset) / tr))
        if c - n_pre < 0 or c + n_post >= nt:
            continue
        ep = arr[c - n_pre : c + n_post + 1]
        if used is not None:
            have = used[c - n_pre : c + n_post + 1]
            if not have.any() or (sel.any() and not have[sel].any()):
                continue
            ep = ep.copy()
            ep[~have] = np.nan
            if sel.any():
                ep -= ep[sel & have].mean(axis=0)
            kept.append(have)
        eps.append(ep)
    shape = (0, len(time)) + arr.shape[1:]
    epochs = np.stack(eps) if eps else np.empty(shape)
    if used is None and sel.any() and len(eps):
        epochs = epochs - epochs[:, sel].mean(axis=1, keepdims=True)
    n = epochs.shape[0]
    if used is not None:
        mean, sem = _kept_statistics(epochs, np.array(kept, dtype=bool).reshape(n, len(time)))
    elif n:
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
    keep: Any = None,
) -> Dict[str, Any]:
    """Average windows [-pre, +post] s around ``onsets`` (s) of ``ts`` ((t,) or (t, n)).

    ``baseline`` is an [start, end] window (inclusive; an end of 0 stops before the onset frame) in seconds relative to the onset
    (None = window edge) whose mean is subtracted per epoch (no frames in it: nothing is subtracted); ``None`` disables it.
    Returns ``time``, ``mean``, ``sem`` (across epochs), ``epochs`` (n_epochs, n_time[, n]).
    ``keep``: see the module docstring.
    """
    if tr <= 0:
        raise ValueError("tr must be positive")
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be >= 0")
    return _summarise(ts, onsets, tr, int(round(pre / tr)), int(round(post / tr)), baseline, keep)


def block_average(
    ts: np.ndarray,
    onsets: Sequence[float],
    tr: float,
    *,
    block_duration: float,
    recovery: float,
    pre: float = 0.0,
    baseline: Baseline = (None, 0.0),
    keep: Any = None,
) -> Dict[str, Any]:
    """Average blocks from ``-pre`` to ``block_duration + recovery`` s after each onset.

    Same return value and baseline rule as :func:`epoch_average`; with the default
    ``pre=0`` there are no baseline frames; give ``pre`` > 0 for a pre-block baseline.
    """
    if block_duration <= 0 or recovery < 0 or pre < 0:
        raise ValueError("block_duration must be > 0, recovery and pre >= 0")
    return epoch_average(
        ts, onsets, tr, pre=pre, post=block_duration + recovery, baseline=baseline, keep=keep
    )


def condition_averages(
    ts: np.ndarray, events: Sequence[Mapping[str, Any]], tr: float, *, keep: Any = None, **kw: Any
) -> Dict[str, Dict[str, Any]]:
    """Epoch average per ``trial_type`` of ``events`` (rows from paradigm.read_events).

    Keyword arguments go to :func:`epoch_average`; if ``block_duration`` is given they go
    to :func:`block_average` instead.
    """
    groups: Dict[str, list] = {}
    for r in events:
        groups.setdefault(str(r.get("trial_type", "n/a")), []).append(float(r["onset"]))
    fn = block_average if "block_duration" in kw else epoch_average
    return {c: fn(ts, o, tr, keep=keep, **kw) for c, o in groups.items()}


def window_average(
    ts: np.ndarray, events: Sequence[Mapping[str, Any]], tr: float, *, pre: float, post: float,
    keep: Any = None,
) -> Dict[str, Any]:
    """Average windows from ``onset - pre`` to ``onset + duration + post`` (s), aligned at the onset.

    ``events`` are rows with ``onset`` and ``duration`` (s); ``ts`` is (t,) or (t, n). Frame ``i``
    is at ``i * tr``. The window length follows the longest event; a shorter event is padded with
    NaN after its own end, and frames outside the series are NaN too. ``mean`` and ``sem`` use
    nanmean and the NaN-aware standard error (NaN where fewer than 2 events contribute).
    Returns ``time``, ``mean``, ``sem``, ``n`` (events used), ``epochs`` (n, n_time[, n_series]).
    A volume left out by ``keep`` is NaN in its event; an event without a sample is not used.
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
    used = used_volumes(keep, nt, "window_average")
    eps = []
    for c, d in rows:
        ep = np.full((n_time,) + arr.shape[1:], np.nan)
        for k in range(n_pre + d + n_post + 1):  # frames this event owns
            f = c - n_pre + k
            if 0 <= f < nt and (used is None or used[f]):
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
    keep: Any = None,
) -> Dict[str, Any]:
    """Voxel-wise mean over events of the windows [onset - pre, onset + post] of a 4D series.

    Returns ``data`` (x, y, z, n_time), ``time`` (s from -pre to +post), ``n_events``,
    ``n_skipped`` (windows outside the run) and ``tr``. With ``percent`` each voxel is the
    percent change from that event's pre-onset mean (``pre`` must be > 0); with ``subtract`` too
    (data already in % signal change) the pre-onset mean is subtracted instead of dividing.

    ``keep``: a left-out volume is no sample. A time without a sample is NaN, ``n_events`` counts
    the events used and ``n_skipped`` also those without a kept volume (with ``percent``: without
    a kept pre-onset volume).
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
    volumes = used_volumes(keep, nt, "image_epoch_average")
    acc = np.zeros(arr.shape[:3] + (n_time,))
    m2 = np.zeros_like(acc)
    count = np.zeros(n_time, dtype=np.int64)  # samples per output time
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
        at, n_base = slice(None), n_pre  # the output times this event has a sample of
        if volumes is not None:
            have = volumes[start:start + n_time]
            at, n_base = np.flatnonzero(have), int(have[:n_pre].sum())
            if not at.size or (percent and not n_base):
                skipped += 1
                continue
            ep = ep[..., at]
        if percent:
            base = ep[..., :n_base].mean(axis=3, keepdims=True)
            if subtract:
                ep = ep - base
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ep = np.where(base != 0, 100.0 * (ep - base) / np.where(base != 0, base, 1.0), 0.0)
        used += 1
        count[at] += 1
        delta = ep - acc[..., at]  # Welford: acc holds the running mean
        acc[..., at] += delta / count[at]
        m2[..., at] += delta * (ep - acc[..., at])
    out = acc
    out[..., count == 0] = np.nan
    sem = np.sqrt(np.maximum(m2, 0.0) / np.maximum(count - 1, 1)) / np.sqrt(np.maximum(count, 1))
    sem[..., count < 2] = np.nan
    _tick(progress, cancel, "epoch average", 1.0)
    return {"data": out, "sem": sem, "time": time, "n_events": used, "n_skipped": skipped, "tr": float(tr)}


def region_epoch_average(series_4d, region_mask_or_labels, onsets, tr, *, pre, post, percent=False, subtract=False,
                         keep=None):
    """Event-locked average of region-mean signals with the SEM across EVENTS.

    ``region_mask_or_labels`` is a 3D bool mask (one region, key 1) or an integer label volume
    (one region per non-zero label). The region mean is taken per frame, windows are cut per
    event, and SEM = SD across events / sqrt(n) of that region-mean signal (NaN below 2 events).
    Returns {label: {"time", "mean", "sem", "n_events", "epochs"}}; ``percent`` gives percent
    change from each event's pre-onset mean (needs pre > 0).

    ``keep``: a left-out volume is no sample, and ``n_events`` leaves out the events without a kept
    volume (with ``percent``: without a kept pre-onset volume).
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
    used = used_volumes(keep, nt, "region_epoch_average")
    out = {}
    for lab in np.unique(labels):
        if lab == 0:
            continue
        sig = arr[labels == lab].mean(axis=0)
        eps, kept = [], []
        for onset in onsets:
            start = int(round(float(onset) / tr)) - n_pre
            if start < 0 or start + n_time > nt:
                continue
            ep = sig[start:start + n_time].copy()
            have = np.ones(n_time, dtype=bool) if used is None else used[start:start + n_time]
            if not have.any() or (percent and not have[:n_pre].any()):
                continue
            ep[~have] = np.nan
            if percent:
                base = ep[:n_pre][have[:n_pre]].mean()
                if subtract:
                    ep = ep - base
                else:
                    ep = 100.0 * (ep - base) / base if base != 0 else np.where(have, 0.0, np.nan)
            eps.append(ep)
            kept.append(have)
        n = len(eps)
        epochs = np.stack(eps) if n else np.empty((0, n_time))
        if used is not None:
            mean, sem = _kept_statistics(epochs, np.array(kept, dtype=bool).reshape(n, n_time))
        else:
            mean = epochs.mean(axis=0) if n else np.full(n_time, np.nan)
            sem = epochs.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(n_time, np.nan)
        out[int(lab)] = {"time": time, "mean": mean, "sem": sem, "n_events": n, "epochs": epochs}
    return out


def single_block_events(pre: float, duration: float, trial_type: str = "event") -> list:
    """Events table with one block at onset ``pre`` (s into the averaged series)."""
    return [{"onset": float(pre), "duration": float(duration), "trial_type": trial_type}]


AVERAGE_KIND = "peri_event_average"
_BASELINES = ("percent", "zscore", "subtract", "none")
_REASONS = ("outside_run", "too_censored", "no_baseline")
_CHUNK_VALUES = 1 << 15  # output times x series worked at once: the buffers of one event fit the cache


class _AverageArray(np.ndarray):
    """An array that holds an average, so that :func:`peri_event` can refuse it."""

    kind = AVERAGE_KIND


@dataclass(frozen=True)
class ConditionAverage:
    """The average of one condition; the last axis of every array is time.

    ``mean``, ``sd`` (ddof 1), ``sem`` and ``n`` (events that have a value) are per
    series and output time. ``n_events`` is the number of events used and ``left_out``
    counts the others by reason. ``events`` holds the single events, (n_events, time)
    or (n_events, curves, time), in the order of ``onsets``; it is None for 4D data.
    """

    mean: np.ndarray
    sd: np.ndarray
    sem: np.ndarray
    n: np.ndarray
    n_events: int
    onsets: Tuple[float, ...]
    left_out: Dict[str, int]
    events: Optional[np.ndarray] = None
    kind: str = AVERAGE_KIND


@dataclass(frozen=True)
class PeriEventResult:
    """What :func:`peri_event` returns: an average, not the time series of a run.

    ``time`` is in s from the onset: the whole multiples of ``step``, moved by the ``offset``
    asked for, from ``-pre`` to ``post``; ``conditions`` maps each condition to its
    :class:`ConditionAverage`; ``left_out`` lists every event left out as
    ``{"condition", "onset", "reason"}``. ``no_value`` says how many used events of each condition
    have no value at the last time before the onset, because they lie between two volumes; None
    where that cannot be (``offset`` 0 or another step than one TR).
    """

    time: np.ndarray
    conditions: Dict[str, ConditionAverage]
    left_out: Tuple[Dict[str, Any], ...]
    tr: float
    step: float
    pre: float
    post: float
    baseline: str
    max_censored: float
    data_shape: Tuple[int, ...]
    n_censored_volumes: int
    no_value: Optional[Dict[str, Any]] = None
    kind: str = AVERAGE_KIND

    def record(self) -> Dict[str, Any]:
        """Plain JSON data: the settings, the counts and the reasons."""
        out = {
            "kind": self.kind,
            "settings": {
                "tr_s": self.tr,
                "step_s": self.step,
                "pre_s": self.pre,
                "post_s": self.post,
                "n_times": int(len(self.time)),
                "times_s": [float(t) for t in self.time],
                "baseline": self.baseline,
                "max_censored": self.max_censored,
                "data_shape": list(self.data_shape),
                "censored_volumes": self.n_censored_volumes,
                "conditions": list(self.conditions),
            },
            "counts": {
                name: {
                    "events": c.n_events + sum(c.left_out.values()),
                    "used": c.n_events,
                    "left_out": dict(c.left_out),
                }
                for name, c in self.conditions.items()
            },
            "left_out": [dict(row) for row in self.left_out],
        }
        if self.no_value is not None:
            out["no_value"] = dict(self.no_value, events=dict(self.no_value["events"]))
        return out


@dataclass(frozen=True)
class _Window:
    """Where one kept event is read: volumes ``i0``/``i1``, weight ``w`` of ``i1``."""

    onset: float
    i0: np.ndarray
    i1: np.ndarray
    w: np.ndarray
    bad: np.ndarray  # output times without a value: they need a censored volume, or are ``late``
    late: np.ndarray  # times before the onset that need a volume at or after it


def _seconds(value: Any, name: str, positive: bool = False) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0 or (positive and number == 0):
        need = "above 0" if positive else "0 or more"
        raise ValueError("%s must be finite and %s, got %r" % (name, need, value))
    return number


def _output_times(pre: float, post: float, step: float, offset: float = 0.0) -> np.ndarray:
    """``offset`` and the times whole steps from it, from ``-pre`` to ``post``; ``offset`` (0: the
    onset) is always there, and with ``pre`` above 0 at least one time before the onset.

    Counted from the onset, so that with the step of one TR no time before the onset is read from
    a volume after it, wherever the onset lies between the volumes.
    """
    before = max(whole_steps(pre + offset, step), 1) if pre > 0 else 0
    after = max(whole_steps(post - offset, step), 0)
    time = step * np.arange(-before, after + 1) + offset
    # the ends exactly, also when the step is not exact in floating point
    if before and np.isclose(time[0], -pre, rtol=1e-9, atol=0):
        time[0] = -pre
    if after and np.isclose(time[-1], post, rtol=1e-9, atol=0):
        time[-1] = post
    return time


def _plan_event(
    onset: float, time: np.ndarray, step: float, tr: float,
    censored: np.ndarray, max_censored: float, need_baseline: bool,
) -> Tuple[Optional[_Window], Optional[str]]:
    """The window of one event, or the reason why it is left out.

    Which volumes it takes is said by :func:`brkraw_fmri.timing.first_volume`. With a step of one TR
    the output times are counted in volumes from the place of the onset, so that they all lie the
    same way between two volumes. A time before the onset that lies between two volumes, the later
    one of them not before the onset, has no value, like a time that needs a censored volume.
    """
    nt = censored.size
    counted = abs(step - tr) <= SLACK
    first = np.count_nonzero(time < 0)  # the number of the first time at or after the onset
    places = np.full(time.size, onset + time[first]) if counted else onset + time
    frames = np.arange(nt + 1) * tr
    i0 = volume_of(places, frames)
    between = first_volume(places, frames) > i0
    w = np.where(between, np.clip(places / tr - i0, 0.0, 1.0), 0.0)
    if counted:
        i0 = i0 + np.arange(time.size) - first
    i1 = i0 + between  # the volume after, where the time lies between two
    late = np.zeros(time.size, dtype=bool)
    if counted:
        late = between & (time < 0) & (i1 >= first_volume(onset, frames))
        i1 = np.where(late, i0, i1)
    if i0[0] < 0 or i1[-1] > nt - 1:
        return None, "outside_run"
    bad = censored[i0] | censored[i1] | late
    inside = censored[i1[0] : i0[-1] + 1]
    if not inside.size:  # a window between two volumes: judge the volumes it reads
        inside = censored[np.union1d(i0, i1)]
    if inside.mean() > max_censored + 1e-12:
        return None, "too_censored"
    if need_baseline and not np.any((time < 0) & ~bad):
        return None, "no_baseline"
    return _Window(onset, i0, i1, w, bad, late), None


def _rows(index: np.ndarray) -> Any:
    """``index`` as a slice when it counts up by one (a view, no gathering), else unchanged."""
    if index.size and np.array_equal(index, np.arange(index[0], index[0] + index.size)):
        return slice(int(index[0]), int(index[0]) + index.size)
    return index


def _event_values(
    src: np.ndarray, read: Tuple[Any, Any, Any], win: _Window, baseline: str,
    out: np.ndarray, spare: np.ndarray,
) -> None:
    """Write one event of ``src`` (volumes, series) into ``out`` (output times, series).

    ``read`` holds the rows of ``src`` before and after each output time (the second is
    None when every time is on a volume) and the output times of the baseline. ``spare``
    has the shape of ``out``. A value that is not usable is left not finite (NaN or inf).
    """
    before, after, sel = read
    if after is None:
        out[...] = src[before]
    else:
        spare[...] = src[before]
        out[...] = src[after]
        out -= spare
        out *= win.w[:, np.newaxis]
        out += spare
    out[win.bad] = np.nan
    if baseline == "none":
        return
    base = out[sel]  # a view of ``out`` for a slice, a copy otherwise
    count = base.shape[0]
    mean = np.add.reduce(base, axis=0)
    mean /= count
    if baseline == "percent":
        out -= mean
        usable = np.isfinite(mean) & (mean != 0)
        out *= np.where(usable, 100.0 / mean, np.nan)
    elif baseline == "subtract":
        out -= mean
    elif count > 1:
        # rounding leaves a tiny sd on a constant baseline: that is 0
        floor = 1e-12 * np.maximum(base.max(axis=0), -base.min(axis=0))
        out -= mean
        deviation = out[sel]
        sd = np.sqrt(np.einsum("ij,ij->j", deviation, deviation) / (count - 1))
        usable = np.isfinite(mean) & np.isfinite(sd) & (sd > floor)
        out /= np.where(usable, sd, np.nan)
    else:
        out[...] = np.nan


def _statistics(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, sd (ddof 1) and n over the first axis of ``values``, which is overwritten.

    A value that is not finite is left aside. The deviations are taken from one of the
    values first, so that equal events give an sd of exactly 0.
    """
    have = np.isfinite(values)
    gap = ~have
    n = have.sum(axis=0, dtype=np.int32)
    first = values[0].copy()
    missing = gap[0].copy()
    first[missing] = 0.0
    for one, has in zip(values[1:], have[1:]):  # the first value that there is
        found = missing & has
        np.copyto(first, one, where=found)
        missing &= ~found
    values -= first
    np.copyto(values, 0.0, where=gap)
    total = values.sum(axis=0)
    total /= np.maximum(n, 1)
    mean = first + total
    values -= total
    np.copyto(values, 0.0, where=gap)
    values *= values
    sd = np.sqrt(values.sum(axis=0) / np.maximum(n - 1, 1))
    mean[n == 0] = np.nan
    sd[n < 2] = np.nan
    return mean, sd, n


def _chunks(arr: np.ndarray, size: int) -> Iterator[Tuple[Any, np.ndarray]]:
    """The series of ``arr`` (series axes, then time), ``size`` series at a time.

    Yields ``(where, src)``: ``src`` is (volumes, series), a view where the memory layout
    allows, and ``where`` the places of its series in the series axes flattened in C
    order. The series are taken in the order they have in memory, and ``arr`` is never
    copied as a whole.
    """
    space = arr.shape[:-1]
    total = int(np.prod(space))
    contiguous = arr.flags.c_contiguous
    fortran = arr.flags.f_contiguous and not contiguous
    if fortran:
        flat = arr.T.reshape(arr.shape[-1], total)
    elif contiguous:
        flat = arr.reshape(total, arr.shape[-1])
    for start in range(0, total, size):
        stop = min(start + size, total)
        where: Any = slice(start, stop)
        if fortran:
            where = np.ravel_multi_index(np.unravel_index(np.arange(start, stop), space, order="F"), space)
            src = flat[:, start:stop]
        elif contiguous:
            src = flat[start:stop].T
        else:
            src = arr[np.unravel_index(np.arange(start, stop), space) + (slice(None),)].T
        yield where, src


def _has_values(raw: np.ndarray, baseline: str) -> np.ndarray:
    """Per series of ``raw`` (volumes, series): False when no event can have a value.

    That is so without a finite sample, for "percent" also when every finite sample is 0,
    and for "zscore" when the finite samples are all equal.
    """
    finite = np.isfinite(raw)
    if baseline == "percent":
        return (finite & (raw != 0)).any(axis=0)
    if baseline == "zscore":
        values = raw.astype(float)
        return np.where(finite, values, -np.inf).max(axis=0) > np.where(finite, values, np.inf).min(axis=0)
    return finite.any(axis=0)


def _average(
    arr: np.ndarray, windows: Sequence[_Window], time: np.ndarray, baseline: str, keep: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Mean, sd, sem, n (and with ``keep`` the events) over ``windows`` of ``arr``.

    The series are worked in chunks, so the memory needed besides the returned arrays
    stays near that of one chunk. One event of a chunk is held at a time: the sums of the
    deviations from the first value, and of their squares, give mean and sd. A censored
    time, or an event that can have no z score, is left out of the sums for all series alike. Series with any other value that
    is not finite are worked again, with all their events at once.
    """
    arr = np.asarray(arr)
    total = int(np.prod(arr.shape[:-1]))
    shape = arr.shape[:-1] + (time.size,)
    mean = np.full(shape, np.nan)
    sd = np.full(shape, np.nan)
    sem = np.full(shape, np.nan)
    n = np.zeros(shape, dtype=np.int32)
    events = np.full((len(windows),) + shape, np.nan) if keep else None
    if not windows:
        return mean, sd, sem, n, events
    flat = [a.reshape(total, time.size) for a in (mean, sd, sem, n)]
    volumes = np.unique(np.concatenate([i for w in windows for i in (w.i0, w.i1)]))
    reads = [
        (_rows(w.i0), _rows(w.i1) if w.w.any() else None, _rows(np.flatnonzero((time < 0) & ~w.bad)))
        for w in windows
    ]
    # times without a value in any series: censored, or a z score on fewer than 2 baseline times
    skips = [
        np.ones_like(w.bad) if baseline == "zscore" and np.count_nonzero((time < 0) & ~w.bad) < 2 else w.bad
        for w in windows
    ]
    count = sum((~skip).astype(np.int32) for skip in skips)  # events per output time
    some = np.maximum(count, 1)[:, np.newaxis]
    less = np.maximum(count - 1, 1)[:, np.newaxis]
    size = max(1, _CHUNK_VALUES // time.size)
    buffers = np.empty((5, time.size, min(size, total)))
    for where, src in _chunks(arr, size):
        out, spare, first, s1, s2 = buffers[:, :, : src.shape[1]]
        first[...] = 0.0
        s1[...] = 0.0
        s2[...] = 0.0
        found = np.zeros(time.size, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for k, (win, read, skip) in enumerate(zip(windows, reads, skips)):
                _event_values(src, read, win, baseline, out, spare)
                if events is not None:
                    one = out.T.copy()
                    one[~np.isfinite(one)] = np.nan
                    events[k].reshape(total, time.size)[where] = one
                new = ~(found | skip)
                if new.any():
                    first[new] = out[new]
                    found |= new
                out -= first
                out[skip] = 0.0
                s1 += out
                out *= out
                s2 += out
            broken = np.flatnonzero(~np.isfinite(s1).all(axis=0))
            m = s1 / some
            m += first
            s1 *= s1
            s1 /= some
            s2 -= s1
            np.maximum(s2, 0.0, out=s2)
            s2 /= less
            s = np.sqrt(s2, out=s2)
            m[count == 0] = np.nan
            s[count < 2] = np.nan
            have = np.empty(m.shape, dtype=np.int32)
            have[...] = count[:, np.newaxis]
            if broken.size:
                alive = _has_values(src[np.ix_(volumes, broken)], baseline)
                dead, live = broken[~alive], broken[alive]
                m[:, dead] = np.nan
                s[:, dead] = np.nan
                have[:, dead] = 0
                if live.size:
                    values = np.empty((len(windows), time.size, live.size))
                    part = src[:, live]
                    for win, read, one in zip(windows, reads, values):
                        _event_values(part, read, win, baseline, one, spare[:, : live.size])
                    m[:, live], s[:, live], have[:, live] = _statistics(values)
        for target, value in zip(flat, (m, s, s / np.sqrt(np.maximum(have, 1)), have)):
            target[where] = value.T
    return mean, sd, sem, n, events


def peri_event(
    data: Any,
    tr: float,
    events: Iterable[Mapping[str, Any]],
    pre: float,
    post: float,
    step: Optional[float] = None,
    baseline: str = "percent",
    censored: Optional[Any] = None,
    max_censored: float = 0.2,
    conditions: Optional[Sequence[str]] = None,
    offset: float = 0.0,
) -> PeriEventResult:
    """Average of ``data`` around the events of each condition.

    ``data`` is (n,), (curves, n) or (x, y, z, n) with volume ``i`` at ``i * tr`` s; it is
    not changed. ``events`` are rows with ``onset`` (s) and ``trial_type`` (as from
    paradigm.read_events; ``duration`` is not used). ``conditions`` picks and orders the
    trial types (None: all, in the order of the events).

    The output times are the whole multiples of ``step`` (None: ``tr``) from the onset that
    lie from ``-pre`` to ``post``, the onset itself included, and with
    ``pre`` > 0 at least one before the onset. The result and its record name them. ``offset`` (s,
    0 or more and below ``step``) moves them all, so that the first one after the onset lies there:
    with the time of a volume from its start, an event at the start of a volume is read from the
    volumes themselves, each at its own time.
    The value at ``onset + u`` is interpolated linearly between the two volumes around it. With
    a step of one TR no value before the onset comes from a volume after it: where a time before
    the onset needs that volume, the event has no value (NaN) there, and the record counts these
    events under ``no_value``. A shorter step does mix the two volumes around the onset when it
    lies between them.
    ``baseline`` uses the output times ``u < 0`` of each event: "percent" is
    ``100 (v - b) / b`` and "zscore" ``(v - b) / sd`` (ddof 1), with ``b`` the baseline
    mean. A ``b`` (percent) or ``sd`` (zscore) that is 0, or a ``b`` or ``sd`` that is
    not finite, gives NaN for that event and series. "subtract" is ``v - b``, in the unit of the
    data. All three need ``pre`` > 0. "none" leaves the values as they are.

    ``censored`` is a bool array of n volumes (True: do not use). An event is left out,
    for the first of these that holds: its window, from the first to the last output time, leaves
    the run (``outside_run``); more than ``max_censored`` of the volumes in the window
    are censored (``too_censored``); with a baseline, no baseline time has a value, as each needs
    a censored volume or one after the onset (``no_baseline``). In a kept window, an output time
    that needs a censored volume is NaN.

    Whether a time lies on a volume, before or after it is said by
    :func:`brkraw_fmri.timing.first_volume`.

    A condition with no event left has NaN values and ``n_events`` 0; ValueError when no
    condition has one. ValueError too for data that is a result of this function.
    """
    if getattr(data, "kind", None) == AVERAGE_KIND:
        raise ValueError("the data is already a peri-event average, not the series of a run")
    arr = np.asanyarray(data)
    if arr.ndim not in (1, 2, 4):
        raise ValueError("data must be (n,), (curves, n) or (x, y, z, n), got shape %r" % (arr.shape,))
    nt = arr.shape[-1]
    if nt < 1:
        raise ValueError("data has no volumes")
    tr = _seconds(tr, "tr", positive=True)
    pre = _seconds(pre, "pre")
    post = _seconds(post, "post")
    step = tr if step is None else _seconds(step, "step", positive=True)
    if baseline not in _BASELINES:
        raise ValueError("baseline must be one of %s, got %r" % (", ".join(_BASELINES), baseline))
    if baseline != "none" and pre == 0:
        raise ValueError("baseline %r needs pre > 0" % baseline)
    max_censored = float(max_censored)
    if not 0 <= max_censored <= 1:
        raise ValueError("max_censored must be from 0 to 1, got %r" % max_censored)
    if censored is None:
        bad = np.zeros(nt, dtype=bool)
    else:
        bad = np.asarray(censored)
        if bad.dtype != bool or bad.shape != (nt,):
            raise ValueError("censored must be a bool array of the %d volumes" % nt)

    offset = _seconds(offset, "offset")
    if offset >= step:
        raise ValueError("offset must be below the step of %g s, got %r" % (step, offset))

    time = _output_times(pre, post, step, offset)

    rows = []
    for event in events:
        onset = float(event["onset"])
        if not np.isfinite(onset):
            raise ValueError("every onset must be finite, got %r" % (event["onset"],))
        rows.append((str(event.get("trial_type", "n/a")), onset))
    present = list(dict.fromkeys(name for name, _ in rows))
    if conditions is None:
        names = present
    else:
        if isinstance(conditions, str):
            raise ValueError("conditions must be a list of names, not one string")
        names = list(dict.fromkeys(str(c) for c in conditions))
        unknown = [c for c in names if c not in present]
        if unknown:
            raise ValueError("no events of the condition(s) %s" % ", ".join(map(repr, unknown)))

    plan: Dict[str, Tuple[List[_Window], Dict[str, int]]] = {
        c: ([], dict.fromkeys(_REASONS, 0)) for c in names
    }
    unused: List[Dict[str, Any]] = []
    for name, onset in rows:
        if name not in plan:
            continue
        win, reason = _plan_event(onset, time, step, tr, bad, max_censored, baseline != "none")
        if win is not None:
            plan[name][0].append(win)
        else:
            plan[name][1][reason] += 1
            unused.append({"condition": name, "onset": onset, "reason": reason})
    if not any(windows for windows, _ in plan.values()):
        total = ", ".join("%s=%d" % (r, sum(counts[r] for _, counts in plan.values())) for r in _REASONS)
        raise ValueError("no event left: %d event(s), left out %s" % (len(unused), total))

    single = arr.ndim == 1
    series = arr[np.newaxis] if single else arr
    out: Dict[str, ConditionAverage] = {}
    for name, (windows, counts) in plan.items():
        mean, sd, sem, n, epochs = _average(series, windows, time, baseline, keep=arr.ndim < 4)
        if single:
            mean, sd, sem, n = mean[0], sd[0], sem[0], n[0]
            epochs = epochs[:, 0]
        out[name] = ConditionAverage(
            mean=mean.view(_AverageArray),
            sd=sd.view(_AverageArray),
            sem=sem.view(_AverageArray),
            n=n,
            n_events=len(windows),
            onsets=tuple(w.onset for w in windows),
            left_out=counts,
            events=None if epochs is None else epochs.view(_AverageArray),
        )
    no_value = None
    if offset > SLACK and abs(step - tr) <= SLACK and time[0] < 0:
        no_value = {
            "time_s": float(time[time < 0][-1]),
            "why": "the event lies between two volumes, and this time needs the later one",
            "events": {name: sum(bool(w.late.any()) for w in windows)
                       for name, (windows, _counts) in plan.items()}}
    return PeriEventResult(
        time=time, conditions=out, left_out=tuple(unused), tr=tr, step=step, pre=pre, post=post,
        baseline=baseline, max_censored=max_censored, data_shape=tuple(int(v) for v in arr.shape),
        n_censored_volumes=int(bad.sum()), no_value=no_value,
    )
