"""Items of the quality check for task scans (design 5.9).

``regressors`` maps a condition name to its regressor after convolution, one value per
volume (FIR: an array (volumes, bins)).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from . import levels
from .common import _PARAMS, Item, _curve, _kept, _pearson

SLACK = 0.0015  # s: people write onset and duration to the millisecond, so a sum is up to 1 ms off


def first_volume(time: Any, frame_times: Any) -> Any:
    """The number of the first volume at or after ``time`` (s, one or several); the count of
    ``frame_times`` (s, rising) when there is none. A time up to ``SLACK`` beside a volume is on
    it. No time is rounded."""
    return np.searchsorted(frame_times, np.asarray(time, dtype=float) - SLACK)


def volume_of(time: Any, frame_times: Any) -> Any:
    """The number of the last volume at or before ``time``, -1 when there is none. It is that of
    :func:`first_volume` for a time on a volume."""
    return first_volume(np.asarray(time, dtype=float) + 2 * SLACK, frame_times) - 1


def volumes_held(onset: float, duration: float, frame_times: Any, tr: float) -> Tuple[int, int]:
    """``(first, end)``: an event holds the volumes from ``first`` up to, not including, ``end``.

    An event that holds no frame time, whatever its duration, holds the one volume in whose span it
    begins (-1: before the first; the count of ``frame_times``: after the last). A span is one
    ``tr`` long and begins at the frame time minus the time of a frame within its volume, which is the
    first frame time modulo ``tr``."""
    first, end = (int(k) for k in first_volume([onset, onset + duration], frame_times))
    if first == end:
        reference = frame_times[0] % tr
        if tr - reference < 1e-6:  # a whole number of TR, less the rounding
            reference = 0.0
        begins = np.append(frame_times, frame_times[-1] + tr) - reference
        first = int(volume_of(onset, begins))
        end = first + 1
    return first, end


def event_in_run(event: Mapping[str, Any], tr: float, left_out: int, n: Optional[int] = None,
                 reference: float = 0.0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(event, None)`` with the onset from the first kept volume, for an event that counts in a
    run of ``n`` volumes (None: without an end) kept after ``left_out`` others; else ``(None, the
    reason)``. ``reference`` (s) is the time of a frame within its volume. An event that begins
    before the first kept volume keeps its remaining part (the model of a smooth response takes such
    an event whole, at its true time). The run ends one TR after its last volume begins."""
    volumes = np.arange(left_out + (n or 1)) * tr
    start, onset, out = float(volumes[left_out]), float(event["onset"]), dict(event)
    if n is not None and volume_of(onset, [(left_out + n) * tr]) == 0:
        return None, "starts at or after the end of the run"
    if onset < start:
        raw = event.get("duration", 0.0)
        end = onset + (0.0 if raw in (None, "", "n/a") else float(raw))
        if volumes_held(onset, end - onset, volumes + reference, tr)[1] <= left_out:
            return None, "over before the first kept volume"
        onset, out["duration"] = start, max(end - start, 0.0)
    out["onset"] = onset - start
    return out, None


def stimulus_timing(events: Iterable[Mapping[str, Any]], tr: float, n: int,
                    left_out: int = 0, reference: float = 0.0) -> Item:
    """Events kept and dropped by the rule of design 5.1.

    Onsets count from the first volume of the scan; ``n`` is the number of volumes after
    leaving out ``left_out``; ``reference`` (s) is the time of a volume from its start
    (:func:`brkraw_fmri.timing.volume_time`). An event that is over before the first kept volume, or starts at or after the
    end of the run, is dropped, by the rule of the boxcar, the FIR and the average
    (:func:`event_in_run`).
    """
    if not tr > 0:
        raise ValueError("TR must be above 0 s")
    if n < 1 or left_out < 0:
        raise ValueError("n must be 1 or more and left_out 0 or more")
    end, start = n * float(tr), left_out * float(tr)
    rows, dropped = [], []
    for event in events or []:
        raw = event.get("duration", 0.0)
        duration = 0.0 if raw in (None, "", "n/a") else float(raw)
        given = float(event["onset"])
        onset = given - start
        name = str(event.get("trial_type", "stim"))
        moved = None
        if not np.isfinite(onset) or not np.isfinite(duration):
            why = "onset or duration is not a number"
        else:
            moved, why = event_in_run({"onset": given, "duration": duration}, float(tr), left_out, n,
                                      float(reference))
        if moved is None:
            dropped.append({"trial_type": name, "onset": onset, "duration": duration, "why": why})
            continue
        rows.append({"trial_type": name, **moved})
    item = Item("stimulus_timing", "Stimulus timing",
                {"kept": len(rows), "dropped": len(dropped), "run_length": end,
                 "events": rows, "dropped_events": dropped},
                "counts, s", levels.NONE, "no event dropped",
                "logical: events missing or outside the run", sources=["ED"])
    if not rows and not dropped:
        item.level, item.reason = levels.SEVERE, "there are no events"
    elif dropped:
        item.level = levels.SEVERE
        item.reason = "%d event(s) lie outside the run" % len(dropped)
    return item


def activation_map(stat, threshold: float, *, p: Any = None, correction: str = "none",
                   min_cluster: Any = None, unit: str = "z", two_sided: bool = True) -> Item:
    """The activation map with the threshold it was drawn with, kept for the report.

    ``threshold`` is on the scale of ``stat``, ``p`` the voxel p value behind it, ``correction``
    its name and ``min_cluster`` the smallest cluster kept (voxels). Not ``two_sided``: only values
    above the threshold are drawn, none below its negative.
    """
    value = {"map": np.asarray(stat), "threshold": float(threshold),
             "p": None if p is None else float(p), "correction": str(correction),
             "min_cluster_voxels": None if min_cluster is None else int(min_cluster)}
    note = "drawn at %s > %.4g, correction: %s" % (
        "|%s|" % unit if two_sided else unit, value["threshold"], value["correction"])
    return Item("activation_map", "Activation map", value, unit, notes=[note])


def _regressors(regressors: Mapping[str, Any]) -> dict:
    """name -> (volumes, columns), all of one length."""
    out = {}
    for name, values in regressors.items():
        x = np.asarray(values, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("the regressor of %r must hold one number per volume" % name)
        out[str(name)] = x
    if len({x.shape[0] for x in out.values()}) > 1:
        raise ValueError("the regressors have different lengths")
    return out


def motion_with_stimulus(fd, params, regressors: Mapping[str, Any], keep=None) -> Item:
    """Pearson r of FD and of each motion parameter with each regressor, on the kept volumes.

    FD starts at volume 1. A pair with a constant series is not computed.
    """
    item = Item("motion_with_stimulus", "Motion with stimulus", unit="Pearson r",
                sources=["Di2023"], notes=["comparison (human, Di2023): r of 0.3"])
    reg = _regressors(regressors)
    if params is None or fd is None:
        item.reason = "not computed: there are no motion parameters"
        return item
    if not reg:
        item.reason = "not computed: there is no task regressor"
        return item
    n = next(iter(reg.values())).shape[0]
    fd = _curve(fd, "fd", n)
    p = np.asarray(params, dtype=float)
    if p.shape != (n, 6):
        raise ValueError("motion parameters must be (%d, 6)" % n)
    use = _kept(keep, n)
    later = use.copy()
    later[:1] = False
    series = [("fd", fd, later)] + [(name, p[:, i], use) for i, name in enumerate(_PARAMS)]
    rows = []
    for condition, x in reg.items():
        for column in range(x.shape[1]):
            for name, values, frames in series:
                rows.append({"condition": condition, "bin": column, "motion": name,
                             "r": _pearson(values[frames], x[frames, column])})
    found = [abs(row["r"]) for row in rows if np.isfinite(row["r"])]
    if len(found) < len(rows):
        item.notes.append("%d pair(s) not computed: a series is constant or missing"
                          % (len(rows) - len(found)))
    if not found:
        item.reason = "not computed: every motion series or every regressor is constant"
        return item
    item.value = {"pairs": rows, "largest_abs_r": max(found)}
    return item


def volumes_lost(regressors: Mapping[str, Any], keep) -> Item:
    """Censored share of the volumes of each condition.

    The volumes of a condition are those where its regressor (any bin) exceeds 10 percent of
    its maximum (own proposal).
    """
    item = Item("volumes_lost", "Volumes lost per condition", unit="percent",
                sources=["T24", "own"], notes=["limit to be measured"])
    reg = _regressors(regressors)
    if not reg:
        item.level = levels.SEVERE
        item.reason = "not computed: there is no task condition"
        return item
    use = _kept(keep, next(iter(reg.values())).shape[0])
    rows, empty = [], []
    for condition, x in reg.items():
        top = x.max(axis=0)
        inside = ((x > 0.1 * top) & (top > 0)).any(axis=1)
        total = int(inside.sum())
        lost = int((inside & ~use).sum())
        if not total:
            empty.append(condition)
        rows.append({"condition": condition, "volumes": total, "censored": lost,
                     "percent": 100.0 * lost / total if total else float("nan")})
    item.value = rows
    if empty:
        item.level = levels.SEVERE
        item.reason = "not computed for %s: no volume shows a response to it" % ", ".join(empty)
    return item


def regressor_overlap(regressors: Mapping[str, Any], keep=None) -> Item:
    """abs(r) between the regressors of each pair of conditions on the kept volumes.

    With bins (FIR) the largest abs(r) over the bin pairs. A regressor of zeros is refused.
    """
    reg = _regressors(regressors)
    for name, x in reg.items():
        if not np.abs(x).max(axis=0).all():
            raise ValueError("the regressor of %r is zero everywhere: no event of it reaches "
                             "the run" % name)
    item = Item("regressor_overlap", "Regressor overlap", unit="abs Pearson r",
                sources=["T24"], notes=["comparison (human, T24 code): 0.4 and 0.7"])
    if len(reg) < 2:
        item.reason = "not shown: there is only one condition"
        return item
    use = _kept(keep, next(iter(reg.values())).shape[0])
    names = list(reg)
    rows, missing = [], 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = [abs(_pearson(x[use], y[use])) for x in reg[a].T for y in reg[b].T]
            r = [v for v in r if np.isfinite(v)]
            missing += not r
            rows.append({"a": a, "b": b, "abs_r": max(r) if r else float("nan")})
    if missing:
        item.notes.append("%d pair(s) not computed: a regressor is constant on the kept volumes"
                          % missing)
    if missing == len(rows):
        item.reason = "not computed: the regressors are constant on the kept volumes"
        return item
    item.value = rows
    return item
