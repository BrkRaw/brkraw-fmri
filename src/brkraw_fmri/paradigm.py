"""BIDS events.tsv / events.json reading, writing and block-design generation (BIDS 1.11.2).

Onset 0 is the first stored volume; onsets of discarded volumes may be negative.
Only the standard library is used.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

__all__ = [
    "read_events",
    "write_events",
    "read_events_json",
    "write_events_json",
    "block_events",
    "block_design",
    "shift_onsets",
    "condition_onsets",
]

Row = Dict[str, Any]
PathLike = Union[str, Path]
NA = "n/a"
_REQUIRED = ("onset", "duration")


def _num(text: str) -> Any:
    if text == NA or text == "":
        return NA
    try:
        return float(text)
    except ValueError:
        return text


def _fmt(value: Any) -> str:
    if value is None:
        return NA
    if isinstance(value, float):
        if math.isnan(value):
            return NA
        return repr(round(value, 9)) if value != int(value) else str(int(value)) + ".0"
    return str(value)


def read_events(path: PathLike) -> List[Row]:
    """Read an events.tsv into a list of row dicts.

    onset and duration are floats; other columns are converted to float when
    numeric and kept as strings otherwise; ``n/a`` stays the string ``"n/a"``.
    Extra columns are kept.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("events file is empty: %s" % path)
        for col in _REQUIRED:
            if col not in header:
                raise ValueError("events file lacks required column %r" % col)
        if header[:2] != list(_REQUIRED):
            raise ValueError("onset and duration must be the first two columns")
        rows: List[Row] = []
        for rec in reader:
            if not rec:
                continue
            if len(rec) != len(header):
                raise ValueError("row has %d fields, header has %d" % (len(rec), len(header)))
            row = {k: _num(v) for k, v in zip(header, rec)}
            for col in _REQUIRED:
                if not isinstance(row[col], float):
                    raise ValueError("column %r must be numeric, got %r" % (col, row[col]))
            rows.append(row)
    return rows


def write_events(path: PathLike, rows: Sequence[Row], columns: Optional[Sequence[str]] = None) -> None:
    """Write rows as a BIDS events.tsv (tab separated, onset and duration first, n/a for missing)."""
    cols: List[str] = list(columns) if columns else []
    if not cols:
        cols = list(_REQUIRED)
        for row in rows:
            for key in row:
                if key not in cols:
                    cols.append(key)
    if cols[:2] != list(_REQUIRED):
        raise ValueError("onset and duration must be the first two columns")
    for row in rows:
        for col in _REQUIRED:
            v = row.get(col)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or math.isnan(v):
                raise ValueError("every row needs a numeric %r" % col)
        if row["duration"] < 0:
            raise ValueError("duration must be >= 0")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for row in rows:
            w.writerow([_fmt(float(row[c]) if c in _REQUIRED else row.get(c)) for c in cols])


def read_events_json(path: PathLike) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("events.json must hold an object")
    return data


def write_events_json(
    path: PathLike,
    descriptions: Optional[Dict[str, Any]] = None,
    stimulus_presentation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write events.json: per-column descriptions and optional StimulusPresentation.

    ``descriptions`` maps column name to a string (used as Description) or a dict
    (Description, Levels, Units, ...). Defaults describe onset, duration and trial_type.
    """
    meta: Dict[str, Any] = {
        "onset": {"Description": "Onset of the event relative to the first stored volume", "Units": "s"},
        "duration": {"Description": "Duration of the event", "Units": "s"},
    }
    for key, val in (descriptions or {}).items():
        meta[key] = {"Description": val} if isinstance(val, str) else dict(val)
    if stimulus_presentation:
        meta["StimulusPresentation"] = dict(stimulus_presentation)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    return meta


def block_events(
    first_onset: float, on: float, off: float, repeats: int, condition: str = "stim"
) -> List[Row]:
    """Periodic block design for one condition: ``repeats`` blocks of ``on`` s every ``on + off`` s."""
    return block_design([condition], first_onset, on, off, repeats)


def block_design(
    conditions: Sequence[str], first_onset: float, on: float, off: float, repeats: int
) -> List[Row]:
    """Block design with several conditions.

    Each repeat visits the conditions in order; every block lasts ``on`` s and is
    followed by ``off`` s of rest. Rows are sorted by onset and carry onset,
    duration, trial_type.
    """
    if not conditions:
        raise ValueError("at least one condition is required")
    if on <= 0 or off < 0:
        raise ValueError("on must be > 0 and off >= 0")
    if repeats < 1 or int(repeats) != repeats:
        raise ValueError("repeats must be a positive integer")
    rows: List[Row] = []
    t = float(first_onset)
    for _ in range(int(repeats)):
        for name in conditions:
            rows.append({"onset": t, "duration": float(on), "trial_type": str(name)})
            t += on + off
    return rows


def shift_onsets(rows: Iterable[Row], n_discarded: int, repetition_time: float) -> List[Row]:
    """Convert onsets given from the first acquired volume to onsets from the first stored
    volume: subtract ``n_discarded * repetition_time`` (discarded volumes give negative onsets)."""
    dt = n_discarded * repetition_time
    out = []
    for r in rows:
        r = dict(r)
        r["onset"] = float(r["onset"]) - dt
        out.append(r)
    return out


def condition_onsets(rows: Iterable[Row], column: str = "trial_type") -> Dict[str, List[float]]:
    """Group onsets by condition label (rows without the column go under ``"n/a"``)."""
    out: Dict[str, List[float]] = {}
    for r in rows:
        out.setdefault(str(r.get(column, NA)), []).append(float(r["onset"]))
    return out
