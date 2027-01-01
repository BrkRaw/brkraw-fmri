"""The state of each scan: which step it reached and what must run again (design 4.2 and 4.3).

A :class:`Session` holds one scan and a :class:`Study` several. Nothing here
calculates a result: a job is announced with :meth:`Session.start` and ends with
:meth:`Session.finish`, :meth:`Session.fail` or :meth:`Session.cancel`.

Events, the volume TR and the volumes left out belong to the part "scan" (:data:`SCAN_VALUES`),
which comes before step 1 and has no state of its own. The quality check (step 3) reads the data
only: it does not wait for step 4. Model, statistics, network, specificity and activation checks
belong to step 4.

A state is never stored. Every result remembers the hash of what it was made
from; a step is "done" while one of its results fits the present settings and
inputs and "run again" when it has results and none fits. So a value that is set
back restores the state it had, whatever the order of the changes.

A result goes on from a saved Output folder: :meth:`Session.record` is put into the settings of
the folder under the key "session" as ``{step: record}`` and :meth:`Session.adopt` takes it back.
One brain mask holds for all scans of a study (:meth:`Study.set_master`).

Every method may be called from a worker thread and from the window's thread.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import __version__, output_read
from .data import Identity, identity
from .output import MODES, input_hashes, settings_hash

__all__ = ["STATES", "STEP_NAMES", "CHANGES", "SCAN_VALUES", "METHODS", "SessionFileError", "Token",
           "Outcome", "Adopted", "Session", "Study"]

NOT_DONE, RUNNING, DONE, LOOK, AGAIN = "not done", "running", "done", "look at it", "run again"
STATES = (NOT_DONE, RUNNING, DONE, LOOK, AGAIN)

_TASK_4 = ("glm", "peri_event")
_REST_4 = ("seed", "matrix", "specificity", "alff", "reho", "ica", "dynamic", "graph", "lag")
_STEPS_OF = {mode: ("mask_atlas", "preprocess", "qc") + four + ("output",)
             for mode, four in (("task", _TASK_4), ("rest", _REST_4))}
STEP_NAMES = ("mask_atlas", "preprocess", "qc") + _TASK_4 + _REST_4 + ("output",)

_QC_STIMULUS = ("stimulus",)
_ALL = ("all",)
#: The values of the part "scan", before step 1.
SCAN_VALUES = ("events", "tr", "left_out")


def _rows() -> Dict[str, Dict[str, Tuple[str, ...]]]:
    """The table "What marks later steps run again": value -> {step: parts that are stale}."""
    def row(steps: Iterable[str], qc: Tuple[str, ...] = ()) -> Dict[str, Tuple[str, ...]]:
        out = {step: _ALL for step in steps}
        out["output"] = _ALL
        if qc:
            out["qc"] = qc
        return out

    later = ("preprocess",) + _TASK_4 + _REST_4
    table: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for name in ("mask", "atlas", "template", "alignment",
                 "tr", "left_out", "preprocessing", "motion_file"):
        table[name] = row(later, _ALL)
    # "preprocess" counts only for a run whose filter was proposed from the task cycle
    table["events"] = row(("preprocess",) + _TASK_4, _QC_STIMULUS)
    table["response"] = row(_TASK_4, _QC_STIMULUS)
    table["contrast"] = row(("glm",))  # the peri-event average has no contrast
    table["averaged"] = row(("glm",))
    for name in ("threshold", "correction", "two_sided", "connectivity", "n_sim", "clusters_by",
                 "cluster_regions", "drop_small_parts"):
        table[name] = {"glm": ("maps", "tables"), "output": _ALL}
    table["seed"] = row(("seed",))
    table["restrict_to_mask"] = row(_REST_4)  # the voxels of every rest result
    table["reho_neighbors"] = row(("seed", "reho"))  # "seed": the rest result of the window
    table["pairs"] = row(("specificity",))
    table["joined"] = row(_REST_4)
    table["ica_noise"] = row([s for s in _REST_4 if s != "ica"])
    table["window"] = row(("dynamic",))
    table["graph_threshold"] = row(("graph",))
    table["lag_reference"] = table["largest_lag"] = row(("lag",))
    table["qc_decision"] = table["note"] = row(())
    return table


_TABLE = _rows()
CHANGES = tuple(_TABLE) + ("method",)
_MASK_VALUES = ("mask", "atlas", "template", "alignment")
#: Version of the method of each step: raise it when a release changes what the step computes.
METHODS = {step: 1 for step in STEP_NAMES}

_FILE_VERSION = 1
_FILE_KIND = "brkraw-fmri-session"
_DECISIONS = ("Good", "With care", "Leave out")
_RATINGS = ("pass", "look at it", "fail")
_NEXT_WORDS = {"mask_atlas": "mask and atlas", "preprocess": "preprocess", "qc": "quality check",
               "output": "save output"}
#: The key of the settings of an Output folder that holds ``{step: Session.record(step)}``.
_RECORD_KEY = "session"
_RECORD_TYPES = {"step": str, "identity": dict, "own": str, "values": dict, "hash": str,
                 "settings": dict, "inputs": dict, "uses_mask": bool, "events_in_filter": bool,
                 "look": bool, "time": str, "brkraw_fmri": str, "present": dict}
_MASTER_ID = re.compile("[0-9a-f]{12}")

PathLike = Union[str, "os.PathLike[str]"]


class SessionFileError(ValueError):
    """A session file that is damaged, of an unknown version or of another scan."""


@dataclass(frozen=True)
class Token:
    """One started job. Hand it back to ``finish``, ``fail`` or ``cancel``."""

    session: str
    step: str
    run: str
    settings_hash: str


@dataclass(frozen=True)
class Outcome:
    """Whether a result was taken, and why not; false when it was not."""

    taken: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.taken


@dataclass(frozen=True)
class Adopted:
    """What :meth:`Session.adopt` did with one record or folder.

    ``step`` is None when no record of a step could be read; ``folder`` is the Output folder.
    """

    step: Optional[str]
    folder: str
    taken: bool
    reason: str = ""


def _hash_value(name: str, value: Any) -> str:
    """The hash a result keeps of the value ``name``."""
    if name == "ica_noise":  # only the components that are taken out count
        chosen = value or {}
        value = sorted(chosen.get("components") or ()) if chosen.get("take_out") else []
    return settings_hash({"value": value}, {})


def _checked_record(step: str, data: Any) -> Tuple[Dict[str, Any], float]:
    """(a record of :meth:`Session.record`, its time in s); ValueError and others when damaged."""
    if step not in STEP_NAMES:
        raise ValueError("unknown step %r" % (step,))
    if not isinstance(data, Mapping) or set(data) != set(_RECORD_TYPES):
        raise ValueError("other fields than a record has")
    record = _jsonable(data)
    for name, kind in _RECORD_TYPES.items():
        if not isinstance(record[name], kind):
            raise ValueError("%r is of another type" % name)
    if record["step"] != step:
        raise ValueError("the record is of another step")
    if not all(isinstance(v, str) for v in record["inputs"].values()):
        raise ValueError("an input is not a hash")
    values, present = record["values"], record["present"]
    known = set(_TABLE) | {"method:%s" % step}
    if set(values) != set(present) or not set(values) <= known or "method:%s" % step not in values:
        raise ValueError("unknown or missing values")
    if any(values[name] != _hash_value(name, present[name]) for name in values):
        raise ValueError("a value does not fit its hash")
    if record["own"] != settings_hash(record["settings"], record["inputs"]):
        raise ValueError("the settings do not fit their hash")
    if record["hash"] != settings_hash({"own": record["own"], "values": values}, {}):
        raise ValueError("the parts do not fit the hash")
    return record, datetime.datetime.fromisoformat(record["time"]).timestamp()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("NaN and infinity cannot be a setting")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("the keys of a setting must be text")
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, PurePath):
        return value.as_posix()
    raise ValueError("not a setting value: %s" % type(value).__name__)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _check_step(step: str) -> str:
    if step not in STEP_NAMES:
        raise ValueError("unknown step %r: it must be one of %s" % (step, ", ".join(STEP_NAMES)))
    return step


def _read_file(path: Path) -> Optional[dict]:
    """The record of a session file, None without a file; SessionFileError when not ours."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise SessionFileError("%s: damaged, not overwritten (%s)" % (path, exc)) from None
    if not isinstance(record, dict) or record.get("kind") != _FILE_KIND:
        raise SessionFileError("%s: not a session file, not overwritten" % path)
    version = record.get("version")
    if type(version) is not int or version != _FILE_VERSION:
        raise SessionFileError("%s: unknown session version %r, not overwritten" % (path, version))
    return record


def write_manifest(path: Path, record: Mapping[str, Any]) -> None:
    """Write a session or study manifest atomically: a kill leaves the former one.

    A file that is damaged, not ours or of an unknown version is not overwritten.
    """
    _read_file(path)
    full = {"kind": _FILE_KIND, "version": _FILE_VERSION, "brkraw_fmri": __version__, **record}
    text = json.dumps(full, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-%s" % uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_manifest(path: Path) -> Optional[dict]:
    """The record of a manifest, None without a file; SessionFileError when it cannot be taken."""
    return _read_file(path)


class Session:
    """The steps, the QC decision and the result files of one scan.

    ``source`` is what :func:`brkraw_fmri.data.identity` takes. With ``cache_dir``
    the session is read from its file there when one exists, and :meth:`save`
    writes it.
    """

    def __init__(self, source: Any, cache_dir: Optional[PathLike] = None, mode: str = "rest") -> None:
        if mode not in MODES:
            raise ValueError("unknown mode: %r" % (mode,))
        self.identity: Identity = identity(source)
        self.cache_dir = None if cache_dir is None else Path(os.path.abspath(os.fspath(cache_dir)))
        self._lock = threading.RLock()
        self._mode = mode
        self._values: Dict[str, Any] = {}
        self._own: Dict[str, Dict[str, Any]] = {}  # step -> {"settings", "inputs"}
        self._results: Dict[str, List[dict]] = {}  # step -> records, the newest last
        self._messages: Dict[str, List[str]] = {}
        self._running: Dict[str, Dict[str, Any]] = {}
        self._latest: Dict[str, str] = {}  # step -> the run started last
        self._previews: Dict[str, Any] = {}
        self._decision: Dict[str, Any] = {}
        #: What the fMRI window remembers of this scan (:mod:`brkraw_fmri.window_lock`).
        self.window: Dict[str, Any] = {}
        if self.path is not None:
            stored = _read_file(self.path)
            if stored is not None:
                self._restore(stored)

    # -- what the session holds -----------------------------------------------

    @property
    def key(self) -> str:
        return self.identity.key

    @property
    def path(self) -> Optional[Path]:
        return None if self.cache_dir is None else self.cache_dir / ("session-%s.json" % self.key)

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in MODES:
            raise ValueError("unknown mode: %r" % (value,))
        with self._lock:
            self._mode = value

    def steps(self) -> Tuple[str, ...]:
        """The steps of the present mode, in order."""
        return _STEPS_OF[self.mode]

    def value(self, what: str) -> Any:
        with self._lock:
            return _jsonable(self._values.get(what))

    def _value_hash(self, name: str) -> str:
        if name.startswith("method:"):
            value = self._values.get(name, METHODS[name[len("method:"):]])
        else:
            value = self._values.get(name)
        return _hash_value(name, value)

    def _depends(self, step: str, uses_mask: bool, events_in_filter: bool = False) -> List[str]:
        unused: Tuple[str, ...] = ()
        if step == "preprocess":
            unused = (() if uses_mask else _MASK_VALUES) + (() if events_in_filter else ("events",))
        names = [name for name, row in _TABLE.items() if step in row and name not in unused]
        return names + ["method:%s" % step]

    def _own_hash(self, step: str) -> str:
        own = self._own.get(step, {})
        return settings_hash(own.get("settings", {}), own.get("inputs", {}))

    def _signature(self, step: str, uses_mask: bool,
                   events_in_filter: bool = False) -> Tuple[str, Dict[str, str], str]:
        own = self._own_hash(step)
        values = {name: self._value_hash(name)
                  for name in self._depends(step, uses_mask, events_in_filter)}
        return own, values, settings_hash({"own": own, "values": values}, {})

    def _changed(self, step: str, record: Mapping[str, Any]) -> List[str]:
        """The names ("" for the step's own settings) that differ from what ``record`` had."""
        out = [] if record["own"] == self._own_hash(step) else [""]
        return out + [n for n, h in record["values"].items() if h != self._value_hash(n)]

    def _fitting(self, step: str) -> List[dict]:
        return [r for r in reversed(self._results.get(step, ()))
                if not r.get("broken") and not self._changed(step, r)]

    def _current(self, step: str) -> Optional[dict]:
        """The result that fits the present settings and inputs, or None."""
        found = self._fitting(step)
        return found[0] if found else None

    def _state(self, step: str) -> str:
        if step in self._running:
            return RUNNING
        record = self._current(step)
        if record is not None:
            return LOOK if record["look"] else DONE
        for record in self._results.get(step, ()):
            if not record.get("broken") or any(self._file_path(f).is_file() for f in record["files"]):
                return AGAIN
        return NOT_DONE

    def state(self, step: str) -> str:
        with self._lock:
            return self._state(_check_step(step))

    def states(self) -> Dict[str, str]:
        with self._lock:
            return {step: self._state(step) for step in self.steps()}

    def stale_parts(self, step: str) -> Tuple[str, ...]:
        """What of a step that is "run again" must be computed: ``("all",)`` or named parts.

        For the quality check after new events or a new response the block name is "stimulus"
        (the checks of the stimulus); for the GLM after a new threshold "maps" and "tables".
        """
        with self._lock:
            if self._state(_check_step(step)) != AGAIN:
                return ()
            choices = []
            for record in reversed(self._results[step]):
                if record.get("broken"):
                    continue
                parts: List[str] = []
                for name in self._changed(step, record):
                    parts.extend(_TABLE.get(name, {}).get(step, _ALL))
                choices.append(_ALL if "all" in parts or not parts else tuple(dict.fromkeys(parts)))
            return min(choices, key=lambda p: (p == _ALL, len(p))) if choices else _ALL

    def step(self, step: str) -> Dict[str, Any]:
        """Plain data of one step: state, settings, hashes, result files and messages.

        They are those of the fitting result, else of the newest one, else the
        present settings with no files.
        """
        with self._lock:
            state = self._state(_check_step(step))
            record = self._current(step)
            if record is None and self._results.get(step):
                record = self._results[step][-1]
            if record is None:
                own = self._own.get(step, {})
                record = {"settings": own.get("settings", {}), "inputs": own.get("inputs", {}),
                          "hash": self._signature(step, True)[2], "files": []}
            return {"state": state, "settings": _jsonable(record["settings"]),
                    "settings_hash": record["hash"], "inputs": dict(record["inputs"]),
                    "files": [str(self._file_path(f)) for f in record["files"]],
                    "messages": list(self._messages.get(step, ()))}

    # -- changes --------------------------------------------------------------

    def change(self, what: str, value: Any, steps: Optional[Iterable[str]] = None) -> Dict[str, str]:
        """Set a value of the table "What marks later steps run again" (:data:`CHANGES`).

        ``what="method"`` sets the version of a changed method for ``steps``.
        ``ica_noise`` is ``{"take_out": bool, "components": [...]}``. Nothing is
        calculated. Returns ``{step: new state}`` of the steps whose state changed.
        """
        if what not in CHANGES:
            raise ValueError("unknown change %r: it must be one of %s" % (what, ", ".join(CHANGES)))
        if (what == "method") != (steps is not None):
            raise ValueError("steps are given for 'method', and for it only")
        value = _jsonable(value)
        names = [what] if steps is None else ["method:%s" % _check_step(s) for s in steps]
        with self._lock:
            before = {step: self._state(step) for step in STEP_NAMES}
            for name in names:
                self._values[name] = value
            after = {step: self._state(step) for step in STEP_NAMES}
        return {step: state for step, state in after.items() if state != before[step]}

    def configure(self, step: str, settings: Optional[Mapping[str, Any]] = None,
                  inputs: Optional[Mapping[str, Any]] = None) -> None:
        """Set the present settings and input files of a step itself; None keeps them."""
        _check_step(step)
        new: Dict[str, Any] = {}
        if settings is not None:
            new["settings"] = _jsonable(dict(settings))
        if inputs is not None:
            new["inputs"] = input_hashes(inputs)  # reads the files: outside the lock
        with self._lock:
            self._own[step] = {**self._own.get(step, {}), **new}

    def preview(self, step: str, value: Any) -> None:
        """Keep a preview of a step. It is not a result: no state changes and it is not saved."""
        with self._lock:
            self._previews[_check_step(step)] = value

    def previewed(self, step: str) -> Any:
        with self._lock:
            return self._previews.get(_check_step(step))

    # -- jobs -----------------------------------------------------------------

    def start(self, step: str, settings: Optional[Mapping[str, Any]] = None,
              inputs: Optional[Mapping[str, Any]] = None, uses_mask: bool = True,
              events_in_filter: bool = False) -> Token:
        """A job begins on a step. ``uses_mask`` says whether preprocessing reads the mask,
        ``events_in_filter`` whether its filter was proposed from the task cycle."""
        self.configure(step, settings, inputs)
        with self._lock:
            own, values, digest = self._signature(step, uses_mask, events_in_filter)
            run = uuid.uuid4().hex
            held = self._own.get(step, {})
            self._latest[step] = run
            self._running[step] = {
                "run": run, "uses_mask": uses_mask, "events_in_filter": events_in_filter,
                "own": own, "values": values, "hash": digest,
                "settings": held.get("settings", {}), "inputs": held.get("inputs", {}),
            }
            return Token(self.key, step, run, digest)

    def _job(self, token: Token) -> Tuple[Optional[Dict[str, Any]], str]:
        if token.session != self.key:
            return None, "the run belongs to another scan"
        if self._latest.get(token.step, token.run) != token.run:
            return None, "a newer run of %s was started" % token.step
        job = self._running.get(token.step)
        if job is None or job["run"] != token.run:
            return None, "this run of %s is no longer running" % token.step
        return job, ""

    def _fits(self, token: Token) -> Tuple[Optional[Dict[str, Any]], str]:
        job, reason = self._job(token)
        if job is None:
            return None, reason
        now = self._signature(token.step, job["uses_mask"], job["events_in_filter"])[2]
        if now != job["hash"]:
            del self._running[token.step]
            reason = "settings or inputs of %s changed while it ran: result not taken" % token.step
            self._messages.setdefault(token.step, []).append(reason)
            return None, reason
        return job, ""

    def finish(self, token: Token, files: Sequence[PathLike] = (), look: bool = False,
               message: str = "") -> Outcome:
        """Take the result of a job, unless it is late. ``look``: a person must look at it."""
        with self._lock:
            job, reason = self._fits(token)
        if job is None:
            return Outcome(False, reason)
        entries = [self._file_entry(f) for f in files]  # hashes the files: outside the lock
        with self._lock:
            job, reason = self._fits(token)
            if job is None:
                return Outcome(False, reason)
            del self._running[token.step]
            record = {name: job[name] for name in ("own", "values", "hash", "settings", "inputs")}
            record.update(files=entries, look=bool(look), brkraw_fmri=__version__, time=_now())
            old = [r for r in self._results.get(token.step, ()) if r["hash"] != record["hash"]]
            self._results[token.step] = old + [record]
            if message:
                self._messages.setdefault(token.step, []).append(str(message))
        return Outcome(True)

    def fail(self, token: Token, message: str) -> Outcome:
        """The job failed: the step is as before, with the message kept."""
        with self._lock:
            job, reason = self._job(token)
            if job is None:
                return Outcome(False, reason)
            del self._running[token.step]
            self._messages.setdefault(token.step, []).append(str(message))
        return Outcome(True)

    def cancel(self, token: Token, message: str = "canceled") -> Outcome:
        """The job was canceled: the step is as before, with the message kept."""
        return self.fail(token, message)

    # -- the QC decision ------------------------------------------------------

    def decide(self, decision: Optional[str] = None,
               ratings: Optional[Mapping[str, str]] = None,
               comments: Optional[Mapping[str, str]] = None, note: str = "",
               date: Optional[str] = None) -> Dict[str, str]:
        """Record the person's QC decision; returns the states that changed, as :meth:`change`."""
        if decision is not None and decision not in _DECISIONS:
            raise ValueError("the decision must be one of %s" % ", ".join(_DECISIONS))
        ratings, comments = dict(ratings or {}), dict(comments or {})
        wrong = [v for v in ratings.values() if v not in _RATINGS]
        if wrong:
            raise ValueError("a rating must be one of %s, not %r" % (", ".join(_RATINGS), wrong[0]))
        record = _jsonable({"decision": decision, "ratings": ratings, "comments": comments,
                            "note": note})
        with self._lock:
            self._decision = dict(record, date=date or _now())
            changed = self.change("qc_decision",
                                  {k: record[k] for k in ("decision", "ratings", "comments")})
            changed.update(self.change("note", note or None))
        return changed

    @property
    def decision(self) -> Dict[str, Any]:
        with self._lock:
            return _jsonable(self._decision)

    # -- results of an Output folder -------------------------------------------

    def _scan_record(self) -> Dict[str, Any]:
        """The identity without the place of the study: a moved study is still the same."""
        return {k: v for k, v in self.identity.record().items() if k != "dataset_path"}

    def record(self, step: str) -> Optional[Dict[str, Any]]:
        """Plain JSON of the fitting result of a step, None without one.

        Put it into the settings of :func:`brkraw_fmri.output.save_step` under the key
        "session" as ``{step: record}``; :meth:`adopt` takes it back from there.
        """
        with self._lock:
            result = self._current(_check_step(step))
            if result is None:
                return None
            present = {}
            for name in result["values"]:
                if name.startswith("method:"):
                    present[name] = self._values.get(name, METHODS[step])
                else:
                    present[name] = self._values.get(name)
            out = {name: result[name] for name in
                   ("own", "values", "hash", "settings", "inputs", "look", "time", "brkraw_fmri")}
            out.update(step=step, identity=self._scan_record(), present=present,
                       uses_mask="mask" in result["values"],
                       events_in_filter=step == "preprocess" and "events" in result["values"])
            return _jsonable(out)

    def _blocked(self, step: str) -> str:
        """Why no result of an Output folder is taken for ``step``, "" when one can be."""
        if step not in _STEPS_OF[self._mode]:
            return "%s is not a step of the %s mode" % (step, self._mode)
        if step in self._running:
            return "%s is running" % step
        if self._state(step) != NOT_DONE:
            return "%s already has a result in this session" % step
        return ""

    def _folder_entries(self, item: output_read.Step) -> List[Dict[str, Any]]:
        """The file entries of the files of an Output folder; ValueError or OSError when not."""
        folder = Path(os.path.realpath(item.path))
        entries = []
        for name in item.files:
            path = item.path.joinpath(*name.split("/"))
            if folder not in Path(os.path.realpath(path)).parents:
                raise ValueError("a link leads out of the folder: %s" % name)
            entries.append(self._file_entry(path))
        return entries

    def _candidates(self, item: output_read.Step) -> List[Union[Adopted, Dict[str, Any]]]:
        """Per record of a folder: why it is not taken, or what is needed to take it."""
        folder = str(item.path)
        about = "" if item.analysis is None else "analysis %s: " % item.analysis

        def refused(reason: str, step: Optional[str] = None) -> Adopted:
            return Adopted(step, folder, False, about + reason)

        if not item.whole:
            why = item.reason or "missing: " + ", ".join(item.missing)
            return [refused("the folder is not whole (%s)" % why)]
        if self.cache_dir is not None:
            cache, real = Path(os.path.realpath(self.cache_dir)), Path(os.path.realpath(item.path))
            if real == cache or cache in real.parents:
                return [refused("the folder is inside the cache folder of the session")]
        if _RECORD_KEY not in item.settings:
            return [refused("no session record: saved by an older version or by hand")]
        records = item.settings[_RECORD_KEY]
        if not isinstance(records, Mapping) or not records:
            return [refused("the session record is damaged")]
        out: List[Union[Adopted, Dict[str, Any]]] = []
        entries: Optional[List[Dict[str, Any]]] = None
        for key, data in records.items():
            try:
                record, when = _checked_record(key, data)
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError,
                    OverflowError, OSError) as exc:
                out.append(refused("the session record is damaged or of another shape (%s)" % exc,
                                   key if key in STEP_NAMES else None))
                continue
            if record["identity"] != self._scan_record():
                out.append(refused("the record is of another scan", key))
                continue
            with self._lock:
                reason = self._blocked(key)
            if reason:
                out.append(refused(reason, key))
                continue
            try:
                if entries is None:
                    entries = self._folder_entries(item)  # hashes the files: outside the lock
            except (ValueError, OSError) as exc:
                out.append(refused("the folder is not whole (%s)" % exc, key))
                continue
            out.append({"step": key, "record": record, "when": when, "files": entries,
                        "folder": folder, "refused": refused})
        return out

    def adopt(self, steps: Iterable[output_read.Step]) -> List[Adopted]:
        """Take over the results of the Output folders of this scan.

        ``steps`` are values of :attr:`brkraw_fmri.output_read.Scan.steps`; of a folder with
        analyses each analysis is read. A value, a setting or an input that this session
        has not set is that of the record (of the later one when two differ); a value that
        a fitting result of the session was made from is set, also when it is None. The state
        of a step then comes from the same comparison as always. A step that has a result
        or is running keeps what it has.
        """
        if isinstance(steps, Mapping):
            steps = steps.values()
        found: List[Union[Adopted, Dict[str, Any]]] = []
        for step in steps:
            items = list(step.analyses.values())
            if not items or _RECORD_KEY in step.settings:
                items.insert(0, step)
            for item in items:
                found.extend(self._candidates(item))
        with self._lock:
            lines: List[Optional[Adopted]] = [f if isinstance(f, Adopted) else None for f in found]
            waiting = [i for i, f in enumerate(found) if not isinstance(f, Adopted)]
            taken = []
            # a result of the session stays: what it was made from is set, also when it is None
            made_from = {name for step in self._results for r in self._fitting(step)
                         for name in r["values"]}
            for i in sorted(waiting, key=lambda i: found[i]["when"], reverse=True):
                one = found[i]
                step, record = one["step"], one["record"]
                reason = self._blocked(step)
                if reason:
                    lines[i] = one["refused"](reason, step)
                    continue
                result = {name: record[name] for name in
                          ("own", "values", "hash", "settings", "inputs", "look", "time",
                           "brkraw_fmri")}
                result["files"] = [dict(f) for f in one["files"]]
                old = [r for r in self._results.get(step, ()) if r["hash"] != result["hash"]]
                self._results[step] = old + [result]
                lines[i] = Adopted(step, one["folder"], True)
                taken.append(one)
            values: Dict[str, Any] = {}
            for one in reversed(taken):  # the oldest first: the later record wins
                values.update(one["record"]["present"])
                own = dict(self._own.get(one["step"], {}))
                for name in ("settings", "inputs"):
                    own.setdefault(name, _jsonable(one["record"][name]))
                self._own[one["step"]] = own
            for name, value in values.items():
                # a method version is that of the program, never that of a record
                if (name in _TABLE and name not in made_from and value is not None
                        and self._values.get(name) is None):
                    self._values[name] = value
        return [line for line in lines if line is not None]

    # -- files ----------------------------------------------------------------

    def result_folder(self, token: Token) -> Path:
        """``<cache>/<session key>/<step>-<settings hash>`` of a job; nothing is created."""
        if self.cache_dir is None:
            raise ValueError("the session has no cache folder")
        return self.cache_dir / self.key / ("%s-%s" % (token.step, token.settings_hash))

    def _file_path(self, entry: Mapping[str, Any]) -> Path:
        path = Path(entry["path"])
        return path if path.is_absolute() or self.cache_dir is None else self.cache_dir / path

    def _file_entry(self, file: PathLike) -> Dict[str, Any]:
        path = Path(os.path.abspath(os.fspath(file)))
        if not path.is_file():
            raise ValueError("no such result file: %s" % path)
        name = str(path)
        if self.cache_dir is not None and self.cache_dir in path.parents:
            name = path.relative_to(self.cache_dir).as_posix()
        return {"path": name, "size": path.stat().st_size,
                "sha256": input_hashes({"file": path})["file"]}

    def _unchanged(self, entry: Mapping[str, Any]) -> bool:
        path = self._file_path(entry)
        try:
            return (path.is_file() and path.stat().st_size == entry["size"]
                    and input_hashes({"file": path})["file"] == entry["sha256"])
        except OSError:
            return False

    def check_files(self) -> None:
        """Set aside every result of which a file is missing or changed (size and hash)."""
        with self._lock:
            for records in self._results.values():
                for record in records:
                    record["broken"] = not all(self._unchanged(f) for f in record["files"])

    def _in_cache(self, path: Path) -> bool:
        """Whether ``path`` is below the cache folder and is not a session file."""
        if self.cache_dir is None or (path.name.startswith("session-") and path.suffix == ".json"):
            return False
        real = Path(os.path.realpath(path.parent)) / path.name
        return Path(os.path.realpath(self.cache_dir)) in real.parents

    def cache_files(self) -> List[Tuple[str, int]]:
        """(path, size in bytes) of the listed result files that are in the cache folder."""
        with self._lock:
            paths = {self._file_path(f) for records in self._results.values()
                     for record in records for f in record["files"]}
            return [(str(p), p.stat().st_size) for p in sorted(paths)
                    if self._in_cache(p) and p.is_file()]

    def cache_size(self) -> int:
        return sum(size for _, size in self.cache_files())

    def forget(self) -> List[str]:
        """Remove the listed files of the cache folder and their results; returns what was removed.

        Saved output outside the cache folder stays, and so does every file that the
        session does not list.
        """
        with self._lock:
            removed = []
            for name, _ in self.cache_files():
                os.unlink(name)
                removed.append(name)
            for step, records in list(self._results.items()):
                self._results[step] = [
                    r for r in records
                    if not any(self._in_cache(self._file_path(f)) for f in r["files"])]
            self._previews.clear()
            if self.path is not None and self.path.exists():
                self.save()
        return removed

    def drop(self, step: str) -> None:
        """Take the results and messages of a step away; the caller removes the files."""
        with self._lock:
            for held in (self._results, self._messages, self._own):
                held.pop(_check_step(step), None)

    # -- saving ---------------------------------------------------------------

    def save(self) -> Path:
        """Write the session file atomically; a file of an unknown version is not overwritten."""
        if self.path is None:
            raise ValueError("the session has no cache folder")
        with self._lock:
            record = {
                "identity": self.identity.record(), "mode": self.mode,
                "values": {k: v for k, v in self._values.items() if not k.startswith("method:")},
                "configured": self._own, "results": self._results, "messages": self._messages,
                "decision": self._decision,
            }
            if self.window:
                record["window"] = self.window
            write_manifest(self.path, record)
        return self.path

    def _restore(self, stored: Mapping[str, Any]) -> None:
        if stored.get("identity") != self.identity.record():
            raise SessionFileError("%s: the file of another scan" % self.path)
        try:
            mode = stored["mode"]
            if mode not in MODES:
                raise ValueError("unknown mode %r" % (mode,))
            self._mode = mode
            self._values = dict(stored["values"])
            self._own = {k: dict(v) for k, v in stored["configured"].items()}
            self._results = {k: [dict(r) for r in v] for k, v in stored["results"].items()}
            self._messages = {k: list(v) for k, v in stored["messages"].items()}
            self._decision = dict(stored["decision"])
            self.window = dict(stored.get("window", {}))
            self.check_files()
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise SessionFileError("%s: damaged, not overwritten (%r)" % (self.path, exc)) from None


class Study:
    """The list of scans: their sessions by identity, which are ticked and their mode."""

    def __init__(self, cache_dir: Optional[PathLike] = None) -> None:
        self.cache_dir = cache_dir
        self._lock = threading.RLock()
        self._sessions: Dict[str, Session] = {}  # in the order of the list
        self._labels: Dict[str, str] = {}
        self._ticked: Dict[str, bool] = {}
        self._current: Optional[str] = None
        self._master: Optional[Dict[str, Any]] = None

    def add(self, source: Any, label: Optional[str] = None, mode: Optional[str] = None,
            ticked: bool = False) -> Session:
        """The session of ``source``, added to the end of the list when it is new.

        ``mode`` None: that of the session's file, else "rest".
        """
        found = identity(source)
        with self._lock:
            session = self._sessions.get(found.key)
            if session is None:
                session = Session(found, self.cache_dir, mode or "rest")
                if mode is not None:
                    session.mode = mode
                if self._master is not None:  # over what its session file brought
                    session.change("mask", self._master)
                self._sessions[found.key] = session
                self._labels[found.key] = label or (
                    "scan %s reco %s" % (found.scan_id, found.reco_id) if found.kind == "bruker"
                    else found.sha256[:12])
                self._ticked[found.key] = bool(ticked)
        return session

    def _key(self, source: Any) -> str:
        """The key of a session in the list, from its key, its identity or its source."""
        if isinstance(source, str) and source in self._sessions:
            return source
        key = identity(source).key
        if key not in self._sessions:
            raise KeyError("no such scan in the list")
        return key

    def session(self, source: Any) -> Session:
        with self._lock:
            return self._sessions[self._key(source)]

    def set_master(self, master_id: Optional[str],
                   min_share: float = 0.5) -> Dict[str, Dict[str, str]]:
        """Use one brain mask for every scan of the study, also for scans added later.

        ``master_id`` is that of :func:`brkraw_fmri.study_mask.master_id`; None takes the
        mask of the study away. Sets the value "mask" of every scan and returns
        ``{scan key: {step: new state}}`` of the scans where a state changed.
        """
        value: Optional[Dict[str, Any]] = None
        if master_id is not None:
            if not isinstance(master_id, str) or not _MASTER_ID.fullmatch(master_id):
                raise ValueError("a master id is 12 hex digits, not %r" % (master_id,))
            if (isinstance(min_share, bool) or not isinstance(min_share, (int, float, np.number))
                    or not 0 < min_share <= 1):
                raise ValueError("min_share must be a number with 0 < min_share <= 1, got %r"
                                 % (min_share,))
            value = {"master": master_id, "min_share": float(min_share)}
        with self._lock:
            self._master = value
            changed = {key: session.change("mask", value)
                       for key, session in self._sessions.items()}
        return {key: states for key, states in changed.items() if states}

    def master(self) -> Optional[Dict[str, Any]]:
        """``{"master": id, "min_share": number}`` of the mask of the study, or None."""
        with self._lock:
            return None if self._master is None else dict(self._master)

    def tick(self, source: Any, ticked: bool = True) -> None:
        with self._lock:
            self._ticked[self._key(source)] = bool(ticked)

    def set_mode(self, source: Any, mode: str) -> None:
        self.session(source).mode = mode

    def ticked(self) -> List[Session]:
        """The ticked scans in the order of the list."""
        with self._lock:
            return [s for key, s in self._sessions.items() if self._ticked[key]]

    def select(self, source: Any) -> Session:
        """Show another scan; no session changes."""
        with self._lock:
            self._current = self._key(source)
            return self._sessions[self._current]

    @property
    def current(self) -> Optional[Session]:
        with self._lock:
            return None if self._current is None else self._sessions[self._current]

    def rows(self) -> List[Dict[str, Any]]:
        """One line per scan for a table: ticked, mode, the state of each step, the next step."""
        with self._lock:
            items = [(k, s, self._labels[k], self._ticked[k]) for k, s in self._sessions.items()]
        out = []
        for key, session, label, ticked in items:
            states = session.states()
            out.append({"key": key, "label": label, "ticked": ticked, "mode": session.mode,
                        "steps": states, "next": _next_word(states, session.mode)})
        return out

    def forget(self, source: Any) -> List[str]:
        """Remove the cache files that the scan's session lists; the scan stays in the list."""
        return self.session(source).forget()


def _next_word(states: Mapping[str, str], mode: str) -> str:
    """A word for the first step that still has to run, "running" or "finished"."""
    if RUNNING in states.values():
        return RUNNING
    for step in ("mask_atlas", "preprocess", "qc"):
        if states[step] in (NOT_DONE, AGAIN):
            return _NEXT_WORDS[step]
    four = _TASK_4 if mode == "task" else _REST_4
    # a task needs its GLM; at rest each analysis has its own switch, so one result will do
    needed = ("glm",) if mode == "task" else four
    if all(states[s] == NOT_DONE for s in needed) or any(states[s] == AGAIN for s in four):
        return "GLM" if mode == "task" else "connectivity"
    if states["output"] in (NOT_DONE, AGAIN):
        return _NEXT_WORDS["output"]
    return "finished"
