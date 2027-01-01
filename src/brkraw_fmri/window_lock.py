"""The locked steps of the fMRI window and what is remembered of them. No Tk here.

Every step keeps what it holds in one holder: its choices, its result, the files of the result
and whether it is locked. Only :meth:`Steps.reset` (and :meth:`Steps.clear`) takes away what a
later step holds; nothing else judges whether a kept value still fits.

The steps of a scan are :data:`STEPS`. The mask, the atlas and the alignment of the atlas to
the anatomy (:data:`SHARED`) are one for all scans of a study; "t2a" is the part of step "align"
that is shared.

In the cache folder there is one manifest per scan (the session file of
:class:`brkraw_fmri.session.Session`), one per study, the files of the results and a lock file.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from . import __version__
from .session import Session, SessionFileError, read_manifest, write_manifest
from .window_model_analysis import Say, short, whole

logger = logging.getLogger(__name__)

__all__ = ["STEPS", "SHARED", "SCAN_SLOTS", "TITLES", "LOCKED", "OPEN", "CLOSED", "Run", "Steps"]

STEPS = ("scan", "mask", "atlas", "align", "preprocess", "glm", "rest")
MODES = {"glm": "task", "rest": "rest"}  # step 4: the one mode of a scan that has it
SHARED = ("mask", "atlas", "t2a")
SCAN_SLOTS = ("scan", "align", "preprocess", "glm", "rest")
_AFTER_ALIGN = SCAN_SLOTS[2:]
TITLES = {"scan": "Scan & events", "mask": "1a  Anatomy and mask", "atlas": "1b  Atlas",
          "align": "1c  Alignment", "t2a": "1c  Atlas to anatomy", "preprocess": "2  Preprocess",
          "glm": "4  GLM", "rest": "4  Connectivity"}
LOCKED, OPEN, CLOSED = "locked", "open", "closed"
_STEP = {slot: "align" if slot == "t2a" else slot for slot in SHARED + SCAN_SLOTS}
_BY_HAND = "by hand"
_AHEAD = "ahead"  # among the choices of the atlas: it was chosen before the mask was locked
_LOOK_ONLY = short(Say.VIEW_ONLY, "This window can only look: the study is open in another one.")
_WAIT = "Wait for the running step, or press Cancel."

#: (scope, slot): the scope is the key of a scan, "" for what the study shares.
Place = Tuple[str, str]
PathLike = Union[str, "os.PathLike[str]"]

_HELD: Set[str] = set()  # the tokens of the lock files this process holds


def _blank() -> Dict[str, Any]:
    return {"locked": False, "choices": {}, "result": None, "files": [], "given": {},
            "under": {}, "id": "", "time": "", "brkraw_fmri": ""}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value: Any) -> Any:
    """``value`` as it comes back from a manifest."""
    return json.loads(json.dumps(value, allow_nan=False))


def _holders(stored: Mapping[str, Any], slots: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """The holders of a manifest; ValueError when it is of another shape."""
    out = {}
    for slot in slots:
        found = dict(_blank(), **stored.get(slot, {}))
        for name, value in _blank().items():
            if name != "result" and not isinstance(found[name], type(value)):
                raise ValueError("%s of %s is of another type" % (name, slot))
        if not all(isinstance(f, dict) and set(f) == {"path", "size", "sha256"}
                   for f in found["files"]):
            raise ValueError("the files of %s are of another shape" % slot)
        out[slot] = found
    return out


@dataclass(frozen=True)
class Run:
    """One running step. An edit only reserves the study and ends with :meth:`Steps.cancel`."""

    key: str
    slot: str
    id: str


class Steps:
    """The holders of one study, their locks, the one reset and the manifests.

    Every method that changes something returns why not ("" when done); a refused call
    changes nothing. :attr:`lines` holds what the user has to be told, a short text with its
    ``full`` one, which goes to the Log of the viewer (:meth:`listen`). Add every scan of the
    study before the first change, so that a reset reaches all of them at once.
    """

    def __init__(self, cache_dir: Optional[PathLike], study_id: str) -> None:
        """``cache_dir`` None: kept in memory only, no manifest and no lock file."""
        self.remembers = cache_dir is not None
        self.cache_dir = Path(os.path.abspath(os.fspath(cache_dir or "")))
        self.study_id = study_id
        self.path = self.cache_dir / ("study-%s.json" % study_id)
        self.lines: List[str] = []
        self._hear: Optional[Callable[[str], None]] = None
        self.read_only = False
        self._shared = {slot: _blank() for slot in SHARED}
        self._scans: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._sessions: Dict[str, Session] = {}
        self._labels: Dict[str, str] = {}
        self._unreadable: Set[str] = set()  # "" or keys: their manifests are never written
        self._doomed: List[Path] = []  # removed once a manifest without them is written
        self._run: Optional[Run] = None
        self._lock_path = self.cache_dir / ("study-%s.lock" % study_id)
        self._token = ""
        if self.remembers:
            self._acquire()
            self._load_study()

    # -- what the user has to be told ---------------------------------------------

    def _note(self, line: str) -> None:
        """The one way into :attr:`lines`."""
        self.lines.append(line)
        if self._hear is not None:
            self._hear(whole(line))

    def listen(self, hear: Callable[[str], None]) -> None:
        """Give ``hear`` the whole text of every line once: of those that opening the study made
        now, of a later one at the moment it arises. Called once, by the model of the window."""
        self._hear = hear
        for line in self.lines:
            hear(whole(line))

    # -- one window per study ---------------------------------------------------

    def _acquire(self) -> None:
        token = uuid.uuid4().hex
        record = json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "token": token})
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                with open(self._lock_path, "x", encoding="utf-8") as fh:
                    fh.write(record)
            except FileExistsError:
                if self._alive():
                    self.read_only = True
                    self._note(short(Say.VIEW_ONLY, "This study is open in another window: "
                                                    "here it can only be looked at."))
                    return
                tmp = self._lock_path.with_name(".tmp-%s" % token)
                tmp.write_text(record, encoding="utf-8")
                os.replace(tmp, self._lock_path)
        except OSError as exc:
            self._note("The work cannot be remembered: %s." % exc)
            return
        self._token = token
        _HELD.add(token)

    def _alive(self) -> bool:
        """Whether the window that wrote the lock file still runs."""
        try:
            found = json.loads(self._lock_path.read_text(encoding="utf-8"))
            host, pid, token = found["host"], int(found["pid"]), found["token"]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if host != socket.gethostname():
            return True  # a process of another machine cannot be asked
        if pid == os.getpid():
            return token in _HELD
        if os.name != "posix":
            return True  # signal 0 is no question there
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True

    def close(self) -> None:
        """Remember the work and give the study free; a step that runs stays open."""
        self._run = None
        self.save()
        if self._token:
            _HELD.discard(self._token)
            self._token = ""
            try:
                self._lock_path.unlink()
            except OSError:
                logger.debug("the lock file is gone", exc_info=True)

    # -- reading ----------------------------------------------------------------

    def _load_study(self) -> None:
        try:
            stored = read_manifest(self.path)
            if stored is not None:
                self._shared = _holders(stored["window"], SHARED)
        except (SessionFileError, OSError, ValueError, KeyError, TypeError,
                AttributeError) as exc:
            self._unreadable.add("")
            self._note(short(Say.STUDY_EMPTY, "The mask and atlas of this study start "
                                              "empty: %s." % exc))
            return
        for slot in SHARED:
            broken = self._broken(("", slot))
            if broken:
                self._open_again("", _STEP[slot], broken)
                break

    def add(self, source: Any, label: str = "", fingerprint: str = "") -> str:
        """The scan of ``source`` with what was remembered of it; returns its key.

        ``fingerprint`` is a hash of the data of the scan.
        """
        holders = {slot: _blank() for slot in SCAN_SLOTS}
        session, why = None, ""
        try:
            session = Session(source, self.cache_dir if self.remembers else None)
            holders = _holders(session.window.get("steps", {}), SCAN_SLOTS)
        except (SessionFileError, OSError, ValueError, KeyError, TypeError,
                AttributeError) as exc:
            why = str(exc)
        if session is None:
            session = Session(source)  # without a cache folder: never written
        key = session.key
        if key in self._scans:
            return key
        self._sessions[key], self._scans[key] = session, holders
        self._labels[key] = label or key
        if why:
            self._unreadable.add(key)
            self._note("%s starts empty: %s." % (self._labels[key], why))
            return key
        known = session.window.get("fingerprint", "")
        if fingerprint and known and fingerprint != known:
            self._open_again(key, "scan", "the data of %s" % self._labels[key])
        if fingerprint:
            session.window["fingerprint"] = fingerprint
        for slot in SCAN_SLOTS:
            broken = self._broken((key, slot))
            if broken:
                self._open_again(key, slot, broken)
                break
        if self._stale(key):
            for slot in SCAN_SLOTS[1:]:
                self._doomed += self._empty((key, slot))
            self._note(short(Say.ALIGN_AGAIN, "%s: the alignment is open again, the mask or "
                                              "atlas of the study changed." % self._labels[key]))
        return key

    def _stale(self, key: str) -> bool:
        """Whether a scan was made under other shared parts than those of now.

        This is what a kill between the writes of two manifests leaves behind.
        """
        align, ids = self._scans[key]["align"], self._ids()
        if self.passed:
            return align["locked"] or align["result"] is not None
        if align["locked"] or self._scans[key]["preprocess"]["result"] is not None:
            return (align["under"] != ids or not self._shared["mask"]["locked"]
                    or not self._shared["atlas"]["locked"])
        return align["result"] is not None and any(
            align["under"].get(slot) != ids[slot] for slot in ("mask", "atlas"))

    def _broken(self, place: Place) -> str:
        """The name of the first file of a holder that is missing or changed, "" when none."""
        holder = self._holder(place)
        files = [(self.cache_dir / f["path"], f["sha256"], f["size"]) for f in holder["files"]]
        files += [(Path(p), digest, None) for p, digest in holder["given"].items()]
        for path, digest, size in files:
            try:
                if (size is not None and path.stat().st_size != size) or _sha256(path) != digest:
                    return str(path)
            except OSError:
                return str(path)
        return ""

    def _open_again(self, key: str, step: str, name: str) -> None:
        """Open a step whose file is not as it was and empty the later ones."""
        self._note("%s is open again: %s is missing or changed." % (TITLES[step], name))
        for place, what in self._plan(key, step):
            if _STEP[place[1]] == step:
                self._doomed += self._empty(place)
                self._holder(place)["given"] = {}
            else:
                self._doomed += self._apply(place, what)

    # -- what there is ------------------------------------------------------------

    def _holder(self, place: Place) -> Dict[str, Any]:
        scope, slot = place
        return self._shared[slot] if slot in SHARED else self._scans[scope][slot]

    def _place(self, key: str, slot: str) -> Place:
        return ("" if slot in SHARED else key), slot

    def get(self, key: str, slot: str) -> Dict[str, Any]:
        """A copy of the holder of ``slot`` as the scan ``key`` sees it."""
        return json.loads(json.dumps(self._holder(self._place(key, slot))))

    def holds(self, key: str, slot: str) -> bool:
        """Whether a slot has a result."""
        return self._holder(self._place(key, slot))["result"] is not None

    def arrays(self, key: str, slot: str) -> Dict[str, np.ndarray]:
        """The arrays :meth:`finish` kept for a slot."""
        out: Dict[str, np.ndarray] = {}
        for entry in self._holder(self._place(key, slot))["files"]:
            if entry["path"].endswith(".npz"):
                with np.load(str(self.cache_dir / entry["path"]), allow_pickle=False) as found:
                    out.update({name: found[name] for name in found.files})
        return out

    @property
    def passed(self) -> bool:
        """Whether step 1 is passed over: no mask, no atlas and nothing to align."""
        mask = self._shared["mask"]
        return bool(mask["locked"] and mask["choices"].get("passed"))

    def _locked(self, key: str, slot: str) -> bool:
        return self._holder(self._place(key, slot))["locked"] or (
            slot in ("align", "t2a") and self.passed)

    def _has(self, key: str, slot: str) -> bool:
        """Whether a scan of this mode has the step; the mode is "rest" until it is chosen."""
        return slot not in MODES or MODES[slot] == (
            self._scans[key]["scan"]["choices"].get("mode") or "rest")

    def open_step(self, key: str) -> Optional[str]:
        """The one open step of a scan, None when all built steps of its mode are locked."""
        return next((s for s in STEPS if not self._locked(key, s) and self._has(key, s)), None)

    def status(self, key: str, slot: str) -> str:
        if self._locked(key, slot):
            return LOCKED
        return OPEN if self.open_step(key) == _STEP[slot] else CLOSED

    def closed_line(self, key: str, slot: str) -> str:
        """One line that says what comes first, for a closed step."""
        first = self.open_step(key)
        if self.status(key, slot) != CLOSED or first is None:
            return ""
        return "First: %s." % TITLES[first]

    def _ids(self) -> Dict[str, str]:
        return {slot: self._shared[slot]["id"] for slot in SHARED}

    def _running(self, key: str, step: str) -> bool:
        """Whether a run holds ``step``: its own and every earlier step it was made from."""
        run = self._run
        if run is not None and run.slot == "edit":
            return True  # painting the shared mask holds every scan, without opening any step
        if run is None or STEPS.index(step) > STEPS.index(_STEP[run.slot]):
            return False
        return run.slot in SHARED or step in ("mask", "atlas", "align") or key == run.key

    @property
    def running(self) -> str:
        """The slot that runs now, "" when none does."""
        return "" if self._run is None else self._run.slot

    def refusal(self, key: str, slot: str, ahead: bool = False) -> str:
        """Why a slot cannot be changed, "" when it can.

        ``ahead``: the step may still be closed; the caller knows that what comes before it can be
        given later.
        """
        if self.read_only:
            return _LOOK_ONLY
        if slot == "edit":
            return _WAIT if self._run is not None else ""
        if self._running(key, _STEP[slot]):
            return _WAIT
        if self._locked(key, slot):
            return "%s is locked: press \"Reset...\" to change it." % TITLES[slot]
        if not self._has(key, slot):
            return "%s is for %s mode." % (TITLES[slot],
                                           {"task": "Task", "rest": "Resting state"}[MODES[slot]])
        if not ahead and self.status(key, slot) == CLOSED:
            # no line when every step is locked: then only "Reset..." opens one
            return self.closed_line(key, slot) or (
                "%s is closed: press \"Reset...\" to change it." % TITLES[slot])
        if slot == "t2a" and self._shared["atlas"]["choices"].get("atlas") is None:
            return "No atlas is chosen."
        return ""

    # -- the open step ------------------------------------------------------------

    def choose(self, key: str, slot: str, name: str, value: Any,
               given: Optional[PathLike] = None, ahead: bool = False) -> str:
        """A choice of the open step; a result made with another one goes.

        ``given`` is a file of the user that the choice comes from. ``ahead``: see
        :meth:`refusal`. An atlas chosen ahead of the mask is locked together with the mask.
        """
        why = self.refusal(key, slot, ahead)
        if why:
            return why
        value = _plain(value)
        try:
            files = {} if given is None else {os.path.abspath(os.fspath(given)):
                                              _sha256(Path(given))}
        except OSError as exc:
            return "The file cannot be read: %s." % exc
        holder = self._holder(self._place(key, slot))
        if slot == "atlas":
            holder["choices"].pop(_AHEAD, None)
            if ahead and not self._shared["mask"]["locked"]:
                holder["choices"][_AHEAD] = True
        if name in holder["choices"] and holder["choices"][name] == value and not files:
            return ""
        self._doomed += self._empty(self._place(key, slot))
        holder["choices"][name] = value
        holder["given"] = files or holder["given"]
        self.save()
        return ""

    def atlas_waits(self) -> bool:
        """Whether the atlas was chosen ahead of the mask and waits for it."""
        holder = self._shared["atlas"]
        return bool(holder["choices"].get(_AHEAD)) and not holder["locked"]

    def drop_waiting_atlas(self, forget: bool = True) -> None:
        """Forget the atlas that was chosen ahead of the mask; not ``forget``: it stays a choice
        that is no longer locked with the mask."""
        if self.atlas_waits():
            for name in (_AHEAD, "atlas") if forget else (_AHEAD,):
                self._shared["atlas"]["choices"].pop(name, None)
            self.save()

    def _lock_waiting_atlas(self) -> None:
        """The mask was locked: so is the atlas that was chosen ahead of it."""
        holder = self._shared["atlas"]
        if self._shared["mask"]["locked"] and holder["choices"].pop(_AHEAD, None):
            self._stamp(holder)
            holder["locked"] = True

    def start(self, key: str, slot: str, ahead: bool = False) -> Tuple[Optional[Run], str]:
        """Run a step, or reserve the study for "edit" independently of the step locks."""
        why = self.refusal(key, slot, ahead) or (_WAIT if self._run is not None else "")
        if why:
            return None, why
        self._run = Run(key, slot, uuid.uuid4().hex)
        return self._run, ""

    def cancel(self, run: Run) -> None:
        """The step is as before the run."""
        if self._run == run:
            self._run = None

    def finish(self, run: Run, result: Mapping[str, Any],
               arrays: Optional[Mapping[str, np.ndarray]] = None,
               paths: Sequence[PathLike] = (), look: bool = False) -> str:
        """Take the result of a run, whichever scan is shown by now.

        The step locks itself unless ``look`` or it is an alignment. ``paths`` are result
        files already in the cache folder.
        """
        if self._run != run:
            return "This run was canceled."
        if run.slot == "edit":
            return "End the edit before replacing the mask."
        self._run = None
        place = self._place(run.key, run.slot)
        holder = self._holder(place)
        made: List[Path] = []
        if not self.remembers:
            arrays, paths = None, ()
        try:
            if arrays:
                folder = self.cache_dir / (place[0] or self.study_id)
                folder.mkdir(parents=True, exist_ok=True)
                made.append(folder / ("%s-%s.npz" % (run.slot, run.id)))
                np.savez(str(made[0]), **dict(arrays))
            entries = []
            for path in made + [Path(os.path.abspath(os.fspath(p))) for p in paths]:
                entries.append({"path": path.relative_to(self.cache_dir).as_posix(),
                                "size": path.stat().st_size, "sha256": _sha256(path)})
        except (OSError, ValueError) as exc:
            for path in made:
                if path.exists():
                    path.unlink()
            return "The result could not be kept: %s." % exc
        self._doomed += self._empty(place)
        holder.update(result=_plain(result), files=entries)
        self._stamp(holder)
        if run.slot == "align":
            holder["under"] = self._ids()
        elif not look and run.slot != "t2a":
            holder["locked"] = True
            if run.slot == "mask":
                self._lock_waiting_atlas()
        self.save()
        return ""

    def _stamp(self, holder: Dict[str, Any]) -> None:
        holder.update(id=uuid.uuid4().hex, brkraw_fmri=__version__,
                      time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))

    def lock(self, key: str, step: str) -> str:
        """"Confirm" (or "Continue" of a step that runs nothing)."""
        why = self.refusal(key, step)
        if why:
            return why
        holder = self._holder(self._place(key, step))
        if step in ("mask",) + _AFTER_ALIGN and holder["result"] is None:
            return "%s has no result yet." % TITLES[step]
        if step == "atlas" and "atlas" not in holder["choices"]:
            return "Choose an atlas, or none."
        if step == "align":
            shared = self._shared["t2a"]
            if (self._shared["atlas"]["choices"].get("atlas") is not None
                    and shared["result"] is None):
                return "Align the atlas first."
            if shared["result"] is not None:
                shared["locked"] = True
            holder["under"] = self._ids()
        if not holder["id"]:
            self._stamp(holder)
        holder["locked"] = True
        if step == "mask":
            self._lock_waiting_atlas()
        self.save()
        return ""

    def pass_over(self, key: str) -> str:
        """"No mask, no atlas": steps 1a to 1c are locked empty, for every scan of the study."""
        why = self.refusal(key, "mask")
        if why:
            return why
        self._doomed += self._empty(("", "mask"))
        for slot, name, value in (("mask", "passed", True), ("atlas", "passed", True)):
            holder = self._shared[slot]
            holder["choices"][name] = value
            self._stamp(holder)
            holder["locked"] = True
        self.save()
        return ""

    # -- the one reset --------------------------------------------------------------

    def _plan(self, key: str, step: str, shared_too: bool = False) -> List[Tuple[Place, str]]:
        """What a reset of ``step`` does: "open" (unlock, keep the result) or "empty".

        ``shared_too`` is for "align": the atlas to the anatomy, not only this scan.
        """
        keys = list(self._scans)
        if self.passed and step in ("atlas", "align"):
            step = "mask"  # step 1 was passed over as one

        def later(who: Sequence[str]) -> List[Tuple[Place, str]]:
            return [((k, s), "empty") for k in who for s in SCAN_SLOTS[1:]]

        def others() -> List[Tuple[Place, str]]:
            """The other scans that used the alignment of the atlas."""
            return [((k, s), what) for k in keys
                    if k != key and self._scans[k]["align"]["locked"]
                    for s, what in [("align", "open")] + [(s, "empty") for s in _AFTER_ALIGN]]

        shared = self._shared["t2a"]["result"]
        if step == "mask":
            return ([(("", "mask"), "empty"), (("", "atlas"), "open"), (("", "t2a"), "empty")]
                    + later(keys))
        if step == "atlas":
            return [(("", "atlas"), "open"), (("", "t2a"), "empty")] + later(keys)
        # an atlas that lies where this scan lies goes with the alignment of this scan
        follows = shared is not None and shared.get("from") == key
        if step == "align" and shared_too:
            used = others() if shared is not None else []
            return [(("", "t2a"), "empty")] + later([key] if key else []) + used
        if step == "align":
            plan = later([key])
            return plan + ([(("", "t2a"), "empty")] + others() if follows else [])
        if step in MODES:
            return [((key, step), "empty")]
        if step == "preprocess":
            return [((key, s), "empty") for s in _AFTER_ALIGN]
        plan = [((key, "scan"), "open")] + later([key])
        if follows:
            plan += [(("", "t2a"), "empty")] + others()
        return plan

    def _can_reset(self, key: str, step: str, shared_too: bool = False) -> str:
        if self.read_only:
            return _LOOK_ONLY
        if any(self._running(place[0] or key, _STEP[place[1]])
               for place, _what in self._plan(key, step, shared_too)):
            return _WAIT
        locked = self._locked(key, step)
        if step == "align" and shared_too:
            locked = locked or self._shared["t2a"]["locked"]
        return "" if locked else "%s is not locked." % TITLES[step]

    def lost(self, key: str, step: str, shared_too: bool = False) -> List[str]:
        """What a reset of ``step`` takes away, one line each, for the question."""
        return self._lines(self._plan(key, step, shared_too))

    def _lines(self, plan: Sequence[Tuple[Place, str]]) -> List[str]:
        out = []
        for (scope, slot), what in plan:
            holder = self._holder((scope, slot))
            if not (holder["locked"] or holder["result"] is not None):
                continue
            who = self._labels[scope] if scope else "the study"
            out.append("%s of %s: %s"
                       % (TITLES[slot], who, "open again" if what == "open" else "removed"))
        return out

    def reset(self, key: str, step: str, shared_too: bool = False) -> str:
        """"Reset...": the step is open with its choices, the later ones are empty.

        For "align" the default is "This scan"; ``shared_too`` is "Atlas to anatomy
        (shared)", which reopens the alignment of every scan that used it.
        """
        why = self._can_reset(key, step, shared_too)
        if why:
            return why
        for place, what in self._plan(key, step, shared_too):
            self._doomed += self._apply(place, what)
        if not self.passed:  # it is taken back with the reset
            for slot in ("mask", "atlas"):
                self._shared[slot]["choices"].pop("passed", None)
        self.save()
        return ""

    def _axes_plan(self) -> List[Tuple[Place, str]]:
        """What lies in the axes of the study: all from the mask on, of every scan."""
        plan = self._plan("", "mask")
        return [one for one in plan if one[0][0]] if self.passed else plan

    def lost_axes(self) -> List[str]:
        """What :meth:`turn_axes` takes away, one line each; [] when there is no result."""
        plan = self._axes_plan()
        if not any(self._holder(place)["result"] is not None for place, _what in plan):
            return []
        return self._lines(plan)

    def turn_axes(self, keep_atlas: bool) -> str:
        """The axes of the study are others: every result from the mask on goes, locked or not, and
        so does a place set by hand. Not ``keep_atlas``: the choice of the atlas goes too."""
        why = _LOOK_ONLY if self.read_only else _WAIT if self._run is not None else ""
        if why:
            return why
        for place, what in self._axes_plan():
            self._doomed += self._apply(place, what)
            self._holder(place)["choices"].pop("start", None)
        if not keep_atlas:
            for name in (_AHEAD, "atlas"):
                self._shared["atlas"]["choices"].pop(name, None)
        self.save()
        return ""

    def _apply(self, place: Place, what: str) -> List[Path]:
        if what == "open":
            self._holder(place)["locked"] = False
            return []
        return self._empty(place)

    def _empty(self, place: Place) -> List[Path]:
        """Take the result of a holder; returns its files. The choices stay.

        An alignment made by hand stays as the start value "start", never as the result.
        """
        holder = self._holder(place)
        result = holder["result"]
        if result is not None and result.get("how") == _BY_HAND:
            holder["choices"]["start"] = result
        doomed = [self.cache_dir / f["path"] for f in holder["files"]]
        holder.update(locked=False, result=None, files=[], under={}, id="", time="",
                      brkraw_fmri="")
        return doomed

    # -- the manifests ---------------------------------------------------------------

    def save(self) -> bool:
        """Write the manifests; False when one could not be written (the former one stays).

        Result files that are no longer named are removed only after all were written.
        """
        if self.read_only or not self._token:
            return False
        try:
            if "" not in self._unreadable:
                write_manifest(self.path, {"study": self.study_id, "window": self._shared})
            for key, holders in self._scans.items():
                if key not in self._unreadable:
                    session = self._sessions[key]
                    session.window.update(study=self.study_id, steps=holders)
                    session.save()
        except (OSError, SessionFileError) as exc:
            line = "The work could not be remembered: %s." % exc
            if line not in self.lines:
                self._note(line)
            return False
        doomed, self._doomed = self._doomed, []
        self._remove(doomed)
        return True

    def _in_cache(self, path: Path) -> bool:
        return Path(os.path.realpath(self.cache_dir)) in Path(os.path.realpath(path)).parents

    def _remove(self, files: Sequence[Path]) -> None:
        for path in files:
            if self._in_cache(path):
                try:
                    path.unlink()
                except OSError:
                    logger.debug("not removed: %s", path, exc_info=True)

    def _listed(self, key: Optional[str]) -> List[Path]:
        """The result files of a scan (None: of the study) that are in the cache folder."""
        places = [(k, s) for k in self._scans for s in SCAN_SLOTS if key in (None, k)]
        if key is None:
            places += [("", s) for s in SHARED]
        paths = [self.cache_dir / f["path"] for p in places for f in self._holder(p)["files"]]
        return [p for p in paths if self._in_cache(p) and p.is_file()]

    def cache_size(self, key: Optional[str] = None) -> int:
        """Bytes of result files that :meth:`clear` of a scan (None: the study) frees."""
        return sum(path.stat().st_size for path in self._listed(key))

    def clear(self, key: Optional[str] = None) -> str:
        """"Clear the cache" of one scan, or (None) of the study."""
        if self.read_only:
            return _LOOK_ONLY
        if self._run is not None:
            return _WAIT
        files = self._listed(key)
        keys = list(self._scans) if key is None else [key]
        manifests = [self.cache_dir / ("session-%s.json" % k) for k in keys]
        if key is None:
            manifests.append(self.path)
            self._shared = {slot: _blank() for slot in SHARED}
        for k in keys:
            found = self._shared["t2a"]["result"]
            if found is not None and found.get("from") == k:  # others used it
                for place, what in self._plan(k, "scan"):
                    files += self._apply(place, what)
            self._scans[k] = {slot: _blank() for slot in SCAN_SLOTS}
        self._remove(files + manifests)
        for k in keys:
            self._unreadable.discard(k)
            self._sessions[k] = Session(self._sessions[k].identity,
                                        self.cache_dir if self.remembers else None)
        if key is None:
            self._unreadable.discard("")
        self.save()
        return ""
