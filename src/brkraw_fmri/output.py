"""Saved results of a study as a BIDS derivatives folder (BIDS 1.11.2).

Layout below the root that :func:`study_root` proposes::

    dataset_description.json  history.tsv  summary.tsv  .bidsignore  session.json
    sub-<label>[/ses-<label>]/func/<entities>_<desc and suffix> (pages under figures/)
    ..._desc-settings_provenance.json  ..._desc-settings_log.txt   (one of each per scan)

One folder holds one result per scan; other settings need another folder. The provenance files are
the one truth: a scan is saved when its provenance file is in place. ``history.tsv`` and
``summary.tsv`` are written from them after every save and can be deleted at any time. A table that
is not what was written last (``.brkraw-fmri-tables.json`` keeps the sha256) is renamed to
``<table>-edited-<time>.tsv`` first. When a file of someone else has that JSON name, the tables are
not written.

A save (:func:`save_scan`) writes all its files into one new folder ``.brkraw-fmri-<random>`` and
renames them into place, the provenance file last. A call removes only what it made itself, known
from a list in memory and still the same file. A save that fails removes its files; one that is
killed leaves them, and the next save names them and does not touch them. The raw data of a study
are only read. A link in the place of a folder or file to write is refused, one below the root is
never followed: :func:`_open_in` opens every file of the folder that is read.
Images are stored as float32 (about seven digits), whole numbers and masks as integers; a float64
array is read back with that precision.
``.brkraw-fmri.lock`` is what a writer locks; it is empty and never removed.

``.bidsignore`` lists ``*_desc-confounds_timeseries.tsv`` because the BIDS validator has no
rule for that name, which is in common use and therefore kept.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import tempfile
import threading
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence,
                    Tuple, Union)

import nibabel as nib
import numpy as np

from . import __version__
from .preprocess import smoothing_code

__all__ = [
    "OutputError", "RefusedError", "NotWritableError", "SessionError",
    "StudyRoot", "History", "Labels", "Entities", "MODES", "STEPS", "QC_STAGES",
    "output_places", "study_root", "labels", "stem", "scan_label", "propose_names",
    "check_names", "save_scan", "settings_hash", "input_hashes",
    "read_history", "read_session", "write_session",
    "file_name", "write_dataset_description", "summary",
]

PathLike = Union[str, "os.PathLike[str]"]

MODES = ("task", "rest")
_STEPS_OF = {
    "task": ("1_mask-atlas", "2_preprocess", "3_qc", "4_glm", "template-space"),
    "rest": ("1_mask-atlas", "2_preprocess", "3_qc", "4_maps", "template-space"),
}
STEPS = ("1_mask-atlas", "2_preprocess", "3_qc", "4_glm", "4_maps", "template-space")
QC_STAGES = ("before", "after")
BIDS_VERSION = "1.11.2"
_NAME = "brkraw-fmri"
_WRITER = "brkraw_fmri.output"
_FORMAT = 1
_PROVENANCE = "_desc-settings_provenance.json"
_LOG = "_desc-settings_log.txt"
_HISTORY_COLUMNS = ("when", "scan_id", "reco_id", "sub", "ses", "task", "acq", "run",
                    "settings_hash", "version", "states", "decision", "note")
#: Columns of the history of the earlier ``scan-<id>_<mode>`` form, which is only read.
_OLD_HISTORY_COLUMNS = ("when", "scan", "step", "state", "settings_hash", "version", "decision",
                        "note")
_SUMMARY_FIRST = ("scan_id", "reco_id", "sub", "ses", "task", "run", "qc_stage")
_BREAKS = re.compile("[\t\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]+")
_LABEL = re.compile(r"[A-Za-z0-9]+")
_SUBJECT = re.compile(r"sub-[A-Za-z0-9]+")
_SESSION = re.compile(r"ses-[A-Za-z0-9]+")
_FUNC = re.compile("func")
_STEM = re.compile(r"(sub-[A-Za-z0-9]+(?:_ses-[A-Za-z0-9]+)?_task-[A-Za-z0-9]+"
                   r"(?:_acq-[A-Za-z0-9]+)?(?:_run-[0-9]+)?)_")
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_QC_FILE = re.compile(r"_desc-qc(before|after)_")
_NAME_MAX = 255
_LOCK = ".brkraw-fmri.lock"
_TMP = ".brkraw-fmri-"  # start of the name of the folder that a call writes in
_TMP_FOLDER = re.compile(re.escape(_TMP) + "[a-z0-9_]{8}")  # as tempfile.mkdtemp names it
_TABLES = ".brkraw-fmri-tables.json"  # the mark, and {table: [sha256 of what this module wrote]}
#: Only names that the BIDS validator (3.1.0) refuses, with their JSON files; never a bold, mask,
#: dseg or event file or the JSON file of one.
_BIDSIGNORE = """\
history.tsv
summary.tsv
history-edited-*.tsv
summary-edited-*.tsv
**/figures
*_statmap.nii.gz
*_statmap.json
*_map.nii.gz
*_map.json
*_qc.json
*_provenance.json
*_log.txt
*_motion.tsv
*_desc-confounds_timeseries.tsv
*_relmat.tsv
*_xfm.*
*_desc-specificity.tsv
*_desc-specificity.json
*_desc-ica_components.nii.gz
*_desc-ica_components.json
*_desc-ica_timeseries.tsv
*_desc-ica_labels.tsv
*_desc-perievent_timeseries.tsv
*_desc-dynfc.tsv
*_desc-graph.tsv
*_desc-spectra.tsv
*_desc-report.*
"""


class OutputError(ValueError):
    """A request this module refuses."""


class RefusedError(OutputError):
    """Something this module did not write stands where it would rename, remove or overwrite."""


class NotWritableError(OutputError):
    """No folder for the results can be written."""


class SessionError(OutputError):
    """``session.json`` is damaged, of an unknown version or has a wrong entry."""


@dataclass(frozen=True)
class StudyRoot:
    """Result folder of a study: ``rule`` is override, study, read-only, zip or nifti."""

    path: Path
    rule: str
    reason: str

    def __fspath__(self) -> str:
        return str(self.path)


@dataclass(frozen=True)
class History:
    """Lines of ``history.tsv``: ``damaged`` holds (line number, text) of lines that do not parse."""

    rows: List[Dict[str, str]]
    damaged: List[Tuple[int, str]]


# -- folders ------------------------------------------------------------------

def _is_nifti(name: str) -> bool:
    return name.lower().endswith((".nii", ".nii.gz"))


def _strip_nifti(name: str) -> str:
    for ext in (".nii.gz", ".nii"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name


def _usable(folder: Path) -> bool:
    """Whether ``folder`` can be created and written, found out without creating anything."""
    try:
        if any(len(os.fsencode(part)) > _NAME_MAX for part in folder.parts[1:]):
            return False
        probe = folder
        while not os.path.lexists(probe) and probe != probe.parent:
            probe = probe.parent
        return probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)
    except OSError:
        return False


def output_places(source: PathLike) -> List[Path]:
    """Result folders of ``source`` without an override, writable or not, in the order of
    :func:`study_root`: for a study folder beside it, then inside it. Nothing is created.
    """
    src = Path(os.path.abspath(os.path.expanduser(os.fspath(source))))
    if not src.exists():
        raise OutputError(f"no such study or file: {src}")
    is_dir = src.is_dir()
    is_nifti = not is_dir and _is_nifti(src.name)
    if not is_dir and not is_nifti and not zipfile.is_zipfile(src):
        raise OutputError(f"not a study folder, zipped study or NIfTI: {src}")
    sub = Path("derivatives") / _NAME
    if is_nifti:
        return [src.parent / sub]
    name = src.name
    if not is_dir:
        for ext in (".zip", ".pvdatasets"):
            if name.lower().endswith(ext):
                name = name[: -len(ext)]
                break
    beside = src.parent / f"{name}_derivatives" / _NAME
    return [beside, src / sub] if is_dir else [beside]


def _foreign(folder: Path) -> bool:
    """Whether ``folder`` holds a ``dataset_description.json`` that is not ours."""
    path = folder / "dataset_description.json"
    try:
        if not os.path.lexists(path):
            return False
        data = _json_in(folder, path)
        return not any(entry["Name"] == _NAME for entry in data["GeneratedBy"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return True


def _sealed(path: Path) -> Optional[Path]:
    """The dataset of another project that ``path`` would be a part of, or None.

    That is a foreign dataset at or above ``path`` below a ``derivatives`` folder, or one that
    stands in a ``derivatives`` folder above ``path``. Both ``path`` as given and the place that
    the links above it lead to are judged.
    """
    for place in dict.fromkeys((path, Path(os.path.realpath(path)))):
        for folder in (place, *place.parents):
            if "derivatives" in folder.parts and _foreign(folder):
                return folder
            if folder.name == "derivatives" and folder != place:
                try:
                    children = sorted(folder.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.is_dir() and _foreign(child):
                        return child
    return None


def _sealed_reason(path: Path, other: Path) -> str:
    return (f"not written to {path}: it is part of a project with the dataset {other}, "
            "which brkraw-fmri did not make; choose a folder outside that project")


def study_root(source: PathLike, override: Optional[PathLike] = None) -> StudyRoot:
    """Folder the results of ``source`` (study folder, zipped study or NIfTI) go to.

    The folder beside the study is proposed, the one inside it when that cannot be written.
    An absolute ``override`` is taken as it is; a relative one (config ``fmri.output_dir``)
    replaces ``derivatives/brkraw-fmri``. A folder inside a project that another program's
    dataset marks is refused. Nothing is created.
    """
    places = output_places(source)  # refuses a source that is no study, zip or NIfTI
    src = Path(os.path.abspath(os.path.expanduser(os.fspath(source))))
    is_dir = src.is_dir()
    is_nifti = not is_dir and _is_nifti(src.name)
    sub = Path("derivatives") / _NAME
    given = override is not None and str(os.fspath(override)).strip() != ""
    if given:
        over = Path(os.path.expanduser(os.fspath(override)))
        if over.is_absolute():
            path = Path(os.path.normpath(over))
            _check_override(src, path, is_dir)
            other = _sealed(path)
            if other is not None:
                raise RefusedError(_sealed_reason(path, other))
            if not _usable(path):
                raise NotWritableError(f"cannot write the results; tried: {path}")
            return StudyRoot(path, "override", "the folder given by the user")
        if ".." in over.parts or not over.parts:
            raise OutputError(f"a relative output folder must stay below the study: {override}")
        sub = over

    if is_nifti:
        path = src.parent / sub if given else places[0]
        candidates = [(path, "nifti", "a NIfTI file: the folder beside it")]
    else:
        beside = places[0].parent / sub if given else places[0]
        candidates = [(beside, "beside" if is_dir else "zip",
                       "beside the study" if is_dir
                       else "the study is zipped: a folder beside it")]
        if is_dir and os.access(src, os.W_OK | os.X_OK):
            inside = src / sub if given else places[1]
            candidates.append((inside, "study", "inside the study: beside it cannot be written"))
    refused = []
    for path, rule, reason in candidates:
        if given:
            _check_override(src, path, is_dir)
        other = _sealed(path)
        if other is not None:
            refused.append(_sealed_reason(path, other))
        elif _usable(path):
            if given:
                rule, reason = "override", f"the output folder given by the user ({reason})"
            return StudyRoot(path, rule, reason)
    if refused:
        raise RefusedError("; ".join(refused))
    tried = [c[0] for c in candidates]
    if is_dir and len(candidates) == 1:
        tried.append(src / sub)
    raise NotWritableError("cannot write the results; tried: " + ", ".join(str(p) for p in tried))


def _check_override(src: Path, path: Path, is_dir: bool) -> None:
    """The results must not be mixed into the study folder itself or into one of its scans."""
    if not is_dir:
        return
    real, study = Path(os.path.realpath(path)), Path(os.path.realpath(src))
    if real == study or (study in real.parents and real.relative_to(study).parts[0].isdigit()):
        raise OutputError(f"the output folder would be inside the raw data: {path}")


def _plain_name(name: str, what: str) -> str:
    if (not name or name in (".", "..") or "/" in name or "\\" in name or os.path.isabs(name)
            or re.match(r"[A-Za-z]:", name) or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or _BREAKS.search(name)):
        raise OutputError(f"refused {what}: {name!r}")
    return name


def _scan_key(scan: Any) -> Tuple[str, bool]:
    """(scan id or NIfTI stem, whether it is a scan id)."""
    if isinstance(scan, (int, np.integer)) and not isinstance(scan, bool):
        if scan < 0:
            raise OutputError(f"refused scan id: {scan}")
        return str(int(scan)), True
    if not isinstance(scan, (str, PurePath)):
        raise OutputError(f"refused scan: {scan!r}")
    name = _plain_name(str(scan), "scan name")
    if re.fullmatch(r"[0-9]+", name):
        return str(int(name)), True
    return _plain_name(_strip_nifti(name), "scan name"), False


# -- labels and names of scans ------------------------------------------------

def _strict_label(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise OutputError(f"{what} takes letters and digits only, not {value!r}")
    return value


@dataclass(frozen=True)
class Labels:
    """Subject and session of a study; the subject is needed, the session is not."""

    subject: str
    session: Optional[str] = None

    def __post_init__(self) -> None:
        _strict_label(self.subject, "the subject label")
        if self.session is not None:
            _strict_label(self.session, "the session label")


@dataclass(frozen=True)
class Entities:
    """task-, run- and acq- of one scan."""

    task: str
    run: Optional[str] = None
    acq: Optional[str] = None

    def __post_init__(self) -> None:
        _strict_label(self.task, "the task label")
        if self.acq is not None:
            _strict_label(self.acq, "the acq label")
        run = self.run
        if run is None:
            return
        if isinstance(run, (int, np.integer)) and not isinstance(run, bool):
            run = str(int(run))
        if not isinstance(run, str) or not re.fullmatch(r"[0-9]+", run):
            raise OutputError(f"the run label takes digits only, not {self.run!r}")
        object.__setattr__(self, "run", run)


def labels(subject: str, session: Optional[str] = None) -> Labels:
    """The checked labels of a study; an empty session means none."""
    return Labels(subject, session if session != "" else None)


def stem(who: Labels, entities: Entities) -> str:
    """The entities that start every file name of a scan, in the order of BIDS."""
    pairs = (("sub", who.subject), ("ses", who.session), ("task", entities.task),
             ("acq", entities.acq), ("run", entities.run))
    return "_".join(f"{key}-{value}" for key, value in pairs if value is not None)


def _identity_text(identity: Tuple[Any, ...]) -> str:
    if identity[0] == "name":
        return str(identity[1])
    return f"scan {identity[1]}" + ("" if identity[2] == 1 else f" reco {identity[2]}")


def scan_label(scan: Any, entities: Entities, reco_id: int = 1) -> str:
    """For a table: ``scan 12: task-stim run-1``; ``scan`` is a scan id or a NIfTI name."""
    key, numbered = _scan_key(scan)
    return _label_of(("scan", key, reco_id) if numbered else ("name", key), entities)


def _label_of(identity: Tuple[Any, ...], entities: Entities) -> str:
    parts = [f"task-{entities.task}"]
    if entities.acq is not None:
        parts.append(f"acq-{entities.acq}")
    if entities.run is not None:
        parts.append(f"run-{entities.run}")
    return f"{_identity_text(identity)}: {' '.join(parts)}"


def propose_names(scans: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int], Entities]:
    """Proposed entities per ``(scan_id, reco_id)``.

    Each entry has ``scan_id``, ``reco_id``, ``protocol``, ``mode`` and, when a map or dataset
    of brkraw-bids names the raw files of the scan, ``task``, ``run`` and ``acq``, which are
    then taken. Else the task is "rest" or the protocol, and ``run`` counts the scans of one
    task in the order of their scan ids.
    """
    out: Dict[Tuple[int, int], Entities] = {}
    rest: List[Tuple[Tuple[int, int], str, Optional[str]]] = []
    taken = set()
    for entry in scans:
        key = (int(entry["scan_id"]), int(entry.get("reco_id", 1)))
        acq = entry.get("acq") or None
        if entry.get("task"):
            out[key] = Entities(entry["task"], entry.get("run"), acq)
            if out[key].run is not None:
                taken.add((out[key].task.lower(), acq, int(out[key].run)))
            continue
        if entry.get("mode") == "rest":
            task = "rest"
        else:
            task = re.sub(r"[^A-Za-z0-9]", "", str(entry.get("protocol") or "")) or "task"
        rest.append((key, task, acq))
    for key, task, acq in sorted(rest, key=lambda item: item[0]):
        run = 1
        while (task.lower(), acq, run) in taken:
            run += 1
        taken.add((task.lower(), acq, run))
        out[key] = Entities(task, run, acq)
    return {key: out[key] for key in sorted(out)}


def check_names(names: Mapping[Any, Entities]) -> List[str]:
    """Every pair of scans that would get the same file names, one line each.

    ``names`` maps ``(scan_id, reco_id)`` or a NIfTI name to the entities of the scan.
    """
    seen: Dict[tuple, List[Any]] = {}
    out: List[str] = []
    for key, entities in names.items():
        run = None if entities.run is None else int(entities.run)
        same = (entities.task.lower(), (entities.acq or "").lower(), run)
        for other in seen.get(same, ()):
            first, second = (_identity_text(("scan", *k) if isinstance(k, tuple) else ("name", k))
                             for k in (other, key))
            tail = "".join(f" {a}-{b}" for a, b in (("acq", entities.acq), ("run", entities.run))
                           if b is not None)
            out.append(f"{first} and {second} would both be task-{entities.task}{tail}")
        seen.setdefault(same, []).append(key)
    return out


# -- JSON and hashes ----------------------------------------------------------

def _plain(value: Any, nan_to_null: bool) -> Any:
    """``value`` as JSON types; NaN and infinity become None or are refused."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), nan_to_null)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        if nan_to_null:
            return None
        raise OutputError("NaN and infinity cannot be hashed")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise OutputError(f"keys must be text: {key!r}")
            out[key] = _plain(item, nan_to_null)
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(item, nan_to_null) for item in value]
    if isinstance(value, PurePath):
        return value.as_posix()
    raise OutputError(f"not a JSON value: {type(value).__name__}")


def _json_text(value: Any) -> str:
    return json.dumps(_plain(value, True), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def settings_hash(settings: Mapping[str, Any], inputs: Mapping[str, Any]) -> str:
    """12 hex digits of the canonical JSON of settings and inputs (see :func:`input_hashes`)."""
    text = json.dumps(_plain({"settings": settings, "inputs": inputs}, False), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:12]


def _check_links(root: Path, path: Path) -> None:
    """Refuse a link at ``path`` or in a folder between it and the results folder ``root``."""
    for part in path.relative_to(root).parts:
        root = root / part
        if root.is_symlink():
            raise RefusedError(f"a link, not followed: {root}")


def _open_in(root: Path, path: Path, image: bool = False) -> Any:
    """Open the file ``path`` of the results folder ``root`` (bytes or NIfTI): the one way to."""
    _check_links(root, path)
    return nib.load(str(path), mmap=False) if image else open(path, "rb")


def _read_in(root: Path, path: Path) -> bytes:
    with _open_in(root, path) as fh:
        return fh.read()


def _json_in(root: Path, path: Path) -> Any:
    return json.loads(_read_in(root, path).decode("utf-8"))


def _sha256_in(root: Path, path: Path) -> str:
    with _open_in(root, path) as fh:
        return "sha256:" + _sha256(fh)


def _sha256(fh: Any) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: fh.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _sha256_input(path: Path) -> str:
    """Of a file of the user, wherever it is: a link is followed."""
    with open(path, "rb") as fh:
        return _sha256(fh)


def input_hashes(inputs: Mapping[str, Any]) -> Dict[str, str]:
    """``{name: "sha256:<hex>"}`` of input files or folders; values already in that form are kept."""
    out: Dict[str, str] = {}
    for name, value in inputs.items():
        if isinstance(value, str) and _HASH.fullmatch(value):
            out[name] = value
            continue
        path = Path(os.fspath(value))
        if path.is_dir():
            digest = hashlib.sha256()
            for rel in _entries(path):  # raises when a folder in it cannot be listed
                if (path / rel).is_file():
                    digest.update(os.fsencode(rel) + b"\0"
                                  + _sha256_input(path / rel).encode("ascii") + b"\n")
            out[name] = "sha256:" + digest.hexdigest()
        else:
            out[name] = "sha256:" + _sha256_input(path)
    return out


# -- writing ------------------------------------------------------------------

_THREAD_LOCKS: Dict[str, threading.Lock] = {}  # by the path of the root


def _check_plain(path: Path, folder: bool = False) -> None:
    """Refuse a link at ``path``, or something else than a regular file (or ``folder``)."""
    if path.is_symlink() or (os.path.lexists(path)
                             and not (path.is_dir() if folder else path.is_file())):
        raise RefusedError(f"a link or not a {'folder' if folder else 'regular file'}, "
                           f"left untouched: {path}")


@contextlib.contextmanager
def _locked(root: Path) -> Iterator[None]:
    """Make ``root`` and hold its lock file: one writer at a time, of all threads and processes.

    The file is never removed: the lock of a removed file excludes nobody. A process must not open
    it a second time, because closing it would release the lock.
    """
    with _THREAD_LOCKS.setdefault(os.path.realpath(root), threading.Lock()):
        root.mkdir(parents=True, exist_ok=True)
        _check_plain(root / _LOCK)
        fd = os.open(root / _LOCK, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o666)
        try:
            if os.name == "nt":  # pragma: no cover - Windows
                import msvcrt
                while True:
                    with contextlib.suppress(OSError):  # after 10 s
                        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                        break
            else:
                import fcntl
                fcntl.lockf(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # releases the lock


def _file_id(path: Path) -> Tuple[int, ...]:
    """What tells a file from another one of the same name; a rename keeps it."""
    found = os.lstat(path)
    return found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns


class _Call:
    """What one call made, kept in memory: :meth:`clear` removes this and nothing else."""

    def __init__(self, root: Path) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix=_TMP, dir=root))
        self.made: Dict[Path, Tuple[int, ...]] = {}  # files, in tmp and in place
        self.folders = [self.tmp]                    # in tmp and in place

    def _own(self, path: Path) -> None:
        with contextlib.suppress(OSError):  # nothing was written
            self.made[path] = _file_id(path)

    @contextlib.contextmanager
    def new(self, path: Path) -> Iterator[None]:
        """The block writes ``path`` in tmp; what is there after it, whole or not, is ours."""
        if os.path.lexists(path):
            raise RefusedError(f"not overwritten, a file of this name is there: {path}")
        try:
            yield
        finally:
            self._own(path)

    def write(self, name: str, text: str) -> Path:
        path = self.tmp / name
        fh = open(path, "xb")  # a file that is there is not ours
        try:
            with fh:
                fh.write(text.encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            self._own(path)
        return path

    def folder(self, path: Path) -> None:
        try:
            path.mkdir()
            self.folders.append(path)
        except FileExistsError:
            _check_plain(path, folder=True)

    def place(self, name: str, target: Path) -> None:
        """Rename the file ``name`` of tmp to ``target``, where nothing may be."""
        if os.path.lexists(target):
            raise RefusedError(f"not overwritten, a file of this name is there: {target}")
        source = self.tmp / name
        self.made[target] = self.made[source]
        os.rename(source, target)
        del self.made[source]  # whatever has this name from now on is not ours

    def replace(self, name: str, text: str, known: Sequence[str]) -> None:
        """Write the file ``name`` of the root anew: the one way to replace a file.

        One that is there must have a sha256 of ``known``, else it is left and this is refused.
        """
        source, target = self.write(name, text), self.tmp.parent / name
        _check_plain(target)
        if os.path.lexists(target) and _sha256_in(self.tmp.parent, target) not in known:
            raise RefusedError(f"changed by someone else, left untouched: {target}")
        os.replace(source, target)
        del self.made[source]

    def keep(self) -> None:
        """What is in place stays, whatever comes."""
        self.made = {f: i for f, i in self.made.items() if self.tmp in f.parents}
        self.folders = [f for f in self.folders if self.tmp in (f, f.parent)]

    def _unlink(self, path: Path) -> None:
        """The one way to remove a file: only the very file that this call made."""
        if _file_id(path) == self.made[path]:
            path.unlink()

    def clear(self) -> None:
        left = []
        for remove, paths in ((self._unlink, list(self.made)), (Path.rmdir, self.folders)):
            for path in reversed(paths):
                try:
                    remove(path)
                except FileNotFoundError:
                    pass
                except OSError as exc:  # also a folder with a file of someone else
                    left.append(f"{path} ({exc.strerror or exc})")
        if left:
            warnings.warn("could not be removed, move it away: " + ", ".join(left), stacklevel=2)


@contextlib.contextmanager
def _writing(root: Path, check: Callable[[], None] = lambda: None) -> Iterator[_Call]:
    """The lock of ``root`` and a :class:`_Call`; what it placed goes again after an error.

    ``check`` runs before anything is made. When someone wrote here before, only its second run,
    with the lock, counts: the first may have met another save half done.
    """
    _check_plain(root, folder=True)
    try:
        check()
    except (OSError, RefusedError):
        if not os.path.lexists(root / _LOCK):
            raise
    with _locked(root):
        check()
        call = _Call(root)
        try:
            yield call
            call.keep()
        finally:
            call.clear()


def _description_text() -> str:
    return _json_text({
        "Name": "brkraw-fmri results",
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": _NAME, "Version": __version__}],
    })


def write_dataset_description(root: PathLike) -> Path:
    """``dataset_description.json`` of a BIDS derivatives folder; an existing one is not changed."""
    root = Path(os.path.abspath(os.fspath(root)))
    path = root / "dataset_description.json"
    with _writing(root) as call:
        if not os.path.lexists(path):
            call.write(path.name, _description_text())
            call.place(path.name, path)
    return path


# -- files of a save ----------------------------------------------------------

def _relative_name(name: str) -> Tuple[str, ...]:
    parts = tuple(str(name).split("/"))
    for part in parts:
        _plain_name(part, f"file name {name!r}, part")
    return parts


def _with_sidecars(names: Iterable[str]) -> List[str]:
    """``names`` and the JSON file of each NIfTI: all that :func:`_write_file` writes."""
    return sorted(n for name in names for n in
                  ((name, _strip_nifti(name) + ".json") if _is_nifti(name) else (name,)))


def _valid_tr(value: Any) -> float:
    try:
        tr = float(value)
    except (TypeError, ValueError):
        raise OutputError("a 4D image needs its TR in seconds (header facts or settings 'tr_s')") from None
    if not (math.isfinite(tr) and tr > 0):
        raise OutputError(f"the TR must be a positive number of seconds, not {value!r}")
    return tr


def _write_image(path: Path, data: Any, affine: Any, tr: Any, timed: bool = True) -> Optional[float]:
    arr = np.asarray(data)
    if arr.ndim not in (3, 4):
        raise OutputError(f"{path.name}: the array must be 3D or 4D")
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise OutputError(f"{path.name}: the affine must be a finite 4x4 matrix")
    if arr.dtype == bool:
        arr = arr.astype(np.uint8)
    elif arr.dtype.kind == "f":
        arr = arr.astype(np.float32)
    elif arr.dtype.kind in "iu" and arr.dtype.itemsize > 4:
        if arr.size and (arr.min() < -2 ** 31 or arr.max() >= 2 ** 31):
            raise OutputError(f"{path.name}: integer values do not fit in 32 bits")
        arr = arr.astype(np.int32)
    if not timed and arr.ndim != 4:
        raise OutputError(f"{path.name}: 'fourth_axis' is for a 4D array")
    seconds = _valid_tr(tr) if arr.ndim == 4 and timed else None
    img = nib.Nifti1Image(arr, matrix)
    if seconds is not None:
        img.header.set_zooms(tuple(img.header.get_zooms()[:3]) + (seconds,))
    if timed:
        img.header.set_xyzt_units("mm", "sec")
    else:  # no time axis: no TR and no time unit
        img.header.set_zooms(tuple(img.header.get_zooms()[:3]) + (0.0,))
        img.header.set_xyzt_units("mm")
    nib.save(img, str(path))
    return seconds


def _written_tr(root: Path, path: Path) -> Optional[float]:
    """TR of a NIfTI made by a writer function, whose header must already state mm and s."""
    header = _open_in(root, path, image=True).header
    if path.name.casefold().endswith("_xfm.nii.gz"):  # a warp field has no time axis
        return None
    shape = header.get_data_shape()
    space, time = header.get_xyzt_units()
    if space != "mm" or (len(shape) == 4 and time != "sec"):
        raise OutputError(f"{path.name}: the NIfTI header must state the units mm and s")
    return _valid_tr(header.get_zooms()[3]) if len(shape) == 4 else None


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else "n/a"
    return _BREAKS.sub(" ", str(value)) or "n/a"


def _table_text(rows: Sequence[Any], columns: Optional[Sequence[str]] = None) -> str:
    rows = list(rows)
    if columns is None:
        if not all(isinstance(r, Mapping) for r in rows):
            raise OutputError("a table without column names needs rows that are mappings")
        columns = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["\t".join(_cell(c) for c in columns)]
    for row in rows:
        if isinstance(row, Mapping):
            unknown = [k for k in row if k not in columns]
            if unknown:
                raise OutputError(f"table row has unknown columns: {unknown}")
            values = [row.get(c) for c in columns]
        else:
            values = list(row)
            if len(values) != len(columns):
                raise OutputError("table row and columns differ in length")
        lines.append("\t".join(_cell(v) for v in values))
    return "\n".join(lines) + "\n"


def _write_file(call: _Call, name: str, value: Any, settings: Mapping[str, Any],
                inputs: Mapping[str, str], sources: Sequence[str], task: str,
                scan: Mapping[str, Any]) -> None:
    """Write one entry of ``files``; a NIfTI also gets its JSON sidecar, with ``scan``."""
    path = call.tmp / name
    facts: Dict[str, Any] = {}
    tr: Optional[float] = None
    image = _is_nifti(path.name)
    if callable(value):
        with call.new(path):
            value(path)
        if path.is_symlink() or not path.is_file():
            raise OutputError(f"the writer of {path.name} wrote no file")
        if image:
            tr = _written_tr(call.tmp, path)
    elif image:
        if not (isinstance(value, tuple) and len(value) == 3):
            raise OutputError(f"{path.name}: give (array, affine, header facts) or a writer function")
        facts = dict(value[2] or {})
        axis = facts.pop("fourth_axis", "time")
        timed = axis == "time"
        if not timed and "tr_s" in facts:
            raise OutputError(f"{path.name}: a fourth axis that is not time has no TR")
        given = facts.pop("tr_s", settings.get("tr_s"))
        with call.new(path):
            tr = _write_image(path, value[0], value[1], given, timed)
        if not timed:
            facts["fourth_axis"] = str(axis)
    elif isinstance(value, str):
        call.write(name, value)
    elif isinstance(value, tuple) and len(value) == 2:
        call.write(name, _table_text(value[0], value[1]))
    elif isinstance(value, list):
        call.write(name, _table_text(value))
    else:
        raise OutputError(f"{path.name}: unknown kind of content: {type(value).__name__}")
    if not image:
        return
    side: Dict[str, Any] = {key: fact for key, fact in facts.items() if key != "sources"}
    side["Sources"] = facts.get("sources", settings.get("sources")) or list(sources)
    if tr is not None:
        side["RepetitionTime"] = tr
    if path.name.endswith(("_bold.nii.gz", "_bold.nii")):
        side.setdefault("SkullStripped", False)
        side.setdefault("TaskName", task)
    if path.name.endswith(("_mask.nii.gz", "_mask.nii")):
        side.setdefault("Type", "Brain")
    side["settings"] = {k: v for k, v in settings.items() if k != "session"}
    side["inputs"] = dict(inputs)
    side["versions"] = _versions()
    side.update(scan)
    call.write(_strip_nifti(name) + ".json", _json_text(side))


def _versions() -> Dict[str, str]:
    return {"brkraw_fmri": __version__, "numpy": np.__version__, "nibabel": nib.__version__,
            "python": platform.python_version(), "smoothing": smoothing_code()}


def _entries(folder: Path) -> List[str]:
    """Files and folders (``name/``) below ``folder``, links not followed."""
    def fail(error: OSError) -> None:
        raise error

    out: List[str] = []
    for base, dirs, files in os.walk(folder, onerror=fail):
        here = Path(base)
        for name in dirs:
            end = "" if (here / name).is_symlink() else "/"
            out.append((here / name).relative_to(folder).as_posix() + end)
        out.extend((here / name).relative_to(folder).as_posix() for name in files)
    return sorted(out)


# -- saving a scan ------------------------------------------------------------

def _identity(data: Mapping[str, Any]) -> Tuple[Any, ...]:
    """The scan of ``data``: ("scan", id, reco) of ``scan_id``/``reco_id``, or ("name", stem).

    Which of the two is given is the kind of the source, a ParaVision scan or a NIfTI; it is
    never guessed from the name, which may be ``12.nii.gz``.
    """
    scan_id, reco, name = data.get("scan_id"), data.get("reco_id"), data.get("name")
    if name is None and _is_int(scan_id):
        if not _is_int(reco) or scan_id < 0 or reco < 0:
            raise OutputError("a scan needs its scan_id and reco_id")
        return ("scan", str(int(scan_id)), int(reco))
    if scan_id is None and isinstance(name, str):
        return ("name", _plain_name(_strip_nifti(_plain_name(name, "scan name")), "scan name"))
    raise OutputError("the provenance must name the scan: scan_id and reco_id, or name")


def _in_sidecar(identity: Tuple[Any, ...]) -> Dict[str, Any]:
    """The scan as the sidecars of its images name it: the way back to the raw data."""
    if identity[0] == "name":
        return {"SourceName": identity[1]}
    return {"ParaVisionScanNumber": int(identity[1]), "ParaVisionRecoNumber": identity[2]}


def _damage(data: Any, stem_: str) -> Optional[str]:
    """Why a provenance file of the scan ``stem_`` cannot be used, or None."""
    damaged = "the provenance file is damaged"
    if not isinstance(data, dict) or data.get("written_by") != _WRITER:
        return "not a provenance file of brkraw-fmri"
    if data.get("format") != _FORMAT:
        return "a newer or unknown layout of the provenance file"
    files, steps = data.get("files"), data.get("steps")
    if not (isinstance(files, dict) and isinstance(steps, dict)):
        return damaged
    for name, digest in files.items():
        try:
            if name != stem_ + _LOG:
                _check_place(name, stem_)
        except OutputError:
            return f"the provenance file lists a file of another scan: {name!r}"
        if not (isinstance(digest, str) and _HASH.fullmatch(digest)):
            return damaged
    for step, one in steps.items():
        if not (step in STEPS and isinstance(one, dict)
                and isinstance(one.get("settings"), dict) and isinstance(one.get("inputs"), dict)
                and all(isinstance(v, str) for v in one["inputs"].values())
                and isinstance(one.get("state"), str) and isinstance(one.get("files"), list)
                and all(isinstance(n, str) and n in files for n in one["files"])):
            return damaged
    try:
        _identity(data)
        datetime.fromisoformat(data["time"]).timestamp()
        named = stem(Labels(data["sub"], data["ses"]),
                     Entities(data["task"], data["run"], data["acq"]))
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return damaged
    if named != stem_:
        return "the provenance file is of another scan than its name says"
    if not (data.get("mode") in MODES and isinstance(data.get("brkraw_fmri"), str)
            and isinstance(data.get("settings_hash"), str)
            and isinstance(data.get("qc_runs"), dict)):
        return damaged
    return None


def _func_folders(root: Path, failed: Optional[Callable[[OSError], None]] = None
                  ) -> Iterator[Path]:
    """Every ``func`` folder of a subject or session of ``root``; a link on the way is skipped.

    A folder that cannot be listed raises, or is given to ``failed``.
    """
    def inside(folder: Path, pattern: "re.Pattern[str]") -> List[Path]:
        try:
            with os.scandir(folder) as found:
                return sorted(Path(e.path) for e in found if pattern.fullmatch(e.name)
                              and e.is_dir(follow_symlinks=False))
        except OSError as exc:
            if failed is None:
                raise
            failed(exc)
            return []

    for subject in inside(root, _SUBJECT):
        for above in [subject, *inside(subject, _SESSION)]:
            yield from inside(above, _FUNC)


def _saved_in(root: Path, folder: Path) -> Iterator[Tuple[Path, Optional[dict], str]]:
    """(provenance file, its record or None, why it cannot be used) of every scan in ``folder``."""
    for path in sorted(folder.glob("*" + _PROVENANCE)):
        data, reason = None, None
        try:
            data = _json_in(root, path)
        except RefusedError:
            reason = "a link, not followed"
        except OSError as exc:
            reason = f"cannot be read: {exc.strerror or exc}"
        except (ValueError, RecursionError):
            reason = "the provenance file is damaged"
        reason = reason or _damage(data, path.name[: -len(_PROVENANCE)])
        yield path, None if reason else data, reason or ""


def _records(root: Path) -> List[Tuple[Path, dict]]:
    """The provenance files of all saved scans of ``root``, in the order they were saved."""
    found = [(path, data) for folder in _func_folders(root)
             for path, data, _ in _saved_in(root, folder) if data is not None]
    return sorted(found, key=lambda f: (datetime.fromisoformat(f[1]["time"]).timestamp(), f[0]))


def _stem_of(name: str) -> Optional[str]:
    match = _STEM.match(name.rsplit("/", 1)[-1])
    return match.group(1) if match else None


def _without_record(func: Path) -> List[str]:
    """Files of ``func`` and its ``figures`` named like those of a scan that has no record."""
    names = [f"{at}{path.name}" for at in ("", "figures/")
             if (func / at).is_dir() and not (func / at).is_symlink()
             for path in sorted((func / at).iterdir())]
    saved = {n[: -len(_PROVENANCE)].casefold() for n in names if n.endswith(_PROVENANCE)}
    return [n for n in names if (_stem_of(n) or "").casefold() not in {"", *saved}]


def _leavings(root: Path, own: Path) -> List[str]:
    """What saves that were killed left: their folders, and files in place without a record."""
    out = [p.name for p in sorted(root.iterdir()) if _TMP_FOLDER.fullmatch(p.name) and p != own]
    for func in _func_folders(root, lambda exc: None):
        with contextlib.suppress(OSError):
            out += [(func / name).relative_to(root).as_posix() for name in _without_record(func)]
    return out


def _check_target(root: Path, func: str) -> None:
    """Refuse a folder that is not ours to write into, and links on the way."""
    _check_tables(root)
    if _foreign(root):
        raise RefusedError(f"the folder holds the dataset of another program: {root}")
    folder = root
    for name in [*func.split("/"), "figures"]:
        folder = folder / name
        _check_plain(folder, folder=True)


def _check_tables(root: Path) -> None:
    """Refuse to replace a table that this module did not make, and links."""
    for name in (".bidsignore", "dataset_description.json", "history.tsv", "summary.tsv", _TABLES):
        _check_plain(root / name)
    try:
        known: Optional[Dict[str, List[str]]] = _known_tables(root)
    except RefusedError:
        known = None  # then no table is written
    for name, columns in (("history.tsv", _HISTORY_COLUMNS), ("summary.tsv", _SUMMARY_FIRST)):
        path = root / name
        if not path.exists():
            continue
        head = _read_in(root, path).split(b"\n")[0].decode("utf-8", "replace").rstrip("\r")
        if head == "\t".join(_OLD_HISTORY_COLUMNS):
            raise RefusedError(f"{root} holds results of an earlier form; choose another folder")
        ours = head.split("\t")[: len(columns)] == list(columns)
        if known is not None and name not in known and not ours:
            raise RefusedError(f"not a table of brkraw-fmri, left untouched: {path}; move it "
                               "away or choose another folder")


def _check_saved(root: Path, func: Path, identity: Tuple[Any, ...], stem_: str,
                 digest: str) -> None:
    """Refuse a scan that is saved already, and a second scan of one name."""
    who = _identity_text(identity)
    here = list(_saved_in(root, func))
    for path, data, _ in here:
        if data and _identity(data) == identity:
            if data["settings_hash"] != digest:
                raise RefusedError(f"{who} is already saved with other settings; choose another "
                                   f"folder ({path})")
            gone = sum(not (path.parent / name).is_file() for name in data["files"])
            raise RefusedError(f"already saved: {who} with these settings is {path}" + (
                f"; {gone} of its files are gone, remove the others of this name to save it "
                "again" if gone else ""))
    for path, data, reason in here:
        if path.name[: -len(_PROVENANCE)].casefold() == stem_.casefold():
            raise RefusedError(
                f"{who} and {_identity_text(_identity(data))} would both be {stem_}; give one of "
                "them another name" if data else f"left untouched: {path} ({reason})")
    left, scan, stems = _without_record(func), _in_sidecar(identity), {stem_.casefold()}
    for name in left:  # the files of this scan may have another task, acq or run
        if name.endswith(".json"):
            with contextlib.suppress(OSError, ValueError, RecursionError):
                side = _json_in(root, func / name)
                if isinstance(side, dict) and scan.items() <= side.items():
                    stems.add(str(_stem_of(name)).casefold())
    left = [name for name in left if str(_stem_of(name)).casefold() in stems]
    if left:
        raise RefusedError(f"files of {who} or named {stem_} are in {func} without the record of a "
                           "save (one that did not finish, or yours); move them away: "
                           + ", ".join(left))


def _check_place(name: str, stem_: str) -> None:
    """A file of a scan is in ``func/`` or ``func/figures/`` and starts with its entities."""
    parts = _relative_name(name)
    if (len(parts) > 2 or (len(parts) == 2 and parts[0] != "figures")
            or _stem_of(name) != stem_):
        raise OutputError(f"a file of this scan is named {stem_}_..., at most below figures/, "
                          f"not {name!r}")
    if parts[-1] in (stem_ + _PROVENANCE, stem_ + _LOG):
        raise OutputError(f"a reserved file name: {name!r}")


def _file_names(steps: Mapping[str, Mapping[str, Any]], stem_: str) -> None:
    """Refuse names that are not of this scan, and two files of one name."""
    names = _with_sidecars(name for content in steps.values() for name in content["files"])
    for name in names:
        _check_place(name, stem_)
    folded = [name.casefold() for name in names]
    twice = sorted({name for name in folded if folded.count(name) > 1})
    if twice:
        raise OutputError(f"two steps or files would have the name {', '.join(twice)}")


def _check_qc(steps: Mapping[str, Mapping[str, Any]], runs: Mapping[str, Any]) -> None:
    """Every QC report names its stage and the preprocessing run it judged (none before)."""
    names = [name for content in steps.values() for name in content["files"]]
    reports = {match.group(1) for name in names for match in [_QC_FILE.search(name)]
               if match and name.endswith("_qc.json")}
    for name in names:
        match = _QC_FILE.search(name)
        if match and match.group(1) not in reports:
            raise OutputError(f"a page of a QC report that is not saved: {name!r}")
    for stage in sorted(reports):
        if stage not in runs:
            raise OutputError(f"the QC report {stage!r} needs its preprocessing run "
                              "(provenance 'qc_runs')")
        run = runs[stage]
        if not (run is None if stage == "before" else isinstance(run, str) and run):
            raise OutputError(f"a wrong preprocessing run for the QC report {stage!r}: {run!r} "
                              "(none before preprocessing, its id after)")


def _checked_inputs(step: str, inputs: Mapping[str, Any], records: Mapping[str, Any]
                    ) -> Dict[str, str]:
    """The hashes of the input files of a step, compared with what its session records name."""
    hashes = {}
    for name, value in inputs.items():
        what = f"the input {name!r} of step {step}"
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            raise OutputError(f"{what} must be a file, not {value!r}")
        path = Path(value)
        if not path.is_file():
            hint = ("; a hash proves nothing, give the file itself"
                    if _HASH.fullmatch(str(value)) else "")
            raise OutputError(f"{what} is no regular file: {value}{hint}" if path.exists() else
                              f"{what} cannot be read, no such file: {value}{hint}")
        try:
            hashes.update(input_hashes({name: path}))
        except OSError as exc:
            raise OutputError(f"{what} cannot be read: {exc}") from None
    for ran, record in records.items():
        used = record.get("inputs", {}) if isinstance(record, Mapping) else {}
        left_out = sorted(k for k in used if k not in hashes)
        if left_out:
            raise OutputError(f"step {step} cannot be saved without the inputs {ran} ran with; "
                              f"not given: {', '.join(left_out)}")
        changed = sorted(k for k, v in used.items() if hashes[k] != v)
        if changed:
            raise OutputError(f"input changed since step {step} ran: {', '.join(changed)}")
    return hashes


def _checked_steps(steps: Mapping[str, Mapping[str, Any]], mode: str
                   ) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """The steps of a save with the hashes of their inputs, and the hash of all settings."""
    content: Dict[str, Dict[str, Any]] = {}
    material: Dict[str, Any] = {"settings": {}, "inputs": {}, "session": {}}
    for step, given in steps.items():
        if step not in _STEPS_OF[mode]:
            raise OutputError(f"unknown step for mode {mode}: {step!r}")
        unknown = set(given) - {"files", "settings", "inputs", "state", "decision"}
        if unknown:
            raise OutputError(f"unknown entries of step {step}: {sorted(unknown)}")
        settings = _plain(dict(given.get("settings") or {}), True)
        records = settings.get("session")
        records = records if isinstance(records, Mapping) else {}
        inputs = dict(given.get("inputs") or {})
        hashes = _checked_inputs(step, inputs, records)
        content[step] = {"files": dict(given.get("files") or {}), "settings": settings,
                         "inputs": hashes, "sources": [Path(v).name for v in inputs.values()],
                         "state": str(given.get("state") or "done"),
                         "decision": given.get("decision")}
        material["settings"][step] = {k: v for k, v in settings.items() if k != "session"}
        material["inputs"][step] = hashes
        material["session"][step] = {k: (v.get("hash") if isinstance(v, Mapping) else v)
                                     for k, v in records.items()}
    if not any(c["files"] for c in content.values()):
        raise OutputError("nothing to save: no step has a file")
    return content, settings_hash(material, {})


def _write_steps(call: _Call, content: Mapping[str, Mapping[str, Any]], name: str, task: str,
                 scan: Mapping[str, Any]) -> Dict[str, Any]:
    """Write the files of all steps to the folder of ``call``; the ``steps`` of the provenance file."""
    out: Dict[str, Any] = {}
    for step, one in content.items():
        for rel, value in one["files"].items():
            if "/" in rel:
                call.folder(call.tmp / "figures")
            _write_file(call, rel, value, one["settings"], one["inputs"], one["sources"], task, scan)
        out[step] = {"settings": one["settings"], "inputs": one["inputs"], "state": one["state"],
                     "decision": one["decision"], "files": _with_sidecars(one["files"])}
    return out


def save_scan(root: PathLike, who: Labels, entities: Entities,
              steps: Mapping[str, Mapping[str, Any]], provenance: Mapping[str, Any],
              log: Union[str, Sequence[str]]) -> Path:
    """Write all of one save of one scan, or nothing, and return its provenance file.

    ``steps`` maps step names (:data:`STEPS`) to ``{"files", "settings", "inputs", "state",
    "decision"}``. ``files`` maps names made by :func:`file_name` from :func:`stem` to a writer
    function ``f(path)``, to ``(array, affine, header facts)`` for a NIfTI (fact ``tr_s``, else
    ``settings["tr_s"]``; ``fourth_axis`` for a fourth axis that is not time), to a table
    (``(rows, columns)`` or a list of mappings) or to a text. ``inputs`` maps names to the paths
    of files, which are read; a folder or a hash is refused. ``settings["session"]`` is ``{step:
    Session.record(step)}``; every input such a record names must be in ``inputs`` and still have
    the recorded hash.

    ``provenance`` has ``scan_id`` and ``reco_id`` (or ``name`` of a NIfTI), ``mode``,
    ``qc_runs`` (``{"before": None, "after": id of the preprocessing run}``) and any other
    facts. A scan that ``root`` holds already is refused, with the same settings or others. A
    second save waits until the first is done, so a writer function must not save itself. It writes
    the file ``path`` and no other: another one is not saved, but left where it is, with a warning.

    When only the tables cannot be written, also because a file of someone else has the name
    ``.brkraw-fmri-tables.json``, the scan is saved, with a warning; the next save that can, or
    :func:`summary`, makes them. A warning also names what a save that was killed left.
    """
    if not isinstance(who, Labels) or not isinstance(entities, Entities):
        raise OutputError("give the labels of labels() and the Entities of the scan")
    target = Path(os.path.abspath(os.fspath(root)))
    identity = _identity(provenance)
    mode = provenance.get("mode")
    if mode not in MODES:
        raise OutputError(f"unknown mode: {mode!r}")
    name = stem(who, entities)
    func = f"sub-{who.subject}/" + (f"ses-{who.session}/" if who.session else "") + "func"
    last = f"{func}/{name}{_PROVENANCE}"
    content, digest = _checked_steps(steps, mode)
    _file_names(content, name)
    runs = dict(provenance.get("qc_runs") or {})
    _check_qc(content, runs)
    text = log if isinstance(log, str) else "".join(f"{line}\n" for line in log)
    results = _with_sidecars([name + _LOG, *(n for one in content.values() for n in one["files"])])
    tops = {"dataset_description.json": _description_text(), ".bidsignore": _BIDSIGNORE}
    is_scan = identity[0] == "scan"

    def check() -> None:
        _check_target(target, func)
        _check_saved(target, target / func, identity, name, digest)

    with _writing(target, check) as call:
        left = _leavings(target, call.tmp)
        if left:
            warnings.warn(f"in {target}, from a save that did not finish or put there by someone, "
                          f"not touched: {', '.join(left)}", stacklevel=2)
        written = _write_steps(call, content, name, entities.task, _in_sidecar(identity))
        call.write(name + _LOG, text)
        hashes = {n: _sha256_in(target, call.tmp / n) for n in results}
        call.write(name + _PROVENANCE, _json_text({
            "written_by": _WRITER, "format": _FORMAT, "brkraw_fmri": __version__,
            "versions": _versions(),
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "sub": who.subject, "ses": who.session, "task": entities.task,
            "acq": entities.acq, "run": entities.run, "mode": mode,
            "scan_id": int(identity[1]) if is_scan else None,
            "reco_id": identity[2] if is_scan else None,
            "name": None if is_scan else provenance["name"],
            "settings_hash": digest, "qc_runs": runs, "steps": written, "files": hashes,
            # size and time stamp of each file (kept by the move): what a big one is compared by
            "stats": {n: [(s := (call.tmp / n).stat()).st_size, s.st_mtime_ns] for n in results},
            "log": name + _LOG,
            "extra": {k: v for k, v in provenance.items()
                      if k not in ("scan_id", "reco_id", "name", "mode", "qc_runs")}}))
        for top, given in tops.items():
            if not os.path.lexists(target / top):
                call.write(top, given)
                call.place(top, target / top)
        folder = target
        for part in [*func.split("/"), *(["figures"] if any("/" in n for n in results) else [])]:
            folder = folder / part
            call.folder(folder)
        # the sidecars first: they tell of what scan the files are that a kill leaves
        sides = {_strip_nifti(n) + ".json" for n in results if _is_nifti(n)}
        for n in sorted(results, key=lambda n: n not in sides):
            call.place(n, target / func / n)
        call.place(name + _PROVENANCE, target / last)  # from here on the scan is saved
        call.keep()
        try:
            _write_tables(target, call)
        except (OSError, OutputError) as exc:
            warnings.warn("the scan is saved, but not yet listed in history.tsv and summary.tsv "
                          f"of {target} ({exc}); the next save that can lists it", stacklevel=2)
    return target / last


# -- history ------------------------------------------------------------------

def _history_row(record: Mapping[str, Any]) -> List[Any]:
    states = "; ".join(f"{step}={one['state']}" for step, one in record["steps"].items())
    decisions = [str(one["decision"]) for one in record["steps"].values() if one.get("decision")]
    return [record["time"], record["scan_id"], record["reco_id"], record["sub"], record["ses"],
            record["task"], record["acq"], record["run"], record["settings_hash"],
            record["brkraw_fmri"], states, "; ".join(dict.fromkeys(decisions)) or None,
            record["name"]]


def read_history(root: PathLike) -> History:
    """All lines of ``history.tsv``, also of the earlier form, with those that do not parse.

    A link is refused (:class:`RefusedError`).
    """
    rows: List[Dict[str, str]] = []
    damaged: List[Tuple[int, str]] = []
    try:
        content = _read_in(Path(root), Path(root) / "history.tsv")
    except FileNotFoundError:
        return History(rows, damaged)
    columns = _HISTORY_COLUMNS
    for number, raw in enumerate(content.split(b"\n"), start=1):
        raw = raw.rstrip(b"\r")
        if not raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            damaged.append((number, raw.decode("utf-8", errors="replace")))
            continue
        header = next((c for c in (_HISTORY_COLUMNS, _OLD_HISTORY_COLUMNS)
                       if text == "\t".join(c)), None)
        if header is not None:
            columns = header
            continue
        values = text.split("\t")
        try:
            if len(values) != len(columns) or "\0" in text:
                raise ValueError
            datetime.fromisoformat(values[0])
        except ValueError:
            damaged.append((number, text))
            continue
        rows.append(dict(zip(columns, values)))
    return History(rows, damaged)


# -- session ------------------------------------------------------------------

def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_session(data: Any, where: str) -> dict:
    if not isinstance(data, dict):
        raise SessionError(f"{where}: not a session record")
    version = data.get("version")
    if not _is_int(version) or version != 1:
        raise SessionError(f"{where}: unknown session version {version!r}")
    scans = data.get("scans")
    if not isinstance(scans, list):
        raise SessionError(f"{where}: 'scans' must be a list")
    for entry in scans:
        if not (isinstance(entry, Mapping) and _entry_key(entry) is not None
                and entry.get("mode") in MODES and isinstance(entry.get("ticked"), bool)):
            raise SessionError(f"{where}: wrong scan entry: {entry!r}")
    if len({_entry_key(entry) for entry in scans}) != len(scans):
        raise SessionError(f"{where}: two entries of one scan")
    return data


def _entry_key(entry: Mapping[str, Any]) -> Optional[tuple]:
    """What scan an entry of ``session.json`` stands for, None when it is wrong."""
    if "name" in entry:
        name = entry["name"]
        if "scan_id" in entry or "reco_id" in entry or not isinstance(name, str):
            return None
        try:
            key, numbered = _scan_key(name)
        except OutputError:
            return None
        return None if numbered else ("name", key)
    if _is_int(entry.get("scan_id")) and _is_int(entry.get("reco_id")):
        return ("scan", int(entry["scan_id"]), int(entry["reco_id"]))
    return None


def read_session(root: PathLike) -> dict:
    """``session.json``, or an empty session when there is none.

    Two entries of one scan are refused, and a link (:class:`RefusedError`).
    """
    path = Path(os.fspath(root)) / "session.json"
    try:
        data = _json_in(Path(root), path)
    except FileNotFoundError:
        return {"version": 1, "scans": []}
    except RefusedError:  # a ValueError too
        raise
    except ValueError as exc:
        raise SessionError(f"{path}: damaged, not overwritten ({exc})") from None
    return _check_session(data, str(path))


def write_session(root: PathLike, session: Mapping[str, Any]) -> Path:
    """Replace ``session.json`` atomically, keeping keys of the old file that are not given.

    Waits while a save into ``root`` runs.
    """
    new = _check_session(dict(session), "the given session")
    root = Path(os.path.abspath(os.fspath(root)))
    path = root / "session.json"
    with _writing(root, lambda: _check_plain(path)) as call:
        before = [_sha256_in(root, path)] if path.exists() else []
        old = read_session(root)
        known = {_entry_key(e): e for e in old["scans"]}
        merged = {**old, **new}
        merged["scans"] = [{**known.get(_entry_key(e), {}), **e} for e in new["scans"]]
        call.replace(path.name, _json_text(merged), before)
    return path


# -- file names ---------------------------------------------------------------

def _label(value: Any, what: str) -> str:
    out = re.sub(r"[^A-Za-z0-9]", "", "" if value is None else str(value))
    if not out:
        raise OutputError(f"{what} has no letters or digits: {value!r}")
    return out


def _choice(value: Any, choices: Sequence[str], what: str) -> str:
    if value not in choices:
        raise OutputError(f"{what} must be one of {', '.join(choices)}, not {value!r}")
    return str(value)


_FIXED_NAMES = {
    "mask": "desc-brain_mask.nii.gz",
    "preproc": "desc-preproc_bold.nii.gz",
    "clean": "desc-clean_bold.nii.gz",
    "confounds": "desc-confounds_timeseries.tsv",
    "events": "events.tsv",
    "motion": "motion.tsv",
    "perievent-bold": "desc-perievent_bold.nii.gz",
    "perievent-timeseries": "desc-perievent_timeseries.tsv",
    "ica-components": "desc-ica_components.nii.gz",
    "ica-timeseries": "desc-ica_timeseries.tsv",
    "ica-labels": "desc-ica_labels.tsv",
    "denoised": "desc-denoised_bold.nii.gz",
    "lag-map": "desc-lag_map.nii.gz",
    "lagpeak-map": "desc-lagpeak_map.nii.gz",
    "spectra": "desc-spectra.tsv",
}


def file_name(base: str, kind: str, **parts: Any) -> str:
    """Name of a result file; ``base`` is the :func:`stem` of the scan.

    Kinds without parts: mask, preproc, clean, confounds, events, motion, perievent-bold,
    perievent-timeseries, ica-components, ica-timeseries, ica-labels, denoised, lag-map,
    lagpeak-map, spectra. With parts: atlas (atlas, ext), xfm (source bold or anat, template,
    ext, reverse), statmap (contrast, stat), restmap (metric, name for seed, gsr), relmat
    (atlas, measure, gsr), specificity (ext), dynfc and graph (atlas, gsr), report (ext), qc
    (stage before or after), page (stage, name, ext; below ``figures/``).
    """
    used = set()

    def take(key: str, *default: Any) -> Any:
        used.add(key)
        if key not in parts and not default:
            raise OutputError(f"file kind {kind!r} needs {key!r}")
        return parts.get(key, *default)

    def gsr() -> str:
        return "Gsr" if take("gsr", False) else ""

    folder = ""
    if kind in _FIXED_NAMES:
        tail = _FIXED_NAMES[kind]
    elif kind == "atlas":
        ext = _choice(take("ext", "nii.gz"), ("nii.gz", "tsv"), "ext")
        tail = f"atlas-{_label(take('atlas'), 'atlas')}_dseg.{ext}"
    elif kind == "xfm":
        ends = [_choice(take("source"), ("bold", "anat"), "source"), _label(take("template"), "template")]
        if take("reverse", False):
            ends.reverse()
        ext = _choice(take("ext"), ("txt", "mat", "nii.gz"), "ext")
        tail = f"from-{ends[0]}_to-{ends[1]}_mode-image_xfm.{ext}"
    elif kind == "statmap":
        stat = _choice(take("stat"), ("effect", "t", "z", "p"), "stat")
        tail = f"contrast-{_label(take('contrast'), 'contrast')}_stat-{stat}_statmap.nii.gz"
    elif kind == "restmap":
        metric = _choice(take("metric"), ("alff", "falff", "reho", "fcs", "seed"), "metric")
        desc = metric + (_label(take("name"), "seed name") if metric == "seed" else "")
        if metric in ("fcs", "seed"):
            desc += gsr()
        tail = f"desc-{desc}_map.nii.gz"
    elif kind == "relmat":
        measure = _choice(take("measure"), ("correlation", "partial"), "measure")
        tail = f"atlas-{_label(take('atlas'), 'atlas')}_desc-{measure}{gsr()}_relmat.tsv"
    elif kind in ("dynfc", "graph"):
        tail = f"atlas-{_label(take('atlas'), 'atlas')}_desc-{kind}{gsr()}.tsv"
    elif kind == "specificity":
        tail = "desc-specificity." + _choice(take("ext", "tsv"), ("tsv", "json"), "ext")
    elif kind == "report":
        tail = "desc-report." + _choice(take("ext"), ("html", "pdf"), "ext")
    elif kind == "qc":
        tail = f"desc-qc{_choice(take('stage'), QC_STAGES, 'stage')}_qc.json"
    elif kind == "page":
        folder = "figures/"
        stage = _choice(take("stage"), QC_STAGES, "stage")
        ext = _choice(take("ext", "png"), ("png", "svg", "pdf", "html"), "ext")
        tail = f"desc-qc{stage}_{_label(take('name', 'page'), 'page name')}.{ext}"
    else:
        raise OutputError(f"unknown file kind: {kind!r}")
    extra = sorted(set(parts) - used)
    if extra:
        raise OutputError(f"file kind {kind!r} does not take {', '.join(extra)}")
    return f"{folder}{_plain_name(str(base), 'base name')}_{tail}"


# -- study summary ------------------------------------------------------------

def _numbers(value: Mapping[str, Any], prefix: str) -> Iterator[Tuple[str, Any]]:
    for key, item in value.items():
        if isinstance(item, Mapping):
            yield from _numbers(item, f"{prefix}{key}.")
        elif item is None or (isinstance(item, (int, float)) and not isinstance(item, bool)):
            yield prefix + key, item


def _summary_rows(root: Path, path: Path, data: Mapping[str, Any]
                  ) -> List[Tuple[tuple, Dict[str, Any]]]:
    """The rows of one saved scan: one per QC stage, one without a report."""
    first = {key: data.get(key) for key in ("scan_id", "reco_id", "sub", "ses", "task", "run",
                                            "acq")}
    if first["scan_id"] is None:
        first["scan_id"] = data.get("name")
    stages: Dict[str, Dict[str, Any]] = {}
    decision = None
    for step, one in data["steps"].items():
        first[step] = one["state"]
        decision = one.get("decision") or decision
        for name in one["files"]:
            match = _QC_FILE.search(name)
            if not match or not name.endswith("_qc.json"):
                continue
            found = stages[match.group(1)] = {}
            qc = path.parent / name
            try:
                if _sha256_in(root, qc) != data["files"][name]:
                    continue
                values = _json_in(root, qc)
            except (OSError, ValueError):  # gone, or a link, which counts as gone
                continue
            if isinstance(values, Mapping):
                found.update(_numbers(values, "3_qc."))
    first["decision"] = decision
    scan = first["scan_id"]
    order = (0, scan, "") if _is_int(scan) else (1, 0, str(scan))
    order = (*order, first["reco_id"] or 0, str(first["sub"]), str(first["ses"]))
    rows = [((*order, index), {**first, "qc_stage": stage, **stages[stage]})
            for index, stage in enumerate(QC_STAGES) if stage in stages]
    return rows or [((*order, 0), first)]


def _known_tables(root: Path) -> Dict[str, List[str]]:
    """The sha256 of what this module wrote last, per table; none when it wrote no table yet.

    A file without the mark, or with anything else in it than this module writes, is refused.
    """
    path = root / _TABLES
    try:
        data = _json_in(root, path)
        if (data.pop("written_by") == _WRITER and _is_int(data["format"])
                and data.pop("format") == _FORMAT and sorted(data) == ["history.tsv", "summary.tsv"]
                and all(isinstance(some, list) and some and all(_HASH.fullmatch(d) for d in some)
                        for some in data.values())):
            return data
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    raise RefusedError(f"not a file of brkraw-fmri, left untouched: {path}; move it away")


def _write_tables(root: Path, call: _Call) -> None:
    """Write both tables from the provenance files; one that was edited is renamed first."""
    records = _records(root)
    rows = [row for path, data in records for row in _summary_rows(root, path, data)]
    table = [row for _, row in sorted(rows, key=lambda r: r[0])]
    found = dict.fromkeys(key for row in table for key in row)
    columns = [*_SUMMARY_FIRST, "acq", *(s for s in STEPS if s in found), "decision",
               *(k for k in found if k.startswith("3_qc."))]
    texts = {"history.tsv": _table_text([_history_row(d) for _, d in records], _HISTORY_COLUMNS),
             "summary.tsv": _table_text([{c: r.get(c) for c in columns} for r in table], columns)}
    new = {name: ["sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()]
           for name, text in texts.items()}
    # the old ones too until both tables are replaced: a kill may come before that
    path = root / _TABLES
    before = [_sha256_in(root, path)] if path.is_file() else []
    old = _known_tables(root)
    known = {name: [*new[name], *old.get(name, ())] for name in texts}
    mark = {"written_by": _WRITER, "format": _FORMAT}
    both = _json_text({**mark, **known})
    call.replace(_TABLES, both, before)
    edited = []
    try:
        for name, text in texts.items():
            path = root / name
            _check_plain(path)
            if path.is_file() and _sha256_in(root, path) not in known[name]:
                start = f"{path.stem}-edited-{datetime.now():%Y%m%dT%H%M%S}"
                ends = (f"{start}{more}.tsv" for more in ("", *(f"-{n}" for n in range(2, 1000))))
                aside = next(root / n for n in ends if not os.path.lexists(root / n))
                os.rename(path, aside)
                edited.append(f"{path} was changed since it was written; it is now {aside}")
            call.replace(name, text, known[name])
        call.replace(_TABLES, _json_text({**mark, **new}),
                     ["sha256:" + hashlib.sha256(both.encode("utf-8")).hexdigest()])
    finally:
        for line in edited:
            warnings.warn(line, stacklevel=3)


def summary(root: PathLike) -> Path:
    """Make ``history.tsv`` and ``summary.tsv`` anew from the saved scans; the latter's path.

    The summary has one row per saved scan and QC stage. Its numbers come from the QC reports
    that are still as they were saved.
    """
    root = Path(os.path.abspath(os.fspath(root)))
    if not root.is_dir():
        raise OutputError(f"no such folder: {root}")
    with _writing(root, lambda: _check_tables(root)) as call:
        _write_tables(root, call)
    return root / "summary.tsv"
