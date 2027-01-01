"""Read an Output folder written by :mod:`brkraw_fmri.output` back.

Both forms are read: the BIDS derivatives form (``sub-*/[ses-*/]func`` with one provenance file
per scan, see :func:`brkraw_fmri.output.save_scan`) and the earlier ``scan-<id>_<mode>/<step>``
form. A saved file above 50 MB with the saved size and time stamp is hashed only when asked
(:func:`read` with ``verify=True``); with another time stamp it is hashed. Everything here only
reads: no function creates, changes, renames, touches or locks anything. A folder that cannot be
understood is listed with the reason instead of raising.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import output
from .output import OutputError, PathLike

__all__ = ["Step", "Scan", "Output", "Image", "Table", "find", "open_root", "read",
           "check_inputs", "load_image", "load_table", "SAME", "CHANGED", "NOT_CHECKED"]

SAME = "same"
CHANGED = "changed"
NOT_CHECKED = "not checked"

_NAME = "brkraw-fmri"
_BIG = 50_000_000  # bytes; a larger file is not hashed on opening
_SCAN_DIR = re.compile(r"scan-([0-9]+)_(task|rest)")
_DATED = re.compile("(" + "|".join(map(re.escape, output.STEPS)) + r")_([0-9]{8}-[0-9]{6})(?:-[0-9]+)?")
_NOT_SETTINGS = ("written_by", "step", "brkraw_fmri", "inputs", "written_files", "time",
                 "analysis", "analyses")


@dataclass
class Step:
    """One step of a saved scan; in the earlier form one step folder, or one analysis of a
    4_maps folder (``analysis`` is then its name).

    ``path`` is the folder the names of ``files`` are relative to (``func`` of a saved scan,
    which other steps and scans share). ``reason`` says why the step cannot be read or names
    the files that changed since the save (``changed``); ``missing`` names those that are gone.
    ``extra`` is filled in the earlier form only. ``root`` is the Output root; between it and a
    file of the step no link is followed.
    """

    step: str
    path: Path
    analysis: Optional[str] = None
    settings: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, str] = field(default_factory=dict)
    version: Optional[str] = None
    time: Optional[str] = None
    files: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)
    reason: Optional[str] = None
    state: Optional[str] = None
    decision: Optional[str] = None
    analyses: Dict[str, "Step"] = field(default_factory=dict)
    changed: List[str] = field(default_factory=list)
    root: Optional[Path] = None

    @property
    def whole(self) -> bool:
        return self.reason is None and not self.missing


@dataclass
class Scan:
    """A saved scan. ``mode`` is None when the folder of a NIfTI does not tell it.

    ``sub`` is None for the earlier form; the fields after it are those of the saved names.
    ``scan`` is the scan id, or the name of a NIfTI without its ending; ``reco_id`` is then None.
    ``qc_runs`` maps the stage of each QC report to the preprocessing run it judged.
    """

    scan: str
    mode: Optional[str]
    path: Path
    steps: Dict[str, Step] = field(default_factory=dict)
    older: List[Step] = field(default_factory=list)
    others: List[Tuple[Path, str]] = field(default_factory=list)
    sub: Optional[str] = None
    ses: Optional[str] = None
    task: Optional[str] = None
    acq: Optional[str] = None
    run: Optional[str] = None
    reco_id: Optional[int] = None
    qc_runs: Dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """The scan id first: ``scan 12: task-stim run-1``."""
        if self.task is None:
            return f"scan {self.scan}"
        entities = output.Entities(self.task, self.run, self.acq)
        return output._label_of(("name", self.scan) if self.reco_id is None
                                else ("scan", self.scan, self.reco_id), entities)


@dataclass
class Output:
    """What an Output root holds: ``others`` are (folder or file, reason) that are no scan."""

    root: Path
    scans: List[Scan] = field(default_factory=list)
    others: List[Tuple[Path, str]] = field(default_factory=list)
    damaged_history: List[Tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Image:
    """``tr`` is in seconds when ``axis`` is "time"; both are None for a 3D image."""

    data: np.ndarray
    affine: np.ndarray
    tr: Optional[float]
    axis: Optional[str]
    sidecar: Dict[str, Any]


@dataclass(frozen=True)
class Table:
    columns: List[str]
    rows: List[List[Optional[str]]]


# -- finding a root -----------------------------------------------------------

def _absolute(path: PathLike) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _is_root(folder: Path) -> bool:
    """Whether something in ``folder`` shows that brkraw-fmri wrote it."""
    try:
        if not folder.is_dir():
            return False
        description = folder / "dataset_description.json"
        if description.is_file():
            try:
                data = output._json_in(folder, description)
                if any(entry["Name"] == _NAME for entry in data["GeneratedBy"]):
                    return True
            except (ValueError, KeyError, TypeError, RecursionError):
                pass
        history = folder / "history.tsv"
        if not history.is_symlink() and history.is_file():
            headers = ["\t".join(c).encode("ascii")
                       for c in (output._HISTORY_COLUMNS, output._OLD_HISTORY_COLUMNS)]
            with output._open_in(folder, history) as fh:
                if fh.readline().rstrip(b"\r\n") in headers:
                    return True
        return any(_record(folder, child / step, step)[0] is not None
                   for child in folder.iterdir() if not child.is_symlink() and child.is_dir()
                   for step in output.STEPS)
    except OSError:
        return False


def find(source: PathLike) -> Optional[Path]:
    """Output root of a study folder, zipped study or NIfTI, or None when there is none."""
    for path in output.output_places(source):
        if _is_root(path):
            return path
    return None


def open_root(path: PathLike) -> Path:
    """Output root of a chosen folder: the root, a ``derivatives`` folder or the study."""
    chosen = _absolute(path)
    if chosen.is_dir():
        for root in (chosen, chosen / _NAME):
            if _is_root(root):
                return root
    if chosen.exists():
        try:
            found = find(chosen)
        except (OutputError, OSError):
            found = None
        if found is not None:
            return found
    raise OutputError(
        f"no brkraw-fmri Output folder at {chosen}; looked for the Output folder itself "
        "(dataset_description.json or history.tsv), "
        f"'{_NAME}' inside it, and 'derivatives/{_NAME}' or '<name>_derivatives/{_NAME}' "
        "of a study")


# -- reading ------------------------------------------------------------------

def _record(root: Path, folder: Path, step: str) -> Tuple[Optional[dict], Optional[str]]:
    """(``settings.json`` of output.py for ``step``, None) or (None, why not)."""
    if folder.is_symlink():
        return None, "a link, not followed"
    path = folder / "settings.json"
    try:
        if not path.is_file():
            return None, "no settings.json"
        data = output._json_in(root, path)
    except output.RefusedError:
        return None, "a link, not followed"
    except OSError as exc:
        return None, f"settings.json cannot be read: {exc.strerror or exc}"
    except (ValueError, RecursionError):
        return None, "settings.json is damaged"
    if not isinstance(data, dict) or data.get("written_by") != output._WRITER:
        return None, "settings.json was not written by brkraw-fmri"
    if data.get("step") != step:
        return None, f"settings.json is not of step {step}"
    return data, None


def _safe_name(name: Any) -> bool:
    if not isinstance(name, str):
        return False
    try:
        output._relative_name(name[:-1] if name.endswith("/") else name)
    except OutputError:
        return False
    return True


def _wrong_fields(data: Any) -> List[str]:
    """Needed fields of a record or analysis entry that are missing or of another type."""
    if not isinstance(data, dict):
        return ["entry"]
    wrong = [key for key in ("brkraw_fmri", "time") if not isinstance(data.get(key), str)]
    inputs = data.get("inputs")
    if not (isinstance(inputs, dict) and all(isinstance(v, str) for v in inputs.values())):
        wrong.append("inputs")
    names = data.get("written_files")
    if not (isinstance(names, list) and all(_safe_name(n) for n in names)):
        wrong.append("written_files")
    return wrong


def _newer(wrong: Sequence[str]) -> str:
    return "a newer or unknown layout; missing or of another type: " + ", ".join(wrong)


def _missing(folder: Path, names: Sequence[str]) -> List[str]:
    out = []
    for name in names:
        path = folder.joinpath(*name.rstrip("/").split("/"))
        try:
            there = path.is_dir() if name.endswith("/") else path.is_file()
        except OSError:
            there = False
        if not there:
            out.append(name)
    return out


def _fill(item: Step, data: Mapping[str, Any]) -> None:
    item.inputs = dict(data["inputs"])
    item.version = data["brkraw_fmri"]
    item.time = data["time"]
    item.files = [n for n in data["written_files"] if not n.endswith("/")]
    item.missing = _missing(item.path, data["written_files"])


def _read_step(root: Path, folder: Path, step: str) -> Step:
    item = Step(step, folder, root=root)
    data, item.reason = _record(root, folder, step)
    if data is None:
        return item
    wrong = _wrong_fields(data)
    analyses = data.get("analyses", {})
    if not isinstance(analyses, dict):
        wrong.append("analyses")
    if wrong:
        item.reason = _newer(wrong)
        return item
    item.settings = {k: v for k, v in data.items() if k not in _NOT_SETTINGS}
    _fill(item, data)
    try:
        listed = set(data["written_files"]) | {"settings.json"}
        item.extra = [n for n in output._entries(folder) if n not in listed]
    except OSError as exc:
        item.reason = f"the folder cannot be listed: {exc.strerror or exc}"
    for name, entry in analyses.items():
        one = item.analyses[name] = Step(step, folder, analysis=name, root=root)
        wrong = _wrong_fields(entry)
        if not wrong and not isinstance(entry.get("settings"), dict):
            wrong = ["settings"]
        if wrong:
            one.reason = _newer(wrong)
        else:
            one.settings = dict(entry["settings"])
            _fill(one, entry)
    return item


def _read_scan(root: Path, folder: Path) -> Optional[Scan]:
    """The scan of ``folder``, or None when it does not look like the folder of a scan."""
    match = _SCAN_DIR.fullmatch(folder.name)
    scan = Scan(match.group(1), match.group(2), folder) if match else Scan(folder.name, None, folder)
    known = output._STEPS_OF[scan.mode] if scan.mode else output.STEPS
    for child in sorted(folder.iterdir()):
        if child.name.startswith(".") or not child.is_dir():
            continue
        dated = _DATED.fullmatch(child.name)
        if child.name in known:
            scan.steps[child.name] = _read_step(root, child, child.name)
        elif dated and dated.group(1) in known:
            item = _read_step(root, child, dated.group(1))
            if item.time is None:
                try:
                    item.time = datetime.strptime(dated.group(2), "%Y%m%d-%H%M%S").isoformat()
                except ValueError:
                    pass
            scan.older.append(item)
        else:
            scan.others.append((child, "not a step folder of brkraw-fmri"))
    if not match:
        if not scan.steps and not scan.older:
            return None
        ends = {"4_glm": "task", "4_maps": "rest"}
        modes = {ends[s] for s in scan.steps if s in ends}
        scan.mode = modes.pop() if len(modes) == 1 else None
    scan.older.sort(key=lambda s: (s.step, s.time or "", s.path.name))
    return scan


def _add_history(result: Output, scans: Sequence[Scan]) -> None:
    """Damaged lines, and states and decisions of folders of the earlier form."""
    try:
        history = output.read_history(result.root)
    except output.RefusedError:  # a link, named by read()
        return
    except OSError as exc:
        result.others.append((result.root / "history.tsv", f"cannot be read: {exc.strerror or exc}"))
        return
    result.damaged_history = history.damaged
    last: Dict[Tuple[str, str, Optional[str]], Dict[str, str]] = {}
    for row in history.rows:  # the lines carry no mode: both modes of a scan share them
        if "step" not in row:
            continue
        last[row["scan"], row["step"], None] = row
        named = re.match(r"analysis=(.*?)(?:; |$)", row["note"])
        if named:
            last[row["scan"], row["step"], named.group(1)] = row
    for scan in scans:
        for step in scan.steps.values():
            for item in (step, *step.analyses.values()):
                row = last.get((scan.scan, item.step, item.analysis))
                if row:
                    item.state = None if row["state"] == "n/a" else row["state"]
                    item.decision = None if row["decision"] == "n/a" else row["decision"]


# -- reading the saved scans ---------------------------------------------------

def _state_of(root: Path, folder: Path, name: str, digest: str, stamp: Any = None,
              verify: bool = False) -> Optional[str]:
    """SAME or CHANGED of a saved file, None when it is gone.

    ``stamp`` is the saved [size, time stamp in ns]. Unless ``verify``, a file above 50 MB with
    another size is CHANGED and one with the saved size and time stamp (equal to the nanosecond)
    is SAME, both without hashing; every other file is hashed, also where the file system keeps
    fewer digits of the time.
    """
    path = folder.joinpath(*name.split("/"))
    try:
        if not path.is_file():
            return None
        output._check_links(root, path)
        if (not verify and isinstance(stamp, list) and len(stamp) == 2
                and all(output._is_int(v) for v in stamp)):
            now = path.stat()
            if max(now.st_size, stamp[0]) > _BIG:
                if now.st_size != stamp[0]:
                    return CHANGED
                if now.st_mtime_ns == stamp[1]:
                    return SAME
        return SAME if output._sha256_in(root, path) == digest else CHANGED
    except (OSError, output.RefusedError):  # a link is not what was saved
        return CHANGED


def _saved_scan(root: Path, folder: Path, path: Path, data: Mapping[str, Any],
                verify: bool) -> Scan:
    kind, key, *reco = output._identity(data)
    scan = Scan(key, data["mode"], folder, sub=data["sub"], ses=data["ses"], task=data["task"],
                acq=data["acq"], run=data["run"], reco_id=reco[0] if reco else None,
                qc_runs=dict(data["qc_runs"]))
    stamps = data.get("stats")
    stamps = stamps if isinstance(stamps, dict) else {}

    def state(name: str) -> Optional[str]:
        return _state_of(root, folder, name, data["files"][name], stamps.get(name), verify)

    for step, one in data["steps"].items():
        item = scan.steps[step] = Step(step, folder, settings=dict(one["settings"]),
                                       inputs=dict(one["inputs"]), version=data["brkraw_fmri"],
                                       time=data["time"], files=list(one["files"]),
                                       state=one.get("state"), decision=one.get("decision"),
                                       root=root)
        for name in item.files:
            found = state(name)
            if found is None:
                item.missing.append(name)
            elif found != SAME:
                item.changed.append(name)
        if item.changed:
            item.reason = "changed since it was saved: " + ", ".join(item.changed)
    log = path.name[: -len(output._PROVENANCE)] + output._LOG
    if log in data["files"] and state(log) != SAME:
        scan.others.append((folder / log, "the log is gone or changed since it was saved"))
    return scan


def _read_func(folder: Path, result: Output, verify: bool) -> None:
    listed = set()
    for path, data, reason in output._saved_in(result.root, folder):
        listed.add(path.name)
        if data is None:
            result.others.append((path, reason))
            continue
        listed.update(data["files"])
        result.scans.append(_saved_scan(result.root, folder, path, data, verify))
    for name in output._entries(folder):
        if not name.endswith("/") and name not in listed:
            result.others.append((folder / name, "listed by no provenance file"))


def read(root: PathLike, verify: bool = False) -> Output:
    """Saved scans and their steps below an Output root (see :func:`open_root`).

    Every listed file is hashed and compared with what the save recorded. A file above 50 MB with
    the saved size and time stamp is not hashed unless ``verify=True``; with another time stamp
    (a copy that did not keep it) it is hashed, and with another size it is changed.
    """
    result = Output(_absolute(root))
    try:
        children = sorted(result.root.iterdir())
    except OSError as exc:
        raise OutputError(f"cannot read the Output folder {result.root}: {exc.strerror or exc}") from None
    old: List[Scan] = []
    for child in children:
        if child.name.startswith(".") or child.name == "study-summary":
            continue
        try:
            if output._SUBJECT.fullmatch(child.name):
                continue
            if child.is_symlink():  # asked first: what is behind a link is not looked at
                result.others.append((child, "a link, not followed"))
                continue
            if not child.is_dir():
                continue
            scan = _read_scan(result.root, child)
        except OSError as exc:
            result.others.append((child, f"cannot be read: {exc.strerror or exc}"))
            continue
        if scan is None:
            result.others.append((child, "no step folder of brkraw-fmri"))
        else:
            old.append(scan)

    def failed(exc: OSError) -> None:
        result.others.append((Path(exc.filename or result.root),
                              f"cannot be read: {exc.strerror or exc}"))

    for folder in output._func_folders(result.root, failed):
        try:
            _read_func(folder, result, verify)
        except OSError as exc:
            failed(exc)
    result.scans.sort(key=lambda s: (s.sub, s.ses or "", s.reco_id is None,
                                     0 if s.reco_id is None else int(s.scan), s.scan,
                                     s.reco_id or 0))
    _add_history(result, old)
    result.scans.extend(old)
    return result


# -- inputs and files ---------------------------------------------------------

def check_inputs(step: Step, paths: Mapping[str, PathLike]) -> Dict[str, str]:
    """Per input of ``step`` or name in ``paths``: SAME, CHANGED or NOT_CHECKED."""
    out: Dict[str, str] = {}
    for name in dict.fromkeys([*step.inputs, *paths]):
        out[name] = NOT_CHECKED
        recorded, given = step.inputs.get(name), paths.get(name)
        if given is None or recorded is None or not output._HASH.fullmatch(recorded):
            continue
        path = Path(os.fspath(given))  # a Path is always hashed, never taken as a hash
        try:
            if not (path.is_file() or path.is_dir()):
                continue
            now = output.input_hashes({name: path})[name]
        except OSError:
            continue
        out[name] = SAME if now == recorded else CHANGED
    return out


def _root_of(step: Step) -> Path:
    return step.path.parent if step.root is None else step.root


def _file(step: Step, name: str) -> Path:
    """Path of a file that ``written_files`` of ``step`` names and that no link leads to."""
    if name not in step.files or not _safe_name(name):
        raise OutputError(f"not a file of this step: {name!r}")
    path = step.path.joinpath(*name.split("/"))
    output._check_links(_root_of(step), path)
    if not path.is_file():
        raise OutputError(f"the file is missing: {path}")
    return path


def _sidecar(step: Step, name: str) -> Dict[str, Any]:
    """The JSON beside an image; empty when ``written_files`` names none or it is gone."""
    side = output._strip_nifti(name) + ".json"
    if side not in step.files or not os.path.lexists(step.path.joinpath(*side.split("/"))):
        return {}
    path = _file(step, side)
    try:
        data = output._json_in(_root_of(step), path)
    except (OSError, ValueError, RecursionError) as exc:
        raise OutputError(f"cannot read the sidecar {path}: {exc}") from None
    if not isinstance(data, dict):
        raise OutputError(f"not a sidecar: {path}")
    return data


def load_image(step: Step, name: str, volumes: Optional[slice] = None) -> Image:
    """A NIfTI of ``step``; ``volumes`` reads only that part of the fourth axis."""
    path = _file(step, name)
    if not output._is_nifti(path.name):
        raise OutputError(f"not a NIfTI: {name!r}")
    if volumes is not None and not isinstance(volumes, slice):
        raise OutputError(f"'volumes' must be a slice, not {volumes!r}")
    side = _sidecar(step, name)
    try:
        img = output._open_in(_root_of(step), path, image=True)
        ndim = len(img.shape)
        if volumes is not None and ndim != 4:
            raise OutputError(f"'volumes' is for a 4D image: {name!r}")
        data = np.asarray(img.dataobj if volumes is None else img.dataobj[..., volumes])
        tr: Optional[float] = None
        axis: Optional[str] = None
        if ndim == 4:
            if "fourth_axis" in side:
                axis = str(side["fourth_axis"])
            else:
                seconds = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}.get(img.header.get_xyzt_units()[1])
                if seconds is not None:
                    axis, tr = "time", float(img.header.get_zooms()[3]) * seconds
        return Image(data, np.array(img.affine), tr, axis, side)
    except OutputError:
        raise
    except Exception as exc:  # a damaged image raises many kinds of errors
        raise OutputError(f"cannot read the image {path}: {exc}") from None


def load_table(step: Step, name: str) -> Table:
    """A TSV of ``step`` as text; ``n/a`` cells are None."""
    path = _file(step, name)
    try:
        text = output._read_in(_root_of(step), path).decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise OutputError(f"cannot read the table {path}: {exc}") from None
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if lines[-1] == "":
        lines.pop()
    if not lines:
        raise OutputError(f"an empty table: {path}")
    columns = lines[0].split("\t")
    rows: List[List[Optional[str]]] = []
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise OutputError(f"{path}: line {number} has {len(cells)} cells, not {len(columns)}")
        rows.append([None if c == "n/a" else c for c in cells])
    return Table(columns, rows)
