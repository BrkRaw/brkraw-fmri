"""What the fMRI window knows and does. No Tk here: :mod:`brkraw_fmri.window` draws it.

The state of every scan is that of :class:`brkraw_fmri.session.Study` and its sessions. Kept
besides are facts of the scans (number, volumes, the TR of the header) and choices of the
window (the open part, the results panel). Every method is called in the window's thread; long
work runs in a thread of :meth:`FmriModel.run` and its result is applied by :meth:`FmriModel.pump`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import queue
import shutil
import tempfile
import textwrap
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from threading import Lock, RLock
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import distortion, motion, paradigm, timing
from .data import identity
from .session import AGAIN, DONE, LOOK, NOT_DONE, RUNNING, Study, _next_word
from .window_lock import _WAIT, CLOSED, LOCKED, TITLES, Run, Steps
from .window_model_analysis import (
    SESSION_STEP,
    FourShared,
    Say,
    Short,
    StepFour,
    Told,
    _moved,
    joined,
    reason,
    said,
    short,
    whole,
)
from .window_model_output import StepOutput, study_subject
from .window_model_quality import StepQuality
from .window_model_rest import StepRest, kept_result, shown_series

logger = logging.getLogger(__name__)

__all__ = ["PARTS", "Part", "EVENTS", "FmriModel", "find_scans", "series_volumes",
           "step_summary", "events_text", "view_turn", "read_image", "read_label_table",
           "read_motion_file", "longest_cycle"]

#: mm3 a brain mask of a species can have, and where that is from: 0.6 to 1.6 times (the limits
#: of requirement R2) the brain of an atlas. Measured on a real mouse, wrong masks had 103 to
#: 229 mm3; on a real rat a wrong one 584 mm3 and a right one of an EPI 1952 mm3.
BRAIN_MM3 = {
    "mouse": (287.0, 765.0, "Allen CCF brain mask, 478 mm3"),
    "rat": (1454.0, 3878.0, "brain mask of the rat template (WHS), 2424 mm3"),
}
_LIMIT = 0.8  # the overlap an alignment needs
#: which part of the window holds a step
_PART_OF = {"scan": "scan", "mask": "mask_atlas", "atlas": "mask_atlas", "align": "mask_atlas",
            "preprocess": "preprocess", "glm": "four", "rest": "four"}
NO_MASK = "No mask, no atlas"
EDIT_LAYER = "Brain mask (edit)"  # the layer that is painted in the viewer
_EDITED = ", edited"  # behind the source of a mask that was corrected by hand
_ANATOMY = "Anatomy"  # the image shown for the work by hand
_MOVED = "Motion corrected"  # the image of show_motion
_NOT_MOVED = "The motion corrected series could not be shown: %s"
EVERY_LABEL = "every voxel above 0"  # of the mask layer, the usual choice
#: how a normalized series is named in a report
_NORMALIZED = {"grand-mean": "grand mean set to 100", "percent": "percent change of each voxel",
               "zscore": "z-score of each voxel"}
_AHEAD = ("mask", "atlas", "preprocess")  # slots whose choices are free before the scan is locked
_CONFIRM = 'confirm "%s"'
_UNREAD = "unread"  # the viewer does not tell the position chosen in it
_ANY = "any"  # the position of what has a world of its own: a template
_OTHER = "other position"  # the word for a result that is not of the position in force
_UNTOLD = ("", "")  # that of the header, or the same chosen by hand: the viewer did not tell which
_UNTOLD_WORDS = "header or by hand (this viewer does not tell)"
_NOT_FOR_EPI = short(Say.NOT_FOR_EPI, "This model was trained on SORDINO images; on EPI it finds "
                                      "about half the brain. Use the anatomy scan.")

#: The events of the viewer the window follows.
EVENTS = ("scan_changed", "viewer_ready", "viewer_invalidated", "external_opened",
          "external_closed")


@dataclass(frozen=True)
class Part:
    """One part of the window: its titles (task, rest), its steps and the name of its body.

    ``steps`` None: the steps of the mode that no other part has. ``body`` None: not built yet.
    """

    key: str
    titles: Tuple[str, str]
    steps: Optional[Tuple[str, ...]]
    body: Optional[str] = None


PARTS = (
    Part("scan", ("Scan & events", "Scan"), (), "scan"),
    Part("mask_atlas", ("1  Mask, atlas, align",) * 2, ("mask_atlas",), "mask_atlas"),
    Part("preprocess", ("2  Preprocess",) * 2, ("preprocess",), "preprocess"),
    Part("qc", ("3  Data quality",) * 2, ("qc",), "qc"),
    Part("four", ("4  GLM", "4  Connectivity"), None, "four"),
    Part("output", ("5  Output",) * 2, ("output",), "output"),
)
_NAMED = tuple(step for part in PARTS for step in (part.steps or ()))
_COLORS = {NOT_DONE: "white", _OTHER: "white", RUNNING: "blue", DONE: "green", LOOK: "orange",
           AGAIN: "orange"}


def part_number(key: str) -> str:
    """"2" of the part "preprocess"."""
    return next(part.titles[0][0] for part in PARTS if part.key == key)


def requires(needs: Sequence[str]) -> str:
    """Why a control is off, as a requirement: at most three, the first one to do first."""
    return "Requires: " + ", ".join(list(needs)[:3]) if needs else ""


#: values of the choice of the place of a preview; a region is "region:<atlas id>:<label>"
_AT_CROSSHAIR, _BRAIN = "crosshair", "brain"


class _Missing(ValueError):
    """Something that a step needs is not there; the text is that of :func:`requires`."""


def step_summary(part: Part, states: Mapping[str, str]) -> Tuple[str, str]:
    """(dot color name, word) of a part that has steps, from ``Session.states()``."""
    steps = part.steps
    if steps is None:
        steps = tuple(step for step in states if step not in _NAMED)
    found = [states.get(step, NOT_DONE) for step in steps]
    state = next((s for s in (RUNNING, _OTHER, AGAIN, LOOK, DONE) if s in found), NOT_DONE)
    word = state
    if part.key == "output":
        word = {NOT_DONE: "not saved", DONE: "saved"}.get(state, state)
    return _COLORS[state], word


def events_text(rows: Optional[Sequence[Mapping[str, Any]]]) -> str:
    """A short text of the events: "stim: 15 x 20 s", "2 conditions, 30 events" or "none"."""
    if not rows:
        return "none"
    names = list(dict.fromkeys(str(r.get("trial_type", paradigm.NA)) for r in rows))
    count = "%d event%s" % (len(rows), "" if len(rows) == 1 else "s")
    if len(names) > 1:
        return "%d conditions, %s" % (len(names), count)
    durations = {float(r["duration"]) for r in rows}
    if len(durations) == 1:
        return "%s: %d x %g s" % (names[0], len(rows), durations.pop())
    return "%s: %s" % (names[0], count)


# -- the scans of a study -------------------------------------------------------

def _clean(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return "" if value is None else str(value).strip().strip("<>").strip()


def _listed(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (str, int, float)):
        return [value]
    return list(value)


def series_volumes(visu_pars: Any) -> int:
    """The number of volumes of a reco, from its parameters only: 0 when it is not an image,
    1 without a series. Slices are not volumes."""
    dim = visu_pars.get("VisuCoreDim")
    if dim is None or int(dim) < 2:
        return 0
    kinds = [_clean(k) for k in _listed(visu_pars.get("VisuCoreDimDesc"))]
    if "spectroscopic" in kinds:
        return 0
    from brkraw.resolver.shape import resolve_frame_group

    group = resolve_frame_group(visu_pars)
    volumes = 1
    if group:
        for name, size in zip(group["id"], group["shape"]):
            if "SLICE" not in name.upper():
                volumes *= int(size)
    if int(dim) > 2 and kinds[2:3] == ["temporal"]:
        volumes *= int(_listed(visu_pars.get("VisuCoreSize"))[2])
    return volumes


@dataclass(frozen=True)
class FoundScan:
    scan_id: int
    reco_id: int
    name: str
    volumes: int
    visu_uid: str = ""
    visu_hash: str = ""
    order: Tuple[int, ...] = ()  # slices in the order they were acquired, () when not known
    method: str = ""  # as Bruker names it ("Bruker:EPI"), "" when not known
    subject: str = ""  # the subject id of the study, "" when it gives none
    header: Tuple[str, str] = ("", "")  # subject type and position as recorded, "" when not
    tr_rule: Any = None  # the timing.VolumeTR of its parameters
    reversed_scans: tuple = ()  # (scan number, name) from the headers, including 3D scans


def _slice_order(scan: Any, visu_pars: Any) -> Tuple[int, ...]:
    """ACQ_obj_order of a 2D multi-slice scan of one slice pack, () when it does not say."""
    try:
        if int(visu_pars.get("VisuCoreDim")) != 2:
            return ()
        from brkraw.resolver.shape import resolve_frame_group

        group = resolve_frame_group(visu_pars) or {"id": [], "shape": []}
        slices = [int(n) for name, n in zip(group["id"], group["shape"]) if "SLICE" in name.upper()]
        order = [int(v) for v in _listed(scan.file_acqp.get("ACQ_obj_order"))]
        if len(slices) == 1 and slices[0] > 1 and sorted(order) == list(range(slices[0])):
            return tuple(order)
    except Exception:  # noqa: BLE001 - then the order is chosen by hand
        logger.debug("no slice order", exc_info=True)
    return ()


def _is_3d(visu_pars: Any) -> bool:
    """Whether an image without series is a 3D image (a stack of slices or a 3D acquisition)."""
    if int(visu_pars.get("VisuCoreDim")) > 2:
        return True
    from brkraw.resolver.shape import resolve_frame_group

    group = resolve_frame_group(visu_pars)
    return bool(group) and any("SLICE" in name.upper() and int(n) > 1
                               for name, n in zip(group["id"], group["shape"]))


def _scan_name(scan: Any, visu_pars: Any) -> str:
    name = _clean(visu_pars.get("VisuAcquisitionProtocol"))
    if name:
        return name
    try:
        acqp = scan.file_acqp
        return _clean(acqp.get("ACQ_protocol_name")) or _clean(acqp.get("ACQ_scan_name"))
    except Exception:  # noqa: BLE001 - a scan without acqp has no name
        return ""


def _method(scan: Any, visu_pars: Any) -> str:
    """The acquisition method of a scan, "" when the study does not say."""
    try:
        name = _clean(scan.file_method.get("Method"))
    except Exception:  # noqa: BLE001 - a study without the method file
        name = ""
    return name or _clean(visu_pars.get("VisuAcqSequenceName"))


def _volume_tr(scan: Any, visu_pars: Any, method: str) -> Any:
    """The :class:`timing.VolumeTR` of a reco, from the method and visu_pars files."""
    params: Dict[str, Any] = {name: visu_pars.get(name)
                              for name in ("VisuAcqRepetitionTime", "VisuAcqScanTime")}
    try:
        file = scan.file_method
        params.update({name: file.get(name) for name in (
            "NPro", "RepetitionTime", "PVM_RepetitionTime", "PVM_NRepetitions")})
    except Exception:  # noqa: BLE001 - a study without the method file
        logger.debug("no method file", exc_info=True)
    params["Method"] = method or None
    return timing.volume_tr(**timing.scan_parameters(params))


def find_scans(path: str, cancelled: Callable[[], bool] = lambda: False) -> List[FoundScan]:
    """The recos of the study at ``path`` that hold a series (volumes 2 or more) or a 3D image
    without series (volumes 1); no image data is read."""
    import brkraw

    loader = brkraw.load(path)
    subject = study_subject(loader)
    found: List[FoundScan] = []
    for scan_id in sorted(loader.avail):
        if cancelled():
            break
        try:
            scan = loader.avail[scan_id]
            reco_ids = sorted(scan.avail)
        except Exception as exc:  # noqa: BLE001 - one bad scan never hides the others
            logger.warning("scan %s could not be read: %s", scan_id, exc)
            continue
        for reco_id in reco_ids:
            try:
                reco = scan.avail[reco_id]
                visu = reco.file_visu_pars
                volumes = series_volumes(visu)
                if volumes < 1 or (volumes == 1 and not _is_3d(visu)):
                    continue
                uid, digest = _clean(visu.get("VisuUid")), ""
                if not uid:
                    with reco.fs.open_binary("%s/visu_pars" % reco.relroot) as fh:
                        digest = hashlib.sha256(fh.read()).hexdigest()
                method = _method(scan, visu)
                found.append(FoundScan(int(scan_id), int(reco_id), _scan_name(scan, visu),
                                       volumes, uid, digest,
                                       _slice_order(scan, visu) if volumes > 1 else (),
                                       method, subject,
                                       (_clean(visu.get("VisuSubjectType")),
                                        _clean(visu.get("VisuSubjectPosition"))),
                                       _volume_tr(scan, visu, method)))
            except Exception as exc:  # noqa: BLE001
                logger.warning("scan %s reco %s could not be read: %s", scan_id, reco_id, exc)
    # This listing already runs in the study reader. Keep all header I/O off Tk.
    try:
        distortion.compiled()
    except ImportError:
        return found
    names = {(s.scan_id, s.reco_id): s.name for s in found}
    for i, scan in enumerate(found):
        if cancelled():
            break
        if scan.volumes < 2 or not distortion._epi(scan.method):
            continue
        ids = distortion.fitting_scans(loader, scan.scan_id, scan.reco_id)
        pairs = tuple((sid, names[sid, scan.reco_id]) for sid in ids if (sid, scan.reco_id) in names)
        if pairs:
            found[i] = replace(scan, reversed_scans=pairs)
    return found


def _nifti_scan(path: str) -> Tuple[Any, int]:
    """(identity, number of volumes) of a NIfTI file."""
    import nibabel as nib

    shape = nib.load(path).shape
    return identity(path), int(shape[3]) if len(shape) == 4 else 1


def _holds_series(path: str) -> bool:
    """Whether the header of a NIfTI file says it is a series; no image data is read."""
    import nibabel as nib

    try:
        shape = nib.load(path).shape
    except Exception:  # noqa: BLE001 - what cannot be read holds none
        logger.warning("%s could not be read", path, exc_info=True)
        return False
    return len(shape) == 4 and int(shape[3]) > 1


# -- the position of the animal -----------------------------------------------------

#: (subject type, position), as ("Quadruped", "Head_Prone"); chosen by hand, None is the header
Position = Optional[Tuple[str, str]]


def viewer_position(app: Any) -> Tuple[Any, bool]:
    """(what the viewer holds, whether that is only what was chosen by hand).

    The one place that reads the panel Orientation. brkraw-viewer 0.6 has no public name for it, so
    this looks at its inner state: ``_pose_hand`` where there is one (None: nothing was chosen), else
    the type and position in force, which 0.6.1rc1 and older set back to the header with every scan.
    (_UNREAD, False) when neither can be read.
    """
    try:
        ctl = getattr(app.viewer_api, "_ctl", None) or app
        by_hand = hasattr(ctl, "_pose_hand")
        found = ctl._pose_hand if by_hand else (ctl.state.viewer.subject_type,
                                                ctl.state.viewer.subject_pose)
        if found is None:
            return None, by_hand
        kind, pose = found
        return (str(kind or ""), str(pose or "")), by_hand
    except Exception:  # noqa: BLE001 - another viewer: the header holds
        logger.debug("the position in the viewer cannot be read", exc_info=True)
        return _UNREAD, False


def _with_header(position: Position, header: Tuple[str, str]) -> Tuple[str, str]:
    """The type and position in force for an image with this ``header``."""
    kind, pose = position or ("", "")
    kind = kind or header[0]
    if not kind:  # as brkraw takes a type that is not recorded
        try:
            from brkraw.resolver.affine import DEFAULT_SUBJECT_TYPE

            kind = str(DEFAULT_SUBJECT_TYPE)
        except ImportError:
            kind = "Biped"
    return kind, pose or header[1]


# -- the model --------------------------------------------------------------------

@dataclass(eq=False)
class _Loaded:
    """One study (or one NIfTI file): the facts of its scans, and everything a person set or a
    step made in it. It changes as a whole with the study that is shown."""

    key: Tuple[str, str]  # ("bruker", folder) or ("nifti", file)
    study: Study
    at: Dict[Tuple[int, int], str] = field(default_factory=dict)  # (scan, reco) -> session key
    numbers: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    volumes: Dict[str, int] = field(default_factory=dict)
    scan_tr: Dict[str, float] = field(default_factory=dict)  # the automatic TR of each scan
    tr_rule: Dict[str, Any] = field(default_factory=dict)  # timing.VolumeTR, of Bruker scans
    order: List[str] = field(default_factory=list)
    labels: Dict[str, str] = field(default_factory=dict)
    listed: bool = False  # the listing has ended
    canceled: bool = False
    anatomy: Dict[str, Tuple[str, int, int]] = field(default_factory=dict)  # id -> (label, scan, reco)
    slice_order: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    reversed_scans: Dict[str, tuple] = field(default_factory=dict)
    methods: Dict[str, str] = field(default_factory=dict)  # of the scans that say it
    # type and position of the animal: as recorded, by (scan, reco); chosen by hand, that of all
    # results here; chosen in the viewer now; that of the viewer when ``position`` was taken
    header: Dict[Tuple[int, int], Tuple[str, str]] = field(default_factory=dict)
    position: Position = None
    viewer: Position = None
    seen: Position = None
    viewer_read: Any = None  # (scan shown, what the viewer held) when it was read last
    asked: Any = _UNREAD  # the position in the viewer that the user was asked about
    #: the locks: they decide what of the fields below counts (see FmriModel._follow_lock)
    steps: Steps = field(default_factory=lambda: Steps(None, "window"))
    vals: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # fields of step 2, per scan
    marks: Dict[str, str] = field(default_factory=dict)  # how the curves show the events
    chosen_anatomy: str = ""  # "scan:S:R" or "mean:<scan>"
    mask_source: str = ""  # the text of the mask chosen last
    mask_note: str = ""  # why the last mask was not made
    niseg_device: str = ""  # chosen for this study, "": that of the settings
    niseg_wanted: Optional[str] = None  # model of the settings of a save that was opened
    atlas_next: Optional[tuple] = None  # (scan, value, path, table): read once the mask has run
    grids: Dict[str, Tuple[Tuple[int, ...], np.ndarray]] = field(default_factory=dict)
    # the first volume of a scan with its affine in every space, and how the viewer turned it
    raw: Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray]]] = field(default_factory=dict)
    turns: Dict[str, Tuple[tuple, Tuple[np.ndarray, int, bool]]] = field(default_factory=dict)
    master: Optional["_Master"] = None
    atlas: Optional["_Atlas"] = None
    # An alignment is its matrix, how it was made and the warnings of its search; what else is
    # said about it comes from _facts. Of each scan to the anatomy, and of the atlas to it.
    s2a: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    t2a: Optional[Dict[str, Any]] = None
    brains: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = field(default_factory=dict)  # by niseg
    # of the last run of step 2 of a scan: folder, motion, censor, dof, warnings
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # the motion of original series that step 3 estimated or took from step 2, by
    # motion_signature; and the corrected series of the shown scan alone, for step 2
    motion_found: Dict[tuple, np.ndarray] = field(default_factory=dict)
    moved: Optional[Dict[str, Any]] = None  # signature, space, realigned
    # kept so that nothing is computed twice, by the ids of all that it is made from
    facts: Dict[tuple, Any] = field(default_factory=dict)
    laid: Dict[str, Tuple[tuple, "_Laid"]] = field(default_factory=dict)
    # mean in the mask of a preview, by (series signature with its scan, (mask id, alignment))
    means: Dict[tuple, np.ndarray] = field(default_factory=dict)
    # where the preview of a scan is made, when it was chosen (see FmriModel.preview_places)
    preview_places: Dict[str, str] = field(default_factory=dict)
    # the result of step 4, per scan: of a task, and of the resting state
    glm: Dict[str, Any] = field(default_factory=dict)
    rest: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)  # of step 5 (see StepOutput)
    # the reports of step 3, by (scan, stage)
    quality: Dict[Tuple[str, str], Any] = field(default_factory=dict)
    qc_chosen: Dict[str, str] = field(default_factory=dict)  # the stage, when both can be judged
    qc_map: Dict[str, str] = field(default_factory=dict)  # the map of step 3 on each scan
    # pictures of step 3 of an opened save, by (scan, stage)
    qc_saved: Dict[Tuple[str, str], Any] = field(default_factory=dict)
    # what the model gives as its own attributes (see _OfStudy)
    species: str = ""
    open_part: Optional[str] = "scan"
    message1: str = ""  # a note of the last action of step 1, or its error; no reasons
    draw_error: str = ""  # why the mask and atlas are not on the scan
    message2: str = ""
    message3: str = ""
    message4: str = ""
    preview_on: bool = False
    preview_data: Optional[Dict[str, Any]] = None
    preview_line: str = ""
    preview_key: Optional[str] = None
    preview_made: Optional[tuple] = None  # what the open preview was made from
    preview_due: bool = False

    def made(self, result: Any, position: Any = _UNREAD) -> Any:
        """``result``, which carries from here on the position it was computed in.

        Every result goes through here when it is stored. ``position``: the one that a run took at
        its start; without it the present one.
        """
        if position is _UNREAD:
            position = self.position
        if isinstance(result, _Atlas) and result.source == "template":
            position = _ANY
        if isinstance(result, dict):
            result["position"] = position
        else:
            result.position = position
        return result

    def stored(self) -> List[Any]:
        """Every result that is kept, whichever scan it is of."""
        return [one for one in [self.master, self.atlas, self.t2a] if one is not None] + [
            one for kept in (
                self.s2a, self.results, self.glm, self.rest, self.quality, self.qc_saved)
            for one in kept.values()]


class _OfStudy:
    """An attribute of the model that belongs to the study that is shown: the field of its
    :class:`_Loaded` with this name (without a leading "_")."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name.lstrip("_")

    def __get__(self, model: Any, owner: Optional[type] = None) -> Any:
        return self if model is None else getattr(model._loaded or model._before, self.name)

    def __set__(self, model: Any, value: Any) -> None:
        setattr(model._loaded or model._before, self.name, value)


class _Line(_OfStudy):
    """A line of the window: the whole text behind a short one goes to the Log when it is set."""

    def __set__(self, model: Any, value: str) -> None:
        super().__set__(model, value)
        model._told(self.name, value)


class _Message(_Line):
    """A text that can tell of results: the refusal instead while they are of another position."""

    def __get__(self, model: Any, owner: Optional[type] = None) -> Any:
        text = super().__get__(model, owner)
        why = "" if model is None or not text else model.position_refusal()
        return why if why and why not in text else text


class _PreviewData(_OfStudy):
    """The curves of the preview, None while they are of another position."""

    def __get__(self, model: Any, owner: Optional[type] = None) -> Any:
        curves = super().__get__(model, owner)
        return curves if model is None else model._in_force(curves)


@dataclass(eq=False)
class _Job:
    text: str
    loaded: Optional[_Loaded]
    stop: threading.Event
    done: Callable[[Any, Optional[BaseException]], None]
    on_cancel: Optional[Callable[[], None]] = None


@dataclass(eq=False)
class _Master:
    """The one brain mask of a study, on the grid of its anatomy."""

    mask: np.ndarray
    affine: np.ndarray
    image: np.ndarray
    anat: str
    id: str
    source: str
    model: str = ""  # the niseg model that made it, "" for another source
    volume: float = 0.0  # mm3
    species: str = ""  # that niseg was told
    # its record: model, grid and kept part; of a mask that was edited, whatever made it first,
    # also "edited" and the voxels added and removed by the last edit
    niseg: Dict[str, Any] = field(default_factory=dict)
    # of a mask made from one label of a layer: its number and name and the layer; else empty
    label: Dict[str, Any] = field(default_factory=dict)
    position: Any = ""  # it was computed in (see _Loaded.made)


@dataclass(eq=False)
class _Atlas:
    id: str
    source: str  # "template", "file" or "layer"
    name: str
    labels: np.ndarray
    affine: np.ndarray
    table: Optional[Dict[int, str]]
    colors: Dict[int, Tuple[int, int, int]]
    mask: Optional[np.ndarray]  # brain of the atlas, on its own grid
    mask_affine: Optional[np.ndarray]
    volume: float = 0.0  # of the brain mask of a template, mm3
    species: str = ""  # of a template
    # of a file or layer: the one image whose grid it fits, an anatomy id ("scan:S:R",
    # "mean:<scan>") or a scan; "" for none
    fit: str = ""
    note: str = ""  # of a file: the image and space it fits
    # of a file chosen ahead of the mask: (labels, affine) as read, its scan and the anatomy then
    given: Optional[Tuple[np.ndarray, np.ndarray]] = None
    given_for: Tuple[str, str] = ("", "")
    position: Any = ""  # it was laid in (see _Loaded.made)


def _file_atlas(name: str, labels: np.ndarray, affine: np.ndarray, table: Any, colors: Any,
                refs: Sequence["_Ref"], given_for: Tuple[str, str]) -> _Atlas:
    """The atlas of a label file, laid on the image of ``refs`` whose grid it has."""
    given, fit, words = (labels, affine), "", ""
    found = _fit_file(labels, affine, refs)
    if found is not None:
        values, affine, fit, words = found
        labels = np.rint(values).astype(np.int32)
    return _Atlas("", "file", name, labels, affine, table, colors, labels > 0, affine, fit=fit,
                  note=words, given=given, given_for=given_for)


@dataclass(eq=False)
class _Laid:
    """The mask and the atlas on the grid of a scan."""

    mask: Optional[np.ndarray] = None
    atlas: Any = None  # of steps.place_atlas
    refused: str = ""  # why the mask cannot be placed
    reasons: Tuple[str, ...] = ()  # all refusals and warnings


@dataclass(eq=False)
class _Inputs:
    """What preview, estimate and run of step 2 are made from."""

    mapping: Dict[str, Any]  # the settings, as for steps.PreprocessSettings
    n: int  # volumes after leaving out
    rows: Optional[np.ndarray]  # of the chosen motion file, one per volume of n
    known_motion: Optional[np.ndarray]  # rows, else what the run estimated
    master: Optional["_Master"]
    s2a: Optional[np.ndarray]  # scan to anatomy, when there is a mask
    censor: Optional[np.ndarray]  # of the run
    labels: Optional[Dict[str, Any]] = None  # as :func:`kept_labels`, when their signal goes out


# -- step 1 and 2: pieces without the window ------------------------------------

def _cache_root() -> str:
    """The cache folder of brkraw-fmri."""
    try:
        from brkraw.core import config as bconfig

        return os.path.join(str(bconfig.cache_dir()), "fmri")
    except Exception:  # noqa: BLE001
        logger.warning("no brkraw cache folder", exc_info=True)
        return os.path.join(tempfile.gettempdir(), "brkraw-fmri")


class _CacheFiles:
    """What of the window's cache has to go. Nothing goes while a thread of the window works, which
    may read it; what cannot be removed (a mapped file that is open, on Windows) is noted and tried
    again at the next removal and when the window is closed."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._left: Dict[str, None] = {}  # in the order they were given
        self._busy = 0

    def enter(self) -> None:
        with self._lock:
            self._busy += 1

    def leave(self) -> None:
        with self._lock:
            self._busy -= 1
        self.flush()

    def remove(self, path: Any) -> None:
        """Remove the file or folder ``path``, now or when no thread works."""
        with self._lock:
            self._left[os.fspath(path)] = None
        self.flush()

    def flush(self) -> None:
        with self._lock:
            if self._busy:
                return
            for path in list(self._left):
                try:
                    if os.path.isdir(path):
                        shutil.rmtree(path)
                    else:
                        os.unlink(path)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.warning("%s could not be removed yet", path, exc_info=True)
                    continue
                del self._left[path]


@dataclass(eq=False)
class _ScanFile:
    """The one file of the shown scan in the cache, which steps 2 and 3 read."""

    ident: Tuple[Any, str]  # study and scan
    shape: Tuple[int, ...]
    affine: np.ndarray
    path: str


def _holds_volumes(path: str, series: Any) -> bool:
    """Whether the first, middle and last volume of the float32 file ``path`` are those of
    ``series``."""
    from .held import Held

    held = Held.open(path)
    n = held.shape[3]
    return all(np.array_equal(np.asarray(series[..., t], dtype=np.float32), held.volume(t),
                              equal_nan=True) for t in sorted({0, n // 2, n - 1}))


def _canonical(data: np.ndarray, affine: np.ndarray,
               dtype: Any = np.float32) -> Tuple[np.ndarray, np.ndarray]:
    """Voxel axes turned to RAS, as the viewer shows an image; ``dtype`` None keeps the values
    as they are (float32 cannot hold the label numbers of some atlases)."""
    from nibabel import orientations

    data, affine = np.asarray(data, dtype=dtype), np.asarray(affine, dtype=float)
    way = orientations.io_orientation(affine)
    return (orientations.apply_orientation(data, way),
            affine @ orientations.inv_ornt_aff(way, data.shape[:3]))


def _first_volume(data: Any) -> np.ndarray:
    data = np.asarray(data)
    while data.ndim > 3:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError("a 3D image was expected, got %d dimensions" % data.ndim)
    return data


def view_turn(raw: np.ndarray, raw_affine: np.ndarray, view: np.ndarray,
              view_affine: np.ndarray,
              expected: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int, bool]:
    """How the viewer turned a scan: (world matrix, shown slice axis, slice axis flipped).

    ``raw`` and ``raw_affine`` are the first volume as brkraw reads it, ``view`` what the viewer
    shows. The world matrix maps the world of ``raw_affine`` to the world of the viewer (a pose
    chosen by hand in the viewer turns every scan of the study). Of turns that fit the image
    equally well the one nearest to ``expected`` (else to no turn) is taken.
    """
    expected = np.eye(4) if expected is None else expected
    raw, view = _first_volume(raw).astype(float), _first_volume(view).astype(float)
    found = []
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((False, True), repeat=3):
            turned = raw.transpose(perm)
            if turned.shape != view.shape:
                continue
            index = np.zeros((4, 4))  # shown voxel -> raw voxel
            index[3, 3] = 1.0
            for shown, source in enumerate(perm):
                index[source, shown] = -1.0 if flips[shown] else 1.0
                if flips[shown]:
                    index[source, 3] = raw.shape[source] - 1
            turned = turned[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
            world = view_affine @ np.linalg.inv(raw_affine @ index)
            # a pose turns the world, it never scales it
            if not np.allclose(world[:3, :3] @ world[:3, :3].T, np.eye(3), atol=1e-2):
                continue
            a, b = turned - turned.mean(), view - view.mean()
            norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
            score = float((a * b).sum()) / norm if norm > 0 else 0.0
            axis = perm.index(2)
            found.append((score, -float(np.abs(world - expected).sum()), world, axis, flips[axis]))
    if not found:
        raise ValueError(short(Say.THIS_SCAN, "the image in the viewer is not on a grid of this "
                                              "scan"))
    best = max(f[0] for f in found)
    _, _, world, axis, flipped = max((f for f in found if f[0] >= best - 1e-6),
                                     key=lambda f: f[1])
    if best < 0.8 and np.ptp(view) > 0:
        raise ValueError(short(Say.THIS_SCAN, "the image in the viewer does not look like this "
                                              "scan"))
    return world, axis, flipped


#: The spaces brkraw writes, the one of its conversion first.
_SPACES = ("subject_ras", "scanner", "raw")
#: subject_ras by the header, beside that of a position chosen by hand: files written without it.
_HEADER = "header"
#: brkraw 0.6.1 and older took an unrecorded subject type as "Biped", newer ones as "Quadruped".
_EARLIER = ("Biped", "Quadruped")


def _records_type(scan: Any, reco_id: int) -> bool:
    try:
        return bool(_clean(scan.avail[reco_id].file_visu_pars.get("VisuSubjectType")))
    except Exception:  # noqa: BLE001 - then it records none
        return False


def read_image(path: str, scan_id: int, reco_id: int,
               position: Position = None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """(first volume, {space: affine}) of one reco through brkraw, voxel order as stored.

    The space "subject_ras" is always there: it is the one right-handed world of step 1. When the
    study records no subject type there are also the "subject_ras" affines of each type.
    ``position`` (type, position) stands for that of the header, whose affine is then "header".
    """
    import brkraw

    scan = brkraw.load(path).avail[scan_id]
    try:  # only the first frame is read
        data = scan.get_dataobj(reco_id, frames="0:1")
    except Exception:  # noqa: BLE001 - no frame axis, or more than one
        data = scan.get_dataobj(reco_id)
    affines: Dict[str, Any] = {}
    chosen = {name: value for name, value in zip(
        ("override_subject_type", "override_subject_pose"), position or ()) if value}
    for space in _SPACES + ((_HEADER,) if chosen else ()):
        try:
            affine = scan.get_affine(
                reco_id, space="subject_ras" if space == _HEADER else space,
                **(chosen if space == "subject_ras" else {}))
        except Exception:  # noqa: BLE001 - not written in this space
            logger.debug("no affine in %s", space, exc_info=True)
            continue
        if affine is not None:
            affines[space] = affine
    for kind in () if _records_type(scan, reco_id) else _EARLIER:
        try:
            affine = scan.get_affine(reco_id, space="subject_ras", override_subject_type=kind)
        except Exception:  # noqa: BLE001 - this brkraw has no such choice
            logger.debug("no affine as %s", kind, exc_info=True)
            continue
        if affine is not None:
            affines[kind] = affine
    for value in [data] + list(affines.values()):
        if isinstance(value, (list, tuple)) and len(value) != 1:
            raise ValueError("scan %d holds more than one slice pack" % scan_id)
    data = data[0] if isinstance(data, (list, tuple)) else data
    if data is None or "subject_ras" not in affines:
        raise ValueError("scan %d could not be read" % scan_id)
    return _first_volume(data), {
        space: np.asarray(a[0] if isinstance(a, (list, tuple)) else a, dtype=float)
        for space, a in affines.items()}


def _read_file_image(path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """The same of a NIfTI file: its own world is the only one."""
    import nibabel as nib

    image = nib.load(path)
    data = image.dataobj[..., 0] if len(image.shape) == 4 else image.dataobj
    return _first_volume(data), {"subject_ras": np.asarray(image.affine, dtype=float)}


def _regrid(data: np.ndarray, affine: np.ndarray, shape: Sequence[int],
            target: np.ndarray) -> np.ndarray:
    """``data`` in the voxel order of the grid (``shape``, ``target``), which holds the same voxels."""
    index = np.linalg.inv(affine) @ target  # voxel of the target -> voxel of the data
    order = [int(np.argmax(np.abs(index[:3, j]))) for j in range(3)]
    if sorted(order) != [0, 1, 2]:
        raise ValueError("the image is not on the grid of this scan")
    out = np.asarray(data).transpose(order)
    flips = [index[order[j], j] < 0 for j in range(3)]
    out = out[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
    if out.shape != tuple(shape):
        raise ValueError("the image is not on the grid of this scan")
    return out


def _pair_grid(source, shape, affine):
    """Stored voxel -> window voxel, allowing only axis permutations and reflections."""
    from nibabel.orientations import inv_ornt_aff, io_orientation

    way = io_orientation(np.linalg.solve(affine, source))
    if not np.isfinite(way).all():
        raise ValueError("The two scans must be on the same voxel grid.")
    stored_shape = tuple(shape[int(i)] for i in way[:, 0])
    if not np.allclose(source @ inv_ornt_aff(way, stored_shape), affine, rtol=0, atol=1e-3):
        raise ValueError("The two scans must be on the same voxel grid.")
    return way, stored_shape


def _reversed_input(path, number, choice, position, shape, affine):
    """Check the headers again on Run. Read the partner only inside correction."""
    import brkraw
    from nibabel.orientations import apply_orientation

    loader = brkraw.load(path)
    sid, reco = number
    other, other_reco = choice
    if other == sid or other_reco != reco:
        raise ValueError("Choose a reversed scan of this reconstruction.")
    first = distortion._header(loader, sid, reco)
    second = distortion._header(loader, other, reco)
    if not all(distortion._epi(h["method"]) for h in (first, second)):
        raise ValueError("Choose two EPI scans for distortion correction.")
    facts = distortion.check_pair(first, second, (sid, other))
    chosen = {k: v for k, v in zip(("override_subject_type", "override_subject_pose"), position or ()) if v}

    def grid(scan_id):
        source = loader.avail[scan_id].get_affine(reco, space="subject_ras", **chosen)
        if isinstance(source, (list, tuple)):
            if len(source) != 1:
                raise ValueError("Choose a scan with one slice pack.")
            source = source[0]
        return _pair_grid(np.asarray(source, dtype=float), shape, affine)

    normal, _ = grid(sid)
    reverse, stored_shape = grid(other)
    if not np.array_equal(normal[facts["axis"]], reverse[facts["axis"]]):
        raise ValueError("The two scans have different phase directions on the window grid.")

    def read():
        nonlocal loader
        from .cli import _physical

        try:
            image = loader.convert(other, reco_id=reco)
        except Exception:  # noqa: BLE001 - one sentence in the run's message
            raise ValueError("The reversed scan could not be read.") from None
        finally:
            loader = None  # release any data cached by the reader along with the partner
        if isinstance(image, (list, tuple)):
            if len(image) != 1:
                raise ValueError("Choose a reversed scan with one slice pack.")
            image = image[0]
        try:
            data = _physical(image, np.float32)
        except Exception:  # noqa: BLE001 - including a missing image or unusable header
            raise ValueError("The reversed scan could not be read.") from None
        if data.ndim not in (3, 4) or data.shape[:3] != stored_shape:
            raise ValueError("The two scans must be on the same voxel grid.")
        return apply_orientation(data, reverse)

    return {"reversed_series": read, "phase_axis": int(normal[facts["axis"], 0])}


def _same_grid(shape: Sequence[int], affine: np.ndarray, other: Sequence[int],
               other_affine: np.ndarray) -> bool:
    return tuple(shape) == tuple(other) and bool(np.allclose(affine, other_affine, atol=1e-3))


def _corners(shape: Sequence[int], affine: np.ndarray) -> np.ndarray:
    corners = np.array(list(itertools.product(*[(0, n - 1) for n in shape[:3]])), dtype=float)
    return corners @ affine[:3, :3].T + affine[:3, 3]


#: (name, id of the anatomy or key of a scan, shape as stored, {space: affine})
_Ref = Tuple[str, str, Tuple[int, ...], Dict[str, np.ndarray]]


def _fit_file(values: np.ndarray, affine: np.ndarray,
              refs: Sequence["_Ref"]) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
    """Find the image of ``refs`` whose grid the file has, in any space brkraw writes or wrote.

    Voxels go by index, not by the world of the file. Returns (values, their subject_ras affine
    in RAS voxel order, id of the image, "image in space"), None when the grid fits none;
    ValueError when it fits in two voxel orders that give different pictures. The spaces of
    earlier conversions are tried only when no present one fits.
    """
    own, own_affine = _canonical(values, affine, None)

    def words(name: str, space: str) -> str:
        if space in _EARLIER:
            return "%s, converted with an earlier brkraw" % name
        if space == _HEADER:
            return "%s in subject_ras by the header" % name
        return "%s in %s" % (name, space)

    for spaces in (_SPACES + (_HEADER,), _EARLIER):
        for name, ref, shape, affines in refs:  # as brkraw writes it
            for space in spaces:
                if space in affines and _same_grid(values.shape, affine, shape, affines[space]):
                    return _canonical(values, affines["subject_ras"], None) + (
                        ref, words(name, space))
        found: List[Tuple[np.ndarray, np.ndarray, str, str]] = []
        for name, ref, shape, affines in refs:  # the same grid with the voxels in another order
            for space in spaces:
                if space not in affines:
                    continue
                turned, turned_affine = _canonical(np.zeros(shape, np.uint8), affines[space])
                if not _same_grid(own.shape, own_affine, turned.shape, turned_affine):
                    continue
                stored = _regrid(values, affine, shape, affines[space])
                found.append(_canonical(stored, affines["subject_ras"], None)
                             + (ref, words(name, space)))
        if not found:
            continue
        first = found[0]
        for other in found[1:]:
            if not (np.array_equal(first[0], other[0])
                    and np.allclose(first[1], other[1], atol=1e-3)):
                raise ValueError(short(Say.ATLAS_ORDER, (
                    "its grid fits %s and %s in different voxel orders, so left and right cannot be "
                    "told; save it on the grid that brkraw converts to" % (first[3], other[3]))))
        return first
    return None


def read_label_table(path: str) -> Tuple[Dict[int, str], Dict[int, Tuple[int, int, int]]]:
    """Names and colors of a label table file (brkraw-tmpl reads it when it is installed)."""
    names: Dict[int, str] = {}
    colors: Dict[int, Tuple[int, int, int]] = {}
    try:
        from brkraw_tmpl.labels import read_labels
    except ImportError:
        read_labels = None
    if read_labels is not None:
        for row in read_labels(path):
            names[int(row.number)] = row.name
            if row.color:
                colors[int(row.number)] = _rgb(row.color)
        return names, colors
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    if text.lstrip().startswith("{"):
        return {int(k): str(v) for k, v in json.loads(text).items()}, colors
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if lines and lines[0].split()[0].lstrip("-").isdigit() and '"' in lines[0]:  # ITK-SNAP
        for line in lines:
            parts = line.split(None, 7)
            number, name = int(parts[0]), line.split('"')[1]
            if number:
                names[number], colors[number] = name, tuple(int(v) for v in parts[1:4])
        return names, colors
    delimiter = "\t" if lines and "\t" in lines[0] else ","
    header = [c.strip().lower() for c in lines[0].split(delimiter)] if lines else []
    column = next((c for c in ("index", "label", "number", "id") if c in header), None)
    if column is None or "name" not in header:
        raise ValueError(short(Say.LABEL_TABLE, "not a label table: it needs the columns index and "
                                                "name"))
    for line in lines[1:]:
        cells = dict(zip(header, (c.strip() for c in line.split(delimiter))))
        number = int(cells[column])
        names[number] = cells["name"]
        if cells.get("color", "").startswith("#"):
            colors[number] = _rgb(cells["color"])
    return names, colors


def _rgb(color: str) -> Tuple[int, int, int]:
    value = str(color).lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def renamed_events(rows: Sequence[Mapping[str, Any]], old: str, new: str,
                   merge: bool = False) -> Optional[List[Dict[str, Any]]]:
    """``rows`` with the condition ``old`` named ``new`` in all events; None, with nothing done,
    when ``new`` is the name of another condition and the two may not become one (``merge``)."""
    new = str(new).strip()
    if not new:
        raise ValueError("Type the new name of the condition.")
    names = {str(r.get("trial_type", paradigm.NA)) for r in rows}
    if old not in names:
        raise ValueError("No event has the condition \"%s\"." % old)
    if new != old and new in names and not merge:
        return None
    return [dict(r, trial_type=new) if str(r.get("trial_type", paradigm.NA)) == old else dict(r)
            for r in rows]


def longest_cycle(events: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """The longest cycle of a task: per condition the median time between onsets, in s."""
    onsets: Dict[str, List[float]] = {}
    for row in events:
        onsets.setdefault(str(row.get("trial_type", paradigm.NA)), []).append(float(row["onset"]))
    cycles = [float(np.median(np.diff(sorted(v)))) for v in onsets.values() if len(v) > 1]
    cycles = [c for c in cycles if c > 0]
    return max(cycles) if cycles else None


def read_motion_file(path: str) -> np.ndarray:
    """(volumes, 6) tx ty tz (mm) rx ry rz (radians) of a text table; one header line may be.

    The columns are in that order, but in a file ".par" the rotations are first: rx ry rz tx ty tz.
    """
    first = motion.rotations_first(path)  # the errors name the columns of this file
    columns = ("rx ry rz in radians, then tx ty tz in mm (a .par file)" if first
               else "tx ty tz in mm, rx ry rz in radians")
    with open(path, encoding="utf-8-sig") as fh:
        lines = [l.replace(",", " ").split() for l in fh if l.strip() and not l.startswith("#")]
    if lines:
        try:
            [float(v) for v in lines[0]]
        except ValueError:
            lines = lines[1:]
    try:
        out = np.array([[float(v) for v in line] for line in lines], dtype=float)
    except ValueError:
        out = np.zeros(0)
    if out.ndim != 2 or out.shape[1] != 6 or not np.isfinite(out).all():
        raise ValueError(short(Say.MOTION_COLUMNS, "the motion file must hold 6 numbers in every "
                                                   "row: " + columns))
    out = motion.in_order(out, path)
    if motion.cannot_be_radians(out):
        raise ValueError(short(Say.MOTION_RADIANS, (
            "the rotations of the motion file are above 0.6: they must be in radians, not degrees "
            "(columns %s: rx ry rz)" % ("1 to 3 of a .par file" if first else "4 to 6"))))
    return out


def _niseg_settings() -> Dict[str, str]:
    """The model and the device of the settings of brkraw ("fmri.niseg")."""
    from . import niseg

    try:
        from brkraw.core import config as bconfig

        return niseg.settings(bconfig.load_config())
    except Exception:  # noqa: BLE001 - no settings that can be read: those of niseg
        return niseg.settings(None)


def moved_mm(matrix: np.ndarray, shape: Sequence[int], affine: np.ndarray) -> float:
    """The largest distance (mm) that ``matrix`` moves a point of the grid (``shape``, ``affine``)."""
    # an affine move of a box is largest at a corner
    corners = np.array(list(itertools.product(*[(0, n - 1) for n in shape[:3]])), dtype=float)
    points = corners @ affine[:3, :3].T + affine[:3, 3]
    moved = points @ matrix[:3, :3].T + matrix[:3, 3] - points
    return float(np.sqrt((moved ** 2).sum(axis=1)).max())


def _content_id(*parts: Any) -> str:
    """"sha256:<hex>" of arrays and plain values: the id of content that is kept in memory."""
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            digest.update(("%s %s " % (part.dtype.str, part.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(part).tobytes())
        else:
            digest.update(json.dumps(part, sort_keys=True).encode("utf-8"))
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def kept_labels(source: str, labels: Sequence[Tuple[int, str]], data: np.ndarray,
                affine: np.ndarray, layer: str = "",
                placed: Optional[tuple] = None) -> Dict[str, Any]:
    """The labels (number, name) whose signal step 2 takes out, copied from a layer: ``data`` is on
    the grid of the scan (``affine`` in subject_ras) and 0 where none of them is. ``placed`` says
    where the atlas of step 1 lay (see ``_atlas_place``) when they are of it, else None."""
    named = [(int(number), str(name)) for number, name in labels]
    return {"source": source, "layer": layer, "labels": named, "data": data, "affine": affine,
            "placed": placed,
            "counts": [int(np.count_nonzero(data == number)) for number, _name in named],
            "id": _content_id(source, named, np.asarray(data, dtype=np.int64),
                              np.round(np.asarray(affine, dtype=float), 6))}


def _label_text(number: int, name: Any) -> str:
    """"3 cortex", the number alone without a name."""
    return ("%d %s" % (number, name or "")).strip()


def _columns_text(names: Sequence[str]) -> str:
    """The columns of a model for a tooltip; those that differ in their last number only are one."""
    groups: Dict[str, List[str]] = {}
    for name in names:
        stem = name if name.startswith("label_") else name.rstrip("0123456789")
        groups.setdefault(stem, []).append(name)
    said = [own[0] if len(own) == 1 else "%s to %s" % (own[0], own[-1])
            for own in groups.values()]
    lines = textwrap.wrap("Columns of the model: " + ", ".join(said), 80)
    return "\n".join(lines[:15] + ["..."] * (len(lines) > 15))


def sentences(reasons: Sequence[Any]) -> str:
    """The reasons one per line, each a sentence with a period; a short text stays as it is, and
    its full one is a sentence."""
    def sentence(text: str) -> str:
        text = text.strip()
        return text and text[0].upper() + text[1:] + ("" if text[-1] in ".!?" else ".")

    out = []
    for text in map(reason, reasons):
        out.append(short(str(text), sentence(text.full)) if isinstance(text, Short)
                   else sentence(text))
    return out[0] if len(out) == 1 else joined(*out)


def _overlap_text(found: float, needed: float, full: str) -> str:
    """The overlap below the one that is needed: with as many digits as tell the two apart."""
    digits = next((n for n in range(2, 9) if "%.*f" % (n, found) != "%.*f" % (n, needed)), 9)
    return short("Overlap: %.*f, needed: %.*f" % (digits, found, digits, needed), full)


def _mm3(volume: float) -> str:
    return "%.0f" % volume if volume >= 10 else "%.2g" % volume


def _volume_mm3(mask: np.ndarray, affine: np.ndarray) -> float:
    from . import niseg, space

    return float(niseg.mask_qc(mask, space.voxel_size(affine))["volume_mm3"])


def _rounded(matrix: np.ndarray) -> List[List[float]]:
    return (np.round(matrix, 8) + 0.0).tolist()  # + 0.0: no -0.0, which has another hash


def _study_key(shown: Mapping[str, Any]) -> Tuple[str, str]:
    """The key of the study of what the viewer shows."""
    return "bruker", os.path.abspath(os.path.expanduser(str(shown.get("dataset_path"))))


def _reports_lost(loaded: "_Loaded") -> List[str]:
    """The reports of step 3, which go with the mask, one line each."""
    return ["3  Data quality of %s, %s: removed" % (loaded.labels[key], stage)
            for key, stage in loaded.quality]


class _PositionPart:
    """The position of the animal that everything is computed in (a part of :class:`FmriModel`).

    It is that of the viewer. Every result carries the position it was computed in, and nothing is
    drawn, computed or saved of one whose position is not in force: when another one is chosen,
    nothing works until the results are reset or the former position is chosen again. Results that
    were opened keep the position of their save in force until the choice in the viewer changes.
    """

    @staticmethod
    def _same_position(loaded: "_Loaded", one: Position, other: Position) -> bool:
        """Whether two choices give every image of the study the same axes."""
        return one == other or bool(loaded.header) and all(
            _with_header(one, header) == _with_header(other, header)
            for header in loaded.header.values())

    def _is_now(self, loaded: "_Loaded", position: Any) -> bool:
        """Whether ``position``, that of a result, is the one in force."""
        if isinstance(position, str):  # _ANY, or none was recorded: then it is never used
            return position == _ANY
        opened = self._same_position(loaded, loaded.viewer, loaded.seen)
        return self._same_position(loaded, position, loaded.position if opened else loaded.viewer)

    @staticmethod
    def _position_of(made: Any) -> Any:
        """The position that a result carries."""
        return made.get("position", "") if isinstance(made, dict) else getattr(made, "position", "")

    def _in_force(self, made: Any, draw: Optional[Callable[..., Any]] = None, *args: Any,
                  **look: Any) -> Any:
        """The one gate of all results: ``made``, None when it was computed in another position
        than the one the viewer has at this moment.

        ``made`` can be a tuple of results that belong together. With ``draw`` it is
        ``draw(*args, **look)`` that is called and given back, or nothing is drawn: every layer,
        image, curve and map made from a result comes to the screen through here.
        """
        self._follow_position()
        for one in made if isinstance(made, tuple) else (made,):
            if one is not None and not self._is_now(self._loaded, self._position_of(one)):
                if draw is not None:
                    self._position_drawn = None  # position_tick clears the screen
                return None
        return made if draw is None else draw(*args, **look)

    def _read_position(self, loaded: "_Loaded", settled: bool) -> bool:
        """Take over the choice of the viewer; False when it has to be read again.

        A viewer without ``_pose_hand`` goes back to the header with every scan: that is no choice.
        Not ``settled``: called amid the work of the viewer, which can still hold what was in force
        for the scan before.
        """
        shown = self._identity() or {"external": ""}
        if "external" in shown or _study_key(shown) != loaded.key:
            return False
        found, by_hand = viewer_position(self.app)
        self._position_raw, self._position_tells = found, by_hand
        if found is _UNREAD:
            # the header counts as the choice, also after one by hand; what comes next is new
            loaded.viewer = loaded.viewer_read = None
            if not self._position_unread:
                self._position_unread = True
                text = ("fMRI: this brkraw-viewer does not tell the position chosen in its panel "
                        "Orientation; until it does, the position of the header counts as the one "
                        "chosen there.")
                try:
                    self.api.log(text)
                except Exception:  # noqa: BLE001
                    logger.info("%s", text)
            return True
        self._position_unread = False
        if by_hand:
            loaded.viewer = None if found == _UNTOLD else found
            return True
        number = (shown.get("scan_id"), shown.get("reco_id"))
        if number not in loaded.header:
            return False
        former, read = loaded.viewer_read, (number, found)
        if read == former:
            return True
        header = loaded.header[number]
        as_header = _with_header(found, header) == _with_header(None, header)
        another = former is None or former[0] != number
        if another and not as_header and not settled:
            return False
        if former is None or not (another and as_header):
            loaded.viewer = None if as_header else found
        loaded.viewer_read = read
        return True

    def _follow_position(self) -> None:
        """The position of the viewer is that of the study, unless results are in another one.

        The gate asks this before each answer; it is cheap while the viewer holds what was read
        last. It draws nothing and never runs within itself: what it finds comes to the screen
        with the next ``changed`` or ``position_tick``.
        """
        loaded = self._loaded
        if (self._following or self._closed or loaded is None or loaded.key[0] != "bruker"
                or not loaded.order):
            return
        self._following = True
        try:
            if self._position_again or viewer_position(self.app)[0] != self._position_raw:
                self._position_again = not self._read_position(loaded, not self._amid_viewer)
            if self._same_position(loaded, loaded.viewer, loaded.position):
                # an opened save keeps its "by hand" until the choice in the viewer changes
                if loaded.position != loaded.viewer and (
                        loaded.viewer != loaded.seen or not self._on_axes(loaded)):
                    loaded.position = loaded.viewer
                loaded.seen, loaded.asked = loaded.viewer, _UNREAD
            elif not (self.step_busy or self.hand is not None or loaded.steps.running
                      or self._qc_run is not None or self._on_axes(loaded)):
                self._take_position(loaded, loaded.viewer)
        finally:
            self._following = False

    def _in_viewer(self, call: Callable[[], None]) -> None:
        """``call`` amid the work of the viewer (see ``_read_position``)."""
        former, self._amid_viewer = self._amid_viewer, True
        try:
            call()
        finally:
            self._amid_viewer = former

    def _position_state(self) -> Tuple[Any, ...]:
        """What the screen, the line and its tooltip show of the position."""
        waits, loaded = self.position_waits(), self._loaded
        return () if loaded is None else (loaded.position, loaded.viewer, waits,
                                          self._position_unread, self._position_tells)

    def position_tick(self) -> None:
        """Bring the screen up to date: the viewer has no event for a position chosen in another
        space than subject_ras."""
        loaded = self._loaded
        if loaded is None or self._closed or loaded.key[0] != "bruker":
            return
        if self._position_state() != self._position_drawn:
            self.changed()

    def position_waits(self) -> bool:
        """Whether anything here is of another position than the one in force: then nothing works."""
        loaded = self._loaded
        self._follow_position()
        return loaded is not None and not all(
            self._is_now(loaded, position)
            for position in [loaded.position] + [self._position_of(o) for o in loaded.stored()])

    def _tell_held_back(self) -> None:
        """Say why what a run made is not shown; the line goes when it is (see ``changed``)."""
        self.status = self._held_back = said("Not shown: %s", self.position_refusal())

    @staticmethod
    def _on_axes(loaded: "_Loaded") -> List[str]:
        """What a change of the position takes away, one line each; [] without a result."""
        return loaded.steps.lost_axes() + _reports_lost(loaded)

    def _take_position(self, loaded: "_Loaded", position: Position) -> str:
        """Everything is computed in ``position`` from here on; nothing in other axes stays."""
        again, atlas, had = [], loaded.atlas, bool(self._on_axes(loaded))
        keeps = atlas is None or atlas.source == "template"  # that has a world of its own
        why = loaded.steps.turn_axes(keeps)
        if why:
            return why
        if not keeps:
            loaded.atlas = None
            again.append("atlas %s" % atlas.name)
        loaded.position, loaded.seen, loaded.asked = position, loaded.viewer, _UNREAD
        for kept in (loaded.raw, loaded.grids, loaded.turns, loaded.brains, loaded.facts, loaded.laid,
                     loaded.means, loaded.quality, loaded.qc_chosen,
                     loaded.qc_saved, loaded.motion_found):
            kept.clear()
        self._drop_scan_files(loaded)
        for key, vals in loaded.vals.items():
            if vals.pop("labels", None) is not None:
                vals.setdefault("pre", {})["label_signal"] = False
                for name, value in (("labels", None), ("label_signal", False)):
                    loaded.steps.choose(key, "preprocess", name, value, ahead=True)
                again.append("labels of step 2 (%s)" % loaded.labels[key])
        self._label_look = None
        self.preview_on, self.preview_data, self.preview_line = False, None, ""
        self._preview_made, self._preview_due, self._preview_cache = None, False, {}
        if had:
            self.message1 = self.message2 = self.message3 = self.message4 = loaded.mask_note = ""
            self.open_part = "mask_atlas"
        if again:
            self.status = "Position %s: choose again: %s" % (
                self._position_text(position), ", ".join(again))
        self._follow_lock(loaded)
        return ""

    # -- what is said of it -----------------------------------------------------

    def _position_text(self, *positions: Position) -> str:
        """The first of ``positions`` for the shown scan; with the type when they differ in it."""
        loaded = self._loaded
        header = loaded.header.get(loaded.numbers.get(self.key), ("", ""))
        found = [_with_header(one, header) for one in positions]
        pose = found[0][1].replace("_", " ") or "not recorded"
        return pose if len({kind for kind, _pose in found}) == 1 else "%s, %s" % (found[0][0], pose)

    def _position_from(self) -> str:
        """Where the position of the results is from: "header", "by hand", or that it is not known
        because the viewer does not tell."""
        position = self._loaded.position
        if position == _UNTOLD or (position is None and not self._position_tells):
            return _UNTOLD_WORDS
        return "header" if position is None else "by hand"

    def position_line(self) -> Tuple[str, str]:
        """(the line of "Scan & events", its tooltip); empty for a file, which has one world."""
        loaded, refusal = self._loaded, self.position_refusal()
        if self.key is None or loaded.key[0] != "bruker":
            return "", ""
        own, now = loaded.position, loaded.viewer
        text, header = self._position_text(own, None, now), self._position_text(None, own, now)
        source = self._position_from()
        beside = "header: " + header
        if text == header and source != _UNTOLD_WORDS:
            beside = "header" if source == "header" else "by hand, as in the header"
        line = "Position: %s (%s)" % (text, beside)
        if source == _UNTOLD_WORDS:
            line += ", from: " + source
        if not self._same_position(loaded, own, now):
            line += "; viewer: %s" % self._position_text(now, own, None)
        tip = Say.POSITION_CHANGE
        if self._position_unread:
            unread = "This viewer does not tell what is chosen there; see Log."
            if own is None:  # else it is not from the header: an opened save, set by hand
                unread = self._told("unread", short(Say.POSITION_HEADER, unread))
            tip += "\n" + unread
        else:
            self._told("unread", "")
        return line, "\n".join(t for t in (tip, refusal) if t)

    def position_refusal(self) -> str:
        """Why nothing works while the viewer has another position, "" when it has not."""
        if not self.position_waits():
            self._told("position", "")
            return ""
        loaded = self._loaded
        own = self._position_text(loaded.position, loaded.viewer)
        now = self._position_text(loaded.viewer, loaded.position)
        why = short(Say.POSITION % (now, own), (
            'The viewer has the position %s, the results here are in %s: press "Reset..." of '
            "Scan, or choose %s in its panel Orientation again." % (now, own, own)))
        self._told("position", why)
        return why

    def position_question(self) -> Optional[Tuple[str, str, bool]]:
        """What to ask the user now, as one of :meth:`resets`; once for each choice."""
        loaded = self._loaded
        if (not self.position_waits() or self.step_busy or self.hand is not None
                or loaded.asked == loaded.viewer):
            return None
        loaded.asked = loaded.viewer
        return self._position_reset()

    def _position_reset(self) -> Tuple[str, str, bool]:
        loaded = self._loaded
        return ("Take the position %s (now %s)" % (
            self._position_text(loaded.viewer, loaded.position),
            self._position_text(loaded.position, loaded.viewer)), "position", False)

    def position_record(self) -> Optional[Dict[str, Any]]:
        """The position of the results of the shown scan, for the saved settings."""
        loaded = self._loaded
        if loaded.key[0] != "bruker":
            return None
        header = loaded.header[loaded.numbers[self.key]]
        kind, pose = _with_header(loaded.position, header)
        return {"type": kind, "position": pose, "from": self._position_from(),
                "header": {"type": header[0], "position": header[1]}}

    def _saved_position(self, record: Optional[Mapping[str, Any]]) -> Position:
        """The position of a save; one without a record was made with the header."""
        loaded = self._loaded
        if not record:
            return None
        found = record["type"], record["position"]
        if record["from"] != "by hand" and found == _with_header(
                None, loaded.header[loaded.numbers[self.key]]):
            return None if record["from"] == "header" else _UNTOLD
        return found

    def _take_saved_position(self, record: Optional[Mapping[str, Any]]) -> str:
        """Before a save is put back: its position is that of the study; returns why not."""
        loaded, position = self._loaded, self._saved_position(record)
        if position is None and self._same_position(loaded, loaded.viewer, None):
            position = loaded.viewer  # by hand when the viewer says so, on the same axes
        self._position_again = True
        if self._same_position(loaded, position, loaded.position):
            if position is not None:
                loaded.position = position
            return ""
        steps = loaded.steps
        if loaded.quality or (steps.get(self.key, "mask")["locked"] and not steps.passed) or any(
                steps.holds(key, slot) for key in loaded.order
                for slot in ("align", "preprocess", "glm", "rest")):
            both = (self._position_text(position, loaded.position),
                    self._position_text(loaded.position, position))
            return short(Say.POSITION % both, "it is in the position %s, the results of this study "
                                              "are in %s; reset those first" % both)
        return self._take_position(loaded, position)

    def opened_position(self) -> str:
        """What to say of a save opened in another position than that of the viewer."""
        loaded = self._loaded
        if self._same_position(loaded, loaded.position, loaded.viewer) or not self._on_axes(loaded):
            return ""  # a save of quality reports alone puts no result back
        return " Position %s as saved, the viewer has %s." % (
            self._position_text(loaded.position, loaded.viewer),
            self._position_text(loaded.viewer, loaded.position))


class _StepOne:
    """Step 1: mask, atlas, align (a part of :class:`FmriModel`)."""

    species = _OfStudy()
    message1 = _Message()
    mask_note = _Message()
    message2 = _Message()
    _draw_error = _Line()
    preview_on = _OfStudy()
    preview_data = _PreviewData()
    preview_line = _Message()
    _preview_key = _OfStudy()
    _preview_made = _OfStudy()
    _preview_due = _OfStudy()

    def _init_steps(self) -> None:
        self.left_note = ""  # for the tooltip of the degrees of freedom
        self._label_look: Optional[Dict[str, Any]] = None  # the layer that "Choose..." read
        self._underlay_seen: Any = None  # (of what, the line about the grid of the underlay)
        self.progress_fraction: Optional[float] = None
        self.sources: Optional[Dict[str, Any]] = None
        self._model_import: Optional[_Job] = None  # import_run can still install a model after Cancel
        # what is done by hand in the viewer now: an alignment, or the edit of the mask
        self.hand: Optional[Dict[str, Any]] = None
        self._reading = False
        self._drawn: Any = None
        self._drawing = False  # inside the add calls of _draw_layers
        self._layers: Dict[str, str] = {}  # "mask" / "atlas" -> layer id
        self._step_job: Optional[_Job] = None
        self._preview_time = 0.0
        self._preview_cache: Dict[str, Any] = {}
        self._settings_file = os.path.join(_cache_root(), "window.json")
        self._last_species = ""  # chosen last, in any study: only the first value of a new one
        try:
            with open(self._settings_file, encoding="utf-8") as fh:
                self._last_species = str(json.load(fh).get("species", ""))
        except (OSError, ValueError, AttributeError):
            pass
        self.species = self._last_species

    # -- jobs of the steps ----------------------------------------------------

    @property
    def step_busy(self) -> bool:
        return self._reading or (self._step_job is not None and self._step_job in self._jobs)

    def task(self, text: str, work: Callable[[threading.Event, Callable[[str, float], None]], Any],
             done: Callable[[Any, Optional[BaseException]], None],
             on_cancel: Optional[Callable[[], None]] = None) -> bool:
        """One job of a step at a time; False when one runs already."""
        if self.step_busy:
            self.status = Say.WAIT
            self.on_change()
            return False
        job_text = [text]
        loaded = self._loaded
        had = [] if loaded is None else loaded.stored()

        def report(label: str, fraction: float) -> None:
            self.progress_fraction = float(fraction)

        def finished(result: Any, error: Optional[BaseException]) -> None:
            self.progress_fraction = None
            done(result, error)
            if loaded is not None and loaded is self._loaded and any(
                    self._in_force(one) is None for one in loaded.stored()
                    if not any(one is former for former in had)):
                self._tell_held_back()

        self.progress_fraction = None
        self.status = ""
        self.run(job_text[0], None, lambda stop: work(stop, report), finished)
        self._step_job = self._jobs[-1]
        self._step_job.on_cancel = on_cancel
        self.on_change()
        return True

    def _tell(self, loaded: "_Loaded", line: str) -> None:
        """A line for the status, with the name of the study when another one is shown."""
        self.status = line if loaded is self._loaded else self._of(
            os.path.basename(loaded.key[1]), line)

    @staticmethod
    def _of(name: str, line: str) -> str:
        """A line with the name of what it is about, in its full text too."""
        full = getattr(line, "full", "")
        return short("%s: %s" % (name, line), full and "%s: %s" % (name, full))

    def _say1(self, loaded: "_Loaded", line: str) -> None:
        """A message of step 1 of a study, in the status line too when another one is shown."""
        loaded.message1 = line
        if loaded is self._loaded:
            self._told("message1", line)
        else:
            self._tell(loaded, line)

    # -- what the scan has ----------------------------------------------------

    def _vals(self) -> Dict[str, Any]:
        if self._loaded is None or self.key is None:
            return {}
        return self._loaded.vals.setdefault(self.key, {})

    # -- the locks ------------------------------------------------------------

    def _gate(self, slot: str, key: Optional[str] = None, say: str = "") -> str:
        """Why a slot of :mod:`window_lock` cannot be changed now, "" when it can.

        The first line of every action that changes a choice or starts work. ``say`` names the
        message that takes the line. While the mask is edited nothing of any scan can be changed,
        nor of a study opened meanwhile.
        """
        loaded, key = self._loaded, key or self.key
        if loaded is None or key not in loaded.labels:
            return ""  # nothing is chosen that could change
        why = self.position_refusal() or loaded.steps.refusal(key, slot, ahead=True)
        if not why and slot == "edit":
            if self.step_busy or self.hand is not None:
                why = Say.WAIT
            elif loaded.master is None:
                why = requires(["brain mask"])
        elif not why and loaded.steps.status(key, slot) == CLOSED:
            why = requires(self._ahead_of(loaded, key, slot)[0])
            if not why and slot not in _AHEAD:  # closed behind its own step
                why = "%s is closed: press \"Reset...\" to change it." % TITLES[slot]
        if (not why and slot == "align" and loaded.t2a is not None
                and loaded.t2a["from"] == key and loaded.steps.status(key, "t2a") == LOCKED):
            why = short(Say.ATLAS_IN_USE % TITLES["t2a"], (
                "The atlas lies where this scan lies, and another scan uses it: reset \"%s\" "
                "first." % TITLES["t2a"]))
        if not why and self.mask_edit:
            why = _WAIT  # also for another study opened during the edit
        if why and say:
            setattr(self, say, why)
            self.on_change()
        return why

    def can_change(self, slot: str, key: Optional[str] = None) -> bool:
        """Whether the fields of a slot can be changed now; those of a locked step are gray."""
        return (key or self.key) is not None and not self._gate(slot, key)

    @staticmethod
    def _scan_needs(session: Any) -> List[str]:
        """What "Scan & events" still needs before it can be taken as given."""
        out = [] if session.value("tr") is not None else ["volume TR"]
        if session.mode == "task" and not session.value("events"):
            out.append("events")
        return out

    def _untouched(self, loaded: "_Loaded", key: str) -> bool:
        """Whether nothing of step 1 was made, taken or begun: then it is passed over by itself."""
        steps = loaded.steps
        return (loaded.atlas is None and loaded.atlas_next is None and not steps.holds(key, "mask")
                and steps.status(key, "mask") != LOCKED
                and steps.running not in ("mask", "atlas"))

    def _ahead_of(self, loaded: "_Loaded", key: str, slot: str) -> Tuple[List[str], List[str]]:
        """(what is missing before a slot, first first; what a run of it takes by itself).

        A scan that is ready as given is taken ("scan"), and so is a step 1 that nobody touched
        ("pass"). A result that waits for "Confirm" is never taken as looked at.
        """
        steps, needs, takes = loaded.steps, [], []  # type: Any, List[str], List[str]

        def locked(one: str) -> bool:
            return steps.status(key, one) == LOCKED

        if slot == "scan":
            return needs, takes
        if not locked("scan"):
            needs += self._scan_needs(loaded.study.session(key))
            takes.append("scan")
        if slot in ("mask", "atlas"):
            return needs, takes
        chosen = "atlas" in steps.get(key, "atlas")["choices"]
        if slot in ("align", "t2a"):  # within step 1
            if not locked("mask"):
                needs.append("confirm the brain mask" if steps.holds(key, "mask") else "brain mask")
            if not chosen:
                needs.append("atlas" if slot == "t2a" else 'atlas or "No atlas"')
            elif locked("mask") and not locked("atlas"):
                needs.append("confirm the atlas")
            return needs, takes
        if not locked("mask"):
            if steps.holds(key, "mask"):
                needs.append(_CONFIRM % "1 Mask, atlas, align")
            elif self._untouched(loaded, key):
                takes.append("pass")
            else:
                needs.append("brain mask (step 1)")
        elif not locked("atlas") and not chosen:
            needs.append('atlas or "No atlas" (step 1)')
        elif not locked("align") and loaded.atlas is not None and loaded.t2a is None \
                and locked("atlas"):
            needs.append("atlas alignment (step 1)")
        elif not locked("align"):
            needs.append(_CONFIRM % "1 Mask, atlas, align")
        if slot != "preprocess" and not locked("preprocess"):
            needs.append(_CONFIRM % "2 Preprocess" if steps.holds(key, "preprocess")
                         else "2 Preprocess")
        return needs, takes

    def _take(self, slot: str) -> str:
        """What comes before a slot is taken as the user would by hand, and the part that is open
        stays; returns why not, "" when done."""
        needs, takes = self._ahead_of(self._loaded, self.key, slot)
        if needs:
            return requires(needs)
        for what in takes:
            why = (self._continue(what) if what == "scan" else self._pass_over())
            if why:
                return why
        return ""

    def requires(self, part: str) -> str:
        """The one line that says why Run (or Continue, or Save) of a part is off, "" when it can
        be pressed: from the locks and the inputs."""
        loaded, key = self._loaded, self.key
        if key is None:
            return requires(["scan"])
        if self.position_waits():
            return requires(["position %s in the viewer, or \"Reset...\" of Scan"
                             % self._position_text(loaded.position, loaded.viewer)])
        if part == "scan":
            return requires([] if loaded.steps.status(key, "scan") == LOCKED
                            else self._scan_needs(self.session))
        slot = {"mask_atlas": "mask", "qc": "preprocess", "four": self._four_slot()}.get(part, part)
        if part == "output":
            needs = self._output_needs()
        else:
            needs = self._ahead_of(loaded, key, slot)[0]
        if not needs and part == "preprocess":
            needs = self._needs_two()
        if not needs and part == "four" and slot == "glm" \
                and self.fields()["filter_kind"] in ("low", "band"):
            needs = [Say.FILTER]
        if not needs and part not in ("qc", "output") and loaded.steps.status(key, slot) == LOCKED:
            needs = ['"Reset..." of step %s' % part_number(part)]
        if not needs and self.hand is not None:
            needs = ["Use or Cancel of the brain mask" if self.mask_edit
                     else "Apply or Cancel in the viewer"]
        if not needs and self.step_busy:
            needs = ["end of the running work"]
        return requires(needs)

    def why_off(self, slot: str, key: Optional[str] = None) -> str:
        """Why the fields of a slot are gray, for their tooltip; "" when they are not."""
        key = key or self.key
        if key is None:
            return requires(["scan"])
        why = self._gate(slot, key)
        if not why or why.startswith("Requires") or self.position_waits():
            return why
        steps = self._loaded.steps
        step = "align" if slot == "t2a" else slot
        if slot != "edit" and steps.status(key, step) == LOCKED:
            part = _PART_OF[step]
            return requires(['"Reset..." of %s' % ("Scan" if part == "scan"
                                                   else "step %s" % part_number(part))])
        if steps.running or self.mask_edit or (slot == "edit" and self.step_busy):
            return requires(["end of the running work"])
        return self._told("why " + slot, why)

    def _begin(self, slot: str, say: str, key: Optional[str] = None) -> Optional[Run]:
        """A step begins to run, and what is ready before it is taken; None (and why) when it
        cannot."""
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return None
        run, why = None, self.position_refusal() or (
            self._take(slot) if key in (None, self.key) else "")
        if not why:
            run, why = self._loaded.steps.start(key or self.key, slot, ahead=slot == "atlas")
        if run is None:
            setattr(self, say, why)
            self.on_change()
        return run

    def _follow_lock(self, loaded: "_Loaded") -> None:
        """Drop everything :mod:`window_lock` does not hold any more, and tell the sessions.

        The one place where a kept result goes, whatever made it go.
        """
        steps, gone = loaded.steps, False
        for key in loaded.order:
            session = loaded.study.session(key)
            if key in loaded.results and not steps.holds(key, "preprocess"):
                gone = True
                folder = loaded.results.pop(key)["folder"]
                if loaded is self._loaded and key == self.key and (
                        self.shown_result() or self.shown_motion()):
                    self.api.close_derived()
                session.drop("preprocess")
                self._cache.remove(folder)
            for slot, step in SESSION_STEP.items():
                if key in getattr(loaded, slot) and not steps.holds(key, slot):
                    del getattr(loaded, slot)[key]
                    session.drop(step)
            if key in loaded.s2a and not steps.holds(key, "align"):
                gone = True
                del loaded.s2a[key]
                loaded.brains.pop(key, None)
            if steps.status(key, "align") != LOCKED or steps.passed:
                session.drop("mask_atlas")
            if loaded.master is not None and not steps.holds(key, "mask"):
                gone, loaded.master = True, None
            if loaded.t2a is not None and not steps.holds(key, "t2a"):
                gone, loaded.t2a = True, None
        if gone:
            for kept in (loaded.facts, loaded.laid, loaded.means):
                kept.clear()
        self._follow_qc_lock(loaded)
        self._tell_sessions(loaded)

    def _tell_sessions(self, loaded: "_Loaded") -> None:
        """The present mask, atlas and alignments, for the records of later steps."""
        master = None if loaded.master is None else loaded.master.id
        if (loaded.study.master() or {}).get("master") != master:
            loaded.study.set_master(master)
        atlas = self._atlas_of(loaded)
        laid = None if loaded.t2a is None else _rounded(loaded.t2a["matrix"])
        for key in loaded.order:
            session = loaded.study.session(key)
            session.change("atlas", None if atlas is None else atlas.id)
            session.change("template", atlas.id if atlas is not None
                           and atlas.source == "template" else None)
            moved = _rounded(loaded.s2a[key]["matrix"]) if key in loaded.s2a else None
            session.change("alignment", None if moved is None and laid is None
                           else {"atlas": laid, "scan": moved})

    def _lead(self) -> None:
        """Show the step that is open now."""
        step = self._loaded.steps.open_step(self.key) if self.key else None
        if step is not None:
            self.open_part = _PART_OF[step]

    def continue_step(self, step: str) -> str:
        """"Continue" or "Confirm": lock a step that needs the user's word; returns why not, ""
        when done."""
        why = self._continue(step)
        if not why:
            self._lead()
            self.changed()
        return why

    def _continue(self, step: str) -> str:
        why, loaded, key = "", self._loaded, self.key
        if key is None:
            return "No scan is chosen."
        why = self.position_refusal()  # before anything else is said of the step
        if step == "scan":
            why = why or requires(self._scan_needs(self.session))
        if self.step_busy or self.hand is not None:
            why = why or Say.WAIT
        why = why or loaded.steps.lock(key, step)
        if why:
            self.status = why
            self.on_change()
            return why
        if step == "mask":
            self._waiting_atlas_locked(loaded, key)
        if step == "align" and loaded.master is not None:
            atlas, reasons = self.atlas(), self._reasons(key)
            session = loaded.study.session(key)
            token = session.start("mask_atlas", settings={
                "master": loaded.master.id, "anatomy": loaded.master.anat,
                "atlas": None if atlas is None else atlas.id,
                "atlas_to_anatomy": None if atlas is None else _rounded(loaded.t2a["matrix"]),
                "scan_to_anatomy": _rounded(self._s2a(key)["matrix"])})
            session.finish(token, look=bool(reasons), message=whole(sentences(reasons)))
        self.status = ""
        return ""

    def pass_over(self) -> str:
        """"No mask, no atlas": steps 1a to 1c are passed over; returns why not."""
        why = self._gate("mask", say="message1")
        if self.key is None or why:
            return why
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return self.status
        why = self._take("mask") or self._pass_over()
        if not why:
            self._lead()
            self.changed()
        return why

    def _pass_over(self) -> str:
        loaded = self._loaded
        why = loaded.steps.pass_over(self.key)
        if why:
            return why
        self.message1 = loaded.mask_note = ""
        if loaded.atlas is not None:
            self.message1 = "Atlas %s: not used, kept for \"Reset...\" of step 1" % loaded.atlas.name
        self._follow_lock(loaded)
        return ""

    def resets(self, part: str) -> List[Tuple[str, str, bool]]:
        """(text, step, shared) of what "Reset..." of a part can open again; [] when nothing."""
        loaded, key = self._loaded, self.key
        if key is None:
            return []
        steps = loaded.steps
        if self.position_waits():
            return [self._position_reset()] if part == "scan" else []
        if part == "mask_atlas" and steps.passed:
            return [("Step 1 (%s)" % NO_MASK, "mask", False)]
        out = [(TITLES[s] + (" of this scan" if s == "align" else ""), s, False)
               for s, where in _PART_OF.items()
               if where == part and steps.status(key, s) == LOCKED]
        if part == "mask_atlas" and steps.status(key, "t2a") == LOCKED:
            out.append((TITLES["t2a"] + " (all scans)", "align", True))
        return out

    def lost(self, step: str, shared: bool = False) -> List[str]:
        """What a reset takes away, one line each, for the question."""
        if step == "position" and self.key is not None:
            return self._on_axes(self._loaded)
        if self.key is None or self.position_waits():  # "Reset..." offers only the position
            return []
        return self._loaded.steps.lost(self.key, step, shared)

    def reset(self, step: str, shared: bool = False) -> str:
        """"Reset...": the step is open with its choices and all later ones are empty."""
        if self.key is None:
            return "No scan is chosen."
        loaded = self._loaded
        if step == "position":
            why = Say.WAIT
            if not self.step_busy and self.hand is None:
                why = self._take_position(loaded, loaded.viewer) if self.position_waits() else ""
            if why:
                self.status = why
            self.changed()
            return why
        # "Reset..." offers nothing else then: the results wait for the answer about the position
        why = (self.position_refusal() or (_WAIT if self.mask_edit else "")
               or loaded.steps.reset(self.key, step, shared))
        if why:
            self.status = why
            self.on_change()
            return why
        if step == "scan":
            self._drop_scan_files(loaded)
        self._clear_lines()
        self._follow_lock(loaded)
        self.open_part = _PART_OF["mask" if step in ("mask", "atlas", "align") else step]
        self.changed()
        return ""

    def _clear_lines(self) -> None:
        """A step of the shown study was reset: what was said of the later ones, and the preview,
        go."""
        self.message1 = self.message2 = self.message4 = self.status = ""
        self.message3 = self.mask_note = ""
        self.preview_on, self.preview_data, self.preview_line = False, None, ""
        self._preview_made, self._preview_due, self._preview_cache = None, False, {}

    def step_line(self, part: str) -> str:
        """What comes first, for the body of a part that cannot begin yet; "" when it can.

        While the results are of another position it is the refusal; not for "Scan & events", which
        nothing comes before: there ``requires`` gives the line, and the body stays.
        """
        loaded, key = self._loaded, self.key
        first = self._four_slot() if part == "four" else next(
            (s for s, where in _PART_OF.items() if where == part), None)
        if key is None or first is None:
            return ""
        why = "" if first == "scan" else self.position_refusal()
        if why or loaded.steps.status(key, first) != CLOSED:
            return why
        if first == "mask" and loaded.master is not None:
            return ""  # a shared mask awaiting confirmation can still be edited on this scan
        return requires(self._ahead_of(loaded, key, first)[0])

    def continues(self, part: str) -> Tuple[str, str]:
        """(step, text of the button) that the user locks in a part now, ("", "") when none.

        None while the results are of another position: step_line and continue_step say why.
        """
        loaded, key = self._loaded, self.key
        step = None if key is None or self.position_waits() else loaded.steps.open_step(key)
        if step is None or _PART_OF[step] != part or self.step_busy or self.hand is not None:
            return "", ""
        if step in ("mask", "preprocess", "glm", "rest") and not loaded.steps.holds(key, step):
            return "", ""
        if step == "atlas":
            if "atlas" not in loaded.steps.get(key, step)["choices"]:
                return "", ""
            return step, "Continue %s" % ("without an atlas" if loaded.atlas is None
                                          else "with this atlas")
        if step == "align" and loaded.atlas is not None and loaded.t2a is None:
            return "", ""
        return step, "Continue" if step == "scan" else "Confirm"

    def _underlay_scan(self) -> Optional[Tuple[int, int]]:
        try:
            under = self.api.underlay
            return int(under["scan_id"]), int(under["reco_id"])
        except Exception:  # noqa: BLE001 - none, or a file
            return None

    def anatomy_options(self) -> List[Tuple[str, str]]:
        loaded = self._loaded
        if loaded is None:
            return []
        out = [(k, v[0]) for k, v in loaded.anatomy.items()] + [("mean", "mean of this scan")]
        chosen = self.anatomy()
        if chosen not in dict(out):  # the anatomy of the study is the mean of another scan
            out.append((chosen, "mean of %s" % loaded.labels[chosen[5:]]))
        return out

    def anatomy(self) -> str:
        """The anatomy of the study: "scan:S:R", "mean" of the shown scan or "mean:<scan>"."""
        value = self._anat_id()
        return "mean" if value == "mean:%s" % self.key else value

    def set_anatomy(self, value: str) -> None:
        if self._gate("mask", say="message1") or value not in dict(self.anatomy_options()):
            return
        loaded, former = self._loaded, self._anat_id()
        loaded.chosen_anatomy = "mean:%s" % self.key if value == "mean" else value
        if loaded.chosen_anatomy != former:
            loaded.steps.choose(self.key, "mask", "anatomy", loaded.chosen_anatomy, ahead=True)
        self._follow_lock(loaded)
        self.changed()

    def _anat_id(self) -> str:
        """The anatomy of the study: that of the mask when there is one, else the chosen one."""
        loaded = self._loaded
        if loaded.master is not None:
            return loaded.master.anat
        scan = self._underlay_scan()
        under = "scan:%d:%d" % scan if scan else None
        return loaded.chosen_anatomy or (under if under in loaded.anatomy
                                         else "mean:%s" % self.key)

    # -- the sources of masks and atlases -------------------------------------

    def load_sources(self, *, after_install: bool = False, model_error: str = "") -> None:
        """List sources in a thread, keeping an import error visible through the refresh."""
        if self._model_import is not None:
            return  # a refresh must not offer Add again while import_run is still writing
        if self.sources is not None and not self.sources.get("canceled"):
            return
        pending = self.sources = {"ready": False, "niseg": [], "niseg_line": "", "entries": [],
                                  "tmpl_line": "", "preset": "", "gpu_line": ""}

        def work(stop: threading.Event) -> Dict[str, Any]:
            from . import niseg, templates

            out: Dict[str, Any] = {"ready": True, "niseg": [], "niseg_line": "", "entries": [],
                                   "tmpl_line": "", "preset": "", "gpu_line": ""}
            ok, why = niseg.available()
            if ok:
                try:
                    found = niseg.models()
                    wanted = _niseg_settings()["model"]
                    named = niseg.find_model(found, wanted)
                    found.sort(key=lambda m: (m[0] != named, niseg.trained_grid(m[0]) is None,
                                              not m[3], m[3], m[1], m[0]))
                    for ref, plugin, _created, alias in found:
                        name = alias or "%s %s" % (plugin, ref.split("/")[-1])
                        out["niseg"].append(("niseg:%s" % ref, "niseg: %s" % name))
                    if not found:
                        out["niseg_action"] = "add"
                        out["niseg_line"] = short(Say.NO_MODEL, (
                            "No niseg model is installed. Use Add model... or choose a file or a layer."))
                    elif named or niseg.trained_grid(found[0][0]) is not None:
                        out["preset"] = "niseg:%s" % found[0][0]
                    if wanted and not named:
                        out["niseg_line"] = joined(out["niseg_line"],
                                                   "Model of the settings: not installed: %s" % wanted)
                    out["gpu_line"] = niseg.device_problem("gpu")
                except Exception as exc:  # noqa: BLE001
                    out["niseg_line"] = "The niseg models could not be listed: %s" % exc
            else:
                out["niseg_action"] = "install"
                out["niseg_line"] = short(Say.RESTART_NISEG if after_install else Say.NO_NISEG,
                                          "%s. A file or a layer works without it." % why)
            if not templates.available():
                out["tmpl_line"] = short(Say.NO_TMPL, (
                    "brkraw-tmpl is not installed: pip install brkraw-tmpl to choose templates. A "
                    "file or a layer works without it."))
            else:
                try:
                    out["entries"] = templates.choices()
                    if not out["entries"]:
                        out["tmpl_line"] = short(Say.NO_TEMPLATE, (
                            "The template library is empty: add one with \"brkraw tmpl add\", or "
                            "use a file or a layer."))
                except Exception as exc:  # noqa: BLE001
                    out["tmpl_line"] = "The template library could not be read: %s" % exc
            return out

        def done(result: Any, error: Optional[BaseException]) -> None:
            if self.sources is not pending:
                return  # a newer request from the Plugin manager superseded this one
            if error is None:
                self.sources = result
                if model_error:
                    result["niseg_line"] = joined(result["niseg_line"], model_error)
                for name in ("niseg_line", "tmpl_line"):
                    result[name] = self._told(name, result[name])
            else:
                self.sources = None
                self.message1 = "Models and templates could not be listed: %s" % error

        self.run("Looking for models and templates...", None, work, done)

    def add_niseg_model(self, path: str) -> None:
        """Import a chosen model archive in the worker, then list the installed models again."""
        sources = self.sources
        if not path or not sources or sources.get("niseg_action") != "add":
            return
        loaded = self._loaded

        def work(stop: threading.Event) -> str:
            try:
                from niseg.models.package import import_run

                import_run(path)
            except FileExistsError:
                pass  # already in the store
            except Exception as exc:  # noqa: BLE001 - one line, no worker traceback
                return "Could not add niseg model: %s" % (" ".join(str(exc).split()) or type(exc).__name__)
            return ""

        def done(problem: str, error: Optional[BaseException]) -> None:
            self._model_import = None
            if sources.get("canceled"):
                if self._loaded is not loaded:
                    return  # the new study can request its own list when the step opens
                problem, error = "", None
            self.sources = None
            self.load_sources(model_error=str(error) if error else problem)

        sources.pop("niseg_action")
        self.run("Adding niseg model...", None, work, done)
        self._model_import = self._jobs[-1]
        self._model_import.on_cancel = lambda: sources.update(canceled=True)
        self.on_change()

    def species_options(self) -> List[str]:
        entries = (self.sources or {}).get("entries", [])
        return sorted({e.species for e in entries if e.species})

    def set_species(self, text: str) -> None:
        """The species of this study alone, as long as its mask or its atlas can be changed."""
        text = text.strip().lower()
        if text == self.species or (self._gate("mask") and self._gate("atlas", say="message1")):
            return
        self.species = self._last_species = text
        try:
            os.makedirs(os.path.dirname(self._settings_file), exist_ok=True)
            with open(self._settings_file, "w", encoding="utf-8") as fh:
                json.dump({"species": text}, fh)
        except OSError as exc:
            logger.warning("the species is not remembered: %s", exc)
        self.on_change()

    def underlay_line(self) -> str:
        """That the underlay has another grid than the scan, with both; "" when it has not."""
        from . import niseg

        read = getattr(self.api, "get_underlay", None)
        if self.key is None or not callable(read) or not self._shown_is(self.key):
            return ""
        state = (self.key, self._space(), repr(getattr(self.api, "underlay", None)))
        if self._underlay_seen is not None and self._underlay_seen[0] == state:
            return self._underlay_seen[1]
        try:
            found, line = read(), ""
            shape, affine = self._view_grid(self.key)
            if found is not None and niseg.grids_differ(np.shape(found[0]), found[1], shape, affine):
                line = "Underlay on another grid: %s; scan: %s" % (
                    niseg.grid_text(np.shape(found[0]), found[1]), niseg.grid_text(shape, affine))
        except Exception:  # noqa: BLE001 - it is asked again at the next event of the viewer
            logger.debug("no underlay", exc_info=True)
            return ""
        self._underlay_seen = (state, line)
        return line

    def _on_underlay(self, **_payload: Any) -> None:
        def again() -> None:
            self._underlay_seen = None
            self.on_change()

        self._in_viewer(again)

    def _label_layers(self) -> List[Tuple[str, str]]:
        ours = list(self._layers.values()) + [self.hand["layer"] if self.hand else None]
        try:
            return [(str(li.id), str(li.name)) for li in self.api.layers.list_layers()
                    if li.kind == "label" and str(li.id) not in ours]
        except Exception:  # noqa: BLE001
            return []

    def _read_layer(self, key: str, lid: str) -> Tuple[Any, np.ndarray, np.ndarray]:
        """(the layer as the viewer lists it, its voxels on its own grid, their affine in
        subject_ras of the scan ``key``), read on the window's thread.

        The affine has the transform of the layer in it, so that the voxels lie where the viewer
        shows them on the scan: the mask, the atlas and the label signal are all placed by it.
        """
        self._need_shown(key)
        shape, affine, shown = self._grid(key)
        if shown is None or self._not_yet(key):
            raise ValueError("show the scan in the viewer first")
        info = {str(li.id): li for li in self.api.layers.list_layers()}.get(lid)
        if info is None:
            raise ValueError("it is not in the viewer any more")
        data = np.asarray(self.api.layers.get_overlay_array(lid))
        own = np.array(info.affine, dtype=float)
        registration = getattr(self.api, "registration", None)
        way = None if registration is None else registration.get_transform(lid)
        if way is None and _same_grid(data.shape, own, shape, shown):
            return info, data, affine  # exactly the grid of the scan
        if way is not None:
            own = np.asarray(way, dtype=float) @ own
        return info, data, np.linalg.inv(self._orient(key)[0]) @ own

    def mask_options(self) -> List[Tuple[str, str]]:
        out = list((self.sources or {}).get("niseg", ()))
        out.append(("file", "File..."))
        out += [("layer:%s" % lid, "layer: %s" % name) for lid, name in self._label_layers()]
        return out + [("none", NO_MASK)]

    def mask_label_options(self) -> List[Tuple[str, str]]:
        """(source of :meth:`make_mask`, text) of every label of every label layer."""
        out = []
        for lid, layer in self._label_layers():
            try:
                table = self.api.layers.label_table(lid)
            except Exception:  # noqa: BLE001 - a layer that went meanwhile
                logger.debug("no labels of %s", lid, exc_info=True)
                continue
            out += [("label:%d:%s" % (number, lid), "%s: %s" % (layer, _label_text(
                number, table[number].get("name")))) for number in sorted(table) if number > 0]
        return out

    def mask_label_text(self) -> str:
        """The label the mask was made from, or that it has every voxel of its layer."""
        master = None if self._loaded is None else self._loaded.master
        if master is None or not master.label:
            return EVERY_LABEL
        return _label_text(master.label["number"], master.label["name"])

    def mask_label_off(self) -> str:
        """Why no label can be chosen now, "" when one can."""
        return self.why_off("mask") or ("" if self._label_layers() else requires(["a label layer"]))

    def mask_preset(self) -> Tuple[str, str]:
        """(source, text) of the preferred model for the first mask of a study; two empty
        texts once a mask was chosen, or without such a model."""
        loaded, source = self._loaded, (self.sources or {}).get("preset", "")
        if (not source or loaded is None or loaded.master is not None or loaded.mask_source
                or loaded.steps.passed or not self.can_change("mask")):
            return "", ""
        return source, dict(self.mask_options()).get(source, source)

    def mask_text(self) -> str:
        loaded = self._loaded
        if loaded is None:
            return ""
        return NO_MASK if loaded.steps.passed else loaded.mask_source

    def mask_volume_text(self) -> str:
        loaded = self._loaded
        if loaded is None or self._in_force(loaded.master) is None or self.key is None:
            return ""
        return "%s mm3" % _mm3(loaded.master.volume)

    def mask_line(self) -> str:
        """What stands under "Brain mask": that it is being made, its volume, why it was not
        made, or how one can still be made."""
        loaded = self._loaded
        if loaded is None or self.key is None:
            return ""
        if loaded.steps.running == "mask":
            return "being made..."
        if loaded.steps.passed:
            return self.why_off("mask")
        return "\n".join(t for t in (self.mask_volume_text(), self.mask_note) if t)

    def _volume_doubt(self) -> List[str]:
        """Why the volume of the study mask is not that of a brain of the species, or why that
        cannot be said."""
        master, atlas = self._loaded.master, self.atlas()
        if master is None:
            return []
        known = False
        if atlas is not None and atlas.volume:
            known = True
            if not 0.6 <= master.volume / atlas.volume <= 1.6:
                return [short(Say.MASK_SIZE % _mm3(master.volume), (
                    "The study mask has %s mm3 and the brain mask of the template %s mm3. The mask is "
                    "probably wrong." % (_mm3(master.volume), _mm3(atlas.volume))))]
        species = (atlas.species if atlas is not None else "") or self.species
        if species in BRAIN_MM3:
            known = True
            low, high, source = BRAIN_MM3[species]
            if not low <= master.volume <= high:
                return [short(Say.MASK_SIZE % _mm3(master.volume), (
                    "The study mask has %s mm3; a %s brain has %s to %s mm3 (%s). The mask is "
                    "probably wrong." % (_mm3(master.volume), species, _mm3(low), _mm3(high),
                                         source)))]
        if known:
            return []
        return [short(Say.MASK_SIZE % _mm3(master.volume), (
            "The mask has %s mm3; %s, so it is not known whether that is a brain."
            % (_mm3(master.volume), "no range is known for %s" % species if species
               else "no species is chosen")))]

    def atlas_options(self) -> List[Tuple[str, str, bool]]:
        """(id, text, choosable); an entry that is not choosable says why in its text."""
        out: List[Tuple[str, str, bool]] = []
        for e in (self.sources or {}).get("entries", []):
            if self.species and e.species != self.species:
                continue
            if not e.choosable:
                out.append(("", "%s (%s)" % (e.text, e.problem), False))
            elif not e.atlases:
                out.append(("", "%s (has no atlas)" % e.text, False))
            else:
                for atlas in e.atlases:
                    out.append(("tmpl:" + "|".join((e.species, e.name, e.version, atlas)),
                                "%s  %s" % (e.text, atlas), True))
        out.append(("file", "File...", True))
        out += [("layer:%s" % lid, "layer: %s" % name, True)
                for lid, name in self._label_layers()]
        out.append(("none", "No atlas", True))
        return out

    def atlas_locked(self) -> bool:
        """Whether an atlas, or none, was chosen for the study."""
        return self._loaded.steps.status(self.key, "atlas") == LOCKED

    def atlas_text(self) -> str:
        """The atlas of the study in the words of its menu, also one that still waits."""
        loaded = self._loaded
        if loaded is None or self.key is None:
            return "Choose..."
        if loaded.atlas_next is not None:
            _key, value, path, _table = loaded.atlas_next
            name = os.path.basename(path) if path else {
                v: t for v, t, _ in self.atlas_options()}.get(value, value)
            return "after the mask: %s" % name
        if self._atlas_of(loaded) is not None:
            return self._atlas_of(loaded).name
        held = loaded.steps.get(self.key, "atlas")
        return "No atlas" if held["locked"] or "atlas" in held["choices"] else "Choose..."

    def atlas_line(self) -> str:
        sources = self.sources or {}
        if sources.get("tmpl_line"):
            return sources["tmpl_line"]
        entries = sources.get("entries", [])
        if self.species and entries and not any(e.species == self.species for e in entries):
            return self._told("template", short(Say.NO_TEMPLATE, (
                "No template for %s in the library; a file or a layer works." % self.species)))
        self._told("template", "")
        return ""

    def atlas(self) -> Optional["_Atlas"]:
        """The atlas of the study, None while it is of another position."""
        return None if self._loaded is None else self._in_force(self._atlas_of(self._loaded))

    @staticmethod
    def _atlas_of(loaded: "_Loaded") -> Optional["_Atlas"]:
        """The atlas that is kept, for its name and id."""
        return None if loaded.steps.passed else loaded.atlas

    def _keep_atlas(self, loaded: "_Loaded", key: str, atlas: Optional["_Atlas"],
                    position: Any = _UNREAD) -> None:
        """Take the atlas read (None: no atlas) and lock 1b; before the mask is locked it stays a
        choice, which is locked together with the mask."""
        ahead = loaded.steps.status(key, "mask") != LOCKED
        if atlas is not None:
            atlas.id = _content_id(atlas.labels, atlas.affine, atlas.table,
                                   sorted(atlas.colors.items()), atlas.mask, atlas.mask_affine,
                                   atlas.fit)
            if not ahead:
                atlas.given = None
        why = loaded.steps.choose(key, "atlas", "atlas", None if atlas is None else atlas.id,
                                  ahead=ahead)
        if not why:
            loaded.atlas = None if atlas is None else loaded.made(atlas, position)
            if not ahead:
                why = loaded.steps.lock(key, "atlas")
        if why:
            self._say1(loaded, said("The atlas was not taken: %s", why))
        self._follow_lock(loaded)
        self.changed()

    def choose_atlas(self, value: str, path: Optional[str] = None,
                     table_path: Optional[str] = None) -> None:
        """A template by its id, "file" with a label image (and its table), or "layer:id".

        While the mask is being made a template or a file waits for its end.
        """
        if self._gate("atlas", say="message1"):
            return
        loaded, key = self._loaded, self.key
        if loaded is None or key is None or (value == "file" and not path):
            return
        if loaded.steps.running == "mask":
            at_once = value == "none" or value.startswith("layer:")
            loaded.atlas_next = None if at_once else (key, value, path, table_path)
            if not at_once:
                self.on_change()
                return
        self._take_atlas(loaded, key, value, path, table_path)

    def _read_waiting_atlas(self) -> None:
        """The atlas chosen while the mask was being made, once that has ended."""
        loaded = self._loaded
        if loaded is None or loaded.atlas_next is None or self.step_busy or self.hand is not None:
            return
        (key, *what), loaded.atlas_next = loaded.atlas_next, None
        why = self._gate("atlas", key)
        if why:
            self.message1 = said("The atlas was not taken: %s", why)
            self.on_change()
            return
        self._take_atlas(loaded, key, *what)

    def _take_atlas(self, loaded: "_Loaded", key: str, value: str, path: Optional[str],
                    table_path: Optional[str]) -> None:
        run = None
        if loaded.steps.running != "mask":
            run = self._begin("atlas", "message1", key)
            if run is None:
                return
        self.message1 = ""

        def ended() -> None:
            if run is not None:
                loaded.steps.cancel(run)

        if value == "none":
            ended()
            self._keep_atlas(loaded, key, None)
            return
        if value.startswith("layer:"):
            lid = value[6:]
            try:
                info, data, affine = self._read_layer(key, lid)
                labels = np.rint(data).astype(np.int32)
                rows = self.api.layers.label_table(lid)
            except Exception as exc:  # noqa: BLE001
                ended()
                self.message1 = said("The layer could not be taken: %s", exc)
                self.on_change()
                return
            table = {int(i): str(r["name"]) for i, r in rows.items() if int(i)}
            colors = {int(i): tuple(r["rgb"]) for i, r in rows.items() if int(i)}
            ended()
            self._keep_atlas(loaded, key, _Atlas(
                "", "layer", "layer: %s" % info.name, labels, affine, table or None, colors, None,
                None, fit=key))
            return
        anat, position = self._anat_id(), loaded.position
        refs = self._file_refs(key, anat) if value == "file" else None

        def work(stop: threading.Event, report: Any) -> "_Atlas":
            import nibabel as nib

            def read(file: Any) -> Tuple[np.ndarray, np.ndarray]:
                image = nib.load(str(file))
                if len(image.shape) != 3:
                    raise ValueError("%s is not a 3D image" % os.path.basename(str(file)))
                # copies: what is kept must not follow a change of the file on disk
                return (np.array(np.asarray(image.dataobj), copy=True),
                        np.array(image.affine, dtype=float, copy=True))

            if value == "file":
                labels, affine = read(path)
                table, colors = read_label_table(table_path) if table_path else (None, {})
                return _file_atlas(os.path.basename(path), labels, affine, table, colors, refs(),
                                   (key, anat))
            from . import templates

            species, name, version, atlas = value[5:].split("|")
            choice = templates.chosen(name, species=species, version=version, atlas=atlas)
            labels, affine = read(choice.label_path)
            mask, mask_affine = read(choice.mask_path)
            table = {r.number: r.name for r in choice.labels if r.number}
            colors = {r.number: _rgb(r.color) for r in choice.labels if r.number and r.color}
            return _Atlas("", "template", "%s %s %s" % (name, version, atlas), labels, affine,
                          table, colors, mask > 0, mask_affine,
                          volume=_volume_mm3(mask > 0, mask_affine), species=species)

        def done(result: Any, error: Optional[BaseException]) -> None:
            ended()  # it is locked by the choice, not by a result
            if error is not None:
                self._say1(loaded, said("The atlas was not taken: %s", error))
                return
            self._keep_atlas(loaded, key, result, position)
            if loaded.atlas is not None:  # else it went with a change of the position
                self._tell_fit(loaded, result)

        self.task("Reading the atlas...", work, done, ended)

    def _waiting_atlas_locked(self, loaded: "_Loaded", key: str) -> None:
        """The mask was locked: say of the atlas file chosen ahead of it what it fits."""
        atlas = loaded.atlas
        if atlas is not None and atlas.given and loaded.steps.status(key, "atlas") == LOCKED:
            atlas.given = None
            self._tell_fit(loaded, atlas)

    def _tell_fit(self, loaded: "_Loaded", atlas: "_Atlas") -> None:
        if atlas.source == "file":
            self._add_note(
                loaded, "The atlas file fits %s." % atlas.note if atlas.fit else
                short(Say.ATLAS_GRID, "The grid of the atlas file fits no image of this study in any "
                                      "space; it is not aligned.\nUse Automatic or By hand."))

    def _add_note(self, loaded: "_Loaded", note: str) -> None:
        loaded.message1 = joined(note, loaded.message1)
        self._told("message1", loaded.message1)
        self.on_change()

    # -- the grid of the scan and its images ------------------------------------

    def _shown_is(self, key: str) -> bool:
        loaded = self._loaded
        shown = self._identity() or {}
        if loaded.key[0] == "nifti":  # another file may be shown over it, as an anatomy
            return ("external" in shown
                    and os.path.abspath(str(shown.get("path"))) == loaded.key[1])
        # another study can have a scan of the same number
        return (_study_key(shown) == loaded.key
                and (shown.get("scan_id"), shown.get("reco_id")) == loaded.numbers.get(key))

    def _need_shown(self, key: str) -> None:
        if not self._shown_is(key):
            raise ValueError(short(Say.ANOTHER_SCAN, "the viewer shows another scan; choose this "
                                                     "scan again"))

    def _view_grid(self, key: str) -> Tuple[Tuple[int, ...], np.ndarray]:
        """(shape, affine) of the scan as the viewer shows it."""
        loaded = self._loaded
        if (not getattr(self.api, "derived_name", None) and self._shown_is(key)
                and not self._not_yet(key)):
            data, affine = self.api.layers.get_image(copy=False)
            loaded.grids[key] = (tuple(int(n) for n in np.shape(data)[:3]),
                                 np.array(affine, dtype=float))
        if key not in loaded.grids:
            raise ValueError("show the scan in the viewer first")
        return loaded.grids[key]

    def _close_derived(self) -> None:
        if getattr(self.api, "derived_name", None):
            self.api.close_derived()

    def _image_source(self, key: str, number: Optional[Tuple[int, int]] = None
                      ) -> Callable[[], Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """A call that reads the first volume of a scan (or of its reco ``number``) as stored."""
        loaded = self._loaded
        path = loaded.key[1]
        if loaded.key[0] == "nifti":
            return lambda: _read_file_image(path)
        sid, rid = number or loaded.numbers[key]
        chosen = () if loaded.position in (None, _UNTOLD) else (loaded.position,)
        return lambda: read_image(path, sid, rid, *chosen)

    def _orient(self, key: str) -> Tuple[np.ndarray, int, bool]:
        """(T, shown slice axis, flipped) of a scan; T: the subject_ras world -> the shown world."""
        if (getattr(self.api, "derived_name", None) or not self._shown_is(key)
                or self._not_yet(key)):
            kept = self._loaded.turns.get(key)
            if kept is None or kept[0][0] != self._space():
                raise ValueError("show the scan in the viewer first")
            return kept[1]
        return self._shown_turn(key)

    def _raw(self, key: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        loaded = self._loaded
        if key not in loaded.raw:
            loaded.raw[key] = self._image_source(key)()
        return loaded.raw[key]

    def _not_yet(self, key: str) -> bool:
        """Whether the viewer names this scan and, for a moment, shows another image."""
        if getattr(self.api, "derived_name", None) or not self._shown_is(key):
            return False
        try:
            self._raw(key)
        except Exception:  # noqa: BLE001 - a scan that cannot be read is said where it is used
            return False
        try:
            self._shown_turn(key)
        except Exception:  # noqa: BLE001 - the next event of the viewer draws
            logger.debug("the viewer still changes its image", exc_info=True)
            return True
        return False

    def _shown_turn(self, key: str) -> Tuple[np.ndarray, int, bool]:
        """``_orient`` of the image the viewer shows; ValueError when it is not of this scan."""
        loaded, space = self._loaded, self._space()
        kept = loaded.turns.get(key)
        view, affine = self.api.layers.get_image(copy=False)
        view, affine = _first_volume(view), np.asarray(affine, dtype=float)
        sign = (space, view.shape, affine.tobytes(),
                hashlib.sha256(np.ascontiguousarray(view).tobytes()).hexdigest())
        if kept is not None and kept[0] == sign:
            return kept[1]
        raw, affines = self._raw(key)
        base = affines["subject_ras"]
        expected = affines[space] @ np.linalg.inv(base) if space in affines else None
        turn, axis, flipped = view_turn(raw, base, view, affine, expected)
        if loaded.key[0] == "nifti":  # a file without a Bruker scan has one world
            turn = np.eye(4)
        loaded.turns[key] = (sign, (turn, axis, flipped))
        return turn, axis, flipped

    def _grid(self, key: str) -> Tuple[Tuple[int, ...], np.ndarray, Optional[np.ndarray]]:
        """(shape, affine in subject_ras, affine in the viewer) of the scan as it is shown.

        While the viewer shows something else: as stored, without an affine in the viewer.
        """
        try:
            shape, shown = self._view_grid(key)
            turn = self._orient(key)[0]
        except ValueError:
            if not getattr(self.api, "derived_name", None) and self._shown_is(key):
                raise
            data, affines = self._raw(key)
            return data.shape, affines["subject_ras"], None
        return shape, np.linalg.inv(turn) @ shown, shown

    def _series(self, key: str) -> Tuple[Any, np.ndarray]:
        """The series of the scan by ``get_series``, read on the window's thread; the affine is
        in subject_ras."""
        self._need_shown(key)
        self._reading = True
        try:
            data, affine = self.api.get_series()
        finally:
            self._reading = False
        if self._loaded is None or key != self.key or not self._shown_is(key):
            raise ValueError(short(Say.ANOTHER_SCAN, "another scan was chosen while the series was "
                                                     "read"))
        turn = self._orient(key)[0]
        return data, np.linalg.inv(turn) @ np.asarray(affine, dtype=float)

    def _space(self) -> str:
        try:
            return str(self.api.view.space)
        except Exception:  # noqa: BLE001
            return "subject_ras"

    def _anatomy_source(self, key: str, anat: str) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
        """Called on the window's thread; returns the call that reads the anatomy in a thread.

        The anatomy is in subject_ras with RAS voxel axes, whatever the viewer shows.
        """
        loaded = self._loaded
        self._close_derived()
        if anat.startswith("mean:"):
            if anat != "mean:%s" % key:
                raise ValueError("choose the scan of this mean first, or another anatomy")
            series, affine = self._series(key)

            def mean() -> Tuple[np.ndarray, np.ndarray]:
                from . import qc

                return _canonical(qc.temporal_mean(series), affine)

            return mean
        _label, sid, rid = loaded.anatomy[anat]
        own = self._image_source(key, (sid, rid))

        def read() -> Tuple[np.ndarray, np.ndarray]:
            data, affines = own()
            return _canonical(data, affines["subject_ras"])

        return read

    def _file_refs(self, key: str, anat: str) -> Callable[[], List["_Ref"]]:
        """Called on the window's thread; the call that lists the images a file may fit: that of
        the anatomy ``anat`` and the scan."""
        loaded = self._loaded
        images: List[Tuple[str, str, Callable[[], Tuple[np.ndarray, Dict[str, np.ndarray]]]]] = []

        def named(number: Optional[Tuple[int, int]]) -> str:
            return "scan %d" % number[0] if number else "the image"

        if anat in loaded.anatomy:
            _label, sid, rid = loaded.anatomy[anat]
            images.append(("anatomy " + named((sid, rid)), anat,
                           self._image_source(key, (sid, rid))))
        elif anat.startswith("mean:"):
            number = loaded.numbers.get(anat[5:])
            images.append((named(number), anat, self._image_source(anat[5:])))
        number = loaded.numbers.get(key)
        images.append((named(number), key, self._image_source(key)))

        def refs() -> List["_Ref"]:
            out: List["_Ref"] = []
            for name, ref, read in images:
                data, affines = read()
                out.append((name, ref, data.shape, affines))
            return out

        return refs

    # -- the brain mask -------------------------------------------------------

    def make_mask(self, source: str, path: Optional[str] = None) -> None:
        """The brain mask of the study from "niseg:ref", "file", "layer:id" (every voxel above 0)
        or "label:number:id" (one label of a layer); "none": without a mask and an atlas."""
        if self._gate("mask", say="message1"):
            return
        loaded, key = self._loaded, self.key
        if loaded is None or key is None or (source == "file" and not path):
            return
        if source == "none":
            self.pass_over()
            return
        device = self._niseg_device() if source.startswith("niseg:") else ""
        if self._device_problem(device):
            self.message1 = loaded.mask_note = said("The mask was not made: %s",
                                                    self._device_problem(device))
            self.on_change()
            return
        run = self._begin("mask", "message1")
        if run is None:
            return
        self.message1 = loaded.mask_note = ""
        loaded.niseg_wanted = None  # what is made now is made under the present settings
        anat, position = self._anat_id(), loaded.position
        text = (os.path.basename(path) if source == "file"
                else dict(self.mask_options()).get(source, source))
        atlas, waits = self.atlas(), loaded.steps.atlas_waits()
        # the mask does not depend on whether the atlas is chosen before or after it
        species = loaded.species or ("" if atlas is None or waits else atlas.species)
        layer, layer_affine, refs, again = None, None, None, None
        label: Dict[str, Any] = {}
        try:
            if source.startswith("layer:"):
                _info, data, layer_affine = self._read_layer(key, source[6:])
                layer = data > 0
            if source.startswith("label:"):
                number, lid = source[6:].split(":", 1)
                info, data, layer_affine = self._read_layer(key, lid)
                layer = data == int(number)
                named = self.api.layers.label_table(lid).get(int(number))
                if named is None or not layer.any():
                    raise ValueError("the layer has no label %s any more" % number)
                label = {"number": int(number), "name": str(named.get("name") or ""),
                         "layer": str(info.name)}
                text = "layer: %s, label %s" % (label["layer"], _label_text(
                    label["number"], label["name"]))
            if source == "file":
                refs = self._file_refs(key, anat)
            if waits and atlas is not None and atlas.given and atlas.given_for[1] != anat:
                again = self._file_refs(atlas.given_for[0], anat)  # it can fit another image now
            read = self._anatomy_source(key, anat)
        except Exception as exc:  # noqa: BLE001
            loaded.steps.cancel(run)
            self.message1 = loaded.mask_note = said("The mask was not made: %s", exc)
            self.on_change()
            return

        def fit_again() -> Any:
            """The atlas file laid on the images of this mask, or why it cannot be."""
            if again is None:
                return None
            try:
                return _file_atlas(atlas.name, *atlas.given, atlas.table, atlas.colors, again(),
                                   (atlas.given_for[0], anat))
            except Exception as exc:  # noqa: BLE001 - said when the mask is taken
                return exc

        def work(stop: threading.Event, report: Any) -> Tuple["_Master", str, Any]:
            from . import niseg, steps, study_mask

            image, affine = read()
            shape = image.shape
            fitted, record = "", {}
            if source.startswith("niseg:"):
                why = niseg.device_problem(device)
                if why:
                    raise ValueError(why)
                mask, record = niseg.predict(image, affine, model=source[6:], device=device,
                                             cancel=stop, progress=report, species=species)
            elif source == "file":
                import nibabel as nib

                file = nib.load(path)
                if len(file.shape) != 3:
                    raise ValueError("the mask file is not a 3D image")
                values = np.array(file.get_fdata(), copy=True)  # not a map of the file
                if not np.isfinite(values).all():
                    raise ValueError("the mask file has missing values")
                grid = np.array(file.affine, dtype=float, copy=True)
                try:
                    found = _fit_file(values, grid, refs())
                except ValueError as exc:  # its short text is that of an atlas file
                    raise ValueError(whole(reason(exc))) from None
                if found is None:
                    turned, turned_affine = _canonical(values, grid)
                    far = np.sqrt(((_corners(turned.shape, turned_affine)
                                    - _corners(shape, affine)) ** 2).sum(axis=1)).max()
                    raise ValueError(short(Say.MASK_GRID, (
                        "the mask file is on another grid than the anatomy and the scan: it has "
                        "%s voxels, the anatomy %s, and they lie up to %.1f mm apart; choose a "
                        "mask made on one of them"
                        % (" x ".join(map(str, values.shape)), " x ".join(map(str, shape)), far))))
                values, grid, ref, fitted = found
                if ref == anat and _same_grid(values.shape, grid, shape, affine):
                    mask = values != 0
                else:  # drawn on the scan, which lies at the scanner position in this step
                    mask = steps.place_mask(values != 0, grid, shape, affine, cancel=stop).mask > 0
            else:
                mask = steps.place_mask(layer, layer_affine, shape, affine, cancel=stop).mask > 0
            if not mask.any():
                raise ValueError("the mask holds no voxel")
            return _Master(mask, affine, image, anat, study_mask.master_id(mask, affine), text,
                           model=source[6:] if source.startswith("niseg:") else "",
                           volume=_volume_mm3(mask, affine), species=species,
                           niseg=record, label=label), fitted, fit_again()

        def done(result: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                loaded.steps.cancel(run)
                line = self._epi_line(loaded, source[6:], anat) if source[:6] == "niseg:" else ""
                loaded.mask_note = said("The mask was not made: %s", error)
                self._say1(loaded, joined(loaded.mask_note, line))
                return
            master, fitted, laid = result
            lost = ""
            if laid is not None and loaded.atlas is atlas and loaded.steps.atlas_waits():
                if isinstance(laid, _Atlas):
                    self._keep_atlas(loaded, key, laid, position)
                else:  # refused as it would be after the mask
                    lost = said("The atlas was not taken: %s", laid)
                    loaded.steps.drop_waiting_atlas()
                    loaded.atlas = None
            if self._keep_mask(loaded, key, run, master, position):
                return
            for note in ("The mask file fits %s." % fitted if fitted else "", lost):
                if note:
                    self._add_note(loaded, note)

        def canceled() -> None:
            loaded.steps.cancel(run)
            loaded.mask_note = "The mask was not made: canceled"

        self.task("Making the brain mask...", work, done, canceled)

    def _keep_mask(self, loaded: "_Loaded", key: str, run: Run, master: "_Master",
                   position: Any) -> str:
        """Take the mask of a run as that of the study: the one place that sets it; returns why
        not."""
        brain = BRAIN_MM3.get(loaded.species)
        look = brain is not None and not brain[0] <= master.volume <= brain[1]
        held = {"id": master.id, "anatomy": master.anat, "source": master.source,
                "mm3": master.volume}
        if master.niseg:
            held["niseg"] = master.niseg
        if master.label:
            held["label"] = master.label
        why = loaded.steps.finish(run, held, look=look)
        if why:
            self._tell(loaded, why)
            return why
        loaded.master = loaded.made(master, position)
        loaded.mask_source, loaded.chosen_anatomy = master.source, master.anat
        self._follow_lock(loaded)
        self.changed()
        self._waiting_atlas_locked(loaded, key)
        return ""

    # -- the brain mask, corrected in the viewer --------------------------------

    @property
    def mask_edit(self) -> bool:
        """Whether the mask is being edited in the viewer."""
        return self.hand is not None and self.hand["what"] == "mask"

    def edit_mask(self) -> None:
        """Show the anatomy with a copy of the mask that the Segment tool of the viewer paints.

        Nothing of the study changes until :meth:`use_mask`. ``hand`` holds the edit: "voxels" are
        those of the layer on the grid of the mask, "view" the array of the layer as it was read
        last (it outlives the layer), "ask" that the scan was left with painted voxels, "go" the
        scan chosen meanwhile, "back" that the layer comes again once its scan is shown.
        """
        if self._gate("edit", say="message1"):
            return
        loaded, key = self._loaded, self.key
        if loaded is None or key is None:
            return
        run, why = loaded.steps.start(key, "edit")
        if run is None:
            self.message1 = why
            self.on_change()
            return
        master = loaded.master
        hand = {"what": "mask", "run": run, "loaded": loaded, "key": key, "master": master,
                "lines": (loaded.message1, loaded.message2, loaded.message3, loaded.message4),
                "voxels": master.mask > 0, "view": None, "layer": None, "selected": True,
                "ask": False, "go": "", "back": False}
        self.hand = hand
        self.changed()  # no mask and atlas on the image while it is painted
        if self.hand is not hand:  # the position is another one by now
            self.message1 = said("The mask cannot be edited: %s", self.position_refusal())
            self.on_change()
            return
        point = self._crosshair_grid()
        try:
            self._show_edit(hand)
        except Exception as exc:  # noqa: BLE001
            logger.warning("edit of the mask: %s", exc, exc_info=True)
            self._leave_hand()
            self.message1 = said("The mask cannot be edited: %s", exc)
        self._restore_crosshair(point)
        self.on_change()

    def _show_edit(self, hand: Dict[str, Any]) -> None:
        """The anatomy and the voxels of the edit in the viewer, ready to be painted."""
        self._read_edit(hand)
        self._drop_edit_layer(hand)
        master, layers = hand["master"], self.api.layers
        self._close_derived()
        self._need_shown(hand["key"])
        grid = self._orient(hand["key"])[0] @ master.affine
        self.api.show_derived(master.image, grid, name=_ANATOMY)
        base, shown = layers.get_image(copy=False)
        voxels = _regrid(hand["voxels"], grid, np.shape(base)[:3], shown)
        self._earlier_edits(master, grid)
        options = {"keep": False} if self._can_set_keep() else {}
        layer = self._in_force(master, layers.add_overlay, voxels.astype(np.uint8), shown,
                               name=EDIT_LAYER, kind="label", editable=True, alpha=0.5, **options)
        if layer is None:
            raise ValueError(self.position_refusal())
        # "grid": of the mask in the world of the viewer, "shown": of the array of the layer
        hand.update(layer=layer, grid=grid, shown=np.array(shown, dtype=float))
        self._read_edit(hand)
        layers.set_label_name(layer, 1, "brain")
        try:
            self._viewer_control().select_layer(layer)
            hand["selected"] = True
        except Exception:  # noqa: BLE001 - then the user selects it
            logger.debug("the layer was not selected", exc_info=True)
            hand["selected"] = False

    def _viewer_control(self) -> Any:
        """The controller of the viewer, for what ``viewer_api`` does not offer."""
        return getattr(self.api, "_ctl", None) or self.app

    def _can_set_keep(self) -> bool:
        return "layers.add_overlay.keep" in getattr(self.api, "features", ())

    def _delete_earlier_edit(self, lid: str) -> bool:
        """Only the viewer can delete a layer it restored outside this API handle."""
        control = self._viewer_control()
        dirty = getattr(control, "_layer_dirty", None)
        was_dirty = isinstance(dirty, set) and lid in dirty
        if was_dirty:
            dirty.discard(lid)  # no question for an empty layer or a copy of the mask
        try:
            control.on_viewer_layer_delete(lid)
        except Exception:  # noqa: BLE001 - keep the layer if the viewer refuses
            logger.debug("the earlier edit could not be deleted", exc_info=True)
        if not any(layer.id == lid for layer in self.api.layers.list_layers()):
            return True
        if was_dirty:
            dirty.add(lid)
        return False

    def _earlier_edits(self, master: "_Master", grid: np.ndarray) -> None:
        """Remove empty or redundant edits. Keep other restored layers in the viewer."""
        layers = self.api.layers
        for layer in layers.list_layers():
            if layer.name != EDIT_LAYER:
                continue
            data = layers.get_overlay_array(layer.id, copy=False)
            redundant = not data.any()
            if not redundant:
                # Compare with the mask in force, even when returning with new paint in hand.
                registration = getattr(self.api, "registration", None)
                way = None if registration is None else registration.get_transform(layer.id)
                affine = layer.affine if way is None else np.asarray(way) @ layer.affine
                old, own = _canonical(data, affine, None)
                mask, shown = _canonical(master.mask, grid, None)
                redundant = (_same_grid(old.shape, own, mask.shape, shown)
                             and np.array_equal(old > 0, mask))
            if redundant and self._delete_earlier_edit(layer.id):
                continue
            name = "Brain mask (earlier edit)"
            layers.set_overlay(layer.id, name=name, visible=False)
            self._tell_log('An earlier mask edit was kept as "%s" and unchecked.' % name)

    def _crosshair_grid(self) -> Optional[tuple]:
        """The crosshair and its grid before the viewer replaces the image."""
        try:
            _, affine = self.api.layers.get_image(copy=False)
            return tuple(self.api.view.crosshair), np.array(affine, dtype=float)
        except Exception:  # noqa: BLE001 - the viewer may already have closed the image
            return None

    def _restore_crosshair(self, point: Optional[tuple]) -> None:
        """Keep the same world point, to the nearest voxel of the new image."""
        if point is None:
            return
        try:
            image, affine = self.api.layers.get_image(copy=False)
            at = _moved(*point, affine)
            target = tuple(max(0, min(i, n - 1)) for i, n in zip(at, np.shape(image)[:3]))
            if not np.array_equal(target, self.api.view.crosshair):
                self.api.view.crosshair = target
        except Exception:  # noqa: BLE001 - no image during a scan change
            logger.debug("the crosshair could not be moved", exc_info=True)

    def _edit_listed(self, hand: Dict[str, Any]) -> bool:
        """Whether the layer of the edit is in the viewer; another study can have one of its id."""
        shown, loaded = self._identity() or {}, hand["loaded"]
        here = (("nifti", os.path.abspath(str(shown.get("path")))) if "external" in shown
                else _study_key(shown))
        if hand["layer"] is None or here != loaded.key:
            return False
        try:
            return any(str(li.id) == str(hand["layer"]) for li in self.api.layers.list_layers())
        except Exception:  # noqa: BLE001 - no image is shown
            return False

    def _read_edit(self, hand: Dict[str, Any], painted: bool = True) -> None:
        """Look at the layer; ``painted``: take its voxels onto the grid of the mask too."""
        if self._edit_listed(hand):
            hand["view"] = self.api.layers.get_overlay_array(hand["layer"], copy=False)
        if painted and hand["view"] is not None:
            # the voxels of a layer keep their order, also when the viewer turns it with its space
            hand["voxels"] = np.array(_regrid(np.asarray(hand["view"]) > 0, hand["shown"],
                                              hand["voxels"].shape, hand["grid"]))

    def _drop_edit_layer(self, hand: Dict[str, Any]) -> None:
        """Take the layer out of the viewer; its voxels stay in ``hand`` alone."""
        if self._edit_listed(hand):
            if not self._can_set_keep():  # older viewers keep every unsaved painted layer
                unsaved = getattr(self._viewer_control(), "_layer_dirty", None)
                if isinstance(unsaved, set):
                    unsaved.discard(hand["layer"])
            try:
                self.api.layers.remove_overlay(hand["layer"])
            except Exception:  # noqa: BLE001
                logger.warning("the layer of the edit was not removed", exc_info=True)
        hand["layer"] = hand["view"] = None

    def _edit_shown(self, hand: Dict[str, Any]) -> bool:
        """Whether the viewer shows the anatomy of the edit."""
        return (self._loaded is hand["loaded"] and self.key == hand["key"]
                and self._shown_is(hand["key"])
                and getattr(self.api, "derived_name", None) == _ANATOMY)

    def edit_painted(self) -> bool:
        """Whether the layer of the edit differs from the mask in force."""
        if not self.mask_edit:
            return False
        if self._edit_shown(self.hand) and not self._edit_listed(self.hand):
            return False  # removed before the next tick
        self._read_edit(self.hand)
        return not np.array_equal(self.hand["voxels"], self.hand["master"].mask > 0)

    def edit_tick(self) -> None:
        """Follow the viewer: it has no event for a layer that is painted or removed."""
        hand = self.hand
        if not self.mask_edit or self._closed or hand["ask"]:
            return
        if hand["back"]:
            self._edit_again(hand)
        elif hand["layer"] is None:
            return
        elif not self._edit_shown(hand):
            self._end_hand()
            self.on_change()
        elif self._edit_listed(hand):
            self._read_edit(hand, painted=False)
        else:  # the user removed it
            self._leave_hand()
            self.status = "Edit canceled: the layer was removed"
            self.on_change()

    def _edit_again(self, hand: Dict[str, Any]) -> None:
        """The painted voxels once more, when the viewer shows their scan again."""
        key = hand["key"]
        if (self._loaded is not hand["loaded"] or self.key != key or self.position_waits()
                or not self._shown_is(key)):
            return
        point = self._crosshair_grid()
        self._close_derived()
        if self._not_yet(key):
            return
        hand["back"] = False
        self.status = ""
        try:
            self._show_edit(hand)
        except Exception as exc:  # noqa: BLE001 - "Use" and "Cancel" still work
            logger.warning("edit of the mask: %s", exc, exc_info=True)
            self.message1 = said("The mask cannot be shown: %s", exc)
        self._restore_crosshair(point)
        self.on_change()

    def edit_question(self) -> bool:
        """Whether the user must say now what becomes of the painted voxels."""
        return self.mask_edit and bool(self.hand["ask"] or self.hand["go"])

    def edit_lost(self) -> List[str]:
        """What "Use" takes away, one line each: the results made with the mask in force."""
        if not self.edit_painted() or not self.hand["voxels"].any():
            return []
        loaded = self.hand["loaded"]
        lost = [line for line in loaded.steps.lost(self.hand["key"], "mask")
                if line.endswith(": removed") and not line.startswith(TITLES["mask"])]
        curves = ["4  Kept GLM curves of %s, %s: removed" % (loaded.labels[key], one.place)
                  for key, glm in loaded.glm.items() for one in glm.places]
        return lost + _reports_lost(loaded) + curves

    def answer_edit(self, answer: str) -> bool:
        """"use", "discard" or "stay" for the painted voxels; whether the edit is over."""
        hand = self.hand
        if not self.mask_edit:
            return True
        go, hand["go"], hand["ask"] = hand["go"], "", False
        if answer == "discard":
            self._leave_hand()
        elif answer != "use" or not self.use_mask():
            if not self._edit_shown(hand):
                self._edit_back(hand)
            self.on_change()
            return False
        if go:
            self.choose(go)
        return True

    def _edit_back(self, hand: Dict[str, Any]) -> None:
        """Bring the viewer back to the scan of the edit; ``edit_tick`` does the rest."""
        from pathlib import Path

        loaded, key = hand["loaded"], hand["key"]
        hand["back"] = True
        try:
            if loaded.key[0] == "bruker":
                if _study_key(self._identity() or {}) != loaded.key:
                    self._viewer_control().action_open_dataset(Path(loaded.key[1]))
                if self._loaded is not loaded or not self._shown_is(key):
                    self.api.view.show(*loaded.numbers[key])
                self.sync()
        except Exception:  # noqa: BLE001 - said below
            logger.warning("the scan of the edit is not shown", exc_info=True)
        if self._loaded is not loaded or not self._shown_is(key):
            self.status = "Show %s again to go on with the mask" % loaded.labels[key]

    def cancel_edit(self) -> None:
        """"Cancel": mask, steps and results are as they were."""
        if self.mask_edit:
            self._leave_hand()

    def use_mask(self) -> bool:
        """"Use": the painted voxels are the mask of the study; False when they are not taken, and
        the edit stays."""
        if not self.mask_edit:
            return False
        if not self.edit_painted():
            self.cancel_edit()
            return True
        from . import study_mask

        hand = self.hand
        loaded, key, former, mask = hand["loaded"], hand["key"], hand["master"], hand["voxels"]
        why = "" if mask.any() else "the mask holds no voxel"
        if not why and loaded is self._loaded:
            why = self.position_refusal()
        if why:
            self._say1(loaded, said("The mask was not taken: %s", why))
            self.on_change()
            return False
        before = former.mask > 0
        again = former.niseg.get("edited")
        master = replace(
            former, mask=mask, id=study_mask.master_id(mask, former.affine),
            source=former.source if again else former.source + _EDITED,
            volume=_volume_mm3(mask, former.affine),
            niseg=dict(former.niseg, edited=True, voxels_added=int((mask & ~before).sum()),
                       voxels_removed=int((before & ~mask).sum())))
        self._leave_hand()
        steps = loaded.steps
        if steps.status(key, "mask") == LOCKED:
            why = steps.reset(key, "mask")  # as before any other new mask: the later steps open
            if not why:
                self._follow_lock(loaded)  # clear the former mask and its cached placements
        run = None
        if not why:
            # The shared mask may be edited from a scan that still needs its events.
            run, why = steps.start(key, "mask", ahead=True)
        if run is None:
            self._say1(loaded, said("The mask was not taken: %s", why))
            self._follow_lock(loaded)
            self.changed()
            return True
        if loaded is self._loaded:
            self._clear_lines()
        else:
            loaded.message1 = loaded.message2 = loaded.message3 = loaded.message4 = ""
            loaded.mask_note, loaded.preview_on, loaded.preview_data = "", False, None
        loaded.open_part = "mask_atlas"
        self._keep_mask(loaded, key, run, master, former.position)
        return True

    @staticmethod
    def _epi_line(loaded: "_Loaded", model: str, image: str) -> str:
        """What to say when ``model`` gets a functional EPI and was trained on other images.

        ``image``: an anatomy id; only the mean of a scan ("mean:<scan>") is functional. "" too
        when the study does not say which method the scan has.
        """
        from . import niseg

        if not image.startswith("mean:") or niseg.trained_grid(model) is None:
            return ""
        return _NOT_FOR_EPI if "epi" in loaded.methods.get(image[5:], "").lower() else ""

    def _niseg_device(self) -> str:
        """That of the study, else that of the settings."""
        chosen = self._loaded.niseg_device if self._loaded is not None else ""
        return chosen or _niseg_settings()["device"]

    def niseg_device(self) -> Tuple[str, str]:
        """(cpu or gpu, why it cannot be used)."""
        device = self._niseg_device()
        return device, self._device_problem(device)

    def _niseg_wanted(self) -> str:
        """The model of the settings, "" when they name none."""
        wanted = self._loaded.niseg_wanted if self._loaded is not None else None
        return _niseg_settings()["model"] if wanted is None else wanted

    def _niseg_made(self, key: str) -> List[Tuple[str, str, str, str]]:
        """(what, device, model, ", edited" or "") of each brain mask of niseg behind a scan: that
        of the study, that of the scan for its alignment."""
        master = self._loaded.master
        aligned = self._loaded.steps.get(key, "align")["result"]
        return [(what, record["device"], record.get("model", ""),
                 _EDITED if record.get("edited") else "") for what, record in (
            ("brain mask", {} if master is None else master.niseg),
            ("brain of the scan", (aligned or {}).get("niseg") or {})) if "device" in record]

    def device_made(self) -> str:
        """Which device made the brain masks of niseg, "" while all are of the chosen one."""
        if self._loaded is None or self.key is None:
            return ""
        made, chosen = self._niseg_made(self.key), self._niseg_device()
        if all(device == chosen for _what, device, _model, _edited in made):
            return ""
        return "niseg: %s." % ", ".join(
            "%s on the %s%s" % (what, device, edited) for what, device, _model, edited in made)

    def _device_problem(self, device: str) -> str:
        return (self.sources or {}).get("gpu_line", "") if device == "gpu" else ""

    def device_off(self) -> str:
        """Why the device cannot be chosen now, "" when it can: niseg makes the mask, and the brain
        of the scan for its alignment."""
        if self.can_change("mask") or self.can_change("align"):
            return "" if (self.sources or {}).get("niseg") else requires(["niseg"])
        return self.why_off("mask")

    def set_niseg_device(self, device: str) -> None:
        """Where niseg runs from now on, for this study. A brain mask that niseg made on the other
        device, and what rests on it, is to be made again, unless its step is locked. A mask of
        the study that was edited by hand is the user's work: it stays, with all that rests on it."""
        from . import niseg

        if device == self._niseg_device():
            return

        why = self.device_off() if device in niseg.DEVICES else (
            "Not taken: the device is cpu or gpu, not %s" % device)
        if why or self._loaded is None:
            self.message1 = why
        else:
            self._loaded.niseg_device = device
            self._leave_other_device(self._loaded, device)
        self.on_change()

    def _leave_other_device(self, loaded: "_Loaded", device: str) -> None:
        """Tell the lock the choice of the device where niseg made a result on another one."""
        steps, gone = loaded.steps, False

        def other(record: Any) -> bool:
            return bool(record) and record.get("device", device) != device

        def leave(key: str, slot: str, held: str) -> bool:
            # with the id of the result, so that the same choice made later counts again
            return not steps.choose(key, slot, "niseg_device", [device, held], ahead=True)

        master = loaded.master
        if master is not None and master.niseg.get("edited"):
            return
        if master is not None and other(master.niseg) and steps.status(self.key, "mask") != LOCKED:
            gone = leave(self.key, "mask", steps.get(self.key, "mask")["id"])
        for key in loaded.order:
            held = steps.get(key, "align")
            if not other((held["result"] or {}).get("niseg")) or steps.status(key, "align") == LOCKED:
                continue
            follows = loaded.t2a is not None and loaded.t2a["from"] == key
            if follows and steps.status(key, "t2a") == LOCKED:
                continue  # another scan uses the atlas that lies where this one lies
            if leave(key, "align", held["id"]):
                gone = True
                if follows:  # the atlas lies where the alignment put the scan
                    leave(key, "t2a", held["id"])
        if gone:
            self._follow_lock(loaded)
            self.changed()

    # -- what the session is told ---------------------------------------------

    # -- alignment ------------------------------------------------------------

    def _s2a(self, key: str) -> Dict[str, Any]:
        return self._loaded.s2a.get(key, {"matrix": np.eye(4), "how": "", "moved": 0.0,
                                          "warnings": ()})

    def _offered(self, slot: str) -> Optional[np.ndarray]:
        """The place set by hand before a reset, a start for the next one; it is never taken
        by itself."""
        found = self._loaded.steps.get(self.key, slot)["choices"].get("start")
        atlas = self.atlas()
        if (found is None or found["anatomy"] != self._anat_id()
                or (slot == "t2a" and found["atlas"] != atlas.id)):
            return None
        return np.array(found["matrix"])

    def _keep_alignment(self, loaded: "_Loaded", run: Run, matrix: np.ndarray, how: str,
                        warnings: Sequence[str] = (), moved: float = 0.0,
                        lies_on: Optional[str] = None,
                        niseg: Optional[Mapping[str, Any]] = None,
                        position: Any = _UNREAD) -> str:
        """Take an alignment (of a scan, or of the atlas) that a run made; returns why not.

        ``niseg``: the record of the brain mask of the scan it was found with. ``position``: that
        at the start of the run.
        """
        atlas = loaded.atlas
        held = {"how": how, "matrix": matrix.tolist(), "anatomy": loaded.master.anat,
                "atlas": None if atlas is None else atlas.id, "from": lies_on}
        if niseg:
            held["niseg"] = dict(niseg)
        why = loaded.steps.finish(run, held)
        if why:
            self._tell(loaded, why)
            return why
        made = loaded.made({"matrix": matrix, "how": how, "warnings": tuple(warnings),
                            "moved": moved, "from": lies_on}, position)
        if run.slot == "t2a":
            loaded.t2a = made
        else:
            loaded.s2a[run.key] = made
        self._follow_lock(loaded)
        return ""

    def _lay_by_grid(self) -> None:
        """An atlas on the grid of an image lies where that image lies, until it is aligned."""
        loaded = self._loaded
        atlas = self.atlas() if self.key else None
        if atlas is None or not atlas.fit or loaded.master is None or self.hand is not None:
            return
        if atlas.fit == loaded.master.anat:
            matrix, lies_on = np.eye(4), None
        elif atlas.fit in loaded.order:
            matrix, lies_on = self._s2a(atlas.fit)["matrix"], atlas.fit
        else:
            return
        found = loaded.t2a
        if found is not None and (found["from"] is None or np.array_equal(found["matrix"], matrix)):
            return
        if self._gate("t2a"):
            return
        run, why = loaded.steps.start(self.key, "t2a")
        if not why:
            self._keep_alignment(loaded, run, matrix, "on the grid of the image", lies_on=lies_on)

    def _facts(self, key: str) -> Dict[str, Any]:
        """Overlaps and reasons of step 1 of a scan, from the present mask, atlas and matrices;
        none while these are of another position."""
        loaded = self._loaded
        if self._in_force((loaded.master, loaded.atlas, loaded.t2a, loaded.s2a.get(key))) is None:
            return {"atlas": None, "scan": None, "doubt": [], "reasons": []}
        master, atlas, aligned, scan = loaded.master, self.atlas(), loaded.t2a, self._s2a(key)
        brain = loaded.brains.get(key)
        ids = (key, None if master is None else master.id, None if atlas is None else atlas.id,
               None if aligned is None else aligned["matrix"].tobytes(), scan["matrix"].tobytes(),
               None if brain is None else brain[2])
        found = loaded.facts.get(ids)
        if found is None:
            atlas_dice = scan_dice = None
            if aligned is not None and atlas.mask is not None:
                atlas_dice = self._overlap(master.mask, atlas.mask, atlas.mask_affine,
                                           np.linalg.inv(aligned["matrix"]), master.affine)
            if master is not None and brain is not None:
                scan_dice = self._overlap(brain[0], master.mask, master.affine, scan["matrix"],
                                          brain[1])
            found = loaded.facts[ids] = {"atlas": atlas_dice, "scan": scan_dice}
        reasons = [_overlap_text(found[what], _LIMIT, "the overlap of %s and anatomy is %.2f, below "
                                 "%.1f" % (what, found[what], _LIMIT))
                   for what in ("atlas", "scan")
                   if found[what] is not None and found[what] < _LIMIT]
        searched = list(() if aligned is None else aligned["warnings"]) + list(scan["warnings"])
        return dict(found, doubt=self._volume_doubt(), reasons=reasons + searched)

    def _light(self, dice: Optional[float]) -> str:
        """Green needs an overlap at the limit and a mask volume that a brain can have."""
        return "green" if dice is not None and dice >= _LIMIT and not self._volume_doubt() \
            else "orange"

    def _lay(self, key: str) -> "_Laid":
        """The mask and the atlas on the grid of a scan, with all that is refused or warned of.

        A part that cannot be placed keeps the other from nothing.
        """
        from . import steps

        loaded = self._loaded
        master, atlas, aligned = loaded.master, self.atlas(), loaded.t2a
        if master is None or self._in_force(master) is None:
            return _Laid()
        shape, affine, _shown = self._grid(key)
        s2a = self._s2a(key)["matrix"]
        ids = (shape, affine.tobytes(), master.id, None if aligned is None else atlas.id,
               None if aligned is None else aligned["matrix"].tobytes(), s2a.tobytes())
        kept = loaded.laid.get(key)
        if kept is not None and kept[0] == ids:
            return kept[1]
        out, reasons = _Laid(), []
        try:
            out.mask = steps.place_mask(master.mask, master.affine, shape, affine,
                                        scan_to_anatomy=s2a).mask
        except ValueError as exc:
            out.refused = str(exc)
            reasons.append(out.refused)
        if aligned is not None:
            try:
                out.atlas = steps.place_atlas(atlas.labels, atlas.affine, shape, affine,
                                              atlas_to_anatomy=aligned["matrix"],
                                              scan_to_anatomy=s2a, mask=out.mask,
                                              table=atlas.table)
                reasons += out.atlas.warnings
            except ValueError as exc:
                reasons.append(str(exc))
        out.reasons = tuple(reasons)
        loaded.laid[key] = (ids, out)
        return out

    def _reasons(self, key: str) -> List[str]:
        """Every present reason to look at step 1 of a scan: its state and text come from here."""
        facts = self._facts(key)
        return facts["doubt"] + facts["reasons"] + list(self._lay(key).reasons)

    def step_one_reasons(self) -> List[str]:
        """Every present reason to look at step 1 of the shown scan, [] when they are not known."""
        if self.key is None or self._reading or self._loaded.master is None:
            return []
        try:
            return self._reasons(self.key)
        except Exception:  # noqa: BLE001 - _draw_layers says why
            logger.debug("reasons of step 1 are not known", exc_info=True)
            return []

    @property
    def step_one_text(self) -> str:
        """The note or error of step 1 with the present reasons, made each time it is shown."""
        if self.position_waits():
            return self.message1
        reasons = self.step_one_reasons()
        look = "Look at it:\n" + self._told("look", sentences(reasons)) if reasons \
            else self._told("look", "")
        line, loaded, key = "", self._loaded, self.key
        if key is not None and loaded.master is not None and not loaded.steps.passed:
            master = loaded.master
            line = self._epi_line(loaded, master.model, master.anat)
            if not line and self._s2a(key)["how"] == "automatic":  # by niseg on the scan
                line = self._epi_line(loaded, master.model, "mean:%s" % key)
        if line in self.message1:
            line = ""
        elif line:
            line = self._told("model", line)
        return "\n".join(t for t in (self.message1, self._draw_error, line, look) if t)

    @staticmethod
    def _overlap(fixed: np.ndarray, moving: np.ndarray, moving_affine: np.ndarray,
                 to_moving: np.ndarray, fixed_affine: np.ndarray) -> float:
        """Dice of a mask and another one laid on its grid; 0 when it lies wholly off it."""
        from . import atlas as atlas_tools
        from . import steps

        try:
            placed = steps.place_mask(moving, moving_affine, fixed.shape, fixed_affine,
                                      scan_to_anatomy=to_moving).mask
        except ValueError:
            return 0.0
        return float(atlas_tools.dice(fixed, placed))

    def _same_image(self) -> bool:
        return self._anat_id() == "mean:%s" % self.key

    def scan_alignment(self) -> Tuple[str, str, bool]:
        """(dot, number, whether it can be aligned now) of "Scan to anatomy"."""
        if self.key is None or self._loaded is None or self._loaded.steps.passed:
            return "white", "", False
        if self._same_image():
            return "white", "the same image", False  # nothing is aligned
        if self.key in self._loaded.s2a and self._in_force(self._loaded.s2a[self.key]) is None:
            return "white", self.position_refusal(), False
        free = not self._gate("align")
        found = self._s2a(self.key)
        if not found["how"]:
            return "white", "not moved (scanner position)", free
        text = "moved %.2f mm" % found["moved"]
        dice = self._facts(self.key)["scan"]
        return self._light(dice), text if dice is None else text + ", overlap %.2f" % dice, free

    def scan_auto_note(self) -> str:
        """Why "Automatic" of "Scan to anatomy" is off, "" when it is not."""
        loaded = self._loaded
        if (self.key is None or loaded is None or self._in_force(loaded.master) is None
                or loaded.master.model or self._same_image()):
            return ""
        used = "position set before" if self._s2a(self.key)["how"] else "scanner position"
        return "Automatic requires: mask of a niseg model\nUsed: %s" % used

    def alignment_requires(self, what: str) -> str:
        """What "Scan to anatomy" ("scan") or "Atlas to anatomy" ("atlas") still needs."""
        loaded, key = self._loaded, self.key
        if key is None or loaded.steps.passed or (what == "scan" and self._same_image()) or (
                what == "atlas" and self.atlas_text() == "No atlas"):
            return ""
        slot = "align" if what == "scan" else "t2a"
        why = self.position_refusal()  # it names no mask or atlas to confirm then
        if why or loaded.steps.status(key, slot) != CLOSED:
            return why
        return requires(self._ahead_of(loaded, key, slot)[0])

    def atlas_alignment(self) -> Tuple[str, str, bool]:
        """(dot, number, whether it can be aligned now) of "Atlas to anatomy"."""
        loaded = self._loaded
        if self.key is not None and self._in_force((loaded.atlas, loaded.t2a)) is None:
            return "white", self.position_refusal(), False
        atlas = self.atlas()
        if atlas is None or self.key is None:
            return "white", "no atlas", False
        free = not self._gate("t2a") and atlas.source != "layer"
        found = self._loaded.t2a
        if found is None:
            return "white", "not aligned", free
        dice = self._facts(self.key)["atlas"]
        if atlas.source == "layer":
            return self._light(dice), "on the scan", False
        text = [] if found["how"] in ("automatic", "by hand") else [found["how"]]
        if dice is not None:
            text.append("overlap %.2f" % dice)
        return self._light(dice), ", ".join(text), free

    def auto_atlas(self) -> None:
        if self._gate("t2a", say="message1"):
            return
        loaded, key, atlas = self._loaded, self.key, self.atlas()
        if atlas is None or key is None or atlas.source == "layer":
            return
        run = self._begin("t2a", "message1")
        if run is None:
            return
        self.message1 = ""
        master, found, position = loaded.master, loaded.t2a, loaded.position
        # from the present place only when the user set it
        start = found["matrix"] if found is not None and found["how"] == "by hand" else None

        def work(stop: threading.Event, report: Any) -> Any:
            from . import steps

            return steps.align_atlas(master.mask.astype(np.uint8), master.affine,
                                     atlas.mask.astype(np.uint8), atlas.mask_affine, start=start,
                                     progress=report, cancel=stop)

        def done(result: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                loaded.steps.cancel(run)
                self._say1(loaded, said("The atlas was not aligned: %s", error))
                return
            self._keep_alignment(loaded, run, result.template_to_anatomy, "automatic",
                                 result.warnings, position=position)
            self.changed()

        self.task("Aligning the atlas...", work, done, lambda: loaded.steps.cancel(run))

    def auto_scan(self) -> None:
        if self._gate("align", say="message1"):
            return
        loaded, key = self._loaded, self.key
        if loaded is None or key is None or self._same_image():
            return
        master = loaded.master
        if not master.model:
            self.message1 = self.scan_auto_note()
            self.on_change()
            return
        device = self._niseg_device()
        if self._device_problem(device):
            self.message1 = said("The scan was not aligned: %s", self._device_problem(device))
            self.on_change()
            return
        run = self._begin("align", "message1")
        if run is None:
            return
        self.message1 = ""
        start, position = self._s2a(key)["matrix"], loaded.position
        try:
            self._close_derived()
            series, affine = self._series(key)
        except Exception as exc:  # noqa: BLE001
            loaded.steps.cancel(run)
            self.message1 = said("The scan was not aligned: %s", exc)
            self.on_change()
            return
        line = self._epi_line(loaded, master.model, "mean:%s" % key)

        def not_aligned(why: str) -> None:
            loaded.steps.cancel(run)
            self._say1(loaded, joined(why, line))

        def work(stop: threading.Event, report: Any) -> Any:
            from . import niseg, qc, resample, steps

            # upright, in subject_ras and for the same species, as the anatomy was
            mean, grid = _canonical(qc.temporal_mean(series), affine)
            brain, record = niseg.predict(mean, grid, model=master.model, device=device,
                                          cancel=stop, progress=report, species=master.species)
            brain = np.asarray(brain) > 0
            # only the part of the anatomy that the scan covers takes part
            fixed = steps.place_mask(master.mask, master.affine, mean.shape, grid,
                                     scan_to_anatomy=start, cancel=stop).mask
            found = resample.mask_affine(brain, start @ grid, fixed, start @ grid, model="rigid")
            matrix = found.matrix @ start
            return (found, matrix, moved_mm(matrix, mean.shape, grid),
                    (brain, grid, _content_id(brain, grid)), record)

        def done(result: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                not_aligned(said("The scan was not aligned: %s", error))
                return
            found, matrix, moved, brain, record = result
            if found.dice_after < _LIMIT or found.dice_after < found.dice_before - 1e-9:
                not_aligned(_overlap_text(
                    found.dice_after, max(_LIMIT, found.dice_before), sentences([
                        "The automatic alignment was not taken",
                        "Its overlap is %.3f, at the start it was %.3f"
                        % (found.dice_after, found.dice_before),
                        "It must be at least %.1f and not lower than at the start" % _LIMIT,
                        "The earlier position stays"])))
                return
            if not self._keep_alignment(loaded, run, matrix, "automatic",
                                        ["Alignment: %s." % r for r in found.reasons], moved,
                                        niseg=record, position=position):
                loaded.brains[key] = brain
            self.changed()

        self.task("Aligning the scan...", work, done, lambda: loaded.steps.cancel(run))

    # -- alignment by hand in the viewer --------------------------------------

    def by_hand(self, what: str) -> None:
        """Move the scan or the atlas on the anatomy in the viewer's registration mode."""
        slot = "align" if what == "scan" else "t2a"
        if self._gate(slot, say="message1"):
            return
        loaded, key = self._loaded, self.key
        if loaded is None or key is None or self.hand is not None:
            return
        registration = getattr(self.api, "registration", None)
        if registration is None:
            self.message1 = short(Say.NEWER_VIEWER, "Alignment by hand needs a newer "
                                                    "brkraw-viewer")
            self.on_change()
            return
        atlas = self.atlas()
        if what == "atlas" and (atlas is None or atlas.source == "layer"):
            return
        if what == "scan" and self._same_image():
            return
        run = self._begin(slot, "message1")
        if run is None:
            return
        self.message1 = ""
        master, position = loaded.master, loaded.position
        try:
            self._close_derived()
            self._need_shown(key)
            turn = self._orient(key)[0]
            scan_grid = self._grid(key)[:2]
            moving = None
            if what == "scan":
                moving = self._series(key)
        except Exception as exc:  # noqa: BLE001
            loaded.steps.cancel(run)
            self.message1 = said("The alignment by hand did not start: %s", exc)
            self.on_change()
            return
        found = loaded.s2a.get(key) if what == "scan" else loaded.t2a
        start = self._offered(slot) if found is None else found["matrix"]

        def work(stop: threading.Event, report: Any) -> Any:
            from . import resample, steps

            from . import qc

            image, grid = master.image, master.affine
            current = start
            if what == "scan":
                current = np.eye(4) if start is None else start
                mean = qc.temporal_mean(moving[0]).astype(np.float32)
                placed = resample.sample(mean, moving[1], image.shape, grid,
                                         transform=current, fill=0.0).data
            else:
                def centered() -> np.ndarray:  # the centers of the two brains on each other
                    goal = np.argwhere(master.mask).mean(axis=0)
                    source = np.argwhere(atlas.mask).mean(axis=0)
                    out = np.eye(4)
                    out[:3, 3] = (grid[:3, :3] @ goal + grid[:3, 3]
                                  - atlas.mask_affine[:3, :3] @ source
                                  - atlas.mask_affine[:3, 3])
                    return out

                def laid(matrix: np.ndarray) -> np.ndarray:
                    return steps.place_atlas(atlas.labels, atlas.affine, image.shape, grid,
                                             atlas_to_anatomy=matrix, table=atlas.table,
                                             cancel=stop).labels

                if current is None:
                    current = centered()
                    placed = laid(current)
                else:
                    try:
                        placed = laid(current)
                    except ValueError:  # wholly off the anatomy: start where it can be seen
                        current = centered()
                        placed = laid(current)
            return image, grid, placed, current

        def done(result: Any, error: Optional[BaseException]) -> None:
            if loaded is not self._loaded or key != self.key:  # it needs the viewer
                loaded.steps.cancel(run)
                return
            if error is not None:
                loaded.steps.cancel(run)
                self.message1 = said("The alignment by hand did not start: %s", error)
                return
            self._enter_hand(what, run, turn, scan_grid, result, position)

        self.task("Preparing the alignment by hand...", work, done,
                  lambda: loaded.steps.cancel(run))

    def _enter_hand(self, what: str, run: Run, turn: np.ndarray,
                    scan_grid: Tuple[Tuple[int, ...], np.ndarray], result: Any,
                    position: Any) -> None:
        image, grid, placed, current = result
        layer = None
        hand = {"what": what, "run": run, "start": current, "loaded": self._loaded,
                "layer": None, "turn": turn, "scan_grid": scan_grid, "position": position}
        self.hand = hand
        self.changed()  # no mask and atlas on the image while something is moved
        if self.hand is not hand:  # the position is another one by now
            self.message1 = said("The alignment by hand did not start: %s",
                                 self.position_refusal())
            return
        try:
            self.api.show_derived(image, turn @ grid, name=_ANATOMY)
            base, shown = self.api.layers.get_image(copy=False)
            placed = _regrid(placed, turn @ grid, np.shape(base)[:3], shown)
            if what == "scan":
                layer = self._in_force(self._loaded.master, self.api.layers.add_overlay,
                                       np.asarray(placed), shown, name="Scan (to move)",
                                       kind="image", alpha=0.5, cmap="hot")
            else:
                layer = self._in_force((self._loaded.master, self._loaded.atlas),
                                       self.api.layers.add_overlay, np.asarray(placed), shown,
                                       name="Atlas (to move)", kind="label", fill=False,
                                       borders=True)
            if layer is None:
                raise ValueError(self.position_refusal())
            hand["layer"] = layer
            hand["token"] = self.api.events.subscribe("registration_finished", self._hand_done)
            self.api.registration.enter(layer)
        except Exception as exc:  # noqa: BLE001
            self._leave_hand()
            self.message1 = said("The alignment by hand did not start: %s", exc)

    def _hand_done(self, layer_id: str, applied: bool, transform: Any = None, **_more: Any) -> None:
        hand = self.hand
        if hand is None or layer_id != hand["layer"]:
            return
        if applied:
            self._take_hand(hand, transform)
        self._leave_hand()
        if applied and self.position_waits():
            self._tell_held_back()

    def _take_hand(self, hand: Dict[str, Any], transform: Any) -> None:
        # the viewer gives moving layer -> shown anatomy, both in the shown world (T); in
        # subject_ras it is inv(T) @ X @ T and follows what the layer was placed with
        turn = hand["turn"]
        moved = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
        matrix = np.linalg.inv(turn) @ moved @ turn @ hand["start"]
        self._keep_alignment(hand["loaded"], hand["run"], matrix, "by hand", moved=(
            moved_mm(matrix, *hand["scan_grid"]) if hand["what"] == "scan" else 0.0),
            position=hand["position"])

    def _leave_hand(self) -> None:
        hand, self.hand = self.hand, None
        if hand is None:
            return
        hand["loaded"].steps.cancel(hand["run"])  # nothing when it was taken
        if hand["what"] == "mask":
            point = self._crosshair_grid()
            loaded = hand["loaded"]
            if loaded.study.current is not None and loaded.study.current.key == hand["key"]:
                loaded.message1, loaded.message2, loaded.message3, loaded.message4 = hand["lines"]
            self._drop_edit_layer(hand)
        for call, value in ((getattr(self.api.events, "unsubscribe"), hand.get("token")),
                            (self.api.layers.remove_overlay, hand["layer"])):
            if value is not None:
                try:
                    call(value)
                except Exception:  # noqa: BLE001 - gone already
                    logger.debug("cleanup failed", exc_info=True)
        self._drawn = None
        try:
            self.api.close_derived()
        except Exception:  # noqa: BLE001
            logger.debug("close_derived failed", exc_info=True)
        if hand["what"] == "mask":
            self._restore_crosshair(point)
        self.changed()

    # -- what is on the scan --------------------------------------------------

    def _remove_layer(self, what: str) -> None:
        lid = self._layers.pop(what, None)
        if lid is None:
            return
        try:
            self.api.layers.remove_overlay(lid)
        except Exception:  # noqa: BLE001 - gone with its image
            logger.debug("layer gone", exc_info=True)

    def _remove_layers(self) -> None:
        for what in list(self._layers):
            self._remove_layer(what)
        self._drawn = None

    def changed(self) -> None:
        """Called after every change of anything a layer or the preview depends on.

        Fields, mask, atlas, alignments, files, events, scan and viewer space: this method alone
        draws the layers anew and makes or removes the open preview.
        """
        if self._closed:
            return
        state = self._position_drawn = self._position_state()
        if self.position_waits():  # what is here lies in other axes: it leaves the screen
            self._end_hand()
            if self.shown_result() or self.shown_motion() or self.shown_average():
                self.api.close_derived()
            self._remove_layers()
            self._drop_four_layer()
            self._drop_qc_layer()
            self._follow_output()
            self.on_change()
            return
        if self._held_back and self.status == self._held_back:
            self.status = ""
        self._held_back = ""
        self._lay_by_grid()
        self._draw_layers()
        if not self._drawing:  # an event amid the adding: the outer call draws the maps on top
            self._follow_four()
            self._follow_qc()
        self._follow_output()
        self._follow_preview()
        if self._position_state() != state:  # it changed while this was drawn
            self._position_drawn = None
        self.on_change()

    def _draw_layers(self) -> None:
        """The mask and the atlas on the shown scan (for :meth:`changed` only)."""
        loaded, key = self._loaded, self.key
        if self._reading:
            return
        if self.hand is not None or loaded is None or key is None or loaded.master is None:
            self._draw_error = ""
            self._remove_layers()
            return
        if not self._shows_series():  # another image is shown: nothing of this scan on it
            self._remove_layers()
            return
        if self._not_yet(key):
            return  # the next event draws
        try:
            shown = self._grid(key)[2]
            laid = self._lay(key)
            signature = (key, loaded.laid[key][0], shown.tobytes())
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 1: %s", exc, exc_info=True)
            self._remove_layers()
            self._draw_error = short(Say.NOT_PLACED, "The mask and atlas cannot be placed on this "
                                                     "scan: %s." % whole(reason(exc)))
            return
        if signature == self._drawn:
            return
        self._drop_four_layer()  # the maps lie above the mask and the atlas: drawn after them
        self._drop_qc_layer()
        self._remove_layers()
        self._drawn = signature  # before the layers: an event of the viewer must not draw again
        self._draw_error = ""
        layers, made = self.api.layers, (loaded.master, loaded.s2a.get(key))
        former, self._drawing = self._drawing, True
        try:
            if laid.mask is not None:
                self._layers["mask"] = self._in_force(
                    made, layers.add_overlay, laid.mask.astype(np.uint8), shown, name="Brain mask", kind="label", fill=False,
                    borders=True)
                if self._layers["mask"] is None:  # the position is another one by now
                    self._remove_layers()
                    return
                layers.set_label_name(self._layers["mask"], 1, "brain")
            if laid.atlas is not None:
                lid = self._layers["atlas"] = self._in_force(
                    made + (loaded.atlas, loaded.t2a), layers.add_overlay, laid.atlas.labels, shown, name="Atlas", kind="label", fill=False, borders=True)
                if lid is None:
                    self._remove_layers()
                    return
                for region in laid.atlas.regions:
                    if region["voxels"]:
                        layers.set_label_name(lid, region["label"], region["name"])
                        if region["label"] in loaded.atlas.colors:
                            layers.set_label_color(lid, region["label"],
                                                   loaded.atlas.colors[region["label"]])
        except Exception as exc:  # noqa: BLE001 - said in plain words
            self._drawn = None  # the next change does the whole pass again
            logger.warning("step 1: %s", exc, exc_info=True)
            self._draw_error = said("Step 1 cannot be drawn: %s", exc)
        finally:
            self._drawing = former

class _StepTwo:
    """Step 2: preprocess (a part of :class:`FmriModel`)."""

    def _counts(self) -> Tuple[float, int]:
        """(TR, volumes after leaving out) of the scan; ValueError when not known."""
        session = self.session
        if session is None:
            raise ValueError("no scan is chosen")
        tr = session.value("tr")
        if tr is None:
            raise _Missing(requires(["volume TR"]))
        return float(tr), self._loaded.volumes[session.key] - int(session.value("left_out") or 0)

    def _cycle(self) -> Optional[float]:
        if self.mode != "task":
            return None
        return longest_cycle(self.session.value("events") or [])

    def slice_orders(self) -> List[str]:
        known = self.key is not None and self._loaded.slice_order.get(self.key)
        return (["from the scan"] if known else []) + ["ascending", "descending", "interleaved"]

    def slice_order(self) -> str:
        if self.key is None:
            return ""
        chosen = self._vals().get("order")
        return chosen or ("from the scan" if self._loaded.slice_order.get(self.key) else "")

    def _choose(self, name: str, value: Any, former: Any) -> None:
        """Tell the lock a choice of step 2: a result made with another one goes."""
        if value != former:
            self._loaded.steps.choose(self.key, "preprocess", name, value, ahead=True)
            self._follow_lock(self._loaded)

    def set_order(self, order: str) -> None:
        if self._gate("preprocess", say="message2"):
            return
        if order in self.slice_orders():
            former = self.slice_order(), self._vals().get("pre", {}).get("slice_on", False)
            self._vals()["order"] = order
            self._vals().setdefault("pre", {})["slice_on"] = True
            self._choose("order", order, former[0])
            self._choose("slice_on", True, former[1])
            self.changed()

    def _reversed_choices(self) -> tuple:
        if self.key is None or self._loaded.key[0] != "bruker":
            return ()
        return self._loaded.reversed_scans.get(self.key, ())

    def fields(self) -> Dict[str, Any]:
        """Every value of the fields of step 2: the defaults with what was chosen over them."""
        from . import steps

        tr, n = self._counts()
        note = ""
        try:
            base = steps.defaults(self.mode, tr, n, cycle=self._cycle())
        except ValueError as exc:
            note = "No default filter for this run (%s)." % exc
            base = steps.PreprocessSettings(self.mode, tr)
        half = 0.5 / tr
        chosen = self._vals().get("pre", {})
        out = {"motion": base.motion, "motion_reference": base.motion_reference,
               "slice_on": False, "smooth_on": base.smooth_mm > 0, "smooth_mm": base.smooth_mm,
               "filter_kind": base.filter_kind,
               "low": base.low if base.low is not None else min(0.01, 0.5 * half),
               "high": base.high if base.high is not None else min(0.1, 0.9 * half),
               "notch_on": False, "notch_center": None, "notch_half": 0.01,
               "motion_on": False, "motion_model": 6, "global_signal": False,
               "label_signal": False,
               "spikes": base.spikes, "fd_limit": base.fd_limit, "radius_mm": base.radius_mm,
               "dvars_z": base.dvars_z, "before": base.before, "after": base.after,
               "normalize": base.normalize, "reversed_scan": None}
        out.update(chosen)
        out["slice_on"] = bool(out["slice_on"]) and bool(self.slice_order())
        out["label_signal"] = bool(out["label_signal"]) and self._labels() is not None
        out["note"] = note
        out["low_chosen"] = "low" in chosen
        return out

    def settings_mapping(self, fields: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """The fields as the mapping of ``steps.PreprocessSettings``; ValueError when wrong."""
        from . import steps

        f = self.fields() if fields is None else fields
        tr, _n = self._counts()
        kind = f["filter_kind"]
        notch = []
        if f["notch_on"]:
            if f["notch_center"] is None:
                raise ValueError("notch: type the frequency or use Find peaks")
            notch = [(f["notch_center"], 2.0 * f["notch_half"])]
        slice_times, axis = None, 2
        if f["slice_on"]:
            order = self.slice_order()
            axis, flipped, n_slices = self._slice_axis()
            listed: Any = order
            if order == "from the scan":
                listed = list(self._loaded.slice_order[self.key])
            times = timing.slice_times(listed, tr, n_slices=n_slices)
            slice_times = [float(v) for v in (times[::-1] if flipped else times)]
        mapping = {
            "mode": self.mode, "tr": tr, "leave_out": int(self.session.value("left_out") or 0),
            "motion": bool(f["motion"]), "motion_reference": f["motion_reference"],
            "slice_times": slice_times, "slice_axis": axis,
            "smooth_mm": f["smooth_mm"] if f["smooth_on"] else 0.0, "filter_kind": kind,
            "low": f["low"] if kind in ("high", "band") else None,
            "high": f["high"] if kind in ("low", "band") else None, "notch": notch,
            "regress_motion": f["motion_model"] if f["motion_on"] else 0,
            "global_signal": bool(f["global_signal"]), "spikes": bool(f["spikes"]),
            "fd_limit": f["fd_limit"], "radius_mm": f["radius_mm"], "dvars_z": f["dvars_z"],
            "before": f["before"], "after": f["after"], "normalize": f["normalize"]}
        if f.get("reversed_scan") is not None:
            mapping["reversed_scan"] = f["reversed_scan"]
        if f["label_signal"]:
            kept = self._labels()
            if kept is None:
                raise ValueError("choose a label first")
            mapping.update(label_signal=kept["labels"], label_source=kept["source"])
        settings = steps.PreprocessSettings.from_mapping(mapping)
        return settings.as_dict()

    def _slice_axis(self) -> Tuple[int, bool, int]:
        """(shown axis of the slices, flipped, how many); as stored when it is not shown."""
        try:
            try:
                axis, flipped = self._orient(self.key)[1:]
                return axis, flipped, self._view_grid(self.key)[0][axis]
            except ValueError:
                if self._shows_series():
                    raise
                return 2, False, self._raw(self.key)[0].shape[2]
        except Exception as exc:  # noqa: BLE001
            raise ValueError(short(Say.SLICE_TIMING, (
                "slice timing: the slice direction of this scan is not known (%s)"
                % whole(reason(exc))))) from None

    def _recorded(self, mapping: Mapping[str, Any]) -> Dict[str, Any]:
        """``mapping`` with the slices as stored: what is recorded does not depend on the space
        the viewer shows."""
        out = dict(mapping)
        if out["slice_times"] is not None:
            times = list(out["slice_times"])
            out["slice_times"] = times[::-1] if self._slice_axis()[1] else times
            out["slice_axis"] = 2
        return out

    def set_field(self, name: str, value: Any) -> str:
        """Take one field of step 2; returns why not, "" when taken."""
        why = self._gate("preprocess")
        if self.key is None or why:
            self.on_change()
            return why
        try:
            fields = self.fields()
            if name == "radius_mm" and not str(value).strip():
                value = None  # automatic
            elif name in ("smooth_mm", "low", "high", "notch_center", "notch_half", "fd_limit",
                          "radius_mm", "dvars_z"):
                value = float(str(value).strip().replace("mm", "").strip())
                if not math.isfinite(value) or value < 0 or (value == 0 and name != "smooth_mm"):
                    raise ValueError("a number above 0 is needed")
            elif name == "reversed_scan":
                if value and int(value) not in dict(self._reversed_choices()):
                    raise ValueError("Choose a reversed scan from the list.")
                value = [int(value), self._loaded.numbers[self.key][1]] if value else None
            elif name in ("before", "after"):
                value = int(str(value).strip())
            elif name == "motion_reference" and str(value) not in ("mean", "first"):
                value = int(str(value).strip())
            former, fields[name] = fields[name], value
            if name != "notch_on":
                trial = dict(fields, notch_on=fields["notch_on"]
                             and fields["notch_center"] is not None)
                mapping = self.settings_mapping(trial)
                from . import clean

                clean.Filter(mapping["filter_kind"], mapping["low"], mapping["high"],
                             mapping["notch"]).removed(mapping["tr"], self._counts()[1])
        except (ValueError, TypeError) as exc:
            self.on_change()
            return self._told("field", said("Not taken: %s", exc))
        self._told("field", "")
        self._vals().setdefault("pre", {})[name] = value
        self._choose(name, value, former)
        self.changed()
        return ""

    def set_motion_file(self, path: Optional[str]) -> None:
        """Read the file once; its content is kept and used until it is chosen again."""
        if self._gate("preprocess", say="message2") or self.key is None:
            return
        self.message2 = ""
        kept = None
        if path:
            try:
                params = read_motion_file(path)
                _tr, n = self._counts()
                if len(params) not in (n, self._loaded.volumes[self.key]):
                    raise ValueError("it has %d rows, the run has %d volumes"
                                     % (len(params), self._loaded.volumes[self.key]))
            except (OSError, ValueError) as exc:
                self.message2 = said("The motion file was not taken: %s", exc)
                self.on_change()
                return
            # the last one: how the file was read, told as long as its rows are used
            kept = (path, params, _content_id(params),
                    "rotations first" if motion.rotations_first(path) else "")
        former = self._vals().get("motion_file")
        self._vals()["motion_file"] = kept
        self.session.change("motion_file", None if kept is None else kept[2])
        self._choose("motion_file", None if kept is None else kept[2],
                     None if former is None else former[2])
        self.changed()

    def motion_file(self) -> str:
        kept = self._vals().get("motion_file")
        return kept[0] if kept else ""

    def motion_file_note(self) -> str:
        """How the columns of the motion file were read when not as usual, else ""."""
        kept = self._vals().get("motion_file")
        return motion.PAR_NOTE if kept and kept[3] else ""

    def _motion_params(self) -> Optional[np.ndarray]:
        kept = self._vals().get("motion_file")
        return kept[1] if kept else None

    # -- the signal of labels -------------------------------------------------

    def _labels(self) -> Optional[Dict[str, Any]]:
        return self._vals().get("labels")

    def signal_layers(self) -> List[Tuple[str, str]]:
        """(id, name) of the label layers in the viewer: the atlas of step 1 first, then those
        that this window did not make."""
        own, out = self._layers.get("atlas"), self._label_layers()
        if own is None:
            return out
        try:
            return [(own, str(li.name)) for li in self.api.layers.list_layers()
                    if str(li.id) == own] + out
        except Exception:  # noqa: BLE001
            return out

    def _atlas_place(self) -> Optional[tuple]:
        """The atlas of step 1 and where it lies on the shown scan; None without one on it."""
        atlas, laid = self.atlas(), self._loaded.t2a
        if atlas is None or laid is None:
            return None
        return atlas.id, laid["matrix"].tobytes(), self._s2a(self.key)["matrix"].tobytes()

    def label_choice(self) -> Tuple[str, str]:
        """(what is chosen, all names and their layer); two empty texts without a choice."""
        kept = self._labels()
        if kept is None:
            return "", ""
        names = [name for _number, name in kept["labels"]]
        return (names[0] if len(names) == 1 else "%d labels" % len(names),
                "\n".join(names[:30] + ["..."] * (len(names) > 30)
                          + ["from the layer %s" % kept["source"]]))

    def look_at_labels(self, lid: str) -> Optional[Tuple[List[Tuple[int, str]], List[int]]]:
        """Copy a label layer, on the grid of the scan, for :meth:`choose_labels`.

        Returns its labels (number, name) and those already chosen, which are copied anew; None
        (message2 says why) when it cannot be taken.
        """
        from . import resample

        self._label_look = None
        if self.key is None or self._gate("preprocess", say="message2"):
            return None
        self.message2 = ""
        try:
            if not self._shows_series():
                raise ValueError("show the scan in the viewer first")
            info, data, own = self._read_layer(self.key, lid)
            data = np.rint(data).astype(np.int64)
            items = [(int(number), str(row["name"]).strip() or "label %d" % int(number))
                     for number, row in sorted(self.api.layers.label_table(lid).items())
                     if int(number) > 0]
            shape, affine, _shown = self._grid(self.key)
            if not _same_grid(data.shape, own, shape, affine):
                data = resample.labels_on_scan(data, own, shape, affine).labels
            if not items:
                raise ValueError("it has no label")
        except Exception as exc:  # noqa: BLE001 - said in the window
            self.message2 = said("The layer could not be taken: %s", exc)
            self.on_change()
            return None
        self._label_look = {"of": (self._loaded, self.key), "layer": lid, "source": str(info.name),
                            "items": items, "data": data, "affine": affine,
                            "placed": self._atlas_place() if lid == self._layers.get("atlas")
                            else None}
        kept, of_atlas = self._labels(), self._label_look["placed"] is not None
        there = [layer for layer, _name in self._label_layers()]
        # the layer of the atlas is another one each time it is drawn
        if kept is None or of_atlas != (kept["placed"] is not None) or not (
                of_atlas or kept["layer"] == lid or (
                    kept["layer"] not in there and kept["source"] == str(info.name))):
            return items, []
        chosen = [number for number, name in kept["labels"] if (number, name) in items]
        gone = [name for number, name in kept["labels"] if (number, name) not in items]
        self._take_labels(chosen, bool(self._vals().get("pre", {}).get("label_signal")))
        if gone:
            self.message2 = "Not in the layer any more: %s" % ", ".join(gone[:5])
            self.on_change()
        return items, chosen

    def label_look_fits(self) -> bool:
        """Whether the labels of the last :meth:`look_at_labels` are for the shown scan."""
        look = self._label_look
        return look is not None and look["of"][0] is self._loaded and look["of"][1] == self.key

    def choose_labels(self, numbers: Optional[Sequence[int]]) -> None:
        """Take out the signal of these labels of the layer that :meth:`look_at_labels` copied
        (None: of all of them); without any the option is off."""
        if self._gate("preprocess", say="message2") or not self.label_look_fits():
            return
        self.message2 = ""
        self._take_labels([number for number, _name in self._label_look["items"]]
                          if numbers is None else numbers, True)

    def _take_labels(self, numbers: Sequence[int], on: bool) -> None:
        look, wanted, former = self._label_look, {int(n) for n in numbers}, self._labels()
        labels = [item for item in look["items"] if item[0] in wanted]
        kept = None
        if labels:
            kept = self._vals()["labels"] = kept_labels(
                look["source"], labels,
                np.where(np.isin(look["data"], [number for number, _name in labels]),
                         look["data"], 0), look["affine"], look["layer"],
                look["placed"])
        else:
            self._vals().pop("labels", None)
        fields = self._vals().setdefault("pre", {})
        was_on, fields["label_signal"] = bool(fields.get("label_signal")), on and bool(labels)
        self._choose("labels", None if kept is None else kept["id"],
                     None if former is None else former["id"])
        self._choose("label_signal", fields["label_signal"], was_on)
        self.changed()

    def _log_labels(self, loaded: "_Loaded", key: str, record: Mapping[str, Any]) -> None:
        """The voxels behind every label signal of a run, in the Log of the viewer."""
        found = record.get("label_signal")
        if found is None:
            return
        text = "fMRI, %s: label signal from the layer %s, voxels used: %s" % (
            loaded.labels[key], found["source"], "; ".join(
                "%s %d of %d (%s)" % (row["name"], row["used"], row["voxels"],
                                      "one voxel smaller all around" if row["smaller"]
                                      else "the whole label") for row in found["labels"]))
        try:
            self.api.log(text)
        except Exception:  # noqa: BLE001 - the record has it too
            logger.info("%s", text)

    def _scan_changed(self, key: str, name: str, value: Any) -> None:
        """A value of "Scan & events" was taken."""
        self._loaded.steps.choose(key, "scan", name, value)
        self.changed()

    def no_mask(self) -> bool:
        """Whether the shown scan has no brain mask: what needs one is off."""
        return self.key is None or self._loaded.master is None

    def _needs_two(self) -> List[str]:
        """What the present fields of step 2 need and do not have."""
        try:
            chosen = self.fields()
        except ValueError:
            return []  # the scan comes first
        out = []
        if chosen["global_signal"] and self._loaded.master is None:
            out.append("brain mask (step 1)")
        if chosen["motion_on"] and not chosen["motion"] and self._motion_params() is None:
            out.append("motion correction or motion file")
        if chosen["notch_on"] and chosen["notch_center"] is None:
            out.append("notch frequency")
        return out

    def _inputs(self) -> _Inputs:
        """What preview, estimate and run are made from; ValueError with the one line that all
        three show."""
        from . import clean, steps

        if self.position_waits():
            raise ValueError(self.position_refusal())
        needs = self._needs_two()
        if needs:
            raise _Missing(requires(needs))
        try:
            mapping = self.settings_mapping()
            _tr, n = self._counts()
            total = self._loaded.volumes[self.key]
            if n < 10:
                raise ValueError(short(Say.FEW_VOLUMES % (n, 10)))
            master = self._loaded.master
            rows = self._motion_params()
            if rows is not None:
                if len(rows) not in (n, total):
                    raise ValueError(short(Say.MOTION_ROWS % (len(rows), total), (
                        "the motion file has %d rows, but the run has %d volumes and %d after "
                        "leaving out" % (len(rows), total, n))))
                rows = rows[len(rows) - n:]
            reference = mapping["motion_reference"]
            if mapping["motion"] and rows is None and not isinstance(reference, str) \
                    and not 0 <= reference < n:
                raise ValueError(short(Say.MOTION_REFERENCE % (n - 1)))
            labels = self._labels() if "label_signal" in mapping else None
            if labels and labels["placed"] not in (None, self._atlas_place()):
                raise ValueError(short(Say.ATLAS_CHANGED, (
                    "the atlas of step 1, or its place on the scan, is not the one that the label "
                    "signal (%s) was chosen from; choose its labels again" % self.label_choice()[0])))
            for (_number, name), count in zip(labels["labels"], labels["counts"]) if labels else ():
                if count < steps.LABEL_VOXELS:
                    raise ValueError(short(Say.LABEL_SMALL % (name, count, steps.LABEL_VOXELS)))
            self._need_scan_grid(master)
            clean.Filter(mapping["filter_kind"], mapping["low"], mapping["high"],
                         mapping["notch"]).removed(mapping["tr"], n)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(sentences([exc])) from None
        made = self._loaded.results.get(self.key, {})  # it is there only while its inputs stand
        s2a = None if master is None else self._s2a(self.key)["matrix"]
        return _Inputs(mapping, n, rows, made.get("motion") if rows is None else rows, master, s2a,
                       made.get("censor") if mapping["spikes"] else None, labels)

    def _need_scan_grid(self, master: Optional["_Master"]) -> None:
        """ValueError when the grid of the scan cannot be read, or the study mask cannot be
        placed on it (a run places it, with or without global signal)."""
        try:
            self._grid(self.key)
        except Exception as exc:  # noqa: BLE001 - said in plain words
            raise ValueError(said("The grid of the scan cannot be read: %s", exc)) from None
        if master is not None and self._lay(self.key).refused:
            raise ValueError(self._lay(self.key).refused)

    def estimate(self) -> Tuple[str, Tuple[str, ...]]:
        """("X of N", warnings) of the present fields: the degrees of freedom that are left.

        X is that of the result made from these inputs, else an estimate.
        """
        from . import steps

        self.left_note = ""
        try:
            inputs = self._inputs()
            self._told("estimate", "")
            n = inputs.n
            result = self._loaded.results.get(self.key)
            if result is not None:
                self.left_note = _columns_text(result.get("columns", ()))\
                    if inputs.labels else ""
                return "%d of %d" % (result["dof"], n), result["warnings"]
            settings = steps.PreprocessSettings.from_mapping(inputs.mapping)
            rng = np.random.default_rng(0)
            # a series of 8 voxels of noise: what is left and what is warned do not depend on data
            shape, labels = (2, 2, 2), None
            if settings.label_signal:  # a slice of its own for each label, and one without
                shape = (5, 2, len(settings.label_signal) + 1)
                labels = np.zeros(shape, dtype=np.int64)
                labels[:, :, :-1] = [number for number, _name in settings.label_signal]
            data = 100.0 + rng.normal(size=shape + (n,))
            motion = None
            if settings.regress_motion:  # the known rows: constant columns are not taken out
                motion = inputs.known_motion
                if motion is None:
                    motion = 0.01 * rng.normal(size=(n, 6))
            made = steps.preprocess(
                data, np.eye(4), replace(settings, leave_out=0, motion=False, smooth_mm=0.0,
                                         reversed_scan=None,
                                         spikes=False, slice_times=None),
                mask=np.ones(shape, np.uint8), motion_params=motion, cycle=self._cycle(),
                labels=labels)
            left = made.dof_left
            warnings = list(made.warnings)
        except _Missing as exc:
            return "not known", (str(exc),)
        except (ValueError, TypeError, KeyError) as exc:
            return "not known", (self._told("estimate", sentences([exc])),)
        if inputs.mapping["spikes"]:
            self.left_note = "before volumes with spikes are taken out"
        if inputs.labels:
            self.left_note = "\n".join(filter(None, (self.left_note, _columns_text(
                made.record["label_signal"]["model_columns"]))))
        return "about %d of %d" % (left, n), tuple(warnings)

    # -- the motion that step 3 made ------------------------------------------

    def _kept_motion(self, mapping: Mapping[str, Any], shape: Sequence[int],
                     affine: np.ndarray) -> Any:
        """The kept motion correction (``steps.Realigned``) when it fits a run of ``mapping``
        on this series, else None."""
        from .window_model_quality import motion_signature

        kept = self._loaded.moved
        if (kept is None or mapping.get("reversed_scan") or not mapping["motion"]
                or mapping["slice_times"] is not None
                or kept["signature"] != motion_signature(
                    self.key, mapping["leave_out"], mapping["motion_reference"], shape, affine)):
            return None
        return kept["realigned"]

    def motion_done(self) -> str:
        """What stands beside "Motion correction" when a run will take the kept series, else ""."""
        kept = None if self.key is None else self._loaded.moved
        if kept is None or self.motion_file():
            return ""
        try:
            fields = self.fields()
        except ValueError:
            return ""
        key, leave_out, reference = kept["signature"][:3]
        fits = (key == self.key and not fields["reversed_scan"]
                and fields["motion"] and not fields["slice_on"]
                and fields["motion_reference"] == reference and kept["space"] == self._space()
                and int(self.session.value("left_out") or 0) == leave_out)
        return "already done, step 3" if fits else ""

    # -- run ------------------------------------------------------------------

    def run_preprocess(self) -> None:
        if self._gate("preprocess", say="message2"):
            return
        loaded, key, session = self._loaded, self.key, self.session
        if session is None or self._refuses_two():
            return
        run = self._begin("preprocess", "message2")
        if run is None:
            return
        self.message2, position = "", loaded.position
        try:
            self._close_derived()
            tr, _n = self._counts()
            made_from = self._inputs()
            mapping = made_from.mapping
            if mapping.get("reversed_scan") and mapping["reversed_scan"][0] not in dict(
                    self._reversed_choices()):
                raise ValueError("The reversed scan is unavailable for this run.")
            cycle = self._cycle()
            series, affine = self._series(key)
            master, s2a, params = made_from.master, made_from.s2a, made_from.rows
            prior = None if params is not None else self._kept_motion(
                mapping, np.shape(series), affine)
            motion = self._vals().get("motion_file")
            inputs = {"motion_file": motion[2]} if motion else {}
            labels = made_from.labels
            if labels:
                inputs["labels"] = labels["id"]
            recorded = self._recorded(mapping)
            session.change("preprocessing", recorded)
            fields = self.fields()
            from_cycle = (self.mode == "task" and cycle is not None
                          and mapping["filter_kind"] == "high" and not fields["low_chosen"])
            token = session.start("preprocess", settings=recorded, inputs=inputs, uses_mask=True,
                                  events_in_filter=from_cycle)
        except Exception as exc:  # noqa: BLE001
            loaded.steps.cancel(run)
            self.message2 = said("Not run: %s", exc)
            self.on_change()
            return
        # a folder of this run alone: an earlier result stays as it is until this one is taken
        about = {"niseg": master.niseg} if master is not None and master.niseg else {}
        folder = os.path.join(_cache_root(), session.key,
                              "preprocess-%s-%s" % (token.settings_hash, token.run))
        task_mode = self.mode == "task"
        species = self.species
        move_mask = bool(mapping.get("reversed_scan")) and self._same_image()
        number = loaded.numbers.get(key)
        given, ident, turn = [series], (loaded.key, key), self._scan_turn
        del series  # the thread lets go of it once the scan lies in its file

        def work(stop: threading.Event, report: Any) -> Any:
            from . import Cancelled, steps, window_model_rest

            scan = self._scan_held(ident, turn, given.pop(), affine, tr, report, stop)
            shape = scan.shape[:3]
            pair = {}
            if mapping.get("reversed_scan"):
                report("Reading the reversed scan", 0.0)
                if stop.is_set():
                    raise Cancelled("preprocess")
                if loaded.key[0] != "bruker" or number is None:
                    raise ValueError("Choose a Bruker EPI scan for distortion correction.")
                pair = _reversed_input(loaded.key[1], number, mapping["reversed_scan"],
                                       position, shape, affine)
                pair["move_mask"] = move_mask
            mask = None
            if master is not None:
                mask = steps.place_mask(master.mask, master.affine, shape, affine,
                                        scan_to_anatomy=s2a, cancel=stop).mask
            try:
                os.makedirs(folder, exist_ok=True)
                result = steps.preprocess_files(
                    scan, affine, steps.PreprocessSettings.from_mapping(mapping), folder,
                    mask=mask, motion_params=params, progress=report, cancel=stop, cycle=cycle,
                    keep_unsmoothed=not task_mode, prior=prior, species=species, **pair,
                    **({"labels": _regrid(labels["data"], labels["affine"], shape, affine)}
                       if labels else {}))
                if stop.is_set():
                    raise Cancelled("preprocess")
                meta: Dict[str, Any] = dict(about, record=result.record)
                made = {"series": result.series.filename, "cleaned": result.cleaned.filename}
                if not task_mode:  # the resting-state step reads more than the shown series
                    meta["more"] = ["cleaned", "series"]
                    if result.unsmoothed is not None and result.unsmoothed is not result.series:
                        made["unsmoothed"] = result.unsmoothed.filename
                        meta["more"].append("unsmoothed")
                if result.normalized is not None:
                    made["normalized"] = result.normalized.filename
                # by the folder of the run, not by the resolved path of a mapped array
                made = {role: os.path.join(folder, os.path.basename(name))
                        for role, name in made.items()}
                files = window_model_rest.write_kept(made, affine, tr, meta)
                if stop.is_set():  # canceled while it wrote
                    raise Cancelled("preprocess")
            except BaseException:
                self._cache.remove(folder)
                raise
            return result, files

        def done(result: Any, error: Optional[BaseException]) -> None:
            # nothing it was made from can have changed, whichever scan is shown now
            if error is not None:
                session.fail(token, whole(reason(error)))
                loaded.steps.cancel(run)
                self._cache.remove(folder)
                self._say2(loaded, key, said("Preprocessing failed: %s", error))
                return
            made, files = result
            outcome = session.finish(token, files, look=bool(made.warnings),
                                     message=whole(sentences(made.warnings)))
            why = outcome.reason or loaded.steps.finish(
                run, {"files": files, "dof": int(made.dof_left)}, look=bool(made.warnings))
            if why:
                self._cache.remove(folder)
                self._tell(loaded, said("The result was not taken: %s", why))
                return
            earlier = loaded.results.get(key)
            loaded.results[key] = loaded.made({
                "folder": folder, "motion": None if motion else made.motion, "censor": made.censor,
                "dof": made.dof_left, "warnings": tuple(made.warnings),
                "columns": made.record.get("label_signal", {}).get("model_columns", ())}, position)
            self._log_labels(loaded, key, made.record)
            if earlier is not None:
                self._cache.remove(earlier["folder"])
            self._log_kept(loaded, key, files)
            self._follow_lock(loaded)
            self.changed()

        def canceled() -> None:
            session.cancel(token)
            loaded.steps.cancel(run)
            self._cache.remove(folder)  # once the thread that writes it has ended

        if not self.task("Preprocessing...", work, done, canceled):
            canceled()

    def _refuses_two(self) -> bool:
        """Whether the inputs of step 2 refuse a run (message2 says why): asked before what comes
        first is taken, so that nothing is taken for a run that cannot be."""
        needs, line = self._needs_two(), ""
        if needs:
            line = requires(needs)
        elif self._loaded.steps.status(self.key, "preprocess") == CLOSED and not self.step_busy:
            try:
                self._inputs()
            except ValueError as exc:
                line = said("Not run: %s", exc)
        if line:
            self.message2 = line
            self.on_change()
        return bool(line)

    def _say2(self, loaded: "_Loaded", key: str, line: str, say: str = "message2") -> None:
        """A message of step 2 (or ``say``) of a scan, in the status line when another one is
        shown."""
        here = loaded.study.current is not None and loaded.study.current.key == key
        if here:
            setattr(loaded, say, line)
        if loaded is not self._loaded or not here:
            self._tell(loaded, self._of(loaded.labels[key], line))
        else:
            self._told(say, line)

    def can_show(self) -> bool:
        return self.key is not None and self._in_force(
            self._loaded.results.get(self.key)) is not None

    def shown_result(self) -> bool:
        return getattr(self.api, "derived_name", None) == "Preprocessed"

    def show_result(self) -> None:
        if not self.can_show() or not self._shown_is(self.key):
            return
        try:
            files = self.session.step("preprocess")["files"]
            kept = kept_result(files[0])
            meta, normalized = kept.meta, shown_series(files[0])
            data = kept.shown() if normalized is None else normalized
            turn = self._orient(self.key)[0]
            self._in_force(self._loaded.results[self.key], self.api.show_derived, data,
                           turn @ np.asarray(meta["affine"]), name="Preprocessed",
                           tr=float(meta["tr"]))
        except Exception as exc:  # noqa: BLE001
            self.message2 = said("The result could not be shown: %s", exc)
        self.on_change()

    def close_result(self) -> None:
        if self.shown_result():
            self.api.close_derived()
        self.on_change()

    # -- the motion corrected series ------------------------------------------

    def motion_requires(self) -> str:
        """Why the motion corrected series cannot be shown, "" when it can."""
        if not self.can_show():
            return requires(["2 Preprocess"])
        return "" if self._loaded.results[self.key]["motion"] is not None else requires(
            ["motion correction (step 2)"])

    def shown_motion(self) -> bool:
        return getattr(self.api, "derived_name", None) == _MOVED

    def show_motion(self) -> None:
        """Show the series of the scan after motion correction and before every later step: made
        again in a thread from the parameters that step 2 found, nothing is estimated."""
        if self.motion_requires() or not self._shown_is(self.key):
            return
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return
        loaded, key = self._loaded, self.key
        result = loaded.results[key]
        self.message2 = ""
        try:
            self._close_derived()
            series, affine = self._series(key)
            file = self.session.step("preprocess")["files"][0]
            number, position = loaded.numbers.get(key), loaded.position
        except Exception as exc:  # noqa: BLE001 - said in plain words
            self.message2 = said(_NOT_MOVED, exc)
            self.on_change()
            return

        def work(stop: threading.Event, report: Any) -> Any:
            from . import steps
            from .window_model_quality import _on_grid

            # on the grid of the run, whose parameters they are
            kept = kept_result(file)
            meta = kept.meta
            place = np.asarray(meta["affine"], dtype=float)
            data = _on_grid(np.asarray(series), affine, tuple(meta["shape"][:3]), place)
            settings = steps.PreprocessSettings.from_mapping(meta["record"]["settings"])
            if settings.reversed_scan:
                pair = _reversed_input(loaded.key[1], number, settings.reversed_scan,
                                       position, data.shape[:3], place)
                data = distortion.correct(data, pair["reversed_series"], pair["phase_axis"],
                                          progress=lambda text, f: report(text, 0.4 * f),
                                          cancel=stop).corrected

                def progress(text, fraction):
                    report(text, 0.4 + 0.6 * fraction)
            else:
                progress = report
            made = steps.motion_corrected(
                data, place, settings, np.asarray(meta["record"]["motion"], dtype=float),
                progress=progress, cancel=stop)
            return made.astype(np.float32), place, settings.tr

        def done(made: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                self._say2(loaded, key, said(_NOT_MOVED, error))
                return
            if (loaded is not self._loaded or key != self.key or not self._shown_is(key)
                    or loaded.results.get(key) is not result):
                return
            data, place, tr = made
            try:
                turn = self._orient(key)[0]
                self._in_force(result, self.api.show_derived, data, turn @ place, name=_MOVED,
                               tr=float(tr))
            except Exception as exc:  # noqa: BLE001 - said in plain words
                self.message2 = said(_NOT_MOVED, exc)
            self.on_change()

        self.task("Motion corrected series...", work, done)

    def close_motion(self) -> None:
        if self.shown_motion():
            self.api.close_derived()
        self.on_change()

    # -- what a report says of the rare choices --------------------------------

    def _choice_facts(self, key: str, two: bool = True) -> List[Tuple[str, str]]:
        """(name, what was chosen) of the rare choices behind the results of a scan, whether
        another than the usual one was chosen or not. ``two``: also that of step 2."""
        loaded = self._loaded
        master = loaded.master
        if master is None:
            label = "none (no brain mask)"
        else:
            if master.label:
                label = "%s, layer %s" % (_label_text(
                    master.label["number"], master.label["name"]), master.label["layer"])
            elif master.source.startswith("layer:"):
                label = EVERY_LABEL
            else:
                label = "none (the mask is not from a label layer)"
        made = {what: "on the %s%s, model %s" % (device, edited, model or "not recorded")
                for what, device, model, edited in self._niseg_made(key)}
        niseg = "%s (chosen: %s; model of the settings: %s)" % (
            made.get("brain mask", "not used"), self._niseg_device(),
            self._niseg_wanted() or "none")
        if "brain of the scan" in made:
            niseg += "; brain of the scan for its alignment: %s" % made["brain of the scan"]
        out = [("Mask label", label), ("niseg for the mask", niseg)]
        if two and key in loaded.results:
            normalize = loaded.vals.get(key, {}).get("pre", {}).get("normalize", "none")
            line = _NORMALIZED.get(normalize, "none")
            if normalize != "none":
                line += (", last step" if loaded.study.session(key).mode == "rest"
                         else ", in the shown series; the GLM reads the series before it")
            out.append(("Normalize", line))
        return out

    # -- preview and peaks ----------------------------------------------------

    def _needed(self) -> Tuple[tuple, Optional[tuple], Dict[str, Any]]:
        """(signature of the series, mask of the global signal, fields) a preview needs now."""
        loaded, key = self._loaded, self.key
        mapping = self.settings_mapping()
        master = loaded.master
        if mapping["global_signal"] and master is None:
            raise _Missing(requires(["brain mask (step 1)"]))
        signature = (key, self._space(), mapping["smooth_mm"], mapping["leave_out"])
        wanted = None
        if mapping["global_signal"]:
            wanted = (master.id, self._s2a(key)["matrix"].tobytes())
        return signature, wanted, mapping

    def _signal_id(self, mapping: Mapping[str, Any]) -> Optional[str]:
        """The id of the labels whose signal goes out, None without the option."""
        return self._labels()["id"] if "label_signal" in mapping else None

    def _at_hand(self) -> bool:
        """Whether the preview can be made at once, without a worker."""
        try:
            self._inputs()
            signature, wanted, mapping = self._needed()
        except (ValueError, TypeError):
            return True  # it says why at once
        cache = self._preview_cache
        mean = self._mean_key(signature, self._place())
        return ((mean is None or mean in self._loaded.means)
                and cache.get("signature") == signature
                and (wanted is None or cache.get("mask") == wanted)
                and self._signal_id(mapping) in (None, cache.get("labels")))

    # -- where the preview is made --------------------------------------------

    def _laid_now(self) -> Optional["_Laid"]:
        """Mask and atlas on the shown scan, None while they cannot be had."""
        key = self.key
        if (key is None or self._loaded.master is None or self._reading or self._not_yet(key)
                or self.position_waits()):
            return None
        try:
            return self._lay(key)
        except Exception:  # noqa: BLE001 - _draw_layers says why
            logger.debug("no places for the preview", exc_info=True)
            return None

    def preview_places(self) -> Tuple[List[Tuple[str, str]], str]:
        """((value, text) of the places a preview of the shown scan can be made at, what the
        places that are not offered require)."""
        out, missing = [(_AT_CROSSHAIR, "the crosshair")], []
        laid = self._laid_now()
        if laid is not None and laid.mask is not None:
            out.append((_BRAIN, "whole brain"))
        else:
            missing.append("Whole brain requires: brain mask (step 1)")
        if laid is not None and laid.atlas is not None:
            atlas = self.atlas()
            out += [("region:%s:%d" % (atlas.id, row["label"]), str(row["name"]))
                    for row in laid.atlas.regions]
        else:
            missing.append("A region requires: atlas aligned with the scan (step 1)")
        return out, "\n".join(missing)

    def preview_place(self) -> str:
        """The value of the place of the preview: the one chosen for the scan while it is
        offered, else the crosshair."""
        if self.key is None:
            return _AT_CROSSHAIR
        chosen = self._loaded.preview_places.get(self.key, _AT_CROSSHAIR)
        if chosen == _AT_CROSSHAIR or chosen not in [v for v, _ in self.preview_places()[0]]:
            return _AT_CROSSHAIR
        return chosen

    def set_preview_place(self, value: str) -> None:
        """Choose where the preview of the shown scan is made; no result changes."""
        if self.key is None or self.position_waits():
            return
        self._loaded.preview_places[self.key] = value
        self.changed()

    def _place(self) -> Optional[Tuple[str, str, np.ndarray]]:
        """(value, name, voxels on the grid of the scan) of a place with a mean, None at the
        crosshair."""
        value = self.preview_place()
        if value == _AT_CROSSHAIR:
            return None
        laid = self._laid_now()
        brain = None if laid.mask is None else np.asarray(laid.mask) > 0
        if value == _BRAIN:
            return value, "whole brain", brain
        label = int(value.rsplit(":", 1)[1])
        mask = np.asarray(laid.atlas.labels) == label
        if brain is not None:
            mask = mask & brain
        return value, dict(self.preview_places()[0])[value], mask

    @staticmethod
    def _mean_key(signature: tuple, place: Optional[tuple]) -> Optional[tuple]:
        """The key of the mean of a place in ``_Loaded.means``; None when there is no mean."""
        if place is None or not place[2].any():
            return None
        return signature, ("place", _content_id(place[2]))

    def _elsewhere_line(self, line: str) -> str:
        """Why no preview can be made of the shown image, in the words of the chosen place."""
        if self.preview_place() == _AT_CROSSHAIR:
            return line
        return line.replace(" at the crosshair", "")

    def _prepared(self, then: Callable[[Dict[str, Any]], None], placed: bool = False) -> None:
        """The smoothed series (and, with these options, its mean in the mask and the signals of the
        labels before smoothing), made once; with ``placed`` also the mean of the chosen place."""
        loaded, key = self._loaded, self.key
        signature, wanted, mapping = self._needed()
        master, position = loaded.master, loaded.position
        s2a = None if wanted is None else self._s2a(key)["matrix"]
        signal_id, labels = self._signal_id(mapping), self._labels()
        place = self._place() if placed else None
        mean_key = self._mean_key(signature, place)
        lacks_mean = mean_key is not None and mean_key not in loaded.means
        cache = self._preview_cache
        if cache.get("signature") != signature:
            cache = {}
        if (cache and not lacks_mean and (wanted is None or cache.get("mask") == wanted)
                and signal_id in (None, cache.get("labels"))):
            then(cache)
            return
        if cache:
            series, affine = cache["raw"], cache["affine"]
        else:
            if getattr(self.api, "derived_name", None):
                raise ValueError("Close the shown result first")
            series, affine = self._series(key)

        kept = None if wanted is None else loaded.means.get((signature, wanted))

        def work(stop: threading.Event, report: Any) -> Dict[str, Any]:
            from . import preprocess, space, steps

            data = np.asarray(series)[..., mapping["leave_out"]:]
            smooth = cache.get("data")
            if smooth is None:
                smooth = data.astype(np.float32)
                if mapping["smooth_mm"] > 0:
                    smooth = preprocess.smooth(smooth, mapping["smooth_mm"],
                                               space.voxel_size(affine))
            out = {"signature": signature, "raw": series, "affine": affine, "data": smooth}
            if wanted is not None:
                mean = kept
                if mean is None:
                    mask = steps.place_mask(master.mask, master.affine, data.shape[:3], affine,
                                            scan_to_anatomy=s2a, cancel=stop).mask
                    mean = preprocess.mask_mean(smooth, mask > 0)
                out["global"] = mean
                out["mask"] = wanted
            if lacks_mean:
                out["place"] = (mean_key, preprocess.mask_mean(smooth, place[2]))
            if signal_id is not None and signal_id == cache.get("labels"):
                out["label_series"], out["labels"] = cache["label_series"], signal_id
            elif signal_id is not None:
                rows = steps.label_signals(
                    data, _regrid(labels["data"], labels["affine"], data.shape[:3], affine),
                    tuple(labels["labels"]), np.ones(data.shape[3], dtype=bool), stop)
                out["label_series"] = [row["signal"] for row in rows]
                out["labels"] = signal_id
            return out

        def done(result: Any, error: Optional[BaseException]) -> None:
            if loaded is not self._loaded or key != self.key:
                return
            if result is not None:
                loaded.made(result, position)
            if self.position_waits():  # made again when its position is back
                self._preview_made, self._preview_due = None, True
                self._tell_held_back()
                return
            if error is not None:
                self._no_preview(said("No preview: %s", error))
                return
            if self._in_force(result) is None:  # nothing else was made: the new one was taken
                self._tell(loaded, Say.PREVIEW_AGAIN)
                return
            self._preview_cache = result
            if wanted is not None:
                loaded.means[(signature, wanted)] = result["global"]
            if "place" in result:
                loaded.means[result["place"][0]] = result["place"][1]
            self._safely(self._after_preparing, (then, result, placed))

        self.task("Preparing the preview...", work, done)

    def _after_preparing(self, job: Tuple[Callable[[Dict[str, Any]], None], Dict[str, Any],
                                          bool]) -> None:
        then, result, placed = job
        signature, wanted, mapping = self._needed()
        mean_key = self._mean_key(signature, self._place()) if placed else None
        if (result["signature"] != signature or (wanted is not None and result.get("mask") != wanted)
                or self._signal_id(mapping) not in (None, result.get("labels"))
                or (mean_key is not None and mean_key not in self._loaded.means)):
            self._prepared(then, placed)  # something changed while the worker ran
            return
        then(result)

    def _no_preview(self, line: str) -> None:
        self.preview_line = line
        self.preview_data = None

    def _preview_state(self) -> tuple:
        """Everything the preview is made from, but the crosshair."""
        loaded, key = self._loaded, self.key
        master = loaded.master
        kept = self._vals().get("motion_file")
        # a shown result keeps a new series from being read: closing it tries again
        head = (key, self._space(), getattr(self.api, "derived_name", None), kept[2] if kept else None,
                None if master is None else master.id, self._s2a(key)["matrix"].tobytes())
        place = self._place()
        head += (None if place is None else (place[0], place[1], _content_id(place[2])),)
        try:
            inputs = self._inputs()
        except ValueError as exc:
            return head + (str(exc),)
        censor, motion = inputs.censor, inputs.known_motion
        return head + (json.dumps(inputs.mapping, sort_keys=True), self._signal_id(inputs.mapping),
                       None if censor is None else _content_id(np.asarray(censor)),
                       None if motion is None else _content_id(np.asarray(motion)))

    def _follow_preview(self) -> None:
        """Make the open preview anew, or remove it (for :meth:`changed` only)."""
        if self.mask_edit and self._loaded is self.hand["loaded"] and self.key == self.hand["key"]:
            return  # the temporary anatomy is not a change of the preview's scan
        if self._preview_key != self.key:  # another scan: the preview ends
            self._preview_key, self._preview_made = self.key, None
            self.preview_on, self.preview_data, self.preview_line = False, None, ""
        if not self.preview_on or self.key is None:
            return
        if not self._shows_series():  # its crosshair is of another image
            self._preview_made = None
            self._no_preview(self._elsewhere_line(self._voxel()[1]))
            return
        if self.hand is not None or self._reading or self._not_yet(self.key):
            self._preview_due = True  # no further event need come: the tick looks again
            return
        if self._preview_state() == self._preview_made:
            return
        self._preview_made = None
        if self.results_open and not self.step_busy and self._at_hand():
            self.preview()
        else:
            self._no_preview("The preview is made again.")
            self._preview_due = True

    def _shows_series(self) -> bool:
        """Whether the viewer names the selected series and shows no derived result."""
        return not getattr(self.api, "derived_name", None) and self._shown_is(self.key)

    def _voxel(self, shape: Optional[Tuple[int, ...]] = None
               ) -> Tuple[Optional[Tuple[int, ...]], str]:
        """(voxel of the selected series at the crosshair, "") or (None, why there is none).

        The only reader of the viewer's crosshair: its index belongs to the image the viewer
        shows. ``shape`` is that of the series, to refuse a voxel outside it.

        Uses: preview (refuses elsewhere), _follow_preview (the reason), find_peaks (refuses),
        _curve (the voxel's curve, for preview and find_peaks); preview_data["at"] from _curve
        is what results_title and the preview text print. _on_crosshair reads no index.
        """
        if not self._shows_series() or self._not_yet(self.key):
            number = self._loaded.numbers.get(self.key)
            what = "the file" if number is None else "scan %d" % number[0]
            return None, "Show %s to see the preview at the crosshair" % what
        at = tuple(int(v) for v in self.api.view.crosshair)
        if shape is not None and any(not 0 <= v < n for v, n in zip(at, shape)):
            return None, "the crosshair is outside the scan"
        return at, ""

    def _curve(self, cache: Mapping[str, Any]) -> Tuple[np.ndarray, Tuple[int, ...]]:
        at, reason = self._voxel(cache["data"].shape[:3])
        if at is None:
            raise ValueError(reason)
        return np.asarray(cache["data"][at], dtype=float), at

    def _closed_two(self) -> bool:
        """Whether step 2 cannot begin (message2 says what comes first)."""
        line = self.position_refusal() or self.step_line("preprocess")
        if line:
            self.message2 = line
            self.on_change()
        return bool(line)

    def preview(self) -> None:
        """Spectrum and curve at the chosen place, before and after; no result.

        The place is the crosshair, or the mean over the whole brain or a region of the atlas.
        """
        if self.key is None or self.step_busy or self.hand is not None:
            return
        if self._closed_two():
            return
        if self._loaded.steps.status(self.key, "preprocess") == CLOSED:
            if self._refuses_two():
                return
            why = self._take("preprocess")
            if why:
                self.message2 = why
                self.on_change()
                return
            self.changed()
        self.preview_on = True
        self._preview_due = False
        self._preview_time = time.monotonic()
        self._preview_key = self.key

        def elsewhere() -> bool:
            at, reason = self._voxel()
            if at is None:
                self._preview_made = None
                self._no_preview(self._elsewhere_line(reason))
                # an image that is still changing sends no further event: look again
                self._preview_due = self._shows_series()
            return at is None

        if elsewhere():
            self.on_change()
            return
        self._preview_made = self._preview_state()

        def show(cache: Dict[str, Any]) -> None:
            from . import steps

            if not self.preview_on or elsewhere():  # closed, or another image by now
                return
            self._preview_made = self._preview_state()
            place = self._place()
            if place is None:
                curve, at = self._curve(cache)
                name = "voxel %d, %d, %d" % at
            else:
                voxels = int(place[2].sum())
                if not voxels:
                    self._no_preview(said("No preview: %s has no voxel on this scan", place[1]))
                    return
                mean = self._loaded.means[self._mean_key(cache["signature"], place)]
                curve, at = np.asarray(mean, dtype=float), None
                name = "%s, %d voxel%s" % (place[1], voxels, "" if voxels == 1 else "s")
            inputs = self._inputs()
            mapping = inputs.mapping
            settings = steps.PreprocessSettings.from_mapping(mapping)
            n = curve.size
            line = "Not in the preview: motion correction, slice timing"
            if settings.reversed_scan:
                line += ", distortion correction"
            if settings.normalize != "none":
                line += ", normalize"
            params = None
            if settings.regress_motion:
                params = inputs.known_motion
                if params is None:
                    settings = replace(settings, regress_motion=0)
                    line += "\nMotion is not taken out: known after Run"
            censor = inputs.censor
            if censor is None:
                line += "\nNo volumes are censored: " + (
                    "known after Run with these settings" if settings.spikes else "spikes off")
            made = steps.preview(curve, replace(settings, leave_out=0),
                                 motion_params=params, censor=censor,
                                 global_series=cache.get("global")
                                 if settings.global_signal else None,
                                 label_series=cache.get("label_series")
                                 if settings.label_signal else None)
            if place is not None and place[0] == _BRAIN and settings.global_signal:
                line += "\nThe global signal is taken out: the whole brain is flat after cleaning"
            self.preview_line = line
            # the curve is without slice timing; nothing of a resting state uses the time of a volume
            at_s = timing.volume_time(settings.tr)[0] if settings.mode == "task" else 0.0
            self.preview_data = self._loaded.made({
                "at": at, "name": name, "time": timing.time_axis(n, settings.tr, reference=at_s), "before": made.before,
                "after": made.after, "freqs": made.freqs, "power_before": made.power_before,
                "power_after": made.power_after, "settings": mapping}, cache["position"])

        try:
            self._inputs()  # refused as a run would be, before anything is read
            self._prepared(lambda cache: self._safely(show, cache), True)
        except Exception as exc:  # noqa: BLE001
            self._no_preview(reason(exc))
        self.on_change()

    def _safely(self, call: Callable[[Dict[str, Any]], None], cache: Dict[str, Any]) -> None:
        try:
            call(cache)
        except Exception as exc:  # noqa: BLE001
            self._no_preview(said("No preview: %s", exc))
        self.on_change()

    def preview_tick(self) -> None:
        """Follow the crosshair while the preview is open, at most 5 times per second."""
        if (self.preview_on and self._preview_due and self.results_open and not self.step_busy
                and self.hand is None and not self._reading and not self.position_waits()
                and time.monotonic() - self._preview_time >= 0.2):
            self.preview()

    def find_peaks(self, then: Callable[[List[Tuple[float, float]]], None]) -> None:
        """Give ``then`` the peaks (Hz, ratio) of the spectrum at the crosshair, strongest first."""
        if self.key is None or self.step_busy or self._closed_two():
            return
        self.message2 = ""
        at, reason = self._voxel()
        if at is None:
            self.message2 = "No peaks: %s" % reason
            then([])
            self.on_change()
            return

        def show(cache: Dict[str, Any]) -> None:
            from . import steps

            try:
                curve, _at = self._curve(cache)
                found = steps.find_peaks(curve, self._counts()[0])
                peaks = [(float(f), float(r)) for f, r in zip(found.freqs, found.ratio)]
            except Exception as exc:  # noqa: BLE001
                self.message2 = said("No peaks: %s", exc)
                peaks = []
            else:
                if not peaks:
                    self.message2 = "No peak in the spectrum at the crosshair"
            then(peaks)
            self.on_change()

        try:
            self._prepared(show)
        except Exception as exc:  # noqa: BLE001
            self.message2 = said("No peaks: %s", exc)
            self.on_change()


class FmriModel(_PositionPart, _StepOne, _StepTwo, StepQuality, FourShared, StepFour, StepRest,
                StepOutput):
    """The window without Tk; ``app`` supplies ``viewer_api``.

    What a person sets and what a step makes belongs to one study (:class:`_Loaded`). Here is
    only what is of the window: the viewer it follows, the running jobs, the layers on the
    screen, the lists of models and templates, and the lines about them.
    """

    open_part = _OfStudy()
    message3 = _Message()
    message4 = _Message()
    status = Told()

    def __init__(self, app: Any, on_change: Optional[Callable[[], None]] = None) -> None:
        self.app = app
        self.on_change = on_change or (lambda: None)
        self.status = ""
        self.note = ""
        self.results_open = False
        self._loaded: Optional[_Loaded] = None
        self._before = _Loaded(("", ""), Study())  # while no study is open
        self._studies: Dict[Tuple[str, str], _Loaded] = {}  # all that were opened, with their work
        self._jobs: List[_Job] = []
        self._threads: List[threading.Thread] = []
        self._cache = _CacheFiles()
        self._scan_file: Optional[_ScanFile] = None  # of the shown scan
        self._scan_turn = 0  # counts the times it stopped being that of the shown scan
        self._scan_lock = Lock()
        self._queue: "queue.Queue[Tuple[_Job, Any, Optional[BaseException]]]" = queue.Queue()
        self._tokens: List[int] = []
        self._closed = False
        self._position_raw: Any = None  # what the viewer held when it was read last
        self._position_again = True  # it has to be read again
        self._position_unread = False
        self._position_tells = False  # whether it says what was chosen by hand
        self._following = False  # the gate looks at the viewer, or an opened save is put back
        self._amid_viewer = False  # called from an event of the viewer
        self._position_drawn: Any = None  # the _position_state of what is on the screen
        self._held_back = ""  # the line that says why a result is not shown
        self._init_steps()
        self._init_qc()
        self._init_four()
        self._init_glm()
        self._init_rest()

    @property
    def api(self) -> Any:
        return getattr(self.app, "viewer_api", None)

    # -- following the viewer -------------------------------------------------

    def attach(self) -> None:
        events = getattr(self.api, "events", None)
        if events is None:
            self.status = "This window needs brkraw-viewer with viewer_api"
            self.on_change()
            return
        for name in EVENTS:
            self._tokens.append(events.subscribe(name, self._on_event))
        try:
            self._tokens.append(events.subscribe("crosshair_changed", self._on_crosshair))
        except ValueError:  # a viewer without this event: the preview does not follow
            logger.debug("no crosshair_changed", exc_info=True)
        try:  # the last event when a derived image closes; before it the viewer still shows that one
            self._tokens.append(events.subscribe("derived_closed", self._on_derived_closed))
        except ValueError:  # a viewer without it: the next event draws
            logger.debug("no derived_closed", exc_info=True)
        try:
            self._tokens.append(events.subscribe("underlay_changed", self._on_underlay))
        except ValueError:  # a viewer without it: the underlay is read when the scan is shown
            logger.debug("no underlay_changed", exc_info=True)
        for name in ("roi_added", "roi_changed", "roi_removed", "roi_selected"):
            try:
                self._tokens.append(events.subscribe(name, self._on_rois))
            except ValueError:  # a viewer without it: the curves of a ROI follow the crosshair
                logger.debug("no %s", name, exc_info=True)
        self._log_smoothing()
        self.sync()

    def _log_smoothing(self) -> None:
        """Which code smooths, once per window, in the Log of the viewer."""
        from .preprocess import smoothing_code

        text = "fMRI: smoothing: %s" % smoothing_code()
        try:
            self.api.log(text)
        except Exception:  # noqa: BLE001 - a viewer without a Log
            logger.info("%s", text)

    def close(self) -> None:
        """Unsubscribe and stop the work; nothing is applied any more."""
        self._cancel_hand()
        self._remove_layers()
        self._drop_four_layer()
        self._drop_qc_layer()
        self._closed = True
        self.on_change = lambda: None
        for token in self._tokens:
            try:
                self.api.events.unsubscribe(token)
            except Exception:  # noqa: BLE001 - the viewer is closing too
                logger.debug("unsubscribe failed", exc_info=True)
        self._tokens = []
        for job in self._jobs:
            job.stop.set()
            if job.on_cancel is not None:
                job.on_cancel()
        self._jobs = []
        self._drop_scan_files()
        for loaded in [self._before, *self._studies.values()]:
            self._forget_moved(loaded)
            for result in loaded.results.values():
                self._cache.remove(result["folder"])
        self._cache.flush()  # what could not be removed before

    # -- the files of the shown scan -------------------------------------------

    def _forget_moved(self, loaded: "_Loaded") -> None:
        """Drop the motion correction that step 3 made, and its file."""
        kept, loaded.moved = loaded.moved, None
        path = None if kept is None else getattr(kept["realigned"].series, "path", None)
        if path is not None:
            self._cache.remove(path)

    def _drop_scan_files(self, loaded: Optional["_Loaded"] = None) -> None:
        """The file of the scan and the motion correction of ``loaded`` are no longer those of the
        shown scan."""
        with self._scan_lock:
            self._scan_turn += 1
            kept, self._scan_file = self._scan_file, None
        if kept is not None:
            self._cache.remove(kept.path)
        if loaded is not None:
            self._forget_moved(loaded)

    def _scan_held(self, ident: Tuple[Any, str], turn: int, series: Any, affine: np.ndarray,
                   tr: float, progress: Any, stop: threading.Event) -> Any:
        """The series of the scan as a ``held.Held`` of the cache; called in the thread of a step.

        The file is used again when scan, shape, affine and three volumes are the same, else it is
        written volume by volume. ``turn``: ``_scan_turn`` when the step began. It is float32:
        one int16 step for all voxels would change the results of weak voxels.
        """
        from .held import Held

        shape = tuple(int(n) for n in series.shape)
        affine = np.array(affine, dtype=float)
        with self._scan_lock:
            kept = self._scan_file
        if (kept is not None and kept.ident == ident and kept.shape == shape
                and np.allclose(kept.affine, affine, atol=1e-5) and os.path.isfile(kept.path)
                and _holds_volumes(kept.path, series)):
            return Held.open(kept.path)
        folder = os.path.join(_cache_root(), ident[1])
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "scan-%s.nii" % uuid.uuid4().hex)
        made = Held.write(path, series, affine, tr, progress=progress, cancel=stop,
                          floating=True)
        with self._scan_lock:
            current = turn == self._scan_turn
            if current:
                kept, self._scan_file = self._scan_file, _ScanFile(ident, shape, affine, path)
        if not current:
            self._cache.remove(path)  # after the step that reads it
        elif kept is not None:
            self._cache.remove(kept.path)
        return made

    def _log_kept(self, loaded: "_Loaded", key: str, files: Sequence[str]) -> None:
        """One line in the Log: how much a run of step 2 keeps in the cache."""
        size = sum(os.path.getsize(f) for f in files if os.path.isfile(f))
        others = []
        kept = self._scan_file
        if kept is not None and kept.ident == (loaded.key, key):
            others.append(kept.path)
        if loaded.moved is not None and loaded.moved["signature"][0] == key:
            others.append(getattr(loaded.moved["realigned"].series, "path", None))
        others = [path for path in others if path is not None and os.path.isfile(path)]
        text = "fMRI, %s: %d files of step 2 kept in the cache, %.1f GB" % (
            loaded.labels[key], len(files), size / 1e9)
        if others:
            text += " (%.1f GB with the scan)" % (
                (size + sum(os.path.getsize(path) for path in others)) / 1e9)
        try:
            self.api.log(text)
        except Exception:  # noqa: BLE001 - a viewer without a Log
            logger.info("%s", text)

    def _on_crosshair(self, **_payload: Any) -> None:
        def moved() -> None:
            curves = self.preview_data
            if curves is None or curves["at"] is not None:  # a mean does not follow it
                self._preview_due = True
            self._glm_moved()
            self._rest_moved()

        self._in_viewer(moved)

    def _on_event(self, **_payload: Any) -> None:
        if not self._closed:
            self.sync()

    def _on_derived_closed(self, **_payload: Any) -> None:
        self._drawn = None  # the viewer has cleared all layers, also one drawn while it closed
        self._on_event()

    def _identity(self) -> Optional[Dict[str, Any]]:
        try:
            found = self.api.scan_identity()
        except Exception:  # noqa: BLE001
            logger.warning("scan_identity failed", exc_info=True)
            return None
        return found if isinstance(found, dict) else None

    def sync(self) -> None:
        """Take over what the viewer shows."""
        self._position_again = True  # it can be another scan
        self._in_viewer(self._take_shown)

    def _take_shown(self) -> None:
        shown = self._identity()
        if shown is not None:
            if "external" in shown:
                self._sync_nifti(shown.get("path"))
            else:
                self._sync_scan(shown)
        self.changed()

    def _sync_nifti(self, path: Optional[str]) -> None:
        if not path:
            self.note = "The image in the viewer has no file"
            return
        key = ("nifti", os.path.abspath(str(path)))
        loaded = self._loaded
        if loaded is not None and loaded.key != key and not _holds_series(key[1]):
            # an anatomy or another image never replaces the study, its run or its preview
            self.note = "%s has no series" % os.path.basename(key[1])
            return
        if loaded is None or loaded.key != key or (loaded.canceled and not loaded.order):
            loaded = self._switch(key)
        if not loaded.order and not loaded.listed and not any(j.loaded is loaded
                                                              for j in self._jobs):
            self.run("Reading the file...", loaded, lambda stop: _nifti_scan(key[1]),
                     lambda result, error: self._nifti_read(loaded, result, error))
        elif loaded.order:
            self._select(loaded, loaded.order[0])

    def _sync_scan(self, shown: Mapping[str, Any]) -> None:
        key = _study_key(shown)
        loaded = self._loaded
        if loaded is None or loaded.key != key:
            loaded = self._switch(key)
            if not loaded.listed:
                self._list(loaded)
        number = (int(shown["scan_id"]), int(shown["reco_id"]))
        found = loaded.at.get(number)
        if found is not None:
            self.note = ""
            self._select(loaded, found)
        elif loaded.listed and loaded.canceled:
            self._list(loaded)
        elif loaded.listed:
            self.note = "Scan %d in the viewer has no series" % number[0]

    def _switch(self, key: Tuple[str, str]) -> _Loaded:
        """Another study or file, as it was left as a whole, or a new one. The former one keeps
        its work, and a run of it goes on; only a listing is stopped."""
        for job in [j for j in self._jobs if j.loaded is not None]:
            job.stop.set()
            self._jobs.remove(job)
        self._end_hand()
        self._remove_layers()
        self.note = self.status = ""
        self._preview_cache = {}
        loaded = self._studies.get(key)
        if loaded is None or not loaded.order:
            # what was chosen before the study was listed stays
            former = loaded or (self._before if self._loaded is None else None)
            loaded = self._studies[key] = _Loaded(key, Study(), species=self._last_species)
            loaded.steps.listen(self._tell_log)  # the one place: all its lines go to the Log
            if former is not None:
                loaded.species, loaded.open_part = former.species, former.open_part
        if self._loaded is not None and self._loaded is not loaded:
            self._drop_scan_files(self._loaded)  # another scan is shown
        loaded.preview_made = None  # the crosshair or the space can be another one now
        if loaded.viewer_read is not None:  # the viewer opened the study anew
            loaded.viewer_read = (None, None)
        self._loaded, self._position_again = loaded, True
        return loaded

    def _end_hand(self) -> None:
        """Another scan ends the alignment by hand, as Cancel does, and so the edit of the mask;
        with painted voxels the user is asked first (``edit_question``)."""
        if self.mask_edit:
            if self.hand["back"] or self.hand["ask"]:
                return
            if self.edit_painted():
                self.hand["ask"] = True
                return
        self._cancel_hand()

    def _cancel_hand(self) -> None:
        if self.hand is None:
            return
        if not self.mask_edit:
            try:
                self.api.registration.cancel()
            except Exception:  # noqa: BLE001 - the viewer ended it itself
                logger.debug("cancel of the registration failed", exc_info=True)
        self._leave_hand()

    def _list(self, loaded: _Loaded) -> None:
        loaded.listed = loaded.canceled = False
        path = loaded.key[1]
        self.run("Looking for scans...", loaded,
                 lambda stop: find_scans(path, stop.is_set),
                 lambda result, error: self._scans_read(loaded, result, error))

    def _scans_read(self, loaded: _Loaded, result: Any, error: Optional[BaseException]) -> None:
        loaded.listed = True
        if error is not None:
            self._tell(loaded, "The study could not be read: %s" % error)
            return
        count: Dict[int, int] = {}
        for one in result:
            count[one.scan_id] = count.get(one.scan_id, 0) + 1
        for one in result:
            if (one.scan_id, one.reco_id) in loaded.at:
                continue
            loaded.header[one.scan_id, one.reco_id] = one.header
            label = "%d  %s" % (one.scan_id, one.name or "scan")
            if count[one.scan_id] > 1:
                label += " (reco %d)" % one.reco_id
            if one.volumes == 1:
                loaded.anatomy["scan:%d:%d" % (one.scan_id, one.reco_id)] = (
                    label, one.scan_id, one.reco_id)
                continue
            source = {"dataset_path": loaded.key[1], "scan_id": one.scan_id,
                      "reco_id": one.reco_id, "visu_uid": one.visu_uid, "visu_hash": one.visu_hash}
            session = loaded.study.add(source, label=label)
            loaded.steps.add(source, label=label)
            loaded.at[(one.scan_id, one.reco_id)] = session.key
            loaded.numbers[session.key] = (one.scan_id, one.reco_id)
            loaded.volumes[session.key] = one.volumes
            loaded.labels[session.key] = label
            loaded.order.append(session.key)
            loaded.slice_order[session.key] = one.order
            loaded.methods[session.key] = one.method
            loaded.reversed_scans[session.key] = one.reversed_scans
            loaded.tr_rule[session.key] = one.tr_rule
            loaded.output.setdefault("protocols", {})[session.key] = one.name
            loaded.output["subject"] = one.subject
        if not loaded.order and not loaded.canceled:
            self._tell(loaded, "No scan of this study has a series")
        # not after a cancel: a scan that is missing would start the listing again
        if loaded is self._loaded and not loaded.canceled:
            self.sync()

    def _nifti_read(self, loaded: _Loaded, result: Any, error: Optional[BaseException]) -> None:
        loaded.listed = True
        if error is not None:
            self._tell(loaded, "The file could not be read: %s" % error)
            return
        if loaded.canceled:
            return
        found, volumes = result
        name = os.path.basename(loaded.key[1])
        if volumes < 2:
            if loaded is self._loaded:
                self.note = "%s has no series" % name
            return
        session = loaded.study.add(found, label=name)
        loaded.steps.add(found, label=name)
        loaded.volumes[session.key] = volumes
        loaded.labels[session.key] = name
        loaded.order.append(session.key)
        if loaded is self._loaded:
            self._select(loaded, session.key)
            self.changed()

    def _select(self, loaded: _Loaded, key: str) -> None:
        if loaded.study.current is None:  # the scan first shown is ticked
            loaded.study.tick(key)
        previous = loaded.study.current
        session = loaded.study.select(key)
        if loaded.moved is not None and loaded.moved["signature"][0] != key:
            self._forget_moved(loaded)
        if previous is not session:
            if previous is not None:
                self._drop_scan_files(loaded)  # another scan is shown
            self._end_hand()
            self.message1 = self._draw_error = self.message2 = self.message4 = ""
            self.message3 = ""
            self._preview_cache = {}
        # the rule of the scan's parameters; the viewer's TR only without one, and never for
        # SORDINO/ZTE, where it is that of one spoke
        rule = loaded.tr_rule.get(key)
        tr = None if rule is None else rule.value
        if tr is None and not timing.is_family(loaded.methods.get(key)):
            try:  # a derived image has its own TR, not that of the scan
                tr = None if getattr(self.api, "derived_name", None) else self.api.repetition_time
            except Exception:  # noqa: BLE001
                tr = None
        if tr is not None and math.isfinite(tr) and tr > 0:
            loaded.scan_tr[key] = float(tr)
            if session.value("tr") is None:
                session.change("tr", float(tr))
        if session.value("left_out") is None:
            session.change("left_out", 0)

    # -- jobs -----------------------------------------------------------------

    def run(self, text: str, loaded: Optional[_Loaded], work: Callable[[threading.Event], Any],
            done: Callable[[Any, Optional[BaseException]], None]) -> None:
        """Run ``work(stop)`` in a thread; :meth:`pump` calls ``done(result, error)``."""
        job = _Job(text, loaded, threading.Event(), done)
        self._jobs.append(job)
        cache = self._cache
        cache.enter()  # what the thread reads stays until it has ended

        def target() -> None:
            out = None
            try:
                out = job, work(job.stop), None
            except Exception as exc:  # noqa: BLE001 - shown in the status line
                logger.warning("%s %s", text, exc, exc_info=True)
                out = job, None, exc
            finally:
                cache.leave()
            self._queue.put(out)

        thread = threading.Thread(target=target, daemon=True)
        self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        thread.start()

    @property
    def busy(self) -> str:
        """What runs now, "" when nothing does."""
        return self._jobs[-1].text if self._jobs else ""

    def cancel(self) -> None:
        for job in self._jobs:
            job.stop.set()
            if job.loaded is not None:
                job.loaded.canceled = True
            if job.on_cancel is not None:
                job.on_cancel()
            if job.text.startswith("Looking for models"):
                self.sources = {"canceled": True, "niseg": [], "entries": [], "tmpl_line": "",
                                "niseg_line": Say.LIST_CANCELED}
        self.progress_fraction = None
        if self._jobs:
            self.status = Say.CANCELED
        self._jobs = []
        self.on_change()

    def pump(self) -> int:
        """Apply the results that have arrived; returns how many."""
        applied = 0
        while not self._closed:
            try:
                job, result, error = self._queue.get_nowait()
            except queue.Empty:
                break
            if job in self._jobs:
                self._jobs.remove(job)
            elif job is not self._model_import and (job.loaded is None or not job.loaded.canceled):
                continue
            job.done(result, error)
            applied += 1
        if not self._closed:
            self._read_waiting_atlas()
        if applied:
            self.on_change()
        return applied

    def wait(self, timeout: float = 30.0) -> None:
        """Wait for the running work and apply it (for tests); a closed model applies nothing.

        ``timeout`` is for the whole call: TimeoutError when work is left after it.
        """
        end = time.monotonic() + timeout
        while True:
            for thread in list(self._threads):
                thread.join(max(0.0, end - time.monotonic()))
            self.pump()
            # the threads first: one that ends between the two looks has filled the queue
            if not any(t.is_alive() for t in self._threads):
                if self._closed or self._queue.empty():
                    return
            if time.monotonic() >= end:
                raise TimeoutError("work still runs after %g s" % timeout)

    # -- the scans ------------------------------------------------------------

    @property
    def session(self) -> Any:
        return None if self._loaded is None else self._loaded.study.current

    @property
    def key(self) -> Optional[str]:
        session = self.session
        return None if session is None else session.key

    @property
    def mode(self) -> str:
        session = self.session
        return "rest" if session is None else session.mode

    def scans(self) -> List[Tuple[str, str]]:
        """(key, "12  EPI task") of every scan with a series."""
        loaded = self._loaded
        return [] if loaded is None else [(k, loaded.labels[k]) for k in loaded.order]

    def rows(self) -> List[Dict[str, Any]]:
        """``Study.rows()`` with "dots": (color name, word) of the five steps."""
        if self._loaded is None:
            return []
        rows = self._loaded.study.rows()
        for row in rows:
            row["next"] = _next_word(dict(row["steps"], qc=self._qc_state(row["key"])), row["mode"])
            row["steps"] = self._states(row["key"])
            if _OTHER in row["steps"].values():
                row["next"] = "position"
            row["dots"] = [self._dot(part, row["key"], row["steps"])
                           for part in PARTS if part.key != "scan"]
        return rows

    def _states(self, key: str) -> Dict[str, str]:
        """The states of the steps of a scan; step 1 counts as done only when it is locked."""
        loaded = self._loaded
        out = loaded.study.session(key).states()
        out["qc"] = self._qc_state(key)
        if out.get("mask_atlas") == NOT_DONE and key == self.key and self.step_one_reasons():
            out["mask_atlas"] = LOOK
        if self.position_waits():  # how a result is, is not said either
            out = {k: v if v in (NOT_DONE, RUNNING) else _OTHER for k, v in out.items()}
        return out

    def _dot(self, part: Part, key: str, states: Mapping[str, str]) -> Tuple[str, str]:
        if part.key == "mask_atlas" and self._loaded.steps.passed:
            return "white", "without a mask"
        color, word = step_summary(part, states)
        if part.key == "mask_atlas" and word == NOT_DONE and self._untouched(self._loaded, key):
            word = "optional"
        return color, word

    def ticked_count(self) -> int:
        return 0 if self._loaded is None else len(self._loaded.study.ticked())

    def tick(self, key: str, ticked: bool) -> None:
        if self._loaded is not None and key in self._loaded.labels:
            self._loaded.study.tick(key, ticked)
            self.on_change()

    def set_mode(self, mode: str, key: Optional[str] = None) -> None:
        if self._gate("scan", key, say="status"):
            return
        key = key or self.key
        if self._loaded is not None and key in self._loaded.labels:
            self._loaded.study.set_mode(key, mode)
            self._scan_changed(key, "mode", mode)
            self.on_change()

    def choose(self, key: str) -> None:
        """Show the scan in the viewer; the window stays when the viewer does."""
        loaded = self._loaded
        if loaded is None or key not in loaded.labels:
            return
        if self.edit_painted() and key != self.hand["key"]:
            self.hand["go"] = key  # after the answer to ``edit_question``
            self.on_change()
            return
        if loaded.key[0] == "bruker":
            number = loaded.numbers[key]
            shown = self._identity() or {}
            if (shown.get("scan_id"), shown.get("reco_id")) != number:
                try:
                    self.api.view.show(*number)
                except Exception as exc:  # noqa: BLE001
                    self.status = "The viewer could not show scan %d: %s" % (number[0], exc)
            self.sync()
        else:
            self._select(loaded, key)
            self.changed()
        self.on_change()

    # -- the parts ------------------------------------------------------------

    def toggle(self, part: str) -> None:
        if part == "mask_atlas" and (self.sources or {}).get("canceled"):
            self.sources = None
        self.open_part = None if self.open_part == part else part
        self.changed()  # the map of step 3 is there while its part is open

    def parts(self) -> List[Tuple[Part, str, str, str]]:
        """(part, title, dot color name, word) in the order of the window."""
        session = self.session
        states = {} if session is None else self._states(session.key)
        out = []
        for part in PARTS:
            title = part.titles[0 if self.mode == "task" else 1]
            if part.key != "scan":
                color, word = (step_summary(part, states) if session is None
                               else self._dot(part, session.key, states))
            elif session is None:
                color, word = "white", "no scan"
            elif session.value("tr") is None:
                color, word = "white", "TR missing"
            elif session.mode == "task" and not session.value("events"):
                color, word = "white", "no events"
            else:
                color, word = "green", "ready"
            out.append((part, title, color, word))
        return out

    def results_title(self) -> str:
        if self.key is None:
            return "Results"
        loaded = self._loaded
        number = loaded.numbers.get(self.key)
        name = "scan %d" % number[0] if number else loaded.labels[self.key]
        if self.qc_panel():
            return "Results: %s, Data quality %s" % (name, self.qc_stage())
        if (self.preview_on and (self.preview_data is not None or self.preview_line)
                and not self.four_panel()):
            if self.preview_data is None:
                return "Preview: %s" % name
            return "Preview: %s, %s" % (name, self.preview_data["name"])
        return "Results: %s, %s" % (name, "GLM" if self.mode == "task" else "Connectivity")

    # -- the values of the part "scan" ----------------------------------------

    def _session_of(self, key: Optional[str]) -> Any:
        if self._loaded is None or key not in self._loaded.labels:
            return None
        return self._loaded.study.session(key)

    def tr_field(self) -> Tuple[str, str]:
        """(text of the TR field, where it is from)."""
        session = self.session
        if session is None:
            return "", ""
        value = session.value("tr")
        if value is None:
            return "", "not known"
        text = "%.2f" % value if abs(round(value, 2) - value) < 1e-9 else "%g" % value
        scan = self._loaded.scan_tr.get(session.key)
        same = scan is not None and math.isclose(scan, value, rel_tol=1e-9)
        if not same:
            return text + " s", "typed"
        rule = self._loaded.tr_rule.get(session.key)
        if rule is not None and timing.is_family(self._loaded.methods.get(session.key)):
            return text + " s", rule.automatic_origin.split(": ", 1)[-1]  # spokes x spoke TR
        return text + " s", "from the scan"

    def tr_note(self) -> str:
        """The line at the TR field: why it must be typed, or how it differs from scan time /
        repetitions; "" without either."""
        session = self.session
        rule = None if session is None else self._loaded.tr_rule.get(session.key)
        if rule is None:
            return ""
        value = session.value("tr")
        if value is None:
            family = timing.is_family(self._loaded.methods.get(session.key))
            return Say.TYPE_TR if family else ""
        found = rule.set_by_hand(value).warnings  # by hand: the cross-check alone
        return found[0] if found else ""

    def set_tr(self, text: str, key: Optional[str]) -> str:
        """Take a typed TR; returns why not, "" when taken. Empty: that of the scan."""
        why, session = self._gate("scan", key), self._session_of(key)
        if session is None or why:
            return why
        text = text.strip()
        if text.lower().endswith("s"):
            text = text[:-1].strip()
        if not text:
            value = self._loaded.scan_tr.get(key)
        else:
            try:
                value = float(text)
            except ValueError:
                value = float("nan")
            if not (math.isfinite(value) and value > 0):
                return "The TR must be a number of seconds above 0"
        session.change("tr", value)
        self._scan_changed(key, "tr", value)
        self.on_change()
        return ""

    def left_out_text(self) -> str:
        session = self.session
        return "" if session is None else str(session.value("left_out") or 0)

    def set_left_out(self, text: str, key: Optional[str]) -> str:
        why, session = self._gate("scan", key), self._session_of(key)
        if session is None or why:
            return why
        volumes = self._loaded.volumes[key]
        try:
            value = int(text.strip() or "0")
        except ValueError:
            value = -1
        if not 0 <= value < volumes:
            return Say.LEAVE_OUT % (volumes - 1)
        session.change("left_out", value)
        self._scan_changed(key, "left_out", value)
        self.on_change()
        return ""

    def events(self, key: Optional[str] = None) -> List[Dict[str, Any]]:
        """A copy of the events of a scan."""
        session = self._session_of(key or self.key)
        return [] if session is None else list(session.value("events") or [])

    def set_events(self, rows: Sequence[Mapping[str, Any]], key: Optional[str]) -> str:
        """Take the events, sorted by onset; returns why not, "" when taken."""
        why, session = self._gate("scan", key), self._session_of(key)
        if session is None or why:
            return why or "The scan of these events is not open any more"
        try:
            for row in rows:
                onset, duration = float(row["onset"]), float(row["duration"])
                if not (math.isfinite(onset) and math.isfinite(duration) and duration >= 0):
                    raise ValueError(short(Say.ONSET_WRONG))
            tr = session.value("tr")
            if tr is not None:
                end = self._loaded.volumes[key] * tr
                late = sum(float(r["onset"]) >= end - 1e-9 for r in rows)
                if late:
                    return "%d event%s after the end of the run (%g s)" % (
                        late, " begins" if late == 1 else "s begin", end)
            ordered = sorted((dict(r) for r in rows), key=lambda r: float(r["onset"]))
            session.change("events", ordered or None)
            self._scan_changed(key, "events", session.value("events"))
        except (KeyError, TypeError, ValueError) as exc:
            return said("The events were not taken: %s", exc)
        self.on_change()
        return ""
