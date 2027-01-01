"""Step 3 of the fMRI window: the data quality of a scan. No Tk here.

:class:`StepQuality` is a part of :class:`brkraw_fmri.window_model.FmriModel`. Run makes one report
of the present stage: :data:`BEFORE` once step 1 is locked or passed over, :data:`AFTER` once step 2
is. It locks nothing. A report is there as long as the locks of its stage hold, and it is shown with
its own stage and scan only. All numbers come from :mod:`brkraw_fmri.quality`, most of them through
:func:`brkraw_fmri.analysis.run_quality`.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import motion
from .quality import common, levels
from .quality_pdf import CARPET, carpet_numbers, histogram_numbers
from .session import DONE, LOOK, NOT_DONE, RUNNING
from .window_lock import LOCKED, OPEN
from .window_model_analysis import Say, _plain, _read, read_preprocessed, said, voxels_used
from .window_model_rest import (
    COLOR_RULE,
    _spread,
    _with_model,
    kept_result,
    read_rest,
    specificity_claim,
    specificity_of,
)

logger = logging.getLogger(__name__)

_MOTION_ONLY = "Motion is shown only; this report uses the images without correction."

__all__ = ["StepQuality", "QualityReport", "SavedPictures", "BEFORE", "AFTER", "MAPS",
           "report_curves", "report_record"]

BEFORE, AFTER = "before preprocessing", "after preprocessing"
_LATER = "not computed: " + AFTER  # of an item that waits for step 2; the window says it shorter
_ROWS = (("motion_fd", "FD"), ("dvars", "DVARS"), ("tsnr_regions", "tSNR"),
         ("motion_share_left", "Volumes left"), ("gcor", "Global signal"),
         ("stimulus_timing", "Stimulus timing"), ("motion_with_stimulus", "Motion with stimulus"),
         ("volumes_lost", "Volumes lost"), ("regressor_overlap", "Regressor overlap"),
         ("specificity", "Specificity"))
_STEP_FOUR = "Requires: step 4"
#: of "Map on the scan": choice -> (in the list, name of the layer and its color range)
MAPS = {"tsnr": ("tSNR", "tSNR"), "mean": ("Mean", "Mean"), "sd": ("SD", "SD"),
        "none": ("None", "")}
#: of tx ty tz rx ry rz, (r, g, b)
MOTION_COLORS = ((42, 120, 214), (224, 122, 0), (46, 139, 87),
                 (198, 40, 40), (126, 87, 194), (109, 76, 65))
_TASK_FILTER = "Items of the task: not computed. Requires: " + Say.FILTER
_SMOOTHED = "DVARS and tSNR: of the smoothed series."
_SMOOTHED_MARKS = ("DVARS curve and tSNR: of the smoothed series. Marked volumes: as found in step 2, "
                   "before smoothing.")
#: A note of a report, which the PDF and the record hold whole -> what the window says of it.
_SHOWN = {_TASK_FILTER: "Requires: " + Say.FILTER, _SMOOTHED: Say.SMOOTHED,
          _SMOOTHED_MARKS: Say.SMOOTHED}


@dataclass(eq=False)
class QualityReport:
    """What the step shows of one scan at one stage."""

    stage: str
    items: Dict[str, common.Item]  # of _ROWS, and "tsnr_map"
    mask: np.ndarray  # the voxels used
    affine: np.ndarray  # voxel of the mask -> subject_ras
    masked: bool  # the brain mask of step 1 was used
    marked: Tuple[int, ...]  # by DVARS, from the first volume that is not left out
    leave_out: int  # first volumes
    volumes: int  # without them
    notes: Tuple[str, ...]
    tr: float = 0.0
    smoothed: bool = False  # DVARS and tSNR are of the smoothed series
    mean: Optional[np.ndarray] = None  # over the volumes used, of the series that tSNR is of
    carpet: Optional[np.ndarray] = None  # some voxels of that series (voxels, volumes)
    made_with: Dict[str, Any] = field(default_factory=dict)  # the settings
    made: str = field(default_factory=lambda: datetime.now().astimezone().isoformat("T", "seconds"))
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    position: Any = ""  # it was computed in (set when it is stored)
    parameters: Optional[np.ndarray] = None  # of the motion, (volumes, 6): tx ty tz rx ry rz
    # computed once and carried along by ``replace``: (what it was made of, the numbers)
    _carpet_kept: Any = field(default=None, repr=False)
    _histogram_kept: Any = field(default=None, repr=False)
    _maps_kept: Dict[str, Any] = field(default_factory=dict, repr=False)

    def carpet_picture(self) -> Optional[Tuple[np.ndarray, float]]:
        """:func:`brkraw_fmri.quality_pdf.carpet_numbers` of the carpet, computed once."""
        if self._carpet_kept is None or self._carpet_kept[0] is not self.carpet:
            self._carpet_kept = self.carpet, carpet_numbers(self.carpet)
        return self._carpet_kept[1]

    def histogram(self) -> Optional[Dict[str, Any]]:
        """:func:`brkraw_fmri.quality_pdf.histogram_numbers` of tSNR, computed once."""
        found = self.items["tsnr_map"].value
        if self._histogram_kept is None or self._histogram_kept[0] is not found:
            self._histogram_kept = found, histogram_numbers(self.tsnr_values())
        return self._histogram_kept[1]

    def map_of(self, choice: str) -> Optional[Tuple[np.ndarray, Tuple[float, float]]]:
        """(values, color range) of a map of :data:`MAPS`, NaN outside the voxels used; None
        for "none" and when there is no value. SD is that of the tSNR: mean / SD is tSNR."""
        if choice not in self._maps_kept:
            tsnr, data = self.items["tsnr_map"].value, None
            if choice == "tsnr":
                data = tsnr
            elif choice == "mean" and self.mean is not None:
                data = np.where(self.mask, self.mean, np.nan)
            elif choice == "sd" and self.mean is not None and tsnr is not None:
                known = np.isfinite(tsnr) & (tsnr != 0)
                data = np.where(known, self.mean / np.where(known, tsnr, 1.0), np.nan)
            limits = None if data is None else _spread(data)
            self._maps_kept[choice] = None if limits is None else (
                np.asarray(data, dtype=np.float32), limits)
        return self._maps_kept[choice]

    def __post_init__(self) -> None:
        found = self.items["tsnr_map"].value
        self.window = None if found is None else _spread(found)
        moved, dvars = self.items["motion_fd"], self.items["dvars"]
        #: what the results panel draws; one object, so that it is drawn once
        self.curves = {
            "volume": np.arange(self.volumes) + self.leave_out,
            "motion": None if moved.value is None else moved.value["fd"],
            "motion_marked": [] if moved.value is None else moved.value["marked"],
            "motion_limit": moved.limit,
            "dvars": None if dvars.value is None else dvars.value["dvars"],
            "dvars_marked": list(self.marked),
            # translations (mm) and rotations (deg) with their labels
            "parameters": None if self.parameters is None
            else motion.plot_data(self.parameters),
            # one volume has no signal over time
            "carpet": self.carpet_picture() if self.volumes > 1 else None,
            "histogram": self.histogram()}

    def motion_ranges(self) -> List[Tuple[str, str, float, float]]:
        """(parameter, unit, smallest, largest) of the motion, [] without any."""
        return [] if self.parameters is None else motion.ranges(self.parameters)

    @property
    def voxels(self) -> int:
        return int(self.mask.sum())

    def tsnr_values(self) -> np.ndarray:
        """The tSNR of the voxels used that have one."""
        found = self.items["tsnr_map"].value
        values = np.zeros(0) if found is None else np.asarray(found, dtype=float)[self.mask]
        return values[np.isfinite(values)]

    def tsnr_percentiles(self) -> Dict[int, float]:
        """percentile -> tSNR over the voxels used; empty without a map. The 50th is the median of
        the table."""
        values = self.tsnr_values()
        return {q: float(np.median(values) if q == 50 else np.percentile(values, q))
                for q in (5, 25, 50, 75, 95)} if values.size else {}

    @property
    def look(self) -> bool:
        return levels.block_shown(self.items.values()) in (levels.LOOK, levels.FAIL)

    def shown(self) -> List[Tuple[str, Tuple[str, str, str]]]:
        """(key of the item, its row of the table)."""
        return [(key, (title, _text(self, self.items[key]), levels.shown(self.items[key].level)))
                for key, title in _ROWS if key in self.items]

    def rows(self) -> List[Tuple[str, str, str]]:
        """(item, value or why there is none, level) of the table."""
        return [row for _key, row in self.shown()]

    def rule(self) -> str:
        """The DVARS rule: rule, limit, source and how many volumes."""
        item = self.items["dvars"]
        return ("DVARS marks a volume when its z is %g or more and its excess over the median is "
                "more than %g percent of the variance (%s): %s." % (
                    item.limit, common.DVARS_EXCESS,
                    "; ".join(common.SOURCES[name] for name in item.sources),
                    item.reason if item.value is None
                    else "%d of %d volumes marked" % (len(self.marked), self.volumes)))


@dataclass(eq=False)
class SavedPictures:
    """What the step shows after "Open saved": the pictures whose numbers a save holds. It is no
    report: there is no table, and nothing of it is saved again."""

    stage: str
    curves: Dict[str, Any]  # as those of a report, "carpet" None; "histogram" is added
    tsnr: Optional[np.ndarray] = None  # the map, NaN outside the voxels used
    affine: Optional[np.ndarray] = None
    position: Any = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        self.mask = None if self.tsnr is None else np.isfinite(self.tsnr)
        limits = None if self.tsnr is None else _spread(self.tsnr)
        self._map = None if limits is None else (np.asarray(self.tsnr, dtype=np.float32), limits)
        self.curves = dict(self.curves, carpet=None, histogram=None if self.tsnr is None
                           else histogram_numbers(self.tsnr[self.mask]))

    def map_of(self, choice: str) -> Optional[Tuple[np.ndarray, Tuple[float, float]]]:
        return self._map if choice == "tsnr" else None

    def left_out(self) -> str:
        """The one line that names what the save does not hold."""
        names = ["carpet", "Mean and SD maps"]
        if self.curves["motion"] is not None:
            names.append("translations and rotations")
        if self.curves["histogram"] is None:
            names.append("tSNR histogram")
        return "Not saved: %s. Run shows them." % ", ".join(names)


def _specificity_item(kept: Any) -> common.Item:
    """The specificity of a result of step 4 (None: there is none) as an item; it has no level.

    Its value is that of :func:`specificity_of`, and "matrix" the regions with their correlations.
    """
    item = common.Item("specificity", "Specificity", reason=_STEP_FOUR)
    if kept is None:
        return item
    found = specificity_of(kept.result)
    if found is None:
        item.reason = "not computed: %s" % kept.result.reasons.get("specificity", "no value")
        return item
    matrix = kept.result.matrices.get("with_gsr")
    found["matrix"] = None if matrix is None else (list(matrix.names), np.asarray(matrix.r))
    item.value, item.reason, item.unit = found, "", "Fisher z"
    item.limit_origin = found["rule"]
    return item


_FOUR_NOTE = "Step 4: "  # the note of what step 4 was made with


def with_specificity(report: QualityReport, kept: Any) -> QualityReport:
    """``report`` with the specificity of the result of step 4 as it is now, and a note of what that
    was made with; the report itself when it has no such row. It stays the same report: its id, its
    numbers and its pictures."""
    if "specificity" not in report.items:
        return report
    out = copy.copy(report)
    out.items = dict(report.items, specificity=_specificity_item(kept))
    out.notes = tuple(one for one in report.notes if not one.startswith(_FOUR_NOTE))
    if kept is not None:
        settings = kept.result.settings
        out.notes += ("%sRestrict to mask %s (%s); ReHo neighbors: %d." % (
            _FOUR_NOTE, "on" if settings.restrict_to_mask else "off",
            "brain mask" if kept.masked else "voxels with signal", settings.reho_neighbors),)
    return out


def _numbers(report: QualityReport, item: common.Item) -> Dict[str, Any]:
    """The numbers of an item that the table shows; empty when it has no value."""
    value = item.value
    if value is None:
        return {}
    if item.key == "motion_fd":
        return {"largest_mm": float(np.max(value["fd"])), "marked": len(value["marked"])}
    if item.key == "dvars":
        return {"marked": len(report.marked)}
    if item.key == "tsnr_regions":
        median = float(value[0]["median"])
        return {"median": median} if np.isfinite(median) else {}
    if item.key == "motion_share_left":
        return {"left": int(round(value * report.volumes)), "share": float(value)}
    if item.key == "gcor":
        return {"gcor": float(value)}
    if item.key == "stimulus_timing":
        return {"kept": int(value["kept"]), "dropped": int(value["dropped"])}
    if item.key == "motion_with_stimulus":
        return {"largest_abs_r": float(value["largest_abs_r"])}
    if item.key == "volumes_lost":
        return {row["condition"]: {"lost": row["censored"], "volumes": row["volumes"],
                                   "percent": float(row["percent"])} for row in value}
    if item.key == "specificity":
        return {name: {"s": value[side]["s"], **dict(zip(
                    ("low", "high"), value[side]["s_interval"] or ()))}
                for side, name in (("keep", "global_signal_kept"), ("out", "global_signal_out"))
                if value[side] is not None}
    # regressor_overlap: it has a value when one pair has
    return {"largest_abs_r": float(np.nanmax([row["abs_r"] for row in value]))}


def _text(report: QualityReport, item: common.Item) -> str:
    """The value of an item in short, with its reason; the reason alone when it has no value."""
    found = _numbers(report, item)
    if not found:
        return item.reason
    if item.key == "motion_fd":
        text = "largest %.3g mm; %d at %g mm or more" % (
            found["largest_mm"], found["marked"], item.limit)
    elif item.key == "dvars":
        text = "%d of %d marked" % (found["marked"], report.volumes)
    elif item.key == "tsnr_regions":
        text = "median %.3g" % found["median"]
    elif item.key == "motion_share_left":
        text = "%d of %d (%.0f %%)" % (found["left"], report.volumes, 100 * found["share"])
    elif item.key == "gcor":
        text = "GCOR %.2g" % found["gcor"]
    elif item.key == "stimulus_timing":
        text = "%d of %d events in the run" % (found["kept"], found["kept"] + found["dropped"])
    elif item.key == "volumes_lost":
        text = "; ".join("%s: %d of %d" % (name, one["lost"], one["volumes"])
                         for name, one in found.items())
    elif item.key == "specificity":
        text = "; ".join("%s: %s" % (name.replace("_", " "), "S not computed" if one["s"] is None
                                     else "S %.2f %s" % (one["s"], "[%.2f, %.2f]" % (
                                         one["low"], one["high"]) if "low" in one
                                                         else "(no interval)"))
                         for name, one in found.items())
        text += "; claim: %s" % specificity_claim(item.value)
    else:
        text = "largest |r| %.2f" % found["largest_abs_r"]
    return "%s; %s" % (text, item.reason) if item.reason else text


def _specificity_text(item: common.Item) -> str:
    """S with the global signal kept | taken out; its intervals are in the PDF."""
    values = [None if item.value[side] is None else item.value[side]["s"]
              for side in ("keep", "out")]
    if values == [None, None]:
        return "S not computed"
    return "S " + " | ".join("-" if value is None else "%.2f" % value for value in values)


def report_record(report: QualityReport) -> Dict[str, Any]:
    """A report as it is saved beside its curves and its map.

    ``numbers`` are those of the table by item, for the summary of a study; ``table`` has every
    row. Volumes are counted from the first one of the scan, which is 0.
    """
    rows = []
    for key, (title, text, level) in report.shown():
        item = report.items[key]
        rows.append({
            "key": key, "item": title, "shown": text, "value": _numbers(report, item) or None,
            "unit": item.unit, "limit": item.limit, "level": level,
            "rule": report.rule() if key == "dvars" else item.limit_origin,
            "sources": {name: common.SOURCES[name] for name in item.sources},
            "reason": item.reason, "notes": list(item.notes)})
    curves = report.curves
    return {
        "stage": report.stage, "made": report.made, "tr_s": report.tr, "volumes": report.volumes,
        "first_volumes_left_out": report.leave_out, "voxels": report.voxels,
        "voxels_of": "brain mask" if report.masked else "no brain mask: voxels with signal",
        "numbers": {row["key"]: row["value"] for row in rows if row["value"]}, "table": rows,
        "marked_volumes": {name: [int(curves["volume"][at]) for at in curves[name + "_marked"]]
                           for name in ("motion", "dvars")},
        "of_smoothed_series": ["DVARS", "tSNR"] if report.smoothed else [],
        "tsnr_percentiles": {"p%d" % q: v for q, v in report.tsnr_percentiles().items()},
        "tsnr_map_colors": report.window, "tsnr_map_colors_rule": COLOR_RULE,
        "notes": list(report.notes)}


def report_curves(report: QualityReport) -> Tuple[List[List[Any]], List[str]]:
    """(rows, columns) of the curves; ``marked`` names what marked a volume."""
    curves = report.curves
    marks = {name: set(curves[name + "_marked"]) for name in ("motion", "dvars")}

    def at(name: str, row: int) -> Any:
        return None if curves[name] is None else curves[name][row]

    return [[int(volume), at("motion", row), at("dvars", row),
             "+".join(name for name in marks if row in marks[name])]
            for row, volume in enumerate(curves["volume"])], ["volume", "fd_mm", "dvars", "marked"]


def _on_grid(data: np.ndarray, affine: np.ndarray, shape: Tuple[int, ...],
             target: np.ndarray) -> np.ndarray:
    """A series in the voxel order of ``target``: the viewer may show another space by now."""
    from .window_model import _regrid, _same_grid

    if _same_grid(data.shape[:3], affine, shape, target):
        return data
    return np.stack([_regrid(data[..., i], affine, shape, target)
                     for i in range(data.shape[3])], axis=3)


def _global_signal(made: Any, used: np.ndarray, stop: Any,
                   folder: Optional[str] = None) -> common.Item:
    """GCOR of a task scan, of the series that ``run_quality`` takes at rest. A series that is a
    mapped file is cleaned into a file of ``folder``, removed after use."""
    from . import analysis, clean, preprocess

    settings, columns = made.record["settings"], None
    if settings["regress_motion"]:
        columns = preprocess.motion_confounds(made.motion, settings["regress_motion"])
    cleaned = False
    try:
        model = clean.build_model(made.series.shape[3], settings["tr"], drift=1, motion=columns,
                                  leave_out=~made.censor)
        with analysis._cleaning(made.series, model, used, "none", folder, None, stop) as (data, _):
            cleaned = True
            item = common.global_signal(data, used, made.censor, cancel=stop)[0]
            del data  # before its file goes
    except ValueError as exc:  # too few volumes left
        if cleaned:  # not of the cleaning
            raise
        return common.Item("gcor", "GCOR", reason="not computed: %s" % exc)
    return item


def _marks(dvars: common.Item, made: Any) -> Tuple[Tuple[int, ...], str]:
    """(volumes DVARS marks, a note). When only the smoothed series was kept, the marks are those
    step 2 found before smoothing, as ``run_quality`` counts them."""
    own = () if dvars.value is None else tuple(dvars.value["marked"])
    if made is None or made.unsmoothed is not None or not made.record["settings"]["smooth_mm"]:
        return own, ""
    saved = made.record["modules"].get("dvars", {}).get("value")
    if isinstance(saved, Mapping) and isinstance(saved.get("marked"), list):
        return tuple(saved["marked"]), _SMOOTHED_MARKS
    return own, _SMOOTHED


def _pictures(series: np.ndarray, used: np.ndarray, keep: Optional[np.ndarray],
              stop: Any) -> Tuple[np.ndarray, np.ndarray]:
    """(mean over the volumes ``keep``, evenly picked voxels of ``used`` over time) for the PDF."""
    mean = np.empty(used.shape, dtype=np.float32)
    for x in range(used.shape[0]):
        if stop is not None and stop.is_set():
            raise common.Cancelled("mean image")
        block = np.asarray(series[x])
        mean[x] = (block if keep is None else block[..., keep]).mean(axis=-1, dtype=float)
    at = np.argwhere(used)
    at = at[np.unique(np.linspace(0, len(at) - 1, CARPET).round().astype(int))]
    return mean, np.asarray(series[at[:, 0], at[:, 1], at[:, 2]], dtype=np.float32)


def motion_signature(key: str, leave_out: int, reference: Any, shape: Sequence[int],
                     affine: np.ndarray) -> tuple:
    """What an estimate of the motion is of: scan, left-out volumes, reference and series."""
    return (key, int(leave_out), reference, tuple(int(n) for n in shape),
            tuple(np.round(np.asarray(affine, dtype=float), 5).ravel().tolist()))


def _step_two_motion(file: str, shape: Sequence[int], affine: np.ndarray, leave_out: int,
                     reference: Any) -> Optional[np.ndarray]:
    """The motion that a run of step 2 (its result ``file``) estimated from this series with
    fitting settings; None when there is none, also for motion from a file."""
    try:
        meta = kept_result(file).meta
        record = meta["record"]
        settings = record["settings"]
        if (record["motion_from"] != "realign" or settings["slice_times"] is not None
                or settings["motion_reference"] != reference
                or int(settings["leave_out"]) != leave_out
                or list(record["shape"]) != [int(n) for n in shape]
                or not np.allclose(meta["affine"], affine, atol=1e-5)):
            return None
        return np.asarray(record["motion"], dtype=float)
    except Exception:  # noqa: BLE001 - then it is estimated
        logger.debug("no motion of step 2", exc_info=True)
        return None


def _report(mode: str, stage: str, raw: Any, affine: np.ndarray, file: str, master: Any,
            s2a: np.ndarray, tr: float, leave_out: int, events: Any, settings: Any, progress: Any,
            stop: Any, response: Optional[Dict[str, Any]] = None,
            rare: Sequence[Tuple[str, str]] = (), motion_params: Optional[np.ndarray] = None,
            motion_why: str = "", radius_mm: Optional[float] = None,
            species: str = "") -> QualityReport:
    """The report of one stage; ``file`` is the result of step 2, not read before it. ``response``
    is the record of the one in ``settings`` (:meth:`brkraw_fmri.hrf.Preset.record`). ``rare``:
    the rare choices of steps 1 and 2, for the notes."""
    from . import analysis

    raw, made, notes = np.asarray(raw), None, []
    resting = mode == "rest"
    if stage == BEFORE:
        series = raw[..., leave_out:]
        used, how = voxels_used(SimpleNamespace(
            series=series, mean=series.mean(axis=3, dtype=float),
            censor=np.ones(series.shape[3], dtype=bool)), affine, master, s2a, stop)
        given: Dict[str, Any] = {"tr": tr, "leave_out": leave_out, "radius_mm": radius_mm}
        if motion_params is not None:  # of the motion only: no image is corrected
            given["motion_params"] = motion_params
            notes.append(_MOTION_ONLY)
    else:
        made, place = _read(read_preprocessed if mode == "task" else read_rest, file)
        raw, affine = _on_grid(raw, affine, made.series.shape[:3], place), place
        used, how = voxels_used(made, affine, master, s2a, stop)
        chosen = made.record["settings"]
        if mode == "task" and chosen["filter_kind"] in ("low", "band"):
            mode = "rest"  # the items of the scan are the same; those of the task need a model
            notes.append(_TASK_FILTER)
        if mode == "rest":
            made = _with_model(made, affine, used, bool(chosen["global_signal"]))
        out = int((~made.censor).sum())
        notes.append("Step 2 left out %d of %d volumes." % (out, made.censor.size))
        given = {}
    if mode == "task":
        given.update(events=events, task_settings=settings)
        notes.append("Response of the task items: %s." % (
            settings.response["name"] if response is None else response["Name"]))
    if rare:
        notes.append("; ".join("%s: %s" % one for one in rare) + ".")
    folder = None if made is None else os.path.dirname(file)  # of the files of step 2
    # the brain as the one region: its median tSNR
    found = analysis.run_quality(mode, raw, made, affine, used, labels=used.astype(np.int16),
                                 table={1: "brain"}, progress=progress, cancel=stop,
                                 species=species, brain_mask="master" in how, scratch=folder,
                                 **given)
    every = {item.key: item for block in found.blocks for item in block.items}
    if motion_why:
        every["motion_fd"].reason = motion_why
    if "gcor" not in every:
        every["gcor"] = (_global_signal(made, used, stop, folder) if made is not None
                         else common.Item("gcor", "GCOR", reason=_LATER))
    if resting and stage == AFTER:  # not for a task: the stimulus drives the correlations
        every["specificity"] = _specificity_item(None)
    marked, note = _marks(every["dvars"], made)
    if (motion_params if made is None else made.motion) is not None:
        notes.append(_radius_note(every["motion_fd_power"]))
    # the series that run_quality takes DVARS and tSNR of
    judged, keep, smoothed = raw[..., leave_out:], None, False
    if made is not None:
        judged = made.series if made.unsmoothed is None else made.unsmoothed
        keep = made.censor
        smoothed = made.unsmoothed is None and bool(made.record["settings"]["smooth_mm"])
        tr = float(made.record["settings"]["tr"])
    mean, carpet = _pictures(judged, used, keep, stop)
    return QualityReport(
        stage, {key: every[key] for key in [k for k, _title in _ROWS] + ["tsnr_map"]
                if key in every}, used, affine, "master" in how, marked, leave_out,
        raw.shape[3] - leave_out, tuple([note] if note else []) + tuple(notes), tr=float(tr),
        smoothed=smoothed, mean=mean, carpet=carpet,
        parameters=(None if motion_params is None else np.asarray(motion_params)) if made is None
        else None if made.motion is None else np.asarray(made.motion),
        made_with=dict({name: found.record[name] for name in ("settings", "task_settings")},
                       **{"response": response} if mode == "task" and response else {}))


def _radius_note(power: Any) -> str:
    """The line of a report on the head radius of the sum of Power, or why there is no sum."""
    if power.value is None:
        return "Sum of Power %s." % power.reason
    return "Sum of Power: %s." % power.notes[0]


class StepQuality:
    """Step 3: data quality (a part of :class:`brkraw_fmri.window_model.FmriModel`)."""

    def _init_qc(self) -> None:
        self._qc_run: Optional[tuple] = None  # (study, scan, stage) of the running report
        self._qc_layer: Optional[str] = None
        self._qc_drawn: Optional[tuple] = None
        self._qc_draw_error = ""

    # -- stage and report -------------------------------------------------------

    @staticmethod
    def _qc_holds(loaded: Any, key: str, stage: str) -> bool:
        """Whether the locks that a report of ``stage`` was made under are there."""
        status = loaded.steps.status(key, "preprocess")
        return status == LOCKED or (stage == BEFORE and status == OPEN)

    def _stage_of(self, loaded: Any, key: str) -> str:
        """The stage shown for a scan: the latest one, unless the user chose the original scan."""
        if not self._qc_holds(loaded, key, AFTER):
            return BEFORE
        return loaded.qc_chosen.get(key, AFTER)

    def qc_stage(self) -> str:
        """The stage a run judges now, "" when it cannot run yet."""
        return "" if self.qc_missing() else self._stage_of(self._loaded, self.key)

    def set_qc_stage(self, stage: str) -> None:
        """Judge the original scan (BEFORE) or the result of step 2 (AFTER), when there is one."""
        if self.key is None or stage not in (BEFORE, AFTER) or self._qc_run is not None:
            return
        if self._qc_holds(self._loaded, self.key, AFTER):
            self._loaded.qc_chosen[self.key] = stage
            self.message3 = ""
            self.changed()

    def qc_after_requires(self) -> str:
        """Why the preprocessed series cannot be judged, "" when it can."""
        if self.key is not None and self._qc_holds(self._loaded, self.key, AFTER):
            return ""
        return self.requires("four")

    def qc_missing(self) -> str:
        """The one line that says why the step cannot run yet, "" when it can."""
        return "Requires: scan" if self.key is None else (
            self.position_refusal() or self.step_line("preprocess"))

    def qc_report(self) -> Optional[QualityReport]:
        """The report of the shown scan at its present stage, None when there is none."""
        return None if self.key is None else self._in_force(
            self._loaded.quality.get((self.key, self.qc_stage())))

    def _qc_with_four(self, key: str, report: QualityReport) -> QualityReport:
        """A report of the shown study with what step 4 of its scan has made since."""
        return with_specificity(report, self._in_force(self._loaded.rest.get(key)))

    def qc_rows(self) -> List[Tuple[str, str, str]]:
        """The table of the shown report, [] without one."""
        report = self.qc_report()
        if report is None:
            return []
        report, rows = self._qc_with_four(self.key, report), []
        for key, (title, text, level) in report.shown():
            item = report.items[key]
            if key == "specificity" and item.value is not None:
                text = _specificity_text(item)
            elif text == _LATER:  # the record and the PDF hold the whole one
                text = (Say.SEE_AFTER if self._qc_holds(self._loaded, self.key, AFTER)
                        else Say.STEP_TWO)
            rows.append((title, text, level))
        return rows

    def qc_saved(self) -> Optional[SavedPictures]:
        """The pictures of an opened save at the present stage, None with a report."""
        if self.key is None or self.qc_report() is not None:
            return None
        return self._in_force(self._loaded.qc_saved.get((self.key, self.qc_stage())))

    def qc_shown(self) -> Any:
        """The report, or else the saved pictures; None without either."""
        return self.qc_report() or self.qc_saved()

    def qc_panel(self) -> bool:
        """Whether the results panel shows the pictures of the step."""
        return self.open_part == "qc" and self.qc_shown() is not None

    # -- the choice of the map ---------------------------------------------------

    def qc_map_options(self) -> List[Tuple[str, str]]:
        """(value, text) of "Map on the scan"; a save holds tSNR alone."""
        names = ("tsnr", "none") if self.qc_saved() is not None else tuple(MAPS)
        return [(name, MAPS[name][0]) for name in names]

    def qc_map_choice(self) -> str:
        # in another position it says what a window without results says
        chosen = "tsnr" if self.key is None or self.position_refusal() else (
            self._loaded.qc_map.get(self.key, "tsnr"))
        return chosen if chosen in dict(self.qc_map_options()) else "tsnr"

    def set_qc_map(self, choice: str) -> None:
        """Draw another map of the report that is there; it holds for the scan."""
        if (self.key is None or self.position_refusal()
                or choice not in dict(self.qc_map_options())):
            return
        self._loaded.qc_map[self.key] = choice
        self.changed()

    def _qc_state(self, key: str) -> str:
        """The state of the step for the lists. It is not that of the session, which knows no
        stage."""
        loaded = self._loaded
        if self._qc_run is not None and self._qc_run[:2] == (loaded, key):
            return RUNNING
        report = loaded.quality.get((key, self._stage_of(loaded, key)))
        return NOT_DONE if report is None else LOOK if report.look else DONE

    def _follow_qc_lock(self, loaded: Any) -> None:
        """Drop the reports, and the running one, whose stage a reset took away."""
        for key in list(loaded.qc_chosen):
            if not self._qc_holds(loaded, key, AFTER):
                del loaded.qc_chosen[key]
        for kept in (loaded.quality, loaded.qc_saved):
            for key, stage in list(kept):
                if not self._qc_holds(loaded, key, stage):
                    del kept[key, stage]
        run = self._qc_run
        if run is not None and run[0] is loaded and not self._qc_holds(*run):
            self._qc_run = None
            if self._step_job is not None:
                self._step_job.stop.set()

    # -- run ------------------------------------------------------------------

    def run_qc(self) -> None:
        """Make the report of the present stage in a thread; no other step changes."""
        self.message3 = self.qc_missing()
        if self.message3 or self.step_busy or self.hand is not None:
            if not self.message3:
                self.status = Say.WAIT
            self.on_change()
            return
        from . import space as space_of
        from . import steps

        loaded, key, session, mode = self._loaded, self.key, self.session, self.mode
        self.message3 = self._take("preprocess")  # a scan that is ready is taken as given
        if self.message3:
            self.on_change()
            return
        run = self._qc_run = (loaded, key, self.qc_stage())
        stage, position = run[2], loaded.position
        try:
            file, events, settings, response = "", None, None, None
            if stage == AFTER:
                file = session.step("preprocess")["files"][0]
            if mode == "task":
                events, settings = session.value("events"), replace(self._glm_settings(),
                                                                    contrasts=None)
                response = self._response().record()
                if stage == BEFORE:  # nothing of step 2 is in the model yet, motion neither
                    settings = replace(settings, global_signal=False)
            tr, leave_out = float(session.value("tr")), int(session.value("left_out") or 0)
            master, s2a = loaded.master, self._s2a(key)["matrix"]
            rare = self._choice_facts(key, stage == AFTER)
            radius, species = (self.fields()["radius_mm"] if stage == BEFORE else None,
                               self.species)
            self._close_derived()
            raw, affine = self._series(key)
            known, sign, reference, why = None, None, None, ""
            if stage == BEFORE:  # with the settings that step 2 uses by default
                reference = steps.PreprocessSettings(mode, tr).motion_reference
                shape = np.shape(raw)
                sign = motion_signature(key, leave_out, reference, shape, affine)
                known = loaded.motion_found.get(sign)
                if known is None and self._in_force(loaded.results.get(key)) is not None:
                    known = _step_two_motion(session.step("preprocess")["files"][0], shape,
                                             affine, leave_out, reference)
                    if known is not None:
                        loaded.motion_found[sign] = known
                if known is None and min(shape[:3]) < 2:
                    why = "not computed: a scan of one slice has no motion estimate"
            estimate = stage == BEFORE and known is None and not why
            if estimate:
                self._forget_moved(loaded)  # no second series is held
            space = self._space()
        except Exception as exc:  # noqa: BLE001 - said in plain words
            self._qc_run = None
            self._say2(loaded, key, _plain(exc, "The report was"), "message3")
            self.on_change()
            return
        if self._qc_run is not run:  # a reset while the series was read
            return

        order = self.motion_file_note() if stage == AFTER else ""
        ident, turn = (loaded.key, key), self._scan_turn
        from .window_model import _cache_root

        moved_file = os.path.join(_cache_root(), session.key, "moved-%s.nii" % uuid.uuid4().hex)

        found: Dict[str, Any] = {}

        def work(stop: threading.Event, report: Any) -> Optional[QualityReport]:
            from . import Cancelled

            params, reason, later = known, why, report
            try:
                if estimate:
                    def part(label: str, fraction: float) -> None:
                        report(label, 0.6 * fraction)

                    def later(label: str, fraction: float) -> None:
                        report(label, 0.6 + 0.4 * fraction)

                    try:
                        def wrote(label: str, fraction: float) -> None:
                            part(label, 0.2 * fraction)

                        def estimated(label: str, fraction: float) -> None:
                            part(label, 0.2 + 0.8 * fraction)

                        scan = self._scan_held(ident, turn, raw, affine, tr, wrote, stop)
                        moved = steps.realign_held_file(
                            scan.after(leave_out), moved_file, space_of.voxel_size(affine),
                            reference, progress=estimated, cancel=stop,
                            floating=True)  # step 2 may keep it as a result
                        found["moved"], params = moved, moved.params
                    except (Cancelled, common.Cancelled):
                        raise
                    except Exception as exc:  # noqa: BLE001 - the rest of the report is made
                        logger.warning("step 3, motion: %s", exc, exc_info=True)
                        reason = "not computed: the motion could not be estimated (%s)" % exc
                made = _report(mode, stage, raw, affine, file, master, s2a, tr, leave_out, events,
                               settings, later, stop, response, rare, params, reason, radius,
                               species)
                if order:
                    made.notes += ("Motion file %s." % order,)
                return made
            except (Cancelled, common.Cancelled):
                self._cache.remove(moved_file)
                return None
            except BaseException:
                self._cache.remove(moved_file)
                raise

        def done(result: Any, error: Optional[BaseException]) -> None:
            if self._qc_run is not run:
                self._cache.remove(moved_file)
                return
            self._qc_run = None
            moved, taken = found.get("moved"), False
            if moved is not None:
                loaded.motion_found[sign] = moved.params
                # the series of the shown scan only, of a step that ended well
                if (loaded is self._loaded and key == self.key and error is None
                        and result is not None):
                    loaded.moved = {"signature": sign, "space": space, "realigned": moved}
                    taken = True
            if not taken:
                self._cache.remove(moved_file)
            if error is not None:
                self._say2(loaded, key, _plain(error, "The report was"), "message3")
            elif result is not None:
                loaded.quality[key, stage] = loaded.made(result, position)
                loaded.qc_saved.pop((key, stage), None)
                self.changed()

        def canceled() -> None:
            self._cache.remove(moved_file)  # once the thread has ended
            if self._qc_run is run:
                self._qc_run = None

        text = "Estimating motion, then judging the data..." if estimate else "Judging the data..."
        if not self.task(text, work, done, canceled):
            canceled()

    # -- the map on the scan -----------------------------------------------------

    def _drop_qc_layer(self) -> None:
        lid, self._qc_layer, self._qc_drawn = self._qc_layer, None, None
        if lid is not None:
            try:
                self.api.layers.remove_overlay(lid)
            except Exception:  # noqa: BLE001 - gone with its image
                logger.debug("layer gone", exc_info=True)

    def _follow_qc(self) -> None:
        """The chosen map on the shown scan while the step is open: drawn anew, or removed."""
        from .window_model import _regrid

        self._qc_draw_error = ""
        report = self.qc_shown() if self.qc_panel() and self.hand is None else None
        choice = "none" if report is None else self.qc_map_choice()
        found = None if report is None else report.map_of(choice)
        if found is None or (self._qc_drawn is not None and self._qc_drawn[0] is not report):
            self._drop_qc_layer()
        if found is None or self._reading:
            return
        try:
            # another scan, or an image the window did not show: nothing of this scan on it
            if self._four_elsewhere():
                self._drop_qc_layer()
                return
            if self._not_yet(self.key):  # the next event of the viewer draws
                return
            shape, affine, shown = self._four_grid(report)
            self._told("tsnr map", "")
            signature = (report, choice, shape, affine.tobytes(), shown.tobytes())
            if signature == self._qc_drawn and self._qc_layer in [
                    str(layer.id) for layer in self.api.layers.list_layers()]:
                return
            self._drop_qc_layer()
            self._qc_drawn = signature
            self._qc_layer = self._in_force(
                report, self.api.layers.add_overlay,
                _regrid(found[0], report.affine, shape, affine), shown,
                name="%s %s" % (MAPS[choice][1], report.stage), kind="image",
                cmap="hot", window=found[1], alpha=1.0, interpolation="nearest")
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 3: %s", exc, exc_info=True)
            self._drop_qc_layer()
            self._qc_draw_error = self._told("tsnr map", said(
                "The map cannot be placed on this scan: %s.", exc))

    # -- the motion in the plot window of the viewer -------------------------------

    def can_plot_motion(self) -> bool:
        """Whether the shown report has the parameters of the motion."""
        report = self.qc_report()
        return report is not None and report.parameters is not None

    def plot_motion(self) -> None:
        """The six parameters in the plot window of the viewer, over the volumes of the scan."""
        if not self.can_plot_motion():
            return
        report, self.message3 = self.qc_report(), ""
        show = getattr(getattr(self.api, "plots", None), "show", None)
        if not callable(show):
            self.message3 = "Requires: a viewer with a plot window"
            self.on_change()
            return
        found = report.curves["parameters"]
        labels = found["translation_labels"] + found["rotation_labels"]
        values = np.concatenate([found["translations"], found["rotations"]], axis=1)
        try:
            self._in_force(report, show, "Motion parameters",
                           [float(v) for v in report.curves["volume"]],
                           [{"value": i, "name": label, "color": MOTION_COLORS[i],
                             "mean": [float(v) for v in values[:, i]], "sem": None}
                            for i, label in enumerate(labels)],
                           window="motion", x_label="volume of the scan", y_label="mm / deg")
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 3: %s", exc, exc_info=True)
            self.message3 = said("The motion could not be shown: %s", exc)
        self.on_change()

    # -- what is shown --------------------------------------------------------

    def qc_head(self) -> str:
        """The stage of the report or the saved pictures, "" when there is none."""
        if self.qc_report() is not None:
            return "Report %s" % self.qc_stage()
        return "" if self.qc_saved() is None else "Saved pictures %s" % self.qc_stage()

    def qc_lines(self) -> str:
        """What the step says under its table: voxels, the map, errors. The rule of DVARS and the
        whole notes are in the PDF and the record of the report."""
        report, lines = self.qc_report(), []
        shown = self.qc_shown()
        choice = self.qc_map_choice()
        drawn = None if shown is None else shown.map_of(choice)
        if report is None and drawn is not None:
            lines.append(Say.COLORS % ((MAPS[choice][1],) + drawn[1]))
        if report is not None:
            lines = self._four_head(report, "")
            if drawn is not None:
                lines.append(Say.COLORS % ((MAPS[choice][1],) + drawn[1]))
            found = report.motion_ranges()
            for what, some in (("Translation", found[:3]), ("Rotation", found[3:])):
                if some:
                    lines.append("%s (%s): %s" % (what, some[0][1], ", ".join(
                        "%s %.2g to %.2g" % (name, low, high) for name, _u, low, high in some)))
            lines += [_SHOWN.get(note, note) for note in report.notes]
        return "\n".join(t for t in lines + [shown and self._qc_draw_error, self.message3] if t)
