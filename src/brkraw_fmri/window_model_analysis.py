"""Step 4 of the fMRI window for a task: the GLM. No Tk here.

:class:`FourShared` is what the GLM and the resting state (:mod:`brkraw_fmri.window_model_rest`) have
in common: the run, the one map in the viewer and the crosshair. :class:`StepFour` is the GLM. Both
are parts of :class:`brkraw_fmri.window_model.FmriModel`. They are the slots "glm" and "rest" of
:mod:`brkraw_fmri.window_lock`: a run locks its step, and the result is there as long as the lock
holds it (``FmriModel._follow_lock`` drops it). Every comparison is computed by one run, so
which one is shown, and as what map, can be chosen while the step is locked.
Voxels go between the grid of a result and that of the viewer by their place in subject_ras.
The curves of the GLM are of one place: a voxel, a cluster, a region of the atlas, the part of a
cluster in a region, or a ROI of the viewer. The series is the mean over its voxels, as
:mod:`brkraw_fmri.analysis` makes it.
"""
from __future__ import annotations

import colorsys
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# -- the texts of the window ------------------------------------------------------------

class Say:
    """The short texts of the window, each here once. The method behind a number is in the saved
    record or the PDF; the whole reason of a refusal goes to the Log of the viewer (:func:`short`).
    """

    VIEW_ONLY = "View only: open in another window"
    STUDY_EMPTY = "Mask and atlas: empty"
    ALIGN_AGAIN = "Requires: alignment (step 1)"
    OPEN_AGAIN = "%s: open again"
    TOO_NARROW = "Window too narrow for the results"
    ONSETS = "Onsets: seconds from the first stored volume"
    ONSET_WRONG = "Onset: a number, duration: 0 or more"
    NOT_FOR_EPI = "SORDINO model: use the anatomy"
    THIS_SCAN = "Requires: this scan in the viewer"
    ANOTHER_SCAN = "Another scan is shown: choose this scan"
    LABEL_TABLE = "Label table: columns index, name"
    MOTION_COLUMNS = "Motion file: 6 numbers per row"
    MOTION_RADIANS = "Motion file: rotations in radians"
    MOTION_ROWS = "Motion file: %d rows, scan: %d volumes"
    MOTION_FORM = "One row per volume: tx ty tz (mm), rx ry rz (rad)"
    POSITION = "Position changed: %s, results: %s"
    POSITION_CHANGE = "Change: Orientation panel of the viewer"
    POSITION_HEADER = "Position: from the header"
    ATLAS_IN_USE = 'Atlas in use by another scan: reset "%s" first'
    NO_TMPL = "Requires: brkraw-tmpl"
    NO_NISEG = "Requires: niseg"
    RESTART_NISEG = "Restart the viewer to use niseg"
    NO_MODEL = "Requires: niseg model"
    NO_TEMPLATE = "No template: choose a file or a layer"
    MASK_SIZE = "Mask: %s mm3, check its size"
    TYPE_TR = "Type the volume TR: NPro or PVM_RepetitionTime is missing"
    ATLAS_GRID = "Atlas on another grid: align it (Automatic or By hand)"
    ATLAS_ORDER = "Atlas file: left and right not clear, convert it with brkraw"
    MASK_GRID = "Mask on another grid: choose another mask"
    NEWER_VIEWER = "Requires: newer brkraw-viewer"
    NOT_PLACED = "Mask and atlas do not fit this scan"
    PREVIEW_AGAIN = "Position changed: open the preview again"
    LIST_CANCELED = "List canceled: open the step again"
    LEAVE_OUT = "Leave out: 0 to %d"
    SLICE_TIMING = "Slice timing: direction not known"
    FEW_VOLUMES = "%d volumes left, needed: %d"
    MOTION_REFERENCE = "Motion reference: 0 to %d"
    ATLAS_CHANGED = "Atlas changed: choose the labels again"
    LABEL_SMALL = "%s: %d voxels, needed: %d"
    NOT_A_TEST = "Not a test"
    NO_SIGNAL = "No voxel with signal"
    NOT_READABLE = "Result not readable: run step 2 again"
    SMALLEST_WRONG = "Smallest cluster: 1 or more"
    SIMULATIONS_WRONG = "Simulations: a whole number of 1 or more"
    P_WRONG = "p: above 0, below 1"
    NO_CLUSTER = "No cluster here"
    SMALLEST = "Smallest cluster: %d voxels"
    BY_HAND = " (by hand)"
    REPORT = "Requires: report (step 3)"
    STEP_TWO = "Requires: step 2"
    SEE_AFTER = "See: preprocessed"
    STEP_ONE = "Requires: step 1 (changed)"
    CANCELED = "Canceled"
    NO_PDF = "PDF not written: %s"
    CONFIG = "Config not readable: usual pages"
    NOT_OPENED = "Not opened: %s"
    SAVED_ALREADY = "Saved already: choose another folder"
    TSNR = "tSNR %s"
    FILTER = "filter None or High-pass (step 2)"
    SMOOTHED = "smoothed"
    COLORS = "%s %.3g to %.3g"
    PAIR = "%s, %s: r %s, without global signal %s"
    REGIONS = "%d of %d regions"
    RADIUS_WRONG = "Radius: 0 mm or more"
    REGION_TWICE = "Region chosen twice"
    MARKED = "Orange: marked volumes"
    MOTION = "FD (mean voxel displacement, mm)"
    WAIT = "Wait for the running work, or press Cancel"
    AVERAGED = "Averaged block: p is no test over the whole run"
    NOT_SAVED = "%s: not in this save, run the GLM again"
    MAP_OFF = "No map on the scan: choose one"
    NO_REGION = "In no region: %d voxels"
    CENTROID_OUT = "Centroid is outside its cluster"


class Short(str):
    """A text of the window that stands alone; ``full`` is the whole one for the Log of the viewer,
    "" when there is no more to say."""

    full = ""


def short(text: str, full: str = "") -> Short:
    made = Short(text)
    made.full = full
    return made


def whole(text: Any) -> str:
    """All that a text says: for the Log and for the records."""
    return getattr(text, "full", "") or str(text)


def reason(why: Any) -> str:
    """The text of an error or a text; a :class:`Short` stays one."""
    if isinstance(why, BaseException) and why.args and isinstance(why.args[0], Short):
        return why.args[0]
    return why if isinstance(why, str) else str(why)


def said(form: str, why: Any) -> str:
    """``form`` % ``why`` (an error or a text). A :class:`Short` is shown without ``form``, which is
    in its full text."""
    why = reason(why)
    end = "." if form.endswith("%s.") else ""  # never two periods

    def made(text: str) -> str:
        return form % (text.rstrip(".") if end else text)

    if isinstance(why, Short):
        return short(str(why), made(why.full) if why.full else "")
    return made(why)


def joined(*texts: str) -> str:
    """The texts that are not empty, one per line; a :class:`Short` when one of them is."""
    there = [text for text in texts if text]
    shown = "\n".join(there)
    if any(whole(text) != text for text in there):
        return short(shown, "\n".join(whole(text) for text in there))
    return shown


class Told:
    """An attribute of the model that holds a line of the window: when it is set, the whole text
    behind a :class:`Short` goes to the Log (``FourShared._told``)."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, model: Any, owner: Optional[type] = None) -> Any:
        return self if model is None else model.__dict__.get(self.name, "")

    def __set__(self, model: Any, value: str) -> None:
        model.__dict__[self.name] = value
        model._told(self.name, value)


__all__ = ["Say", "Short", "short", "whole", "reason", "said", "joined", "Told", "FourShared", "StepFour", "GlmResult", "KeptPlace", "signal_voxels", "voxels_used",
           "read_preprocessed", "preprocessed", "comparisons", "place_curves", "roi_voxels",
           "atlas_regions", "curve_colors", "whole_colors", "curve_parts", "curve_looks", "draw_curves",
           "shown_clusters", "shown_map", "cluster_rows", "cluster_texts", "cluster_regions", "applied_response",
           "sorted_clusters", "cluster_names", "cluster_colors", "CLUSTERS_BY", "GOTO", "SORT_COLUMNS",
           "smallest_text", "run_title", "map_name", "map_look", "MAPS", "MAP_COLORS", "WHOLE_MODEL",
           "NOT_A_TEST", "SIGNAL_RULE", "SESSION_STEP", "PLACE_COLUMNS"]

#: What the clusters are: (value, text).
CLUSTERS_BY = (("voxels", "Connected voxels"), ("region", "By atlas region"))
#: Where a click on a row of the table goes: (value, text).
GOTO = (("peak", "Peak"), ("centroid", "Centroid"))
#: The columns of :func:`cluster_rows` that the table can be sorted by.
SORT_COLUMNS = ("name", "size", "volume", "peak", "at", "p_fwe")
#: How the voxels are found when there is no brain mask.
SIGNAL_RULE = ("voxels with signal: the mean image over time, smoothed with a Gaussian (FWHM twice the "
               "smallest voxel edge), above its Otsu threshold (256 bins); the largest part "
               "connected over faces, edges and corners; holes filled")
#: What a map can show: (value, text).
MAPS = (("z", "z"), ("percent", "% change"), ("log10p", "-log10 p"), ("r2", "R2"),
        ("residual_sd", "residual SD"))
#: The maps of the whole model: the same for every comparison, in all voxels used.
WHOLE_MODEL = ("r2", "residual_sd")
#: The color maps of the values above 0 and, by their size, of those below.
MAP_COLORS = ("autumn", "winter")
#: The same for maps that are shown at the same time, by the number a map has as long as it is
#: shown, and how the colors of the values below 0 are called.
_PAIRS = ((MAP_COLORS, "blue to green"), (("spring", "blues-w"), "white to dark blue"),
          (("summer", "cool"), "cyan to magenta"), (("copper", "bone"), "black to white"),
          (("reds-w", "purples-w"), "white to purple"))
#: The colors of the maps that have no value below 0; -log10 p has more, as it can be shown for
#: several comparisons.
_ONE_WAY = {"log10p": ("hot", "inferno", "greens-w", "hot-w", "cividis"), "r2": ("viridis",),
            "residual_sd": ("magma",)}
_CURVE_PAUSE = 0.2  # s the crosshair rests before its curves are made
#: What the curves can be of.
_PLACES = (("voxel", "Voxel"), ("cluster", "Cluster"), ("region", "Atlas region"),
           ("part", "Cluster in region"), ("roi", "ROI"))
_IMAGE_VOXELS = 20_000  # voxels whose event average is made at once, for the 4D images
#: (kind, name of its image in the viewer before the condition)
_AVERAGES = (("mean", "Event average, "), ("sem", "SEM of the event average, "))
AVERAGE_HELP = ("Each image is made voxel by voxel. Its mean over a region can differ\n"
                "from the curve of the region, which shows the percent change of the\n"
                "region's mean series.")
_NOT_AVERAGED = "The event average could not be shown: %s"
_AT_ONCE = 250_000  # values (voxels times volumes) whose curves are made without a thread
#: How the two plots can show the events.
EVENT_MARKS = (("bands", "Bands"), ("lines", "Lines"), ("none", "None"))
#: plot -> how it shows them unless chosen otherwise: as before there was a choice.
MARK_DEFAULTS = {"average": "bands", "run": "none"}
NOT_A_TEST = "The cluster was chosen by the same data as its curve: shown, not a test."
#: The columns of the table of a kept place; time in s, the curves in percent of the baseline. That
#: of a cluster has one more, "note": how its voxels were chosen.
PLACE_COLUMNS = ("place", "voxels", "condition", "time", "mean", "sem", "events", "fitted")
GRAY = "#8a8a8a"  # with one condition; with several, both curves have the color of theirs
MEASURED = {"linewidth": 0.9, "alpha": 0.6}  # measured, in both plots
FITTED = {"linewidth": 1.8}  # fitted
_COLORS = ("#d95f1e", "#2a78d6", "#14a514", "#8e44ad", "#b8860b", "#008b8b")
#: The step of the session that records a run of step 4, by the slot of the lock.
SESSION_STEP = {"glm": "glm", "rest": "seed"}


@dataclass(eq=False)
class KeptPlace:
    """The curves of a place that go with "Save": the rows of a table by :data:`PLACE_COLUMNS`."""

    place: str
    voxels: int
    of: str  # the id of its voxels: the same place again is known by it
    id: str  # of all that is in it
    rows: List[List[Any]]
    # its voxels as flat indices on the grid of the result; None: a save that does not tell
    at: Optional[np.ndarray] = None


@dataclass(eq=False)
class GlmResult:
    """A :class:`brkraw_fmri.analysis.TaskResult` with its grid."""

    result: Any
    affine: np.ndarray  # voxel of the result -> subject_ras
    masked: bool  # the brain mask of step 1 was used
    position: Any = ""  # it was computed in (set when it is stored)
    # of atlas_regions; None: not looked at yet
    regions: Optional[Tuple[Optional[np.ndarray], Dict[int, str], str]] = None
    places: Tuple[KeptPlace, ...] = ()  # kept with "Keep"

    @property
    def mask(self) -> np.ndarray:
        return self.result.mask

    @property
    def voxels(self) -> int:
        return int(self.mask.sum())

    @property
    def warnings(self) -> Tuple[str, ...]:
        return tuple(self.result.model.warnings)


def _otsu(values: np.ndarray) -> float:
    """The threshold with the largest variance between the two classes; the middle of equal ones."""
    counts, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2.0
    below = np.cumsum(counts)[:-1].astype(float)
    above = values.size - below
    total = np.cumsum(counts * centers)
    low = total[:-1] / np.maximum(below, 1.0)
    high = (total[-1] - total[:-1]) / np.maximum(above, 1.0)
    between = below * above * (high - low) ** 2
    best = np.flatnonzero(between >= between.max() * (1.0 - 1e-9))
    return float(edges[1:-1][best].mean())


def signal_voxels(mean: np.ndarray, affine: np.ndarray) -> Tuple[np.ndarray, float]:
    """(voxels, threshold) of a 3D mean image by :data:`SIGNAL_RULE`; ValueError without signal."""
    from . import clusters, preprocess, space

    voxel = space.voxel_size(affine)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    smooth = preprocess.smooth(mean, 2.0 * float(min(voxel)), voxel)
    if not np.ptp(smooth) > 0:
        raise ValueError(short(Say.NO_SIGNAL, "the mean image has the same value everywhere, so no "
                                              "voxel has signal"))
    threshold = _otsu(smooth.ravel())
    parts, _n = clusters.connected_components(smooth > threshold)
    found = parts == 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
    # what is not found and does not reach the border of the image is a hole
    empty, n = clusters.connected_components(~found, 6)
    open_ = np.zeros(n + 1, dtype=bool)
    for axis, size in enumerate(empty.shape):
        if size > 1:
            open_[np.unique(np.take(empty, (0, -1), axis=axis))] = True
    open_[0] = True  # the voxels found themselves
    return found | ~open_[empty], threshold


def voxels_used(made: Any, affine: np.ndarray, master: Any, s2a: np.ndarray,
                stop: Any = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """(voxels an analysis uses, where they come from): the brain mask, else those with signal."""
    from . import steps

    if master is None:
        used, threshold = signal_voxels(made.mean, affine)
        how: Dict[str, Any] = {"from": SIGNAL_RULE, "threshold": threshold}
    else:
        used = steps.place_mask(master.mask, master.affine, made.series.shape[:3], affine,
                                scan_to_anatomy=s2a, cancel=stop).mask > 0
        how = {"from": "brain mask of step 1", "master": master.id}
    used &= np.isfinite(made.series[..., made.censor]).all(axis=3)
    if not used.any():
        raise ValueError("no voxel is left to use")
    return used, dict(how, voxels=int(used.sum()))


def read_preprocessed(path: str) -> Tuple[Any, np.ndarray]:
    """(result of step 2 as :func:`brkraw_fmri.analysis.run_task` takes it, affine in subject_ras).

    The file holds the series before cleaning (task mode); no task analysis reads ``cleaned``.
    """
    from .viewer import FmriController

    return preprocessed(*FmriController._cache_read(Path(path)))


def preprocessed(series: np.ndarray, meta: Dict[str, Any]) -> Tuple[Any, np.ndarray]:
    """(result of step 2, affine in subject_ras) of a series and what was kept with its file."""
    from . import steps

    record = meta["record"]
    censor = np.ones(series.shape[3], dtype=bool)
    censor[np.asarray(record["censor_left_out"], dtype=int)] = False
    motion = record["motion"]
    return steps.PreprocessResult(
        series=series, cleaned=series, censor=censor,
        motion=None if motion is None else np.asarray(motion, dtype=float), fd=None, fd_power=None,
        dvars=None, model=None, dof_left=record["dof_left"], n_used=int(censor.sum()),
        mean=series[..., censor].mean(axis=3, dtype=float), warnings=tuple(record["warnings"]),
        record=record), np.asarray(meta["affine"], dtype=float)


def comparisons(events: Any) -> Dict[str, Dict[str, float]]:
    """name -> weights: each condition against rest, then every pair of conditions."""
    from . import analysis

    names = sorted({row["trial_type"] for row in analysis._events(events)})
    found = [("%s > rest" % a, {a: 1.0}) for a in names]
    found += [("%s > %s" % (a, b), {a: 1.0, b: -1.0})
              for i, a in enumerate(names) for b in names[i + 1:]]
    out: Dict[str, Dict[str, float]] = {}
    for name, weights in found:
        while name in out:  # a condition may be called "rest"
            name += " (condition)"
        out[name] = weights
    return out


def atlas_regions(labels: np.ndarray, labels_affine: np.ndarray, names: Dict[int, str],
                  atlas_to_anatomy: np.ndarray, scan_to_anatomy: np.ndarray, used: np.ndarray,
                  affine: np.ndarray, stop: Any = None
                  ) -> Tuple[Optional[np.ndarray], Dict[int, str], str]:
    """(the atlas on the voxels ``used`` of a result, 0 elsewhere; the names of the regions there;
    why there are none)."""
    from . import steps

    try:
        placed = steps.place_atlas(labels, labels_affine, used.shape, affine,
                                   atlas_to_anatomy=atlas_to_anatomy,
                                   scan_to_anatomy=scan_to_anatomy, mask=used, table=names,
                                   cancel=stop).labels
    except ValueError as exc:  # the GLM needs no atlas
        logger.warning("step 4: %s", exc, exc_info=True)
        return None, {}, "The atlas is not on this scan: %s" % exc
    found = np.where(used, placed, 0)
    return found, {int(n): names.get(int(n), "label %d" % n) for n in np.unique(found) if n > 0}, ""


def roi_voxels(roi: Dict[str, Any], shape: Sequence[int]) -> np.ndarray:
    """The voxels of a ROI of ``viewer_api.rois.list()`` on the grid ``shape`` the viewer shows.

    ValueError when they are not as many as the viewer counts: then it was drawn on another grid.
    An entry of the list names neither its scan nor its grid, so equal numbers prove nothing. A ROI
    of another image is kept out before: the caller asks only while the viewer shows this scan, and
    the viewer lists only the ROIs of the grid it shows (matrix and position in the scanner). One
    drawn on another scan of that very grid is listed: it marks the same place.
    """
    axis, index, half = int(roi["axis"]), int(roi["index"]), int(roi.get("thickness", 1)) // 2
    a, b, c, d = (float(v) for v in roi["geometry"])
    u, v = np.indices([n for k, n in enumerate(shape) if k != axis])
    if roi["shape"] == "rect":  # the bounds belong to it
        flat = (u >= min(a, b)) & (u <= max(a, b)) & (v >= min(c, d)) & (v <= max(c, d))
    elif roi["shape"] == "ellipse":
        flat = ((u - a) / c) ** 2 + ((v - b) / d) ** 2 <= 1.0
    else:
        raise ValueError("a ROI of the shape %s is not known here" % roi["shape"])
    out = np.zeros(tuple(shape), dtype=bool)
    if 0 <= index < shape[axis]:
        np.moveaxis(out, axis, 0)[max(0, index - half):index + half + 1] = flat
    if int(out.sum()) != int(roi["n"]):
        raise ValueError("it was drawn on another image than this scan")
    return out


def place_curves(result: Any, where: Any) -> Dict[str, Any]:
    """The curves of ``where`` (a voxel or a mask), of the mean series of its voxels.

    "fit": the run, measured and fitted. "around": the average around the events. "model": the
    fitted curve of the run taken through the same average, so that motion, drift and global signal
    go out of it as out of the measured one, and events, windows and baseline are the same; None
    when it cannot be made. "turn": the condition each volume belongs to, "" for none: that of the
    last event before it, as long as the window of the average.
    """
    from . import analysis

    def one(series: np.ndarray) -> Any:
        return replace(result, series=series[None, None, None], labels=None,
                       mask=np.ones((1, 1, 1), dtype=bool))

    voxels = analysis._where(where, result.mask.shape, None)
    mean = one(analysis._voxels(result.series, voxels, result.keep, "where"))
    fit, around = (make(mean, (0, 0, 0)) for make in (analysis.fit_curve, analysis.event_curves))
    if result.settings.averaged:
        return _block_curves(fit, around)
    fitted = fit.record["mean"] * (1.0 + fit.fitted / 100.0)
    model = None
    if np.isfinite(fitted[result.keep]).all():
        model = analysis.event_curves(one(fitted), (0, 0, 0))
    turn = np.full(result.keep.size, "", dtype=object)
    at = np.arange(turn.size) * result.tr
    rows = analysis._peri_events(result.model, result.tr, result.reference)[0]
    for row in sorted(rows, key=lambda r: r["onset"]):
        turn[at >= row["onset"]] = ""
        turn[(at >= row["onset"]) & (at <= row["onset"] + around.time[-1])] = row["trial_type"]
    return {"fit": fit, "around": around, "model": model, "turn": turn}


def _block_curves(fit: Any, around: Any) -> Dict[str, Any]:
    """:func:`place_curves` of a GLM on the averaged block: "fit" is the averaged blocks, one after
    another, and "model" what was fitted to each of them. "run" is the title of the blocks."""
    from . import analysis

    turn = np.full(fit.time.size, "", dtype=object)
    conditions = {name: dict(curve) for name, curve in around.conditions.items()}
    for block in fit.record["blocks"]:
        here = slice(block["first"], block["first"] + block["volumes"])
        turn[here] = block["condition"]
        conditions[block["condition"]]["mean"] = fit.fitted[here]
    return {"fit": fit, "around": around, "turn": turn,
            "model": analysis.EventCurves(around.time, conditions, "percent", fit.record),
            "run": "Averaged block" + "s, one after another" * (len(fit.record["blocks"]) > 1)}


def average_condition(chosen: str, options: Sequence[Tuple[str, str]]) -> str:
    """Use the first available condition if the choice is empty or gone."""
    if not options:
        return ""
    return chosen if chosen in dict(options) else options[0][0]


def average_images(result: Any, names: Optional[Sequence[str]] = None,
                   kinds: Sequence[str] = ("mean", "sem"),
                   progress: Optional[Callable[[str, float], None]] = None,
                   stop: Optional[threading.Event] = None) -> Dict[str, Any]:
    """The average around the events as 4D images on the grid of the GLM ``result``: at every
    voxel used, the curve that :func:`place_curves` makes of it (same events, time points, left-out
    volumes and unit). "time": s from the event, one step of the volume TR apart. "tr": that step.
    "images": condition -> {"used" (events), "mean", "sem"}; only the ``kinds`` asked for, "sem"
    only with more than one event. 0 outside the voxels used, NaN where the curve has no value.

    ``names``: the conditions wanted, None: all; one without a whole window has no image.
    ValueError when none has one. The voxels are worked in parts, so the series is not copied."""
    from . import Cancelled, analysis, epochs

    s, model, keep, mask = result.settings, result.model, result.keep, result.mask
    rows = analysis._peri_events(model, result.tr, result.reference)[0]
    present = {str(row["trial_type"]) for row in rows}
    wanted = [n for n in (sorted(model.counts) if names is None else names) if n in present]
    first = analysis._first_point(result.record)
    at = np.flatnonzero(mask)
    images: Dict[str, Dict[str, Any]] = {}
    time: Optional[np.ndarray] = None
    for start in range(0, at.size, _IMAGE_VOXELS):
        if not wanted:
            break
        if stop is not None and stop.is_set():
            raise Cancelled("event average")
        if progress is not None:
            progress("event average", start / at.size)
        here = np.unravel_index(at[start:start + _IMAGE_VOXELS], mask.shape)
        values = np.array(result.series[here], dtype=float)
        ok = np.isfinite(values[:, keep]).all(axis=1)
        if not ok.any():
            continue
        count = int(ok.sum())
        clean = analysis._cleaned(values[ok][:, None, None], keep,
                                  np.ones((count, 1, 1), dtype=bool), model)
        try:
            found = epochs.peri_event(clean, result.tr, rows, s.pre, s.post, baseline=s.unit,
                                      censored=~keep, offset=first, conditions=wanted)
        except ValueError as exc:  # the windows are the same for every part
            if not str(exc).startswith("no event left"):
                raise
            break
        time = found.time
        filled = tuple(axis[ok] for axis in here)
        for name, entry in found.conditions.items():
            if not entry.n_events:
                continue
            image = images.setdefault(name, {"used": entry.n_events})
            for kind in kinds:
                if kind == "sem" and entry.n_events < 2:
                    continue
                if kind not in image:
                    image[kind] = np.zeros(mask.shape + (time.size,), dtype=np.float32)
                    image[kind][mask] = np.nan
                image[kind][filled] = np.asarray(getattr(entry, kind))[:, 0, 0]
    if not images:
        raise ValueError("no event has a whole window")
    return {"time": time, "tr": float(result.tr), "images": images}


def run_title(data: Dict[str, Any]) -> str:
    """The title of the second plot of the curves."""
    return data.get("run", "Whole run")


def curve_colors(conditions: Sequence[str]) -> Dict[str, Tuple[str, str]]:
    """condition -> (color of the measured, color of the fitted curve), the same in both plots.

    No two conditions share one: more than there are in ``_COLORS`` get evenly spaced hues."""
    if len(conditions) == 1:
        return {conditions[0]: (GRAY, _COLORS[0])}
    colors: Sequence[str] = _COLORS
    if len(conditions) > len(_COLORS):
        colors = ["#%02x%02x%02x" % tuple(
            round(255 * part) for part in colorsys.hls_to_rgb(n / len(conditions), 0.42, 0.8))
            for n in range(len(conditions))]
    return {name: (color, color) for name, color in zip(conditions, colors)}


def whole_colors(colors: Dict[str, Tuple[str, str]]) -> Tuple[str, str]:
    """(measured, fitted) of the whole run beside the :func:`curve_colors` of the conditions."""
    return next(iter(colors.values())) if len(colors) == 1 else (GRAY, "#444444")


def curve_parts(data: Dict[str, Any]) -> Tuple[set, List[tuple], List[tuple]]:
    """What the two plots show: the durations of the events; the lines (0 for the average or 1 for
    the whole run, x, y, look); the areas of the SEM in the average (x, low, high, look)."""
    around, model, fit = data["around"], data["model"], data["fit"]
    lines: List[tuple] = []
    bands: List[tuple] = []
    colors = curve_colors(sorted(around.conditions))
    several = len(colors) > 1
    for name, (measured, fitted) in colors.items():
        curve = around.conditions[name]
        lines.append((0, around.time, curve["mean"], dict(
            MEASURED, color=measured,
            label="%s measured" % name if several else "measured")))
        if curve["used"] > 1:
            bands.append((around.time, curve["mean"] - curve["sem"], curve["mean"] + curve["sem"],
                          {"color": measured, "alpha": 0.2, "linewidth": 0}))
        if model is not None:
            lines.append((0, around.time, model.conditions[name]["mean"],
                          dict(FITTED, color=fitted,
                               label="%s fitted" % name if several else "fitted")))
    whole = whole_colors(colors)
    lines += [(1, fit.time, fit.series, dict(MEASURED, color=whole[0], label="measured")),
              (1, fit.time, fit.fitted, dict(FITTED, color=whole[1], label="fitted"))]
    for name, pair in colors.items() if several else ():
        own = data["turn"] == name  # the volumes of its events
        for values, color, look in zip((fit.series, fit.fitted), pair, (MEASURED, FITTED)):
            lines.append((1, fit.time, np.where(own, values, np.nan), dict(look, color=color)))
    return {event["duration"] for event in data["kept"].result.model.events}, lines, bands


def marks_of(chosen: Any) -> Dict[str, str]:
    """The :data:`MARK_DEFAULTS` with what of ``chosen`` is a way of :data:`EVENT_MARKS`."""
    out = dict(MARK_DEFAULTS)
    if isinstance(chosen, dict):
        out.update({plot: way for plot, way in chosen.items()
                    if plot in out and way in dict(EVENT_MARKS)})
    return out


def event_marks(data: Dict[str, Any]) -> List[tuple]:
    """The events in the two plots, as ``data["marks"]`` chooses: (0 for the average or 1 for the
    whole run, start, end or None for a line, look), in the time of the plot.

    The average has time 0 at the start of each event; it is shaded only when all events are
    equally long."""
    chosen = marks_of(data.get("marks"))
    events = data["kept"].result.model.events
    time = data["fit"].time
    colors = curve_colors(sorted(data["around"].conditions))
    out: List[tuple] = []

    def line(plot: int, at: float, color: str) -> None:
        out.append((plot, at, None, {"color": color, "linestyle": "--", "linewidth": 0.8,
                                     "alpha": 0.6, "zorder": 1.5}))

    def band(plot: int, start: float, end: float, color: str, alpha: float) -> None:
        out.append((plot, start, end, {"color": color, "alpha": alpha, "linewidth": 0}))

    durations = {event["duration"] for event in events}
    if chosen["average"] == "bands" and len(durations) == 1 and max(durations) > 0:
        band(0, 0.0, max(durations), "#000000", 0.08)
    elif chosen["average"] == "lines" and durations:
        line(0, 0.0, "#000000")
    if chosen["run"] == "none":
        return out
    blocks = data["fit"].record.get("blocks")
    if blocks:  # the averaged blocks: one event in each, where the average has its time 0
        zero = -float(data["around"].time[0])
        shown = [(float(time[b["first"]]) + zero, b["duration_s"], b["condition"]) for b in blocks]
    else:
        shown = [(e["onset"], e["duration"], e["trial_type"]) for e in events]
    # the run lasts one TR per volume, past its last point; averaged blocks end where measured
    end_of_plot = float(time[-1]) if blocks else time.size * data["kept"].result.tr
    for onset, duration, name in shown:
        color = colors[name][0] if len(colors) > 1 and name in colors else "#000000"
        if chosen["run"] == "bands" and duration > 0:
            start, end = max(onset, 0.0), min(onset + duration, end_of_plot)
            if end > start:
                band(1, start, end, color, 0.12)
        elif 0.0 <= onset <= end_of_plot:  # a line, also for an event without a duration
            line(1, onset, color)
    return out


def curve_looks(durations: set, lines: List[tuple], bands: List[tuple],
                marks: Sequence[tuple] = ()) -> tuple:
    """All of :func:`curve_parts` but the values, and the :func:`event_marks`."""
    return (durations, [(plot, look) for plot, _x, _y, look in lines],
            [look for *_band, look in bands], list(marks))


def draw_curves(average: Any, run: Any, data: Dict[str, Any]) -> Tuple[list, list, tuple]:
    """Draw :func:`curve_parts` into the axes of the average and of the whole run, for the window and
    for the PDF; returns the lines, the areas and :func:`curve_looks`."""
    durations, lines, bands = curve_parts(data)
    marks = event_marks(data)
    for plot, start, end, look in marks:
        axes = (average, run)[plot]
        axes.axvline(start, **look) if end is None else axes.axvspan(start, end, **look)
    drawn = [(average, run)[plot].plot(x, y, **look)[0] for plot, x, y, look in lines]
    areas = [average.fill_between(*band, **look) for *band, look in bands]
    average.set_title("Event average", fontsize=9)
    average.set_xlabel("s from the start of the event", fontsize=8)
    run.set_title(run_title(data), fontsize=9)
    run.set_xlabel("s", fontsize=8)
    for axes in (average, run):
        axes.set_ylabel("% change", fontsize=8)
        axes.tick_params(labelsize=7)
    return drawn, areas, curve_looks(durations, lines, bands, marks)


def shown_clusters(result: Any, name: str, least: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """(labels, table) of the clusters of a comparison with ``least`` voxels or more; none is
    smaller than the correction allows. Of clusters by atlas region the smaller connected parts
    go, when small parts are dropped."""
    found = result.clusters[name]
    s = result.settings
    if s.clusters_by == "region":  # the smallest size holds for each part, not for a region
        from . import clusters as _clusters

        if not s.drop_small_parts or least <= result.min_cluster:
            return found["labels"], found["table"]
        return _clusters.drop_parts(found["labels"], found["table"], result.maps[name]["z"],
                                    least, s.connectivity)
    rows = [row for row in found["table"] if row["size"] >= least]
    if len(rows) == len(found["table"]):
        return found["labels"], rows
    there = np.isin(found["labels"], [row["label"] for row in rows])
    return np.where(there, found["labels"], 0), rows


def shown_map(result: Any, name: str, what: str, least: int) -> Dict[str, Any]:
    """The map ``what`` (of :data:`MAPS`) of a comparison in its :func:`shown_clusters`, NaN
    elsewhere, with its ``window`` of colors, None when nothing passes.

    A map of :data:`WHOLE_MODEL` is in all voxels used, and its window leaves out the largest and
    the smallest 1 percent. "low" and "high" are the smallest and largest absolute value; "there" is
    False for a result that was saved without this map.
    """
    passed = result.mask if what in WHOLE_MODEL else shown_clusters(result, name, least)[0] > 0
    if what in ("z", "percent"):
        values = result.maps[name]["effect" if what == "percent" else "z"]
    else:
        values = result.more_maps.get(what)
        values = values.get(name) if what == "log10p" and values is not None else values
    there = values is not None
    data = np.where(passed, values if there else np.nan, np.nan).astype(np.float32)
    shown = data[np.isfinite(data)]
    out = {"name": name, "map": what, "data": data, "voxels": int(passed.sum()), "there": there,
           "low": None, "high": None, "negative": bool((shown < 0).any()), "window": None}
    if shown.size:
        low, high = float(np.abs(shown).min()), float(np.abs(shown).max())
        out.update(low=low, high=high)
        if what in WHOLE_MODEL:
            low, high = (float(v) for v in np.percentile(shown, (1, 99)))
        # one voxel, or the same value everywhere
        out["window"] = low, high if high > low else low + max(abs(low) * 1e-3, 1e-6)
    return out


def map_name(name: str, what: str) -> str:
    """A map as the window calls it: what it shows, and of which comparison."""
    text = dict(MAPS)[what]
    return "%s, whole model" % text if what in WHOLE_MODEL else "%s: %s" % (text, name)


def map_look(what: str, number: int = 0) -> Tuple[Tuple[str, ...], str]:
    """(color maps of a map of :data:`MAPS`: above 0 and, where there are such values, below; what
    the ones below are called). ``number``: of the maps that are shown at the same time."""
    if what in _ONE_WAY:
        return (_ONE_WAY[what][number % len(_ONE_WAY[what])],), ""
    return _PAIRS[number % len(_PAIRS)]


def cluster_rows(kept: "GlmResult", rows: Sequence[Dict[str, Any]],
                 grid: Optional[np.ndarray]) -> List[Dict[str, Any]]:
    """The table of the window for ``rows`` of :func:`shown_clusters`: size, mm3, peak z, "at",
    the voxel of the peak in the viewer, whose affine is ``grid`` (None: not known), and "p_fwe",
    None without a simulation. Also "label", the number of the cluster, "name", its atlas region
    (None for clusters of connected voxels) and "centroid", that voxel of the viewer."""
    def place(ijk: Sequence[int]) -> Optional[Tuple[int, ...]]:
        return None if grid is None else _moved(ijk, kept.affine, grid)

    return [{"size": row["size"], "volume": row["volume_mm3"], "peak": row["peak"],
             "at": place(row["peak_ijk"]), "p_fwe": row.get("p_fwe"), "label": row["label"],
             "name": row.get("name") if "region" in row else None, "sign": row["sign"],
             "centroid": place(tuple(int(v) for v in np.rint(row["centroid_ijk"])))}
            for row in rows]


def sorted_clusters(rows: Sequence[Dict[str, Any]], sort: Optional[Sequence[Any]]
                    ) -> List[Dict[str, Any]]:
    """``rows`` of :func:`cluster_rows` by ``sort``, (column of :data:`SORT_COLUMNS`,
    descending); None: as they are, largest first. Rows without a value come last, equal ones keep
    their order."""
    if sort is None:
        return list(rows)
    column, descending = sort
    there = [row for row in rows if row[column] is not None]
    there.sort(key=lambda row: str(row[column]).lower() if column == "name" else row[column],
               reverse=bool(descending))
    return there + [row for row in rows if row[column] is None]


def centroid_outside(labels: np.ndarray, row: Dict[str, Any]) -> bool:
    """Whether the voxel of the rounded centroid of a table row is not one of its cluster."""
    return bool(labels[tuple(int(v) for v in np.rint(row["centroid_ijk"]))] != row["label"])


def cluster_colors(rows: Sequence[Dict[str, Any]], atlas: Mapping[int, Sequence[int]]
                   ) -> Dict[int, Tuple[int, int, int]]:
    """cluster -> its color in a label layer: warm above 0, cool below; a region above 0 has the
    color of the atlas where it has one."""
    out: Dict[int, Tuple[int, int, int]] = {}
    count = {1: 0, -1: 0}
    for row in rows:
        sign = 1 if row["sign"] > 0 else -1
        step = (count[sign] * 0.618034) % 1.0
        count[sign] += 1
        rgb = colorsys.hsv_to_rgb((step * 0.17) if sign > 0 else 0.5 + step * 0.25, 0.9,
                                  1.0 - 0.3 * ((count[sign] // 3) % 2))
        given = atlas.get(row.get("region")) if sign > 0 else None
        out[row["label"]] = tuple(int(v) for v in (given if given is not None
                                                   else (255 * c for c in rgb)))
    return out


def cluster_names(rows: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    """cluster -> its name in a label layer: that of its atlas region, else its number."""
    return {row["label"]: (row["name"] if "region" in row else "cluster %d" % row["label"])
            + (", below 0" if row["sign"] < 0 else "") for row in rows}


def cluster_texts(row: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    """A row of :func:`cluster_rows` as the window and the PDF write it."""
    return ("%d" % row["size"], "%.3g" % row["volume"], "%.2f" % row["peak"],
            "" if row["at"] is None else "%d, %d, %d" % row["at"],
            "" if row["p_fwe"] is None else "%.2g" % row["p_fwe"])


def applied_response(result: Any) -> Any:
    """The :class:`brkraw_fmri.hrf.Preset` a result was made with, by its own record; None when each
    condition has its own model. A result saved before the names were kept tells its model only."""
    from . import analysis, hrf

    found, response = result.record.get("response"), result.settings.response
    if found is not None:
        return hrf.from_preset_record(found, own=False)
    if "conditions" in response:
        return None
    return hrf.Preset(response["name"], response["name"], analysis._spec_of(response))


def cluster_regions(clusters: np.ndarray, labels: np.ndarray, names: Dict[int, str]
                    ) -> Dict[int, List[Dict[str, Any]]]:
    """cluster -> its regions, largest first: "label", "name", "voxels"; last, with the label 0, its
    voxels in no region. ``clusters`` and ``labels`` are of the same voxels, 0 is no cluster."""
    there = clusters > 0
    pairs, counts = np.unique(np.stack([clusters[there], labels[there]]), axis=1,
                              return_counts=True)
    out: Dict[int, List[Dict[str, Any]]] = {}
    for (number, label), count in zip(pairs.T, counts):
        out.setdefault(int(number), []).append({
            "label": int(label), "name": names.get(int(label), "no region"),
            "voxels": int(count)})
    for rows in out.values():
        rows.sort(key=lambda row: (row["label"] == 0, -row["voxels"], row["name"]))
    return out


def smallest_text(by_hand: Optional[int], least: int) -> str:
    """The smallest cluster that is shown: that of the correction, or a larger one by hand."""
    if by_hand is not None and by_hand > least:
        return "%d voxels, set by hand (the correction gives %d)" % (by_hand, least)
    if by_hand is not None:
        return ("%d voxels, from the correction (%d by hand is not above it)" % (least, by_hand))
    return "%d voxels, from the correction" % least


def _plain(error: BaseException, what: str = "The GLM was") -> str:
    """One sentence of an error of the analysis; ``what`` was not made."""
    if isinstance(reason(error), Short):
        return said(what + " not made: %s.", error)
    text = " ".join(str(error).split()) or type(error).__name__
    found = re.match(r"(.+?): got (.+), allowed: (.+)$", text)
    if found:
        text = "it needs %s; found: %s" % (found.group(3), found.group(2).strip("'\""))
    return "%s not made: %s." % (what, text.rstrip("."))


def _moved(index: Sequence[float], source: np.ndarray, target: np.ndarray) -> Tuple[int, ...]:
    """The voxel of the grid ``target`` at the place of the voxel ``index`` of ``source``."""
    at = np.linalg.inv(target) @ source @ np.append(np.asarray(index, dtype=float), 1.0)
    return tuple(int(v) for v in np.rint(at[:3]))


def _voxels_text(where: np.ndarray) -> str:
    count = int(where.sum())
    return "%d voxel%s" % (count, "" if count == 1 else "s")


def _read(read: Callable[[str], Tuple[Any, np.ndarray]], file: str) -> Tuple[Any, np.ndarray]:
    """``read(file)``; ValueError in plain words when a file of step 2 is gone or not complete."""
    try:
        return read(file)
    except (OSError, KeyError, ValueError) as exc:
        logger.warning("step 4: %s", exc, exc_info=True)
        raise ValueError(short(Say.NOT_READABLE, "the result of step 2 could not be read; press "
                               "\"Reset...\" of step 2 and run it again")) from exc


class FourShared:
    """What both kinds of step 4 do alike (a part of :class:`brkraw_fmri.window_model.FmriModel`)."""

    def _tell_log(self, text: str) -> None:
        """A whole text for the Log of the viewer."""
        try:
            self.api.log(text, source="brkraw_fmri")
        except Exception:  # noqa: BLE001 - a viewer without a Log
            logger.info("%s", text)

    def _told(self, slot: str, text: str) -> str:
        """``text`` as the window shows it. Its whole text goes to the Log at this moment, once as
        long as the line ``slot`` of the window says the same."""
        now = self.__dict__.setdefault("_told_now", {})
        full = getattr(text, "full", "")
        if now.get(slot, "") != full:
            another = full in now.values()  # another line says it now
            now[slot] = full
            if full and not another:
                self._tell_log(full)
        return str(text)

    def _init_four(self) -> None:
        self._four_draw_error = ""
        self._four_layer: Optional[str] = None
        self._four_drawn: Optional[tuple] = None
        # (comparison, map, number) -> (what it was drawn from, its layer, its limits as text)
        self._four_beside: Dict[Tuple[str, str, int], Tuple[tuple, Optional[str], str]] = {}

    def _four_slot(self) -> str:
        """The slot of the lock that is step 4 of the shown scan."""
        return "glm" if self.mode == "task" else "rest"

    def four_result(self) -> Any:
        """The result of step 4 of the shown scan, None when there is none."""
        return None if self.key is None else self._in_force(
            getattr(self._loaded, self._four_slot()).get(self.key))

    def four_panel(self) -> bool:
        """Whether the results panel shows step 4: its step is open, or no preview is."""
        if self.qc_panel() or (self.open_part != "four" and self.preview_on):
            return False
        return self.four_result() is not None

    def _four_head(self, kept: Any, missing: str) -> List[str]:
        """The first line of the step: the voxels that are used."""
        if kept is not None:
            return [("Brain mask: %d voxels" if kept.masked
                     else "No brain mask: %d voxels with signal") % kept.voxels]
        if self._loaded is not None and self._loaded.master is None and not missing:
            return ["No brain mask: voxels with signal"]
        return []

    # -- run ------------------------------------------------------------------

    def _run_four(self, text: str, what: str, missing: str,
                  prepare: Callable[[], Tuple[Any, Dict[str, Any]]],
                  read: Callable[[str], Tuple[Any, np.ndarray]], compute: Callable[..., Any],
                  taken: Callable[[Any], None] = lambda kept: None) -> None:
        """Run step 4 of the shown scan in a thread; its result locks the step.

        ``prepare()`` gives (settings, what the lock records beside the voxels) in the window's
        thread. In the worker ``read(file)`` gives (result of step 2, affine) and ``compute(result,
        affine, voxels, their origin, settings, progress, stop)`` what is kept; ``taken(kept)`` is
        called when its scan is still shown. ``what`` begins the sentence of a failure.
        """
        loaded, key, session = self._loaded, self.key, self.session
        self.message4 = missing
        if missing:
            self.on_change()
            return
        slot = self._four_slot()
        step = SESSION_STEP[slot]
        run = self._begin(slot, "message4")
        if run is None:
            return
        position = loaded.position
        try:
            settings, about = prepare()
            file = session.step("preprocess")["files"][0]
            master, s2a = loaded.master, self._s2a(key)["matrix"]
            if not getattr(settings, "restrict_to_mask", True):
                master = None  # the voxels with signal, as without a mask
            token = session.start(step, settings=settings.as_dict())
        except Exception as exc:  # noqa: BLE001 - said in plain words
            loaded.steps.cancel(run)
            self.message4 = _plain(exc, what)
            self.on_change()
            return

        def work(stop: threading.Event, report: Any) -> Any:
            from . import Cancelled

            made, affine = _read(read, file)
            if stop.is_set():
                raise Cancelled(step)
            used, how = voxels_used(made, affine, master, s2a, stop)
            return compute(made, affine, used, how, settings, report, stop)

        def done(kept: Any, error: Optional[BaseException]) -> None:
            # nothing it was made from can have changed, whichever scan is shown now
            if error is not None:
                session.fail(token, whole(reason(error)))
                loaded.steps.cancel(run)
                self._say2(loaded, key, _plain(error, what), "message4")
                return
            outcome = session.finish(token, look=bool(kept.warnings),
                                     message=" ".join(map(whole, kept.warnings)))
            why = outcome.reason or loaded.steps.finish(run, dict(about, voxels=kept.voxels))
            if why:
                loaded.steps.cancel(run)
                self._tell(loaded, said("The result was not taken: %s", why))
                return
            getattr(loaded, slot)[key] = loaded.made(kept, position)
            if loaded is self._loaded and key == self.key:
                taken(kept)
            self._follow_lock(loaded)
            self.changed()

        def canceled() -> None:
            session.cancel(token)
            loaded.steps.cancel(run)

        if not self.task(text, work, done, canceled):
            canceled()

    # -- the map on the scan ----------------------------------------------------

    def _four_grid(self, kept: Any) -> Tuple[Tuple[int, ...], np.ndarray, np.ndarray]:
        """(shape, affine in subject_ras, affine in the viewer) of the scan as it is shown."""
        shape, affine, shown = self._grid(self.key)
        if sorted(shape) != sorted(kept.mask.shape):
            raise ValueError(short(Say.THIS_SCAN, "the scan in the viewer has another grid than the "
                                                  "result"))
        return shape, affine, shown

    def _drop_layer(self, lid: Optional[str]) -> None:
        if lid is not None:
            try:
                self.api.layers.remove_overlay(lid)
            except Exception:  # noqa: BLE001 - gone with its image
                logger.debug("layer gone", exc_info=True)

    def _drop_four_layer(self, beside: bool = True) -> None:
        """Take the map from the scan and, with ``beside``, those that were kept beside it."""
        lid, self._four_layer, self._four_drawn = self._four_layer, None, None
        self._drop_layer(lid)
        if beside:
            others, self._four_beside = self._four_beside, {}
            for _made, lid, _limits in others.values():
                self._drop_layer(lid)

    def _put_layer(self, kept: Any, found: Dict[str, Any], shape: Tuple[int, ...],
                   affine: np.ndarray, shown: np.ndarray) -> Optional[str]:
        """The layer of an overlay in the viewer; None when the position is another one by now."""
        from .window_model import _regrid

        colors = found.get("colors", MAP_COLORS)
        look: Dict[str, Any] = {"negative": False}
        if len(colors) > 1:
            look = {"neg_cmap": colors[1], "negative": True}
        return self._in_force(
            kept, self.api.layers.add_overlay,
            _regrid(found["data"], kept.affine, shape, affine), shown, name=found["name"],
            kind="image", cmap=colors[0], window=found["window"], alpha=1.0,
            interpolation="nearest", **look)

    def _follow_beside(self, kept: Any, grid: Tuple[Tuple[int, ...], np.ndarray, np.ndarray],
                       wanted: Dict[Tuple[str, str, int], tuple]) -> None:
        """The maps that stay beside the chosen one, each a layer of its own: only what is new, or
        was made from something else, is drawn."""
        shape, affine, shown = grid
        there = {str(layer.id) for layer in self.api.layers.list_layers()} \
            if self._four_beside else set()
        made = {key: (kept, about, shape, affine.tobytes(), shown.tobytes())
                for key, about in wanted.items()}
        for key, (before, lid, _limits) in list(self._four_beside.items()):
            if made.get(key) != before or (lid is not None and lid not in there):
                del self._four_beside[key]
                self._drop_layer(lid)
        for key, signature in made.items():
            if key in self._four_beside:
                continue
            found = self._glm_layer(kept, *key)
            lid = None if found is None else self._put_layer(kept, found, shape, affine, shown)
            if found is None or lid is not None:
                self._four_beside[key] = signature, lid, "" if found is None else found["limits"]

    def _follow_four(self) -> None:
        """The maps on the shown scan (for ``changed`` only): drawn anew, or removed. One is the
        chosen one; the GLM can have others beside it."""
        kept, key, task = self.four_result(), self.key, self.mode == "task"
        self._four_draw_error = ""
        if self._average_of is not self.four_result():
            self._average_of = None  # a result that is gone is not held, with its series
            if self.shown_average():
                self.api.close_derived()  # it is of a result that is not there any more
        self._follow_glm()
        self._follow_rest()
        drawn = self._four_drawn
        if kept is None or self.hand is not None or (drawn is not None and drawn[0] is not kept):
            self._drop_four_layer()
        if kept is None or self.hand is not None or self._reading:
            return
        try:
            # another scan, or an image the window did not show: nothing of this scan on it
            if self._four_elsewhere():
                self._drop_four_layer()
                return
            if self._not_yet(key):  # the next event of the viewer draws
                return
            shape, affine, shown = self._four_grid(kept)
            self._told("map", "")
            self._follow_beside(kept, (shape, affine, shown), self._glm_beside(kept) if task else {})
            signature = (kept, self._glm_choice() if task else self._rest_choice(kept), shape,
                         affine.tobytes(), shown.tobytes())
            if signature == self._four_drawn and (self._four_layer is None or self._four_layer in [
                    str(layer.id) for layer in self.api.layers.list_layers()]):
                return
            self._drop_four_layer(beside=False)
            found = self._glm_overlay() if task else self._rest_overlay()
            self._four_drawn = signature
            if found is None:
                return
            self._four_layer = self._put_layer(kept, found, shape, affine, shown)
            if self._four_layer is None:  # the position is another one by now
                self._four_drawn = None
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 4: %s", exc, exc_info=True)
            self._drop_four_layer()
            self._four_draw_error = self._told("map", said(
                "The map cannot be placed on this scan: %s.", exc))

    # -- the crosshair ----------------------------------------------------------

    def _four_elsewhere(self) -> str:
        """Why the crosshair of the viewer is not of the shown scan, "" when it is."""
        if self._shown_is(self.key) and (self.shown_result() or self.shown_motion()
                                            or self.shown_average() or self._shows_series()):
            return ""
        number = self._loaded.numbers.get(self.key)
        return "Requires: %s in the viewer" % ("the file" if number is None
                                                 else "scan %d" % number[0])

    def _crosshair_voxel(self, kept: Any) -> Optional[Tuple[Optional[Tuple[int, ...]],
                                                            Optional[Tuple[int, ...]], str]]:
        """(crosshair in the viewer, its voxel in the result, why it cannot be used or "").

        None while the viewer still changes its image.
        """
        line = self._four_elsewhere()
        if line:
            return None, None, line
        if self._not_yet(self.key):
            return None
        at = tuple(int(v) for v in self.api.view.crosshair)
        voxel = _moved(at, self._four_grid(kept)[1], kept.affine)
        if any(not 0 <= v < n for v, n in zip(voxel, kept.mask.shape)) or not kept.mask[voxel]:
            line = "The crosshair is outside the voxels used."
        return at, voxel, line


class StepFour:
    """Step 4, task: the GLM (a part of :class:`brkraw_fmri.window_model.FmriModel`)."""

    def _init_glm(self) -> None:
        self._glm_curve: Optional[Dict[str, Any]] = None
        self._glm_due = False
        self._glm_time = 0.0
        self._glm_job: Any = None  # the thread that makes curves, as long as it runs
        self._own_seen: Any = None  # (state of the file of own responses, what is in it)
        self._own_bad = ""  # what of it cannot be read, as the Log has it
        self._average_of: Any = None  # the result whose event average the viewer shows

    # -- the event average as an image ----------------------------------------

    def average_options(self) -> List[Tuple[str, str]]:
        """(value, text) of the conditions of the result, [] without a result."""
        kept = self.glm_result()
        return [] if kept is None else [(n, n) for n in sorted(kept.result.model.counts)]

    def average_missing(self) -> str:
        """Why the event average cannot be shown, "" when it can."""
        if self.glm_result() is None:
            return "Requires: result"
        if self._shown_is(self.key):
            return ""
        number = self._loaded.numbers.get(self.key)
        return "Requires: %s in the viewer" % (
            "the file" if number is None else "scan %d" % number[0])

    def shown_average(self) -> str:
        """"mean" or "sem" when the viewer shows that image of an event average, else ""."""
        name = getattr(self.api, "derived_name", None) or ""
        return next((kind for kind, head in _AVERAGES if name.startswith(head)), "")

    def show_average(self, condition: str, kind: str = "mean") -> None:
        """Show the average of ``condition`` around its events ("sem": its SEM) as a 4D image,
        with the time of its points as the repetition time. Use the first condition if the
        requested one is empty or missing. The image is made in a thread."""
        heads = dict(_AVERAGES)
        if self.average_missing() or kind not in heads:
            return
        condition = average_condition(condition, self.average_options())
        if not condition:
            return
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return
        loaded, key, kept = self._loaded, self.key, self.glm_result()
        self.message4 = ""

        def work(stop: threading.Event, report: Any) -> Dict[str, Any]:
            return average_images(kept.result, [condition], (kind,), report, stop)

        def done(made: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                self._say2(loaded, key, said(_NOT_AVERAGED, error), "message4")
                return
            if (loaded is not self._loaded or key != self.key or self.glm_result() is not kept
                    or self.average_missing()):
                return
            image = made["images"][condition]
            if kind not in image:
                self._say2(loaded, key, said(_NOT_AVERAGED, "the SEM needs two events"),
                           "message4")
                return
            try:
                turn = self._orient(key)[0]
                self._close_derived()
                self._average_of = kept
                self._in_force(kept, self.api.show_derived, image[kind], turn @ kept.affine,
                               name=heads[kind] + condition, tr=made["tr"])
                self._tell_log(
                    "fMRI, %s%s: %d events, points from %.6g to %.6g s from the event, one volume "
                    "TR apart" % (heads[kind], condition, image["used"], made["time"][0],
                                  made["time"][-1]))
            except Exception as exc:  # noqa: BLE001 - said in plain words
                self.message4 = said(_NOT_AVERAGED, exc)
            self.on_change()

        self.task("Event average image...", work, done)

    def close_average(self) -> None:
        if self.shown_average():
            self.api.close_derived()
        self.on_change()

    # -- the fields -----------------------------------------------------------

    def glm_comparisons(self) -> Dict[str, Dict[str, float]]:
        """The choices of "Compare" of the present events; empty when they are not right."""
        try:
            return comparisons(self.session.value("events") or [])
        except (AttributeError, ValueError):
            return {}

    def glm_options(self) -> Dict[str, List[Tuple[str, str]]]:
        """(value, text) of the drop-downs. An own response that was removed is listed as long as
        this scan has it."""
        from . import analysis, hrf

        responses = [(one.key, one.name) for one in hrf.PRESETS + hrf.COMMON + self._own()]
        now = self.glm_fields()["response"]
        if now not in dict(responses):
            responses.append((now, now))
        return {"response": responses,
                "correction": [(name, name) for name in analysis._CORRECTIONS],
                "connectivity": [(n, "%d neighbors" % n) for n in (6, 18, 26)],
                "clusters_by": list(CLUSTERS_BY),
                "map": list(MAPS)}

    def glm_fields(self) -> Dict[str, Any]:
        """The fields: the defaults of ``TaskSettings`` with what was chosen over them."""
        from . import analysis

        base = analysis.TaskSettings()
        out = {"response": base.response["name"], "p": base.p, "correction": base.correction,
               "map": "z", "compare": None, "smallest": None, "curves": "voxel", "region": "",
               "average_condition": "",  # automatic, even when the result is hidden
               "own": None,  # the record of an own response, for when its preset is gone
               "two_sided": base.two_sided, "averaged": base.averaged,
               "connectivity": base.connectivity, "n_sim": base.n_sim,
               "clusters_by": base.clusters_by, "cluster_regions": base.cluster_regions,
               "drop_small_parts": base.drop_small_parts,
               "sort": None, "goto": "peak",  # of the table: [column, descending]; its click
               # the maps that stay beside the chosen one: [comparison, map, number of its colors]
               "beside": [], "off": False}  # off: the chosen one was taken from the scan
        out.update(self._vals().get("glm", {}))
        # without atlas labels there is nothing to divide by; a result keeps what it was made with
        if out["clusters_by"] == "region" and self.glm_result() is None \
                and not self._rest_regions():
            out["clusters_by"] = base.clusters_by
        names = list(self.glm_comparisons())
        if out["compare"] not in names:
            out["compare"] = names[0] if names else None
        return out

    def _glm_settings(self, fields: Optional[Dict[str, Any]] = None) -> Any:
        from . import analysis

        f = fields or self.glm_fields()
        # in task mode the global signal of step 2 goes out here, in one fit with the response
        signal = bool(self._vals().get("pre", {}).get("global_signal"))
        return analysis.TaskSettings(global_signal=signal, response=self._response(fields).spec,
                                     p=f["p"],
                                     correction=f["correction"],
                                     two_sided=f["two_sided"], averaged=f["averaged"],
                                     connectivity=f["connectivity"], n_sim=f["n_sim"],
                                     clusters_by=f["clusters_by"],
                                     cluster_regions=f["cluster_regions"],
                                     drop_small_parts=f["drop_small_parts"],
                                     contrasts=self.glm_comparisons() or None)

    def set_glm_field(self, name: str, value: Any) -> str:
        """Take the response, p, the correction, "two_sided", "averaged" (the GLM on the averaged
        block), "connectivity", "n_sim" (the simulations), "clusters_by" ("voxels" or "region"),
        "cluster_regions" (label numbers, None: all) or "drop_small_parts"; returns why not, ""
        when taken."""
        why = self._gate("glm")
        if self.key is None or why:
            self.on_change()
            return why
        if name == "clusters_by" and value == "region" and not self._rest_regions():
            return "Requires: atlas"
        found = None
        try:
            if name == "cluster_regions" and value is not None:
                value = sorted(int(v) for v in value)
            if name == "p":
                value = float(str(value).strip())
            elif name == "n_sim":
                value = int(str(value).strip())
            elif name == "response":
                found = self._response(dict(self.glm_fields(), response=value))
                value = found.key
            self._glm_settings(dict(self.glm_fields(), **{name: value}))
        except ValueError as exc:
            from .analysis import ONE_SIDED_P

            if str(exc) == ONE_SIDED_P:
                return ONE_SIDED_P
            if name == "n_sim":
                return Say.SIMULATIONS_WRONG
            return (Say.P_WRONG if name == "p"
                    else "Not taken: %s is not one of the choices." % value)
        self._loaded.steps.choose(self.key, "glm", name, value)
        self._vals().setdefault("glm", {})[name] = value
        if found is not None:
            self._keep_own(found)
        self.message4 = ""
        self.changed()
        return ""

    # -- the responses ----------------------------------------------------------

    def _response(self, fields: Optional[Dict[str, Any]] = None) -> Any:
        """The :class:`brkraw_fmri.hrf.Preset` of the name in ``fields``; None: that of the shown
        result, or of the present fields. ValueError for a name that is not known.

        An own response has the values of its file; when it is gone there, those it was chosen with.
        """
        from . import hrf

        if fields is None:
            kept = self.glm_result()
            found = None if kept is None else applied_response(kept.result)
            if found is not None:
                return found
            fields = self.glm_fields()
        name, own = fields["response"], fields.get("own")
        gone = (hrf.from_preset_record(own),) if own and own["Name"] == name else ()
        return hrf.chosen(name, self._own() + gone)

    def _keep_own(self, response: Any) -> None:
        """Keep the values of an own response with the scan."""
        fields = self._vals().setdefault("glm", {})
        if response.own or "own" in fields:
            fields["own"] = response.record() if response.own else None
            self._loaded.steps.choose(self.key, "glm", "own", fields["own"])

    def response_shown(self) -> Any:
        """The response of the shown result, or the one chosen; None when it is not known."""
        try:
            return self._response()
        except ValueError:
            logger.warning("step 4: response", exc_info=True)
            return None

    def response_tr(self) -> Optional[float]:
        """The TR (s) of the shown result, or of the scan; None when it is not known."""
        kept = self.glm_result()
        if kept is not None:
            return kept.result.tr
        return None if self.key is None else self.session.value("tr")

    def response_curve(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(s from the event, response) as the model takes it, for the TR of the scan; None for a
        response without a curve (FIR, boxcar) and when it is not known."""
        shown, tr = self.response_shown(), self.response_tr()
        if shown is None or not tr or shown.spec.name in ("fir", "boxcar"):
            return None
        try:
            return shown.spec.kernel(tr)
        except ValueError:  # the run says why
            logger.debug("no curve of the response", exc_info=True)
            return None

    @staticmethod
    def _own_file() -> str:
        """The file of the own responses, in the settings folder of brkraw and its viewer."""
        from brkraw.core import config as bconfig

        return os.path.join(str(bconfig.resolve_root(None)), "fmri_responses.json")

    def _own(self) -> Tuple[Any, ...]:
        """The own responses. What cannot be read is told in the Log, once as long as it is the
        same, and the others are there."""
        from . import hrf

        path = self._own_file()
        try:
            stat = os.stat(path)
            state: Any = path, stat.st_ino, stat.st_mtime_ns, stat.st_size
        except OSError:
            state = path
        if self._own_seen is not None and self._own_seen[0] == state:
            return self._own_seen[1]
        good: List[Any] = []
        bad: List[str] = []
        try:
            good, bad, _entries = hrf.read_own(path)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            bad = [str(exc)]
        self._own_seen = state, tuple(good)
        told, self._own_bad = self._own_bad, "; ".join(bad)
        if bad and told != self._own_bad:
            self._tell_log("fMRI, own responses, %s: %s" % (path, self._own_bad))
        return self._own_seen[1]

    def _own_entries(self) -> List[Any]:
        """All entries of the file as they stand now, the ones that cannot be read too: they are
        written back. ValueError when the file is none of responses: it is never overwritten."""
        from . import hrf

        try:
            return hrf.read_own(self._own_file())[2]
        except FileNotFoundError:
            return []
        except ValueError as exc:
            raise ValueError("Not readable: %s (%s)" % (self._own_file(), exc)) from None

    def _own_write(self, entries: Sequence[Any]) -> None:
        from . import hrf

        hrf.write_own(self._own_file(), entries)
        self._own_seen = None

    @staticmethod
    def _names_of(entries: Sequence[Any]) -> set:
        """The keys of the names in the file, also of entries that cannot be read."""
        from . import hrf

        return {hrf.name_key(one["Name"]) for one in entries
                if isinstance(one, dict) and isinstance(one.get("Name"), str)}

    def own_responses(self) -> List[str]:
        """The names of the own responses."""
        return [one.name for one in self._own()]

    def save_response(self, base: Any, name: str, values: Dict[str, Any],
                      key: Optional[str] = None) -> str:
        """Keep ``base`` with other ``values`` under a new name, and choose it for the scan ``key``
        when that is shown and its step is open; returns why not, "" when kept."""
        from . import hrf

        try:
            made = hrf.own_preset(base, name, values)
            entries = self._own_entries()
            if hrf.name_key(made.name) in self._names_of(entries):
                return "Name taken: %s" % made.name
            self._own_write(entries + [made.record()])
        except (OSError, ValueError) as exc:
            return str(exc)
        if key is not None and key == self.key and self.can_change("glm"):
            return self.set_glm_field("response", made.key)
        self.on_change()
        return ""

    def remove_response(self) -> str:
        """Remove the chosen own response from the file. A result made with it keeps its values; a
        scan without one goes back to the default. Returns why not, "" when removed."""
        from . import hrf

        name = self.glm_fields()["response"]
        why = "" if name in self.own_responses() else "Requires: own response"
        if not why:
            try:
                self._own_write(hrf.without(self._own_entries(), name))
            except (OSError, ValueError) as exc:
                why = str(exc)
        if not why and self.can_change("glm"):
            return self.set_glm_field("response", hrf.PRESETS[0].key)
        self.message4 = why
        self.on_change()
        return why

    def export_responses(self, path: str) -> str:
        """Write all own responses to one file; returns why not, "" when written."""
        from . import hrf

        own, why = self._own(), ""
        here = self._own_file()
        if not own:
            why = "Requires: own response"
        elif os.path.realpath(path) == os.path.realpath(here) or (
                os.path.exists(path) and os.path.exists(here) and os.path.samefile(path, here)):
            why = "Not exported: choose another file"
        else:
            try:
                hrf.write_own(path, [one.record() for one in own])
            except OSError as exc:
                why = "Not exported: %s" % exc
        self.message4 = why or "Exported: %s" % ", ".join(one.name for one in own)
        self.on_change()
        return why

    def import_responses(self, path: str) -> str:
        """Take the responses of a file whose names are free; returns what was taken and what
        not."""
        from . import hrf

        lines = []
        try:
            found, bad, _entries = hrf.read_own(path)
            entries = self._own_entries()
            taken = self._names_of(entries)
            new = [one for one in found if hrf.name_key(one.name) not in taken]
            if new:
                self._own_write(entries + [one.record() for one in new])
                lines.append("Imported: %s" % ", ".join(one.name for one in new))
            if len(new) < len(found):
                lines.append("Name taken: %s" % ", ".join(
                    one.name for one in found if one not in new))
        except (OSError, ValueError) as exc:
            bad = [str(exc)]
        if bad:
            lines.append("Not imported: see Log" if not lines
                         else "Not readable: %d, see Log" % len(bad))
            self._tell_log("fMRI, import of responses, %s: %s" % (path, "; ".join(bad)))
        self.message4 = "\n".join(lines) or "Not imported: no response in the file"
        self.on_change()
        return self.message4

    # -- what is shown ----------------------------------------------------------

    def set_glm_view(self, name: str, value: Any) -> str:
        """What is shown of the result; no map is computed. Returns why not, "" when taken.

        "average_condition": the condition for the 4D event average and SEM.
        "compare": the comparison; "map": as what; "smallest": the smallest cluster in voxels, ""
        is that of the correction; "curves": what the curves are of; "region": the number of a
        region of the atlas as text, "" is the one under the crosshair. "keep": the chosen map
        stays on the scan when another one is chosen (``value`` is not looked at); "away": the map
        ``value``, (comparison, map) of :meth:`glm_shown`, is taken from the scan.
        """
        if self.key is None:
            return ""
        fields = self._vals().setdefault("glm", {})
        if name in ("sort", "goto"):  # of the table of the clusters
            if name == "sort" and value is not None:
                value = [str(value[0]), bool(value[1])]
                if value[0] not in SORT_COLUMNS:
                    return ""
            elif name == "goto" and value not in dict(GOTO):
                return ""
            fields[name] = value
            self.changed()
            return ""
        if name in ("keep", "away"):
            self._glm_keep(fields, None if name == "keep" else tuple(value))
            self.changed()
            return ""
        if name == "smallest":
            text = "" if value is None else str(value).strip()
            if text and (not re.fullmatch("[0-9]{1,9}", text) or int(text) < 1):
                return Say.SMALLEST_WRONG
            value = int(text) if text else None
        elif name == "average_condition":
            if value not in dict(self.average_options()):
                return ""
        elif name == "region":
            kept = self.glm_result()
            numbers = set(self._rest_regions()).union(self._regions_of(kept)[1] if kept else ())
            if value and value not in [str(n) for n in numbers]:
                return ""
        elif value not in (self.glm_comparisons() if name == "compare" else
                           dict(_PLACES if name == "curves" else MAPS)):
            return ""
        fields[name] = value
        if value is None:
            del fields[name]
        if name in ("compare", "map"):
            fields.pop("off", None)  # it was chosen: it is shown
        self.changed()
        return ""

    def event_marks(self) -> Dict[str, str]:
        """plot ("average", "run") -> how it shows the events; one choice for the whole study."""
        return marks_of((self._loaded or self._before).marks)

    def set_event_marks(self, plot: str, way: str) -> str:
        """Show the events in ``plot`` as ``way``; no number changes. Returns why not, "" when
        taken."""
        if plot not in MARK_DEFAULTS or way not in dict(EVENT_MARKS):
            return "The events are shown in the average and in the run as bands, lines or none."
        if self.key is None:
            return ""
        self._loaded.marks = dict(self.event_marks(), **{plot: way})
        self.changed()
        return ""

    def glm_missing(self) -> str:
        """The one line that says why the step cannot run yet, "" when it can."""
        if self.key is None:
            return "Requires: scan"
        line = self.step_line("four")
        if not line and self.fields()["filter_kind"] in ("low", "band"):
            line = "Requires: " + Say.FILTER
        return line

    def glm_result(self) -> Optional[GlmResult]:
        """The result of the shown scan, None when there is none."""
        return self.four_result() if self.mode == "task" else None

    # -- run ------------------------------------------------------------------

    def run_glm(self) -> None:
        from . import analysis

        if self._gate("glm", say="message4"):
            return
        events: Any = None
        atlas: Any = None
        response: Any = None

        def prepare() -> Tuple[Any, Dict[str, Any]]:
            nonlocal events, atlas, response
            settings, events = self._glm_settings(), self.session.value("events")
            response = self._response()
            self._keep_own(response)  # what this run takes
            atlas = self._atlas_way()
            chosen = settings.as_dict()
            self.session.change("response", chosen["response"])
            self.session.change("threshold", chosen["p"])
            self.session.change("correction", chosen["correction"])
            self.session.change("two_sided", chosen["two_sided"])
            self.session.change("averaged", chosen["averaged"])
            self.session.change("connectivity", chosen["connectivity"])
            self.session.change("n_sim", chosen["n_sim"])
            for one in ("clusters_by", "cluster_regions", "drop_small_parts"):
                self.session.change(one, chosen[one])
            return settings, {}

        def compute(made: Any, affine: np.ndarray, used: np.ndarray, how: Dict[str, Any],
                    settings: Any, report: Any, stop: Any) -> GlmResult:
            placed, of_regions = None, {}
            if settings.clusters_by == "region":  # the atlas divides the passing voxels
                placed = atlas_regions(*atlas, used, affine, stop)
                if placed[0] is None:
                    raise ValueError(placed[2])
                of_regions = {"labels": placed[0], "table": placed[1]}
            result = analysis.run_task(made, affine, used, settings, events, progress=report,
                                       cancel=stop, **of_regions)
            result.record["voxels_used"] = how
            result.record["response"] = response.record()
            # residuals and the average of every voxel are large and nothing here reads them
            return GlmResult(replace(result, fit=None, average=None), affine, "master" in how,
                             regions=placed or (atlas and atlas_regions(*atlas, used, affine,
                                                                        stop)))

        self._run_four("Computing the GLM...", "The GLM was", self.glm_missing(), prepare,
                       read_preprocessed, compute)

    # -- the map on the scan ----------------------------------------------------

    def glm_map(self) -> Optional[Dict[str, Any]]:
        """The chosen map of the result on its own grid, as :func:`shown_map` gives it."""
        kept = self.glm_result()
        if kept is None:
            return None
        fields = self.glm_fields()
        return shown_map(kept.result, fields["compare"], fields["map"], fields["smallest"] or 1)

    @staticmethod
    def _glm_same(one: Sequence[Any], other: Sequence[Any]) -> bool:
        """Whether two (comparison, map, ...) are one map: those of the whole model have no
        comparison."""
        return one[1] == other[1] and (one[1] in WHOLE_MODEL or one[0] == other[0])

    def _glm_now(self) -> Tuple[str, str, int]:
        """(comparison, map, number) of the chosen map. The number, which gives its colors, is the
        first one that none of the maps beside it has."""
        fields = self.glm_fields()
        used = {one[2] for one in fields["beside"]}
        return (fields["compare"], fields["map"],
                next(n for n in range(len(used) + 1) if n not in used))

    def _glm_keep(self, fields: Dict[str, Any], away: Optional[tuple]) -> None:
        """Keep the chosen map beside the others, or take the map ``away``."""
        now, chosen = self._glm_now(), self.glm_fields()
        beside = [list(one) for one in chosen["beside"]]
        if away is None:
            if chosen["off"] or any(self._glm_same(one, now) for one in beside):
                return
            fields["beside"] = beside + [list(now)]
            return
        fields["beside"] = [one for one in beside if not self._glm_same(one, away)]
        if self._glm_same(now, away):
            fields["off"] = True

    def _glm_beside(self, kept: GlmResult) -> Dict[Tuple[str, str, int], tuple]:
        """The maps beside the chosen one, with what they depend on beside the result."""
        fields = self.glm_fields()
        return {(name, what, number): (fields["smallest"],) for name, what, number in fields["beside"]
                if what in dict(MAPS) and (what in WHOLE_MODEL or name in kept.result.maps)}

    def _glm_alone(self, kept: GlmResult) -> bool:
        """Whether the chosen map has a layer of its own: it was not taken away and is not one of
        those beside it."""
        now = self._glm_now()
        return not self.glm_fields()["off"] and not any(
            self._glm_same(one, now) for one in self._glm_beside(kept))

    def _glm_layer(self, kept: GlmResult, name: str, what: str, number: int
                   ) -> Optional[Dict[str, Any]]:
        """A map as a layer: data, window, colors, name, and its limits as text; None when it has
        no voxel."""
        found = shown_map(kept.result, name, what, self.glm_fields()["smallest"] or 1)
        if found["window"] is None:
            return None
        return {"data": found["data"], "window": found["window"], "colors": map_look(what, number)[0],
                "name": "GLM " + map_name(name, what), "limits": "%.3g to %.3g" % found["window"]}

    def glm_shown(self) -> List[Dict[str, Any]]:
        """The maps on the scan, the chosen one last: "compare", "map", "text" (its name), "about"
        (its colors and their limits), "chosen", "beside" (it stays when another one is chosen). []
        without a result."""
        kept = self.glm_result()
        if kept is None:
            return []
        now, out = self._glm_now(), []
        for (name, what, number) in self._glm_beside(kept):
            limits = self._four_beside.get((name, what, number), ((), None, ""))[2]
            out.append((name, what, number, limits, True))
        if self._glm_alone(kept):
            found = self.glm_map()
            out.append(now + ("" if found["window"] is None else "%.3g to %.3g" % found["window"],
                              False))
        return [{"compare": name, "map": what, "text": map_name(name, what),
                 "about": "%s: %s" % (" / ".join(map_look(what, number)[0]), limits)
                 if limits else "No voxel", "chosen": self._glm_same((name, what), now),
                 "beside": beside}
                for name, what, number, limits, beside in out]

    def _follow_clusters_by(self) -> None:
        """With the atlas taken away the clusters are those of connected voxels again, and regions
        that are not there are not chosen (for ``changed`` only)."""
        fields = self._vals().get("glm") if self.key is not None else None
        if not fields or self.glm_result() is not None or not self.can_change("glm"):
            return
        regions = self._rest_regions()
        if fields.get("clusters_by") == "region" and not regions:
            self._set_quietly("clusters_by", "voxels")
        chosen = fields.get("cluster_regions")
        if chosen and regions and not set(chosen) <= set(regions):
            self._set_quietly("cluster_regions", None)

    def _set_quietly(self, name: str, value: Any) -> None:
        self._loaded.steps.choose(self.key, "glm", name, value)
        self._vals()["glm"][name] = value

    def _follow_glm(self) -> None:
        """The curves after any change (for ``changed`` only)."""
        self._follow_clusters_by()
        self._glm_due = True
        if self.glm_curves() is None:
            self._glm_curve = None

    def _glm_choice(self) -> tuple:
        """What the drawn map depends on, beside the result."""
        kept = self.glm_result()
        return self._glm_now() + (self.glm_fields()["smallest"],
                                  kept is not None and self._glm_alone(kept))

    def _glm_overlay(self) -> Optional[Dict[str, Any]]:
        kept = self.glm_result()
        if kept is None or not self._glm_alone(kept):
            return None
        return self._glm_layer(kept, *self._glm_now())

    def glm_lines(self) -> str:
        """What the step says under its fields: voxels, limits of the map, warnings, errors."""
        kept = self.glm_result()
        lines = self._four_head(kept, self.glm_missing())
        if kept is not None:
            found, chosen = self.glm_map(), self.glm_shown()
            if not found["there"]:
                lines.append(Say.NOT_SAVED % dict(MAPS)[found["map"]])
            elif not any(one["chosen"] for one in chosen):
                lines.append(Say.MAP_OFF)
            elif found["low"] is None:
                lines.append("No voxel passes the threshold")
            else:
                number = next((one[2] for one in self._glm_beside(kept)
                               if self._glm_same(one, self._glm_now())), self._glm_now()[2])
                lines.append("Map: %s %.3g to %.3g%s, %d voxels" % (
                    dict(MAPS)[found["map"]], found["low"], found["high"],
                    " (%s: the same below 0)" % map_look(found["map"], number)[1]
                    if found["negative"] and found["map"] not in _ONE_WAY else "", found["voxels"]))
            settings = kept.result.settings
            if not settings.averaged:
                self._told("averaged", "")
            if not settings.two_sided:
                lines.append("One-sided: only above 0")
            if settings.averaged:
                from .analysis import AVERAGED_NOTE

                lines.append(self._told("averaged", short(
                    Say.AVERAGED, "fMRI, GLM on the averaged block: %s." % AVERAGED_NOTE)))
            by_hand, least = self.glm_fields()["smallest"], kept.result.min_cluster
            if settings.clusters_by == "region":
                outside = kept.result.record.get("modules", {}).get("clusters", {}).get(
                    "no_region", {}).get(found["name"])
                if outside:
                    lines.append(Say.NO_REGION % outside)
            if (by_hand is not None or least > 1) and (
                    settings.clusters_by != "region" or settings.drop_small_parts):
                larger = by_hand is not None and by_hand > least
                lines.append(self._told("smallest", short(
                    Say.SMALLEST % (by_hand if larger else least) + Say.BY_HAND * larger,
                    "Smallest cluster: " + smallest_text(by_hand, least))))
            lines += kept.warnings
        return "\n".join(t for t in lines + [kept and self._four_draw_error, self.message4] if t)

    # -- clusters -------------------------------------------------------------

    def _shown_clusters(self, kept: GlmResult, name: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """(labels, table) of the clusters of a comparison that are not below the smallest size: that
        of the correction, or a larger one set by hand."""
        return shown_clusters(kept.result, name, self.glm_fields()["smallest"] or 1)

    def glm_table(self) -> List[Dict[str, Any]]:
        """The clusters of the comparison, largest first or as sorted: size, mm3, peak z, voxel in
        the viewer."""
        kept = self.glm_result()
        if kept is None:
            return []
        try:
            grid: Optional[np.ndarray] = self._four_grid(kept)[1]
        except Exception:  # noqa: BLE001 - the scan is not shown: its places are not known
            grid = None
        fields = self.glm_fields()
        return sorted_clusters(cluster_rows(
            kept, self._shown_clusters(kept, fields["compare"])[1], grid), fields["sort"])

    def glm_regions(self) -> List[Dict[str, Any]]:
        """The regions of the atlas in the cluster under the crosshair, largest first: "label",
        "name", "voxels"; last, with the label 0, its voxels in no region. [] without either."""
        kept = self.glm_result()
        if kept is None:
            return []
        try:
            labels, names, _why = self._regions_of(kept)
            found = None if labels is None else self._crosshair_voxel(kept)
            if found is None or found[2]:
                return []
            clusters = self._shown_clusters(kept, self.glm_fields()["compare"])[0]
        except Exception:  # noqa: BLE001 - the curves say why
            logger.debug("no regions of a cluster", exc_info=True)
            return []
        number = clusters[found[1]]
        if not number:
            return []
        there = clusters == number
        return cluster_regions(clusters[there], labels[there], names)[int(number)]

    def show_cluster(self, row: int) -> None:
        """Move the crosshair to the peak, or the centroid, of a cluster of the table."""
        table = self.glm_table()
        if not 0 <= row < len(table):
            return
        self.message4 = self._four_elsewhere()
        fields = self.glm_fields()
        centroid = fields["goto"] == "centroid"
        at = table[row]["centroid" if centroid else "at"]
        if not self.message4 and at is not None:
            try:
                self.api.view.crosshair = at
                if centroid:
                    kept = self.glm_result()
                    labels, rows = self._shown_clusters(kept, fields["compare"])
                    one = next(r for r in rows if r["label"] == table[row]["label"])
                    if centroid_outside(labels, one):
                        self.message4 = Say.CENTROID_OUT
            except Exception as exc:  # noqa: BLE001 - said in plain words
                self.message4 = "The crosshair could not be moved: %s." % exc
        self._glm_due = True
        self.on_change()

    # -- clusters by atlas region, and as a label layer ---------------------------

    def cluster_region_options(self) -> List[Tuple[int, str]]:
        """(label, name) of the atlas regions that clusters can be made of, by name; [] without
        atlas labels."""
        return sorted(self._rest_regions().items(), key=lambda one: one[1].lower())

    def make_cluster_layer(self) -> None:
        """Give the shown clusters of the comparison to the viewer as an editable label layer with
        their names and colors. The layer is the user's: the window changes and removes it no
        more."""
        kept = self.glm_result()
        if kept is None:
            return
        compare = self.glm_fields()["compare"]
        try:
            labels, rows = self._shown_clusters(kept, compare)
            why = "Requires: cluster" if not rows else self._four_elsewhere()
            if why:
                self.message4 = why
                self.on_change()
                return
            from .window_model import _regrid

            shape, affine, shown = self._four_grid(kept)
            data = np.asarray(_regrid(labels, kept.affine, shape, affine)).astype(np.int32)
            layers = self.api.layers
            name = "Clusters: %s" % compare
            lid = self._in_force(kept, layers.add_overlay, data, shown, name=name, kind="label",
                                 editable=True, alpha=0.6)
            if lid is None:
                return
            names = cluster_names(rows)
            atlas = None if self._loaded.atlas is None else self.atlas()
            colors = cluster_colors(rows, getattr(atlas, "colors", None) or {})
            there = set(np.unique(data))  # a cluster that the grid of the viewer lost has no entry
            for number in (n for n in names if n in there):
                layers.set_label_name(lid, number, names[number])
                layers.set_label_color(lid, number, colors[number])
            try:
                self._viewer_control().select_layer(lid)
            except Exception:  # noqa: BLE001 - then the user selects it
                logger.debug("the layer was not selected", exc_info=True)
            self.message4 = "Label layer made: %s" % name
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 4: label layer", exc_info=True)
            self.message4 = "The label layer was not made: %s." % str(exc).rstrip(".")
        self.changed()

    # -- the place the curves are of ----------------------------------------------

    def _atlas_way(self) -> Optional[tuple]:
        """The first five arguments of :func:`atlas_regions` for the shown scan, None without an
        aligned atlas."""
        names = self._rest_regions()
        if not names:
            return None
        atlas = self.atlas()
        return (atlas.labels, atlas.affine, names, self._loaded.t2a["matrix"],
                self._s2a(self.key)["matrix"])

    def _regions_of(self, kept: GlmResult) -> Tuple[Optional[np.ndarray], Dict[int, str], str]:
        """What :func:`atlas_regions` gives for a result; one that was opened is looked at here."""
        if kept.regions is None:
            way = self._atlas_way()
            if way is None:
                return None, {}, "Requires: atlas"
            kept.regions = atlas_regions(*way, kept.mask, kept.affine)
        return kept.regions

    def _roi(self) -> Optional[Dict[str, Any]]:
        """The ROI that is selected in the viewer, else the one drawn last; None without any."""
        try:
            rois = self.api.rois
            drawn = [roi for roi in rois.list() if roi["n"]]
            return next((roi for roi in drawn if roi["id"] == rois.selected),
                        drawn[-1] if drawn else None)
        except Exception:  # noqa: BLE001 - a viewer without ROIs
            logger.debug("no ROIs", exc_info=True)
            return None

    def _roi_drawn(self, kept: GlmResult, roi: Dict[str, Any]) -> np.ndarray:
        """The voxels of a ROI of the viewer on the grid of the result; ValueError when it is of
        another grid."""
        from .window_model import _regrid

        shape, affine, _shown = self._four_grid(kept)
        return _regrid(roi_voxels(roi, shape), affine, kept.mask.shape, kept.affine)

    def _roi_need(self, kept: GlmResult) -> str:
        """What the choice "ROI" requires while the viewer shows the scan, "" when it can be
        chosen. Why a ROI of another grid cannot be used is said in the line of the curves."""
        roi = self._roi()
        if roi is None:
            return "Requires: ROI drawn in the viewer"
        try:
            if self._not_yet(self.key) or (self._roi_drawn(kept, roi) & kept.mask).any():
                return ""
        except Exception:  # noqa: BLE001 - said when it is chosen
            logger.debug("a ROI that cannot be used", exc_info=True)
            return ""
        return "Requires: ROI on the voxels used"

    def curve_options(self) -> Dict[str, List[Tuple[str, ...]]]:
        """"curves": (value, text, what it requires, "" when it can be chosen); "region": (value,
        text) of the regions on the scan. Both are empty without a result."""
        kept = self.glm_result()
        if kept is None:
            return {"curves": [], "region": []}
        _labels, names, atlas = self._regions_of(kept)
        cluster = "" if self._shown_clusters(kept, self.glm_fields()["compare"])[1] \
            else "Requires: cluster"
        needs = {"cluster": cluster, "region": atlas, "part": cluster or atlas,
                 "roi": self._four_elsewhere() or self._roi_need(kept)}
        return {"curves": [(value, text, needs.get(value, "")) for value, text in _PLACES],
                "region": [("", "at the crosshair")] + [
                    (str(n), name) for n, name in sorted(names.items(), key=lambda one: one[1])]}

    def _curve_place(self, kept: GlmResult) -> Optional[Dict[str, Any]]:
        """The place the curves are to be of; None while the viewer still changes its image.

        "where" is a voxel or a mask on the grid of the result, None when "line" says why there is
        no curve; "same" tells one place from another; "title" names it with its voxels for the
        window, "name" and "note" go into its table.
        """
        fields = self.glm_fields()
        what, compare = fields["curves"], fields["compare"]
        out: Dict[str, Any] = {"what": what, "at": None, "voxel": None, "line": "", "where": None,
                               "name": "", "title": "", "note": "", "same": (what,)}

        def no(line: str) -> Dict[str, Any]:
            return dict(out, line=line, same=(what, out["at"], line))

        need = {value: why for value, _text, why in self.curve_options()["curves"]}[what]
        if need:
            return no(need)
        labels, names, _why = self._regions_of(kept)
        label = int(fields["region"] or 0) if what in ("region", "part") else 0
        if label and label not in names:
            return no("%s has no voxel on this scan." % self._rest_regions().get(
                label, "The region %d" % label))
        if what == "roi":
            return self._roi_place(kept, out)
        if what != "region" or not label:  # it is what lies under the crosshair
            found = self._crosshair_voxel(kept)
            if found is None:
                return None
            out["at"], out["voxel"], line = found
            if what == "voxel" and out["at"] is not None:
                out["name"] = out["title"] = "Voxel %d, %d, %d" % out["at"]
            if line:
                return no(line)
        if what == "voxel":
            return dict(out, where=out["voxel"], same=(what, out["at"], out["voxel"]))
        if what in ("region", "part") and not label:
            label = int(labels[out["voxel"]])
            if not label:
                return no("The crosshair is in no region of the atlas.")
        if what == "region":
            where, name, same = labels == label, names[label], (what, label)
            title = name
        else:
            clusters, _table = self._shown_clusters(kept, compare)
            number = int(clusters[out["voxel"]])
            if not number:
                return no(Say.NO_CLUSTER)
            where, title = clusters == number, "Cluster %d" % number
            name = "%s of %s" % (title, compare)
            same = (what, compare, number, label)
            if what == "part":
                where = where & (labels == label)
                name, title = ("%s in %s" % (text, names[label]) for text in (name, title))
                if not where.any():
                    return no("%s has no voxel of this cluster." % names[label])
        return dict(out, where=where, name=name, same=same,
                    note="" if what == "region" else NOT_A_TEST,
                    title="%s, %s" % (title, _voxels_text(where)))

    def _roi_place(self, kept: GlmResult, out: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """:meth:`_curve_place` of the ROI of the viewer."""
        if self._not_yet(self.key):
            return None
        roi = self._roi()
        name = "ROI %s" % str(roi["id"]).lstrip("R")
        try:
            drawn = self._roi_drawn(kept, roi)
        except ValueError as exc:
            line = self._told("curves", said(name + " cannot be used: %s.", exc))
            return dict(out, line=line, same=("roi", line))
        where = drawn & kept.mask
        if not where.any():
            line = "%s is outside the voxels used." % name
            return dict(out, line=line, same=("roi", line))
        title = "%s, %s" % (name, _voxels_text(where))
        if where.sum() < drawn.sum():
            title += " (%d drawn)" % drawn.sum()
        return dict(out, where=where, name=name, title=title, same=("roi", name, where.tobytes()))

    # -- the curves -----------------------------------------------------------------

    def glm_panel(self) -> bool:
        """Whether the results panel shows the curves of the GLM."""
        return self.mode == "task" and self.four_panel()

    def glm_curves(self) -> Optional[Dict[str, Any]]:
        """The last curves, None when they are of a result that is not shown any more.

        The entries of :meth:`_curve_place` and :func:`place_curves`; "fit" is None when there are
        no curves, and "line" says why.
        """
        found = self._glm_curve
        if found is None or found["kept"] is not self.glm_result():
            return None
        marks = self.event_marks()
        if marks_of(found.get("marks")) != marks:  # another picture of the same curves
            found = self._glm_curve = dict(found, marks=marks)
        return found

    def _glm_moved(self) -> None:
        self._glm_due, self._glm_time = True, time.monotonic()

    def _on_rois(self, **_payload: Any) -> None:
        """A ROI of the viewer was drawn, changed, removed or selected."""
        def moved() -> None:
            if self.glm_panel():
                self._glm_moved()
                self.on_change()  # the choice can be gray now, or not any more

        self._in_viewer(moved)

    def glm_tick(self) -> None:
        """Follow the crosshair while the results are open, once it has come to rest."""
        if (self._glm_due and self.results_open and not self._reading and self.hand is None
                and time.monotonic() - self._glm_time >= _CURVE_PAUSE and self.glm_panel()):
            self.make_glm_curves()

    def make_glm_curves(self) -> None:
        """The series, the fit and the average around the events of the chosen place; those of a
        large one are made in a thread, and the former curves stay until it ends."""
        kept, before = self.glm_result(), self.glm_curves()
        self._glm_time, self._glm_due = time.monotonic(), False
        if kept is None:
            return
        if self._glm_job is not None:  # the present place follows when it has ended
            self._glm_due = True
            return
        made: Dict[str, Any] = {"kept": kept, "at": None, "line": "", "fit": None, "around": None,
                                "model": None, "title": "", "note": "", "same": None}
        try:
            place = self._curve_place(kept)
            if place is None:
                self._glm_due = True  # an image that is still changing sends no further event
                return
            made.update(place)
            if before is not None and before["same"] == made["same"]:
                return
            if not made["line"]:
                self._told("curves", "")
                where = made["where"]
                count = where.sum() if isinstance(where, np.ndarray) else 1
                if count * kept.result.keep.size > _AT_ONCE:
                    self._curves_later(kept, made)
                    return
                made.update(place_curves(kept.result, where))
        except Exception as exc:  # noqa: BLE001 - said in plain words
            self._no_curves(made, exc)
        self._glm_curve = made
        self.on_change()

    def _no_curves(self, made: Dict[str, Any], error: BaseException) -> None:
        logger.warning("step 4: %s", error, exc_info=error)
        line = self._told("curves", said("The curves cannot be made: %s.", error))
        made.update(line=line, fit=None, around=None, model=None, note="", same=None)

    def _curves_later(self, kept: GlmResult, made: Dict[str, Any]) -> None:
        """Make the curves of ``made`` in a thread."""
        token = self._glm_job = object()

        def done(found: Any, error: Optional[BaseException]) -> None:
            if self._glm_job is token:
                self._glm_job = None
            if kept is not self.glm_result():
                return
            if error is not None:
                self._no_curves(made, error)
            else:
                made.update(found)
            self._glm_curve = made
            self.on_change()

        def canceled() -> None:
            self._glm_job = None

        self.run("Making the curves of %s..." % made["title"], None,
                 lambda stop: place_curves(kept.result, made["where"]), done)
        self._jobs[-1].on_cancel = canceled
        self.on_change()

    # -- the places that are kept for "Save" ------------------------------------------

    def _kept_id(self, found: Dict[str, Any]) -> str:
        """The id of the voxels of shown curves and of how they were chosen."""
        from .window_model import _content_id

        where = found["where"]
        if not isinstance(where, np.ndarray):
            return _content_id("voxel", [int(v) for v in where])
        return _content_id(found["what"], found["name"], np.packbits(where))

    def curves_kept(self) -> bool:
        """Whether the shown curves go with "Save"."""
        found = self.glm_curves()
        return found is not None and found["fit"] is not None and (
            self._kept_id(found) in [one.of for one in found["kept"].places])

    def keep_curves(self, on: bool) -> None:
        """"Keep": the shown curves around the events go with "Save" as a table; not ``on``: they do
        not any more."""
        from .window_model import _content_id

        found = self.glm_curves()
        if found is None or found["fit"] is None or on == self.curves_kept():
            return
        kept, of = found["kept"], self._kept_id(found)
        if not on:
            kept.places = tuple(one for one in kept.places if one.of != of)
            self.changed()
            return
        name, number = found["name"], 2
        while name in [one.place for one in kept.places]:  # a ROI was drawn anew
            name, number = "%s (%d)" % (found["name"], number), number + 1
        voxels = int(found["where"].sum()) if found["what"] != "voxel" else 1
        around, model = found["around"], found["model"]
        rows: List[List[Any]] = []
        note = [found["note"]] if found["note"] else []
        for condition, curve in sorted(around.conditions.items()):
            fitted = np.full(around.time.size, np.nan) if model is None \
                else model.conditions[condition]["mean"]
            rows += [[name, voxels, condition, float(t), float(m), float(s), int(n),
                      float(f)] + note
                     for t, m, s, n, f in zip(around.time, curve["mean"], curve["sem"],
                                              curve["n"], fitted)]
        where = np.zeros(kept.mask.shape, dtype=bool)
        where[found["where"]] = True  # a mask, or the index of a voxel
        kept.places += (KeptPlace(name, voxels, of, _content_id(of, repr(rows)), rows,
                                  np.flatnonzero(where)),)
        self.changed()
