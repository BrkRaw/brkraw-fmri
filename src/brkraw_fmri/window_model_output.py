"""Step 5 of the fMRI window: the locked results of a scan saved, and opened again. No Tk here.

:class:`StepOutput` is a part of :class:`brkraw_fmri.window_model.FmriModel`. Every file is
written by :mod:`brkraw_fmri.output` and read by :mod:`brkraw_fmri.output_read`. A save holds the
steps that are locked for the shown scan: the mask and atlas of the study with the alignments
(1_mask-atlas), the series of step 2 (2_preprocess) and the result of step 4 (4_glm or 4_maps).
The reports of step 3 that still hold go with them, before and after preprocessing apart (3_qc).
Every comparison of the GLM has a PDF beside its maps, a :class:`GlmReport` drawn by
:mod:`brkraw_fmri.quality_pdf`: it shows what the window shows of it, and the kept curves.
The settings of each step name the scan and what was chosen; numbers that belong to an image (its
exact affine, the design, the tables) are in the JSON file beside it.

"Open saved" reads first and then puts back what is intact: the newest intact save, else of a
damaged one the steps before the first that is not as it was saved or cannot be read. What is left
out is named in the Log of the viewer. No analysis is computed. The reports of the data quality are
not put back.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import threading
import uuid
from dataclasses import dataclass, field, replace
from dataclasses import fields as fields_of
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import (
    AbstractSet,
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from . import output, output_read, quality_pdf
from .hrf import from_preset_record, from_record, from_settings, shape_text
from .session import DONE, LOOK
from .window_lock import LOCKED, TITLES
from .window_model_analysis import (
    AVERAGE_HELP,
    average_condition,
    average_images,
    MAPS,
    MAP_COLORS,
    MARK_DEFAULTS,
    NOT_A_TEST,
    PLACE_COLUMNS,
    SESSION_STEP,
    WHOLE_MODEL,
    GlmResult,
    KeptPlace,
    Say,
    _moved,
    applied_response,
    CLUSTERS_BY,
    cluster_regions,
    cluster_rows,
    cluster_texts,
    joined,
    map_look,
    marks_of,
    place_curves,
    reason,
    said,
    short,
    shown_clusters,
    sorted_clusters,
    shown_map,
    smallest_text,
    whole,
)
from .window_model_quality import (
    AFTER,
    BEFORE,
    QualityReport,
    SavedPictures,
    _pictures,
    report_curves,
    report_record,
)
from .window_model_rest import (
    RestMaps,
    SeedMap,
    kept_result,
    map_colors,
    shown_series,
    specificity_of,
    specificity_table,
    write_kept,
)

logger = logging.getLogger(__name__)

__all__ = ["StepOutput", "GlmReport", "PlaceReport", "GlmView", "glm_reports", "study_subject",
           "NAMES", "ALSO"]

#: The names that can be changed, with their text in the window.
NAMES = (("subject", "Subject"), ("session", "Session"), ("task", "Task"), ("run", "Run"))
#: The files that "Save" can write beside the usual ones: (name, text, help). None by default.
ALSO = (("report_png", "Report pages as PNG",
         "Every page of each PDF report is saved as a PNG picture too."),
        ("matrix_png", "Matrix as PNG",
         "Resting state: the matrix of the regions is saved as a picture\n"
         "with the names of the labels."),
        ("series_csv", "Label time series as CSV",
         "Resting state: the time in seconds and one column for the series\n"
         "of each label, under its name."),
        ("average_4d", "Event average as 4D images",
         "Save the GLM event average and SEM for each condition as 4D images.\n"
         + AVERAGE_HELP))
_REPORT_PNG, _MATRIX_PNG, _SERIES_CSV, _AVERAGE_4D = (name for name, _text, _tip in ALSO)
_TIME = "time_s"  # the first column of the CSV
_AVERAGE_IS = ("Made voxel by voxel. The mean of this image over a region is not the curve of the "
               "region, which is the percent change of the mean series of the region.")
_NO_SEM = " No SEM of the event average of %s: one event was used."
_SAVING = "Saving..."
NOT_FINISHED = " (not finished, cannot be saved yet: "  # after the name of an unsaved scan
_VERSION = 1  # of what the settings and sidecars hold for the window
_MASK, _PRE, _QC = "1_mask-atlas", "2_preprocess", "3_qc"
_STAGES = {BEFORE: "before", AFTER: "after"}  # as output.py names them; also the slots of a save
_FOUR = {"glm": "4_glm", "rest": "4_maps"}
_STATS = ("effect", "t", "z", "p")
#: The maps of the whole model of a GLM: (key, what it is).
_WHOLE = (("r2", "R2 of the whole model: the share of the variance around the mean that it explains"),
          ("residual_sd", "standard deviation of what the whole model leaves, in the unit of the data "
                          "of the fit"))
_REST_MAPS = ("alff", "falff", "reho")
_VARIANTS = ("without_gsr", "with_gsr")
_PARTS = ("mask", "atlas", "align", "preprocess", "glm", "rest")
_NOTE = ("note",)  # the last column of the table of a cluster
_NOT_CHOSEN = ("note", "low_chosen")  # of the fields of step 2
_NOTHING = "nothing saved of %s in %s is intact, see the log"
_LACKS = "%s, from which it was computed, is missing"


def study_subject(loader: Any) -> str:
    """The subject id a study gives, "" when it gives none."""
    try:
        return str((loader.subject or {})["Subject"]["ID"] or "")
    except Exception:  # noqa: BLE001 - then the name of the folder is proposed
        return ""


def _letters(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(text or ""))


def _tags(names: Sequence[str]) -> Dict[str, str]:
    """name -> letters and digits for a file name, no two the same whatever their case."""
    out: Dict[str, str] = {}
    used = set()
    for name in names:
        first = tag = _letters(name.replace(">", "Vs"))[:40] or "unnamed"
        number = 2
        while tag.casefold() in used:
            tag, number = "%s%d" % (first, number), number + 1
        used.add(tag.casefold())
        out[name] = tag
    return out


def _image(data: Any, affine: Any, **facts: Any) -> Tuple[Any, Any, Dict[str, Any]]:
    """An image for output.save_scan; a NIfTI keeps its affine with seven digits, the facts all."""
    return data, affine, dict(facts, affine=np.asarray(affine, dtype=float).tolist())


def _whole_numbers(labels: np.ndarray) -> np.ndarray:
    """Labels as integers: float32 cannot hold the label numbers of some atlases."""
    return labels if labels.dtype.kind in "iu" else np.rint(labels).astype(np.int64)


def _way(found: Optional[Mapping[str, Any]], held: Optional[Mapping[str, Any]]
         ) -> Optional[Dict[str, Any]]:
    """An alignment as plain data."""
    if found is None:
        return None
    return {"matrix": found["matrix"].tolist(), "how": found["how"], "moved": found["moved"],
            "warnings": list(found["warnings"]), "from": found["from"],
            "niseg": (held or {}).get("niseg")}


# -- what is written ---------------------------------------------------------------


def _held_mask(held: Mapping[str, Any], master: Any) -> Dict[str, Any]:
    """The result of the lock of the mask, with the label and the niseg record of the mask as it is
    now: "Open saved" restores them without a new lock."""
    out = {name: value for name, value in held.items() if name not in ("label", "niseg")}
    out.update({name: getattr(master, name) for name in ("label", "niseg") if getattr(master, name)})
    return out


class _Files:
    """The files of one step and which one holds what."""

    def __init__(self, stem: str) -> None:
        self.stem = stem
        self.files: Dict[str, Any] = {}
        self.names: Dict[str, str] = {}
        self.facts: Dict[str, Any] = {}  # what making them found, for the record of the step

    def add(self, role: str, name: str, value: Any) -> None:
        """``name``: of output.file_name, or what follows the entities of the scan."""
        if not name.rsplit("/", 1)[-1].startswith(self.stem + "_"):
            name = "%s_%s" % (self.stem, name)
        self.names[role], self.files[name] = name, value


def _mask_files(stem: str, part: Mapping[str, Any]) -> _Files:
    out, master, atlas = _Files(stem), part["master"], part["atlas"]
    out.add("mask", "space-anat_desc-brain_mask.nii.gz", _image(master.mask, master.affine))
    out.add("anatomy", "space-anat_boldref.nii.gz", _image(master.image, master.affine))
    if part["brain"] is not None:
        out.add("brain", "desc-brain_mask.nii.gz", _image(part["brain"][0], part["brain"][1]))
    if atlas is not None:
        name = "space-atlas_atlas-%s_dseg.nii.gz" % _tags([atlas.name])[atlas.name]
        table = None if atlas.table is None else {str(k): v for k, v in atlas.table.items()}
        out.add("atlas", name, _image(
            _whole_numbers(atlas.labels), atlas.affine, table=table,
            colors={str(k): list(v) for k, v in atlas.colors.items()}))
        if atlas.mask is not None:
            out.add("atlas mask", "space-atlas_desc-brain_mask.nii.gz",
                    _image(atlas.mask, atlas.mask_affine))
    return out


def _series_files(stem: str, part: Mapping[str, Any]) -> _Files:
    """The series of step 2, from its files in the cache."""
    file = Path(part["file"])
    kept = kept_result(file)
    meta = kept.meta
    if "more" in meta:  # resting state
        series = {name: kept.series(name) for name in meta["more"]}
    else:
        series = {"series": kept.shown()}
    normalized = None if "more" in meta else shown_series(str(file))
    if normalized is not None:  # of a task: what is shown; "series" is what the GLM reads
        series["normalized"] = normalized
    facts = dict(part["facts"], cache={k: meta[k] for k in ("record", "niseg") if k in meta})
    out = _Files(stem)
    for role, name in (("series", output.file_name(stem, "preproc")),
                       ("cleaned", output.file_name(stem, "clean")),
                       ("unsmoothed", "desc-unsmoothed_bold.nii.gz"),
                       ("normalized", "desc-normalized_bold.nii.gz")):
        if role in series:
            out.add(role, name, _image(series[role], meta["affine"], tr_s=float(meta["tr"]),
                                       **(facts if role == "series" else {})))
    return out


def _also_text(also: AbstractSet[str]) -> str:
    """The chosen extra files in words, "" without any."""
    return ", ".join(text for name, text, _tip in ALSO if name in also)


def _add_bytes(out: _Files, role: str, name: str, data: bytes) -> None:
    out.add(role, name, lambda path: path.write_bytes(data))


def _add_pages(out: _Files, role: str, name: Callable[[int], str],
               figures: Callable[[], List[Any]], no_pdf: Mapping[str, str], no_png: Dict[str, str],
               key: str) -> None:
    """The pages of the PDF of ``key`` as PNG, the page ``n`` in the file ``name(n)``; ``no_png``
    gets what has none -> why: that never stops the save."""
    what = "the report pages of %s" % key
    if key in no_pdf:
        no_png[what] = no_pdf[key]
        return
    try:
        pages = quality_pdf.png(figures())
    except Exception as exc:  # noqa: BLE001 - said beside what was saved
        logger.warning("step 5: %s", exc, exc_info=True)
        no_png[what] = str(exc).rstrip(".") or type(exc).__name__
        return
    for number, data in enumerate(pages, 1):
        _add_bytes(out, "png %s %d" % (role, number), name(number), data)


def _add_average(out: _Files, kept: GlmResult, view: GlmView) -> None:
    """The average around the events of every condition and its SEM, as 4D images."""
    try:
        made = average_images(kept.result, stop=view.halt.get("stop"))
    except ValueError as exc:
        view.no_png["the event average"] = str(exc)
        return
    tags = _tags(sorted(kept.result.model.counts))
    single = [name for name, image in made["images"].items() if image["used"] < 2]
    if single:
        out.facts["no_sem"] = single
    for name, image in made["images"].items():
        for kind, desc in (("mean", "eventAverage"), ("sem", "eventAverageSem")):
            if kind in image:
                out.add("average %s %s" % (kind, name),
                        "condition-%s_desc-%s_statmap.nii.gz" % (tags[name], desc),
                        _image(image[kind], kept.affine, tr_s=made["tr"], Condition=name,
                               Description=_AVERAGE_IS, Events=image["used"],
                               TimesFromEvent=[float(t) for t in made["time"]]))


def _quality_files(stem: str, reports: Mapping[str, QualityReport], scan: str,
                   chosen: Mapping[str, Any], no_pdf: Dict[str, str],
                   also: AbstractSet[str] = frozenset(),
                   no_png: Optional[Dict[str, str]] = None) -> _Files:
    """The reports of step 3; ``no_pdf`` gets stage -> why when a PDF cannot be made: that never
    stops the save of the results. The bytes of a PDF are complete here, before anything is
    written."""
    out = _Files(stem)
    for stage, report in reports.items():
        name = _STAGES[stage]
        out.add("report " + name, output.file_name(stem, "qc", stage=name),
                output._json_text(report_record(report)))
        out.add("curves " + name, "figures/%s_desc-qc%s_curves.tsv" % (stem, name),
                report_curves(report))
        tsnr = report.items["tsnr_map"].value
        if tsnr is not None:
            out.add("tsnr " + name, "desc-qc%s_tsnr_map.nii.gz" % name, _image(
                tsnr, report.affine, Description=Say.TSNR % stage,
                Method="mean over standard deviation of the detrended series%s" % (
                    " (smoothed)" if report.smoothed else "")))
        drawn = report if not also else replace(report, notes=tuple(report.notes) + (
            "Files chosen in step 5: %s." % _also_text(also),))
        _add_pdf(out, name, output.file_name(stem, "page", stage=name, name="report", ext="pdf"),
                 lambda r=drawn: quality_pdf.write(r, scan, stem, chosen), no_pdf, stage)
        if _REPORT_PNG in also:
            _add_pages(out, name, lambda n, s=name: output.file_name(
                stem, "page", stage=s, name="report%d" % n, ext="png"),
                lambda r=drawn: quality_pdf.pages(r, scan, stem, chosen), no_pdf,
                {} if no_png is None else no_png, stage)
    return out


def _add_pdf(out: _Files, role: str, name: str, write: Callable[[], bytes], no_pdf: Dict[str, str],
             key: str) -> None:
    """The file of a PDF; ``no_pdf`` gets ``key`` -> why when ``write()`` cannot make it."""
    pdf = b""
    try:
        why = quality_pdf.missing()
        if not why:
            pdf = write()
    except Exception as exc:  # noqa: BLE001 - said beside what was saved
        logger.warning("step 5: %s", exc, exc_info=True)
        why = str(exc) or type(exc).__name__
    if why:
        no_pdf[key] = why.rstrip(".")
    else:
        out.add("pdf " + role, name, lambda path: path.write_bytes(pdf))


# -- the PDF of the GLM --------------------------------------------------------------

@dataclass(eq=False)
class GlmView:
    """What the window shows of a result of the GLM, taken in its thread for the PDF."""

    scan: str  # its name in a sentence
    position: str
    what: str  # of MAPS
    smallest: Optional[int]  # voxels, by hand
    grid: Optional[np.ndarray]  # the affine of the viewer, for the places of the peaks
    regions: Tuple[Optional[np.ndarray], Dict[int, str], str]  # of atlas_regions
    chosen: Mapping[str, Any]  # of quality_pdf.settings
    no_pdf: Dict[str, str]  # comparison -> why it has no PDF
    shown: Optional[Tuple[str, ...]] = None  # the maps on the scan, if not the chosen one alone
    rare: Sequence[Tuple[str, str]] = ()  # of FmriModel._choice_facts
    marks: Optional[Mapping[str, str]] = None  # plot -> how the curves show the events
    also: FrozenSet[str] = frozenset()  # the extra files of step 5, of ALSO
    no_png: Dict[str, str] = field(default_factory=dict)  # what has no PNG -> why
    halt: Dict[str, Any] = field(default_factory=dict)  # "stop": the cancel of the save
    sort: Optional[Sequence[Any]] = None  # of the table of the clusters
    goto: str = "peak"  # where a click on its row goes


@dataclass(eq=False)
class PlaceReport:
    """The curves of one place for the PDF; ``curves`` is None when ``line`` says why."""

    name: str
    voxels: int
    note: str
    why: str = ""  # it is there although it was not kept
    curves: Optional[Dict[str, Any]] = None  # of place_curves, with "kept" as in the window
    line: str = ""


@dataclass(eq=False)
class GlmReport:
    """One comparison of the GLM as the PDF shows it."""

    stage: str  # the comparison, in the head line of every page
    facts: List[Tuple[str, str]]
    clusters: List[Tuple[int, Tuple[str, str, str, str], Optional[List[Dict[str, Any]]]]]
    no_regions: str  # why the clusters have none
    mask: np.ndarray
    masked: bool
    affine: np.ndarray
    mean: np.ndarray
    data: np.ndarray  # the map of the window, NaN where it shows none
    window: Optional[Tuple[float, float]]  # of its colors, None: nothing is above the threshold
    negative: bool
    voxels: int
    unit: str
    threshold: float  # of z
    limit: Optional[float]  # where the colors begin: the threshold, or the smallest % change shown
    peak: Optional[Tuple[int, ...]]  # of the largest cluster
    places: List[PlaceReport]
    colors: Tuple[str, ...] = MAP_COLORS  # above 0 and below
    whole: bool = False  # the map is of the whole model, in all voxels used
    by_region: bool = False  # each cluster is an atlas region


def _position_words(record: Optional[Mapping[str, Any]]) -> str:
    """The position of the animal from the record of a save."""
    if record is None:
        return "that of the file"
    header, kinds = record["header"], {record["type"], record["header"]["type"] or record["type"]}

    def words(kind: str, pose: str) -> str:
        pose = pose.replace("_", " ") or "not recorded"
        return pose if len(kinds) == 1 else "%s, %s" % (kind, pose)

    own = words(record["type"], record["position"])
    if record["from"] == "header":
        return "%s (header)" % own
    beside = words(header["type"], header["position"])
    if record["from"] == "by hand":
        return "%s, set by hand (header: %s)" % (own, beside)
    # the viewer does not tell it
    return "not recorded" + (" (header: %s)" % beside if header["position"] else "")


def _response_facts(result: Any) -> List[Tuple[str, str]]:
    """The response of a result: its name, and all that is known of it when it was recorded."""
    each = result.settings.response.get("conditions")
    if "response" not in result.record:
        return [("Response", result.settings.response["name"] if each is None else ", ".join(
            "%s: %s" % (condition, one["name"]) for condition, one in each.items()))]
    found = applied_response(result)
    rows = [("Response", found.name), ("Parameters", found.parameters_text(result.tr)),
            ("Source", found.source_text()), ("Measured in", found.study_text()),
            ("Kernel", found.difference() or shape_text(found.spec))]
    return [row for row in rows if row[1]]


def _simulation_facts(r: Any) -> List[Tuple[str, str]]:
    """The chosen number of simulations behind the smallest cluster and p (FWE), also when none
    were made."""
    made = r.record.get("modules", {}).get("clusters", {}).get("simulation")
    return [("Simulations", "%d%s" % (r.settings.n_sim, "" if made else ", not used"))]


def _cluster_facts(r: Any, name: str, view: GlmView) -> List[Tuple[str, str]]:
    """What the clusters are, and how their table is sorted and clicked."""
    s = r.settings
    by_region = s.clusters_by == "region"
    regions = parts = "not used (connected voxels)"
    if by_region:
        names = {row["region"]: row["name"] for entry in r.clusters.values()
                 for row in entry["table"]}
        names.update(view.regions[1])
        regions = "all" if s.cluster_regions is None else ", ".join(
            names.get(n, "label %d" % n) for n in s.cluster_regions)
        parts = "dropped" if s.drop_small_parts else "kept"
    out = [("Clusters", dict(CLUSTERS_BY)[s.clusters_by]), ("Atlas regions", regions),
           ("Parts below the size", parts)]
    if by_region:
        outside = r.record.get("modules", {}).get("clusters", {}).get("no_region", {})
        out.append(("In no region", "%d voxels above the threshold" % outside.get(name, 0)))
    order = "largest first"
    if view.sort is not None:
        column = {"name": "region", "size": "voxels", "volume": "mm3", "peak": "peak z",
                  "at": "place", "p_fwe": "p (FWE)"}[view.sort[0]]
        order = "by %s, %s" % (column, "descending" if view.sort[1] else "ascending")
    return out + [("Table sorted", order), ("A click goes to", "the " + view.goto)]


def _model_facts(kept: GlmResult, name: str, view: GlmView, voxels: int) -> List[Tuple[str, str]]:
    r = kept.result
    s, record = r.settings, r.record
    smooth, first = record["preprocess_settings"]["smooth_mm"], record["leave_out"]
    least, out = view.smallest or 1, int((~r.keep).sum())
    left_out = ["the first %d" % first] * bool(first) + [
        "%d of the %d %s" % (out, r.keep.size, "after them" if first else "volumes")] * bool(out)
    sides = "two-sided: z above %.3g or below -%.3g" % (r.threshold, r.threshold) if s.two_sided \
        else "one-sided: z above %.3g, nothing below 0" % r.threshold
    averaged = []
    if s.averaged:
        from .analysis import AVERAGED_NOTE

        averaged = [("Averaged block", AVERAGED_NOTE)]
    maps = [("Maps on the scan", "; ".join(view.shown) or "none")] if view.shown is not None else []
    marks = marks_of(view.marks)
    if marks != MARK_DEFAULTS:
        maps.append(("Events in the curves", "average: %(average)s; run: %(run)s" % marks))
    if view.also:
        maps = maps + [("Files chosen in step 5", _also_text(view.also))]
    return [
        ("Scan", view.scan),
        ("Position", view.position)] + _response_facts(r) + [
        ("Contrast", name),
        ("Threshold", "p < %.6g, %s" % (s.p, sides))] + averaged + [
        ("Correction", s.correction + (
            " (alpha %.3g)" % s.cluster_alpha if s.correction == "cluster" else "")),
        ("Connectivity", "%d neighbors" % s.connectivity),
        ("Smallest cluster", "1 voxel" if max(least, r.min_cluster) == 1
         else smallest_text(view.smallest, r.min_cluster)),
        ] + _cluster_facts(r, name, view) + _simulation_facts(r) + [
        ("Smoothing", "%g mm" % smooth if smooth else "none"),
        ("Volumes left out", ", ".join(left_out) or "none"),
        ("Above the threshold", "%d of %d voxels (%s)" % (
            voxels, kept.voxels, "brain mask" if kept.masked
            else "no brain mask, voxels with signal"))] + maps + list(view.rare)


def _place_report(kept: GlmResult, where: np.ndarray, **about: Any) -> PlaceReport:
    try:
        return PlaceReport(curves=dict(place_curves(kept.result, where), kept=kept), **about)
    except ValueError as exc:
        return PlaceReport(line="The curves cannot be made: %s." % str(exc).rstrip("."), **about)


def _kept_reports(kept: GlmResult, places: Sequence[KeptPlace]) -> List[PlaceReport]:
    out = []
    for one in places:
        note = one.rows[0][len(PLACE_COLUMNS):]
        about = {"name": one.place, "voxels": one.voxels, "note": note[0] if note else ""}
        if one.at is None:
            out.append(PlaceReport(line="This save does not tell the voxels of the place: its "
                                        "curves are in its table.", **about))
            continue
        where = np.zeros(kept.mask.size, dtype=bool)
        where[one.at] = True
        out.append(_place_report(kept, where.reshape(kept.mask.shape), **about))
    return out


def glm_reports(kept: GlmResult, places: Sequence[KeptPlace], view: GlmView
                ) -> Callable[[str], GlmReport]:
    """A call (comparison) -> its :class:`GlmReport`. What all have in common is made once."""
    r, shared = kept.result, {}
    labels, names, why = view.regions

    def report(name: str) -> GlmReport:
        if not shared:
            made = _kept_reports(kept, places)
            shared.update(mean=_pictures(r.series, kept.mask, r.keep, None)[0], places=made)
        least = view.smallest or 1
        clusters, table = shown_clusters(r, name, least)
        found = shown_map(r, name, view.what, least)
        whole_model, passed = view.what in WHOLE_MODEL, int((clusters > 0).sum())
        by_region = r.settings.clusters_by == "region"
        if by_region:  # each cluster is a region: the table of the result names it
            regions: Optional[Dict[int, List[Dict[str, Any]]]] = {row["label"]: [
                {"label": row["region"], "name": row["name"], "voxels": row["size"]}]
                for row in table}
        else:
            regions = None if labels is None else cluster_regions(clusters, labels, names)
        rows = cluster_rows(kept, table, view.grid)
        curves = shared["places"]
        if not places and table:
            first = table[0]
            where = np.zeros(kept.mask.shape, dtype=bool)
            where[first["peak_ijk"]] = True
            at = cluster_texts(rows[0])[3]
            curves = [_place_report(
                kept, where, name="Peak of cluster %d of %s%s" % (
                    first["label"], name, at and ", voxel " + at),
                voxels=1, note=NOT_A_TEST, why="largest cluster, nothing was kept")]
        for one in curves:
            if one.curves is not None:
                one.curves["marks"] = marks_of(view.marks)
        return GlmReport(
            stage=name, facts=_model_facts(kept, name, view, passed),
            clusters=[(row["label"], cluster_texts(row),
                       None if regions is None else regions.get(row["label"]))
                      for row in sorted_clusters(rows, view.sort)],
            by_region=by_region,
            no_regions="no atlas" if why.startswith("Requires") else "no atlas on this scan",
            mask=kept.mask, masked=kept.masked, affine=kept.affine, mean=shared["mean"],
            data=found["data"], window=found["window"], negative=found["negative"],
            voxels=passed, unit=dict(MAPS)[view.what],
            threshold=r.threshold, limit=r.threshold if view.what == "z"
            else found["window"][0] if whole_model and found["window"] else found["low"],
            peak=table[0]["peak_ijk"] if table else None, places=curves,
            colors=map_look(view.what)[0], whole=whole_model)

    return report


def _used(out: _Files, kept: Any, result: Mapping[str, Any]) -> None:
    """The voxels used, with all that is no image of the result beside them."""
    out.add("used", "desc-used_mask.nii.gz", _image(
        kept.mask, kept.affine, Type="Brain" if kept.masked else "ROI", result=result))


def _runs(at: Optional[np.ndarray]) -> Optional[List[List[int]]]:
    """Rising indices as [first, how many] of each run."""
    if at is None:
        return None
    return [[int(part[0]), len(part)] for part in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)]


def _glm_files(stem: str, kept: GlmResult, places: Sequence[KeptPlace], view: GlmView) -> _Files:
    """The result with a PDF for each comparison and, one file each, the curves of the ``places``
    that were kept. A PDF that cannot be made never stops the save, as in :func:`_quality_files`."""
    out, r = _Files(stem), kept.result
    report = glm_reports(kept, places, view)
    model = {f.name: getattr(r.model, f.name) for f in fields_of(r.model) if f.name != "settings"}
    _used(out, kept, {
        "model": model, "settings": r.settings.as_dict(), "threshold": r.threshold,
        "min_cluster": r.min_cluster, "fwhm": r.fwhm, "average_reason": r.average_reason,
        "keep": r.keep, "voxel": r.voxel, "tr": r.tr, "reference": r.reference,
        "record": r.record, "contrasts": list(r.maps),
        "places": [{"place": one.place, "voxels": one.voxels, "of": one.of, "id": one.id,
                    "at": _runs(one.at)} for one in places]})
    tags = _tags([one.place for one in places])
    for one in places:
        # the last part is that of the average around the events, which the BIDS validator ignores
        out.add("place " + one.place, "place-%s_desc-perievent_timeseries.tsv" % tags[one.place],
                (one.rows, list(PLACE_COLUMNS + _NOTE)[:len(one.rows[0])]))
    for name, tag in _tags(list(r.maps)).items():
        for stat in _STATS:
            out.add("%s %s" % (stat, name),
                    output.file_name(stem, "statmap", contrast=tag, stat=stat),
                    _image(r.maps[name][stat], kept.affine))
        if name in r.more_maps.get("log10p", {}):
            out.add("log10p " + name, "contrast-%s_desc-log10p_statmap.nii.gz" % tag, _image(
                r.more_maps["log10p"][name], kept.affine, Description="-log10 of the p value, %s" % (
                    "two-sided" if r.settings.two_sided else "one-sided (above 0)")))
        out.add("clusters " + name, "contrast-%s_desc-clusters_statmap.nii.gz" % tag, _image(
            r.clusters[name]["labels"], kept.affine, table=r.clusters[name]["table"]))
        _add_pdf(out, name, "contrast-%s_desc-report.pdf" % tag, lambda n=name: quality_pdf.write_glm(
            report(n), view.scan, stem, view.chosen), view.no_pdf, name)
        if _REPORT_PNG in view.also:
            _add_pages(out, name, lambda n, t=tag: "contrast-%s_page-%d_desc-report.png" % (t, n),
                       lambda n=name: quality_pdf.glm_pages(
                           report(n), view.scan, stem, view.chosen),
                       view.no_pdf, view.no_png, name)
    if _AVERAGE_4D in view.also:
        _add_average(out, kept, view)
    for key, text in _WHOLE:
        if key in r.more_maps:
            out.add(key, "desc-%s_statmap.nii.gz" % _letters(key), _image(
                r.more_maps[key], kept.affine, Description=text))
    return out


def _write_csv(path: Path, names: Sequence[str], series: np.ndarray, times: np.ndarray) -> None:
    """The series of the labels, one column each under its name; "n/a" where there is no value."""
    with open(path, "w", encoding="utf-8", newline="") as out:
        table = csv.writer(out)  # it quotes a comma, a quote and a line break in a name
        table.writerow([_TIME, *names])
        for time, row in zip(times, np.asarray(series, dtype=float)):
            table.writerow([repr(float(time))] + [
                repr(float(value)) if np.isfinite(value) else "n/a" for value in row])


def _read_csv(path: Path) -> SimpleNamespace:
    """(names, series) of the CSV of :func:`_write_csv`."""
    with open(path, encoding="utf-8", newline="") as file:
        head, *rows = list(csv.reader(file))
    series = [[np.nan if value == "n/a" else float(value) for value in row[1:]] for row in rows]
    return SimpleNamespace(names=head[1:], series=np.array(series, dtype=float))


def _add_extras(out: _Files, stem: str, kept: RestMaps, tag: str, also: AbstractSet[str],
                scan: Mapping[str, Any], no_png: Dict[str, str]) -> None:
    """The chosen pictures of the matrices and tables of the series, below figures/."""
    r = kept.result
    if not r.matrices:
        if also & {_MATRIX_PNG, _SERIES_CSV}:
            no_png["the matrix and the time series"] = "this result has no region matrix"
        return
    for variant, matrix in r.matrices.items():
        base = output.file_name(stem, "relmat", atlas=tag, measure="correlation",
                                gsr=variant == "with_gsr")[:-len("_relmat.tsv")]
        if _MATRIX_PNG in also:
            try:
                title = "Correlation r, global signal %s" % (
                    "taken out" if variant == "with_gsr" else "kept")
                _add_bytes(out, "matrix png " + variant, "figures/%s_relmat.png" % base,
                           quality_pdf.matrix_png(matrix.r, matrix.names, title))
            except Exception as exc:  # noqa: BLE001 - said beside what was saved
                logger.warning("step 5: %s", exc, exc_info=True)
                no_png["the matrix"] = str(exc).rstrip(".") or type(exc).__name__
        if _SERIES_CSV in also:
            found = r.regions.get(variant)
            if found is None:
                no_png["the time series of the labels"] = (
                    "the result was opened from a save without them; run step 4 again")
                continue
            # in seconds from the first stored volume, as the onsets are
            times = (np.arange(len(found.series)) + int(scan["left_out"] or 0)) * float(scan["tr"])
            out.add("timeseries " + variant, "figures/%s_timeseries.csv" % base,
                    lambda path, f=found, t=times: _write_csv(path, f.names, f.series, t))


def _rest_files(stem: str, kept: RestMaps, seed: Optional[SeedMap], atlas: str,
                also: AbstractSet[str] = frozenset(), scan: Optional[Mapping[str, Any]] = None,
                no_png: Optional[Dict[str, str]] = None) -> _Files:
    out, r = _Files(stem), kept.result
    # the matrices are tables of their own: in the record they would be there once more
    modules = {k: {n: v for n, v in m.items() if n != "matrix"} if k in _VARIANTS else m
               for k, m in r.record["modules"].items()}
    _used(out, kept, {
        "settings": r.settings.as_dict(), "reasons": r.reasons,
        "record": dict(r.record, modules=modules), "signal_out": kept.signal_out,
        "warnings": kept.warnings, "pair": kept.pair,
        "map_colors": {name: map_colors(kept, name, getattr(r, name)) for name in _REST_MAPS
                       if getattr(r, name) is not None},
        "table": None if kept.table is None else {str(k): v for k, v in kept.table.items()},
        "regions": {name: m.names for name, m in r.matrices.items()}})
    tag = _tags([atlas])[atlas]
    if kept.labels is not None:
        out.add("labels", output.file_name(stem, "atlas", atlas=tag),
                _image(_whole_numbers(kept.labels), kept.affine))
    for name in _REST_MAPS:
        if getattr(r, name) is not None:
            out.add(name, output.file_name(stem, "restmap", metric=name),
                    _image(getattr(r, name), kept.affine))
    for name, matrix in r.matrices.items():
        out.add(name, output.file_name(stem, "relmat", atlas=tag, measure="correlation",
                                       gsr=name == "with_gsr"),
                (matrix.r.tolist(), list(matrix.names)))
    if also:
        _add_extras(out, stem, kept, tag, also, scan or {}, {} if no_png is None else no_png)
    found = specificity_of(r)
    if found is not None:
        out.add("specificity table", output.file_name(stem, "specificity"), specificity_table(found))
        out.add("specificity", output.file_name(stem, "specificity", ext="json"),
                output._json_text(found["record"]))
    if seed is not None:
        signal_out, kind, where, _radius = seed.place
        named = kept.table[where] if kind == "region" else "Voxel%dx%dx%d" % tuple(where)
        out.add("seed", output.file_name(stem, "restmap", metric="seed", name=_tags([named])[named],
                                         gsr=signal_out),
                _image(seed.result.values, kept.affine, place=seed.place,
                       record=seed.result.record,
                       map_colors=map_colors(kept, "seed", seed.result.values)))
    return out


# -- what is read --------------------------------------------------------------------

class _Saved:
    """The files of one step of a save by what they hold."""

    def __init__(self, step: output_read.Step, keys: Mapping[Tuple[int, int], str]) -> None:
        """``keys``: of the scans of the study now; those saved are others when it was moved."""
        self.step, self.names = step, step.settings["names"]
        text = json.dumps(step.settings)
        for key, number in step.settings["keys"].items():
            text = text.replace(key, keys.get(tuple(number), key))
        self.settings = json.loads(text)

    def has(self, role: str) -> bool:
        return role in self.names

    def image(self, role: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """(data, affine, facts)"""
        name = self.names[role]
        found = output_read.load_image(self.step, name)
        if found.sidecar["settings"] != self.step.settings:  # every image repeats those of its step
            raise ValueError(short(Say.NOT_OPENED % name, "the settings in the provenance file do "
                                                          "not fit %s" % name))
        return found.data, np.array(found.sidecar["affine"], dtype=float), found.sidecar

    def table(self, role: str) -> np.ndarray:
        rows = output_read.load_table(self.step, self.names[role]).rows
        return np.array([[np.nan if v is None else float(v) for v in row] for row in rows])

    def places(self, facts: Sequence[Mapping[str, Any]]) -> Tuple[KeptPlace, ...]:
        """The curves that were kept, each from its table."""
        kinds = {"place": str, "voxels": int, "condition": str, "events": int, "note": str}
        out = []
        for one in facts:
            table = output_read.load_table(self.step, self.names["place " + one["place"]])
            columns = tuple(table.columns)
            if columns not in (PLACE_COLUMNS, PLACE_COLUMNS + _NOTE):
                raise ValueError("the table of %s has other columns" % one["place"])
            rows = [[kinds[name]("n/a" if v is None else v) if name in kinds
                     else np.nan if v is None else float(v)
                     for name, v in zip(columns, row)] for row in table.rows]
            at = one.get("at")
            out.append(KeptPlace(
                one["place"], int(one["voxels"]), one["of"], one["id"], rows, None if at is None
                else np.concatenate([np.arange(n) + first for first, n in at])))
        return tuple(out)


def _read_pictures(saved: _Saved) -> Dict[str, SavedPictures]:
    """stage -> the pictures of step 3 whose numbers the save holds."""
    out = {}
    for stage, name in _STAGES.items():
        if not saved.has("curves " + name):
            continue
        table = output_read.load_table(saved.step, saved.names["curves " + name])
        column = {one: [row[i] for row in table.rows] for i, one in enumerate(table.columns)}

        def curve(one: str) -> Optional[np.ndarray]:
            if all(v is None for v in column[one]):
                return None
            return np.array([np.nan if v is None else float(v) for v in column[one]])

        record = json.loads(output._read_in(
            output_read._root_of(saved.step),
            output_read._file(saved.step, saved.names["report " + name])).decode("utf-8"))
        limits = [row["limit"] for row in record["table"] if row["key"] == "motion_fd"]
        curves = {"volume": np.array([int(v) for v in column["volume"]]), "parameters": None,
                  "motion": curve("fd_mm"), "dvars": curve("dvars"),
                  "motion_limit": limits[0] if limits else None}
        for kind in ("motion", "dvars"):
            curves[kind + "_marked"] = [i for i, v in enumerate(column["marked"])
                                        if kind in (v or "").split("+")]
        tsnr = affine = None
        if saved.has("tsnr " + name):
            tsnr, affine, _facts = saved.image("tsnr " + name)
        out[stage] = SavedPictures(stage, curves, tsnr, affine)
    return out


def _read_mask(saved: _Saved) -> Dict[str, Any]:
    from .window_model import _Atlas, _Master

    s = saved.settings
    mask, affine, _facts = saved.image("mask")
    out: Dict[str, Any] = {"brain": None, "atlas": None}
    out["master"] = _Master(mask > 0, affine, saved.image("anatomy")[0], **s["mask"])
    if saved.has("brain"):
        out["brain"] = (saved.image("brain")[0] > 0, saved.image("brain")[1], s["brain"])
    if saved.has("atlas"):
        labels, grid, facts = saved.image("atlas")
        inside = place = None
        if saved.has("atlas mask"):
            inside, place, _facts = saved.image("atlas mask")
            inside = inside > 0
        table = facts["table"]
        out["atlas"] = _Atlas(
            labels=labels, affine=grid, mask=inside, mask_affine=place,
            table=None if table is None else {int(k): v for k, v in table.items()},
            colors={int(k): tuple(v) for k, v in facts["colors"].items()}, **s["atlas"])
    return out


def _read_labels(record: Mapping[str, Any], shape: Sequence[int],
                 affine: np.ndarray) -> Optional[Dict[str, Any]]:
    """The labels whose signal was taken out, from the record of step 2; None without any."""
    from .window_model import kept_labels

    found = record.get("label_signal")
    if found is None:
        return None
    data = np.zeros(int(np.prod(shape)), dtype=np.int64)
    for row in found["labels"]:
        data[row["at"]] = row["value"]
    return kept_labels(found["source"], [(row["value"], row["name"]) for row in found["labels"]],
                       data.reshape(tuple(shape)), np.array(affine, dtype=float))


def _read_preprocessed(saved: _Saved, folder: str, masked: bool) -> Dict[str, Any]:
    """The series, written to the cache ``folder`` as step 2 leaves them there. ``masked``: the mask
    of the save was read."""
    from .held import _write_float

    series, affine, facts = saved.image("series")
    if facts["cache"]["record"].get("mask") == "given" and not masked:
        raise ValueError(_LACKS % _MASK)
    meta, roles = dict(facts["cache"]), {"series": series}
    if saved.has("cleaned"):
        roles["cleaned"] = saved.image("cleaned")[0]
        if saved.has("unsmoothed"):
            roles["unsmoothed"] = saved.image("unsmoothed")[0]
        meta["more"] = [n for n in ("cleaned", "series", "unsmoothed") if n in roles]
    if saved.has("normalized"):
        roles["normalized"] = saved.image("normalized")[0]
    tr = float(facts["RepetitionTime"])
    Path(folder).mkdir(parents=True, exist_ok=True)
    made = {}
    for role, data in roles.items():
        path = Path(folder) / ("%s-%s.nii" % (role, uuid.uuid4().hex))
        _write_float(path, np.asarray(data), np.asarray(affine, dtype=float), tr)
        made[role] = path
    files = write_kept(made, affine, tr, meta)
    motion = facts["motion"]
    return {
        "series": series, "files": files,
        **_read_choices(facts, series.shape[:3]),
        "result": {"folder": folder, "motion": None if motion is None else np.array(motion),
                   "censor": np.array(facts["censor"], dtype=bool), "dof": facts["dof"],
                   "warnings": tuple(facts["warnings"]),
                   "columns": facts["cache"]["record"].get("label_signal", {}).get(
                       "model_columns", ())}}


#: The forms in which a save holds a response: the keys of each and what reads it.
_RESPONSES: Tuple[Tuple[AbstractSet[str], Callable[[Any], Any]], ...] = (
    (frozenset(("name", "params", "scaling", "formula", "curve")), from_settings),
    (frozenset(("Name", "Title", "Parameters", "Length", "Oversampling", "Scaling", "Formula",
                "Curve")), from_record),
    (frozenset(("Name", "Source", "DOI", "Species", "State", "Stimulus", "FieldStrength",
                "PaperPrints", "Applied", "Note", "Response")),
     lambda one: from_preset_record(one, own=False)))
#: Where "response" is the name that was chosen in the window, without parameters.
_NAME_ONLY = ("settings.chosen.response", "settings.fields.response")


def _responses(top: Mapping[str, Any], names: AbstractSet[str], task: AbstractSet[str]
               ) -> Iterator[Tuple[str, Callable[[Any], Any], Any]]:
    """(where it stands, what reads it, what is there) of every response in ``top``, at any depth.

    A response is known by its form, or by its key "response" or "own" when it has lost its form.
    A mapping with a text under "name" or "Name" is one response, whatever its keys are.
    ``names``: those of the conditions and contrasts; as keys of any other mapping they say
    nothing, a condition may be called "response" or "params". ``task``: the fields of the task
    settings, which always have a response."""
    def alone(value: Any) -> bool:
        """True for one response, by its values: a text under its name."""
        return isinstance(value, Mapping) and any(
            isinstance(value.get(key), str) for key in ("name", "Name"))

    def form(value: Any, least: int = 3) -> Optional[Callable[[Any], Any]]:
        if not isinstance(value, Mapping) or (not alone(value) and set(value) <= names):
            return None
        count, read = max(((len(keys & set(value)), read) for keys, read in _RESPONSES),
                          key=lambda found: found[0])
        return read if count >= least else None

    def several(value: Any) -> bool:
        """True when ``value``, which stands for a response, is a map of conditions."""
        if not isinstance(value, Mapping) or not value or alone(value):
            return False
        inner = list(value.values())
        if any(map(alone, inner)) or (all(isinstance(v, Mapping) for v in inner)
                                      and set(value) <= names):
            return True
        return not any(keys & set(value) for keys, _read in _RESPONSES)

    def walk(where: str, key: str, value: Any) -> Iterator[Tuple[str, Callable[[Any], Any], Any]]:
        if key == "own" and value is not None:
            read = from_preset_record
        else:  # the keys of "contrasts" are names, and their expressions are texts
            read = None if key == "contrasts" else form(value)
        if read is not None:
            yield where, read, value
        elif key == "response":
            if where in _NAME_ONLY and isinstance(value, str):
                return
            inner = value.get("conditions") if isinstance(value, Mapping) else None
            if inner is not None and len(value) == 1 and several(inner):
                where, value = where + ".conditions", inner
            if several(value):
                for name, one in value.items():
                    yield "%s.%s" % (where, name), form(one, 1) or from_settings, one
            else:
                yield where, form(value, 1) or from_settings, value
        elif isinstance(value, Mapping):
            if "response" not in value and 2 * len(task & set(value)) > len(task):
                yield where + ".response", from_settings, None  # the default would take its place
            named = set(value) <= names
            named = named and key != "modules"  # these are the names of modules
            for name, one in value.items():
                yield from walk("%s.%s" % (where, name), "" if named else name, one)
        elif isinstance(value, (list, tuple)):
            for number, one in enumerate(value):
                if isinstance(one, (Mapping, list, tuple)):  # the most are numbers
                    yield from walk("%s[%d]" % (where, number), "", one)

    for name, value in top.items():
        yield from walk(name, name, value)


def _check_responses(saved: _Saved, result: Mapping[str, Any]) -> None:
    """ValueError, with the file, the entry and the field in its full text, when any response in the
    settings or the result of a saved GLM lacks a value or has a wrong one: nothing is filled in
    with a default. What a save from before the names of the responses does not have is no error."""
    from . import analysis

    names = frozenset(result["model"]["conditions"]).union(result["contrasts"])
    task = frozenset(f.name for f in fields_of(analysis.TaskSettings))
    for entry, read, one in _responses({"settings": saved.settings, "result": result}, names, task):
        try:
            read(one)
        except ValueError as exc:
            raise ValueError(short(Say.NOT_OPENED % "response of the GLM, see Log", "%s, %s: %s" % (
                saved.step.path / saved.names["used"], entry, exc))) from None


def _read_glm(saved: _Saved, series: np.ndarray) -> GlmResult:
    from . import analysis

    mask, affine, facts = saved.image("used")  # its sidecar repeats the settings of the step
    r = facts["result"]
    _check_responses(saved, r)
    settings = analysis.TaskSettings.from_mapping(r["settings"])
    model = dict(r["model"], settings=settings, warnings=tuple(r["model"]["warnings"]))
    for name in ("X", "time"):
        model[name] = np.array(model[name], dtype=float)
    for name in ("regressors", "vectors"):
        model[name] = {k: np.array(v, dtype=float) for k, v in model[name].items()}
    maps, clusters = {}, {}
    # a save from before these maps has none of the whole model; -log10 p follows from its t
    more: Dict[str, Any] = {key: saved.image(key)[0] for key, _text in _WHOLE if saved.has(key)}
    more["log10p"] = {}
    dof = r["record"].get("modules", {}).get("glm", {}).get("dof")
    for name in r["contrasts"]:
        maps[name] = {stat: saved.image("%s %s" % (stat, name))[0] for stat in _STATS}
        if saved.has("log10p " + name):
            more["log10p"][name] = saved.image("log10p " + name)[0]
        elif dof is not None:
            more["log10p"][name] = analysis.minus_log10_p(maps[name], dof, settings.two_sided,
                                                          mask > 0)
        labels, _affine, about = saved.image("clusters " + name)
        clusters[name] = {"labels": labels, "table": [
            {k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}
            for row in about["table"]]}
    return GlmResult(analysis.TaskResult(
        model=analysis.TaskModel(**model), fit=None, maps=maps, clusters=clusters,
        threshold=r["threshold"], min_cluster=r["min_cluster"], fwhm=np.array(r["fwhm"]),
        average=None, average_reason=r["average_reason"], settings=settings, series=series,
        keep=np.array(r["keep"], dtype=bool), mask=mask > 0, labels=None, names=None,
        voxel=np.array(r["voxel"]), tr=r["tr"], reference=r["reference"], record=r["record"],
        more_maps=more),
        affine, facts["Type"] == "Brain", places=saved.places(r.get("places", ())))


def _read_rest(saved: _Saved) -> RestMaps:
    """The maps, and of every matrix its correlations: the window shows no other part of them.
    The series of the labels are there when the save has their CSV, for a later save."""
    from . import analysis, rest

    mask, affine, facts = saved.image("used")
    r = facts["result"]
    seed = None
    if saved.has("seed"):
        values, _affine, more = saved.image("seed")
        signal_out, kind, where, radius = more["place"]
        seed = SeedMap((signal_out, kind, tuple(where) if kind == "voxel" else where, radius),
                       analysis.SeedResult(r=None, z=None, n_eff=None, values=values,
                                           global_signal=signal_out, record=more["record"]))
    matrices = {name: rest.Connectivity(names=names, r=saved.table(name), z=None, n_eff=None,
                                        se=None, p=None, info={})
                for name, names in r["regions"].items()}
    maps = {name: saved.image(name)[0] if saved.has(name) else None for name in _REST_MAPS}
    regions = {name: _read_csv(output_read._file(saved.step, saved.names["timeseries " + name]))
               for name in matrices if saved.has("timeseries " + name)}
    result = analysis.RestResult(
        regions=regions, matrices=matrices, seed_maps={}, seed_values={}, homotopic={},
        specificity=None,
        reasons=r["reasons"], settings=analysis.RestSettings.from_mapping(r["settings"]),
        record=r["record"], **maps)
    table = r["table"]
    return RestMaps(result, affine, mask > 0, facts["Type"] == "Brain",
                    saved.image("labels")[0] if saved.has("labels") else None,
                    None if table is None else {int(k): v for k, v in table.items()},
                    r["signal_out"], tuple(r["warnings"]), seed,
                    None if r["pair"] is None else tuple(r["pair"]))


def _some(lines: Sequence[str], most: int = 4) -> str:
    more = len(lines) - most
    return ", ".join(lines[:most]) + (" and %d more" % more if more > 0 else "")


def _places_text(places: Sequence[Any]) -> str:
    return "%d place%s" % (len(places), "" if len(places) == 1 else "s")


def _settings_hash(steps: Mapping[str, Mapping[str, Any]]) -> str:
    """What output.save_scan records as the hash of all settings, from the steps as saved.

    The inputs are there as hashes, which ``output._checked_steps`` does not take.
    """
    material: Dict[str, Dict[str, Any]] = {"settings": {}, "inputs": {}, "session": {}}
    for step, one in steps.items():
        records = one["settings"].get("session")
        material["settings"][step] = {k: v for k, v in one["settings"].items() if k != "session"}
        material["inputs"][step] = one["inputs"]
        material["session"][step] = {
            k: v.get("hash") if isinstance(v, Mapping) else v
            for k, v in (records if isinstance(records, Mapping) else {}).items()}
    return output.settings_hash(material, {})


def _sidecar(step: output_read.Step, image: str) -> Mapping[str, Any]:
    """The JSON file of an image, {} when it is not as it was saved."""
    side = output._strip_nifti(image) + ".json"
    try:
        return {} if side in step.changed + step.missing else output_read._sidecar(step, image)
    except output.OutputError:
        return {}


@dataclass(eq=False)
class _Judged:
    """A save: ``steps`` are those that are as they were saved; ``left`` the others, with the
    settings they had, None where these cannot be read. ``notes`` says what is wrong with which file
    and why a step is left out; ``whole`` that nothing of the results is."""

    whole: bool
    path: Path  # of its provenance file
    time: float
    steps: Dict[str, output_read.Step]
    left: Dict[str, Optional[output_read.Step]]
    notes: List[str]


def _judged(root: Path, scan: output_read.Scan, scan_is: Mapping[str, Any], numbered: bool
            ) -> Optional[_Judged]:
    """What of a save is as it was saved; None when it is not of the scan ``scan_is``. ``numbered``:
    it has the number of that scan, which says whose it is when its settings cannot be read.

    What is no part of the save, such as somebody's own file beside it, is not named.
    """
    stem = output.stem(output.Labels(scan.sub, scan.ses),
                       output.Entities(scan.task, scan.run, scan.acq))
    record, notes = scan.path / (stem + output._PROVENANCE), []
    try:  # no checksum of the whole file is recorded, but one of the settings in it
        data = output._json_in(root, record)
        fits = _settings_hash(data["steps"]) == data["settings_hash"]
        gone = set(data["files"]).difference(  # the files of a step whose entry is gone
            [stem + output._LOG], *(one["files"] for one in data["steps"].values()))
    except (OSError, ValueError, KeyError, TypeError):
        fits, gone = False, set()
    if not fits:
        notes.append("%s is changed" % record)
    known: Dict[str, Optional[Mapping[str, Any]]] = {}
    for name, step in scan.steps.items():
        notes += ["%s is changed" % (step.path / file) for file in step.changed]
        notes += ["%s is missing" % (step.path / file) for file in step.missing]
        # every image repeats the settings of its step, and its JSON file has a checksum
        known[name] = step.settings if fits else next(
            (found for found in (_sidecar(step, file).get("settings") for file in step.files
                                 if output._is_nifti(file)) if isinstance(found, dict)), None)
    # the reader puts the log of a save here when it does not fit
    notes += ["%s is %s" % (path, "changed" if path.is_file() else "missing")
              for path, _why in scan.others if path.name == stem + output._LOG]
    ours = {name for name, found in known.items() if found and found.get("scan is") == scan_is}
    if not (ours or any(step.settings.get("scan is") == scan_is for step in scan.steps.values())
            or (numbered and notes and not any(known.values()))):
        return None

    left: Dict[str, Optional[output_read.Step]] = {}
    for name in sorted(scan.steps):  # the names begin with the number of the step
        step, found = scan.steps[name], known[name]
        if set(left) - {_QC} and name != _QC:
            why = "it was computed from what is left out"
        elif step.changed or step.missing:
            why = "a file of it is changed or missing"
        elif name not in ours or found != step.settings:
            why = "its settings are not as they were saved"
        elif step.settings.get("window") != _VERSION:
            why = "it was saved by another version of brkraw-fmri"
        else:
            continue
        notes.append("%s of %s was not opened: %s" % (name, record, why))
        left[name] = replace(step, settings=dict(found)) if (
            found and name in ours and found.get("window") == _VERSION) else None
    steps = {name: step for name, step in scan.steps.items() if name not in left}
    left.pop(_QC, None)
    return _Judged(not (left or gone), record, max(
        datetime.fromisoformat(step.time).timestamp() for step in scan.steps.values()),
        steps, left, notes)


def _find(folder: str, scan_is: Mapping[str, Any], number: Tuple[str, Optional[int]],
          called: str, notes: List[str]) -> List[_Judged]:
    """The saves of a scan in ``folder``, the newest first; ValueError with one sentence when there
    is none. ``notes`` gets the saves whose provenance file cannot be read."""
    try:
        found = output_read.read(output_read.open_root(folder), verify=True)
    except output.OutputError:
        raise ValueError("there are no saved results in %s" % folder) from None
    saves, other = [], []
    for scan in found.scans:
        numbered = (scan.scan, scan.reco_id) == number
        # sub is None: the earlier form, which this window never wrote
        judged = None if scan.sub is None or not scan.steps else _judged(
            found.root, scan, scan_is, numbered)
        if judged is not None:
            saves.append(judged)
        elif numbered:
            other.append(any(step.settings.get("scan is") for step in scan.steps.values()))
    # the saves whose provenance file is gone or cannot be read: neither scan nor time is known
    records = {path.with_name(stem + output._PROVENANCE) for path, _why in found.others
               for stem in [output._stem_of(path.name)] if stem}
    notes += ["%s is missing" % path for path in sorted(records) if not path.exists()]
    notes += ["%s: %s" % (path, why) for path, why in found.others
              if path in records or why.startswith("cannot be read")]
    if not saves:
        if notes:
            raise ValueError(short(
                Say.NOT_OPENED % "no save of %s can be read in %s, see the log" % (called, folder),
                "a save there cannot be read and was not opened"))
        raise ValueError(("%s in %s is of another study" if any(other) else
                          "%s in %s was not saved by this window" if other else
                          "%s is not saved in %s") % (called, folder))
    return sorted(saves, key=lambda one: one.time, reverse=True)


def _read_choices(facts: Mapping[str, Any], shape: Sequence[int]) -> Dict[str, Any]:
    """The motion file and the labels that step 2 was given, from the JSON file of its series."""
    file = facts["motion_file"]
    return {"motion_file": None if file is None else (
                file["path"], np.array(file["rows"], dtype=float), file["id"],
                file.get("order", "")),
            "labels": _read_labels(facts["cache"]["record"], shape, facts["affine"])}


def _read_newest(saves: Sequence[_Judged], keys: Mapping[Tuple[int, int], str], folder: str,
                 stop: threading.Event, notes: List[str]) -> Dict[str, Any]:
    """The parts of the newest save that was read whole, else of the newest of which a step was
    read, {} without any. ``notes`` gets what was left out of the saves that were tried."""
    best: Dict[str, Any] = {}
    for number, one in enumerate(saves):
        if best and not one.whole:
            continue
        notes += one.notes
        before = len(notes)
        found = _read_saved(one, keys, "%s-%d" % (folder, number), stop, notes)
        if found and one.whole and len(notes) == before:
            return found
        best = best or found
    return best


def _read_saved(found: _Judged, keys: Mapping[Tuple[int, int], str], folder: str,
                stop: threading.Event, notes: List[str]) -> Dict[str, Any]:
    """The parts of a save by step, up to one that cannot be read, {} without any; the series are
    written to the cache ``folder``. "left" has the settings of the steps that are left out."""
    from . import Cancelled

    steps, left, broken = found.steps, dict(found.left), ""
    out: Dict[str, Any] = {}

    readers: Dict[str, Callable[[_Saved], Any]] = {
        _MASK: _read_mask, _PRE: lambda saved: _read_preprocessed(saved, folder, _MASK in out),
        _FOUR["glm"]: lambda saved: _read_glm(saved, out[_PRE]["made"]["series"]),
        _FOUR["rest"]: _read_rest}
    if found.whole and list(steps) == [_QC]:  # the reports are not put back, the scan is
        readers = {_QC: lambda saved: None}
    for step, read in readers.items():
        if stop.is_set():
            raise Cancelled("open saved")
        if step not in steps:
            continue
        if not broken:
            try:
                if step in _FOUR.values() and _PRE not in out:
                    raise ValueError(_LACKS % _PRE)
                saved, s = _Saved(steps[step], keys), steps[step].settings
                out.update({step: {"settings": saved.settings, "made": read(saved)},
                            "scan": s["scan"], "position": s.get("position"),
                            "also": s.get("also", [])})
                continue
            except Exception as exc:  # noqa: BLE001 - left out, as a step with a damaged file is
                logger.warning("step 5: %s", exc, exc_info=True)
                broken = ("a saved entry is missing: %s" % exc if isinstance(exc, KeyError)
                          else whole(reason(exc)))
        notes.append("%s of %s was not opened: %s" % (step, found.path, broken.rstrip(".")))
        left[step], broken = steps[step], "it was computed from what is left out"
    if stop.is_set():
        raise Cancelled("open saved")
    if not out:
        return out
    if _QC in steps:
        try:
            out["pictures"] = _read_pictures(_Saved(steps[_QC], keys))
        except Exception as exc:  # noqa: BLE001 - then the step is without them
            logger.warning("step 5: %s", exc, exc_info=True)
            notes.append("the pictures of %s cannot be read: %s" % (_QC, exc))
    out.update(left={}, time=datetime.fromtimestamp(found.time),
               folder=folder if _PRE in out else "")
    for step, one in left.items():
        if one is None:
            continue
        try:
            made: Dict[str, Any] = {"motion_file": None, "labels": None}
            facts = _sidecar(one, one.settings["names"]["series"]) if step == _PRE else {}
            if facts:
                made = _read_choices(facts, facts["cache"]["record"]["shape"][:3])
            out["left"][step] = {"settings": _Saved(one, keys).settings, "made": made}
        except Exception as exc:  # noqa: BLE001 - then the step is open without them
            logger.warning("step 5: %s", exc, exc_info=True)
            notes.append("the settings of %s cannot be read: %s" % (step, exc))
    return out


# -- the step ------------------------------------------------------------------------

def _must(why: str) -> None:
    if why:
        raise ValueError(why)


# -- the folder window of Linux ------------------------------------------------------

def start_folder(text: str, study: str) -> str:
    """The folder the folder window starts in: ``text`` of the field, else its nearest parent
    that exists, else the folder of ``study``, else the home folder."""
    typed = os.path.expanduser(text.strip())
    if os.path.isabs(typed):
        path = os.path.normpath(typed)
        while not os.path.isdir(path) and os.path.dirname(path) != path:
            path = os.path.dirname(path)
        if os.path.isdir(path):
            return path
    if study:
        path = os.path.abspath(os.path.expanduser(study))
        if not os.path.isdir(path):  # a zipped study or a NIfTI
            path = os.path.dirname(path)
        if os.path.isdir(path):
            return path
    return os.path.expanduser("~")


def sub_folders(folder: str, keep: str = "") -> Tuple[List[str], str]:
    """The names of the folders in ``folder``, and why it cannot be read ("" when it can).
    Hidden ones are left out, but not ``keep``."""
    names = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name.startswith(".") and entry.name != keep:
                    continue
                try:
                    if not entry.is_dir():
                        continue
                    entry.name.encode("utf-8")  # Tk cannot show another one
                except (OSError, UnicodeError) as exc:
                    logger.warning("step 5: a folder in %r is left out: %s", folder, exc)
                    continue
                names.append(entry.name)
    except OSError as exc:
        return [], "This folder cannot be read: %s." % (exc.strerror or exc)
    return sorted(names, key=lambda name: (name.lower(), name)), ""


def make_folder(folder: str, name: str) -> Tuple[str, str]:
    """A new folder ``name`` in ``folder``: (its path, "") or ("", why not)."""
    name = name.strip()
    if not name:
        return "", "Type a name for the new folder."
    if any(mark and mark in name for mark in ("/", os.sep, os.altsep)):
        return "", "A name cannot contain a path separator."
    if name in (".", ".."):
        return "", 'A new folder cannot be named "." or "..".'
    path = os.path.join(folder, name)
    exists = "A folder or file of this name exists already."
    if os.path.lexists(path):
        return "", exists
    try:
        os.mkdir(path)
    except FileExistsError:
        return "", exists
    except (OSError, ValueError) as exc:
        return "", "The folder cannot be made here: %s." % (getattr(exc, "strerror", None) or exc)
    return path, ""


class StepOutput:
    """Step 5: save and open saved (a part of :class:`brkraw_fmri.window_model.FmriModel`).

    ``_Loaded.output`` holds for the study: "subject" and "protocols" that it gives, "folder" and
    "names" as they are chosen, per scan "lines" (the last message) and "saved" (the locks that
    were saved), and "safe": the ids of all results that were saved or opened; "passed" are the
    scans whose message stays until the next Save or Open saved; "opened" has per scan the message
    of the last Open saved and the time of the save.
    """

    # -- the folder and the names -------------------------------------------------

    def output_folder(self) -> str:
        """The folder of the results: that proposed for the study, until another is chosen."""
        if self._loaded is None:
            return ""
        held = self._loaded.output
        if "folder" not in held:
            held["folder"], held["why"] = "", ""
            try:
                held["folder"] = str(output.study_root(self._loaded.key[1]).path)
            except (output.OutputError, OSError) as exc:
                held["why"] = "Choose a folder: %s." % exc
        return held["folder"]

    def output_start_folder(self, text: str) -> str:
        """Where the folder window starts when the field says ``text``."""
        return start_folder(text, "" if self._loaded is None else str(self._loaded.key[1]))

    def set_output_folder(self, text: str) -> str:
        """Take another folder, "" is the proposed one; returns why not, "" when taken."""
        if self._loaded is None:
            return ""
        held, text = self._loaded.output, text.strip()
        if text:
            try:
                path = output.study_root(self._loaded.key[1], override=text).path
            except (output.OutputError, OSError) as exc:
                path = Path(os.path.expanduser(text))
                # one that cannot be written can still be opened
                if not (isinstance(exc, output.NotWritableError) and path.is_absolute()
                        and path.is_dir()):
                    return "Not taken: %s." % exc
            held["folder"], held["why"] = str(path), ""
        else:
            held.pop("folder", None)
        self._chosen5()
        self.on_change()
        return ""

    def output_also(self) -> Dict[str, bool]:
        """name of :data:`ALSO` -> whether "Save" writes these files too."""
        chosen = () if self._loaded is None else self._loaded.output.get("also", ())
        return {name: name in chosen for name, _text, _tip in ALSO}

    def set_output_also(self, name: str, value: Any) -> str:
        """Choose extra files of "Save" or take them away; returns why not, "" when taken."""
        if self._loaded is None:
            return ""
        if name not in self.output_also() or not isinstance(value, bool):
            return "Not taken: %s are on or off." % ", ".join(text for _n, text, _t in ALSO)
        chosen = self._loaded.output.setdefault("also", set())
        if value:
            chosen.add(name)
        else:
            chosen.discard(name)
        self._chosen5()
        self.on_change()
        return ""

    def _proposed_names(self) -> output.Entities:
        loaded, key = self._loaded, self.key
        given = loaded.output.get("protocols", {})
        scans = {}
        for one in loaded.order:
            number = loaded.numbers.get(one, (0, 1))
            scans[number] = {
                "scan_id": number[0], "reco_id": number[1],
                "protocol": given.get(one, output._strip_nifti(loaded.labels[one])),
                "mode": loaded.study.session(one).mode}
        return output.propose_names(list(scans.values()))[loaded.numbers.get(key, (0, 1))]

    def output_names(self) -> Dict[str, str]:
        """The names of the shown scan: those proposed with what was chosen over them."""
        if self.key is None:
            return {name: "" for name, _text in NAMES}
        loaded = self._loaded
        found = self._proposed_names()
        subject = _letters(loaded.output.get("subject")) or _letters(
            output._strip_nifti(os.path.basename(loaded.key[1]))) or "1"
        out = {"subject": subject, "session": "", "task": found.task, "run": found.run or ""}
        chosen = loaded.output.get("names", {})
        out.update(chosen.get("", {}))  # of the study
        out.update(chosen.get(self.key, {}))
        return out

    @staticmethod
    def _entities(names: Mapping[str, str]) -> Tuple[output.Labels, output.Entities]:
        return (output.labels(names["subject"], names["session"]),
                output.Entities(names["task"], names["run"] or None))

    def set_output_name(self, name: str, text: str) -> str:
        """Take a name; an empty one is that proposed. Returns why not, "" when taken."""
        if self.key is None:
            return ""
        text = text.strip()
        try:
            self._entities(dict(self.output_names(), **({name: text} if text else {})))
        except output.OutputError as exc:
            return "Not taken: %s." % exc
        whose = "" if name in ("subject", "session") else self.key
        chosen = self._loaded.output.setdefault("names", {}).setdefault(whose, {})
        chosen[name] = text
        if not text:
            del chosen[name]
        self._chosen5()
        self.on_change()
        return ""

    def _say5(self, loaded: Any, key: Optional[str], line: str) -> None:
        """The message of a scan, in the status line too when another one is shown."""
        loaded.output.setdefault("lines", {})[key] = line
        loaded.output.setdefault("passed", set()).discard(key)
        if line and (loaded is not self._loaded or key != self.key):
            self._tell(loaded, self._of(loaded.labels[key], line))
        else:
            self._told("output", line)

    def _chosen5(self) -> None:
        """A choice ends the last message, but not one of a save that was passed over."""
        if self.key not in self._loaded.output.get("passed", ()):
            self._say5(self._loaded, self.key, "")

    def output_line(self) -> str:
        """What the step says under its buttons."""
        if self._loaded is None:
            return ""
        held = self._loaded.output
        line = held.get("lines", {}).get(self.key)
        return "\n".join(t for t in (held.get("why"), line, self._reports_line(bool(line)),
                                     self._places_line()) if t)

    def _opened_line(self) -> str:
        """The time of the save that was opened, as long as the step says that it was opened."""
        held = {} if self._loaded is None else self._loaded.output
        line, when = held.get("opened", {}).get(self.key, ("", None))
        if when is None or held.get("lines", {}).get(self.key) != line:
            return ""
        return "It was saved %s." % when.strftime("%Y-%m-%d %H:%M")

    def _places(self, loaded: Any, key: Optional[str]) -> Tuple[KeptPlace, ...]:
        """The places of a scan whose curves were kept."""
        kept = loaded.glm.get(key)
        return () if kept is None or loaded.steps.status(key, "glm") != LOCKED else kept.places

    def _places_id(self, loaded: Any, key: str) -> Dict[str, str]:
        """{"curves": the id of all kept curves of a scan}, {} without any."""
        places = self._places(loaded, key)
        return {"curves": " ".join(one.id for one in places)} if places else {}

    def _places_line(self) -> str:
        """The kept curves that "Save" writes, "" without any and once they are saved."""
        if self.key is None or self.position_waits():
            return ""
        ids = self._places_id(self._loaded, self.key)
        if not ids or ids["curves"] in self._loaded.output.get("safe", ()):
            return ""
        names = [one.place for one in self._places(self._loaded, self.key)]
        return "Save writes the curves of %s too: %s." % (_places_text(names), "; ".join(
            names[:4] + ["%d more" % (len(names) - 4)] * (len(names) > 4)))

    def _reports_line(self, said: bool) -> str:
        """Which reports of step 3 "Save" writes, "" without one, and beside the message (``said``)
        of the save that wrote them."""
        if self.key is None or self.position_waits():
            return ""
        reports, safe = self._reports(self._loaded, self.key), self._loaded.output.get("safe", ())
        if not reports or (said and all(one.id in safe for one in reports.values())):
            return ""
        return "Save writes the quality report%s %s preprocessing too." % (
            "s" if len(reports) > 1 else "", " and ".join(_STAGES[stage] for stage in reports))

    def _output_needs(self) -> List[str]:
        """What "Save" still needs."""
        needs = [] if self.output_folder() else ["folder"]
        if not self._held(self._loaded, self.key):
            needs.append("result of a step")
        return needs

    def _open_saved_off(self) -> str:
        """Why "Open saved" is off, "" when it can be pressed: nothing has to be computed for it.
        Without a folder it is on: a click takes the one that was typed, or asks for one."""
        from .window_model import requires

        if self.key is None or self.position_waits():
            return self.requires("output")
        if self.hand is not None:
            return requires(["Use or Cancel of the brain mask" if self.mask_edit
                             else "Apply or Cancel in the viewer"])
        return requires(["end of the running work"]) if self.step_busy else self.why_off("scan")

    # -- what is locked -------------------------------------------------------------

    def _locks(self, loaded: Any, key: str) -> Dict[str, str]:
        """slot -> id of what is locked for a scan and can be saved."""
        steps = loaded.steps
        return {slot: steps.get(key, slot)["id"] for slot in _PARTS
                if steps.status(key, slot) == LOCKED
                and not (steps.passed and slot in ("mask", "atlas", "align"))}

    def _reports(self, loaded: Any, key: str) -> Dict[str, QualityReport]:
        """stage -> the report of step 3 of a scan that holds, before preprocessing first."""
        return {stage: loaded.quality[key, stage] for stage in _STAGES
                if (key, stage) in loaded.quality and self._qc_holds(loaded, key, stage)}

    def _held(self, loaded: Any, key: str) -> Dict[str, str]:
        """slot or stage -> id of all that a save of a scan holds: its locks, its reports and the
        curves that were kept."""
        return dict(self._locks(loaded, key), **self._places_id(loaded, key),
                    **{stage: one.id for stage, one in self._reports(loaded, key).items()})

    def _output_settings(self, locks: Mapping[str, str]) -> Dict[str, str]:
        """Track the condition in the report and record independently of the GLM fit."""
        if "glm" not in locks:
            return {}
        chosen = self._vals().get("glm", {}).get("average_condition", "")
        return {"average_condition": average_condition(chosen, self.average_options())}

    def _follow_output(self) -> None:
        """Drop a save when its results change. Keep it while a view choice can change back."""
        loaded = self._loaded
        saved = {} if loaded is None else loaded.output.get("saved", {})
        for key in [k for k in saved if saved[k] != self._held(loaded, k)]:
            del saved[key]
            loaded.study.session(key).drop("output")
        locks = saved.get(self.key, {})
        if "glm" in locks and self.glm_result() is not None:
            self.session.configure("output", self._output_settings(locks))

    def _ids(self, loaded: Any, key: str, locks: Mapping[str, str]) -> List[str]:
        """The ids of the results a save of these locks and reports holds: the alignment is of
        two parts."""
        return list(locks.values()) + (
            [loaded.steps.get(key, "t2a")["id"]] if "align" in locks else [])

    def unsaved(self) -> List[str]:
        """The scans, by name, with a result that was neither saved nor opened since it was made: of
        every study that was opened. One that waits for "Confirm" is named as not
        finished. The mask and the alignment of the atlas belong to every scan of a study that was
        begun. A report of the data quality and kept curves count as a result."""
        out = []
        for loaded in self._studies.values():
            steps, safe = loaded.steps, loaded.output.get("safe", ())

            def fresh(key: str, *slots: str) -> List[str]:
                return [slot for slot in slots if steps.holds(key, slot)
                        and steps.get(key, slot)["id"] not in safe
                        and (steps.status(key, slot) == LOCKED or not self._laid(steps, key, slot))]

            found = {}
            reports = {key for key in loaded.order
                       if any(one not in safe for one in [
                           report.id for report in self._reports(loaded, key).values()]
                           + list(self._places_id(loaded, key).values()))}
            for key in loaded.order:
                shared = fresh(key, "mask", "t2a") if steps.get(key, "scan")["locked"] else []
                found[key] = shared + fresh(key, "align", "preprocess", "glm", "rest")
            if not any(found.values()) and loaded.order and fresh(loaded.order[0], "mask", "t2a"):
                key = loaded.study.current.key  # every scan was reset, the mask is still there
                found[key] = fresh(key, "mask", "t2a")
            study = os.path.basename(loaded.key[1])
            for key, slots in found.items():
                if not slots and key not in reports:
                    continue
                name = loaded.labels[key]
                if len(self._studies) > 1 and name != study:
                    name = "%s: %s" % (study, name)
                waits = [" ".join(TITLES[slot].split()) for slot in slots
                         if steps.status(key, slot) != LOCKED]
                if waits:
                    name += NOT_FINISHED + ", ".join(waits) + ")"
                out.append(name)
        return out

    @staticmethod
    def _laid(steps: Any, key: str, slot: str) -> bool:
        """Whether an alignment only follows from the grid of the atlas: nobody made it."""
        return slot == "t2a" and steps.get(key, slot)["result"].get("how") not in (
            "automatic", "by hand")

    @property
    def saving(self) -> bool:
        """Whether a "Save" runs now."""
        return any(job.text == _SAVING for job in self._jobs)

    def _is_saved(self, loaded: Any, key: str, locks: Dict[str, str], ids: Sequence[str],
                  settings: Mapping[str, str]) -> None:
        loaded.output.setdefault("safe", set()).update(ids)
        if locks == self._held(loaded, key):  # nothing was reset while it was written
            loaded.output.setdefault("saved", {})[key] = locks
            session = loaded.study.session(key)
            session.finish(session.start("output", settings=settings))

    def _scan_is(self) -> Tuple[Dict[str, Any], Tuple[str, Optional[int]], str]:
        """(identity without the place of the study, its number as saved, its name in a sentence).

        The scan of another study can have the same VisuUid: the first volume tells them apart.
        """
        from .window_model import _content_id

        loaded, key = self._loaded, self.key
        scan_is = {k: v for k, v in self.session.identity.record().items() if k != "dataset_path"}
        if key in loaded.numbers:
            number, reco = loaded.numbers[key]
            scan_is["first_volume"] = _content_id(np.asarray(self._raw(key)[0]))
            return scan_is, (str(number), reco), "scan %d" % number
        name = loaded.labels[key]
        return scan_is, (output._strip_nifti(name), None), name

    # -- save -------------------------------------------------------------------------

    def _glm_view(self, kept: GlmResult, scan: str, position: Optional[Mapping[str, Any]],
                  chosen: Mapping[str, Any], no_pdf: Dict[str, str]) -> GlmView:
        """What the window shows of a result now, for its PDF."""
        fields = self.glm_fields()
        try:
            grid: Optional[np.ndarray] = self._four_grid(kept)[1]
        except Exception:  # noqa: BLE001 - as in the table of the window
            grid = None
        try:
            regions = self._regions_of(kept)
        except Exception as exc:  # noqa: BLE001 - the save goes on without them
            logger.warning("step 5: %s", exc, exc_info=True)
            regions = None, {}, whole(reason(exc))
        shown = None
        if fields["beside"] or fields["off"]:
            shown = tuple(one["text"] for one in self.glm_shown())
        rare = self._choice_facts(self.key)
        condition = average_condition(fields["average_condition"], self.average_options())
        if condition:
            rare.append(("Average of (viewer)", condition))
        return GlmView(scan, _position_words(position), fields["map"], fields["smallest"], grid,
                       regions, chosen, no_pdf, shown, rare,
                       self.event_marks(),
                       frozenset(n for n, on in self.output_also().items() if on),
                       sort=fields["sort"], goto=fields["goto"])

    def _plan_of(self, locks: Mapping[str, str], view: Callable[[GlmResult], GlmView],
                 also: AbstractSet[str], scan: Mapping[str, Any], no_png: Dict[str, str]
                 ) -> Dict[str, Tuple[Dict[str, Any], Any]]:
        """step -> (settings, a call (stem) -> its files), all taken in the window's thread."""
        loaded, key, session = self._loaded, self.key, self.session
        plan: Dict[str, Tuple[Dict[str, Any], Any]] = {}

        def held(slot: str) -> Dict[str, Any]:
            return loaded.steps.get(key, slot)["result"]

        if "mask" in locks:
            master, atlas = loaded.master, loaded.atlas if "atlas" in locks else None
            part: Dict[str, Any] = {"master": master, "atlas": atlas, "brain": None}
            about: Dict[str, Any] = {
                "mask": {n: getattr(master, n) for n in ("anat", "id", "source", "model", "volume",
                                                         "species", "niseg")},
                "held": _held_mask(held("mask"), master), "species": loaded.species,
                "locked": sorted(
                    set(locks) & {"atlas", "align"})}
            if master.label:
                about["mask"]["label"] = master.label
            if loaded.niseg_device:
                about["niseg_device"] = loaded.niseg_device
            if atlas is not None:
                about["atlas"] = {n: getattr(atlas, n) for n in ("id", "source", "name", "volume",
                                                                 "species", "fit", "note")}
            if "align" in locks:
                about["scan_to_anatomy"] = _way(loaded.s2a.get(key), held("align"))
                about["atlas_to_anatomy"] = _way(loaded.t2a, held("t2a"))
                part["brain"] = loaded.brains.get(key)
                if part["brain"] is not None:
                    about["brain"] = part["brain"][2]
            plan[_MASK] = about, lambda stem: _mask_files(stem, part)
        if "preprocess" in locks:
            made, step = loaded.results[key], session.step("preprocess")
            vals, file = self._vals(), self._vals().get("motion_file")
            facts = {"motion": made["motion"], "censor": made["censor"], "dof": int(made["dof"]),
                     "warnings": list(made["warnings"]),
                     "motion_file": None if file is None else {"path": file[0], "rows": file[1],
                                                               "id": file[2]}}
            if file is not None and file[3]:
                facts["motion_file"]["order"] = file[3]
            cache = {"file": step["files"][0], "facts": facts}
            plan[_PRE] = {
                "analysis": step["settings"], "inputs_used": step["inputs"],
                "events_in_filter": (session.record("preprocess") or {}).get(
                    "events_in_filter", False),
                "order": vals.get("order"), "chosen": dict(vals.get("pre", {})),
                "fields": {k: v for k, v in self.fields().items() if k not in _NOT_CHOSEN},
            }, lambda stem: _series_files(stem, cache)
            if self.fields()["label_signal"] and vals["labels"]["placed"] is not None:
                plan[_PRE][0]["labels_of_atlas"] = True  # of step 1: they go stale with it
        for slot in ("glm", "rest"):
            if slot in locks:
                kept = getattr(loaded, slot)[key]
                about = {"analysis": session.step(SESSION_STEP[slot])["settings"],
                         "held": held(slot), "chosen": dict(self._vals().get(slot, {})),
                         "fields": self.glm_fields() if slot == "glm" else self._rest_ticked()}
                if slot == "glm":
                    # Record what the viewer offers, keeping an automatic choice implicit.
                    condition = average_condition(about["fields"]["average_condition"],
                                                  self.average_options())
                    about["fields"]["average_condition"] = condition
                    if "average_condition" in about["chosen"]:
                        about["chosen"]["average_condition"] = condition
                    about["marks"] = self.event_marks()
                if slot == "glm" and "response" in kept.result.record:
                    about["response"] = kept.result.record["response"]
                at = self._crosshair_voxel(kept)
                if at is not None and not at[2]:
                    about["crosshair"] = list(at[1])
                if slot == "glm":
                    plan[_FOUR[slot]] = about, (lambda stem, k=kept, p=kept.places, v=view(kept):
                                                _glm_files(stem, k, p, v))
                else:
                    name = "none" if loaded.atlas is None else loaded.atlas.name
                    plan[_FOUR[slot]] = about, (lambda stem, k=kept, s=kept.seed, n=name:
                                                _rest_files(stem, k, s, n, also, scan, no_png))
        return plan

    def save_output(self) -> None:
        """"Save": write what is locked for the shown scan, in a thread."""
        loaded, key, session = self._loaded, self.key, self.session
        if key is None:
            return
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return
        if self.position_waits():
            self._say5(loaded, key, said("Not saved: %s", self.position_refusal()))
            self.on_change()
            return
        folder = self.output_folder()
        locks, reports = self._locks(loaded, key), self._reports(loaded, key)
        held = self._held(loaded, key)
        ids = self._ids(loaded, key, held)
        self._say5(loaded, key, "")
        if not folder or not held:
            self._say5(loaded, key, "Not saved: %s." % (
                "no result of this scan is locked yet" if folder else "no folder is chosen"))
            self.on_change()
            return
        try:
            settings = self._output_settings(locks)
            position = self.position_record()  # once, for all files
            scan_is, number, called = self._scan_is()
            who, entities = self._entities(self.output_names())
            common = {"window": _VERSION, "scan is": scan_is, "scan": {
                "mode": self.mode, "tr": session.value("tr"), "left_out": session.value("left_out"),
                "events": session.value("events"), **self._tr_typed(),
                "niseg_device": self._niseg_device(),
                "niseg_model_setting": self._niseg_wanted()}, "position": position, "keys": {
                    k: list(number) for k, number in loaded.numbers.items()}}
            also = frozenset(n for n, on in self.output_also().items() if on)
            if also:  # a save without them is as before
                common["also"] = sorted(also)
            no_png: Dict[str, str] = {}
            halt: Dict[str, Any] = {}
            no_pdf: Dict[str, str] = {}
            no_glm: Dict[str, str] = {}
            chosen, usual = self._report_settings() if reports or "glm" in locks else ({}, "")
            plan = self._plan_of(locks, lambda kept: replace(self._glm_view(
                kept, called, position, chosen, no_glm), no_png=no_png, halt=halt), also, common["scan"],
                no_png)
            found = session.states()
            states = {_MASK: found["mask_atlas"], _PRE: found["preprocess"], **{
                _FOUR[slot]: found[SESSION_STEP[slot]] for slot in _FOUR if slot in locks}}
            if reports:
                reports = {stage: self._qc_with_four(key, one) for stage, one in reports.items()}
                plan[_QC] = {
                    "reports": {_STAGES[stage]: {"id": one.id, "made": one.made,
                                                 "analysis": one.made_with}
                                for stage, one in reports.items()}, "pdf": chosen,
                }, lambda stem: _quality_files(stem, reports, called, chosen, no_pdf, also, no_png)
                states[_QC] = LOOK if any(one.look for one in reports.values()) else DONE
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 5: %s", exc, exc_info=True)
            self._say5(loaded, key, said("Not saved: %s.", exc))
            self.on_change()
            return
        provenance: Dict[str, Any] = {"mode": self.mode}
        if number[1] is None:
            provenance["name"] = loaded.labels[key]
        else:
            provenance.update(scan_id=int(number[0]), reco_id=number[1])
        if reports:  # the run of step 2 that each report judged
            provenance["qc_runs"] = {_STAGES[stage]: None if stage == BEFORE else
                                     locks["preprocess"] for stage in reports}
        titles = [TITLES[slot] for slot in locks]
        titles += ["3  Data quality %s" % stage for stage in reports]
        places = self._places(loaded, key)
        if places:
            titles.append("curves of %s" % _places_text(places))

        no_sem: List[str] = []  # conditions whose average was saved without a SEM

        def work(stop: threading.Event, report: Any) -> Path:
            from . import Cancelled

            root = Path(folder)
            for path, data in output._records(root) if root.is_dir() else ():
                if any(one["settings"].get("scan is") == scan_is for one in data["steps"].values()):
                    raise ValueError(short(Say.SAVED_ALREADY, (
                        "%s is saved already as %s; choose another folder" % (called, path))))
            stem, steps = output.stem(who, entities), {}
            halt["stop"] = stop
            del no_sem[:]
            for step, (about, files_of) in plan.items():
                if stop.is_set():
                    raise Cancelled("save")
                files = files_of(stem)
                no_sem.extend(files.facts.get("no_sem", ()))
                steps[step] = {"files": files.files, "state": states[step],
                               "settings": dict(common, **about, **files.facts, names=files.names)}
            if stop.is_set():
                raise Cancelled("save")
            return output.save_scan(root, who, entities, steps, provenance,
                                    ["Saved by the fMRI window of brkraw-fmri."] + titles)

        def done(path: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                self._say5(loaded, key, said("Not saved: %s.", error))
            else:
                self._is_saved(loaded, key, held, ids, settings)
                line = "Saved in %s: %s." % (path.parent, ", ".join(titles))
                for why in dict.fromkeys(no_glm.values()):
                    line += " Not written: the PDF of the GLM %s (%s)." % (
                        _some([name for name in no_glm if no_glm[name] == why]), why)
                if no_glm:
                    line += " To get it, choose another folder and press Save."
                if no_sem:
                    line += _NO_SEM % _some(no_sem)
                for why in dict.fromkeys(no_png.values()):
                    line += " Not written: %s (%s)." % (
                        _some([what for what in no_png if no_png[what] == why]), why)
                missing, full = [], line
                for why in dict.fromkeys(no_pdf.values()):
                    stages = " and ".join(stage for stage in no_pdf if no_pdf[stage] == why)
                    missing.append(Say.NO_PDF % ("%s (%s)" % (stages, why)))
                    full += " Not written: the PDF of the data quality %s (%s)." % (stages, why)
                if no_pdf:  # this folder holds the scan now, and a save is never added to
                    missing.append(Say.REPORT)
                    full += (" To get it, make the report again in step 3, choose another folder "
                             "and press Save.")
                    line = short("\n".join([line] + missing), full)
                self._say5(loaded, key, joined(line, usual))
            self.changed()

        self.task(_SAVING, work, done, lambda: self._say5(
            loaded, key, short(Say.CANCELED, "Canceled; a save that was already being written still "
                                             "ends.")))

    def _report_settings(self) -> Tuple[Dict[str, Any], str]:
        """(how the PDF of a report shows its maps, from the brkraw config file; what the window says
        when that cannot be read). What is wrong in it is named in the Log of the viewer."""
        usual = ""
        try:
            from brkraw.core import config as bconfig

            chosen, wrong = quality_pdf.settings(bconfig.load_config())
        except Exception as exc:  # noqa: BLE001 - the file cannot be read
            chosen, wrong = quality_pdf.settings(None)
            usual = Say.CONFIG
            wrong = ["the config file cannot be read (%s); used: the usual pages of the quality "
                     "report" % " ".join(str(exc).split())]
        for line in wrong:
            try:
                self.api.log("fMRI, config: %s" % line)
            except Exception:  # noqa: BLE001 - a viewer without a Log
                logger.warning("%s", line)
        return chosen, usual

    # -- open saved -------------------------------------------------------------------

    def open_output(self) -> None:
        """"Open saved": read the save of the shown scan in a thread, then put all of it back."""
        loaded, key = self._loaded, self.key
        if key is None:
            return
        if self.step_busy or self.hand is not None:
            self.status = Say.WAIT
            self.on_change()
            return
        folder, why = self.output_folder(), self._gate("scan")
        self._say5(loaded, key, "")
        try:
            asked, keys = self._scan_is(), dict(loaded.at)
        except Exception as exc:  # noqa: BLE001 - said in plain words
            why = why or said("the scan cannot be read: %s", exc)
        if why or not folder:
            self._say5(loaded, key, said(Say.NOT_OPENED + ".", why or "choose a folder"))
            self.on_change()
            return
        from .window_model import _cache_root

        cache = os.path.join(_cache_root(), key, "preprocess-opened-%s" % uuid.uuid4().hex)
        notes: List[str] = []  # what is left out

        def drop(kept: str = "") -> None:
            """Remove the series written for the saves, but not the folder ``kept``."""
            for one in Path(cache).parent.glob(Path(cache).name + "-*"):
                if str(one) != kept:
                    self._cache.remove(str(one))

        def work(stop: threading.Event, report: Any) -> Dict[str, Any]:
            try:
                saved = _read_newest(_find(folder, *asked, notes), keys, cache, stop, notes)
                if not saved:
                    raise ValueError(_NOTHING % (asked[2], folder))
                drop(saved["folder"])
                if stop.is_set():  # canceled, or the window was closed
                    drop()
                return saved
            except BaseException:
                drop()
                raise

        def done(saved: Any, error: Optional[BaseException]) -> None:
            if error is None:
                try:
                    if loaded is not self._loaded or key != self.key:
                        raise ValueError("another scan was chosen while it was read")
                    _must(self._gate("scan"))
                    self._drop_other_tr(saved, notes)
                    if _PRE not in saved:
                        drop()  # no series of it is used
                    _must(self._other_study_parts(saved))
                    _must(self._take_saved_position(saved["position"]))
                except ValueError as exc:
                    drop()
                    error = exc
            if error is None:
                shared = loaded.steps.get(key, "mask")["locked"]
                former = self._atlas_of(loaded)  # not the gate: the results are not there yet
                self._following = True  # its position holds before its results are there
                try:
                    self._put_back(saved, notes)
                    line = "Opened from %s." % folder if not notes else (
                        "Opened, saved %s: something was left out, see the log." % (
                            saved["time"].strftime("%Y-%m-%d %H:%M")))
                    self._say5(loaded, key, line)
                    if notes:
                        loaded.output["passed"].add(key)
                    else:  # the other line has the time
                        loaded.output.setdefault("opened", {})[key] = line, saved["time"]
                    if former is not None and self.atlas() is not former and (
                            self.atlas() is None or self.atlas().id != former.id):
                        notes.append("atlas %s, chosen before: not used" % former.name)
                    notes.extend(filter(None, [self.opened_position().strip(" .")]))
                    self.status = "Opened from %s" % folder
                except Exception as exc:  # noqa: BLE001 - said in plain words
                    logger.warning("step 5: %s", exc, exc_info=True)
                    if loaded.steps._run is not None:
                        loaded.steps.cancel(loaded.steps._run)
                    if not shared:  # no half of it stays
                        loaded.steps.reset(key, "mask")
                    loaded.steps.reset(key, "scan")
                    self._follow_lock(loaded)
                    drop()
                    self.open_part = "output"
                    error = exc
                finally:
                    self._following = False
            if error is not None:
                text = ("a saved entry is missing: %s" % error if isinstance(error, KeyError)
                        else reason(error))
                self._say5(loaded, key, said(Say.NOT_OPENED + ".", text))
            for note in notes:
                try:
                    self.api.log("Open saved: %s." % note, level="WARNING", source="brkraw_fmri")
                except Exception:  # noqa: BLE001 - a viewer without a Log
                    logger.warning("open saved: %s", note)
            self.changed()

        def canceled() -> None:
            drop()
            self._say5(loaded, key, "Canceled: nothing was opened.")

        self.task("Opening the saved results...", work, done, canceled)

    def _tr_typed(self) -> Dict[str, bool]:
        """{"tr_typed": True} when the TR of the shown scan is not the automatic one; a save
        without it is as before."""
        value, scan = self.session.value("tr"), self._loaded.scan_tr.get(self.key)
        if value is None or (scan is not None and math.isclose(scan, value, rel_tol=1e-9)):
            return {}
        return {"tr_typed": True}

    def _drop_other_tr(self, saved: Dict[str, Any], notes: List[str]) -> None:
        """Leave out of a save what was made with another volume TR than that of the scan (the
        shown one when the scan has none), unless that one was typed: an earlier version took
        the spoke TR of SORDINO and ZTE scans. ValueError when neither TR is known."""
        rule = self._loaded.tr_rule.get(self.key)
        if rule is None:  # not a scan of a Bruker study
            return
        then, now = saved["scan"]["tr"], self.session.value("tr")
        scan = self._loaded.scan_tr.get(self.key)
        of_scan = now if scan is None else scan  # a typed TR in the field is not the scan's
        if saved["scan"].get("tr_typed") or then is None or (
                of_scan is not None and math.isclose(of_scan, then, rel_tol=1e-9)):
            return
        if of_scan is None:
            raise ValueError("type the volume TR first: the save was made with %g s" % then)
        for step in (_PRE,) + tuple(_FOUR.values()):
            saved.pop(step, None)
        saved["scan"] = dict(saved["scan"], tr=now)
        notes.append("the saved volume TR of %g s and what was made with it are left out: that of "
                     "this scan is %g s" % (then, of_scan))

    def _other_study_parts(self, saved: Mapping[str, Any]) -> str:
        """Why a save does not go with what is locked for the study already, "" when it does."""
        loaded, steps, part = self._loaded, self._loaded.steps, saved.get(_MASK)
        locked = {slot for slot in ("mask", "atlas", "t2a") if steps.get(self.key, slot)["locked"]}
        if "mask" not in locked:
            return ""
        same = steps.passed if part is None else not steps.passed
        if same and part is not None:
            s, atlas = part["settings"], loaded.atlas
            same = loaded.master.id == s["mask"]["id"]
            if "atlas" in locked and "atlas" in s["locked"]:
                same = same and (atlas and atlas.id) == s.get("atlas", {}).get("id")
            way = s.get("atlas_to_anatomy")
            if "t2a" in locked and way is not None:
                same = same and np.array_equal(loaded.t2a["matrix"], way["matrix"])
        return "" if same else short(Say.STEP_ONE, (
            "the mask, atlas or alignment of the study is another one now; press \"Reset...\" of "
            "step 1 first"))

    def _begin_again(self, slot: str) -> Any:
        run, why = self._loaded.steps.start(self.key, slot)
        _must(why)
        return run

    def _put_back(self, saved: Mapping[str, Any], notes: List[str]) -> None:
        """Every step as it was locked, in the order a user locks them; one that was left out is
        open with the settings it had."""
        loaded, key, session, steps = self._loaded, self.key, self.session, self._loaded.steps
        self.preview_on, self.preview_data, self.preview_line = False, None, ""
        loaded.study.set_mode(key, saved["scan"]["mode"])
        _must(steps.choose(key, "scan", "mode", saved["scan"]["mode"]))
        for name in ("tr", "left_out", "events"):
            session.change(name, saved["scan"][name])
            _must(steps.choose(key, "scan", name, saved["scan"][name]))
        _must(steps.lock(key, "scan"))
        if steps.status(key, "mask") != LOCKED:  # else the study has its choice already
            loaded.niseg_device = saved["scan"].get("niseg_device", "")  # "": an older save
            loaded.niseg_wanted = saved["scan"].get("niseg_model_setting")
        if _MASK in saved:
            self._put_mask(saved[_MASK]["settings"], saved[_MASK]["made"])
        elif not steps.passed:
            _must(steps.pass_over(key))
        self._follow_lock(loaded)  # the sessions know the mask and atlas from here on
        if _PRE in saved:
            self._put_preprocessed(saved[_PRE]["settings"], saved[_PRE]["made"])
        for step in sorted(saved["left"]):
            self._put_settings(step, saved["left"][step], notes)
        self._lead()
        loaded.output["also"] = set(saved.get("also", ()))  # an older save has none
        for slot, step in _FOUR.items():
            if step in saved:
                self._put_four(slot, saved[step]["settings"], saved[step]["made"])
                self.open_part = "four"
        for stage, one in saved.get("pictures", {}).items():
            if self._qc_holds(loaded, key, stage):
                loaded.qc_saved[key, stage] = loaded.made(one)
        there = [stage for stage in _STAGES if (key, stage) in loaded.qc_saved]
        if there and (key, self._stage_of(loaded, key)) not in loaded.qc_saved:
            loaded.qc_chosen[key] = there[0]
        locks = dict(self._locks(loaded, key), **self._places_id(loaded, key))
        self._is_saved(loaded, key, locks, self._ids(loaded, key, locks),
                       self._output_settings(locks))

    def _put_mask(self, s: Mapping[str, Any], made: Mapping[str, Any]) -> None:
        loaded, key, steps = self._loaded, self.key, self._loaded.steps
        if steps.status(key, "mask") != LOCKED:
            steps.drop_waiting_atlas(forget=False)  # the saved atlas, or none, goes with this mask
            _must(steps.finish(self._begin_again("mask"), s["held"]))
            loaded.master, loaded.mask_source = loaded.made(made["master"]), made["master"].source
            loaded.chosen_anatomy = made["master"].anat
            loaded.species = s["species"]
            loaded.niseg_device = s.get("niseg_device", loaded.niseg_device)
        else:  # the same voxels (_other_study_parts): the mask stays, what it was made with is saved
            loaded.master.label, loaded.master.niseg = made["master"].label, made["master"].niseg
            loaded.niseg_device = s.get("niseg_device", loaded.niseg_device)
        if "atlas" in s["locked"] and steps.status(key, "atlas") != LOCKED:
            atlas = made["atlas"]
            _must(steps.choose(key, "atlas", "atlas", None if atlas is None else atlas.id))
            loaded.atlas = None if atlas is None else loaded.made(atlas)
            _must(steps.lock(key, "atlas"))
        if "align" not in s["locked"]:
            return
        for slot, way in (("t2a", s["atlas_to_anatomy"]), ("align", s["scan_to_anatomy"])):
            if way is not None and steps.status(key, slot) != LOCKED:
                _must(self._keep_alignment(
                    loaded, self._begin_again(slot), np.array(way["matrix"], dtype=float),
                    way["how"], way["warnings"], way["moved"], way["from"], way["niseg"]))
        if made["brain"] is not None:
            loaded.brains[key] = made["brain"]
        _must(self.continue_step("align"))

    def _put_settings(self, step: str, saved: Mapping[str, Any], notes: List[str]) -> None:
        """The settings of a step that is open for a new run; when they cannot be used it keeps
        those it has."""
        s, made, former = saved["settings"], saved["made"], dict(self._vals())
        try:
            if step == _PRE:
                self._put_choices(s, made, self.settings_mapping)
                notes += ["the %s of %s has to be chosen again" % (text, step) for name, text in (
                    ("motion_file", "motion file"), ("labels", "label signal"))
                    if name in s["inputs_used"] and made[name] is None]
            elif step == _FOUR["glm"]:
                self._put_fields("glm", s, self.glm_fields, "glm", self._glm_settings)
            elif step == _FOUR["rest"]:
                self._raw(self.key)  # the usual radius of the seed comes from its voxels
                self._put_fields("rest", s, self.rest_fields, "rest")
        except Exception as exc:  # noqa: BLE001 - the step can be run without them
            logger.warning("step 5: %s", exc, exc_info=True)
            self._vals().clear()
            self._vals().update(former)
            notes.append("the settings of %s cannot be used: %s" % (step, whole(reason(exc))))

    def _put_fields(self, slot: str, s: Mapping[str, Any], now: Callable[[], Mapping[str, Any]],
                    lock_slot: str, check: Callable[[], Any] = dict) -> None:
        """What was chosen, and every field when a default is another one now. ``check`` raises when
        these cannot be used."""
        self._vals()[slot] = dict(s["chosen"])
        present = now()
        fields = dict(s["fields"])
        if slot == "glm" and "average_condition" not in s["chosen"]:
            # The first condition in the record was automatic, even after Open saved.
            fields.pop("average_condition", None)
        if any(present[name] != value for name, value in fields.items()):
            self._vals()[slot] = fields
        check()
        for name, value in self._vals()[slot].items():
            _must(self._loaded.steps.choose(self.key, lock_slot, name, value, ahead=True))

    def _put_choices(self, s: Mapping[str, Any], made: Mapping[str, Any],
                     check: Callable[[], Any] = dict) -> None:
        """What was chosen for step 2."""
        vals, file = self._vals(), made["motion_file"]
        vals.pop("order", None)
        if s["order"] is not None:
            vals["order"] = s["order"]
        vals["motion_file"] = file
        vals.pop("labels", None)
        if made["labels"] is not None:
            vals["labels"] = made["labels"]
            vals["labels"]["id"] = s["inputs_used"].get("labels", made["labels"]["id"])
            if s.get("labels_of_atlas"):  # step 1 is back already
                vals["labels"]["placed"] = self._atlas_place()
        self._put_fields("pre", s, self.fields, "preprocess", check)
        self.session.change("motion_file", None if file is None else file[2])

    def _put_preprocessed(self, s: Mapping[str, Any], made: Mapping[str, Any]) -> None:
        from .window_model import sentences

        loaded, key, session = self._loaded, self.key, self.session
        warnings = made["result"]["warnings"]
        self._put_choices(s, made)
        session.change("preprocessing", s["analysis"])
        run = self._begin_again("preprocess")
        token = session.start("preprocess", settings=s["analysis"], inputs=s["inputs_used"],
                              uses_mask=True, events_in_filter=s["events_in_filter"])
        _must(session.finish(token, made["files"], look=bool(warnings),
                             message=whole(sentences(warnings))).reason)
        _must(loaded.steps.finish(run, {"files": made["files"], "dof": made["result"]["dof"]}))
        loaded.results[key] = loaded.made(made["result"])

    def _put_four(self, slot: str, s: Mapping[str, Any], kept: Any) -> None:
        loaded, key, session = self._loaded, self.key, self.session
        if slot == "rest":
            self._raw(key)  # the usual radius of the seed comes from its voxels
            # a save from before the ticks computed the specificity without being asked
            if "specificity" not in s["fields"] and specificity_of(kept.result) is not None:
                s = dict(s, fields=dict(s["fields"], specificity=True))
        self._put_fields(slot, s, self.glm_fields if slot == "glm" else self.rest_fields, slot)
        if slot == "glm":
            # a save from before this choice was drawn with the defaults
            loaded.marks = marks_of(s.get("marks"))
            for name, setting in (("response", "response"), ("threshold", "p"),
                                  ("correction", "correction")):
                session.change(name, s["analysis"][setting])
            # not in a save from before these two choices: then it was made with these
            session.change("two_sided", s["analysis"].get("two_sided", True))
            session.change("averaged", s["analysis"].get("averaged", False))
            session.change("connectivity", s["analysis"].get("connectivity", 26))
            session.change("n_sim", s["analysis"].get("n_sim", 1000))
            session.change("clusters_by", s["analysis"].get("clusters_by", "voxels"))
            session.change("cluster_regions", s["analysis"].get("cluster_regions"))
            session.change("drop_small_parts", s["analysis"].get("drop_small_parts", True))
        else:  # not in an older save: it was made with these
            session.change("restrict_to_mask", s["analysis"].get("restrict_to_mask", True))
            session.change("reho_neighbors", s["analysis"].get("reho_neighbors", 27))
        run = self._begin_again(slot)
        token = session.start(SESSION_STEP[slot], settings=s["analysis"])
        _must(session.finish(token, look=bool(kept.warnings),
                             message=" ".join(map(whole, kept.warnings))).reason)
        _must(loaded.steps.finish(run, s["held"]))
        getattr(loaded, slot)[key] = loaded.made(kept)
        if s.get("crosshair") and not self._four_elsewhere():
            try:  # the curves are those of the crosshair
                self.api.view.crosshair = _moved(s["crosshair"], kept.affine,
                                                 self._four_grid(kept)[1])
            except Exception:  # noqa: BLE001 - then they follow it where it is
                logger.debug("the crosshair stays", exc_info=True)
