"""Step 4 of the fMRI window for the resting state: connectivity and maps. No Tk here.

:class:`StepRest` is a part of :class:`brkraw_fmri.window_model.FmriModel`; the run, the map in the
viewer and the crosshair are those of :class:`brkraw_fmri.window_model_analysis.FourShared`. Run makes
ALFF, fALFF, ReHo and the matrix of the regions and locks the step: the slot "rest" of
:mod:`brkraw_fmri.window_lock`, the step "seed" of the session. The seed map belongs to this run. It
is made after it, in a thread, and again when the crosshair has come to rest on another voxel; that
only looks, and opens or changes no step. All numbers come from :mod:`brkraw_fmri.analysis`.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .window_model_analysis import Say, Told, _moved, _plain, _read, preprocessed, said

logger = logging.getLogger(__name__)

__all__ = ["StepRest", "RestMaps", "SeedMap", "write_kept", "kept_result", "read_rest",
           "region_names",
           "seed_ball", "SEED_WINDOW", "specificity_of", "specificity_rows", "specificity_table",
           "specificity_panel", "map_colors"]

_SEED_PAUSE = 0.3  # s the crosshair rests before its seed map is made
#: Fisher z from which a seed map is drawn, and the end of its colors: the same for every seed.
SEED_WINDOW = (0.1, 1.0)
_RADIUS = 1.5  # of the seed at the crosshair, in largest voxel edges
_PERCENTILES = (2.0, 98.0)  # the colors of the other maps
#: The same in words, for the records.
COLOR_RULE = "%gnd to %gth percentile of the voxels used" % _PERCENTILES
_MAPS = (("alff", "ALFF"), ("falff", "fALFF"), ("reho", "ReHo"))
#: What can be computed, in the order of the ticks of the step.
_TICKS = ("seed_map", "alff", "falff", "reho", "region_matrix", "specificity")
_NEED_REGIONS = ("region_matrix", "specificity")
_VARIANTS = ("without_gsr", "with_gsr")
_NO_TICK = "Tick what to compute"
_SIGNAL = (("keep", "keep"), ("out", "take out"))
_NEIGHBORS = ((7, "7"), (19, "19"), (27, "27"))  # voxels of ReHo, the voxel itself included
_CROSSHAIR = "crosshair"
_REGION = "region:"
#: The fields of the specificity: the pair expected to be connected, the region expected not to be.
_PAIR = ("pair_a", "pair_b", "against")
_PAIR_NEEDS = "Requires: choose the regions"
_ATLAS_NEEDS = "Requires: atlas (step 1)"
_AND = "\n"  # between the names of a choice of several regions
_NOWHERE = object()  # equal to no place
_TOP, _NO_VALUE = 32767, -32768  # of the stored int16


@dataclass(eq=False)
class SeedMap:
    """One :class:`brkraw_fmri.analysis.SeedResult` and where its seed is."""

    # (global signal taken out, "voxel" or "region", index or label, radius in mm or None)
    place: Tuple[bool, str, Any, Optional[float]]
    result: Any
    #: the seed series, one value per volume, NaN where censored; None after "Open saved"
    curve: Optional[np.ndarray] = None

    @property
    def voxels(self) -> int:
        """How many voxels the seed series is the mean of."""
        return int(self.result.record["modules"]["seed_maps"]["seeds"][0]["seed_voxels"])


@dataclass(eq=False)
class RestMaps:
    """A :class:`brkraw_fmri.analysis.RestResult` with its grid, its regions and the last seed map."""

    result: Any
    affine: np.ndarray  # voxel of the result -> subject_ras
    mask: np.ndarray  # the voxels used
    masked: bool  # the brain mask of step 1 was used
    labels: Optional[np.ndarray]  # the atlas on the grid of the result
    table: Optional[Dict[int, str]]
    signal_out: bool  # step 2 took the global signal out
    warnings: Tuple[str, ...]
    seed: Optional[SeedMap] = None
    pair: Optional[Tuple[int, int]] = None  # the cell of the matrix that was clicked
    position: Any = ""  # it was computed in (set when it is stored)

    @property
    def voxels(self) -> int:
        return int(self.mask.sum())


# -- the files of step 2 -----------------------------------------------------------

def _read_series(path: str) -> np.ndarray:
    """The float32 series of the int16 form that earlier versions kept: ``path``.npy with a
    scale of its own for every voxel in ``path``_scale.npy."""
    stored = np.load(path + ".npy", mmap_mode="r")
    scale = np.load(path + "_scale.npy").astype(np.float32)
    out = np.empty(stored.shape, dtype=np.float32)
    for x, block in enumerate(out):
        block[:] = stored[x]
        none = block == _NO_VALUE
        block *= scale[x, ..., :1]
        block += scale[x, ..., 1:]
        block[none] = np.nan
    return out


_UNKNOWN_FORM = "The result of step 2 is in a form that this version cannot read."


def write_kept(files: Mapping[str, Any], affine: np.ndarray, tr: float,
               meta: Mapping[str, Any]) -> List[str]:
    """Write the JSON of a result of step 2 in the float32 form, last; returns every file of it.

    ``files``: role ("series", "cleaned", "unsmoothed", "normalized") -> the float32 file of the
    cache that holds it. ``meta`` has "more" at rest, where the shown file is that of "cleaned",
    else that of "series". The shown file comes first, then its JSON.
    """
    from . import __version__ as version
    from .held import Held
    from .viewer import CACHE_VERSION, _jsonable

    paths = {role: Path(path) for role, path in files.items()}
    shown = paths["cleaned" if "more" in meta else "series"]
    doc = dict(meta, version=CACHE_VERSION, kind="preprocessed", key="preprocessed",
               data_id="series", tr=tr, shape=list(Held.open(shown).shape), dtype="float32",
               affine=np.asarray(affine, dtype=float).tolist(), created=time.time(),
               brkraw_fmri_version=version, form="float32",
               files={role: path.name for role, path in paths.items()})
    beside = shown.with_suffix(".json")
    part = beside.with_name(beside.name + ".part")
    part.write_text(json.dumps(doc, default=_jsonable, indent=1))
    part.replace(beside)
    return list(dict.fromkeys(str(path) for path in (shown, beside, *paths.values())))


@dataclass(eq=False)
class Kept:
    """A kept result of step 2: what lies in the JSON, and its series."""

    meta: Dict[str, Any]
    names: Tuple[str, ...]  # the roles that are there
    series: Callable[[str], np.ndarray]  # of a role
    shown: Callable[[], np.ndarray]  # of the file itself


def kept_result(path: Any) -> Kept:
    """The result of step 2 whose shown file is ``path``; nothing of a series is read yet.

    The one place that knows the two forms. With the mark "form": "float32" a series is the
    read-only mapped array of its file; without it the int16 form of earlier versions is decoded.
    """
    from .viewer import FmriController

    file = Path(path)
    meta = json.loads(file.with_suffix(".json").read_text())
    form, rest = meta.get("form"), "more" in meta
    if form == "float32":
        from .held import Held

        def mapped(name: str) -> np.ndarray:
            return Held.open(file.with_name(name))._mapped()

        names = meta["files"]
        return Kept(meta, tuple(names), lambda role: mapped(names[role]),
                    lambda: mapped(file.name))
    if form is not None:
        raise ValueError(_UNKNOWN_FORM)

    def shown() -> np.ndarray:
        return FmriController._cache_read(file)[0]

    if rest:
        return Kept(meta, tuple(meta["more"]),
                    lambda role: _read_series(str(file.with_name("rest_" + role))), shown)
    beside = file.with_name("task_normalized")
    names = ("series",) + (("normalized",) if Path(str(beside) + ".npy").is_file() else ())
    return Kept(meta, names,
                lambda role: shown() if role == "series" else _read_series(str(beside)), shown)


def shown_series(path: str) -> Optional[np.ndarray]:
    """The normalized series of the result of step 2 whose file is ``path``; None: that file is
    what is shown."""
    kept = kept_result(path)
    name = "cleaned" if "more" in kept.meta else "normalized"
    if "normalize" not in kept.meta["record"] or name not in kept.names:
        return None
    return kept.series(name)


def read_rest(path: str, unsmoothed: bool = True) -> Tuple[Any, np.ndarray]:
    """(result of step 2 as :func:`brkraw_fmri.analysis.run_rest` takes it, affine in subject_ras).

    ``path`` is the file the viewer shows; the series are read from those beside it. The ``model``
    is missing: :func:`_with_model` makes it, once the voxels are known.
    """
    kept = kept_result(path)
    meta = kept.meta
    read = {name: kept.series(name) for name in meta["more"]
            if unsmoothed or name != "unsmoothed"}
    made, affine = preprocessed(read["series"], meta)
    return replace(made, cleaned=read["cleaned"],
                   unsmoothed=read.get("unsmoothed", made.series) if unsmoothed else None), affine


def _with_model(made: Any, affine: np.ndarray, mask: np.ndarray, signal_out: bool) -> Any:
    """``made`` with the cleaning model of step 2, the global signal taken out or not."""
    from . import analysis

    return replace(made, model=analysis._model_of(analysis._base(made, affine, mask), signal_out))


def _slim(made: Any) -> Any:
    """What a seed map reads of a result: the cleaned series and its model."""
    return replace(made, series=made.cleaned, unsmoothed=None)


@contextlib.contextmanager
def _cleaned(made: Any, affine: np.ndarray, mask: np.ndarray, signal_out: bool, report: Any,
             stop: Any, folder: Optional[str] = None):
    """``made`` cleaned with or without the global signal, as a seed map reads it.

    A series that is a mapped file is cleaned into a file of ``folder``, removed when the block
    ends (``analysis._cleaning``); its mapping stays readable for the next seed map.
    """
    from . import analysis

    made = _with_model(made, affine, mask, signal_out)
    settings = made.record["settings"]
    if signal_out == settings["global_signal"]:
        yield _slim(made)
        return
    record = dict(made.record, settings=dict(settings, global_signal=signal_out))
    with analysis._cleaning(made.series, made.model, mask, settings.get("normalize", "none"),
                            folder, report, stop) as (data, _record):
        slim = [_slim(replace(made, cleaned=data, record=record))]
        del data  # the caller alone says how long the file stays mapped
        yield slim.pop()


def _seed_curve(series: Any, kept: "RestMaps", where: Any) -> np.ndarray:
    """The series whose correlations the seed map of ``where`` (label or boolean mask) shows."""
    from .rest import _seed_series

    sel = kept.labels == where if np.ndim(where) == 0 else np.asarray(where, dtype=bool)
    keep = np.asarray(series.censor, dtype=bool)
    mean = _seed_series(series.cleaned, "seed", sel & kept.mask, kept.mask, keep)[0]
    return np.where(keep, mean, np.nan)


# -- pieces ------------------------------------------------------------------------

def region_names(labels: np.ndarray, table: Optional[Dict[int, str]]) -> Dict[int, str]:
    """label -> name of the regions of an atlas, no two the same."""
    if table is None:
        values = np.rint(labels).astype(np.int64).ravel()
        return {int(v): "label %d" % v for v in np.flatnonzero(np.bincount(values[values > 0]))}
    names = {int(k): str(v) for k, v in table.items() if int(k) > 0}
    count = Counter(names.values())
    return {k: v if count[v] == 1 else "%s (%d)" % (v, k) for k, v in names.items()}


def seed_ball(mask: np.ndarray, affine: np.ndarray, voxel: Tuple[int, ...],
              radius: float) -> np.ndarray:
    """The voxels of ``mask`` whose centers are at most ``radius`` mm from that of ``voxel``.

    A center at the radius counts, whatever the last digits of the products are.
    """
    away = np.indices(mask.shape).reshape(3, -1) - np.reshape(voxel, (3, 1))
    mm = np.sqrt(((np.asarray(affine)[:3, :3] @ away) ** 2).sum(axis=0)).reshape(mask.shape)
    return mask & (mm <= radius * (1.0 + 1e-6))


def _spread(data: np.ndarray) -> Optional[Tuple[float, float]]:
    """The limits of the colors of a map; None when it has no value."""
    shown = data[np.isfinite(data)]
    if not shown.size:
        return None
    low, high = (float(v) for v in np.percentile(shown, _PERCENTILES))
    return (low, high) if high > low else (low, low + max(abs(low) * 1e-3, 1e-6))


def map_colors(kept: "RestMaps", name: str, values: np.ndarray) -> Dict[str, Any]:
    """How the window colors a map ("seed" or one of ``_MAPS``), for the saved record."""
    shown = np.where(kept.mask, values, np.nan).astype(np.float32)
    if name == "seed":
        low, high = SEED_WINDOW
        return {"from": low, "to": high, "of": "Fisher z" if kept.result.settings.fisher else "r",
                "rule": "the same for every seed; blue to green: the same below 0",
                "voxels": int((np.abs(np.nan_to_num(shown)) >= low).sum())}
    low, high = _spread(shown) or (None, None)
    return {"from": low, "to": high, "rule": COLOR_RULE}


def _r_text(value: float) -> str:
    return "%.2f" % value if math.isfinite(value) else "no value"


def _only_ticked(result: Any, ticks: Dict[str, Any]) -> Any:
    """``result`` of run_rest without what was not ticked: the matrices that only the specificity
    needed, and why there is no specificity when none was asked for."""
    reasons, record = dict(result.reasons), dict(result.record)
    if not ticks["specificity"]:
        reasons["specificity"] = "not ticked in step 4"
    if not any(ticks[name] for name in _NEED_REGIONS):
        reasons["regions"] = "region matrix and specificity not ticked in step 4"
    matrices, homotopic = result.matrices, result.homotopic
    if not ticks["region_matrix"]:
        matrices, homotopic = {}, {}
        record["modules"] = {
            key: {n: v for n, v in module.items() if n not in ("matrix", "homotopic")}
            if key in _VARIANTS else module for key, module in record["modules"].items()}
    record["reasons"] = dict(reasons)
    return replace(result, matrices=matrices, homotopic=homotopic, reasons=reasons, record=record)


# -- the specificity ----------------------------------------------------------------

def specificity_of(result: Any) -> Optional[Dict[str, Any]]:
    """The specificity of a :class:`brkraw_fmri.analysis.RestResult`, None when it has none.

    Read from its record, so that a result that was opened again gives the same. "keep" and "out"
    (the global signal kept, taken out) hold the numbers of each side, None for one that was not
    run. "left_right" has the left against right of every chosen region: its two names, or the one
    without a partner, r of each side or None, and why. "claim" is that of :mod:`brkraw_fmri.specificity`, None without one; then "reason" says why.
    """
    record = result.record["modules"].get("specificity")
    if not record:
        return None
    out: Dict[str, Any] = {"record": record, "claim": record["claim"], "reason": record["reason"],
                           "rule": record["status_of_method"], "rules": record["rules"],
                           "caution": record["caution"], "tsnr": {}}
    beside = record["chosen_left_right"]
    kept, taken = (beside["variants"].get(name) for name in ("without_gsr", "with_gsr"))
    out["left_right"] = [
        {"names": (one["left"], one["right"]), "keep": kept and kept[at]["r"],
         "out": taken and taken[at]["r"], "reason": one["reason"]}
        for at, one in enumerate(kept or taken or [])] + [
        {"names": (one["name"],), "keep": None, "out": None, "reason": one["reason"]}
        for one in beside["without_other_side"]]
    for name, side in (("keep", "without_global_signal_regression"),
                       ("out", "with_global_signal_regression")):
        one = record[side]
        if one is None:
            out[name] = None
            continue
        pair = one["pair"]
        parameters, matched = pair["parameters"], pair["s_matched"]
        joined, apart = pair["connected"] or {}, pair["unconnected"] or {}
        out["connected"] = tuple(parameters["connected"])
        out["unconnected"] = tuple(parameters["unconnected"][1])
        for scan in pair["scans"]:
            out["tsnr"].update((scan.get("companions") or {}).get("tsnr") or {})
        out[name] = {
            "r_connected": joined.get("r"), "r_unconnected": apart.get("r"),
            "n_eff_connected": joined.get("n_eff"),
            "n_eff_unconnected": [apart[n]["n_eff"] for n in ("first", "second") if n in apart],
            "s": pair["s"], "s_reason": pair["reason"], "s_interval": pair["interval_95"],
            "s_interval_reason": pair["interval_reason"], "s_chance": pair["chance_2.5_97.5"],
            "s_chance_judged": pair["chance_rule"] == "judged",
            "matched": matched["value"], "matched_reason": matched["reason"],
            "matched_interval": matched["interval_95"],
            "matched_interval_reason": matched["interval_reason"]}
    return out


def _span(found: Optional[List[float]]) -> str:
    return "" if not found else "[%.2f, %.2f]" % tuple(found)


def specificity_claim(found: Dict[str, Any]) -> str:
    """The claim in the words of the module, or that there is none and why."""
    return found["claim"] or "none; %s" % found["reason"]


def specificity_rows(found: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """(quantity, with the global signal kept, with it taken out) of :func:`specificity_of`."""
    a, b = found["connected"]

    def number(value: Optional[float], more: str = "", why: Optional[str] = None) -> str:
        if value is None:
            return "not computed" + (": %s" % why if why else "")
        return ("%.2f %s" % (value, more)).strip()

    def effective(one: Dict[str, Any]) -> str:
        return "; ".join(", ".join("-" if v is None else "%.3g" % v for v in values)
                         for values in ([one["n_eff_connected"]], one["n_eff_unconnected"]))

    def chance(one: Dict[str, Any]) -> str:
        text = _span(one["s_chance"]) or "not computed"
        return text if one["s_chance_judged"] else text + " (not judged)"

    rows = [
        ("r of %s and %s" % (a, b), lambda one: number(one["r_connected"])),
        ("r of both with %s" % ", ".join(found["unconnected"]), lambda one: number(one["r_unconnected"])),
        ("Difference S [95 % interval]", lambda one: number(
            one["s"], _span(one["s_interval"]) or "(no interval: %s)" % one["s_interval_reason"],
            one["s_reason"])),
        ("S by chance", chance),
        ("S matched [95 % interval]", lambda one: number(
            one["matched"], _span(one["matched_interval"]) or "(no interval: %s)"
            % one["matched_interval_reason"], one["matched_reason"])),
        ("Effective degrees of freedom: connected; not connected", effective)]
    out = [(name,) + tuple("not run" if found[side] is None else text(found[side])
                           for side in ("keep", "out")) for name, text in rows]
    out[2:2] = [("Left against right: %s" % ", ".join(one["names"]),) + tuple(
        "not run" if found[side] is None else "-" if one[side] is None else "%.2f" % one[side]
        for side in ("keep", "out")) for one in found["left_right"]]
    return out


def specificity_panel(found: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """The four rows of the results panel, as :func:`specificity_rows`. Everything else is in the
    PDF, the table and the JSON file of the specificity.

    "Left and right" is the pair when it is one region on both sides; the claim is one for both
    sides."""
    pair, others = found["connected"], found["unconnected"]
    sides = any(set(one["names"]) == set(pair) for one in found["left_right"])

    def row(name: str, text: Any) -> Tuple[str, str, str]:
        kept, out = ("not run" if found[side] is None else text(found[side])
                     for side in ("keep", "out"))
        return name, kept, out

    def number(value: Optional[float], more: str = "") -> str:
        return "not computed" if value is None else ("%.2f %s" % (value, more)).strip()

    return [row("Left and right" if sides else "Connected pair",
                lambda one: number(one["r_connected"])),
            row("With %s%s" % (others[0], " + %d" % (len(others) - 1) if len(others) > 1 else ""),
                lambda one: number(one["r_unconnected"])),
            row("S [95 %]", lambda one: number(one["s"], _span(one["s_interval"]))),
            row("Result", lambda one: found["claim"] or "not shown")]


def specificity_lines(found: Dict[str, Any]) -> List[str]:
    """What stands under the rows: why a dash is there, the tSNR, the claim.

    The tSNR is of the series before cleaning, so of both sides."""
    names = found["connected"] + found["unconnected"]
    return ["%s: %s" % (", ".join(one["names"]), one["reason"])
            for one in found["left_right"] if one["reason"]] + [
        "tSNR: " + ", ".join("%s %s" % (n, "-" if found["tsnr"].get(n) is None
                                        else "%.3g" % found["tsnr"][n]) for n in names),
        "Claim: %s" % specificity_claim(found)]


def specificity_table(found: Dict[str, Any]) -> Tuple[List[List[Any]], List[str]]:
    """(rows, columns) of the table that is saved: a row for each side that was run."""
    def ends(span: Optional[List[float]]) -> List[Any]:
        return list(span) if span else [None, None]

    columns = ["global_signal", "connected_1", "connected_2", "not_connected", "r_connected",
               "r_not_connected", "s", "s_ci95_low", "s_ci95_high", "s_chance_low", "s_chance_high",
               "s_matched", "s_matched_ci95_low", "s_matched_ci95_high", "n_eff_connected",
               "n_eff_1_not_connected", "n_eff_2_not_connected", "tsnr_connected_1",
               "tsnr_connected_2", "tsnr_not_connected", "claim", "reason"]
    for at in range(1, len(found["left_right"]) + 1):
        columns += ["left_right_%d%s" % (at, end) for end in ("", "_r", "_reason")]
    tsnr, rows = found["tsnr"], []
    a, b = found["connected"]
    third = [tsnr.get(name) for name in found["unconnected"]]
    for side, name in (("keep", "kept"), ("out", "taken out")):
        one = found[side]
        if one is None:
            continue
        rows.append(
            [name, a, b, "; ".join(found["unconnected"]), one["r_connected"], one["r_unconnected"],
             one["s"], *ends(one["s_interval"]), *ends(one["s_chance"]), one["matched"],
             *ends(one["matched_interval"]), one["n_eff_connected"], *(list(one["n_eff_unconnected"]) + [None, None])[:2],
             tsnr.get(a), tsnr.get(b), third[0] if len(third) == 1 else "; ".join(
                 "n/a" if v is None else repr(v) for v in third),
             found["claim"], found["reason"]]
            + [cell for beside in found["left_right"] for cell in (
                "; ".join(beside["names"]), beside[side], beside["reason"])])
    return rows, columns


class StepRest:
    """Step 4, resting state (a part of :class:`brkraw_fmri.window_model.FmriModel`)."""

    _rest_line = Told()  # why there is no seed map of this place

    def _init_rest(self) -> None:
        self._rest_due = False  # the seed must be looked at
        self._rest_new = False  # and it may be another one than that of the map
        self._rest_time = 0.0
        self._rest_line = ""
        self._rest_job: Optional[Tuple[Any, threading.Event]] = None  # (place, stop) of the running one
        self._rest_skip: Any = _NOWHERE  # a place that makes no seed map
        self._rest_back = False  # the scan came back to the viewer
        self._rest_shown: Optional[RestMaps] = None
        # (result of the shown scan, the cleaned series its seed maps are made of), kept for speed
        self._rest_ready: Optional[Tuple[RestMaps, Any]] = None
        self._rest_names: Tuple[str, Dict[int, str]] = ("", {})
        self._rest_proposed: Tuple[Any, Dict[str, str]] = (None, {})  # (regions, their proposal)

    # -- the fields -----------------------------------------------------------

    def _rest_regions(self) -> Dict[int, str]:
        """The regions of the aligned atlas of the scan; none while it lies in another position."""
        atlas = None if self.key is None else self.atlas()
        if atlas is None or self._in_force(self._loaded.t2a) is None:
            return {}
        if self._rest_names[0] != atlas.id:
            self._rest_names = (atlas.id, region_names(atlas.labels, atlas.table))
        return self._rest_names[1]

    @staticmethod
    def _pair_names(value: str) -> Tuple[str, ...]:
        """The regions of a choice of the specificity: more than one is their mean series.

        By name, not by label: in another atlas the same label is another region.
        """
        return tuple(value.split(_AND)) if value else ()

    def _proposed_pair(self) -> Dict[str, str]:
        """The choices of the specificity that the names of the regions give, "" without them."""
        from . import analysis

        regions = self._rest_regions()
        if self._rest_proposed[0] is not regions:
            found, out = analysis.propose_pairs(list(regions.values())), dict.fromkeys(_PAIR, "")
            if found is not None:
                groups = [(name,) for name in found["connected"]] + [found["unconnected"]]
                out = {field: _AND.join(group) for field, group in zip(_PAIR, groups)}
            self._rest_proposed = regions, out
        return self._rest_proposed[1]

    def _pair_apart(self, fields: Dict[str, Any]) -> bool:
        """Whether the regions chosen for the specificity are all different ones."""
        names = [one for name in _PAIR for one in self._pair_names(fields[name])]
        return len(names) == len(set(names))

    def _pair_options(self) -> Dict[str, List[Tuple[str, str]]]:
        """The regions by name, after an empty choice; nothing without regions."""
        regions = self._rest_regions()
        if not regions:
            return {name: [] for name in _PAIR}
        one = [("", "")] + [(name, name) for name in regions.values()]
        several = self._proposed_pair()["against"]
        names = self._pair_names(several)
        more = [(several, ", ".join(names))] if len(names) > 1 else []
        return {"pair_a": one, "pair_b": one, "against": one[:1] + more + one[1:]}

    def specificity_needs(self) -> str:
        """The one line that says why a run gives no specificity, "" when it does."""
        if self.key is None or self.position_waits():
            return ""
        if not self._rest_regions():
            return _ATLAS_NEEDS
        fields = self.rest_fields()
        return "" if all(fields[name] for name in _PAIR) else _PAIR_NEEDS

    def rest_options(self) -> Dict[str, List[Tuple[str, str]]]:
        """(value, text) of the drop-downs."""
        fields = self.rest_fields()
        return {"seed": [(_CROSSHAIR, "at the crosshair")] + [
                    (_REGION + str(label), name) for label, name in self._rest_regions().items()],
                "signal": list(_SIGNAL), "reho_neighbors": list(_NEIGHBORS),
                **self._pair_options(), "map": self._rest_maps(fields)}

    def _rest_maps(self, fields: Dict[str, Any]) -> List[Tuple[str, str]]:
        """The maps of the result; before a run, those that are ticked."""
        kept = self.rest_result()
        return ([("seed", "Seed map")] if fields["seed_map"] else []) + [
            (name, text) for name, text in _MAPS
            if (fields[name] if kept is None else getattr(kept.result, name) is not None)]

    def rest_fields(self) -> Dict[str, Any]:
        """The fields: the defaults of ``RestSettings`` with what was chosen over them.

        The global signal is that of step 2 until another choice is made; "radius" (mm) is None
        as long as the voxel size is not known. The regions of the specificity are those proposed
        by their names, "" where there is none. The ticks ``_TICKS`` are the choice, also while
        there are no regions: what is computed is :meth:`_rest_ticked`. "map" is "" when there is
        no map to show.
        """
        from . import analysis

        base = analysis.RestSettings()
        out: Dict[str, Any] = {name: getattr(base, name) for name, _text in _MAPS}
        out.update(seed=_CROSSHAIR, map="seed", seed_map=True, region_matrix=True,
                   specificity=False, restrict_to_mask=base.restrict_to_mask,
                   reho_neighbors=base.reho_neighbors,
                   signal="out" if self._vals().get("pre", {}).get("global_signal") else "keep",
                   **self._proposed_pair())
        out.update(self._vals().get("rest", {}))
        known = set(self._rest_regions().values())
        if not (all(known.issuperset(self._pair_names(out[name])) for name in _PAIR)
                and self._pair_apart(out)):
            out.update(self._proposed_pair())  # chosen for another atlas
        if "radius" not in out:
            out["radius"] = self._usual_radius()
        if out["seed"] != _CROSSHAIR and self._label(out["seed"]) not in self._rest_regions():
            out["seed"] = _CROSSHAIR
        offered = [name for name, _text in self._rest_maps(out)]
        if out["map"] not in offered:
            out["map"] = offered[0] if offered else ""
        return out

    def _rest_ticked(self) -> Dict[str, Any]:
        """:meth:`rest_fields` with the ticks in force: without regions those that need them are
        off. The choice stays, so that it is back with the regions."""
        out = self.rest_fields()
        if not self._rest_regions():
            out.update(dict.fromkeys(_NEED_REGIONS, False))
        return out

    def _usual_radius(self) -> Optional[float]:
        """1.5 times the largest voxel edge of the scan; preprocessing has read its image.

        Only looked up, never read here: the fields are asked for at every change of the window.
        """
        from . import space

        found = None if self._loaded is None else self._loaded.raw.get(self.key)
        if found is None:
            return None
        return float(_RADIUS * max(space.voxel_size(found[1]["subject_ras"])))

    @staticmethod
    def _label(seed: str) -> int:
        return int(seed[len(_REGION):])

    def _rest_settings(self) -> Any:
        from . import analysis

        fields = self._rest_ticked()
        first, second, third = (self._pair_names(fields[name]) for name in _PAIR)
        # both choices of the global signal are for the matrix, which needs regions
        chosen = {"connected": first + second, "unconnected": third} if (
            fields["specificity"] and first and second and third) else {}
        return analysis.RestSettings(both=any(fields[n] for n in _NEED_REGIONS),
                                     **chosen,
                                     restrict_to_mask=fields["restrict_to_mask"],
                                     reho_neighbors=fields["reho_neighbors"],
                                     **{name: fields[name] for name, _text in _MAPS})

    def set_rest_field(self, name: str, value: Any) -> str:
        """Take one field: seed_map, alff, falff, reho, region_matrix, specificity (what is
        computed), seed, radius, signal, restrict_to_mask, reho_neighbors, or one of the
        specificity: pair_a, pair_b, against.

        Returns why not, "" when taken. An empty radius is the usual one again.
        """
        why = self._gate("rest")
        if self.key is None or why:
            self.on_change()
            return why
        if name == "radius":
            try:
                value = float(str(value).strip()) if str(value).strip() else None
            except ValueError:
                value = math.nan
            if value is not None and not (math.isfinite(value) and value >= 0):
                return Say.RADIUS_WRONG
        elif name in ("seed", "signal", "reho_neighbors") + _PAIR:
            if value not in [v for v, _text in self.rest_options()[name]]:
                raise ValueError("%s: %r is not one of the choices" % (name, value))
            if name in _PAIR and not self._pair_apart(dict(self.rest_fields(), **{name: value})):
                return Say.REGION_TWICE
        elif name in _TICKS or name == "restrict_to_mask":
            value = bool(value)
        else:
            raise ValueError("there is no field %r" % name)
        self._loaded.steps.choose(self.key, "rest", name, value)
        chosen = self._vals().setdefault("rest", {})
        chosen[name] = value
        if value is None:
            del chosen[name]
        self.message4 = ""
        self.changed()
        return ""

    def set_rest_view(self, value: str) -> None:
        """Which map is shown; it can be chosen while the step is locked."""
        if self.key is None or value not in dict(self.rest_options()["map"]):
            return
        self._vals().setdefault("rest", {})["map"] = value
        self._rest_new, self._rest_back = True, False
        self._rest_time, self._rest_skip, self._rest_line = 0.0, _NOWHERE, ""
        self.changed()

    def rest_missing(self) -> str:
        """The one line that says why the step cannot run yet, "" when it can."""
        return "Requires: scan" if self.key is None else self.step_line("four")

    def rest_nothing(self) -> str:
        """The line that asks for a tick when nothing is to be computed, else ""."""
        if self.key is None:
            return ""
        ticked = self._rest_ticked()
        if any(ticked[name] for name in _TICKS):
            return ""
        return _NO_TICK

    # -- run ------------------------------------------------------------------

    def rest_result(self) -> Optional[RestMaps]:
        """The result of the shown scan, None when there is none."""
        return self.four_result() if self.mode == "rest" else None

    def run_rest(self) -> None:
        from . import analysis, steps

        if self._gate("rest", say="message4"):
            return
        atlas = names = laid = s2a = series = None
        ticks: Dict[str, Any] = {}
        folder = ""  # of the files of step 2

        def prepare() -> Tuple[Any, Dict[str, Any]]:
            nonlocal atlas, names, laid, s2a, folder
            folder = os.path.dirname(self.session.step("preprocess")["files"][0])
            fields = self._rest_ticked()
            ticks.update(fields)
            names = self._rest_regions()
            # the atlas is placed only for what is asked of it
            if names and (any(fields[n] for n in _NEED_REGIONS)
                          or fields["seed_map"] and fields["seed"] != _CROSSHAIR):
                atlas, laid = self.atlas(), self._loaded.t2a["matrix"]
                s2a = self._s2a(self.key)["matrix"]
            settings = self._rest_settings()
            self.session.change("restrict_to_mask", settings.restrict_to_mask)
            self.session.change("reho_neighbors", settings.reho_neighbors)
            return settings, {n: fields[n] for n in ("seed", "radius", "signal")}

        def compute(made: Any, affine: np.ndarray, used: np.ndarray, how: Dict[str, Any],
                    settings: Any, report: Any, stop: Any) -> RestMaps:
            nonlocal series
            labels = table = None
            warnings: Tuple[str, ...] = ()
            if atlas is not None:
                try:
                    labels = steps.place_atlas(atlas.labels, atlas.affine, used.shape, affine,
                                               atlas_to_anatomy=laid, scan_to_anatomy=s2a,
                                               mask=used, table=names, cancel=stop).labels
                    table = names
                except ValueError as exc:  # the maps need no atlas
                    logger.warning("step 4: %s", exc, exc_info=True)
                    warnings = ("No regions and no matrix: %s." % str(exc).rstrip("."),)
            signal_out = bool(made.record["settings"]["global_signal"])
            made = _with_model(made, affine, used, signal_out)
            regions = any(ticks[n] for n in _NEED_REGIONS)
            result = analysis.run_rest(made, affine, used, settings,
                                       labels if regions else None, table if regions else None,
                                       progress=report, cancel=stop, keep_going=True,
                                       scratch=folder)
            result.record["voxels_used"] = how
            if labels is not None:
                result = _only_ticked(result, ticks)
            series = _slim(made)
            return RestMaps(result, affine, used, "master" in how, labels, table, signal_out,
                            warnings)

        def taken(kept: RestMaps) -> None:
            if kept.signal_out == (self.rest_fields()["signal"] == "out"):
                self._rest_ready = (kept, series)

        self._run_four("Computing the maps...", "The maps were",
                       self.rest_missing() or self.rest_nothing(), prepare,
                       read_rest, compute, taken)

    # -- the seed map -----------------------------------------------------------

    def _rest_moved(self) -> None:
        """The crosshair moved: the seed map follows once it has come to rest."""
        waits = self._rest_due and self._rest_new
        self._rest_due, self._rest_time = True, time.monotonic()
        if waits or self.mode != "rest" or self.rest_result() is None:
            return
        fields = self.rest_fields()
        if fields["map"] == "seed" and fields["seed"] == _CROSSHAIR:
            self._rest_new = True
            self.on_change()  # it says at once that it works

    def seed_works(self) -> bool:
        """Whether a seed map is on its way."""
        kept = self.rest_result()
        if kept is None or self.rest_fields()["map"] != "seed":
            return False
        return self._rest_job is not None or (
            self._rest_due and (self._rest_new or kept.seed is None))

    def _follow_rest(self) -> None:
        """The seed after any change (for ``changed`` only)."""
        kept = self.rest_result()
        if kept is not self._rest_shown:
            if self._rest_ready is not None and self._rest_ready[0] is not kept:
                self._rest_ready = None  # the series of one scan are held, not of all
            self._rest_shown, self._rest_back, self._rest_line = kept, True, ""
            self._rest_skip = _NOWHERE
            if self._rest_job is not None:
                self._rest_job[1].set()
        elif kept is not None and self._four_elsewhere():
            self._rest_back = True
        self._rest_due = kept is not None

    def _seed_place(self, kept: RestMaps) -> Optional[Tuple[Any, str]]:
        """(place of the chosen seed, "") or (None, why there is none); None: not known yet."""
        fields = self.rest_fields()
        out = fields["signal"] == "out"
        if fields["seed"] != _CROSSHAIR:
            label = self._label(fields["seed"])
            if kept.labels is None or not ((kept.labels == label) & kept.mask).any():
                return None, "%s has no voxel on this scan." % self._rest_regions()[label]
            return (out, "region", label, None), ""
        found = self._crosshair_voxel(kept)
        if found is None:
            return None
        _at, voxel, line = found
        return (None, line) if line else ((out, "voxel", voxel, fields["radius"]), "")

    def rest_tick(self) -> None:
        """Make the map of the present seed, once the crosshair has come to rest."""
        if not self._rest_due or time.monotonic() - self._rest_time < _SEED_PAUSE:
            return
        kept = self.rest_result()
        if kept is None or self.rest_fields()["map"] != "seed":
            self._rest_due = False
            return
        job = self._rest_job
        if self.hand is not None or self._reading or (self.step_busy and job is None):
            return
        try:
            found = self._seed_place(kept)
        except Exception as exc:  # noqa: BLE001 - said in plain words
            logger.warning("step 4: %s", exc, exc_info=True)
            found = None, said("The seed cannot be read: %s.", exc)
        if found is None:
            return  # an image that is still changing sends no further event
        place, line = found
        if job is not None:
            if place != job[0]:
                job[1].set()  # only the last place is computed: it follows when this one has ended
            elif not job[1].is_set():
                self._rest_due = self._rest_new = False
            return
        self._rest_due = self._rest_new = False
        if place is None:
            self._rest_line, self._rest_skip = line, _NOWHERE
            self._rest_back = bool(self._four_elsewhere())
            self.on_change()
            return
        if self._rest_back:
            self._rest_line = ""  # it was of the other image
            if kept.seed is not None:  # back at a scan: its map stays
                self._rest_skip = place
        self._rest_back = False
        if place == self._rest_skip:
            self.on_change()
            return
        self._rest_skip, self._rest_line = _NOWHERE, ""
        if kept.seed is not None and place == kept.seed.place:
            self.on_change()
        else:
            self._make_seed(kept, place)

    def _make_seed(self, kept: RestMaps, place: Tuple[bool, str, Any, Optional[float]]) -> None:
        from . import analysis

        loaded, file = self._loaded, self.session.step("preprocess")["files"][0]
        fisher = kept.result.settings.fisher
        folder = os.path.dirname(file)
        found = self._rest_ready
        ready = found[1] if found is not None and found[0] is kept else None
        out, kind, where, radius = place
        if kind == "voxel":
            where = seed_ball(kept.mask, kept.affine, where, radius or 0.0)

        def work(stop: threading.Event, report: Any) -> Optional[Tuple[SeedMap, Any]]:
            from . import Cancelled

            try:
                if ready is None:
                    made, _affine = _read(lambda path: read_rest(path, unsmoothed=False), file)
                    if stop.is_set():
                        return None
                    cleaning = _cleaned(made, kept.affine, kept.mask, out, report, stop, folder)
                else:
                    cleaning = contextlib.nullcontext(ready)
                with cleaning as series:
                    result = analysis.seed_map(series, kept.affine, kept.mask, where, kept.labels,
                                               kept.table, global_signal=out, fisher=fisher,
                                               progress=report, cancel=stop, scratch=folder)
                    curve = _seed_curve(series, kept, where)
            except Cancelled:  # the crosshair moved on: no failure, nothing for the log
                return None
            return SeedMap(place, result, curve), series

        def done(result: Any, error: Optional[BaseException]) -> None:
            stopped = self._rest_job is not None and self._rest_job[1].is_set()
            self._rest_job, self._rest_due = None, True
            if kept is not self.rest_result():
                if loaded is self._loaded and self._in_force(kept) is None:
                    self._tell_held_back()
                return  # of another scan, or of a run that a reset took away
            if result is not None:
                self._rest_ready = (kept, result[1])
            if stopped:  # the seed is somewhere else by now
                return
            if error is not None:
                self._rest_skip = place
                self._rest_line = _plain(error, "The seed map was")
                return
            kept.seed = result[0]
            self.changed()

        def canceled() -> None:
            self._rest_job, self._rest_skip = None, place
            self._rest_line = "The seed map was canceled: %s." % (
                "move the crosshair to make another" if kind == "voxel"
                else "choose \"Seed map\" again to make it")

        self._rest_job = (place, threading.Event())  # until the job is there
        if self.task("Computing the seed map...", work, done, canceled):
            self._rest_job = (place, self._step_job.stop)
        else:
            self._rest_job, self._rest_due = None, True

    # -- what is shown --------------------------------------------------------

    def _not_made(self, kept: RestMaps, fields: Dict[str, Any]) -> str:
        """One line: what was ticked and could not be made, and why."""
        result = kept.result
        missing = [(name, text, getattr(result, name) is None) for name, text in _MAPS]
        missing += [("matrix" if name == "region_matrix" else name, text,
                     kept.labels is not None and (not result.matrices if name == "region_matrix"
                                                  else specificity_of(result) is None))
                    for name, text in (("region_matrix", "Region matrix"),
                                       ("specificity", "Specificity"))]
        why: Dict[str, List[str]] = {}
        for name, text, gone in missing:
            if gone and fields["region_matrix" if name == "matrix" else name]:
                why.setdefault(result.reasons.get(name, "it has no value"), []).append(text)
        return "Not made: %s." % "; ".join(
            "%s (%s)" % (", ".join(texts), reason) for reason, texts in why.items()) if why else ""

    def _rest_choice(self, kept: RestMaps) -> tuple:
        """What the drawn map depends on, beside the result."""
        chosen = self.rest_fields()["map"]
        return chosen, kept.seed if chosen == "seed" else None

    def _seed_text(self, kept: RestMaps) -> str:
        """The seed of the last map: a region, or the voxel as the viewer counts and its radius."""
        _out, kind, at, radius = kept.seed.place
        if kind == "region":
            return kept.table[at]
        try:
            text = "voxel %d, %d, %d" % _moved(at, kept.affine, self._four_grid(kept)[1])
        except Exception:  # noqa: BLE001 - the scan is not shown: its places are not known
            text = "a voxel"
        count = kept.seed.voxels
        return "%s, radius %.4g mm, %d voxel%s" % (text, radius or 0.0, count,
                                                   "" if count == 1 else "s")

    def rest_map(self) -> Optional[Dict[str, Any]]:
        """The chosen map on the grid of the result, NaN outside the voxels used; None: not there.

        "window": the limits of its colors, None when no voxel reaches them.
        """
        kept = self.rest_result()
        if kept is None:
            return None
        chosen = self.rest_fields()["map"]
        if not chosen:
            return None
        if chosen == "seed":
            if kept.seed is None:
                return None
            values, name = kept.seed.result.values, "Seed map: %s" % self._seed_text(kept)
        else:
            values, name = getattr(kept.result, chosen), dict(_MAPS)[chosen]
            if values is None:
                return None
        data = np.where(kept.mask, values, np.nan).astype(np.float32)
        window = SEED_WINDOW if chosen == "seed" else _spread(data)
        voxels = 0 if window is None else int((np.abs(np.nan_to_num(data)) >= window[0]).sum())
        return {"map": chosen, "name": name, "data": data, "voxels": voxels,
                "window": window if voxels else None}

    def _rest_overlay(self) -> Optional[Dict[str, Any]]:
        found = self.rest_map()
        return None if found is None or found["window"] is None else found

    def _rest_head(self, kept: Optional[RestMaps]) -> List[str]:
        """The first line of the step: the voxels that are used, and that a mask there is is not."""
        missing = self.rest_missing()
        restricted = (self.rest_fields()["restrict_to_mask"] if kept is None
                      else kept.result.settings.restrict_to_mask)
        if restricted or self._loaded is None or self._loaded.master is None or (
                kept is None and missing):
            return self._four_head(kept, missing)
        return ["Not restricted to the mask: %svoxels with signal" % (
            "" if kept is None else "%d " % kept.voxels)]

    def rest_lines(self) -> str:
        """What the step says under its fields: voxels, the map and its limits, errors."""
        kept = self.rest_result()
        lines = self._rest_head(kept)
        if kept is not None:
            fields = self._rest_ticked()
            chosen, found = fields["map"], self.rest_map()
            signal = {True: "taken out", False: "kept"}
            lines.append(self._not_made(kept, fields))
            if found is not None and chosen == "seed":
                lines.append("%s, global signal %s" % (found["name"], signal[kept.seed.place[0]]))
                lines.append("No voxel reaches z %g." % SEED_WINDOW[0] if found["window"] is None
                             else Say.COLORS % (("z",) + SEED_WINDOW))
            elif found is not None:
                lines.append("%s, global signal %s as in step 2" % (found["name"],
                                                                     signal[kept.signal_out]))
                lines.append("The map has no value." if found["window"] is None
                             else Say.COLORS % ((found["name"],) + found["window"]))
            if chosen == "seed":
                lines.append("The seed map is being computed..." if self.seed_works()
                             else self._rest_line)
            lines += kept.warnings
        return "\n".join(t for t in lines + [kept and self._four_draw_error, self.message4] if t)

    # -- the specificity ----------------------------------------------------------

    def rest_specificity(self) -> Optional[Dict[str, Any]]:
        """What the results panel shows of the specificity, None without regions.

        "rows" and "lines"; without a specificity no rows, and the line says why.
        """
        kept = self.rest_result()
        if kept is None or kept.labels is None:
            return None
        found = specificity_of(kept.result)
        if found is None:
            if not self._rest_ticked()["specificity"]:
                return None
            return {"rows": [], "lines": ["Specificity: not computed: %s"
                                          % kept.result.reasons.get("specificity", "no value")]}
        return {"rows": specificity_panel(found), "lines": []}

    # -- the matrix -------------------------------------------------------------

    def rest_matrix(self) -> Optional[Dict[str, Any]]:
        """The correlations (r) of the regions that have a value, None without regions.

        "names", "keep" and "out" (the global signal kept, taken out), "limit": the largest absolute
        value beside the diagonal, "regions": how many the atlas has.
        """
        kept = self.rest_result()
        if kept is None or len(kept.result.matrices) < 2:
            return None
        both = [kept.result.matrices[name] for name in ("without_gsr", "with_gsr")]
        have = np.flatnonzero(np.any([np.isfinite(np.diag(m.r)) for m in both], axis=0))
        if not have.size:
            return None
        keep, out = (m.r[np.ix_(have, have)] for m in both)
        values = np.abs(np.stack([keep, out])[:, ~np.eye(have.size, dtype=bool)])
        values = values[np.isfinite(values)]
        return {"source": kept, "names": [both[0].names[i] for i in have], "keep": keep, "out": out,
                "limit": float(values.max()) if values.size and values.max() > 0 else 1.0,
                "regions": len(both[0].names)}

    def pick_pair(self, row: int, column: int) -> None:
        """A click on a cell of the matrix."""
        kept = self.rest_result()
        if kept is not None:
            kept.pair = (row, column)
            self.on_change()

    def rest_seed_curve(self) -> Optional[Dict[str, Any]]:
        """"volume" (of the scan, the first is 0) and "signal" of the last seed, drawn where there
        is no matrix; None without one."""
        kept = self.rest_result()
        if kept is None or kept.seed is None or kept.seed.curve is None:
            return None
        signal = kept.seed.curve
        left_out = int(self.session.value("left_out") or 0)
        return {"source": kept.seed, "volume": np.arange(signal.size) + left_out,
                "signal": signal}

    def rest_panel_text(self) -> str:
        """What the results panel says above its picture: the pair of the matrix, and without one
        what is missing and why, and the facts of the seed map."""
        kept = self.rest_result()
        if self.rest_matrix() is not None or kept is None:
            return self.matrix_line()
        fields = self._rest_ticked()
        if kept.labels is None:
            lines = ["No region matrix and no specificity: there is no atlas (step 1)."]
        else:
            lines = [self._not_made(kept, fields) or self.matrix_line()
                     or "No region matrix: it was not ticked."]
        if kept.seed is not None:
            values = kept.seed.result.values
            found = values[kept.mask & np.isfinite(values)]
            lines.append("Seed map: %s, global signal %s." % (
                self._seed_text(kept), "taken out" if kept.seed.place[0] else "kept"))
            if found.size:
                lines.append("%d voxels with z %g or more." % (
                    int((np.abs(found) >= SEED_WINDOW[0]).sum()), SEED_WINDOW[0]))
            if kept.seed.curve is None:
                lines.append("No curve of the seed: a save does not hold it.")
        elif fields["seed_map"]:
            lines.append("The seed map is being computed..." if self.seed_works()
                         else self._rest_line or "No seed map yet: it follows the crosshair.")
        else:
            lines.append("No seed map: it was not ticked.")
        made = [text for name, text in _MAPS if getattr(kept.result, name) is not None]
        if made:
            lines.append("Maps on the scan: %s." % ", ".join(made))
        return "\n".join(lines)

    def matrix_line(self) -> str:
        """The pair of regions that was clicked, with both correlations."""
        found = self.rest_matrix()
        if found is None:
            return "No regions: no matrix" if self._rest_ticked()["region_matrix"] else ""
        pair = found["source"].pair
        if pair is None:
            return Say.REGIONS % (len(found["names"]), found["regions"])
        i, j = pair
        return Say.PAIR % (
            found["names"][i], found["names"][j], _r_text(found["keep"][i, j]),
            _r_text(found["out"][i, j]))
