"""The work of steps 3 (quality check) and 4 (GLM, average, connectivity) without a window.

A :class:`brkraw_fmri.steps.PreprocessResult`, the affine of its scan (voxel to world, RAS in mm),
a 3D mask and, where needed, 3D labels on the grid of the scan with a table label -> name go in; a
result object comes out. The calculations are those of the other modules of brkraw_fmri. No input
array is changed.

Every function takes ``progress(text, fraction)`` and ``cancel`` (threading.Event); a set ``cancel``
raises :class:`brkraw_fmri.Cancelled`, also when it is set inside ``progress``. A wrong setting
raises ValueError "name: got ..., allowed: ..." before any calculation. Every result has
``record``, plain JSON with the settings as used (defaults filled in) and the records of the
modules called.

Censored volumes (``PreprocessResult.censor``, True = kept) enter no fit, average, correlation or
tSNR. They stay in the items of the quality check that show the scan itself or why they were
censored: raw views, motion parameters, displacement, DVARS and the counts of lost volumes. The
volumes left out at the start are in no number but the steady start. Volume i of a result is
volume i + leave_out of the scan: events are given from the first volume of the scan and are
shifted here.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import logging
import math
import mmap
import os
import re
import uuid
import warnings as _warnings
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import __version__
from . import clean as _clean
from . import clusters as _clusters
from . import epochs as _epochs
from . import glm as _glm
from . import held as _held
from . import hrf as _hrf
from . import metrics as _metrics
from . import output as _output
from . import preprocess as _ops
from . import rest as _rest
from . import space as _space
from . import specificity as _specificity
from . import stats as _stats
from . import study_mask as _study_mask
from . import timing as _timing
from .quality import common as _common
from .quality import levels as _levels
from .quality import rest as _qrest
from .quality import task as _qtask
from . import steps as _steps
from .steps import (_SHARE_NEEDED, Cancelled, PreprocessResult, PreprocessSettings, _affine,
                    _array, _bad,
                    _choice, _flag, _hooks, _labels, _mask3, _params6, _part, _plain, _real,
                    _table, _tick, _whole)

logger = logging.getLogger(__name__)

__all__ = ["TaskSettings", "RestSettings", "QualitySettings", "task_model", "run_task",
           "rethreshold", "event_curves", "fit_curve", "run_rest", "seed_map", "join",
           "propose_pairs", "run_quality", "TaskModel", "TaskResult", "EventCurves", "FitCurve",
           "RestResult", "SeedResult", "JoinedResult", "QualityBlock", "QualityResult"]

_DERIVATIVES = ("time", "dispersion")
_CORRECTIONS = ("cluster", "none")
_CLUSTERS_BY = ("voxels", "region")
_UNITS = ("percent", "zscore")
_MATRICES = ("correlation", "partial")
_MODES = ("task", "rest")
_MOTION = (0, 6, 12, 24)
_SPEC_KEYS = ("name", "params", "scaling", "formula", "curve")
_MEAN_NAME = "all conditions (mean)"
_PRE = 5.0  # s before the event, up to a whole number of TR
_LINEAR = "drift_linear"  # the column of the linear drift; the cosines are drift1, drift2, ...
_POST_AFTER = 20.0  # s after the longest event
_DEFAULT_BAND = (0.01, 0.1)  # Hz
_VARIANTS = ("without_gsr", "with_gsr")
_DIGEST_VALUES = 8 * 1024 * 1024  # values of a series whose digest takes well under 1 s
_DIGEST_VOXELS = 4096
_STAGES = ("before-preprocess", "after-preprocess")
_WITH_CENSORED = "the censored volumes are in it, the volumes left out at the start are not"
# the items of the quality check that censored or left-out volumes are in, and why
_VOLUMES_OF = dict(
    {key: "shows the scan itself: " + _WITH_CENSORED
     for key in ("temporal_mean", "temporal_min", "temporal_max", "saturation")},
    motion_curves="shows the motion of the whole run: " + _WITH_CENSORED,
    motion_fd="shows why volumes are censored: " + _WITH_CENSORED,
    motion_fd_power="shows the motion of the whole run: " + _WITH_CENSORED,
    motion_share_left="counts the volumes to censor: " + _WITH_CENSORED,
    dvars="shows why volumes are censored: " + _WITH_CENSORED,
    volumes_lost="counts the censored volumes; the volumes left out at the start are not in it",
    steady_start="shows the scan itself: the first volume is judged also when it is censored, and "
                 "the volumes left out at the start are in it, the other censored volumes are not")
#: What a GLM on the averaged block (``TaskSettings.averaged``) is, for every record and report.
AVERAGED_NOTE = ("the GLM is fitted to the average around the events, one block for each condition: "
                 "its p values rest on the average and are no test over the whole run")
#: Why a one-sided p above 0.5 is refused.
ONE_SIDED_P = "One-sided: p must be 0.5 or below, or values below 0 would pass the threshold."
_LATER = "after preprocessing"  # why an item of the stage before it is not computed
# the unit of an item of the quality check, so that it is the same when it is not computed
_ITEM_UNITS = {"alignment": "0 to 1", "degrees_of_freedom": "frames",
               "stimulus_timing": "counts, s", "motion_with_stimulus": "Pearson r",
               "volumes_lost": "percent", "regressor_overlap": "abs Pearson r",
               "gcor": "dimensionless, 0 to 1", "global_map": "Pearson r",
               "motion_explained": "share (R squared)"}


# --------------------------------------------------------------------------- settings

def _known(cls, mapping: Any) -> dict:
    known = [f.name for f in fields(cls)]
    if not isinstance(mapping, Mapping):
        raise _bad("mapping", type(mapping).__name__, "a mapping with the keys " + ", ".join(known))
    unknown = sorted(str(k) for k in mapping if k not in known)
    if unknown:
        raise _bad("settings", unknown, "the keys " + ", ".join(known))
    return dict(mapping)


def _is_name(value: Any) -> bool:
    """A text that names something: not empty and not only blanks."""
    return isinstance(value, str) and bool(value.strip())


def _listed_values(value: Any) -> bool:
    """A list, a tuple or an array of one axis."""
    return isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim == 1)


def _curve(value: Any) -> Any:
    """A response curve as ``hrf.make`` takes it: text, or two sequences of the same length."""
    if value is None or isinstance(value, str):
        return value
    allowed = "exactly two sequences of the same length: times (s) and values"
    if isinstance(value, np.ndarray) and value.ndim == 2:
        value = list(value)
    if not isinstance(value, (list, tuple)) or len(value) != 2 \
            or not all(_listed_values(v) for v in value) or len(value[0]) != len(value[1]):
        raise _bad("curve", value, allowed)
    times, values = ([_real("curve", v, allowed, lambda x: True) for v in row] for row in value)
    return times, values


def _response_params(value: Any) -> dict:
    """The parameters of a response as a mapping. Text ("peak=5") stays text for ``hrf.make``."""
    allowed = "None, a mapping name -> number, 'name=number' or a list of such texts"
    if value is None:
        return {}
    if isinstance(value, Mapping):
        out = dict(value)
    else:
        texts = [value] if isinstance(value, str) else value
        if not isinstance(texts, (list, tuple)) or not all(isinstance(v, str) for v in texts):
            raise _bad("params", value, allowed)
        out = _hrf.parse_params(list(texts))
        if len(out) != sum(bool(part.strip()) for v in texts for part in v.split(",")):
            raise _bad("params", value, allowed + ", each name once")
    for key, one in out.items():
        if key in ("scaling", "formula", "curve") or one is None:  # None: hrf.make judges it
            continue
        if not isinstance(one, str):
            _real("params[%r]" % key, one, "a number", lambda v: True)
        if key == "oversampling" and not _hrf._number(one, key).is_integer():
            raise _bad("params[%r]" % key, one, "a whole number")
    return out


def _response_words(params: dict, given: Mapping[str, Any]) -> dict:
    """``scaling``, ``formula`` and ``curve`` of a response, which may stand beside the parameters
    or, once, among them; they are taken out of ``params``."""
    out = {}
    for key in ("scaling", "formula", "curve"):
        inner, value = params.pop(key, None), given.get(key)
        if inner is not None and value is not None:
            raise _bad(key, [value, inner], "one value, beside the parameters or among them")
        value = inner if value is None else value
        if key == "curve":
            value = _curve(value)
        elif value is not None and (not isinstance(value, str) or not value.strip()):
            raise _bad(key, value, "None or " + ("one of " + ", ".join(_hrf.SCALINGS)
                                                 if key == "scaling" else "a text"))
        out[key] = value
    return out


def _spec_dict(value: Any) -> dict:
    """One response model (a name, a mapping of ``hrf.make`` arguments or an HRFSpec) with every
    value filled in, as plain JSON."""
    allowed = ("a response name of hrf.make or a mapping with the keys " + ", ".join(_SPEC_KEYS))
    given: Mapping[str, Any] = {}
    params = None
    if isinstance(value, _hrf.HRFSpec):
        name = value.name
        given = {"scaling": value.scaling, "formula": value.formula, "curve": value.curve}
        params = dict(value.params, length=value.length)
        if value.oversampling is not None:
            params["oversampling"] = value.oversampling
    elif isinstance(value, str):
        name = value
    elif isinstance(value, Mapping) and isinstance(value.get("name"), str) \
            and set(value) <= set(_SPEC_KEYS):
        name, given, params = value["name"], value, value.get("params")
    else:
        raise _bad("response", value, allowed)
    try:
        params = _response_params(params)
        words = _response_words(params, given)
        spec = _hrf.make(name, params, **words)
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise _bad("response", value, "%s (%s)" % (allowed, exc)) from None
    out = dict(spec.params, length=spec.length)
    if spec.oversampling is not None:
        out["oversampling"] = spec.oversampling
    return {"name": spec.name, "params": out, "scaling": spec.scaling, "formula": spec.formula,
            "curve": None if spec.curve is None else [list(v) for v in spec.curve]}


def _is_one_spec(value: Any) -> bool:
    if isinstance(value, (str, _hrf.HRFSpec)):
        return True
    return (isinstance(value, Mapping) and isinstance(value.get("name"), str)
            and set(value) <= set(_SPEC_KEYS))


def _spec_of(data: Mapping[str, Any]) -> _hrf.HRFSpec:
    curve = data["curve"]
    return _hrf.make(data["name"], dict(data["params"]), scaling=data["scaling"],
                     formula=data["formula"],
                     curve=None if curve is None else (curve[0], curve[1]))


def _contrast_value(name: str, value: Any) -> Any:
    allowed = ("an expression over the condition names, a list of weights in the order of the "
               "sorted names or a mapping condition -> weight")
    label = "contrasts[%r]" % name
    if isinstance(value, str):
        if not value.strip():
            raise _bad(label, value, allowed)
        return value
    if isinstance(value, Mapping):
        if not value or not all(isinstance(k, str) for k in value):
            raise _bad(label, value, allowed)
        return {k: _real(label, v, allowed, lambda x: True) for k, v in value.items()}
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim == 1):
        out = [_real(label, v, allowed, lambda x: True) for v in value]
        if not out:
            raise _bad(label, value, allowed)
        return out
    raise _bad(label, value, allowed)


@dataclass(frozen=True)
class TaskSettings:
    """Settings of a task analysis.

    ``response`` is one response model or a mapping condition -> model (conditions not named get
    "spm"). ``contrasts`` None: each condition against rest and, for two or more, the mean of all.
    ``min_cluster`` None: Monte Carlo (only with ``correction`` "cluster"; with "none" it is 1).
    ``motion_columns`` None: 6 with motion parameters, else 0. ``pre`` and ``post`` are the range of
    the average around the events: its times are the whole multiples of TR from the onset inside
    it, at least one before the onset. ``pre`` None: 5 s, ``post`` None: the longest event plus
    20 s, both up to a whole number of TR.
    ``connectivity`` (6, 18 or 26 neighbors) and ``n_sim``, the number of simulations, hold for
    the clusters and for the Monte Carlo cluster size alike.
    ``two_sided`` False: only the positive side of a contrast, with ``p`` and the threshold of that
    side; the correction and the clusters use the same side. ``averaged``: the GLM is fitted to the
    average around the events (:data:`AVERAGED_NOTE`), in percent of the mean before the event, with
    one block of each condition at its onset; motion, drift and the signals of the preprocessing are
    taken out of the run before.
    """

    response: Any = "spm"
    derivatives: tuple = ()
    contrasts: Any = None
    p: float = 0.001
    correction: str = "cluster"
    cluster_alpha: float = 0.05
    min_cluster: Optional[int] = None
    n_sim: int = 1000
    seed: int = 0
    ar1: bool = False
    motion_columns: Optional[int] = None
    global_signal: bool = False
    average: bool = True
    pre: Optional[float] = None
    post: Optional[float] = None
    unit: str = "percent"
    two_sided: bool = True
    averaged: bool = False
    connectivity: int = 26
    # "voxels": clusters of connected voxels; "region": one per atlas region and sign, of the
    # regions ``cluster_regions`` (label numbers, None: all), without their parts below the
    # smallest size when ``drop_small_parts``
    clusters_by: str = "voxels"
    cluster_regions: Optional[tuple] = None
    drop_small_parts: bool = True

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        response = self.response
        if _is_one_spec(response):
            put("response", _spec_dict(response))
        else:
            each = response
            if isinstance(each, Mapping) and set(each) == {"conditions"} \
                    and not _is_one_spec(each["conditions"]):  # as_dict
                each = each["conditions"]
            if not (isinstance(each, Mapping) and each and all(_is_name(k) for k in each)):
                raise _bad("response", response,
                           "one response model or a mapping condition -> model")
            put("response", {"conditions": {k: _spec_dict(v) for k, v in each.items()}})
        allowed = "a list of 'time' and 'dispersion'"
        derivatives = self.derivatives
        if not isinstance(derivatives, (list, tuple)) \
                or not all(isinstance(d, str) and d in _DERIVATIVES for d in derivatives) \
                or len(set(derivatives)) != len(derivatives):
            raise _bad("derivatives", derivatives, allowed)
        put("derivatives", tuple(derivatives))
        contrasts = self.contrasts
        if contrasts is not None:
            if not isinstance(contrasts, Mapping) or not contrasts \
                    or not all(_is_name(k) for k in contrasts):
                raise _bad("contrasts", contrasts, "None or a mapping name -> expression or weights")
            put("contrasts", {k: _contrast_value(k, v) for k, v in contrasts.items()})
        put("p", _real("p", self.p, "a p above 0 and below 1", lambda v: 0 < v < 1))
        _choice("correction", self.correction, _CORRECTIONS)
        put("cluster_alpha", _real("cluster_alpha", self.cluster_alpha, "above 0 and below 1",
                                   lambda v: 0 < v < 1))
        _min_cluster(self.min_cluster)
        if self.min_cluster is not None:
            put("min_cluster", int(self.min_cluster))
        put("n_sim", _whole("n_sim", self.n_sim, "a whole number of 1 or more", lambda v: v >= 1))
        put("seed", _whole("seed", self.seed, "a whole number of 0 or more", lambda v: v >= 0))
        put("connectivity", _whole("connectivity", self.connectivity, "6, 18 or 26",
                                   lambda v: v in (6, 18, 26)))
        _choice("clusters_by", self.clusters_by, _CLUSTERS_BY)
        chosen = self.cluster_regions
        if chosen is not None:
            if not isinstance(chosen, (list, tuple)) or not chosen or not all(
                    isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 1
                    for v in chosen):
                raise _bad("cluster_regions", chosen,
                           "None (all regions) or a list of atlas labels of 1 or more")
            put("cluster_regions", tuple(sorted({int(v) for v in chosen})))
        for name in ("ar1", "global_signal", "average", "two_sided", "averaged",
                     "drop_small_parts"):
            put(name, _flag(name, getattr(self, name)))
        if not self.two_sided and self.p > 0.5:  # the z threshold would be below 0
            raise ValueError(ONE_SIDED_P)
        if self.motion_columns is not None:
            put("motion_columns", _whole("motion_columns", self.motion_columns,
                                         "None, 0, 6, 12 or 24", lambda v: v in _MOTION))
        if self.pre is not None:
            put("pre", _real("pre", self.pre, "None or a number of s above 0", lambda v: v > 0))
        if self.post is not None:
            put("post", _real("post", self.post, "None or a number of s of 0 or more",
                              lambda v: v >= 0))
        _choice("unit", self.unit, _UNITS)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "TaskSettings":
        """Settings from the mapping of :meth:`as_dict`; unknown keys are refused."""
        return cls(**_known(cls, mapping))

    def as_dict(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["response"] = _copy(self.response)
        out["derivatives"] = list(self.derivatives)
        out["contrasts"] = _copy(self.contrasts)
        out["cluster_regions"] = _copy(self.cluster_regions)
        if out["cluster_regions"] is not None:
            out["cluster_regions"] = list(out["cluster_regions"])
        return out


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy(v) for v in value]
    return value


def _min_cluster(value: Any) -> None:
    if value is not None:
        _whole("min_cluster", value, "None or a whole number of voxels of 1 or more",
               lambda v: v >= 1)


@dataclass(frozen=True)
class _SeedMask:
    name: str
    shape: tuple
    voxels: tuple  # C-order indices of the voxels


def _indices(value: Any) -> Optional[np.ndarray]:
    """A sequence of voxel indices as integers, or None when one is no whole number (1.0 is, a
    flag is not)."""
    try:
        out = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if out.ndim != 1 or out.dtype.kind not in "iuf" or not np.isfinite(out).all() \
            or (out != np.rint(out)).any():
        return None
    # beside a number numpy makes 1 of True, so the values are judged as they were given
    if not isinstance(value, np.ndarray) and any(
            isinstance(v, bool) or getattr(v, "dtype", None) == bool for v in value):
        return None
    return out.astype(np.int64)


def _cut(value: Any, length: int = 60) -> str:
    """A value as one line of text of a readable length."""
    text = " ".join(repr(value).split())
    return text if len(text) <= length else text[:length] + "..."


def _seed_entry(name: Any, value: Any) -> Any:
    allowed = "region names, or a mapping name -> 3D mask (None: the region of that name)"
    if not _is_name(name):
        raise _bad("seeds", name, allowed)
    if value is None:  # the region of that name
        return name
    if isinstance(value, Mapping):
        if set(value) - {"name"} != {"shape", "voxels"} or value.get("name", name) != name:
            raise _bad("seeds", sorted(map(str, value)),
                       "a mask as a mapping with the keys name, shape, voxels")

        def part(key: str, meant: str, fits: Any) -> tuple:
            found = _indices(value[key])
            out = () if found is None else tuple(found.tolist())
            if not out or not fits(out):
                raise ValueError("seeds: got %s %s for the seed %s, allowed: %s"
                                 % (key, _cut(value[key]), _cut(name), meant))
            return out

        shape = part("shape", "three whole numbers of 1 or more",
                     lambda v: len(v) == 3 and min(v) >= 1)
        size = math.prod(shape)
        voxels = part("voxels", "one or more whole numbers from 0 to %d (the size of the shape "
                      "less 1)" % (size - 1), lambda v: min(v) >= 0 and max(v) < size)
        return _SeedMask(name, shape, voxels)
    mask = _mask3(value, name="seeds")
    return _SeedMask(name, mask.shape, tuple(int(v) for v in np.flatnonzero(mask.ravel())))


def _seeds(value: Any) -> tuple:
    allowed = ("a list of region names and masks, or a mapping name -> 3D mask (None: the region "
               "of that name)")
    if isinstance(value, Mapping):
        out = [_seed_entry(k, v) for k, v in value.items()]
    elif isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, _SeedMask):
                out.append(item)
            elif isinstance(item, str):
                out.append(_seed_entry(item, None))
            elif isinstance(item, Mapping) and "name" in item:
                out.append(_seed_entry(item["name"], item))
            else:
                raise _bad("seeds", item, allowed)
    else:
        raise _bad("seeds", value, allowed)
    names = [_seed_name(s) for s in out]
    if len(set(names)) != len(names):
        raise _bad("seeds", names, "each name once")
    return tuple(out)


def _seed_name(seed: Any) -> str:
    return seed if isinstance(seed, str) else seed.name


@dataclass(frozen=True)
class RestSettings:
    """Settings of a resting-state analysis.

    ``seeds`` are region names, or a mapping name -> 3D mask (None: the region of that name).
    ``restrict_to_mask``: False, :func:`run_rest` leaves its ``mask`` out and uses the voxels with
    signal, as when there is none.
    ``band`` None: the band of the preprocessing, else 0.01 to min(0.1, 1/(2 TR)) Hz. ``reho_smooth_mm`` None: the smoothing of the preprocessing.
    ``connected`` is a pair of region names and ``unconnected`` one name or several (no specificity
    without both). ``both``: with and without global signal regression.
    """

    seeds: tuple = ()
    fisher: bool = True
    matrix: str = "correlation"
    band: Optional[tuple] = None
    alff: bool = True
    falff: bool = True
    reho: bool = True
    reho_neighbors: int = 27
    reho_smooth_mm: Optional[float] = None
    connected: Optional[tuple] = None
    unconnected: Any = None
    seed: int = 0
    surrogates: int = 2000
    both: bool = True
    restrict_to_mask: bool = True  # after the older fields: calls by position keep their sense

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        put("seeds", _seeds(self.seeds))
        for name in ("fisher", "alff", "falff", "reho", "both", "restrict_to_mask"):
            put(name, _flag(name, getattr(self, name)))
        _choice("matrix", self.matrix, _MATRICES)
        if self.band is not None:
            allowed = "None or (low, high) in Hz with 0 < low < high"
            if not isinstance(self.band, (list, tuple)) or len(self.band) != 2:
                raise _bad("band", self.band, allowed)
            low, high = (_real("band", v, allowed, lambda f: f > 0) for v in self.band)
            if low >= high:
                raise _bad("band", self.band, allowed)
            put("band", (low, high))
        put("reho_neighbors", _whole("reho_neighbors", self.reho_neighbors, "7, 19 or 27",
                                     lambda v: v in (7, 19, 27)))
        if self.reho_smooth_mm is not None:
            put("reho_smooth_mm", _real("reho_smooth_mm", self.reho_smooth_mm,
                                        "None or 0 (off) to 5 mm", lambda v: 0 <= v <= 5))
        if self.connected is not None:
            allowed = "None or two different region names"
            pair = self.connected
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 \
                    or not all(_is_name(n) for n in pair) or pair[0] == pair[1]:
                raise _bad("connected", pair, allowed)
            put("connected", tuple(pair))
        if self.unconnected is not None:
            allowed = "None, a region name or a list of names apart from the connected pair"
            third = self.unconnected
            third = (third,) if isinstance(third, str) else third
            if not isinstance(third, (list, tuple)) or not third \
                    or not all(_is_name(n) for n in third) \
                    or set(third) & set(self.connected or ()):
                raise _bad("unconnected", self.unconnected, allowed)
            put("unconnected", tuple(third))
        put("seed", _whole("seed", self.seed, "a whole number of 0 or more", lambda v: v >= 0))
        put("surrogates", _whole("surrogates", self.surrogates, "a whole number of 0 or more",
                                 lambda v: v >= 0))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "RestSettings":
        """Settings from the mapping of :meth:`as_dict`; unknown keys are refused."""
        return cls(**_known(cls, mapping))

    def as_dict(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["seeds"] = [s if isinstance(s, str) else
                        {"name": s.name, "shape": list(s.shape), "voxels": list(s.voxels)}
                        for s in self.seeds]
        for name in ("band", "connected", "unconnected"):
            out[name] = None if out[name] is None else list(out[name])
        return out


@dataclass(frozen=True)
class QualitySettings:
    """Settings of the quality check: ``saturation_bits`` is None or 12, ``tr_limit`` the relative
    TR difference against the protocol that is accepted."""

    saturation_bits: Optional[int] = None
    tr_limit: float = 0.01

    def __post_init__(self) -> None:
        if self.saturation_bits is not None:
            object.__setattr__(self, "saturation_bits",
                               _whole("saturation_bits", self.saturation_bits, "None or 12",
                                      lambda v: v == 12))
        object.__setattr__(self, "tr_limit", _real("tr_limit", self.tr_limit,
                                                   "a share of 0 or more", lambda v: v >= 0))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "QualitySettings":
        """Settings from the mapping of :meth:`as_dict`; unknown keys are refused."""
        return cls(**_known(cls, mapping))

    def as_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# --------------------------------------------------------------------------- shared inputs

@dataclass(eq=False)
class _Base:
    """The checked common inputs of one call."""

    result: PreprocessResult
    s: PreprocessSettings
    A: np.ndarray
    mask: np.ndarray
    labels: Optional[np.ndarray]
    names: Optional[Dict[int, str]]
    keep: np.ndarray
    n: int
    reference: float  # the time of a volume, in s from its start
    why: str  # the reason for ``reference``; both come from timing.volume_time
    #: whether ``mask`` is a brain mask (None: as the record of the preprocessing says, else yes)
    brain: Optional[bool] = None
    species: str = ""  # of the head radius, when the record of the preprocessing names none


def _result(result: Any) -> PreprocessSettings:
    if not isinstance(result, PreprocessResult):
        raise _bad("result", type(result).__name__, "a PreprocessResult")
    shape = np.shape(result.series)
    if len(shape) != 4:
        raise _bad("result", "a series of shape %r" % (shape,), "a series (x, y, z, volumes)")
    censor = np.asarray(result.censor)
    if censor.dtype != bool or censor.shape != shape[3:]:
        raise _bad("result", "a censor of type %s and shape %r" % (censor.dtype, censor.shape),
                   "one True or False for each of the %d volumes of its series" % shape[3])
    for name, wanted in (("cleaned", shape), ("unsmoothed", shape), ("motion", (shape[3], 6))):
        value = getattr(result, name)
        if value is not None and np.shape(value) != wanted:
            raise _bad("result", "%s of shape %r" % (name, np.shape(value)),
                       "the shape %r, which fits its series" % (wanted,))
    return PreprocessSettings.from_mapping(result.record["settings"])


def _grid(shape: tuple, affine: Any, mask: Any, labels: Any, table: Any) -> tuple:
    """``(affine, mask, labels, names)`` on the grid of the scan."""
    A = _affine(affine, "affine")
    inside = _mask3(mask, shape)
    names = _table(table)
    grid = None
    if labels is not None:
        _labels(labels)
        grid = np.asarray(labels)
        if grid.shape != shape:
            raise _bad("labels", grid.shape, "a 3D array of shape %r" % (shape,))
        grid = np.rint(grid).astype(np.int64)
    if names is not None and len(set(names.values())) != len(names):
        raise _bad("table", "a repeated name", "one name for each label")
    return A, inside, grid, names


def _base(result: Any, affine: Any, mask: Any, labels: Any = None, table: Any = None) -> _Base:
    s = _result(result)
    A, inside, grid, names = _grid(result.series.shape[:3], affine, mask, labels, table)
    slicing = result.record.get("modules", {}).get("slice_timing")
    return _Base(result, s, A, inside, grid, names, np.array(result.censor, dtype=bool),
                 result.series.shape[3],
                 *_timing.volume_time(s.tr, None if slicing is None else slicing["reference_s"]))


def _raw_base(mode: str, data: np.ndarray, affine: Any, mask: Any, labels: Any, table: Any,
              tr: Any, motion_params: Any, leave_out: Any, radius_mm: Any = None) -> _Base:
    """The inputs of a scan that is not preprocessed: every volume kept, no filter. Its
    ``result`` holds the motion parameters only."""
    s = PreprocessSettings(mode, tr, leave_out=0 if leave_out is None else leave_out,
                           radius_mm=radius_mm)
    total = data.shape[3]
    n = total - s.leave_out
    if n < 1:
        raise _bad("leave_out", s.leave_out, "fewer than the %d volumes of the scan" % total)
    A, inside, grid, names = _grid(data.shape[:3], affine, mask, labels, table)
    params = None if motion_params is None else _params6(motion_params, n, s.leave_out)
    return _Base(SimpleNamespace(motion=params), s, A, inside, grid, names,
                 np.ones(n, dtype=bool), n, *_timing.volume_time(s.tr))


def _region_names(base: _Base) -> Dict[int, str]:
    """label -> name of every region: the table and the labels it does not name."""
    if base.labels is None:
        return {}
    out = dict(base.names or {})
    taken = set(out.values())
    for v in np.unique(base.labels):
        if v > 0 and int(v) not in out:
            name = "label %d" % v
            out[int(v)] = name + " (no entry)" if name in taken else name
    return out


def _table_regions(base: _Base) -> Dict[str, int]:
    """name -> label of the regions that a user can name: those of the table that have a voxel
    inside the mask."""
    if base.labels is None:
        return {}
    return {name: label for label, name in (base.names or {}).items()
            if label > 0 and ((base.labels == label) & base.mask).any()}


def _voxels(series: np.ndarray, sel: np.ndarray, keep: np.ndarray, what: str,
            cancel: Any = None) -> np.ndarray:
    """Mean series of the voxels of ``sel`` that are finite in the kept volumes; the left-out
    volumes hold the mean of the kept ones, so their values never matter. Read volume by volume."""
    ok = _finite_voxels(series, sel, keep, cancel)[sel]
    if not ok.any():
        raise _bad(what, "no voxel with a finite series", "voxels with a finite series")
    count = int(ok.sum())
    out = np.empty(int(keep.sum()))
    for i, t in enumerate(np.flatnonzero(keep)):
        _tick(None, cancel, "mean series", 0.0)
        # summed voxel after voxel, as the mean over the rows of (voxels, volumes) is
        out[i] = np.cumsum(np.asarray(series[..., t][sel], dtype=float)[ok])[-1] / count
    full = np.full(keep.size, out.mean())
    full[keep] = out
    return full


def _finite_voxels(series: np.ndarray, sel: np.ndarray, keep: np.ndarray,
                   cancel: Any = None) -> np.ndarray:
    """The voxels of ``sel`` that are finite in every kept volume. Read volume by volume."""
    out = np.array(sel, dtype=bool)
    for t in np.flatnonzero(keep):
        _tick(None, cancel, "finite voxels", 0.0)
        out &= np.isfinite(series[..., t])
    return out


def _global(base: _Base, cancel: Any = None) -> np.ndarray:
    return _voxels(base.result.series, base.mask, base.keep, "mask", cancel)


# --------------------------------------------------------------------------- series in files

def _scratch(scratch: Any) -> None:
    if scratch is not None and not (isinstance(scratch, (str, os.PathLike))
                                    and os.path.isdir(scratch)):
        raise _bad("scratch", scratch, "None or an existing folder")


def _mapped_file(values: Any) -> Optional[_held.Held]:
    """The file of a series that is a whole read-only mapped float32 array of a .nii file, as
    :func:`brkraw_fmri.steps.preprocess_files` gives it; None for everything else."""
    # a view of a mapped array keeps the file name and the offset of the whole: its base differs
    if not (isinstance(values, np.memmap) and isinstance(values.base, mmap.mmap)
            and values.ndim == 4 and values.dtype == np.float32 and values.flags.f_contiguous
            and not values.flags.writeable and values.filename is not None):
        return None
    try:
        image = _held.Held.open(values.filename)
    except Exception:  # noqa: BLE001 - not a file that can be read as a series: use the array
        return None
    same = (image.shape == values.shape and image.dtype == values.dtype
            and image._proxy.offset == values.offset and image.slope == 1 and image.inter == 0)
    return image if same else None


def _upward(progress: Any) -> Any:
    """``progress`` whose fraction never goes down, over all passes of one cleaning."""
    if progress is None:
        return None
    top = [0.0]

    def tick(label, fraction):
        top[0] = max(top[0], fraction)
        progress(label, top[0])

    return tick


_LEFT: List[Path] = []  # cleaned files that were still mapped when their block ended (Windows)


def _remove_left(*more: Path) -> None:
    """Removes ``more`` and the files that earlier cleanings left. One that is still mapped
    (PermissionError, Windows) is not removed: it stays listed for the next call."""
    for path in [*_LEFT, *more]:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            logger.debug("still mapped, removed later: %s", path)
            if path not in _LEFT:
                _LEFT.append(path)
        else:
            with contextlib.suppress(ValueError):
                _LEFT.remove(path)


@contextlib.contextmanager
def _cleaning(series: np.ndarray, model: _clean.Model, mask: np.ndarray, normalize: str,
              scratch: Any, progress, cancel):
    """``(series cleaned by ``model`` and normalized, record of the cleaning)``.

    With a ``scratch`` folder and a series that is a mapped file the cleaned series is a file of
    its own in that folder, mapped here and removed when the block ends, however it ends; a file
    that cannot be removed while it is mapped is removed by a later cleaning
    (:func:`_remove_left`). Otherwise both are made in memory.
    """
    _remove_left()
    source = None if scratch is None else _mapped_file(series)
    if source is None:
        done = _clean.clean(series, model, mask=mask, progress=progress, cancel=cancel)
        try:
            yield (_steps.normalize(done.data, normalize, mask, ~model.left_out), done.record)
        finally:
            _remove_left()
        return
    path = Path(scratch) / ("brkraw-fmri-clean-%s.nii" % uuid.uuid4().hex)
    try:
        done = _clean.clean_file(source, path, model, mask, normalize,
                                 progress=_upward(progress), cancel=cancel)
        yield done.data._mapped(), done.record
    finally:
        _remove_left(path)


def _label_series(base: _Base) -> Dict[str, np.ndarray]:
    """column -> signal of the labels that the preprocessing takes out, as it recorded them: they
    are of the series before smoothing, which is not here. {} without the option."""
    if not base.s.label_signal:
        return {}
    found = _steps.label_series(base.result.record)
    if (list(found) != _steps.label_columns(base.s.label_signal)
            or any(signal.shape != (base.n,) for signal in found.values())):
        raise _bad("result", "a record without the signals of its labels",
                   "a result of preprocess as it was made")
    return found


def _head(step: str, base: _Base, task: bool = False) -> Dict[str, Any]:
    """``task``: the record says too which time of a volume was used; nothing else uses one."""
    sliced = base.why == _timing.SLICE_TIMING
    out = _plain({"step": step, "version": __version__, "volumes": base.n,
                  "volumes_kept": int(base.keep.sum()), "leave_out": base.s.leave_out,
                  "slice_reference_s": base.reference if sliced else None if task else 0.0,
                  "mask_voxels": int(base.mask.sum()),
                  "mask_id": _study_mask.master_id(base.mask, base.A)})
    if task:
        out["volume_time"] = {"time_s": base.reference, "why": base.why}
    out["affine"] = base.A.tolist()
    out["preprocess_settings"] = base.s.as_dict()
    out["censor_left_out"] = np.flatnonzero(~base.keep).tolist()
    out["table"] = None if base.names is None else {str(k): v for k, v in base.names.items()}
    return out


# --------------------------------------------------------------------------- events and contrasts

def _listed(events: Any) -> Any:
    """``events`` made a list once; an empty iterable of any kind is the empty list. What
    cannot be a list of events is returned as given, for :func:`_events` to refuse."""
    if not np.iterable(events):
        return events
    rows = list(events)
    return events if rows and isinstance(events, (str, bytes, Mapping)) else rows


def _events(events: Any) -> List[dict]:
    allowed = ("a list of events with a finite onset (s), a duration of 0 or more (s) and a "
               "trial_type")
    if isinstance(events, (str, bytes, Mapping)) or not np.iterable(events):
        raise _bad("events", type(events).__name__, allowed)
    rows = []
    for event in events:
        if not isinstance(event, Mapping) or "onset" not in event:
            raise _bad("events", event, allowed)
        duration = event.get("duration", 0.0)
        if duration is None or (isinstance(duration, str) and duration in ("", "n/a")):
            duration = 0.0
        name = event.get("trial_type", "task")
        if not isinstance(name, str) or not name.strip():
            raise _bad("events", event, allowed)
        rows.append({"onset": _real("events", event["onset"], allowed, lambda v: True),
                     "duration": _real("events", duration, allowed, lambda v: v >= 0),
                     "trial_type": name})
    if not rows:
        raise _bad("events", "no event", allowed)
    return rows


def _shift(rows: List[dict], s: PreprocessSettings, n: int, smooth: Sequence[str] = (),
           reference: float = 0.0):
    """``(used, dropped)`` of events given from the first volume of the scan. An event of the
    conditions ``smooth`` that begins before the first kept volume is neither cut nor dropped: its
    response reaches into the run."""
    used, dropped = [], []
    start = s.leave_out * s.tr
    for row in rows:
        moved, reason = _timing.event_in_run(row, s.tr, s.leave_out, n, reference)
        if row["trial_type"] in smooth and row["onset"] < start:
            moved = dict(row, onset=row["onset"] - start)
        if moved is None:
            dropped.append(dict(row, reason=reason))
        else:
            kept = dict(moved, scan_onset=row["onset"])
            if kept["duration"] != row["duration"]:  # cut: the averaged block takes the listed one
                kept["listed_duration"] = row["duration"]
            used.append(kept)
    return used, dropped


def _expression(name: str, text: str, conditions: List[str]) -> List[float]:
    """Weights of a linear expression with +, -, *, numbers and condition names."""
    allowed = ("+, -, *, numbers and the condition names %s; no constant term"
               % ", ".join(repr(c) for c in conditions))
    refuse = _bad("contrasts[%r]" % name, text, allowed)
    tokens: List[tuple] = []
    number = re.compile(r"(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
    ordered = sorted(conditions, key=len, reverse=True)
    at = 0
    while at < len(text):
        if text[at].isspace():
            at += 1
            continue
        for c in ordered:
            end = at + len(c)
            word = c[-1].isalnum() or c[-1] == "_"
            if text.startswith(c, at) and not (word and end < len(text)
                                               and (text[end].isalnum() or text[end] == "_")):
                tokens.append(("name", conditions.index(c)))
                at = end
                break
        else:
            found = number.match(text, at)
            if found:
                tokens.append(("number", float(found.group(0))))
                at = found.end()
            elif text[at] in "+-*":
                tokens.append((text[at], None))
                at += 1
            else:
                raise refuse
    total = [0.0] * len(conditions)  # floats: an overflow gives inf, refused by _weights
    constant = 0.0
    i = 0
    first = True
    while i < len(tokens) or first:
        sign = 1.0
        signed = False
        while i < len(tokens) and tokens[i][0] in "+-":
            sign = -sign if tokens[i][0] == "-" else sign
            signed = True
            i += 1
        if not first and not signed:
            raise refuse
        factor, condition = sign, None
        while True:
            while i < len(tokens) and tokens[i][0] == "-":
                factor = -factor
                i += 1
            if i >= len(tokens) or tokens[i][0] not in ("name", "number"):
                raise refuse
            kind, value = tokens[i]
            i += 1
            if kind == "number":
                factor *= value
            elif condition is None:
                condition = value
            else:
                raise refuse
            if i < len(tokens) and tokens[i][0] == "*":
                i += 1
                continue
            break
        if condition is None:
            constant += factor
        else:
            total[condition] += factor
        first = False
    if constant != 0:
        raise refuse
    return [float(v) for v in total]


def _weights(name: str, value: Any, conditions: List[str]) -> List[float]:
    label = "contrasts[%r]" % name
    names = ", ".join(repr(c) for c in conditions)
    if isinstance(value, str):
        out = _expression(name, value, conditions)
    elif isinstance(value, Mapping):
        unknown = sorted(k for k in value if k not in conditions)
        if unknown:
            raise _bad(label, unknown, "the conditions of the events: " + names)
        out = [float(value.get(c, 0.0)) for c in conditions]
    else:
        if len(value) != len(conditions):
            raise _bad(label, value, "%d weights for the conditions %s" % (len(conditions), names))
        out = list(value)
    if not all(math.isfinite(v) for v in out):  # for every form, after the parser
        raise _bad(label, value, "weights that are all finite numbers")
    if not any(out):
        raise _bad(label, value, "a contrast with a weight other than 0")
    return out


def _estimable(X: np.ndarray, c: np.ndarray) -> bool:
    """True when the contrast ``c`` is determined by the rows of ``X``."""
    norms = np.linalg.norm(X, axis=0)
    if np.any((c != 0) & (norms == 0)):
        return False
    norms = np.where(norms > 0, norms, 1.0)
    _u, sv, vt = np.linalg.svd(X / norms, full_matrices=False)
    rows = vt[sv > sv[0] * 1e-8]
    d = c / norms
    return bool(np.linalg.norm(d - rows.T @ (rows @ d)) <= 1e-6 * np.linalg.norm(d))


# --------------------------------------------------------------------------- task model

@dataclass(eq=False)
class TaskModel:
    """The one design of a task: ``X`` (volumes, columns) with ``names``.

    ``regressors`` maps a condition to its response column, without its derivatives (FIR:
    (volumes, bins)), ``vectors`` a contrast name to its weights over all columns: the weight of a
    condition is on its response column, 0 on its derivatives (FIR: the mean of its bins).
    ``events`` are the used events (``onset`` from the first kept volume, ``scan_onset`` as given),
    ``dropped`` the others with their ``reason``; ``counts`` holds both numbers per condition. With
    a smooth response an event before the first kept volume is used too, at its onset below 0.
    ``settings`` has the defaults filled in.
    """

    X: np.ndarray
    names: list
    conditions: list
    regressors: Dict[str, np.ndarray]
    response_columns: list
    nuisance_columns: list
    vectors: Dict[str, np.ndarray]
    events: list
    dropped: list
    counts: dict
    time: np.ndarray
    settings: TaskSettings
    warnings: tuple
    record: dict


@dataclass(eq=False)
class _Plan:
    """A task whose settings and events are checked; nothing is calculated yet."""

    used: list
    dropped: list
    conditions: list  # of all events given
    specs: dict
    index: dict  # condition -> positions of its columns in the design
    contrasts: dict
    weights: dict
    settings: TaskSettings  # filled in
    design: tuple = ()  # what _design returns
    vectors: dict = field(default_factory=dict)  # contrast -> weights over all columns
    rank: int = 0  # of the design on the kept volumes
    problem: Optional[ValueError] = None  # why the scan cannot give this analysis


def _check_response(base: _Base, derivatives: tuple, spec) -> None:
    """What ``hrf`` refuses of one response model at this TR."""
    if spec.name == "fir":
        if derivatives:
            raise _bad("derivatives", derivatives, "none with a FIR response")
        try:  # the window and the step, the number of bins too
            spec.model.kernel(np.zeros(1), spec.length, spec.fir_step(base.s.tr))
        except ValueError as exc:
            raise _bad("response", spec.name, "a FIR window and step that give bins (%s)"
                       % exc) from None
        return
    try:
        spec.kernel(base.s.tr)
    except ValueError as exc:
        raise _bad("response", spec.name, "a response that can be sampled at this TR (%s)"
                   % exc) from None
    try:
        for kind in derivatives:
            spec.derivative(kind, base.s.tr)
    except ValueError as exc:
        raise _bad("derivatives", derivatives,
                   "derivatives that the response %r has (%s)" % (spec.name, exc)) from None


def _task_static(base: _Base, settings: TaskSettings) -> int:
    """The checks of the task settings that need no events; returns the number of motion
    columns."""
    s = base.s
    if s.filter_kind in ("low", "band"):
        raise _bad("filter_kind of the preprocessing", s.filter_kind,
                   "'none' or 'high' for a task: a low-pass or band-pass takes out parts of the "
                   "response")
    motion = settings.motion_columns
    if motion is None:
        motion = 0 if base.result.motion is None else 6
    if motion and base.result.motion is None:
        raise _bad("motion_columns", motion, "0 when there are no motion parameters")
    response = settings.response
    for data in (response["conditions"].values() if "conditions" in response else [response]):
        _check_response(base, settings.derivatives, _spec_of(data))
    return motion


def _pre(settings: TaskSettings, tr: float) -> float:
    """The time before the event: as given, else ``_PRE`` up to a whole number of TR."""
    if settings.pre is not None:
        return settings.pre
    return _timing.whole_steps(_PRE, tr, up=True) * tr


def _columns_of(base: _Base, conditions: list, specs: dict, derivatives: tuple) -> dict:
    """condition -> the names of its columns, in the order of ``glm.design_matrix``."""
    out = {}
    for c in conditions:
        spec = specs[c]
        if spec.name == "fir":  # checked by _check_response
            bins = len(spec.model.kernel(np.zeros(1), spec.length, spec.fir_step(base.s.tr)))
            out[c] = ["%s_fir%02d" % (c, j + 1) for j in range(bins)]
        else:
            out[c] = [c] + [c + ("_derivative" if d == "time" else "_dispersion")
                            for d in derivatives]
    return out


def _task_plan(base: _Base, settings: TaskSettings, rows: List[dict]) -> _Plan:
    """Every check of the settings against ALL events given, before any event is left out
    because it lies outside the run and before any calculation."""
    s = base.s
    motion = _task_static(base, settings)
    every = {r["trial_type"] for r in rows}
    response = settings.response
    if "conditions" in response:
        unknown = sorted(set(response["conditions"]) - every)
        if unknown:
            raise _bad("response", unknown, "the conditions of the events: " + ", ".join(sorted(every)))
    conditions = sorted(every)
    if "conditions" in response:
        specs = {c: _spec_of(response["conditions"].get(c) or _spec_dict("spm"))
                 for c in conditions}
        filled_response: Any = {c: _spec_dict(specs[c]) for c in conditions}
        filled_response = {"conditions": filled_response}
    else:
        specs = {c: _spec_of(response) for c in conditions}
        filled_response = response
    # a name of its own for every column: the nuisance columns of THIS design are taken already
    nuisance = _motion_columns(motion) + (["global_signal"] if settings.global_signal else [])
    nuisance += list(_label_series(base))
    nuisance += _filter_names(base)[2] + ["constant"]
    owner: Dict[str, Optional[str]] = dict.fromkeys(nuisance)
    index: Dict[str, List[int]] = {}
    at = 0
    for c, names in _columns_of(base, conditions, specs, settings.derivatives).items():
        for name in names:
            if name in owner and owner[name] is None:
                raise _bad("events", c, "trial_type names that are not names of nuisance columns "
                                        "(%r is a nuisance column of this design)" % name)
            if name in owner:
                raise _bad("events", [owner[name], c],
                           "trial_type names that give every column of the design its own name "
                           "(%r and %r both make the column %r)" % (owner[name], c, name))
            owner[name] = c
        index[c] = list(range(at, at + len(names)))
        at += len(names)
    contrasts = settings.contrasts
    if contrasts is None:
        contrasts = {c: {c: 1.0} for c in conditions}
        if len(conditions) > 1:
            name = _MEAN_NAME
            while name in contrasts:
                name += " "
            contrasts[name] = {c: 1.0 / len(conditions) for c in conditions}
    weights = {name: _weights(name, value, conditions) for name, value in contrasts.items()}
    longest = max(r["duration"] for r in rows)
    pre, post = _pre(settings, s.tr), settings.post
    if post is None:
        post = _timing.whole_steps(longest + _POST_AFTER, s.tr, up=True) * s.tr
    filled = replace(settings, response=filled_response, contrasts=contrasts,
                     motion_columns=motion, pre=float(pre), post=float(post))
    smooth = [c for c in conditions if specs[c].name not in ("boxcar", "fir")]
    used, dropped = _shift(rows, s, base.n, smooth, base.reference)
    return _Plan(used=used, dropped=dropped, conditions=conditions, specs=specs,
                 index=index, contrasts=contrasts, weights=weights, settings=filled)


def _motion_columns(motion: int) -> List[str]:
    return ["motion_%s" % v for v in _clean._motion_names(motion)] if motion else []


def _filter_names(base: _Base):
    """``(time, high-pass cosines, names, notch cosines)``: the frame times and the names of the
    columns that the preprocessing gives a task design; no cosine is computed.

    The ONE rule of the drift of a task, for every filter kind: the linear column where
    ``PreprocessSettings.drift`` says so (no low edge), and where there is a low edge the
    cosines that the preprocessing removes for it, counted by ``clean.Filter.removed`` itself: those
    below the edge. A cosine at the edge is kept there and is no column here."""
    s, n = base.s, base.n
    time = _timing.time_axis(n + s.leave_out, s.tr, s.leave_out, base.reference)
    cut = 0 if s.low is None else int(_clean.Filter("high", s.low).removed(s.tr, n).sum())
    notch: List[int] = []
    if s.notch:
        removed = _clean.Filter("none", notch=s.notch).removed(s.tr, n)
        # a cosine that the high-pass columns hold already is not added twice
        notch = [int(k) for k in np.flatnonzero(removed) if k > cut]
    names = [_LINEAR] if s.drift else []
    names += ["drift%d" % (j + 1) for j in range(cut)] + ["notch_cos_%d" % k for k in notch]
    return time, cut, names, notch


def _drift_columns(base: _Base):
    """``(time, columns, names, number of drift columns)``: the frame times and the columns of
    :func:`_filter_names` (linear, high-pass cosines, notch cosines)."""
    s = base.s
    time, cut, names, notch = _filter_names(base)
    columns: List[np.ndarray] = []
    if _LINEAR in names:
        columns.append(np.linspace(-1.0, 1.0, base.n))
    if cut:
        # cosine_drift holds a cosine at its cutoff too, the last one, which ``cut`` leaves out
        columns += list(_glm.cosine_drift(time, s.low, s.tr).T[:cut])
    if notch:
        model = _clean.build_model(base.n, s.tr, _clean.Filter("none", notch=s.notch), drift=None)
        columns += [model.columns[:, model.names.index("cos_%d" % k)] for k in notch]
    return time, columns, names, len(columns) - len(notch)


def _design(base: _Base, plan: _Plan, progress, cancel):
    """``(X, names, nuisance names, drift columns, time)`` of a checked task."""
    n, settings = base.n, plan.settings
    motion = settings.motion_columns
    _tick(progress, cancel, "task model", 0.0)
    columns: List[np.ndarray] = []
    nuisance_names = _motion_columns(motion)
    if motion:
        columns += list(_ops.motion_confounds(base.result.motion, motion).T)
    if settings.global_signal:
        columns.append(_global(base, cancel))
        nuisance_names.append("global_signal")
    for name, signal in _label_series(base).items():
        columns.append(signal)
        nuisance_names.append(name)
    time, filtered, filter_names, cut = _drift_columns(base)
    columns += filtered
    nuisance_names += filter_names
    confounds = np.column_stack(columns) if columns else None
    if {r["trial_type"] for r in plan.used} == set(plan.conditions):
        try:
            X, names = _glm.design_matrix(time, plan.used, hrf_model=plan.specs,
                                          drift_cutoff=0.0, derivatives=settings.derivatives,
                                          confounds=confounds, confound_names=nuisance_names,
                                          tr=base.s.tr)
            return X, names, nuisance_names, cut, time
        except ValueError:  # a FIR bin that holds no volume
            if not any(spec.name == "fir" for spec in plan.specs.values()):
                raise
    # the run does not hold every response: the design with columns of zeros, for the check
    X, names = _partial_design(base, plan, time)
    if confounds is not None:
        X = np.column_stack([X, confounds])
    return (np.column_stack([X, np.ones(n)]), names + nuisance_names + ["constant"],
            nuisance_names, cut, time)


def _partial_design(base: _Base, plan: _Plan, time: np.ndarray):
    """``(response columns, names)`` of a run that does not hold every response: a condition
    without an event inside it and a FIR bin without a volume are columns of zeros."""
    derivatives = plan.settings.derivatives
    columns, names = [np.zeros((time.size, 0))], []
    for c, own in _columns_of(base, plan.conditions, plan.specs, derivatives).items():
        spec = plan.specs[c]
        rows = [r for r in plan.used if r["trial_type"] == c]
        if not rows:
            values = np.zeros((time.size, len(own)))
        elif spec.name == "fir":  # as glm.design_matrix, which refuses an empty bin
            step = spec.fir_step(base.s.tr)
            values = sum(_hrf.fir_bins(time, r["onset"], spec.length, step, base.s.tr)
                         for r in rows).T
        else:
            X, _names = _glm.design_matrix(time, rows, hrf_model={c: spec}, drift_cutoff=0.0,
                                           derivatives=derivatives, tr=base.s.tr)
            values = X[:, :len(own)]
        columns.append(values)
        names += own
    return np.hstack(columns), names


def _missing_response(plan: _Plan, X: np.ndarray) -> Optional[ValueError]:
    """Why the run does not hold the response of some condition, or None."""
    if not plan.used:
        return _bad("events", "no event inside the run", "at least one event inside the run")
    held = {r["trial_type"] for r in plan.used}
    for c in plan.conditions:
        if c not in held:
            return _bad("events", "no event of %r inside the run" % c,
                        "an event of every condition inside the run")
        empty = np.flatnonzero(~X[:, _effect_columns(plan, c)].any(axis=0))
        if empty.size and plan.specs[c].name == "fir":
            return _bad("response", c, "a model that fits the events and the run (FIR bin %d of "
                        "%r holds no volume; use a longer step or a shorter window)"
                        % (empty[0] + 1, c))
        if empty.size:
            return _bad("events", "a response of %r that the run does not hold (a column of "
                        "zeros)" % c, "events whose response lies inside the run")
    return None


def _effect_columns(plan: _Plan, condition: str) -> list:
    """The columns that hold the effect of a condition: its response column, not its derivatives;
    for FIR all bins."""
    at = plan.index[condition]
    return at if plan.specs[condition].name == "fir" else at[:1]


def _regressors_of(plan: _Plan, X: np.ndarray) -> Dict[str, np.ndarray]:
    """condition -> its response column, for FIR (volumes, bins): what the model gives and what
    every task item of the quality check takes."""
    out = {}
    for c in plan.index:
        at = _effect_columns(plan, c)
        out[c] = (X[:, at[0]] if len(at) == 1 else X[:, at]).copy()
    return out


def _effect_weights(plan: _Plan, names: list, condition: str) -> tuple:
    """``(columns, weights)`` of the effect of a condition: 1 on its response column; for FIR the
    mean of its bins as ``glm.fir_contrasts`` gives it, asked for the columns of the condition
    alone (columns are taken by position)."""
    at = _effect_columns(plan, condition)
    if plan.specs[condition].name != "fir":
        return at, np.ones(1)
    return at, _glm.fir_contrasts([names[i] for i in at], condition)[0]


def _check_task(base: _Base, settings: TaskSettings, rows: List[dict], cancel) -> _Plan:
    """The ONE check of a task: every setting and every combination that a called module
    refuses, before any calculation; ``task_model``, ``run_task`` and ``run_quality`` call it
    first. The plan returned holds the design and the contrast vectors. It needs events; without
    them only :func:`_task_static` applies.

    What a bad scan causes (a response that the run does not hold, too few volumes left,
    regressors that the volumes do not determine, ar1 without neighbors) is no wrong setting: it
    is not raised here but returned in ``plan.problem``, which the analysis raises and the
    quality check reports."""
    plan = _task_plan(base, settings, rows)
    plan.design = _design(base, plan, None, cancel)
    X, names = plan.design[0], plan.design[1]
    keep = base.keep
    total = int(keep.sum())
    kept = X[keep]
    plan.rank = int(np.linalg.matrix_rank(kept))
    short = total - plan.rank < 1
    plan.problem = _missing_response(plan, X)
    if short and plan.problem is None:
        plan.problem = _bad("events and settings", "a design of rank %d" % plan.rank,
                            "fewer columns than the %d kept volumes" % total)
    for name, w in plan.weights.items():
        c = np.zeros(len(names))
        for condition, value in zip(plan.conditions, w):
            at, unit = _effect_weights(plan, names, condition)
            c[at] = value * unit
        plan.vectors[name] = c
        if plan.problem is None and not _estimable(kept, c):
            plan.problem = _bad("contrasts[%r]" % name, plan.contrasts[name],
                                "a contrast that the kept volumes determine (a regressor of it "
                                "is zero or the same as other columns)")
    if plan.problem is None and total < keep.size:
        try:
            _glm._check_determined(X, kept, names)
        except ValueError as exc:
            plan.problem = _bad("events and settings", "censored volumes",
                                "a design that the kept volumes determine (%s)" % exc)
    if plan.problem is None and plan.settings.ar1 and not (keep[1:] & keep[:-1]).any():
        plan.problem = _bad("ar1", True, "False when no two kept volumes are neighbors")
    return plan


def _task_model(base: _Base, settings: TaskSettings, rows: List[dict], progress, cancel) -> TaskModel:
    s = base.s
    keep = base.keep
    plan = _check_task(base, settings, rows, cancel)
    if plan.problem is not None:
        raise plan.problem
    _tick(progress, cancel, "task model", 0.0)
    X, names, nuisance_names, n_drift, time = plan.design
    used, dropped, conditions = plan.used, plan.dropped, plan.conditions
    specs, filled, index = plan.specs, plan.settings, plan.index
    n_response = len(names) - len(nuisance_names) - 1
    response_columns = list(range(n_response))
    nuisance = list(range(n_response, len(names) - 1))
    regressors = _regressors_of(plan, X)
    rank, vectors = plan.rank, plan.vectors
    min_gap = None
    onsets = np.unique([r["onset"] for r in used])
    if onsets.size > 1:
        min_gap = float(np.diff(onsets).min())
    warnings: List[str] = []
    for c in conditions:
        warnings += [m for m in specs[c].warnings(s.tr, min_gap) if m not in warnings]
    counts = {c: {"used": sum(r["trial_type"] == c for r in used),
                  "dropped": sum(r["trial_type"] == c for r in dropped)}
              for c in conditions}
    record = _head("task model", base, task=True)
    record.update(_plain({
        "names": names, "conditions": conditions, "events_count": counts, "warnings": warnings,
        "modules": {"response": {c: specs[c].record(s.tr) for c in conditions},
                    "design": {"rank": rank, "drift_cutoff_hz": s.low if n_drift else None,
                               "drift_columns": n_drift}},
    }))
    record["settings"] = filled.as_dict()
    record["events"] = [dict(r) for r in rows]
    record["events_dropped"] = [dict(r) for r in dropped]
    return TaskModel(X=X, names=names, conditions=conditions, regressors=regressors,
                     response_columns=response_columns, nuisance_columns=nuisance,
                     vectors=vectors, events=used, dropped=dropped, counts=counts, time=time,
                     settings=filled, warnings=tuple(warnings), record=record)


def task_model(result: PreprocessResult, settings: TaskSettings, events, affine, mask,
               progress=None, cancel=None) -> TaskModel:
    """ONE design for the GLM on ``result.series``: response, motion, global signal, the signals of
    the labels that the preprocessing takes out, and drift.

    The drift is that of the preprocessing: the cosines below the high-pass edge, or
    without a filter one linear column; a notch gives its cosines; a low-pass or
    band-pass is refused. ``events`` count from the first volume of the scan.
    """
    _hooks(progress, cancel)
    events = _listed(events)
    base = _base(result, affine, mask)
    if not isinstance(settings, TaskSettings):
        raise _bad("settings", type(settings).__name__, "a TaskSettings")
    out = _task_model(base, settings, _events(events), progress, cancel)
    _tick(progress, cancel, "task model done", 1.0)
    return out


# --------------------------------------------------------------------------- GLM and clusters

@dataclass(eq=False)
class TaskResult:
    """Result of :func:`run_task`.

    ``maps``: contrast -> {"effect" (percent of the mean), "t", "z", "p" (of both sides, or of the
    positive one without ``settings.two_sided``)}. ``more_maps``: "log10p" (contrast -> -log10 of
    that p, finite also where p itself is 0), and "r2" and "residual_sd" of the whole model
    (:func:`brkraw_fmri.glm.model_maps`; the SD is in the unit of the series, with
    ``settings.averaged`` in percent). A result saved before has not all of them. With
    ``settings.averaged`` ``model`` is still the design of the run, which cleaned it for the average.
    ``clusters``: contrast -> {"labels", "table"}; the table rows hold the regions of the peak
    and the shares when labels were given. ``average`` is the peri-event image (None when off or
    no event has a whole window; ``average_reason``). ``quality``: contrast -> the item
    "activation_map" of the quality check (the z map with its threshold).
    """

    model: TaskModel
    fit: Any
    maps: dict
    clusters: dict
    threshold: float
    min_cluster: int
    fwhm: np.ndarray
    average: Any
    average_reason: Optional[str]
    settings: TaskSettings
    series: np.ndarray = field(repr=False)
    keep: np.ndarray = field(repr=False)
    mask: np.ndarray = field(repr=False)
    labels: Optional[np.ndarray] = field(repr=False)
    names: Optional[dict] = field(repr=False)
    voxel: np.ndarray = field(repr=False)
    tr: float
    reference: float
    record: dict
    quality: dict = field(default_factory=dict)
    # (p, cluster_alpha, n_sim, seed, two_sided, connectivity) -> the Monte Carlo cluster size of
    # these maps, with the largest size of each simulation
    sizes: dict = field(default_factory=dict, repr=False)
    more_maps: dict = field(default_factory=dict, repr=False)


class _Residuals(np.lib.mixins.NDArrayOperatorsMixin):
    """The residuals (volumes, voxels of ``mask``) of a GLM of the 4D ``data``, made for the
    voxels that are asked for and not kept. NaN at the volumes that are not in ``keep``."""

    ndim = 2
    dtype = np.dtype(float)

    def __init__(self, data: np.ndarray, mask: np.ndarray, X: np.ndarray, ar1: bool, keep: Any,
                 names: list, rho: Optional[np.ndarray]):
        self._data, self._mask, self._X = data, mask, X
        self._ar1, self._keep, self._names, self._rho = ar1, keep, names, rho
        self.shape = (data.shape[3], int(mask.sum()))
        self.size = self.shape[0] * self.shape[1]

    def _made(self, columns: np.ndarray) -> np.ndarray:
        """(volumes, ``columns``): the fit again, a block of these voxels at a time."""
        total, n = self.shape
        setup = _glm._setup(total, self._X, self._ar1, self._keep, self._names)
        rows = np.arange(total) if setup.used is None else np.flatnonzero(setup.used)
        where = tuple(w[columns] for w in np.nonzero(self._mask))
        shared = None
        if self._ar1:  # a bin of rho that holds one voxel here may hold more in the whole fit
            _, which, counts = np.unique(self._rho, return_inverse=True, return_counts=True)
            shared = (counts[which.reshape(-1)] > 1)[columns]
        out = np.full((total, columns.size), np.nan)
        size = max(1, _glm._SLAB_BYTES // (8 * 6 * rows.size))
        for first in range(0, columns.size, size):
            at = tuple(w[first:first + size] for w in where)
            own = at[0].size
            values = np.empty((own, rows.size))
            for row, volume in enumerate(rows):
                values[:, row] = self._data[..., volume][at]
            if n > 1 and own == 1:  # as in the fit: one series alone is solved as two
                values = np.repeat(values, 2, axis=0)
            here = None if shared is None else np.resize(shared[first:first + size],
                                                         values.shape[0])
            found = _glm._fit_series(values.T, setup, self._ar1, lambda _f: None, here)[1]
            out[np.ix_(rows, np.arange(first, first + own))] = found[:, :own]
        return out

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: Any) -> np.ndarray:
        total, n = self.shape
        rows = np.broadcast_to(np.arange(total)[:, None], self.shape)[key]
        columns = np.broadcast_to(np.arange(n), self.shape)[key]
        asked, at = np.unique(columns, return_inverse=True)
        return self._made(asked)[rows, at.reshape(np.shape(columns))]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = self._made(np.arange(self.shape[1]))
        return out if dtype is None else out.astype(dtype, copy=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return getattr(ufunc, method)(
            *[np.asarray(v) if isinstance(v, _Residuals) else v for v in inputs], **kwargs)

    def __getattr__(self, name: str) -> Any:  # every other member of an array
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)


def minus_log10_p(entry: Mapping[str, Any], dof: float, two_sided: bool, mask: np.ndarray) -> np.ndarray:
    """The map of -log10 p of the maps of a contrast (``TaskResult.maps``), 0 outside ``mask``."""
    out = np.zeros(mask.shape)
    out[mask] = _glm.minus_log10_p(entry["p"][mask], entry["t"][mask], dof, two_sided)
    return out


def _activation(maps: dict, threshold: float, size: int, settings: TaskSettings) -> dict:
    return {name: _qtask.activation_map(entry["z"], threshold, p=settings.p,
                                        correction=settings.correction, min_cluster=size,
                                        two_sided=settings.two_sided)
            for name, entry in maps.items()}


def _clusters_of(maps: dict, mask, voxel, labels, names, fwhm, settings: TaskSettings, sizes: dict,
                 progress, cancel):
    """``(clusters, z threshold, smallest size, record)`` of the z maps; a Monte Carlo size is
    taken from ``sizes`` or, when not there, simulated and put there. With a simulation each table
    row has its "p_fwe" (:func:`brkraw_fmri.clusters.simulated_p`)."""
    two_sided = settings.two_sided
    threshold = float(_stats.norm_isf(settings.p / 2.0 if two_sided else settings.p))
    simulation = largest = None
    if settings.min_cluster is not None:
        size = settings.min_cluster
    elif settings.correction == "none":
        size = 1
    else:
        key = (settings.p, settings.cluster_alpha, settings.n_sim, settings.seed, two_sided,
               settings.connectivity)
        kept = sizes.get(key)
        if kept is None:
            found = _clusters.extent_threshold(mask, threshold, fwhm_vox=fwhm, two_sided=two_sided,
                                               alpha=settings.cluster_alpha, n_sim=settings.n_sim,
                                               seed=settings.seed, progress=progress,
                                               cancel=cancel, connectivity=settings.connectivity)
            kept = sizes[key] = ({k: found[k] for k in ("k", "alpha", "n_sim", "fwhm_vox")},
                                 found["max_sizes"])
        simulation, largest = kept
        size = simulation["k"]
    out = {}
    by_region = settings.clusters_by == "region"
    if by_region and labels is None:
        raise ValueError("clusters by atlas region need atlas labels")
    no_region = {}
    for name, entry in maps.items():
        _tick(progress, cancel, "clusters", 1.0)
        if by_region:
            grid, rows, no_region[name] = _clusters.region_clusters(
                entry["z"], threshold, labels, names, two_sided=two_sided,
                min_size=size if settings.drop_small_parts else 1,
                connectivity=settings.connectivity, mask=mask, voxel_size=voxel,
                regions=settings.cluster_regions)
        else:
            grid, rows = _clusters.find_clusters(entry["z"], threshold, two_sided=two_sided,
                                                 min_size=size, mask=mask, voxel_size=voxel,
                                                 connectivity=settings.connectivity)
        if largest is not None:
            for row in rows:
                # of a region, the p is that of its largest connected part
                row["p_fwe"] = _clusters.simulated_p(
                    row["largest_part" if by_region else "size"], largest)
        if labels is not None:
            regions = {r["label"]: r for r in
                       _clusters.cluster_regions(grid, entry["z"], labels, names)}
            for row in rows:
                for key in ("peak_region", "peak_region_name", "shares"):
                    row[key] = regions[row["label"]][key]
        out[name] = {"labels": grid, "table": rows}
    record = _plain({"threshold_z": threshold, "min_cluster": size, "simulation": simulation,
                     "correction": settings.correction,
                     "tables": {name: entry["table"] for name, entry in out.items()}})
    if by_region:
        record["no_region"] = no_region
    return out, threshold, size, record


def _cleaned(series: np.ndarray, keep: np.ndarray, sel: np.ndarray, model: TaskModel) -> np.ndarray:
    """``series`` without motion, global and label signals and drift, fitted with the response;
    only the voxels of ``sel``. The left-out volumes hold the mean of the kept ones."""
    out = np.full(series.shape, np.nan)
    if not sel.any():
        return out
    # contiguous, so that the fit gives the same bits as one made by hand
    confounds = np.ascontiguousarray(model.X[keep][:, model.nuisance_columns])
    together = np.ascontiguousarray(model.X[keep][:, model.response_columns])
    part = np.array(series[..., keep], dtype=float)
    done = _ops.regress_nuisance(part, confounds, sel, together=together)
    values = done[sel]
    full = np.repeat(values.mean(axis=1, keepdims=True), keep.size, axis=1)
    full[:, keep] = values
    out[sel] = full
    return out


def _peri_events(model: TaskModel, tr: float, reference: float) -> tuple:
    """``(rows, dropped)``: the used events on the volume clock of
    :func:`brkraw_fmri.epochs.peri_event`, and the events that have no kept volume, those that only
    the model uses among them."""
    rows, dropped = [], list(model.dropped)
    for event in model.events:
        moved, reason = _timing.event_in_run(event, tr, 0, reference=reference)
        if moved is None:
            dropped.append(dict(event, onset=event["scan_onset"], reason=reason))
        else:
            rows.append(dict(moved, onset=moved["onset"] - reference))
    return rows, dropped


def _average_by_slabs(series: np.ndarray, keep: np.ndarray, sel: np.ndarray, model: TaskModel,
                      tr: float, rows: list, pre: float, post: float, baseline: str,
                      offset: float, progress, cancel) -> Any:
    """:func:`brkraw_fmri.epochs.peri_event` of the :func:`_cleaned` series, made and averaged a
    slab of the third axis at a time, so that no whole cleaned series exists."""
    n = keep.size
    # per voxel of ``sel``: the copies of the fit; per voxel of the grid: the cleaned slab
    slabs = list(_metrics._slabs(sel, 64 * n, 32 * n * sel.shape[0] * sel.shape[1]))
    first = None
    whole: Dict[str, list] = {}
    for i, (z0, z1) in enumerate(slabs):
        _tick(progress, cancel, "average", i / len(slabs))
        part = _cleaned(series[:, :, z0:z1], keep, sel[:, :, z0:z1], model)
        _tick(progress, cancel, "average", (i + 0.5) / len(slabs))
        found = _epochs.peri_event(part, tr, rows, pre, post, baseline=baseline, censored=~keep,
                                   offset=offset)
        del part
        if len(slabs) == 1:
            return found
        if first is None:
            first = found
            whole = {name: [np.empty(sel.shape + found.time.shape, dtype=a.dtype)
                            for a in (c.mean, c.sd, c.sem, c.n)]
                     for name, c in found.conditions.items()}
        for name, c in found.conditions.items():
            for into, values in zip(whole[name], (c.mean, c.sd, c.sem, c.n)):
                into[:, :, z0:z1] = values
    conditions = {name: replace(c, mean=whole[name][0].view(type(c.mean)),
                                sd=whole[name][1].view(type(c.sd)),
                                sem=whole[name][2].view(type(c.sem)), n=whole[name][3])
                  for name, c in first.conditions.items()}
    return replace(first, conditions=conditions, data_shape=tuple(int(v) for v in series.shape))


def _first_point(record: Mapping[str, Any]) -> float:
    """Where the first point of an event average after the event lies (s): without slice timing at
    the middle of a volume, so that the points are the volumes themselves. With slice timing, and
    in a result saved before its record held the time of a volume, they lie at whole TR."""
    found = record.get("volume_time", {})
    return found["time_s"] if found.get("why") == _timing.MIDDLE else 0.0


@dataclass(eq=False)
class _Blocks:
    """The averaged blocks of all conditions, one after another, and their design. A row without a
    volume lies between two blocks: it is not in ``keep``, so nothing is a neighbor across it."""

    values: np.ndarray  # (..., rows) in percent of the mean before the event, NaN without a value
    keep: np.ndarray
    time: np.ndarray  # s from the first row
    X: np.ndarray
    names: list
    vectors: Dict[str, np.ndarray]
    parts: List[dict]  # "condition", "first" (its first row), "volumes", "duration_s", "events"


def _no_blocks(why: str) -> ValueError:
    return ValueError("no GLM on the averaged block: " + why)


def _listed_duration(row: Mapping[str, Any]) -> float:
    """The duration (s) of an event as it was listed, also when the start of the run cut it."""
    return float(row.get("listed_duration", row["duration"]))


def _blocks(average: Any, model: TaskModel, tr: float, reference: float) -> _Blocks:
    """``average`` (a peri-event result in percent) as the data of a GLM with one block of each
    condition at its onset. ValueError when it cannot give the contrasts."""
    s, time = model.settings, np.asarray(average.time, dtype=float)
    rows = _peri_events(model, tr, reference)[0]
    each = s.response.get("conditions")
    step, count = time.size + 1, len(model.conditions)
    total, n_response = step * count - 1, len(model.response_columns)
    X = np.zeros((total, n_response + count))
    keep = np.zeros(total, dtype=bool)
    values, names, parts, at = None, [], [], 0
    for number, c in enumerate(model.conditions):
        entry = average.conditions.get(c)
        if entry is None or not entry.n_events:
            raise _no_blocks("no event of %r has a whole window" % c)
        mean = np.asarray(entry.mean, dtype=float)
        if values is None:
            values = np.full(mean.shape[:-1] + (total,), np.nan)
        here = slice(number * step, number * step + time.size)
        values[..., here] = mean
        keep[here] = np.isfinite(mean).reshape(-1, time.size).any(axis=0)
        # the block of the earlier tab: the middle one of the sorted durations of all listed events
        durations = sorted(_listed_duration(r) for r in (*model.events, *model.dropped)
                           if r["trial_type"] == c)
        duration = durations[len(durations) // 2]
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")  # the model of the run has told them
                part, own = _glm.design_matrix(
                    time, _epochs.single_block_events(0.0, duration, c),
                    hrf_model={c: _spec_of(s.response if each is None else each[c])},
                    drift_cutoff=0.0, derivatives=s.derivatives, tr=tr)
        except ValueError as exc:  # a FIR longer than the average
            raise _no_blocks("the average does not hold the response (%s)" % exc) from None
        X[here, at:at + len(own) - 1] = part[:, :-1]
        X[here, n_response + number] = 1.0  # the level of each block
        names += own[:-1]
        at += len(own) - 1
        parts.append({"condition": c, "first": here.start, "volumes": time.size,
                      "duration_s": float(duration), "events": int(entry.n_events)})
    names += ["level of the block of " + c for c in model.conditions]
    kept = X[keep]
    rank = int(np.linalg.matrix_rank(kept)) if kept.size else 0
    vectors = {name: np.concatenate([c[model.response_columns], np.zeros(count)])
               for name, c in model.vectors.items()}
    if len(kept) - rank < 1:
        raise _no_blocks("the average has %d volumes with a value, the model needs more than %d"
                         % (len(kept), rank))
    for name, c in vectors.items():
        if not _estimable(kept, c):
            raise _no_blocks("the average does not determine the contrast %r" % name)
    if np.linalg.matrix_rank(X) > rank:
        raise _no_blocks("the volumes of the average that have a value do not determine the model")
    if s.ar1 and not (keep[1:] & keep[:-1]).any():
        raise _bad("ar1", True, "False when no two kept volumes of the average are neighbors")
    return _Blocks(values=values, keep=keep, time=np.arange(total) * tr, X=X, names=names,
                   vectors=vectors, parts=parts)


def run_task(result: PreprocessResult, affine, mask, settings: TaskSettings, events, labels=None,
             table=None, progress=None, cancel=None) -> TaskResult:
    """The GLM of step 4 and, with ``settings.average``, the average around the events.

    ``events`` count from the first volume of the scan. The clusters are those of ``p``, two-sided
    or of the positive side (``two_sided``), of the Monte Carlo size at ``cluster_alpha`` unless
    ``min_cluster`` is given. With ``settings.averaged`` the fit is that of the averaged blocks.
    """
    _hooks(progress, cancel)
    events = _listed(events)
    base = _base(result, affine, mask, labels, table)
    if not isinstance(settings, TaskSettings):
        raise _bad("settings", type(settings).__name__, "a TaskSettings")
    rows = _events(events)
    model = _task_model(base, settings, rows, _part(progress, 0.0, 0.05), cancel)
    s = model.settings
    keep, inside = base.keep, base.mask
    voxel = _space.voxel_size(base.A)

    def around(unit: str, start: float) -> Any:
        """The average around the events of the run without its nuisance signals."""
        _tick(progress, cancel, "average", start)
        sel = _finite_voxels(result.series, inside, keep, cancel)
        return _average_by_slabs(
            result.series, keep, sel, model, base.s.tr,
            _peri_events(model, base.s.tr, base.reference)[0], s.pre, s.post, unit,
            _first_point(model.record), _part(progress, start, start + 0.15), cancel)

    average = reason = blocks = in_percent = None
    data, X, column_names, used, vectors = (result.series, model.X, model.names, keep,
                                            model.vectors)
    begin = 0.05
    if s.averaged:
        try:
            in_percent = around("percent", begin)
        except ValueError as exc:
            if not str(exc).startswith("no event left"):
                raise
            raise _no_blocks(str(exc)) from None
        begin = 0.2
        blocks = _blocks(in_percent, model, base.s.tr, base.reference)
        uneven = [c for c in model.conditions
                  if len({_listed_duration(r) for r in model.events if r["trial_type"] == c}) > 1]
        if uneven:
            model = replace(model, warnings=model.warnings + (
                "The events of %s have different durations: the averaged block has the middle one of "
                "them, sorted"
                % ", ".join(uneven),))
        # a voxel without a percent change has no effect, as in the fit of the run
        level = np.zeros(int(inside.sum()))
        for t in np.flatnonzero(keep):
            _tick(None, cancel, "mean level", 0.0)
            level += result.series[..., t][inside]
        level /= int(keep.sum())
        without = np.zeros(inside.shape, dtype=bool)
        without[inside] = ~(level > 0) | ~np.isfinite(
            blocks.values[inside][:, blocks.keep]).all(axis=1)
        data, X, column_names, used, vectors = (blocks.values, blocks.X, blocks.names,
                                                blocks.keep, blocks.vectors)
        data[without] = 0.0
    _tick(progress, cancel, "glm", begin)
    fit = _glm.fit_glm_4d(data, inside, X, ar1=s.ar1, names=column_names,
                          keep=used, progress=_part(progress, begin, 0.4), cancel=cancel,
                          residuals=False)
    maps: Dict[str, Dict[str, np.ndarray]] = {}
    more: Dict[str, Any] = {"log10p": {}}
    for name, c in vectors.items():
        _tick(progress, cancel, "contrasts", 0.4)
        found = _glm.contrast_maps(fit, inside, c)
        p = found["p"]  # of the positive side
        if s.two_sided:
            p = np.ones(inside.shape)
            p[inside] = np.minimum(
                2.0 * np.asarray(_stats.t_sf(np.abs(found["t"][inside]), fit.dof)), 1.0)
        if blocks is None:
            effect = _glm.percent_effect(fit, c, inside)["effect"]
        else:  # the data are in percent already
            effect = np.where(without, np.nan, found["beta"])
        maps[name] = {"effect": effect, "t": found["t"], "z": found["z"], "p": p}
        more["log10p"][name] = minus_log10_p(maps[name], fit.dof, s.two_sided, inside)
    more.update(_glm.model_maps(fit, inside))
    _tick(progress, cancel, "smoothness", 0.45)
    fwhm = np.asarray(_glm.residual_fwhm(fit, inside), dtype=float)
    # the fit of the result is as one that keeps its residuals: they are made when asked for
    fit = replace(fit, fwhm=None, residuals=_Residuals(
        np.asarray(data), inside, X, s.ar1, used, column_names, fit.ar1_rho))
    # an axis with one slice has no neighbors (NaN); a perfect correlation has no end (inf)
    fwhm = np.where(np.isnan(fwhm), 0.0, np.minimum(fwhm, np.asarray(inside.shape, dtype=float)))
    names = None if base.labels is None else _region_names(base)
    sizes: dict = {}
    clusters, threshold, size, cluster_record = _clusters_of(
        maps, inside, voxel, base.labels, names, fwhm, s, sizes, _part(progress, 0.45, 0.8),
        cancel)
    if s.average and in_percent is not None and s.unit == "percent":
        average = in_percent
    elif s.average:
        try:
            average = around(s.unit, 0.8)
        except ValueError as exc:
            if not str(exc).startswith("no event left"):
                raise
            reason = str(exc)
    record = _head("task", base, task=True)
    record.update(_plain({
        "modules": {"task_model": model.record["modules"],
                    "glm": {"ar1": s.ar1, "dof": fit.dof, "fwhm_vox": fwhm},
                    "clusters": cluster_record,
                    "peri_event": None if average is None else average.record()},
        "names": model.names, "events_count": model.counts, "warnings": list(model.warnings),
        "average_reason": reason,
    }))
    if blocks is not None:
        record["modules"]["averaged"] = _plain({
            "note": AVERAGED_NOTE, "unit": "percent of the mean before the event",
            "names": blocks.names, "volumes": int(blocks.keep.sum()), "blocks": blocks.parts})
    record["settings"] = s.as_dict()
    record["events"] = [dict(r) for r in rows]
    record["events_dropped"] = [dict(r) for r in model.dropped]
    quality = _activation(maps, threshold, size, s)
    record["quality"] = {name: item.record() for name, item in quality.items()}
    _tick(progress, cancel, "task done", 1.0)
    return TaskResult(
        model=model, fit=fit, maps=maps, clusters=clusters, threshold=threshold, min_cluster=size,
        fwhm=fwhm, average=average, average_reason=reason, settings=s, series=result.series,
        keep=keep, mask=inside, labels=base.labels, names=names, voxel=voxel, tr=base.s.tr,
        reference=base.reference, record=record, quality=quality, sizes=sizes, more_maps=more)


def _fits(name: str, part: Any, wanted: tuple, of: str) -> None:
    """Refuse a part of a task result that does not have the shape its ``of`` asks for."""
    if np.shape(part) != wanted:
        raise _bad("task_result", "%s of shape %r" % (name, np.shape(part)),
                   "the shape %r, which fits its %s" % (wanted, of))


def _task_result(value: Any) -> TaskResult:
    """A task result whose mask and volumes are flags and whose labels fit its mask."""
    if not isinstance(value, TaskResult):
        raise _bad("task_result", type(value).__name__, "a TaskResult")
    for name, axes, allowed in (("mask", 3, "one True or False for each voxel (3D)"),
                                ("keep", 1, "one True or False for each volume")):
        part = np.asarray(getattr(value, name))
        if part.dtype != bool or part.ndim != axes:
            raise _bad("task_result", "%s of type %s and shape %r" % (name, part.dtype, part.shape),
                       allowed)
    if value.labels is not None:
        _fits("labels", value.labels, value.mask.shape, "mask")
    return value


def _with_series(value: Any) -> TaskResult:
    """A task result whose series and model fit its mask and its volumes, for the curves."""
    out = _task_result(value)
    n = out.keep.size
    _fits("series", out.series, out.mask.shape + (n,), "mask and volumes")
    _fits("model.X", out.model.X, (n, len(out.model.names)), "volumes and column names")
    _fits("model.time", out.model.time, (n,), "volumes")
    return out


def rethreshold(task_result: TaskResult, p: Optional[float] = None,
                correction: Optional[str] = None, min_cluster: Optional[int] = None,
                progress=None, cancel=None) -> TaskResult:
    """New clusters and tables from the stored maps, without a new fit.

    ``p`` and ``correction`` None keep those of the result; ``min_cluster`` None is Monte Carlo.
    """
    _hooks(progress, cancel)
    old = _task_result(task_result)
    for name, entry in old.maps.items():
        for stat, values in entry.items():
            _fits("the map %s of %r" % (stat, name), values, old.mask.shape, "mask")
    changes: Dict[str, Any] = {"min_cluster": min_cluster}
    if p is not None:
        changes["p"] = p
    if correction is not None:
        changes["correction"] = correction
    _min_cluster(min_cluster)
    s = replace(old.settings, **changes)
    _tick(progress, cancel, "rethreshold", 0.0)
    sizes = dict(old.sizes)  # a new size goes into the returned result only
    clusters, threshold, size, record = _clusters_of(
        old.maps, old.mask, old.voxel, old.labels, old.names, old.fwhm, s, sizes,
        _part(progress, 0.0, 0.99), cancel)
    new = dict(old.record)
    new["modules"] = dict(old.record["modules"], clusters=record)
    new["settings"] = s.as_dict()
    quality = _activation(old.maps, threshold, size, s)
    new["quality"] = {name: item.record() for name, item in quality.items()}
    _tick(progress, cancel, "rethreshold done", 1.0)
    return replace(old, clusters=clusters, threshold=threshold, min_cluster=size, settings=s,
                   record=new, quality=quality, sizes=sizes)


# --------------------------------------------------------------------------- curves

def _where(where: Any, shape: tuple, labels: Optional[np.ndarray]) -> np.ndarray:
    """The voxels of a voxel index of three, a boolean mask or a label."""
    allowed = ("a voxel index of three inside %r, a boolean mask of that shape or a label of the "
               "labels" % (shape,))
    out = np.zeros(shape, dtype=bool)
    if isinstance(where, np.ndarray) and where.dtype == bool:
        if where.shape != shape or not where.any():
            raise _bad("where", where.shape, allowed)
        return where.copy()
    if isinstance(where, (int, np.integer)) and not isinstance(where, bool):
        if labels is None or where <= 0 or not (labels == where).any():
            raise _bad("where", where, allowed)
        return labels == where
    index = _indices(where)
    if index is None or index.shape != (3,) \
            or (index < 0).any() or (index >= np.asarray(shape)).any():
        raise _bad("where", where, allowed)
    out[tuple(index.tolist())] = True
    return out


@dataclass(eq=False)
class EventCurves:
    """Average of one curve around the events.

    ``conditions``: name -> {"events" (used, times), "mean", "sem", "n" (events with a value at
    each time), "used", "total", "left_out" (list of {"onset" as given, "reason"})}. ``time`` is
    in s from the onset.
    """

    time: np.ndarray
    conditions: dict
    unit: str
    record: dict


def _left_out_of_all(rows: List[dict], time: np.ndarray, tr: float, censored: np.ndarray) -> list:
    """The reason of each event when no window at all is left, which
    :func:`brkraw_fmri.epochs.peri_event` raises instead of returning; judged by its rule."""
    limit = inspect.signature(_epochs.peri_event).parameters["max_censored"].default
    out = []
    for row in rows:
        _window, reason = _epochs._plan_event(row["onset"], time, tr, tr, censored, limit, True)
        out.append({"condition": row["trial_type"], "onset": row["onset"], "reason": reason})
    return out


def event_curves(task_result: TaskResult, where, progress=None, cancel=None) -> EventCurves:
    """The single events, mean and SEM of the curve of ``where`` (voxel, mask or label).

    Motion, global signal and drift are fitted together with the response and only their part is
    taken out, over the kept volumes with the mean kept. When no event has a whole window the
    curves are NaN and ``left_out`` says why.
    """
    _hooks(progress, cancel)
    t = _with_series(task_result)
    sel = _where(where, t.mask.shape, t.labels)
    s, model, keep = t.settings, t.model, t.keep
    _tick(progress, cancel, "event curves", 0.0)
    y = _voxels(t.series, sel, keep, "where")
    one = np.ones((1, 1, 1), dtype=bool)
    clean = _cleaned(y[None, None, None], keep, one, model)[0, 0, 0]
    _tick(progress, cancel, "event curves", 0.4)
    rows, dropped = _peri_events(model, t.tr, t.reference)
    first = _first_point(t.record)
    try:
        average = _epochs.peri_event(clean, t.tr, rows, s.pre, s.post, baseline=s.unit,
                                     censored=~keep, offset=first)
    except ValueError as exc:
        if not str(exc).startswith("no event left"):
            raise
        average = None
        time = _epochs._output_times(s.pre, s.post, t.tr, first)
        out_of_window = _left_out_of_all(rows, time, t.tr, ~keep)
    else:
        time, out_of_window = average.time, average.left_out
    every = sorted(model.counts)
    # the onsets as given, in the order of the rows: two events moved to the same time have the
    # same window, so both are left out or neither is
    given: Dict[tuple, list] = {}
    for row in rows:
        given.setdefault((row["trial_type"], row["onset"]), []).append(row["scan_onset"])
    named = [(r["condition"], {"onset": given[(r["condition"], r["onset"])].pop(0),
                               "reason": r["reason"]}) for r in out_of_window]
    conditions = {}
    for name in every:
        left = [{"onset": r["onset"], "reason": r["reason"]} for r in dropped
                if r["trial_type"] == name]
        left += [row for condition, row in named if condition == name]
        entry = None if average is None else average.conditions.get(name)
        length = time.size
        conditions[name] = {
            "events": np.empty((0, length)) if entry is None else np.asarray(entry.events),
            "mean": np.full(length, np.nan) if entry is None else np.asarray(entry.mean),
            "sem": np.full(length, np.nan) if entry is None else np.asarray(entry.sem),
            "n": np.zeros(length, dtype=int) if entry is None else np.asarray(entry.n),
            "used": 0 if entry is None else entry.n_events,
            "total": model.counts[name]["used"] + model.counts[name]["dropped"],
            "left_out": left,
        }
    record = _plain({"step": "event curves", "version": __version__,
                     "modules": {"peri_event": None if average is None else average.record()},
                     "counts": {n: {"used": c["used"], "total": c["total"]}
                                for n, c in conditions.items()}})
    if "volume_time" in t.record:  # not in a result saved before
        record["volume_time"] = dict(t.record["volume_time"])
    record["settings"] = s.as_dict()
    record["where_voxels"] = np.flatnonzero(sel.ravel()).tolist()
    _tick(progress, cancel, "event curves done", 1.0)
    return EventCurves(time=time, conditions=conditions, unit=s.unit, record=record)


@dataclass(eq=False)
class FitCurve:
    """``series`` and ``fitted`` model over the run, in percent change from the mean of the kept
    volumes; NaN at the left-out volumes. ``time`` is in s.

    Of a GLM on the averaged block: the averaged blocks of the conditions one after another, in
    percent of the mean before the event, with a NaN between two; ``record["blocks"]`` says where
    each begins."""

    time: np.ndarray
    series: np.ndarray
    fitted: np.ndarray
    record: dict


def fit_curve(task_result: TaskResult, where, progress=None, cancel=None) -> FitCurve:
    """The series of ``where`` and the fitted model over the run."""
    _hooks(progress, cancel)
    t = _with_series(task_result)
    sel = _where(where, t.mask.shape, t.labels)
    keep = t.keep
    _tick(progress, cancel, "fit curve", 0.0)
    y = _voxels(t.series, sel, keep, "where")
    if t.settings.averaged:
        return _fit_blocks(t, y, sel, progress, cancel)
    fit = _glm.fit_glm(y, t.model.X, ar1=t.settings.ar1, keep=keep,
                       progress=_part(progress, 0.1, 0.9), cancel=cancel)
    model = np.asarray(_glm.fitted(fit), dtype=float).ravel()
    mean = y[keep].mean()
    scale = 100.0 / mean if mean > 0 else np.nan
    series = np.where(keep, (y - mean) * scale, np.nan)
    model = np.where(keep, (model - mean) * scale, np.nan)
    record = _plain({"step": "fit curve", "version": __version__, "mean": float(mean),
                     "unit": "percent change from the mean of the kept volumes",
                     "ar1": t.settings.ar1})
    if "volume_time" in t.record:  # not in a result saved before
        record["volume_time"] = dict(t.record["volume_time"])
    record["settings"] = t.settings.as_dict()
    record["where_voxels"] = np.flatnonzero(sel.ravel()).tolist()
    _tick(progress, cancel, "fit curve done", 1.0)
    return FitCurve(time=t.model.time.copy(), series=series, fitted=model, record=record)


def _fit_blocks(t: TaskResult, y: np.ndarray, sel: np.ndarray, progress, cancel) -> FitCurve:
    """:func:`fit_curve` of a GLM on the averaged block, for the curve ``y`` of the run."""
    s, one = t.settings, np.ones((1, 1, 1), dtype=bool)
    clean = _cleaned(y[None, None, None], t.keep, one, t.model)[0, 0, 0]
    average = _epochs.peri_event(clean, t.tr, _peri_events(t.model, t.tr, t.reference)[0], s.pre,
                                 s.post, baseline="percent", censored=~t.keep,
                                 offset=_first_point(t.record))
    blocks = _blocks(average, t.model, t.tr, t.reference)
    fit = _glm.fit_glm(blocks.values, blocks.X, ar1=s.ar1, keep=blocks.keep,
                       progress=_part(progress, 0.1, 0.9), cancel=cancel)
    model = np.asarray(_glm.fitted(fit), dtype=float).ravel()
    record = _plain({"step": "fit curve", "version": __version__, "mean": float(y[t.keep].mean()),
                     "unit": "percent of the mean before the event", "ar1": s.ar1,
                     "note": AVERAGED_NOTE, "blocks": blocks.parts})
    if "volume_time" in t.record:
        record["volume_time"] = dict(t.record["volume_time"])
    record["settings"] = s.as_dict()
    record["where_voxels"] = np.flatnonzero(sel.ravel()).tolist()
    _tick(progress, cancel, "fit curve done", 1.0)
    return FitCurve(time=blocks.time, series=np.where(blocks.keep, blocks.values, np.nan),
                    fitted=np.where(blocks.keep, model, np.nan), record=record)


# --------------------------------------------------------------------------- rest

def _model_of(base: _Base, gsr: bool, filtered: bool = True,
              cancel: Any = None) -> _clean.Model:
    """The model of the preprocessing, with or without global signal and temporal filter; the
    signals of its labels are in all of them."""
    s = base.s
    columns = None
    if s.regress_motion:
        columns = _ops.motion_confounds(base.result.motion, s.regress_motion)
    extra = {"global_signal": _global(base, cancel)} if gsr else {}
    extra.update(_label_series(base))
    flt = s if filtered else replace(s, filter_kind="none", low=None, high=None, notch=())
    return _clean.build_model(base.n, s.tr, flt.filter, drift=flt.drift, motion=columns,
                              extra=extra or None, leave_out=~base.keep)


def _dof_used(base: _Base, model: _clean.Model) -> int:
    return max(int(base.keep.sum()) - model.dof - 1, 0)


@contextlib.contextmanager
def _variant(base: _Base, gsr: bool, scratch: Any, progress, cancel):
    """``(cleaned series, its dof_used, the record)`` of one global signal variant; a series in
    a file of ``scratch`` is there until the block ends (:func:`_cleaning`)."""
    if gsr == base.s.global_signal:
        yield base.result.cleaned, _dof_used(base, base.result.model), None
        return
    model = _model_of(base, gsr, cancel=cancel)
    with _cleaning(base.result.series, model, base.mask, base.s.normalize, scratch, progress,
                   cancel) as found:
        found = list(found)  # popped, so that no name here keeps the file mapped
        yield found.pop(0), _dof_used(base, model), found.pop()


def _series_of(base: _Base, gsr: bool, progress, cancel):
    """:func:`_variant` with the series in memory."""
    with _variant(base, gsr, None, progress, cancel) as found:
        return found


def _band(base: _Base, settings: RestSettings) -> tuple:
    s = base.s
    top = 0.5 / s.tr
    if settings.band is not None:
        low, high = settings.band
    elif s.filter_kind == "band":
        low, high = s.low, s.high
    else:
        low, high = _DEFAULT_BAND[0], min(_DEFAULT_BAND[1], top)
    freqs = np.fft.rfftfreq(base.n, d=s.tr)
    if high > top * (1 + 1e-9) or not ((freqs >= low) & (freqs <= high) & (freqs > 0)).any():
        raise _bad("band", (low, high), "a band up to %g Hz that holds a frequency of the run "
                                        "(step %g Hz)" % (top, 1.0 / (base.n * s.tr)))
    return float(low), float(high)


def _specificity_band(base: _Base) -> Optional[tuple]:
    s = base.s
    if s.filter_kind == "none":
        return None
    return (s.low or 0.0, s.high or 0.5 / s.tr)


def _rest_seeds(base: _Base, settings: RestSettings):
    """``(name -> voxel mask inside the mask, name -> why a seed was skipped)``."""
    names = _table_regions(base)
    seeds, skipped = {}, {}
    for seed in settings.seeds:
        name = _seed_name(seed)
        if isinstance(seed, str):
            if base.labels is None:
                skipped[name] = "a region seed needs labels"
                continue
            if name not in names:
                raise _bad("seeds", name,
                           "a name of the table that has a voxel on this scan: "
                           + (", ".join(sorted(names)) or "none (is a table given?)"))
            where = (base.labels == names[name]) & base.mask
        else:
            if tuple(seed.shape) != base.mask.shape:
                raise _bad("seeds", name, "a mask of shape %r" % (base.mask.shape,))
            where = np.zeros(int(np.prod(seed.shape)), dtype=bool)
            where[list(seed.voxels)] = True
            where = where.reshape(seed.shape) & base.mask
        if not where.any():
            raise _bad("seeds", name, "a seed with a voxel inside the mask")
        seeds[name] = where
    return seeds, skipped


@dataclass(eq=False)
class RestResult:
    """Result of :func:`run_rest`.

    ``regions``, ``matrices``, ``seed_maps``, ``homotopic`` are keyed "without_gsr" and
    "with_gsr" (the variants computed). ``seed_values`` are z (``settings.fisher``) or r, per
    seed. ``alff``, ``falff`` and ``reho`` are 3D or None. ``reasons`` says why a part is
    missing. ``specificity`` holds the claim or None; its entry in ``record`` also has
    "chosen_left_right": left against right of the chosen regions. ``quality``: the items
    "link_to_motion" and "global_signal_regression" of the quality check, for the connected pair.
    """

    regions: dict
    matrices: dict
    seed_maps: dict
    seed_values: dict
    homotopic: dict
    alff: Optional[np.ndarray]
    falff: Optional[np.ndarray]
    reho: Optional[np.ndarray]
    specificity: Any
    reasons: dict
    settings: RestSettings
    record: dict
    quality: list = field(default_factory=list)


def _motion_items(base: _Base, dvars_marked, progress, cancel) -> list:
    """The motion items of the quality check. The one place where the framewise displacement of
    steps 3 and 4 is computed: from the motion parameters and the mask, so that it is there and
    is the same whether or not step 2 kept one (it keeps none with spikes off)."""
    s, params = base.s, base.result.motion
    transforms = None if params is None else \
        _space.motion_matrices(params, base.A, base.mask.shape)
    record = getattr(base.result, "record", None) or {}
    held = record.get("head_radius") or {}  # of step 2: the same radius in every step
    brain = record.get("mask", "given") == "given" if base.brain is None else base.brain
    return _convert(_common.motion, params,
                    radius_mm=held.get("mm") or s.radius_mm, radius_from=held.get("from", ""),
                    brain_mask=brain, species=base.species or record.get("species", ""),
                    fd_limit=s.fd_limit,
                    dvars_marked=dvars_marked, before=s.before, after=s.after,
                    transforms=transforms, affine=base.A, mask=base.mask,
                    progress=progress, cancel=cancel)


def _displacement(items: list) -> Optional[np.ndarray]:
    """The mean voxel displacement (mm) of the motion items; None without motion parameters."""
    value = next(i for i in items if i.key == "motion_fd").value
    return None if value is None else value["fd"]


def _motion_checks(base: _Base, settings: RestSettings, own: str, regions: dict,
                   matrices: dict, fd: Optional[np.ndarray], usable: set) -> list:
    """The quality items that need the connectivity: link to motion and both GSR variants."""
    pair = settings.connected
    at = None
    if pair is not None and own in regions and set(pair) <= usable:
        at = [regions[own].names.index(n) for n in pair]
    link = _qrest.link_to_motion(None if at is None else regions[own].series[:, at],
                                 fd, base.keep)
    values: Dict[str, dict] = {v: {} for v in _VARIANTS}
    if at is not None:
        for variant, found in matrices.items():
            i, j = (found.names.index(n) for n in pair)
            values[variant]["%s / %s" % pair] = found.r[i, j]
    return [link, _qrest.with_without_gsr(values["without_gsr"], values["with_gsr"])]


def _chosen_left_right(chosen, matrices: dict, homotopic: dict) -> dict:
    """Left against right of the chosen regions only, once per name, from the pairs that
    ``homotopic`` holds per variant; no chance band, no claim."""
    first = next(iter(matrices.values()))
    rows: Dict[str, list] = {}
    for variant, found in homotopic.items():
        rows[variant] = [
            dict(pair, reason=None if math.isfinite(pair["r"]) else
                 "no value: one side has no voxel with a signal on this scan")
            for pair in found.pairs if {pair["left"], pair["right"]} & set(chosen)]
    paired = {pair[hand] for pair in next(iter(rows.values())) for hand in ("left", "right")}
    without = []
    for name in dict.fromkeys(chosen):
        if name in paired:
            continue
        side = _rest._side(name)
        if side is None:
            reason = "the name gives no side"
        elif any(other and other[1] == side[1] and other[0] != side[0]
                 for other in map(_rest._side, first.names)):
            reason = "more than one region of the same name on one side"
        else:
            reason = "no region of the same name on the other side in the atlas"
        without.append({"name": name, "reason": reason})
    return {"kind": "chosen_left_right",
            "method": "connectivity (%s) of left and right region of the same name, chosen "
                      "regions only; no chance band, no claim" % first.info["kind"],
            "variants": rows, "without_other_side": without}


def _convert(function, *args, **kwargs):
    """Call a calculation of the quality package; its Cancelled becomes that of this package."""
    try:
        return function(*args, **kwargs)
    except _common.Cancelled as exc:
        raise Cancelled(str(exc)) from None


def _with_signal(result: Any, affine: Any, cancel: Any = None) -> np.ndarray:
    """The voxels with signal of a preprocessed scan, finite in every kept volume."""
    from .window_model_analysis import signal_voxels

    _result(result)
    used, _ = signal_voxels(result.mean, _affine(affine, "affine"))
    return _finite_voxels(result.series, used, np.array(result.censor, dtype=bool), cancel)


def _no_band(base: _Base, settings: RestSettings) -> str:
    """Why the run cannot hold the band of ALFF and fALFF, in plain words."""
    s = base.s
    if settings.band is not None:
        low, high = settings.band
    elif s.filter_kind == "band":
        low, high = s.low, s.high
    else:
        low, high = _DEFAULT_BAND[0], min(_DEFAULT_BAND[1], 0.5 / s.tr)
    return "no frequency in the band %g-%g Hz with TR %g s and %d volumes" % (low, high, s.tr, base.n)


@contextlib.contextmanager
def _one_of(names: tuple, reasons: dict, keep_going: bool):
    """With ``keep_going`` a calculation that fails leaves its reason under ``names``; a
    cancel passes (it is no ValueError)."""
    try:
        yield
    except (ValueError, ArithmeticError) as exc:
        if not keep_going:
            raise
        logger.warning("%s: %s", ", ".join(names), exc, exc_info=True)
        for name in names:
            reasons[name] = " ".join(str(exc).split()).rstrip(".")


def run_rest(result: PreprocessResult, affine, mask, settings: Optional[RestSettings] = None,
             labels=None, table=None, progress=None, cancel=None,
             keep_going: bool = False, scratch: Optional[Any] = None) -> RestResult:
    """The connectivity and maps of step 4 for one resting-state scan.

    Seeds, the connected pair and the not connected regions are names of ``table`` that have a
    voxel on this scan. Without ``labels``: the maps and the seeds given as masks only. With and without global
    signal regression as ``settings.both`` says; ALFF and fALFF use the series of the
    preprocessing model without the temporal filter, ReHo ``result.unsmoothed`` cleaned with the
    full model. ``mask`` None, or ``settings.restrict_to_mask`` False: the voxels with signal.
    ``keep_going``: a calculation that cannot be made (the matrix, ALFF, fALFF, ReHo, the
    specificity) is None or empty and ``reasons`` says why, under "matrix", "alff", "falff",
    "reho" or "specificity"; the others are made. Without it the first one raises.
    ``scratch``: an existing folder. A series that is a mapped file (``steps.preprocess_files``)
    is then cleaned into a file of that folder, one at a time and removed after use.
    """
    _hooks(progress, cancel)
    _scratch(scratch)
    signal_only = mask is None or (isinstance(settings, RestSettings)
                                   and not settings.restrict_to_mask)
    if signal_only:
        mask = _with_signal(result, affine, cancel)
    base = _base(result, affine, mask, labels, table)
    if signal_only:
        base.brain = False
    settings = RestSettings() if settings is None else settings
    if not isinstance(settings, RestSettings):
        raise _bad("settings", type(settings).__name__, "a RestSettings")
    s, keep, inside = base.s, base.keep, base.mask
    seeds, skipped = _rest_seeds(base, settings)
    reasons: Dict[str, str] = {}
    band = settings.band
    amplitudes = settings.alff or settings.falff
    if amplitudes:
        try:
            band = _band(base, settings)
        except ValueError:
            if not keep_going:
                raise
            amplitudes = False
            for name in ("alff", "falff"):
                if getattr(settings, name):
                    reasons[name] = _no_band(base, settings)
    smooth_mm = s.smooth_mm if settings.reho_smooth_mm is None else settings.reho_smooth_mm
    unsmoothed, homogeneity = result.unsmoothed, settings.reho
    if settings.reho and unsmoothed is None:
        if s.smooth_mm > 0:
            with _one_of(("reho",), reasons, keep_going):
                raise _bad("reho", True, "preprocess with keep_unsmoothed=True, or reho False, "
                                         "because ReHo needs the series before smoothing")
            homogeneity = False
        else:
            unsmoothed = result.series
    filled = replace(settings, band=band, reho_smooth_mm=smooth_mm)
    voxel = _space.voxel_size(base.A)
    called: Dict[str, Any] = {}
    for name, why in skipped.items():
        reasons["seed " + name] = why

    own = "with_gsr" if s.global_signal else "without_gsr"
    variants = list(_VARIANTS) if settings.both else [own]
    regions: dict = {}
    matrices: dict = {}
    seed_maps: dict = {}
    seed_values: dict = {}
    homotopic: dict = {}
    dofs: dict = {}
    names = None if base.labels is None else _region_names(base)
    for i, variant in enumerate(variants):
        low, high = 0.3 * i / len(variants), 0.3 * (i + 1) / len(variants)
        _tick(progress, cancel, "connectivity " + variant, low)
        with _one_of(("matrix",), reasons, keep_going), _variant(
                base, variant == "with_gsr", scratch, _part(progress, low, high),
                cancel) as (series, dof, record):
            dofs[variant] = dof
            called[variant] = {"dof_used": dof, "clean": record}
            _tick(progress, cancel, "connectivity " + variant, high)
            if base.labels is not None:
                series_of = _rest.region_series(series, base.labels, names, inside, keep)
                build = _rest.partial_matrix if settings.matrix == "partial" else _rest.matrix
                made = build(series_of, dof_used=dof, tr=s.tr)
                sides = _rest.homotopic(made)
                regions[variant], matrices[variant], homotopic[variant] = series_of, made, sides
                called[variant].update(regions=series_of.record(), matrix=made.record(),
                                       homotopic=sides.record())
            if seeds:
                _tick(progress, cancel, "seed maps " + variant, high)
                found = _rest.seed_maps(series, seeds, inside, keep, dof)
                seed_maps[variant] = found
                values = found.z if settings.fisher else found.r
                seed_values[variant] = {n: values[k] for k, n in enumerate(found.names)}
                called[variant]["seed_maps"] = found.record()
            del series  # before its file goes
    if base.labels is None:
        reasons["regions"] = "no labels: no region series, matrix, homotopic pairs or specificity"

    alff = falff = reho = None
    if amplitudes:
        _tick(progress, cancel, "amplitude", 0.3)
        wanted = tuple(n for n in ("alff", "falff") if getattr(settings, n))
        with _one_of(wanted, reasons, keep_going):
            model = _model_of(base, s.global_signal, filtered=False, cancel=cancel)
            with _cleaning(result.series, model, inside, s.normalize, scratch,
                           _part(progress, 0.3, 0.4), cancel) as (amplitude, record):
                called["amplitude_clean"] = record
                if settings.alff:
                    _tick(progress, cancel, "ALFF", 0.4)
                    with _one_of(("alff",), reasons, keep_going):
                        info: dict = {}
                        alff = _metrics.alff(amplitude, s.tr, *band, mask=inside, keep=keep,
                                             info=info)
                        called["alff"] = info
                if settings.falff:
                    _tick(progress, cancel, "fALFF", 0.45)
                    with _one_of(("falff",), reasons, keep_going):
                        falff = _metrics.falff(amplitude, s.tr, *band, mask=inside, keep=keep)
                del amplitude  # before its file goes
    if homogeneity:
        _tick(progress, cancel, "ReHo", 0.5)
        with _one_of(("reho",), reasons, keep_going), _cleaning(
                unsmoothed, result.model, inside, "none", scratch,
                _part(progress, 0.5, 0.55), cancel) as (cleaned, _record):
            # a voxel without a series would be ranked as if it rose over time
            ok = _finite_voxels(cleaned, inside, keep, cancel)
            if ok.any():
                values, record = _metrics.reho_map(
                    cleaned, ok, settings.reho_neighbors,
                    source="series before smoothing, cleaned with the model of the preprocessing",
                    fwhm_mm=smooth_mm, voxel_size=voxel, keep=keep)
                reho = np.where(inside & ~ok, np.nan, values)
                called["reho"] = record
            else:
                reasons["reho"] = "no voxel of the mask has a series"
            del cleaned
    fd = _displacement(_motion_items(base, None, _part(progress, 0.55, 0.6), cancel))
    _tick(progress, cancel, "specificity", 0.6)

    specificity = None
    usable: set = set()  # regions that the pair and the not connected regions may name
    if base.labels is not None and variants[0] not in matrices:
        reasons["specificity"] = reasons.get("matrix", "no matrix")
    elif base.labels is not None:
        first = regions[variants[0]]
        signal_in = {n for n, status in zip(first.names, first.status) if status == "ok"}
        usable = set(_table_regions(base)) & signal_in
        listed = {name for label, name in (base.names or {}).items() if label > 0}
        if settings.connected is None or settings.unconnected is None:
            reasons["specificity"] = "no connected pair and not connected region were given"
        elif not set(settings.connected + settings.unconnected) <= listed:
            missing = sorted(set(settings.connected + settings.unconnected) - listed)
            reasons["specificity"] = "not in the table: %s" % ", ".join(missing)
        elif not set(settings.connected + settings.unconnected) <= usable:
            missing = sorted(set(settings.connected + settings.unconnected) - usable)
            reasons["specificity"] = "no voxel with a signal on this scan: %s" % ", ".join(missing)
        else:
            with _one_of(("specificity",), reasons, keep_going):
                pre = result.unsmoothed if result.unsmoothed is not None else result.series
                tsnr_items = _convert(_common.tsnr, pre, inside, base.labels,
                                      names, progress=_part(progress, 0.6, 0.65), cancel=cancel,
                                      times=np.flatnonzero(keep), keep=keep)
                tsnr = None
                if tsnr_items[1].value is not None:
                    tsnr = {r["name"]: r["median"] for r in tsnr_items[1].value
                            if math.isfinite(r["median"])}
                mean_fd = None
                if fd is not None:
                    later = keep.copy()
                    later[0] = False
                    if later.any():
                        mean_fd = float(fd[later].mean())
                signal = _global(base, cancel)
                scans = {v: _specificity.Scan(series=regions[v], tr=s.tr, dof_used=dofs[v],
                                              tsnr=tsnr, mean_fd=mean_fd, global_signal=signal)
                         if v in regions else None for v in _VARIANTS}
                _tick(progress, cancel, "specificity", 0.7)
                specificity = _specificity.with_and_without_gsr(
                    scans["with_gsr"], scans["without_gsr"], settings.connected,
                    (settings.connected[0], list(settings.unconnected)), seed=settings.seed,
                    surrogates=settings.surrogates, band=_specificity_band(base))
                called["specificity"] = dict(specificity.record(), chosen_left_right=_chosen_left_right(
                    settings.connected + settings.unconnected, matrices, homotopic))
    else:
        reasons["specificity"] = "no labels"

    record = _head("rest", base)
    record.update(_plain({"variants": variants, "reasons": reasons, "modules": called}))
    record["settings"] = filled.as_dict()
    quality = _motion_checks(base, settings, own, regions, matrices, fd, usable)
    record["quality"] = {item.key: item.record() for item in quality}
    _tick(progress, cancel, "rest done", 1.0)
    return RestResult(regions=regions, matrices=matrices, seed_maps=seed_maps,
                      seed_values=seed_values, homotopic=homotopic, alff=alff, falff=falff,
                      reho=reho, specificity=specificity, reasons=reasons, settings=filled,
                      record=record, quality=quality)


@dataclass(eq=False)
class SeedResult:
    """One seed map: ``r``, ``z``, ``n_eff`` (3D) and ``values`` (z when ``fisher``, else r)."""

    r: np.ndarray
    z: np.ndarray
    n_eff: np.ndarray
    values: np.ndarray
    global_signal: bool
    record: dict


def seed_map(result: PreprocessResult, affine, mask, where, labels=None, table=None,
             global_signal: Optional[bool] = None, fisher: bool = True, progress=None,
             cancel=None, scratch: Optional[Any] = None) -> SeedResult:
    """One seed map for ``where`` (voxel index, boolean mask, label or region name).

    ``global_signal`` None takes the series of the preprocessing as it is, True and False the
    variant with and without global signal regression. ``scratch`` is that of :func:`run_rest`.
    """
    _hooks(progress, cancel)
    _scratch(scratch)
    base = _base(result, affine, mask, labels, table)
    fisher = _flag("fisher", fisher)
    gsr = base.s.global_signal if global_signal is None else _flag("global_signal", global_signal)
    if isinstance(where, str):
        found = _table_regions(base)
        if where not in found:
            raise _bad("where", where, "a name of the table that has a voxel on this scan")
        where = found[where]
    sel = _where(where, base.mask.shape, base.labels) & base.mask
    if not sel.any():
        raise _bad("where", "no voxel inside the mask", "a seed with a voxel inside the mask")
    _tick(progress, cancel, "seed map", 0.0)
    with _variant(base, gsr, scratch, _part(progress, 0.0, 0.5), cancel) as (series, dof,
                                                                             clean_record):
        _tick(progress, cancel, "seed map", 0.5)
        maps = _rest.seed_maps(series, {"seed": sel}, base.mask, base.keep, dof)
        del series  # before its file goes
    record = _head("seed map", base)
    record.update(_plain({"global_signal": gsr, "fisher": fisher,
                          "modules": {"clean": clean_record, "seed_maps": maps.record()}}))
    record["seed_voxels"] = np.flatnonzero(sel.ravel()).tolist()
    _tick(progress, cancel, "seed map done", 1.0)
    return SeedResult(r=maps.r[0], z=maps.z[0], n_eff=maps.n_eff[0],
                      values=maps.z[0] if fisher else maps.r[0], global_signal=gsr, record=record)


@dataclass(eq=False)
class JoinedResult:
    """``matrices``: "without_gsr"/"with_gsr" -> joined :class:`brkraw_fmri.rest.Connectivity`."""

    matrices: dict
    record: dict


def join(results, progress=None, cancel=None) -> JoinedResult:
    """:func:`brkraw_fmri.rest.join_scans` of the matrices of several scans with the same regions.

    ``results`` is a mapping scan name -> :class:`RestResult`, or a sequence ("scan 1", ...).
    """
    _hooks(progress, cancel)
    allowed = "a mapping or a list of RestResult with matrices"
    if isinstance(results, Mapping):
        items = dict(results)
    elif isinstance(results, (list, tuple)):
        items = {"scan %d" % (i + 1): r for i, r in enumerate(results)}
    else:
        raise _bad("results", type(results).__name__, allowed)
    if not items or not all(isinstance(r, RestResult) and r.matrices for r in items.values()):
        raise _bad("results", "no scan or a scan without a matrix", allowed)
    first_name, first = next(iter(items.items()))
    regions = set(next(iter(first.matrices.values())).names)
    for name, one in items.items():
        other = set(next(iter(one.matrices.values())).names)
        if other != regions:
            raise _bad("results", "other region names in %r: %s"
                       % (name, ", ".join(sorted(other ^ regions))),
                       "the same region names as in %r" % first_name)
    variants = [v for v in _VARIANTS if all(v in r.matrices for r in items.values())]
    if not variants:
        raise _bad("results", "no global signal variant that all scans have",
                   "scans with a matrix of the same variant")
    matrices = {}
    for i, variant in enumerate(variants):
        _tick(progress, cancel, "join " + variant, i / len(variants))
        matrices[variant] = _rest.join_scans(
            {name: r.matrices[variant] for name, r in items.items()})
    record = _plain({"step": "join", "version": __version__,
                     "modules": {v: m.record() for v, m in matrices.items()}})
    record["scans"] = {str(name): r.record["settings"] for name, r in items.items()}
    _tick(progress, cancel, "join done", 1.0)
    return JoinedResult(matrices=matrices, record=record)


def propose_pairs(names, progress=None, cancel=None) -> Optional[Dict[str, tuple]]:
    """A connected pair (S1 left, S1 right) and not connected regions (RSC) by the usual names.

    The Allen names (SSp, SSp-ul, SSp-bfd; RSP, RSPagl, RSPd, RSPv) count where the other usual
    names give no pair or no not connected region.
    Returns ``{"connected": (left, right), "unconnected": (names, ...)}`` or None. This is a
    proposal for the user.
    """
    _hooks(progress, cancel)
    if isinstance(names, (str, bytes)) or not np.iterable(names):
        raise _bad("names", type(names).__name__, "a list of region names")
    listed = list(names)
    if not all(isinstance(n, str) for n in listed):
        raise _bad("names", listed, "a list of region names")
    _tick(progress, cancel, "propose pairs", 0.0)
    sides: Dict[str, dict] = {}
    third, allen = [], []
    for name in listed:
        side = _rest._side(name)
        key = side[1] if side else " ".join(re.split(r"[\s_.\-]+", name.lower())).strip()
        if re.match(r"(rsc|rsg|rsd)\b", key) or "retrosplenial" in key:
            third.append(name)
        elif re.match(r"rsp(agl|d|v)?\b", key):
            allen.append(name)
        elif side:
            sides.setdefault(key, {"l": [], "r": []})[side[0]].append(name)
    usual = (r"s1( cortex| area)?\Z", r"s1fl( cortex| area)?\Z", r"s1bf( cortex| area)?\Z",
             r"primary somatosensory", r"ssp\Z", r"ssp ul\Z", r"ssp bfd\Z")
    third = third or allen
    for pattern in usual:
        for key, both in sides.items():
            if re.match(pattern, key) and len(both["l"]) == 1 and len(both["r"]) == 1:
                if not third:
                    return None
                _tick(progress, cancel, "propose pairs done", 1.0)
                return {"connected": (both["l"][0], both["r"][0]), "unconnected": tuple(third)}
    return None


# --------------------------------------------------------------------------- quality check

@dataclass(eq=False)
class QualityBlock:
    key: str
    title: str
    level: str  # as shown: pass, look at it, fail or not graded
    items: list


@dataclass(eq=False)
class QualityResult:
    """``blocks`` in the order of the check; every item is a ``quality.common.Item``."""

    blocks: list
    record: dict

    def block(self, key: str) -> QualityBlock:
        return next(b for b in self.blocks if b.key == key)


def _described(name: str, value: Any) -> None:
    """The check of a header or a protocol: each value that ``quality.common.protocol_check``
    compares is None or has its form."""
    if not isinstance(value, Mapping):
        raise _bad(name, type(value).__name__, "None or a mapping")
    for key, count in (("tr", 0), ("volumes", 0), ("slices", 0), ("scan_time", 0), ("matrix", 2),
                       ("voxel_size", 3)):
        one = value.get(key)
        if one is None:
            continue
        label = "%s[%r]" % (name, key)
        allowed = "None or " + ("%d finite numbers" % count if count else "a finite number")
        if count and (not _listed_values(one) or len(one) != count):
            raise _bad(label, one, allowed)
        for number in one if count else [one]:
            _real(label, number, allowed, lambda v: True)


def _missing(key: str, title: str, reason: str) -> _common.Item:
    return _common.Item(key, title, unit=_ITEM_UNITS.get(key, ""),
                        reason="not computed: " + reason)


def _array_id(values: Optional[np.ndarray]) -> Optional[dict]:
    """The shape and the digest of an array that a record does not hold; None for none."""
    if values is None:
        return None
    data = np.ascontiguousarray(values, dtype="<f8")
    return {"shape": list(data.shape), "sha256": hashlib.sha256(data.tobytes()).hexdigest()}


def _series_id(data: np.ndarray) -> dict:
    """The shape, type and digest of a series. Above ``_DIGEST_VALUES`` values, where the whole
    can take over a second, the digest is that of ``_DIGEST_VOXELS`` fixed voxels in all their
    volumes; ``digest_of`` says which."""
    if data.size <= _DIGEST_VALUES:
        return dict(_array_id(data), dtype=data.dtype.name, digest_of="all values")
    voxels = int(np.prod(data.shape[:3]))
    count = min(voxels, _DIGEST_VOXELS)
    # spread over the grid, in step with no row or slice
    step = max(int(voxels * 0.6180339887), 1)
    while math.gcd(step, voxels) != 1:
        step += 1
    at = np.sort(np.arange(count, dtype=np.int64) * step % voxels)
    sample = _array_id(data[np.unravel_index(at, data.shape[:3])])
    return {"shape": list(data.shape), "sha256": sample["sha256"], "dtype": data.dtype.name,
            "digest_of": "all volumes of %d voxels of %d: (i * %d) mod %d in C order, sorted"
                         % (count, voxels, step, voxels)}


def _say_undefined(items: list) -> list:
    """Give every number of the items that is not finite its reason where the calculation gave
    none: the first volume of a curve of changes, voxels outside the mask, regions without a
    value. An item that censored or left-out volumes are in says so."""
    for item in items:
        value = item.value
        if value is None:
            continue
        if item.key in _VOLUMES_OF:
            item.notes.append(_VOLUMES_OF[item.key])
        if item.key in ("dvars", "motion_fd_power"):
            item.notes.append("volume 0 has no value: there is no volume before it")
            if item.key == "dvars" and np.isinf(value["z"]).any():
                item.notes.append("an infinite z: the kept volumes all change by the same amount")
        elif item.key in ("tsnr_map", "global_map"):
            item.notes.append("voxels outside the brain mask have no value")
        elif item.key in ("temporal_mean", "temporal_min", "temporal_max"):
            missing = int(np.count_nonzero(~np.isfinite(value)))
            if missing:
                item.notes.append("%d voxels without a value: missing or infinite data" % missing)
        elif item.key == "tsnr_regions":
            none = [r["name"] for r in value if not math.isfinite(r["median"])]
            if none:
                item.reason = ("not computed for %s: no voxel of it has a tSNR (constant or "
                               "missing data)" % ", ".join(none))
        elif item.key == "motion_explained":
            rows = list(value["regions"])
            if value["whole_brain"]:
                rows.append(dict(value["whole_brain"], name="the whole brain"))
            for key, why in (("share", "the series is constant or holds missing values"),
                             ("chance", "there is no share or too few independent volumes")):
                none = [r["name"] for r in rows if not math.isfinite(r[key])]
                if none:
                    item.notes.append("%s not computed for %s: %s" % (key, ", ".join(none), why))
    return items


def _dof_level(base: _Base, item: _common.Item, problem: Optional[ValueError]) -> None:
    """Fail the degrees of freedom item when the scan is bad: the analysis cannot run on it, or
    fewer volumes are left than the preprocessing asks for."""
    kept, n = int(base.keep.sum()), base.n
    reasons = []
    if problem is not None:
        reasons.append("the analysis cannot run on this scan (%s)" % problem)
    if kept < _SHARE_NEEDED * n - 1e-9:
        reasons.append("only %d of %d volumes are left, fewer than 2/3" % (kept, n))
    if not reasons:
        return
    item.level = _levels.SEVERE
    item.reason = "; ".join(([item.reason] if item.reason else []) + reasons)


def run_quality(mode: str, raw, result: Optional[PreprocessResult], affine, mask,
                settings: Optional[QualitySettings] = None, labels=None, table=None,
                template_mask=None, header=None, protocol=None, events=None,
                task_settings: Optional[TaskSettings] = None, progress=None,
                cancel=None, *, tr: Optional[float] = None, motion_params=None,
                leave_out: Optional[int] = None, radius_mm: Optional[float] = None,
                species: str = "", brain_mask: Optional[bool] = None,
                scratch: Optional[Any] = None) -> QualityResult:
    """The quality check of step 3 for one scan.

    ``raw`` is the whole series as loaded, with the volumes left out later: those are used for the
    steady start only, and the digest of ``raw`` in the record is that of all. ``header`` and
    ``protocol`` the mappings of ``quality.common.protocol_check`` and ``template_mask`` the
    brain mask of the atlas on the scan grid. A missing input gives an item "not computed"; a
    wrong setting is refused before any calculation. What is not used is not judged: mode "rest"
    neither checks nor uses ``task_settings``; without events the contrasts, which are written
    over the conditions of the events, are neither checked nor used.

    ``record["stage"]`` is "after-preprocess" with a ``result``. ``result`` None is the stage
    "before-preprocess": it needs ``tr`` (s) and takes ``motion_params`` (volumes, 6) when they
    are there; ``leave_out`` first volumes are left out (None: 0). The raw series is judged, and
    an item that needs the preprocessing says so and has no level. The record then holds ``tr``
    and ``leave_out``. With a ``result`` these and the motion parameters are those of the result,
    and another value is refused.

    The head radius of the sum of Power (``quality.common.head_radius``): ``radius_mm`` as typed
    (without a ``result`` only), else the sphere of ``mask`` when ``brain_mask`` (None: a ``mask``
    that was given, or that the preprocessing had), else ``species``.

    The record names the arrays it was made from by shape and digest (None: not given), so that a
    repeated call can check that it has the same ones: "raw" (``digest_of`` says whether of all
    values or of a fixed sample), "labels", "template_mask" and "motion_params" (without the
    volumes left out).

    ``scratch`` is that of :func:`run_rest`: the series cleaned for GCOR goes into a file there.
    """
    _hooks(progress, cancel)
    _scratch(scratch)
    if isinstance(cancel, type):  # threading.Event for threading.Event()
        raise _bad("cancel", "the class " + cancel.__name__, "None or a threading.Event")
    events = _listed(events)
    if isinstance(events, list) and not events:
        events = None  # no events
    _choice("mode", mode, _MODES)
    early = result is None
    if early:
        allowed = "a 4D array (x, y, z, volumes)"
        data = _array("raw", raw, allowed)
        if data.ndim != 4 or not data.size:
            raise _bad("raw", data.shape, allowed)
        base = _raw_base(mode, data, affine, mask, labels, table, tr, motion_params, leave_out,
                         radius_mm)
    else:
        base = _base(result, affine, mask, labels, table)
        for name, value, own in (("tr", tr, base.s.tr), ("leave_out", leave_out, base.s.leave_out)):
            if value is not None and (not np.isscalar(value) or value != own
                                      or isinstance(value, (bool, np.bool_))):
                raise _bad(name, value, "None or that of the preprocessing result (%r)" % own)
        if motion_params is not None:
            raise _bad("motion_params", type(motion_params).__name__,
                       "None with a preprocessing result, whose motion parameters are used")
        if radius_mm is not None:
            raise _bad("radius_mm", radius_mm,
                       "None with a preprocessing result, whose settings are used")
    if not isinstance(species, str):
        raise _bad("species", species, "a text")
    if brain_mask is not None:
        brain_mask = _flag("brain_mask", brain_mask)
    base.brain, base.species = brain_mask, species
    settings = QualitySettings() if settings is None else settings
    if not isinstance(settings, QualitySettings):
        raise _bad("settings", type(settings).__name__, "a QualitySettings")
    s, keep, inside, n = base.s, base.keep, base.mask, base.n
    params = base.result.motion
    if not early:
        allowed = "a 4D array of shape %r" % (inside.shape + (n + s.leave_out,),)
        data = _array("raw", raw, allowed)
        if data.shape != inside.shape + (n + s.leave_out,):
            raise _bad("raw", data.shape, allowed)
    template = None if template_mask is None else _mask3(template_mask, inside.shape,
                                                         "template_mask", above_zero=True)
    for name, value in (("header", header), ("protocol", protocol)):
        if value is not None:
            _described(name, value)
    rows = [] if events is None else _events(events)
    # every setting of the task is checked here; "not computed" is only for a missing input
    design = regressors = problem = resolved = None
    why = "there are no events"
    if mode == "task":
        task_settings = TaskSettings() if task_settings is None else task_settings
        if not isinstance(task_settings, TaskSettings):
            raise _bad("task_settings", type(task_settings).__name__, "a TaskSettings")
        chosen = task_settings
        if early and params is None:  # the parameters may come with the preprocessing
            chosen = replace(task_settings, motion_columns=0)
        if not rows:  # the settings that need no condition names; what depends on events is None
            resolved = replace(chosen, contrasts=None, motion_columns=_task_static(base, chosen),
                               pre=_pre(chosen, s.tr))
        elif early:  # no design yet: the response columns alone, for their overlap
            plan = _task_plan(base, chosen, rows)
            X, _names = _partial_design(base, plan, _filter_names(base)[0])
            regressors, problem = _regressors_of(plan, X), _missing_response(plan, X)
            resolved = plan.settings
        else:
            plan = _check_task(base, chosen, rows, cancel)
            design, problem = plan.design[0], plan.problem
            regressors = _regressors_of(plan, design)
            resolved = plan.settings
        if chosen is not task_settings:
            resolved = replace(resolved, motion_columns=task_settings.motion_columns)

    blocks: list = []

    def add(key, title, items):
        blocks.append(QualityBlock(key, title, _levels.block_shown(items), _say_undefined(items)))

    _tick(progress, cancel, "quality scan", 0.0)
    if protocol is None:
        scan = [_missing("protocol", "Data and header against protocol", "no protocol was given")]
    else:
        scan = [_common.protocol_check(header or {}, protocol, data.shape, base.A,
                                       settings.tr_limit)]
    add("scan", "Scan", scan)
    views = _convert(_common.raw_views, data[..., s.leave_out:], inside, settings.saturation_bits,
                     progress=_part(progress, 0.05, 0.2), cancel=cancel)
    add("raw", "Raw data", views)
    _tick(progress, cancel, "quality alignment", 0.2)
    if template is None:
        aligned = _missing("alignment", "Alignment: mask overlap", "there is no atlas mask")
    else:
        aligned = _common.alignment(inside, template)
    add("alignment", "Alignment", [aligned])

    before = data[..., s.leave_out:] if early else result.unsmoothed
    note = None
    if before is None:
        before = result.series
        if s.smooth_mm > 0:
            note = "computed on the smoothed series: the series before smoothing was not kept"
    dvars = _convert(_common.dvars, before, inside, z_limit=s.dvars_z,
                     progress=_part(progress, 0.2, 0.35), cancel=cancel)
    marked = None if dvars.value is None else dvars.value["marked"]
    if note:
        dvars.notes.append(note)
        saved = result.record.get("modules", {}).get("dvars", {}).get("value")
        if isinstance(saved, Mapping) and isinstance(saved.get("marked"), list):
            marked = saved["marked"]  # those of the series before smoothing
    motion = _motion_items(base, marked, _part(progress, 0.35, 0.45), cancel)
    if params is None:
        for item in motion:
            if early:
                item.reason = "not computed: " + _LATER
            else:
                item.reason = item.reason or "not computed: there are no motion parameters"
    add("motion", "Motion", motion + [dvars])

    signal = _convert(_common.tsnr, before, inside, base.labels,
                      _region_names(base) or None, progress=_part(progress, 0.45, 0.55),
                      cancel=cancel, times=np.flatnonzero(keep), keep=keep)
    if note:
        for item in signal:
            item.notes.append(note)
    steady = _convert(_common.steady_start, data, inside, progress=_part(progress, 0.55, 0.6),
                      cancel=cancel, keep=np.append(np.ones(s.leave_out, dtype=bool), keep))
    add("signal", "Signal", signal + [steady])

    fd = _displacement(motion)
    _tick(progress, cancel, "quality model", 0.65)
    if early:
        dof = _missing("degrees_of_freedom", "Degrees of freedom left", _LATER)
    elif mode == "task":
        if design is None:
            dof = _missing("degrees_of_freedom", "Degrees of freedom left", why)
        else:
            dof = _common.degrees_of_freedom(
                np.column_stack([design, _ops.spike_columns(keep)]))
    else:
        dof = _common.degrees_of_freedom(result.model.columns)
        if dof.value is not None:
            dof.value.update(dof=result.dof_left, share_left=result.dof_left / n,
                             rank=n - result.dof_left)
            dof.notes.append("as counted by the model of the preprocessing")
    if not early:
        _dof_level(base, dof, problem)
    add("dof", "Degrees of freedom", [dof])

    if mode == "task":
        if events is None:
            item = _missing("stimulus_timing", "Stimulus timing", "no events were given")
        else:
            item = _qtask.stimulus_timing(rows, s.tr, n, left_out=s.leave_out,
                                         reference=base.reference)
        add("timing", "Stimulus timing", [item])
        items = []
        for key, title, judge in (
                ("motion_with_stimulus", "Motion with stimulus",
                 lambda: _qtask.motion_with_stimulus(fd, params, regressors, keep)),
                ("volumes_lost", "Volumes lost per condition",
                 lambda: _qtask.volumes_lost(regressors, keep))):
            if early or regressors is None:
                items.append(_missing(key, title, _LATER if early else why))
            else:
                items.append(judge())
        if regressors is None:
            items.append(_missing("regressor_overlap", "Regressor overlap", why))
        else:
            try:
                items.append(_qtask.regressor_overlap(regressors, keep))
            except ValueError as exc:  # a regressor or a FIR bin of zeros: say which
                items.append(_missing("regressor_overlap", "Regressor overlap",
                                      str(problem or exc)))
        for key, title, item in zip(("motion_stimulus", "lost", "overlap"),
                                    ("Motion with stimulus", "Volumes lost", "Regressor overlap"),
                                    items):
            add(key, title, [item])
    else:
        _tick(progress, cancel, "quality global signal", 0.7)
        if early:
            found = [_missing("gcor", "GCOR: mean correlation of all voxel pairs", _LATER),
                     _missing("global_map", "Correlation of each voxel with the mean series",
                              _LATER)]
        else:
            columns = None
            if s.regress_motion:
                columns = _ops.motion_confounds(params, s.regress_motion)
            made = False
            try:  # too few volumes left for the drift and motion columns
                drift = _clean.build_model(n, s.tr, drift=1, motion=columns, leave_out=~keep)
                with _cleaning(result.series, drift, inside, "none", scratch,
                               _part(progress, 0.7, 0.8), cancel) as (cleaned, _record):
                    made = True
                    found = _convert(_common.global_signal, cleaned, inside, keep,
                                     progress=_part(progress, 0.8, 0.9), cancel=cancel)
                    del cleaned  # before its file goes
            except ValueError as exc:
                if made:  # not of the cleaning
                    raise
                found = [_missing("gcor", "GCOR: mean correlation of all voxel pairs", str(exc)),
                         _missing("global_map", "Correlation of each voxel with the mean series",
                                  str(exc))]
        add("global_signal", "Global signal", found)
        _tick(progress, cancel, "quality motion explained", 0.9)
        title = "Signal explained by the motion columns"
        if early:
            item = _missing("motion_explained", title, _LATER)
        elif base.labels is None:
            item = _missing("motion_explained", title, "there is no atlas")
        elif params is None:
            item = _missing("motion_explained", title, "there are no motion parameters")
        elif keep.sum() < 2:
            item = _missing("motion_explained", title, "fewer than 2 volumes are kept")
        else:
            regions = _rest.region_series(result.series, base.labels, _region_names(base), inside,
                                          keep)
            item = _common.motion_explained(regions.series, params, keep, names=regions.names,
                                            whole_brain=_global(base))
        add("motion_explained", "Motion explained", [item])

    record = _head("quality", base, task=mode == "task")
    record.update(_plain({
        "mode": mode,
        "blocks": {b.key: {"level": b.level, "items": {i.key: i.record() for i in b.items}}
                   for b in blocks},
    }))
    record["stage"] = _STAGES[0 if early else 1]
    record["preprocess"] = None
    if early:  # nothing of a preprocessing: what _head took from the stand-in settings
        record.update({"preprocess_settings": None, "slice_reference_s": None,
                       "censor_left_out": [], "tr": s.tr})
    else:
        record["preprocess"] = _output.settings_hash(result.record["settings"], {})
    record.update({"raw": _series_id(data), "labels": _array_id(base.labels),
                   "template_mask": _array_id(template), "motion_params": _array_id(params)})
    record["settings"] = settings.as_dict()
    record["task_settings"] = None if resolved is None else resolved.as_dict()
    record["events"] = None if events is None else [dict(r) for r in rows]
    record["header"] = None if header is None else _plain(header)
    record["protocol"] = None if protocol is None else _plain(protocol)
    _tick(progress, cancel, "quality done", 1.0)
    return QualityResult(blocks=blocks, record=record)
