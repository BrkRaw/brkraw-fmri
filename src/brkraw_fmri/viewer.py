"""brkraw viewer extension for fMRI: one "fMRI" tab with Preprocess, Paradigm, Average, GLM, Resting state, QC.

The viewer loads ``hook`` through the ``brkraw.viewer.hook`` entry point. The logic lives in
:class:`FmriController` (no Tk needed, driven by an ``app`` exposing ``viewer_api``); the Tk widgets
only read their variables, call the controller and show its results.

Rules kept here:
- Heavy computation runs in a worker thread (:meth:`FmriController.submit`); results are handed back
  through a queue and applied (layers, plots) on the Tk main thread by :meth:`FmriController.pump`.
- Layers are added through ``app.viewer_api.layers`` (fallback ``app.layers_api``); results are written
  with :mod:`brkraw_fmri.outputs` to ``viewer_api.output_base(subdir=<fmri.output_dir>)``.
- Only numpy, nibabel, tkinter and the standard library are used (plots are drawn on a Tk canvas).
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import queue
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import (Cancelled, clusters, epochs, glm, metrics, motion as motion_mod, niseg as niseg_mod, outputs,
               paradigm, preprocess, qc)

logger = logging.getLogger("brkraw_fmri.viewer")

__all__ = [
    "FmriController", "FmriViewerHook", "hook", "compute_glm", "compute_rest", "compute_qc",
    "compute_averages", "load_motion", "voxel_size_from_affine", "estimate_motion", "event_markers",
]

Row = Dict[str, Any]
TR_MSG = "enter the volume TR (s) first"
EVENTS_MSG = "Add events in Paradigm (task analysis only)"
REST_MSG = "Preprocess first (or choose Preprocessed data)"
DATA_KINDS = ("Raw", "Motion corrected", "Preprocessed", "Averaged")
MARKER_MODES = ("bands", "lines", "off")
NISEG_INPUTS = ("temporal mean", "underlay")
SEM_NAME = "Averaged SEM"
MC_NAME = "Motion corrected"
REPORT_MSG = "QC reports need matplotlib: pip install 'brkraw-fmri[report]'"
Result = Tuple[str, Optional[str], np.ndarray]  # (result name, label, 3D volume)


# --------------------------------------------------------------------------- pure computations
def voxel_size_from_affine(affine: np.ndarray) -> Tuple[float, float, float]:
    """Voxel sizes (mm) as the column norms of the affine."""
    a = np.asarray(affine, dtype=float)
    return tuple(float(v) for v in np.linalg.norm(a[:3, :3], axis=0))  # type: ignore[return-value]


def load_motion(path: Any) -> np.ndarray:
    """Read motion parameters from a ``.tsv``/``.txt`` (tx ty tz rx ry rz) or ``.par`` file.

    A ``.par`` file is taken as FSL MCFLIRT output (rx ry rz tx ty tz, radians) and reordered to
    the qc convention (tx, ty, tz in mm, rx, ry, rz in rad). A header line is skipped.
    """
    p = Path(path)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows: List[List[float]] = []
    for ln in lines:
        try:
            rows.append([float(v) for v in ln.replace(",", " ").split()])
        except ValueError:
            if rows:
                raise
            continue  # header
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise ValueError("motion file needs at least 6 numeric columns")
    arr = arr[:, :6]
    if p.suffix.lower() == ".par":
        arr = np.hstack([arr[:, 3:6], arr[:, 0:3]])
    return arr


_MOTION_COLS = ("tx", "ty", "tz", "rx", "ry", "rz")


def estimate_motion(data: np.ndarray, voxel_size: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Rigid-body realign a 4D series; returns ``(realigned, params (t, 6: tx ty tz rx ry rz))``."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 4:
        raise ValueError("data: got %dD, expected 4D" % data.ndim)
    mask = preprocess.intensity_mask(data)
    return motion_mod.realign(data, voxel_size=voxel_size, mask=mask)


def default_contrasts(conds: Sequence[str]) -> List[Dict[str, Any]]:
    """One contrast per condition: 1 on its column, 0 elsewhere."""
    return [{"name": c, "vector": [1.0 if k == c else 0.0 for k in conds]} for c in conds]


MAP_TITLES = {"t": "t", "z": "z", "beta": "beta", "se": "se", "p": "p", "-log10p": "-log10 p", "F": "F",
              "r2": "R\u00b2", "residual_sd": "residual SD"}


def _pick_cmap(cmaps: Sequence[str], prefer: Sequence[str]) -> str:
    """The first preferred colour map the viewer offers, else the first of its list."""
    for name in prefer:
        if name in cmaps:
            return name
    return str(cmaps[0]) if cmaps else prefer[-1]


def contrast_expression(con: Dict[str, Any], conds: Sequence[str]) -> str:
    """A contrast as an expression over the conditions: "event > baseline", "a > b", "2*a - b"."""
    vec = con["vector"]
    if isinstance(vec, str):
        try:
            vec = [float(v) for v in vec.replace(",", " ").split()]
        except ValueError:
            return str(con["name"])
    terms = [(float(w), str(c)) for w, c in zip(vec, conds) if float(w) != 0.0]
    if not terms:
        return str(con["name"])
    if len(terms) == 1 and terms[0][0] == 1.0:
        return "%s > baseline" % terms[0][1]
    if len(terms) == 2 and sorted(w for w, _c in terms) == [-1.0, 1.0]:
        pos = next(c for w, c in terms if w > 0)
        neg = next(c for w, c in terms if w < 0)
        return "%s > %s" % (pos, neg)
    out = ""
    for w, c in terms:
        mag = c if abs(w) == 1.0 else "%g*%s" % (abs(w), c)
        out += ("-" if w < 0 else "") + mag if not out else (" - " if w < 0 else " + ") + mag
    return out


def contrasts_text(cons: Sequence[Dict[str, Any]]) -> str:
    """Contrasts as the lines of the Contrasts box (``name: w1 w2 ...``)."""
    lines = []
    for c in cons:
        vec = c["vector"]
        if isinstance(vec, str):
            vec = [float(v) for v in vec.replace(",", " ").split()]
        lines.append("%s: %s" % (c["name"], " ".join("%g" % float(v) for v in vec)))
    return "\n".join(lines)


def _contrast_vectors(opts: Dict[str, Any], names: Sequence[str], conds: Sequence[str]
                      ) -> List[Tuple[str, np.ndarray]]:
    """Expand contrasts given over the conditions to vectors over all design columns."""
    given = opts.get("contrasts") or []
    if not given:
        given = [{"name": c, "vector": [1.0 if k == c else 0.0 for k in conds]} for c in conds]
    out = []
    for item in given:
        vec = item["vector"]
        if isinstance(vec, str):
            vec = [float(v) for v in vec.replace(",", " ").split()]
        if len(vec) != len(conds):
            raise ValueError("contrast %r: got %d values, expected %d (conditions: %s)"
                             % (item["name"], len(vec), len(conds), ", ".join(conds)))
        c = np.zeros(len(names))
        for cond, v in zip(conds, vec):
            c[list(names).index(cond)] = float(v)
        out.append((str(item["name"]), c))
    return out


def compute_glm(data: np.ndarray, tr: float, events: Sequence[Row], opts: Dict[str, Any]
                ) -> List[Result]:
    """GLM on 4D ``data``; one beta/t/z/p map per contrast.

    ``opts``: ``derivatives`` ("none", "time", "time+dispersion"), ``drift_cutoff`` (s), ``ar1``
    (bool), ``contrasts`` (list of {name, vector over the sorted conditions}; default one per
    condition), ``threshold`` (|z| below it, and voxels outside the mask, are NaN in the t and z maps).
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 4:
        raise ValueError("data: got %dD, expected 4D" % data.ndim)
    if not events:
        raise ValueError("events: got none, expected at least one row")
    der = {"none": (), "time": ("time",), "time+dispersion": ("time", "dispersion")}[
        str(opts.get("derivatives", "none"))]
    cutoff = float(opts.get("drift_cutoff", 128.0))
    ft = np.arange(data.shape[3]) * float(tr)
    X, names = glm.design_matrix(ft, events, derivatives=der, drift_cutoff=1.0 / cutoff)
    conds = sorted({str(r.get("trial_type", "n/a")) for r in events})
    mask = preprocess.intensity_mask(data)
    fit = glm.fit_glm_4d(data, mask, X, ar1=bool(opts.get("ar1", False)))
    thr = float(opts.get("threshold", 0.0) or 0.0)
    out: List[Result] = []
    for cname, c in _contrast_vectors(opts, names, conds):
        maps = glm.contrast_maps(fit, mask, c)
        for key in ("beta", "t", "z", "p"):
            vol = np.array(maps[key], dtype=np.float32 if thr > 0 and key in ("t", "z") else float)
            if thr > 0 and key in ("t", "z"):
                # NaN draws transparent in the viewer; 0 would be coloured
                vol[(np.abs(maps["z"]) < thr) | ~np.asarray(mask, dtype=bool)] = np.nan
            out.append((key, cname, vol))
    return out


def compute_rest(data: np.ndarray, tr: float, voxel_size: Sequence[float], opts: Dict[str, Any],
                 motion: Optional[np.ndarray] = None,
                 seed_ts: Optional[np.ndarray] = None) -> Tuple[List[Result], List[dict]]:
    """Resting-state preprocessing then metrics; returns (maps, pipeline record).

    ``opts``: ``discard`` N, ``detrend`` order (0 = off), ``nuisance`` 0/6/12/24, ``global_signal``,
    ``bandpass`` (bool) with ``low``/``high``, ``smooth`` FWHM mm (0 = off), ``mask`` (bool),
    ``metrics`` (names from alff, falff, reho, fc_strength, seed_fc), ``reho_neighbours`` (7/19/27),
    ``seed`` : "crosshair" with ``seed_xyz``, or a series passed as ``seed_ts`` (already discarded
    for ROI and label seeds).
    """
    data = np.array(data, dtype=float)
    if data.ndim != 4:
        raise ValueError("data: got %dD, expected 4D" % data.ndim)
    raw_mask = preprocess.intensity_mask(data) if opts.get("mask", True) else np.ones(data.shape[:3], bool)
    steps: List[dict] = []
    n = int(opts.get("discard", 0) or 0)
    if n > 0:
        steps.append({"name": "discard", "n": n})
    if int(opts.get("detrend", 0) or 0) > 0:
        steps.append({"name": "detrend", "order": int(opts["detrend"])})
    model = int(opts.get("nuisance", 0) or 0)
    if model or opts.get("global_signal"):
        steps.append({"name": "regress", "motion": model or None,
                      "global": bool(opts.get("global_signal"))})
    if opts.get("bandpass"):
        steps.append({"name": "bandpass", "low": float(opts.get("low", 0.01)),
                      "high": float(opts.get("high", 0.1))})
    if float(opts.get("smooth", 0) or 0) > 0:
        steps.append({"name": "smooth", "fwhm_mm": float(opts["smooth"])})
    proc, record = preprocess.run_pipeline(data, tr, steps, voxel_size=voxel_size, mask=raw_mask,
                                           motion=motion)
    wanted = list(opts.get("metrics") or [])
    maps: List[Result] = []
    lo, hi = float(opts.get("low", 0.01)), float(opts.get("high", 0.1))
    for name in wanted:
        if name == "alff":
            maps.append(("alff", None, metrics.alff(proc, tr, lo, hi, raw_mask)))
        elif name == "falff":
            maps.append(("falff", None, metrics.falff(proc, tr, lo, hi, raw_mask)))
        elif name == "reho":
            k = int(opts.get("reho_neighbours", 27))
            maps.append(("reho", "n%d" % k, metrics.reho(proc, raw_mask, k)))
        elif name == "fc_strength":
            maps.append(("fcstrength", None, metrics.fc_strength(proc, raw_mask)))
        elif name == "seed_fc":
            if opts.get("seed", "crosshair") == "crosshair" and seed_ts is None:
                x, y, z = (int(v) for v in opts["seed_xyz"])
                seed = proc[x, y, z, :]
            elif seed_ts is None:
                raise ValueError("seed: got no time series")
            else:
                seed = np.asarray(seed_ts, dtype=float)
            maps.append(("seedfc", str(opts.get("seed_label") or opts.get("seed", "crosshair")),
                         metrics.seed_correlation(proc, seed, raw_mask)))
        else:
            raise ValueError("metrics: got %r, expected alff, falff, reho, fc_strength or seed_fc" % name)
    if not maps:
        raise ValueError("metrics: got none, expected at least one")
    return maps, record


def compute_qc(data: np.ndarray, motion: Optional[np.ndarray], opts: Dict[str, Any]) -> dict:
    """QC numbers: FD (if motion), DVARS, spikes, tSNR/mean/std maps, carpet matrix and summary."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 4:
        raise ValueError("data: got %dD, expected 4D" % data.ndim)
    user = opts.get("mask_array")
    mask = np.asarray(user, dtype=bool) if user is not None else preprocess.intensity_mask(data)
    radius = float(opts.get("radius_mm", 5.0))
    fd_thr = float(opts.get("fd_thr", 0.5))
    dv_thr = float(opts.get("dvars_thr", 1.5))
    dv = qc.dvars(data, mask)
    fd = qc.framewise_displacement(motion, radius) if motion is not None else None
    if fd is not None and fd.shape[0] != data.shape[3]:
        raise ValueError("motion: got %d rows, expected %d volumes" % (fd.shape[0], data.shape[3]))
    flags = qc.spikes(fd if fd is not None else np.zeros_like(dv), dv, fd_thr, dv_thr)
    summary = qc.qc_summary(data, mask, motion, radius_mm=radius, fd_thr=fd_thr, dvars_thr=dv_thr)
    maps = [("tsnr", None, qc.tsnr(data, mask)), ("mean", None, qc.temporal_mean(data)),
            ("std", None, qc.temporal_std(data))]
    if user is not None:  # layers are NaN outside the chosen mask
        maps = [(n, lb, np.where(mask, np.asarray(v, dtype=float), np.nan)) for n, lb, v in maps]
    return {
        "motion": motion, "fd": fd, "dvars": dv, "spikes": np.flatnonzero(flags).tolist(), "summary": summary,
        "carpet": qc.carpet(data, mask),
        "maps": maps, "mask": mask,
    }


def compute_averages(ts: np.ndarray, events: Sequence[Row], tr: float, opts: Dict[str, Any]
                     ) -> Dict[str, Dict[str, Any]]:
    """Per-condition epoch (``mode`` "epoch") or block (``mode`` "block") averages of ``ts`` (t,)."""
    ts = np.asarray(ts, dtype=float)
    if not events:
        raise ValueError("events: got none, expected at least one row")
    kw: Dict[str, Any] = {"pre": float(opts.get("pre", 2.0))}
    if opts.get("mode", "epoch") == "block":
        kw.update(block_duration=float(opts.get("block_duration", 10.0)),
                  recovery=float(opts.get("recovery", 10.0)))
    else:
        kw["post"] = float(opts.get("post", 20.0))
    return epochs.condition_averages(ts, events, tr, **kw)



_COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")


def _rgb(colour: Any) -> Tuple[int, int, int]:
    """(r, g, b) 0..255 from a "#rrggbb" string or a 3-sequence."""
    if isinstance(colour, str):
        c = colour.lstrip("#")
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    return tuple(int(v) for v in list(colour)[:3])  # type: ignore[return-value]


def _cluster_colours(table: Sequence[Dict[str, Any]]) -> List[Tuple[int, int, int]]:
    """Distinct colours: positive clusters red to yellow, negative blue to cyan."""
    out: List[Tuple[int, int, int]] = []
    count = {1: 0, -1: 0}
    total = {s: sum(1 for r in table if r["sign"] == s) for s in (1, -1)}
    for row in table:
        sign = 1 if row["sign"] > 0 else -1
        f = count[sign] / max(1, total[sign] - 1) if total[sign] > 1 else 0.0
        count[sign] += 1
        if sign > 0:
            out.append((255, int(round(40 + 180 * f)), 0))
        else:
            out.append((int(round(40 + 40 * f)), int(round(80 + 140 * f)), 255))
    return out

# --------------------------------------------------------------------------- controller
def check_events_in_run(events: Sequence[Row], n_volumes: int, tr: float) -> None:
    """Refuse an event outside the run (this also leaves no condition without an event inside)."""
    total = float(n_volumes) * float(tr)
    for r in events:
        onset = float(r["onset"])
        if onset < 0 or onset >= total:
            raise ValueError("onset %g s is outside the run (%d volumes x %g s = %g s)"
                             % (onset, n_volumes, tr, total))


HRF_DOUBLE_GAMMA = "double-gamma"
HRF_BLOCK = "block (boxcar, no HRF)"
HRF_CHOICES = (HRF_DOUBLE_GAMMA, HRF_BLOCK)
DEFAULT_CMAPS = ("gray", "hot", "red", "green", "blue")
GREY = "#6b6b6b"


def _safe_int(text: str) -> Optional[int]:
    try:
        return int(float(text.strip()))
    except ValueError:
        return None


def hrf_option(label: Any) -> str:
    """Internal hrf_model option ("none" for block, else "double-gamma") of a drop-down entry."""
    return "none" if str(label) in (HRF_BLOCK, "none", "boxcar") else "double-gamma"


MAP_TABLE_HEAD = ("Show", "Map", "Colour map", "Min", "Max", "Auto", "Sym")


def map_table_header(table: Any, pad: Dict[str, int], **font: Any) -> None:
    """The header row shared by the GLM Maps table and the Resting state Results table."""
    from tkinter import ttk
    for c_, title in enumerate(MAP_TABLE_HEAD):
        ttk.Label(table, text=title, **font).grid(row=0, column=c_, sticky="w" if c_ == 1 else "", **pad)


def map_table_row(table: Any, r_: int, label: str, cmaps: Any, handlers: Dict[str, Any],
                  pad: Dict[str, int], combo_w: int, ent_w: int, tip: Optional[Any] = None) -> Dict[str, Any]:
    """One row of a per-layer style table (Show | Map | Colour map | Min | Max | Auto | Sym), used by
    both the GLM Maps table and the Resting state Results table. `handlers` holds show, cmap, range,
    auto and sym callables; the returned dict has the Tk variables and the name label ("name")."""
    import tkinter as tk
    from tkinter import ttk
    rv: Dict[str, Any] = {"show": tk.BooleanVar(value=False), "cmap": tk.StringVar(value=""),
                          "vmin": tk.StringVar(value=""), "vmax": tk.StringVar(value=""),
                          "auto": tk.BooleanVar(value=True)}
    ttk.Checkbutton(table, variable=rv["show"], command=handlers["show"]).grid(row=r_, column=0, **pad)
    lab = ttk.Label(table, text=label)
    lab.grid(row=r_, column=1, sticky="w", **pad)
    rv["name"] = lab
    if tip is not None:
        tip(lab, label if isinstance(label, str) else "")
    cb = ttk.Combobox(table, textvariable=rv["cmap"], values=cmaps, width=combo_w, state="readonly")
    cb.grid(row=r_, column=2, **pad)
    rv["cmap_box"] = cb
    for col_, name_ in ((3, "vmin"), (4, "vmax")):
        e_ = ttk.Entry(table, textvariable=rv[name_], width=ent_w)
        e_.grid(row=r_, column=col_, **pad)
        e_.bind("<Return>", lambda e: handlers["range"]())
        e_.bind("<FocusOut>", lambda e: handlers["range"]())
        rv[name_ + "_entry"] = e_
    ttk.Checkbutton(table, variable=rv["auto"], command=handlers["auto"]).grid(row=r_, column=5, **pad)
    ttk.Button(table, text="Sym", width=5, command=handlers["sym"]).grid(row=r_, column=6, **pad)
    return rv



def layer_cmaps(app: Any = None) -> Tuple[str, ...]:
    """Colour maps of the viewer's layers (LAYER_CMAPS); the default list when it does not expose them."""
    for src in (app, getattr(app, "viewer_api", None)):
        found = getattr(src, "LAYER_CMAPS", None)
        if found:
            return tuple(str(c) for c in found)
    try:
        from brkraw_viewer.app.controller.viewer import ViewerController

        return tuple(str(c) for c in ViewerController.LAYER_CMAPS)
    except Exception:  # noqa: BLE001 - viewer without the constant
        return DEFAULT_CMAPS


def cutoff_other_unit(value: float, unit: str) -> str:
    """The cutoff in its other unit: ``128 s = 0.0078 Hz`` (s to Hz) or ``0.0078 Hz = 128 s``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not v > 0 or v != v or v == float("inf"):
        return ""
    if str(unit) == "Hz":
        return "%.2g Hz = %.3g s" % (v, 1.0 / v)
    return "%g s = %.2g Hz" % (v, 1.0 / v)


def event_cycles(events: Sequence[Row], run_end: Optional[float] = None) -> Dict[str, float]:
    """Cycle (s) of each condition: median gap between its consecutive onsets; a single onset
    gives onset-to-run-end (left out when the run length is unknown)."""
    onsets: Dict[str, List[float]] = {}
    for r in events:
        onsets.setdefault(str(r.get("trial_type", "n/a")), []).append(float(r["onset"]))
    out: Dict[str, float] = {}
    for cond, vals in onsets.items():
        vals.sort()
        if len(vals) >= 2:
            out[cond] = float(np.median(np.diff(vals)))
        elif run_end is not None and run_end > vals[0]:
            out[cond] = float(run_end) - vals[0]
    return out


def highpass_warning(cutoff_s: Optional[float], cycles: Dict[str, float]) -> Optional[str]:
    """Warning when a high-pass cutoff period is shorter than twice the longest task cycle."""
    if not cutoff_s or not cycles:
        return None
    longest = max(cycles.values())
    if longest > 0 and cutoff_s < 2.0 * longest:
        return ("cutoff %g s may remove the task signal (cycle %g s); use >= %g s"
                % (cutoff_s, longest, 2.0 * longest))
    return None


MASK_AUTO = "auto (intensity)"
MASK_FILE = "file..."
LABELS_NONE = "none"
SEED_CROSSHAIR = "crosshair voxel"
SEED_LABEL = "label (ROI)"
MISSING = "(missing)"


# ---- file cache of Preprocessed / Averaged data (int16 .npy with linear scaling)
CACHE_NAME = "fmri"
CACHE_VERSION = 1


def int16_encode(data: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """(stored int16, slope, inter): value = stored * slope + inter; NaN is stored as -32768."""
    x = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(x)
    if finite.any():
        lo, hi = float(x[finite].min()), float(x[finite].max())
    else:
        lo = hi = 0.0
    slope = (hi - lo) / 65534.0 if hi > lo else 1.0
    slope = float(np.float32(slope))  # the NIfTI header holds float32: encode with what is stored
    if slope <= 0.0:
        slope = 1.0
    inter = float(np.float32(lo + 32767.0 * slope))
    stored = np.full(x.shape, -32768, dtype=np.int16)
    q = np.rint((x[finite] - inter) / slope)
    stored[finite] = np.clip(q, -32767, 32767).astype(np.int16)
    return stored, slope, inter


def int16_decode(stored: np.ndarray, slope: float, inter: float) -> np.ndarray:
    """float32 values back from :func:`int16_encode`; -32768 becomes NaN."""
    s = np.asarray(stored)
    out = s.astype(np.float64) * float(slope) + float(inter)
    out[s == -32768] = np.nan
    return out.astype(np.float32)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError("not JSON serialisable: %s" % type(obj).__name__)


def params_hash(params: Any, n: int = 12) -> str:
    """Short stable hash of step parameters (and TR): the cache key part that changes with them."""
    import hashlib
    import json

    text = json.dumps(params, sort_keys=True, default=_jsonable)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def event_markers(events: Sequence[Row], mode: str = "bands", shift: float = 0.0,
                  with_line: bool = False) -> List[Dict[str, Any]]:
    """Marker dicts for ``plots.show(markers=...)``: a band per event from onset to onset + duration
    (``bands``), a dashed line at each onset (``lines``), nothing (``off``). ``shift`` (s) moves onsets
    earlier (discarded volumes); ``with_line`` adds the onset line next to a band (averaged plots)."""
    if mode not in MARKER_MODES:
        raise ValueError("markers: got %r, expected one of %s" % (mode, ", ".join(MARKER_MODES)))
    out: List[Dict[str, Any]] = []
    if mode == "off":
        return out
    for r in events:
        start = float(r["onset"]) - float(shift)
        dur = float(r.get("duration") or 0.0)
        label = str(r.get("trial_type", "n/a"))
        if max(start, start + dur) < 0:
            continue  # inside the discarded volumes
        if mode == "bands" and dur > 0:
            out.append({"start": start, "end": start + dur, "label": label})
            if with_line:
                out.append({"start": start, "end": None, "label": label})
        else:
            out.append({"start": start, "end": None, "label": label})
    return out


class Working(NamedTuple):
    """One description of the working data, taken once: every curve is computed from it."""

    name: str  # Raw / Motion corrected / Preprocessed / Averaged
    data: np.ndarray  # (x, y, z, t)
    affine: np.ndarray
    time: Optional[np.ndarray]  # s per frame (peri-event, from -pre, for Averaged); None without a TR
    events: List[Row]  # in that time
    unit: str
    averaged: Optional[Dict[str, Any]]  # the average, when ``name`` is Averaged
    series: Optional[np.ndarray]  # the series that average was made from (None: not held any more)


def region_curve(data: np.ndarray, mask: np.ndarray, what: str) -> np.ndarray:
    """Mean per frame of the voxels of ``mask``; NaN voxels are left out, an error when none is left."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != tuple(np.shape(data)[:3]):
        raise ValueError("%s: grid %s differs from the data %s" % (what, mask.shape, np.shape(data)[:3]))
    if not mask.any():
        raise ValueError("%s: got no voxels" % what)
    vals = np.asarray(data[mask], dtype=float)  # (voxels, frames)
    finite = np.isfinite(vals)
    if not finite.any():
        raise ValueError("%s: got no voxels with data (every voxel is NaN here)" % what)
    count = finite.sum(axis=0)
    total = np.where(finite, vals, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _accepted_kwargs(fn: Callable[..., Any]) -> Optional[set]:
    """Keyword names ``fn`` takes; None when it takes any (**kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return set()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return set(params)


CURVE_WINDOW = "fmri-curve"  # the viewer's plot window of this tab's curves


class FmriController:
    """Everything the tab does, independent of Tk (``app`` supplies ``viewer_api``)."""

    def __init__(self, app: Any, confirm: Optional[Callable[[str], bool]] = None,
                 on_change: Optional[Callable[[str], None]] = None) -> None:
        self.app = app
        self.confirm = confirm or (lambda msg: False)
        self.on_change = on_change or (lambda what: None)
        self.events: List[Row] = []
        self.tr: Optional[float] = None  # entered by the user; never filled automatically
        self.file_tr: Optional[float] = None
        self.motion: Optional[np.ndarray] = None
        self.estimated_motion: Optional[np.ndarray] = None  # from "Motion correction" runs
        self.results: List[Result] = []
        self.layer_ids: List[str] = []
        self.average: Dict[str, Dict[str, Any]] = {}
        self.qc_result: Optional[dict] = None
        self.status = ""
        self.average_title = ""
        self.cluster_table: List[dict] = []
        self.cluster_layer: Optional[str] = None
        self.cluster_labels: Optional[np.ndarray] = None
        self.window: Dict[str, Any] = {}
        # working data: Raw (the scan) -> Preprocessed -> Averaged
        self.data_kind = "Raw"
        self.preprocessed: Optional[np.ndarray] = None
        self.averaged: Optional[Dict[str, Any]] = None
        self.discarded = 0
        self.mc_discarded = 0  # volumes discarded from the Motion corrected series
        self.glm_working: Optional[Working] = None  # the data, time and events of the last GLM
        self._generation = 0  # bumped when another image or scan is chosen: late results are dropped
        self._curve_plot = False  # a curve plot of this tab is open in the viewer
        self.preproc_motion: Optional[np.ndarray] = None
        self._pp_key: Optional[str] = None  # cache key of the Preprocessed data in memory
        self.motion_corrected: Optional[np.ndarray] = None  # Preprocess: the series right after motion correction
        self._mc_key: Optional[str] = None
        self.sem_shown = False  # Data shows the SEM image of the Averaged data
        self.glm_kind: Optional[str] = None  # the data the last GLM ran on
        self.inputs: Dict[str, str] = {}  # per action: the data it runs on (empty = default)
        self.marker_mode = "bands"  # paradigm markers on plots sent to the viewer: bands | lines | off
        self.niseg_layer: Optional[str] = None  # the label layer of the last brain mask
        self.niseg_record: Optional[Dict[str, Any]] = None
        self.cluster_extent: Optional[Dict[str, Any]] = None  # last auto min size (k, fwhm_vox, n_sim ...)
        self.cluster_info: Dict[str, Any] = {}  # contrast, threshold, k of the last Find clusters
        self.extent_text = ""
        # long actions
        self.running: Optional[str] = None
        self.progress: Tuple[str, float] = ("", 0.0)
        self._cancel: Optional[threading.Event] = None
        # GLM state
        self.glm_result: Any = None
        self.glm_maps: Dict[str, np.ndarray] = {}
        self.glm_mask: Optional[np.ndarray] = None
        self.glm_model: List[str] = []
        self.glm_events_used: List[Row] = []
        self.glm_tr = 1.0
        self.glm_contrasts: List[str] = []
        self.glm_contrasts_used: List[Dict[str, Any]] = []
        self.cluster_selected: Optional[int] = None
        self.glm_names: List[str] = []
        self._map_threshold = 0.0
        self.map_styles: Dict[str, Dict[str, Any]] = {}  # per GLM map key: cmap, auto, vmin, vmax
        self.glm_labels: Dict[str, str] = {}  # contrast name -> its expression ("event > baseline")
        self.block_name = "event"  # condition name of the Average sub-tab's single block
        self._map_cmap = "hot"  # the shared style of update_layers without per_layer
        self.range_auto = True
        self.range_window: Optional[Tuple[float, float]] = None
        self.map_layers: Dict[str, str] = {}
        self.rest_results: Dict[str, Result] = {}
        self.rest_layers: Dict[str, str] = {}  # metric key -> layer id of its "RS ..." overlay
        self.rest_style: Dict[str, Dict[str, Any]] = {}  # metric key -> show, cmap, vmin, vmax, auto, sym
        self.rest_masks: Dict[str, Optional[np.ndarray]] = {}  # metric key -> mask it was restricted to
        self.rest_names: Dict[str, str] = {}  # metric key -> layer name
        self.rest_visible: Optional[str] = None  # the metric whose result is the visible one
        self.qc_layers: Dict[str, str] = {}  # QC map key -> layer id of its "QC ..." overlay
        self.qc_style: Dict[str, Dict[str, Any]] = {}  # QC map key -> show, cmap, vmin, vmax, auto, sym
        self.qc_visible: Optional[str] = None  # the QC map that is the shown one
        self.qc_mask_name = ""
        self.fc_result: Optional[Dict[str, Any]] = None
        self.derived_layer: Optional[str] = None
        self.layer_tags: Dict[str, Any] = {}
        self.pipeline_record: List[dict] = []
        self._affine: Optional[np.ndarray] = None
        self._series: Optional[Tuple[Any, np.ndarray, np.ndarray]] = None  # (key, data, affine)
        self.nifti_path: Optional[Path] = None
        self.mask_path: Optional[Path] = None
        self._mask: Optional[np.ndarray] = None
        self.label_path: Optional[Path] = None
        self._labels: Optional[np.ndarray] = None
        # Mask / Labels choices: None (auto / none), ("layer", id, name) or ("file", name)
        self.mask_sel: Optional[Tuple[Any, ...]] = None
        self.mask_value: Optional[int] = None
        self.labels_sel: Optional[Tuple[Any, ...]] = None
        self._layer_unsubs: List[Callable[[], None]] = []
        self._queue: "queue.Queue[Tuple[Callable, tuple]]" = queue.Queue()
        self._threads: List[threading.Thread] = []
        self._tokens: List[int] = []
        self.compute_threads: List[int] = []  # thread idents that ran compute jobs (for tests)

    # ---- viewer access (main thread)
    @property
    def api(self) -> Any:
        api = getattr(self.app, "viewer_api", None)
        if api is None:
            raise RuntimeError("viewer_api: got none, expected a viewer with viewer_api 1.0")
        return api

    @property
    def layers(self) -> Any:
        api = getattr(self.app, "viewer_api", None)
        layers = getattr(api, "layers", None) if api is not None else None
        return layers if layers is not None else self.app.layers_api

    # ---- data source
    @property
    def external(self) -> bool:
        """True while the viewer shows an external image (saving is disabled)."""
        try:
            return bool(getattr(self.api, "external_mode", False))
        except Exception:  # noqa: BLE001 - no viewer api
            return False

    def load_nifti(self, path: Any) -> float:
        """Show a 4D NIfTI file in the Viewer tab (external image mode); returns the file's TR (0 when it has none); the TR entry is not touched."""
        import nibabel as nib

        api = self.api
        if not callable(getattr(api, "open_external", None)):
            raise RuntimeError("viewer: this brkraw-viewer is too old for NIfTI files "
                               "(needs viewer_api.open_external); update brkraw-viewer")
        img = nib.load(str(path))
        if len(img.shape) != 4:
            raise ValueError("nifti: got %dD, expected a 4D file" % len(img.shape))
        data = np.asarray(img.dataobj, dtype=float)
        affine = np.asarray(img.affine, dtype=float)
        zooms = img.header.get_zooms()
        tr = float(zooms[3]) if len(zooms) > 3 else 0.0
        api.open_external(data, affine, name=Path(str(path)).name, tr=tr if tr > 0 else None)
        self.nifti_path = Path(str(path))
        self._affine = None
        self._mask = None
        self._labels = None
        self.mask_path = None
        self.label_path = None
        self.mask_sel = None
        self.labels_sel = None
        self.results = []
        self.layer_ids = []
        self.reset_working()
        self.file_tr = tr if tr > 0 else None
        self.on_change("source")
        self.on_change("header_tr")
        return tr

    def _load_3d(self, path: Any, what: str) -> np.ndarray:
        import nibabel as nib

        data, affine = self.layers.get_image(copy=False)
        img = nib.load(str(path))
        if len(img.shape) != 3:
            raise ValueError("%s: got %dD, expected a 3D file" % (what, len(img.shape)))
        if (tuple(img.shape) != tuple(np.shape(data)[:3])
                or not np.allclose(img.affine, np.asarray(affine, dtype=float), atol=1e-4)):
            raise ValueError("%s: grid differs from the shown image, expected the same shape and affine" % what)
        return np.asarray(img.dataobj, dtype=float)

    def load_mask(self, path: Any) -> None:
        self._mask = self._load_3d(path, "mask") != 0
        self.mask_path = Path(str(path))
        self.mask_sel = ("file", self.mask_path.name)
        self.on_change("source")

    def load_labels(self, path: Any) -> None:
        self._labels = np.rint(self._load_3d(path, "labels")).astype(int)
        self.label_path = Path(str(path))
        self.labels_sel = ("file", self.label_path.name)
        self.on_change("source")

    # ---- mask and labels from viewer label layers
    def mask_choices(self) -> List[str]:
        """Entries of the Mask drop-down: auto, every label layer, the loaded file, file..."""
        out = [MASK_AUTO] + [name for _i, name in self.label_layers()]
        if self.mask_path is not None:
            out.append("file: %s" % self.mask_path.name)
        out.append(MASK_FILE)
        return out

    def labels_choices(self) -> List[str]:
        out = [LABELS_NONE] + [name for _i, name in self.label_layers()]
        if self.label_path is not None:
            out.append("file: %s" % self.label_path.name)
        out.append(MASK_FILE)
        return out

    def _selection_text(self, sel: Optional[Tuple[Any, ...]], default: str) -> str:
        if sel is None:
            return default
        if sel[0] == "file":
            return "file: %s" % sel[1]
        if sel[1] not in {i for i, _n in self.label_layers()}:
            return MISSING
        return str(sel[2])

    def mask_text(self) -> str:
        return self._selection_text(self.mask_sel, MASK_AUTO)

    def labels_text(self) -> str:
        return self._selection_text(self.labels_sel, LABELS_NONE)

    def _choose(self, text: str, what: str) -> Optional[Tuple[Any, ...]]:
        default = MASK_AUTO if what == "mask" else LABELS_NONE
        path = self.mask_path if what == "mask" else self.label_path
        if text in (default, ""):
            return None
        if path is not None and text == "file: %s" % path.name:
            return ("file", path.name)
        for lid, name in self.label_layers():
            if name == text:
                return ("layer", lid, name)
        cur = self.mask_sel if what == "mask" else self.labels_sel
        if cur is not None and text == self._selection_text(cur, default):
            return cur  # the (missing) layer stays chosen
        raise ValueError("%s: got %r, expected %s, a label layer or a file" % (what, text, default))

    def set_mask(self, text: str, value: Optional[int] = None) -> None:
        """Choose the mask by its drop-down entry (a layer name, ``auto (intensity)`` or ``file: ...``)."""
        self.mask_sel = self._choose(text, "mask")
        self.mask_value = value
        self.on_change("source")

    def set_labels(self, text: str) -> None:
        self.labels_sel = self._choose(text, "labels")
        self.on_change("source")

    def layer_array(self, sel: Tuple[Any, ...], what: str, shape: Sequence[int]) -> np.ndarray:
        """Current content of the chosen label layer (integers), refused when gone or on another grid."""
        if sel[1] not in {i for i, _n in self.label_layers()}:
            raise ValueError("%s layer %s no longer exists" % (what, sel[2]))
        arr = np.rint(np.asarray(self.layers.get_overlay_array(sel[1]), dtype=float)).astype(int)
        if arr.shape != tuple(shape)[:3]:
            raise ValueError("%s layer %s: grid %s differs from the data %s, expected the same shape"
                             % (what, sel[2], arr.shape, tuple(shape)[:3]))
        return arr

    def user_mask(self, shape: Sequence[int]) -> Optional[np.ndarray]:
        """The chosen layer mask (read now) or the loaded file mask; None for the automatic mask."""
        sel = self.mask_sel
        if sel is None:
            return None
        if sel[0] == "file":
            if self._mask is not None and self._mask.shape == tuple(shape)[:3]:
                return np.asarray(self._mask, dtype=bool)
            return None
        arr = self.layer_array(sel, "mask", shape)
        m = (arr == int(self.mask_value)) if self.mask_value is not None else (arr != 0)
        if not m.any():
            raise ValueError("mask layer %s: got no voxels%s" % (
                sel[2], "" if self.mask_value is None else " with label %d" % int(self.mask_value)))
        return m

    def current_labels(self, shape: Sequence[int]) -> Optional[np.ndarray]:
        """Integer label volume of the loaded labels file (None when Labels is none or a layer)."""
        if self.labels_sel is not None and self.labels_sel[0] == "file":
            return self._labels
        return None

    def _ijk(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self.api.view.crosshair)  # type: ignore[return-value]

    def _series_key(self) -> Any:
        api = self.api
        if self.external:
            return ("external", getattr(api, "scan_id", None))
        return (getattr(api, "scan_id", None), getattr(api, "reco_id", None))

    _own_show = False

    def _another_image(self) -> None:
        """Another image or scan is shown: results still running are dropped, the curve plot is closed."""
        self._generation += 1
        self._close_curve_plot()

    def _close_curve_plot(self) -> None:
        if not self._curve_plot:
            return
        self._curve_plot = False
        plots = getattr(getattr(self.app, "viewer_api", None), "plots", None)
        close = getattr(plots, "close", None)
        if callable(close):
            close(CURVE_WINDOW)

    def reset_working(self) -> None:
        """Forget Preprocessed / Averaged data and layers of the previous image (back to Raw)."""
        self._another_image()
        self.preprocessed = None
        self.averaged = None
        self.discarded = 0
        self.mc_discarded = 0
        self.glm_working = None
        self.average, self.average_title, self.window = {}, "", {}
        self.preproc_motion = None
        self._pp_key = None
        self.motion_corrected = None
        self._mc_key = None
        self.sem_shown = False
        self.cluster_extent, self.extent_text = None, ""
        self.data_kind = "Raw"
        self.inputs = {}
        self.remove_tab_layers()
        # results belong to one image: no cache across scans (saved files stay on disk)
        had = bool(self.results or self.rest_results or self.glm_maps)
        self.results = []
        self.rest_results = {}
        self.rest_style, self.rest_names, self.rest_visible = {}, {}, None
        self.rest_masks, self.fc_result = {}, None
        self.glm_result, self.glm_mask, self.glm_maps = None, None, {}
        self.glm_contrasts, self.glm_names, self.glm_model = [], [], []
        self.map_styles, self.glm_labels = {}, {}
        self.cluster_table, self.cluster_labels, self.cluster_info = [], None, {}
        self.qc_result = None
        self.qc_style, self.qc_visible = {}, None
        self.pipeline_record = []
        self.on_change("data")
        if had:
            self.set_status("another image: Preprocessed/Averaged data and results discarded, Data is Raw")

    # ---- file cache (Preprocessed / Averaged of each scan; int16 .npy + .json in brkraw's cache folder)
    def cache_available(self) -> bool:
        return self._data_id() is not None

    def _dataset_id(self) -> str:
        """Text that names the opened dataset (its path), or "" when the viewer does not tell."""
        api = self.api
        path = getattr(api, "dataset_path", None)
        if path is None:
            obj: Any = api
            for attr in ("_ctl", "state", "dataset", "path"):
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            path = obj
        return str(path) if path is not None else ""

    def _data_id(self) -> Optional[str]:
        """First 12 hex of sha256 over the identity of the shown scan/reco; None when it cannot be told."""
        try:
            api = self.api
            ident = None
            fn = getattr(api, "scan_identity", None)
            if callable(fn):
                ident = fn()
            if not isinstance(ident, dict):
                ident = None
            if self.external or (ident and ident.get("external")):
                path = (ident or {}).get("path") or self.nifti_path
                if not path:
                    return None
                return params_hash({"external": str(path)})
            if ident:
                scan, reco = ident.get("scan_id"), ident.get("reco_id")
                if ident.get("study_uid") and ident.get("visu_uid"):
                    return params_hash({"study_uid": ident["study_uid"], "visu_uid": ident["visu_uid"],
                                        "scan_id": scan, "reco_id": reco})
                ds = ident.get("dataset_path") or self._dataset_id()
            else:
                scan, reco = getattr(api, "scan_id", None), getattr(api, "reco_id", None)
                ds = self._dataset_id()
            if not ds:
                return None
            return params_hash({"dataset_path": str(ds), "scan_id": scan, "reco_id": reco})
        except Exception as exc:  # noqa: BLE001 - never break the tab for the cache
            logging.getLogger(__name__).warning("fmri cache identity: %s", exc)
            return None

    def scan_cache_folder(self) -> Optional[Path]:
        """``brkraw.core.config.cache_dir() / "fmri"``; None without a scan identity or when brkraw fails."""
        if self._data_id() is None:
            return None
        try:
            from brkraw.core import config as bconfig

            return Path(bconfig.cache_dir()) / CACHE_NAME
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("fmri cache folder: %s", exc)
            return None

    def _mask_key(self) -> Any:
        return [list(self.mask_sel) if self.mask_sel else None, self.mask_value,
                str(self.mask_path) if self.mask_path else None]

    @staticmethod
    def _proc_key(kind: str, record: Any) -> str:
        return {"preprocessed": "pp-", "mc": "mc-"}.get(kind, "avg-") + params_hash(record, 8)

    def cache_files(self, kind: str, folder: Optional[Path] = None) -> List[Path]:
        """Cached .npy files of ``kind`` ("preprocessed" / "averaged") of the shown scan, newest first."""
        folder = folder if folder is not None else self.scan_cache_folder()
        did = self._data_id()
        if folder is None or did is None or not folder.is_dir():
            return []
        tag = {"preprocessed": "pp-", "mc": "mc-"}.get(kind, "avg-")
        files = []
        for js in folder.glob("%s_*.json" % did):
            npy = js.with_suffix(".npy")
            if js.stem[len(did) + 1:].startswith(tag) and npy.is_file():
                files.append(npy)
        return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)

    @staticmethod
    def _cache_paths(folder: Path, did: str, proc: str) -> Tuple[Path, Path]:
        return folder / ("%s_%s.npy" % (did, proc)), folder / ("%s_%s.json" % (did, proc))

    @staticmethod
    def _cache_write(folder: Path, did: str, proc: str, data: np.ndarray, affine: Any, tr: float,
                     meta: Dict[str, Any]) -> None:
        import json
        import os
        import time

        folder.mkdir(parents=True, exist_ok=True)
        npy, js = FmriController._cache_paths(folder, did, proc)
        arr = np.asarray(data)
        stored, slope, inter = int16_encode(arr)
        tmp = npy.with_name(npy.name + ".part")
        try:
            with open(tmp, "wb") as fh:
                np.save(fh, np.ascontiguousarray(stored))
            os.replace(tmp, npy)
        finally:
            if tmp.exists():
                tmp.unlink()
        try:
            from . import __version__ as ver
        except Exception:  # noqa: BLE001
            ver = None
        doc = dict(meta, version=CACHE_VERSION, kind=proc.split("-", 1)[0], key=proc, data_id=did, tr=tr,
                   slope=slope, inter=inter, shape=list(arr.shape), dtype="int16",
                   affine=np.asarray(affine, dtype=float).tolist(), created=time.time(),
                   brkraw_fmri_version=ver)
        tmpj = js.with_name(js.name + ".part")
        tmpj.write_text(json.dumps(doc, default=_jsonable, indent=1))
        tmpj.replace(js)  # the JSON goes last: a file without it is ignored

    @staticmethod
    def _cache_read(npy: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
        import json

        meta = json.loads(npy.with_suffix(".json").read_text())
        raw = np.load(str(npy), mmap_mode="r")
        return int16_decode(raw, float(meta["slope"]), float(meta["inter"])), meta

    def _cache_note(self, folder: Optional[Path]) -> str:
        if folder is None:
            return "no cache: this viewer does not identify the scan"
        return ""

    def _read_cached_preprocessed(self, nii: Path) -> Tuple[np.ndarray, List[dict]]:
        data, meta = self._cache_read(nii)
        record = list(meta.get("record", []))
        for st in record:
            if st.get("name") == "motion" and st.get("params") is not None:
                st["params"] = np.asarray(st["params"], dtype=float)
        return data, record

    @staticmethod
    def _sem_path(npy: Path) -> Path:
        did, rest = npy.name.split("_", 1)  # "<id>_sem-<key>.npy": never matches the <id>_avg-* glob
        return npy.with_name("%s_sem-%s" % (did, rest))

    def _read_cached_averaged(self, nii: Path) -> Dict[str, Any]:
        data, meta = self._cache_read(nii)
        res = dict(meta.get("result", {}))
        res["data"] = data
        sem = self._sem_path(nii)
        if sem.is_file():
            try:
                res["sem"] = np.load(str(sem), mmap_mode="r")
            except Exception as exc:  # noqa: BLE001 - the average still works without its SEM
                logging.getLogger(__name__).warning("fmri cache read (sem): %s", exc)
        if "time" in res:
            res["time"] = np.asarray(res["time"], dtype=float)
        return res

    def _cached_labels(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        if self.preprocessed is None:
            files = self.cache_files("preprocessed")
            if files:
                out["Preprocessed (cached)"] = files[0]
        if self.motion_corrected is None:
            files = self.cache_files("mc")
            if files:
                out["Motion corrected (cached)"] = files[0]
        if self.averaged is None:
            files = self.cache_files("averaged")
            if files:
                out["Averaged (cached)"] = files[0]
        return out

    def _use_cached(self, label: str, show: bool = True) -> None:
        view = (self.data_kind, self.sem_shown)
        path = self._cached_labels().get(label)
        if path is None:
            raise ValueError("data: %s does not exist, expected one of %s" % (label, ", ".join(self.available_data())))
        if label.startswith("Motion corrected"):
            data, meta = self._cache_read(path)
            self.motion_corrected = np.asarray(data)
            self._mc_key = path.stem.split("_", 1)[1]
            self.mc_discarded = sum(int(st["n"]) for st in meta.get("record", []) if st["name"] == "discard")
            if show:  # an input choice keeps the data already held
                self.averaged = None
            self.sem_shown = False
            self.data_kind = MC_NAME
            if show:
                self.show_derived(self.motion_corrected, MC_NAME)
        elif label.startswith("Preprocessed"):
            data, record = self._read_cached_preprocessed(path)
            self.preprocessed = data
            self._pp_key = path.stem.split("_", 1)[1]
            self.pipeline_record = record
            self.discarded = sum(int(st["n"]) for st in record if st["name"] == "discard")
            if show:
                self.averaged = None
            self.preproc_motion = next((np.asarray(st["params"], dtype=float) for st in record
                                        if st["name"] == "motion"), None)
            self.data_kind = "Preprocessed"
            if show:
                self.show_derived(self.preprocessed, "Preprocessed")
        else:
            self.averaged = self._read_cached_averaged(path)
            self.data_kind = "Averaged"
            self.sem_shown = False
            if show:
                self.show_derived(self.averaged["data"], "Averaged")
        if not show:  # an input choice never changes what the viewer shows
            self.data_kind, self.sem_shown = view
        self.set_status("%s: read from the cache" % label.split(" (")[0])

    # ---- the data each action runs on (View, the top bar, only says what the viewer shows)
    INPUT_ALLOWED: Dict[str, Tuple[str, ...]] = {
        "average": ("Raw", MC_NAME, "Preprocessed"),
        "glm": ("Raw", MC_NAME, "Preprocessed", "Averaged"),
        "rest": (MC_NAME, "Preprocessed"),
        "qc": ("Raw", MC_NAME, "Preprocessed"),
    }
    INPUT_TITLE = {"average": "Average", "glm": "GLM", "rest": "Resting state", "qc": "QC"}
    _PROCESSED = ("Averaged", "Preprocessed", MC_NAME, "Raw")  # most processed first

    def input_options(self, action: str) -> List[str]:
        """Data ``action`` can run on for the shown scan (in memory, or cached: '... (cached)')."""
        allowed = self.INPUT_ALLOWED[action]
        return [n for n in self.available_data() if n.split(" (")[0] in allowed]

    def _input_present(self, kind: str) -> bool:
        return {"Raw": True, MC_NAME: self.motion_corrected is not None,
                "Preprocessed": self.preprocessed is not None,
                "Averaged": self.averaged is not None}.get(kind, False)

    def input_for(self, action: str) -> Optional[str]:
        """The data ``action`` runs on: the chosen one, else the shown data when the action accepts it,
        else the most processed data it accepts. None when it accepts nothing that exists."""
        allowed = self.INPUT_ALLOWED[action]
        pick = self.inputs.get(action)
        if pick in allowed and self._input_present(pick):
            return pick
        if self.data_kind in allowed and self._input_present(self.data_kind):
            return self.data_kind
        for kind in self._PROCESSED:
            if kind in allowed and self._input_present(kind):
                return kind
        return None

    def data_units(self, kind: Optional[str] = None) -> str:
        """Units of the data an action runs on: what Preprocess' normalise step made them, else ''."""
        kind = self.data_kind if kind is None else kind
        if kind != "Preprocessed":
            return ""
        for st in self.pipeline_record:
            if st.get("name") == "normalise":
                return str(st.get("units") or preprocess.NORMALISE_UNITS.get(str(st.get("method")), ""))
        return ""

    def glm_block_events(self) -> List[Row]:
        a = self.averaged
        if a is None:
            return []
        return epochs.single_block_events(a["pre"], a["duration"], self.block_name)

    @property
    def block_events(self) -> List[Row]:
        """The GLM's single block while Averaged is its input, else empty (follows the choices)."""
        return self.glm_block_events() if self.input_for("glm") == "Averaged" else []

    def input_text(self, action: str) -> str:
        """'GLM on: Averaged (5 events, -2..20 s)': the input an action names in its status or Model text."""
        kind = self.input_for(action)
        title = self.INPUT_TITLE[action]
        if kind is None:
            return "%s on: no data" % title
        extra = ""
        if kind == "Averaged" and self.averaged is not None:
            a = self.averaged
            extra = " (%d events, -%g..%g s)" % (a["n_events"], a["pre"], a["post"])
        return "%s on: %s%s" % (title, kind, extra)

    def set_input(self, action: str, label: str) -> None:
        """Choose the data of one action. Cached data are read from the cache (the viewer keeps its view)."""
        opts = self.input_options(action)
        if label not in opts:
            raise ValueError("data for %s: got %r, expected one of %s" % (action, label, ", ".join(opts) or "none"))
        if label.endswith("(cached)"):
            self._use_cached(label, show=False)
        kind = label.split(" (")[0]
        self.inputs[action] = kind
        if action == "glm":
            self.on_change("events")
        self.on_change("inputs")
        self.set_status(self.input_text(action))

    @contextlib.contextmanager
    def input_scope(self, action: str) -> Iterator[Optional[str]]:
        """While open, the working data (``data_kind``) is the input of ``action``; the view is restored."""
        kind = self.input_for(action)
        prev, prev_sem = self.data_kind, self.sem_shown
        if kind is not None:
            self.data_kind = kind
        try:
            yield kind
        finally:
            self.data_kind, self.sem_shown = prev, prev_sem

    def available_data(self) -> List[str]:
        out = ["Raw"]
        if self.motion_corrected is not None:
            out.append(MC_NAME)
        if self.preprocessed is not None:
            out.append("Preprocessed")
        if self.averaged is not None:
            out.append("Averaged")
            if self.averaged.get("sem") is not None:
                out.append(SEM_NAME)
        out.extend(self._cached_labels())
        return out

    def select_data(self, kind: str) -> None:
        """Choose what GLM, QC and Resting state use; shows it in the viewer when it can."""
        if kind not in self.available_data():
            raise ValueError("data: %s does not exist yet, expected one of %s"
                             % (kind, ", ".join(self.available_data())))
        view = (self.data_kind, self.sem_shown)
        if kind.endswith("(cached)"):
            self._use_cached(kind)
            self._close_curve_plot()
            self.on_change("data")
            return
        if view != ("Averaged" if kind == SEM_NAME else kind, kind == SEM_NAME):
            self._close_curve_plot()
        self.sem_shown = kind == SEM_NAME
        self.data_kind = "Averaged" if kind == SEM_NAME else kind
        if kind == "Raw":
            self.close_derived()
        elif kind == MC_NAME:
            self.show_derived(self.motion_corrected, MC_NAME)
        elif kind == "Preprocessed":
            self.show_derived(self.preprocessed, "Preprocessed")
        elif kind == SEM_NAME:
            self.show_derived(self.averaged["sem"], SEM_NAME)
        else:
            self.show_derived(self.averaged["data"], "Averaged")
        self.on_change("data")

    def image(self) -> Tuple[np.ndarray, np.ndarray]:
        """The working data (Raw, Motion corrected, Preprocessed or Averaged) as (4D array, affine)."""
        raw, affine = self.raw_image()
        if self.data_kind == "Raw":
            return raw, affine
        if not self._input_present(self.data_kind):
            raise ValueError("data: %s is not held any more, choose the data again" % self.data_kind)
        if self.data_kind == "Preprocessed":
            return self.preprocessed, affine
        if self.data_kind == MC_NAME:
            return self.motion_corrected, affine
        return self.averaged["data"], affine

    def working(self, tr: Optional[float] = None) -> Working:
        """The working data with its affine, time axis, events, unit and name, taken once."""
        data, affine = self.image()
        data = np.asarray(data)
        name = self.data_kind
        tr = self.tr if tr is None else tr
        ok = isinstance(tr, (int, float)) and tr > 0
        time = np.arange(data.shape[3]) * float(tr) if ok else None
        if name != "Averaged":
            return Working(name, data, affine, time, self.shifted_events(tr=tr), self.data_units(name), None, None)
        a = self.averaged
        if ok:  # peri-event time: the event is at 0
            time = time - int(round(float(a["pre"]) / float(tr))) * float(tr)
        elif a.get("time") is not None:
            time = np.asarray(a["time"], dtype=float)
        events = [dict(r, onset=0.0) for r in self.glm_block_events()]
        unit = "% signal change" if a.get("percent") else ""
        return Working(name, data, affine, time, events, unit, a, self._average_series(a))

    def _average_series(self, a: Dict[str, Any]) -> Optional[np.ndarray]:
        """The series the average ``a`` was made from; None when another one is held now."""
        src = a.get("source", "Raw")
        if src == "Raw":
            return self.raw_image()[0]
        series, key = ((self.motion_corrected, self._mc_key) if src == MC_NAME
                       else (self.preprocessed, self._pp_key))
        return series if a.get("source_key") == key else None

    def raw_image(self) -> Tuple[np.ndarray, np.ndarray]:
        """The shown scan as (4D array, affine): the full series when the viewer offers it."""
        api = self.api
        get_series = getattr(api, "get_series", None)
        if callable(get_series):
            key = self._series_key()
            if self._series is None or self._series[0] != key:
                sdata, saffine = get_series()
                self._series = (key, np.asarray(sdata), np.asarray(saffine, dtype=float))
            data, affine = self._series[1], self._series[2]
        else:
            data, affine = self.layers.get_image(copy=False)
            if np.ndim(data) == 3:
                raise ValueError("the shown scan is one frame: update brkraw-viewer to 0.5.0b4 or later "
                                 "(viewer_api.get_series) or open a 4D NIfTI")
        if np.ndim(data) != 4:
            raise ValueError("image: got %dD, expected a 4D scan" % np.ndim(data))
        if (self._mask is not None and self.mask_sel is not None and self.mask_sel[0] == "file"
                and self._mask.shape == tuple(np.shape(data)[:3])):
            data = data * self._mask[..., None]
        self._affine = np.asarray(affine, dtype=float)
        return data, self._affine

    def header_tr(self) -> Optional[float]:
        """Repetition time from the shown scan or NIfTI header (a hint only, never applied)."""
        if self.external and self.file_tr:
            return float(self.file_tr)
        try:
            tr = getattr(self.api, "repetition_time", None)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(tr, (int, float)) and not isinstance(tr, bool) and tr > 0:
            return float(tr)
        return None

    def use_header_tr(self) -> None:
        tr = self.header_tr()
        if tr is not None:
            self.tr = tr
            self.on_change("tr")

    def need_tr(self, opts: Optional[Dict[str, Any]] = None) -> float:
        """The user's volume TR; refuses while it is empty, not a number or <= 0."""
        tr = self.tr
        if opts is not None and "tr" in opts:
            tr = opts["tr"]
        ok = isinstance(tr, (int, float)) and not isinstance(tr, bool) and tr == tr and tr > 0
        if not ok:
            self.set_status(TR_MSG)
            raise ValueError(TR_MSG)
        return float(tr)

    def _done_status(self, text: str) -> None:
        self.set_status(text)
        self.log(text)

    def log(self, text: str, level: str = "info") -> None:
        """Write ``text`` to the viewer's log window (``api.log``), else to the Python logger."""
        fn = getattr(getattr(self.app, "viewer_api", None), "log", None)
        if callable(fn):
            try:
                fn(text, level)
                return
            except Exception as exc:  # noqa: BLE001 - logging never breaks an action
                logger.debug("viewer log failed: %s", exc)
        logging.getLogger("brkraw_fmri").log(
            {"error": logging.ERROR, "warning": logging.WARNING}.get(level, logging.INFO), "%s", text)

    def open_log(self) -> bool:
        fn = getattr(getattr(self.app, "viewer_api", None), "open_log", None)
        if callable(fn):
            fn()
            return True
        return False

    def has_log_window(self) -> bool:
        return callable(getattr(getattr(self.app, "viewer_api", None), "open_log", None))

    def set_status(self, text: str) -> None:
        self.status = text
        self.on_change("status")

    # ---- worker plumbing
    def submit(self, fn: Callable[[], Any], done: Callable[[Any], None],
               failed: Optional[Callable[[BaseException], None]] = None) -> threading.Thread:
        """Run ``fn`` in a worker thread; ``done(result)`` / ``failed(exc)`` run in :meth:`pump`."""
        def work() -> None:
            self.compute_threads.append(threading.get_ident())
            try:
                res = fn()
            except BaseException as exc:  # noqa: BLE001 - handed to the main thread
                self._queue.put((failed or self._default_failed, (exc,)))
            else:
                self._queue.put((done, (res,)))

        t = threading.Thread(target=work, name="brkraw-fmri", daemon=True)
        self._threads.append(t)
        self.set_status("running")
        t.start()
        return t

    def _default_failed(self, exc: BaseException) -> None:
        logger.warning("fMRI job failed: %s", exc)
        self.set_status("error: %s" % exc)
        self.log("error: %s" % exc, "error")

    def pump(self) -> int:
        """Apply queued results; call on the Tk main thread. Returns the number applied."""
        n = 0
        while True:
            try:
                fn, args = self._queue.get_nowait()
            except queue.Empty:
                return n
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - never break the viewer loop
                logger.warning("fMRI result handler failed: %s", exc)
                self.set_status("error: %s" % exc)
            n += 1

    def wait(self, timeout: float = 60.0) -> None:
        """Join running jobs and apply their results (tests and scripts)."""
        for t in list(self._threads):
            t.join(timeout)
        self._threads = [t for t in self._threads if t.is_alive()]
        self.pump()

    @property
    def busy(self) -> bool:
        return any(t.is_alive() for t in self._threads) or not self._queue.empty()

    # ---- long actions: one at a time, with progress and cancel
    def job(self, name: str, fn: Callable[[Callable[[str, float], None], threading.Event], Any],
            done: Callable[[Any], None]) -> threading.Thread:
        """Run ``fn(progress, cancel)`` in a worker thread as the one running action ``name``."""
        if self.running:
            msg = "%s is running: wait for it or press Cancel" % self.running
            self.set_status(msg)
            raise ValueError(msg)
        cancel = threading.Event()
        self._cancel = cancel
        self.running = name
        self.progress = (name, 0.0)

        def prog(label: str, frac: float) -> None:  # worker thread: only stores
            self.progress = (str(label), float(frac))

        generation = self._generation

        def finish(res: Any) -> None:
            self.running = None
            if generation != self._generation:
                self.progress = ("", 0.0)
                self.set_status("%s: another image or scan was chosen while it ran, the result is dropped"
                                % name)
                self.on_change("progress")
                return
            self.progress = (name + " done", 1.0)
            done(res)
            self.on_change("progress")

        def failed(exc: BaseException) -> None:
            self.running = None
            self.progress = ("", 0.0)
            if isinstance(exc, Cancelled):
                self.set_status("%s cancelled" % name)
            else:
                self._default_failed(exc)
            self.on_change("progress")

        self.on_change("progress")
        try:
            return self.submit(lambda: fn(prog, cancel), finish, failed)
        except BaseException:
            self.running = None
            raise

    def cancel(self) -> None:
        """Ask the running action to stop (it stops between steps and volumes)."""
        if self._cancel is not None and self.running:
            self._cancel.set()
            self.set_status("cancelling %s" % self.running)

    # ---- layers of this tab
    def _image_tag(self) -> Any:
        api = getattr(self.app, "viewer_api", None)
        if api is None:
            return None
        return (("external" if self.external else "scan"), getattr(api, "scan_id", None),
                getattr(api, "reco_id", None), getattr(api, "derived_name", None))

    def add_tagged(self, data: np.ndarray, affine: Any, **fields: Any) -> str:
        """Add an overlay and tag it with the image it came from."""
        lid = self.layers.add_overlay(data, affine, **fields)
        self.layer_tags[lid] = self._image_tag()
        return lid

    def remove_layer(self, lid: Optional[str]) -> None:
        if lid is None:
            return
        try:
            self.layers.remove_overlay(lid)
        except Exception:  # noqa: BLE001 - already gone
            pass
        self.layer_tags.pop(lid, None)

    def remove_tab_layers(self) -> None:
        """Remove every layer this tab added (GLM maps, QC maps, clusters); others stay."""
        ids = list(self.map_layers.values()) + list(self.layer_ids) + list(self.layer_tags)
        ids += list(self.rest_layers.values()) + list(self.qc_layers.values())
        ids += [x for x in (self.cluster_layer, self.derived_layer, self.niseg_layer) if x]
        for lid in dict.fromkeys(ids):
            self.remove_layer(lid)
        self.map_layers = {}
        self.rest_layers = {}
        self.qc_layers = {}
        self.layer_ids = []
        self.cluster_layer = None
        self.derived_layer = None
        self.niseg_layer = None
        self.layer_tags = {}

    def close_derived(self) -> None:
        """Close the viewer's derived image; the events this fires are our own, not a foreign change."""
        close = getattr(self.api, "close_derived", None)
        if callable(close):
            self._own_show = True
            try:
                close()
            finally:
                self._own_show = False

    def show_derived(self, data: np.ndarray, name: str) -> bool:
        """Show ``data`` in the Viewer tab (viewer_api.show_derived); older viewers get a layer."""
        arr = np.asarray(data)
        affine = self._affine if self._affine is not None else self.raw_image()[1]
        tr = self.tr if isinstance(self.tr, (int, float)) and self.tr and self.tr > 0 else None
        fn = getattr(self.api, "show_derived", None)
        if callable(fn):
            self._own_show = True  # the viewer fires viewer_invalidated/derived_shown for our own call
            try:
                fn(arr, affine, name=name, tr=tr)
            finally:
                self._own_show = False
            return True
        self.remove_layer(self.derived_layer)
        vol = arr.mean(axis=3) if arr.ndim == 4 else arr
        self.derived_layer = self.add_tagged(vol, affine, name="%s (mean)" % name, kind="image",
                                             cmap="gray", alpha=1.0)
        self.set_status("viewer has no show_derived (needs a newer brkraw-viewer): "
                        "%s shown as a layer of its mean" % name)
        return False

    # ---- viewer events
    def attach(self) -> None:
        """Subscribe to crosshair and scan events of the viewer (older viewers: nothing)."""
        api = getattr(self.app, "viewer_api", None)
        ev = getattr(api, "events", None)
        if ev is None:
            return
        self._tokens.append(ev.subscribe("crosshair_changed", self._on_crosshair))
        self._tokens.append(ev.subscribe("viewer_invalidated", self._on_invalidated))
        for name in ("scan_changed", "external_opened", "external_closed"):
            self._tokens.append(ev.subscribe(name, self._on_scan))
        for name in ("derived_shown", "derived_closed"):
            self._tokens.append(ev.subscribe(name, self._on_derived))
        sub = getattr(getattr(api, "layers", None), "subscribe", None)
        if callable(sub):  # layer added / removed / renamed: the Mask and Labels lists follow
            try:
                self._layer_unsubs.append(sub(self._on_layer_event))
            except Exception:  # noqa: BLE001 - an older viewer
                pass

    def detach(self) -> None:
        ev = getattr(getattr(self.app, "viewer_api", None), "events", None)
        for tok in self._tokens:
            try:
                ev.unsubscribe(tok)
            except Exception:  # noqa: BLE001
                pass
        self._tokens = []
        for unsub in self._layer_unsubs:
            try:
                unsub()
            except Exception:  # noqa: BLE001
                pass
        self._layer_unsubs = []

    def _on_layer_event(self, *args: Any, **kwargs: Any) -> None:
        self.on_change("label_layers")

    def _on_crosshair(self, **kwargs: Any) -> None:
        self.on_change("crosshair")

    def _on_scan(self, **kwargs: Any) -> None:
        self._series = None
        self.reset_working()  # another image: working data and this tab's layers of the old one go
        self.on_change("header_tr")

    def _on_derived(self, **kwargs: Any) -> None:
        if self._own_show:
            return
        self._another_image()
        self.remove_tab_layers()  # another image is shown: drop the layers made for the previous one
        self.on_change("layers")

    def _on_invalidated(self, **kwargs: Any) -> None:
        if self._own_show:
            return
        self._series = None
        self._affine = None
        self.reset_working()
        self.on_change("invalidated")

    # ---- paradigm
    def add_event(self, onset: float, duration: float, trial_type: str) -> None:
        self.events.append({"onset": float(onset), "duration": float(duration),
                            "trial_type": str(trial_type)})
        self.events.sort(key=lambda r: r["onset"])
        self.on_change("events")

    def condition_names(self) -> List[str]:
        """Condition names of the Paradigm events (the single Average block, when it is the GLM data)."""
        names = sorted({str(r.get("trial_type", "n/a")) for r in self.events})
        if self.input_for("glm") == "Averaged" and self.block_name not in names:
            names.append(self.block_name)
        return names

    def rename_condition(self, old: str, new: str) -> None:
        """Rename a condition (Paradigm events and the Average block); a GLM run after it renames the
        contrasts and the layers."""
        new = str(new).strip()
        if not new:
            raise ValueError("condition: got an empty name, expected a name")
        if old not in self.condition_names():
            raise ValueError("condition: got %r, expected one of %s" % (old, self.condition_names()))
        for r in self.events:
            if str(r.get("trial_type")) == old:
                r["trial_type"] = new
        if old == self.block_name:
            self.block_name = new
        self.on_change("events")
        self.set_status("condition %s renamed to %s; run the GLM again to rename its contrasts" % (old, new))

    def remove_events(self, indices: Sequence[int]) -> None:
        for i in sorted(set(int(i) for i in indices), reverse=True):
            del self.events[i]
        self.on_change("events")

    def generate_blocks(self, first_onset: float, on: float, off: float, repeats: int,
                        condition: str = "stim", replace: bool = True) -> None:
        rows = paradigm.block_events(first_onset, on, off, repeats, condition)
        self.events = rows if replace else sorted(self.events + rows, key=lambda r: r["onset"])
        self.on_change("events")

    def load_events(self, path: Any) -> None:
        self.events = [dict(r) for r in paradigm.read_events(path)]
        self.on_change("events")

    def save_events(self, path: Any) -> None:
        paradigm.write_events(path, self.events, ["onset", "duration", "trial_type"])

    def load_motion(self, path: Any) -> None:
        self.motion = load_motion(path)
        self.on_change("motion")

    # ---- layers
    def _replace_layers(self, maps: Sequence[Result], prefix: str, cmap: str, alpha: float) -> None:
        for lid in self.layer_ids:
            self.remove_layer(lid)
        self.layer_ids = []
        affine = self._affine
        for result, label, vol in maps:
            name = "%s %s%s" % (prefix, result, (": " + label) if label else "")
            self.layer_ids.append(self.add_tagged(vol, affine, name=name, kind="image", cmap=cmap,
                                                  alpha=alpha))

    def analysis_mask(self, data: np.ndarray) -> np.ndarray:
        """Mask of the working data: the chosen layer, else the intensity mask (Averaged data are
        % change: the scan's mask is used; a file mask zeroes the scan outside it)."""
        if self.mask_sel is not None and self.mask_sel[0] == "layer":
            um = self.user_mask(np.shape(data))
            if um is not None:
                return um
        if self.data_kind == "Averaged" and self.averaged is not None:
            return preprocess.intensity_mask(self.raw_image()[0])
        return preprocess.intensity_mask(data)

    # ---- events in the working data's time frame
    def need_events(self) -> None:
        if not self.events and not (self.data_kind == "Averaged" and self.averaged is not None):
            self.set_status(EVENTS_MSG)
            raise ValueError(EVENTS_MSG)

    def shift_seconds(self, tr: Optional[float] = None) -> float:
        """Seconds the onsets move earlier when Preprocess discarded volumes (Preprocessed data)."""
        n = {"Preprocessed": self.discarded, MC_NAME: self.mc_discarded}.get(self.data_kind, 0)
        tr = self.tr if tr is None else tr
        return float(n) * float(tr or 0.0)

    def shifted_events(self, events: Optional[Sequence[Row]] = None, tr: Optional[float] = None) -> List[Row]:
        """Events (seconds from the start of the acquired run) in the working data's time frame."""
        if self.data_kind == "Averaged" and self.averaged is not None:
            return self.glm_block_events()
        shift = self.shift_seconds(tr)
        return [dict(r, onset=float(r["onset"]) - shift) for r in (self.events if events is None else events)]

    def task_cycles(self) -> Dict[str, float]:
        """Cycle of each condition of the events in the working data's time frame (no data loading)."""
        ev = self.shifted_events()
        if not ev:
            return {}
        n_vol = None
        if self.data_kind == "Preprocessed" and self.preprocessed is not None:
            n_vol = int(np.shape(self.preprocessed)[3])
        elif self.data_kind == MC_NAME and self.motion_corrected is not None:
            n_vol = int(np.shape(self.motion_corrected)[3])
        elif self.data_kind == "Averaged" and self.averaged is not None:
            n_vol = int(np.shape(self.averaged["data"])[3])
        elif self._series is not None:
            n_vol = int(np.shape(self._series[1])[3])
        run_end = float(n_vol) * float(self.tr) if n_vol and self.tr else None
        return event_cycles(ev, run_end)

    def applied_highpass(self) -> Optional[float]:
        """Cutoff period (s) of the high-pass or band-pass the Preprocessed data went through, else None."""
        if self.data_kind != "Preprocessed" or self.preprocessed is None:
            return None
        cut = None
        for st in self.pipeline_record:
            if st.get("name") == "highpass" and float(st.get("cutoff_hz", 0)) > 0:
                cut = 1.0 / float(st["cutoff_hz"])
            elif st.get("name") == "bandpass" and st.get("low") and float(st["low"]) > 0:
                cut = 1.0 / float(st["low"])
        return cut

    # ---- preprocess
    PREPROCESS_ORDER = ("discard", "motion", "detrend", "filter", "regress", "smooth", "normalise")

    def preprocess_steps(self, opts: Dict[str, Any]) -> List[dict]:
        """Selected steps in their fixed order (discard, motion, detrend, filter, regress, smooth)."""
        steps: List[dict] = []
        if opts.get("discard"):
            steps.append({"name": "discard", "n": int(opts["discard"])})
        if opts.get("motion"):
            steps.append({"name": "motion", "reference": str(opts.get("motion_reference", "mean"))})
        if opts.get("detrend"):
            steps.append({"name": "detrend", "order": int(opts["detrend"])})
        flt = str(opts.get("filter", "none"))
        if flt == "highpass":
            cut = float(opts.get("highpass", 0.0))
            hz = 1.0 / cut if str(opts.get("highpass_unit", "s")) == "s" and cut > 0 else cut
            if hz <= 0:
                raise ValueError("high-pass cutoff: got %g, expected > 0" % cut)
            steps.append({"name": "highpass", "cutoff_hz": hz})
        elif flt == "bandpass":
            steps.append({"name": "bandpass", "low": float(opts.get("low", 0.01)),
                          "high": float(opts.get("high", 0.1))})
        elif flt != "none":
            raise ValueError("filter: got %r, expected none, highpass or bandpass" % flt)
        if opts.get("nuisance") or opts.get("global_signal"):
            steps.append({"name": "regress", "motion": int(opts.get("nuisance") or 0) or None,
                          "global": bool(opts.get("global_signal"))})
        if opts.get("smooth"):
            steps.append({"name": "smooth", "fwhm_mm": float(opts["smooth"])})
        norm = str(opts.get("normalise", "none") or "none")
        if norm not in preprocess.NORMALISE_METHODS:
            raise ValueError("normalise: got %r, expected one of %s" % (norm, ", ".join(preprocess.NORMALISE_METHODS)))
        if norm != "none":
            steps.append({"name": "normalise", "method": norm})
        if not steps:
            self.set_status("choose at least one preprocessing step")
            raise ValueError("steps: got none, expected at least one preprocessing step")
        return steps

    # ---- brain mask (niseg Python API)
    def _brkraw_config(self) -> Dict[str, Any]:
        try:
            from brkraw.core import config as config_core
            cfg = config_core.resolve_config(root=None) or {}
            return cfg if isinstance(cfg, dict) else {}
        except Exception:  # noqa: BLE001 - config is optional
            return {}

    def niseg_settings(self, opts: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        """model, device: the brkraw config (fmri.niseg.*), each overridden by a non-empty field of ``opts``
        (niseg_model, niseg_device)."""
        out = niseg_mod.settings(self._brkraw_config())
        for key in ("model", "device"):
            val = (opts or {}).get("niseg_" + key)
            if isinstance(val, str) and val.strip():
                out[key] = val.strip()
        return out

    def niseg_enabled(self, opts: Optional[Dict[str, Any]] = None) -> bool:
        """niseg is importable in this environment (the Brain mask sub-tab is disabled otherwise)."""
        return niseg_mod.available()[0]

    def underlay_image(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The anatomical underlay shown in the viewer as (3D array, affine), None when there is none
        (needs ``viewer_api.get_underlay``)."""
        fn = getattr(self.api, "get_underlay", None)
        if not callable(fn):
            return None
        res = fn()
        if res is None:
            return None
        arr, aff = np.asarray(res[0], dtype=float), np.asarray(res[1], dtype=float)
        if arr.ndim == 4:
            arr = arr.mean(axis=3)
        return (arr, aff) if arr.ndim == 3 else None

    def _niseg_paths(self, folder: Optional[Path], did: Optional[str], key: str) -> Optional[Tuple[Path, Path]]:
        if folder is None or did is None:
            return None
        return folder / ("%s_%s.npy" % (did, key)), folder / ("%s_%s.json" % (did, key))

    def run_niseg(self, opts: Dict[str, Any]) -> threading.Thread:
        """Brain mask with niseg: the input is the temporal mean of the Raw scan, or the underlay
        (``niseg_input`` = "underlay"; the mask is resampled to the functional grid). The result becomes the
        label layer "brain (niseg)" and the Mask choice."""
        import hashlib
        import json
        import os
        import time

        ok, why = niseg_mod.available()
        if not ok:
            self.set_status(why)
            raise ValueError(why)
        st = self.niseg_settings(opts)
        if not st["model"]:
            self.set_status("choose a niseg model")
            raise ValueError("model: got none, expected an installed niseg model")
        data, affine = self.raw_image()
        source = str(opts.get("niseg_input", "mean") or "mean")
        if source not in ("mean", "underlay"):
            raise ValueError("niseg input: got %r, expected mean or underlay" % source)
        under = None
        if source == "underlay":
            under = self.underlay_image()
            if under is None:
                raise ValueError("underlay: got none, expected an anatomical image shown in the viewer")
        down = under is not None and niseg_mod.grids_differ(under[0].shape, under[1], np.shape(data), affine)
        folder = self.scan_cache_folder()
        did = self._data_id()
        shape3 = tuple(int(v) for v in np.shape(data)[:3])
        vox = voxel_size_from_affine(affine)

        def job(progress: Callable[[str, float], None], cancel: threading.Event
                ) -> Tuple[np.ndarray, Dict[str, Any], str]:
            progress("preparing image", 0.02)
            if under is not None:
                img, iaff = under
            else:
                img, iaff = np.asarray(data, dtype=float).mean(axis=3), affine
            digest = hashlib.sha256(np.ascontiguousarray(img, dtype=np.float32).tobytes()).hexdigest()[:16]
            key = "mask-" + params_hash({"input": source, "model": st["model"], "device": st["device"],
                                         "image": digest, "grid": [list(shape3),
                                                                    np.asarray(affine, dtype=float).tolist()],
                                         "src_grid": None if under is None else [
                                             list(under[0].shape), np.asarray(under[1], dtype=float).tolist()]}, 8)
            paths = self._niseg_paths(folder, did, key)
            if paths is not None and paths[0].is_file() and paths[1].is_file():
                try:
                    progress("reading cache", 0.5)
                    cached = np.load(str(paths[0])).astype(bool)
                    crec = json.loads(paths[1].read_text())["record"]
                    if cached.shape == shape3:
                        return cached, crec, "from the cache"
                except Exception as exc:  # noqa: BLE001 - recompute
                    logging.getLogger(__name__).warning("fmri cache read (mask): %s", exc)
            mask, rec = niseg_mod.predict(img, iaff, model=st["model"], device=st["device"], cancel=cancel,
                                          progress=progress)
            if down:
                progress("mask: nearest to the functional grid", 0.93)
                mask = niseg_mod.resample_nearest(mask, iaff, shape3, affine)
            rec = dict(rec, input=source, qc=niseg_mod.mask_qc(mask, vox))
            if under is not None:
                rec["resample"] = "nearest-to-functional" if down else "none"
            note = self._cache_note(folder)
            if paths is not None:
                try:
                    progress("writing cache", 0.97)
                    paths[0].parent.mkdir(parents=True, exist_ok=True)
                    tmp = paths[0].with_name(paths[0].name + ".part")
                    with open(tmp, "wb") as fh:
                        np.save(fh, mask.astype(np.uint8))
                    os.replace(tmp, paths[0])
                    tmpj = paths[1].with_name(paths[1].name + ".part")
                    tmpj.write_text(json.dumps({"kind": "mask", "key": key, "data_id": did, "record": rec,
                                                "created": time.time()}, default=_jsonable, indent=1))
                    tmpj.replace(paths[1])  # the JSON goes last
                    note = "cached"
                except Exception as exc:  # noqa: BLE001 - nothing breaks without the cache
                    note = "cache not written: %s" % exc
            return mask, rec, note

        def done(res: Tuple[np.ndarray, Dict[str, Any], str]) -> None:
            mask, rec, note = res
            self.remove_layer(self.niseg_layer)
            lid = self.add_tagged(np.asarray(mask).astype(np.int32), affine, name="brain (niseg)", kind="label",
                                  editable=True)
            set_name = getattr(self.api, "set_label_name", None)
            if callable(set_name):
                set_name(lid, 1, "brain")
            self.niseg_layer = lid
            self.niseg_record = rec
            self.mask_sel = ("layer", lid, "brain (niseg)")
            self.mask_value = None
            qc_text = niseg_mod.qc_line(rec["qc"] if "qc" in rec else niseg_mod.mask_qc(mask, vox))
            if rec.get("input") == "underlay":
                qc_text += "; input=underlay, resample=%s" % rec.get("resample", "none")
            self._done_status("Brain mask (niseg)%s; Mask set to brain (niseg); %s"
                              % (" (%s)" % note if note else "", qc_text))
            self.on_change("source")

        return self.job("Brain mask", job, done)

    def run_preprocess(self, opts: Dict[str, Any]) -> threading.Thread:
        """Run the selected steps on the Raw scan; the result becomes the Preprocessed data."""
        return self._run_preprocess(opts)

    def _run_preprocess(self, opts: Dict[str, Any]) -> threading.Thread:
        data, affine = self.raw_image()
        tr = self.need_tr(opts)
        steps = self.preprocess_steps(opts)
        vox = voxel_size_from_affine(affine)
        motion = self.motion
        n_vol = int(np.shape(data)[3])
        names = [st["name"] for st in steps]
        n_steps = len(steps)
        label_of = {"discard": "discard volumes", "motion": "motion correction", "detrend": "detrend",
                    "highpass": "high-pass filter", "bandpass": "band-pass filter",
                    "regress": "nuisance regression", "smooth": "smoothing", "normalise": "normalise"}
        n_left = n_vol - sum(int(st["n"]) for st in steps if st["name"] == "discard")  # discard runs first
        folder = self.scan_cache_folder()
        did = self._data_id()
        key = self._proc_key("preprocessed", {"steps": steps, "tr": tr, "mask": self._mask_key()})
        # the series right after motion correction (steps up to and including it) is kept as its own data
        n_mc = names.index("motion") + 1 if "motion" in names else 0
        mc_key = (self._proc_key("mc", {"steps": steps[:n_mc], "tr": tr, "mask": self._mask_key()})
                  if n_mc else None)
        note0 = self._cache_note(folder)

        def read_mc() -> Optional[np.ndarray]:
            if folder is None or mc_key is None:
                return None
            nii = self._cache_paths(folder, did, mc_key)[0]
            if nii.is_file() and nii.with_suffix(".json").is_file():
                try:
                    return np.asarray(self._cache_read(nii)[0])
                except Exception as exc:  # noqa: BLE001 - recompute later
                    logging.getLogger(__name__).warning("fmri cache read (mc): %s", exc)
            return None

        def job(progress: Callable[[str, float], None], cancel: threading.Event
                ) -> Tuple[Any, List[dict], str, str, Optional[np.ndarray]]:
            if folder is not None:
                nii = self._cache_paths(folder, did, key)[0]
                if nii.is_file() and nii.with_suffix(".json").is_file():
                    try:
                        progress("reading cache", 0.5)
                        cdata, crec = self._read_cached_preprocessed(nii)
                        return cdata, crec, "from the cache", key, read_mc()
                    except Exception as exc:  # noqa: BLE001 - recompute
                        logging.getLogger(__name__).warning("fmri cache read: %s", exc)

            bounds = preprocess.step_bounds(steps)

            def shown(label: str, frac: float) -> None:
                i = n_steps - 1
                for j, (b0, b1) in enumerate(bounds):
                    if frac < b1 - 1e-12:
                        i = j
                        break
                if label == "motion":
                    b0, b1 = bounds[i]
                    local = min(max((frac - b0) / (b1 - b0), 0.0), 1.0) if b1 > b0 else 1.0
                    progress("motion correction %d/%d" % (int(round(local * n_left)), n_left), frac)
                elif label == "done":
                    progress("preprocessing done", 1.0)
                else:
                    progress("%s (%d/%d)" % (label_of.get(label, label), min(i + 1, n_steps), n_steps), frac)

            mask_arr = preprocess.intensity_mask(data)
            mc: Optional[np.ndarray] = None
            if n_mc:
                cur, rec1 = preprocess.run_pipeline(data, tr, steps[:n_mc], voxel_size=vox, mask=mask_arr,
                                                    motion=motion, progress=shown, cancel=cancel,
                                                    full_steps=steps, start=0)
                mc = np.asarray(cur)
                par = next((np.asarray(st["params"], dtype=float) for st in rec1 if st["name"] == "motion"), None)
                if n_mc < n_steps:
                    out, rec2 = preprocess.run_pipeline(cur, tr, steps[n_mc:], voxel_size=vox, mask=mask_arr,
                                                        motion=par, progress=shown, cancel=cancel,
                                                        full_steps=steps, start=n_mc)
                else:
                    out, rec2 = cur, []
                    shown("done", 1.0)
                record = list(rec1) + list(rec2)
            else:
                out, record = preprocess.run_pipeline(data, tr, steps, voxel_size=vox, mask=mask_arr,
                                                      motion=motion, progress=shown, cancel=cancel)
            note = note0
            if folder is not None:
                try:
                    progress("writing cache", 0.95)
                    self._cache_write(folder, did, key, np.asarray(out), affine, tr,
                                      {"record": record, "discarded": sum(int(st["n"]) for st in record
                                                                           if st["name"] == "discard"),
                                       "n_volumes": int(np.shape(out)[3])})
                    if mc is not None and mc_key is not None:
                        self._cache_write(folder, did, mc_key, mc, affine, tr,
                                          {"record": record[:n_mc], "n_volumes": int(np.shape(mc)[3])})
                    note = "cached"
                except Exception as exc:  # noqa: BLE001 - nothing breaks without the cache
                    note = "cache not written: %s" % exc
            return out, record, note, key, mc

        def done(res: Tuple[Any, List[dict], str, str, Optional[np.ndarray]]) -> None:
            out, record, note, ckey, mc = res
            self.preprocessed = np.asarray(out)
            self._pp_key = ckey
            self.motion_corrected = mc
            self._mc_key = mc_key if mc is not None else None
            self.sem_shown = False
            self.pipeline_record = record
            self.discarded = sum(int(st["n"]) for st in record if st["name"] == "discard")
            self.mc_discarded = self.discarded if mc is not None else 0
            self.averaged = None
            self._close_curve_plot()
            mot = next((np.asarray(st["params"], dtype=float) for st in record if st["name"] == "motion"), None)
            self.preproc_motion = mot
            if mot is not None:
                self.estimated_motion = mot
                self.on_change("motion")
            self.data_kind = "Preprocessed"
            self.show_derived(self.preprocessed, "Preprocessed")
            self._done_status("Preprocessed: %s%s" % (", ".join(n for n in names), " (%s)" % note if note else "")
                              + ("; Motion corrected kept as its own data" if mc is not None else ""))
            self.on_change("data")

        return self.job("Preprocess", job, done)

    # ---- average (image level)
    def _average_source(self) -> Tuple[np.ndarray, float]:
        """(4D data, seconds the onsets shift) of the data Average runs on: Preprocessed, else Raw."""
        if self.preprocessed is not None and self.data_kind != "Raw":
            return self.preprocessed, float(self.discarded) * float(self.tr or 0.0)
        return self.raw_image()[0], 0.0

    def run_average(self, opts: Dict[str, Any]) -> threading.Thread:
        with self.input_scope("average"):
            return self._run_average(opts)

    def _run_average(self, opts: Dict[str, Any]) -> threading.Thread:
        """Image-level epoch average of the chosen data; the averaged 4D is shown with show_derived."""
        tr = self.need_tr(opts)
        affine = self.raw_image()[1]
        if not self.events:
            self.set_status(EVENTS_MSG)
            raise ValueError(EVENTS_MSG)
        data, shift = self._average_source()
        from_pp = self.preprocessed is not None and self.data_kind != "Raw"
        pp_key = self._pp_key if from_pp else None
        source_name = "Preprocessed" if from_pp else "Raw"
        if self.data_kind == MC_NAME and self.motion_corrected is not None:  # average the motion-corrected series
            data, shift = self.motion_corrected, float(self.mc_discarded) * float(self.tr or 0.0)
            from_pp, pp_key, source_name = True, self._mc_key, MC_NAME
        cond = opts.get("condition")
        rows = [r for r in self.events if not cond or cond == "all" or str(r["trial_type"]) == cond]
        if not rows:
            raise ValueError("condition %r: got no events" % cond)
        onsets = [float(r["onset"]) - shift for r in rows]
        pre, post = float(opts.get("pre", 2.0)), float(opts.get("post", 20.0))
        percent = bool(opts.get("percent", True))
        # data already in % signal change (Preprocess normalise): "% change from pre" subtracts the pre mean
        subtract = percent and source_name == "Preprocessed" and self.data_units("Preprocessed") == "% signal change"
        durations = sorted(float(r["duration"]) for r in rows)
        duration = durations[len(durations) // 2]
        um = self.user_mask(np.shape(data))
        folder = self.scan_cache_folder()
        did = self._data_id()
        key = self._proc_key("averaged", {"source": (pp_key if source_name != MC_NAME else "mc:%s" % pp_key) if from_pp else "raw", "cond": cond or "all",
                           "pre": pre, "post": post, "percent": percent, "subtract": subtract, "tr": tr, "shift": shift,
                           "events": [[float(r["onset"]), float(r["duration"]), str(r["trial_type"])]
                                      for r in rows], "mask": self._mask_key()})
        note0 = self._cache_note(folder)

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> Dict[str, Any]:
            if folder is not None:
                nii = self._cache_paths(folder, did, key)[0]
                if nii.is_file() and nii.with_suffix(".json").is_file():
                    try:
                        progress("reading cache", 0.5)
                        cres = self._read_cached_averaged(nii)
                        return dict(cres, _note="from the cache", source_key=pp_key)
                    except Exception as exc:  # noqa: BLE001 - recompute
                        logging.getLogger(__name__).warning("fmri cache read: %s", exc)
            res = epochs.image_epoch_average(data, onsets, tr, pre=pre, post=post, percent=percent,
                                             subtract=subtract, progress=progress, cancel=cancel)
            if res["n_events"] == 0:
                raise ValueError("average: every event window falls outside the run")
            if um is not None:  # a chosen mask: voxels outside are NaN in the averaged image
                avg = np.asarray(res["data"], dtype=float).copy()
                avg[~um] = np.nan
                sem_arr = res.get("sem")
                if sem_arr is not None:
                    sem_arr = np.asarray(sem_arr, dtype=float).copy()
                    sem_arr[~um] = np.nan
                res = dict(res, data=avg, sem=sem_arr)
            res = dict(res, pre=pre, post=post, condition=cond or "all", duration=duration, percent=percent, subtract=subtract,
                       source=source_name, source_key=pp_key, onsets=[float(o) for o in onsets])
            note = note0
            if folder is not None:
                try:
                    progress("writing cache", 0.95)
                    self._cache_write(folder, did, key, np.asarray(res["data"]), affine, tr,
                                      {"result": {k: v for k, v in res.items() if k not in ("data", "sem")},
                                       "n_events": res["n_events"]})
                    if res.get("sem") is not None:
                        sem_path = self._sem_path(self._cache_paths(folder, did, key)[0])
                        np.save(str(sem_path), np.asarray(res["sem"], dtype=np.float32))
                    note = "cached"
                except Exception as exc:  # noqa: BLE001 - nothing breaks without the cache
                    note = "cache not written: %s" % exc
            return dict(res, _note=note)

        def done(res: Dict[str, Any]) -> None:
            res = dict(res)
            note = res.pop("_note", "")
            self.averaged = res
            self._close_curve_plot()
            self.data_kind = "Averaged"
            self.sem_shown = False
            self.show_derived(res["data"], "Averaged")
            self._done_status("%d events averaged, %d skipped%s%s" % (
                res["n_events"], res["n_skipped"], " (%s)" % note if note else "",
                "; data already in % signal change: pre mean subtracted" if res.get("subtract") else ""))
            self.on_change("data")

        return self.job("Average", job, done)

    def glm_on_averaged_block(self) -> None:
        """Choose Averaged as the GLM data (the block is set up automatically; no button needs this)."""
        if self.averaged is None:
            raise ValueError("average: run Average first")
        a = self.averaged
        self.inputs["glm"] = "Averaged"
        self._close_curve_plot()
        self.data_kind = "Averaged"
        self.on_change("events")
        self.on_change("data")
        self.set_status("GLM on averaged block: onset %g s, duration %g s" % (a["pre"], a["duration"]))

    # ---- GLM
    def hrf_params(self, opts: Dict[str, Any]) -> Dict[str, float]:
        out = {}
        for k in ("peak", "undershoot", "ratio"):
            if opts.get(k) not in (None, ""):
                out[k] = float(opts[k])
        return out

    def describe_glm_model(self, opts: Dict[str, Any], events: Optional[Sequence[Row]] = None,
                           kind: Optional[str] = None) -> List[str]:
        """Current model text: the input data, HRF and regressor lines (no data needed)."""
        if events is None:
            with self.input_scope("glm") as kind:
                ev = self.shifted_events()
                return self._glm_model_lines(opts, ev, kind)
        return self._glm_model_lines(opts, events, kind)

    def _glm_model_lines(self, opts: Dict[str, Any], ev: Sequence[Row], kind: Optional[str]) -> List[str]:
        head = []
        if kind == "Averaged" and self.averaged is not None:
            head = [self.input_text("glm") + "; one block at onset = pre, the Paradigm events are not used"]
        elif kind is not None:
            head = ["GLM on: %s" % kind]
        units = self.data_units(kind)
        if units:
            head.append("data: %s (Preprocess); betas are in these units" % units)
        hrf_model = "none" if hrf_option(opts.get("hrf", "double-gamma")) == "none" else "spm"
        der = {"none": (), "time": ("time",), "time+dispersion": ("time", "dispersion")}[
            str(opts.get("derivatives", "none"))]
        if hrf_model == "none":
            der = ()
        cutoff = float(opts.get("drift_cutoff", 128.0))
        conds = sorted({str(r.get("trial_type", "n/a")) for r in ev})
        names: List[str] = []
        for c in conds:
            names.append(c)
            if hrf_model == "spm":
                names += [c + "_derivative"] * ("time" in der) + [c + "_dispersion"] * ("dispersion" in der)
        names += ["drift%d" % (i + 1) for i in range(1)] + ["constant"]
        return head + glm.describe_model(names, hrf_params=self.hrf_params(opts), hrf_model=hrf_model,
                                         drift_cutoff=1.0 / cutoff if cutoff > 0 else None,
                                         ar1=bool(opts.get("ar1", False)), derivatives=der)

    def hrf_curve(self, opts: Dict[str, Any], tr: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """(t, h) of the HRF with the entered peak/undershoot/ratio (boxcar for model none)."""
        if hrf_option(opts.get("hrf", "double-gamma")) == "none":
            t = np.arange(0.0, 32.0, 0.5)
            return t, (t < 6.0).astype(float) / 12.0
        return glm.hrf(float(tr), **self.hrf_params(opts))

    def run_glm(self, opts: Dict[str, Any]) -> threading.Thread:
        with self.input_scope("glm"):
            return self._run_glm(opts)

    def _run_glm(self, opts: Dict[str, Any]) -> threading.Thread:
        """Fit the GLM on the working data. All maps are computed; only ``opts["layers"]`` become
        layers (default: the t map of the first contrast)."""
        tr = self.need_tr(opts)
        work = self.working(tr)
        data = work.data
        self.need_events()
        events = self.shifted_events(tr=tr)
        check_events_in_run(events, int(np.shape(data)[3]), tr)
        hrf_model = "none" if hrf_option(opts.get("hrf", "double-gamma")) == "none" else "spm"
        der = {"none": (), "time": ("time",), "time+dispersion": ("time", "dispersion")}[
            str(opts.get("derivatives", "none"))]
        if hrf_model == "none":
            der = ()
        cutoff = float(opts.get("drift_cutoff", 128.0))
        hrf_params = self.hrf_params(opts)
        ar1 = bool(opts.get("ar1", False))
        conds = sorted({str(r.get("trial_type", "n/a")) for r in events})
        if not opts.get("contrasts"):
            opts = dict(opts, contrasts=default_contrasts(conds))
        self.glm_contrasts_used = [dict(c) for c in opts["contrasts"]]
        labels = {str(c["name"]): contrast_expression(c, conds) for c in opts["contrasts"]}
        mask = self.analysis_mask(data)
        kind = self.data_kind
        model_text = self.describe_glm_model(opts, events, kind)

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> Dict[str, Any]:
            ft = np.arange(np.shape(data)[3]) * float(tr)
            X, names = glm.design_matrix(ft, events, hrf_model=hrf_model, derivatives=der,
                                         drift_cutoff=1.0 / cutoff, hrf_params=hrf_params or None)
            cons = _contrast_vectors(opts, names, conds)
            fit = glm.fit_glm_4d(data, mask, X, ar1=ar1, names=names, progress=progress, cancel=cancel)
            maps = glm.result_maps(fit, mask, {n: c for n, c in cons})
            return {"fit": fit, "mask": mask, "maps": maps, "contrasts": [n for n, _ in cons],
                    "names": names, "model": model_text}

        def done(res: Dict[str, Any]) -> None:
            self.glm_result, self.glm_mask, self.glm_maps = res["fit"], res["mask"], res["maps"]
            self.glm_model, self.glm_events_used, self.glm_tr = res["model"], events, tr
            self.glm_contrasts = res["contrasts"]
            self.glm_names = res["names"]
            self.glm_kind = kind
            self.glm_working = work
            self.glm_labels = labels
            self.map_styles = {}
            out: List[Result] = []
            for key, vol in res["maps"].items():
                c, mk = key.split(":", 1)
                mk = "log10p" if mk == "-log10p" else mk
                out.append((mk, None if c == "model" else c, vol))
            self.results = out
            first = res["contrasts"][0] if res["contrasts"] else None
            for k in list(self.map_layers):  # a re-run replaces this tab's layers
                self.remove_layer(self.map_layers.pop(k))
            want = opts.get("layers")
            if want is None:
                want = [first + ":t"] if first is not None and first + ":t" in res["maps"] else []
            thr0 = float(opts.get("threshold", 0.0) or 0.0)
            if "cmap" in opts or "range_auto" in opts:  # explicit shared style (scripts)
                self.update_layers(list(want), threshold=thr0,
                                   cmap=str(opts.get("cmap", "hot")), alpha=float(opts.get("alpha", 0.7)),
                                   range_auto=bool(opts.get("range_auto", True)),
                                   range_min=opts.get("range_min"), range_max=opts.get("range_max"))
            else:  # per-layer defaults by map kind
                self.update_layers(list(want), threshold=thr0, alpha=float(opts.get("alpha", 0.7)),
                                   per_layer=True)
            self.log("all maps are computed and saved (%d maps; the map table shows any of them as a layer)"
                     % len(res["maps"]))
            self._done_status("GLM done: %d maps computed, %d shown as layers"
                              % (len(res["maps"]), len(self.map_layers)))
            self.on_change("results")

        return self.job("GLM", job, done)

    def map_keys(self) -> List[str]:
        """Layer choices of the last fit: <contrast>:<kind> in glm.MAP_KINDS order, then the model maps."""
        out: List[str] = []
        for c in self.glm_contrasts:
            out += [c + ":" + k for k in glm.MAP_KINDS if c + ":" + k in self.glm_maps]
        return out + [k for k in glm.MODEL_MAPS if k in self.glm_maps]

    def _display_volume(self, key: str, threshold: float) -> np.ndarray:
        """A GLM map as drawn: NaN outside the analysis mask for every kind (also without a threshold);
        with threshold > 0 also NaN where |z| of the map's contrast is below it (the same voxels for
        every kind of that contrast; model-level maps keep only the mask rule).

        Only the drawn layer changes: the saved NIfTI result files keep their values (0, or 1 for p,
        outside the mask)."""
        c, kind = key.split(":", 1)
        vol = np.array(self.glm_maps[key], dtype=np.float32)
        hide = np.zeros(vol.shape, dtype=bool)
        if self.glm_mask is not None and np.shape(self.glm_mask) == vol.shape:
            hide |= ~np.asarray(self.glm_mask, dtype=bool)
        if threshold > 0 and c != "model" and (c + ":z") in self.glm_maps:
            zmap = np.asarray(self.glm_maps[c + ":z"])
            if zmap.shape == vol.shape:
                hide |= np.abs(zmap) < threshold
        # NaN draws transparent in the viewer (0 would be coloured)
        vol[hide] = np.nan
        return vol

    @staticmethod
    def check_range(vmin: Any, vmax: Any) -> Tuple[float, float]:
        """(min, max) as floats; ValueError unless both are finite and min < max."""
        try:
            lo, hi = float(vmin), float(vmax)
        except (TypeError, ValueError):
            raise ValueError("range: got min %r and max %r, expected two numbers" % (vmin, vmax))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError("range: got min %g and max %g, expected finite values" % (lo, hi))
        if not lo < hi:
            raise ValueError("range: got min %g and max %g, expected min < max" % (lo, hi))
        return lo, hi

    def _shown_values(self, keys: Optional[Sequence[str]], threshold: Optional[float]) -> np.ndarray:
        keys = [k for k in (keys if keys is not None else list(self.map_layers)) if k in self.glm_maps]
        thr = self._map_threshold if threshold is None else threshold
        parts = []
        for k in keys:
            v = self._display_volume(k, thr).ravel()
            parts.append(v[np.isfinite(v)])
        if not parts or sum(p.size for p in parts) == 0:
            raise ValueError("range: got no shown map values, expected at least one shown GLM map")
        return np.concatenate(parts)

    def symmetric_range(self, keys: Optional[Sequence[str]] = None,
                        threshold: Optional[float] = None) -> Tuple[float, float]:
        """(-m, m) with m the largest |value| of the shown maps."""
        m = float(np.max(np.abs(self._shown_values(keys, threshold))))
        if m <= 0:
            raise ValueError("range: got all-zero maps, expected some non-zero values")
        return -m, m

    def data_range(self, keys: Optional[Sequence[str]] = None,
                   threshold: Optional[float] = None) -> Tuple[float, float]:
        """(1st, 99th percentile) of the non-NaN voxels of the shown maps."""
        lo, hi = np.percentile(self._shown_values(keys, threshold), [1, 99])
        return float(lo), float(hi)

    # ---- per-layer colour map and range of the GLM maps
    @property
    def map_threshold(self) -> float:
        """The |z| threshold the shown map layers were last drawn with."""
        return self._map_threshold

    def contrast_label(self, name: str) -> str:
        """The contrast's expression ("event > baseline"); the name itself when none was recorded."""
        return self.glm_labels.get(str(name), str(name))

    def contrast_name_for_label(self, label: str) -> str:
        """The contrast name behind an expression shown in a drop-down."""
        for n, lab in self.glm_labels.items():
            if lab == label:
                return n
        return label

    def map_layer_name(self, key: str) -> str:
        """Viewer layer name of a GLM map: "GLM t: event > baseline", "GLM R2: model"."""
        c, kind = key.split(":", 1)
        shown = MAP_TITLES.get(kind, kind)
        if c == "model":
            return "GLM %s: model" % shown
        return "GLM %s: %s" % (shown, self.contrast_label(c))

    def map_default_style(self, key: str) -> Dict[str, Any]:
        kind = key.split(":", 1)[1]
        cmaps = layer_cmaps(self.app)
        if kind in ("t", "z", "beta"):
            return {"cmap": _pick_cmap(cmaps, ("RdBu_r", "coolwarm", "bwr", "seismic", "jet", "hot")),
                    "auto": True, "vmin": -1.0, "vmax": 1.0}
        if kind == "p":
            return {"cmap": _pick_cmap(cmaps, ("viridis_r", "hot_r", "viridis", "hot")),
                    "auto": True, "vmin": 0.0, "vmax": 0.05}
        return {"cmap": _pick_cmap(cmaps, ("viridis", "hot", "magma")), "auto": True, "vmin": 0.0, "vmax": 1.0}

    def map_style(self, key: str) -> Dict[str, Any]:
        """The row settings of one map: cmap, auto, vmin, vmax (defaults by kind until changed)."""
        if key not in self.map_styles:
            self.map_styles[key] = self.map_default_style(key)
        return self.map_styles[key]

    def auto_window(self, key: str, threshold: Optional[float] = None) -> Tuple[float, float]:
        """The auto range of one map: symmetric (t, z, beta), 1-99 % of the shown values (most kinds),
        0..0.05 (p)."""
        kind = key.split(":", 1)[1]
        if kind == "p":
            return 0.0, 0.05
        try:
            vals = self._shown_values([key], threshold)
        except ValueError:
            return (-1.0, 1.0) if kind in ("t", "z", "beta") else (0.0, 1.0)
        if kind in ("t", "z", "beta"):
            m = float(np.max(np.abs(vals)))
            return (-m, m) if m > 0 else (-1.0, 1.0)
        lo, hi = (float(v) for v in np.percentile(vals, [1, 99]))
        return (lo, hi) if hi > lo else (lo, lo + 1.0)

    def _layer_window(self, key: str, threshold: Optional[float]) -> Tuple[str, Tuple[float, float]]:
        st = self.map_style(key)
        if st["auto"]:
            st["vmin"], st["vmax"] = self.auto_window(key, threshold)
        return st["cmap"], (float(st["vmin"]), float(st["vmax"]))

    def set_map_style(self, key: str, cmap: Optional[str] = None, auto: Optional[bool] = None,
                      vmin: Any = None, vmax: Any = None) -> None:
        """Change one map's colour map and range; only that map's layer changes, at once."""
        if key not in self.glm_maps:
            raise ValueError("map: got %r, expected one of %s" % (key, sorted(self.glm_maps)))
        st = self.map_style(key)
        if vmin is not None or vmax is not None:
            lo, hi = self.check_range(st["vmin"] if vmin is None else vmin, st["vmax"] if vmax is None else vmax)
            st["vmin"], st["vmax"] = lo, hi
            if auto is None:
                auto = False
        if cmap is not None:
            st["cmap"] = str(cmap)
        if auto is not None:
            st["auto"] = bool(auto)
        cm, win = self._layer_window(key, self._map_threshold)
        lid = self.map_layers.get(key)
        set_overlay = getattr(self.layers, "set_overlay", None)
        if lid is not None and callable(set_overlay):
            set_overlay(lid, cmap=cm, window=win)

    def update_layers(self, selected: Sequence[str], threshold: float = 0.0, cmap: str = "hot",
                      alpha: float = 0.7, range_auto: bool = True, range_min: Any = None,
                      range_max: Any = None, per_layer: bool = False) -> None:
        """Show exactly the ``selected`` GLM maps as layers (no refit): adds the new ones, removes the
        unchecked ones, replaces those whose threshold changed; the colour map and the display range
        (``range_auto`` off: window=(min, max) on every shown layer) change in place. ``per_layer``:
        every layer takes its own colour map and range (:meth:`map_style`; auto ranges are recomputed
        from the shown values) instead of the shared ``cmap`` and range."""
        window: Optional[Tuple[float, float]] = None
        if not range_auto and not per_layer:
            try:
                window = self.check_range(range_min, range_max)
            except ValueError as exc:
                self.set_status(str(exc))
                return
        selected = [k for k in selected if k in self.glm_maps]
        affine = self._affine if self._affine is not None else self.raw_image()[1]
        changed = threshold != self._map_threshold
        for key in list(self.map_layers):
            if key not in selected or (changed and key.split(":", 1)[0] != "model"):
                self.remove_layer(self.map_layers.pop(key))
        self._map_threshold = threshold
        prev = (getattr(self, "_map_cmap", None), self.range_window)
        if not per_layer:
            self.range_auto, self.range_window = bool(range_auto), window
            self._map_cmap = cmap
        set_overlay = getattr(self.layers, "set_overlay", None)
        for key in selected:
            if per_layer:
                lcmap, lwin = self._layer_window(key, threshold)
                if key in self.map_layers:
                    if callable(set_overlay):
                        set_overlay(self.map_layers[key], cmap=lcmap, window=lwin)
                    continue
                vol = self._display_volume(key, threshold)
                self.map_layers[key] = self.add_tagged(vol, affine, name=self.map_layer_name(key), kind="image",
                                                       cmap=lcmap, alpha=alpha, window=lwin)
                continue
            if key in self.map_layers:
                if callable(set_overlay) and prev != (cmap, window):  # in place: no refit, no re-add
                    set_overlay(self.map_layers[key], cmap=cmap, window=window)
                continue
            vol = self._display_volume(key, threshold)
            fields: Dict[str, Any] = {"name": self.map_layer_name(key), "kind": "image", "cmap": cmap,
                                      "alpha": alpha}
            if window is not None:
                fields["window"] = window
            self.map_layers[key] = self.add_tagged(vol, affine, **fields)
        self.on_change("layers")

    def glm_series(self, source: str, label: Any = None) -> Tuple[np.ndarray, str]:
        """Series at the crosshair, a ROI, a label or a cluster of the data the last GLM ran on (without
        a GLM, of the working data)."""
        work = self.glm_working or self.working()
        if source == "cluster":
            if self.cluster_labels is None:
                raise ValueError("cluster: got none, expected Find clusters first")
            idx = int(label) if label is not None else 1
            return (region_curve(work.data, np.asarray(self.cluster_labels) == idx, "cluster %d" % idx),
                    "cluster %d" % idx)
        return self.timeseries(source, None, label, work=work)

    def _plot_show(self, title: str, x: Sequence[float], entries: Sequence[dict],
                   markers: Optional[Sequence[dict]] = None, **kw: Any) -> bool:
        """plots.show with only the keywords the viewer's ``show`` takes (an older viewer has no markers)."""
        show = getattr(getattr(self.api, "plots", None), "show", None)
        if not callable(show):
            return False
        args = dict(kw)
        if markers:
            args["markers"] = list(markers)
        accepted = _accepted_kwargs(show)
        if accepted is not None:
            args = {k: v for k, v in args.items() if k in accepted}
        show(title, x, entries, **args)
        if kw.get("window") == CURVE_WINDOW:
            self._curve_plot = True
        return True

    def set_marker_mode(self, mode: str) -> None:
        if mode not in MARKER_MODES:
            raise ValueError("markers: got %r, expected one of %s" % (mode, ", ".join(MARKER_MODES)))
        self.marker_mode = mode

    def averaged_region(self, source: str, label: Any = None,
                        work: Optional[Working] = None) -> Optional[Dict[str, Any]]:
        """Mean and SEM across EVENTS of the Averaged data at the crosshair, a cluster, a ROI or a label.

        The crosshair uses the voxel SEM image; a region is averaged from the series the average was made
        from (Preprocessed, Motion corrected or Raw) with epochs.region_epoch_average. None when the
        series or the region is not available (older cache, the series was replaced)."""
        a = self.averaged if work is None else work.averaged
        if a is None:
            return None
        data = np.asarray(a["data"])
        n_ev = int(a.get("n_events", 0))
        if source == "crosshair":
            x, y, z = self._ijk()
            sem = a.get("sem")
            return {"time": np.asarray(a["time"], dtype=float), "mean": np.asarray(data[x, y, z, :], dtype=float),
                    "sem": None if sem is None else np.asarray(sem[x, y, z, :], dtype=float), "n_events": n_ev}
        series = self._average_series(a) if work is None else work.series
        onsets = a.get("onsets")
        tr = float(a.get("tr") or self.tr or 0.0)
        if series is None or onsets is None or tr <= 0:
            return None
        mask = self._region_mask(source, label, data.shape[:3])
        if mask is None:
            return None
        mask = mask & np.isfinite(data).any(axis=3)  # the voxels of the mean curve
        if not mask.any():
            return None
        res = epochs.region_epoch_average(series, mask, onsets, tr, pre=float(a["pre"]), post=float(a["post"]),
                                          percent=bool(a.get("percent", False)),
                                          subtract=bool(a.get("subtract", False))).get(1)
        if res is None:
            return None
        return {"time": np.asarray(res["time"], dtype=float), "mean": np.asarray(res["mean"], dtype=float),
                "sem": np.asarray(res["sem"], dtype=float), "n_events": int(res["n_events"])}

    def _region_mask(self, source: str, label: Any, shape: Sequence[int]) -> Optional[np.ndarray]:
        """Boolean region of a cluster, ROI or label on the image grid (None when it cannot be rasterised)."""
        shape = tuple(int(n) for n in shape)
        try:
            if source == "cluster":
                if self.cluster_labels is None:
                    return None
                return np.asarray(self.cluster_labels) == (int(label) if label is not None else 1)
            if source == "roi":
                rois = self.api.rois.list()
                if not rois:
                    return None
                roi = next((r for r in rois if label is not None and str(r.get("id")) == str(label)), rois[0])
                return self._roi_mask(roi, shape)
            if source == "label":
                layer = self.labels_sel[1] if self.labels_sel is not None and self.labels_sel[0] == "layer" else None
                if layer is not None and hasattr(self.layers, "get_overlay_array") \
                        and layer in {i for i, _n in self.label_layers()}:
                    vol = self.layer_array(("layer", layer, self._layer_name(layer)), "labels", shape)
                else:
                    vol = self.current_labels(shape)
                if vol is None:
                    return None
                ids = [int(label)] if label is not None else sorted(int(v) for v in np.unique(vol) if v)
                return np.isin(vol, ids) if ids else None
        except Exception as exc:  # noqa: BLE001 - no SEM rather than no plot
            logger.warning("fmri region mask: %s", exc)
        return None

    def show_time_plot(self, source: str = "crosshair", label: Any = None,
                       per_condition: bool = False) -> bool:
        """Data and fitted model (and each condition's fit) in the viewer's plot window, x = time (s).

        Data, model, time and events are those of the last GLM, whatever is shown now."""
        work = self.glm_working
        if self.glm_result is None or work is None:
            raise ValueError("GLM: run it first")
        ts, title = self.glm_series(source, label)
        n = int(self.glm_result.X.shape[0])
        if ts.shape[0] != n:
            raise ValueError("series: got %d volumes, expected %d (the data of the GLM run)" % (ts.shape[0], n))
        x = [float(v) for v in work.time]
        sem = None
        n_events = None
        averaged = work.averaged is not None
        if averaged:  # mean +- SEM across events (not across voxels)
            try:
                reg = self.averaged_region(source, label, work)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fmri averaged SEM: %s", exc)
                reg = None
            if reg is not None:
                n_events = int(reg["n_events"])
                if reg["sem"] is not None and len(reg["sem"]) == n and np.all(np.isfinite(reg["sem"])):
                    sem = [float(v) for v in reg["sem"]]
                if n_events:
                    title = "%s (n=%d events)" % (title, n_events)
        entries = [{"value": 0, "name": "data", "colour": _rgb(_COLOURS[0]),
                    "mean": [float(v) for v in ts], "sem": sem},
                   {"value": 1, "name": "fitted model", "colour": _rgb(_COLOURS[1]),
                    "mean": [float(v) for v in glm.fitted(self.glm_result, ts=ts)], "sem": None}]
        if per_condition:
            conds = sorted({str(r.get("trial_type", "n/a")) for r in self.glm_events_used})
            for i, c in enumerate(conds):
                fit = glm.condition_fit(self.glm_result, c, ts=ts)
                entries.append({"value": 2 + i, "name": "fit: %s" % c,
                                "colour": _rgb(_COLOURS[(2 + i) % len(_COLOURS)]),
                                "mean": [float(v) for v in fit], "sem": None})
        show = getattr(getattr(self.api, "plots", None), "show", None)
        if not callable(show):
            self.set_status("viewer has no plots.show (needs brkraw-viewer 0.5.0b4+)")
            return False
        # the events of the GLM count from the first frame; the axis starts at x[0]
        markers = event_markers(self.glm_events_used, self.marker_mode, -x[0], with_line=averaged)
        self._plot_show("GLM fit: %s [%s]" % (title, work.name), x, entries, markers=markers, window=CURVE_WINDOW)
        self.set_status("GLM time plot shown in the viewer")
        return True

    # ---- averages
    def timeseries(self, source: str = "crosshair", layer: Optional[str] = None,
                   label: Any = None, work: Optional[Working] = None) -> Tuple[np.ndarray, str]:
        """Time series (t,) of the crosshair voxel, a ROI (``label`` = its id, default the first) or a
        label, computed here from the working data (main thread)."""
        data = (work or self.working()).data
        if source == "crosshair":
            x, y, z = self._ijk()
            return np.asarray(data[x, y, z, :], dtype=float), "voxel %d,%d,%d" % (x, y, z)
        if source == "label":
            vol = self._label_volume(layer, data.shape[:3])
            ids = [int(label)] if label is not None else sorted(int(v) for v in np.unique(vol) if v)
            name = "label %s" % (ids[0] if ids else "")
            return region_curve(data, np.isin(vol, ids), name), name
        if source == "roi":
            rois = self.api.rois.list()
            if not rois:
                raise ValueError("roi: got none, expected a drawn ROI")
            roi = next((r for r in rois if label is not None and str(r.get("id")) == str(label)), rois[0])
            name = "ROI %s" % roi.get("id", "")
            return region_curve(data, self._roi_mask(roi, data.shape[:3]), name), name
        raise ValueError("source: got %r, expected crosshair, roi or label" % source)

    def _label_volume(self, layer: Optional[str], shape: Sequence[int]) -> np.ndarray:
        """Integer labels of ``layer`` (default: the chosen Labels layer or file) on the data grid."""
        if layer is None and self.labels_sel is not None and self.labels_sel[0] == "layer":
            return self.layer_array(self.labels_sel, "labels", shape)
        if layer is None:
            vol = self.current_labels(shape)
            if vol is None:
                raise ValueError("layer: got none, expected a label layer id")
            if np.shape(vol) != tuple(shape):
                raise ValueError("labels file: grid %s differs from the data %s" % (np.shape(vol), tuple(shape)))
            return vol
        if not hasattr(self.layers, "get_overlay_array"):
            raise ValueError("labels: this viewer cannot read a label layer, update brkraw-viewer")
        return self.layer_array(("layer", layer, self._layer_name(layer)), "labels", shape)

    def _curve_data(self, tr: float) -> Working:
        """The working data for a peri-event average; an average is not averaged again."""
        if self.data_kind == "Averaged":
            msg = ("average: the data are Averaged already, an average cannot be averaged again; "
                   "choose Raw, Motion corrected or Preprocessed")
            self.set_status(msg)
            raise ValueError(msg)
        return self.working(tr)

    def compute_average(self, opts: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        tr = self.need_tr(opts)
        work = self._curve_data(tr)
        ts, title = self.timeseries(str(opts.get("source", "crosshair")), opts.get("layer"),
                                    opts.get("label"), work=work)
        self.average = compute_averages(ts, work.events, tr, opts)
        self.average_title = title
        self.on_change("average")
        return self.average

    # ---- clusters as a label layer
    def contrast_names(self) -> List[str]:
        """Contrasts of the last GLM run, in order."""
        out: List[str] = []
        for result, label, _vol in self.results:
            if result in ("t", "z") and label and label not in out:
                out.append(str(label))
        return out

    def cluster_mask(self, shape: Sequence[int]) -> Optional[np.ndarray]:
        """GLM analysis mask combined with the chosen mask (file or layer); None when neither exists."""
        mask: Optional[np.ndarray] = None
        shape = tuple(shape)[:3]
        if self.glm_mask is not None and np.shape(self.glm_mask) == shape:
            mask = np.asarray(self.glm_mask, dtype=bool)
        try:
            um = self.user_mask(shape)
        except ValueError:
            um = None
        if um is not None and np.shape(um) == shape:
            mask = um if mask is None else (mask & um)
        return mask

    def make_clusters(self, opts: Dict[str, Any]) -> threading.Thread:
        """Threshold a z or t map of the last run into clusters; adds ONE label layer."""
        names = self.contrast_names() or list(self.glm_contrasts)
        contrast = opts.get("contrast") or (names or [None])[0]
        kind = str(opts.get("map", "z"))
        vol = next((v for r, lb, v in self.results if r == kind and lb == contrast), None)
        if vol is None:
            raise ValueError("clusters: got no %s map for contrast %r, expected a finished GLM run"
                             % (kind, contrast))
        if self._affine is None:
            self.image()
        affine = self._affine
        vox = voxel_size_from_affine(affine)
        thr = float(opts.get("threshold", 3.1))
        two = bool(opts.get("two_sided", True))
        raw_min = opts.get("min_size", 1)
        auto = isinstance(raw_min, str) and raw_min.strip().lower() == "auto"
        min_size = 1 if auto else int(float(raw_min))
        conn = int(opts.get("connectivity", 26))
        alpha = float(opts.get("alpha", 0.05))
        n_sim = int(opts.get("n_sim", 1000))
        mask = self.cluster_mask(np.shape(vol))
        absval = "|%s|" % kind if two else kind
        fit, fit_mask = self.glm_result, self.glm_mask
        if auto and (fit is None or fit_mask is None):
            raise ValueError("clusters: auto min size needs a finished GLM run (its residuals give the smoothness)")

        def done(res: Tuple[np.ndarray, List[dict], Optional[Dict[str, Any]]]) -> None:
            labels, table, extent = res
            self.cluster_extent = extent
            self.extent_text = ""
            if extent is not None:
                f = extent["fwhm_vox"]
                self.extent_text = ("auto: k >= %d voxels (FWE p<%g, FWHM %.1f x %.1f x %.1f vox, %d sims)"
                                    % (extent["k"], extent["alpha"], f[0], f[1], f[2], extent["n_sim"]))
                for row in table:
                    row["p_fwe"] = float(clusters.cluster_p(int(row["size"]), extent["max_sizes"]))
            self.cluster_selected = None
            self.cluster_info = {"contrast": contrast, "kind": kind, "abs": absval, "threshold": thr,
                                 "k": int(extent["k"]) if extent is not None else min_size}
            if not table:
                self.remove_layer(self.cluster_layer)
                self.cluster_layer = None
                self.cluster_labels = None
                self.cluster_table = []
                v = np.abs(np.asarray(vol, dtype=float)) if two else np.asarray(vol, dtype=float)
                if mask is not None:
                    v = v[mask]
                v = v[np.isfinite(v)]
                top = "%.3g" % float(v.max()) if v.size else "n/a"
                self._done_status("no clusters: max %s in the mask is %s (threshold %g)" % (absval, top, thr)
                                  + ("; " + self.extent_text if self.extent_text else ""))
                self.on_change("clusters")
                return
            self.remove_layer(self.cluster_layer)
            lid = self.add_tagged(labels, affine, name="%s clusters" % contrast, kind="label",
                                  editable=True)
            self.cluster_labels = np.asarray(labels)
            api = self.api
            colours = _cluster_colours(table)
            for row, rgb in zip(table, colours):
                set_name = getattr(api, "set_label_name", None)
                set_colour = getattr(api, "set_label_color", None)
                if callable(set_name):
                    set_name(lid, int(row["label"]), str(row["name"]))
                if callable(set_colour):
                    set_colour(lid, int(row["label"]), rgb)
                row["rgb"] = rgb
                xyz = np.asarray(affine, dtype=float) @ np.append(np.asarray(row["peak_ijk"], dtype=float), 1.0)
                row["peak_xyz"] = tuple(float(v) for v in xyz[:3])
            self.cluster_layer = lid
            self.cluster_table = table
            self._done_status("%d clusters (%s > %g, >= %d voxels)"
                              % (len(table), absval, thr, extent["k"] if extent is not None else min_size)
                              + ("; " + self.extent_text if self.extent_text else ""))
            self.on_change("clusters")

        if not auto:
            def plain_job(progress: Callable[[str, float], None], cancel: threading.Event) -> Any:
                progress("clusters", 0.0)
                return clusters.find_clusters(
                    vol, thr, two_sided=two, min_size=min_size, connectivity=conn, mask=mask,
                    voxel_size=vox) + (None,)

            return self.job("Clusters", plain_job, done)

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> Any:
            progress("smoothness", 0.0)
            fwhm = glm.residual_fwhm(fit, fit_mask, np.shape(fit_mask))
            fwhm = np.clip(np.nan_to_num(np.asarray(fwhm, dtype=float), nan=1.0, posinf=20.0), 0.01, 20.0)
            sim_mask = mask if mask is not None else np.ones(np.shape(vol), dtype=bool)
            ext = clusters.extent_threshold(sim_mask, thr, fwhm_vox=fwhm, two_sided=two, connectivity=conn,
                                            alpha=alpha, n_sim=n_sim, progress=progress, cancel=cancel)
            labels, table = clusters.find_clusters(
                vol, thr, two_sided=two, min_size=int(ext["k"]), connectivity=conn, mask=mask, voxel_size=vox)
            return labels, table, ext

        return self.job("Clusters", job, done)

    def select_cluster(self, idx: int, goto: str = "peak") -> Tuple[int, int, int]:
        """Move the crosshair to the peak (or, ``goto="centroid"``, the voxel of the cluster nearest its
        centroid) of cluster ``idx`` and remember it for the time plot."""
        if goto not in ("peak", "centroid"):
            raise ValueError("go to: got %r, expected peak or centroid" % (goto,))
        row = next((r for r in self.cluster_table if int(r["label"]) == int(idx)), None)
        if row is None:
            raise ValueError("cluster %s: got none, expected one of %s"
                             % (idx, [r["label"] for r in self.cluster_table]))
        ijk = tuple(int(v) for v in row["peak_ijk"])
        if goto == "centroid" and self.cluster_labels is not None:
            vox = np.argwhere(np.asarray(self.cluster_labels) == int(idx))
            if len(vox):
                near = vox[int(np.argmin(((vox - vox.mean(axis=0)) ** 2).sum(axis=1)))]
                ijk = tuple(int(v) for v in near)
        self.api.view.crosshair = ijk
        self.cluster_selected = int(idx)
        return ijk  # type: ignore[return-value]

    def cluster_ids(self) -> List[int]:
        return [int(r["label"]) for r in self.cluster_table]

    # ---- readable names for the drop-downs (the value stays the id / number)
    def roi_choices(self) -> List[Tuple[str, str]]:
        """(text, id) of the viewer's ROIs: "R1 (rect)"."""
        try:
            rois = list(self.api.rois.list())
        except Exception:  # noqa: BLE001 - older viewer or none drawn
            return []
        return [("%s (%s)" % (r.get("id"), r.get("shape", "roi")), str(r.get("id"))) for r in rois]

    def cluster_choices(self) -> List[Tuple[str, int]]:
        """(text, number) of the clusters: "C1 (+, 12 vox)"."""
        return [("C%d (%s, %d vox)" % (int(r["label"]), "+" if r["sign"] > 0 else "-", int(r["size"])),
                 int(r["label"])) for r in self.cluster_table]

    def label_choices(self, layer: Optional[str] = None) -> List[Tuple[str, int]]:
        """(text, value) of the labels of a label layer (default: the chosen Labels): the label's name,
        else "label #<value>"."""
        arr = None
        try:
            data, _ = self.image()
            shape = np.shape(data)[:3]
            if layer is None and self.labels_sel is not None and self.labels_sel[0] == "layer":
                layer = self.labels_sel[1]
            if layer is not None and layer in {i for i, _n in self.label_layers()}:
                arr = self.layer_array(("layer", layer, self._layer_name(layer)), "labels", shape)
            elif layer is None:
                arr = self.current_labels(shape)
        except Exception:  # noqa: BLE001 - no image or labels yet
            return []
        if arr is None:
            return []
        table: Dict[Any, Any] = {}
        if layer is not None:
            try:
                table = dict(self.api.label_table(layer) or {})
            except Exception:  # noqa: BLE001 - older viewer
                table = {}
        out = []
        for v in sorted(int(x) for x in np.unique(arr) if x > 0):
            name = str((table.get(v) or {}).get("name") or "").strip()
            out.append((name or "label #%d" % v, v))
        return out

    # ---- window averages over ROIs and labels
    def _roi_mask(self, roi: Dict[str, Any], shape: Sequence[int]) -> np.ndarray:
        """The ROI as a mask of the data grid; a clear error when it cannot be made."""
        shape = tuple(int(n) for n in shape)[:3]
        try:
            from brkraw_viewer.core.roi import roi_mask

            geometry = roi.get("geometry")
            if geometry is None:
                raise ValueError("no geometry")
            axis, index = int(roi.get("axis", 2)), int(roi.get("index", 0))
            plane = tuple(n for a, n in enumerate(shape) if a != axis)
            plane_mask = np.asarray(roi_mask(str(roi["shape"]), plane, geometry), dtype=bool)
            if not 0 <= index < shape[axis]:
                raise ValueError("slice %d is outside the data" % index)
            mask = np.zeros(shape, dtype=bool)
            sl: List[Any] = [slice(None)] * 3
            sl[axis] = index
            mask[tuple(sl)] = plane_mask
            if not mask.any():
                raise ValueError("empty mask")
            if roi.get("n") is not None and int(roi["n"]) != int(mask.sum()):
                raise ValueError("its geometry gives %d voxels, the viewer counts %d (drawn on an underlay?); "
                                 "draw it on the data" % (mask.sum(), int(roi["n"])))
        except Exception as exc:  # noqa: BLE001 - never another image or the crosshair instead
            raise ValueError("ROI %s cannot be made into a mask: %s" % (roi.get("id", ""), exc)) from exc
        return mask

    def _layer_name(self, lid: str) -> str:
        return next((n for i, n in self.label_layers() if i == lid), str(lid))

    def label_layers(self) -> List[Tuple[str, str]]:
        """(layer id, name) of the viewer's label layers."""
        try:
            return [(str(li.id), str(li.name)) for li in self.layers.list_layers()
                    if getattr(li, "kind", "") == "label"]
        except Exception:  # noqa: BLE001 - older viewer
            return []

    def source_series(self, source: str, layer: Optional[str] = None, work: Optional[Working] = None
                      ) -> List[Tuple[str, Tuple[int, int, int], np.ndarray]]:
        """Curves to average: (name, rgb, series (t,)) for the crosshair, each ROI or each label."""
        data = (work or self.working()).data
        self._values = []
        if source == "crosshair":
            x, y, z = self._ijk()
            self._values = [1]
            return [("voxel %d,%d,%d" % (x, y, z), _rgb(_COLOURS[0]), np.asarray(data[x, y, z, :], float))]
        if source == "roi":
            rois = self.api.rois.list()
            if not rois:
                raise ValueError("roi: got none, expected a drawn ROI")
            out = []
            for i, roi in enumerate(rois):
                name = "ROI %s" % roi.get("id", i + 1)
                colour = roi.get("color")
                rgb = _rgb(colour) if colour else _rgb(_COLOURS[i % len(_COLOURS)])
                out.append((name, rgb, region_curve(data, self._roi_mask(roi, data.shape[:3]), name)))
                self._values.append(i + 1)
            return out
        if source == "label":
            if not layer:
                raise ValueError("layer: got none, expected a label layer id")
            arr = self._label_volume(layer, data.shape[:3])
            table = self.api.label_table(layer)
            out = []
            for value in sorted(int(v) for v in np.unique(arr) if v > 0):
                entry = table.get(value, {})
                name = entry.get("name") or "label %d" % value
                rgb = tuple(int(c) for c in entry.get("rgb", _rgb(_COLOURS[value % len(_COLOURS)])))
                out.append((name, rgb, region_curve(data, arr == value, name)))
                self._values.append(value)
            if not out:
                raise ValueError("label layer: got no labelled voxels")
            return out
        raise ValueError("source: got %r, expected crosshair, roi or label" % source)

    def compute_window(self, opts: Dict[str, Any]) -> Dict[str, Any]:
        """Window average (onset - pre .. onset + duration + post) per ROI/label/voxel."""
        if not self.events:
            raise ValueError("events: got none, expected at least one row")
        cond = opts.get("condition")
        tr = self.need_tr(opts)
        work = self._curve_data(tr)
        events = [r for r in work.events if not cond or cond == "all" or str(r.get("trial_type")) == cond]
        if not events:
            raise ValueError("condition %r: got no events" % cond)
        entries = []
        time = None
        series_list = self.source_series(str(opts.get("source", "crosshair")), opts.get("layer"), work)
        for (name, rgb, ts), value in zip(series_list, self._values):
            res = epochs.window_average(ts, events, tr, pre=float(opts.get("pre", 2.0)),
                                        post=float(opts.get("post", 10.0)))
            time = res["time"]
            entries.append({"value": int(value), "name": name, "colour": tuple(int(c) for c in rgb), "color": "#%02x%02x%02x" % tuple(rgb), "rgb": tuple(rgb),
                            "mean": res["mean"], "sem": res["sem"], "n": res["n"]})
        durs = sorted(float(r.get("duration") or 0.0) for r in events)
        self.window = {"title": "%s window average" % (cond if cond and cond != "all" else "all events"),
                       "time": time, "entries": entries, "duration": durs[len(durs) // 2], "image": work.name,
                       "condition": cond if cond and cond != "all" else "all"}
        self.on_change("window")
        return self.window

    def show_window(self) -> bool:
        """Send the curves to the viewer's plot window; False (with a status note) when it has none."""
        if not self.window:
            raise ValueError("window average: compute it first")
        show = getattr(getattr(self.api, "plots", None), "show", None)
        if not callable(show):
            self.set_status("viewer has no plots.show (needs brkraw-viewer 0.5.0b4+); drawn in the tab")
            self.on_change("window_canvas")
            return False
        entries = [{"value": e["value"], "name": e["name"], "colour": tuple(e["colour"]),
                    "mean": [float(v) for v in e["mean"]], "sem": [float(v) for v in e["sem"]]}
                   for e in self.window["entries"]]
        win_ev = [{"onset": 0.0, "duration": float(self.window.get("duration", 0.0)),
                   "trial_type": str(self.window.get("condition", "all"))}]
        markers = event_markers(win_ev, self.marker_mode, 0.0, with_line=True)
        self._plot_show("%s [%s]" % (self.window["title"], self.window["image"]),
                        [float(v) for v in self.window["time"]], entries, markers=markers, window=CURVE_WINDOW)
        self.set_status("window average shown in the viewer")
        return True

    # ---- resting state (calculation only, on preprocessed data)
    REST_VIEW = {"alff": ("ALFF", "alff", None), "falff": ("fALFF", "falff", None),
                 "reho": ("ReHo", "reho", None), "fc_strength": ("FC strength", "fcstrength", None),
                 "seed_fc": ("seed FC", "seedfc", None)}

    def run_rest(self, opts: Dict[str, Any]) -> threading.Thread:
        self.need_tr(opts)
        if self.input_for("rest") is None:
            self.set_status(REST_MSG)
            raise ValueError(REST_MSG)
        with self.input_scope("rest"):
            return self._run_rest(opts)

    def _run_rest(self, opts: Dict[str, Any]) -> threading.Thread:
        """ALFF, fALFF, ReHo, FC strength, seed FC and the FC matrix of the Preprocessed (or Averaged) data;
        every map becomes an overlay layer ("RS ...") and a row of the Results table."""
        opts = dict(opts)
        tr = self.need_tr(opts)
        work = self.working(tr)
        data, affine = work.data, work.affine
        which = [m for m in (opts.get("metrics") or []) if m != "seed_fc"]
        seed_ts = None
        seed_name = "crosshair"
        if "seed_fc" in (opts.get("metrics") or []):
            src = opts.get("seed", "crosshair")
            if src == "crosshair":
                x, y, z = self._ijk()
                seed_ts = np.asarray(data[x, y, z, :], dtype=float)
            else:
                seed_ts, title = self.timeseries(src, opts.get("seed_layer"), opts.get("seed_label_index"),
                                                 work=work)
                seed_name = title.replace(" ", "")
        fc_in = None
        if opts.get("fc_matrix"):
            fc_in = self._fc_inputs(opts.get("fc_layer"), np.shape(data))
        if not which and seed_ts is None and fc_in is None:
            raise ValueError("metrics: got none, expected at least one")
        low, high = float(opts.get("low", 0.01)), float(opts.get("high", 0.1))
        k = int(opts.get("reho_neighbours", 27))
        restrict = bool(opts.get("mask", True))
        mask = self.analysis_mask(data) if restrict else np.ones(np.shape(data)[:3], bool)
        mask_name = self.mask_text() if restrict else "none"
        fisher = bool(opts.get("fc_fisher", False))
        label_of = {"alff": ("alff", None), "falff": ("falff", None), "reho": ("reho", "n%d" % k),
                    "fc_strength": ("fcstrength", None), "seed_fc": ("seedfc", seed_name)}

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> Tuple[Dict[str, np.ndarray], Any]:
            res = metrics.calculate(data, tr, mask, which=tuple(which), low=low, high=high,
                                    neighbours=k, seed_ts=seed_ts, progress=progress, cancel=cancel)
            fc = None
            if fc_in is not None:
                progress("FC matrix", 0.95)
                fc = self._fc_build(data, fc_in, mask, fisher, mask_name)
            return res, fc

        def done(out: Tuple[Dict[str, np.ndarray], Any]) -> None:
            res, fc = out
            keys = list(res)
            for key, vol in res.items():
                result, label = label_of[key]
                self.rest_results[key] = (result, label, vol)
                self.rest_masks[key] = mask if restrict else None
                self.rest_names[key] = self._rest_layer_name(key, seed_name)
                self.rest_style.setdefault(key, self._rest_default_style(key))
                self.rest_style[key]["show"] = False
                self.remove_layer(self.rest_layers.pop(key, None))
            if fc is not None:
                self.fc_result = fc
                for lab, why in fc["skipped"]:
                    self.log("FC matrix: label %d left out (%s)" % (lab, why))
            if keys:
                self.rest_select(keys[0], exclusive=False)
            self.on_change("rest")
            if fc is not None:
                self.on_change("fc")
            self._done_status("resting state done: %d maps%s (see the Results table)"
                              % (len(keys), " and the FC matrix" if fc is not None else ""))

        return self.job("Resting state", job, done)

    # ---- resting-state result layers
    REST_LAYER = {"alff": "RS ALFF", "falff": "RS fALFF", "reho": "RS ReHo", "fc_strength": "RS FC strength",
                  "seed_fc": "RS seed FC"}
    REST_KEYS = ("alff", "falff", "reho", "fc_strength", "seed_fc")

    def _rest_layer_name(self, key: str, seed_name: str = "") -> str:
        base = self.REST_LAYER[key]
        return "%s: %s" % (base, seed_name) if key == "seed_fc" and seed_name else base

    def rest_cmap(self, diverging: bool) -> str:
        cmaps = layer_cmaps(self.app)
        if diverging:
            return next((c for c in ("RdBu_r", "bwr", "coolwarm", "jet") if c in cmaps), cmaps[0])
        return "hot" if "hot" in cmaps else cmaps[0]

    def _rest_default_style(self, key: str) -> Dict[str, Any]:
        div = key == "seed_fc"
        return {"show": False, "cmap": self.rest_cmap(div), "vmin": -1.0 if div else None,
                "vmax": 1.0 if div else None, "auto": not div, "sym": div}

    def rest_keys(self) -> List[str]:
        """The computed maps in table order."""
        return [k for k in self.REST_KEYS if k in self.rest_results]

    def rest_volume(self, key: str) -> np.ndarray:
        """A result as drawn: NaN outside the analysis mask when Calculate restricted to it (the saved
        NIfTI files keep their values)."""
        vol = np.array(self.rest_results[key][2], dtype=np.float32)
        m = self.rest_masks.get(key)
        if m is not None and np.shape(m) == vol.shape:
            vol[~np.asarray(m, dtype=bool)] = np.nan
        return vol

    def _rest_window(self, key: str) -> Optional[Tuple[float, float]]:
        """The display range of a result; with Auto the 1-99 % range is stored back into the style."""
        st = self.rest_style[key]
        if st["auto"]:
            vals = self.rest_volume(key).ravel()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return None
            lo, hi = (float(v) for v in np.percentile(vals, [1, 99]))
        else:
            lo, hi = float(st["vmin"]), float(st["vmax"])
        if st["sym"]:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        if st["auto"] or st["sym"]:
            st["vmin"], st["vmax"] = lo, hi
        return (lo, hi) if hi > lo else None

    def _rest_add(self, key: str) -> str:
        st = self.rest_style[key]
        affine = self._affine if self._affine is not None else self.raw_image()[1]
        fields: Dict[str, Any] = {"name": self.rest_names.get(key, self.REST_LAYER[key]), "kind": "image",
                                  "cmap": st["cmap"], "alpha": 0.8}
        window = self._rest_window(key)
        if window is not None:
            fields["window"] = window
        lid = self.add_tagged(self.rest_volume(key), affine, **fields)
        self.rest_layers[key] = lid
        return lid

    def _rest_set_layer(self, lid: str, **fields: Any) -> None:
        set_overlay = getattr(self.layers, "set_overlay", None)
        if callable(set_overlay):
            try:
                set_overlay(lid, **fields)
            except Exception as exc:  # noqa: BLE001 - an older viewer without that field
                logger.warning("resting-state layer: %s", exc)

    def _rest_apply(self, key: str) -> None:
        st = self.rest_style[key]
        lid = self.rest_layers.get(key)
        if not st["show"]:  # an unchecked Show removes the layer from the Layers list
            if lid is not None:
                self.remove_layer(self.rest_layers.pop(key, None))
            return
        if lid is None:
            self._rest_add(key)
            return
        self._rest_set_layer(lid, cmap=st["cmap"], window=self._rest_window(key))

    def rest_set(self, key: str, **style: Any) -> None:
        """Change one result's layer at once: show, cmap, vmin, vmax, auto, sym (a refused range is
        reported in the status line and changes nothing)."""
        if key not in self.rest_results:
            raise ValueError("results: got %r, expected one of %s" % (key, ", ".join(self.rest_keys())))
        new = dict(self.rest_style[key])
        for k, v in style.items():
            if k not in new:
                raise ValueError("style: got %r, expected one of %s" % (k, ", ".join(sorted(new))))
            new[k] = v
        if ("vmin" in style or "vmax" in style) and "auto" not in style:
            new["auto"] = False
        if not new["auto"]:
            try:
                new["vmin"], new["vmax"] = self.check_range(new["vmin"], new["vmax"])
            except ValueError as exc:
                self.set_status(str(exc))
                self.on_change("rest_style")
                return
        self.rest_style[key] = new
        if style.get("show") and key != self.rest_visible:
            self.rest_visible = key
        self._rest_apply(key)
        self.on_change("rest_style")

    def rest_select(self, key: str, exclusive: bool = True) -> None:
        """Make one result the visible one: its layer is shown, raised to the top and selected in the
        Layers list; the other resting-state layers are removed (their Show unchecked)."""
        if key not in self.rest_results:
            raise ValueError("results: got %r, expected one of %s" % (key, ", ".join(self.rest_keys())))
        for other in self.rest_keys():
            if exclusive and other != key and self.rest_style[other]["show"]:
                self.rest_style[other]["show"] = False
                self._rest_apply(other)
        self.rest_style[key]["show"] = True
        self.remove_layer(self.rest_layers.pop(key, None))  # a fresh layer is the topmost one
        lid = self._rest_add(key)
        self.rest_visible = key
        for src in (self.api, self.layers):
            pick = getattr(src, "select_layer", None)
            if callable(pick):
                try:
                    pick(lid)
                except Exception:  # noqa: BLE001 - selection is a convenience
                    continue
                break
        self.on_change("rest_style")

    # ---- FC matrix
    def _fc_inputs(self, layer: Optional[str], shape: Sequence[int]) -> Tuple[np.ndarray, Dict[int, str], str]:
        if not layer:
            raise ValueError("FC matrix: got no label layer, expected a label layer of the viewer")
        arr = self.layer_array(("layer", layer, self._layer_name(layer)), "FC matrix", shape)
        names = {int(v): str(t) for t, v in self.label_choices(layer)}
        return arr, names, self._layer_name(layer)

    def _fc_build(self, data: np.ndarray, fc_in: Tuple[np.ndarray, Dict[int, str], str], mask: np.ndarray,
                  fisher: bool, mask_name: str) -> Dict[str, Any]:
        labels, names, layer_name = fc_in
        series, skipped = metrics.label_timeseries(data, labels, mask)
        used = sorted(series)
        if not used:
            raise ValueError("FC matrix: got no usable label, expected a label with a varying time course "
                             "inside the mask")
        matrix, _ = metrics.fc_matrix(data, labels, mask, fisher)
        band = next(([float(s["low"]), float(s["high"])] for s in reversed(self.pipeline_record or [])
                     if s.get("name") == "bandpass"), None)
        return {"matrix": matrix, "labels": used, "names": [names.get(v, "label #%d" % v) for v in used],
                "ts": np.stack([series[k] for k in used], axis=1), "fisher": bool(fisher),
                "layer": layer_name, "mask": mask_name, "band": band, "skipped": skipped}

    def compute_fc_matrix(self, opts: Dict[str, Any]) -> Dict[str, Any]:
        """The FC matrix of the working data (main thread, the matrix is small); keeps it as ``fc_result``."""
        if self.input_for("rest") is None:
            self.set_status(REST_MSG)
            raise ValueError(REST_MSG)
        with self.input_scope("rest"):
            data, _ = self.image()
            fc_in = self._fc_inputs(opts.get("fc_layer"), np.shape(data))
            restrict = bool(opts.get("mask", True))
            mask = self.analysis_mask(data) if restrict else np.ones(np.shape(data)[:3], bool)
            res = self._fc_build(data, fc_in, mask, bool(opts.get("fc_fisher", False)),
                                 self.mask_text() if restrict else "none")
        for lab, why in res["skipped"]:
            self.log("FC matrix: label %d left out (%s)" % (lab, why))
        self.fc_result = res
        self.on_change("fc")
        return res

    def fc_rows(self) -> List[List[Any]]:
        fc = self.fc_result
        if fc is None:
            raise ValueError("FC matrix: got none, expected Calculate or Plot FC matrix first")
        rows: List[List[Any]] = [[""] + list(fc["names"])]
        for name, row in zip(fc["names"], np.asarray(fc["matrix"])):
            rows.append([name] + ["nan" if not np.isfinite(v) else repr(float(v)) for v in row])
        return rows

    def fc_series_rows(self) -> List[List[Any]]:
        fc = self.fc_result
        if fc is None:
            raise ValueError("FC matrix: got none, expected Calculate or Plot FC matrix first")
        rows: List[List[Any]] = [list(fc["names"])]
        rows += [[repr(float(v)) for v in r] for r in np.asarray(fc["ts"])]
        return rows

    def fc_sidecar(self) -> Dict[str, Any]:
        fc = self.fc_result or {}
        return {"Generator": "brkraw-fmri", "LabelLayer": fc.get("layer"), "Labels": list(fc.get("labels", [])),
                "LabelNames": list(fc.get("names", [])), "FisherZ": bool(fc.get("fisher")),
                "Band": fc.get("band"), "Mask": fc.get("mask"),
                "Skipped": [{"label": int(a), "reason": b} for a, b in fc.get("skipped", [])]}

    def save_fc_csv(self, path: Any) -> Path:
        import csv

        rows = self.fc_rows()
        out = Path(path)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        self.set_status("saved %s" % out.name)
        return out

    def rest_view_names(self) -> List[str]:
        extra = [SEM_NAME] if self.averaged is not None and self.averaged.get("sem") is not None else []
        return ["Data"] + extra + [self.REST_VIEW[k][0] for k in self.REST_VIEW if k in self.rest_results]

    def rest_view(self, name: str) -> None:
        """Show a resting-state map in the Viewer tab (``Data`` goes back to the shown data)."""
        if name == "Data":
            self.sem_shown = False
            if self.data_kind == "Preprocessed" and self.preprocessed is not None:
                self.show_derived(self.preprocessed, "Preprocessed")
            elif self.data_kind == MC_NAME and self.motion_corrected is not None:
                self.show_derived(self.motion_corrected, MC_NAME)
            elif self.data_kind == "Averaged" and self.averaged is not None:
                self.show_derived(self.averaged["data"], "Averaged")
            else:
                self.close_derived()
            self.set_status("viewer shows the data")
            return
        if name == SEM_NAME and self.averaged is not None and self.averaged.get("sem") is not None:
            self.sem_shown = True
            self.show_derived(self.averaged["sem"], SEM_NAME)
            self.set_status("viewer shows the SEM of the averaged data")
            return
        for key, (label, _r, _l) in self.REST_VIEW.items():
            if label == name and key in self.rest_results:
                self.show_derived(self.rest_results[key][2], name)
                return
        raise ValueError("view: got %r, expected one of %s" % (name, ", ".join(self.rest_view_names())))

    # ---- QC
    def qc_motion(self) -> Optional[np.ndarray]:
        """Motion parameters for FD: a loaded file, else those Preprocess estimated for this data."""
        if self.motion is not None:
            return self.motion
        if self.preproc_motion is not None and self.data_kind in ("Preprocessed", MC_NAME):
            return self.preproc_motion
        return None

    def run_qc(self, opts: Dict[str, Any]) -> threading.Thread:
        with self.input_scope("qc"):
            return self._run_qc(opts)

    def _run_qc(self, opts: Dict[str, Any]) -> threading.Thread:
        self.need_tr(opts)
        data, affine = self.image()
        motion = self.qc_motion()
        vox = voxel_size_from_affine(affine)
        correct = bool(opts.get("motion_correct"))
        cmap, alpha = str(opts.get("cmap", "viridis")), float(opts.get("alpha", 0.8))
        opts = dict(opts)
        um = self.user_mask(np.shape(data))
        if um is not None:
            opts["mask_array"] = um

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> dict:
            d, m = data, motion
            progress("QC", 0.0)
            if correct:
                progress("motion correction", 0.1)
                d, m = estimate_motion(data, vox)
            if cancel.is_set():
                raise Cancelled("QC")
            progress("QC numbers", 0.6)
            res = compute_qc(d, m, opts)
            res["motion_estimated"] = correct
            return res

        def done(res: dict) -> None:
            if res.get("motion_estimated"):
                self.estimated_motion = res["motion"]
            self.qc_result = res
            self.qc_mask_name = self.mask_text()
            self.qc_cmap = cmap
            for key in self.QC_KEYS:
                self.remove_layer(self.qc_layers.pop(key, None))
                self.qc_style[key] = self._qc_default_style()
            self.layer_ids = []
            self.qc_select("tsnr")
            line = self.qc_tsnr_line()
            self._done_status("QC done: %d spikes" % len(res["spikes"]))
            if line:
                self.log(line)
            self.on_change("qc")

        return self.job("QC", job, done)

    # ---- QC map layers
    QC_KEYS = ("tsnr", "mean", "std")
    QC_LAYER = {"tsnr": "QC tSNR", "mean": "QC mean", "std": "QC SD"}
    QC_ROW = {"tsnr": "tSNR", "mean": "mean", "std": "SD"}
    qc_cmap = "viridis"

    def qc_keys(self) -> List[str]:
        """The QC maps in table order (none before Run QC)."""
        if self.qc_result is None:
            return []
        have = {m[0] for m in self.qc_result["maps"]}
        return [k for k in self.QC_KEYS if k in have]

    def _qc_default_style(self) -> Dict[str, Any]:
        cmaps = layer_cmaps(self.app)
        cm = self.qc_cmap if self.qc_cmap in cmaps else cmaps[0]
        return {"show": False, "cmap": cm, "vmin": None, "vmax": None, "auto": True, "sym": False}

    def qc_volume(self, key: str) -> np.ndarray:
        """A QC map as drawn: NaN outside the analysis mask (saved maps keep their values)."""
        res = self.qc_result
        vol = np.array(next(m[2] for m in res["maps"] if m[0] == key), dtype=np.float32)
        m = res.get("mask")
        if m is not None and np.shape(m) == vol.shape:
            vol[~np.asarray(m, dtype=bool)] = np.nan
        return vol

    def qc_tsnr_values(self) -> np.ndarray:
        """tSNR values inside the analysis mask."""
        if self.qc_result is None:
            return np.zeros(0)
        v = self.qc_volume("tsnr").ravel()
        return v[np.isfinite(v)].astype(float)

    def qc_tsnr_line(self) -> str:
        """``tSNR (inside <mask>): mean X, median Y, 5th-95th percentile A-B`` (empty before Run QC)."""
        res = self.qc_result
        if res is None:
            return ""
        s = res["summary"]
        v = self.qc_tsnr_values()
        lo, hi = (np.percentile(v, [5, 95]) if v.size else (0.0, 0.0))
        return "tSNR (inside %s): mean %.4g, median %.4g, 5th-95th percentile %.4g-%.4g" % (
            self.qc_mask_name or MASK_AUTO, s["tsnr_mean"], s["tsnr_median"], lo, hi)

    def _qc_window(self, key: str) -> Optional[Tuple[float, float]]:
        st = self.qc_style[key]
        if st["auto"]:
            vals = self.qc_volume(key).ravel()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return None
            lo, hi = (float(v) for v in np.percentile(vals, [1, 99]))
        else:
            lo, hi = float(st["vmin"]), float(st["vmax"])
        if st["sym"]:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        if st["auto"] or st["sym"]:
            st["vmin"], st["vmax"] = lo, hi
        return (lo, hi) if hi > lo else None

    def _qc_add(self, key: str) -> str:
        st = self.qc_style[key]
        affine = self._affine if self._affine is not None else self.raw_image()[1]
        fields: Dict[str, Any] = {"name": self.QC_LAYER[key], "kind": "image", "cmap": st["cmap"], "alpha": 0.8}
        window = self._qc_window(key)
        if window is not None:
            fields["window"] = window
        lid = self.add_tagged(self.qc_volume(key), affine, **fields)
        self.qc_layers[key] = lid
        self.layer_ids = list(self.qc_layers.values())
        return lid

    def _qc_apply(self, key: str) -> None:
        st = self.qc_style[key]
        lid = self.qc_layers.get(key)
        if not st["show"]:
            if lid is not None:
                self.remove_layer(self.qc_layers.pop(key, None))
                self.layer_ids = list(self.qc_layers.values())
            return
        if lid is None:
            self._qc_add(key)
            return
        self._rest_set_layer(lid, cmap=st["cmap"], window=self._qc_window(key))

    def qc_set(self, key: str, **style: Any) -> None:
        """Change one QC map's layer at once: show, cmap, vmin, vmax, auto, sym."""
        if key not in self.qc_keys():
            raise ValueError("QC maps: got %r, expected one of %s" % (key, ", ".join(self.qc_keys())))
        new = dict(self.qc_style[key])
        for k, v in style.items():
            if k not in new:
                raise ValueError("style: got %r, expected one of %s" % (k, ", ".join(sorted(new))))
            new[k] = v
        if ("vmin" in style or "vmax" in style) and "auto" not in style:
            new["auto"] = False
        if not new["auto"]:
            try:
                new["vmin"], new["vmax"] = self.check_range(new["vmin"], new["vmax"])
            except ValueError as exc:
                self.set_status(str(exc))
                self.on_change("qc_style")
                return
        self.qc_style[key] = new
        if style.get("show"):
            self.qc_visible = key
        self._qc_apply(key)
        self.on_change("qc_style")

    def qc_select(self, key: str) -> None:
        """Show one QC map: raised to the top and selected in the Layers list; other QC layers are hidden."""
        if key not in self.qc_keys():
            raise ValueError("QC maps: got %r, expected one of %s" % (key, ", ".join(self.qc_keys())))
        for other in self.qc_keys():
            if other != key and self.qc_style[other]["show"]:
                self.qc_style[other]["show"] = False
                self._qc_apply(other)
        self.qc_style[key]["show"] = True
        self.remove_layer(self.qc_layers.pop(key, None))
        lid = self._qc_add(key)
        self.qc_visible = key
        for src in (self.api, self.layers):
            pick = getattr(src, "select_layer", None)
            if callable(pick):
                try:
                    pick(lid)
                except Exception:  # noqa: BLE001 - selection is a convenience
                    continue
                break
        self.on_change("qc_style")

    # ---- motion parameters view
    def motion_params(self) -> Optional[np.ndarray]:
        """(t, 6) parameters to show: a loaded file, else the latest estimate (Preprocess or QC)."""
        for par in (self.motion, self.estimated_motion, self.preproc_motion):
            if par is not None:
                return np.asarray(par, dtype=float)
        return None

    def motion_series(self, radius_mm: float = 5.0) -> Optional[Dict[str, Any]]:
        """translations (mm), rotations (deg) with labels, FD (mm) and x (s, or volumes without a TR)."""
        par = self.motion_params()
        if par is None:
            return None
        out = dict(motion_mod.plot_data(par))
        out["fd"] = np.asarray(qc.framewise_displacement(par, float(radius_mm)), dtype=float)
        n = int(par.shape[0])
        tr = float(self.tr) if self.tr else None
        out["x"] = np.arange(n) * (tr if tr else 1.0)
        out["x_label"] = "time (s)" if tr else "volume"
        return out

    def _motion_shift(self, n: int) -> float:
        """Seconds to move onsets earlier for parameters of ``n`` volumes: the discarded volumes when the
        parameters cover the run after discarding (Preprocess), 0 for a file that covers the whole run."""
        if not self.discarded or not self.tr:
            return 0.0
        try:
            n_raw = int(np.shape(self.raw_image()[0])[3])
        except Exception:  # noqa: BLE001
            return 0.0
        return float(self.discarded) * float(self.tr) if n == n_raw - int(self.discarded) else 0.0

    def show_motion_plot(self, radius_mm: float = 5.0) -> bool:
        """Send the 6 motion parameters and FD to the viewer's plot window (markers from the paradigm)."""
        ms = self.motion_series(radius_mm)
        if ms is None:
            msg = "motion: got none, expected a Preprocess motion correction or a loaded motion file"
            self.set_status(msg)
            raise ValueError(msg)
        show = getattr(getattr(self.api, "plots", None), "show", None)
        if not callable(show):
            self.set_status("viewer has no plots.show (needs brkraw-viewer 0.5.0b4+)")
            return False
        x = [float(v) for v in ms["x"]]
        entries = []
        for i, lab in enumerate(ms["translation_labels"]):
            entries.append({"value": i, "name": lab, "colour": _rgb(_COLOURS[i % len(_COLOURS)]),
                            "mean": [float(v) for v in ms["translations"][:, i]], "sem": None})
        for i, lab in enumerate(ms["rotation_labels"]):
            entries.append({"value": 3 + i, "name": lab, "colour": _rgb(_COLOURS[(3 + i) % len(_COLOURS)]),
                            "mean": [float(v) for v in ms["rotations"][:, i]], "sem": None})
        markers: List[Dict[str, Any]] = []
        if self.tr and self.events:
            markers = event_markers(self.events, self.marker_mode, self._motion_shift(len(x)))
        self._plot_show("Motion parameters", x, entries, markers=markers, window="motion",
                        x_label=ms["x_label"], y_label="mm / deg")
        fd_entry = [{"value": 0, "name": "FD (mm)", "colour": _rgb(_COLOURS[0]),
                     "mean": [float(v) for v in ms["fd"]], "sem": None}]
        self._plot_show("Framewise displacement", x, fd_entry, markers=markers, window="fd",
                        x_label=ms["x_label"], y_label="FD (mm)")
        self.set_status("motion parameters and FD shown in the viewer")
        return True

    # ---- QC report
    def save_qc_report(self, fmt: str = "pdf") -> Optional[threading.Thread]:
        with self.input_scope("qc"):
            return self._save_qc_report(fmt)

    def _save_qc_report(self, fmt: str = "pdf") -> Optional[threading.Thread]:
        """Write ``<scan>_qc.pdf`` (or .png) with qc.report to the output folder of Save results."""
        fmt = str(fmt).lower().lstrip(".")
        if fmt not in ("pdf", "png"):
            raise ValueError("format: got %r, expected pdf or png" % fmt)
        if self.external:
            msg = "saving is disabled for an external image"
            self.set_status(msg)
            raise ValueError(msg)
        res = self.qc_result
        if res is None:
            msg = "QC report: run QC first"
            self.set_status(msg)
            raise ValueError(msg)
        try:
            qc._import_mpl()
        except ImportError:
            self.set_status(REPORT_MSG)
            return None
        tr = self.need_tr()
        data, _affine = self.image()
        um = self.user_mask(np.shape(data))
        mask = um if um is not None else preprocess.intensity_mask(data)
        base = self.api.output_base(subdir=self._subdir())
        path = outputs.result_path(base, "qc", ext="." + fmt)
        if path.exists() and not self.confirm("%s exists.\nOverwrite?" % path):
            self.set_status("QC report not written (file exists)")
            return None
        tsnr_map = next((v for n, _lb, v in res["maps"] if n == "tsnr"), None)
        steps = [st["name"] for st in self.pipeline_record] if self.data_kind != "Raw" else []
        import datetime
        info = {"scan": Path(base).name, "date": datetime.date.today().isoformat(),
                "preprocessing": ", ".join(steps) if steps else "none (%s data)" % self.data_kind}
        motion, fd, dvars = res.get("motion"), res.get("fd"), res.get("dvars")

        def job(progress: Callable[[str, float], None], cancel: threading.Event) -> Path:
            progress("QC report", 0.2)
            path.parent.mkdir(parents=True, exist_ok=True)
            qc.report(data, mask, tr, motion=motion, fd=fd, dvars=dvars, tsnr=tsnr_map,
                      title="QC report: %s" % info["scan"], info=info, out_path=str(path))
            return path

        def done(p: Path) -> None:
            self._done_status("QC report saved: %s" % p)
            self.on_change("report")

        return self.job("QC report", job, done)

    # ---- save
    def _subdir(self) -> Optional[str]:
        try:
            from brkraw.core import config as config_core
            cfg = config_core.resolve_config(root=None) or {}
            sec = cfg.get("fmri") or {}
            value = sec.get("output_dir") if isinstance(sec, dict) else None
            return value.strip() if isinstance(value, str) and value.strip() else None
        except Exception:  # noqa: BLE001 - config is optional
            return None

    def _nifti_folder(self) -> Path:
        """Convert output folder joined with ``fmri.output_dir``; no layout sub-folders."""
        import os
        api = self.api
        try:
            plain = Path(str(api.output_base()))
            probe = Path(str(api.output_base(subdir="_brkraw_fmri_probe_")))
            root = Path(os.path.commonpath([str(plain), str(probe)]))
        except Exception:  # noqa: BLE001 - no scan shown, or no common root
            root = Path.cwd()
        sub = self._subdir()
        return root / sub if sub else root

    def save(self, only: Optional[str] = None) -> List[Path]:
        """Write the results (GLM maps: all of them, not only those shown); ``only="rest"`` writes the
        resting-state maps alone. An existing file needs the user's confirmation (``confirm``)."""
        if self.external:
            msg = "saving is disabled for an external image"
            self.set_status(msg)
            raise ValueError(msg)
        if only == "rest":
            if not self.rest_results and self.fc_result is None:
                raise ValueError("results: got no resting-state maps, expected a finished Calculate")
        elif (not self.results and not self.rest_results and self.fc_result is None and self.qc_result is None and not self.average
              and self.estimated_motion is None):
            raise ValueError("results: got none, expected a finished run")
        api = self.api
        base = api.output_base(subdir=self._subdir())
        opts = api.output_options()
        compress = bool(opts.get("compress", True))
        affine = self._affine if self._affine is not None else self.image()[1]
        written: List[Path] = []
        sidecar = {"Generator": "brkraw-fmri", "Source": "viewer"} if opts.get("sidecar") else None
        if getattr(self, "pipeline_record", None) and sidecar is not None:
            sidecar["Preprocessing"] = self.pipeline_record

        def attempt(fn: Callable[[bool], Path]) -> None:
            try:
                written.append(fn(False))
            except FileExistsError as exc:
                if self.confirm("%s\nOverwrite?" % exc):
                    written.append(fn(True))

        motion_done = False
        maps = list(self.rest_results.values()) if only == "rest" else (
            list(self.results) + list(self.rest_results.values()))
        for result, label, vol in maps:
            attempt(lambda ow, r=result, lb=label, v=vol: outputs.write_map(
                v, affine, base, r, sidecar=sidecar, compress=compress, overwrite=ow, label=lb))
        if self.fc_result is not None:
            attempt(lambda ow: outputs.write_csv(self.fc_rows(), base, "fc_matrix", overwrite=ow))
            attempt(lambda ow: outputs.write_csv(self.fc_series_rows(), base, "fc_timeseries", overwrite=ow))
            attempt(lambda ow: outputs.write_table(self.fc_sidecar(), base, "fc_matrix.json", overwrite=ow))
        if only == "rest":
            self.set_status("saved %d files" % len(written))
            return written
        if self.qc_result is not None:
            for result, label, vol in self.qc_result["maps"]:
                attempt(lambda ow, r=result, lb=label, v=vol: outputs.write_map(
                    v, affine, base, r, sidecar=sidecar, compress=compress, overwrite=ow, label=lb))
            attempt(lambda ow: outputs.write_table(self.qc_result["summary"], base, "qc.json",
                                                   overwrite=ow))
            if self.qc_result["fd"] is not None or self.qc_result["dvars"] is not None:
                rows = []
                fd = self.qc_result["fd"]
                par = self.qc_result.get("motion")
                for i, dv in enumerate(self.qc_result["dvars"]):
                    row: Row = {"volume": i}
                    if par is not None:
                        row.update({c: float(par[i, j]) for j, c in enumerate(_MOTION_COLS)})
                    row["fd"] = None if fd is None else float(fd[i])
                    row["dvars"] = float(dv)
                    rows.append(row)
                attempt(lambda ow, r=rows: outputs.write_table(r, base, "motion.tsv", overwrite=ow))
                motion_done = True
        if self.estimated_motion is not None and not motion_done:
            rows = [{"volume": i, **{c: float(v) for c, v in zip(_MOTION_COLS, par)}}
                    for i, par in enumerate(self.estimated_motion)]
            attempt(lambda ow: outputs.write_table(rows, base, "motion.tsv", overwrite=ow))
        for cond, res in self.average.items():
            rows = [{"time": float(t), "mean": float(m), "sem": float(s)}
                    for t, m, s in zip(res["time"], res["mean"], res["sem"])]
            attempt(lambda ow, c=cond, r=rows: outputs.write_table(r, base, "average.tsv",
                                                                   overwrite=ow, label=c))
        self.set_status("saved %d files" % len(written))
        return written


# --------------------------------------------------------------------------- Tk widgets
def _hist_plot(canvas: Any, values: np.ndarray, title: str, mean: Optional[float] = None, bins: int = 40) -> None:
    """Histogram of ``values`` on a Tk canvas through the line-plot helper (a step outline; the mean marked)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        _line_plot(canvas, [], "%s: no values" % title)
        return
    counts, edges = np.histogram(v, bins=bins)
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(counts, 2).astype(float)
    _line_plot(canvas, [(xs, ys, None, _COLOURS[0])], "%s histogram (n=%d)" % (title, v.size),
               [float(mean)] if mean is not None else ())


def _line_plot(canvas: Any, series: Sequence[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]],
               title: str = "", marks: Sequence[float] = ()) -> None:
    """Draw (x, y, optional SEM band, colour) series on a Tk canvas."""
    canvas.delete("all")
    w = int(canvas.winfo_reqwidth()) if not canvas.winfo_width() > 1 else int(canvas.winfo_width())
    h = int(canvas.winfo_reqheight()) if not canvas.winfo_height() > 1 else int(canvas.winfo_height())
    mr, mt, mb = 10, 20, 22
    xs = [np.asarray(s[0], float) for s in series if len(s[0])]
    if not xs:
        canvas.create_text(w // 2, h // 2, text=title or "no data")
        return
    ys = []
    for _, y, band, _c in series:
        y = np.asarray(y, float)
        ys.append(y[np.isfinite(y)])
        if band is not None:
            b = np.asarray(band, float)
            ok = np.isfinite(b) & np.isfinite(y)
            ys.append((y + b)[ok])
            ys.append((y - b)[ok])
    ys = [v for v in ys if v.size]
    x0, x1 = min(v.min() for v in xs), max(v.max() for v in xs)
    y0, y1 = (min(v.min() for v in ys), max(v.max() for v in ys)) if ys else (0.0, 1.0)
    if x1 == x0:
        x1 = x0 + 1.0
    if y1 == y0:
        y1 = y0 + 1.0

    ylabels = ("%.3g" % y0, "%.3g" % y1)
    try:
        import tkinter.font as _tkfont
        _font = _tkfont.nametofont("TkDefaultFont")
        tw = max(int(_font.measure(t)) for t in ylabels)
    except Exception:
        tw = 7 * max(len(t) for t in ylabels)
    ml = tw + 10  # y labels sit left of the frame, margin sized from the label text width

    def px(x: float) -> float:
        return ml + (x - x0) / (x1 - x0) * max(w - ml - mr, 1)

    def py(y: float) -> float:
        return h - mb - (y - y0) / (y1 - y0) * max(h - mt - mb, 1)

    canvas.create_rectangle(ml, mt, w - mr, h - mb, outline="#888")
    canvas.create_text(w // 2, 9, text=title)
    canvas.create_text(ml, h - mb + 3, text="%.3g" % x0, anchor="nw")
    canvas.create_text(w - mr, h - mb + 3, text="%.3g" % x1, anchor="ne")
    canvas.create_text(ml - 4, h - mb, text=ylabels[0], anchor="se")
    canvas.create_text(ml - 4, mt, text=ylabels[1], anchor="ne")
    for xm in marks:
        if x0 <= xm <= x1:
            canvas.create_line(px(xm), mt, px(xm), h - mb, fill="#d33", dash=(2, 2))
    for x, y, band, colour in series:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if band is not None:
            b = np.asarray(band, float)
            if np.isfinite(b).all() and len(x) > 1:
                up = [(px(a), py(c + d)) for a, c, d in zip(x, y, b)]
                dn = [(px(a), py(c - d)) for a, c, d in zip(x[::-1], y[::-1], b[::-1])]
                pts = [v for p in up + dn for v in p]
                canvas.create_polygon(*pts, fill=colour, stipple="gray25", outline="")
        pts = [v for a, c in zip(x, y) if np.isfinite(c) for v in (px(a), py(c))]
        if len(pts) >= 4:
            canvas.create_line(*pts, fill=colour, width=1.5)


# --------------------------------------------------------------------------- FC matrix figure
def fc_vmax(matrix: np.ndarray, fisher: bool) -> float:
    """Half range of the colour scale: 1 for r, the largest |z| (symmetric) for Fisher z."""
    if not fisher:
        return 1.0
    vals = np.abs(np.asarray(matrix, dtype=float))
    vals = vals[np.isfinite(vals)]
    return float(vals.max()) if vals.size and vals.max() > 0 else 1.0


def fc_rgb(values: np.ndarray, vmax: float) -> np.ndarray:
    """Diverging colours (blue - white - red) of ``values`` in -vmax..vmax as uint8 (..., 3); NaN is grey."""
    v = np.clip(np.asarray(values, dtype=float) / max(float(vmax), 1e-12), -1.0, 1.0)
    out = np.empty(v.shape + (3,), dtype=float)
    neg, pos = v < 0, v >= 0
    a = np.abs(np.where(np.isfinite(v), v, 0.0))
    out[..., 0] = np.where(neg, 255 * (1 - a), 255)
    out[..., 1] = 255 * (1 - a)
    out[..., 2] = np.where(pos, 255 * (1 - a), 255)
    out[~np.isfinite(v)] = 200.0
    return np.rint(out).astype(np.uint8)


def _png_bytes(rgb: np.ndarray) -> bytes:
    import struct
    import zlib

    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def write_fc_png(path: Any, fc: Dict[str, Any], use_matplotlib: bool = True) -> Path:
    """Write the FC matrix figure as PNG: with matplotlib (labels, colour bar) when installed, else the
    heatmap with its colour bar drawn with numpy alone."""
    matrix = np.asarray(fc["matrix"], dtype=float)
    vmax = fc_vmax(matrix, bool(fc.get("fisher")))
    out = Path(path)
    if use_matplotlib:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError:
            pass
        else:
            n = len(fc["names"])
            side = max(4.0, min(14.0, 0.35 * n + 2.5))
            fig = Figure(figsize=(side, side * 0.9))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(1, 1, 1)
            im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(fc["names"], rotation=90, fontsize=7)
            ax.set_yticklabels(fc["names"], fontsize=7)
            fig.colorbar(im, ax=ax, label="Fisher z" if fc.get("fisher") else "r")
            fig.tight_layout()
            fig.savefig(str(out), format="png", dpi=150)
            return out
    n = matrix.shape[0]
    cell = max(1, 400 // max(n, 1))
    img = np.kron(fc_rgb(matrix, vmax), np.ones((cell, cell, 1), dtype=np.uint8))
    bar = fc_rgb(np.linspace(vmax, -vmax, img.shape[0])[:, None] * np.ones((1, 16)), vmax)
    gap = np.full((img.shape[0], 8, 3), 255, dtype=np.uint8)
    out.write_bytes(_png_bytes(np.concatenate([img, gap, bar], axis=1)))
    return out


def open_fc_window(root: Any, ctl: Any, previous: Any = None) -> Any:
    """The FC matrix window (one instance: pass the previous one back to refresh it)."""
    import tkinter as tk
    from tkinter import filedialog, ttk

    if previous is not None and previous.winfo_exists():
        previous.refresh()
        previous.deiconify()
        previous.lift()
        return previous
    top = tk.Toplevel(root)
    top.title("FC matrix")
    top.geometry("640x600")
    top.minsize(320, 300)
    try:
        from brkraw_viewer.ui.assets import apply_window_icon

        apply_window_icon(top)
    except Exception:  # noqa: BLE001 - a viewer without the icon helper
        pass
    top.rowconfigure(0, weight=1)
    top.columnconfigure(0, weight=1)
    canvas = tk.Canvas(top, background="white", highlightthickness=0)
    canvas.grid(row=0, column=0, columnspan=3, sticky="nsew")
    status = tk.StringVar(value="")
    ttk.Label(top, textvariable=status, anchor="w").grid(row=1, column=0, sticky="ew", padx=4, pady=3)
    state: Dict[str, Any] = {"geom": None, "images": []}

    def draw(_e: Any = None) -> None:
        fc = ctl.fc_result
        canvas.delete("all")
        state["geom"] = None
        if fc is None:
            canvas.create_text(20, 20, anchor="nw", text="no FC matrix yet")
            return
        matrix = np.asarray(fc["matrix"], dtype=float)
        n = matrix.shape[0]
        vmax = fc_vmax(matrix, bool(fc.get("fisher")))
        names = list(fc["names"])
        w, h = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 200)
        font_h = 12
        left = min(150, 8 + 7 * max((len(s) for s in names), default=1))
        topm = left
        bar_w, right = 16, 70
        side = max(n, min(w - left - right, h - topm - 10))
        cell = max(1, side // n)
        size = cell * n
        rgb = fc_rgb(matrix, vmax)
        img = tk.PhotoImage(data=b"P6 %d %d 255\n" % (n, n) + rgb.tobytes(), format="PPM").zoom(cell, cell)
        bar_rgb = fc_rgb(np.linspace(vmax, -vmax, size)[:, None] * np.ones((1, bar_w)), vmax)
        bar = tk.PhotoImage(data=b"P6 %d %d 255\n" % (bar_w, size) + bar_rgb.tobytes(), format="PPM")
        state["images"] = [img, bar]
        canvas.create_image(left, topm, anchor="nw", image=img)
        bx = left + size + 14
        canvas.create_image(bx, topm, anchor="nw", image=bar)
        for v, y in ((vmax, topm), (0.0, topm + size // 2), (-vmax, topm + size)):
            canvas.create_text(bx + bar_w + 4, y, anchor="w", text="%.3g" % v, font=("TkDefaultFont", 8))
        skip = max(1, int(np.ceil(font_h / cell)))
        for i, name in enumerate(names):
            if i % skip:
                continue
            c = topm + i * cell + cell / 2
            canvas.create_text(left - 4, c, anchor="e", text=name, font=("TkDefaultFont", 8))
            try:
                canvas.create_text(left + i * cell + cell / 2, topm - 4, anchor="w", text=name, angle=90,
                                   font=("TkDefaultFont", 8))
            except tk.TclError:  # a Tk without text rotation
                pass
        state["geom"] = (left, topm, cell, n)

    def motion(e: Any) -> None:
        geom, fc = state["geom"], ctl.fc_result
        if geom is None or fc is None:
            return
        left, topm, cell, n = geom
        j, i = int((e.x - left) // cell), int((e.y - topm) // cell)
        if 0 <= i < n and 0 <= j < n:
            v = float(np.asarray(fc["matrix"])[i, j])
            status.set("%s x %s: %s = %s" % (fc["names"][i], fc["names"][j],
                                             "z" if fc.get("fisher") else "r", "nan" if v != v else "%.4f" % v))
        else:
            status.set("")

    def save_png() -> None:
        path = filedialog.asksaveasfilename(parent=top, defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path and ctl.fc_result is not None:
            write_fc_png(path, ctl.fc_result)
            status.set("saved %s" % Path(path).name)

    def save_csv() -> None:
        path = filedialog.asksaveasfilename(parent=top, defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            ctl.save_fc_csv(path)
            status.set("saved %s" % Path(path).name)

    ttk.Button(top, text="Save", command=save_png).grid(row=1, column=1, sticky="e", padx=2, pady=3)
    ttk.Button(top, text="Save CSV", command=save_csv).grid(row=1, column=2, sticky="e", padx=(2, 6), pady=3)
    canvas.bind("<Configure>", draw)
    canvas.bind("<Motion>", motion)
    top.refresh = draw  # type: ignore[attr-defined]
    top.fc_canvas = canvas  # type: ignore[attr-defined]
    top.fc_status = status  # type: ignore[attr-defined]
    top.fc_save_buttons = [w for w in top.winfo_children() if w.winfo_class() == "TButton"]  # type: ignore[attr-defined]
    draw()
    return top


class FmriViewerHook:
    """Viewer hook: ``name`` and ``build_tab(parent, app)`` (see brkraw-viewer docs/dev/hooks.md)."""

    name = "fMRI"

    def __init__(self) -> None:
        self.controllers: List[FmriController] = []

    def build_tab(self, parent: Any, app: Any) -> Any:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        root = ttk.Frame(parent)
        ctl = FmriController(app, confirm=lambda m: messagebox.askyesno("fMRI", m, parent=root))
        self.controllers.append(ctl)
        root.fmri_controller = ctl  # type: ignore[attr-defined]
        PAD = {"padx": 3, "pady": 2}

        tr_var, hdr_var, status_var = tk.StringVar(value=""), tk.StringVar(value=""), tk.StringVar(value="")
        nii_var, data_var = tk.StringVar(value=""), tk.StringVar(value="Raw")

        # ---- top bar: TR, data source, working data, save, status
        top = ttk.Frame(root)
        top.pack(fill="x", padx=4, pady=(4, 0))
        ttk.Label(top, text="Volume TR (s)").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Entry(top, textvariable=tr_var, width=7).grid(row=0, column=1, sticky="w", **PAD)
        ttk.Label(top, textvariable=hdr_var).grid(row=0, column=2, sticky="w", **PAD)
        use_btn = ttk.Button(top, text="Use", width=5, command=lambda: ctl.use_header_tr())
        use_btn.grid(row=0, column=3, sticky="w", **PAD)
        use_btn.state(["disabled"])
        ttk.Label(top, text="Data source").grid(row=1, column=0, sticky="w", **PAD)
        srcf = ttk.Frame(top)
        srcf.grid(row=1, column=1, columnspan=4, sticky="w")
        ttk.Button(srcf, text="NIfTI file...", command=lambda: guarded_browse("data")).pack(side="left", **PAD)
        ttk.Label(srcf, textvariable=nii_var).pack(side="left", **PAD)
        mk = ttk.Frame(top)
        mk.grid(row=3, column=0, columnspan=5, sticky="w")
        mask_var, mask_val = tk.StringVar(value=MASK_AUTO), tk.StringVar(value="")
        labels_var = tk.StringVar(value=LABELS_NONE)
        def _tooltip(widget: Any, text: str) -> None:
            wins: List[Any] = []

            def show(e: Any) -> None:
                while wins:
                    wins.pop().destroy()
                w = tk.Toplevel(widget)
                w.wm_overrideredirect(True)
                w.wm_geometry("+%d+%d" % (e.x_root + 12, e.y_root + 12))
                ttk.Label(w, text=text, wraplength=360, justify="left", relief="solid", padding=4).pack()
                wins.append(w)

            def hide(_e: Any = None) -> None:
                while wins:
                    wins.pop().destroy()

            widget.bind("<Enter>", show)
            widget.bind("<Leave>", hide)
            widget.tooltip_text = text

        mask_help = ttk.Label(mk, text="Mask")
        mask_help.pack(side="left", **PAD)
        mask_box = ttk.Combobox(mk, textvariable=mask_var, values=(MASK_AUTO, MASK_FILE), width=18,
                                state="readonly", postcommand=lambda: refresh_mask_lists())
        mask_box.pack(side="left", **PAD)
        mask_value_lbl = ttk.Label(mk, text="Mask value")
        mask_value_lbl.pack(side="left", **PAD)
        ttk.Entry(mk, textvariable=mask_val, width=5).pack(side="left", **PAD)
        atlas_lbl = ttk.Label(mk, text="Atlas (ROIs)")
        atlas_lbl.pack(side="left", **PAD)
        labels_box = ttk.Combobox(mk, textvariable=labels_var, values=(LABELS_NONE, MASK_FILE), width=18,
                                  state="readonly", postcommand=lambda: refresh_mask_lists())
        labels_box.pack(side="left", **PAD)
        _tooltip(mask_help, "GLM, Resting state and QC run only inside the mask; saved maps are 0 outside. "
                 "auto (intensity) builds one from the signal; a file or a label layer can be chosen.")
        _tooltip(mask_value_lbl, "With a label layer as Mask: empty = every non-zero voxel, "
                 "a number = only that label value.")
        _tooltip(atlas_lbl, "A label volume for region-wise work (FC between regions, ROI time series and "
                 "averages, label seeds). It does not restrict the analysis like Mask.")
        restrict_text = tk.StringVar(value="restrict to mask: %s" % MASK_AUTO)

        def sync_restrict_text(*_a: Any) -> None:
            name = mask_var.get()
            restrict_text.set("restrict to mask: %s" % (ctl.mask_text() if name == MASK_FILE else name))

        mask_var.trace_add("write", sync_restrict_text)

        marker_var = tk.StringVar(value="bands")
        marker_lbl = ttk.Label(mk, text="Plot markers")
        marker_lbl.pack(side="left", **PAD)
        marker_box = ttk.Combobox(mk, textvariable=marker_var, values=MARKER_MODES, width=8, state="readonly")
        marker_box.pack(side="left", **PAD)
        _tooltip(marker_lbl, "How paradigm events are drawn on time-series and motion plots: bands = event spans "
                 "(onset..onset+duration), lines = onset lines, off = none.")
        marker_box.bind("<<ComboboxSelected>>", lambda e: guarded(lambda: ctl.set_marker_mode(marker_var.get())))
        ttk.Label(top, text="View").grid(row=2, column=0, sticky="w", **PAD)
        data_box = ttk.Combobox(top, textvariable=data_var, values=("Raw",), width=18, state="readonly")
        data_box.grid(row=2, column=1, columnspan=2, sticky="w", **PAD)
        data_box.bind("<<ComboboxSelected>>", lambda e: guarded(lambda: ctl.select_data(data_var.get())))
        save_btn = ttk.Button(top, text="Save all results...", command=lambda: guarded(ctl.save))
        _tooltip(save_btn, "Writes every finished result to the Convert tab's output folder: GLM maps (all, not only "
                 "the shown one), resting-state maps and FC tables (fc_matrix.csv, fc_timeseries.csv, fc_matrix.json), "
                 "QC maps, qc.json and motion.tsv, and averages (average.tsv). Asks before overwriting.")
        save_btn.grid(row=2, column=3, columnspan=2, sticky="w", **PAD)
        # bottom bar (fixed, shared by every sub-tab): packed before the notebook so it keeps the bottom edge
        bottom = ttk.Frame(root)
        bottom.pack(side="bottom", fill="x", padx=4, pady=(2, 4))
        bottom.columnconfigure(0, weight=1)
        shared_bar = ttk.Progressbar(bottom, maximum=100)
        shared_bar.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Label(bottom, textvariable=status_var, width=30, anchor="w").grid(row=0, column=1, sticky="w", padx=4)
        shared_run = ttk.Button(bottom, text="Run")
        shared_run.grid(row=0, column=2, sticky="e", padx=2)
        shared_cancel = ttk.Button(bottom, text="Cancel", width=8, command=ctl.cancel)
        shared_cancel.grid(row=0, column=3, sticky="e", padx=2)
        shared_cancel.state(["disabled"])
        log_btn = ttk.Button(bottom, text="Log", width=6, command=lambda: ctl.open_log())
        log_btn.grid(row=0, column=4, sticky="e", padx=(2, 0))
        hint_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=hint_var, foreground=GREY, wraplength=520, justify="left").grid(
            row=1, column=0, columnspan=5, sticky="w")
        if not ctl.has_log_window():
            log_btn.grid_remove()
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=2, pady=2)
        tab_actions: Dict[str, Dict[str, Any]] = {}

        run_buttons: List[Tuple[Any, Optional[Callable[[], bool]]]] = []
        input_boxes: Dict[str, Tuple[Any, Any]] = {}
        seed_boxes: List[Any] = []

        def num(var: Any, default: float) -> float:
            try:
                return float(var.get())
            except (ValueError, tk.TclError):
                return default

        def browse(kind: str) -> None:
            path = filedialog.askopenfilename(parent=root, filetypes=[("NIfTI", "*.nii *.nii.gz")])
            if not path:
                return
            if kind == "data":
                ctl.load_nifti(path)
                nii_var.set(Path(path).name)
            else:
                (ctl.load_mask if kind == "mask" else ctl.load_labels)(path)
                refresh_mask_lists()

        def mask_value() -> Optional[int]:
            txt = mask_val.get().strip()
            if not txt:
                return None
            try:
                return int(float(txt))
            except ValueError:
                raise ValueError("mask label: got %r, expected a number or empty" % txt)

        def refresh_mask_lists() -> None:
            mask_box.configure(values=tuple(ctl.mask_choices()))
            labels_box.configure(values=tuple(ctl.labels_choices()))
            mask_var.set(ctl.mask_text())
            sync_restrict_text()
            labels_var.set(ctl.labels_text())
            names = tuple(n for _i, n in ctl.label_layers())
            for box in seed_boxes:
                box.configure(values=names)

        def on_mask_chosen(_e: Any = None) -> None:
            def go() -> None:
                if mask_var.get() == MASK_FILE:
                    refresh_mask_lists()
                    guarded_browse("mask")
                    return
                ctl.set_mask(mask_var.get(), mask_value())
                status_var.set("mask: %s" % ctl.mask_text())
                ctl.log("Mask set to %s: GLM, Resting state and QC run only inside it; maps are 0 outside "
                        "(NaN in layers)%s" % (ctl.mask_text(), "; label %s only" % ctl.mask_value
                                               if ctl.mask_value is not None else ""))
            guarded(go)

        def on_labels_chosen(_e: Any = None) -> None:
            def go() -> None:
                if labels_var.get() == MASK_FILE:
                    refresh_mask_lists()
                    guarded_browse("labels")
                    return
                ctl.set_labels(labels_var.get())
                ctl.log("Labels set to %s: used to name regions in plots and tables" % ctl.labels_text())
            guarded(go)

        mask_box.bind("<<ComboboxSelected>>", on_mask_chosen)
        labels_box.bind("<<ComboboxSelected>>", on_labels_chosen)
        def on_mask_label(*_a: Any) -> None:
            setattr(ctl, "mask_value", _safe_int(mask_val.get()))
            if mask_box.winfo_exists() and ctl.mask_sel is not None:
                ctl.log("Mask label %s: %s" % (
                    mask_val.get().strip() or "(empty)",
                    "only that label value is inside the mask" if mask_val.get().strip()
                    else "every non-zero voxel of the layer is inside the mask"))

        mask_val.trace_add("write", on_mask_label)

        def guarded(fn: Callable[[], Any]) -> None:
            try:
                try:
                    v: Optional[float] = float(tr_var.get())
                except (ValueError, tk.TclError):
                    v = None
                ctl.tr = v if v is not None and v == v and v > 0 else None
                fn()
            except Exception as exc:  # noqa: BLE001 - show, never break the viewer
                logger.warning("fMRI action failed: %s", exc)
                plain = str(exc) in (TR_MSG, EVENTS_MSG, REST_MSG)
                status_var.set(str(exc) if plain else "error: %s" % exc)
                ctl.log(str(exc) if plain else "error: %s" % exc, "error")

        def guarded_browse(kind: str) -> None:
            try:
                browse(kind)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fMRI action failed: %s", exc)
                status_var.set("error: %s" % exc)
                ctl.log("error: %s" % exc, "error")

        def _ask(dialog: Callable[..., str], action_: Callable[[str], Any]) -> None:
            path = dialog(parent=root)
            if path:
                action_(path)

        def wheel_bind(canvas: Any) -> None:
            def scrollable() -> bool:
                bb = canvas.bbox("all")
                return bool(bb) and (bb[3] - bb[1]) > canvas.winfo_height()

            def on_wheel(e: Any) -> str:
                if getattr(e, "num", 0) == 4:
                    d = -1
                elif getattr(e, "num", 0) == 5:
                    d = 1
                else:
                    d = -1 if e.delta > 0 else 1
                    if abs(e.delta) >= 120:
                        d *= abs(e.delta) // 120
                if scrollable():
                    canvas.yview_scroll(d, "units")
                    fix_view(canvas)
                return "break"

            def enter(_e: Any) -> None:
                for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    canvas.bind_all(seq, on_wheel)

            def leave(_e: Any) -> None:
                for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    canvas.unbind_all(seq)

            canvas.bind("<Enter>", enter)
            canvas.bind("<Leave>", leave)

        def fix_view(canvas: Any) -> None:
            """Keep scrollregion = content bbox with top at 0 and clamp the view; snap to top when it fits."""
            bb = canvas.bbox("all")
            if not bb:
                return
            h = max(bb[3], 0)
            canvas.configure(scrollregion=(0, 0, bb[2], h))
            if h <= canvas.winfo_height():
                canvas.yview_moveto(0.0)
            else:
                top, bottom = canvas.yview()
                if top < 0.0:
                    canvas.yview_moveto(0.0)
                elif bottom > 1.0:
                    canvas.yview_moveto(1.0)

        def scrolled(title: str) -> Any:
            """A sub-tab whose content scrolls vertically (never horizontally); only this area scrolls."""
            outer = ttk.Frame(nb)
            nb.add(outer, text=title)
            canvas = tk.Canvas(outer, highlightthickness=0, width=480, height=200)
            vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
            inner = ttk.Frame(canvas)
            win = canvas.create_window((0, 0), window=inner, anchor="nw")
            inner.bind("<Configure>", lambda e: fix_view(canvas))

            def on_canvas(e: Any) -> None:
                canvas.itemconfigure(win, width=e.width)
                fix_view(canvas)

            canvas.bind("<Configure>", on_canvas)
            canvas.configure(yscrollcommand=vbar.set)
            vbar.pack(side="right", fill="y")
            canvas.pack(side="left", fill="both", expand=True)
            wheel_bind(canvas)
            inner.columnconfigure(0, weight=1)
            inner.tab_outer = outer  # type: ignore[attr-defined]
            inner.tab_canvas = canvas  # type: ignore[attr-defined]
            inner.tab_scrollbar = vbar  # type: ignore[attr-defined]
            inner.tab_wheel = lambda d: _wheel_for_test(canvas, d)  # type: ignore[attr-defined]
            return inner

        def _wheel_for_test(canvas: Any, d: int) -> None:
            bb = canvas.bbox("all")
            if bb and (bb[3] - bb[1]) > canvas.winfo_height():
                canvas.yview_scroll(d, "units")
                fix_view(canvas)

        def page(title: str) -> Any:
            return scrolled(title)

        def frame(parent_: Any, title: str, row: int) -> Any:
            f = ttk.LabelFrame(parent_, text=title, padding=4)
            f.grid(row=row, column=0, sticky="ew", padx=4, pady=3)
            return f

        def entry(f: Any, label: str, var: Any, r: int, c: int = 0, width: int = 7) -> None:
            ttk.Label(f, text=label).grid(row=r, column=c, sticky="w", **PAD)
            ttk.Entry(f, textvariable=var, width=width).grid(row=r, column=c + 1, sticky="w", **PAD)

        def action(parent_: Any, row: int, text: str, command: Callable[[], Any],
                   gate: Optional[Callable[[], bool]] = None, hint: Any = None, span: int = 1) -> None:
            """Register the sub-tab's Run action: it drives the shared bottom bar while the tab is selected."""
            owner = getattr(parent_, "tab_outer", None)
            if owner is None:
                owner = parent_
                while owner is not None and owner.master is not nb:
                    owner = owner.master
            tab_actions[str(owner)] = {"text": text, "command": command, "gate": gate, "hint": hint}

        def input_box(parent_: Any, action: str, row: int = 0) -> None:
            """The "data" drop-down of one action: only the data that exist and the action accepts."""
            f = ttk.Frame(parent_)
            f.grid(row=row, column=0, sticky="w", padx=6, pady=2)
            ttk.Label(f, text="data", font=("TkDefaultFont", 9, "bold")).pack(side="left", **PAD)
            var = tk.StringVar(value=ctl.input_for(action) or "")
            box = ttk.Combobox(f, textvariable=var, values=tuple(ctl.input_options(action)), width=22,
                               state="readonly")
            box.pack(side="left", **PAD)
            box.bind("<<ComboboxSelected>>", lambda e: guarded(lambda: ctl.set_input(action, var.get())))
            input_boxes[action] = (var, box)

        def has_events() -> bool:
            return bool(ctl.events)

        def glm_has_events() -> bool:
            return bool(ctl.events) or ctl.input_for("glm") == "Averaged"

        # ---- Preprocess
        ppf = scrolled("Preprocess")
        pp_on = {k: tk.BooleanVar(value=v) for k, v in dict(
            discard=False, motion=False, detrend=True, nuisance=False, glob=False, smooth=False).items()}
        pp = {k: tk.StringVar(value=v) for k, v in dict(
            discard="4", ref="mean", order="1", filt="none", cutoff="128", unit="s", low="0.01", high="0.1",
            nuis="6", fwhm="0.5", norm="none").items()}
        sf = frame(ppf, "Steps (run in this order)", 0)
        # one grid: col 0 step, col 1 option label (e), col 2 field, col 3 second field / unit, col 4 note
        for _c, _w in enumerate((0, 0, 0, 0, 1)):
            sf.columnconfigure(_c, weight=_w)
        SUB = (16, 4)  # fixed indent of the Temporal filter sub-rows under col 0

        def _lbl(text: str, r: int, c: int, sticky: str, **kw: Any) -> Any:
            w = ttk.Label(sf, text=text, **kw)
            w.grid(row=r, column=c, sticky=sticky, **PAD)
            return w

        ttk.Checkbutton(sf, text="Discard first N volumes", variable=pp_on["discard"]).grid(
            row=0, column=0, sticky="w", **PAD)
        ttk.Entry(sf, textvariable=pp["discard"], width=7).grid(row=0, column=2, sticky="w", **PAD)
        ttk.Checkbutton(sf, text="Motion correction", variable=pp_on["motion"]).grid(
            row=1, column=0, sticky="w", **PAD)
        _lbl("reference", 1, 1, "e")
        ttk.Combobox(sf, textvariable=pp["ref"], values=("mean", "first"), width=7, state="readonly").grid(
            row=1, column=2, sticky="w", **PAD)
        ttk.Checkbutton(sf, text="Detrend", variable=pp_on["detrend"]).grid(row=2, column=0, sticky="w", **PAD)
        _lbl("order", 2, 1, "e")
        ttk.Entry(sf, textvariable=pp["order"], width=7).grid(row=2, column=2, sticky="w", **PAD)
        _lbl("Temporal filter", 3, 0, "w")
        ttk.Combobox(sf, textvariable=pp["filt"], values=("none", "high-pass", "band-pass"), width=10,
                     state="readonly").grid(row=3, column=2, columnspan=2, sticky="w", **PAD)
        ttk.Label(sf, text="high-pass cutoff").grid(row=4, column=0, sticky="w", padx=SUB, pady=PAD["pady"])
        ttk.Entry(sf, textvariable=pp["cutoff"], width=7).grid(row=4, column=2, sticky="w", **PAD)
        ttk.Combobox(sf, textvariable=pp["unit"], values=("s", "Hz"), width=4, state="readonly").grid(
            row=4, column=3, sticky="w", **PAD)
        pp_conv, pp_warn = tk.StringVar(value=""), tk.StringVar(value="")
        ttk.Label(sf, textvariable=pp_conv, foreground=GREY).grid(row=4, column=4, sticky="w", **PAD)
        ttk.Label(sf, text="band-pass low, high (Hz)").grid(row=5, column=0, sticky="w", padx=SUB,
                                                            pady=PAD["pady"])
        ttk.Entry(sf, textvariable=pp["low"], width=7).grid(row=5, column=2, sticky="w", **PAD)
        ttk.Entry(sf, textvariable=pp["high"], width=7).grid(row=5, column=3, sticky="w", **PAD)
        ttk.Checkbutton(sf, text="Nuisance regression", variable=pp_on["nuisance"]).grid(
            row=6, column=0, sticky="w", **PAD)
        _lbl("motion", 6, 1, "e")
        ttk.Combobox(sf, textvariable=pp["nuis"], values=("0", "6", "12", "24"), width=7,
                     state="readonly").grid(row=6, column=2, sticky="w", **PAD)
        ttk.Checkbutton(sf, text="global signal", variable=pp_on["glob"]).grid(
            row=7, column=0, sticky="w", padx=SUB, pady=PAD["pady"])
        ttk.Checkbutton(sf, text="Spatial smoothing", variable=pp_on["smooth"]).grid(
            row=8, column=0, sticky="w", **PAD)
        _lbl("FWHM (mm)", 8, 1, "e")
        ttk.Entry(sf, textvariable=pp["fwhm"], width=7).grid(row=8, column=2, sticky="w", **PAD)
        _lbl("Normalise (last)", 9, 0, "w")
        ttk.Combobox(sf, textvariable=pp["norm"], values=preprocess.NORMALISE_METHODS, width=11,
                     state="readonly").grid(row=9, column=2, columnspan=2, sticky="w", **PAD)
        ttk.Label(sf, textvariable=pp_warn, foreground=GREY, wraplength=420, justify="left").grid(
            row=10, column=0, columnspan=5, sticky="w", **PAD)

        def pp_opts() -> Dict[str, Any]:
            return {"discard": int(num(pp["discard"], 0)) if pp_on["discard"].get() else 0,
                    "motion": bool(pp_on["motion"].get()), "motion_reference": pp["ref"].get(),
                    "detrend": int(num(pp["order"], 1)) if pp_on["detrend"].get() else 0,
                    "filter": {"none": "none", "high-pass": "highpass", "band-pass": "bandpass"}[pp["filt"].get()],
                    "highpass": num(pp["cutoff"], 128.0), "highpass_unit": pp["unit"].get(),
                    "low": num(pp["low"], 0.01), "high": num(pp["high"], 0.1),
                    "nuisance": int(num(pp["nuis"], 6)) if pp_on["nuisance"].get() else 0,
                    "global_signal": bool(pp_on["glob"].get()),
                    "smooth": num(pp["fwhm"], 0.0) if pp_on["smooth"].get() else 0.0,
                    "normalise": pp["norm"].get(), "tr": ctl.tr}

        pp_hint = tk.StringVar(value="Preprocessing applies to task and resting-state runs alike.")
        action(ppf, 1, "Run", lambda: guarded(lambda: ctl.run_preprocess(pp_opts())), hint=pp_hint)
        pp_res = tk.StringVar(value="")

        # ---- Brain mask (niseg Python API; disabled when niseg is not installed)
        nsf = scrolled("Brain mask")
        ns_ok, ns_why = niseg_mod.available()
        ns_cfg = ctl.niseg_settings()
        ns = {"model": tk.StringVar(value=""),
              "device": tk.StringVar(value=ns_cfg["device"] if ns_cfg["device"] in niseg_mod.DEVICES else "cpu"),
              "input": tk.StringVar(value=NISEG_INPUTS[0])}
        ns_note = tk.StringVar(value="" if ns_ok else ns_why)
        ns_res = tk.StringVar(value="")
        ns_models: List[Tuple[str, str, str, str]] = []
        if ns_ok:
            try:
                ns_models = niseg_mod.models()
            except Exception as exc:  # noqa: BLE001 - a broken model store disables nothing else
                ns_note.set("niseg models cannot be listed: %s" % exc)
        ns_refs = tuple(m[0] for m in ns_models)
        if ns_refs:
            ns["model"].set(ns_cfg["model"] if ns_cfg["model"] in ns_refs else ns_refs[0])
        elif ns_ok and not ns_note.get():
            ns_note.set("no niseg model is installed")
        ns_base = ns_note.get()
        nmf = frame(nsf, "Model and input", 0)
        ttk.Label(nmf, text="model").grid(row=0, column=0, sticky="w", **PAD)
        ns_model_box = ttk.Combobox(nmf, textvariable=ns["model"], values=ns_refs, width=34, state="readonly")
        ns_model_box.grid(row=0, column=1, columnspan=3, sticky="w", **PAD)
        ttk.Label(nmf, text="device").grid(row=1, column=0, sticky="w", **PAD)
        ns_device_box = ttk.Combobox(nmf, textvariable=ns["device"], values=niseg_mod.DEVICES, width=34,
                                     state="readonly")
        ns_device_box.grid(row=1, column=1, columnspan=3, sticky="w", **PAD)
        ttk.Label(nmf, text="input").grid(row=2, column=0, sticky="w", **PAD)
        ns_input_box = ttk.Combobox(nmf, textvariable=ns["input"], values=NISEG_INPUTS, width=34, state="readonly")
        ns_input_box.grid(row=2, column=1, columnspan=3, sticky="w", **PAD)
        ns_grid_note = tk.StringVar(value="")
        ttk.Label(nmf, textvariable=ns_grid_note, foreground=GREY, wraplength=440, justify="left").grid(
            row=3, column=0, columnspan=4, sticky="w", **PAD)
        ttk.Label(nmf, textvariable=ns_note, foreground=GREY, wraplength=440, justify="left").grid(
            row=4, column=0, columnspan=4, sticky="w", **PAD)
        ns_gpu_ok = ns_ok and niseg_mod.device_support()[0]
        ns_mdl = {m[0]: m for m in ns_models}

        def ns_opts() -> Dict[str, Any]:
            return {"niseg_model": ns["model"].get(), "niseg_device": ns["device"].get(),
                    "niseg_input": "underlay" if ns["input"].get() == NISEG_INPUTS[1] else "mean"}

        def refresh_niseg(*_a: Any) -> None:
            notes = [ns_base] if not ns_refs else []
            if ns_ok:
                if not ns_gpu_ok:
                    notes.append(niseg_mod.device_support()[1])
                    if ns["device"].get() == "gpu":
                        ns["device"].set("cpu")
                ent = ns_mdl.get(ns["model"].get())
                if ent is not None and niseg_mod.needs_torch(ent[1]) and not niseg_mod.torch_available():
                    notes.append("%s needs torch, which is not installed" % ent[0])
                ns_note.set("; ".join(n for n in notes if n))
            ns_device_box.configure(values=niseg_mod.DEVICES if ns_gpu_ok else ("cpu",))
            ns_device_box.state(["!disabled"] if ns_ok else ["disabled"])
            ns_model_box.state(["!disabled"] if ns_ok and ns_refs else ["disabled"])
            ns_input_box.state(["!disabled"] if ns_ok else ["disabled"])
            refresh_niseg_match()

        def refresh_niseg_match(*_a: Any) -> None:
            grid_msg = ""
            if ns["input"].get() == NISEG_INPUTS[1]:
                try:
                    under = ctl.underlay_image()
                    fdata, faff = ctl.raw_image()
                except Exception:  # noqa: BLE001 - no data yet
                    under, fdata, faff = None, None, None
                if under is None:
                    grid_msg = "choose an underlay in the viewer Layers box"
                elif niseg_mod.grids_differ(under[0].shape, under[1], np.shape(fdata), faff):
                    grid_msg = "mask: niseg at %s, nearest to %s" % (niseg_mod.grid_text(under[0].shape, under[1]),
                                                                     niseg_mod.grid_text(np.shape(fdata), faff))
            ns_grid_note.set(grid_msg)

        ns["model"].trace_add("write", refresh_niseg)
        ns["input"].trace_add("write", refresh_niseg_match)
        ns_input_box.bind("<<ComboboxSelected>>", refresh_niseg_match, add="+")
        refresh_niseg()
        action(nsf, 1, "Run", lambda: guarded(lambda: ctl.run_niseg(ns_opts())),
               gate=lambda: ns_ok and bool(ns["model"].get()))

        def refresh_niseg_result() -> None:
            rec = ctl.niseg_record
            if rec is not None and ctl.niseg_layer is not None and "qc" in rec:
                ns_res.set("brain (niseg): %s" % niseg_mod.qc_line(rec["qc"]))


        # ---- Paradigm
        pf = scrolled("Paradigm")
        evf = frame(pf, "Events (seconds from the start of the acquired run; task analysis only)", 0)
        tree = ttk.Treeview(evf, columns=("onset", "duration", "trial_type"), show="headings", height=7)
        for col, w in (("onset", 80), ("duration", 80), ("trial_type", 110)):
            tree.heading(col, text=col)
            tree.column(col, width=w)
        tree.grid(row=0, column=0, rowspan=3, sticky="nsew")
        evf.columnconfigure(0, weight=1)
        ttk.Button(evf, text="Load events.tsv", command=lambda: guarded(lambda: _ask(
            filedialog.askopenfilename, ctl.load_events))).grid(row=0, column=1, sticky="ew", **PAD)
        ttk.Button(evf, text="Save events.tsv", command=lambda: guarded(lambda: _ask(
            filedialog.asksaveasfilename, ctl.save_events))).grid(row=1, column=1, sticky="ew", **PAD)
        ttk.Button(evf, text="Remove selected", command=lambda: guarded(lambda: ctl.remove_events(
            [tree.index(i) for i in tree.selection()]))).grid(row=2, column=1, sticky="ew", **PAD)
        addf = ttk.Frame(evf)
        addf.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ev = [tk.StringVar(value=v) for v in ("0", "10", "stim")]
        for i, (lab_, v) in enumerate(zip(("onset", "duration", "type"), ev)):
            entry(addf, lab_, v, i, 0, 12)
        ttk.Button(addf, text="Add", width=6, command=lambda: guarded(lambda: ctl.add_event(
            float(ev[0].get()), float(ev[1].get()), ev[2].get()))).grid(row=3, column=1, sticky="w", **PAD)
        cond_var, cond_new = tk.StringVar(value=""), tk.StringVar(value="")
        cnf = ttk.Frame(evf)
        cnf.grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(cnf, text="condition").grid(row=0, column=0, sticky="w", **PAD)
        cond_box = ttk.Combobox(cnf, textvariable=cond_var, values=(), width=12, state="readonly")
        cond_box.grid(row=0, column=1, sticky="w", **PAD)
        ttk.Label(cnf, text="rename to").grid(row=1, column=0, sticky="w", **PAD)
        ttk.Entry(cnf, textvariable=cond_new, width=12).grid(row=1, column=1, sticky="w", **PAD)

        def do_rename() -> None:
            ctl.rename_condition(cond_var.get(), cond_new.get())
            cond_new.set("")

        ttk.Button(cnf, text="Rename", width=8, command=lambda: guarded(do_rename)).grid(row=0, column=4, **PAD)
        ttk.Label(evf, text=("A condition name is the trial_type of an event (the type column; Generate blocks: "
                             "condition). The Average sub-tab's single block is named \"event\"; a default "
                             "contrast reads \"<condition> > baseline\". A renamed condition renames the "
                             "contrasts and layers on the next GLM run."),
                  foreground=GREY, wraplength=440, justify="left").grid(row=6, column=0, columnspan=2, sticky="w")

        def refresh_cond_names() -> None:
            names_ = ctl.condition_names()
            cond_box.configure(values=tuple(names_))
            if names_ and cond_var.get() not in names_:
                cond_var.set(names_[0])

        shift_var = tk.StringVar(value="")
        ttk.Label(evf, textvariable=shift_var, wraplength=440).grid(row=4, column=0, columnspan=2, sticky="w")
        bgf = frame(pf, "Generate blocks", 1)
        bg = [tk.StringVar(value=v) for v in ("10", "20", "20", "5", "stim")]
        for i, (lab_, v) in enumerate(zip(("first onset", "on", "off", "repeats", "condition"), bg)):
            entry(bgf, lab_, v, i // 3, 2 * (i % 3), 6)
        ttk.Button(bgf, text="Generate blocks", command=lambda: guarded(lambda: ctl.generate_blocks(
            float(bg[0].get()), float(bg[1].get()), float(bg[2].get()), int(float(bg[3].get())),
            bg[4].get()))).grid(row=1, column=4, columnspan=2, sticky="e", **PAD)

        # ---- Average
        af = scrolled("Average")
        wf = frame(af, "Epoch window", 1)
        a_pre, a_post, a_cond = tk.StringVar(value="2"), tk.StringVar(value="20"), tk.StringVar(value="all")
        a_pct = tk.BooleanVar(value=True)
        entry(wf, "pre (s)", a_pre, 0, 0, 12)
        entry(wf, "post (s)", a_post, 1, 0, 12)
        ttk.Label(wf, text="condition").grid(row=2, column=0, sticky="w", **PAD)
        a_cond_box = ttk.Combobox(wf, textvariable=a_cond, values=("all",), width=12)
        a_cond_box.grid(row=2, column=1, sticky="w", **PAD)
        ttk.Checkbutton(wf, text="% change from pre", variable=a_pct).grid(
            row=3, column=1, columnspan=2, sticky="w", **PAD)
        ttk.Label(wf, text="ROI and label curves: use the viewer's ROI tool on the shown image.",
                  foreground=GREY).grid(row=4, column=0, columnspan=4, sticky="w", **PAD)

        def avg_opts() -> Dict[str, Any]:
            return {"pre": num(a_pre, 2.0), "post": num(a_post, 20.0), "condition": a_cond.get() or "all",
                    "percent": bool(a_pct.get()), "tr": ctl.tr}

        avg_hint = tk.StringVar(value="")
        action(af, 2, "Run", lambda: guarded(lambda: ctl.run_average(avg_opts())), has_events, hint=avg_hint)
        avg_var = tk.StringVar(value="")
        input_box(af, "average", 0)

        # ---- GLM
        gf = page("GLM model")
        input_box(gf, "glm")
        mf = frame(gf, "Model", 1)
        mtext = tk.Text(mf, height=4, width=20, wrap="word", state="disabled")
        mtext.grid(row=0, column=0, sticky="ew")
        mf.columnconfigure(0, weight=1)
        hf = frame(gf, "HRF and design", 2)
        g = {k: tk.StringVar(value=v) for k, v in dict(
            hrf="double-gamma", peak="6", under="16", ratio="0.1667", der="none", drift="128",
            thr="3.1").items()}
        g["hrf"].set(HRF_DOUBLE_GAMMA)
        g_ar1 = tk.BooleanVar(value=False)
        ttk.Label(hf, text="HRF model").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Combobox(hf, textvariable=g["hrf"], values=HRF_CHOICES, width=22,
                     state="readonly").grid(row=0, column=1, sticky="w", **PAD)
        hrf_fields: List[Any] = []
        for lab_, key, r_, c_ in (("peak (s)", "peak", 1, 0), ("undershoot (s)", "under", 2, 0),
                                  ("ratio", "ratio", 3, 0)):
            ttk.Label(hf, text=lab_).grid(row=r_, column=c_, sticky="w", **PAD)
            w_ = ttk.Entry(hf, textvariable=g[key], width=22)
            w_.grid(row=r_, column=c_ + 1, sticky="w", **PAD)
            hrf_fields.append(w_)

        def reset_hrf() -> None:
            g["peak"].set("6")
            g["under"].set("16")
            g["ratio"].set("0.1667")

        reset_btn = ttk.Button(hf, text="Reset to SPM canonical", command=reset_hrf)
        reset_btn.grid(row=3, column=2, sticky="w", **PAD)
        ttk.Label(hf, text="HRF derivatives").grid(row=4, column=0, sticky="w", **PAD)
        der_box = ttk.Combobox(hf, textvariable=g["der"], values=("none", "time", "time+dispersion"),
                               width=22, state="readonly")
        der_box.grid(row=4, column=1, sticky="w", **PAD)

        def on_hrf(*_a: Any) -> None:
            block = hrf_option(g["hrf"].get()) == "none"
            if block:
                g["der"].set("none")
            for w_ in hrf_fields:
                w_.configure(state="disabled" if block else "normal")
            reset_btn.state(["disabled"] if block else ["!disabled"])
            der_box.configure(state="disabled" if block else "readonly")

        g["hrf"].trace_add("write", on_hrf)
        entry(hf, "drift cutoff (s)", g["drift"], 5, 0, 22)
        ttk.Checkbutton(hf, text="AR(1)", variable=g_ar1).grid(row=6, column=1, sticky="w", **PAD)
        g_conv, g_drift_hint = tk.StringVar(value=""), tk.StringVar(value="")
        ttk.Label(hf, textvariable=g_conv, foreground=GREY).grid(row=5, column=2, sticky="w", **PAD)
        ttk.Label(hf, textvariable=g_drift_hint, foreground=GREY, wraplength=420, justify="left").grid(
            row=10, column=0, columnspan=4, sticky="w", **PAD)
        ttk.Label(hf, text="Contrasts (one per line: name: v1 v2 ...)").grid(
            row=7, column=0, columnspan=4, sticky="w", **PAD)
        ctext = tk.Text(hf, height=2, width=20)
        ctext.grid(row=8, column=0, columnspan=4, sticky="ew", **PAD)
        c_example = "stim: 1   (one per line: name: weights per condition)"
        c_ph = [True]
        ctext.insert("1.0", c_example)
        ctext.configure(foreground=GREY)

        def ct_get() -> str:
            return "" if c_ph[0] else ctext.get("1.0", "end")

        def ct_set(text: str) -> None:
            ctext.delete("1.0", "end")
            c_ph[0] = False
            ctext.configure(foreground="black")
            ctext.insert("end", text)

        def ct_focus_in(_e: Any = None) -> None:
            if c_ph[0]:
                ctext.delete("1.0", "end")
                c_ph[0] = False
                ctext.configure(foreground="black")

        def ct_focus_out(_e: Any = None) -> None:
            if not c_ph[0] and not ctext.get("1.0", "end").strip():
                c_ph[0] = True
                ctext.insert("1.0", c_example)
                ctext.configure(foreground=GREY)

        ctext.bind("<FocusIn>", ct_focus_in)
        ctext.bind("<FocusOut>", ct_focus_out)
        hrf_canvas = tk.Canvas(hf, width=300, height=90, background="white")
        hrf_canvas.grid(row=9, column=0, columnspan=4, sticky="ew", **PAD)
        for c_ in range(4):
            hf.columnconfigure(c_, weight=1)
        hrf_curve: List[Any] = []

        def draw_hrf(_e: Any = None) -> None:
            if hrf_curve:
                _line_plot(hrf_canvas, [(hrf_curve[0], hrf_curve[1], None, _COLOURS[0])], "HRF")

        hrf_canvas.bind("<Configure>", draw_hrf)

        def glm_opts(layers: Optional[List[str]] = None) -> Dict[str, Any]:
            cons = []
            for ln in ct_get().splitlines():
                if ":" in ln:
                    n, v = ln.split(":", 1)
                    cons.append({"name": n.strip(), "vector": v.strip()})
            peak, under, ratio = num(g["peak"], 6.0), num(g["under"], 16.0), num(g["ratio"], 1 / 6.0)
            block = hrf_option(g["hrf"].get()) == "none"
            return {"hrf": hrf_option(g["hrf"].get()), "peak": peak, "undershoot": under, "ratio": ratio,
                    "derivatives": "none" if block else g["der"].get(), "drift_cutoff": num(g["drift"], 128.0),
                    "ar1": g_ar1.get(), "threshold": num(g["thr"], 0.0),
                    "contrasts": cons, "tr": ctl.tr, "layers": layers}

        def refresh_model(*_a: Any) -> None:
            try:
                opts = glm_opts()
                if glm_has_events():
                    lines = ctl.describe_glm_model(opts)
                else:
                    lines = ["(add events in Paradigm to list the regressors)"] + ctl.describe_glm_model(
                        opts, [{"onset": 0, "duration": 0, "trial_type": "condition"}])
                text = "\n".join(lines)
                tr = ctl.tr if ctl.tr else 1.0
                t, h = ctl.hrf_curve(opts, tr)
                hrf_curve[:] = [t, h]
                draw_hrf()
            except Exception as exc:  # noqa: BLE001 - a half-typed number
                text = "model: %s" % exc
            mtext.configure(state="normal")
            mtext.delete("1.0", "end")
            mtext.insert("end", text)
            mtext.configure(state="disabled")

        for k in ("hrf", "peak", "under", "ratio", "der", "drift"):
            g[k].trace_add("write", refresh_model)
        g_ar1.trace_add("write", refresh_model)
        glm_hint = tk.StringVar(value="")
        def run_glm_gui() -> Any:
            o = glm_opts()
            was_empty = not o["contrasts"]
            th = ctl.run_glm(o)
            if was_empty:
                ct_set(contrasts_text(ctl.glm_contrasts_used))  # the default contrasts, visible
            return th

        action(gf, 3, "Run GLM", lambda: guarded(run_glm_gui), glm_has_events, hint=glm_hint)

        # ---- GLM results
        rp = page("GLM results")
        res_hint = tk.StringVar(value="Run the GLM in GLM model first")
        res_hint_label = ttk.Label(rp, textvariable=res_hint, foreground=GREY)
        res_hint_label.grid(row=0, column=0, sticky="w", padx=6, pady=6)
        results_frame = ttk.Frame(rp)
        results_frame.columnconfigure(0, weight=1)
        cl_con, cl_map = tk.StringVar(value=""), tk.StringVar(value="z")
        cl_min, cl_two = tk.StringVar(value="auto"), tk.BooleanVar(value=True)
        cl_auto = tk.StringVar(value="")
        cl_conn, cl_adv = tk.StringVar(value="26"), tk.BooleanVar(value=False)
        LAB_W, ENT_W, COMBO_W = 10, 8, 12  # first-column labels, entries and combos share these widths
        PAD0 = {"padx": 2, "pady": 1}
        PADR = {"padx": 2, "pady": 2}  # rows of the Threshold, Clusters and Time plot sections
        cmaps = layer_cmaps(app)
        map_tip_win: List[Any] = []

        def add_tip(widget: Any, text: str) -> None:
            widget.tooltip_text = text  # type: ignore[attr-defined]

            def show(e: Any) -> None:
                hide()
                w = tk.Toplevel(widget)
                w.wm_overrideredirect(True)
                w.wm_geometry("+%d+%d" % (e.x_root + 12, e.y_root + 12))
                ttk.Label(w, text=text, wraplength=320, justify="left", relief="solid", padding=3).pack()
                map_tip_win.append(w)

            def hide(_e: Any = None) -> None:
                while map_tip_win:
                    map_tip_win.pop().destroy()

            widget.bind("<Enter>", show, add="+")
            widget.bind("<Leave>", hide, add="+")

        # 1. Threshold (on |z| of the chosen contrast; Apply sits at the right edge)
        mpf = frame(results_frame, "Threshold", 0)
        ttk.Label(mpf, text="contrast", width=LAB_W).grid(row=0, column=0, sticky="w", **PADR)
        cl_combo = ttk.Combobox(mpf, textvariable=cl_con, values=(), width=COMBO_W + 2, state="readonly")
        cl_combo.grid(row=0, column=1, sticky="w", **PADR)
        ttk.Label(mpf, text="threshold |z|", width=13, anchor="e").grid(row=0, column=2, sticky="e", **PADR)
        thr_entry = ttk.Entry(mpf, textvariable=g["thr"], width=ENT_W)
        thr_entry.grid(row=0, column=3, sticky="w", **PADR)
        # the second row holds two-sided and Apply: a button in a column of its own after the weighted one
        # widens the section past the page on a narrow window, so its right edge no longer lines up
        ttk.Checkbutton(mpf, text="two-sided", variable=cl_two).grid(
            row=1, column=0, columnspan=2, sticky="w", **PADR)
        mpf.columnconfigure(3, weight=1)
        apply_btn = ttk.Button(mpf, text="Apply", width=8, command=lambda: guarded(apply_layers))
        apply_btn.grid(row=1, column=2, columnspan=2, sticky="e", **PADR)
        add_tip(apply_btn, "hide voxels whose |z| for this contrast is below the threshold, on every shown map "
                           "of this contrast")
        thr_entry.bind("<Return>", lambda e: guarded(apply_layers))

        # 2. Maps table: one row per map of the chosen contrast plus the model maps
        mapf = frame(results_frame, "Maps (all maps are computed and saved; Show adds a layer)", 1)
        map_table = ttk.Frame(mapf)
        map_table.grid(row=0, column=0, sticky="ew")
        mapf.columnconfigure(0, weight=1)
        map_table.columnconfigure(1, weight=1)
        row_vars: Dict[str, Dict[str, Any]] = {}
        row_text: Dict[str, Tuple[str, str]] = {}
        loading = [False]
        MAP_NAMES = {"t": ("t", "t statistic"), "z": ("z", "z score"), "beta": ("beta", "effect size (beta)"),
                     "se": ("se", "standard error"), "p": ("p", "p value"),
                     "-log10p": ("-log10 p", "-log10 of the p value"), "F": ("F", "F statistic"),
                     "r2": ("R²", "model R²"), "residual_sd": ("residual SD", "residual SD")}

        def current_contrast() -> str:
            return ctl.contrast_name_for_label(cl_con.get())

        def shown_keys() -> List[str]:
            return sorted(ctl.map_layers)

        def load_row(key: str) -> None:
            rv = row_vars.get(key)
            if rv is None or key not in ctl.glm_maps:
                return
            st = ctl.map_style(key)
            lo, hi = ctl.auto_window(key, ctl.map_threshold) if st["auto"] else (st["vmin"], st["vmax"])
            loading[0] = True
            try:
                rv["show"].set(key in ctl.map_layers)
                rv["cmap"].set(st["cmap"])
                rv["vmin"].set("%.4g" % lo)
                rv["vmax"].set("%.4g" % hi)
                rv["auto"].set(bool(st["auto"]))
            finally:
                loading[0] = False
            row_text[key] = (rv["vmin"].get(), rv["vmax"].get())

        def refresh_rows() -> None:
            for k in list(row_vars):
                load_row(k)

        def on_show(key: str) -> None:
            def go() -> None:
                sel = set(ctl.map_layers)
                if row_vars[key]["show"].get():
                    sel.add(key)
                else:
                    sel.discard(key)
                ctl.update_layers(sorted(sel), ctl.map_threshold, per_layer=True)
                refresh_rows()
            if not loading[0]:
                guarded(go)

        def on_cmap(key: str) -> None:
            if not loading[0]:
                guarded(lambda: ctl.set_map_style(key, cmap=row_vars[key]["cmap"].get()))

        def on_range(key: str) -> None:
            rv = row_vars.get(key)
            if rv is None or loading[0] or (rv["vmin"].get(), rv["vmax"].get()) == row_text.get(key):
                return

            def go() -> None:
                try:
                    ctl.set_map_style(key, vmin=rv["vmin"].get(), vmax=rv["vmax"].get())
                finally:
                    load_row(key)
            guarded(go)

        def on_auto(key: str) -> None:
            def go() -> None:
                ctl.set_map_style(key, auto=row_vars[key]["auto"].get())
                load_row(key)
            if not loading[0]:
                guarded(go)

        def on_sym(key: str) -> None:
            def go() -> None:
                lo, hi = ctl.symmetric_range([key], ctl.map_threshold)
                ctl.set_map_style(key, auto=False, vmin=lo, vmax=hi)
                load_row(key)
            guarded(go)

        def build_map_rows() -> None:
            for w in map_table.winfo_children():
                w.destroy()
            row_vars.clear()
            row_text.clear()
            if not ctl.glm_maps:
                return
            map_table_header(map_table, PAD0, font=("TkDefaultFont", 9, "bold"))
            con = current_contrast()
            keys = [k for k in ctl.map_keys() if k.startswith(con + ":")]
            model = [k for k in ctl.map_keys() if k.startswith("model:")]
            r_ = 1
            for group, items in (("", keys), ("model (all regressors)", model)):
                if group and items:
                    ttk.Label(map_table, text=group, foreground=GREY).grid(
                        row=r_, column=0, columnspan=7, sticky="w", **PAD0)
                    r_ += 1
                for key in items:
                    short, tip = MAP_NAMES.get(key.split(":", 1)[1], (key, key))
                    rv = map_table_row(
                        map_table, r_, short, cmaps,
                        {"show": lambda k=key: on_show(k), "range": lambda k=key: on_range(k),
                         "auto": lambda k=key: on_auto(k), "sym": lambda k=key: on_sym(k)},
                        PAD0, COMBO_W, ENT_W, tip=lambda w, _t, tt=tip: add_tip(w, tt))
                    row_vars[key] = rv
                    rv["cmap"].trace_add("write", lambda *_a, k=key: on_cmap(k))
                    load_row(key)
                    r_ += 1

        def apply_layers() -> None:
            thr = num(g["thr"], 0.0)
            ctl.update_layers(shown_keys(), thr, per_layer=True)
            refresh_rows()
            ctl.set_status("threshold |z| >= %g applied to %d shown maps" % (thr, len(ctl.map_layers)))

        cl_con.trace_add("write", lambda *_a: build_map_rows())

        # 3. Clusters: one row; the table opens in a popup
        clf = frame(results_frame, "Clusters", 2)
        ttk.Label(clf, text="min voxels", width=LAB_W).grid(row=0, column=0, sticky="w", **PADR)
        ttk.Entry(clf, textvariable=cl_min, width=ENT_W).grid(row=0, column=1, sticky="w", **PADR)
        ttk.Label(clf, text="auto = FWE", foreground=GREY).grid(row=0, column=3, sticky="w", **PADR)
        clf.columnconfigure(3, weight=1)
        adv = ttk.Frame(clf)
        adv.grid(row=1, column=0, columnspan=6, sticky="w")
        ttk.Label(adv, text="connectivity").grid(row=0, column=0, sticky="w", **PAD)
        ttk.Combobox(adv, textvariable=cl_conn, values=("6", "18", "26"), width=4, state="readonly").grid(
            row=0, column=1, sticky="w", **PAD)

        def toggle_adv() -> None:
            if cl_adv.get():
                adv.grid()
            else:
                adv.grid_remove()

        ttk.Checkbutton(clf, text="advanced", variable=cl_adv, command=toggle_adv).grid(
            row=0, column=2, sticky="w", **PADR)
        cl_sims = tk.StringVar(value="1000")
        ttk.Label(adv, text="simulations").grid(row=0, column=2, sticky="w", **PAD)
        ttk.Entry(adv, textvariable=cl_sims, width=ENT_W).grid(row=0, column=3, sticky="w", **PAD)
        toggle_adv()

        def find_clusters_gui() -> Any:
            txt = cl_min.get().strip().lower()
            return ctl.make_clusters({
                "contrast": current_contrast() or None, "map": cl_map.get(), "threshold": num(g["thr"], 3.1),
                "two_sided": cl_two.get(), "min_size": "auto" if txt in ("", "auto") else int(num(cl_min, 1)),
                "connectivity": int(num(cl_conn, 26)), "n_sim": int(num(cl_sims, 1000))})

        action(rp, 2, "Find clusters", lambda: guarded(find_clusters_gui),
               lambda: bool(ctl.glm_maps), hint=cl_auto)
        find_btn = ttk.Button(clf, text="Find clusters", command=lambda: guarded(find_clusters_gui))
        find_btn.grid(row=0, column=4, sticky="e", **PADR)
        show_cl_btn = ttk.Button(clf, text="Show clusters", command=lambda: show_cluster_popup())
        show_cl_btn.grid(row=0, column=5, sticky="e", **PADR)
        show_cl_btn.state(["disabled"])

        # the Clusters popup: one resizable window (created hidden; the window manager's close hides it)
        cpop = tk.Toplevel(root)
        cpop.withdraw()
        cpop.title("Clusters")
        cpop.geometry("640x300")
        cpop.minsize(380, 140)
        cpop.protocol("WM_DELETE_WINDOW", cpop.withdraw)
        cpop.columnconfigure(0, weight=1)
        cpop.rowconfigure(0, weight=1)
        ccols = (("n", "#", 36), ("sign", "sign", 40), ("size", "voxels", 60), ("mm3", "mm3", 60),
                 ("peak", "peak value", 70), ("pfwe", "p (FWE)", 60), ("pos", "peak position (mm)", 130))
        ctree = ttk.Treeview(cpop, columns=[c[0] for c in ccols], show="headings", selectmode="browse")
        cvbar = ttk.Scrollbar(cpop, orient="vertical", command=ctree.yview)
        ctree.configure(yscrollcommand=cvbar.set)
        ctree.grid(row=0, column=0, sticky="nsew")
        cvbar.grid(row=0, column=1, sticky="ns")
        sort_state: Dict[str, bool] = {}

        def sort_by(col: str) -> None:
            rev = not sort_state.get(col, True)
            sort_state[col] = rev

            def key(iid: str) -> Any:
                v = ctree.set(iid, col)
                try:
                    return (0, float(v.split(",")[0]) if col == "pos" else float(v))
                except ValueError:
                    return (1, v)

            for pos, iid in enumerate(sorted(ctree.get_children(""), key=key, reverse=rev)):
                ctree.move(iid, "", pos)

        for col, text_, w in ccols:
            ctree.heading(col, text=text_, command=lambda c=col: sort_by(c))
            ctree.column(col, width=w, anchor="w", stretch=(col == "pos"))

        def cluster_title() -> str:
            info = ctl.cluster_info or {}
            if not info:
                return "Clusters"
            return "Clusters: %s (%s >= %g, k >= %d)" % (
                ctl.contrast_label(str(info.get("contrast"))), info.get("abs", "|z|"),
                float(info.get("threshold", 0.0)), int(info.get("k", 1)))

        def show_cluster_popup() -> None:
            cpop.title(cluster_title())
            cpop.deiconify()
            cpop.lift()

        # 4. Time plot: the only place that starts a time-course plot
        tpf = frame(results_frame, "Time plot (data and fitted model, in the viewer's plot window)", 3)
        tp_src, tp_idx, tp_cond = tk.StringVar(value="crosshair"), tk.StringVar(value=""), tk.BooleanVar(value=False)
        tp_goto = tk.StringVar(value="peak")
        tp_map: Dict[str, Any] = {}  # drop-down text -> id / number
        ttk.Label(tpf, text="at", width=LAB_W).grid(row=0, column=0, sticky="w", **PADR)
        ttk.Combobox(tpf, textvariable=tp_src, values=("crosshair", "ROI", "cluster", "label"), width=COMBO_W + 2,
                     state="readonly").grid(row=0, column=1, sticky="w", **PADR)
        ttk.Label(tpf, text="which", width=13, anchor="e").grid(row=0, column=2, sticky="e", **PADR)
        tp_box = ttk.Combobox(tpf, textvariable=tp_idx, values=(), width=COMBO_W + 2, state="readonly")
        tp_box.grid(row=0, column=3, sticky="w", **PADR)
        ttk.Label(tpf, text="go to").grid(row=0, column=4, sticky="e", **PADR)
        ttk.Combobox(tpf, textvariable=tp_goto, values=("peak", "centroid"), width=COMBO_W - 4,
                     state="readonly").grid(row=0, column=5, sticky="w", **PADR)
        tpf.columnconfigure(5, weight=1)
        ttk.Checkbutton(tpf, text="each condition's fit", variable=tp_cond).grid(
            row=1, column=0, columnspan=4, sticky="w", **PADR)

        def tp_source() -> str:
            return tp_src.get().lower()

        def plot_time() -> Any:
            return ctl.show_time_plot(tp_source(), tp_map.get(tp_idx.get()), bool(tp_cond.get()))

        plot_btn = ttk.Button(tpf, text="Plot", width=8, command=lambda: guarded(plot_time))
        plot_btn.grid(row=1, column=4, columnspan=2, sticky="e", **PADR)

        def refresh_ids(*_a: Any) -> None:
            src = tp_source()
            if src == "cluster":
                pairs: List[Tuple[str, Any]] = list(ctl.cluster_choices())
            elif src == "label":
                pairs = list(ctl.label_choices())
            elif src == "roi":
                pairs = list(ctl.roi_choices())
            else:
                pairs = []
            tp_map.clear()
            tp_map.update(dict(pairs))
            tp_box.configure(values=tuple(t for t, _v in pairs),
                             state="disabled" if src == "crosshair" else "readonly")
            if pairs and tp_idx.get() not in tp_map:
                tp_idx.set(pairs[0][0])
            elif not pairs:
                tp_idx.set("")

        def on_which(*_a: Any) -> None:
            if tp_source() == "cluster" and tp_idx.get() in tp_map:
                guarded(lambda: ctl.select_cluster(int(tp_map[tp_idx.get()]), tp_goto.get()))

        tp_src.trace_add("write", refresh_ids)
        tp_box.bind("<<ComboboxSelected>>", on_which)

        def on_cluster_row(_e: Any = None) -> None:
            sel = ctree.selection()
            if not sel:
                return
            idx = int(sel[0])
            ctl.select_cluster(idx, tp_goto.get())
            tp_src.set("cluster")
            refresh_ids()
            text = next((t for t, v in tp_map.items() if v == idx), "")
            tp_idx.set(text)

        ctree.bind("<<TreeviewSelect>>", lambda e: guarded(on_cluster_row))
        ctree.bind("<Double-1>", lambda e: guarded(lambda: (on_cluster_row(), plot_time())))

        def show_results(on: bool) -> None:
            if on:
                res_hint_label.grid_remove()
                results_frame.grid(row=1, column=0, sticky="ew")
            else:
                results_frame.grid_remove()
                res_hint_label.grid()

        show_results(bool(ctl.glm_maps))  # before any run: the grey hint


        # ---- Resting state
        rf = scrolled("Resting state")
        input_box(rf, "rest")
        rb = {k: tk.BooleanVar(value=v) for k, v in dict(
            mask=True, alff=True, falff=True, reho=False, fc=False, seed=False, fcm=False, fisher=False).items()}
        rv = {k: tk.StringVar(value=v) for k, v in dict(
            low="0.01", high="0.1", reho="27", seed=SEED_CROSSHAIR, layer="", label="label #1",
            fclayer="").items()}
        rw: Dict[str, Any] = {}  # widgets, exposed for tests
        wbf = frame(rf, "Whole-brain maps", 1)
        wbf.columnconfigure(0, weight=1)
        ttk.Label(wbf, text="voxel-wise maps over the whole brain (inside the analysis mask when "
                            "'restrict to mask' is on)", foreground=GREY, wraplength=420,
                  justify="left").grid(row=0, column=0, sticky="w", **PAD)

        def group(title: str, row: int) -> Any:
            g_ = ttk.LabelFrame(wbf, text=title, padding=3)
            g_.grid(row=row, column=0, sticky="ew", padx=2, pady=2)
            return g_

        af = group("ALFF / fALFF", 1)
        ttk.Checkbutton(af, text="ALFF", variable=rb["alff"]).grid(row=0, column=0, sticky="w", **PAD)
        ttk.Checkbutton(af, text="fALFF", variable=rb["falff"]).grid(row=0, column=1, sticky="w", **PAD)
        ttk.Label(af, text="band low (Hz)").grid(row=1, column=0, sticky="w", **PAD)
        low_e = ttk.Entry(af, textvariable=rv["low"], width=6)
        low_e.grid(row=1, column=1, sticky="w", **PAD)
        ttk.Label(af, text="high (Hz)").grid(row=1, column=2, sticky="w", **PAD)
        high_e = ttk.Entry(af, textvariable=rv["high"], width=6)
        high_e.grid(row=1, column=3, sticky="w", **PAD)
        rf_ = group("ReHo", 2)
        ttk.Checkbutton(rf_, text="ReHo", variable=rb["reho"]).grid(row=0, column=0, sticky="w", **PAD)
        ttk.Label(rf_, text="neighbours").grid(row=1, column=0, sticky="w", **PAD)
        reho_box = ttk.Combobox(rf_, textvariable=rv["reho"], values=("7", "19", "27"), width=6, state="readonly")
        reho_box.grid(row=1, column=1, sticky="w", **PAD)
        fcg = group("FC strength", 3)
        ttk.Checkbutton(fcg, text="FC strength", variable=rb["fc"]).grid(row=0, column=0, sticky="w", **PAD)
        ttk.Label(fcg, text="mean correlation of every voxel with all others (no options)",
                  foreground=GREY).grid(row=0, column=1, sticky="w", **PAD)
        rw.update(alff_group=af, band_low=low_e, band_high=high_e, reho_group=rf_, reho_box=reho_box,
                  fc_strength_group=fcg)

        rmf = ttk.Frame(rf)
        rmf.grid(row=2, column=0, sticky="ew", padx=4, pady=3)
        restrict_cb = ttk.Checkbutton(rmf, textvariable=restrict_text, variable=rb["mask"])
        restrict_cb.pack(side="left", **PAD)
        restrict_tip = "use the Mask chosen at the top; off = every voxel of the volume"
        _tooltip(restrict_cb, restrict_tip)
        rw["restrict_check"] = restrict_cb
        rw["restrict_tip"] = restrict_tip

        sdf = ttk.LabelFrame(rf, text="Seed FC", padding=4)
        sdf.grid(row=3, column=0, sticky="ew", padx=4, pady=3)
        ttk.Checkbutton(sdf, text="Seed FC", variable=rb["seed"]).grid(row=0, column=0, sticky="w", **PAD)
        ttk.Label(sdf, text="correlation of every voxel with the mean time course of the seed",
                  foreground=GREY, wraplength=420, justify="left").grid(row=0, column=1, columnspan=3,
                                                                       sticky="w", **PAD)
        ttk.Label(sdf, text="seed").grid(row=1, column=0, sticky="w", **PAD)
        seed_combo = ttk.Combobox(sdf, textvariable=rv["seed"], values=(SEED_CROSSHAIR, SEED_LABEL), width=16,
                                  state="readonly")
        seed_combo.grid(row=1, column=1, sticky="w", **PAD)
        ttk.Label(sdf, text="label layer").grid(row=2, column=0, sticky="w", **PAD)
        seed_box = ttk.Combobox(sdf, textvariable=rv["layer"], values=(), width=16, state="readonly",
                                postcommand=lambda: refresh_mask_lists())
        seed_box.grid(row=2, column=1, sticky="w", **PAD)
        seed_boxes.append(seed_box)
        ttk.Label(sdf, text="label").grid(row=3, column=0, sticky="w", **PAD)
        seed_label_map: Dict[str, int] = {}
        seed_label_box = ttk.Combobox(sdf, textvariable=rv["label"], values=(), width=16,
                                      postcommand=lambda: refresh_seed_labels())
        seed_label_box.grid(row=3, column=1, sticky="w", **PAD)
        rw.update(seed_group=sdf, seed_combo=seed_combo, seed_layer_box=seed_box, seed_label_box=seed_label_box)

        def refresh_seed_labels() -> None:
            name = rv["layer"].get()
            lid = next((i for i, n in ctl.label_layers() if n == name), None) if name else None
            pairs = ctl.label_choices(lid)
            seed_label_map.clear()
            seed_label_map.update(dict(pairs))
            seed_label_box.configure(values=tuple(t for t, _v in pairs))
            if pairs and rv["label"].get() not in seed_label_map:
                rv["label"].set(pairs[0][0])

        def seed_label_value() -> int:
            txt = rv["label"].get()
            if txt in seed_label_map:
                return int(seed_label_map[txt])
            m = re.search(r"(\d+)\s*$", txt)
            return int(m.group(1)) if m else 1

        seed_box.bind("<<ComboboxSelected>>", lambda e: refresh_seed_labels())

        def seed_layer_id() -> Optional[str]:
            name = rv["layer"].get()
            return next((i for i, n in ctl.label_layers() if n == name), None) if name else None

        fmf = ttk.LabelFrame(rf, text="FC matrix", padding=4)
        fmf.grid(row=4, column=0, sticky="ew", padx=4, pady=3)
        ttk.Checkbutton(fmf, text="FC matrix", variable=rb["fcm"]).grid(row=0, column=0, sticky="w", **PAD)
        ttk.Label(fmf, text="correlation between the mean time courses of the labels of a label layer",
                  foreground=GREY, wraplength=420, justify="left").grid(row=0, column=1, columnspan=3,
                                                                       sticky="w", **PAD)
        ttk.Label(fmf, text="label layer").grid(row=1, column=0, sticky="w", **PAD)
        fc_box = ttk.Combobox(fmf, textvariable=rv["fclayer"], values=(), width=16, state="readonly",
                              postcommand=lambda: refresh_mask_lists())
        fc_box.grid(row=1, column=1, sticky="w", **PAD)
        seed_boxes.append(fc_box)
        fisher_cb = ttk.Checkbutton(fmf, text="Fisher z", variable=rb["fisher"])
        fisher_cb.grid(row=2, column=1, sticky="w", **PAD)
        fc_summary = tk.StringVar(value="include labels: pick a label layer")
        ttk.Label(fmf, textvariable=fc_summary, foreground=GREY).grid(row=3, column=0, columnspan=3,
                                                                       sticky="w", **PAD)
        fc_plot_btn = ttk.Button(fmf, text="Plot FC matrix",
                                 command=lambda: guarded(lambda: plot_fc_matrix()))
        fc_plot_btn.grid(row=3, column=3, sticky="e", **PAD)
        rw.update(fc_group=fmf, fc_layer_box=fc_box, fc_fisher=fisher_cb, fc_summary=fc_summary,
                  fc_plot=fc_plot_btn)
        fc_win: Dict[str, Any] = {"top": None}

        def fc_layer_id() -> Optional[str]:
            name = rv["fclayer"].get()
            return next((i for i, n in ctl.label_layers() if n == name), None) if name else None

        def refresh_fc_summary() -> None:
            lid = fc_layer_id()
            n = len(ctl.label_choices(lid)) if lid else 0
            fc_summary.set("include labels: %d labels found" % n if lid else "include labels: pick a label layer")

        fc_box.bind("<<ComboboxSelected>>", lambda e: refresh_fc_summary())

        def rest_opts() -> Dict[str, Any]:
            mets = [m for m, k in (("alff", "alff"), ("falff", "falff"), ("reho", "reho"),
                                   ("fc_strength", "fc"), ("seed_fc", "seed")) if rb[k].get()]
            return {"low": num(rv["low"], 0.01), "high": num(rv["high"], 0.1), "mask": rb["mask"].get(),
                    "metrics": mets, "reho_neighbours": int(num(rv["reho"], 27)),
                    "seed": "crosshair" if rv["seed"].get() == SEED_CROSSHAIR else "label",
                    "seed_layer": seed_layer_id(), "seed_label_index": seed_label_value(),
                    "fc_matrix": rb["fcm"].get(), "fc_layer": fc_layer_id(), "fc_fisher": rb["fisher"].get(),
                    "tr": ctl.tr}

        def plot_fc_matrix() -> None:
            opts = rest_opts()
            ctl.compute_fc_matrix(opts)
            fc_win["top"] = open_fc_window(root, ctl, fc_win["top"])
            rw["fc_window"] = fc_win["top"]

        rw["plot_fc_matrix"] = plot_fc_matrix

        def sync_rest(*_a: Any) -> None:
            def st(w: Any, on: bool, normal: str = "normal") -> None:
                w.configure(state=normal if on else "disabled")

            st(low_e, rb["alff"].get() or rb["falff"].get())
            st(high_e, rb["alff"].get() or rb["falff"].get())
            st(reho_box, rb["reho"].get(), "readonly")
            seed_on = bool(rb["seed"].get())
            label_on = seed_on and rv["seed"].get() == SEED_LABEL
            st(seed_combo, seed_on, "readonly")
            st(seed_box, label_on, "readonly")
            st(seed_label_box, label_on)
            fc_on = bool(rb["fcm"].get())
            st(fc_box, fc_on, "readonly")
            st(fisher_cb, fc_on)
            st(fc_plot_btn, fc_on)

        for key_ in ("alff", "falff", "reho", "seed", "fcm"):
            rb[key_].trace_add("write", sync_rest)
        rv["seed"].trace_add("write", sync_rest)
        sync_rest()

        action(rf, 2, "Calculate", lambda: guarded(lambda: ctl.run_rest(rest_opts())))
        rsf = frame(rf, "Results", 5)
        rsf.columnconfigure(0, weight=1)
        rtab = ttk.Frame(rsf)
        rtab.grid(row=0, column=0, sticky="ew")
        ttk.Button(rsf, text="Save maps", command=lambda: guarded(lambda: ctl.save(only="rest"))).grid(
            row=0, column=1, sticky="ne", **PAD)
        rrows: Dict[str, Dict[str, Any]] = {}
        rw.update(results_table=rtab, result_rows=rrows)
        cmap_names = layer_cmaps(app)

        def fmt(v: Any) -> str:
            return "" if v is None else "%.4g" % float(v)

        def sync_row(key: str) -> None:
            r = rrows.get(key)
            if r is None:
                return
            st_ = ctl.rest_style[key]
            r["show"].set(bool(st_["show"]))
            r["cmap"].set(st_["cmap"])
            r["vmin"].set(fmt(st_["vmin"]))
            r["vmax"].set(fmt(st_["vmax"]))
            r["auto"].set(bool(st_["auto"]))
            r["name"].configure(font=("TkDefaultFont", 9, "bold") if ctl.rest_visible == key else "TkDefaultFont")

        def row_change(key: str, **kw: Any) -> None:
            guarded(lambda: ctl.rest_set(key, **kw))

        def entry_change(key: str) -> None:
            r = rrows[key]
            st_ = ctl.rest_style[key]
            if r["vmin"].get() == fmt(st_["vmin"]) and r["vmax"].get() == fmt(st_["vmax"]):
                return  # nothing typed: Auto stays on
            guarded(lambda: ctl.rest_set(key, vmin=r["vmin"].get(), vmax=r["vmax"].get()))

        def build_results() -> None:
            for w in rtab.winfo_children():
                w.destroy()
            rrows.clear()
            keys = ctl.rest_keys()
            map_table_header(rtab, {"padx": 3}, foreground=GREY)
            if not keys:
                ttk.Label(rtab, text="no results yet: choose maps and press Calculate", foreground=GREY).grid(
                    row=1, column=0, columnspan=7, sticky="w", padx=3)
                return
            for i, key in enumerate(keys, start=1):
                r = map_table_row(
                    rtab, i, ctl.rest_names.get(key, key), cmap_names,
                    {"show": lambda k=key: row_change(k, show=bool(rrows[k]["show"].get())),
                     "range": lambda k=key: entry_change(k),
                     "auto": lambda k=key: row_change(k, auto=bool(rrows[k]["auto"].get())),
                     "sym": lambda k=key: row_change(k, sym=True, auto=False)},
                    {"padx": 3}, 8, 7)
                rrows[key] = r
                r["name"].bind("<Button-1>", lambda e, k=key: guarded(lambda: ctl.rest_select(k)))
                r["cmap_box"].bind("<<ComboboxSelected>>",
                                   lambda e, k=key: row_change(k, cmap=rrows[k]["cmap"].get()))
                rrows[key] = r
                sync_row(key)

        def refresh_results_styles() -> None:
            if set(rrows) != set(ctl.rest_keys()):
                build_results()
            for key in list(rrows):
                sync_row(key)

        build_results()
        rw.update(build_results=build_results, refresh_results=refresh_results_styles)

        # ---- QC
        qf = scrolled("QC")
        input_box(qf, "qc")
        qif = frame(qf, "Options", 1)
        radius, mc_qc = tk.StringVar(value="5"), tk.BooleanVar(value=False)
        entry(qif, "FD radius (mm)", radius, 0, 0, 8)
        ttk.Checkbutton(qif, text="Motion correction", variable=mc_qc).grid(row=1, column=1, sticky="w", **PAD)
        ttk.Button(qif, text="Load motion", command=lambda: guarded(lambda: _ask(
            filedialog.askopenfilename, ctl.load_motion))).grid(row=2, column=1, sticky="w", **PAD)
        action(qf, 2, "Run QC", lambda: guarded(lambda: ctl.run_qc(
            {"radius_mm": num(radius, 5.0), "motion_correct": bool(mc_qc.get())})))
        mof = frame(qf, "Motion parameters", 3)
        mof.columnconfigure(0, weight=1)
        mtc = tk.Canvas(mof, width=200, height=90, background="white")
        mtc.grid(row=0, column=0, sticky="ew")
        mrc = tk.Canvas(mof, width=200, height=90, background="white")
        mrc.grid(row=1, column=0, sticky="ew")
        mfc = tk.Canvas(mof, width=200, height=90, background="white")
        mfc.grid(row=2, column=0, sticky="ew")
        ttk.Button(mof, text="Plot in viewer", command=lambda: guarded(lambda: ctl.show_motion_plot(
            num(radius, 5.0)))).grid(row=3, column=0, sticky="e", **PAD)

        def draw_motion(_e: Any = None) -> None:
            ms = ctl.motion_series(num(radius, 5.0))
            if ms is None:
                for cv_, t_ in ((mtc, "translations (mm)"), (mrc, "rotations (deg)"), (mfc, "FD (mm)")):
                    _line_plot(cv_, [], "%s: run Motion correction or load motion" % t_)
                return
            x_ = ms["x"]
            _line_plot(mtc, [(x_, ms["translations"][:, i], None, _COLOURS[i]) for i in range(3)],
                       "translations (mm): " + ", ".join(ms["translation_labels"]))
            _line_plot(mrc, [(x_, ms["rotations"][:, i], None, _COLOURS[i]) for i in range(3)],
                       "rotations (deg): " + ", ".join(ms["rotation_labels"]))
            _line_plot(mfc, [(x_, ms["fd"], None, _COLOURS[0])], "FD (mm)")

        for cv_ in (mtc, mrc, mfc):
            cv_.bind("<Configure>", draw_motion)
        qrf = frame(qf, "Results", 4)
        qrf.columnconfigure(0, weight=1)
        fdc = tk.Canvas(qrf, width=200, height=110, background="white")
        fdc.grid(row=0, column=0, sticky="ew")
        dvc = tk.Canvas(qrf, width=200, height=110, background="white")
        dvc.grid(row=1, column=0, sticky="ew")
        tsf = ttk.Frame(qrf)
        tsf.grid(row=2, column=0, sticky="ew")
        tsf.columnconfigure(0, weight=1)
        tsl = tk.StringVar(value="tSNR: run QC")
        ttk.Label(tsf, textvariable=tsl, wraplength=360, justify="left").grid(row=0, column=0, sticky="w", **PAD)
        tsc = tk.Canvas(tsf, width=200, height=110, background="white")
        tsc.grid(row=1, column=0, sticky="ew")
        qtab = ttk.Frame(tsf)
        qtab.grid(row=2, column=0, sticky="ew")
        qtext = tk.Text(qrf, height=6, width=20)
        qtext.grid(row=3, column=0, sticky="ew")
        rep_fmt = tk.StringVar(value="pdf")
        repf = ttk.Frame(qrf)
        repf.grid(row=4, column=0, sticky="e")
        ttk.Button(repf, text="Carpet", command=lambda: guarded(lambda: show_carpet())).pack(side="left", **PAD)
        ttk.Combobox(repf, textvariable=rep_fmt, values=("pdf", "png"), width=5, state="readonly").pack(
            side="left", **PAD)
        ttk.Button(repf, text="Save report...", command=lambda: guarded(
            lambda: ctl.save_qc_report(rep_fmt.get()))).pack(side="left", **PAD)

        def draw_qc_plots(_e: Any = None) -> None:
            r = ctl.qc_result
            if r is None:
                return
            t = np.arange(len(r["dvars"]))
            marks = [float(i) for i in r["spikes"]]
            if r["fd"] is not None:
                _line_plot(fdc, [(t, r["fd"], None, _COLOURS[0])], "FD (mm)", marks)
            else:
                _line_plot(fdc, [], "FD: load motion parameters")
            _line_plot(dvc, [(t, r["dvars"], None, _COLOURS[1])], "DVARS (std)", marks)

        def draw_tsnr(_e: Any = None) -> None:
            if ctl.qc_result is None:
                tsl.set("tSNR: run QC")
                _line_plot(tsc, [], "tSNR histogram: run QC")
                return
            tsl.set(ctl.qc_tsnr_line())
            _hist_plot(tsc, ctl.qc_tsnr_values(), "tSNR", float(ctl.qc_result["summary"]["tsnr_mean"]))

        fdc.bind("<Configure>", draw_qc_plots)
        dvc.bind("<Configure>", draw_qc_plots)
        tsc.bind("<Configure>", draw_tsnr)
        qrows: Dict[str, Dict[str, Any]] = {}
        rw.update(qc_table=qtab, qc_rows=qrows, qc_line=tsl, qc_hist=tsc)
        qcmaps = layer_cmaps(app)

        def qc_fmt(v: Any) -> str:
            return "" if v is None else "%.4g" % float(v)

        def sync_qc_row(key: str) -> None:
            r = qrows.get(key)
            if r is None:
                return
            st_ = ctl.qc_style[key]
            r["show"].set(bool(st_["show"]))
            r["cmap"].set(st_["cmap"])
            r["vmin"].set(qc_fmt(st_["vmin"]))
            r["vmax"].set(qc_fmt(st_["vmax"]))
            r["auto"].set(bool(st_["auto"]))
            r["name"].configure(font=("TkDefaultFont", 9, "bold") if ctl.qc_visible == key else "TkDefaultFont")

        def qc_row_change(key: str, **kw: Any) -> None:
            guarded(lambda: ctl.qc_set(key, **kw))

        def qc_entry_change(key: str) -> None:
            r = qrows[key]
            st_ = ctl.qc_style[key]
            if r["vmin"].get() == qc_fmt(st_["vmin"]) and r["vmax"].get() == qc_fmt(st_["vmax"]):
                return
            guarded(lambda: ctl.qc_set(key, vmin=r["vmin"].get(), vmax=r["vmax"].get()))

        def build_qc_table() -> None:
            for w in qtab.winfo_children():
                w.destroy()
            qrows.clear()
            keys = ctl.qc_keys()
            map_table_header(qtab, {"padx": 3}, foreground=GREY)
            if not keys:
                ttk.Label(qtab, text="no maps yet: press Run QC", foreground=GREY).grid(
                    row=1, column=0, columnspan=7, sticky="w", padx=3)
                return
            for i, key in enumerate(keys, start=1):
                r = map_table_row(
                    qtab, i, ctl.QC_ROW[key], qcmaps,
                    {"show": lambda k=key: qc_row_change(k, show=bool(qrows[k]["show"].get())),
                     "range": lambda k=key: qc_entry_change(k),
                     "auto": lambda k=key: qc_row_change(k, auto=bool(qrows[k]["auto"].get())),
                     "sym": lambda k=key: qc_row_change(k, sym=True, auto=False)},
                    {"padx": 3}, 8, 7)
                qrows[key] = r
                r["name"].bind("<Button-1>", lambda e, k=key: guarded(lambda: ctl.qc_select(k)))
                r["cmap_box"].bind("<<ComboboxSelected>>",
                                   lambda e, k=key: qc_row_change(k, cmap=qrows[k]["cmap"].get()))
                sync_qc_row(key)

        def refresh_qc_table() -> None:
            if set(qrows) != set(ctl.qc_keys()):
                build_qc_table()
            for key in list(qrows):
                sync_qc_row(key)

        build_qc_table()
        rw.update(build_qc_table=build_qc_table, refresh_qc_table=refresh_qc_table)

        def draw_qc() -> None:
            r = ctl.qc_result
            if r is None:
                return
            draw_qc_plots()
            draw_tsnr()
            qtext.delete("1.0", "end")
            s = r["summary"]
            qtext.insert("end", "spikes: %s\n" % (", ".join(map(str, r["spikes"])) or "none"))
            par = r.get("motion")
            if r.get("motion_estimated") and par is not None:
                qtext.insert("end", "estimated motion (min / max):\n")
                for j, c in enumerate(_MOTION_COLS):
                    qtext.insert("end", "  %s: %.4g / %.4g\n" % (c, par[:, j].min(), par[:, j].max()))
            for k in sorted(s):
                if k != "spike_indices":
                    qtext.insert("end", "%s: %s\n" % (k, s[k]))

        def show_carpet() -> None:
            r = ctl.qc_result
            if r is None:
                raise ValueError("carpet: run QC first")
            mat = np.asarray(r["carpet"], dtype=float)
            step = max(1, mat.shape[0] // 300)
            mat = mat[::step]
            z = (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-9)
            gr = (np.clip(z, -3, 3) + 3) / 6 * 255
            rgb = np.repeat(gr.astype(np.uint8)[:, :, None], 3, axis=2)
            topw = tk.Toplevel(root)
            topw.title("Carpet plot")
            hdr = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0])
            img = tk.PhotoImage(data=hdr + rgb.tobytes(), format="PPM")
            scale = max(1, 600 // max(1, rgb.shape[1]))
            if scale > 1:
                img = img.zoom(scale, 1)
            lbl = ttk.Label(topw, image=img)
            lbl.image = img  # keep a reference
            lbl.pack()

        # ---- high-pass clarity
        def pp_cutoff_seconds() -> Optional[float]:
            filt, val = pp["filt"].get(), num(pp["cutoff"], 0.0)
            if filt == "high-pass" and val > 0:
                return val if pp["unit"].get() == "s" else 1.0 / val
            if filt == "band-pass" and num(pp["low"], 0.0) > 0:
                return 1.0 / num(pp["low"], 0.0)
            return None

        def refresh_hp(*_a: Any, status: bool = True) -> None:
            cycles = ctl.task_cycles()
            pp_conv.set(cutoff_other_unit(num(pp["cutoff"], 0.0), pp["unit"].get()))
            w1 = highpass_warning(pp_cutoff_seconds(), cycles)
            pp_warn.set(w1 or "")
            dv = num(g["drift"], 0.0)
            g_conv.set(cutoff_other_unit(dv, "s"))
            w2 = highpass_warning(dv if dv > 0 else None, cycles)
            lines = []
            applied = ctl.applied_highpass()
            if applied:
                lines.append("data already high-passed at %g s (drift regressors are optional)" % applied)
            if w2:
                lines.append(w2)
            g_drift_hint.set("\n".join(lines))
            if status and (w1 or w2):
                status_var.set(w1 or w2)

        for var_ in (pp["cutoff"], pp["unit"], pp["filt"], pp["low"], g["drift"]):
            var_.trace_add("write", refresh_hp)

        def tab_scroll(title: str) -> Tuple[Any, Any]:
            """(canvas, scrollbar) of the sub-tab ``title`` (for tests)."""
            for t in nb.tabs():
                if nb.tab(t, "text") == title:
                    for w in nb.nametowidget(t).winfo_children():
                        if w.winfo_class() == "Canvas":
                            canvas = w
                        elif w.winfo_class() == "TScrollbar":
                            bar = w
                    return canvas, bar
            raise KeyError(title)

        root.fmri_vars = {  # type: ignore[attr-defined]  # exposed for tests
            "avg_hint": avg_hint, "avg_result": avg_var, "glm_hint": glm_hint, "pp_hint": pp_hint,
            "pp_cutoff_conv": pp_conv, "pp_warning": pp_warn, "drift_conv": g_conv,
            "drift_hint": g_drift_hint, "status": status_var, "hrf": g["hrf"], "derivatives": g["der"],
            "pp": pp, "glm": g, "input_boxes": input_boxes,
            "hrf_fields": hrf_fields, "reset_button": reset_btn, "derivatives_box": der_box,
            "contrasts_box": ctext, "contrasts_text": ct_get, "cluster_tree": ctree, "cluster_popup": cpop,
            "show_clusters": show_cl_btn, "find_clusters_button": find_btn, "apply_button": apply_btn,
            "apply": apply_layers, "threshold_entry": thr_entry, "map_rows": row_vars, "map_table": map_table,
            "time_plot_frame": tpf, "plot_button": plot_btn, "results_canvas": lambda: rp.tab_canvas,
            "results_tab": rp.tab_outer, "mask_tooltip": mask_help, "mask_value_label": mask_value_lbl, "atlas_label": atlas_lbl,
            "marker_label": marker_lbl, "save_button": save_btn, "shared_bar": shared_bar,
            "shared_run": shared_run, "shared_cancel": shared_cancel, "log_button": log_btn,
            "bottom_bar": bottom, "hint": hint_var, "tab_row_widget": nb, "tab_scroll": tab_scroll,
            "results_hint": res_hint_label, "results_hint_text": res_hint, "results_body": results_frame, "contrast": cl_con, "map": cl_map,
            "tp_source": tp_src, "tp_number": tp_idx, "tp_box": tp_box, "find_clusters": find_clusters_gui,
            "run_glm": run_glm_gui, "notebook": nb, "min_size": cl_min, "cluster_auto": cl_auto,
            "niseg": ns, "niseg_note": ns_note, "niseg_result": ns_res, "niseg_opts": ns_opts,
            "niseg_model_box": ns_model_box, "niseg_device_box": ns_device_box, "niseg_refresh_match": refresh_niseg_match, "pp_opts": pp_opts, "mask_box": mask_box, "marker_box": marker_box,
            "marker_mode": marker_var, "rest": rw, "rest_vars": (rb, rv), "restrict_text": restrict_text, "tr_var": tr_var, "data_var": data_var, "report_format": rep_fmt}
        root.fmri_glm_opts = glm_opts  # type: ignore[attr-defined]

        # ---- wiring
        def refresh_progress() -> None:
            running = bool(ctl.running)
            no_ev = not has_events()
            avg_hint.set("Average needs events (Paradigm, task analysis only)." if no_ev else "")
            glm_hint.set("GLM needs events (Paradigm, task analysis only)." if not glm_has_events() else "")
            label, frac = ctl.progress
            shared_bar.configure(value=100.0 * frac if running else 0.0)
            shared_cancel.state(["!disabled"] if running else ["disabled"])
            act = tab_actions.get(nb.select()) if nb.tabs() else None
            if act is None:
                shared_run.configure(text="Run", command=lambda: None)
                shared_run.state(["disabled"])
                hint_var.set("")
            else:
                shared_run.configure(text=act["text"], command=act["command"])
                gate = act["gate"]
                ok = not running and (gate is None or gate())
                shared_run.state(["!disabled"] if ok else ["disabled"])
                hv = act["hint"]
                hint_var.set(hv.get() if hv is not None else "")
            if running and label:
                status_var.set(label)

        def refresh_data() -> None:
            kinds = ctl.available_data()
            data_box.configure(values=tuple(kinds))
            data_var.set(SEM_NAME if ctl.sem_shown else ctl.data_kind)
            for action, (var, box) in input_boxes.items():
                box.configure(values=tuple(ctl.input_options(action)))
                var.set(ctl.input_for(action) or "")
            if ctl.discarded:
                shift_var.set("%d volumes discarded: onsets shifted by %g s (Average and GLM on Preprocessed data)"
                              % (ctl.discarded, ctl.discarded * float(ctl.tr or 0.0)))
            else:
                shift_var.set("")
            a = ctl.averaged
            if a is not None:
                avg_var.set("%d events averaged, %d skipped, window -%g..+%g s"
                            % (a["n_events"], a["n_skipped"], a["pre"], a["post"]))
            else:
                avg_var.set("")
            if ctl.pipeline_record and ctl.preprocessed is not None:
                pp_res.set("Preprocessed: " + ", ".join(st["name"] for st in ctl.pipeline_record))
            refresh_model()
            refresh_hp(status=False)

        def on_tab_changed(_e: Any = None) -> None:
            refresh_progress()
            try:
                text = nb.tab(nb.select(), "text")
            except tk.TclError:
                return
            if text in ("Average", "GLM model", "GLM results") and not glm_has_events():
                status_var.set(EVENTS_MSG)

        nb.bind("<<NotebookTabChanged>>", on_tab_changed)

        def on_change(what: str) -> None:
            status_var.set(ctl.status)
            try:
                save_btn.state(["disabled"] if ctl.external else ["!disabled"])
            except Exception:  # noqa: BLE001
                pass
            if what == "tr" and ctl.tr is not None:
                tr_var.set("%g" % ctl.tr)
            if what == "source":
                refresh_niseg_result()
            if what in ("source", "label_layers", "invalidated", "header_tr"):
                refresh_mask_lists()
                refresh_ids()
            if what in ("header_tr", "source"):
                h = ctl.header_tr()
                hdr_var.set("header: %g s" % h if h is not None else "")
                use_btn.state(["!disabled"] if h is not None else ["disabled"])
            if what in ("data", "events"):
                refresh_data()
            if what in ("results", "layers"):
                labels_ = [ctl.contrast_label(n) for n in ctl.contrast_names()]
                cl_combo.configure(values=tuple(labels_))
                if labels_ and cl_con.get() not in labels_:
                    cl_con.set(labels_[0])
                if what == "results" or not row_vars:
                    build_map_rows()
                else:
                    refresh_rows()
                show_results(bool(ctl.glm_maps))
                if what == "results" and ctl.glm_maps:
                    nb.select(rp.tab_outer)
                refresh_model()
            if what in ("invalidated", "data") and not ctl.glm_maps:
                show_results(False)
                build_map_rows()
            if what == "clusters":
                ctree.delete(*ctree.get_children())
                cpop.title(cluster_title())
                for r in ctl.cluster_table:
                    pos = r.get("peak_xyz") or r["peak_ijk"]
                    pf = r.get("p_fwe")
                    ctree.insert("", "end", iid=str(r["label"]), values=(
                        r["label"], "+" if r["sign"] > 0 else "-", r["size"],
                        "%.1f" % r.get("volume_mm3", 0.0), "%.3g" % r["peak"],
                        "-" if pf is None else "%.3f" % pf,
                        "%.1f, %.1f, %.1f" % tuple(pos)))
                cl_auto.set(ctl.extent_text)
                refresh_ids()
                if ctl.cluster_table:
                    show_cluster_popup()
            if what in ("rest", "rest_style"):
                refresh_results_styles()
            if what in ("source", "label_layers", "invalidated", "data", "fc"):
                refresh_fc_summary()
            if what == "events":
                a_cond_box.configure(values=("all",) + tuple(sorted({str(r["trial_type"]) for r in ctl.events})))
                tree.delete(*tree.get_children())
                for r in ctl.events:
                    tree.insert("", "end", values=(r["onset"], r["duration"], r["trial_type"]))
            if what in ("invalidated", "data"):
                refresh_results_styles()
            if what in ("motion", "qc", "data"):
                draw_motion()
            if what == "qc":
                draw_qc()
            if what in ("qc", "qc_style", "invalidated", "data"):
                refresh_qc_table()
            if what in ("invalidated", "data"):
                draw_tsnr()
            if what in ("events", "data", "tr", "source"):
                refresh_hp()
            show_cl_btn.state(["!disabled"] if ctl.cluster_table else ["disabled"])
            if what in ("events", "data"):
                refresh_cond_names()
            refresh_progress()

        ctl.on_change = on_change

        def poll() -> None:
            try:
                ctl.pump()
                if ctl.running:
                    refresh_progress()
                root.after(100, poll)
            except tk.TclError:
                pass  # widget destroyed

        refresh_model()
        refresh_hp(status=False)
        on_hrf()
        refresh_progress()
        ctl.attach()
        root.bind("<Destroy>", lambda e: ctl.detach() if e.widget is root else None)
        poll()
        return root


hook = FmriViewerHook()
