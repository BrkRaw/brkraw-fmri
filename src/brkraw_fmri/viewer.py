"""brkraw viewer extension for fMRI: one "fMRI" tab with Paradigm, GLM, Averages, Resting state and QC.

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

import logging
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import clusters, epochs, glm, metrics, motion as motion_mod, outputs, paradigm, preprocess, qc

logger = logging.getLogger("brkraw_fmri.viewer")

__all__ = [
    "FmriController", "FmriViewerHook", "hook", "compute_glm", "compute_rest", "compute_qc",
    "compute_averages", "load_motion", "voxel_size_from_affine", "estimate_motion",
]

Row = Dict[str, Any]
TR_MSG = "enter the volume TR (s) first"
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
    condition), ``threshold`` (|z| below it is set to 0 in the t and z maps).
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
            vol = np.array(maps[key], dtype=float)
            if thr > 0 and key in ("t", "z"):
                vol[np.abs(maps["z"]) < thr] = 0.0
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
    mask = preprocess.intensity_mask(data)
    radius = float(opts.get("radius_mm", 5.0))
    fd_thr = float(opts.get("fd_thr", 0.5))
    dv_thr = float(opts.get("dvars_thr", 1.5))
    dv = qc.dvars(data, mask)
    fd = qc.framewise_displacement(motion, radius) if motion is not None else None
    if fd is not None and fd.shape[0] != data.shape[3]:
        raise ValueError("motion: got %d rows, expected %d volumes" % (fd.shape[0], data.shape[3]))
    flags = qc.spikes(fd if fd is not None else np.zeros_like(dv), dv, fd_thr, dv_thr)
    summary = qc.qc_summary(data, mask, motion, radius_mm=radius, fd_thr=fd_thr, dvars_thr=dv_thr)
    return {
        "motion": motion, "fd": fd, "dvars": dv, "spikes": np.flatnonzero(flags).tolist(), "summary": summary,
        "carpet": qc.carpet(data, mask),
        "maps": [("tsnr", None, qc.tsnr(data, mask)), ("mean", None, qc.temporal_mean(data)),
                 ("std", None, qc.temporal_std(data))],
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
        self.window: Dict[str, Any] = {}
        self.pipeline_record: List[dict] = []
        self._affine: Optional[np.ndarray] = None
        self._series: Optional[Tuple[Any, np.ndarray, np.ndarray]] = None  # (key, data, affine)
        self.nifti_path: Optional[Path] = None
        self.mask_path: Optional[Path] = None
        self._mask: Optional[np.ndarray] = None
        self.label_path: Optional[Path] = None
        self._labels: Optional[np.ndarray] = None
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
        self.results = []
        self.layer_ids = []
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
        self.on_change("source")

    def load_labels(self, path: Any) -> None:
        self._labels = np.rint(self._load_3d(path, "labels")).astype(int)
        self.label_path = Path(str(path))
        self.on_change("source")

    def _ijk(self) -> Tuple[int, int, int]:
        return tuple(int(v) for v in self.api.view.crosshair)  # type: ignore[return-value]

    def _series_key(self) -> Any:
        api = self.api
        if self.external:
            return ("external", getattr(api, "scan_id", None))
        return (getattr(api, "scan_id", None), getattr(api, "reco_id", None))

    def image(self) -> Tuple[np.ndarray, np.ndarray]:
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
        if self._mask is not None and self._mask.shape == tuple(np.shape(data)[:3]):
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

    def detach(self) -> None:
        ev = getattr(getattr(self.app, "viewer_api", None), "events", None)
        for tok in self._tokens:
            try:
                ev.unsubscribe(tok)
            except Exception:  # noqa: BLE001
                pass
        self._tokens = []

    def _on_crosshair(self, **kwargs: Any) -> None:
        self.on_change("crosshair")

    def _on_scan(self, **kwargs: Any) -> None:
        self._series = None
        self.on_change("header_tr")

    def _on_invalidated(self, **kwargs: Any) -> None:
        self._series = None
        self.layer_ids = []  # the viewer drops grid-bound layers itself
        self.cluster_layer = None
        self._affine = None
        self.on_change("invalidated")

    # ---- paradigm
    def add_event(self, onset: float, duration: float, trial_type: str) -> None:
        self.events.append({"onset": float(onset), "duration": float(duration),
                            "trial_type": str(trial_type)})
        self.events.sort(key=lambda r: r["onset"])
        self.on_change("events")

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
            try:
                self.layers.remove_overlay(lid)
            except Exception:  # noqa: BLE001 - already gone
                pass
        self.layer_ids = []
        affine = self._affine
        for result, label, vol in maps:
            name = "%s %s%s" % (prefix, result, (": " + label) if label else "")
            lid = self.layers.add_overlay(vol, affine, name=name, kind="image", cmap=cmap, alpha=alpha)
            self.layer_ids.append(lid)

    # ---- GLM
    def run_glm(self, opts: Dict[str, Any]) -> threading.Thread:
        data, _ = self.image()
        events = [dict(r) for r in self.events]
        tr = self.need_tr(opts)
        check_events_in_run(events, int(np.shape(data)[3]), tr)
        cmap, alpha = str(opts.get("cmap", "hot")), float(opts.get("alpha", 0.7))

        def done(maps: List[Result]) -> None:
            self.results = list(maps)
            self._replace_layers(maps, "GLM", cmap, alpha)
            self._done_status("GLM done: %d maps" % len(maps))
            self.on_change("results")

        return self.submit(lambda: compute_glm(data, tr, events, opts), done)

    # ---- averages
    def timeseries(self, source: str = "crosshair", layer: Optional[str] = None,
                   label: Optional[int] = None) -> Tuple[np.ndarray, str]:
        """Time series (t,) of the crosshair voxel, the first ROI or a label (main thread)."""
        api = self.api
        if source == "crosshair":
            data, _ = self.image()
            x, y, z = self._ijk()
            return np.asarray(data[x, y, z, :], dtype=float), "voxel %d,%d,%d" % (x, y, z)
        if source == "label" and self._labels is not None:
            data, _ = self.image()
            ids = [int(label)] if label is not None else sorted(int(v) for v in np.unique(self._labels) if v)
            sel = np.isin(self._labels, ids) if ids else np.zeros(self._labels.shape, bool)
            if not sel.any():
                raise ValueError("label: got no voxels")
            return np.asarray(data[sel].mean(axis=0), dtype=float), "label %s" % (ids[0] if ids else "")
        if source == "roi":
            rois = api.rois.list()
            if not rois:
                raise ValueError("roi: got none, expected a drawn ROI")
            if self.external:
                return self._external_roi_series(rois[0])
            tc = api.rois.timecourse(rois[0]["id"], wait=True, timeout=10.0)
            return np.asarray(tc["mean"], dtype=float), "ROI %s" % rois[0]["id"]
        if source == "label":
            if layer is None:
                raise ValueError("layer: got none, expected a label layer id")
            curves = api.rois.label_timecourse(layer, label)
            if not curves:
                raise ValueError("label: got no voxels")
            key = sorted(curves)[0]
            return np.asarray(curves[key], dtype=float), "label %s" % key
        raise ValueError("source: got %r, expected crosshair, roi or label" % source)

    def _external_roi_series(self, roi: Dict[str, Any]) -> Tuple[np.ndarray, str]:
        """Mean over a ROI built here: the viewer computes no ROI timecourse for an external image."""
        title = "ROI %s" % roi.get("id", "")
        geometry = roi.get("geometry")
        try:
            if geometry is None:
                raise ValueError("no geometry")
            from brkraw_viewer.core.roi import roi_mask

            data, _ = self.image()
            axis, index = int(roi.get("axis", 2)), int(roi.get("index", 0))
            plane = tuple(int(n) for a, n in enumerate(data.shape[:3]) if a != axis)
            plane_mask = np.asarray(roi_mask(str(roi["shape"]), plane, geometry), dtype=bool)
            mask = np.zeros(data.shape[:3], dtype=bool)
            sl = [slice(None)] * 3
            sl[axis] = index
            mask[tuple(sl)] = plane_mask
            if not mask.any():
                raise ValueError("empty mask")
        except Exception as exc:  # noqa: BLE001 - fall back to the crosshair
            self.set_status("ROI %s cannot be rasterised for an external image (%s); "
                            "using the crosshair" % (roi.get("id", ""), exc))
            data, _ = self.image()
            x, y, z = self._ijk()
            return np.asarray(data[x, y, z, :], dtype=float), "voxel %d,%d,%d" % (x, y, z)
        return np.asarray(data[mask].mean(axis=0), dtype=float), title

    def compute_average(self, opts: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        tr = self.need_tr(opts)
        ts, title = self.timeseries(str(opts.get("source", "crosshair")), opts.get("layer"),
                                    opts.get("label"))
        self.average = compute_averages(ts, self.events, tr, opts)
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

    def make_clusters(self, opts: Dict[str, Any]) -> threading.Thread:
        """Threshold a z or t map of the last run into clusters; adds ONE label layer."""
        contrast = opts.get("contrast") or (self.contrast_names() or [None])[0]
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
        min_size = int(opts.get("min_size", 1))
        conn = int(opts.get("connectivity", 26))
        mask = self._mask

        def done(res: Tuple[np.ndarray, List[dict]]) -> None:
            labels, table = res
            if not table:
                self.cluster_table = []
                self._done_status("clusters: none above threshold %g" % thr)
                self.on_change("clusters")
                return
            lid = self.layers.add_overlay(labels, affine, name="%s clusters" % contrast, kind="label",
                                          editable=True)
            api = self.api
            colours = _cluster_colours(table)
            for row, rgb in zip(table, colours):
                api.set_label_name(lid, int(row["label"]), str(row["name"]))
                api.set_label_color(lid, int(row["label"]), rgb)
                row["rgb"] = rgb
            self.cluster_layer = lid
            self.cluster_table = table
            self._done_status("clusters: %d in layer %r" % (len(table), "%s clusters" % contrast))
            self.on_change("clusters")

        return self.submit(lambda: clusters.find_clusters(
            vol, thr, two_sided=two, min_size=min_size, connectivity=conn, mask=mask, voxel_size=vox), done)

    # ---- window averages over ROIs and labels
    def _roi_mask(self, roi: Dict[str, Any], data: np.ndarray) -> np.ndarray:
        from brkraw_viewer.core.roi import roi_mask

        geometry = roi.get("geometry")
        if geometry is None:
            raise ValueError("no geometry")
        axis, index = int(roi.get("axis", 2)), int(roi.get("index", 0))
        plane = tuple(int(n) for a, n in enumerate(data.shape[:3]) if a != axis)
        plane_mask = np.asarray(roi_mask(str(roi["shape"]), plane, geometry), dtype=bool)
        mask = np.zeros(data.shape[:3], dtype=bool)
        sl = [slice(None)] * 3
        sl[axis] = index
        mask[tuple(sl)] = plane_mask
        if not mask.any():
            raise ValueError("empty mask")
        return mask

    def label_layers(self) -> List[Tuple[str, str]]:
        """(layer id, name) of the viewer's label layers."""
        try:
            return [(str(li.id), str(li.name)) for li in self.layers.list_layers()
                    if getattr(li, "kind", "") == "label"]
        except Exception:  # noqa: BLE001 - older viewer
            return []

    def source_series(self, source: str, layer: Optional[str] = None
                      ) -> List[Tuple[str, Tuple[int, int, int], np.ndarray]]:
        """Curves to average: (name, rgb, series (t,)) for the crosshair, each ROI or each label."""
        data, _ = self.image()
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
                try:
                    mask = self._roi_mask(roi, data)
                    ts = np.asarray(data[mask].mean(axis=0), dtype=float)
                except Exception as exc:  # noqa: BLE001
                    if self.external:
                        raise ValueError("%s: cannot be rasterised (%s)" % (name, exc))
                    tc = self.api.rois.timecourse(roi["id"], wait=True, timeout=10.0)
                    ts = np.asarray(tc["mean"], dtype=float)
                out.append((name, rgb, ts))
                self._values.append(i + 1)
            return out
        if source == "label":
            if not layer:
                raise ValueError("layer: got none, expected a label layer id")
            arr = np.rint(np.asarray(self.layers.get_overlay_array(layer))).astype(int)
            if arr.shape != tuple(data.shape[:3]):
                raise ValueError("layer: grid %s differs from the series %s" % (arr.shape, data.shape[:3]))
            table = self.api.label_table(layer)
            out = []
            for value in sorted(int(v) for v in np.unique(arr) if v > 0):
                entry = table.get(value, {})
                name = entry.get("name") or "label %d" % value
                rgb = tuple(int(c) for c in entry.get("rgb", _rgb(_COLOURS[value % len(_COLOURS)])))
                out.append((name, rgb, np.asarray(data[arr == value].mean(axis=0), dtype=float)))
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
        events = [r for r in self.events if not cond or cond == "all" or str(r.get("trial_type")) == cond]
        if not events:
            raise ValueError("condition %r: got no events" % cond)
        tr = self.need_tr(opts)
        entries = []
        time = None
        series_list = self.source_series(str(opts.get("source", "crosshair")), opts.get("layer"))
        for (name, rgb, ts), value in zip(series_list, self._values):
            res = epochs.window_average(ts, events, tr, pre=float(opts.get("pre", 2.0)),
                                        post=float(opts.get("post", 10.0)))
            time = res["time"]
            entries.append({"value": int(value), "name": name, "colour": tuple(int(c) for c in rgb), "color": "#%02x%02x%02x" % tuple(rgb), "rgb": tuple(rgb),
                            "mean": res["mean"], "sem": res["sem"], "n": res["n"]})
        self.window = {"title": "%s window average" % (cond if cond and cond != "all" else "all events"),
                       "time": time, "entries": entries}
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
        show(self.window["title"], [float(v) for v in self.window["time"]], entries)
        self.set_status("window average shown in the viewer")
        return True

    # ---- resting state
    def run_rest(self, opts: Dict[str, Any]) -> threading.Thread:
        data, affine = self.image()
        opts = dict(opts)
        tr = self.need_tr(opts)
        vox = voxel_size_from_affine(affine)
        motion = self.motion
        seed_ts = None
        if "seed_fc" in (opts.get("metrics") or []):
            src = opts.get("seed", "crosshair")
            if src == "crosshair":
                opts["seed_xyz"] = self._ijk()
            else:
                seed_ts, title = self.timeseries(src, opts.get("seed_layer"), opts.get("seed_label_index"))
                seed_ts = seed_ts[int(opts.get("discard", 0) or 0):]
                opts["seed_label"] = title.replace(" ", "")
        cmap, alpha = str(opts.get("cmap", "viridis")), float(opts.get("alpha", 0.8))
        self.pipeline_record: List[dict] = []

        correct = bool(opts.get("motion_correct"))

        def job() -> Tuple[List[Result], List[dict], Optional[np.ndarray]]:
            d, m = data, motion
            if correct:
                d, m = estimate_motion(data, vox)
            maps, record = compute_rest(d, tr, vox, opts, m, seed_ts)
            if correct:
                record = [{"name": "motion_correct"}] + list(record)
            return maps, record, (m if correct else None)

        def done(res: Tuple[List[Result], List[dict], Optional[np.ndarray]]) -> None:
            maps, record, est = res
            if est is not None:
                self.estimated_motion = est
                self.on_change("motion")
            self.results = list(maps)
            self.pipeline_record = record
            self._replace_layers(maps, "Rest", cmap, alpha)
            self._done_status("resting state done: %d maps" % len(maps))
            self.on_change("results")

        return self.submit(job, done)

    # ---- QC
    def run_qc(self, opts: Dict[str, Any]) -> threading.Thread:
        self.need_tr(opts)
        data, affine = self.image()
        motion = self.motion
        vox = voxel_size_from_affine(affine)
        correct = bool(opts.get("motion_correct"))
        cmap, alpha = str(opts.get("cmap", "viridis")), float(opts.get("alpha", 0.8))

        def job() -> dict:
            d, m = data, motion
            if correct:
                d, m = estimate_motion(data, vox)
            res = compute_qc(d, m, opts)
            res["motion_estimated"] = correct
            return res

        def done(res: dict) -> None:
            if res.get("motion_estimated"):
                self.estimated_motion = res["motion"]
            self.qc_result = res
            self.results = list(res["maps"])
            self._replace_layers(res["maps"], "QC", cmap, alpha)
            self._done_status("QC done: %d spikes" % len(res["spikes"]))
            self.on_change("qc")

        return self.submit(job, done)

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

    def save(self) -> List[Path]:
        """Write the shown results; an existing file needs the user's confirmation (``confirm``)."""
        if self.external:
            msg = "saving is disabled for an external image"
            self.set_status(msg)
            raise ValueError(msg)
        if (not self.results and self.qc_result is None and not self.average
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
        for result, label, vol in self.results:
            attempt(lambda ow, r=result, lb=label, v=vol: outputs.write_map(
                v, affine, base, r, sidecar=sidecar, compress=compress, overwrite=ow, label=lb))
        if self.qc_result is not None:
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
def _line_plot(canvas: Any, series: Sequence[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]],
               title: str = "", marks: Sequence[float] = ()) -> None:
    """Draw (x, y, optional SEM band, colour) series on a Tk canvas."""
    canvas.delete("all")
    w = int(canvas.winfo_reqwidth()) if not canvas.winfo_width() > 1 else int(canvas.winfo_width())
    h = int(canvas.winfo_reqheight()) if not canvas.winfo_height() > 1 else int(canvas.winfo_height())
    m = 28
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

    def px(x: float) -> float:
        return m + (x - x0) / (x1 - x0) * (w - 2 * m)

    def py(y: float) -> float:
        return h - m - (y - y0) / (y1 - y0) * (h - 2 * m)

    canvas.create_rectangle(m, m, w - m, h - m, outline="#888")
    canvas.create_text(w // 2, 10, text=title)
    canvas.create_text(m, h - 10, text="%.3g" % x0, anchor="w")
    canvas.create_text(w - m, h - 10, text="%.3g" % x1, anchor="e")
    canvas.create_text(4, h - m, text="%.3g" % y0, anchor="sw")
    canvas.create_text(4, m, text="%.3g" % y1, anchor="nw")
    for xm in marks:
        if x0 <= xm <= x1:
            canvas.create_line(px(xm), m, px(xm), h - m, fill="#d33", dash=(2, 2))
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
        top = ttk.Frame(root)
        top.pack(fill="x", padx=4, pady=2)
        tr_var = tk.StringVar(value="")
        hdr_var = tk.StringVar(value="")
        status_var = tk.StringVar(value="")
        nii_var = tk.StringVar(value="")
        dsrc = ttk.Frame(root)
        dsrc.pack(fill="x", padx=4, pady=2)
        ttk.Label(dsrc, text="Data").pack(side="left")
        ttk.Label(dsrc, textvariable=nii_var).pack(side="left", padx=4)
        top.pack_forget()
        top.pack(fill="x", padx=4, pady=2)
        ttk.Label(top, text="Volume TR (s)").pack(side="left")
        ttk.Entry(top, textvariable=tr_var, width=7).pack(side="left", padx=4)
        ttk.Label(top, textvariable=hdr_var).pack(side="left")
        use_btn = ttk.Button(top, text="Use", command=lambda: ctl.use_header_tr())
        use_btn.pack(side="left", padx=2)
        use_btn.state(["disabled"])

        def refresh_hdr() -> None:
            h = ctl.header_tr()
            hdr_var.set("header: %g s" % h if h is not None else "")
            use_btn.state(["!disabled"] if h is not None else ["disabled"])
        ttk.Button(dsrc, text="NIfTI file...", command=lambda: guarded_browse("data")).pack(side="left")
        ttk.Button(dsrc, text="Mask...", command=lambda: guarded_browse("mask")).pack(side="left", padx=2)
        ttk.Button(dsrc, text="Labels...", command=lambda: guarded_browse("labels")).pack(side="left")
        save_btn = ttk.Button(top, text="Save results", command=lambda: guarded(ctl.save))
        save_btn.pack(side="left", padx=8)
        ttk.Label(top, textvariable=status_var).pack(side="left", padx=8)
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)

        def num(var: Any, default: float) -> float:
            try:
                return float(var.get())
            except (ValueError, tk.TclError):
                return default

        def browse(kind: str) -> None:
            if kind == "data":
                path = filedialog.askopenfilename(parent=root, filetypes=[("NIfTI", "*.nii *.nii.gz")])
                if path:
                    ctl.load_nifti(path)
                    nii_var.set(Path(path).name)
            else:
                path = filedialog.askopenfilename(parent=root, filetypes=[("NIfTI", "*.nii *.nii.gz")])
                if path:
                    (ctl.load_mask if kind == "mask" else ctl.load_labels)(path)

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
                status_var.set(str(exc) if str(exc) == TR_MSG else "error: %s" % exc)

        def guarded_browse(kind: str) -> None:
            try:
                browse(kind)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fMRI action failed: %s", exc)
                status_var.set("error: %s" % exc)

        def row(frame: Any, label: str, var: Any, r: int, c: int = 0, width: int = 8) -> None:
            ttk.Label(frame, text=label).grid(row=r, column=c, sticky="w", padx=2, pady=1)
            ttk.Entry(frame, textvariable=var, width=width).grid(row=r, column=c + 1, sticky="w")

        # ---- Paradigm
        pf = ttk.Frame(nb)
        nb.add(pf, text="Paradigm")
        tree = ttk.Treeview(pf, columns=("onset", "duration", "trial_type"), show="headings", height=8)
        for col in ("onset", "duration", "trial_type"):
            tree.heading(col, text=col)
            tree.column(col, width=90)
        tree.grid(row=0, column=0, columnspan=6, sticky="nsew")
        pf.rowconfigure(0, weight=1)
        pf.columnconfigure(5, weight=1)
        ev = [tk.StringVar(value=v) for v in ("0", "10", "stim")]
        for i, (lab, v) in enumerate(zip(("onset", "duration", "type"), ev)):
            row(pf, lab, v, 1, 2 * i if i < 2 else 4)
        ttk.Button(pf, text="Add", command=lambda: guarded(lambda: ctl.add_event(
            float(ev[0].get()), float(ev[1].get()), ev[2].get()))).grid(row=2, column=0)
        ttk.Button(pf, text="Remove", command=lambda: guarded(lambda: ctl.remove_events(
            [tree.index(i) for i in tree.selection()]))).grid(row=2, column=1)
        bg = [tk.StringVar(value=v) for v in ("10", "20", "20", "5", "stim")]
        for i, (lab, v) in enumerate(zip(("first onset", "on", "off", "repeats", "condition"), bg)):
            row(pf, lab, v, 3 + i // 3, 2 * (i % 3))
        ttk.Button(pf, text="Generate blocks", command=lambda: guarded(lambda: ctl.generate_blocks(
            float(bg[0].get()), float(bg[1].get()), float(bg[2].get()), int(float(bg[3].get())),
            bg[4].get()))).grid(row=5, column=0, columnspan=2)
        ttk.Button(pf, text="Load events.tsv", command=lambda: guarded(lambda: _ask(
            filedialog.askopenfilename, ctl.load_events))).grid(row=5, column=2)
        ttk.Button(pf, text="Save events.tsv", command=lambda: guarded(lambda: _ask(
            filedialog.asksaveasfilename, ctl.save_events))).grid(row=5, column=3)

        def _ask(dialog: Callable[..., str], action: Callable[[str], Any]) -> None:
            path = dialog(parent=root)
            if path:
                action(path)

        # ---- GLM
        gf = ttk.Frame(nb)
        nb.add(gf, text="GLM")
        der = tk.StringVar(value="none")
        drift = tk.StringVar(value="128")
        ar1 = tk.BooleanVar(value=False)
        thr = tk.StringVar(value="3.1")
        cmap = tk.StringVar(value="hot")
        ttk.Label(gf, text="HRF derivatives").grid(row=0, column=0, sticky="w")
        ttk.Combobox(gf, textvariable=der, values=("none", "time", "time+dispersion"), width=16,
                     state="readonly").grid(row=0, column=1)
        row(gf, "drift cutoff (s)", drift, 1)
        ttk.Checkbutton(gf, text="AR(1)", variable=ar1).grid(row=2, column=0, sticky="w")
        row(gf, "threshold |z|", thr, 3)
        row(gf, "colour map", cmap, 4)
        ttk.Label(gf, text="Contrasts (one per line: name: v1 v2 ...)").grid(row=5, column=0, columnspan=2, sticky="w")
        ctext = tk.Text(gf, height=4, width=36)
        ctext.grid(row=6, column=0, columnspan=3, sticky="ew")

        def glm_opts() -> Dict[str, Any]:
            cons = []
            for ln in ctext.get("1.0", "end").splitlines():
                if ":" in ln:
                    n, v = ln.split(":", 1)
                    cons.append({"name": n.strip(), "vector": v.strip()})
            return {"derivatives": der.get(), "drift_cutoff": num(drift, 128.0), "ar1": ar1.get(),
                    "threshold": num(thr, 0.0), "cmap": cmap.get(), "contrasts": cons, "tr": ctl.tr}

        ttk.Button(gf, text="Run GLM", command=lambda: guarded(lambda: ctl.run_glm(glm_opts()))).grid(
            row=7, column=0, pady=4)

        # ---- Clusters (GLM section)
        cl_con, cl_map = tk.StringVar(value=""), tk.StringVar(value="z")
        cl_thr, cl_min = tk.StringVar(value="3.1"), tk.StringVar(value="5")
        cl_two, cl_conn = tk.BooleanVar(value=True), tk.StringVar(value="26")
        ttk.Label(gf, text="Clusters").grid(row=8, column=0, sticky="w", pady=(8, 0))
        cl_combo = ttk.Combobox(gf, textvariable=cl_con, values=(), width=14)
        cl_combo.grid(row=9, column=0, sticky="w")
        ttk.Combobox(gf, textvariable=cl_map, values=("z", "t"), width=4, state="readonly").grid(
            row=9, column=1, sticky="w")
        row(gf, "threshold", cl_thr, 10, 0, 6)
        ttk.Checkbutton(gf, text="two-sided", variable=cl_two).grid(row=10, column=2, sticky="w")
        row(gf, "min size (voxels)", cl_min, 11, 0, 6)
        ttk.Label(gf, text="connectivity").grid(row=11, column=2, sticky="w")
        ttk.Combobox(gf, textvariable=cl_conn, values=("6", "18", "26"), width=4, state="readonly").grid(
            row=11, column=3, sticky="w")
        ttk.Button(gf, text="Make clusters", command=lambda: guarded(lambda: ctl.make_clusters({
            "contrast": cl_con.get() or None, "map": cl_map.get(), "threshold": num(cl_thr, 3.1),
            "two_sided": cl_two.get(), "min_size": int(num(cl_min, 1)),
            "connectivity": int(num(cl_conn, 26))}))).grid(row=12, column=0, pady=4)
        ctree = ttk.Treeview(gf, columns=("label", "sign", "size", "peak", "ijk"), show="headings", height=5)
        for col, w in (("label", 80), ("sign", 40), ("size", 50), ("peak", 60), ("ijk", 90)):
            ctree.heading(col, text=col)
            ctree.column(col, width=w)
        ctree.grid(row=13, column=0, columnspan=4, sticky="ew")

        # ---- Averages
        af = ttk.Frame(nb)
        nb.add(af, text="Averages")
        src = tk.StringVar(value="crosshair")
        mode = tk.StringVar(value="epoch")
        pre, post, bdur, rec = (tk.StringVar(value=v) for v in ("2", "20", "10", "10"))
        lay = tk.StringVar(value="")
        lab = tk.StringVar(value="1")
        follow = tk.BooleanVar(value=True)
        ttk.Combobox(af, textvariable=src, values=("crosshair", "roi", "label"), width=10,
                     state="readonly").grid(row=0, column=0)
        ttk.Combobox(af, textvariable=mode, values=("epoch", "block"), width=8,
                     state="readonly").grid(row=0, column=1)
        row(af, "pre (s)", pre, 1, 0, 5)
        row(af, "post (s)", post, 1, 2, 5)
        row(af, "block (s)", bdur, 2, 0, 5)
        row(af, "recovery (s)", rec, 2, 2, 5)
        row(af, "label layer", lay, 3, 0, 8)
        row(af, "label", lab, 3, 2, 5)
        ttk.Checkbutton(af, text="follow crosshair", variable=follow).grid(row=0, column=2)
        acanvas = tk.Canvas(af, width=420, height=220, background="white")
        acanvas.grid(row=5, column=0, columnspan=5, sticky="nsew")

        def avg_opts() -> Dict[str, Any]:
            return {"source": src.get(), "mode": mode.get(), "pre": num(pre, 2.0), "post": num(post, 20.0),
                    "block_duration": num(bdur, 10.0), "recovery": num(rec, 10.0), "tr": ctl.tr,
                    "layer": lay.get() or None, "label": int(num(lab, 1))}

        def draw_avg() -> None:
            series = [(r["time"], r["mean"], r["sem"], _COLOURS[i % len(_COLOURS)])
                      for i, r in enumerate(ctl.average.values())]
            _line_plot(acanvas, series, getattr(ctl, "average_title", ""), marks=(0.0,))

        ttk.Button(af, text="Compute", command=lambda: guarded(lambda: ctl.compute_average(avg_opts()))).grid(
            row=4, column=0, pady=4)

        # ---- Window average
        w_pre, w_post, w_cond = tk.StringVar(value="2"), tk.StringVar(value="10"), tk.StringVar(value="all")
        w_src, w_show = tk.StringVar(value="crosshair"), tk.BooleanVar(value=True)
        w_lay = tk.StringVar(value="")
        ttk.Label(af, text="Window average").grid(row=6, column=0, sticky="w", pady=(8, 0))
        ttk.Combobox(af, textvariable=w_src, values=("crosshair", "roi", "label layer"), width=11,
                     state="readonly").grid(row=7, column=0)
        w_layer = ttk.Combobox(af, textvariable=w_lay, values=(), width=14)
        w_layer.grid(row=7, column=1, columnspan=2, sticky="w")
        w_cond_box = ttk.Combobox(af, textvariable=w_cond, values=("all",), width=10)
        w_cond_box.grid(row=7, column=3)
        row(af, "pre (s)", w_pre, 8, 0, 5)
        row(af, "post after duration (s)", w_post, 8, 2, 5)
        ttk.Checkbutton(af, text="Show in viewer", variable=w_show).grid(row=9, column=1, sticky="w")

        def win_opts() -> Dict[str, Any]:
            return {"source": "label" if w_src.get() == "label layer" else w_src.get(),
                    "layer": w_lay.get().split(" | ")[0] or None, "condition": w_cond.get() or "all",
                    "pre": num(w_pre, 2.0), "post": num(w_post, 10.0), "tr": ctl.tr}

        def do_plot() -> None:
            ctl.compute_window(win_opts())
            if not w_show.get() or not ctl.show_window():
                draw_window()

        def draw_window() -> None:
            w = ctl.window
            if not w:
                return
            series = [(w["time"], e["mean"], e["sem"], e["color"]) for e in w["entries"]]
            _line_plot(acanvas, series, w["title"], marks=(0.0,))

        ttk.Button(af, text="Plot", command=lambda: guarded(do_plot)).grid(row=9, column=0, pady=4)

        # ---- Resting state
        rf = ttk.Frame(nb)
        nb.add(rf, text="Resting state")
        rv = {k: tk.StringVar(value=v) for k, v in dict(
            discard="0", detrend="1", nuisance="0", low="0.01", high="0.1", smooth="0", reho="27").items()}
        rb = {k: tk.BooleanVar(value=v) for k, v in dict(
            glob=False, bandpass=True, mask=True, alff=True, falff=True, reho=False, fc=False, seed=False).items()}
        mc_rest = tk.BooleanVar(value=False)
        ttk.Checkbutton(rf, text="Motion correction", variable=mc_rest).grid(row=6, column=2, sticky="w")
        row(rf, "discard N", rv["discard"], 0, 0, 5)
        row(rf, "detrend order", rv["detrend"], 0, 2, 5)
        ttk.Label(rf, text="nuisance").grid(row=1, column=0, sticky="w")
        ttk.Combobox(rf, textvariable=rv["nuisance"], values=("0", "6", "12", "24"), width=5,
                     state="readonly").grid(row=1, column=1)
        ttk.Checkbutton(rf, text="global signal", variable=rb["glob"]).grid(row=1, column=2, sticky="w")
        ttk.Checkbutton(rf, text="band-pass", variable=rb["bandpass"]).grid(row=2, column=0, sticky="w")
        row(rf, "low (Hz)", rv["low"], 2, 1, 6)
        row(rf, "high (Hz)", rv["high"], 2, 3, 6)
        row(rf, "smooth FWHM mm", rv["smooth"], 3, 0, 5)
        ttk.Checkbutton(rf, text="mask", variable=rb["mask"]).grid(row=3, column=2, sticky="w")
        for i, (key, text) in enumerate((("alff", "ALFF"), ("falff", "fALFF"), ("reho", "ReHo"),
                                         ("fc", "FC strength"), ("seed", "Seed FC"))):
            ttk.Checkbutton(rf, text=text, variable=rb[key]).grid(row=4, column=i, sticky="w")
        ttk.Label(rf, text="ReHo neighbours").grid(row=5, column=0, sticky="w")
        ttk.Combobox(rf, textvariable=rv["reho"], values=("7", "19", "27"), width=5,
                     state="readonly").grid(row=5, column=1)
        seed_src = tk.StringVar(value="crosshair")
        ttk.Combobox(rf, textvariable=seed_src, values=("crosshair", "roi", "label"), width=10,
                     state="readonly").grid(row=5, column=2)
        ttk.Button(rf, text="Load motion", command=lambda: guarded(lambda: _ask(
            filedialog.askopenfilename, ctl.load_motion))).grid(row=6, column=0)

        def rest_opts() -> Dict[str, Any]:
            mets = [m for m, k in (("alff", "alff"), ("falff", "falff"), ("reho", "reho"),
                                   ("fc_strength", "fc"), ("seed_fc", "seed")) if rb[k].get()]
            return {"discard": int(num(rv["discard"], 0)), "detrend": int(num(rv["detrend"], 0)),
                    "nuisance": int(num(rv["nuisance"], 0)), "global_signal": rb["glob"].get(),
                    "bandpass": rb["bandpass"].get(), "low": num(rv["low"], 0.01), "high": num(rv["high"], 0.1),
                    "smooth": num(rv["smooth"], 0.0), "mask": rb["mask"].get(), "metrics": mets,
                    "reho_neighbours": int(num(rv["reho"], 27)), "seed": seed_src.get(),
                    "seed_layer": lay.get() or None, "seed_label_index": int(num(lab, 1)), "tr": ctl.tr,
                    "motion_correct": bool(mc_rest.get())}

        ttk.Button(rf, text="Run", command=lambda: guarded(lambda: ctl.run_rest(rest_opts()))).grid(
            row=6, column=1, pady=4)

        # ---- QC
        qf = ttk.Frame(nb)
        nb.add(qf, text="QC")
        radius = tk.StringVar(value="5")
        mc_qc = tk.BooleanVar(value=False)
        ttk.Checkbutton(qf, text="Motion correction", variable=mc_qc).grid(row=4, column=0, sticky="w")
        row(qf, "FD radius (mm)", radius, 0, 0, 5)
        ttk.Button(qf, text="Load motion", command=lambda: guarded(lambda: _ask(
            filedialog.askopenfilename, ctl.load_motion))).grid(row=0, column=2)
        ttk.Button(qf, text="Run QC", command=lambda: guarded(lambda: ctl.run_qc(
            {"radius_mm": num(radius, 5.0), "motion_correct": bool(mc_qc.get())}))).grid(row=0, column=3)
        ttk.Button(qf, text="Carpet", command=lambda: guarded(lambda: show_carpet())).grid(row=0, column=4)
        fdc = tk.Canvas(qf, width=420, height=130, background="white")
        fdc.grid(row=1, column=0, columnspan=5, sticky="nsew")
        dvc = tk.Canvas(qf, width=420, height=130, background="white")
        dvc.grid(row=2, column=0, columnspan=5, sticky="nsew")
        qtext = tk.Text(qf, height=6, width=50)
        qtext.grid(row=3, column=0, columnspan=5, sticky="nsew")

        def draw_qc() -> None:
            r = ctl.qc_result
            if r is None:
                return
            n = len(r["dvars"])
            t = np.arange(n)
            marks = [float(i) for i in r["spikes"]]
            if r["fd"] is not None:
                _line_plot(fdc, [(t, r["fd"], None, _COLOURS[0])], "FD (mm)", marks)
            else:
                _line_plot(fdc, [], "FD: load motion parameters")
            _line_plot(dvc, [(t, r["dvars"], None, _COLOURS[1])], "DVARS (std)", marks)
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
            g = (np.clip(z, -3, 3) + 3) / 6 * 255
            rgb = np.repeat(g.astype(np.uint8)[:, :, None], 3, axis=2)
            top = tk.Toplevel(root)
            top.title("Carpet plot")
            hdr = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0])
            img = tk.PhotoImage(data=hdr + rgb.tobytes(), format="PPM")
            scale = max(1, 600 // max(1, rgb.shape[1]))
            if scale > 1:
                img = img.zoom(scale, 1)
            lbl = ttk.Label(top, image=img)
            lbl.image = img  # keep a reference
            lbl.pack()

        # ---- wiring: poll worker results on the main thread, follow the viewer
        def on_change(what: str) -> None:
            status_var.set(ctl.status)
            try:
                save_btn.state(["disabled"] if ctl.external else ["!disabled"])
            except Exception:  # noqa: BLE001
                pass
            if what in ("average",) or (what == "crosshair" and follow.get() and src.get() == "crosshair"
                                        and ctl.events and ctl.average):
                if what == "crosshair":
                    try:
                        ctl.compute_average(avg_opts())
                    except Exception as exc:  # noqa: BLE001
                        status_var.set("error: %s" % exc)
                        return
                draw_avg()
            if what == "tr" and ctl.tr is not None:
                tr_var.set("%g" % ctl.tr)
            if what in ("header_tr", "source"):
                refresh_hdr()
            if what == "window_canvas":
                draw_window()
            if what in ("results", "source"):
                cl_combo.configure(values=tuple(ctl.contrast_names()))
                if not cl_con.get() and ctl.contrast_names():
                    cl_con.set(ctl.contrast_names()[0])
            if what == "clusters":
                ctree.delete(*ctree.get_children())
                for r in ctl.cluster_table:
                    ctree.insert("", "end", values=(r["name"], "+" if r["sign"] > 0 else "-", r["size"],
                                                    "%.3g" % r["peak"], "%d,%d,%d" % tuple(r["peak_ijk"])))
            if what in ("events", "window", "clusters"):
                w_cond_box.configure(values=("all",) + tuple(sorted({str(r["trial_type"]) for r in ctl.events})))
                w_layer.configure(values=tuple("%s | %s" % li for li in ctl.label_layers()))
            if what == "qc":
                draw_qc()
            if what == "events":
                tree.delete(*tree.get_children())
                for r in ctl.events:
                    tree.insert("", "end", values=(r["onset"], r["duration"], r["trial_type"]))

        ctl.on_change = on_change

        def poll() -> None:
            try:
                ctl.pump()
                root.after(100, poll)
            except tk.TclError:
                pass  # widget destroyed

        ctl.attach()
        root.bind("<Destroy>", lambda e: ctl.detach() if e.widget is root else None)
        poll()
        return root


hook = FmriViewerHook()
