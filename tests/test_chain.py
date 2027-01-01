"""The calculation modules one after another on a small made scan, task and rest (design 3).

The scan is made from analytic shapes, so motion, slice timing and the response are known.
Where one module's result does not go into the next as it is, one named helper below does the
conversion. There are no filters in one model yet: drift and motion are regressed with
``preprocess.regress_nuisance`` and the band is cut with ``preprocess.bandpass``.

The chains differ in the motion columns. For a task they are fitted together with the model: in the
GLM, and in the cleaning for curves and the peri-event average, because a separate regression costs
about 10 percent of the response even with light motion (on a real scan 90 to 99 percent stays).
For rest, motion regression is off by default and can be turned on; realignment and censoring stay.
On a recorded rest scan the parameters estimated from the brain take 43 to 46 percent of the whole
brain mean signal, where 3 to 4 percent is expected by chance. The made rest scan moves as a real
one may (slow drift and small steps, up to about 0.1 mm, independent of its signals). With the
regression on, the almost motionless case is a known limit that one test states: the made pairs are
not all found there. Volumes are left out by framewise displacement only; DVARS marks are reported
and saved.
"""
from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import (clusters, data, dynamics, epochs, glm, graph, ica, lags, metrics, motion,
                         output, paradigm, preprocess, rest, session, slicetiming, space,
                         specificity, stats, timing)
from brkraw_fmri import quality

SHAPE, N, TR, LEFT_OUT, JUMP = (40, 40, 12), 200, 1.5, 4, 120
VOXEL = np.array([0.25, 0.25, 0.5])
BAND = (0.01, 0.1)
NAMES = {1: "S1_L", 2: "S1_R", 3: "M1_L", 4: "M1_R", 5: "RSC_L", 6: "RSC_R"}
AMPLITUDE = {1: 3.0, 2: 2.5, 3: 2.0, 4: 1.8, 5: 1.5, 6: 1.2}  # percent
BOXES = {  # first and last-but-one voxel of each region; low x index is world right (flipped)
    1: ((25, 31), (7, 13)), 2: ((9, 15), (7, 13)), 3: ((25, 31), (18, 24)),
    4: ((9, 15), (18, 24)), 5: ((25, 31), (29, 35)), 6: ((9, 15), (29, 35))}
BOX_Z = (4, 8)
MADE_PAIRS = {("S1_L", "S1_R"): 0.8, ("M1_L", "M1_R"): 0.6, ("RSC_L", "RSC_R"): 0.7}
THRESHOLD = 0.3
COMPONENTS = 4  # fewer than the six made regions; with 5 to 8 some seeds do not converge
EVENTS = paradigm.block_design(["stim"], 15.0, 15.0, 30.0, 6)
SCAN = {"dataset_path": "/made/study", "scan_id": 3, "reco_id": 1, "visu_uid": "1.2.3"}
OUTPUT_STEP = {"mask_atlas": "1_mask-atlas", "preprocess": "2_preprocess", "qc": "3_qc"}
TASK_STEPS = ("mask_atlas", "preprocess", "qc", "glm", "peri_event", "output")
REST_FOUR = ("seed", "matrix", "specificity", "alff", "reho", "ica", "dynamic", "graph", "lag")
REST_STEPS = ("mask_atlas", "preprocess", "qc") + REST_FOUR + ("output",)


# -- the made scan ------------------------------------------------------------

def made_affine():
    a, b = np.radians(12.0), np.radians(8.0)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    out = np.eye(4)
    out[:3, :3] = rz @ rx @ np.diag([-VOXEL[0], VOXEL[1], VOXEL[2]])
    out[:3, 3] = -out[:3, :3] @ ((np.array(SHAPE) - 1) / 2.0) + [0.3, -1.0, 2.0]
    return out


def made_labels():
    out = np.zeros(SHAPE, dtype=np.int16)
    for label, ((x0, x1), (y0, y1)) in BOXES.items():
        out[x0:x1, y0:y1, BOX_Z[0]:BOX_Z[1]] = label
    return out


def made_mask():
    grid = np.indices(SHAPE, dtype=float)
    center, radius = (19.5, 20.0, 5.5), (19.0, 19.5, 5.8)
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radius)) <= 1.0


def true_motion():
    """Slow drift of a few micrometers and one lasting jump at volume ``JUMP``."""
    t = np.arange(N) / N
    out = np.zeros((N, 6))
    out[:, 0] = 0.008 * np.sin(2 * np.pi * t)
    out[:, 1] = 0.006 * t
    out[:, 2] = 0.004 * np.cos(2 * np.pi * t)
    out[:, 5] = 0.001 * np.sin(2 * np.pi * t)
    out[JUMP:, 0] += 0.15
    out[JUMP:, 1] += 0.10
    return out


def moving_motion():
    """Seeded drift and small steps of some tens of um, and the jump of ``true_motion``.

    Drawn from its own generator: independent of the made region signals.
    """
    rng = np.random.default_rng(7)
    t = np.arange(N) / N
    out = np.zeros((N, 6))
    out[:, 0] = 0.030 * np.sin(2 * np.pi * t)
    out[:, 1] = 0.060 * t
    out[:, 2] = 0.020 * np.cos(2 * np.pi * t)
    out[:, 3] = 0.001 * np.sin(4 * np.pi * t)
    out[:, 5] = 0.002 * np.sin(2 * np.pi * t)
    for at in rng.choice(np.arange(10, N - 5), size=8, replace=False):
        out[at:, :3] += rng.uniform(-0.012, 0.012, 3)
    out[JUMP:, 0] += 0.15
    out[JUMP:, 1] += 0.10
    return out


def _soft_box(points, low, high):
    """About 1 between ``low`` and ``high`` (mm) along every axis, 0 outside."""
    out = 1.0
    for p, lo, hi, width in zip(points, low, high, 0.25 * VOXEL):
        edge = np.minimum(p - lo, hi - p) / width
        out = out / (1.0 + np.exp(-np.clip(edge, -40, 40)))
    return out


def _anatomy(points):
    x, y, z = points
    radius = np.array([19.0, 19.5, 5.8]) * VOXEL
    shift = np.array([0.0, 0.5, 0.0]) * VOXEL
    r = np.sqrt(sum(((p - s) / q) ** 2 for p, s, q in zip(points, shift, radius)))
    inside = 1.0 / (1.0 + np.exp(np.clip((r - 1.0) / 0.03, -40, 40)))
    texture = (1.0 + 0.15 * np.sin(2 * np.pi * x / 3.1) * np.sin(2 * np.pi * y / 2.7)
               + 0.1 * np.cos(2 * np.pi * z / 2.5 + x))
    return 40.0 + 960.0 * inside * texture


def response(times):
    """The made response (plateau 1) to ``EVENTS`` at ``times`` s: its own convolution."""
    dt = 0.01
    s = np.arange(0.0, 32.0, dt)
    with np.errstate(divide="ignore"):
        kernel = sum(w * np.where(s > 0, np.exp((k - 1) * np.log(s) - s), 0.0)
                     / float(np.prod(np.arange(1, k)))
                     for k, w in ((6, 1.0), (16, -1.0 / 6.0)))
    grid = np.arange(0.0, N * TR + 2.0, dt)
    box = np.zeros(grid.size)
    for event in EVENTS:
        box[(grid >= event["onset"]) & (grid < event["onset"] + event["duration"])] = 1.0
    return np.interp(times, grid, np.convolve(box, kernel / kernel.sum())[:grid.size])


def rest_signals(rng):
    """Function of time -> (times, 6) percent signals with the correlations of ``MADE_PAIRS``.

    Nine latent series, orthonormal over the run, made of the frequencies inside the band.
    """
    frequencies = np.arange(5, 28) / (N * TR)
    latent, _ = np.linalg.qr(rng.standard_normal((2 * frequencies.size, 9)))
    mix = np.zeros((9, 6))
    for k, rho in enumerate(MADE_PAIRS.values()):
        for side in (0, 1):
            region = 2 * k + side
            mix[k, region] = np.sqrt(rho)
            mix[3 + region, region] = np.sqrt(1.0 - rho)
    coefficients = latent @ mix * 3.0  # sd about 2 percent

    def signals(times):
        phase = 2 * np.pi * np.outer(times, frequencies)
        return np.hstack([np.cos(phase), np.sin(phase)]) @ coefficients

    return signals


def made_scan(mode, params=None):
    """The made scan of ``mode``; ``params`` replaces its motion."""
    rng = np.random.default_rng(1)
    slice_times = timing.slice_times("interleaved", TR, n_slices=SHAPE[2])
    center = ((np.array(SHAPE) - 1) / 2.0)[:, None]
    points = (np.indices(SHAPE).reshape(3, -1) - center) * VOXEL[:, None]
    slice_of = np.indices(SHAPE)[2].ravel()
    signals = rest_signals(rng) if mode == "rest" else None
    per_slice = []  # percent signal of each region: (volumes, regions) per slice
    for offset in slice_times:
        at = np.arange(N) * TR + offset
        if mode == "rest":
            per_slice.append(signals(at))
        else:
            per_slice.append(np.outer(response(at), [AMPLITUDE[i] for i in NAMES]))
    per_slice = np.array(per_slice)  # (slices, volumes, regions)
    out = np.empty(SHAPE + (N,), dtype=np.int16)
    if params is None:
        params = moving_motion() if mode == "rest" else true_motion()
    for t in range(N):
        back = np.linalg.inv(motion.rigid_matrix(params[t]))
        moved = back[:3, :3] @ points + back[:3, 3:4]
        value = _anatomy(moved)
        change = np.zeros(value.size)
        for label, ((x0, x1), (y0, y1)) in BOXES.items():
            # the signal reaches 2 voxels (z: 1) beyond the atlas region
            low = (np.array([x0 - 2.5, y0 - 2.5, BOX_Z[0] - 1.5]) - center[:, 0]) * VOXEL
            high = (np.array([x1 + 1.5, y1 + 1.5, BOX_Z[1] + 0.5]) - center[:, 0]) * VOXEL
            change += _soft_box(moved, low, high) * per_slice[slice_of, t, label - 1]
        value = value * (1.0 + change / 100.0) * (1.0 + 0.01 * t / N)
        value += rng.normal(0.0, 8.0, value.size)
        out[..., t] = np.rint(value).reshape(SHAPE).astype(np.int16)
    return out


# -- conversions between the modules (each one is a place a caller must convert) ----------------

def read_only(array):
    """Every step gets arrays it cannot write."""
    array = np.asarray(array)
    array.setflags(write=False)
    return array


def dof_used(n, n_nuisance):
    """Degrees of freedom the cleaning took: nuisance columns and the Fourier terms cut."""
    freqs = np.fft.rfftfreq(n, d=TR)
    inside = int(((freqs >= BAND[0]) & (freqs <= BAND[1])).sum())
    return n_nuisance + n - 2 * inside


def components_last(maps):
    """ICA maps are (component, x, y, z); an image needs (x, y, z, component)."""
    return np.moveaxis(maps, 0, -1)


def marks_by_rule(chain):
    """Volume numbers of the kept series each rule marks or takes out."""
    return {"framewise displacement marks": [int(i) for i in chain.marked_fd],
            "taken out (marks, 1 before, 2 after)": np.flatnonzero(~chain.keep).tolist(),
            "DVARS marks (reported only)": [int(i) for i in chain.dvars.value["marked"]]}


def pairs_above(names, r):
    return {(names[i], names[j]) for i, j in zip(*np.triu_indices(len(names), 1))
            if r[i, j] > THRESHOLD}


def qc_json(items):
    return json.dumps({item.key: item.record() for item in items}, allow_nan=False)


def cache(folder, **arrays):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "result.npz", **arrays)
    return [folder / "result.npz"]


# -- the chain ----------------------------------------------------------------

class Chain:
    """One scan through the steps, followed in a session."""

    def __init__(self, mode, root, motion_params=None, regress_motion=False):
        self.mode, self.root = mode, Path(root)
        self.regress_motion = regress_motion  # rest only; a task fits motion with its model
        self.affine = read_only(made_affine())
        self.voxel = read_only(space.voxel_size(self.affine))
        self.labels = read_only(made_labels())
        self.mask = read_only(made_mask())
        raw = made_scan(mode, motion_params)
        self.given = [raw.copy(), self.labels.copy(), self.mask.copy(), self.affine.copy()]
        self.raw = data.from_arrays(read_only(raw), self.affine, tr=TR, events=self.events_of())
        self.raw_int = raw
        self.study = self.root / "study"
        self.study.mkdir()
        self.files = {name: self.root / (name + ".nii.gz") for name in ("series", "mask", "atlas")}
        for name, array in (("series", raw), ("mask", self.mask.astype(np.uint8)),
                            ("atlas", self.labels)):
            nib.save(nib.Nifti1Image(array, self.affine), str(self.files[name]))
        self.session = session.Session(SCAN, self.root / "cache", mode)
        for what, value in (("mask", "made"), ("atlas", "made"), ("tr", TR),
                            ("left_out", LEFT_OUT),
                            ("preprocessing", {"fwhm_mm": 0.5, "slice_timing": True})):
            self.session.change(what, value)
        if mode == "task":
            self.session.change("events", [dict(e) for e in EVENTS])
            self.session.change("response", {"peak": 6.0})
            self.session.change("threshold", 0.001)
        else:
            self.session.change("seed", ["S1_L"])
            self.session.change("window", 100.0)
            self.session.change("graph_threshold", 0.2)
        self.keep = None
        self.saves = 0
        self._moved = {}
        self.step_seconds = []  # (step, seconds) of the first pass and of every later run

    def events_of(self):
        return [dict(e) for e in EVENTS] if self.mode == "task" else []

    def run(self, step):
        inputs = {k: self.files[k] for k in ("series", "mask", "atlas")}
        start = time.perf_counter()
        token = self.session.start(step, settings={"tr_s": TR}, inputs=inputs)
        files, look = getattr(self, "do_" + step)(self.session.result_folder(token))
        assert self.session.finish(token, files, look=look), step
        self.step_seconds.append((step, time.perf_counter() - start))

    def timed(self, name, function, *args, **kwargs):
        start = time.perf_counter()
        out = function(*args, **kwargs)
        self.step_seconds.append((name, time.perf_counter() - start))
        return out

    # step 1
    def do_mask_atlas(self, folder):
        assert set(np.unique(self.labels[self.mask])) == {0, *NAMES}
        assert not self.labels[~self.mask].any()
        return cache(folder, mask=self.mask, labels=self.labels), False

    # step 2: leave out, slice timing, motion, smoothing (design order)
    def do_preprocess(self, folder):
        settings = self.session.value("preprocessing")
        if not self._moved:
            series = preprocess.discard_volumes(self.raw.data, LEFT_OUT)
            times = timing.slice_times("interleaved", TR, n_slices=SHAPE[2])
            sliced = self.timed("slice timing", slicetiming.correct, read_only(series), times,
                                TR, axis=2, reference="middle")
            moved, params = self.timed("motion", motion.realign, read_only(sliced.data),
                                       voxel_size=self.voxel, levels=(2, 1), mask=self.mask)
            self._moved = {"data": read_only(moved), "params": read_only(params),
                           "reference_s": sliced.reference}
        moved, params = self._moved["data"], self._moved["params"]
        shifted = timing.shift_events(self.events_of(), TR, LEFT_OUT)
        self.events = shifted["events"]
        self.time = read_only(timing.time_axis(N, TR, LEFT_OUT, self._moved["reference_s"]))
        smooth = read_only(preprocess.smooth(moved, settings["fwhm_mm"], self.voxel))
        self.moved, self.params, self.smooth = moved, params, smooth
        self.transforms = read_only(space.motion_matrices(params, self.affine, SHAPE))
        n = params.shape[0]
        self.fd = read_only(quality.common.voxel_displacement(self.transforms, self.affine,
                                                              self.mask))
        self.dvars = quality.common.dvars(moved, self.mask)
        self.motion_items = quality.common.motion(
            params, transforms=self.transforms, affine=self.affine, mask=self.mask)
        by_key = {item.key: item for item in self.motion_items}
        self.marked_fd = by_key["motion_fd"].value["marked"]
        self.keep = read_only(by_key["motion_fd"].value["keep"])
        assert int(self.keep.sum()) == round(by_key["motion_share_left"].value * n)
        drift = np.linspace(-1, 1, n)[:, None]
        self.nuisance_columns = drift
        if self.mode == "task" or self.regress_motion:
            self.nuisance_columns = np.column_stack([drift, preprocess.motion_confounds(params, 6)])
        columns = np.column_stack([self.nuisance_columns, preprocess.spike_columns(self.keep)])
        if self.mode == "task":
            # the drift filter of a task is in the GLM; for curves: linear drift and motion out
            self.task_series()
        else:
            self.nuisance = read_only(preprocess.regress_nuisance(smooth, columns, self.mask))
            self.unsmoothed = read_only(preprocess.bandpass(
                preprocess.regress_nuisance(moved, columns, self.mask), TR, *BAND, mask=self.mask))
            self.clean = read_only(preprocess.bandpass(self.nuisance, TR, *BAND, mask=self.mask))
            with_mean = np.column_stack([columns, preprocess.mask_mean(smooth, self.mask)])
            self.clean_gsr = read_only(preprocess.bandpass(
                preprocess.regress_nuisance(smooth, with_mean, self.mask), TR, *BAND,
                mask=self.mask))
            self.dof_used = dof_used(n, self.nuisance_columns.shape[1])
        self.make_working()
        return cache(folder, clean=self.clean, params=params, keep=self.keep,
                     dvars_marked=np.asarray(self.dvars.value["marked"], dtype=int)), False

    def task_design(self):
        """The GLM design with the present response: model, motion and spike columns."""
        columns = np.column_stack([preprocess.motion_confounds(self.params, 6),
                                   preprocess.spike_columns(self.keep)])
        return glm.design_matrix(self.time, self.events,
                                 hrf_params={"peak": self.session.value("response")["peak"]},
                                 confounds=columns)

    def task_series(self):
        """The cleaned series of a task: the model is fitted with the nuisance and stays in."""
        X, names = self.task_design()
        columns = np.column_stack([self.nuisance_columns, preprocess.spike_columns(self.keep)])
        self.nuisance = self.clean = read_only(preprocess.regress_nuisance(
            self.smooth, columns, self.mask, together=X[:, names.index("stim")]))

    def make_working(self):
        settings = self.session.value("preprocessing")
        working = data.from_arrays(self.clean, self.affine, self.time, events=self.events,
                                   source="preprocessed", kept=self.keep,
                                   settings=dict(settings, left_out=LEFT_OUT))
        self.working = working
        self.curves = {name: working.curve(self.labels, i, affine=self.affine)
                       for i, name in NAMES.items()}

    # step 3: the blocks whose inputs exist
    def do_qc(self, folder):
        common = quality.common
        header = {"tr": TR, "volumes": N, "matrix": list(SHAPE[:2]), "slices": SHAPE[2],
                  "voxel_size": self.voxel.tolist(), "scan_time": N * TR}
        items = [common.protocol_check(header, header, self.raw.data.shape, self.raw.affine)]
        items += common.raw_views(read_only(self.raw_int), self.mask)
        items.append(common.alignment(self.mask, self.mask))
        items += self.motion_items + [self.dvars]
        items.append(common.steady_start(self.raw.data, self.mask))
        items += common.tsnr(self.moved, self.mask, self.labels, NAMES)
        regions = rest.region_series(self.smooth, self.labels, NAMES, self.mask, self.keep)
        items.append(common.motion_explained(
            regions.series, self.params, self.keep, names=regions.names,
            whole_brain=preprocess.mask_mean(self.smooth, self.mask)))
        if self.mode == "task":
            items.append(quality.task.stimulus_timing(self.events_of(), TR, self.keep.size,
                                                      left_out=LEFT_OUT))
            X, names = self.task_design()
            regressors = {"stim": X[:, names.index("stim")]}
            items.append(common.degrees_of_freedom(X))
            items.append(quality.task.motion_with_stimulus(self.fd, self.params, regressors,
                                                           self.keep))
            items.append(quality.task.volumes_lost(regressors, self.keep))
            items.append(quality.task.regressor_overlap(regressors, self.keep))
        else:
            items += common.global_signal(self.nuisance, self.mask, self.keep)
            columns = np.column_stack([np.ones(self.keep.size), self.nuisance_columns,
                                       preprocess.spike_columns(self.keep)])
            items.append(common.degrees_of_freedom(columns))
        self.qc = {item.key: item for item in items}
        self.qc_text = qc_json(items)
        look = any(quality.levels.shown(i.level) in ("look at it", "fail") for i in items)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "qc.json").write_text(self.qc_text, encoding="utf-8")
        return [folder / "qc.json"], look

    # step 4, task
    def do_glm(self, folder):
        X, names = self.task_design()
        self.X, self.columns = read_only(X), names
        fit = glm.fit_glm_4d(self.smooth, self.mask, self.X, names=names)
        contrast = np.eye(len(names))[names.index("stim")]
        maps = glm.contrast_maps(fit, self.mask, contrast)
        self.effect = read_only(glm.percent_effect(fit, contrast, self.mask)["effect"])
        self.t, self.z, self.p = maps["t"], maps["z"], maps["p"]
        fwhm = glm.residual_fwhm(fit, self.mask)
        threshold = float(stats.norm_isf(self.session.value("threshold") / 2.0))
        size = clusters.extent_threshold(self.mask, threshold, fwhm_vox=fwhm, n_sim=200)["k"]
        self.cluster_labels, self.cluster_table = clusters.find_clusters(
            self.z, threshold, min_size=size, mask=self.mask, voxel_size=self.voxel)
        self.activation = quality.task.activation_map(
            self.z, threshold, p=self.session.value("threshold"), correction="cluster",
            min_cluster=size)
        self.cluster_regions = clusters.cluster_regions(self.cluster_labels, self.z, self.labels,
                                                        NAMES)
        return cache(folder, effect=self.effect, t=self.t, z=self.z), False

    def do_peri_event(self, folder):
        self.task_series()
        self.make_working()
        self.average = self.working.average(6.0, 30.0)
        self.average_curves = {name: self.average.curve(self.labels, i, affine=self.affine)
                               for i, name in NAMES.items()}
        return cache(folder, mean=self.average.data, time=self.average.time), False

    # step 4, rest
    def do_seed(self, folder):
        self.seeds = rest.seed_maps(self.clean, {"S1_L": self.labels == 1}, self.mask, self.keep,
                                    self.dof_used)
        return cache(folder, r=self.seeds.r), False

    def do_matrix(self, folder):
        for name, series in (("", self.clean), ("_gsr", self.clean_gsr)):
            regions = rest.region_series(series, self.labels, NAMES, self.mask, self.keep)
            setattr(self, "regions" + name, regions)
            setattr(self, "connectivity" + name,
                    rest.matrix(regions, dof_used=self.dof_used, tr=TR))
        self.partial = rest.partial_matrix(self.regions, dof_used=self.dof_used, tr=TR)
        self.homotopic = rest.homotopic(self.connectivity)
        self.spectra = rest.spectra(
            rest.region_series(self.nuisance, self.labels, NAMES, self.mask, self.keep), TR)
        # the checks of step 4: they need the results of this step
        pair = self.regions.series[:, :2]
        self.checks = [
            quality.rest.link_to_motion(pair, self.fd, self.keep),
            quality.rest.with_without_gsr({"S1": self.connectivity.r[0, 1]},
                                          {"S1": self.connectivity_gsr.r[0, 1]}),
            quality.common.Item("network_maps", "Seed map", self.seeds.r[0], "r")]
        qc_json(self.checks)
        return cache(folder, r=self.connectivity.r, partial=self.partial.r,
                     power=self.spectra.power), False

    def do_specificity(self, folder):
        self.specificity = specificity.with_and_without_gsr(
            self.regions_gsr, self.regions, ("S1_L", "S1_R"), ("S1_L", ["RSC_L", "RSC_R"]),
            space.region_centers(self.labels, self.affine, NAMES), seed=0, tr=TR, dof_used=self.dof_used,
            band=BAND)
        text = json.dumps(self.specificity.record(), allow_nan=False)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "specificity.json").write_text(text, encoding="utf-8")
        return [folder / "specificity.json"], False

    def do_alff(self, folder):
        self.alff_info = {}
        self.alff = metrics.alff(self.nuisance, TR, *BAND, mask=self.mask, keep=self.keep,
                                 info=self.alff_info)
        self.falff = metrics.falff(self.nuisance, TR, *BAND, mask=self.mask, keep=self.keep)
        return cache(folder, alff=self.alff, falff=self.falff), False

    def do_reho(self, folder):
        self.reho, self.reho_record = metrics.reho_map(
            self.unsmoothed[..., self.keep], self.mask,
            source="motion corrected, drift removed, band pass, not smoothed")
        return cache(folder, reho=self.reho), False

    def do_ica(self, folder):
        self.ica = ica.decompose(self.clean, TR, self.mask, components=COMPONENTS,
                                 keep=self.keep)
        self.denoised = ica.remove(self.clean, self.ica, [COMPONENTS - 1])
        return cache(folder, maps=self.ica.maps, courses=self.ica.time_courses[0]), False

    def do_dynamic(self, folder):
        window = self.session.value("window")
        self.sliding = dynamics.sliding(self.regions, TR, window=window, band=BAND)
        self.chance = dynamics.chance(self.regions, TR, window=window, band=BAND, runs=50)
        return cache(folder, z=self.sliding.z, sd=self.sliding.sd, high=self.chance.high), False

    def do_graph(self, folder):
        density = self.session.value("graph_threshold")
        self.edges = graph.binarize(self.connectivity, density=density)
        self.measures = graph.measures(self.edges)
        self.modules = graph.modules(self.edges)
        return cache(folder, degree=self.measures.degree, labels=self.modules.labels), False

    def do_lag(self, folder):
        self.lag = lags.lag_map(self.clean, None, TR, mask=self.mask, keep=self.keep, band=BAND)
        return cache(folder, lag=self.lag.lag, peak=self.lag.peak_r), False

    # step 5
    def do_output(self, folder):
        root = output.study_root(self.study)
        who = output.labels("made")
        entities = output.Entities("stim" if self.mode == "task" else "rest", 1)
        base = output.stem(who, entities)
        settings = {"tr_s": TR, "left_out": LEFT_OUT}
        inputs = {k: self.files[k] for k in ("series", "mask", "atlas")}
        named = lambda kind, **parts: output.file_name(base, kind, **parts)
        image = lambda array: (array, self.affine, {})
        regions = [{"index": i, "name": n} for i, n in NAMES.items()]
        steps = {
            "1_mask-atlas": {named("mask"): image(self.mask),
                             named("atlas", atlas="made"): image(self.labels),
                             named("atlas", atlas="made", ext="tsv"): regions},
            "2_preprocess": {named("preproc"): image(self.smooth),
                             named("clean"): image(self.clean),
                             named("motion"): (self.params.tolist(),
                                              ["tx", "ty", "tz", "rx", "ry", "rz"])},
            "3_qc": {named("qc", stage="after"): self.qc_text},
        }
        if self.mode == "task":
            four = {named("statmap", contrast="stim", stat=stat): image(array)
                    for stat, array in (("effect", self.effect), ("t", self.t), ("z", self.z),
                                        ("p", self.p))}
            four[named("perievent-bold")] = (self.average.data, self.affine,
                                            {"tr_s": float(np.diff(self.average.time)[0])})
            four[named("perievent-timeseries")] = (
                np.column_stack([self.average.time] + list(self.average_curves.values())).tolist(),
                ["time"] + list(self.average_curves))
            steps["4_glm"] = four
        else:
            names = list(NAMES.values())
            matrix = lambda r: ([[n] + row for n, row in zip(names, r.tolist())], ["name"] + names)
            steps["4_maps"] = {
                named("restmap", metric="alff"): image(self.alff),
                named("restmap", metric="falff"): image(self.falff),
                named("restmap", metric="reho"): image(self.reho),
                named("restmap", metric="seed", name="S1_L"): image(self.seeds.r[0]),
                named("relmat", atlas="made", measure="correlation"):
                    matrix(self.connectivity.r),
                named("relmat", atlas="made", measure="correlation", gsr=True):
                    matrix(self.connectivity_gsr.r),
                named("relmat", atlas="made", measure="partial"): matrix(self.partial.r),
                named("specificity", ext="json"):
                    json.dumps(self.specificity.record(), allow_nan=False),
                named("ica-components"): (components_last(self.ica.maps), self.affine,
                                          {"fourth_axis": "component"}),
                named("denoised"): image(self.denoised.data),
                named("dynfc", atlas="made"): (self.sliding.z.tolist(),
                                              ["%d-%d" % tuple(p) for p in self.sliding.pairs]),
                named("graph", atlas="made"): [
                    {"name": n, "degree": d, "clustering": c} for n, d, c in
                    zip(names, self.measures.degree, self.measures.clustering)],
                named("lag-map"): image(self.lag.lag),
                named("lagpeak-map"): image(self.lag.peak_r),
                named("spectra"): (np.column_stack([self.spectra.freqs, self.spectra.power]).tolist(),
                                  ["frequency"] + names),
            }
        states = self.session.states()
        records: dict = {}
        seen: dict = {}
        for step in self.session.steps():
            if step == "output":
                continue
            where = OUTPUT_STEP.get(step) or ("4_glm" if self.mode == "task" else "4_maps")
            seen.setdefault(where, []).append(states[step])
            record = self.session.record(step)
            if record is not None:
                records.setdefault(where, {})[step] = record
        given = {where: {"files": files, "inputs": inputs,
                         "settings": dict(settings, session=records.get(where, {})),
                         "state": "look at it" if "look at it" in seen[where] else "done"}
                 for where, files in steps.items()}
        # a later save has other settings: it goes to a folder of its own
        self.saves += 1
        if self.saves > 1:
            root = root.path.with_name("run%d" % self.saves)
        path = output.save_scan(
            root, who, entities, given,
            {"scan_id": SCAN["scan_id"], "reco_id": SCAN["reco_id"], "mode": self.mode,
             "qc_runs": {"after": self.session.step("preprocess")["settings_hash"]}},
            ["made scan"])
        output.write_session(root, {"version": 1, "scans": [{
            "scan_id": SCAN["scan_id"], "reco_id": SCAN["reco_id"], "mode": self.mode,
            "ticked": True}]})
        if self.saves == 1:
            self.saved, self.study_root = given, Path(root.path)
            self.provenance, self.summary = path, output.summary(root)
        return [path], False


def run_chain(mode, root):
    start = time.perf_counter()
    chain = Chain(mode, root)
    chain.step_seconds.append(("made scan and files", time.perf_counter() - start))
    steps = TASK_STEPS if mode == "task" else REST_STEPS
    for step in steps[:-1]:
        chain.run(step)
    # the quality check reads the data only: step 4 does not mark it
    chain.after_four = (chain.session.state("qc"), chain.session.stale_parts("qc"))
    chain.run("output")
    chain.states = chain.session.states()
    chain.seconds = time.perf_counter() - start
    chain.first_pass = list(chain.step_seconds)
    return chain


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    return run_chain("task", tmp_path_factory.mktemp("task"))


@pytest.fixture(scope="module")
def resting(tmp_path_factory):
    return run_chain("rest", tmp_path_factory.mktemp("rest"))


def region_means(volume, labels):
    return np.array([np.mean(volume[labels == i]) for i in NAMES])


def check_marked_jump(chain):
    jump = JUMP - LEFT_OUT
    assert jump in chain.marked_fd
    assert set(chain.marked_fd) <= {jump - 1, jump, jump + 1}
    assert not chain.keep[jump - 1:jump + 3].any()
    assert chain.keep.sum() >= 0.9 * chain.keep.size


def check_saved(chain):
    assert chain.after_four[0] in ("done", "look at it") and chain.after_four[1] == ()
    assert chain.qc["motion_explained"].value["columns"] == 6
    assert set(chain.states) == set(chain.session.steps())
    assert set(chain.states.values()) <= {"done", "look at it"}
    (row,) = output.read_history(chain.study_root).rows
    assert [s.split("=")[0] for s in row["states"].split("; ")] == list(chain.saved)
    assert output.read_session(chain.study_root)["scans"][0]["mode"] == chain.mode
    header = chain.summary.read_text(encoding="utf-8").splitlines()[0]
    assert "3_qc.saturation.value" in header
    images = list(chain.provenance.parent.glob("*.nii.gz"))
    assert images
    for path in images:
        image = nib.load(str(path))
        assert np.allclose(image.affine, chain.affine, atol=1e-5), path.name
        assert image.header.get_xyzt_units()[0] == "mm"
    chain.session.save()
    again = session.Session(SCAN, chain.root / "cache", chain.mode)
    assert again.states() == chain.session.states()


def check_unchanged(chain):
    for now, before in zip((chain.raw_int, chain.labels, chain.mask, chain.affine), chain.given):
        np.testing.assert_array_equal(now, before)
    np.testing.assert_array_equal(chain.raw.data, chain.given[0])


# -- task ---------------------------------------------------------------------

def test_task_motion_and_the_marked_jump(task):
    check_marked_jump(task)
    truth = true_motion()[LEFT_OUT:]
    found = task.params - task.params[:50].mean(axis=0)
    assert np.abs(found[:, :3] - (truth - truth[:50].mean(axis=0))[:, :3])[
        task.keep].max() < 0.02


def test_task_response_sizes(task):
    effect = region_means(task.effect, task.labels)
    np.testing.assert_allclose(effect, list(AMPLITUDE.values()), rtol=0.1)
    assert task.cluster_table and task.cluster_table[0]["sign"] == 1
    assert task.z[task.labels == 1].min() > 3.0


def test_task_peri_event_average(task):
    plateau = (task.average.time >= 9.0) & (task.average.time <= 15.0)
    at = task.time
    for label, name in NAMES.items():
        # response() is defined on the scan clock; task.time starts after the volumes left out
        made = 1.0 + AMPLITUDE[label] / 100.0 * response(at + LEFT_OUT * TR)
        truth = epochs.peri_event(made, TR, [dict(e, onset=e["onset"] - at[0])
                                             for e in task.events],
                                  6.0, 30.0, censored=~task.keep).conditions["stim"].mean
        measured = task.average_curves[name]
        np.testing.assert_allclose(np.nanmean(measured[plateau]),
                                   np.nanmean(np.ravel(truth)[plateau]), rtol=0.1)


def test_task_same_volumes_everywhere(task):
    kept = int(task.keep.sum())
    assert np.isnan(task.curves["S1_L"][~task.keep]).all()
    assert np.isfinite(task.curves["S1_L"][task.keep]).all()
    assert task.working.kept.sum() == kept
    assert task.qc["degrees_of_freedom"].value["frames"] == task.keep.size
    assert np.all(task.X[:, -1] == 1)
    # one column per left-out volume, after the six motion columns
    first, left = task.columns.index("confound7"), int((~task.keep).sum())
    np.testing.assert_array_equal(task.X[~task.keep][:, first:first + left], np.eye(left))


def test_task_saved_followed_and_unchanged(task):
    assert task.activation.record()["value"]["threshold"] == pytest.approx(3.29, abs=0.01)
    assert task.cluster_regions[0]["peak_region_name"] in NAMES.values()
    assert task.qc["stimulus_timing"].value["kept"] == len(EVENTS)
    assert task.qc["protocol"].level == "none"
    check_saved(task)
    check_unchanged(task)


# -- rest ---------------------------------------------------------------------

def test_rest_pairs_above_and_below_the_threshold(resting):
    result = resting.connectivity
    # the message puts the numbers into the log of a failing run
    assert pairs_above(result.names, result.r) == set(MADE_PAIRS), np.round(result.r, 2).tolist()
    for (a, b), rho in MADE_PAIRS.items():
        assert abs(result.r[result.names.index(a), result.names.index(b)] - rho) < 0.15
    assert {(p["left"], p["right"]) for p in resting.homotopic.pairs} == set(MADE_PAIRS)
    seed = region_means(resting.seeds.r[0], resting.labels)
    assert seed[1] > THRESHOLD and np.all(seed[2:] < THRESHOLD)
    edges = {tuple(sorted((resting.edges.names[i], resting.edges.names[j])))
             for i, j in zip(*np.nonzero(np.triu(resting.edges.adjacency)))}
    assert edges == set(MADE_PAIRS)
    assert resting.modules.n_modules == 3


def test_rest_specificity_maps_and_marked_jump(resting):
    check_marked_jump(resting)
    result = resting.specificity
    pair = result.without_gsr.pair
    assert result.claim == "specific", (result.reason, pair.reason, pair.interval_reason)
    assert pair.status == "ok" and pair.interval[0] > 0
    assert resting.specificity.with_gsr.pair.status == "ok"
    for volume in (resting.alff, resting.falff, resting.reho):
        assert np.isfinite(volume[resting.mask]).all()
    assert region_means(resting.alff, resting.labels).min() > 2 * np.median(
        resting.alff[resting.mask & (resting.labels == 0)])
    assert resting.ica.info["components"] == COMPONENTS
    assert np.isfinite(resting.lag.lag[resting.labels > 0]).any()
    assert np.isfinite(resting.sliding.sd[0, 1])


def test_rest_ica_converges_from_twenty_starts(resting):
    for seed in range(20):
        found = ica.decompose(resting.clean, TR, resting.mask, components=COMPONENTS,
                              keep=resting.keep, seed=seed)
        assert found.info["iterations"] < 100, seed


def test_rest_same_volumes_everywhere(resting):
    kept = int(resting.keep.sum())
    records = [resting.regions.record(), resting.connectivity.record(), resting.partial.record(),
               resting.seeds.record(), resting.ica.info, resting.sliding.info, resting.lag.info]
    assert [r["volumes_kept"] for r in records] == [kept] * len(records)
    np.testing.assert_array_equal(resting.ica.keep[0], resting.keep)
    assert np.isnan(resting.regions.series[~resting.keep]).all()
    assert resting.spectra.interpolated_share == pytest.approx(1 - kept / resting.keep.size)


def test_rest_saved_followed_and_unchanged(resting):
    assert resting.alff_info["interpolated_share"] == pytest.approx(1 - resting.keep.mean())
    assert "not smoothed" in resting.reho_record["series"]
    check_saved(resting)
    check_unchanged(resting)


def test_rest_motion_regression_turned_on_is_reported(tmp_path):
    chain = Chain("rest", tmp_path, regress_motion=True)
    for step in ("mask_atlas", "preprocess", "qc"):
        chain.run(step)
    # the same cleaning without and with the motion columns: what the regression really took
    drift = np.linspace(-1, 1, chain.keep.size)[:, None]
    without = preprocess.regress_nuisance(
        chain.smooth, np.column_stack([drift, preprocess.spike_columns(chain.keep)]), chain.mask)

    def left(series):
        series = series[chain.keep]
        base = np.column_stack([np.ones(chain.keep.size), drift])[chain.keep]
        return np.var(series - base @ np.linalg.lstsq(base, series, rcond=None)[0], axis=0)

    def taken(before, after):
        return 1.0 - left(after) / left(before)

    value = chain.qc["motion_explained"].value
    assert value["columns"] == 6
    np.testing.assert_allclose(
        value["whole_brain"]["share"],
        taken(preprocess.mask_mean(without, chain.mask),
              preprocess.mask_mean(chain.nuisance, chain.mask)), atol=2e-3)
    np.testing.assert_allclose(
        [region["share"] for region in value["regions"]],
        taken(*(rest.region_series(x, chain.labels, NAMES, chain.mask).series
                for x in (without, chain.nuisance))), atol=2e-3)
    assert 0 < value["whole_brain"]["chance"] < 1


def test_rest_pairs_of_an_almost_motionless_scan(tmp_path):
    """Known limit: with motion regression on, an almost motionless scan loses made pairs.

    The made motion is 4 to 8 um. There the tiny error of the estimated motion parameters follows
    the signal, and the regression takes it out: the made pairs are not all found. Motion
    regression is off by default for rest; this test turns it on.
    """
    chain = Chain("rest", tmp_path, motion_params=true_motion(), regress_motion=True)
    for step in ("mask_atlas", "preprocess", "seed", "matrix"):
        chain.run(step)
    result = chain.connectivity
    assert pairs_above(result.names, result.r) != set(MADE_PAIRS), np.round(result.r, 2).tolist()


def test_volumes_left_out_by_rule(task, resting, capsys):
    for chain in (task, resting):
        found = marks_by_rule(chain)
        text = "%s: %d of %d volumes kept; %s" % (
            chain.mode, chain.keep.sum(), chain.keep.size,
            "; ".join("%s %s" % pair for pair in found.items()))
        with capsys.disabled():  # the check's log shows what a passing run marked
            print("\n" + textwrap.fill(text, 230))
        assert set(found["framewise displacement marks"]) <= set(
            found["taken out (marks, 1 before, 2 after)"])
        assert chain.qc["dvars"].value["marked"] == found["DVARS marks (reported only)"]


def test_both_chains_in_time(task, resting, capsys):
    with capsys.disabled():
        for chain in (task, resting):
            text = "%s %.1f s (slice timing and motion are part of preprocess): %s" % (
                chain.mode, chain.seconds, ", ".join("%s %.1f" % pair for pair in chain.first_pass))
            print("\n" + textwrap.fill(text, 230))
    assert task.seconds + resting.seconds < 90.0, (task.seconds, resting.seconds)


# -- one setting changed in the middle (these run last: they change the chains) ------------------

def rerun(chain, what, value, expected):
    before = chain.session.states()
    changed = chain.session.change(what, value)
    assert set(changed) == expected
    for step, state in chain.session.states().items():
        assert state == ("run again" if step in expected else before[step]), step
    for step in (s for s in chain.session.steps() if s in expected and s != "qc"):
        if step == "output":
            continue
        chain.run(step)
    # the quality check after step 4: it uses the model or matrix
    if "qc" in expected:
        chain.run("qc")
    chain.run("output")
    states = chain.session.states()
    assert all(states[s] in ("done", "look at it") for s in states), states
    chain.session.save()
    assert session.Session(SCAN, chain.root / "cache", chain.mode).states() == states


def test_task_change_of_the_response(task):
    rerun(task, "response", {"peak": 5.0}, {"qc", "glm", "peri_event", "output"})


def test_rest_change_of_the_smoothing(resting):
    rerun(resting, "preprocessing", {"fwhm_mm": 0.4, "slice_timing": True},
          {"preprocess", "qc", "output", *REST_FOUR})


def test_rest_change_of_the_graph_threshold(resting):
    rerun(resting, "graph_threshold", 0.4, {"graph", "output"})


def test_rest_change_of_the_window(resting):
    rerun(resting, "window", 120.0, {"dynamic", "output"})


# -- where two modules do not fit ---------------------------------------------

def test_a_new_seed_marks_the_seed_maps_only():
    one = session.Session(SCAN, None, "rest")
    for step in REST_STEPS:
        assert one.finish(one.start(step))
    one.change("seed", ["S1_R"])
    assert one.state("alff") == "done" and one.state("seed") == "run again"


def test_a_new_threshold_leaves_the_quality_check_done():
    one = session.Session(SCAN, None, "task")
    for step in ("mask_atlas", "preprocess", "glm", "qc"):
        assert one.finish(one.start(step))
    assert set(one.change("threshold", 0.01)) == {"glm"}
    assert one.finish(one.start("glm"))
    assert one.state("qc") == "done"


def test_a_nifti_scan_in_the_session_file(tmp_path):
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4, 4), np.int16), np.eye(4)), str(path))
    found = session.Session(path).identity
    output.write_session(tmp_path, {"version": 1, "scans": [{
        "name": path.name, "mode": "rest", "ticked": True}]})
    assert found.kind != "bruker"
    assert output.read_session(tmp_path)["scans"][0]["name"] == "scan.nii.gz"
