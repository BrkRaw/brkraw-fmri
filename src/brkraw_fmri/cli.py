"""``brkraw fmri`` command line: glm, average, rest and qc.

Inputs are a Bruker dataset (path + ``-s`` + ``-r``, loaded through brkraw) or ``--nifti FILE``.
Output options mirror ``brkraw convert`` (-o, --prefix, -M, --no-context-map, -c, --no-compress).
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any, Optional

import nibabel as nib
import numpy as np

from . import glm, metrics, motion, outputs, paradigm, preprocess, qc

logger = logging.getLogger("brkraw.fmri")

__all__ = ["register", "cmd_glm", "cmd_average", "cmd_rest", "cmd_qc"]


# ---------------------------------------------------------------- arguments

def _add_common(p: argparse.ArgumentParser) -> None:
    src = p.add_argument_group("input")
    src.add_argument("path", nargs="?", help="Bruker dataset (omit with --nifti).")
    src.add_argument("-s", "--scan-id", type=int, nargs="+", metavar="ID", help="Scan id(s).")
    src.add_argument("-r", "--reco-id", type=int, default=1, help="Reco id (default 1).")
    src.add_argument("--nifti", metavar="FILE", help="4D NIfTI file instead of a dataset.")
    src.add_argument("--mask", metavar="FILE", help="3D mask NIfTI (default: intensity mask).")
    src.add_argument("--tr", type=float, help="Repetition time in s (default: NIfTI header).")
    out = p.add_argument_group("output")
    out.add_argument("-o", "--output", help="Output folder, or a file whose stem is the base name.")
    out.add_argument("--prefix", help="Base name (supports {Key} layout tags with a dataset).")
    out.add_argument("--no-compress", dest="compress", action="store_false",
                     help="Write .nii instead of .nii.gz.")
    out.add_argument("-M", "--context-map", dest="context_map", help="Context map YAML.")
    out.add_argument("--no-context-map", dest="no_context_map", action="store_true",
                     help="Do not use a context map.")
    out.add_argument("-c", "--sidecar", action="store_true", help="Write JSON sidecars.")
    out.add_argument("--overwrite", action="store_true", help="Replace existing results.")
    out.add_argument("--label", help="Adds desc-<label> before the result name.")


def register(subparsers: Any) -> argparse.ArgumentParser:
    """Add ``fmri`` (with glm, average, rest, qc) to an argparse subparsers object."""
    fmri = subparsers.add_parser("fmri", help="Task and resting-state fMRI analysis.")
    fmri.set_defaults(func=lambda args: (fmri.print_help(), 2)[1])
    sub = fmri.add_subparsers(dest="fmri_command", metavar="COMMAND")

    g = sub.add_parser("glm", help="General linear model with contrasts.")
    _add_common(g)
    g.add_argument("--events", required=True, metavar="TSV", help="events.tsv (onset, duration, trial_type).")
    g.add_argument("--contrast", action="append", metavar="NAME=EXPR",
                   help="Contrast: a vector '1,-1,0' or an expression 'a-b' over condition names "
                        "(default: one contrast per condition).")
    g.add_argument("--drift-cutoff", type=float, default=1.0 / 128.0, help="Drift cutoff in Hz.")
    g.add_argument("--derivative", action="append", choices=["time", "dispersion"], default=[],
                   help="Add an HRF derivative regressor.")
    g.add_argument("--ar1", action="store_true", help="AR(1) whitening.")
    g.add_argument("--discard", type=int, default=0, help="Discard this many first volumes.")
    g.add_argument("--motion", metavar="FILE", help="Motion parameters (tx ty tz rx ry rz) as confounds.")
    g.add_argument("--motion-correct", dest="motion_correct", action="store_true",
                     help="Rigid-body realign first; writes <base>_motion.tsv and uses the parameters "
                          "(not with --motion).")
    g.set_defaults(func=cmd_glm)

    a = sub.add_parser("average", help="Event-related or block averages of the mask-mean series.")
    _add_common(a)
    a.add_argument("--events", required=True, metavar="TSV")
    a.add_argument("--pre", type=float, default=2.0, help="Seconds before onset.")
    a.add_argument("--post", type=float, default=20.0, help="Seconds after onset.")
    a.add_argument("--block-duration", type=float, help="Block average with this duration (s).")
    a.add_argument("--recovery", type=float, default=0.0, help="Block recovery time (s).")
    a.add_argument("--discard", type=int, default=0)
    a.set_defaults(func=cmd_average)

    r = sub.add_parser("rest", help="Resting-state preprocessing and metrics.")
    _add_common(r)
    r.add_argument("--discard", type=int, default=0, help="Discard first volumes.")
    r.add_argument("--detrend", type=int, metavar="ORDER", help="Polynomial detrend order.")
    r.add_argument("--motion", metavar="FILE", help="Motion parameters file.")
    r.add_argument("--regress-motion", type=int, choices=[6, 12, 24], help="Regress motion model.")
    r.add_argument("--regress-global", action="store_true", help="Regress the mask-mean signal.")
    r.add_argument("--bandpass", type=float, nargs=2, metavar=("LOW", "HIGH"), help="Band in Hz.")
    r.add_argument("--smooth", type=float, metavar="FWHM_MM", help="Gaussian smoothing.")
    r.add_argument("--metrics", default="alff,falff,reho,fcs",
                   help="Comma list of alff, falff, reho, fcs (default all).")
    r.add_argument("--band", type=float, nargs=2, metavar=("LOW", "HIGH"), default=(0.01, 0.1),
                   help="ALFF band in Hz.")
    r.add_argument("--seed", action="append", metavar="NAME=I,J,K", help="Seed voxel for seed FC.")
    r.add_argument("--labels", metavar="FILE", help="Label-index NIfTI for the ROI connectivity matrix.")
    r.add_argument("--motion-correct", dest="motion_correct", action="store_true",
                     help="Rigid-body realign first; writes <base>_motion.tsv and uses the parameters "
                          "(not with --motion).")
    r.set_defaults(func=cmd_rest)

    q = sub.add_parser("qc", help="Quality control: tSNR, mean/SD maps, FD, DVARS, summary.")
    _add_common(q)
    q.add_argument("--motion", metavar="FILE", help="Motion parameters file.")
    q.add_argument("--radius", type=float, default=5.0, help="Rotation radius in mm for FD.")
    q.add_argument("--fd-thr", type=float, default=0.5)
    q.add_argument("--dvars-thr", type=float, default=1.5)
    q.add_argument("--motion-correct", dest="motion_correct", action="store_true",
                     help="Rigid-body realign first; writes <base>_motion.tsv and uses the parameters "
                          "(not with --motion).")
    q.set_defaults(func=cmd_qc)
    return fmri


# ---------------------------------------------------------------- input

class _Run:
    """One input run: data, affine, geometry and its base output path."""

    def __init__(self, data, affine, tr, voxel_size, base, source):
        self.data, self.affine, self.tr = data, affine, tr
        self.voxel_size, self.base, self.source = voxel_size, base, source


def _load_motion(path: Optional[str]) -> Optional[np.ndarray]:
    if not path:
        return None
    arr = np.atleast_2d(np.loadtxt(path))
    if arr.shape[1] != 6:
        raise ValueError("motion file needs 6 columns (tx ty tz rx ry rz)")
    return arr


_MOTION_COLS = ["tx", "ty", "tz", "rx", "ry", "rz"]


def _motion_for(args, run: "_Run", write: bool = True) -> tuple:
    """Return ``(data, motion)``: realigned data and estimated parameters with --motion-correct
    (``<base>_motion.tsv`` written when ``write``), else the data and the --motion file."""
    if getattr(args, "motion_correct", False):
        mask = _mask(args, run.data)
        data, params = motion.realign(run.data, voxel_size=run.voxel_size, mask=mask)
        if write:
            _table(args, run, [{c: float(params[i, j]) for j, c in enumerate(_MOTION_COLS)}
                               for i in range(params.shape[0])], "motion.tsv")
        return data, params
    return run.data, _load_motion(getattr(args, "motion", None))


def _runs(args: argparse.Namespace) -> list:
    if args.nifti:
        if args.path or args.scan_id:
            raise ValueError("--nifti cannot be combined with a dataset path or -s")
        img = nib.load(args.nifti)
        base = outputs.planned_output_for_file(args.nifti, output=args.output, prefix=args.prefix)
        return [_from_image(img, args, base, str(args.nifti))]
    if not args.path:
        raise ValueError("give a dataset path with -s, or --nifti FILE")
    if not args.scan_id:
        raise ValueError("-s/--scan-id is required with a dataset")
    from brkraw.apps.loader import BrukerLoader

    loader = BrukerLoader(args.path)
    several = len(args.scan_id) > 1
    if several and args.output and Path(args.output).suffix in {".nii", ".gz"}:
        raise ValueError("with two or more scan ids, --output must be a folder")
    runs = []
    for sid in args.scan_id:
        img = loader.get_nifti1image(sid, reco_id=args.reco_id)
        if isinstance(img, tuple):
            raise ValueError(f"scan {sid} has several slice packs; not supported")
        base = outputs.planned_output(
            loader, sid, args.reco_id, output=args.output, prefix=args.prefix,
            context_map=args.context_map, use_context_map=not args.no_context_map,
            dataset=args.path, several=several)
        runs.append(_from_image(img, args, base, f"{args.path}:scan-{sid}:reco-{args.reco_id}"))
    return runs


def _from_image(img, args, base, source) -> _Run:
    data = np.asarray(img.dataobj, dtype=float)
    if data.ndim != 4:
        raise ValueError("input must be a 4D time series (x, y, z, t)")
    zooms = img.header.get_zooms()
    tr = args.tr if args.tr else (float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else None)
    if tr is None:
        raise ValueError("repetition time unknown: give --tr")
    return _Run(data, img.affine, tr, [float(z) for z in zooms[:3]], base, source)


def _mask(args: argparse.Namespace, data: np.ndarray) -> np.ndarray:
    if args.mask:
        m = np.asarray(nib.load(args.mask).dataobj) > 0
        if m.shape != data.shape[:3]:
            raise ValueError("mask shape differs from the data")
        return m
    return preprocess.intensity_mask(data)


def _sidecar(args, run: _Run, extra: dict) -> Optional[dict]:
    if not args.sidecar:
        return None
    out = {"Sources": [run.source], "RepetitionTime": run.tr}
    out.update(extra)
    return out


def _put(args, run: _Run, vol, result: str, extra: dict) -> None:
    path = outputs.write_map(vol, run.affine, run.base, result, sidecar=_sidecar(args, run, extra),
                             compress=args.compress, overwrite=args.overwrite, label=args.label)
    print(path)


def _table(args, run: _Run, rows, name: str) -> None:
    print(outputs.write_table(rows, run.base, name, overwrite=args.overwrite, label=args.label))


def _guard(func):
    def wrapper(args: argparse.Namespace) -> int:
        try:
            if getattr(args, "motion_correct", False) and getattr(args, "motion", None):
                raise ValueError("--motion-correct and --motion cannot be used together")
            for run in _runs(args):
                func(args, run)
        except (ValueError, FileExistsError, OSError, ImportError) as exc:
            logger.error("%s", exc)
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    wrapper.__doc__ = func.__doc__
    wrapper.__name__ = func.__name__
    return wrapper


# ---------------------------------------------------------------- glm

_TERM = re.compile(r"([+-]?)\s*(?:([0-9.]+)\s*\*\s*)?([^+\-*]+)")


def _contrast_vector(expr: str, names: list) -> np.ndarray:
    """A numeric vector '1,-1' (zero padded) or an expression such as 'a-b' or '2*a-b'."""
    vec = np.zeros(len(names))
    parts = [p.strip() for p in expr.split(",")]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        nums = None
    if nums is not None:
        if len(nums) > len(names):
            raise ValueError(f"contrast {expr!r} has more entries than the {len(names)} regressors")
        vec[: len(nums)] = nums
        return vec
    pos = 0
    text = expr.strip()
    while pos < len(text):
        m = _TERM.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse contrast {expr!r}")
        sign = -1.0 if m.group(1) == "-" else 1.0
        coef = float(m.group(2)) if m.group(2) else 1.0
        name = m.group(3).strip()
        if name not in names:
            raise ValueError(f"contrast {expr!r}: unknown regressor {name!r} (have {names})")
        vec[names.index(name)] += sign * coef
        pos = m.end()
    return vec


def _parse_contrasts(items: Optional[list], names: list, conditions: list) -> list:
    if not items:
        items = [f"{c}={c}" for c in conditions]
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--contrast needs NAME=EXPR, got {item!r}")
        name, expr = item.split("=", 1)
        out.append((name.strip(), _contrast_vector(expr, names)))
    return out


@_guard
def cmd_glm(args: argparse.Namespace, run: _Run) -> None:
    """Fit the GLM and write beta/t/z/p maps per contrast."""
    rows = paradigm.read_events(args.events)
    data, mot = _motion_for(args, run)
    if args.discard:
        rows = paradigm.shift_onsets(rows, args.discard, run.tr)
        data = preprocess.discard_volumes(data, args.discard)
    mask = _mask(args, data)
    n = data.shape[3]
    frame_times = np.arange(n) * run.tr
    if mot is not None:
        mot = mot[args.discard:]
    names_m = ["tx", "ty", "tz", "rx", "ry", "rz"]
    X, names = glm.design_matrix(frame_times, rows, drift_cutoff=args.drift_cutoff,
                                 derivatives=tuple(args.derivative), confounds=mot,
                                 confound_names=names_m if mot is not None else None)
    conditions = sorted({str(r.get("trial_type", "task")) for r in rows})
    contrasts = _parse_contrasts(args.contrast, names, conditions)
    result = glm.fit_glm_4d(data, mask, X, ar1=args.ar1)
    model = {"HRF": "spm", "DriftCutoffHz": args.drift_cutoff, "AR": 1 if args.ar1 else 0,
             "Derivatives": list(args.derivative), "Regressors": names, "Events": str(args.events)}
    for cname, vec in contrasts:
        maps = glm.contrast_maps(result, mask, vec)
        for key, vol in maps.items():
            extra = {"Model": model, "Contrast": {"name": cname, "vector": vec.tolist()},
                     "DegreesOfFreedom": float(result.dof)}
            _put(args, run, vol, f"contrast-{cname}_stat-{key}", extra)


# ---------------------------------------------------------------- average

@_guard
def cmd_average(args: argparse.Namespace, run: _Run) -> None:
    """Event-related or block averages of the mask-mean time series."""
    from . import epochs  # may land after the CLI

    rows = paradigm.read_events(args.events)
    data = run.data
    if args.discard:
        rows = paradigm.shift_onsets(rows, args.discard, run.tr)
        data = preprocess.discard_volumes(data, args.discard)
    mask = _mask(args, data)
    ts = preprocess.mask_mean(data, mask)
    table = []
    for cond, onsets in paradigm.condition_onsets(rows).items():
        if args.block_duration:
            res = epochs.block_average(ts, onsets, run.tr, block_duration=args.block_duration,
                                       recovery=args.recovery)
        else:
            res = epochs.epoch_average(ts, onsets, run.tr, pre=args.pre, post=args.post)
        for t, m, s in zip(np.ravel(res["time"]), np.ravel(res["mean"]), np.ravel(res["sem"])):
            table.append({"condition": cond, "time": float(t), "mean": float(m), "sem": float(s)})
    _table(args, run, table, "average.tsv")


# ---------------------------------------------------------------- rest

def _parse_seed(item: str) -> tuple:
    if "=" not in item:
        raise ValueError(f"--seed needs NAME=I,J,K, got {item!r}")
    name, coords = item.split("=", 1)
    ijk = [int(float(c)) for c in coords.split(",")]
    if len(ijk) != 3:
        raise ValueError(f"--seed {item!r}: need three voxel indices")
    return name.strip(), tuple(ijk)


@_guard
def cmd_rest(args: argparse.Namespace, run: _Run) -> None:
    """Preprocess (optionally motion-correct first) and compute resting-state metric maps."""
    rdata, mot = _motion_for(args, run)
    mask = _mask(args, rdata)
    steps = []
    if args.discard:
        steps.append({"name": "discard", "n": args.discard})
    if args.detrend is not None:
        steps.append({"name": "detrend", "order": args.detrend})
    if args.regress_motion or args.regress_global:
        step: dict = {"name": "regress"}
        if args.regress_motion:
            step["motion"] = args.regress_motion
        if args.regress_global:
            step["global"] = True
        steps.append(step)
    if args.bandpass:
        steps.append({"name": "bandpass", "low": args.bandpass[0], "high": args.bandpass[1]})
    if args.smooth:
        steps.append({"name": "smooth", "fwhm_mm": args.smooth})
    data, record = preprocess.run_pipeline(rdata, run.tr, steps, voxel_size=run.voxel_size,
                                           mask=mask, motion=mot)
    low, high = args.band
    wanted = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in ("alff", "falff", "reho", "fcs")]
    if unknown:
        raise ValueError(f"unknown metric(s): {', '.join(unknown)}")
    extra = {"Preprocessing": record}
    if "alff" in wanted:
        _put(args, run, metrics.alff(data, run.tr, low, high, mask), "desc-alff",
             dict(extra, Band=[low, high]))
    if "falff" in wanted:
        _put(args, run, metrics.falff(data, run.tr, low, high, mask), "desc-falff",
             dict(extra, Band=[low, high]))
    if "reho" in wanted:
        _put(args, run, metrics.reho(data, mask), "desc-reho", dict(extra, Neighbours=27))
    if "fcs" in wanted:
        _put(args, run, metrics.fc_strength(data, mask), "desc-fcs", extra)
    for item in args.seed or []:
        name, (i, j, k) = _parse_seed(item)
        if not (0 <= i < data.shape[0] and 0 <= j < data.shape[1] and 0 <= k < data.shape[2]):
            raise ValueError(f"seed {name!r} is outside the volume")
        vol = metrics.seed_correlation(data, data[i, j, k], mask, fisher=True)
        _put(args, run, vol, f"desc-seedfc-{name}", dict(extra, Seed={"name": name, "voxel": [i, j, k]},
                                                        Fisher=True))
    if args.labels:
        labels = np.rint(np.asarray(nib.load(args.labels).dataobj)).astype(int)
        if labels.shape != data.shape[:3]:
            raise ValueError("labels shape differs from the data")
        ts = metrics.roi_timeseries(data, labels)
        mat, names = metrics.connectivity_matrix(ts, fisher=True)
        table = [{"label": int(n), **{str(m): float(v) for m, v in zip(names, row)}}
                 for n, row in zip(names, mat)]
        _table(args, run, table, "connectivity.tsv")


# ---------------------------------------------------------------- qc

@_guard
def cmd_qc(args: argparse.Namespace, run: _Run) -> None:
    """Write tSNR/mean/SD maps, the QC summary JSON and, with motion, the FD table."""
    qdata, mot = _motion_for(args, run, write=False)
    run = _Run(qdata, run.affine, run.tr, run.voxel_size, run.base, run.source)
    mask = _mask(args, run.data)
    summary = qc.qc_summary(run.data, mask, mot, radius_mm=args.radius, fd_thr=args.fd_thr,
                            dvars_thr=args.dvars_thr)
    summary["source"] = run.source
    extra: dict = {}
    _put(args, run, qc.tsnr(run.data, mask), "desc-tsnr", extra)
    _put(args, run, qc.temporal_mean(run.data), "desc-mean", extra)
    _put(args, run, qc.temporal_std(run.data), "desc-std", extra)
    _table(args, run, summary, "qc.json")
    if mot is not None:
        fd = qc.framewise_displacement(mot, args.radius)
        dv = qc.dvars(run.data, mask)
        cols = ["tx", "ty", "tz", "rx", "ry", "rz"]
        table = []
        for i in range(mot.shape[0]):
            row = {c: float(mot[i, j]) for j, c in enumerate(cols)}
            row["framewise_displacement"] = float(fd[i])
            row["dvars"] = float(dv[i]) if i < len(dv) else None
            table.append(row)
        _table(args, run, table, "motion.tsv")
