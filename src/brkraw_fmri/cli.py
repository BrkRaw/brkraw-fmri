"""``brkraw fmri`` command line: glm, average, rest, qc, atlas and distortion.

Inputs are a Bruker dataset (path + ``-s`` + ``-r``, loaded through brkraw) or ``--nifti FILE``.
Output options mirror ``brkraw convert`` (-o, --prefix, -M, --no-context-map, -c, --no-compress).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import nibabel as nib
import numpy as np

from . import (__version__, atlas, distortion, epochs, glm, hrf, metrics, motion, outputs, paradigm,
               preprocess, qc, registration, timing)
from .quality import common as _quality

logger = logging.getLogger("brkraw.fmri")

__all__ = ["register", "cmd_glm", "cmd_average", "cmd_rest", "cmd_qc", "cmd_atlas", "cmd_distortion"]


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
    """Add ``fmri`` (with glm, average, rest, qc, atlas, distortion) to an argparse subparsers object."""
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
    g.add_argument("--hrf", metavar="NAME",
                   help="Response model: " + ", ".join(["spm", "none"] + list(hrf.MODELS))
                        + " (default spm, the double-gamma).")
    g.add_argument("--hrf-param", action="append", metavar="K=V", default=[],
                   help="Model parameter, or length, oversampling, scaling (sum, peak, none).")
    g.add_argument("--hrf-formula", metavar="TEXT",
                   help="Own response as a formula in t (s), e.g. 't**2*exp(-t/a)' with --hrf-param a=2.")
    g.add_argument("--hrf-file", metavar="PATH", help="Own response curve: CSV or TSV of time (s), value.")
    g.add_argument("--ar1", action="store_true", help="AR(1) whitening.")
    g.add_argument("--discard", type=int, default=0, help="Discard this many first volumes.")
    g.add_argument("--motion", metavar="FILE", help="Motion parameters (tx ty tz rx ry rz) as confounds; "
                                                        "a .par file has the rotations first.")
    g.add_argument("--motion-correct", dest="motion_correct", action="store_true",
                     help="Rigid-body realign first; writes <base>_motion.tsv and uses the parameters "
                          "(not with --motion).")
    g.add_argument("--engine", choices=["auto", "numpy", "sprep", "ants"], default="numpy",
                     help="Registration engine for --motion-correct (default numpy; auto picks the best "
                          "available).")
    g.set_defaults(func=cmd_glm)

    a = sub.add_parser(
        "average", help="Event-related or block averages of the mask-mean series.",
        description="Event-related or block averages of the mask-mean series, made as in the fMRI "
                    "window. The values are in the unit of the signal, not percent as in the window: "
                    "the signal minus its mean before the event. With labels, blocks or a pre time "
                    "of 0 they are the signal itself. A volume counts at its middle. The times of "
                    "the table are seconds after the event: half a TR and whole TR from there, "
                    "inside --pre and --post, at least one before the event. An event between "
                    "two volumes is not moved to a volume: the value at each time is interpolated linearly between the two volumes around "
                    "it. A time before the event that would need a volume at or after the event has "
                    "no value there (nan when no event has one). An event is left out, with a "
                    "warning, when its window leaves the run or when no time before it has a value "
                    "to subtract.")
    _add_common(a)
    a.add_argument("--events", required=True, metavar="TSV")
    a.add_argument("--pre", type=float,
                   help="Seconds before onset (default: two TR, at least 2 s).")
    a.add_argument("--post", type=float, default=20.0, help="Seconds after onset.")
    a.add_argument("--block-duration", type=float, help="Block average with this duration (s).")
    a.add_argument("--recovery", type=float, default=0.0, help="Block recovery time (s).")
    a.add_argument("--discard", type=int, default=0)
    a.add_argument("--labels", metavar="FILE",
                   help="Label-index NIfTI on the data grid (for example labels_func.nii.gz from "
                        "'atlas register'): one epoch average per label instead of the mask mean.")
    a.set_defaults(func=cmd_average)

    r = sub.add_parser("rest", help="Resting-state preprocessing and metrics.")
    _add_common(r)
    r.add_argument("--discard", type=int, default=0, help="Discard first volumes.")
    r.add_argument("--detrend", type=int, metavar="ORDER", help="Polynomial detrend order.")
    r.add_argument("--motion", metavar="FILE", help="Motion parameters file (tx ty tz rx ry rz); "
                                                        "a .par file has the rotations first.")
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
    r.add_argument("--engine", choices=["auto", "numpy", "sprep", "ants"], default="numpy",
                     help="Registration engine for --motion-correct (default numpy; auto picks the best "
                          "available).")
    r.set_defaults(func=cmd_rest)

    q = sub.add_parser("qc", help="Quality control: tSNR, mean/SD maps, FD, DVARS, summary.")
    _add_common(q)
    q.add_argument("--motion", metavar="FILE", help="Motion parameters file (tx ty tz rx ry rz); "
                                                        "a .par file has the rotations first.")
    q.add_argument("--radius", type=float,
                   help="Head radius in mm for FD (sum of Power). Default: that of a sphere with "
                        "the volume of --mask; without both, FD is not computed.")
    q.add_argument("--fd-thr", type=float, default=0.5)
    q.add_argument("--dvars-thr", type=float, default=1.5)
    q.add_argument("--motion-correct", dest="motion_correct", action="store_true",
                     help="Rigid-body realign first; writes <base>_motion.tsv and uses the parameters "
                          "(not with --motion).")
    q.add_argument("--engine", choices=["auto", "numpy", "sprep", "ants"], default="numpy",
                     help="Registration engine for --motion-correct (default numpy; auto picks the best "
                          "available).")
    q.set_defaults(func=cmd_qc)

    t = sub.add_parser("atlas", help="Register an anatomical mask to an atlas; warp labels.")
    t.set_defaults(func=lambda args: (t.print_help(), 2)[1])
    tsub = t.add_subparsers(dest="atlas_command", metavar="ACTION")
    tr = tsub.add_parser("register", help="Stage A mask affine, stage B image+mask nonlinear; writes transforms, "
                                          "warped mask and labels, qc.json (exit 2 when only affine ran).")
    tr.add_argument("--anat", required=True, metavar="FILE", help="Subject anatomical image.")
    tr.add_argument("--mask", required=True, metavar="FILE", help="Subject brain mask on the anatomical grid.")
    tr.add_argument("--template", required=True, metavar="FILE", help="Template image.")
    tr.add_argument("--template-mask", required=True, metavar="FILE", help="Template brain mask.")
    tr.add_argument("--labels", metavar="FILE", help="Label-index NIfTI in template space.")
    tr.add_argument("--func", dest="functional", metavar="FILE", help="Functional image: labels are also written on its grid.")
    tr.add_argument("--engine", choices=["auto", "sprep", "ants"], default="auto",
                    help="Registration engine (default auto).")
    tr.add_argument("--affine-only", action="store_true", help="Stop after stage A (result is partial).")
    tr.add_argument("--out", required=True, metavar="DIR", help="Output directory.")
    tr.set_defaults(func=cmd_atlas)
    ta = tsub.add_parser("apply", help="Apply a saved atlas registration to an image or labels.")
    ta.add_argument("--in", dest="inp", required=True, metavar="FILE", help="Image in template space.")
    ta.add_argument("--ref", required=True, metavar="FILE", help="Reference grid.")
    ta.add_argument("--transforms", required=True, metavar="DIR", help="Directory written by 'atlas register'.")
    ta.add_argument("--labels", action="store_true", help="Nearest neighbour, integer output.")
    ta.add_argument("--engine", choices=["auto", "sprep", "ants"], help="Default: the engine that registered.")
    ta.add_argument("--out", required=True, metavar="FILE")
    ta.set_defaults(func=cmd_atlas)
    tq = tsub.add_parser("qc", help="Recompute the QC json (Dice) from the files of a registration.")
    tq.add_argument("--out", required=True, metavar="DIR", help="Directory written by 'atlas register'.")
    tq.set_defaults(func=cmd_atlas)

    x = sub.add_parser(
        "distortion", help="Correct EPI distortion with a scan of reversed phase blips.",
        description="Correct the distortion of an EPI series (-s or --nifti) with its reversed blip "
                    "scan (--reversed). Writes <base>_corrected, <base>_displacement (voxels along "
                    "the phase axis) and <base>_distortion.json. Motion between the two scans is not "
                    "corrected.")
    _add_common(x)
    x.add_argument("--reversed", required=True, metavar="SCAN|FILE",
                   help="The reversed blip scan: a scan id with a dataset, a NIfTI file with --nifti.")
    x.add_argument("--axis", choices=list(distortion.AXES),
                   help="Phase axis. Needed with --nifti; with a dataset it replaces the axis of the "
                        "headers and the check of the blips.")
    x.set_defaults(func=cmd_distortion)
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
    if not np.isfinite(arr).all():
        raise ValueError("the motion file has a value that is not finite (NaN or infinity)")
    if motion.rotations_first(path):
        print("%s: %s" % (path, motion.PAR_NOTE), file=sys.stderr)
    arr = motion.in_order(arr, path)
    if motion.cannot_be_radians(arr):
        raise ValueError("the rotations of the motion file are above 0.6: "
                         "they must be in radians, not degrees")
    return arr


_MOTION_COLS = ["tx", "ty", "tz", "rx", "ry", "rz"]


def _motion_for(args, run: "_Run", write: bool = True) -> tuple:
    """Return ``(data, motion)``: realigned data and estimated parameters with --motion-correct
    (``<base>_motion.tsv`` written when ``write``), else the data and the --motion file."""
    if getattr(args, "motion_correct", False):
        mask = _mask(args, run.data)
        data, params, rec = registration.motion_correct(
            run.data, voxel_size=run.voxel_size, mask=mask, engine=getattr(args, "engine", "numpy"))
        run.registration = rec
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
        img = _dataset_image(loader, sid, args.reco_id)
        base = _dataset_base(args, loader, sid, several)
        runs.append(_from_image(img, args, base, f"{args.path}:scan-{sid}:reco-{args.reco_id}"))
    return runs


def _dataset_image(loader, sid: int, reco_id: int):
    """One scan as the NIfTI image that ``brkraw convert`` makes."""
    img = loader.convert(sid, reco_id=reco_id)
    if img is None:
        raise ValueError(f"scan {sid} reco {reco_id} gives no image")
    if isinstance(img, tuple):
        raise ValueError(f"scan {sid} has several slice packs; not supported")
    return img


def _dataset_base(args: argparse.Namespace, loader, sid: int, several: bool = False) -> Path:
    return outputs.planned_output(
        loader, sid, args.reco_id, output=args.output, prefix=args.prefix,
        context_map=args.context_map, use_context_map=not args.no_context_map,
        dataset=args.path, several=several)


def _physical(img, dtype) -> np.ndarray:
    """The values of an image with its slope and offset.

    A file applies them while it is read. An image made in memory (from a dataset) only carries them
    in its header.
    """
    raw = img.dataobj
    if not isinstance(raw, np.ndarray):
        return np.asarray(raw, dtype=dtype)
    slope, inter = img.header.get_slope_inter()
    data = np.array(raw, dtype=dtype, order="C")
    if slope is not None:
        data *= slope
    if inter:
        data += inter
    return data


def _from_image(img, args, base, source) -> _Run:
    data = _physical(img, float)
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
    if getattr(run, "registration", None):
        out["Registration"] = run.registration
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
        except (ValueError, FileExistsError, OSError, ImportError, registration.RegistrationError) as exc:
            logger.error("%s", exc)
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    wrapper.__doc__ = func.__doc__
    wrapper.__name__ = func.__name__
    return wrapper


# ---------------------------------------------------------------- glm

_TERM = re.compile(r"([+-]?)\s*(?:([0-9.]+)\s*\*\s*)?([^+\-*]+)")


def _contrast_vector(expr: str, names: list, groups: Optional[dict] = None) -> np.ndarray:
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
        if groups and name in groups:  # FIR condition: mean over its bins
            vec += sign * coef * groups[name]
        elif name in names:
            vec[names.index(name)] += sign * coef
        else:
            raise ValueError(f"contrast {expr!r}: unknown regressor {name!r} (have {names})")
        pos = m.end()
    return vec


def _parse_contrasts(items: Optional[list], names: list, conditions: list,
                     fir: Optional[dict] = None) -> list:
    """(name, vector or F matrix) pairs; ``fir`` maps a FIR condition to (mean vector, F matrix)."""
    fir = fir or {}
    out = []
    if not items:
        for c in conditions:
            if c in fir:
                out += [(c, fir[c][0]), (f"{c}F", fir[c][1])]
            else:
                out.append((c, _contrast_vector(c, names)))
        return out
    for item in items:
        if "=" not in item:
            raise ValueError(f"--contrast needs NAME=EXPR, got {item!r}")
        name, expr = item.split("=", 1)
        out.append((name.strip(), _contrast_vector(expr, names, {c: v[0] for c, v in fir.items()})))
    return out


def _hrf_spec(args: argparse.Namespace) -> "hrf.HRFSpec":
    if args.hrf_formula is not None and args.hrf_file:
        raise ValueError("--hrf-formula and --hrf-file cannot be used together")
    name = args.hrf or ("formula" if args.hrf_formula is not None else "curve" if args.hrf_file else "spm")
    if args.hrf_file and name != "curve":
        raise ValueError("--hrf-file goes with --hrf curve")
    if args.hrf_formula is not None and name != "formula":
        raise ValueError("--hrf-formula goes with --hrf formula")
    return hrf.make(name, args.hrf_param, formula=args.hrf_formula,
                    curve=hrf.load_curve(args.hrf_file) if args.hrf_file else None)


@_guard
def cmd_glm(args: argparse.Namespace, run: _Run) -> None:
    """Fit the GLM and write beta/t/z/p maps per contrast."""
    spec = _hrf_spec(args)
    rows = paradigm.read_events(args.events)
    data, mot = _motion_for(args, run)
    if args.discard:
        rows = paradigm.shift_onsets(rows, args.discard, run.tr)
        data = preprocess.discard_volumes(data, args.discard)
    mask = _mask(args, data)
    n = data.shape[3]
    at, why = timing.volume_time(run.tr)
    frame_times = timing.time_axis(n, run.tr, reference=at)
    if mot is not None:
        mot = mot[args.discard:]
    names_m = ["tx", "ty", "tz", "rx", "ry", "rz"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        X, names = glm.design_matrix(frame_times, rows, drift_cutoff=args.drift_cutoff,
                                     derivatives=tuple(args.derivative), confounds=mot,
                                     confound_names=names_m if mot is not None else None,
                                     hrf_model=spec)
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    conditions = sorted({str(r.get("trial_type", "task")) for r in rows})
    fir = {c: glm.fir_contrasts(names, c) for c in conditions} if spec.name == "fir" else None
    contrasts = _parse_contrasts(args.contrast, names, conditions, fir)
    result = glm.fit_glm_4d(data, mask, X, ar1=args.ar1)
    text = glm.describe_model(names, hrf_model=spec, derivatives=tuple(args.derivative),
                              drift_cutoff=args.drift_cutoff, ar1=args.ar1,
                              confound_names=names_m if mot is not None else None)
    model = {"HRF": {"double-gamma": "spm", "boxcar": "none"}.get(spec.name, spec.name),
             "ResponseModel": spec.record(run.tr), "ModelText": text,
             "DriftCutoffHz": args.drift_cutoff, "AR": 1 if args.ar1 else 0,
             "VolumeTime": {"time_s": at, "why": why},
             "Derivatives": list(args.derivative), "Regressors": names, "Events": str(args.events)}
    for cname, vec in contrasts:
        maps = glm.contrast_maps(result, mask, vec)
        for key, vol in maps.items():
            extra = {"Model": model, "Contrast": {"name": cname, "vector": vec.tolist()},
                     "DegreesOfFreedom": float(result.dof)}
            _put(args, run, vol, f"contrast-{cname}_stat-{key}", extra)


# ---------------------------------------------------------------- average

_LEFT_OUT = {"outside_run": "its window leaves the run",
             "no_baseline": "no time before it has a value to subtract"}


@_guard
def cmd_average(args: argparse.Namespace, run: _Run) -> None:
    """Event-related or block averages of the mask-mean time series, or of each label.

    Made by :func:`brkraw_fmri.epochs.peri_event` as in the window: a volume counts at its middle
    and an event between two volumes is not rounded to one. The mean before each event is
    subtracted from the mask mean; blocks, labels and ``--pre 0`` have no baseline. Without
    ``--pre`` the time before the event is two TR of the run, at least 2 s: with a TR of 2 s an
    event between two volumes then has a value before it.
    """
    rows = paradigm.read_events(args.events)
    data = run.data
    at = timing.volume_time(run.tr)[0]
    if args.discard:
        rows = paradigm.shift_onsets(rows, args.discard, run.tr)
        data = preprocess.discard_volumes(data, args.discard)
    pre = max(2.0 * run.tr, 2.0) if args.pre is None else args.pre
    post, labels = args.post, None
    if args.block_duration:
        if args.labels:
            raise ValueError("--labels works with event averages, not --block-duration")
        if args.block_duration < 0 or args.recovery < 0:
            raise ValueError("--block-duration must be above 0 and --recovery 0 or more")
        pre, post = 0.0, args.block_duration + args.recovery
    if args.labels:
        lab = np.rint(np.asarray(nib.load(args.labels).dataobj)).astype(int)
        if lab.shape != data.shape[:3]:
            raise ValueError("labels shape differs from the data (use labels_func.nii.gz of 'atlas register --func')")
        labels = [int(k) for k in np.unique(lab) if k != 0]
        if not labels:
            raise ValueError("the label file holds no label")
        curves = np.stack([data[lab == k].mean(axis=0) for k in labels])
    else:
        curves = preprocess.mask_mean(data, _mask(args, data))[np.newaxis]
    # peri_event has the first volume at 0 s; on the clock of the events it is at ``at``
    found = epochs.peri_event(
        curves, run.tr, [dict(r, onset=float(r["onset"]) - at) for r in rows], pre, post,
        baseline="subtract" if labels is None and pre > 0 else "none", offset=at)
    for event in found.left_out:
        print("warning: event %r at %g s left out: %s"
              % (event["condition"], event["onset"] + at + args.discard * run.tr,
                 _LEFT_OUT[event["reason"]]), file=sys.stderr)
    table = []
    for cond, average in found.conditions.items():
        for i, (mean, sem) in enumerate(zip(average.mean, average.sem)):
            for t, m, s in zip(found.time, mean, sem):
                row = {"condition": cond, "time": float(t), "mean": float(m), "sem": float(s)}
                if labels is not None:
                    row = {"condition": cond, "label": labels[i], "time": float(t), "mean": float(m),
                           "sem": float(s), "n_events": average.n_events}
                table.append(row)
    _table(args, run, table, "average.tsv")


# ---------------------------------------------------------------- atlas

def cmd_atlas(args: argparse.Namespace) -> int:
    """``atlas register|apply|qc``. Exit 0 complete, 2 partial (affine only), 1 error."""
    try:
        action = args.atlas_command
        if action == "register":
            rec = atlas.register_to_atlas(
                args.anat, args.mask, args.template, args.template_mask, labels=args.labels,
                functional=args.functional, engine=args.engine, stages=("A",) if args.affine_only else ("A", "B"),
                outdir=args.out, sources={"cli": "brkraw fmri atlas register"})
            print(Path(args.out) / atlas.QC_NAME)
            print("Dice %.4f (%s)" % (rec["qc"]["dice_mask"], "partial" if rec["partial"] else "complete"))
            for w in rec["warnings"]:
                logger.warning("%s", w)
                print("warning: %s" % w, file=sys.stderr)
            return 2 if rec["partial"] else 0
        if action == "apply":
            d = Path(args.transforms)
            qcj = d / atlas.QC_NAME
            if not qcj.exists():
                raise ValueError("no %s in %s: run 'atlas register' first" % (atlas.QC_NAME, d))
            rec = json.loads(qcj.read_text(encoding="utf-8"))
            engine = args.engine or rec["engine"]["name"]
            out = atlas.apply_to_atlas(args.inp, args.ref, [str(d / t) for t in rec["transforms"]],
                                       labels=args.labels, engine=engine)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            nib.save(out, args.out)
            print(args.out)
            return 0
        if action == "qc":
            rec = atlas.qc(args.out)
            print("Dice %.4f" % rec["qc"]["dice_mask"])
            return 0
        raise ValueError("choose an action: register, apply or qc")
    except (ValueError, OSError, ImportError, registration.RegistrationError, KeyError) as exc:
        logger.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 1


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
    reg = getattr(run, "registration", None)
    run = _Run(qdata, run.affine, run.tr, run.voxel_size, run.base, run.source)
    run.registration = reg
    mask = _mask(args, run.data)
    radius, radius_from = _quality.head_radius(args.radius, mask if args.mask else None,
                                               run.affine)
    known = {} if radius is None else {"radius_mm": radius}
    summary = qc.qc_summary(run.data, mask, None if radius is None else mot, fd_thr=args.fd_thr,
                            dvars_thr=args.dvars_thr, **known)
    if mot is not None:
        if radius is None:
            summary["fd_reason"] = "not computed: " + _quality.NO_RADIUS
            logger.warning("FD %s", summary["fd_reason"])
        else:
            summary["radius_from"] = radius_from
    summary["source"] = run.source
    extra: dict = {}
    _put(args, run, qc.tsnr(run.data, mask), "desc-tsnr", extra)
    _put(args, run, qc.temporal_mean(run.data), "desc-mean", extra)
    _put(args, run, qc.temporal_std(run.data), "desc-std", extra)
    _table(args, run, summary, "qc.json")
    if mot is not None:
        fd = None if radius is None else qc.framewise_displacement(mot, radius)
        dv = qc.dvars(run.data, mask)
        cols = ["tx", "ty", "tz", "rx", "ry", "rz"]
        table = []
        for i in range(mot.shape[0]):
            row = {c: float(mot[i, j]) for j, c in enumerate(cols)}
            row["framewise_displacement"] = None if fd is None else float(fd[i])
            row["dvars"] = float(dv[i]) if i < len(dv) else None
            table.append(row)
        _table(args, run, table, "motion.tsv")


# ---------------------------------------------------------------- distortion

def _scan_headers(loader, sid: int, reco_id: int) -> dict:
    scan = loader.get_scan(sid)
    return distortion.read_scan(scan.method, scan.recos[reco_id].visu_pars)


def _same_grid(one, two, names: tuple) -> None:
    """Both images (shape, affine) lie on one grid at one position, or the ValueError with both."""
    (shape_a, affine_a), (shape_b, affine_b) = one, two
    if shape_a[:3] != shape_b[:3]:
        raise ValueError("no reversed pair: the grid is %s voxels in %s and %s voxels in %s."
                         % (" x ".join(map(str, shape_a[:3])), names[0],
                            " x ".join(map(str, shape_b[:3])), names[1]))
    if not np.allclose(affine_a, affine_b, rtol=0.0, atol=1e-3):
        raise ValueError("no reversed pair: the position (affine) is %s in %s and %s in %s."
                         % (np.round(affine_a[:3], 3).tolist(), names[0],
                            np.round(affine_b[:3], 3).tolist(), names[1]))


def _result_files(args: argparse.Namespace, base: Path) -> list:
    ext = ".nii.gz" if args.compress else ".nii"
    return [outputs.result_path(base, name, label=args.label, ext=e)
            for name, e in (("corrected", ext), ("displacement", ext), ("distortion", ".json"))]


def _distort(args: argparse.Namespace) -> None:
    distortion.compiled()  # before anything is read
    if args.mask:
        raise ValueError("distortion takes no --mask: it finds the signal by itself")
    given = None if args.axis is None else distortion.AXES.index(args.axis)
    facts: dict = {"axis": given, "blips": None, "hz_per_voxel": None}
    if args.nifti:
        if args.path or args.scan_id:
            raise ValueError("--nifti cannot be combined with a dataset path or -s")
        if given is None:
            raise ValueError("give --axis i, j or k: a NIfTI file does not say which axis is the "
                             "phase axis.")
        base = outputs.planned_output_for_file(args.nifti, output=args.output, prefix=args.prefix)
        sources = (str(args.nifti), str(args.reversed))
        load = (lambda: nib.load(args.reversed), lambda: nib.load(args.nifti))
    else:
        if not args.path:
            raise ValueError("give a dataset path with -s, or --nifti FILE")
        if not args.scan_id or len(args.scan_id) != 1:
            raise ValueError("give one normal scan with -s")
        try:
            reversed_id = int(args.reversed)
        except ValueError:
            raise ValueError("--reversed takes a scan id with a dataset, got %r" % args.reversed) from None
        from brkraw.apps.loader import BrukerLoader

        loader = BrukerLoader(args.path)
        sid = args.scan_id[0]
        facts = distortion.check_pair(_scan_headers(loader, sid, args.reco_id),
                                      _scan_headers(loader, reversed_id, args.reco_id),
                                      (sid, reversed_id), given)
        base = _dataset_base(args, loader, sid)
        sources = tuple(f"{args.path}:scan-{i}:reco-{args.reco_id}" for i in (sid, reversed_id))
        load = (lambda: _dataset_image(loader, reversed_id, args.reco_id),
                lambda: _dataset_image(loader, sid, args.reco_id))
    files = _result_files(args, base)
    outputs._check_free(files, args.overwrite)  # all three, before the work

    img = load[0]()
    other = _physical(img, np.float32)
    other_grid = (img.shape, img.affine)
    img = load[1]()
    _same_grid((img.shape, img.affine), other_grid, tuple(sources))
    series = _physical(img, np.float32)
    affine, header = img.affine, img.header.copy()
    del img
    if args.tr and series.ndim == 4:
        header.set_zooms(tuple(header.get_zooms()[:3]) + (args.tr,))

    series = np.require(series, requirements=["C", "A"])
    start = time.perf_counter()
    found = distortion.correct(series, other, facts["axis"])
    seconds = time.perf_counter() - start
    del series

    for data, name in ((found.corrected, "corrected"), (found.field, "displacement")):
        print(outputs.write_map(data, affine, base, name, compress=args.compress,
                                overwrite=args.overwrite, label=args.label, header=header))
    record = {
        "inputs": {"normal": sources[0], "reversed": sources[1]},
        "axis": distortion.AXES[facts["axis"]],
        "axis_from": "headers" if given is None else "--axis",
        "direction": "the signal of the normal scan lies the displacement toward the higher index "
                     "of the axis, that of the reversed scan toward the lower index",
        "version": __version__,
        "settings": dict(found.settings, accelerator=distortion.compiled()[2],
                         interpolation="cubic convolution (Keys, a = -0.5) along the phase axis"),
        "measures": found.measures,
        "field_range_voxels": list(found.field_range),
        "threads": found.threads,
        "seconds": round(seconds, 3),
    }
    if facts["blips"] is not None:
        record["blip_gradients"] = facts["blips"]
    if facts.get("echo_spacing_ms") is not None:
        record["echo_spacing_ms"] = facts["echo_spacing_ms"]
        record["phase_lines"] = facts["phase_lines"]
    if facts["hz_per_voxel"] is not None:
        record["hz_per_voxel"] = facts["hz_per_voxel"]
    _table(args, _Run(None, affine, None, None, base, sources[0]), record, "distortion.json")
    m = found.measures
    print("correlation of the two means: %.4f before, %.4f after" % (m["correlation_before"],
                                                                     m["correlation_after"]))
    print("difference of the two means: %.4f before, %.4f after" % (m["difference_before"],
                                                                    m["difference_after"]))


def cmd_distortion(args: argparse.Namespace) -> int:
    """Correct an EPI series with its reversed blip scan. Exit 0 done, 2 error."""
    try:
        _distort(args)
    except (ValueError, FileExistsError, OSError, ImportError, MemoryError) as exc:
        logger.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
