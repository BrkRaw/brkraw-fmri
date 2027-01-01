"""Registration engines shared by motion correction and atlas registration.

Engines (see ``docs/dev/registration.md``):

``numpy``  built-in rigid Gauss-Newton code of :mod:`brkraw_fmri.motion`, always available.
``sprep``  the sordino-prep ``sprep-allineate`` command line tool (rigid, affine), run as a subprocess.
``ants``   ``antsRegistration`` / ``antsApplyTransforms`` (rigid, affine, SyN), run as subprocesses.
``auto``   a selection rule: the best available engine for the requested transform class.

External tools are never imported or linked; argv lists are built and run without a shell.
Transforms are exchanged as ITK files (text ``.txt`` or the Matlab v4 ``.mat`` written by ANTs).
A matrix maps fixed (base) world points to moving (source) world points; text files hold it in
ITK's LPS world, the Python API in the NIfTI RAS world.

Motion convention (unchanged from :mod:`brkraw_fmri.motion`): ``tx ty tz rx ry rz`` in mm and
radians about the volume centre. For motion correction the images handed to a tool carry a
synthetic affine (``diag(voxel_size)`` with the origin at the volume centre), so the matrix a
tool returns is directly ``rigid_matrix(params)`` of the motion module.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import motion

__all__ = ["EngineInfo", "EngineUnavailable", "RegistrationError", "RegistrationResult", "Engine", "NumpyEngine",
           "SprepEngine", "AntsEngine", "detect_engines", "clear_detection_cache", "select_engine",
           "read_itk_transform", "write_itk_transform", "matrix_to_params", "params_to_matrix",
           "motion_correct", "ENGINE_NAMES"]

ENGINE_NAMES = ("numpy", "sprep", "ants")
_CAPS = {"numpy": ("rigid",), "sprep": ("rigid", "affine"), "ants": ("rigid", "affine", "syn")}
_EXES = {"sprep": "sprep-allineate", "ants": "antsRegistration"}
_AUTO_ORDER = {"rigid": ("sprep", "ants", "numpy"), "affine": ("sprep", "ants"), "syn": ("ants",)}
_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


class RegistrationError(RuntimeError):
    """A registration subprocess failed or produced no transform."""


class EngineUnavailable(RegistrationError):
    """The requested engine is absent or cannot do the requested transform class."""


@dataclass
class EngineInfo:
    name: str
    path: Optional[str]
    version: Optional[str]
    capabilities: tuple
    available: bool = True
    reason: str = ""

    def record(self) -> dict:
        return {"name": self.name, "version": self.version, "path": self.path}


@dataclass
class RegistrationResult:
    transforms: List[str]
    engine: EngineInfo
    commands: List[List[str]]
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- matrices and ITK files

def params_to_matrix(params) -> np.ndarray:
    """4x4 matrix of ``tx ty tz rx ry rz`` (same as :func:`brkraw_fmri.motion.rigid_matrix`)."""
    return motion.rigid_matrix(params)


def matrix_to_params(matrix, *, tol: float = 1e-3) -> np.ndarray:
    """Inverse of :func:`params_to_matrix` for a rigid 4x4 matrix; raises when not rigid."""
    M = np.asarray(matrix, dtype=float)
    if M.shape != (4, 4):
        raise ValueError("matrix must be 4x4")
    R = M[:3, :3]
    if np.abs(R @ R.T - np.eye(3)).max() > tol or abs(np.linalg.det(R) - 1.0) > tol:
        raise ValueError("matrix is not a rigid transform (scaling, shear or reflection present)")
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = np.arcsin(sy)
    if abs(sy) < 1.0 - 1e-9:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put the combined rotation in rz
        rx = 0.0
        rz = np.arctan2(-R[0, 1], R[1, 1])
    return np.array([M[0, 3], M[1, 3], M[2, 3], rx, ry, rz])


def write_itk_transform(path, matrix, *, lps: bool = True) -> str:
    """Write a 4x4 matrix (RAS world by default) as an ITK ``MatrixOffsetTransformBase`` text file."""
    M = np.asarray(matrix, dtype=float)
    if lps:
        M = _LPS @ M @ _LPS
    vals = " ".join(repr(float(v)) for v in list(M[:3, :3].ravel()) + list(M[:3, 3]))
    text = ("#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
            "Parameters: %s\nFixedParameters: 0 0 0\n" % vals)
    Path(path).write_text(text)
    return str(path)


_MAT_DTYPES = {0: "f8", 1: "f4", 2: "i4", 3: "i2", 4: "u2", 5: "u1"}


def _read_mat_v4(path) -> tuple:
    """Parameters and fixed parameters from a Matlab level 4 file as written by ITK.

    Handles both ``AffineTransform_double_3_3`` (type code 0) and ``..._float_3_3`` (type code 10)
    matrices, in either byte order.
    """
    raw = Path(path).read_bytes()
    pos, found = 0, {}
    while pos + 20 <= len(raw):
        endian = "<"
        typ = struct.unpack("<i", raw[pos:pos + 4])[0]
        if typ < 0 or typ > 5055 or typ % 10 > 5:  # not plausible little endian: try big endian
            endian = ">"
            typ = struct.unpack(">i", raw[pos:pos + 4])[0]
        mrows, ncols, imagf, namlen = struct.unpack(endian + "4i", raw[pos + 4:pos + 20])
        pos += 20
        name = raw[pos:pos + namlen].split(b"\0")[0].decode("ascii", "replace")
        pos += namlen
        mcode, ocode, pcode, tcode = typ // 1000, (typ // 100) % 10, (typ // 10) % 10, typ % 10
        if (mcode > 1 or ocode != 0 or tcode != 0 or pcode not in _MAT_DTYPES or imagf != 0
                or mrows < 0 or ncols < 0 or namlen < 1):
            raise ValueError("unsupported ITK .mat content in %s (type code %d)" % (path, typ))
        if mcode == 1:
            endian = ">" if endian == "<" else "<"
        dt = np.dtype(endian + _MAT_DTYPES[pcode])
        n = mrows * ncols
        if pos + dt.itemsize * n > len(raw):
            raise ValueError("truncated ITK .mat file %s" % path)
        found[name] = np.frombuffer(raw[pos:pos + dt.itemsize * n], dtype=dt).astype(float)
        pos += dt.itemsize * n
    params = [v for k, v in found.items() if k != "fixed" and v.size == 12]
    if len(params) != 1:
        raise ValueError("cannot find the transform parameters in %s" % path)
    return params[0], found.get("fixed", np.zeros(3))


def _convert_mat(path) -> Optional[Path]:
    """Convert a binary ITK transform to text with ANTs' ConvertTransformFile when it is available."""
    exe = shutil.which("ConvertTransformFile")
    if exe is None:
        ants = shutil.which("antsRegistration")
        if ants:
            cand = Path(ants).resolve().parent / "ConvertTransformFile"
            exe = str(cand) if cand.exists() else None
    if exe is None:
        return None
    out = Path(tempfile.mkdtemp(prefix="brkraw-itk-")) / "t.txt"
    try:
        r = subprocess.run([exe, "3", str(path), str(out)], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return out if r.returncode == 0 and out.exists() else None


def read_itk_transform(path, *, lps: bool = True) -> np.ndarray:
    """Read a 3D ITK affine/rigid transform file (``.txt`` or ``.mat``) as a 4x4 matrix (RAS by default).

    The fixed (centre) parameters are folded into the translation. Only matrix-offset 3D
    transforms with 12 parameters are understood; anything else raises ``ValueError``.
    """
    p = Path(path)
    converted = _convert_mat(p) if p.suffix.lower() == ".mat" else None
    if converted is not None:
        try:
            return read_itk_transform(converted, lps=lps)
        except ValueError:
            pass
        finally:
            shutil.rmtree(converted.parent, ignore_errors=True)
    if p.suffix.lower() == ".mat":
        par, fixed = _read_mat_v4(p)
    else:
        par = fixed = None
        for line in p.read_text().splitlines():
            if line.startswith("Parameters:"):
                par = np.array(line.split(":", 1)[1].split(), dtype=float)
            elif line.startswith("FixedParameters:"):
                fixed = np.array(line.split(":", 1)[1].split(), dtype=float)
        if par is None:
            raise ValueError("no Parameters line in %s" % path)
        if fixed is None:
            fixed = np.zeros(3)
    if par.size != 12 or fixed.size != 3:
        raise ValueError("%s: expected a 3D affine transform (12 parameters), got %d" % (path, par.size))
    A, t = par[:9].reshape(3, 3), par[9:]
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = t + fixed - A @ fixed
    return _LPS @ M @ _LPS if lps else M


# --------------------------------------------------------------------------- image helpers

def _nib():
    import nibabel as nib
    return nib


def _as_path(img, tmpdir: str, name: str) -> str:
    """A file path for an image given as a path or a nibabel image (written into ``tmpdir``)."""
    if isinstance(img, (str, os.PathLike)):
        return str(img)
    p = os.path.join(tmpdir, name)
    _nib().save(img, p)
    return p


def _load(img):
    return img if not isinstance(img, (str, os.PathLike)) else _nib().load(str(img))


def _centred_affine(shape, voxel_size) -> np.ndarray:
    """Affine with ``diag(voxel_size)`` and the origin at the volume centre (motion frame)."""
    vox = np.asarray(voxel_size, dtype=float)
    A = np.diag(list(vox) + [1.0])
    A[:3, 3] = -(np.asarray(shape[:3], dtype=float) - 1) / 2.0 * vox
    return A


def _tail(text: str, n: int = 12) -> str:
    return "\n".join((text or "").strip().splitlines()[-n:])


def _run(argv: List[str], commands: list, *, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """Run ``argv`` without a shell; record it; raise ``RegistrationError`` with the output tail on failure."""
    commands.append(list(argv))
    try:
        cp = subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RegistrationError("could not run %s: %s" % (argv[0], exc)) from exc
    if cp.returncode != 0:
        raise RegistrationError("%s exited with status %d\ncommand: %s\nstderr tail:\n%s\nstdout tail:\n%s"
                                % (argv[0], cp.returncode, " ".join(str(a) for a in argv),
                                   _tail(cp.stderr), _tail(cp.stdout)))
    return cp


# --------------------------------------------------------------------------- engines

class Engine:
    """Base class: ``info``, ``register``, ``apply`` and ``commands`` (argv of every subprocess call)."""

    def __init__(self, info: EngineInfo, selection: Optional[dict] = None):
        self.info = info
        self.commands: List[List[str]] = []
        self.selection = selection or {"requested": info.name, "reason": "explicit"}

    def record(self) -> dict:
        return {"engine": self.info.record(), "selection": self.selection, "commands": [list(c) for c in self.commands]}

    def _check_kind(self, kind: str) -> None:
        if kind not in self.info.capabilities:
            raise EngineUnavailable("engine %s cannot do %r registration (capabilities: %s)"
                                    % (self.info.name, kind, ", ".join(self.info.capabilities)))

    def register(self, fixed, moving, *, kind="rigid", fixed_mask=None, moving_mask=None, init=None,
                 params=None, outdir=None, prefix="reg_") -> RegistrationResult:
        raise NotImplementedError

    def apply(self, image, reference, transforms, *, interp="linear", invert=False):
        raise NotImplementedError


class NumpyEngine(Engine):
    """Rigid registration by :mod:`brkraw_fmri.motion` (images must share shape and affine)."""

    def register(self, fixed, moving, *, kind="rigid", fixed_mask=None, moving_mask=None, init=None,
                 params=None, outdir=None, prefix="reg_") -> RegistrationResult:
        self._check_kind(kind)
        fx, mv = _load(fixed), _load(moving)
        if fx.shape != mv.shape or not np.allclose(fx.affine, mv.affine, atol=1e-4):
            raise RegistrationError("numpy engine needs fixed and moving on the same grid")
        if init is not None:
            raise EngineUnavailable("numpy engine does not take an initial transform")
        zooms = np.sqrt((fx.affine[:3, :3] ** 2).sum(axis=0))
        mask = None if fixed_mask is None else np.asanyarray(_load(fixed_mask).dataobj) > 0
        opts = dict(params or {})
        ref = np.asarray(fx.dataobj, dtype=float)
        mov = np.asarray(mv.dataobj, dtype=float)
        data = np.stack([ref, mov], axis=3)
        # realign() registers every volume to a reference; use volume 0 as the reference.
        _, p = motion.realign(data, voxel_size=zooms, reference=0, mask=mask, **{
            k: v for k, v in opts.items() if k in ("levels", "max_iter", "tol")})
        W = _motion_to_world(p[1], fx.shape, fx.affine)
        outdir = Path(outdir or tempfile.mkdtemp(prefix="brkraw-reg-"))
        outdir.mkdir(parents=True, exist_ok=True)
        path = write_itk_transform(outdir / ("%s0GenericAffine.txt" % prefix), W)
        return RegistrationResult([path], self.info, [], {"params": [float(v) for v in p[1]]})

    def apply(self, image, reference, transforms, *, interp="linear", invert=False):
        if interp not in ("linear", "nearest"):
            raise EngineUnavailable("numpy engine supports interp 'linear' and 'nearest' only")
        if len(transforms) != 1:
            raise EngineUnavailable("numpy engine applies a single rigid transform")
        img, ref = _load(image), _load(reference)
        if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=1e-4):
            raise EngineUnavailable("numpy engine resamples on the image grid only (image and reference differ)")
        W = read_itk_transform(transforms[0])
        if invert:
            W = np.linalg.inv(W)
        p = matrix_to_params(_world_to_motion(W, img.shape, img.affine))
        zooms = np.sqrt((img.affine[:3, :3] ** 2).sum(axis=0))
        order = 0 if interp == "nearest" else 1
        arr = np.asarray(img.dataobj, dtype=float)
        if arr.ndim == 3:
            out = motion.apply_rigid(arr, p, zooms, order=order)
        else:
            out = np.stack([motion.apply_rigid(arr[..., t], p, zooms, order=order)
                            for t in range(arr.shape[3])], axis=3)
        return _nib().Nifti1Image(out.astype(np.float32), img.affine)


def _frame(shape, affine) -> np.ndarray:
    """Matrix taking motion-frame points (centred mm, array axes) to world points of ``affine``."""
    shape = np.asarray(shape[:3], dtype=float)
    A = np.asarray(affine, dtype=float)
    zooms = np.sqrt((A[:3, :3] ** 2).sum(axis=0))
    S = A[:3, :3] @ np.diag(1.0 / zooms)
    centre_world = A[:3, :3] @ ((shape - 1) / 2.0) + A[:3, 3]
    F = np.eye(4)
    F[:3, :3] = S
    F[:3, 3] = centre_world
    return F


def _motion_to_world(params, shape, affine) -> np.ndarray:
    F = _frame(shape, affine)
    return F @ params_to_matrix(params) @ np.linalg.inv(F)


def _world_to_motion(W, shape, affine) -> np.ndarray:
    F = _frame(shape, affine)
    return np.linalg.inv(F) @ W @ F


class SprepEngine(Engine):
    """``sprep-allineate`` subprocess wrapper (rigid and affine)."""

    def _exe(self) -> str:
        return self.info.path

    def register(self, fixed, moving, *, kind="rigid", fixed_mask=None, moving_mask=None, init=None,
                 params=None, outdir=None, prefix="reg_") -> RegistrationResult:
        self._check_kind(kind)
        if init is not None:
            raise EngineUnavailable("sprep engine does not take an initial transform; use its centre-of-mass start")
        opts = dict(params or {})
        outdir = Path(outdir or tempfile.mkdtemp(prefix="brkraw-reg-"))
        outdir.mkdir(parents=True, exist_ok=True)
        js = outdir / ("%s0GenericAffine.json" % prefix)
        with tempfile.TemporaryDirectory(prefix="brkraw-sprep-") as tmp:
            fp, mp = _as_path(fixed, tmp, "fixed.nii.gz"), _as_path(moving, tmp, "moving.nii.gz")
            cost = opts.get("cost", "ls")
            argv = [self._exe(), "--base", fp, "--source", mp, "--cost", str(cost),
                    "--dof", "6" if kind == "rigid" else "12", "--levels", str(opts.get("levels", 3)),
                    "--matrix", str(js)]
            if fixed_mask is not None:
                argv += ["--weight", _as_path(fixed_mask, tmp, "fixed_mask.nii.gz")]
            if moving_mask is not None:
                argv += ["--source-mask", _as_path(moving_mask, tmp, "moving_mask.nii.gz")]
            if "starts" in opts:
                argv += ["--starts", str(opts["starts"])]
            if "max_iter" in opts:
                argv += ["--max-iter", str(opts["max_iter"])]
            ncmd = len(self.commands)
            _run(argv, self.commands)
        txt = js.with_suffix(".txt")
        if not txt.exists():
            raise RegistrationError("%s wrote no ITK transform file %s\ncommand: %s"
                                    % (argv[0], txt, " ".join(self.commands[ncmd])))
        return RegistrationResult([str(txt)], self.info, [list(argv)], {"cost": cost, "json": str(js)})

    def apply(self, image, reference, transforms, *, interp="linear", invert=False):
        if len(transforms) != 1:
            raise EngineUnavailable("sprep engine applies a single linear transform")
        if interp not in ("linear", "nearest", "cubic"):
            raise EngineUnavailable("sprep engine interp must be linear, nearest or cubic")
        with tempfile.TemporaryDirectory(prefix="brkraw-sprep-") as tmp:
            out = os.path.join(tmp, "out.nii.gz")
            argv = [self._exe(), "--apply", "--base", _as_path(reference, tmp, "ref.nii.gz"),
                    "--source", _as_path(image, tmp, "in.nii.gz"), "--matrix", str(transforms[0]),
                    "--interp", interp, "--out", out]
            if invert:
                argv.insert(2, "--invert")
            _run(argv, self.commands)
            if not os.path.exists(out):
                raise RegistrationError("%s wrote no output image" % argv[0])
            img = _nib().load(out)
            return _nib().Nifti1Image(np.asanyarray(img.dataobj), img.affine)


class AntsEngine(Engine):
    """``antsRegistration`` / ``antsApplyTransforms`` subprocess wrapper."""

    def _apply_exe(self) -> str:
        sib = Path(self.info.path).with_name("antsApplyTransforms")
        return str(sib) if sib.exists() else (shutil.which("antsApplyTransforms") or str(sib))

    @staticmethod
    def build_argv(exe, fixed, moving, kind, prefix, *, fixed_mask=None, moving_mask=None, init=None,
                   params=None) -> List[str]:
        """Command line of one registration (motion style MeanSquares, or MI plus mask term, per ``params``)."""
        o = dict(params or {})
        metric = str(o.get("metric", "MeanSquares"))
        if metric.lower() == "mi":
            m = ["-m", "MI[%s,%s,1,32,Regular,0.25]" % (fixed, moving)]
        else:
            m = ["-m", "MeanSquares[%s,%s,1,32]" % (fixed, moving)]
        if o.get("mask_metric") and fixed_mask is not None and moving_mask is not None:
            m += ["-m", "MeanSquares[%s,%s,1,32]" % (fixed_mask, moving_mask)]
        argv = [exe, "-d", "3", "--float", "1", "--output", "[%s,%swarped.nii.gz]" % (prefix, prefix),
                "-r", ("[%s,%s,1]" % (fixed, moving)) if init is None else str(init)]
        if fixed_mask is not None or moving_mask is not None:
            argv += ["-x", "[%s,%s]" % (fixed_mask or "NULL", moving_mask or "NULL")]
        conv = "[%s,1e-6,10]" % o.get("iterations", "100x50x25")
        shrink = o.get("shrink", "4x2x1")
        smooth = o.get("smoothing", "2x1x0vox")
        lin = (conv, shrink, smooth)
        if o.get("linear_iterations"):
            lin = ("[%s,1e-6,10]" % o["linear_iterations"], o.get("linear_shrink", shrink),
                   o.get("linear_smoothing", smooth))
        stages = {"rigid": ["Rigid[0.1]"], "affine": ["Rigid[0.1]", "Affine[0.1]"],
                  "syn": ["Rigid[0.1]", "Affine[0.1]", "SyN[0.1,3,0]"]}[kind]
        for st in stages:
            c, f, sm = (conv, shrink, smooth) if st.startswith("SyN") else lin
            argv += ["-t", st] + m + ["-c", c, "-f", str(f), "-s", str(sm)]
        return argv

    def register(self, fixed, moving, *, kind="rigid", fixed_mask=None, moving_mask=None, init=None,
                 params=None, outdir=None, prefix="reg_") -> RegistrationResult:
        self._check_kind(kind)
        outdir = Path(outdir or tempfile.mkdtemp(prefix="brkraw-reg-"))
        outdir.mkdir(parents=True, exist_ok=True)
        pre = str(outdir / prefix)
        with tempfile.TemporaryDirectory(prefix="brkraw-ants-") as tmp:
            argv = self.build_argv(
                self.info.path, _as_path(fixed, tmp, "fixed.nii.gz"), _as_path(moving, tmp, "moving.nii.gz"), kind,
                pre, fixed_mask=None if fixed_mask is None else _as_path(fixed_mask, tmp, "fixed_mask.nii.gz"),
                moving_mask=None if moving_mask is None else _as_path(moving_mask, tmp, "moving_mask.nii.gz"),
                init=init, params=params)
            ncmd = len(self.commands)
            _run(argv, self.commands)
        lin = [p for p in (outdir / (prefix + "0GenericAffine.mat"), outdir / (prefix + "0GenericAffine.txt"))
               if p.exists()]
        if not lin:
            raise RegistrationError("%s wrote no linear transform %s0GenericAffine.mat\ncommand: %s"
                                    % (argv[0], pre, " ".join(self.commands[ncmd])))
        transforms = [str(lin[0])]
        if kind == "syn":
            warp = outdir / (prefix + "1Warp.nii.gz")
            if not warp.exists():
                raise RegistrationError("%s wrote no warp field %s" % (argv[0], warp))
            transforms = [str(warp)] + transforms  # ITK order: last added first
        return RegistrationResult(transforms, self.info, [list(argv)])

    def apply(self, image, reference, transforms, *, interp="linear", invert=False):
        name = {"linear": "Linear", "nearest": "NearestNeighbor", "cubic": "BSpline"}.get(interp)
        if name is None:
            raise EngineUnavailable("ants engine interp must be linear, nearest or cubic")
        if invert and any(str(t).endswith(".nii.gz") for t in transforms):
            raise EngineUnavailable("inverting a warp needs its InverseWarp file; pass that instead")
        with tempfile.TemporaryDirectory(prefix="brkraw-ants-") as tmp:
            out = os.path.join(tmp, "out.nii.gz")
            argv = [self._apply_exe(), "-d", "3", "-i", _as_path(image, tmp, "in.nii.gz"),
                    "-r", _as_path(reference, tmp, "ref.nii.gz"), "-o", out, "-n", name]
            for t in transforms:
                argv += ["-t", "[%s,1]" % t if invert else str(t)]
            _run(argv, self.commands)
            if not os.path.exists(out):
                raise RegistrationError("%s wrote no output image" % argv[0])
            img = _nib().load(out)
            return _nib().Nifti1Image(np.asanyarray(img.dataobj), img.affine)


# --------------------------------------------------------------------------- detection and selection

_CACHE: Dict[Any, Dict[str, EngineInfo]] = {}


def clear_detection_cache() -> None:
    _CACHE.clear()


def _config_section(config) -> dict:
    """``fmri.registration`` of a config dict (brkraw config when ``config`` is None)."""
    if config is None:
        try:
            from brkraw.core import config as config_core
            config = config_core.resolve_config(root=None) or {}
        except Exception:  # config not readable: fall back to PATH only
            config = {}
    sec = config.get("fmri") if isinstance(config, Mapping) else None
    sec = sec.get("registration") if isinstance(sec, Mapping) else None
    return dict(sec) if isinstance(sec, Mapping) else {}


def _candidates(name: str, setting) -> List[str]:
    exe = _EXES[name]
    out = []
    if isinstance(setting, str) and setting.strip():
        p = Path(setting.strip()).expanduser()
        out.append(str(p / exe) if p.is_dir() else str(p))
    return out


def _probe(name: str, setting) -> EngineInfo:
    exe = _EXES[name]
    cands = _candidates(name, setting)
    if cands:
        path, where = cands[0], "config key fmri.registration.%s" % name
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            return EngineInfo(name, path, None, (), False, "%s points to %s, which is not an executable file"
                              % (where, path))
    else:
        path = shutil.which(exe)
        if path is None:
            return EngineInfo(name, None, None, (), False,
                              "%s not found on PATH (%s); set fmri.registration.%s"
                              % (exe, os.environ.get("PATH", ""), name))
    try:
        cp = subprocess.run([path, "--version"], shell=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return EngineInfo(name, path, None, (), False, "%s does not run: %s" % (path, exc))
    text = (cp.stdout + "\n" + cp.stderr).strip()
    if cp.returncode != 0 or not text:
        return EngineInfo(name, path, None, (), False,
                          "%s --version failed (status %d): %s" % (path, cp.returncode, _tail(text, 3)))
    m = re.search(r"\d+(?:\.\d+)+\S*", text)
    version = m.group(0) if m else text.splitlines()[0].strip()
    return EngineInfo(name, path, version, _CAPS[name], True, "")


def detect_engines(config: Optional[Mapping] = None, *, refresh: bool = False) -> Dict[str, EngineInfo]:
    """All engines with availability, version and capabilities (cached per process and configuration)."""
    sec = _config_section(config)
    key = (sec.get("sprep"), sec.get("ants"), os.environ.get("PATH"))
    if refresh or key not in _CACHE:
        found = {"numpy": EngineInfo("numpy", None, "builtin", _CAPS["numpy"], True, "")}
        for name in ("sprep", "ants"):
            found[name] = _probe(name, sec.get(name))
        _CACHE[key] = found
    return dict(_CACHE[key])


def _unavailable_message(name: str, info: EngineInfo, need: str) -> str:
    if not info.available:
        return ("engine %s is not available: %s (config key fmri.registration.%s, PATH searched: %s)"
                % (name, info.reason, name, os.environ.get("PATH", "")))
    return "engine %s cannot do %r registration (capabilities: %s)" % (name, need, ", ".join(info.capabilities))


def select_engine(name: str = "auto", need: str = "rigid", config: Optional[Mapping] = None) -> Engine:
    """The engine to use; raises :class:`EngineUnavailable` with a clear message."""
    if need not in _AUTO_ORDER:
        raise ValueError("need must be rigid, affine or syn")
    if name != "auto" and name not in ENGINE_NAMES:
        raise ValueError("engine must be auto, %s" % ", ".join(ENGINE_NAMES))
    found = detect_engines(config)
    if name == "auto":
        for cand in _AUTO_ORDER[need]:
            info = found[cand]
            if info.available and need in info.capabilities:
                reason = "auto: first available engine for %s (%s)" % (need, " > ".join(_AUTO_ORDER[need]))
                return _make(info, {"requested": "auto", "reason": reason})
        raise EngineUnavailable("no engine available for %r registration (tried: %s)"
                                % (need, ", ".join(_AUTO_ORDER[need])))
    info = found[name]
    if not info.available or need not in info.capabilities:
        raise EngineUnavailable(_unavailable_message(name, info, need))
    return _make(info, {"requested": name, "reason": "explicit"})


def _make(info: EngineInfo, selection: dict) -> Engine:
    return {"numpy": NumpyEngine, "sprep": SprepEngine, "ants": AntsEngine}[info.name](info, selection)


# --------------------------------------------------------------------------- motion correction

def motion_correct(data, *, voxel_size, engine: str = "numpy", mask=None, progress=None, cancel=None,
                   config: Optional[Mapping] = None, save_transforms=None):
    """Rigid-body realign a 4D series through the selected engine.

    Returns ``(realigned, params, record)``; ``params`` is (t, 6) as in :mod:`brkraw_fmri.motion`, so
    ``motion.tsv`` and the confound code are unchanged. ``record`` holds the engine, its version,
    the selection and the exact command lines (empty for numpy) for sidecars and QC json.
    ``save_transforms`` (a directory) writes one ITK rigid file per volume.
    """
    eng = select_engine(engine, "rigid", config)
    if isinstance(eng, NumpyEngine):
        # no float64 copy here: realign converts one volume at a time
        out, params = motion.realign(data, voxel_size=voxel_size, mask=mask, progress=progress, cancel=cancel)
    else:
        out, params = _external_motion(eng, np.asarray(data, dtype=float), voxel_size, mask, progress, cancel)
    if save_transforms is not None:
        d = Path(save_transforms)
        d.mkdir(parents=True, exist_ok=True)
        for t in range(params.shape[0]):
            write_itk_transform(d / ("vol%04d_0GenericAffine.txt" % t), params_to_matrix(params[t]))
    return out, params, eng.record()


def _external_motion(eng: Engine, data, voxel_size, mask, progress, cancel):
    from . import _tick

    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    nib = _nib()
    vox = np.asarray(voxel_size, dtype=float)
    if vox.shape != (3,):
        raise ValueError("voxel_size must have 3 values")
    nt = data.shape[3]
    aff = _centred_affine(data.shape, vox)
    ref = data.mean(axis=3)
    params = np.zeros((nt, 6))
    npass = 2 if nt > 1 else 1  # pass 2 re-registers to the mean of the pass-1 realigned series
    with tempfile.TemporaryDirectory(prefix="brkraw-mc-") as tmp:
        maskp = None
        if mask is not None:
            maskp = os.path.join(tmp, "mask.nii.gz")
            nib.save(nib.Nifti1Image(np.asarray(mask).astype(np.uint8), aff), maskp)
        for ipass in range(npass):
            if ipass:
                ref = np.mean([motion.apply_rigid(data[..., t], params[t], vox) for t in range(nt)], axis=0)
            refp = os.path.join(tmp, "mean%d.nii.gz" % ipass)
            nib.save(nib.Nifti1Image(ref.astype(np.float32), aff), refp)
            for t in range(nt):
                _tick(progress, cancel, "realign", 0.9 * (ipass * nt + t) / (npass * nt))
                volp = os.path.join(tmp, "vol.nii.gz")
                nib.save(nib.Nifti1Image(data[..., t].astype(np.float32), aff), volp)
                res = eng.register(refp, volp, kind="rigid", fixed_mask=maskp,
                                   outdir=os.path.join(tmp, "p%dt%04d" % (ipass, t)), prefix="mc_")
                try:
                    params[t] = matrix_to_params(read_itk_transform(res.transforms[0]))
                except ValueError as exc:
                    raise RegistrationError("engine %s returned an unusable transform for volume %d: %s"
                                            % (eng.info.name, t, exc)) from exc
    out = np.empty_like(data)
    for t in range(nt):
        _tick(progress, cancel, "realign", 0.9 + 0.1 * t / nt)
        out[..., t] = motion.apply_rigid(data[..., t], params[t], vox)
    return out, params
