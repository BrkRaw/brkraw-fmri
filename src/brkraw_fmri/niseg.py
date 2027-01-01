"""Brain mask with the niseg Python API (optional dependency; imported lazily, never at module load).

niseg runs in the same environment: ``niseg.models.store`` lists and resolves models, and
``niseg.engine.predict`` loads a predictor and applies it to a nibabel image built in memory.
"""
from __future__ import annotations

import os
import time
from importlib.machinery import SourceFileLoader
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import Cancelled, clusters, resample

__all__ = ["DEVICES", "DISABLED_MSG", "available", "device_problem", "device_support", "find_model", "mask_qc",
           "models", "needs_torch", "predict",
           "qc_line", "resample_nearest", "grids_differ", "grid_text", "settings", "torch_available",
           "trained_grid"]

DEVICES = ("cpu", "gpu")
DISABLED_MSG = 'niseg is not installed: install it in the viewer (Plugin manager) or with "pip install niseg"'

#: The grid a model was trained on: run id -> (voxel axes, edge of the cube in mm for a mouse, where that is from).
#: niseg sees voxels only and stretches every image to VOXELS along each axis, so this belongs to the model: older
#: models get worse on it. A model that is not here gets every image as it lies.
TRAINED_ON: Dict[str, Tuple[str, float, str]] = {
    "20261027T161020_0092": ("LAS", 25.6, "SORDINO images of mice, 160 x 160 x 160 voxels of 0.16 mm"),
}
VOXELS = 96
SCALE = {"rat": 1.5}  # the cube of a species in cubes of a mouse


def trained_grid(model: Any) -> Optional[Tuple[str, float, str]]:
    """The entry of :data:`TRAINED_ON` of a model reference (``plugin/run id`` or a path), None without one."""
    parts = str(model or "").replace("\\", "/").split("/")
    return next((TRAINED_ON[p] for p in parts if p in TRAINED_ON), None)


def _cube(axes: str, edge: float, center: np.ndarray) -> np.ndarray:
    """Affine of a cube of VOXELS^3 around ``center``, its voxel axes along ``axes`` of the world."""
    out = np.eye(4)
    out[:3, :3] = 0.0
    for column, name in enumerate(axes):
        row = next(r for r, pair in enumerate(("LR", "PA", "IS")) if name in pair)
        out[row, column] = (edge / VOXELS) * (1.0 if name in "RAS" else -1.0)
    out[:3, 3] = center - out[:3, :3] @ np.full(3, (VOXELS - 1) / 2.0)
    return out


def _center(shape: Sequence[int], affine: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """World position (mm) of the middle of a grid, or of the center of a mask on it."""
    at = (np.asarray(shape, dtype=float) - 1) / 2.0 if mask is None else np.argwhere(mask).mean(axis=0)
    return affine[:3, :3] @ at + affine[:3, 3]


def _main_part(mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """(largest part connected by faces with its holes filled, the fraction of the mask that part is)."""
    if not mask.any():
        return mask, 0.0
    labels, _ = clusters.connected_components(mask, 6)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    part = labels == int(np.argmax(sizes))
    box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(part))
    around, _ = clusters.connected_components(~np.pad(part[box], 1), 6)
    out = np.zeros(mask.shape, dtype=bool)
    out[box] = (around != around[0, 0, 0])[1:-1, 1:-1, 1:-1]  # all that the outside does not reach
    return out, float(sizes.max()) / float(mask.sum())


def settings(cfg: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """``fmri.niseg.{model,device}`` of a brkraw config dict (device defaults to cpu; model may be empty)."""
    sec = (cfg or {}).get("fmri") if isinstance(cfg, Mapping) else None
    sec = sec.get("niseg") if isinstance(sec, Mapping) else None
    sec = sec if isinstance(sec, Mapping) else {}

    def text(key: str) -> str:
        val = sec.get(key)
        return val.strip() if isinstance(val, str) else ""

    return {"model": text("model"), "device": text("device") or "cpu"}


def available() -> Tuple[bool, str]:
    """(True, "") when niseg imports, else (False, why)."""
    try:
        import niseg  # noqa: F401
        # Uninstalling a companion leaves its already imported modules in sys.modules.
        loader = getattr(niseg, "__loader__", None)
        if isinstance(loader, SourceFileLoader) and not os.path.isfile(loader.path):
            return False, DISABLED_MSG
        import niseg.engine.predict  # noqa: F401
        import niseg.models.store  # noqa: F401
    except ImportError:
        return False, DISABLED_MSG
    except Exception as exc:  # noqa: BLE001 - any other import failure also means unavailable
        return False, "niseg cannot be imported: %s" % exc
    return True, ""


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def needs_torch(plugin: str) -> bool:
    """The builtin smallunet3d predictor needs torch."""
    return str(plugin).startswith("smallunet")


def device_support() -> Tuple[bool, str]:
    """(gpu usable, note): torch reports CUDA or MPS."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False, "gpu unavailable: torch is not installed"
    try:
        if torch.cuda.is_available():
            return True, ""
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return True, ""
    except Exception:  # noqa: BLE001
        pass
    return False, "gpu unavailable: torch reports no CUDA or MPS device"


def models() -> List[Tuple[str, str, str, str]]:
    """Installed models as (ref, plugin, created, alias), from ``niseg.models.store.list_runs``."""
    from niseg.models import store

    out: List[Tuple[str, str, str, str]] = []
    for run in store.list_runs():
        ref = getattr(run, "ref", None) or "%s/%s" % (run.plugin, run.run_id)
        out.append((str(ref), str(run.plugin), str(getattr(run, "created_at", "") or ""),
                    str(getattr(run, "alias", "") or "")))
    return out


def device_problem(device: str) -> str:
    """Why ``device`` cannot be used, "" when it can; asked before a model is loaded. It can import torch."""
    ok, why = device_support() if device == "gpu" else (True, "")
    return "" if ok else why


def find_model(found: Sequence[Tuple[str, str, str, str]], name: str) -> str:
    """The reference of the installed model that ``name`` (a reference, a run id or an alias) means,
    "" when it is none of ``found`` (of :func:`models`)."""
    name = str(name or "").strip()
    return next((ref for ref, _plugin, _created, alias in found
                 if name and name in (ref, alias, ref.split("/")[-1])), "")


def _versions() -> Dict[str, Optional[str]]:
    from . import __version__

    ver: Optional[str] = None
    try:
        import importlib.metadata as md

        ver = md.version("niseg")
    except Exception:  # noqa: BLE001
        ver = None
    return {"niseg": ver, "brkraw_fmri": __version__}


def predict(image3d: np.ndarray, affine: Any, *, model: Any, device: str = "cpu", cancel: Any = None,
            progress: Optional[Callable[[str, float], None]] = None,
            species: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
    """Brain mask of a 3D image through the niseg API.

    A model of :data:`TRAINED_ON` gets the image on the grid of its training images: a cube around the middle of
    the image, then once more around the brain found. The cube has the size for a mouse, 1.5 times that for the
    ``species`` "rat"; any other or no species counts as a mouse. Any other model gets the image as it is given.

    ``affine`` (voxel to mm) must be the true one, in the axes of the subject: x to the right, y to the front, z up
    (RAS+, brkraw's "subject_ras"). The voxels may lie in any order, right-handed or left-handed. Left and right
    matter little for a brain mask, which is nearly symmetric; up and front do: with a wrong one the model sees
    the head upside down or back to front.

    Returns (bool mask on the input grid, record with model, device, versions and seconds; for a model of
    :data:`TRAINED_ON` also ``grid``, with its axes and size, and ``kept part``, the fraction of the predicted
    voxels that are in the largest connected part, the one that is kept). Errors are
    ValueError; niseg cannot be interrupted inside a prediction, so a set ``cancel`` event is honoured
    between the steps and raises Cancelled.
    """
    arr = np.asarray(image3d)
    if arr.ndim != 3:
        raise ValueError("image: got %dD, expected a 3D image" % arr.ndim)
    if device not in DEVICES:
        raise ValueError("device: got %r, expected cpu or gpu" % (device,))
    ref = str(model or "").strip()
    if not ref:
        raise ValueError("model: got none, expected an installed niseg model")
    ok, why = available()
    if not ok:
        raise ValueError(why)
    import nibabel as nib
    from niseg.engine import predict as engine
    from niseg.models import store

    def step(text: str, frac: float) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("niseg")
        if progress is not None:
            progress(text, frac)

    step("resolving model", 0.05)
    try:
        resolved = store.resolve_model_ref(ref)
    except Exception as exc:  # noqa: BLE001 - ModelNotFound and friends
        raise ValueError("niseg model %s: %s" % (ref, exc))
    t0 = time.monotonic()
    step("loading model", 0.15)
    try:
        predictor = engine.load_predictor(resolved, device)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("niseg could not load %s on %s: %s" % (ref, device, exc))
    step("niseg running", 0.5)

    def run(volume: np.ndarray, grid: np.ndarray) -> np.ndarray:
        try:
            out = engine.run_predictor(predictor, nib.Nifti1Image(volume, grid))
        except Exception as exc:  # noqa: BLE001
            raise ValueError("niseg failed: %s" % exc)
        data = np.asarray(out)
        if data.ndim == 4 and data.shape[3] == 1:
            data = data[..., 0]
        if data.shape != volume.shape:
            raise ValueError("niseg mask: got shape %s, expected %s" % (tuple(data.shape), tuple(volume.shape)))
        return data > 0

    image, given = np.asarray(arr, dtype=np.float32), np.asarray(affine, dtype=float)
    name = str(getattr(resolved, "ref", ref))
    trained, more = trained_grid(name), {}
    if trained is None:
        mask = run(image, given)
    else:
        animal = str(species or "").strip().lower()
        axes, edge = trained[0], trained[1] * SCALE.get(animal, 1.0)
        shape = (VOXELS,) * 3

        def on_cube(center: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
            cube = _cube(axes, edge, center)
            found = run(resample.sample(image, given, shape, cube, fill=0.0).data, cube)
            return (cube,) + _main_part(found)

        cube, part, kept = on_cube(_center(arr.shape, given))
        if part.any():
            step("niseg running again, around the brain", 0.7)
            cube, part, kept = on_cube(_center(shape, cube, part))
        mask = resample.sample(part.astype(np.float32), cube, arr.shape, given, fill=0.0).data >= 0.5
        more = {"grid": {"axes": axes, "size_mm": round(edge, 3), "voxels": VOXELS,
                         "species": animal if animal in SCALE else "mouse", "source": trained[2]},
                "kept part": round(kept, 4)}
    step("reading mask", 0.9)
    record = {"model": name, "device": device, "versions": _versions(),
              "seconds": round(time.monotonic() - t0, 3)}
    return mask, dict(record, **more)


def _resample(vol: np.ndarray, src_affine: Any, dst_shape: Sequence[int], dst_affine: Any) -> np.ndarray:
    m = np.asarray(vol)
    shape = tuple(int(s) for s in dst_shape[:3])
    ii, jj, kk = np.meshgrid(*[np.arange(s, dtype=float) for s in shape], indexing="ij")
    ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    world = np.asarray(dst_affine, dtype=float) @ ijk
    src = np.rint(np.linalg.inv(np.asarray(src_affine, dtype=float)) @ world)[:3].astype(np.int64)
    ok = np.ones(src.shape[1], dtype=bool)
    for ax in range(3):
        ok &= (src[ax] >= 0) & (src[ax] < m.shape[ax])
    out = np.zeros(src.shape[1], dtype=m.dtype)
    out[ok] = m[src[0][ok], src[1][ok], src[2][ok]]
    return out.reshape(shape)


def resample_nearest(mask: np.ndarray, src_affine: Any, dst_shape: Sequence[int], dst_affine: Any) -> np.ndarray:
    """Nearest-neighbour resampling of a 3D bool mask from its grid to another through the affines."""
    return _resample(np.asarray(mask).astype(bool), src_affine, dst_shape, dst_affine)


def grids_differ(shape_a: Sequence[int], affine_a: Any, shape_b: Sequence[int], affine_b: Any,
                 tol: float = 1e-4) -> bool:
    """True when two grids differ in shape[:3] or in affine beyond ``tol``."""
    if tuple(int(v) for v in shape_a[:3]) != tuple(int(v) for v in shape_b[:3]):
        return True
    a, b = np.asarray(affine_a, dtype=float), np.asarray(affine_b, dtype=float)
    return a.shape != b.shape or bool(np.abs(a - b).max() > tol)


def grid_text(shape: Sequence[int], affine: Any) -> str:
    """``8x8x4 @ 2x2x3 mm`` for a grid."""
    vox = np.sqrt((np.asarray(affine, dtype=float)[:3, :3] ** 2).sum(axis=0))
    return "%s @ %s mm" % ("x".join(str(int(v)) for v in shape[:3]), "x".join("%.3g" % v for v in vox))


def mask_qc(mask: np.ndarray, voxel_size: Sequence[float]) -> Dict[str, Any]:
    """Label-free mask metrics: volume (mm3), number of connected components, largest component fraction."""
    m = np.asarray(mask).astype(bool)
    n_vox = int(m.sum())
    vol = float(n_vox) * float(np.prod(np.asarray(voxel_size, dtype=float)))
    if n_vox == 0:
        return {"volume_mm3": 0.0, "n_components": 0, "largest_fraction": 0.0, "n_voxels": 0}
    labels, n = clusters.connected_components(m, 26)
    sizes = np.bincount(np.asarray(labels).ravel())[1:]
    return {"volume_mm3": vol, "n_components": int(n), "largest_fraction": float(sizes.max()) / n_vox,
            "n_voxels": n_vox}


def qc_line(qc: Mapping[str, Any]) -> str:
    return "mask QC: volume %.1f mm3, %d components, largest %.1f%%" % (
        qc["volume_mm3"], qc["n_components"], 100.0 * qc["largest_fraction"])
