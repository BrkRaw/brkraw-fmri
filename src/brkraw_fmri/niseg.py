"""Brain mask with the niseg Python API (optional dependency; imported lazily, never at module load).

niseg runs in the same environment: ``niseg.models.store`` lists and resolves models, and
``niseg.engine.predict`` loads a predictor and applies it to a nibabel image built in memory.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import Cancelled, clusters

__all__ = ["DEVICES", "DISABLED_MSG", "available", "device_support", "mask_qc", "models", "needs_torch", "predict",
           "qc_line", "resample_nearest", "resample_image_nearest", "grids_differ", "grid_text", "settings", "torch_available"]

DEVICES = ("cpu", "gpu")
DISABLED_MSG = 'niseg is not installed: pip install "brkraw-fmri[niseg]" (or install niseg in this environment)'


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
            progress: Optional[Callable[[str, float], None]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Brain mask of a 3D image through the niseg API.

    Returns (bool mask on the input grid, record with model, device, versions and seconds). Errors are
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
    img = nib.Nifti1Image(np.asarray(arr, dtype=np.float32), np.asarray(affine, dtype=float))
    try:
        out = engine.run_predictor(predictor, img)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("niseg failed: %s" % exc)
    step("reading mask", 0.9)
    data = np.asarray(out)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.shape != arr.shape:
        raise ValueError("niseg mask: got shape %s, expected %s" % (tuple(data.shape), tuple(arr.shape)))
    record = {"model": str(getattr(resolved, "ref", ref)), "device": device, "versions": _versions(),
              "seconds": round(time.monotonic() - t0, 3)}
    return data > 0, record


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


def resample_image_nearest(image: np.ndarray, src_affine: Any, dst_shape: Sequence[int],
                           dst_affine: Any) -> np.ndarray:
    """Nearest-neighbour resampling of a 3D image (float32) onto another grid; voxels outside the source are 0."""
    return _resample(np.asarray(image, dtype=np.float32), src_affine, dst_shape, dst_affine)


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
