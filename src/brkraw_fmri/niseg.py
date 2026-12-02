"""Brain mask with niseg, run as a subprocess (niseg is never imported here).

A separate Python that has niseg installed is called as
``<python> -m niseg predict --model <model> --device <cpu|gpu> -o <mask> <3D image>``.
The model is not shipped and has no default. Only subprocess, nibabel and numpy are used.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import Cancelled, clusters

__all__ = ["DEVICES", "DISABLED_MSG", "build_command", "find_python", "mask_qc", "qc_line", "resample_nearest",
           "resolve_model", "run", "settings"]

DEVICES = ("cpu", "gpu")
DISABLED_MSG = "set fmri.niseg.python and fmri.niseg.model in the brkraw config (or the fields here)"
_TAIL_LINES = 8


def settings(cfg: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """``fmri.niseg.{python,model,device,home}`` of a brkraw config dict (device defaults to cpu)."""
    sec = (cfg or {}).get("fmri") if isinstance(cfg, Mapping) else None
    sec = sec.get("niseg") if isinstance(sec, Mapping) else None
    sec = sec if isinstance(sec, Mapping) else {}

    def text(key: str) -> str:
        val = sec.get(key)
        return val.strip() if isinstance(val, str) else ""

    return {"python": text("python"), "model": text("model"), "device": text("device") or "cpu",
            "home": text("home")}


def find_python(cfg: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The interpreter set in ``fmri.niseg.python`` of the config, or None when it is empty."""
    py = settings(cfg)["python"]
    return os.path.expanduser(py) if py else None


def build_command(python: Any, model: Any, device: str, image: Any, out: Any) -> List[str]:
    """The niseg command line (a list; no shell)."""
    if device not in DEVICES:
        raise ValueError("device: got %r, expected cpu or gpu" % (device,))
    return [str(python), "-m", "niseg", "predict", "--model", str(model), "--device", str(device),
            "-o", str(out), str(image)]


def resolve_model(model: Any) -> str:
    """A model that exists as a path is a run folder; a path-like name that does not exist fails;
    anything else is a model id."""
    text = str(model or "").strip()
    if not text:
        raise ValueError("model: got none, expected a model id or a run folder")
    path = os.path.expanduser(text)
    if os.path.exists(path):
        return path
    if text.startswith(("/", "./", "../", "~")):
        raise ValueError("model path not found: %s" % text)
    return text


def _tail(path: Path, n: int = _TAIL_LINES) -> str:
    try:
        lines = path.read_text(errors="replace").strip().splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def _kill(proc: "subprocess.Popen[Any]") -> None:
    proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - a killed process ends
        pass


def _versions(python: str) -> Dict[str, Optional[str]]:
    from . import __version__

    ver: Optional[str] = None
    try:
        res = subprocess.run(
            [python, "-c", "import importlib.metadata as m; print(m.version('niseg'))"],
            capture_output=True, text=True, timeout=30, check=False)
        if res.returncode == 0 and res.stdout.strip():
            ver = res.stdout.strip().splitlines()[-1]
    except (OSError, subprocess.SubprocessError):
        ver = None
    return {"niseg": ver, "brkraw_fmri": __version__}


def run(image3d: np.ndarray, affine: Any, *, python: Any, model: Any, device: str = "cpu", workdir: Any, home: Any = "",
        timeout: Optional[float] = None, cancel: Any = None,
        progress: Optional[Callable[[str, float], None]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Write ``image3d`` as NIfTI in ``workdir``, run niseg, read the mask back.

    Returns (bool mask on the input grid, record with command, versions and seconds).
    Errors are ValueError; a set ``cancel`` event kills the process and raises Cancelled.
    """
    import nibabel as nib

    arr = np.asarray(image3d)
    if arr.ndim != 3:
        raise ValueError("image: got %dD, expected a 3D image" % arr.ndim)
    py = os.path.expanduser(str(python or "").strip())
    if not py:
        raise ValueError(DISABLED_MSG)
    if not (os.path.isfile(py) and os.access(py, os.X_OK)):
        raise ValueError("niseg interpreter not found: %s" % py)
    mdl = resolve_model(model)
    work = Path(str(workdir))
    work.mkdir(parents=True, exist_ok=True)
    src, dst = work / "niseg_input.nii.gz", work / "niseg_mask.nii.gz"
    log_out, log_err = work / "niseg_stdout.txt", work / "niseg_stderr.txt"
    if dst.exists():
        dst.unlink()
    cmd = build_command(py, mdl, device, src, dst)
    if progress is not None:
        progress("writing image", 0.05)
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype=np.float32), np.asarray(affine, dtype=float)), str(src))
    if cancel is not None and cancel.is_set():
        raise Cancelled("niseg")
    env = dict(os.environ)
    home_dir = os.path.expanduser(str(home or "").strip())
    if home_dir:
        env["NISEG_HOME"] = home_dir
    t0 = time.monotonic()
    if progress is not None:
        progress("niseg running", 0.1)
    with open(log_out, "wb") as fo, open(log_err, "wb") as fe:
        try:
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, env=env)
        except OSError as exc:
            raise ValueError("niseg interpreter not found: %s (%s)" % (py, exc))
        try:
            while True:
                try:
                    proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if cancel is not None and cancel.is_set():
                    _kill(proc)
                    raise Cancelled("niseg")
                if timeout is not None and time.monotonic() - t0 > float(timeout):
                    _kill(proc)
                    raise ValueError("niseg timed out after %g s" % float(timeout))
        except BaseException:
            if proc.poll() is None:
                _kill(proc)
            raise
    seconds = time.monotonic() - t0
    if proc.returncode != 0:
        raise ValueError("niseg failed (exit %d): %s" % (proc.returncode, _tail(log_err) or "no output"))
    if not dst.is_file():
        raise ValueError("niseg wrote no mask: expected %s; %s" % (dst, _tail(log_err) or "no output"))
    if progress is not None:
        progress("reading mask", 0.9)
    img = nib.load(str(dst))
    data = np.asarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.shape != arr.shape:
        raise ValueError("niseg mask: got shape %s, expected %s" % (tuple(data.shape), tuple(arr.shape)))
    mask = np.asarray(data) > 0
    record = {"command": cmd, "versions": _versions(py), "seconds": round(seconds, 3), "model": mdl,
              "device": device}
    return mask, record


def resample_nearest(mask: np.ndarray, src_affine: Any, dst_shape: Sequence[int], dst_affine: Any) -> np.ndarray:
    """Nearest-neighbour resampling of a 3D bool mask from its grid to another through the affines."""
    m = np.asarray(mask).astype(bool)
    shape = tuple(int(s) for s in dst_shape[:3])
    ii, jj, kk = np.meshgrid(*[np.arange(s, dtype=float) for s in shape], indexing="ij")
    ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    world = np.asarray(dst_affine, dtype=float) @ ijk
    src = np.rint(np.linalg.inv(np.asarray(src_affine, dtype=float)) @ world)[:3].astype(np.int64)
    ok = np.ones(src.shape[1], dtype=bool)
    for ax in range(3):
        ok &= (src[ax] >= 0) & (src[ax] < m.shape[ax])
    out = np.zeros(src.shape[1], dtype=bool)
    out[ok] = m[src[0][ok], src[1][ok], src[2][ok]]
    return out.reshape(shape)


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
