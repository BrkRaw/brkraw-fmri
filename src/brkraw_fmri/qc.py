"""Quality control for 4D series: FD, DVARS, tSNR, spikes, GCOR, carpet.

Arrays: 4D data are (x, y, z, t); masks are 3D bool. Motion parameter
columns are tx, ty, tz (mm), rx, ry, rz (rad), FSL order.
"""
from __future__ import annotations

import numpy as np


def _mask(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return np.ones(data.shape[:3], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError("mask shape does not match the first three data axes")
    return mask


def framewise_displacement(params: np.ndarray, radius_mm: float = 5.0) -> np.ndarray:
    """Power framewise displacement, shape (t,); the first volume is 0.

    FD_t = sum |d translation| + radius_mm * sum |d rotation| (rotations in rad).
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    d = np.abs(np.diff(p, axis=0))
    d[:, 3:] *= radius_mm
    return np.concatenate([[0.0], d.sum(axis=1)])


def dvars(data: np.ndarray, mask: np.ndarray | None, standardized: bool = True) -> np.ndarray:
    """DVARS, shape (t,); the first volume is 0.

    Raw: root mean square over the mask of the volume-to-volume difference.
    Standardized: raw DVARS divided by its median over volumes 1..t-1, so a
    typical volume is 1.0 and spikes stand out.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]  # (n, t)
    diff = np.diff(ts, axis=1)
    raw = np.sqrt(np.mean(diff ** 2, axis=0)) if diff.shape[1] else np.zeros(0)
    if standardized and raw.size:
        med = np.median(raw)
        raw = raw / med if med > 0 else np.zeros_like(raw)
    return np.concatenate([[0.0], raw])


def temporal_mean(data: np.ndarray) -> np.ndarray:
    """Temporal mean map (x, y, z)."""
    return np.asarray(data, dtype=float).mean(axis=3)


def temporal_std(data: np.ndarray) -> np.ndarray:
    """Temporal standard deviation map (ddof=1)."""
    return np.asarray(data, dtype=float).std(axis=3, ddof=1)


def tsnr(data: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """tSNR map: temporal mean / temporal SD; 0 where SD is 0 or outside the mask."""
    m = temporal_mean(data)
    s = temporal_std(data)
    out = np.zeros_like(m)
    ok = s > 0
    out[ok] = m[ok] / s[ok]
    if mask is not None:
        out = np.where(_mask(np.asarray(data), mask), out, 0.0)
    return out


def spikes(fd: np.ndarray, dvars: np.ndarray, fd_thr: float = 0.5,
           dvars_thr: float = 1.5) -> np.ndarray:
    """Boolean (t,) flag: FD > fd_thr or DVARS > dvars_thr (strict)."""
    fd = np.asarray(fd, dtype=float)
    dv = np.asarray(dvars, dtype=float)
    if fd.shape != dv.shape:
        raise ValueError("fd and dvars must have the same length")
    return (fd > fd_thr) | (dv > dvars_thr)


def gcor(data: np.ndarray, mask: np.ndarray | None) -> float:
    """Global correlation: mean pairwise correlation of voxel time series.

    Equals the squared norm of the mean of the unit-norm, demeaned voxel
    series. Constant voxels are excluded.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]
    ts = ts - ts.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(ts, axis=1)
    ok = norm > 0
    if not ok.any():
        return 0.0
    u = ts[ok] / norm[ok, None]
    g = u.mean(axis=0)
    return float(g @ g)


def carpet(data: np.ndarray, mask: np.ndarray | None,
           order: np.ndarray | None = None) -> np.ndarray:
    """Carpet plot data (voxels x t), voxels in C order of the mask.

    `order` is an optional index array (into the masked voxels) that reorders rows.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]
    if order is not None:
        ts = ts[np.asarray(order, dtype=int)]
    return ts


def qc_summary(data: np.ndarray, mask: np.ndarray | None = None,
               params: np.ndarray | None = None, *, radius_mm: float = 5.0,
               fd_thr: float = 0.5, dvars_thr: float = 1.5) -> dict:
    """JSON-ready summary of one run."""
    data = np.asarray(data, dtype=float)
    mask = _mask(data, mask)
    dv = dvars(data, mask)
    t = tsnr(data, mask)
    out: dict = {
        "n_volumes": int(data.shape[3]),
        "n_voxels": int(mask.sum()),
        "tsnr_mean": float(t[mask].mean()) if mask.any() else 0.0,
        "tsnr_median": float(np.median(t[mask])) if mask.any() else 0.0,
        "dvars_mean": float(dv[1:].mean()) if dv.size > 1 else 0.0,
        "dvars_max": float(dv.max()),
        "gcor": gcor(data, mask),
    }
    fd = None
    if params is not None:
        fd = framewise_displacement(params, radius_mm)
        out["fd_mean"] = float(fd.mean())
        out["fd_max"] = float(fd.max())
        out["radius_mm"] = float(radius_mm)
    flags = spikes(fd if fd is not None else np.zeros_like(dv), dv, fd_thr, dvars_thr)
    out["n_spikes"] = int(flags.sum())
    out["spike_indices"] = [int(i) for i in np.flatnonzero(flags)]
    return out
