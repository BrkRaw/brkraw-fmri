"""General linear model for fMRI: HRF, design matrix, OLS/AR(1) fit, contrasts."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .stats import f_sf, norm_isf, t_sf, t_to_z

__all__ = [
    "GLMResult", "spm_hrf", "hrf_derivatives", "cosine_drift", "design_matrix",
    "fit_glm", "t_contrast", "f_contrast", "fit_glm_4d", "contrast_maps",
]


def _gamma_pdf(t: np.ndarray, shape: float) -> np.ndarray:
    out = np.zeros_like(t, dtype=float)
    pos = t > 0
    out[pos] = np.exp((shape - 1.0) * np.log(t[pos]) - t[pos] - math.lgamma(shape))
    return out


def _hrf_raw(tr: float, oversampling: int, time_length: float, onset: float,
             delay: float = 6.0, undershoot: float = 16.0, dispersion: float = 1.0,
             u_dispersion: float = 1.0, ratio: float = 1.0 / 6.0) -> np.ndarray:
    dt = tr / oversampling
    t = np.arange(0.0, time_length, dt) - onset
    peak = _gamma_pdf(t / dispersion, delay / dispersion) / dispersion
    under = _gamma_pdf(t / u_dispersion, undershoot / u_dispersion) / u_dispersion
    return peak - ratio * under


def spm_hrf(tr: float, oversampling: int = 16, time_length: float = 32.0,
            onset: float = 0.0) -> np.ndarray:
    """SPM canonical double-gamma HRF sampled every ``tr / oversampling`` s; sums to 1."""
    h = _hrf_raw(tr, oversampling, time_length, onset)
    return h / h.sum()


def hrf_derivatives(tr: float, oversampling: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Time and dispersion derivatives of the SPM HRF on the oversampled grid."""
    dt = tr / oversampling
    h = _hrf_raw(tr, oversampling, 32.0, 0.0)
    h_shift = _hrf_raw(tr, oversampling, 32.0, 0.1)
    time_d = (h - h_shift) / 0.1
    h_disp = _hrf_raw(tr, oversampling, 32.0, 0.0, dispersion=1.01)
    disp_d = (h - h_disp) / 0.01
    scale = h.sum()
    return time_d / scale, disp_d / scale


def cosine_drift(frame_times: Sequence[float], cutoff: float) -> np.ndarray:
    """Discrete cosine drift basis (n_frames, k) for a high-pass ``cutoff`` in Hz."""
    ft = np.asarray(frame_times, dtype=float)
    n = ft.size
    if n < 2 or cutoff <= 0:
        return np.zeros((n, 0))
    tr = float(np.median(np.diff(ft)))
    order = min(n - 1, int(math.floor(2.0 * n * cutoff * tr)))
    if order < 2:
        return np.zeros((n, 0))
    idx = np.arange(n)
    cols = [math.sqrt(2.0 / n) * np.cos(math.pi * (idx + 0.5) * k / n) for k in range(1, order)]
    return np.stack(cols, axis=1)


def _event_rows(events: Any) -> list[tuple[float, float, str]]:
    rows = []
    for r in events:
        if isinstance(r, dict):
            rows.append((float(r["onset"]), float(r.get("duration", 0.0)),
                         str(r.get("trial_type", "task"))))
        else:
            rows.append((float(r[0]), float(r[1]), str(r[2])))
    return rows


def design_matrix(frame_times: Sequence[float], events: Any, *, hrf_model: str = "spm",
                  drift_cutoff: float = 1.0 / 128.0, derivatives: Sequence[str] = (),
                  confounds: Optional[np.ndarray] = None,
                  confound_names: Optional[Sequence[str]] = None
                  ) -> tuple[np.ndarray, list[str]]:
    """Build the design matrix: conditions (HRF-convolved), confounds, drift, constant.

    ``derivatives`` may contain "time" and/or "dispersion". Returns (X, column names).
    """
    if hrf_model != "spm":
        raise ValueError("only hrf_model='spm' is supported")
    ft = np.asarray(frame_times, dtype=float)
    n = ft.size
    tr = float(np.median(np.diff(ft)))
    os_ = 16
    dt = tr / os_
    grid = np.arange(ft[0], ft[-1] + tr + 32.0, dt)
    kernels = [("", spm_hrf(tr, os_))]
    tder, dder = hrf_derivatives(tr, os_)
    for d in derivatives:
        if d == "time":
            kernels.append(("_derivative", tder))
        elif d == "dispersion":
            kernels.append(("_dispersion", dder))
        else:
            raise ValueError(f"unknown derivative {d!r}")
    rows = _event_rows(events)
    conds = sorted({r[2] for r in rows})
    cols: list[np.ndarray] = []
    names: list[str] = []
    for c in conds:
        box = np.zeros(grid.size)
        for onset, dur, tt in rows:
            if tt != c:
                continue
            i0 = int(round((onset - ft[0]) / dt))
            i1 = max(i0 + 1, int(round((onset + dur - ft[0]) / dt)))
            box[max(i0, 0):max(i1, 0)] = 1.0
        for suffix, k in kernels:
            conv = np.convolve(box, k)[: grid.size]
            cols.append(np.interp(ft, grid, conv))
            names.append(c + suffix)
    if confounds is not None:
        cf = np.asarray(confounds, dtype=float)
        if cf.ndim == 1:
            cf = cf[:, None]
        if cf.shape[0] != n:
            raise ValueError("confounds must have one row per frame")
        for j in range(cf.shape[1]):
            cols.append(cf[:, j])
            names.append(confound_names[j] if confound_names is not None else f"confound{j + 1}")
    drift = cosine_drift(ft, drift_cutoff)
    for j in range(drift.shape[1]):
        cols.append(drift[:, j])
        names.append(f"drift{j + 1}")
    cols.append(np.ones(n))
    names.append("constant")
    return np.stack(cols, axis=1), names


@dataclass
class GLMResult:
    """Fitted GLM: beta (p, n), residuals (t, n), sigma2 (n,), dof, XtX_inv, ar1_rho."""
    beta: np.ndarray
    residuals: np.ndarray
    sigma2: np.ndarray
    dof: float
    XtX_inv: np.ndarray  # (p, p), or (n, p, p) when AR(1) whitening was used
    ar1_rho: Optional[np.ndarray] = None


def _ols(Y: np.ndarray, X: np.ndarray):
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    return beta, Y - X @ beta, xtx_inv


def _whiten(A: np.ndarray, rho: float) -> np.ndarray:
    out = np.empty_like(A)
    out[0] = math.sqrt(1.0 - rho * rho) * A[0]
    out[1:] = A[1:] - rho * A[:-1]
    return out


def fit_glm(Y: np.ndarray, X: np.ndarray, *, ar1: bool = False) -> GLMResult:
    """Fit Y (t, n) = X beta by OLS, optionally with AR(1) prewhitening."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    X = np.asarray(X, dtype=float)
    t, n = Y.shape
    dof = float(t - np.linalg.matrix_rank(X))
    beta, res, xtx_inv = _ols(Y, X)
    if not ar1:
        sigma2 = (res ** 2).sum(axis=0) / dof
        return GLMResult(beta, res, sigma2, dof, xtx_inv, None)
    num = (res[1:] * res[:-1]).sum(axis=0)
    den = (res ** 2).sum(axis=0)
    rho = np.clip(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), -0.99, 0.99)
    binned = np.round(rho * 100.0) / 100.0
    beta = np.zeros((X.shape[1], n))
    res = np.zeros((t, n))
    xinv = np.zeros((n, X.shape[1], X.shape[1]))
    for r in np.unique(binned):
        sel = np.where(binned == r)[0]
        Xw = _whiten(X, float(r))
        Yw = _whiten(Y[:, sel], float(r))
        b, e, xi = _ols(Yw, Xw)
        beta[:, sel] = b
        res[:, sel] = e
        xinv[sel] = xi
    sigma2 = (res ** 2).sum(axis=0) / dof
    return GLMResult(beta, res, sigma2, dof, xinv, binned)


def _quad(result: GLMResult, c: np.ndarray) -> np.ndarray:
    """c' XtX_inv c per voxel for a contrast row c (p,)."""
    if result.XtX_inv.ndim == 2:
        return np.full(result.beta.shape[1], float(c @ result.XtX_inv @ c))
    return np.einsum("p,npq,q->n", c, result.XtX_inv, c)


def t_contrast(result: GLMResult, c: Sequence[float]) -> dict:
    """t contrast: dict(effect, se, t, p, z, dof); p is one-sided (upper tail)."""
    c = np.asarray(c, dtype=float).ravel()
    effect = c @ result.beta
    se = np.sqrt(result.sigma2 * _quad(result, c))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, effect / np.where(se > 0, se, 1.0), 0.0)
    p = np.asarray(t_sf(t, result.dof))
    z = np.asarray(t_to_z(t, result.dof))
    return {"effect": effect, "se": se, "t": t, "p": p, "z": z, "dof": result.dof}


def f_contrast(result: GLMResult, C: np.ndarray) -> dict:
    """F contrast over the rows of C (q, p): dict(F, p, z, dof1, dof2)."""
    C = np.atleast_2d(np.asarray(C, dtype=float))
    q = C.shape[0]
    n = result.beta.shape[1]
    cb = C @ result.beta  # (q, n)
    F = np.zeros(n)
    for v in range(n):
        xi = result.XtX_inv if result.XtX_inv.ndim == 2 else result.XtX_inv[v]
        m = np.linalg.pinv(C @ xi @ C.T)
        s2 = result.sigma2[v]
        F[v] = (cb[:, v] @ m @ cb[:, v]) / (q * s2) if s2 > 0 else 0.0
    p = np.asarray(f_sf(F, q, result.dof))
    z = np.asarray(norm_isf(p))
    return {"F": F, "p": p, "z": z, "dof1": q, "dof2": result.dof}


def fit_glm_4d(data: np.ndarray, mask: np.ndarray, X: np.ndarray, *, ar1: bool = False) -> GLMResult:
    """Fit the GLM to the masked voxels of 4D data (x, y, z, t); columns follow C-order of mask."""
    mask = np.asarray(mask, dtype=bool)
    Y = np.asarray(data, dtype=float)[mask].T  # (t, n)
    return fit_glm(Y, X, ar1=ar1)


def contrast_maps(result: GLMResult, mask: np.ndarray, c: np.ndarray) -> dict:
    """3D maps for a contrast: a 1D ``c`` gives beta/se/t/z/p; a 2D ``c`` gives F/z/p."""
    mask = np.asarray(mask, dtype=bool)
    c = np.asarray(c, dtype=float)
    if c.ndim == 1 or c.shape[0] == 1:
        r = t_contrast(result, c.ravel())
        keys = {"beta": "effect", "se": "se", "t": "t", "z": "z", "p": "p"}
        fill = {"p": 1.0}
    else:
        r = f_contrast(result, c)
        keys = {"F": "F", "z": "z", "p": "p"}
        fill = {"p": 1.0}
    out = {}
    for name, key in keys.items():
        vol = np.full(mask.shape, fill.get(name, 0.0))
        vol[mask] = r[key]
        out[name] = vol
    return out
