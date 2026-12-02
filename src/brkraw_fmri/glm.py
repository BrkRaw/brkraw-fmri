"""General linear model for fMRI: HRF, design matrix, OLS/AR(1) fit, contrasts."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .stats import f_sf, norm_isf, t_sf, t_to_z

__all__ = [
    "GLMResult", "spm_hrf", "hrf_derivatives", "cosine_drift", "design_matrix",
    "fit_glm", "t_contrast", "f_contrast", "fit_glm_4d", "contrast_maps",
    "hrf", "describe_hrf", "describe_model", "fitted", "condition_fit", "result_maps", "MAP_KINDS",
]

MAP_KINDS = ("beta", "se", "t", "F", "z", "p", "-log10p")
MODEL_MAPS = ("model:r2", "model:residual_sd")
_CANON = dict(peak=6.0, undershoot=16.0, ratio=1.0 / 6.0, dispersion=1.0, u_dispersion=1.0)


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


def hrf(tr: float, *, peak: float = 6.0, undershoot: float = 16.0, ratio: float = 1.0 / 6.0,
        dispersion: float = 1.0, u_dispersion: float = 1.0, length: float = 32.0,
        oversampling: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Double-gamma HRF (peak and undershoot in s); returns (t, h) with h summing to 1."""
    h = _hrf_raw(tr, oversampling, length, 0.0, delay=peak, undershoot=undershoot,
                 dispersion=dispersion, u_dispersion=u_dispersion, ratio=ratio)
    t = np.arange(h.size) * (tr / oversampling)
    return t, h / h.sum()


def describe_hrf(*, peak: float = 6.0, undershoot: float = 16.0, ratio: float = 1.0 / 6.0,
                 dispersion: float = 1.0, u_dispersion: float = 1.0, length: float = 32.0,
                 oversampling: int = 16) -> str:
    """One line naming the HRF and its parameters."""
    tol = 1e-3
    canon = (abs(peak - 6.0) <= tol and abs(undershoot - 16.0) <= tol
             and abs(ratio - 1.0 / 6.0) <= tol and abs(dispersion - 1.0) <= tol
             and abs(u_dispersion - 1.0) <= tol)
    r = "1/6" if abs(ratio - 1.0 / 6.0) <= tol else f"{ratio:g}"
    line = f"double-gamma HRF: peak {peak:g} s, undershoot {undershoot:g} s, ratio {r}"
    if dispersion != 1.0 or u_dispersion != 1.0:
        line += f", dispersion {dispersion:g}/{u_dispersion:g}"
    return line + (" (SPM canonical)" if canon else " (custom)")


def _kernel_params(hrf_params: Optional[dict]) -> dict:
    allowed = {"peak", "undershoot", "ratio", "dispersion", "u_dispersion", "length", "oversampling"}
    kw = dict(hrf_params or {})
    bad = set(kw) - allowed
    if bad:
        raise ValueError(f"unknown hrf parameter(s) {sorted(bad)}")
    return kw


def hrf_derivatives(tr: float, oversampling: int = 16,
                    hrf_params: Optional[dict] = None) -> tuple[np.ndarray, np.ndarray]:
    """Time and dispersion derivatives of the HRF (SPM canonical by default)."""
    kw = _kernel_params(hrf_params)
    oversampling = int(kw.get("oversampling", oversampling))
    length = float(kw.get("length", 32.0))
    base = dict(delay=kw.get("peak", 6.0), undershoot=kw.get("undershoot", 16.0),
                ratio=kw.get("ratio", 1.0 / 6.0), u_dispersion=kw.get("u_dispersion", 1.0))
    disp = kw.get("dispersion", 1.0)
    h = _hrf_raw(tr, oversampling, length, 0.0, dispersion=disp, **base)
    h_shift = _hrf_raw(tr, oversampling, length, 0.1, dispersion=disp, **base)
    time_d = (h - h_shift) / 0.1
    h_disp = _hrf_raw(tr, oversampling, length, 0.0, dispersion=disp * 1.01, **base)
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
                  confound_names: Optional[Sequence[str]] = None,
                  hrf_params: Optional[dict] = None
                  ) -> tuple[np.ndarray, list[str]]:
    """Build the design matrix: conditions (HRF-convolved), confounds, drift, constant.

    ``derivatives`` may contain "time" and/or "dispersion". ``hrf_params`` are the keyword
    arguments of :func:`hrf`; ``hrf_model="none"`` uses an unconvolved boxcar. Returns (X, names).
    """
    if hrf_model not in ("spm", "none"):
        raise ValueError("hrf_model must be 'spm' or 'none'")
    if hrf_model == "none" and derivatives:
        raise ValueError("derivatives need an HRF")
    ft = np.asarray(frame_times, dtype=float)
    n = ft.size
    tr = float(np.median(np.diff(ft)))
    kw = _kernel_params(hrf_params)
    os_ = int(kw.get("oversampling", 16))
    dt = tr / os_
    grid = np.arange(ft[0], ft[-1] + tr + float(kw.get("length", 32.0)), dt)
    if hrf_model == "none":
        kernels = [("", np.ones(1))]
        tder = dder = None
    else:
        kernels = [("", hrf(tr, **{**kw, "oversampling": os_})[1])]
        tder, dder = hrf_derivatives(tr, os_, kw)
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
    X: Optional[np.ndarray] = None
    names: Optional[list] = None
    sst: Optional[np.ndarray] = None  # centred total sum of squares per voxel (raw space)
    ssr: Optional[np.ndarray] = None  # residual sum of squares per voxel (raw space)


def _ols(Y: np.ndarray, X: np.ndarray):
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    return beta, Y - X @ beta, xtx_inv


def _whiten(A: np.ndarray, rho: float) -> np.ndarray:
    out = np.empty_like(A)
    out[0] = math.sqrt(1.0 - rho * rho) * A[0]
    out[1:] = A[1:] - rho * A[:-1]
    return out


def fit_glm(Y: np.ndarray, X: np.ndarray, *, ar1: bool = False, names: Optional[Sequence[str]] = None,
            progress: Any = None, cancel: Any = None) -> GLMResult:
    """Fit Y (t, n) = X beta by OLS, optionally with AR(1) prewhitening."""
    from . import _tick

    _tick(progress, cancel, "glm", 0.0)
    r = _fit(Y, X, ar1, progress, cancel)
    r.names = None if names is None else list(names)
    _tick(progress, cancel, "glm", 1.0)
    return r


def _fit(Y, X, ar1, progress, cancel) -> GLMResult:
    from . import _tick

    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    X = np.asarray(X, dtype=float)
    t, n = Y.shape
    dof = float(t - np.linalg.matrix_rank(X))
    beta, res, xtx_inv = _ols(Y, X)
    sst = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    if not ar1:
        sigma2 = (res ** 2).sum(axis=0) / dof
        return GLMResult(beta, res, sigma2, dof, xtx_inv, None, X, None, sst, (res ** 2).sum(axis=0))
    num = (res[1:] * res[:-1]).sum(axis=0)
    den = (res ** 2).sum(axis=0)
    rho = np.clip(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), -0.99, 0.99)
    binned = np.round(rho * 100.0) / 100.0
    beta = np.zeros((X.shape[1], n))
    res = np.zeros((t, n))
    xinv = np.zeros((n, X.shape[1], X.shape[1]))
    bins = np.unique(binned)
    for i_bin, r in enumerate(bins):
        _tick(progress, cancel, "glm", 0.1 + 0.9 * i_bin / max(len(bins), 1))
        sel = np.where(binned == r)[0]
        Xw = _whiten(X, float(r))
        Yw = _whiten(Y[:, sel], float(r))
        b, e, xi = _ols(Yw, Xw)
        beta[:, sel] = b
        res[:, sel] = e
        xinv[sel] = xi
    sigma2 = (res ** 2).sum(axis=0) / dof
    ssr = ((Y - X @ beta) ** 2).sum(axis=0)
    return GLMResult(beta, res, sigma2, dof, xinv, binned, X, None, sst, ssr)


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


def fit_glm_4d(data: np.ndarray, mask: np.ndarray, X: np.ndarray, *, ar1: bool = False,
               names: Optional[Sequence[str]] = None, progress: Any = None,
               cancel: Any = None) -> GLMResult:
    """Fit the GLM to the masked voxels of 4D data (x, y, z, t); columns follow C-order of mask."""
    mask = np.asarray(mask, dtype=bool)
    Y = np.asarray(data, dtype=float)[mask].T  # (t, n)
    return fit_glm(Y, X, ar1=ar1, names=names, progress=progress, cancel=cancel)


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


def describe_model(names: Sequence[str], *, hrf_params: Optional[dict] = None, hrf_model: str = "spm",
                   drift_cutoff: Optional[float] = 1.0 / 128.0, ar1: bool = False,
                   derivatives: Sequence[str] = (),
                   confound_names: Optional[Sequence[str]] = None) -> list:
    """Plain-language lines describing every regressor and the model options."""
    names = list(names)
    conf = set(confound_names or ())
    lines = []
    if hrf_model == "none":
        lines.append("block regressor (boxcar), no HRF convolution")
    else:
        lines.append(describe_hrf(**_kernel_params(hrf_params)))
    if derivatives:
        lines.append("HRF derivatives: " + ", ".join(derivatives))
    for n in names:
        if n == "constant":
            kind = "constant"
        elif re.fullmatch(r"drift\d+", n):
            kind = "drift cosine"
        elif n in conf:
            kind = "confound"
        elif n.endswith("_derivative") and n[: -len("_derivative")] in names:
            kind = "derivative (time) of " + n[: -len("_derivative")]
        elif n.endswith("_dispersion") and n[: -len("_dispersion")] in names:
            kind = "derivative (dispersion) of " + n[: -len("_dispersion")]
        elif hrf_model == "none":
            kind = "condition (boxcar)"
        else:
            kind = "condition convolved with HRF"
        lines.append(f"{n}: {kind}")
    if drift_cutoff:
        lines.append(f"drift: cosine high-pass, cutoff {1.0 / drift_cutoff:g} s")
    else:
        lines.append("drift: off")
    lines.append("AR(1) prewhitening: " + ("on" if ar1 else "off"))
    return lines


def _column_fit(result: GLMResult, cols: Optional[Sequence[int]], ts, voxel):
    if result.X is None:
        raise ValueError("result has no design matrix")
    if ts is not None:
        beta = fit_glm(np.asarray(ts, dtype=float), result.X, ar1=result.ar1_rho is not None).beta[:, 0]
    elif voxel is not None:
        beta = result.beta[:, int(voxel)]
    else:
        beta = result.beta
    X = result.X
    if cols is not None:
        X, beta = X[:, list(cols)], beta[list(cols)]
    return X @ beta


def fitted(result: GLMResult, ts: Optional[np.ndarray] = None, voxel: Optional[int] = None) -> np.ndarray:
    """Fitted model X @ beta: (t,) for ``voxel`` (index into the fitted columns) or for ``ts``
    (a series refit with the same X); all fitted voxels (t, n) when neither is given."""
    return _column_fit(result, None, ts, voxel)


def condition_fit(result: GLMResult, condition: str, ts: Optional[np.ndarray] = None,
                  voxel: Optional[int] = None) -> np.ndarray:
    """The part of the fit due to one condition (its column and derivative columns @ beta)."""
    names = result.names
    if names is None:
        raise ValueError("result has no regressor names")
    cols = [i for i, n in enumerate(names)
            if n == condition or n in (condition + "_derivative", condition + "_dispersion")]
    if not cols:
        raise ValueError(f"no regressor for condition {condition!r}")
    return _column_fit(result, cols, ts, voxel)


def result_maps(result: GLMResult, mask: np.ndarray, contrasts: dict) -> dict:
    """3D maps keyed "<contrast>:<kind>" plus "model:r2" and "model:residual_sd".

    ``contrasts`` maps a name to a 1D vector (t contrast: beta, se, t, z, p, -log10p) or a 2D
    matrix (F contrast: F, z, p, -log10p).
    """
    mask = np.asarray(mask, dtype=bool)

    def vol(values, fill=0.0):
        v = np.full(mask.shape, fill, dtype=float)
        v[mask] = values
        return v

    out = {}
    for name, c in contrasts.items():
        maps = contrast_maps(result, mask, c)
        for kind in MAP_KINDS:
            if kind == "-log10p":
                p = maps["p"]
                out[f"{name}:{kind}"] = np.where(mask, -np.log10(np.maximum(p, 1e-300)), 0.0)
            elif kind in maps:
                out[f"{name}:{kind}"] = maps[kind]
    if result.sst is not None and result.ssr is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(result.sst > 0, 1.0 - result.ssr / np.where(result.sst > 0, result.sst, 1.0), 0.0)
        out["model:r2"] = vol(r2)
    out["model:residual_sd"] = vol(np.sqrt(result.sigma2))
    return out


def residual_fwhm(result: GLMResult, mask: np.ndarray, shape=None) -> np.ndarray:
    """Smoothness (FWHM in voxels per axis) from GLM residuals (Forman/Kiebel estimator).

    Residuals are scaled to unit norm per voxel; for neighbouring voxel pairs inside the mask
    the mean of sum_t (u_a - u_b)^2 equals 2 (1 - r), and for Gaussian-smoothed noise
    r = exp(-1 / (4 s^2)), so s^2 = -1 / (4 ln r) and FWHM = s sqrt(8 ln 2).
    """
    mask = np.asarray(mask, dtype=bool)
    if shape is not None and tuple(shape)[:3] != mask.shape:
        raise ValueError("shape does not match mask")
    res = np.asarray(result.residuals, dtype=float)  # (t, n)
    if res.shape[1] != int(mask.sum()):
        raise ValueError("residual columns do not match the mask")
    res = res - res.mean(axis=0, keepdims=True)
    norm = np.sqrt((res ** 2).sum(axis=0))
    ok = norm > 0
    u = np.zeros_like(res)
    u[:, ok] = res[:, ok] / norm[ok]
    vol = np.zeros(mask.shape + (res.shape[0],))
    vol[mask] = u.T
    valid = np.zeros(mask.shape, dtype=bool)
    valid[mask] = ok
    out = np.zeros(3)
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        pair = valid[a] & valid[b]
        if not pair.any():
            out[ax] = np.nan
            continue
        d = ((vol[a] - vol[b]) ** 2).sum(axis=-1)[pair].mean()
        r = 1.0 - d / 2.0
        if r <= 0:
            out[ax] = 0.0
        elif r >= 1:
            out[ax] = np.inf
        else:
            out[ax] = np.sqrt(-1.0 / (4.0 * np.log(r))) * np.sqrt(8.0 * np.log(2.0))
    return out
