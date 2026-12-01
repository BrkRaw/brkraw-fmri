"""Statistical distribution helpers (numpy and math only, no scipy)."""
from __future__ import annotations

import math
from typing import Union

import numpy as np

ArrayLike = Union[float, np.ndarray]

__all__ = ["t_sf", "f_sf", "norm_isf", "t_to_z"]

_EPS = 1e-15
_TINY = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1.0 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1.0 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b) for scalar x."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_sf_scalar(t: float, dof: float) -> float:
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = dof / (dof + t * t)
    tail = 0.5 * betainc(dof / 2.0, 0.5, x)
    return tail if t >= 0 else 1.0 - tail


def t_sf(t: ArrayLike, dof: float) -> ArrayLike:
    """Upper-tail probability P(T > t) of Student's t with ``dof`` degrees of freedom."""
    arr = np.asarray(t, dtype=float)
    out = np.vectorize(lambda v: _t_sf_scalar(float(v), float(dof)), otypes=[float])(arr)
    return float(out) if out.ndim == 0 else out


def _f_sf_scalar(f: float, d1: float, d2: float) -> float:
    if math.isnan(f):
        return float("nan")
    if f <= 0.0:
        return 1.0
    if math.isinf(f):
        return 0.0
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def f_sf(F: ArrayLike, d1: float, d2: float) -> ArrayLike:
    """Upper-tail probability P(F > F0) of the F distribution with (d1, d2) dof."""
    arr = np.asarray(F, dtype=float)
    out = np.vectorize(lambda v: _f_sf_scalar(float(v), float(d1), float(d2)), otypes=[float])(arr)
    return float(out) if out.ndim == 0 else out


_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
      1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
      6.680131188771972e01, -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
      -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
      3.754408661907416e00)


def _norm_isf_scalar(p: float) -> float:
    if math.isnan(p) or p < 0.0 or p > 1.0:
        return float("nan")
    if p == 0.0:
        return float("inf")
    if p == 1.0:
        return float("-inf")
    q = p  # upper-tail probability; quantile of lower tail is isf(p) = -ppf(p)
    if q < 0.02425:
        r = math.sqrt(-2.0 * math.log(q))
        x = (((((_C[0] * r + _C[1]) * r + _C[2]) * r + _C[3]) * r + _C[4]) * r + _C[5]) / \
            ((((_D[0] * r + _D[1]) * r + _D[2]) * r + _D[3]) * r + 1.0)
        x = -x
    elif q <= 1.0 - 0.02425:
        s = q - 0.5
        r = s * s
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * s / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
        x = -x
    else:
        r = math.sqrt(-2.0 * math.log1p(-q))
        x = (((((_C[0] * r + _C[1]) * r + _C[2]) * r + _C[3]) * r + _C[4]) * r + _C[5]) / \
            ((((_D[0] * r + _D[1]) * r + _D[2]) * r + _D[3]) * r + 1.0)
    # x approximates the upper-tail quantile; refine with Halley steps on sf(x) - p.
    for _ in range(3):
        sf = 0.5 * math.erfc(x / math.sqrt(2.0))
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        if pdf == 0.0:
            break
        e = (sf - p) / pdf
        x = x + e / (1.0 + 0.5 * x * e)
    return x


def norm_isf(p: ArrayLike) -> ArrayLike:
    """Inverse survival function of the standard normal: z with P(Z > z) = p."""
    arr = np.asarray(p, dtype=float)
    out = np.vectorize(lambda v: _norm_isf_scalar(float(v)), otypes=[float])(arr)
    return float(out) if out.ndim == 0 else out


def t_to_z(t: ArrayLike, dof: float) -> ArrayLike:
    """Convert t values to z values with the same upper-tail probability."""
    arr = np.asarray(t, dtype=float)
    p = np.asarray(t_sf(arr, dof), dtype=float)
    # Use the lower tail for negative t to keep precision.
    p_low = np.asarray(t_sf(-arr, dof), dtype=float)
    z = np.where(arr >= 0, norm_isf(p), -np.asarray(norm_isf(p_low)))
    return float(z) if z.ndim == 0 else z
