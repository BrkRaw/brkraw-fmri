"""Resting-state metrics (numpy only): ALFF/fALFF, ReHo, FC strength, seed FC, ROI matrix.

Arrays: 4D data are (x, y, z, t); masks are 3D bool; time series are (t,) or (t, n).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _mask3(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    if mask is None:
        return np.ones(data.shape[:3], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError("mask shape does not match data")
    return mask


def _band_amplitudes(data, tr, low, high, mask):
    data = np.asarray(data, dtype=float)
    m = _mask3(data, mask)
    n_t = data.shape[3]
    ts = data[m]  # (nvox, t)
    ts = ts - ts.mean(axis=1, keepdims=True)
    amp = np.abs(np.fft.rfft(ts, axis=1)) / n_t
    freqs = np.fft.rfftfreq(n_t, d=tr)
    band = (freqs >= low) & (freqs <= high) & (freqs > 0)
    return m, amp, freqs, band


def alff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None) -> np.ndarray:
    """Amplitude of low-frequency fluctuation: mean FFT amplitude in [low, high] Hz.

    Returns a 3D map (zero outside the mask).
    """
    m, amp, _, band = _band_amplitudes(data, tr, low, high, mask)
    out = np.zeros(m.shape, dtype=float)
    if band.any():
        out[m] = amp[:, band].mean(axis=1)
    return out


def falff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None) -> np.ndarray:
    """Fractional ALFF: band amplitude sum over the amplitude sum of all non-zero frequencies."""
    m, amp, freqs, band = _band_amplitudes(data, tr, low, high, mask)
    out = np.zeros(m.shape, dtype=float)
    total = amp[:, freqs > 0].sum(axis=1)
    num = amp[:, band].sum(axis=1)
    out[m] = np.where(total > _EPS, num / np.maximum(total, _EPS), 0.0)
    return out


def _offsets(neighbours: int):
    if neighbours not in (7, 19, 27):
        raise ValueError("neighbours must be 7, 19 or 27")
    max_d2 = {7: 1, 19: 2, 27: 3}[neighbours]
    return [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if i * i + j * j + k * k <= max_d2
    ]


def reho(data, mask=None, neighbours: int = 27) -> np.ndarray:
    """Regional homogeneity: Kendall's W of each voxel and its in-mask neighbours.

    ``neighbours`` is 7 (faces), 19 (faces+edges) or 27 (full cube), including the centre.
    Voxels with fewer than 2 in-mask members get 0. Ties are ranked by order (no tie correction).
    """
    data = np.asarray(data, dtype=float)
    m = _mask3(data, mask)
    n = data.shape[3]
    offsets = _offsets(neighbours)
    ranks = np.zeros(data.shape, dtype=float)
    ts = data[m]
    r = np.argsort(np.argsort(ts, axis=1, kind="stable"), axis=1, kind="stable") + 1.0
    ranks[m] = r
    pm = np.pad(m.astype(float), 1)
    pr = np.pad(ranks, ((1, 1), (1, 1), (1, 1), (0, 0)))
    sx, sy, sz = m.shape
    rsum = np.zeros(data.shape, dtype=float)
    count = np.zeros(m.shape, dtype=float)
    for i, j, k in offsets:
        sl = (slice(1 + i, 1 + i + sx), slice(1 + j, 1 + j + sy), slice(1 + k, 1 + k + sz))
        rsum += pr[sl]
        count += pm[sl]
    out = np.zeros(m.shape, dtype=float)
    kk = count[m]
    rs = rsum[m]  # (nvox, t)
    rbar = kk * (n + 1) / 2.0
    s = ((rs - rbar[:, None]) ** 2).sum(axis=1)
    denom = kk**2 * (n**3 - n)
    out[m] = np.where(kk >= 2, 12.0 * s / np.maximum(denom, _EPS), 0.0)
    return out


def _zscore(ts: np.ndarray) -> np.ndarray:
    """Centre and scale columns of (t, n) to unit norm, so a dot product is the Pearson r."""
    ts = ts - ts.mean(axis=0, keepdims=True)
    sd = np.sqrt((ts**2).sum(axis=0, keepdims=True))
    return np.where(sd > _EPS, ts / np.maximum(sd, _EPS), 0.0)


def _fisher(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -1 + 1e-7, 1 - 1e-7))


def fc_strength(data, mask, threshold: float | None = None, chunk: int = 512) -> np.ndarray:
    """Functional connectivity strength (degree centrality) per voxel within the mask.

    Without ``threshold``: mean correlation to all other mask voxels. With a threshold: sum of
    correlations that exceed it (weighted degree). Self-correlation is excluded.
    """
    data = np.asarray(data, dtype=float)
    m = _mask3(data, mask)
    z = _zscore(data[m].T)  # (t, nvox)
    nvox = z.shape[1]
    out = np.zeros(m.shape, dtype=float)
    vals = np.zeros(nvox)
    for a in range(0, nvox, chunk):
        r = z[:, a : a + chunk].T @ z  # (c, nvox)
        idx = np.arange(r.shape[0])
        r[idx, a + idx] = 0.0
        if threshold is None:
            vals[a : a + chunk] = r.sum(axis=1) / max(nvox - 1, 1)
        else:
            vals[a : a + chunk] = np.where(r > threshold, r, 0.0).sum(axis=1)
    out[m] = vals
    return out


def seed_correlation(data, seed_ts, mask=None, fisher: bool = True) -> np.ndarray:
    """Correlation of a seed time series (t,) with every voxel; Fisher z when ``fisher``."""
    data = np.asarray(data, dtype=float)
    m = _mask3(data, mask)
    seed = np.asarray(seed_ts, dtype=float).reshape(-1, 1)
    if seed.shape[0] != data.shape[3]:
        raise ValueError("seed_ts length does not match data")
    r = (_zscore(data[m].T) * _zscore(seed)).sum(axis=0)
    if fisher:
        r = _fisher(r)
    out = np.zeros(m.shape, dtype=float)
    out[m] = r
    return out


def roi_timeseries(data, labels) -> dict[int, np.ndarray]:
    """Mean time series (t,) per non-zero integer label of a 3D label volume."""
    data = np.asarray(data, dtype=float)
    labels = np.asarray(labels)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    out: dict[int, np.ndarray] = {}
    for lab in np.unique(labels):
        if lab == 0:
            continue
        out[int(lab)] = data[labels == lab].mean(axis=0)
    return out


def connectivity_matrix(ts_dict, fisher: bool = True):
    """Correlation matrix between ROI series. Returns (matrix, sorted labels).

    With ``fisher`` the values are Fisher z and the diagonal is set to 0.
    """
    labels = sorted(ts_dict)
    if not labels:
        return np.zeros((0, 0)), []
    ts = np.stack([np.asarray(ts_dict[k], dtype=float) for k in labels], axis=1)
    z = _zscore(ts)
    r = z.T @ z
    if fisher:
        r = _fisher(r)
        np.fill_diagonal(r, 0.0)
    else:
        np.fill_diagonal(r, 1.0)
    return r, labels


def calculate(data, tr: float, mask, *, which=("alff", "falff", "reho", "fc_strength"),
              low: float = 0.01, high: float = 0.1, neighbours: int = 27, seed_ts=None,
              progress=None, cancel=None) -> dict:
    """Compute resting-state maps on already preprocessed data; returns name -> 3D map.

    ``which`` picks from alff, falff, reho, fc_strength; ``seed_fc`` is added when ``seed_ts``
    is given. No preprocessing happens here.
    """
    from . import _tick

    known = ("alff", "falff", "reho", "fc_strength")
    for w in which:
        if w not in known:
            raise ValueError("unknown metric %r" % (w,))
    steps = list(which) + (["seed_fc"] if seed_ts is not None else [])
    out: dict = {}
    for i, name in enumerate(steps):
        _tick(progress, cancel, name, i / max(len(steps), 1))
        if name == "alff":
            out[name] = alff(data, tr, low, high, mask)
        elif name == "falff":
            out[name] = falff(data, tr, low, high, mask)
        elif name == "reho":
            out[name] = reho(data, mask, neighbours)
        elif name == "fc_strength":
            out[name] = fc_strength(data, mask)
        else:
            out[name] = seed_correlation(data, seed_ts, mask)
    _tick(progress, cancel, "done", 1.0)
    return out


def label_timeseries(data, labels, mask=None):
    """Mean time series per label value > 0 inside ``mask``.

    Returns ``(series, skipped)``: ``series`` maps label -> (t,) mean time course; ``skipped`` lists
    ``(label, reason)`` of the labels left out (no voxel inside the mask, or a constant time course).
    """
    data = np.asarray(data, dtype=float)
    m = _mask3(data, mask)
    labels = np.rint(np.asarray(labels)).astype(int)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    series: dict[int, np.ndarray] = {}
    skipped: list[tuple[int, str]] = []
    for lab in (int(v) for v in np.unique(labels) if v > 0):
        sel = (labels == lab) & m
        if sel.sum() < 1:
            skipped.append((lab, "no voxel inside the mask"))
            continue
        ts = data[sel].mean(axis=0)
        if float(np.std(ts)) <= 1e-9 * max(abs(float(np.mean(ts))), 1.0):
            skipped.append((lab, "constant time course"))
            continue
        series[lab] = ts
    return series, skipped


def fc_matrix(data, labels, mask=None, fisher_z: bool = False):
    """Pearson correlation matrix between the mean time courses of the labels (value > 0).

    Returns ``(matrix, used_labels)``: ``matrix`` is (n, n) in the order of ``used_labels``; with
    ``fisher_z`` it holds arctanh(r) with a NaN diagonal. Labels with no voxel inside ``mask`` or a
    constant time course are left out (see :func:`label_timeseries` for the reasons).
    """
    series, _skipped = label_timeseries(data, labels, mask)
    used = sorted(series)
    if not used:
        return np.zeros((0, 0)), []
    z = _zscore(np.stack([series[k] for k in used], axis=1))
    r = np.clip(z.T @ z, -1.0, 1.0)
    if fisher_z:
        r = _fisher(r)
        np.fill_diagonal(r, np.nan)
    return r, used
