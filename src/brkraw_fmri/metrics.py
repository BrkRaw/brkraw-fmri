"""Resting-state metrics (numpy only): ALFF/fALFF, ReHo, FC strength, seed FC, ROI matrix.

Arrays: 4D data are (x, y, z, t); masks are 3D bool; time series are (t,) or (t, n).

``data`` may be a read-only mapped array. No function makes an array of the whole series: it is read
by blocks that are slabs of the third axis, of at most :data:`BLOCK_BYTES`, and only the values of a
block are turned into float64. :func:`fc_strength` alone holds the series of all mask voxels.

``keep`` (boolean, one per volume, True = used) marks the volumes that censoring kept; the others
never enter a result. A returned series has all volumes, NaN at the left-out ones. The fewest
kept volumes per measure are in :data:`brkraw_fmri.preprocess.MIN_KEPT`.
"""
from __future__ import annotations

import numpy as np

from .preprocess import fill_left_out, smooth, used_volumes

_EPS = 1e-12
#: Bytes a block of slices may hold at one time, work arrays included. A block is at least one slice.
BLOCK_BYTES = 128 * 1024 * 1024


def _mask3(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    if mask is None:
        return np.ones(data.shape[:3], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError("mask shape does not match data")
    return mask


def _slabs(sel, voxel_bytes, slice_bytes=0, fixed_bytes=0, margin=0):
    """``(z0, z1)`` of the blocks: slabs of the third axis that hold at most :data:`BLOCK_BYTES`.

    A slab costs ``voxel_bytes`` per voxel of ``sel`` and ``slice_bytes`` per slice, its ``margin``
    slices on each side included, and ``fixed_bytes`` once. A slab is never less than one slice.
    """
    nz = sel.shape[2]
    cost = sel.sum(axis=(0, 1)) * voxel_bytes + slice_bytes
    z0 = 0
    while z0 < nz:
        z1 = z0 + 1
        while (z1 < nz and fixed_bytes + cost[max(z0 - margin, 0) : z1 + 1 + margin].sum()
               <= BLOCK_BYTES):
            z1 += 1
        yield z0, z1
        z0 = z1


def _read(data, sel, z0, z1, used=None):
    """(voxels, volumes) float64 series of the voxels of ``sel`` in the slices ``z0:z1``.

    The voxels are in the order of ``sel[:, :, z0:z1]``; ``used`` picks the volumes.
    """
    block = data[:, :, z0:z1][sel[:, :, z0:z1]]
    if used is not None:
        block = block[:, used]
    return np.asarray(block, dtype=float)


def _band_map(data, tr, low, high, mask, keep, info, measure, value):
    """3D map of ``value(amp, freqs, band)``, block by block; ``amp`` is (voxels, frequencies)."""
    data = np.asarray(data)
    m = _mask3(data, mask)
    n_t = data.shape[3]
    used_volumes(keep, n_t, measure)
    share = 0.0 if keep is None else float((~np.asarray(keep)).sum()) / n_t
    if info is not None:
        info["interpolated_share"] = share
    freqs = np.fft.rfftfreq(n_t, d=tr)
    band = (freqs >= low) & (freqs <= high) & (freqs > 0)
    out = np.zeros(m.shape, dtype=float)
    # per voxel: the values as read, then up to six float64 series (fill, mean, FFT, amplitudes)
    for z0, z1 in _slabs(m, (data.dtype.itemsize + 48) * n_t + 64):
        ts = _read(data, m, z0, z1)  # (nvox, t)
        if keep is not None:
            filled, ok = fill_left_out(ts.T, keep)
            filled[:, ~ok] = np.nan
            ts = filled.T
        ts = ts - ts.mean(axis=1, keepdims=True)
        amp = np.abs(np.fft.rfft(ts, axis=1)) / n_t
        out[:, :, z0:z1][m[:, :, z0:z1]] = value(amp, freqs, band)
    return out


def alff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None, keep=None,
         info=None) -> np.ndarray:
    """Amplitude of low-frequency fluctuation: mean FFT amplitude in [low, high] Hz.

    Returns a 3D map (zero outside the mask). ``keep`` (boolean, one per volume) marks the volumes
    used; the others are filled by linear interpolation, as :func:`brkraw_fmri.rest.spectra` does.
    A dict given as ``info`` receives ``interpolated_share``, the share of volumes filled.
    """
    def value(amp, _freqs, band):
        return amp[:, band].mean(axis=1) if band.any() else 0.0

    return _band_map(data, tr, low, high, mask, keep, info, "alff", value)


def falff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None, keep=None,
          info=None) -> np.ndarray:
    """Fractional ALFF: band amplitude sum over the amplitude sum of all non-zero frequencies.

    ``keep`` and ``info`` are those of :func:`alff`.
    """
    def value(amp, freqs, band):
        total = amp[:, freqs > 0].sum(axis=1)
        num = amp[:, band].sum(axis=1)
        return np.where(total > _EPS, num / np.maximum(total, _EPS), 0.0)

    return _band_map(data, tr, low, high, mask, keep, info, "falff", value)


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


def reho(data, mask=None, neighbours: int = 27, keep=None) -> np.ndarray:
    """Regional homogeneity: Kendall's W of each voxel and its in-mask neighbours.

    ``neighbours`` is 7 (faces), 19 (faces+edges) or 27 (full cube), including the centre.
    Voxels with fewer than 2 in-mask members get 0. Ties are ranked by order (no tie correction).
    Ranks are over the volumes of ``keep`` only.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    offsets = _offsets(neighbours)
    used = used_volumes(keep, data.shape[3], "reho")
    n = data.shape[3] if used is None else int(used.sum())
    sx, sy, nz = m.shape
    out = np.zeros(m.shape, dtype=float)
    padded = (sx + 2) * (sy + 2)
    # per mask voxel: the values as read and the ranking; per slice: ranks, their sums and two
    # work arrays; the two padding slices of the ranks once
    slabs = _slabs(m, 2 * data.dtype.itemsize * data.shape[3] + 32 * n, 32 * n * padded,
                   16 * n * padded, margin=1)
    for z0, z1 in slabs:
        lo, hi = max(z0 - 1, 0), min(z1 + 1, nz)
        ts = _read(data, m, lo, hi, used)
        r = np.argsort(np.argsort(ts, axis=1, kind="stable"), axis=1, kind="stable") + 1.0
        del ts
        nc = z1 - z0
        pm = np.zeros((sx + 2, sy + 2, nc + 2), dtype=float)
        pr = np.zeros(pm.shape + (n,), dtype=float)
        inner = (slice(1, sx + 1), slice(1, sy + 1), slice(lo - z0 + 1, hi - z0 + 1))
        pm[inner] = m[:, :, lo:hi]
        pr[inner][m[:, :, lo:hi]] = r
        del r
        rsum = np.zeros((sx, sy, nc, n), dtype=float)
        count = np.zeros((sx, sy, nc), dtype=float)
        for i, j, k in offsets:
            sl = (slice(1 + i, 1 + i + sx), slice(1 + j, 1 + j + sy), slice(1 + k, 1 + k + nc))
            rsum += pr[sl]
            count += pm[sl]
        del pr
        mc = m[:, :, z0:z1]
        kk = count[mc]
        rs = rsum[mc]  # (nvox, t)
        del rsum
        rs -= (kk * (n + 1) / 2.0)[:, None]
        rs *= rs
        s = rs.sum(axis=1)
        denom = kk**2 * (n**3 - n)
        out[:, :, z0:z1][mc] = np.where(kk >= 2, 12.0 * s / np.maximum(denom, _EPS), 0.0)
    return out


def reho_map(series, mask=None, neighbors: int = 27, *, source: str, fwhm_mm: float = 0.0,
             voxel_size=None, keep=None):
    """ReHo of the series before smoothing, with the finished map optionally smoothed.

    ``series`` is the unsmoothed series and ``source`` names it for the record. With ``fwhm_mm``
    above 0 the map is smoothed inside the mask (``voxel_size`` in mm is then needed).
    Returns ``(map, record)``.
    """
    data = np.asarray(series)
    m = _mask3(data, mask)
    out = reho(data, m, neighbors, keep)
    if fwhm_mm > 0:
        if voxel_size is None:
            raise ValueError("smoothing the map needs the voxel size")
        total = smooth(out * m, fwhm_mm, voxel_size)
        weight = smooth(m.astype(float), fwhm_mm, voxel_size)
        out = np.where(m, total / np.where(weight > _EPS, weight, 1.0), 0.0)
    record = {"series": str(source), "neighbors": int(neighbors),
              "smoothing_fwhm_mm": float(max(fwhm_mm, 0.0)),
              "smoothed": "map" if fwhm_mm > 0 else "none"}
    return out, record


def _zscore(ts: np.ndarray) -> np.ndarray:
    """Centre and scale columns of (t, n) to unit norm, so a dot product is the Pearson r."""
    ts = ts - ts.mean(axis=0, keepdims=True)
    sd = np.sqrt((ts**2).sum(axis=0, keepdims=True))
    return np.where(sd > _EPS, ts / np.maximum(sd, _EPS), 0.0)


def _fisher(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -1 + 1e-7, 1 - 1e-7))


def fc_strength(data, mask, threshold: float | None = None, chunk: int = 512,
                keep=None) -> np.ndarray:
    """Functional connectivity strength (degree centrality) per voxel within the mask.

    Without ``threshold``: mean correlation to all other mask voxels. With a threshold: sum of
    correlations that exceed it (weighted degree). Self-correlation is excluded.
    ``chunk`` is the most voxels correlated at a time; fewer when they would not fit in
    :data:`BLOCK_BYTES`, but at least one.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    used = used_volumes(keep, data.shape[3], "fc_strength")
    n = data.shape[3] if used is None else int(used.sum())
    position = np.zeros(m.shape, dtype=np.intp)
    position[m] = np.arange(int(m.sum()))
    ts = np.empty((int(m.sum()), n), dtype=float)  # the voxels in the order of data[m]
    for z0, z1 in _slabs(m, 2 * data.dtype.itemsize * data.shape[3] + 8 * n):
        ts[position[:, :, z0:z1][m[:, :, z0:z1]]] = _read(data, m, z0, z1, used)
    z = _zscore(ts.T)  # (t, nvox)
    del ts
    nvox = z.shape[1]
    out = np.zeros(m.shape, dtype=float)
    vals = np.zeros(nvox)
    # per correlated voxel: its row of r, with a threshold also the comparison and the second
    # array, and its index and sum
    row_bytes = (8 if threshold is None else 8 + 1 + 8) * nvox + 32
    chunk = min(chunk, max(1, BLOCK_BYTES // row_bytes))
    for a in range(0, nvox, chunk):
        r = z[:, a : a + chunk].T @ z  # (c, nvox)
        idx = np.arange(r.shape[0])
        r[idx, a + idx] = 0.0
        if threshold is None:
            vals[a : a + chunk] = r.sum(axis=1) / max(nvox - 1, 1)
        else:
            vals[a : a + chunk] = np.where(r > threshold, r, 0.0).sum(axis=1)
        del r  # the next chunk is allocated before the name is bound again
    out[m] = vals
    return out


def seed_correlation(data, seed_ts, mask=None, fisher: bool = True, keep=None) -> np.ndarray:
    """Correlation of a seed time series (t,) with every voxel; Fisher z when ``fisher``."""
    data = np.asarray(data)
    m = _mask3(data, mask)
    seed = np.asarray(seed_ts, dtype=float).reshape(-1, 1)
    if seed.shape[0] != data.shape[3]:
        raise ValueError("seed_ts length does not match data")
    used = used_volumes(keep, data.shape[3], "seed_correlation")
    if used is not None:
        seed = seed[used]
    zseed = _zscore(seed)
    out = np.zeros(m.shape, dtype=float)
    # per voxel: the values as read, twice with ``keep``, then up to six float64 series
    for z0, z1 in _slabs(m, (2 * data.dtype.itemsize + 48) * data.shape[3]):
        r = (_zscore(_read(data, m, z0, z1, used).T) * zseed).sum(axis=0)
        if fisher:
            r = _fisher(r)
        out[:, :, z0:z1][m[:, :, z0:z1]] = r
    return out


def _region_means(data, labels, values, used) -> list[np.ndarray]:
    """Mean series (t,) of the voxels of each of ``values`` (sorted, as ``np.unique`` gives them)
    in ``labels``; NaN at the volumes ``used`` leaves out."""
    n_t = data.shape[3]
    sel = np.isin(labels, values)
    sums = np.zeros((len(values), n_t if used is None else int(used.sum())))
    counts = np.zeros(len(values))
    # per voxel: the values as read, those of one region, without left-out volumes, and in float64
    for z0, z1 in _slabs(sel, (3 * data.dtype.itemsize + 8) * n_t):
        block = data[:, :, z0:z1][sel[:, :, z0:z1]]
        names = labels[:, :, z0:z1][sel[:, :, z0:z1]]
        for name in np.unique(names):
            i = np.searchsorted(values, name)
            rows = names == name
            part = block[rows]
            if used is not None:
                part = part[:, used]
            sums[i] += np.asarray(part, dtype=float).sum(axis=0)
            counts[i] += rows.sum()
    out = []
    for total, count in zip(sums, counts):
        mean = total / count
        if used is not None:
            mean, kept = np.full(n_t, np.nan), mean
            mean[used] = kept
        out.append(mean)
    return out


def roi_timeseries(data, labels, keep=None) -> dict[int, np.ndarray]:
    """Mean time series (t,) per non-zero integer label of a 3D label volume; NaN at the volumes
    ``keep`` leaves out."""
    data = np.asarray(data)
    labels = np.asarray(labels)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    used = used_volumes(keep, data.shape[3], "roi_timeseries")
    values = np.unique(labels)
    values = values[values != 0]
    means = _region_means(data, labels, values, used)
    return {int(lab): mean for lab, mean in zip(values, means)}


def connectivity_matrix(ts_dict, fisher: bool = True, keep=None):
    """Correlation matrix between ROI series. Returns (matrix, sorted labels).

    With ``fisher`` the values are Fisher z and the diagonal is set to 0. ``keep`` takes series of
    all volumes, as :func:`roi_timeseries` returns them, and correlates the kept volumes.
    """
    labels = sorted(ts_dict)
    if not labels:
        return np.zeros((0, 0)), []
    ts = np.stack([np.asarray(ts_dict[k], dtype=float) for k in labels], axis=1)
    used = used_volumes(keep, ts.shape[0], "connectivity_matrix")
    if used is not None:
        ts = ts[used]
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
              progress=None, cancel=None, keep=None) -> dict:
    """Compute resting-state maps on already preprocessed data; returns name -> 3D map.

    ``which`` picks from alff, falff, reho, fc_strength; ``seed_fc`` is added when ``seed_ts``
    is given. No preprocessing happens here. ``keep`` goes to every map.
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
            out[name] = alff(data, tr, low, high, mask, keep)
        elif name == "falff":
            out[name] = falff(data, tr, low, high, mask, keep)
        elif name == "reho":
            out[name] = reho(data, mask, neighbours, keep)
        elif name == "fc_strength":
            out[name] = fc_strength(data, mask, keep=keep)
        else:
            out[name] = seed_correlation(data, seed_ts, mask, keep=keep)
    _tick(progress, cancel, "done", 1.0)
    return out


def label_timeseries(data, labels, mask=None, keep=None):
    """Mean time series per label value > 0 inside ``mask``.

    Returns ``(series, skipped)``: ``series`` maps label -> (t,) mean time course; ``skipped`` lists
    ``(label, reason)`` of the labels left out (no voxel inside the mask, or a constant time course).
    ``keep``: the series are NaN at the left-out volumes and "constant" is judged on the kept ones.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    labels = np.rint(np.asarray(labels)).astype(int)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    used = used_volumes(keep, data.shape[3], "label_timeseries")
    series: dict[int, np.ndarray] = {}
    skipped: list[tuple[int, str]] = []
    inside = np.where(m, labels, 0)
    present = np.unique(inside[inside > 0])
    means = dict(zip(present.tolist(), _region_means(data, inside, present, used)))
    for lab in (int(v) for v in np.unique(labels) if v > 0):
        if lab not in means:
            skipped.append((lab, "no voxel inside the mask"))
            continue
        ts = means[lab]
        held = ts if used is None else ts[used]
        if float(np.std(held)) <= 1e-9 * max(abs(float(np.mean(held))), 1.0):
            skipped.append((lab, "constant time course"))
            continue
        series[lab] = ts
    return series, skipped


def fc_matrix(data, labels, mask=None, fisher_z: bool = False, keep=None):
    """Pearson correlation matrix between the mean time courses of the labels (value > 0).

    Returns ``(matrix, used_labels)``: ``matrix`` is (n, n) in the order of ``used_labels``; with
    ``fisher_z`` it holds arctanh(r) with a NaN diagonal. Labels with no voxel inside ``mask`` or a
    constant time course are left out (see :func:`label_timeseries` for the reasons). Correlations
    are over the volumes of ``keep``.
    """
    data = np.asarray(data)
    sel = used_volumes(keep, data.shape[-1], "fc_matrix")
    series, _skipped = label_timeseries(data, labels, mask, keep)
    used = sorted(series)
    if not used:
        return np.zeros((0, 0)), []
    ts = np.stack([series[k] for k in used], axis=1)
    z = _zscore(ts if sel is None else ts[sel])
    r = np.clip(z.T @ z, -1.0, 1.0)
    if fisher_z:
        r = _fisher(r)
        np.fill_diagonal(r, np.nan)
    return r, used
