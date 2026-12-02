"""Clusters from a statistical map and per-cluster time courses (numpy only)."""

from __future__ import annotations

import hashlib
import itertools

import numpy as np

__all__ = ["connected_components", "find_clusters", "cluster_timecourses", "extent_threshold", "cluster_p"]


def _offsets(connectivity):
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    maxnz = {6: 1, 18: 2, 26: 3}[connectivity]
    out = []
    for off in itertools.product((-1, 0, 1), repeat=3):
        nz = sum(1 for o in off if o)
        if nz == 0 or nz > maxnz:
            continue
        first = next(o for o in off if o)
        if first > 0:  # one of each +/- pair
            out.append(off)
    return out


def _slices(off):
    src, dst = [], []
    for o in off:
        if o > 0:
            src.append(slice(0, -o))
            dst.append(slice(o, None))
        elif o < 0:
            src.append(slice(-o, None))
            dst.append(slice(0, o))
        else:
            src.append(slice(None))
            dst.append(slice(None))
    return tuple(src), tuple(dst)


def connected_components(mask3d, connectivity=26):
    """Label connected components of a 3D boolean mask.

    Returns (labels int32, n); labels are 1..n and 0 outside the mask.
    Vectorised edge-list union (hooking plus pointer jumping).
    """
    mask = np.asarray(mask3d).astype(bool)
    if mask.ndim != 3:
        raise ValueError("mask3d must be 3D")
    idx = np.arange(mask.size, dtype=np.int64).reshape(mask.shape)
    ea, eb = [], []
    for off in _offsets(connectivity):
        s, d = _slices(off)
        both = mask[s] & mask[d]
        ea.append(idx[s][both])
        eb.append(idx[d][both])
    a = np.concatenate(ea)
    b = np.concatenate(eb)

    parent = np.arange(mask.size, dtype=np.int64)
    while a.size:
        ra = parent[a]
        rb = parent[b]
        diff = ra != rb
        if not diff.any():
            break
        a, b, ra, rb = a[diff], b[diff], ra[diff], rb[diff]
        m = np.minimum(ra, rb)
        np.minimum.at(parent, ra, m)
        np.minimum.at(parent, rb, m)
        while True:  # pointer jumping
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt

    labels = np.zeros(mask.size, dtype=np.int32)
    flat_mask = mask.ravel()
    n = 0
    if flat_mask.any():
        _, inv = np.unique(parent[flat_mask], return_inverse=True)
        inv = np.asarray(inv).ravel()
        labels[flat_mask] = inv.astype(np.int32) + 1
        n = int(inv.max()) + 1
    return labels.reshape(mask.shape), n


def find_clusters(stat3d, threshold, *, two_sided=True, min_size=1, connectivity=26,
                  mask=None, voxel_size=None):
    """Threshold a 3D statistical map and return (labels, table).

    Positive voxels (> threshold) and, when two_sided, negative voxels
    (< -threshold) form separate clusters. Clusters are relabelled 1..n by
    size descending (ties: larger peak |stat| first). voxel_size (mm, 3
    values) adds volume_mm3 to the table rows.
    """
    stat = np.asarray(stat3d)
    if stat.ndim != 3:
        raise ValueError("stat3d must be 3D")
    valid = np.ones(stat.shape, bool) if mask is None else np.asarray(mask).astype(bool)
    parts = [(valid & (stat > threshold), 1)]
    if two_sided:
        parts.append((valid & (stat < -threshold), -1))

    sflat = stat.ravel()
    clusters = []
    for m, sign in parts:
        lab, n = connected_components(m, connectivity)
        if n == 0:
            continue
        flat = lab.ravel()
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=n + 1)
        starts = np.cumsum(counts) - counts
        for k in range(1, n + 1):
            size = int(counts[k])
            if size < min_size:
                continue
            vox = order[starts[k]:starts[k] + size]
            vals = sflat[vox]
            p = int(np.argmax(np.abs(vals)))
            ijk = np.array(np.unravel_index(vox, stat.shape)).T
            clusters.append({
                "sign": sign,
                "size": size,
                "peak": float(vals[p]),
                "peak_ijk": tuple(int(v) for v in ijk[p]),
                "centroid_ijk": tuple(float(v) for v in ijk.mean(axis=0)),
                "vox": vox,
            })

    clusters.sort(key=lambda c: (-c["size"], -abs(c["peak"])))
    labels = np.zeros(stat.size, dtype=np.int32)
    vol = None
    if voxel_size is not None:
        vol = float(np.prod(np.asarray(voxel_size, float)[:3]))
    table = []
    for i, c in enumerate(clusters, start=1):
        labels[c["vox"]] = i
        row = {"label": i, "size": c["size"]}
        if vol is not None:
            row["volume_mm3"] = c["size"] * vol
        row.update(sign=c["sign"], peak=c["peak"], peak_ijk=c["peak_ijk"],
                   centroid_ijk=c["centroid_ijk"], name="cluster%02d" % i)
        table.append(row)
    return labels.reshape(stat.shape), table


def cluster_timecourses(data4d, labels):
    """Mean time series per cluster label: dict[label] -> (t,) array."""
    data = np.asarray(data4d)
    labels = np.asarray(labels)
    if data.ndim != 4 or data.shape[:3] != labels.shape:
        raise ValueError("data4d must be (x, y, z, t) matching labels")
    flat = labels.ravel()
    d2 = data.reshape(-1, data.shape[3])
    out = {}
    for lab in np.unique(flat):
        if lab == 0:
            continue
        out[int(lab)] = d2[flat == lab].astype(np.float64).mean(axis=0)
    return out


_EXTENT_CACHE: dict = {}


def _smooth(vol, sigma):
    """Separable Gaussian smoothing with zero padding (numpy only)."""
    out = vol
    for ax, s in enumerate(sigma):
        if s <= 0:
            continue
        r = max(1, int(np.ceil(3.0 * s)))
        x = np.arange(-r, r + 1)
        k = np.exp(-0.5 * (x / s) ** 2)
        k /= k.sum()
        n = out.shape[ax]
        pad = [(0, 0)] * out.ndim
        pad[ax] = (r, r)
        padded = np.pad(out, pad)
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[ax] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def extent_threshold(mask, threshold, *, fwhm_vox, two_sided=True, connectivity=26, alpha=0.05,
                     n_sim=1000, seed=0, progress=None, cancel=None):
    """Minimum cluster size by Monte Carlo (AFNI 3dClustSim style).

    Gaussian noise on the mask grid is smoothed to ``fwhm_vox`` (3 values, voxels), z-scored
    inside the mask and thresholded at |z| > threshold (z > threshold when one-sided); the
    largest cluster of each simulation is kept. ``k`` is the smallest size whose exceedance
    probability P(max size >= k) is <= alpha; clusters of size >= k are significant.
    Returns dict(k, alpha, n_sim, fwhm_vox, max_sizes).
    """
    from . import _tick

    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 3:
        raise ValueError("mask must be 3D")
    if not mask.any():
        raise ValueError("mask is empty")
    fwhm = np.asarray(fwhm_vox, dtype=float).ravel()
    if fwhm.size == 1:
        fwhm = np.repeat(fwhm, 3)
    if fwhm.size != 3:
        raise ValueError("fwhm_vox needs 3 values")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n_sim = int(n_sim)
    if n_sim < 1:
        raise ValueError("n_sim must be >= 1")
    key = (hashlib.sha1(np.packbits(mask).tobytes() + str(mask.shape).encode()).hexdigest(),
           float(threshold), tuple(np.round(fwhm, 2)), int(connectivity), bool(two_sided),
           n_sim, int(seed))
    max_sizes = _EXTENT_CACHE.get(key)
    if max_sizes is None:
        sigma = fwhm / np.sqrt(8.0 * np.log(2.0))
        rng = np.random.default_rng(seed)
        max_sizes = np.zeros(n_sim, dtype=np.int64)
        _tick(progress, cancel, "cluster simulation", 0.0)
        for i in range(n_sim):
            _tick(progress, cancel, "cluster simulation", i / n_sim)
            noise = _smooth(rng.standard_normal(mask.shape), sigma)
            vals = noise[mask]
            sd = vals.std()
            z = np.zeros(mask.shape)
            z[mask] = (vals - vals.mean()) / (sd if sd > 0 else 1.0)
            best = 0
            for m in ([z > threshold, z < -threshold] if two_sided else [z > threshold]):
                m &= mask
                if not m.any():
                    continue
                lab, n = connected_components(m, connectivity)
                best = max(best, int(np.bincount(lab.ravel())[1:].max()))
            max_sizes[i] = best
        _tick(progress, cancel, "cluster simulation", 1.0)
        _EXTENT_CACHE[key] = max_sizes
    sizes = np.arange(1, int(max_sizes.max()) + 2)
    exceed = np.array([(max_sizes >= s).mean() for s in sizes])
    k = int(sizes[np.argmax(exceed <= alpha)])
    return {"k": k, "alpha": float(alpha), "n_sim": n_sim, "fwhm_vox": tuple(float(v) for v in fwhm),
            "max_sizes": np.array(max_sizes)}


def cluster_p(size, max_sizes):
    """Corrected p per cluster: fraction of simulations whose largest cluster is >= size."""
    ms = np.asarray(max_sizes)
    sz = np.asarray(size)
    p = (ms[None, :] >= np.atleast_1d(sz)[:, None]).mean(axis=1)
    return float(p[0]) if sz.ndim == 0 else p
