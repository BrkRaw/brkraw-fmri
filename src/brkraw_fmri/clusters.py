"""Clusters from a statistical map and per-cluster time courses (numpy only)."""

from __future__ import annotations

import itertools

import numpy as np

__all__ = ["connected_components", "find_clusters", "cluster_timecourses"]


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
