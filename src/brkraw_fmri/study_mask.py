"""One brain mask per study: the mask of the anatomical image on the grid of every scan.

The master is the mask on the grid of the anatomical image. A voxel of a scan is in the mask when at least
``min_share`` of its volume is brain; the share is measured with sub-samples on a regular grid inside the
voxel. Transforms and grids follow :mod:`brkraw_fmri.resample`: voxel ``i`` covers ``[i - 0.5, i + 0.5)``.
"""
from __future__ import annotations

import hashlib
import itertools
import math
from typing import Any, Dict, Tuple

import numpy as np

from . import resample as rs

__all__ = ["scan_mask", "master_id"]

_MIN_SUB, _MAX_SUB = 3, 16
_SAMPLES = 1 << 20  # sub-samples held in memory at once
_CUT_OFF = 0.01
_VOLUME_DIFF = 0.10


def _brain(master) -> np.ndarray:
    """The brain voxels of ``master``: every value that is not 0."""
    arr = np.asarray(master)
    if arr.ndim != 3:
        raise ValueError("master must be a 3D array, got shape %s" % (arr.shape,))
    if not (arr.dtype == bool or np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError("master must hold real numbers, got %s" % arr.dtype)
    if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
        raise ValueError("master has NaN values")
    return arr != 0


def _digest(brain: np.ndarray, affine: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(("x".join(str(int(n)) for n in brain.shape) + ";").encode("ascii"))
    h.update((affine + 0.0).astype("<f8").tobytes(order="C"))  # + 0.0: no negative zero
    h.update(np.packbits(brain.ravel(order="C")).tobytes())
    return h.hexdigest()[:12]


def master_id(master, master_affine) -> str:
    """12 hex digits of the content of a master: which voxels are brain, the shape and the affine."""
    return _digest(_brain(master), rs._matrix(master_affine, "master_affine"))


def _sum_table(brain: np.ndarray) -> np.ndarray:
    """Summed volume table: entry (i, j, k) counts the brain voxels below i, j and k."""
    table = np.zeros(tuple(n + 1 for n in brain.shape), dtype=np.int32 if brain.size < 2 ** 31 else np.int64)
    table[1:, 1:, 1:] = brain
    for axis in range(3):
        np.cumsum(table, axis=axis, out=table)
    return table


def _box_counts(table: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Brain voxels in the boxes ``lo:hi`` (3, n), already clipped to the grid."""
    _, ny, nz = table.shape
    flat = table.ravel()
    total = np.zeros(lo.shape[1], dtype=np.int64)
    for corner in itertools.product((0, 1), repeat=3):
        i, j, k = (hi[a] if corner[a] else lo[a] for a in range(3))
        sign = 1 if sum(corner) % 2 == 1 else -1
        total += sign * flat.take((i * ny + j) * nz + k).astype(np.int64)
    return total


def _hits(brain: np.ndarray, pull: np.ndarray, shape, subs: Tuple[int, int, int]) -> np.ndarray:
    """Brain sub-samples of every target voxel (flat, first axis fastest).

    Voxels whose whole extent holds only brain, or none, are decided from a summed volume table; only the
    voxels on the border of the brain are sampled.
    """
    src = np.array(brain.shape)[:, None]
    offsets = [(np.arange(n) + 0.5) / n - 0.5 for n in subs]
    grid = np.stack([o.ravel() for o in np.meshgrid(*offsets, indexing="ij")])
    offs = pull[:3, :3] @ grid  # (3, samples) in master voxels
    count = grid.shape[1]
    reach = 0.5 * np.abs(pull[:3, :3]).sum(axis=1)[:, None]

    table = _sum_table(brain)
    padded = np.pad(brain, 1).ravel()  # one voxel of "not brain" all around
    strides = ((brain.shape[1] + 2) * (brain.shape[2] + 2), brain.shape[2] + 2, 1)

    total = int(np.prod(shape))
    hits = np.zeros(total, dtype=np.int32)
    per_chunk = max(1, _SAMPLES // count)
    for start in range(0, total, rs._CHUNK):
        stop = min(start + rs._CHUNK, total)
        c = rs._coords(pull, rs._points(start, stop, shape))
        first = np.floor(c - reach + 0.5)
        last = np.floor(c + reach + 0.5 + 2 * rs._SNAP)
        lo = np.clip(first, 0, src).astype(np.intp)
        hi = np.clip(last + 1, 0, src).astype(np.intp)
        brain_in_box = _box_counts(table, lo, hi)
        full = brain_in_box == np.prod(last - first + 1, axis=0)  # never true for a box beyond the grid
        hits[start:stop][full] = count
        todo = np.flatnonzero((brain_in_box > 0) & ~full)
        for i in range(0, todo.size, per_chunk):
            pick = todo[i:i + per_chunk]
            flat = np.zeros((pick.size, count), dtype=np.intp)
            for a in range(3):
                x = c[a, pick, None] + offs[a]
                x += 0.5 + rs._SNAP  # a sample on a boundary belongs to the upper voxel
                np.floor(x, out=x)
                x += 1.0
                np.clip(x, 0, brain.shape[a] + 1, out=x)
                flat += x.astype(np.intp) * strides[a]
            hits[start + pick] = np.count_nonzero(padded.take(flat), axis=1)
    return hits


def _inside_count(brain: np.ndarray, push: np.ndarray, shape) -> int:
    """Brain voxels of the master whose center lies inside the scan grid (``push``: master to scan voxels)."""
    inside = 0
    limit = np.array(shape, dtype=float)[:, None] - 0.5
    for k in range(brain.shape[2]):
        i, j = np.nonzero(brain[:, :, k])
        if i.size:
            c = rs._coords(push, np.stack([i, j, np.full(i.size, k)]).astype(float))
            inside += int(np.all((c >= -0.5) & (c < limit), axis=0).sum())
    return inside


def scan_mask(master, master_affine, shape, grid_affine, scan_to_anatomy=None,
              min_share: float = 0.5) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """The mask of the study on the grid of one scan.

    ``master`` is the 3D brain mask of the anatomical image (every value that is not 0 is brain) with its
    affine; (``shape``, ``grid_affine``) is the grid of the scan. ``scan_to_anatomy`` (scan world to
    anatomy world, one matrix or a list) has the meaning of :func:`brkraw_fmri.resample.labels_on_scan`;
    None means that the two worlds are the same.

    Returns (mask uint8 with 0 and 1, brain share per voxel float32, record as plain JSON). A voxel is in
    the mask when its share is at least ``min_share``; volume outside the master grid is not brain.
    """
    brain = _brain(master)
    A = rs._matrix(master_affine, "master_affine")
    G = rs._matrix(grid_affine, "grid_affine")
    shape = rs._shape3(shape)
    bad_share = "min_share must be a number with 0 < min_share <= 1, got %r" % (min_share,)
    try:
        min_share = float(min_share)
    except (TypeError, ValueError):
        raise ValueError(bad_share)
    if not 0.0 < min_share <= 1.0:
        raise ValueError(bad_share)
    master_voxels = int(np.count_nonzero(brain))
    if not master_voxels:
        raise ValueError("master is empty: it has no brain voxel")
    if scan_to_anatomy is not None and not rs._is_list(scan_to_anatomy):
        scan_to_anatomy = rs._matrix(scan_to_anatomy, "scan_to_anatomy")
    T = rs.chain(scan_to_anatomy=scan_to_anatomy)  # anatomy world to scan world
    pull = rs._pull(A, G, T)

    # sub-samples at most half a master voxel apart unless _MAX_SUB forbids it; sizes in the world of the scan
    fine = float(np.sqrt(((T @ A)[:3, :3] ** 2).sum(axis=0)).min())
    size = np.sqrt((G[:3, :3] ** 2).sum(axis=0))
    subs = tuple(int(min(max(math.ceil(2.0 * v / fine - 1e-6), _MIN_SUB), _MAX_SUB)) for v in size)

    count = subs[0] * subs[1] * subs[2]
    hits = _hits(brain, pull, shape, subs).reshape(shape, order="F")
    share = np.ascontiguousarray(hits / float(count), dtype=np.float32)
    need = max(1, math.ceil(min_share * count - 1e-9))
    mask = np.ascontiguousarray(hits >= need, dtype=np.uint8)

    scan_voxels = int(np.count_nonzero(mask))
    scan_mm3 = scan_voxels * rs._voxel_volume(G)
    inside = _inside_count(brain, rs._affine_inverse(pull), shape)
    outside = 1.0 - inside / float(master_voxels)
    inside_mm3 = inside * rs._voxel_volume(T @ A)  # in the world of the scan, as scan_mm3

    reasons = []
    for axis in range(3):
        if 2.0 * size[axis] / fine - 1e-6 > _MAX_SUB:
            step = size[axis] / _MAX_SUB
            reasons.append("sub-samples on scan grid axis %d are %.3g mm (%.2f master voxels) apart, more than "
                           "half a master voxel: limit of %d per axis" % (axis, step, step / fine, _MAX_SUB))
    if not scan_voxels:
        reasons.append("the scan mask is empty")
    if outside >= _CUT_OFF:
        reasons.append("the master is cut off by the field of view of the scan: %.1f%% of its volume is outside"
                       % (100.0 * outside))
    if inside and abs(scan_mm3 - inside_mm3) > _VOLUME_DIFF * inside_mm3:
        reasons.append("the scan mask (%.1f mm3) differs from the master inside the field of view (%.1f mm3) "
                       "by more than %d%%" % (scan_mm3, inside_mm3, round(100 * _VOLUME_DIFF)))

    record = {"master_id": _digest(brain, A), "min_share": min_share, "sub_samples": list(subs),
              "master_grid": rs._grid_record(brain.shape, A), "scan_grid": rs._grid_record(shape, G),
              "matrix": T.tolist(), "master_voxels": master_voxels,
              "master_mm3": master_voxels * rs._voxel_volume(A),
              "scan_voxels": scan_voxels, "scan_mm3": scan_mm3, "reasons": reasons}
    return mask, share, record
