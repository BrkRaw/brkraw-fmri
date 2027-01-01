"""Positions in world millimeters: voxel size, motion matrices and region centers (numpy only).

World is the space of the image affine (voxel indices to mm).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from .motion import rigid_matrix

__all__ = ["voxel_size", "motion_matrices", "region_centers"]


def _affine(affine) -> np.ndarray:
    A = np.asarray(affine, dtype=float)
    if A.shape != (4, 4) or not np.isfinite(A).all() or abs(np.linalg.det(A[:3, :3])) == 0:
        raise ValueError("the affine must be a finite, invertible 4x4 matrix")
    return A


def voxel_size(affine) -> np.ndarray:
    """Voxel size in mm along the three array axes."""
    return np.linalg.norm(_affine(affine)[:3, :3], axis=0)


def motion_matrices(params, affine, shape) -> np.ndarray:
    """One 4x4 matrix (n, 4, 4) per volume, in world mm of ``affine``.

    ``params`` (n, 6) are those of :func:`brkraw_fmri.motion.realign`, run with the voxel size of
    ``affine``; ``shape`` is the 3D shape of the series. The matrix of a volume takes a world
    point of the reference to the position of the same object point in that volume.
    """
    A = _affine(affine)
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (volumes, 6)")
    shape = np.asarray(shape[:3], dtype=float)
    vox = voxel_size(A)
    # voxel indices to the mm in which the motion matrices act: array axes, origin at the center
    frame = np.diag(np.append(vox, 1.0))
    frame[:3, 3] = -(shape - 1) / 2.0 * vox
    to_world = A @ np.linalg.inv(frame)
    back = np.linalg.inv(to_world)
    return np.array([to_world @ rigid_matrix(row) @ back for row in p]).reshape(-1, 4, 4)


def region_centers(labels, affine, names: Optional[Mapping[int, str]] = None) -> Dict[Any, tuple]:
    """Center (x, y, z) in world mm of every region of a 3D label volume.

    With ``names`` (label -> name) the keys are the names and only the named labels count; else
    they are the label numbers above 0. A region without a voxel is left out.
    """
    A = _affine(affine)
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError("labels must be a 3D volume")
    if names is None:
        names = {int(v): int(v) for v in np.unique(labels) if v > 0}
    out: Dict[Any, tuple] = {}
    for label, name in names.items():
        voxels = np.argwhere(labels == label)
        if voxels.size:
            out[name] = tuple(float(v) for v in A[:3, :3] @ voxels.mean(axis=0) + A[:3, 3])
    return out
