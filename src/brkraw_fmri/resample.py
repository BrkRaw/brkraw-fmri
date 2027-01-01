"""Resampling of images and labels between grids, and an affine transform from two masks.

numpy only (design 0.2.0, 5.5). Everything spatial is a 4x4 matrix in world millimeters (RAS): a grid
is a shape with its affine (voxel indices to world), a transform maps points of one world to another.
``transform`` arguments go from the world of the image to the world of the target grid; a list is
applied in list order and composed before anything is interpolated.

Conventions: voxel ``i`` covers ``[i - 0.5, i + 0.5)``, so an image covers ``[-0.5, n - 0.5)`` along each
axis; target points outside that get the fill value, and inside it the edge voxels are repeated.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["sample", "resample_labels", "labels_on_scan", "coverage", "mask_affine", "chain", "inverse", "compose", "decompose",
           "Sampled", "LabelResult", "Coverage", "Decomposition", "MaskAffine", "MODELS"]

MODELS = ("rigid", "similarity", "affine", "affine12")
_FAR_OFF = 0.5
_CHUNK = 1 << 16
_SNAP = 1e-8  # voxels: rounding noise of the matrix products, removed so that whole and half voxels are exact


# --------------------------------------------------------------------------- matrices

def _matrix(value, name: str) -> np.ndarray:
    """A finite, invertible 4x4 affine matrix."""
    M = np.array(value, dtype=float)
    if M.shape != (4, 4):
        raise ValueError("%s must be a 4x4 matrix, got shape %s" % (name, M.shape))
    if not np.isfinite(M).all():
        raise ValueError("%s has non-finite values" % name)
    if not np.allclose(M[3], (0, 0, 0, 1), rtol=0, atol=1e-12):
        raise ValueError("%s is not affine: its last row must be 0 0 0 1" % name)
    sv = np.linalg.svd(M[:3, :3], compute_uv=False)
    if not sv[0] > 0 or sv[-1] <= 1e-9 * sv[0]:
        raise ValueError("%s is singular" % name)
    return M


def _affine_inverse(M: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = np.linalg.inv(M[:3, :3])
    out[:3, 3] = -out[:3, :3] @ M[:3, 3]
    return out


def _is_list(transform) -> bool:
    return isinstance(transform, (list, tuple)) and (len(transform) == 0 or np.ndim(transform[0]) == 2)


def chain(transform=None, scan_to_anatomy=None) -> np.ndarray:
    """The single 4x4 matrix of ``transform``: None, one matrix, or a list applied in list order.

    With ``scan_to_anatomy`` (scan world to anatomy world), ``transform`` is "atlas to anatomy"
    and the result goes from the atlas world to the scan world.
    """
    if scan_to_anatomy is not None:
        return _affine_inverse(chain(scan_to_anatomy)) @ chain(transform)
    if transform is None:
        return np.eye(4)
    items = list(transform) if _is_list(transform) else [transform]
    out = None
    for i, item in enumerate(items):
        M = _matrix(item, "transform %d" % i)
        out = M if out is None else M @ out
    return np.eye(4) if out is None else out


def inverse(transform):
    """Inverse of a matrix, or of a list (each inverted, in reversed order)."""
    if _is_list(transform):
        return [_affine_inverse(_matrix(M, "transform")) for M in reversed(list(transform))]
    return _affine_inverse(_matrix(transform, "transform"))


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rz @ Ry @ Rx, angles in radians."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _vec3(value, name: str) -> np.ndarray:
    v = np.array(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("%s must be 3 finite numbers" % name)
    return v


@dataclass
class Decomposition:
    """Parts of an affine transform: ``x -> R Z S (x - center) + center + translation``.

    ``rotation`` is (rx, ry, rz) in degrees with R = Rz Ry Rx, ``shear`` is (xy, xz, yz) of the unit
    upper triangular Z, ``scale`` the diagonal of S.
    """

    translation: Tuple[float, float, float]
    rotation: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    shear: Tuple[float, float, float]
    center: Tuple[float, float, float]

    def matrix(self) -> np.ndarray:
        return compose(self.translation, self.rotation, self.scale, self.shear, self.center)

    def record(self) -> Dict[str, Any]:
        return {"matrix": self.matrix().tolist(), "translation_mm": list(self.translation),
                "rotation_deg": list(self.rotation), "scale": list(self.scale), "shear": list(self.shear),
                "center_mm": list(self.center), "order": "translate, center, rotate Rz Ry Rx, shear, scale"}


def compose(translation=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1), shear=(0, 0, 0),
            center=(0, 0, 0)) -> np.ndarray:
    """4x4 matrix from typed values (see :class:`Decomposition`); a zero or negative scale is refused."""
    t, r, s = _vec3(translation, "translation"), _vec3(rotation, "rotation"), _vec3(scale, "scale")
    h, c = _vec3(shear, "shear"), _vec3(center, "center")
    if np.any(s == 0):
        raise ValueError("singular transform: a scale is zero")
    if np.any(s < 0):
        raise ValueError("mirror: a negative scale is not allowed")
    Z = np.array([[1.0, h[0], h[1]], [0.0, 1.0, h[2]], [0.0, 0.0, 1.0]])
    L = _rotation(*np.radians(r)) @ Z @ np.diag(s)
    M = np.eye(4)
    M[:3, :3] = L
    M[:3, 3] = t + c - L @ c
    return M


def decompose(matrix, center=(0, 0, 0)) -> Decomposition:
    """Exact inverse of :func:`compose` for a proper (not mirrored, not singular) matrix."""
    M = _matrix(matrix, "matrix")
    c = _vec3(center, "center")
    L = M[:3, :3]
    if np.linalg.det(L) < 0:
        raise ValueError("mirror: the matrix has a negative determinant")
    Q, U = np.linalg.qr(L)
    sign = np.where(np.diag(U) < 0, -1.0, 1.0)
    Q, U = Q * sign, U * sign[:, None]
    s = np.diag(U).copy()
    Z = U / s
    rz = math.atan2(Q[1, 0], Q[0, 0]) if math.hypot(Q[0, 0], Q[1, 0]) > 1e-12 else 0.0
    B = _rotation(0, 0, rz).T @ Q  # = Ry Rx: stable at any angle, also at ry = +-90 degrees
    rx = math.atan2(-B[1, 2], B[1, 1])
    ry = math.atan2(-B[2, 0], B[0, 0])
    t = M[:3, 3] - c + L @ c
    return Decomposition(tuple(float(v) for v in t), tuple(math.degrees(v) for v in (rx, ry, rz)),
                         tuple(float(v) for v in s), (float(Z[0, 1]), float(Z[0, 2]), float(Z[1, 2])),
                         tuple(float(v) for v in c))


# --------------------------------------------------------------------------- sampling

def _shape3(shape) -> Tuple[int, int, int]:
    out = tuple(int(n) for n in shape)
    if len(out) != 3 or min(out) < 1:
        raise ValueError("the target shape must be 3 positive sizes, got %s" % (shape,))
    return out


def _grid_record(shape, affine) -> Dict[str, Any]:
    A = np.asarray(affine, dtype=float)
    return {"shape": [int(n) for n in shape], "affine": A.tolist(),
            "voxel_mm": np.sqrt((A[:3, :3] ** 2).sum(axis=0)).tolist()}


def _pull(affine, grid_affine, T) -> np.ndarray:
    """Target voxel indices to image voxel indices."""
    return _affine_inverse(affine) @ _affine_inverse(T) @ grid_affine


def _points(start: int, stop: int, shape) -> np.ndarray:
    """Voxel indices (3, n) of the flat positions ``start:stop``, first axis fastest."""
    n = np.arange(start, stop)
    return np.stack([n % shape[0], (n // shape[0]) % shape[1], n // (shape[0] * shape[1])]).astype(float)


def _coords(pull: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    c = pull[:3, :3] @ ijk + pull[:3, 3:4]
    half = np.round(c * 2.0) / 2.0
    return np.where(np.abs(c - half) < _SNAP, half, c)


def _axis_taps(x: np.ndarray, order: int):
    """First voxel and the weights along one axis."""
    if order == 0:
        return np.floor(x + 0.5).astype(np.intp), [None]
    base = np.floor(x)
    f = x - base
    if order == 1:
        return base.astype(np.intp), [1.0 - f, f]
    f2, f3 = f * f, f * f * f
    w = [-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f,
         0.5 * f3 - 0.5 * f2]
    return base.astype(np.intp) - 1, w


def _resample(image: np.ndarray, pull: np.ndarray, shape, order: int, fill, dtype) -> np.ndarray:
    """``image`` (x, y, z, t) at the target voxels; returns (x, y, z, t) on the target grid."""
    src = image.shape[:3]
    nt = image.shape[3]
    total = int(np.prod(shape))
    out = np.empty((total, nt), dtype=dtype, order="F")
    layout = "F" if image.flags.f_contiguous else "C"
    strides = (1, src[0], src[0] * src[1]) if layout == "F" else (src[1] * src[2], src[2], 1)
    finite = [True] * nt
    if order and np.issubdtype(image.dtype, np.floating):
        finite = [bool(np.isfinite(image[..., t]).all()) for t in range(nt)]
    for start in range(0, total, _CHUNK):
        stop = min(start + _CHUNK, total)
        c = _coords(pull, _points(start, stop, shape))
        inside = np.ones(stop - start, dtype=bool)
        for a in range(3):
            inside &= (c[a] >= -0.5) & (c[a] < src[a] - 0.5)
        outside = ~inside
        c[:, outside] = 0.0
        offsets, weights = [], []
        for a in range(3):
            base, w = _axis_taps(c[a], order)
            offsets.append([np.clip(base + k, 0, src[a] - 1) * strides[a] for k in range(len(w))])
            weights.append(w)
        taps = []
        for i, j, k in itertools.product(*(range(len(w)) for w in weights)):
            idx = offsets[0][i] + offsets[1][j] + offsets[2][k]
            weight = None if order == 0 else weights[0][i] * weights[1][j] * weights[2][k]
            taps.append((idx, weight))
        for t in range(nt):
            vol = image[..., t].ravel(order=layout)
            if order == 0:
                vals = vol.take(taps[0][0]).astype(dtype)
            else:
                acc = np.zeros(stop - start)
                with np.errstate(invalid="ignore"):
                    for idx, weight in taps:
                        part = weight * vol.take(idx)
                        # a NaN voxel with weight zero must not spread
                        acc += part if finite[t] else np.where(weight != 0, part, 0.0)
                vals = acc.astype(dtype)
            vals[outside] = fill
            out[start:stop, t] = vals
    return out.reshape(tuple(shape) + (nt,), order="F")


@dataclass
class Sampled:
    """An image on the target grid."""

    data: np.ndarray
    order: int
    fill: float
    matrix: np.ndarray
    source_grid: Dict[str, Any]
    target_grid: Dict[str, Any]
    reasons: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        return {"matrix": self.matrix.tolist(), "order": self.order,
                "fill": float(self.fill) if math.isfinite(self.fill) else None,
                "source_grid": self.source_grid, "target_grid": self.target_grid, "reasons": list(self.reasons)}


def sample(image, affine, shape, grid_affine, transform=None, order: int = 1, fill: float = np.nan) -> Sampled:
    """Interpolate a 3D or 4D ``image`` once onto the grid (``shape``, ``grid_affine``).

    ``order`` 0 is nearest, 1 trilinear, 3 cubic convolution (Catmull-Rom). The result is float
    (at least float32), so that the fill value and interpolated values fit.
    """
    arr = np.asarray(image)
    if arr.ndim not in (3, 4) or arr.size == 0:
        raise ValueError("image must be a non-empty 3D or 4D array, got shape %s" % (arr.shape,))
    if np.iscomplexobj(arr):
        raise ValueError("complex images are not supported")
    if order not in (0, 1, 3):
        raise ValueError("order must be 0, 1 or 3")
    A, G = _matrix(affine, "affine"), _matrix(grid_affine, "grid_affine")
    shape = _shape3(shape)
    T = chain(transform)
    dtype = np.result_type(arr.dtype, np.float32)
    four = arr if arr.ndim == 4 else arr[..., None]
    data = _resample(four, _pull(A, G, T), shape, order, fill, dtype)
    if arr.ndim == 3:
        data = data[..., 0]
    return Sampled(data, int(order), float(fill), T, _grid_record(arr.shape[:3], A), _grid_record(shape, G))


# --------------------------------------------------------------------------- labels

def _labels_array(labels) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 3 or arr.size == 0:
        raise ValueError("labels must be a non-empty 3D array, got shape %s" % (arr.shape,))
    if arr.dtype == bool:
        return arr.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        return arr
    if np.issubdtype(arr.dtype, np.floating) and np.isfinite(arr).all() and np.array_equal(arr, np.rint(arr)):
        return arr.astype(np.int32)
    raise ValueError("labels must hold whole numbers")


def _voxel_volume(affine: np.ndarray) -> float:
    """mm3 of one voxel: the triple product of its edges (exact on axis-aligned grids, unlike an LU determinant)."""
    a, b, c = affine[:3, :3].T
    return abs(float(a @ np.cross(b, c)))


def _count(arr: np.ndarray) -> Dict[int, int]:
    """Voxels per non-zero value, from runs of equal values (fast on label volumes, any value size)."""
    flat = arr.ravel(order="K")
    values, lengths = [], []
    step = 1 << 22
    for start in range(0, flat.size, step):
        part = flat[start:start + step]
        first = np.concatenate(([0], np.flatnonzero(part[1:] != part[:-1]) + 1))
        values.append(part[first])
        lengths.append(np.diff(np.append(first, part.size)))
    v, n = np.concatenate(values), np.concatenate(lengths)
    keep = v != 0
    uniq, inv = np.unique(v[keep], return_inverse=True)
    total = np.bincount(inv.ravel(), weights=n[keep], minlength=uniq.size)
    return {int(u): int(c) for u, c in zip(uniq, total)}


@dataclass
class LabelResult:
    """Labels on the target grid and the table per label (volumes in the world of each grid)."""

    labels: np.ndarray
    table: List[Dict[str, Any]]
    matrix: np.ndarray
    source_grid: Dict[str, Any]
    target_grid: Dict[str, Any]
    reasons: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        return {"matrix": self.matrix.tolist(), "order": 0, "source_grid": self.source_grid,
                "target_grid": self.target_grid, "labels": [dict(row) for row in self.table],
                "reasons": list(self.reasons)}


def resample_labels(labels, affine, shape, grid_affine, transform=None) -> LabelResult:
    """Nearest-neighbor resampling of a label volume: integer type kept, 0 outside, no new values."""
    arr = _labels_array(labels)
    A, G = _matrix(affine, "affine"), _matrix(grid_affine, "grid_affine")
    shape = _shape3(shape)
    T = chain(transform)
    out = _resample(arr[..., None], _pull(A, G, T), shape, 0, 0, arr.dtype)[..., 0]
    before, after = _count(arr), _count(out)
    vs, vt = _voxel_volume(A), _voxel_volume(G)
    table = [{"label": k, "voxels_source": n, "mm3_source": n * vs, "voxels_target": after.get(k, 0),
              "mm3_target": after.get(k, 0) * vt, "vanished": k not in after} for k, n in sorted(before.items())]
    gone = [row["label"] for row in table if row["vanished"]]
    reasons = ["labels without any voxel on the target grid: %s" % ", ".join(map(str, gone))] if gone else []
    return LabelResult(out, table, T, _grid_record(arr.shape, A), _grid_record(shape, G), reasons)


def labels_on_scan(labels, affine, shape, grid_affine, atlas_to_anatomy=None,
                   scan_to_anatomy=None) -> LabelResult:
    """Atlas labels on the functional grid (``shape``, ``grid_affine``) from the original atlas.

    Both transforms are composed first, so the labels are read once, by nearest neighbor.
    None means that the two worlds are the same.
    """
    through = chain(atlas_to_anatomy, scan_to_anatomy=scan_to_anatomy)
    return resample_labels(labels, affine, shape, grid_affine, transform=through)


@dataclass
class Coverage:
    """Per label, the mean share of its target voxels that the label really fills (None: no voxel)."""

    shares: Dict[int, Optional[float]]
    per_axis: int
    matrix: np.ndarray
    source_grid: Dict[str, Any]
    target_grid: Dict[str, Any]
    reasons: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        return {"matrix": self.matrix.tolist(), "order": 0, "per_axis": self.per_axis,
                "source_grid": self.source_grid, "target_grid": self.target_grid,
                "coverage": [{"label": k, "share": v} for k, v in sorted(self.shares.items())],
                "reasons": list(self.reasons)}


def coverage(labels, affine, shape, grid_affine, transform=None, per_axis: int = 3) -> Coverage:
    """Sub-sample every target voxel ``per_axis`` times along each axis and count the label it was given."""
    if int(per_axis) < 1:
        raise ValueError("per_axis must be at least 1")
    per_axis = int(per_axis)
    arr = _labels_array(labels)
    A, G = _matrix(affine, "affine"), _matrix(grid_affine, "grid_affine")
    shape = _shape3(shape)
    T = chain(transform)
    pull = _pull(A, G, T)
    source = arr[..., None]
    center = _resample(source, pull, shape, 0, 0, arr.dtype)[..., 0]
    hits = np.zeros(shape, dtype=np.int32)
    offsets = [(k + 0.5) / per_axis - 0.5 for k in range(per_axis)]
    for offset in itertools.product(offsets, repeat=3):
        shift = np.eye(4)
        shift[:3, 3] = offset
        hits += _resample(source, pull @ shift, shape, 0, 0, arr.dtype)[..., 0] == center
    mask = center != 0
    uniq, inv = np.unique(center[mask], return_inverse=True)
    inv = inv.ravel()
    mean = np.bincount(inv, weights=hits[mask] / float(per_axis ** 3), minlength=uniq.size)
    mean /= np.maximum(np.bincount(inv, minlength=uniq.size), 1)
    found = {int(u): float(m) for u, m in zip(uniq, mean)}
    shares = {k: found.get(k) for k in sorted(_count(arr))}
    gone = [k for k, v in shares.items() if v is None]
    reasons = ["labels without any voxel on the target grid: %s" % ", ".join(map(str, gone))] if gone else []
    return Coverage(shares, per_axis, T, _grid_record(arr.shape, A), _grid_record(shape, G), reasons)


# --------------------------------------------------------------------------- transform from two masks

def _mask(value, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError("%s must be a 3D volume" % name)
    arr = arr > 0
    if not arr.any():
        raise ValueError("%s is empty" % name)
    return arr


class _Shape:
    """A mask with its affine, bounding box and world moments."""

    def __init__(self, mask: np.ndarray, affine: np.ndarray):
        self.mask, self.affine = mask, affine
        idx = np.array(np.nonzero(mask), dtype=float)
        self.lo = idx.min(axis=1).astype(int)
        self.hi = idx.max(axis=1).astype(int) + 1
        A = affine[:3, :3]
        mean = idx.mean(axis=1)
        d = idx - mean[:, None]
        cov = d @ d.T / idx.shape[1] + np.eye(3) / 12.0  # each voxel is a small box, not a point
        self.center = A @ mean + affine[:3, 3]
        self.cov = A @ cov @ A.T
        self.voxel = np.sqrt((A ** 2).sum(axis=0))
        self.size = float(idx.shape[1] * abs(np.linalg.det(A))) ** (1.0 / 3.0)
        corners = np.array(list(itertools.product(*zip(self.lo - 0.5, self.hi - 0.5))))
        self.corners = corners @ A.T + affine[:3, 3]


def _smooth(vol: np.ndarray, sigma) -> np.ndarray:
    """Separable Gaussian smoothing with zeros beyond the edges."""
    for axis, s in enumerate(sigma):
        r = int(math.ceil(3 * s))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        k /= k.sum()
        src = np.moveaxis(vol, axis, 0)
        dst = np.zeros_like(src)
        n = src.shape[0]
        for j, w in zip(range(-r, r + 1), k):
            if abs(j) < n:
                dst[max(j, 0):n + min(j, 0)] += w * src[max(-j, 0):n + min(-j, 0)]
        vol = np.moveaxis(dst, 0, axis)
    return vol


def _level(shape: _Shape, spacing: float):
    """Block-averaged, smoothed copy of the mask near ``spacing`` mm, padded with zeros, and its affine."""
    f = np.maximum((spacing / shape.voxel).astype(int), 1)
    sigma = np.maximum(0.7 * spacing / (shape.voxel * f), 0.5)
    pad = np.ceil(3 * sigma).astype(int) + 2
    n = -(-(shape.hi - shape.lo) // f) + 2 * pad
    big = np.zeros(tuple(n * f), dtype=np.float32)
    crop = shape.mask[tuple(slice(a, b) for a, b in zip(shape.lo, shape.hi))]
    big[tuple(slice(p * k, p * k + m) for p, k, m in zip(pad, f, crop.shape))] = crop
    small = big.reshape(n[0], f[0], n[1], f[1], n[2], f[2]).mean(axis=(1, 3, 5), dtype=np.float64)
    grid = np.diag(np.append(f, 1.0))
    grid[:3, 3] = shape.lo - pad * f + (f - 1) / 2.0
    return _smooth(small, sigma), shape.affine @ grid


def _linear_at(table: np.ndarray, dims, coords: np.ndarray) -> np.ndarray:
    """Trilinear values (n, m) of a (voxels, m) table at voxel coords (n, 3); 0 outside."""
    base = np.floor(coords).astype(np.intp)
    frac = coords - base
    ok = np.all((base >= 0) & (base < np.array(dims) - 1), axis=1)
    base[~ok] = 0
    flat = (base[:, 0] * dims[1] + base[:, 1]) * dims[2] + base[:, 2]
    strides = (dims[1] * dims[2], dims[2], 1)
    out = np.zeros((len(coords), table.shape[1]))
    for corner in itertools.product((0, 1), repeat=3):
        w = np.ones(len(coords))
        for a in range(3):
            w *= frac[:, a] if corner[a] else 1.0 - frac[:, a]
        out += w[:, None] * table.take(flat + sum(c * s for c, s in zip(corner, strides)), axis=0)
    out[~ok] = 0.0
    return out


class _Level:
    """One resolution: sample points of the fixed mask and the moving mask with its gradient."""

    def __init__(self, moving: _Shape, fixed: _Shape, divisions: int, limit: int):
        self.spacing = fixed.size / divisions
        fvol, faff = _level(fixed, self.spacing)
        inv = _affine_inverse(faff)
        corners = fixed.corners @ inv[:3, :3].T + inv[:3, 3]
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        margin = 0.35 * (hi - lo) + 2
        lo, hi = np.floor(lo - margin).astype(int), np.ceil(hi + margin).astype(int) + 1
        dims = hi - lo
        total = int(np.prod(dims))
        pick = np.arange(total)
        if total > limit:
            pick = np.sort(np.random.default_rng(0).choice(total, limit, replace=False))
        ijk = np.array(np.unravel_index(pick, tuple(dims))).T + lo
        self.target = np.zeros(len(ijk))
        ok = np.all((ijk >= 0) & (ijk < np.array(fvol.shape)), axis=1)
        self.target[ok] = fvol[tuple(ijk[ok].T)]
        self.points = ijk @ faff[:3, :3].T + faff[:3, 3]

        mvol, maff = _level(moving, moving.size / divisions)
        self.to_voxel = _affine_inverse(maff)
        self.dims = mvol.shape
        grad = np.stack(np.gradient(mvol), axis=-1).reshape(-1, 3) @ self.to_voxel[:3, :3]
        self.table = np.concatenate([mvol.reshape(-1, 1), grad], axis=1)

    def values(self, T: np.ndarray, columns: int = 4) -> np.ndarray:
        """Moving value (and world gradient) seen from each fixed point through ``T``."""
        P = self.to_voxel @ _affine_inverse(T)
        return _linear_at(self.table[:, :columns], self.dims, self.points @ P[:3, :3].T + P[:3, 3])

    def dice(self, T: np.ndarray) -> float:
        a, b = self.values(T, 1)[:, 0] > 0.5, self.target > 0.5
        total = int(a.sum()) + int(b.sum())
        return 2.0 * int((a & b).sum()) / total if total else 0.0


@dataclass
class _State:
    """``x -> L (x - c) + d + t`` with L = R diag(s), or a free L for the 12-parameter model."""

    model: str
    c: np.ndarray
    d: np.ndarray
    t: np.ndarray
    R: np.ndarray
    s: np.ndarray

    @property
    def size(self) -> int:
        return {"rigid": 6, "similarity": 7, "affine": 9, "affine12": 12}[self.model]

    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        L = self.R if self.model == "affine12" else self.R * self.s
        M[:3, :3] = L
        M[:3, 3] = self.d + self.t - L @ self.c
        return M

    def step(self, delta: np.ndarray) -> "_State":
        t = self.t + delta[:3]
        R, s = self.R, self.s
        if self.model == "affine12":
            R = (np.eye(3) + delta[3:].reshape(3, 3)) @ R
        else:
            angle = float(np.linalg.norm(delta[3:6]))
            if angle > 0:
                x, y, z = delta[3:6] / angle
                K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                R = (np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K) @ R
            if self.model == "similarity":
                s = s * math.exp(float(np.clip(delta[6], -0.5, 0.5)))
            elif self.model == "affine":
                s = s * np.exp(np.clip(delta[6:9], -0.5, 0.5))
        return _State(self.model, self.c, self.d, t, R, s)


def _refine(state: _State, level: _Level, corners: np.ndarray, iterations: int):
    """Levenberg-Marquardt on the squared difference of the smoothed masks."""
    X = level.points
    values = level.values(state.matrix())
    residual = values[:, 0] - level.target
    cost = float(residual @ residual)
    damping, count, converged = 1e-2, 0, False
    hom = np.concatenate([corners, np.ones((len(corners), 1))], axis=1)
    while count < iterations and not converged:
        count += 1
        P = _affine_inverse(state.matrix())
        J = np.empty((len(X), state.size))
        for k in range(state.size):
            delta = np.zeros(state.size)
            delta[k] = 1e-6
            dP = (_affine_inverse(state.step(delta).matrix()) - P) / 1e-6
            J[:, k] = np.einsum("ij,ij->i", values[:, 1:], X @ dP[:3, :3].T + dP[:3, 3])
        H, g = J.T @ J, J.T @ residual
        floor = 1e-9 * max(float(np.trace(H)), 1e-12)
        while True:
            delta = np.linalg.solve(H + damping * np.diag(np.diag(H)) + floor * np.eye(len(H)), -g)
            trial = state.step(delta)
            T = trial.matrix()
            if np.linalg.det(T[:3, :3]) > 1e-6:  # never a mirror
                trial_values = level.values(T)
                r = trial_values[:, 0] - level.target
                if float(r @ r) < cost:
                    moved = np.abs(hom @ (T - state.matrix()).T).max()
                    state, values, residual, cost = trial, trial_values, r, float(r @ r)
                    damping = max(damping / 3.0, 1e-6)
                    converged = bool(moved < 0.02 * level.spacing)
                    break
            damping *= 8.0
            if damping > 1e6:  # no step lowers the difference any more
                converged = True
                break
    return state, count, converged


def _proper_axes(cov: np.ndarray) -> np.ndarray:
    V = np.linalg.eigh(cov)[1][:, ::-1]
    if np.linalg.det(V) < 0:
        V = V * np.array([1.0, 1.0, -1.0])
    return V


def _angle(R: np.ndarray) -> float:
    """Rotation angle (degrees) away from the scanner axes."""
    U, _, Vt = np.linalg.svd(R)
    return math.degrees(math.acos(float(np.clip((np.trace(U @ Vt) - 1) / 2, -1, 1))))


def _starts(model: str, moving: _Shape, fixed: _Shape) -> List[_State]:
    """Centers of mass matched; scanner axes and every proper matching of the principal axes."""
    Vm, Vf = _proper_axes(moving.cov), _proper_axes(fixed.cov)
    rotations = [np.eye(3)]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            Q = np.zeros((3, 3))
            Q[list(perm), [0, 1, 2]] = signs
            if np.linalg.det(Q) > 0:
                rotations.append(Vf @ Q @ Vm.T)
    out = []
    for R in rotations:
        ratio = np.diag(R.T @ fixed.cov @ R) / np.diag(moving.cov)
        if model == "rigid":
            s = np.ones(3)
        elif model == "similarity":
            s = np.full(3, (np.linalg.det(fixed.cov) / np.linalg.det(moving.cov)) ** (1.0 / 6.0))
        else:
            s = np.sqrt(ratio)
        out.append(_State(model, moving.center, fixed.center, np.zeros(3), R, s))
    return out


def _grid_dice(moving: _Shape, fixed: _Shape, T: np.ndarray) -> float:
    """Dice on the fixed grid, the moving mask resampled by nearest neighbor."""
    pull = _pull(moving.affine, fixed.affine, T)
    warped = _resample(moving.mask[..., None], pull, fixed.mask.shape, 0, False, bool)[..., 0]
    total = int(np.count_nonzero(warped)) + int(np.count_nonzero(fixed.mask))
    return 2.0 * int(np.count_nonzero(warped & fixed.mask)) / total


@dataclass
class MaskAffine:
    """Transform from the world of the moving mask to the world of the fixed mask."""

    matrix: np.ndarray
    model: str
    dice_before: float
    dice_after: float
    iterations: int
    converged: bool
    far_off: bool
    source_grid: Dict[str, Any]
    target_grid: Dict[str, Any]
    reasons: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        return {"matrix": self.matrix.tolist(), "model": self.model, "order": "moving world to fixed world",
                "dice_before": self.dice_before, "dice_after": self.dice_after, "iterations": self.iterations,
                "converged": self.converged, "far_off": self.far_off, "source_grid": self.source_grid,
                "target_grid": self.target_grid, "reasons": list(self.reasons)}


def mask_affine(moving, moving_affine, fixed, fixed_affine, model: str = "affine") -> MaskAffine:
    """Fit the transform that lays the ``moving`` mask on the ``fixed`` mask.

    ``model``: "rigid" (6 parameters), "similarity" (7), "affine" (9: translation, rotation, one scale per
    axis of the moving world) or "affine12". The result never mirrors. Below a Dice of 0.5 it is still
    returned, with ``far_off`` set.
    """
    if model not in MODELS:
        raise ValueError("model must be one of %s" % ", ".join(MODELS))
    m = _Shape(_mask(moving, "moving mask"), _matrix(moving_affine, "moving_affine"))
    f = _Shape(_mask(fixed, "fixed mask"), _matrix(fixed_affine, "fixed_affine"))
    coarse = _Level(m, f, 12, 30000)
    starts = _starts("affine" if model == "affine12" else model, m, f)  # 12 are freed after the coarse level
    scored = sorted(((coarse.dice(s.matrix()), _angle(s.R), i) for i, s in enumerate(starts)),
                    key=lambda x: (-x[0], x[1]))
    chosen = [i for _, _, i in scored[:6]]
    if 0 not in chosen:
        chosen.append(0)  # the scanner axes
    iterations, fits = 0, []
    for i in chosen:
        state, count, converged = _refine(starts[i], coarse, m.corners, 30)
        iterations += count
        fits.append((coarse.dice(state.matrix()), _angle(state.matrix()[:3, :3]), state, converged))
    best = max(x[0] for x in fits)
    # equal overlap (a symmetric shape): the rotation nearest to the scanner axes
    _, _, state, converged = min((x for x in fits if x[0] >= best - 0.005), key=lambda x: x[1])
    if model == "affine12":
        state = _State("affine12", state.c, state.d, state.t, state.R * state.s, np.ones(3))
    for divisions, limit in ((24, 60000), (48, 120000)):
        state, count, converged = _refine(state, _Level(m, f, divisions, limit), m.corners, 30)
        iterations += count
    T = state.matrix()
    before, after = _grid_dice(m, f, np.eye(4)), _grid_dice(m, f, T)
    far = after < _FAR_OFF
    reasons = []
    if far:
        reasons.append("far off: Dice %.3f is below %.1f" % (after, _FAR_OFF))
    if not converged:
        reasons.append("the iteration limit was reached before the fit settled")
    return MaskAffine(T, model, before, after, iterations, converged, far, _grid_record(m.mask.shape, m.affine),
                      _grid_record(f.mask.shape, f.affine), reasons)
