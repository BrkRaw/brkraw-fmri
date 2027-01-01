"""Spatial ICA of one subject and removal of noise components (numpy only).

The input is one already cleaned 4D series (x, y, z, n), or several on the same grid: nothing is
filtered or regressed here. ``keep`` marks the volumes that count; a left-out volume never
enters a result, whatever it holds.

Each voxel of the mask is centered and divided by its sd per scan over the kept volumes, and the
scans are joined in time (k kept volumes). A voxel that is constant or not finite in any scan is
left out and counted. The mean over the voxels of every volume is taken out, and the k x k
covariance in time, summed over chunks of voxels, reduces the data to C components, which are
whitened. Symmetric FastICA with the tanh nonlinearity then turns them into maps that are as
independent over voxels as it finds.

Units: a map is z = value / sd of the map (dimensionless, not a p-value); a time course is in
standardized units.

Explained variance: the maps are uncorrelated over voxels, but the time courses need not be
orthogonal. The value of a component is the sum of squares of its own part (map times time
course), in percent of the sum of squares of the standardized data. Because the maps are
uncorrelated, these parts add up to the variance kept by the reduction to C components, also
when time courses are correlated. The mean over the voxels of every volume belongs to no
component; its share is given apart.

Another seed or number of components can give other components. No component is graded or
called significant, and none is marked as noise here: the person does that.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _tick
from .metrics import _mask3
from .rest import _UNCHECKED, _keep, _plain, _prepare

__all__ = ["ICA", "Denoised", "NotConverged", "decompose", "remove"]

_CHUNK = 4096  # voxels handled at once
_ICA_CHUNK = 16384  # voxels of the reduced data handled at once
_MAX_COMPONENTS = 100
_MAX_ITERATIONS = 1000
_TOLERANCE = 1e-4
_RANK = 1e-10  # an eigenvalue this small against the largest one is no dimension of the data
EXPLAINED = (
    "sum of squares of the component's own part (map times time course) in percent of the sum of "
    "squares of the standardized data; the maps are uncorrelated over voxels, so the parts add up "
    "to the variance kept by the reduction, although the time courses need not be orthogonal; "
    "the mean over voxels of every volume belongs to no component")
NOTE = "another seed or number of components can give other components"


class NotConverged(RuntimeError):
    """FastICA did not reach the tolerance; there is no result.

    ``iterations`` is the number run and ``change`` the last change reached.
    """

    def __init__(self, iterations: int, change: float):
        super().__init__(
            "ICA did not converge: %d iterations, last change %.3g (tolerance %g); another seed "
            "or number of components may converge" % (iterations, change, _TOLERANCE))
        self.iterations = iterations
        self.change = change


@dataclass
class ICA:
    """Components ordered by explained variance.

    ``maps`` is (C, x, y, z) z values, NaN outside ``voxels``. ``time_courses`` holds one
    (n, C) array per scan, NaN at left-out volumes. ``explained`` (percent) is defined in the
    module docstring.
    """

    names: list  # one per scan
    maps: np.ndarray
    time_courses: list
    explained: np.ndarray
    voxels: np.ndarray  # (x, y, z) bool: the voxels used
    keep: list  # one bool array per scan
    info: dict

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="ica", explained_variance_percent=self.explained,
            explained_variance_definition=EXPLAINED, note=NOTE,
            scans=[{"name": n, "volumes": k.size, "volumes_kept": int(k.sum()),
                    "left_out_volumes": np.flatnonzero(~k), "time_courses": t}
                   for n, k, t in zip(self.names, self.keep, self.time_courses)])
        return _plain(out)


@dataclass
class Denoised:
    """``data`` is the series of one scan without the parts of the noise components."""

    data: np.ndarray
    info: dict

    def record(self) -> dict:
        return _plain(self.info)


def _scan_input(scans, keep):
    """``(names, series, keep per scan)``."""
    if hasattr(scans, "items"):
        names, series = [str(n) for n in scans], [np.asarray(v) for v in scans.values()]
        single = False
    else:
        single = not isinstance(scans, (list, tuple))
        series = [np.asarray(s) for s in ([scans] if single else scans)]
        names = ["scan %d" % (i + 1) for i in range(len(series))]
    if not series:
        raise ValueError("no scan given")
    if any(s.ndim != 4 for s in series):
        raise ValueError("data must be 4D (x, y, z, t)")
    if any(s.shape[:3] != series[0].shape[:3] for s in series):
        raise ValueError("all scans must be on the same grid")
    if keep is None:
        keeps = [None] * len(series)
    elif hasattr(keep, "items"):
        unknown = [n for n in keep if str(n) not in names]
        if unknown:
            raise ValueError("keep names unknown scans: %s" % unknown)
        by_name = {str(n): v for n, v in keep.items()}
        keeps = [by_name.get(n) for n in names]
    elif single:
        keeps = [keep]
    else:
        keeps = list(keep)
        if len(keeps) != len(series):
            raise ValueError("keep must have one entry per scan (%d)" % len(series))
    return names, series, [_keep(k, s.shape[3]) for k, s in zip(keeps, series)]


def _standardized(series, keeps, where):
    """Yield ``(start, rows, finite, varying)`` over chunks of the voxels ``where``.

    ``rows`` is (chunk, k): every scan centered and divided by its sd over its kept volumes,
    joined in time. It is meaningful only where ``varying`` (in every scan).
    """
    k = sum(int(v.sum()) for v in keeps)
    for a in range(0, where[0].size, _CHUNK):
        index = tuple(w[a : a + _CHUNK] for w in where)
        size = index[0].size
        rows = np.empty((size, k))
        finite, varying = np.ones(size, dtype=bool), np.ones(size, dtype=bool)
        at = 0
        for data, keep in zip(series, keeps):
            y, ok, moves = _prepare(data[index], keep)
            finite &= ok
            varying &= moves
            m = int(keep.sum())
            part = rows[:, at : at + m]
            part[:] = y if m == keep.size else y[:, keep]
            sd = np.sqrt(np.einsum("ij,ij->i", part, part) / m)
            part /= np.where(sd > 0, sd, 1.0)[:, None]
            at += m
        yield a, rows, finite, varying


def _decorrelate(w: np.ndarray) -> np.ndarray:
    """(w w^T)^-1/2 w."""
    u, _s, vt = np.linalg.svd(w)
    return u @ vt


def _fastica(z: np.ndarray, seed: int, progress, cancel):
    """``(unmixing (C, C), iterations, last change)`` of whitened (C, voxels) ``z``."""
    c, v = z.shape
    w = _decorrelate(np.random.default_rng(seed).standard_normal((c, c)))
    change = np.inf
    for iteration in range(1, _MAX_ITERATIONS + 1):
        _tick(progress, cancel, "ica", 0.7 + 0.3 * (iteration - 1) / _MAX_ITERATIONS)
        product = np.zeros((c, c))
        slope = np.zeros(c)
        for a in range(0, v, _ICA_CHUNK):
            block = z[:, a : a + _ICA_CHUNK]
            g = np.tanh(w @ block)
            product += g @ block.T
            slope += block.shape[1] - np.einsum("ij,ij->i", g, g)
        new = _decorrelate((product - slope[:, None] * w) / v)
        change = float(np.max(np.abs(np.abs(np.einsum("ij,ij->i", new, w)) - 1.0)))
        w = new
        if change < _TOLERANCE:
            return w, iteration, change
    raise NotConverged(_MAX_ITERATIONS, change)


def decompose(scans, tr: float, mask, components: int = 20, seed: int = 0, keep=None,
              progress=None, cancel=None) -> ICA:
    """Spatial ICA of one 4D series or of several on the same grid.

    ``scans``: an array (x, y, z, n), a sequence of them or a mapping name -> array. ``tr`` (s)
    is stored. ``mask`` is 3D (None: every voxel). ``keep``: a boolean array per volume for one
    scan; for several, one entry (array or None) per scan, as a sequence or a mapping by name.
    ``components``: 2 to the smaller of 100 and k - 1, k the kept volumes of all scans.

    The same input and ``seed`` give the same output. Raises :class:`NotConverged` when FastICA
    does not converge, ValueError for a refused input and ``Cancelled`` on ``cancel``.
    """
    names, series, keeps = _scan_input(scans, keep)
    m = _mask3(series[0], mask)
    if not (tr > 0 and np.isfinite(tr)):
        raise ValueError("tr must be positive")
    if seed is None or int(seed) != seed or not 0 <= seed < 2**32:
        raise ValueError("seed must be a whole number from 0 to 2^32 - 1")
    k = sum(int(v.sum()) for v in keeps)
    limit = min(_MAX_COMPONENTS, k - 1)
    if int(components) != components or not 2 <= components <= limit:
        raise ValueError(
            "components %s refused: give a whole number from 2 to %d (the smaller of %d and the "
            "%d kept volumes minus 1)" % (components, limit, _MAX_COMPONENTS, k))
    c, seed = int(components), int(seed)
    where = np.nonzero(m)
    size = where[0].size

    valid = np.zeros(size, dtype=bool)
    gram = np.zeros((k, k))
    total = np.zeros(k)
    left_nan = left_constant = 0
    for a, rows, finite, varying in _standardized(series, keeps, where):
        _tick(progress, cancel, "ica", 0.4 * a / size)
        valid[a : a + varying.size] = varying
        left_nan += int((~finite).sum())
        left_constant += int((finite & ~varying).sum())
        rows = rows[varying]
        gram += rows.T @ rows
        total += rows.sum(axis=0)
    v = int(valid.sum())
    if v <= c:
        raise ValueError(
            "%d components need more than %d voxels with a value; the mask has %d (%d with NaN, "
            "%d constant left out)" % (c, c, v, left_nan, left_constant))
    mean = total / v
    values, vectors = np.linalg.eigh(gram / v - np.outer(mean, mean))
    del gram
    values, vectors = values[::-1], vectors[:, ::-1]
    rank = int((values > _RANK * max(values[0], 0.0)).sum())
    if rank < c:
        raise ValueError(
            "%d components refused: the data have only %d dimensions; give 2 to %d"
            % (c, rank, rank))
    values, vectors = values[:c], vectors[:, :c].copy()

    used = tuple(w[valid] for w in where)
    whiten = (vectors / np.sqrt(values)).T
    z = np.empty((c, v))
    at = 0
    for a, rows, _finite, varying in _standardized(series, keeps, used):
        _tick(progress, cancel, "ica", 0.4 + 0.3 * a / v)
        rows -= mean
        z[:, at : at + varying.size] = whiten @ rows.T
        at += varying.size

    unmixing, iterations, change = _fastica(z, seed, progress, cancel)
    sources = unmixing @ z
    del z
    courses = (vectors * np.sqrt(values)) @ unmixing.T  # (k, C)
    sd = sources.std(axis=1)
    sources /= sd[:, None]
    courses *= sd
    sign = np.ones(c)
    for i in range(c):
        centered = sources[i] - sources[i].mean()
        if (centered**3).sum() < 0:
            sign[i] = -1.0
    sources *= sign[:, None]
    courses *= sign
    explained = 100.0 * (courses**2).sum(axis=0) / k
    order = np.argsort(-explained, kind="stable")
    explained, courses = explained[order], courses[:, order]

    voxels = np.zeros(m.shape, dtype=bool)
    voxels[used] = True
    maps = np.full((c,) + m.shape, np.nan, dtype=np.float32)
    for i, j in enumerate(order):
        maps[(i,) + used] = sources[j]
    time_courses = []
    at = 0
    for keep_scan in keeps:
        full = np.full((keep_scan.size, c), np.nan)
        kept = int(keep_scan.sum())
        full[keep_scan] = courses[at : at + kept]
        time_courses.append(full)
        at += kept
    info = {
        "method": "spatial ICA: voxels standardized per scan, scans joined in time, reduction "
                  "from the covariance in time, whitening, symmetric FastICA with tanh",
        "components": c, "seed": seed, "iterations": iterations, "last_change": change,
        "tolerance": _TOLERANCE, "max_iterations": _MAX_ITERATIONS, "tr": float(tr),
        "volumes": sum(s.shape[3] for s in series), "volumes_kept": k,
        "mask_voxels": size, "voxels_used": v, "left_out_nan": left_nan,
        "left_out_constant": left_constant,
        "volume_mean_percent": float(100.0 * (mean @ mean) / k),
        "map_unit": "z = value / sd of the map (dimensionless, not a p-value)",
        "time_course_unit": "standardized units",
        "literature": _UNCHECKED,
    }
    _tick(progress, cancel, "ica", 1.0)
    return ICA(names=names, maps=maps, time_courses=time_courses, explained=explained,
               voxels=voxels, keep=keeps, info=info)


def remove(data, result: ICA, noise, scan=0, progress=None, cancel=None) -> Denoised:
    """The series of one scan without the parts of the components listed in ``noise``.

    ``data`` (x, y, z, n) is the series of scan ``scan`` (index or name) of ``result``.
    ``noise`` holds component numbers counted from 0, as the first axis of ``result.maps``. All C
    time courses are fitted together to every voxel used by ``result`` on the kept volumes, with
    a constant, and only the parts of the listed components are subtracted. The input is not
    changed; the mean over the kept volumes, left-out volumes, voxels outside ``result.voxels``
    and voxels with NaN in a kept volume stay as they are. The degrees of freedom drop by the
    number removed.
    """
    data = np.asarray(data)
    if isinstance(scan, str):
        if scan not in result.names:
            raise ValueError("unknown scan %r" % scan)
        scan = result.names.index(scan)
    if not 0 <= scan < len(result.names):
        raise ValueError("scan must be from 0 to %d" % (len(result.names) - 1))
    keep = result.keep[scan]
    if data.shape != result.voxels.shape + (keep.size,):
        raise ValueError("data must have the shape %s of the scan"
                         % (result.voxels.shape + (keep.size,),))
    c = result.info["components"]
    noise = list(noise)
    if not noise:
        raise ValueError("no noise component listed")
    if any(int(i) != i or not 0 <= i < c for i in noise):
        raise ValueError("noise must hold component numbers from 0 to %d" % (c - 1))
    noise = sorted({int(i) for i in noise})
    design = result.time_courses[scan][keep]
    design = design - design.mean(axis=0)
    kept = design.shape[0]
    if kept <= c or np.linalg.matrix_rank(design) < c:
        raise ValueError(
            "the %d time courses cannot be fitted together on the %d kept volumes of this scan"
            % (c, kept))
    fit = np.linalg.pinv(design)  # (C, kept)
    out = np.array(data, dtype=np.result_type(data.dtype, np.float32), copy=True)
    where = np.nonzero(result.voxels)
    columns = np.flatnonzero(keep)
    skipped = 0
    for a in range(0, where[0].size, _CHUNK):
        _tick(progress, cancel, "remove noise components", a / where[0].size)
        index = tuple(w[a : a + _CHUNK] for w in where)
        rows = np.array(data[index], dtype=float)[:, columns]
        finite = np.isfinite(rows).all(axis=1)
        skipped += int((~finite).sum())
        rows = rows[finite]
        rows -= rows.mean(axis=1, keepdims=True)
        beta = rows @ fit.T[:, noise]
        x, y, z = (w[finite][:, None] for w in index)
        out[x, y, z, columns] -= beta @ design[:, noise].T
    _tick(progress, cancel, "remove noise components", 1.0)
    info = {
        "kind": "ica_noise_removed",
        "method": "all time courses fitted together per voxel on the kept volumes; only the "
                  "parts of the noise components subtracted; mean kept",
        "scan": result.names[scan], "components": c, "removed": noise,
        "number_removed": len(noise), "seed": result.info["seed"],
        "volumes": keep.size, "volumes_kept": kept,
        "left_out_volumes_unchanged": np.flatnonzero(~keep),
        "voxels_fitted": int(where[0].size) - skipped, "voxels_unchanged_nan": skipped,
        "note": "the degrees of freedom drop by the number removed; " + NOTE,
        "literature": _UNCHECKED,
    }
    return Denoised(data=out, info=info)
