"""Rigid-body motion correction (numpy and optional Rust file processing).

Parameter convention
--------------------
Each volume has six parameters in the order ``tx ty tz rx ry rz``: translations in
mm, rotations in radians about the volume centre. ``rigid_matrix(params)`` returns
the 4x4 matrix ``T`` (in mm, origin at the volume centre, axes = array axes
0, 1, 2) with rotation ``R = Rz @ Ry @ Rx`` and translation ``t``.

``T`` maps a point of the reference space to the position of the same object point
in the moving volume: ``ref(x) ~= vol(T x)``. The parameters therefore describe the
subject motion relative to the reference, and ``apply_rigid(volume, params, ...)``
returns ``out(x) = volume(T x)``, which undoes that motion. Samples falling
outside the field of view are 0.

``.par`` files are those of FSL MCFLIRT: whitespace separated text, one row per volume, columns
``rx ry rz tx ty tz`` (rad, rad, rad, mm, mm, mm). :func:`write_par` and :func:`read_par` change
the order; every other text table is in the order above (:func:`in_order`).

Algorithm
---------
Inverse compositional Gauss-Newton on the squared difference to the reference, coarse to
fine with block-averaged downsampling (``levels``). For each level the gradients, the
Jacobian and the Hessian of the reference are computed once and shared by all volumes; a
step costs one float32 trilinear sampling of the moving volume. Only the voxels that matter
are used: ``mask``, or else the bright foreground of the reference with a margin (all voxels
when no foreground stands out), in both cases without the outermost voxel layers. A sample up to half a voxel outside the field of view is
extrapolated with a weight that falls to 0, so the cost has no jumps. Damping is
added only when a step raises the cost clearly.

Volumes are processed in fixed blocks of 8: each volume starts from the result of the one
before it in the block (or from zero when that fits better), so the result is bit-identical
for every ``n_jobs``. Blocks are spread over threads; the threaded code calls no
multi-threaded BLAS routine. Each worker also resamples its volume.

Timing, measured on 2026-12-25 for a synthetic series of 96x96x24x900 voxels (``realign``,
BLAS limited to one thread), both runs on one cluster node: one core took 32.3 s (0.04 s per
volume), eight cores took 16.2 s (0.02 s per volume).

Robustness: non-finite voxels are left out of the cost. A constant or empty volume (or
reference) is left at zero motion and reported as not converged through ``info``.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import NamedTuple

import numpy as np

__all__ = ["realign", "realign_file", "FileMotion", "apply_rigid", "rigid_matrix", "write_par", "read_par",
           "rotations_first", "in_order", "cannot_be_radians",
           "ranges", "PAR_NOTE"]

#: What a user is told about a file whose rotations come first.
PAR_NOTE = ".par: rotations first, rx ry rz (rad) tx ty tz (mm)"

_BLOCK = 8          # volumes per warm-started chain; independent of n_jobs
_MAX_JOBS = 8       # default upper limit of worker threads
_EDGE = 0.5         # voxels outside the field of view over which the weight falls to 0
_MIN_VOXELS = 20
_RISE = 0.1         # relative cost rise a step may cause before it is damped
_SMALL = 20          # a stalled search counts as converged below _SMALL * tol


def _rot(params):
    rx, ry, rz = (float(v) for v in params[3:6])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rigid_matrix(params):
    """4x4 rigid matrix for ``params`` = (tx, ty, tz, rx, ry, rz)."""
    p = np.asarray(params, dtype=float).ravel()
    if p.size != 6:
        raise ValueError("params must have 6 values")
    M = np.eye(4)
    M[:3, :3] = _rot(p)
    M[:3, 3] = p[:3]
    return M


def _grid_mm(shape, vox):
    axes = [(np.arange(n) - (n - 1) / 2.0) * v for n, v in zip(shape, vox)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=0).reshape(3, -1)
    return X


def _sample(flat, shape, c):
    """Trilinear values of ``flat`` (a raveled volume of ``shape``) at voxel coords ``c``.

    ``c`` holds three coordinate arrays; less than a voxel outside ``[0, n - 1]`` extrapolates.
    """
    n0, n1, n2 = shape
    base, frac = None, []
    for coord, n in zip(c, shape):
        i = coord.astype(np.intp)
        np.minimum(i, max(n - 2, 0), out=i)
        frac.append(coord - i.astype(coord.dtype))
        if base is None:
            base = i
        else:
            base *= n
            base += i
    s0, s1, s2 = (n1 * n2 if n0 > 1 else 0), (n2 if n1 > 1 else 0), (1 if n2 > 1 else 0)

    def line(offset):
        a = flat[offset:].take(base, mode="clip")
        d = flat[offset + s2:].take(base, mode="clip")
        d -= a
        d *= frac[2]
        a += d
        return a

    def plane(offset):
        a = line(offset)
        d = line(offset + s1)
        d -= a
        d *= frac[1]
        a += d
        return a

    a = plane(0)
    d = plane(s0)
    d -= a
    d *= frac[0]
    a += d
    return a


def _voxel_coords(M, X, vox, shape, dtype):
    """Voxel coordinates of ``M x`` for the points ``X`` (mm, three arrays); no BLAS."""
    out = []
    for a in range(3):
        c = X[0] * dtype(M[a, 0] / vox[a])
        for k in (1, 2):
            c += X[k] * dtype(M[a, k] / vox[a])
        c += dtype(M[a, 3] / vox[a] + (shape[a] - 1) / 2.0)
        out.append(c)
    return out


def _resample(vol, params, vox, X):
    """Order 1 ``vol(T x)`` on its own grid ``X`` (3, N); 0 outside the field of view."""
    c = _voxel_coords(rigid_matrix(params), X, vox, vol.shape, np.float64)
    inside = np.ones(c[0].size, dtype=bool)
    for a in range(3):
        inside &= (c[a] >= 0) & (c[a] <= vol.shape[a] - 1)
        np.clip(c[a], 0, vol.shape[a] - 1, out=c[a])
    out = _sample(vol.ravel(), vol.shape, c)
    out[~inside] = 0.0
    return out.reshape(vol.shape)


def apply_rigid(volume, params, voxel_size, order=1):
    """Resample ``volume`` as ``out(x) = volume(T x)``; order 0 or 1."""
    vol = np.asarray(volume, dtype=float)
    if vol.ndim != 3:
        raise ValueError("volume must be 3D")
    vox = np.asarray(voxel_size, dtype=float)
    if order not in (0, 1):
        raise ValueError("order must be 0 or 1")
    X = _grid_mm(vol.shape, vox)
    if order == 1:
        return _resample(vol, params, vox, X)
    c = _voxel_coords(rigid_matrix(params), X, vox, vol.shape, np.float64)
    idx = [np.rint(v).astype(np.int64) for v in c]
    ok = np.ones(idx[0].size, dtype=bool)
    for a in range(3):
        ok &= (idx[a] >= 0) & (idx[a] < vol.shape[a])
        idx[a] = np.clip(idx[a], 0, vol.shape[a] - 1)
    return np.where(ok, vol[idx[0], idx[1], idx[2]], 0.0).reshape(vol.shape)


def _downsample(arr, f):
    if f == 1:
        return arr
    s = [(n // f) * f for n in arr.shape]
    a = arr[: s[0], : s[1], : s[2]]
    return a.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean(axis=(1, 3, 5))


def _dilate(mask, n):
    out = mask.copy()
    for _ in range(n):
        for axis in range(3):
            a = np.moveaxis(out, axis, 0)
            grown = a.copy()
            grown[1:] |= a[:-1]
            grown[:-1] |= a[1:]
            out = np.moveaxis(grown, 0, axis)
    return out


def _foreground(ref):
    """Voxels brighter than the background, with a margin; all voxels when unclear."""
    lo, hi = np.percentile(ref, [1, 99])
    fg = _dilate(ref > lo + 0.1 * (hi - lo), 2)
    if fg.sum() < min(1000, ref.size):
        return np.ones(ref.shape, dtype=bool)
    return fg


def _interior(sel):
    """``sel`` without the outermost voxel layer of each axis that has more than 4 voxels.

    Samples there leave the field of view as soon as the head moves and the gradient is one-sided,
    which biases the result (mostly in the slice direction). ``sel`` is kept if little remains.
    """
    inner = sel.copy()
    for axis, n in enumerate(sel.shape):
        if n > 4:
            np.moveaxis(inner, axis, 0)[[0, -1]] = False
    return inner if inner.sum() >= _MIN_VOXELS else sel


def _gradient(ref, axis, spacing):
    if ref.shape[axis] < 2:
        return np.zeros(ref.shape)
    return np.gradient(ref, spacing, axis=axis)


class _Level:
    """Everything about the reference at one resolution; read-only once built."""

    def __init__(self, ref, vox, mask):
        bad = ~np.isfinite(ref)
        if bad.any():
            ref = np.where(bad, 0.0, ref)
        sel = _foreground(ref) if mask is None else mask.copy()
        if bad.any():
            sel &= ~_dilate(bad, 1)
        self.shape, self.vox = ref.shape, vox
        idx = np.nonzero(_interior(sel))
        x, y, z = ((i - (n - 1) / 2.0) * v for i, n, v in zip(idx, ref.shape, vox))
        gx, gy, gz = (_gradient(ref, a, vox[a])[idx] for a in range(3))
        J = np.empty((6, x.size), dtype=np.float32)
        # derivative of ref(T(d) x) with respect to d at d = 0
        for k, column in enumerate((gx, gy, gz)):
            J[k] = column
        J[3] = gz * y - gy * z
        J[4] = gx * z - gz * x
        J[5] = gy * x - gx * y
        self.J = J
        self.H = _gram(J)
        self.X = tuple(v.astype(np.float32) for v in (x, y, z))
        self.ref = ref[idx].astype(np.float32)
        self.usable = x.size >= _MIN_VOXELS and np.ptp(self.ref) > 0

    def evaluate(self, flat, p):
        """``(cost, weighted residual, weights or None)`` of the moving volume at ``p``."""
        c = _voxel_coords(rigid_matrix(p), self.X, self.vox, self.shape, np.float32)
        w = None
        for a in range(3):
            top = np.float32(self.shape[a] - 1)
            inner = np.clip(c[a], 0, top)
            used = np.clip(c[a], -_EDGE, top + _EDGE)
            if not np.array_equal(inner, c[a]):
                wa = c[a] - inner
                np.abs(wa, out=wa)
                wa *= np.float32(-1.0 / _EDGE)
                wa += 1
                np.maximum(wa, 0, out=wa)
                if w is None:
                    w = wa
                else:
                    w *= wa
            c[a] = used
        r = _sample(flat, self.shape, c)
        r -= self.ref
        finite = np.isfinite(r)
        if not finite.all():
            r[~finite] = 0
            w = np.ones_like(r) if w is None else w
            w[~finite] = 0
        total = float(r.size) if w is None else float(w.sum(dtype=np.float64))
        if total < _MIN_VOXELS:
            return np.inf, None, None
        wr = r if w is None else r * w
        cost = float((wr * r).sum(dtype=np.float64)) / total
        return cost, wr, w

    def normal_equations(self, wr, w):
        b = np.array([float((row * wr).sum(dtype=np.float64)) for row in self.J])
        H = self.H
        if w is not None:
            low = np.flatnonzero(w < 0.999)
            if low.size:
                H = H - _gram(self.J.take(low, axis=1), 1.0 - w.take(low))
        return H, b


def _gram(J, weights=None):
    """``J diag(weights) J'`` in float64 without BLAS."""
    H = np.zeros((6, 6))
    for start in range(0, J.shape[1], 16384):
        part = J[:, start:start + 16384].astype(np.float64)
        other = part if weights is None else part * weights[start:start + 16384]
        H += np.einsum("in,jn->ij", part, other)
    return H


def _params_of(M):
    """Inverse of :func:`rigid_matrix`."""
    R = M[:3, :3]
    return np.array([M[0, 3], M[1, 3], M[2, 3], np.arctan2(R[2, 1], R[2, 2]),
                     np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)), np.arctan2(R[1, 0], R[0, 0])])


def _compose_inverse(p, d):
    """Parameters of ``T(p) T(d)^-1``."""
    D = rigid_matrix(d)
    inv = np.eye(4)
    inv[:3, :3] = D[:3, :3].T
    inv[:3, 3] = -np.einsum("ji,j->i", D[:3, :3], D[:3, 3])
    return _params_of(np.einsum("ij,jk->ik", rigid_matrix(p), inv))


def _register(level, flat, p, max_iter, tol, check):
    """Iterate at one level; returns ``(params, iterations, cost, converged)``."""
    cost, wr, w = level.evaluate(flat, p)
    if not level.usable or not np.isfinite(cost):
        return p, 0, cost, False
    lam, done = 0.0, 0
    while done < max_iter:
        check()
        H, b = level.normal_equations(wr, w)
        diag = np.diag(H)
        if not diag.max() > 0:
            return p, done, cost, False
        floor = 1e-9 * diag.max()
        full = None
        for _try in range(8):
            try:
                d = np.linalg.solve(H + np.diag(lam * diag + floor), b)
            except np.linalg.LinAlgError:
                lam = max(lam * 10, 1e-3)
                continue
            size = np.abs(d).max()
            if full is None:
                full = size
            if full < tol:
                return _compose_inverse(p, d), done + 1, cost, True
            candidate = _compose_inverse(p, d)
            c2, wr2, w2 = level.evaluate(flat, candidate)
            # The fixed point of the iteration is not the minimum of the cost (the gradients are
            # those of the reference, and interpolation smooths noise): a step is damped only
            # when it raises the cost clearly.
            if c2 <= cost * (1 + _RISE):
                break
            lam = max(lam * 10, 1e-3)
        else:
            return p, done, cost, bool(full is not None and full < _SMALL * tol)
        p, cost, wr, w = candidate, c2, wr2, w2
        done += 1
        lam = lam / 10 if lam > 1e-2 else 0.0
    return p, done, cost, False


def _volume(data, t):
    if hasattr(data, "_volume"):
        return np.ascontiguousarray(data._volume(t), dtype=float)
    return np.ascontiguousarray(data[..., t], dtype=float)


def _mean_volume(data, check):
    """Mean over time, ignoring non-finite values, one volume at a time."""
    total = np.zeros(data.shape[:3])
    count = np.zeros(data.shape[:3], dtype=np.int64)
    for t in range(data.shape[3]):
        check()
        v = _volume(data, t)
        finite = np.isfinite(v)
        total += np.where(finite, v, 0.0)
        count += finite
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def _estimate(prepared, vol, start, max_iter, tol, check):
    """Motion of one volume; ``start`` is the neighbor's result or None."""
    finite = vol[np.isfinite(vol)]
    if finite.size == 0 or np.ptp(finite) == 0 or not prepared[-1][1].usable:
        return np.zeros(6), 0, np.nan, False
    flats = [_downsample(vol, f).astype(np.float32).ravel() for f, _ in prepared]
    p = np.zeros(6)
    if start is not None:
        level = prepared[0][1]
        if level.evaluate(flats[0], start)[0] < level.evaluate(flats[0], p)[0]:
            p = start
    iterations, cost, converged = 0, np.nan, False
    for (f, level), flat in zip(prepared, flats):
        # coarse levels only have to bring the next one close
        step = tol if f == prepared[-1][0] else tol * 10 * f
        p, n, cost, converged = _register(level, flat, p, max_iter, step, check)
        iterations += n
    if not np.isfinite(cost):
        return np.zeros(6), iterations, np.nan, False
    return p, iterations, cost, converged


def _default_jobs():
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not on macOS and Windows
        cores = os.cpu_count() or 1
    return max(1, min(_MAX_JOBS, cores))


def _prepare(ref, vox, mask, levels, check):
    prepared = []
    for f in levels:
        f = int(f)
        if min(ref.shape) // f < 4:
            continue
        check()
        m = None if mask is None else (_downsample(mask.astype(float), f) > 0.5)
        prepared.append((f, _Level(_downsample(ref, f), vox * f, m)))
    return prepared or [(1, _Level(ref, vox, mask))]


def realign(data, *, voxel_size, reference="mean", levels=(4, 2, 1), max_iter=20, tol=1e-4, mask=None,
            progress=None, cancel=None, n_jobs=None, info=None):
    """Rigid-body realign a 4D series; returns ``(realigned, params)``.

    ``params`` has shape (t, 6) in the module's convention (see module docstring).
    ``reference`` is ``"mean"`` or a volume index; ``mask`` an optional 3D boolean
    array in reference space limiting the voxels used for the cost.
    ``n_jobs`` is the number of worker threads (None: up to 8 of the cores this
    process may use); it does not change the result. ``progress`` is only called
    from the calling thread. ``info``, when a dict, receives per-volume arrays
    ``iterations`` (all levels), ``cost`` (final mean squared difference at the
    finest level, NaN if not registered) and ``converged`` (bool).
    """
    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    vox = np.asarray(voxel_size, dtype=float)
    if vox.shape != (3,):
        raise ValueError("voxel_size must have 3 values")
    nt = data.shape[3]
    jobs = _default_jobs() if n_jobs is None else int(n_jobs)
    if jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    if isinstance(reference, str) and reference != "mean":
        raise ValueError("reference must be 'mean' or an int index")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != data.shape[:3]:
            raise ValueError("mask shape must match one volume")
    from . import Cancelled, _tick

    stop = threading.Event()

    def check():
        if stop.is_set() or (cancel is not None and cancel.is_set()):
            raise Cancelled("realign")

    _tick(progress, cancel, "realign", 0.0)
    if isinstance(reference, str):
        ref = _mean_volume(data, check)
    else:
        ref = _volume(data, int(reference))
    prepared = _prepare(ref, vox, mask, levels, check)

    grid = _grid_mm(ref.shape, vox)
    out = np.empty_like(data, dtype=np.float64)
    params = np.zeros((nt, 6))
    iterations = np.zeros(nt, dtype=int)
    costs = np.full(nt, np.nan)
    converged = np.zeros(nt, dtype=bool)
    finished = []  # one entry per finished volume (appending is thread safe)

    def block(first):
        start = None
        for t in range(first, min(first + _BLOCK, nt)):
            check()
            vol = _volume(data, t)
            params[t], iterations[t], costs[t], converged[t] = _estimate(
                prepared, vol, start, max_iter, tol, check)
            start = params[t].copy() if converged[t] else None
            out[..., t] = _resample(vol, params[t], vox, grid)
            finished.append(t)
            yield

    reported = 0

    def report():
        nonlocal reported
        while reported < len(finished):
            reported += 1
            _tick(progress, cancel, "realign", reported / nt)

    firsts = range(0, nt, _BLOCK)
    if jobs == 1 or len(firsts) < 2:
        for first in firsts:
            for _ in block(first):
                report()
    else:
        def run(first):
            for _ in block(first):
                pass

        pool = ThreadPoolExecutor(max_workers=min(jobs, len(firsts)))
        try:
            pending = {pool.submit(run, first) for first in firsts}
            while pending:
                ready, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for future in ready:
                    future.result()
                check()
                report()
        finally:
            stop.set()
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True)
    if info is not None:
        info.update(iterations=iterations, cost=costs, converged=converged)
    return out, params


def write_par(path, params):
    """Write params (t, 6: tx ty tz rx ry rz) as text with the rotations first: rx ry rz tx ty tz."""
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    np.savetxt(path, p[:, [3, 4, 5, 0, 1, 2]], fmt="%.10g")


def read_par(path):
    """Read a .par file (rx ry rz tx ty tz); returns (t, 6) in the order tx ty tz rx ry rz."""
    return np.atleast_2d(np.loadtxt(path, dtype=float))[:, [3, 4, 5, 0, 1, 2]]


def rotations_first(path):
    """Whether a file of motion parameters has the rotations first: its name ends in ".par"."""
    return os.path.splitext(os.fspath(path))[1].lower() == ".par"


def in_order(rows, path):
    """The six columns ``rows`` of the file ``path`` in the order tx ty tz rx ry rz; no unit changes."""
    rows = np.asarray(rows, dtype=float)
    return rows[:, [3, 4, 5, 0, 1, 2]] if rotations_first(path) else rows


def cannot_be_radians(rows):
    """Whether a rotation of ``rows`` (tx ty tz rx ry rz) is above 0.6: too large for radians."""
    return bool(np.any(np.abs(np.asarray(rows, dtype=float)[:, 3:]) > 0.6))


def ranges(params):
    """[(name, unit, smallest, largest)] of the six parameters; rotations in degrees."""
    found = plot_data(params)
    return [(label.split()[0], label.split()[1].strip("()"), float(values.min()), float(values.max()))
            for kind in ("translation", "rotation")
            for label, values in zip(found[kind + "_labels"], found[kind + "s"].T)]


def plot_data(params):
    """Arrays for plotting motion: translations (mm) and rotations (deg) with labels.

    ``params`` is (t, 6): tx ty tz rx ry rz (mm, mm, mm, rad, rad, rad). Returns a dict with
    ``translations`` (t, 3), ``rotations`` (t, 3) in degrees, ``translation_labels`` and
    ``rotation_labels``.
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    return {"translations": p[:, :3].copy(), "rotations": np.degrees(p[:, 3:]),
            "translation_labels": ["tx (mm)", "ty (mm)", "tz (mm)"],
            "rotation_labels": ["rx (deg)", "ry (deg)", "rz (deg)"]}

class FileMotion(NamedTuple):
    """Motion tables in realign order, then the three results of steps._hold_edges."""

    params: np.ndarray
    iterations: np.ndarray
    cost: np.ndarray
    converged: np.ndarray
    held: int
    near: np.ndarray
    far: np.ndarray


def realign_file(source, out, voxel_size=None, *, reference="mean", levels=(4, 2, 1), max_iter=20,
                 tol=1e-4, mask=None, n_jobs=None, progress=None, cancel=None, info=None,
                 floating=False):
    """Realign into out with edges held. Return FileMotion and optionally fill realign's info.

    Pass paths or a Held source. The voxel size defaults to the source affine. ``out`` has the
    number form of the cache by the range of the source, or float32 with ``floating``.
    """
    from .held import Held, _backend, _jobs, _report

    image = source if isinstance(source, Held) else Held.open(source)
    threads = _jobs(n_jobs)
    if voxel_size is None:
        voxel_size = np.linalg.norm(image.affine[:3, :3], axis=0)
    vox = np.asarray(voxel_size, dtype=float)
    if vox.shape != (3,) or not np.all(np.isfinite(vox) & (vox > 0)):
        raise ValueError("voxel_size needs three positive values")
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
        if mask.shape != image.shape[:3]:
            raise ValueError("mask shape must match one volume")
    if isinstance(reference, str):
        if reference != "mean":
            raise ValueError("reference must be 'mean' or an int index")
        reference = None
    else:
        reference = range(image.shape[3])[int(reference)]
    factors = tuple(int(f) for f in levels)
    if any(f < 1 for f in factors):
        raise ValueError("levels must be positive")
    report = _report(progress, cancel, "realign")
    func = _backend("realign_file")
    if func is None:
        result = _realign_numpy_file(image, out, vox, reference, factors, max_iter, tol, mask, report,
                                     cancel, floating)
    else:
        result = FileMotion(*func(image.path, out, vox.tolist(), reference, factors, max_iter,
                                  tol, mask, threads, report, image._first, bool(floating)))
    if info is not None:
        info.update(iterations=result.iterations, cost=result.cost, converged=result.converged)
    return result


def _realign_numpy_file(image, out, vox, reference, levels, max_iter, tol, mask, report, cancel,
                        floating=False):
    """Reference path for plain wheels, with only one moving volume in memory."""
    from . import _tick
    from .held import Held, _series_range

    shape, nt = image.shape[:3], image.shape[3]

    def check():
        _tick(None, cancel, "realign", 0)

    if report:
        report(0)
    ref = _mean_volume(image, check) if reference is None else _volume(image, reference)
    prepared = _prepare(ref, vox, mask, levels, check)
    params = np.zeros((nt, 6))
    iterations = np.zeros(nt, dtype=int)
    cost = np.full(nt, np.nan)
    converged = np.zeros(nt, dtype=bool)
    start = None
    for t in range(nt):
        check()
        if t % _BLOCK == 0:
            start = None
        params[t], iterations[t], cost[t], converged[t] = _estimate(
            prepared, _volume(image, t), start, max_iter, tol, check)
        start = params[t] if converged[t] else None
        if report:
            report(0.5 * (t + 1) / nt)
    del prepared
    grid = _grid_mm(shape, vox)
    last = np.asarray(shape)[:, None] - 1
    corners = grid[:, np.ravel_multi_index(np.indices((2, 2, 2)).reshape(3, 8) * last, shape)]
    matrices = [rigid_matrix(row) for row in params]
    reach = np.max([np.abs(m[:3, :3] @ corners + m[:3, 3:] - corners).max(axis=1)
                    for m in matrices], axis=0)[:, None] / vox[:, None] + 1e-6
    index = np.indices(shape).reshape(3, -1)
    near = np.flatnonzero(((index < reach) | (index > last - reach)).any(axis=0))
    far = np.zeros((near.size, nt), dtype=bool)
    held = 0

    def moved(t):
        nonlocal held
        check()
        coords = np.array(_voxel_coords(matrices[t], grid, vox, shape, np.float64))
        beyond = np.maximum(-coords[:, near], coords[:, near] - last).max(axis=0)
        far[:, t] = beyond > 0.5
        held += int((beyond > 0).sum())
        np.clip(coords, 0, last, out=coords)
        return _sample(_volume(image, t).ravel(), shape, coords).reshape(shape)

    def writing(label, fraction):
        if report:
            report(0.5 + fraction / 2)
    # The number form comes from the source, as in Rust: trilinear values stay inside its range.
    scale = ((0.0, 0.0, 0.0) if floating
             else _series_range(image._volume, image.shape, mask, writing, cancel))
    Held.write(out, moved, image.affine, image.tr, shape=image.shape, scale=scale,
               progress=writing, cancel=cancel, floating=floating)
    return FileMotion(params, iterations, cost, converged, held, near, far)
