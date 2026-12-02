"""Rigid-body motion correction (pure numpy).

Parameter convention
--------------------
Each volume has six parameters in FSL order ``tx ty tz rx ry rz``: translations in
mm, rotations in radians about the volume centre. ``rigid_matrix(params)`` returns
the 4x4 matrix ``T`` (in mm, origin at the volume centre, axes = array axes
0, 1, 2) with rotation ``R = Rz @ Ry @ Rx`` and translation ``t``.

``T`` maps a point of the reference space to the position of the same object point
in the moving volume: ``ref(x) ~= vol(T x)``. The parameters therefore describe the
subject motion relative to the reference, and ``apply_rigid(volume, params, ...)``
returns ``out(x) = volume(T x)``, which undoes that motion. Samples falling
outside the field of view are 0.

``.par`` files: whitespace separated text, one row per volume, columns
``tx ty tz rx ry rz`` (mm, mm, mm, rad, rad, rad).

Algorithm: Gauss-Newton (Levenberg damped, step accepted only if the cost drops)
on the mean squared difference to the reference, trilinear interpolation, image
gradients from central differences sampled with the same interpolation weights,
coarse-to-fine with block-averaged downsampling. Everything is vectorised over
voxels. Timing guide: a 64x64x16x100 series with the default levels takes a few
minutes on one core (about 1-3 s per volume).
"""
from __future__ import annotations

import numpy as np

__all__ = ["realign", "apply_rigid", "rigid_matrix", "write_par", "read_par"]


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


def _interp_setup(coords, shape):
    """Trilinear corner indices and weights for voxel coords (3, N)."""
    f = np.floor(coords)
    frac = coords - f
    i0 = f.astype(np.int64)
    inside = np.ones(coords.shape[1], dtype=bool)
    for a in range(3):
        inside &= (coords[a] >= 0) & (coords[a] <= shape[a] - 1)
    corners = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = []
                w = np.ones(coords.shape[1])
                for a, d in enumerate((dx, dy, dz)):
                    ia = np.clip(i0[a] + d, 0, shape[a] - 1)
                    idx.append(ia)
                    w = w * (frac[a] if d else 1.0 - frac[a])
                corners.append((np.ravel_multi_index(idx, shape), w))
    return corners, inside


def _interp(arr, corners):
    flat = arr.ravel()
    out = 0.0
    for lin, w in corners:
        out = out + w * flat[lin]
    return out


def apply_rigid(volume, params, voxel_size, order=1):
    """Resample ``volume`` as ``out(x) = volume(T x)``; order 0 or 1."""
    vol = np.asarray(volume, dtype=float)
    if vol.ndim != 3:
        raise ValueError("volume must be 3D")
    vox = np.asarray(voxel_size, dtype=float)
    if order not in (0, 1):
        raise ValueError("order must be 0 or 1")
    M = rigid_matrix(params)
    X = _grid_mm(vol.shape, vox)
    Y = M[:3, :3] @ X + M[:3, 3:4]
    centre = (np.asarray(vol.shape) - 1) / 2.0
    coords = Y / vox[:, None] + centre[:, None]
    if order == 0:
        idx = np.rint(coords).astype(np.int64)
        ok = np.ones(idx.shape[1], dtype=bool)
        for a in range(3):
            ok &= (idx[a] >= 0) & (idx[a] < vol.shape[a])
            idx[a] = np.clip(idx[a], 0, vol.shape[a] - 1)
        out = np.where(ok, vol[idx[0], idx[1], idx[2]], 0.0)
    else:
        corners, inside = _interp_setup(coords, vol.shape)
        out = np.where(inside, _interp(vol, corners), 0.0)
    return out.reshape(vol.shape)


def _downsample(arr, f):
    if f == 1:
        return arr
    s = [(n // f) * f for n in arr.shape]
    a = arr[: s[0], : s[1], : s[2]]
    return a.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean(axis=(1, 3, 5))


def _drot(params, k, eps=1e-6):
    p1 = np.array(params, dtype=float)
    p2 = p1.copy()
    p1[k] += eps
    p2[k] -= eps
    return (_rot(p1) - _rot(p2)) / (2 * eps)


def _register(ref, mov, vox, params, mask, max_iter, tol):
    """Gauss-Newton registration of one volume at one level."""
    shape = ref.shape
    X = _grid_mm(shape, vox)
    centre = (np.asarray(shape) - 1) / 2.0
    grads = np.gradient(mov, *vox)  # per mm
    refv = ref.ravel()
    sel = np.ones(refv.size, dtype=bool) if mask is None else mask.ravel()
    p = np.array(params, dtype=float)

    def evaluate(pp, need_jac):
        M = rigid_matrix(pp)
        Y = M[:3, :3] @ X + M[:3, 3:4]
        coords = Y / vox[:, None] + centre[:, None]
        corners, inside = _interp_setup(coords, shape)
        ok = inside & sel
        if ok.sum() < 20:
            return np.inf, None, None
        r = (_interp(mov, corners) - refv)[ok]
        cost = float(np.mean(r * r))
        if not need_jac:
            return cost, None, None
        g = np.stack([_interp(gk, corners)[ok] for gk in grads], axis=1)  # (n,3)
        Xo = X[:, ok]
        J = np.empty((r.size, 6))
        J[:, :3] = g
        for k in range(3):
            J[:, 3 + k] = np.einsum("nc,cn->n", g, _drot(pp, 3 + k) @ Xo)
        return cost, r, J

    cost, r, J = evaluate(p, True)
    lam = 1e-3
    for _ in range(max_iter):
        if J is None:
            break
        H = J.T @ J
        b = J.T @ r
        accepted = False
        for _try in range(8):
            A = H + lam * np.diag(np.diag(H) + 1e-12)
            try:
                d = -np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            c2, r2, J2 = evaluate(p + d, True)
            if c2 < cost:
                p = p + d
                cost, r, J = c2, r2, J2
                lam = max(lam / 10, 1e-9)
                accepted = True
                break
            lam *= 10
        if not accepted or np.max(np.abs(d)) < tol:
            break
    return p


def realign(data, *, voxel_size, reference="mean", levels=(4, 2, 1), max_iter=20, tol=1e-4, mask=None,
            progress=None, cancel=None):
    """Rigid-body realign a 4D series; returns ``(realigned, params)``.

    ``params`` has shape (t, 6) in the module's convention (see module docstring).
    ``reference`` is ``"mean"`` or a volume index; ``mask`` an optional 3D boolean
    array in reference space limiting the voxels used for the cost.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    vox = np.asarray(voxel_size, dtype=float)
    if vox.shape != (3,):
        raise ValueError("voxel_size must have 3 values")
    nt = data.shape[3]
    if isinstance(reference, str):
        if reference != "mean":
            raise ValueError("reference must be 'mean' or an int index")
        ref = data.mean(axis=3)
    else:
        ref = data[..., int(reference)]
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != ref.shape:
            raise ValueError("mask shape must match one volume")
    params = np.zeros((nt, 6))
    prepared = []
    for f in levels:
        f = int(f)
        if min(ref.shape) // f < 4:
            continue
        m = None if mask is None else (_downsample(mask.astype(float), f) > 0.5)
        prepared.append((f, _downsample(ref, f), vox * f, m))
    if not prepared:
        prepared = [(1, ref, vox, mask)]
    from . import _tick

    for t in range(nt):
        _tick(progress, cancel, "realign", 0.9 * t / nt)
        p = np.zeros(6)
        for f, rf, vf, mf in prepared:
            p = _register(rf, _downsample(data[..., t], f), vf, p, mf, max_iter, tol)
        params[t] = p
    out = np.empty_like(data)
    for t in range(nt):
        _tick(progress, cancel, "realign", 0.9 + 0.1 * t / nt)
        out[..., t] = apply_rigid(data[..., t], params[t], vox)
    return out, params


def write_par(path, params):
    """Write params (t, 6) as text, columns tx ty tz rx ry rz."""
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    np.savetxt(path, p, fmt="%.10g")


def read_par(path):
    """Read a .par file written by :func:`write_par`; returns (t, 6)."""
    return np.atleast_2d(np.loadtxt(path, dtype=float))


def plot_data(params):
    """Arrays for plotting motion: translations (mm) and rotations (deg) with labels.

    ``params`` is (t, 6) in FSL order (mm, mm, mm, rad, rad, rad). Returns a dict with
    ``translations`` (t, 3), ``rotations`` (t, 3) in degrees, ``translation_labels`` and
    ``rotation_labels``.
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    return {"translations": p[:, :3].copy(), "rotations": np.degrees(p[:, 3:]),
            "translation_labels": ["tx (mm)", "ty (mm)", "tz (mm)"],
            "rotation_labels": ["rx (deg)", "ry (deg)", "rz (deg)"]}
