import numpy as np
import pytest

from brkraw_fmri.motion import apply_rigid, read_par, realign, rigid_matrix, write_par

VOX = (0.5, 0.5, 1.0)


def _f(x, y, z):
    f = np.exp(-((x - 0.7) ** 2 / 4 + (y + 0.5) ** 2 / 2.2 + (z - 0.4) ** 2 / 9))
    f += 0.6 * np.exp(-((x + 1.5) ** 2 / 2.0 + (y - 1.2) ** 2 / 2.5 + (z + 1.5) ** 2 / 4))
    f += 0.8 * np.exp(-((x - 2.5) ** 2 / 2.4 + (y - 2.0) ** 2 / 1.5 + (z - 2.5) ** 2 / 4.5))
    f += 0.5 * np.exp(-((x + 2.0) ** 2 / 1.8 + (y + 2.5) ** 2 / 2.7 + (z - 3.0) ** 2 / 3.6))
    return 100 * f


def blob(params=(0, 0, 0, 0, 0, 0), shape=(24, 24, 24), vox=VOX):
    """Analytic smooth volume sampled at T x (no resampling smoothing)."""
    ax = [(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, vox)]
    X = np.stack(np.meshgrid(*ax, indexing="ij")).reshape(3, -1)
    M = rigid_matrix(params)
    Y = M[:3, :3] @ X + M[:3, 3:4]
    return _f(*Y).reshape(shape)


def residual(est, true_q):
    """Residual rigid motion of est composed with the generating transform."""
    # shifted = apply_rigid(base, q): object motion is q^-1, est should be q^-1
    D = rigid_matrix(est) @ rigid_matrix(true_q)
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return np.linalg.norm(D[:3, 3]), ang


def test_identity_gives_zero():
    v = blob()
    _, p = realign(np.stack([v] * 3, axis=3), voxel_size=VOX)
    assert np.abs(p[:, :3]).max() < 1e-3
    assert np.abs(p[:, 3:]).max() < 1e-4


def test_translation_recovered_directly():
    # object shifted by s mm along each axis: params must equal s
    base = blob()
    s = np.array([1.5, -1.0, 2.0])
    moved = blob(np.r_[-s, 0, 0, 0])
    _, p = realign(np.stack([base, moved], axis=3), voxel_size=VOX, reference=0)
    assert np.abs(p[0]).max() < 1e-3
    assert np.abs(p[1, :3] - s).max() < 0.1
    assert np.abs(p[1, 3:]).max() < np.radians(0.2)


@pytest.mark.parametrize("q", [
    [0, 0, 0, np.radians(3), 0, 0],
    [0, 0, 0, 0, np.radians(-2.5), np.radians(1.5)],
    [1.0, -1.5, 2.0, np.radians(2), np.radians(-3), np.radians(2.5)],
])
def test_rigid_recovery(q):
    base = blob()
    moved = blob(q)
    _, p = realign(np.stack([base, moved], axis=3), voxel_size=VOX, reference=0, max_iter=60, tol=1e-6)
    t_err, a_err = residual(p[1], q)
    assert t_err < 0.1 and a_err < 0.2


def test_variance_reduced_and_shape():
    base = blob()
    qs = [[0] * 6, [1, 0, 0.5, 0, 0, np.radians(2)], [-1.5, 1, 0, np.radians(-2), 0, 0], [0, 0.5, -1, 0, np.radians(3), 0]]
    data = np.stack([blob(q) for q in qs], axis=3)
    out, p = realign(data, voxel_size=VOX)
    assert out.shape == data.shape and p.shape == (4, 6)
    assert out.var(axis=3).sum() < 0.2 * data.var(axis=3).sum()


def test_par_round_trip(tmp_path):
    p = np.random.default_rng(0).normal(size=(5, 6)) * 0.1
    f = tmp_path / "m.par"
    write_par(f, p)
    assert np.allclose(read_par(f), p, atol=1e-9)
    write_par(f, p[:1])
    assert read_par(f).shape == (1, 6)


def test_rigid_matrix_orthonormal():
    M = rigid_matrix([1, 2, 3, 0.1, -0.2, 0.3])
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3))
    assert np.allclose(M[:3, 3], [1, 2, 3])
