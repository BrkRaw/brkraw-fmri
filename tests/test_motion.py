import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, motion
from brkraw_fmri.motion import apply_rigid, read_par, realign, rigid_matrix, write_par
from brkraw_fmri.registration import motion_correct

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


def test_par_has_the_rotations_first(tmp_path):
    """As FSL MCFLIRT writes it: rx ry rz (rad), then tx ty tz (mm)."""
    f = tmp_path / "m.par"
    f.write_text("0.01 0.02 0.03 1 2 3\n0.04 0.05 0.06 4 5 6\n")
    right = [[1, 2, 3, 0.01, 0.02, 0.03], [4, 5, 6, 0.04, 0.05, 0.06]]
    assert read_par(f).tolist() == right
    write_par(tmp_path / "again.par", right)
    assert np.loadtxt(tmp_path / "again.par").tolist() == np.loadtxt(f).tolist()
    rows = np.loadtxt(f)
    assert motion.in_order(rows, f).tolist() == motion.in_order(rows, "M.PAR").tolist() == right
    for other in ("m.txt", "m.1D", "par", "m.par.txt"):
        assert not motion.rotations_first(other)
        assert np.array_equal(motion.in_order(rows, other), rows)


def test_ranges_name_the_units():
    params = np.zeros((3, 6))
    params[:, 0], params[:, 5] = [-0.1, 0.0, 0.3], np.radians([0.0, 1.5, -0.5])
    found = motion.ranges(params)
    assert [(name, unit) for name, unit, _low, _high in found] == [
        ("tx", "mm"), ("ty", "mm"), ("tz", "mm"), ("rx", "deg"), ("ry", "deg"), ("rz", "deg")]
    assert np.allclose([found[0][2:], found[5][2:]], [(-0.1, 0.3), (-0.5, 1.5)])


def test_rigid_matrix_orthonormal():
    M = rigid_matrix([1, 2, 3, 0.1, -0.2, 0.3])
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3))
    assert np.allclose(M[:3, 3], [1, 2, 3])


def fair(true, shape=(32, 32, 12), vox=(0.8, 0.8, 1.0), sub=(2, 2, 4), noise=5.0):
    """Partial-volume phantom: analytic object averaged over sub-voxel points.

    The object is longer than the slice stack, so no slice is zero-filled when it moves and
    the truth does not depend on our own interpolation.
    """
    rng = np.random.default_rng(1)
    half = (np.asarray(shape) - 1) / 2 * vox
    ax = [((np.arange(n * s) + 0.5) / s - 0.5 - (n - 1) / 2) * v for n, s, v in zip(shape, sub, vox)]
    X = np.stack(np.meshgrid(*ax, indexing="ij")).reshape(3, -1)
    spots = np.random.default_rng(0).uniform(-0.6, 0.6, (12, 3)) * half
    out = []
    for p in true:
        M = np.linalg.inv(rigid_matrix(p))  # ref(x) = vol(T x) for T = rigid_matrix(p)
        Y = M[:3, :3] @ X + M[:3, 3:4]
        v = np.full(Y.shape[1], 1000.0)
        for k, c in enumerate(spots):
            v += (-1) ** k * 400 * np.exp(-((Y - c[:, None]) ** 2).sum(axis=0) / (2 * 1.5 ** 2))
        r = np.sqrt(((Y / (half * [0.75, 0.5, 1.3])[:, None]) ** 2).sum(axis=0))
        v *= 0.5 - 0.5 * np.tanh((r - 1) * 8)  # soft edge, as after a point spread function
        v = v.reshape(shape[0], sub[0], shape[1], sub[1], shape[2], sub[2]).mean(axis=(1, 3, 5))
        out.append(v + rng.normal(0, noise, shape))
    return np.stack(out, axis=3)


def walk(nt, seed=0):
    rng = np.random.default_rng(seed)
    p = np.cumsum(rng.normal(0, 1, (nt, 6)) * [0.03, 0.03, 0.03, 0.005, 0.005, 0.005], axis=0)
    return p - p.mean(axis=0)


FAIR_VOX = (0.8, 0.8, 1.0)
SMALL = dict(shape=(20, 20, 8), vox=(1.2, 1.2, 1.5), sub=(2, 2, 2))
SMALL_VOX = SMALL["vox"]


def test_fair_phantom_accuracy_and_info():
    true = walk(12)
    info = {}
    _, p = realign(fair(true), voxel_size=FAIR_VOX, info=info)
    err = (p - true) - (p - true).mean(axis=0)
    rms = np.sqrt((err ** 2).mean(axis=0))
    assert rms[:3].max() < 0.02 and rms[3:].max() < 0.003
    assert info["converged"].all()
    assert info["iterations"].shape == info["cost"].shape == (12,)
    assert np.isfinite(info["cost"]).all() and info["iterations"].min() >= 1


def test_bit_identical_for_every_n_jobs():
    data = fair(walk(20), **SMALL)
    first = realign(data, voxel_size=SMALL_VOX, n_jobs=1)
    for jobs in (2, 5, None):
        out, p = realign(data, voxel_size=SMALL_VOX, n_jobs=jobs)
        assert np.array_equal(out, first[0]) and np.array_equal(p, first[1])


def test_output_is_apply_rigid_and_input_types():
    data = fair(walk(3)).astype(np.float32)
    before = data.copy()
    out, p = realign(np.asfortranarray(data), voxel_size=FAIR_VOX)
    assert out.dtype == np.float64 and np.array_equal(data, before)
    for t in range(3):
        assert np.array_equal(out[..., t], apply_rigid(data[..., t], p[t], FAIR_VOX))


@pytest.mark.parametrize("jump", [[0, 0, 1.0, 0, 0, 0], [0, 0, 0, 0, 0, np.radians(3)],
                                  [0, 0, 0, np.radians(3), 0, 0]])
def test_sudden_shift_is_followed(jump):
    true = np.zeros((10, 6))
    true[4:6] = jump
    info = {}
    _, p = realign(fair(true), voxel_size=FAIR_VOX, reference=0, info=info)
    assert np.abs(p[:, :3] - true[:, :3]).max() < 0.08
    assert np.abs(p[:, 3:] - true[:, 3:]).max() < np.radians(0.4)
    assert info["converged"].all()


def test_spike_volume_does_not_spoil_the_others():
    data = fair(np.zeros((8, 6)))
    data[10:14, 10:14, 5, 3] += 1e5
    _, p = realign(data, voxel_size=FAIR_VOX, reference=0)
    assert np.isfinite(p).all()
    assert np.abs(np.delete(p, 3, axis=0)).max() < 0.02


def test_drift_over_a_long_series():
    nt = 900
    true = np.zeros((nt, 6))
    true[:, 0] = np.linspace(0, 3, nt)
    true[:, 5] = np.linspace(0, np.radians(4), nt)
    nodes = np.arange(0, nt, 90)
    frames = fair(true[nodes], noise=2.0, **SMALL)
    data = frames[..., np.arange(nt) // 90]
    _, p = realign(data, voxel_size=SMALL_VOX, reference=0)
    assert np.abs(p[:, 0] - true[nodes][np.arange(nt) // 90, 0]).max() < 0.15
    assert np.abs(p[:, 5] - true[nodes][np.arange(nt) // 90, 5]).max() < np.radians(0.5)


def test_constant_empty_and_nan_volumes():
    data = fair(walk(6))
    data[..., 2] = 0.0
    data[..., 3] = 7.0
    data[..., 4] = np.nan
    data[3:6, 8:11, 4, 5] = np.nan
    info = {}
    _, p = realign(data, voxel_size=FAIR_VOX, reference=0, info=info)
    assert np.isfinite(p).all() and not p[2:5].any()
    assert list(info["converged"]) == [True, True, False, False, False, True]
    assert np.isnan(info["cost"][2:5]).all()


def test_constant_reference_is_reported():
    info = {}
    out, p = realign(np.ones((10, 10, 6, 2)), voxel_size=(1, 1, 1), info=info)
    assert not p.any() and not info["converged"].any() and out.shape == (10, 10, 6, 2)


def test_three_slices_and_one_volume():
    data = fair(np.array([[0.4, -0.3, 0, 0, 0, np.radians(1.5)]]), shape=(32, 32, 3))
    ref = fair(np.zeros((1, 6)), shape=(32, 32, 3))
    info = {}
    _, p = realign(np.concatenate([ref, data], axis=3), voxel_size=FAIR_VOX, reference=0, info=info)
    assert np.abs(p[1, :2] - [0.4, -0.3]).max() < 0.1
    assert abs(p[1, 5] - np.radians(1.5)) < np.radians(0.4)
    out, p = realign(data, voxel_size=FAIR_VOX, info=info)
    assert out.shape == data.shape and p.shape == (1, 6) and np.abs(p).max() < 1e-3
    assert info["converged"].all()


def test_mask_limits_the_voxels():
    true = np.array([[0.0] * 6, [0.5, 0, 0, 0, 0, 0]])
    data = fair(true)
    data[:8, :, :, 1] = 5000.0 * np.random.default_rng(2).random((8, 32, 12))
    mask = np.zeros((32, 32, 12), dtype=bool)
    mask[12:, :, :] = True
    _, p = realign(data, voxel_size=FAIR_VOX, reference=0, mask=mask)
    assert abs(p[1, 0] - 0.5) < 0.05


@pytest.mark.parametrize("jobs", [1, 3])
def test_progress_from_calling_thread_and_even(jobs):
    calls = []
    realign(fair(walk(20), **SMALL), voxel_size=SMALL_VOX, n_jobs=jobs,
            progress=lambda label, f: calls.append((label, f, threading.current_thread())))
    assert {c[0] for c in calls} == {"realign"}
    assert {c[2] for c in calls} == {threading.current_thread()}
    assert np.allclose([c[1] for c in calls], np.arange(21) / 20)


@pytest.mark.parametrize("jobs", [1, 3])
def test_cancel_answers_quickly(jobs):
    data = fair(walk(1))[..., np.zeros(1000, dtype=int)]
    event, when = threading.Event(), []

    def fire():
        when.append(time.monotonic())
        event.set()

    timer = threading.Timer(0.3, fire)
    timer.start()
    threads = threading.active_count() - 1
    with pytest.raises(Cancelled):
        realign(data, voxel_size=FAIR_VOX, n_jobs=jobs, cancel=event)
    assert time.monotonic() - when[0] < 1.0
    timer.join()
    assert threading.active_count() <= threads


def test_bad_n_jobs():
    with pytest.raises(ValueError):
        realign(np.zeros((8, 8, 8, 2)), voxel_size=(1, 1, 1), n_jobs=0)


def test_zero_filled_edge_slices_do_not_bias_the_slice_direction():
    true = walk(8)
    data = fair(true)
    data[:, :, [0, -1], 1:] = 0.0  # as left by an earlier resampling, or lost at the edge
    _, p = realign(data, voxel_size=FAIR_VOX, reference=0)
    error = p - (true - true[0])
    assert np.abs(error[1:, 2]).max() < 0.04


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_motion_correct_makes_no_float64_copy_of_the_series(dtype, monkeypatch):
    monkeypatch.setattr("brkraw_fmri.motion._default_jobs", lambda: 2)  # workspace grows per worker
    frames = fair(walk(4), **SMALL)
    data = frames[..., np.arange(160) % 4].astype(dtype)
    motion_correct(data[..., :9], voxel_size=SMALL_VOX)  # first-use imports are not the series
    tracemalloc.start()
    try:
        out, _, _ = motion_correct(data, voxel_size=SMALL_VOX)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out.dtype == np.float64
    assert peak - out.nbytes < 0.7 * data.size * 8


def test_a_nan_does_not_hide_a_rotation_above_the_limit():
    rows = np.zeros((2, 6))
    rows[0, 3], rows[1, 4] = np.nan, 2.0
    assert motion.cannot_be_radians(rows)
