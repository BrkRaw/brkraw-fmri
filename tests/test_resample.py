"""Resampling of images and labels, and the affine from two masks, on phantoms with known truth."""
import itertools
import json
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import resample as rs

SHAPE = (40, 36, 32)


def _affine(vox=(0.5, 0.5, 0.5), rot=(0, 0, 0), flip=(1, 1, 1), shape=SHAPE):
    """A grid centered on the world origin."""
    A = rs.compose(rotation=rot)
    A[:3, :3] = A[:3, :3] @ np.diag(np.array(vox, float) * flip)
    A[:3, 3] = -A[:3, :3] @ ((np.array(shape) - 1) / 2.0)
    return A


GRIDS = {"plain": _affine(), "oblique": _affine(rot=(12, -20, 33)), "flipped": _affine(flip=(-1, 1, -1))}


def _world(shape, A):
    ijk = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    return ijk @ A[:3, :3].T + A[:3, 3]


def _phantom(shape, A, T=None):
    """Asymmetric solid (three unlike ellipsoids) moved by ``T``, drawn on a grid; labels 1 to 3."""
    x = _world(shape, A)
    if T is not None:
        P = rs.inverse(T)
        x = x @ P[:3, :3].T + P[:3, 3]
    out = np.zeros(shape, dtype=np.int16)
    for label, (center, radii) in enumerate([((-1, 0, 0), (6, 4, 3)), ((4, 2, 0), (3, 3, 2)),
                                             ((-2, -2, 3), (2, 2, 3))], 1):
        out[(((x - center) / np.array(radii, float)) ** 2).sum(axis=-1) <= 1] = label
    return out


@pytest.fixture(params=sorted(GRIDS))
def grid(request):
    return GRIDS[request.param]


@pytest.mark.parametrize("order", [0, 1, 3])
def test_identity(grid, order):
    img = np.random.default_rng(0).random(SHAPE)
    res = rs.sample(img, grid, SHAPE, grid, order=order)
    assert np.allclose(res.data, img, atol=1e-7, rtol=0)
    json.dumps(res.record(), allow_nan=False)


def test_whole_voxel_shift_moves_labels(grid):
    lab = _phantom(SHAPE, grid)
    T = np.eye(4)
    T[:3, 3] = grid[:3, :3] @ (3, -2, 1)
    res = rs.resample_labels(lab, grid, SHAPE, grid, transform=T)
    assert res.labels.dtype == lab.dtype
    assert np.array_equal(res.labels[3:, :-2, 1:], lab[:-3, 2:, :-1])
    assert not res.labels[:3].any()
    json.dumps(res.record(), allow_nan=False)


@pytest.mark.parametrize("order", [1, 3])
def test_linear_ramp_is_exact(grid, order):
    def ramp(x):
        return x @ (1.5, -2.0, 0.7) + 4.0

    target = _affine((0.4, 0.6, 0.5), (5, 8, -7), shape=(12, 12, 10))
    res = rs.sample(ramp(_world(SHAPE, grid)), grid, (12, 12, 10), target, order=order)
    assert np.allclose(res.data, ramp(_world((12, 12, 10), target)), atol=1e-6, rtol=0)


def test_chain_equals_composed_and_adds_no_label(grid):
    steps = [rs.compose(translation=(1, 0, -0.5), rotation=(10, 0, 5)), rs.compose(scale=(1.1, 0.9, 1.2)),
             rs.compose(rotation=(0, -12, 20), shear=(0.1, 0, 0))]
    one = rs.chain(steps)
    assert np.allclose(one, steps[2] @ steps[1] @ steps[0])
    img = np.random.default_rng(1).random(SHAPE)
    for order in (0, 1, 3):
        a = rs.sample(img, grid, SHAPE, grid, transform=steps, order=order).data
        b = rs.sample(img, grid, SHAPE, grid, transform=one, order=order).data
        assert np.array_equal(a, b, equal_nan=True)
    lab = _phantom(SHAPE, grid).astype(np.int32) * 1000000
    out = rs.resample_labels(lab, grid, SHAPE, grid, transform=steps)
    assert out.labels.dtype == np.int32
    assert set(np.unique(out.labels)) <= set(np.unique(lab))


def test_outside_is_filled_and_nan_stays_local():
    A = GRIDS["plain"]
    img = np.ones(SHAPE)
    img[10, 10, 10] = np.nan
    for order in (1, 3):
        assert np.isnan(rs.sample(img, A, SHAPE, A, order=order).data).sum() == 1
    T = np.eye(4)
    T[0, 3] = 0.25  # half a voxel: exactly the two points between the NaN voxel and its neighbors
    assert np.isnan(rs.sample(img, A, SHAPE, A, transform=T).data).sum() == 2
    T[0, 3] = 100.0
    assert np.all(rs.sample(img, A, SHAPE, A, transform=T, fill=-1.0).data == -1.0)


def test_4d_volumes_are_each_alike():
    img = np.random.default_rng(2).random(SHAPE + (3,))
    T = rs.compose(rotation=(3, 4, 5), translation=(0.3, 0, 0))
    for data in (img, np.asfortranarray(img)):
        all_ = rs.sample(data, GRIDS["oblique"], SHAPE, GRIDS["plain"], transform=T).data
        for t in range(3):
            one = rs.sample(img[..., t], GRIDS["oblique"], SHAPE, GRIDS["plain"], transform=T).data
            assert np.array_equal(all_[..., t], one, equal_nan=True)


def test_table_keeps_a_vanished_label_and_coverage_judges_thin_regions():
    lab = np.zeros((16, 16, 16), dtype=np.uint16)
    lab[:8] = 1
    lab[8, 8, 8] = 2  # falls between the coarse voxel centers
    lab[12:13] = 3  # one voxel thick
    fine = np.eye(4)
    coarse = np.diag([4.0, 4, 4, 1])
    coarse[:3, 3] = 1.5
    res = rs.resample_labels(lab, fine, (4, 4, 4), coarse)
    rows = {r["label"]: r for r in res.table}
    assert rows[2]["vanished"] and rows[2]["voxels_target"] == 0 and rows[2]["voxels_source"] == 1
    assert rows[1]["mm3_source"] == 8 * 256 and rows[1]["mm3_target"] == 2 * 16 * 64
    thin = np.zeros_like(lab)
    thin[:8] = 1
    thin[10] = 3
    cov = rs.coverage(thin, fine, (4, 4, 4), coarse, per_axis=4)
    assert cov.shares[1] == 1.0
    assert cov.shares[3] == pytest.approx(0.25)
    assert rs.coverage(lab, fine, (4, 4, 4), coarse).shares[2] is None
    json.dumps(cov.record(), allow_nan=False)
    json.dumps(res.record(), allow_nan=False)


@pytest.mark.parametrize("rotation", [(10, -25, 30), (0, 90, 0), (170, 5, -140)])
def test_decompose_compose_round_trip(rotation):
    M = rs.compose((1, 2, 3), rotation, (0.7, 1.4, 1.1), (0.1, -0.2, 0.05), (4, -5, 6))
    parts = rs.decompose(M, center=(4, -5, 6))
    assert np.allclose(parts.matrix(), M, atol=1e-12, rtol=0)
    assert np.allclose(parts.scale, (0.7, 1.4, 1.1)) and np.allclose(parts.translation, (1, 2, 3))
    json.dumps(parts.record(), allow_nan=False)


def test_mirror_and_singular_are_refused():
    with pytest.raises(ValueError, match="mirror"):
        rs.decompose(np.diag([-1.0, 1, 1, 1]))
    with pytest.raises(ValueError, match="mirror"):
        rs.compose(scale=(1, -1, 1))
    with pytest.raises(ValueError, match="singular"):
        rs.decompose(np.diag([0.0, 1, 1, 1]))
    with pytest.raises(ValueError, match="singular"):
        rs.compose(scale=(1, 0, 1))


def test_inverse_of_a_chain_returns_the_points():
    steps = [rs.compose((3, -1, 2), (30, 20, -10), (0.7, 1.4, 1.0)), rs.compose((0, 5, 0), (0, 0, 45))]
    pts = np.random.default_rng(3).uniform(-50, 50, (100, 3))
    hom = np.concatenate([pts, np.ones((100, 1))], axis=1)
    back = hom @ rs.chain(steps).T @ rs.chain(rs.inverse(steps)).T
    assert np.abs(back[:, :3] - pts).max() < 1e-9


CENTER = (0.0, 0.0, 0.0)
TRUTH = {"rigid": [rs.compose((2, -1.5, 1), (30, -15, 20)), rs.compose((-1, 2, 0), (-10, 30, -30))],
         "similarity": [rs.compose((1, 1, -1), (20, 25, -30), (1.4,) * 3), rs.compose((0, 0, 1), (-30, 0, 15), (0.7,) * 3)],
         "affine": [rs.compose((1, -2, 1), (25, -20, 30), (1.4, 0.7, 1.1)), rs.compose((0, 1, 0), (-15, 10, -25),
                                                                                     (0.8, 1.3, 0.9))]}


def _noisy(mask, rng, share=0.05):
    """Change a share of the surface voxels."""
    inner = mask.copy()
    for axis in range(3):
        inner &= np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
    surface = np.argwhere(mask & ~inner)
    pick = surface[rng.random(len(surface)) < share]
    out = mask.copy()
    out[tuple(pick.T)] = False
    pick = surface[rng.random(len(surface)) < share]
    out[tuple(np.minimum(pick + (1, 0, 0), np.array(mask.shape) - 1).T)] = True
    return out


def _corner_error(mask, A, found, truth):
    idx = np.argwhere(mask)
    corners = np.array(list(itertools.product(*zip(idx.min(0), idx.max(0))))) @ A[:3, :3].T + A[:3, 3]
    hom = np.concatenate([corners, np.ones((8, 1))], axis=1)
    return np.linalg.norm((hom @ (found - truth).T)[:, :3], axis=1).max()


@pytest.mark.parametrize("name", sorted(GRIDS))
@pytest.mark.parametrize("model,case", [(m, i) for m in sorted(TRUTH) for i in range(2)])
def test_mask_affine_recovers_known_transform(model, case, name):
    rng = np.random.default_rng(4)
    truth = TRUTH[model][case]
    base = GRIDS[name][:3, :3] / 0.5
    moving_shape, fixed_shape = (72, 56, 36), (80, 80, 80)
    Am = _affine((0.25, 0.25, 0.5), shape=moving_shape)  # voxel sizes differ by a factor of 3
    Af = np.eye(4)
    Af[:3, :3] = base * 0.75 * (0.5 if model == "similarity" and case else 1.0)
    Af[:3, 3] = truth[:3, 3] - Af[:3, :3] @ ((np.array(fixed_shape) - 1) / 2.0)
    moving = _noisy(_phantom(moving_shape, Am) > 0, rng)
    fixed = _noisy(_phantom(fixed_shape, Af, truth) > 0, rng)
    res = rs.mask_affine(moving, Am, fixed, Af, model=model)
    error = _corner_error(moving, Am, res.matrix, truth)
    voxel = np.linalg.norm(Af[:3, 0])
    assert error <= voxel, "corner error %.3f mm, voxel %.3f mm" % (error, voxel)
    assert res.dice_after > 0.85 and res.dice_after > res.dice_before and not res.far_off
    assert np.linalg.det(res.matrix[:3, :3]) > 0
    json.dumps(res.record(), allow_nan=False)


def test_mask_affine_affine12_recovers_a_shear():
    truth = rs.compose((1, 0, -1), (10, -5, 15), (1.2, 0.9, 1.0), (0.15, 0, -0.1))
    A = _affine((0.4, 0.4, 0.4), shape=(56, 48, 40))
    res = rs.mask_affine(_phantom((56, 48, 40), A) > 0, A, _phantom((56, 48, 40), A, truth) > 0, A, model="affine12")
    assert _corner_error(_phantom((56, 48, 40), A) > 0, A, res.matrix, truth) <= 0.4


def test_mask_affine_near_symmetric_shape_is_not_mirrored(grid):
    A = grid
    x = _world(SHAPE, A)
    mask = (x[..., 0] / 5) ** 2 + (x[..., 1] / 5) ** 2 + (x[..., 2] / 5.1) ** 2 <= 1
    res = rs.mask_affine(mask, A, mask, A, model="rigid")
    assert np.linalg.det(res.matrix[:3, :3]) == pytest.approx(1.0)
    assert np.degrees(np.arccos(min((np.trace(res.matrix[:3, :3]) - 1) / 2, 1.0))) < 5
    assert res.dice_after > 0.97


def test_mask_affine_refuses_empty_and_marks_far_off():
    A = np.eye(4)
    mask = np.zeros((20, 20, 20), bool)
    with pytest.raises(ValueError, match="empty"):
        rs.mask_affine(mask, A, mask, A)
    ball = mask.copy()
    ball[4:16, 4:16, 4:16] = True
    plate = mask.copy()
    plate[2:18, 2:18, 9] = True
    res = rs.mask_affine(ball, A, plate, A, model="rigid")
    assert res.far_off and res.dice_after < 0.5 and any("far off" in r for r in res.reasons)


def _measure(function):
    tracemalloc.start()
    try:
        wall, cpu = time.perf_counter(), time.process_time()
        result = function()
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, wall, cpu, peak


def test_speed_and_memory(request):
    # P7: measured without tracemalloc for the times, with it for the memory
    lab = np.zeros((512, 512, 200), dtype=np.int32)
    for i, j, k in itertools.product(range(8), range(8), range(5)):
        lab[i * 64:i * 64 + 48, j * 64:j * 64 + 48, k * 40:k * 40 + 30] = 1 + i + 8 * j + 64 * k
    A = np.diag([0.05, 0.05, 0.1, 1])
    G = np.diag([0.27, 0.27, 0.83, 1])
    times = []
    for _ in range(3):  # lowest of three: one wall clock run is noisy on a full node
        start = time.perf_counter()
        rs.resample_labels(lab, A, (96, 96, 24), G, transform=rs.compose(rotation=(3, 4, 5)))
        times.append(time.perf_counter() - start)
    t_labels = min(times)
    del lab

    img = np.zeros((96, 96, 24, 300), dtype=np.float32, order="F")
    move = rs.compose(translation=(0.3, 0.1, 0), rotation=(3, 4, 5))
    start = time.process_time()
    rs.sample(img, G, (96, 96, 24), G, transform=move)
    t_series = time.process_time() - start
    out, _, _, peak = _measure(lambda: rs.sample(img, G, (96, 96, 24), G, transform=move))
    extra = (peak - out.data.nbytes) / 1e6
    del img, out

    shape = (256, 256, 100)
    Am = _affine((0.07, 0.07, 0.15), shape=shape)
    moving = _phantom(shape, Am) > 0
    fixed = _phantom(shape, Am, rs.compose((1, 0, 0), (10, -8, 12), (1.1, 0.9, 1.0))) > 0
    start = time.perf_counter()
    res = rs.mask_affine(moving, Am, fixed, Am)
    t_mask = time.perf_counter() - start

    line = ("P7: labels %.2f s (<1); 4D %.1f CPU s (<20), %.0f MB extra (<300); mask_affine %.1f s (<20), Dice %.3f"
            % (t_labels, t_series, extra, t_mask, res.dice_after))
    request.config.add_cleanup(lambda: print(line, flush=True))
    assert t_labels < 1 and t_series < 20 and extra < 300 and t_mask < 20, line
