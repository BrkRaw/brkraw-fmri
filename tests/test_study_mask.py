"""One brain mask per study: the scan masks on phantoms with known truth."""
import hashlib
import itertools
import json
import math
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import niseg
from brkraw_fmri import resample as rs
from brkraw_fmri import study_mask as sm


def _grid(vox, origin=(0, 0, 0)):
    """Axis-aligned grid whose first voxel starts at ``origin`` (voxel edges, not centers)."""
    A = np.diag(list(vox) + [1.0]).astype(float)
    A[:3, 3] = np.asarray(origin, float) + np.asarray(vox, float) / 2.0
    return A


def _centered(shape, vox, rot=(0, 0, 0), shift=(0, 0, 0)):
    A = rs.compose(rotation=rot)
    A[:3, :3] = A[:3, :3] @ np.diag(np.array(vox, float))
    A[:3, 3] = np.asarray(shift, float) - A[:3, :3] @ ((np.array(shape) - 1) / 2.0)
    return A


def _ball(shape, A, radius):
    ijk = np.moveaxis(np.indices(shape, dtype=float), 0, -1)
    x = ijk @ A[:3, :3].T + A[:3, 3]
    return ((x ** 2).sum(axis=-1) <= radius ** 2).astype(np.uint8)


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_box_edge_gives_the_known_share(cut):
    master = np.zeros((16, 8, 8), np.uint8)
    master[4:8 + cut] = 1
    mask, share, record = sm.scan_mask(master, _grid((0.1,) * 3), (4, 2, 2), _grid((0.4,) * 3))
    assert mask.dtype == np.uint8 and share.dtype == np.float32
    assert record["sub_samples"] == [8, 8, 8]
    assert np.array_equal(share, np.broadcast_to(np.float32([0, 1, cut / 4.0, 0])[:, None, None], (4, 2, 2)))
    assert np.array_equal(mask[:, 0, 0], [0, 1, int(cut >= 2), 0])


def test_min_share():
    master = np.zeros((16, 8, 8), np.uint8)
    master[4:11] = 1
    args = (master, _grid((0.1,) * 3), (4, 2, 2), _grid((0.4,) * 3))
    assert np.array_equal(sm.scan_mask(*args, min_share=0.75)[0][:, 0, 0], [0, 1, 1, 0])
    assert np.array_equal(sm.scan_mask(*args, min_share=0.76)[0][:, 0, 0], [0, 1, 0, 0])
    assert np.array_equal(sm.scan_mask(*args, min_share=1)[0][:, 0, 0], [0, 1, 0, 0])
    assert np.array_equal(sm.scan_mask(*args, min_share=1e-12)[0][:, 0, 0], [0, 1, 1, 0])


@pytest.mark.parametrize("rot", [(0, 0, 0), (12, -20, 33)])
def test_equal_grids_give_the_master_back(rot):
    shape = (12, 10, 8)
    A = _centered(shape, (0.3, 0.3, 0.5), rot)
    master = (np.random.default_rng(1).random(shape) > 0.5).astype(np.uint8)
    mask, share, record = sm.scan_mask(master, A, shape, A)
    assert np.array_equal(mask, master)
    assert np.array_equal(share, master.astype(np.float32))
    assert record["reasons"] == []


@pytest.mark.parametrize("rot", [(12, -20, 33), (45, 45, 0)])
def test_sphere_volume_on_a_rotated_and_shifted_grid(rot):
    radius = 3.4  # 8.5 functional voxels
    A = _centered((80, 80, 80), (0.1,) * 3)
    G = _centered((28, 28, 28), (0.4,) * 3, rot, (0.13, -0.27, 0.19))
    mask, _, record = sm.scan_mask(_ball((80, 80, 80), A, radius), A, (28, 28, 28), G)
    assert record["scan_mm3"] == pytest.approx(mask.sum() * 0.4 ** 3)
    assert record["scan_mm3"] == pytest.approx(4.0 / 3.0 * math.pi * radius ** 3, rel=0.03)
    assert record["reasons"] == []


def test_shares_equal_direct_sampling():
    """The voxels decided without sampling get the same share as with sampling every voxel."""
    A = _centered((30, 28, 26), (0.2, 0.2, 0.25), (5, 0, 0))
    G = _centered((11, 9, 8), (0.5, 0.5, 0.9), (-8, 14, 25), (0.3, 0.1, -0.2))
    master = _ball((30, 28, 26), A, 2.2)
    master[0] = 1
    master[10:13, 10:13, 10:13] = 0
    _, share, record = sm.scan_mask(master, A, (11, 9, 8), G)
    pull = np.linalg.inv(A) @ G
    offsets = [(np.arange(n) + 0.5) / n - 0.5 for n in record["sub_samples"]]
    offs = np.array(list(itertools.product(*offsets)))
    padded = np.pad(master, 1)
    for voxel in itertools.product(range(11), range(9), range(8)):
        c = (np.array(voxel) + offs) @ pull[:3, :3].T + pull[:3, 3]
        idx = np.clip(np.floor(c + 0.5 + 1e-8).astype(int) + 1, 0, np.array(master.shape) + 1)
        assert share[voxel] == np.float32(padded[tuple(idx.T)].mean()), voxel


def test_thick_slices_differ_from_the_nearest_method():
    master = np.zeros((8, 8, 15), np.uint8)
    master[2:6, 2:6, 6:8] = 1  # 2 of the 5 master slices of scan slice 1, its center among them
    A, G, shape = _grid((0.2,) * 3), _grid((0.4, 0.4, 1.0)), (4, 4, 3)
    mask, share, record = sm.scan_mask(master, A, shape, G)
    assert record["sub_samples"] == [4, 4, 10]
    assert share[1, 1, 1] == pytest.approx(0.4)
    assert niseg.resample_nearest(master, A, shape, G)[1, 1, 1]
    assert mask[1, 1, 1] == 0 and not mask.any()


def test_sub_sample_limits():
    master = np.ones((4, 4, 4))
    record = sm.scan_mask(master, _grid((1, 1, 1)), (2, 2, 2), _grid((0.2, 1.0, 20.0)))[2]
    assert record["sub_samples"] == [3, 3, 16]


@pytest.mark.parametrize("ratio, subs, apart", [(7.5, 15, None), (8, 16, None),
                                                (10, 16, "0.0781 mm (0.62 master voxels)")])
def test_reason_sub_sample_spacing(ratio, subs, apart):
    record = sm.scan_mask(np.ones((4, 4, 16)), _grid((0.125,) * 3), (2, 2, 1),
                          _grid((0.25, 0.25, 0.125 * ratio)))[2]
    assert record["sub_samples"] == [4, 4, subs]
    texts = [r for r in record["reasons"] if "apart" in r]
    if apart is None:
        assert texts == []
    else:
        assert len(texts) == 1 and "axis 2" in texts[0] and apart in texts[0]


def test_shift_given_as_transform():
    A = _grid((0.5,) * 3)
    master = np.zeros((12, 10, 8), np.uint8)
    master[5:9, 3:6, 2:5] = 1
    T = np.eye(4)
    T[:3, 3] = (1.0, -0.5, 0.0)  # scan world to anatomy world: +2, -1 voxels
    mask, _, record = sm.scan_mask(master, A, master.shape, A, scan_to_anatomy=T)
    assert np.array_equal(mask, np.roll(master, (-2, 1, 0), axis=(0, 1, 2)))
    assert np.array_equal(mask, rs.labels_on_scan(master, A, master.shape, A, scan_to_anatomy=T).labels)
    assert np.allclose(record["matrix"], np.linalg.inv(T))
    assert np.array_equal(mask, sm.scan_mask(master, A, master.shape, A, scan_to_anatomy=[T])[0])


def test_master_id():
    A = _centered((6, 5, 4), (0.2,) * 3)
    master = np.zeros((6, 5, 4), np.uint8)
    master[2:4, 1:3, 1:3] = 1
    ident = sm.master_id(master, A)
    assert len(ident) == 12 and int(ident, 16) >= 0
    for dtype in (bool, np.int8, np.int16, ">i4", np.uint64, np.float32):
        assert sm.master_id(master.astype(dtype), A) == ident
    assert sm.master_id(np.asfortranarray(master) * 7, A.tolist()) == ident
    other = master.copy()
    other[0, 0, 0] = 1
    assert sm.master_id(other, A) != ident
    moved = A.copy()
    moved[0, 3] += 1e-6
    assert sm.master_id(master, moved) != ident
    assert sm.master_id(master.reshape(5, 6, 4), A) != ident
    assert sm.scan_mask(master, A, (6, 5, 4), A)[2]["master_id"] == ident


def test_master_id_is_the_documented_content():
    """A value built by hand: text shape, little-endian affine, one bit per voxel in C order."""
    content = b"1x1x9;" + np.eye(4).astype("<f8").tobytes() + bytes([0b10000000, 0b10000000])
    master = np.zeros((1, 1, 9))
    master[0, 0, [0, 8]] = 2.5
    assert sm.master_id(master, np.eye(4, dtype=int)) == hashlib.sha256(content).hexdigest()[:12]


def test_record_is_plain_json():
    master = np.ones((8, 8, 8), np.int16)
    record = sm.scan_mask(master, _grid((0.1,) * 3), (2, 2, 2), _grid((0.4,) * 3))[2]
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert record["min_share"] == 0.5
    assert record["master_grid"]["shape"] == [8, 8, 8] and record["scan_grid"]["shape"] == [2, 2, 2]
    assert record["master_voxels"] == 512 and record["master_mm3"] == pytest.approx(0.512)
    assert record["scan_voxels"] == 8 and record["scan_mm3"] == pytest.approx(0.512)
    assert np.allclose(record["matrix"], np.eye(4))
    assert record["reasons"] == []


def test_reason_empty_and_volume():
    master = np.zeros((8, 8, 8), np.uint8)
    master[0] = 1  # a sheet of a quarter of a scan voxel
    reasons = sm.scan_mask(master, _grid((0.1,) * 3), (2, 2, 2), _grid((0.4,) * 3))[2]["reasons"]
    assert len(reasons) == 2 and "empty" in reasons[0] and "differs" in reasons[1]
    master[4:] = 1
    mask, _, record = sm.scan_mask(master, _grid((0.1,) * 3), (2, 2, 2), _grid((0.4,) * 3))
    assert mask.sum() == 4
    assert len(record["reasons"]) == 1 and "differs" in record["reasons"][0]


def test_reason_cut_off():
    master = np.ones((8, 8, 8), np.uint8)
    mask, _, record = sm.scan_mask(master, _grid((0.1,) * 3), (1, 2, 2), _grid((0.4,) * 3))
    assert mask.all()
    assert len(record["reasons"]) == 1 and "cut off" in record["reasons"][0] and "50.0%" in record["reasons"][0]
    away = sm.scan_mask(master, _grid((0.1,) * 3), (2, 2, 2), _grid((0.4,) * 3, (10, 10, 10)))
    assert not away[0].any() and not away[1].any()
    assert len(away[2]["reasons"]) == 2


@pytest.mark.parametrize("change, text", [
    (dict(master=np.ones((4, 4))), "3D"),
    (dict(master=np.ones((4, 4, 4, 1))), "3D"),
    (dict(master=np.full((4, 4, 4), np.nan)), "NaN"),
    (dict(master=np.zeros((4, 4, 4))), "empty"),
    (dict(master_affine=np.diag([1.0, 1.0, 0.0, 1.0])), "master_affine is singular"),
    (dict(grid_affine=np.diag([0.0, 1.0, 1.0, 1.0])), "grid_affine is singular"),
    (dict(scan_to_anatomy=np.zeros((4, 4))), "scan_to_anatomy"),
    (dict(shape=(4, 4)), "shape"),
    (dict(min_share=0), "min_share"),
    (dict(min_share=1.01), "min_share"),
    (dict(min_share=float("nan")), "min_share"),
    (dict(min_share=None), "min_share"),
])
def test_refused(change, text):
    args = dict(master=np.ones((4, 4, 4)), master_affine=np.eye(4), shape=(4, 4, 4), grid_affine=np.eye(4))
    args.update(change)
    with pytest.raises(ValueError, match=text):
        sm.scan_mask(**args)


def test_speed_and_memory():
    shape, out = (256, 256, 128), (96, 96, 40)
    A = _centered(shape, (0.1,) * 3)
    i, j, k = np.ogrid[:256, :256, :128]
    ellipsoid = ((i - 127.5) / 90.0) ** 2 + ((j - 127.5) / 100.0) ** 2 + ((k - 63.5) / 50.0) ** 2
    master = (ellipsoid <= 1).astype(np.uint8)
    G = _centered(out, (25.6 / 96, 25.6 / 96, 12.8 / 40), (3, -4, 5))
    start = time.perf_counter()
    sm.scan_mask(master, A, out, G)
    assert time.perf_counter() - start < 10.0
    tracemalloc.start()
    try:
        sm.scan_mask(master, A, out, G)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 500e6
