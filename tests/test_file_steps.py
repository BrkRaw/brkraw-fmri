"""File steps against the independent array paths."""
import os
import threading

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import Cancelled, held, motion, preprocess, steps

VOX = np.array([0.5, 0.5, 1.0])
AFFINE = np.diag([*VOX, 1.0])


@pytest.fixture(params=["numpy", "rust"])
def engine(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(held, "_backend", lambda name: None)
        monkeypatch.setattr(preprocess, "_accelerator", lambda: (None, ""))
    elif any(held._backend(name) is None for name in ("realign_file", "smooth_file")):
        pytest.skip("Needs the file kernels in _accel")
    return request.param


def raw(tmp_path, data, *, large=False, scaled=False):
    path = tmp_path / "scan \u03b2.nii"
    image = (nib.Nifti2Image if large else nib.Nifti1Image)(data, AFFINE)
    image.header.set_zooms((*VOX, 2.5))
    if scaled:
        image.header.set_slope_inter(0.5, 40)
    nib.save(image, str(path))
    return path


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint16, np.int32, np.float32, np.float64])
def test_input_types_and_degenerate_grid(tmp_path, dtype, engine):
    v = np.arange(63).reshape(9, 7, 1, 1).astype(dtype)
    if dtype == np.int16:
        v[0, 0, 0, 0] = -32768  # a real value in ordinary NIfTI
    source = raw(tmp_path, v, large=dtype == np.float64, scaled=True)
    decoded = nib.load(str(source)).get_fdata()
    out = tmp_path / "motion 1.nii"
    result = motion.realign_file(source, out, VOX, reference=0)
    np.testing.assert_array_equal(result.params, np.zeros((1, 6)))
    moved = held.Held.open(out)
    assert moved.tr == 2.5
    np.testing.assert_array_equal(moved.affine, AFFINE)
    np.testing.assert_allclose(np.asarray(moved), decoded, atol=0.002)
    smooth = preprocess.smooth_file(source, tmp_path / "smooth.nii", 1.25, VOX)
    expected = preprocess.smooth(decoded, 1.25, VOX)
    np.testing.assert_allclose(np.asarray(smooth), expected, atol=0.003)


@pytest.mark.parametrize("peak", [False, True])
def test_missing_and_constant(tmp_path, peak, engine):
    data = np.full((12, 9, 3, 3), 100.0)
    data[4, 5, 1, 1] = np.nan
    data[..., 2] = np.nan
    if peak:
        data[6, 3, 2, 0] = 1e8
    source = held.Held.write(tmp_path / "source.nii", data)
    smooth = preprocess.smooth_file(source, tmp_path / "smoothed.nii", 0.7, VOX)
    assert smooth.dtype == (np.float32 if peak else np.int16)
    expected = preprocess.smooth(np.asarray(source, dtype=float), 0.7, VOX)
    np.testing.assert_allclose(np.asarray(smooth), expected, equal_nan=True, rtol=2e-6)
    target = tmp_path / "motion.nii"
    result = motion.realign_file(source, target, VOX, reference=1)
    assert not result.converged.any()
    assert np.isnan(result.cost).all()
    np.testing.assert_array_equal(result.params, np.zeros((3, 6)))
    assert np.isnan(held.Held.open(target).volume(2)).all()


def moving_series():
    shape = (24, 22, 16)
    x, y, z = motion._grid_mm(shape, VOX)
    volumes = []
    for t in range(10):
        u = x + 0.085 * t
        v = y - 0.035 * t
        w = z + 0.05 * t
        a = np.exp(-((u - 1) ** 2 + 2 * v**2 + w**2 / 3) / 6)
        b = np.exp(-((u + 2) ** 2 + (v - 1) ** 2 + (w - 2) ** 2) / 3)
        c = np.exp(-((u - 2) ** 2 + (v + 2) ** 2 + (w + 3) ** 2) / 2)
        volumes.append((700 + 400 * a + 270 * b + 180 * c).reshape(shape))
    return np.stack(volumes, axis=-1)


@pytest.mark.parametrize("reference", ["mean", 0])
def test_motion_and_smoothing_match_numpy(tmp_path, engine, reference, monkeypatch):
    data = moving_series()
    source = raw(tmp_path, data)
    grid = motion._grid_mm(data.shape[:3], VOX)
    mask = data.mean(axis=-1) > 710
    selection = mask if reference == 0 else None
    info = {}
    expected, p = motion.realign(data, voxel_size=VOX, reference=reference, mask=selection, info=info, n_jobs=1)
    count, near, far = steps._hold_edges(expected, data, p, VOX, None)
    limit = 2e-4 * data[mask].mean()
    outputs = []
    for jobs in [1, 4]:
        motion_path = tmp_path / ("motion %d.nii" % jobs)
        smooth_path = tmp_path / ("smooth %d.nii" % jobs)
        fit = motion.realign_file(source, motion_path, VOX, reference=reference, mask=selection, n_jobs=jobs)
        assert fit.params.shape == (10, 6)
        assert fit.iterations.shape == fit.cost.shape == fit.converged.shape == (10,)
        for a, b in zip(fit.params, p):
            diff = motion.rigid_matrix(a) - motion.rigid_matrix(b)
            shift = (diff[:3, :3] @ grid[:, mask.ravel()] + diff[:3, 3:]) / VOX[:, None]
            assert np.linalg.norm(shift, axis=0).max() <= 0.002
        assert fit.held == count
        np.testing.assert_array_equal(fit.near, near)
        np.testing.assert_array_equal(fit.far, far)
        assert fit.far.any()
        moved = held.Held.open(motion_path)
        np.testing.assert_allclose(np.asarray(moved)[mask], expected[mask], atol=limit, rtol=0)
        smoothed = preprocess.smooth_file(moved, smooth_path, 1.2, VOX, n_jobs=jobs)
        monkeypatch.setattr(preprocess, "_accelerator", lambda: (None, ""))
        baseline = preprocess.smooth(expected, 1.2, VOX)
        np.testing.assert_allclose(np.asarray(smoothed)[mask], baseline[mask], atol=limit, rtol=0)
        outputs.append((fit, motion_path.read_bytes(), smooth_path.read_bytes()))
    assert outputs[0][1:] == outputs[1][1:]
    for a, b in zip(outputs[0][0], outputs[1][0]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("step", [motion.realign_file, preprocess.smooth_file])
def test_atomic_and_cancel(tmp_path, engine, step):
    source = held.Held.write(tmp_path / "in.nii", np.ones((12, 10, 1, 3)))
    kwargs = {"fwhm_mm": 1.0} if step is preprocess.smooth_file else {}
    target = tmp_path / "out \u03bb.nii"
    stop = threading.Event()
    caller = threading.get_ident()
    seen = []

    def progress(label, fraction):
        assert threading.get_ident() == caller
        seen.append(fraction)
        assert not target.exists()
        if fraction > 0:
            stop.set()

    with pytest.raises(Cancelled):
        step(source, target, progress=progress, cancel=stop, **kwargs)
    assert seen[0] == 0
    assert list(tmp_path.iterdir()) == [source.path]
    # A regular file cannot be a directory, even when running as root.
    with pytest.raises(OSError):
        step(source, source.path / "blocked.nii", **kwargs)
    assert list(tmp_path.iterdir()) == [source.path]


def test_direct_extension_reports_failure(tmp_path):
    func = held._backend("smooth_file")
    if func is None:
        pytest.skip("Requires the Rust file smoother")
    image = held.Held.write(tmp_path / "in.nii", np.ones((9, 8, 1, 1)))
    target = tmp_path / "original.nii"
    target.write_bytes(b"previous result")

    def fail(fraction):
        if fraction == 1:
            raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        func(image.path, target, [[1.0]] * 3, 1, fail)
    assert target.read_bytes() == b"previous result"
    assert sorted(tmp_path.iterdir()) == sorted([image.path, target])


def test_worker_error_is_the_one_raised(tmp_path):
    resource = pytest.importorskip("resource")
    if held._backend("smooth_file") is None:
        pytest.skip("Requires the Rust file smoother")
    source = held.Held.write(tmp_path / "in.nii", np.ones((32, 32, 4, 64)))
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # Room for the header and ten volumes: a worker fails while the others still run.
    resource.setrlimit(resource.RLIMIT_FSIZE, (352 + 10 * 32 * 32 * 4 * 2, hard))
    try:
        with pytest.raises(OSError, match="File too large"):
            preprocess.smooth_file(source, tmp_path / "out.nii", 1.0, VOX, n_jobs=4)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert list(tmp_path.iterdir()) == [source.path]


@pytest.mark.parametrize("step", [motion.realign_file, preprocess.smooth_file])
def test_read_only_cache(tmp_path, engine, step):
    source = held.Held.write(tmp_path / "source.nii", np.ones((7, 8, 1, 1)))
    cache = tmp_path / "read only"
    cache.mkdir()
    cache.chmod(0o555)
    try:
        if os.access(cache, os.W_OK):
            pytest.skip("This account can write despite the directory mode")
        with pytest.raises(OSError):
            step(source, cache / "result.nii", **({"fwhm_mm": 1} if step is preprocess.smooth_file else {}))
        assert not list(cache.iterdir())
    finally:
        cache.chmod(0o755)
