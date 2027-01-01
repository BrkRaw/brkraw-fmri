"""steps.preprocess_files (file to file) against steps.preprocess (arrays)."""
import os
import shutil
import threading
from collections import namedtuple

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import Cancelled, distortion, held, motion, preprocess, steps

VOX = np.array([0.5, 0.5, 1.0])
AFFINE = np.diag([*VOX, 1.0])
SHAPE, N, TR = (24, 22, 16), 24, 2.0
TIMES = tuple(float(v) for v in np.linspace(0.0, 1.8, SHAPE[2]))


@pytest.fixture(params=["numpy", "rust"])
def engine(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(held, "_backend", lambda name: None)
        monkeypatch.setattr(preprocess, "_accelerator", lambda: (None, ""))
    elif any(held._backend(name) is None
             for name in ("realign_file", "smooth_file", "clean_file", "time_stats", "signals")):
        pytest.skip("Needs the file kernels in _accel")
    return request.param


def _made():
    """A series with two small motions, one jump at volume 12, a response and noise."""
    rng = np.random.default_rng(7)
    x, y, z = motion._grid_mm(SHAPE, VOX)
    volumes = []
    for t in range(N):
        shift = 0.002 * t + (0.15 if t == 12 else 0.0)
        u, v, w = x + shift, y - 0.5 * shift, z + 0.5 * shift
        a = np.exp(-((u - 1) ** 2 + 2 * v**2 + w**2 / 3) / 6)
        b = np.exp(-((u + 2) ** 2 + (v - 1) ** 2 + (w - 2) ** 2) / 3)
        c = np.exp(-((u - 2) ** 2 + (v + 2) ** 2 + (w + 3) ** 2) / 2)
        wave = 1.0 + 0.02 * ((t // 4) % 2)
        volumes.append((700 + 400 * a * wave + 270 * b + 180 * c).reshape(SHAPE))
    return (np.stack(volumes, axis=-1) + rng.normal(0, 2.0, SHAPE + (N,))).astype(np.float32)


DATA = _made()
MASK = DATA.mean(axis=-1) > 730
LABELS = np.zeros(SHAPE, dtype=np.int16)
LABELS[8:13, 8:13, 6:10] = 1
LABELS[13:17, 9:14, 6:10] = 2


def _save(path, data=DATA):
    image = nib.Nifti1Image(data, AFFINE)
    image.header.set_zooms((*VOX, TR))
    nib.save(image, str(path))
    return path


def _settings(mode="rest", **changes):
    values = dict(filter_kind="high", low=0.01) if mode == "task" else \
        dict(filter_kind="band", low=0.02, high=0.2)
    values.update(changes)
    return steps.PreprocessSettings(mode, TR, **values)


def _same(a, b, loose, where="record"):
    """Equal but for numbers with a fraction; ``loose`` for what follows from estimated motion."""
    assert type(a) is type(b), (where, a, b)
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            if key == "motion" and where == "record":
                continue  # compared as displacement
            if key == "n_jobs":
                continue  # the threads of clean_file, checked in _compare
            if key == "values_outside":
                assert abs(a[key] - b[key]) <= 0.01 * b[key], (where, key, a[key], b[key])
            else:
                _same(a[key], b[key], loose, "%s.%s" % (where, key))
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (one, two) in enumerate(zip(a, b)):
            _same(one, two, loose, "%s[%d]" % (where, i))
    elif isinstance(a, float):
        rel, atol = (1e-2, 2e-3) if loose else (1e-4, 1e-6)
        assert abs(a - b) <= max(rel * abs(b), atol), (where, a, b)
    else:
        assert a == b, (where, a, b)


def _compare(tmp_path, settings, data=DATA, mask=MASK, **given):
    source = _save(tmp_path / "source scan.nii", data)
    folder = tmp_path / "run \u03b1"
    folder.mkdir()
    (folder / "of others.txt").write_text("stays")
    arrays = dict(given)
    files = dict(given)
    if "prior" in given:
        arrays["prior"], files["prior"] = given["prior"]
    want = steps.preprocess(data, AFFINE, settings, mask, **arrays)
    got = steps.preprocess_files(source, AFFINE, settings, folder, mask, **files)

    estimated = settings.motion and given.get("motion_params") is None
    np.testing.assert_array_equal(got.censor, want.censor)
    assert (got.dof_left, got.n_used, got.warnings) == (want.dof_left, want.n_used, want.warnings)
    _same(got.record, want.record, estimated)
    assert got.record["modules"]["clean"]["clean"]["n_jobs"] == held._jobs(None)
    if estimated:
        grid = motion._grid_mm(data.shape[:3], VOX)[:, MASK.ravel()]
        for a, b in zip(got.motion, want.motion):
            diff = motion.rigid_matrix(a) - motion.rigid_matrix(b)
            shift = (diff[:3, :3] @ grid + diff[:3, 3:]) / VOX[:, None]
            assert np.linalg.norm(shift, axis=0).max() <= 0.002
    limit = 2e-4 * float(data[..., 0][MASK].mean())
    unit = {"none": limit, "grand-mean": 0.02, "percent": 0.02, "zscore": 0.01}[settings.normalize]
    names = {"series": limit, "mean": limit, "cleaned": unit, "unsmoothed": limit, "normalized": unit}
    kept = {"of others.txt"}
    for name, atol in names.items():
        a, b = getattr(got, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is None:
            continue
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=name)
        np.testing.assert_allclose(a[MASK], b[MASK], rtol=0, atol=atol, equal_nan=True, err_msg=name)
        if name != "mean":
            assert isinstance(a, np.memmap) and a.dtype == np.float32 and not a.flags.writeable
            kept.add(os.path.basename(a.filename))
    assert {p.name for p in folder.iterdir()} == kept
    if settings.smooth_mm == 0 and want.unsmoothed is not None:
        assert got.unsmoothed is got.series
    return got, want, folder


@pytest.mark.parametrize("reference", ["mean", "first", 3])
def test_rest_with_motion(tmp_path, engine, reference):
    got, _want, _folder = _compare(tmp_path, _settings(motion_reference=reference, regress_motion=6),
                                   keep_unsmoothed=True)
    assert not got.censor.all()


def test_task_with_motion_and_percent(tmp_path, engine):
    _compare(tmp_path, _settings("task", normalize="percent"), cycle=16.0)


def test_motion_without_smoothing(tmp_path, engine):
    _compare(tmp_path, _settings(smooth_mm=0), keep_unsmoothed=True)


def test_given_motion_and_spikes_without_a_mask(tmp_path, engine):
    params = np.zeros((N, 6))
    params[:, 0] = 0.002 * np.arange(N)
    params[12:, 0] += 0.2
    _compare(tmp_path, _settings(regress_motion=12), mask=None, motion_params=params)


@pytest.mark.parametrize("smooth", [0, 0.6])
@pytest.mark.parametrize("mode", ["rest", "task"])
def test_left_out_without_motion(tmp_path, engine, mode, smooth):
    _compare(tmp_path, _settings(mode, motion=False, leave_out=3, smooth_mm=smooth,
                                 normalize="zscore"), keep_unsmoothed=True)


def test_left_out_with_motion(tmp_path, engine):
    _compare(tmp_path, _settings(leave_out=2, smooth_mm=0, spikes=False))


@pytest.mark.parametrize("normalize", ["none", "grand-mean", "percent", "zscore"])
def test_global_signal_labels_and_normalize(tmp_path, engine, normalize):
    settings = _settings("task" if normalize == "grand-mean" else "rest", motion=False,
                         global_signal=True, label_signal=((1, "left"), (2, "right")),
                         label_source="made", normalize=normalize, leave_out=1)
    got, _want, _folder = _compare(tmp_path, settings, labels=LABELS)
    assert got.unsmoothed is None


@pytest.mark.parametrize("axis", [2, 0])
def test_slice_timing(tmp_path, engine, axis, monkeypatch):
    from brkraw_fmri import slicetiming

    monkeypatch.setattr(slicetiming, "_SLAB_BYTES", SHAPE[0] * SHAPE[1] * N * 4 * 5)  # slabs of 5
    times = tuple(float(v) for v in np.linspace(0.0, 1.8, SHAPE[axis]))
    _compare(tmp_path, _settings(slice_times=times, slice_axis=axis, motion=False, smooth_mm=0,
                                 leave_out=1))


def test_slice_timing_then_motion(tmp_path, engine):
    _compare(tmp_path, _settings(slice_times=TIMES))


def test_reversed_scan(tmp_path, engine):
    try:
        distortion.compiled()
    except ImportError:
        pytest.skip("distortion correction needs the compiled module")
    reverse = np.roll(DATA[..., :4], 1, axis=1)
    _compare(tmp_path, _settings(reversed_scan=(3, 1), motion=False, leave_out=2),
             reversed_series=reverse, phase_axis=1, move_mask=True)


Pair = namedtuple("Pair", "of_arrays of_files")


@pytest.mark.parametrize("smooth,keep", [(0, False), (0, True), (0.6, True)])
def test_prior(tmp_path, engine, smooth, keep):
    first = _save(tmp_path / "for the prior.nii")
    out = tmp_path / "prior.nii"
    made = steps.realign_held_file(held.Held.open(first).after(1), out, VOX, "first")
    assert isinstance(made.series, held.Held) and made.series.shape == SHAPE + (N - 1,)
    before = out.read_bytes()
    prior = Pair(steps.realign_held(DATA[..., 1:], VOX, "first"), made)
    got, _want, _folder = _compare(
        tmp_path, _settings(motion_reference="first", leave_out=1, smooth_mm=smooth),
        prior=prior, keep_unsmoothed=keep)
    assert out.read_bytes() == before
    assert got.record["motion_made_in"] == made.made_in
    with pytest.raises(ValueError, match="prior"):
        steps.preprocess_files(first, AFFINE, _settings(motion_reference="first", leave_out=1),
                               tmp_path, prior=prior.of_arrays)
    with pytest.raises(ValueError, match="prior"):
        steps.preprocess(DATA, AFFINE, _settings(motion_reference="first", leave_out=1),
                         prior=prior.of_files)


@pytest.mark.parametrize("label,changes", [
    ("distortion correction", dict(reversed_scan=(3, 1))),
    ("slice timing", dict(slice_times=TIMES)),
    ("motion correction", {}),
    ("smoothing", {}),
    ("model", {}),
    ("normalize", dict(mode="task", normalize="percent")),
])
def test_cancel_leaves_the_folder_empty(tmp_path, engine, label, changes):
    given = {}
    if "reversed_scan" in changes:
        try:
            distortion.compiled()
        except ImportError:
            pytest.skip("distortion correction needs the compiled module")
        given = dict(reversed_series=DATA[..., :2], phase_axis=1)
    source = _save(tmp_path / "source.nii")
    folder = tmp_path / "run"
    folder.mkdir()
    stop = threading.Event()

    def progress(text, fraction):
        if text == label:
            stop.set()

    with pytest.raises(Cancelled):
        steps.preprocess_files(source, AFFINE, _settings(**changes), folder, MASK,
                               progress=progress, cancel=stop, **given)
    assert stop.is_set()
    assert not list(folder.iterdir())


def test_refusals_and_full_disk(tmp_path, monkeypatch):
    source = _save(tmp_path / "source.nii")
    folder = tmp_path / "run"
    folder.mkdir()
    packed = tmp_path / "source.nii.gz"
    shutil.copyfile(source, packed)
    for bad in (DATA, packed):
        with pytest.raises(ValueError, match="source: got .* uncompressed"):
            steps.preprocess_files(bad, AFFINE, _settings(), folder)
    with pytest.raises(ValueError, match="folder"):
        steps.preprocess_files(source, AFFINE, _settings(), tmp_path / "absent")
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10**9, 10**9, 1000))
    with pytest.raises(OSError, match=r"needs .* GB .* only 1e-06 GB are free"):
        steps.preprocess_files(source, AFFINE, _settings(), folder)
    assert not list(folder.iterdir())
