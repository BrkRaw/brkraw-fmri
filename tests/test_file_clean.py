"""The filter in time from file to file against the array way (clean, then steps.normalize)."""
import shutil
import threading

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import Cancelled, clean, held, steps
from brkraw_fmri.held import Held
from brkraw_fmri.quality import common

N, TR = 64, 2.0
SPACE = (6, 5, 3)


@pytest.fixture(params=["numpy", "rust"])
def code(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(held, "_backend", lambda name: None)
    elif held._backend("clean_file") is None:
        pytest.skip("the compiled module is not there")
    return request.param


def _series(space=SPACE, n=N, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    wave = 20 * np.sin(2 * np.pi * t / 16) + 0.3 * t
    data = 1000 + wave * rng.uniform(0.5, 1.5, space + (1,)) + rng.normal(0, 8, space + (n,))
    return data.astype(np.float32)


def _mask(space=SPACE):
    mask = np.ones(space, dtype=bool)
    mask[0, :, :] = False
    mask[3, 2, -1] = False
    return mask


def _cached(path, data, form):
    """``data`` as a file: int16 with a slope ("int16") or float32."""
    header = nib.Nifti1Header()
    header.set_data_shape(data.shape)
    header.set_zooms((0.2, 0.2, 0.5, TR))
    header.set_data_offset(352)
    if form == "int16":
        header.set_data_dtype(np.int16)
        header.set_slope_inter(0.125, 0.0)
        header["descrip"] = held._MARK
        codes = np.rint(data / 0.125)
        codes[~np.isfinite(data)] = held._MISSING
        packed = codes.astype("<i2")
    else:
        header.set_data_dtype(np.float32)
        packed = data.astype("<f4")
    path.write_bytes(header.binaryblock + bytes(4) + packed.tobytes(order="F"))
    return Held.open(path)


def _model(kind="band", leave=(), motion=True, drift=2, n=N):
    rng = np.random.default_rng(3)
    filters = {"none": clean.Filter(notch=((0.1, 0.02),)),
               "high": clean.Filter("high", low=0.01, notch=((0.1, 0.02),)),
               "low": clean.Filter("low", high=0.15, notch=((0.1, 0.02),)),
               "band": clean.Filter("band", low=0.01, high=0.1, notch=((0.05, 0.01),)),
               # few frequencies stay: the basis is of what is kept
               "narrow": clean.Filter("band", low=0.04, high=0.1, notch=((0.07, 0.01),)),
               "off": clean.Filter()}
    return clean.build_model(
        n, TR, filters[kind], drift,
        rng.normal(0, 0.1, (n, 6)) if motion else None,
        {"own": rng.normal(0, 1, n)} if motion else None, list(leave))


def _compare(tmp_path, data, model, normalize="none", mask=None, form="float32", n_jobs=1):
    source = _cached(tmp_path / "source.nii", data, form)
    array = np.asarray(source)
    want = clean.clean(array, model, mask)
    expected = steps.normalize(want.data, normalize, mask, want.censor)
    got = clean.clean_file(source, tmp_path / "out.nii", model, mask, normalize, n_jobs=n_jobs)
    assert nib.load(str(got.data.path)).get_data_dtype() == np.float32
    np.testing.assert_array_equal(got.censor, want.censor)
    for name in ("constant_voxels", "not_finite_voxels", "unscalable_voxels", "voxels",
                 "voxels_in_mask", "mask", "keep_mean", "scale"):
        assert got.record["clean"][name] == want.record["clean"][name], name
    assert {k: v for k, v in got.record.items() if k != "clean"} == \
        {k: v for k, v in want.record.items() if k != "clean"}
    # 2e-4 of the mean signal, in the unit of the result
    atol = {"none": 0.2, "grand-mean": 0.02, "percent": 0.02, "zscore": 0.01}[normalize]
    np.testing.assert_allclose(np.asarray(got.data), expected, rtol=0, atol=atol, equal_nan=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.nii", "source.nii"]
    return got


@pytest.mark.parametrize("leave", [(), (0, 1), (20, 21, 22, 40), (N - 2, N - 1)],
                         ids=["none", "start", "inside", "end"])
@pytest.mark.parametrize("kind", ["none", "high", "low", "band", "narrow", "off"])
def test_filters_and_left_out(tmp_path, code, kind, leave):
    model = _model(kind, leave)
    if kind == "narrow":  # with volumes left out the filter's basis keeps, else the model's
        assert model.filter_keeps if leave else model.basis_keeps
    _compare(tmp_path, _series(), model, mask=_mask())


@pytest.mark.parametrize("form", ["int16", "float32"])
@pytest.mark.parametrize("normalize", ["none", "grand-mean", "percent", "zscore"])
@pytest.mark.parametrize("masked", [False, True])
def test_normalize_with_bad_voxels(tmp_path, code, form, normalize, masked):
    data = _series()
    data[1, 1, 1, 5] = np.nan
    data[2, 2, 0] = 500.0  # constant
    data[4, 1, 2, 20] = np.nan  # only in a volume left out
    _compare(tmp_path, data, _model("high", (20,)), normalize, _mask() if masked else None, form)


@pytest.mark.parametrize("normalize", ["percent", "zscore", "grand-mean"])
def test_voxel_means_zero_and_negative(tmp_path, code, normalize):
    data = _series()
    data[1, 0, 0] = np.resize([-4.0, 4.0], N)  # the mean is exactly 0
    data[1, 1, 0] -= 2000.0
    _compare(tmp_path, data, _model("off", motion=False, drift=None), normalize)


def test_grand_mean_refusal(tmp_path, code):
    source = _cached(tmp_path / "source.nii", _series() - 5000.0, "float32")
    with pytest.raises(ValueError, match="grand-mean"):
        clean.clean_file(source, tmp_path / "out.nii", _model(), normalize="grand-mean")
    with pytest.raises(ValueError, match="grand-mean"):
        clean.normalize_file(source, tmp_path / "out.nii", "grand-mean")
    assert not (tmp_path / "out.nii").exists()


def test_one_slice(tmp_path, code):
    _compare(tmp_path, _series((7, 3, 1)), _model("band", (9,)), "percent")


def test_threads_give_the_same_bytes(tmp_path):
    if held._backend("clean_file") is None:
        pytest.skip("the compiled module is not there")
    source = _cached(tmp_path / "source.nii", _series((40, 40, 9)), "int16")
    for jobs in (1, 4):  # 9 slices: 3 slabs for 1 thread, 9 slabs (one each) for 4 threads
        clean.clean_file(source, tmp_path / ("%d.nii" % jobs), _model("band", (7,)),
                         normalize="zscore", n_jobs=jobs)
    assert (tmp_path / "1.nii").read_bytes() == (tmp_path / "4.nii").read_bytes()


@pytest.mark.parametrize("method", ["grand-mean", "percent", "zscore"])
def test_normalize_file(tmp_path, code, method):
    data = _series()
    data[1, 1, 1, 5] = np.nan
    data[2, 2, 0] = 500.0
    source = _cached(tmp_path / "source.nii", data, "float32")
    keep = np.ones(N, dtype=bool)
    keep[[0, 5, 30]] = False
    for mask, kept in ((None, None), (_mask(), keep)):
        want = steps.normalize(np.asarray(source), method, mask, kept)
        got = clean.normalize_file(source, tmp_path / "out.nii", method, mask, kept)
        np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=0.01, equal_nan=True)
    with pytest.raises(ValueError, match="nothing to write"):
        clean.normalize_file(source, tmp_path / "out.nii", "none")


def test_cancel_leaves_no_file(tmp_path, code):
    source = _cached(tmp_path / "source.nii", _series(), "float32")
    event = threading.Event()
    with pytest.raises(Cancelled):
        clean.clean_file(source, tmp_path / "out.nii", _model(), normalize="grand-mean",
                         progress=lambda label, fraction: event.set(), cancel=event)
    assert list(tmp_path.iterdir()) == [tmp_path / "source.nii"]


def test_first_error_stops_the_slabs(tmp_path):
    if held._backend("clean_file") is None:
        pytest.skip("the compiled module is not there")
    source = _cached(tmp_path / "whole.nii", _series((32, 32, 8)), "float32")
    cut = tmp_path / "cut.nii"
    shutil.copy(source.path, cut)

    def truncate(label, fraction):  # the first report comes after the file was checked
        if fraction == 0:
            with open(cut, "r+b") as file:  # 100 bytes short: only the last of 8 slabs fails
                file.truncate(source.path.stat().st_size - 100)

    with pytest.raises(OSError):  # the reading error, not "Preprocessing stopped"
        clean.clean_file(cut, tmp_path / "out.nii", _model(), n_jobs=4, progress=truncate)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cut.nii", "whole.nii"]


def test_time_stats_and_signals(tmp_path, code):
    data = _series()
    data[1, 1, 1, 5] = np.nan
    data[2, 2, 0] = 500.0
    source = _cached(tmp_path / "source.nii", data, "float32")
    use = np.arange(N) % 5 != 0
    stats = held.time_stats(source, use)
    part = data[..., use].astype(float)
    finite = np.isfinite(part).all(axis=3)
    np.testing.assert_array_equal(stats.finite, finite)
    np.testing.assert_array_equal(stats.equal, finite & (part.max(axis=3) == part.min(axis=3)))
    np.testing.assert_allclose(stats.mean, np.nanmean(part, axis=3), rtol=1e-12)
    np.testing.assert_allclose(stats.var, np.nanvar(part, axis=3), rtol=1e-10, atol=1e-10)
    regions = np.zeros(SPACE, dtype=int)
    regions[:3], regions[4:] = 1, 3  # no voxel of region 2
    mean, change = held.signals(source, regions)
    assert mean.shape == change.shape == (3, N)
    assert np.isnan(mean[1]).all() and np.isnan(change[:, 0]).all()
    for r in (1, 3):
        series = data[regions == r].astype(float)
        np.testing.assert_allclose(mean[r - 1], series.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(change[r - 1, 1:], (np.diff(series) ** 2).mean(axis=0),
                                   rtol=1e-12)


def test_dvars_of_a_held(tmp_path, code):
    data = _series()
    data[..., 30] += 60.0  # marked volumes
    data[..., 45] -= 60.0
    data[1, 1, 1, 5] = np.nan
    source = _cached(tmp_path / "source.nii", data, "float32")
    want = common.dvars(np.asarray(source), _mask())
    got = common.dvars(source, _mask())
    assert want.value["marked"]
    assert got.value["marked"] == want.value["marked"]
    for name in ("dvars", "raw", "z"):
        np.testing.assert_allclose(got.value[name], want.value[name], rtol=1e-9, equal_nan=True)
    assert (got.notes, got.reason) == (want.notes, want.reason)
    event = threading.Event()
    event.set()
    with pytest.raises(common.Cancelled):
        common.dvars(source, _mask(), cancel=event)
