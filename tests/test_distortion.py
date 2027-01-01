"""Distortion correction of a reversed blip pair, on made data only."""
import argparse
import importlib
import json
import sys
import threading

import nibabel as nib
import numpy as np
import pytest

import brkraw_fmri
from brkraw_fmri import cli, distortion, outputs, preprocess

SHAPE = (32, 20, 48)  # u, v, y with y the phase axis; moveaxis puts it elsewhere


def _accel_or_skip():
    try:
        importlib.import_module("brkraw_fmri._accel")
    except ImportError as exc:
        if exc.name != "brkraw_fmri._accel":
            raise
        pytest.skip("brkraw_fmri._accel is not in the package")


@pytest.fixture
def accel():
    _accel_or_skip()


def _truth(u, v, y):
    def blob(cu, cv, cy, ru, rv, ry, a):
        r = np.sqrt(((u - cu) / ru) ** 2 + ((v - cv) / rv) ** 2 + ((y - cy) / ry) ** 2)
        return a * 0.5 * (1 - np.tanh((r - 1) * min(ru, rv, ry)))

    t = blob(15.5, 9.5, 23.5, 12, 8, 14, 100.0)
    t = t + blob(11, 9, 18, 4, 4, 5, 60) - blob(20, 10, 29, 4, 3, 4, 50) + blob(17, 8, 25, 3, 3, 3, 40)
    return t * (1 + 0.15 * np.sin(u * 0.9) * np.sin(y * 0.7 + v * 0.4))


def _field(u, v, y, amplitude):
    return amplitude * np.exp(-(((u - 18) / 11) ** 2 + ((y - 28) / 11) ** 2 + ((v - 9) / 9) ** 2))


def _made(amplitude=6.0):
    """Normal and reversed image of an analytic object, the field and the object.

    The signal of the place y lies at y + d (normal) and y - d (reversed), divided by 1 +/- dd/dy.
    """
    nu, nv, ny = SHAPE
    u = np.arange(nu, dtype=float)[:, None, None]
    v = np.arange(nv, dtype=float)[None, :, None]
    y = np.arange(ny, dtype=float)[None, None, :]
    fine = np.linspace(-12, ny + 11, (ny + 23) * 20 + 1)
    value = _truth(u, v, fine[None, None, :])
    field = _field(u, v, fine[None, None, :], amplitude)
    slope = np.gradient(field, fine, axis=2)
    images = []
    for sign in (1, -1):
        out = np.zeros(SHAPE)
        for i in range(nu):
            for j in range(nv):
                z = fine + sign * field[i, j]
                assert (np.diff(z) > 0).all()
                out[i, j] = np.interp(np.arange(ny), z, value[i, j] / (1 + sign * slope[i, j]))
        images.append(out)
    return images[0], images[1], _field(u, v, y, amplitude), _truth(u, v, y)


@pytest.fixture(scope="module")
def made():
    return _made()


def _r(a, b, mask):
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


# ------------------------------------------------------------- J1

@pytest.mark.parametrize("axis", [0, 1, 2])
def test_field_is_found_again_on_every_axis_and_with_the_scans_exchanged(accel, made, axis):
    one, two, field, truth = (np.ascontiguousarray(np.moveaxis(a, -1, axis)) for a in made)
    obj = truth > 0.15 * truth.max()
    found = distortion.estimate_field(one, two, axis)
    assert np.median(np.abs(found - field)[obj]) <= 0.2
    corrected = distortion.apply_field(one, found, axis)
    assert corrected.dtype == np.float32
    assert _r(corrected, truth, obj) >= 0.98
    assert _r(one, truth, obj) < 0.9  # the made distortion is not a small one
    assert _r(distortion.apply_field(two, found, axis, sign=-1), truth, obj) >= 0.98
    slope = np.abs(np.diff(found, axis=axis)).max()
    assert slope <= distortion.SETTINGS["largest_slope"] + 1e-9
    exchanged = distortion.estimate_field(two, one, axis)
    np.testing.assert_allclose(exchanged, -found, rtol=0, atol=1e-6)


def test_no_field_in_gives_no_field_out(accel):
    one, two, _field_in, _truth_in = _made(0.0)
    assert np.abs(distortion.estimate_field(one, two, 2)).max() <= 0.05


def test_one_and_four_threads_give_equal_results(accel, made):
    one, two = made[0], made[1]
    a = distortion.estimate_field(one, two, 2, threads=1)
    b = distortion.estimate_field(one, two, 2, threads=4)
    np.testing.assert_array_equal(a, b)
    series = np.stack([one, 0.5 * one, two], axis=3)
    np.testing.assert_array_equal(distortion.apply_field(series, a, 2, threads=1),
                                  distortion.apply_field(series, a, 2, threads=4))


def test_series_is_corrected_volume_by_volume(accel, made):
    one, two = made[0], made[1]
    series = np.stack([one, 0.5 * one, 2.0 * one], axis=3).astype(np.float32)
    seen = []
    result = distortion.correct(series, two, 2, progress=lambda label, f: seen.append(f))
    assert result.corrected.dtype == np.float32 and result.corrected.shape == series.shape
    assert result.field.dtype == np.float32 and result.field.shape == SHAPE
    for t in range(3):
        np.testing.assert_allclose(result.corrected[..., t],
                                   distortion.apply_field(series[..., t], result.field, 2),
                                   rtol=0, atol=1e-2)
    assert result.measures["correlation_after"] > result.measures["correlation_before"]
    assert result.field_range[0] <= result.field_range[1]
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_resampling_without_a_field_keeps_the_values(accel):
    data = np.random.default_rng(0).random((5, 6, 7, 3)).astype(np.float32)
    for axis in (0, 1, 2):
        np.testing.assert_array_equal(distortion.apply_field(data, np.zeros((5, 6, 7)), axis), data)


def test_a_shift_of_whole_voxels_moves_along_the_axis_only(accel):
    data = np.random.default_rng(1).random((5, 9, 4)).astype(np.float32)
    moved = distortion.apply_field(data, np.full((5, 9, 4), 2.0), 1)
    np.testing.assert_array_equal(moved[:, :7], data[:, 2:])
    np.testing.assert_array_equal(moved[:, 7:], data[:, [8, 8]])  # the edge is repeated


def test_cancel_stops_the_work(accel, made):
    cancel = threading.Event()

    def progress(label, fraction):
        if label == "field":
            cancel.set()

    with pytest.raises(brkraw_fmri.Cancelled):
        distortion.correct(made[0], made[1], 2, progress=progress, cancel=cancel)


def test_values_that_are_not_finite_are_refused(accel):
    good = np.ones((5, 6, 7, 2), np.float32)
    bad = good.copy()
    bad[1, 1, 1, 1] = np.nan
    for series, other in ((bad, good), (good, bad)):
        with pytest.raises(ValueError, match="not finite"):
            distortion.correct(series, other, 1)


def test_without_the_module_one_sentence_says_how_to_get_it(monkeypatch):
    monkeypatch.delattr(brkraw_fmri, "_accel", raising=False)
    monkeypatch.setitem(sys.modules, "brkraw_fmri._accel", None)
    with pytest.raises(ImportError, match="build_accel.py"):
        distortion.correct(np.ones((5, 5, 5)), np.ones((5, 5, 5)), 1)


# ------------------------------------------------------------- headers

def _headers(blip=0.02, spacing=0.288, encoding=("read_enc", "phase_enc"), lines=51):
    method = {"Method": "<Bruker:EPI>", "PVM_EpiBlipOddGrad": blip, "PVM_EpiEchoSpacing": spacing,
              "PVM_EncMatrix": np.array([72, lines]), "PVM_Matrix": np.array([72, 72]),
              "PVM_EpiNShots": 1, "PVM_EncPpi": np.array([1, 1])}
    return distortion.read_scan(method, {"VisuAcqGradEncoding": np.array(encoding)})


def test_headers_give_axis_and_factor_to_hz():
    facts = distortion.check_pair(_headers(), _headers(blip=-0.02), (1, 2))
    assert facts["axis"] == 1 and facts["blips"] == [0.02, -0.02]
    assert facts["hz_per_voxel"] == pytest.approx(1000.0 / (0.288 * 72))
    swapped = ("phase_enc", "read_enc")
    assert distortion.check_pair(_headers(encoding=swapped), _headers(blip=-0.02, encoding=swapped),
                                 (1, 2))["axis"] == 0


@pytest.mark.parametrize("other, words", [
    (dict(), ("opposite", "0.02")),
    (dict(blip=-0.02, spacing=0.3), ("echo spacing", "0.288", "0.3")),
    (dict(blip=-0.02, lines=72), ("phase lines", "51", "72")),
    (dict(blip=-0.02, encoding=("phase_enc", "read_enc")), ("phase axis", " j ", " i ")),
])
def test_headers_that_differ_stop_with_both_values(other, words):
    with pytest.raises(ValueError) as info:
        distortion.check_pair(_headers(), _headers(**other), (1, 2))
    for word in words:
        assert word in str(info.value)


def test_axis_by_hand_replaces_axis_and_blips_only():
    facts = distortion.check_pair(_headers(), _headers(encoding=("phase_enc", "read_enc")), (1, 2), 2)
    assert facts["axis"] == 2 and facts["blips"] is None
    with pytest.raises(ValueError, match="echo spacing"):
        distortion.check_pair(_headers(), _headers(spacing=0.3), (1, 2), 2)


# ------------------------------------------------------------- command line

def _run(argv):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(argv)
    return args.func(args)


@pytest.fixture
def no_config(monkeypatch):
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})


def _save(path, data, affine=None, tr=1.5):
    img = nib.Nifti1Image(data.astype(np.float32),
                          np.diag([0.4, 0.4, 0.4, 1.0]) if affine is None else affine)
    if data.ndim == 4:
        img.header.set_zooms((0.4, 0.4, 0.4, tr))
    nib.save(img, str(path))
    return str(path)


def test_command_with_nifti_files(accel, made, no_config, tmp_path, capsys):
    normal = _save(tmp_path / "run.nii.gz", np.stack([made[0]] * 2, axis=3))
    other = _save(tmp_path / "back.nii.gz", made[1])
    out = tmp_path / "out"
    argv = ["fmri", "distortion", "--nifti", normal, "--reversed", other, "--axis", "k",
            "-o", str(out) + "/"]
    assert _run(argv) == 0
    series = nib.load(str(out / "run_corrected.nii.gz"))
    assert series.get_data_dtype() == np.float32 and series.shape == SHAPE + (2,)
    assert series.header.get_zooms()[3] == pytest.approx(1.5)
    np.testing.assert_allclose(series.affine, np.diag([0.4, 0.4, 0.4, 1.0]), atol=1e-6)
    assert nib.load(str(out / "run_displacement.nii.gz")).shape == SHAPE
    record = json.loads((out / "run_distortion.json").read_text())
    assert record["axis"] == "k" and record["axis_from"] == "--axis"
    assert set(record["measures"]) == {"correlation_before", "correlation_after",
                                       "difference_before", "difference_after"}
    assert record["threads"] <= 4 and record["seconds"] >= 0 and "hz_per_voxel" not in record
    assert "correlation of the two means" in capsys.readouterr().out
    assert _run(argv) == 2
    assert "exists" in capsys.readouterr().err
    assert _run(argv + ["--overwrite"]) == 0


def test_command_says_what_to_give_and_checks_the_grid(accel, no_config, tmp_path, capsys):
    data = np.random.default_rng(0).random((6, 7, 8))
    normal = _save(tmp_path / "a.nii", data[..., None])
    moved = np.diag([0.4, 0.4, 0.4, 1.0])
    moved[0, 3] = 1.0
    other = _save(tmp_path / "b.nii", data, affine=moved)
    argv = ["fmri", "distortion", "--nifti", normal, "--reversed", other, "-o", str(tmp_path) + "/"]
    assert _run(argv) == 2
    assert "--axis i, j or k" in capsys.readouterr().err
    assert _run(argv + ["--axis", "j"]) == 2
    assert "position" in capsys.readouterr().err
    assert not list(tmp_path.glob("*corrected*"))


# ------------------------------------------------------------- a dataset

class _FakeLoader:
    """Two scans of int16 values that carry their slope in the header, as a converted dataset does."""

    images: dict = {}
    headers: dict = {}

    def __init__(self, path):
        pass

    def get_scan(self, scan_id):
        method, visu = self.headers[scan_id]
        reco = argparse.Namespace(visu_pars=visu)
        return argparse.Namespace(method=method, recos={1: reco})

    def convert(self, scan_id, reco_id=None):
        values, slope = self.images[scan_id]
        img = nib.Nifti1Image(values, np.diag([0.4, 0.4, 0.4, 1.0]), dtype=np.int16)
        img.header.set_slope_inter(slope, 0.0)
        return img


@pytest.fixture
def dataset(made, no_config, monkeypatch, tmp_path):
    from brkraw.apps import loader

    def method(blip):
        return {"Method": "<Bruker:EPI>", "PVM_EpiBlipOddGrad": blip, "PVM_EpiEchoSpacing": 0.288,
                "PVM_EncMatrix": [32, 48], "PVM_Matrix": [32, 48]}

    visu = {"VisuAcqGradEncoding": ["read_enc", "slice_enc", "phase_enc"]}
    # the same values stored with other slopes
    _FakeLoader.images = {1: (np.rint(np.stack([made[0]] * 2, axis=3) * 50).astype(np.int16), 0.02),
                          2: (np.rint(made[1] * 25).astype(np.int16)[..., None], 0.04)}
    _FakeLoader.headers = {1: (method(0.02), visu), 2: (method(-0.02), visu)}
    monkeypatch.setattr(loader, "BrukerLoader", _FakeLoader)
    monkeypatch.setattr(outputs, "planned_output", lambda *a, **k: tmp_path / "scan")
    return tmp_path


def test_command_with_a_dataset(accel, dataset):
    assert _run(["fmri", "distortion", "data", "-s", "1", "--reversed", "2"]) == 0
    record = json.loads((dataset / "scan_distortion.json").read_text())
    assert record["axis"] == "k" and record["axis_from"] == "headers"
    assert record["blip_gradients"] == [0.02, -0.02]
    assert record["hz_per_voxel"] == pytest.approx(1000.0 / (0.288 * 48))
    assert record["measures"]["correlation_after"] > record["measures"]["correlation_before"]
    corrected = np.asarray(nib.load(str(dataset / "scan_corrected.nii.gz")).dataobj)
    truth = _made()[3]
    obj = truth > 0.15 * truth.max()
    assert _r(corrected[..., 0], truth, obj) >= 0.98
    assert corrected[..., 0][obj].mean() == pytest.approx(truth[obj].mean(), rel=0.1)


def test_other_commands_read_a_dataset_with_its_slope(dataset):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="cmd"))
    (run,) = cli._runs(parser.parse_args(["fmri", "qc", "data", "-s", "1", "--tr", "2"]))
    np.testing.assert_allclose(run.data, _FakeLoader.images[1][0] * 0.02, rtol=1e-5, atol=1e-4)


# ------------------------------------------------------------- J4

def test_smooth_keeps_its_result(accel, monkeypatch):
    data = np.random.default_rng(2).random((7, 8, 9, 3)).astype(np.float32)
    rust = preprocess.smooth(data, 1.0, [0.4, 0.4, 0.4])
    monkeypatch.setattr(preprocess, "_accelerator", lambda: (None, ""))
    np.testing.assert_array_equal(rust, preprocess.smooth(data, 1.0, [0.4, 0.4, 0.4]))


def test_write_map_without_a_header_is_unchanged(tmp_path):
    path = outputs.write_map(np.ones((2, 3, 4, 5)), np.eye(4), tmp_path / "base", "result")
    img = nib.load(str(path))
    assert img.get_data_dtype() == np.float32 and img.header.get_zooms()[3] == 1.0


def test_fitting_scans_uses_headers_only(dataset, monkeypatch):
    loader = _FakeLoader("study")
    method, visu = loader.headers[2]
    monkeypatch.setattr(loader, "headers", dict(loader.headers))
    loader.headers.update({
        4: (dict(method, Method="SORDINO:EPI"), visu),
        5: (dict(method, Method="RARE"), visu),
        6: (method, {}),
        7: loader.headers[1],
        8: (method, visu),
    })
    loader.scans = [8, 7, 6, 5, 4, 3, 2, 1]  # 3 cannot be read
    monkeypatch.setattr(loader, "convert", lambda *a, **k: pytest.fail("image read"))
    assert distortion.fitting_scans(loader, 1) == [2, 8]
    assert distortion.fitting_scans(loader, 4) == []
    assert distortion.fitting_scans(loader, 1, 2) == []


def test_step_two_matches_the_command_before_leave_out(accel, made):
    from brkraw_fmri import steps

    normal, other = made[:2]
    data = np.stack([normal * (1.0 + i / 20.0) for i in range(14)], axis=3).astype(np.float32)
    expected = distortion.correct(data, other, 2)
    settings = steps.PreprocessSettings("task", 1., motion=False, spikes=False, smooth_mm=0,
                                        leave_out=2, reversed_scan=(15, 1))
    progress = []
    result = steps.preprocess(data, np.eye(4), settings, reversed_series=other, phase_axis=2,
                              progress=lambda name, f: progress.append((name, f)))
    np.testing.assert_array_equal(result.series, expected.corrected[..., 2:])
    assert result.record["modules"]["distortion"]["max_displacement_voxels"] == max(
        map(abs, expected.field_range))
    assert progress[0] == ("distortion correction", 0.0)
    assert progress[-1][1] == 1.0
    assert all(a[1] <= b[1] for a, b in zip(progress, progress[1:]))

    # A viewer can put the phase axis first and reverse its direction.
    def shown(a):
        return a.swapaxes(0, 2)[::-1]

    turned = steps.preprocess(shown(data), np.eye(4), settings,
                              reversed_series=shown(other), phase_axis=0)
    np.testing.assert_allclose(turned.series[::-1].swapaxes(0, 2), expected.corrected[..., 2:],
                               rtol=1e-5, atol=1e-4)

    stop = threading.Event()

    def cancel(label, fraction):
        if label == "field":
            stop.set()

    with pytest.raises(brkraw_fmri.Cancelled):
        steps.preprocess(data, np.eye(4), settings, reversed_series=other, phase_axis=2,
                         progress=cancel, cancel=stop)


def test_deferred_partner_is_released_before_the_field_and_turned_input_is_not_copied(
        made, monkeypatch):
    import weakref

    normal, other = made[:2]
    partner = []
    monkeypatch.setattr(distortion, "compiled", lambda: (None, None, "test"))

    def read():
        data = np.stack([other, other], axis=3).astype(np.float32)
        partner.append(weakref.ref(data))
        return data

    def estimate(first, second, axis, **kwargs):
        assert partner[0]() is None
        return np.zeros(first.shape)

    def apply(data, field, axis, **kwargs):
        if data.ndim == 4:
            assert np.shares_memory(data, original)
        return data.astype(np.float32)

    monkeypatch.setattr(distortion, "estimate_field", estimate)
    monkeypatch.setattr(distortion, "apply_field", apply)
    original = np.stack([normal] * 20, axis=3).astype(np.float32)[::-1]
    result = distortion.correct(original, read, 2)
    np.testing.assert_array_equal(result.corrected, original)
