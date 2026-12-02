"""File cache of Preprocessed / Averaged data: int16 linear scaling, keys, scan change, older viewer."""
import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import viewer
from test_viewer_hook import AFFINE, DerivedAPI, FakeApp, TR, make_data


# ---- int16 scaling
def test_int16_round_trip_error_within_half_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(50.0, 20.0, (5, 6, 3, 4))
    stored, slope, inter = viewer.int16_encode(x)
    assert stored.dtype == np.int16
    back = viewer.int16_decode(stored, slope, inter)
    assert back.dtype == np.float32
    assert np.abs(back - x).max() <= slope / 2 * 1.01 + 1e-4


def test_int16_nan_kept_and_constant_image():
    x = np.arange(24, dtype=float).reshape(2, 3, 4)
    x[0, 0, 0] = np.nan
    stored, slope, inter = viewer.int16_encode(x)
    assert stored[0, 0, 0] == -32768
    back = viewer.int16_decode(stored, slope, inter)
    assert np.isnan(back[0, 0, 0]) and np.isfinite(back).sum() == 23
    const = np.full((3, 3, 2), 7.5)
    stored, slope, inter = viewer.int16_encode(const)
    assert slope == 1.0
    assert np.allclose(viewer.int16_decode(stored, slope, inter), 7.5)
    allnan = np.full((2, 2), np.nan)
    assert np.isnan(viewer.int16_decode(*viewer.int16_encode(allnan))).all()


def test_nifti_file_is_int16_with_scl_fields(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(10.0, 3.0, (4, 4, 3, 5))
    x[1, 1, 1, 1] = np.nan
    path = tmp_path / "c.nii"
    viewer.write_int16_nifti(path, x, AFFINE, TR)
    img = nib.load(str(path))
    assert img.get_data_dtype() == np.int16 and img.shape == x.shape
    slope, inter = img.dataobj.slope, img.dataobj.inter
    assert slope > 0
    back, aff = viewer.read_int16_nifti(path)
    assert np.allclose(aff, AFFINE) and np.isnan(back[1, 1, 1, 1])
    other = np.asarray(img.get_fdata())  # any NIfTI reader sees the float values
    ok = np.isfinite(x)
    assert np.abs(other[ok] - x[ok]).max() <= slope
    assert np.abs(back[ok] - x[ok]).max() <= slope / 2 * 1.01 + 1e-4
    assert not list(tmp_path.glob("*.part"))


def test_key_changes_with_parameters():
    a = viewer.params_hash({"steps": [{"name": "detrend", "order": 1}], "tr": 2.0})
    assert a == viewer.params_hash({"tr": 2.0, "steps": [{"order": 1, "name": "detrend"}]})
    assert a != viewer.params_hash({"steps": [{"name": "detrend", "order": 2}], "tr": 2.0})
    assert a != viewer.params_hash({"steps": [{"name": "detrend", "order": 1}], "tr": 1.5})


# ---- controller
class CacheAPI(DerivedAPI):
    scan_id = 3
    reco_id = 1
    dataset_path = "/data/study1"

    def __init__(self, data, out):
        super().__init__(data, out)
        self.cache_root = out / "cache"

    def cache_dir(self, name):
        p = self.cache_root / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def cached_ctl(tmp_path, api_cls=CacheAPI):
    app = FakeApp(tmp_path)
    app.viewer_api = api_cls(make_data(), tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    c.attach()
    c.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return c


def test_preprocess_and_average_are_cached_as_int16(tmp_path):
    ctl = cached_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    folder = ctl.scan_cache_folder()
    assert folder.parent.parent == tmp_path / "cache" / "fmri" and folder.name == "scan3_reco1"
    files = sorted(folder.glob("preprocessed_*.nii"))
    assert len(files) == 1 and files[0].with_suffix(".json").is_file()
    assert nib.load(str(files[0])).get_data_dtype() == np.int16
    assert "cached" in ctl.status
    ctl.run_average({"pre": 4.0, "post": 20.0})
    ctl.wait()
    assert len(list(folder.glob("averaged_*.nii"))) == 1


def test_scan_change_then_back_offers_cached_data(tmp_path):
    ctl = cached_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    pp = ctl.preprocessed.copy()
    ctl.run_average({"pre": 4.0, "post": 20.0})
    ctl.wait()
    avg = np.asarray(ctl.averaged["data"]).copy()
    api = ctl.app.viewer_api
    api.scan_id = 4
    api.events.emit("scan_changed")
    assert ctl.preprocessed is None and ctl.available_data() == ["Raw"]
    api.scan_id = 3
    api.events.emit("scan_changed")
    assert ctl.available_data() == ["Raw", "Preprocessed (cached)", "Averaged (cached)"]
    ctl.select_data("Preprocessed (cached)")
    assert ctl.data_kind == "Preprocessed" and ctl.preprocessed.shape == pp.shape
    assert np.abs(ctl.preprocessed - pp).max() <= (pp.max() - pp.min()) / 65534.0 * 0.51 + 1e-3
    ctl.select_data("Averaged (cached)")
    assert ctl.data_kind == "Averaged"
    assert np.allclose(ctl.averaged["data"], avg, atol=(avg.max() - avg.min()) / 65534.0 + 1e-3)
    assert ctl.averaged["n_events"] > 0 and len(ctl.averaged["time"]) == avg.shape[3]


def test_same_parameters_read_the_cache(tmp_path, monkeypatch):
    ctl = cached_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    calls = []
    orig = viewer.preprocess.run_pipeline
    monkeypatch.setattr(viewer.preprocess, "run_pipeline",
                        lambda *a, **k: calls.append(1) or orig(*a, **k))
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert not calls and "from the cache" in ctl.status
    ctl.run_preprocess({"detrend": 2})  # other parameters: computed again, a second file
    ctl.wait()
    assert calls and len(list(ctl.scan_cache_folder().glob("preprocessed_*.nii"))) == 2


def test_older_viewer_without_cache_dir_works(tmp_path):
    ctl = cached_ctl(tmp_path, DerivedAPI)
    assert ctl.scan_cache_folder() is None
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed" and "no cache" in ctl.status
    assert ctl.available_data() == ["Raw", "Preprocessed"]


def test_cache_write_failure_does_not_break(tmp_path, monkeypatch):
    ctl = cached_ctl(tmp_path)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(viewer, "write_int16_nifti", boom)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed" and "cache not written" in ctl.status
