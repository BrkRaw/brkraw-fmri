"""File cache of Preprocessed / Averaged data: int16 linear scaling, keys, scan change, older viewer."""
import json

from brkraw.core import config as bconfig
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

    def scan_identity(self):
        return {"dataset_path": self.dataset_path, "scan_id": self.scan_id, "reco_id": self.reco_id,
                "visu_uid": "1.2.3.4", "study_uid": "1.2.3.9"}


class PathAPI(DerivedAPI):
    """An older viewer: no scan_identity, only dataset_path / scan_id / reco_id."""
    scan_id = 3
    reco_id = 1
    dataset_path = "/data/study1"


@pytest.fixture(autouse=True)
def brkraw_cache(tmp_path, monkeypatch):
    root = tmp_path / "brkraw_cache"
    monkeypatch.setattr(bconfig, "cache_dir", lambda root_=None: root)
    return root


def cached_ctl(tmp_path, api_cls=CacheAPI):
    app = FakeApp(tmp_path)
    app.viewer_api = api_cls(make_data(), tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    c.attach()
    c.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return c


def test_preprocess_and_average_are_cached_as_int16(tmp_path, brkraw_cache):
    ctl = cached_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    folder = ctl.scan_cache_folder()
    assert folder == brkraw_cache / "fmri"
    did = ctl._data_id()
    files = sorted(folder.glob("%s_pp-*.npy" % did))
    assert len(files) == 1 and files[0].with_suffix(".json").is_file()
    assert np.load(str(files[0]), mmap_mode="r").dtype == np.int16
    meta = json.loads(files[0].with_suffix(".json").read_text())
    assert meta["dtype"] == "int16" and "slope" in meta and "inter" in meta
    assert np.asarray(meta["affine"]).shape == (4, 4) and meta["record"]
    assert "cached" in ctl.status
    ctl.run_average({"pre": 4.0, "post": 20.0})
    ctl.wait()
    assert len(list(folder.glob("%s_avg-*.npy" % did))) == 1
    assert not list(folder.glob("*.part")) and not list(folder.glob("*.nii"))


def test_files_without_json_are_ignored(tmp_path):
    ctl = cached_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    folder = ctl.scan_cache_folder()
    for js in folder.glob("*.json"):
        js.unlink()
    assert ctl.cache_files("preprocessed") == []


def test_identity_keys():
    a = viewer.params_hash({"s": 1}, 8)
    assert len(a) == 8 and a == viewer.params_hash({"s": 1}, 8)


def test_data_id_follows_identity_and_fallback(tmp_path):
    c1 = cached_ctl(tmp_path)
    d1 = c1._data_id()
    assert len(d1) == 12
    c1.app.viewer_api.scan_id = 4
    assert c1._data_id() != d1
    c1.app.viewer_api.scan_id = 3
    assert c1._data_id() == d1
    c2 = cached_ctl(tmp_path, PathAPI)  # fallback: dataset_path + scan + reco
    assert c2._data_id() not in (None, d1)
    c2.app.viewer_api.dataset_path = "/data/other"
    assert c2._data_id() != cached_ctl(tmp_path, PathAPI)._data_id()


def test_processing_key_sensitive_to_own_fields_only():
    f = viewer.FmriController._proc_key
    a = f("preprocessed", {"steps": [1], "tr": 2.0})
    assert a.startswith("pp-") and len(a) == 11
    assert a == f("preprocessed", {"tr": 2.0, "steps": [1]})
    assert a != f("preprocessed", {"steps": [1], "tr": 1.0})
    assert f("averaged", {"pre": 1}).startswith("avg-")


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
    assert calls and len(list(ctl.scan_cache_folder().glob("*_pp-*.npy"))) == 2


def test_viewer_without_identity_works_without_cache(tmp_path):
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

    monkeypatch.setattr(np, "save", boom)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed" and "cache not written" in ctl.status
