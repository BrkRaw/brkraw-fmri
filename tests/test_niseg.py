"""Brain mask with the niseg Python API (a fake niseg package): availability, models, predict, step, cache, layout."""
import sys
import threading
import types

import numpy as np
import pytest
from brkraw.core import config as bconfig

from brkraw_fmri import Cancelled, niseg, viewer
from test_viewer_hook import AFFINE, SHAPE, TR, FakeApp, LabelAPI, _walk, gui, make_data


class Run:
    def __init__(self, plugin, run_id, alias="", created="20261027T161020"):
        self.plugin, self.run_id, self.alias, self.created_at = plugin, run_id, alias, created
        self.ref = "%s/%s" % (plugin, run_id)


class Fake:
    """State of the fake niseg package."""

    def __init__(self):
        self.runs = [Run("smallunet3d", "r1", "best"), Run("smallunet3d", "r2")]
        self.loaded = []
        self.predicted = 0
        self.fail = None
        self.hook = None


@pytest.fixture
def fake(monkeypatch):
    st = Fake()
    pkg = types.ModuleType("niseg")
    models = types.ModuleType("niseg.models")
    store = types.ModuleType("niseg.models.store")
    engine = types.ModuleType("niseg.engine")
    pred = types.ModuleType("niseg.engine.predict")
    store.list_runs = lambda *a, **k: list(st.runs)

    def resolve(ref, root=None):
        for r in st.runs:
            if ref in (r.ref, r.alias):
                return types.SimpleNamespace(ref=r.ref, plugin_name=r.plugin)
        raise LookupError("no model %s" % ref)

    store.resolve_model_ref = resolve

    def load(model, device="cpu"):
        st.loaded.append((model.ref, device))
        return "predictor"

    def run(predictor, image):
        assert predictor == "predictor" and type(image).__name__ == "Nifti1Image"
        st.predicted += 1
        if st.hook:
            st.hook()
        if st.fail:
            raise RuntimeError(st.fail)
        m = np.zeros(image.shape, dtype=np.uint8)
        m[: image.shape[0] // 2] = 1
        return m

    pred.load_predictor, pred.run_predictor = load, run
    pkg.models, pkg.engine, models.store, engine.predict = models, engine, store, pred
    for name, mod in (("niseg", pkg), ("niseg.models", models), ("niseg.models.store", store),
                      ("niseg.engine", engine), ("niseg.engine.predict", pred)):
        monkeypatch.setitem(sys.modules, name, mod)
    return st


@pytest.fixture
def no_niseg(monkeypatch):
    for name in ("niseg", "niseg.models", "niseg.models.store", "niseg.engine", "niseg.engine.predict"):
        monkeypatch.setitem(sys.modules, name, None)  # import raises ImportError


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "brkraw_cache"
    monkeypatch.setattr(bconfig, "cache_dir", lambda root_=None: root)
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: {})
    return root


class NisegAPI(LabelAPI):
    scan_id = 3
    reco_id = 1
    dataset_path = "/data/study1"
    underlay = None

    def get_underlay(self):
        return self.underlay


def make_ctl(tmp_path):
    app = FakeApp(tmp_path)
    app.viewer_api = NisegAPI(make_data(), tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    return c


def opts(**kw):
    return dict({"niseg_model": "smallunet3d/r1", "niseg_device": "cpu"}, **kw)


# ---- niseg module
def test_available_and_models(fake, no_niseg):
    ok, why = niseg.available()
    assert not ok and "pip install" in why and "brkraw-fmri[niseg]" in why


def test_available_with_fake_and_model_list(fake):
    assert niseg.available() == (True, "")
    assert niseg.models() == [("smallunet3d/r1", "smallunet3d", "20261027T161020", "best"),
                              ("smallunet3d/r2", "smallunet3d", "20261027T161020", "")]
    assert niseg.needs_torch("smallunet3d") and not niseg.needs_torch("other")


def test_settings_from_config():
    cfg = {"fmri": {"niseg": {"model": " m ", "device": ""}}}
    assert niseg.settings(cfg) == {"model": "m", "device": "cpu"}
    assert niseg.settings(None) == {"model": "", "device": "cpu"}
    assert niseg.settings({"fmri": {"niseg": {"device": "gpu"}}})["device"] == "gpu"


def test_predict_mask_record_and_device(fake):
    img = make_data().mean(axis=3)
    seen = []
    mask, rec = niseg.predict(img, AFFINE, model="best", device="gpu", progress=lambda a, b: seen.append(a))
    assert mask.dtype == bool and mask.shape == img.shape and mask[:4].all() and not mask[4:].any()
    assert fake.loaded == [("smallunet3d/r1", "gpu")]  # the alias resolved; the device passed through
    assert rec["model"] == "smallunet3d/r1" and rec["device"] == "gpu" and rec["seconds"] >= 0
    assert "niseg running" in seen and "niseg" in rec["versions"]


def test_predict_errors(fake, no_niseg):
    with pytest.raises(ValueError, match="pip install"):
        niseg.predict(np.ones((4, 4, 2)), AFFINE, model="m")


def test_predict_errors_with_niseg(fake):
    img = np.ones((4, 4, 2))
    with pytest.raises(ValueError, match="3D"):
        niseg.predict(np.ones((2, 2, 2, 2)), AFFINE, model="m")
    with pytest.raises(ValueError, match="device"):
        niseg.predict(img, AFFINE, model="smallunet3d/r1", device="tpu")
    with pytest.raises(ValueError, match="model: got none"):
        niseg.predict(img, AFFINE, model=" ")
    with pytest.raises(ValueError, match="niseg model nope"):
        niseg.predict(img, AFFINE, model="nope")
    fake.fail = "CUDA exploded"
    with pytest.raises(ValueError, match="niseg failed: CUDA exploded"):
        niseg.predict(img, AFFINE, model="smallunet3d/r1")


def test_predict_cancel(fake):
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        niseg.predict(np.ones((4, 4, 2)), AFFINE, model="smallunet3d/r1", cancel=ev)
    assert fake.predicted == 0
    ev.clear()
    fake.hook = ev.set  # cancel pressed during the prediction: honoured right after it
    with pytest.raises(Cancelled):
        niseg.predict(np.ones((4, 4, 2)), AFFINE, model="smallunet3d/r1", cancel=ev)


def test_resample_nearest_through_affines():
    src_aff = np.diag([1.0, 1.0, 1.5, 1.0])
    m = np.zeros((16, 16, 8), dtype=bool)
    m[:8] = True
    out = niseg.resample_nearest(m, src_aff, (8, 8, 4), AFFINE)
    assert out.shape == (8, 8, 4) and out[:4].all() and not out[4:].any()
    far = niseg.resample_nearest(m, np.eye(4) + _shift(100), (8, 8, 4), AFFINE)
    assert not far.any()  # a grid that does not overlap is empty


def _shift(v):
    a = np.zeros((4, 4))
    a[:3, 3] = v
    return a


def test_mask_qc_numbers():
    m = np.zeros((10, 10, 10), dtype=bool)
    m[1:4, 1:4, 1:4] = True  # 27 voxels
    m[7, 7, 7] = True  # a second component, 1 voxel
    qc = niseg.mask_qc(m, (2.0, 2.0, 3.0))
    assert qc["n_voxels"] == 28 and qc["n_components"] == 2
    assert qc["volume_mm3"] == pytest.approx(28 * 12.0)
    assert qc["largest_fraction"] == pytest.approx(27 / 28)
    empty = niseg.mask_qc(np.zeros((3, 3, 3), dtype=bool), (1, 1, 1))
    assert empty["n_components"] == 0 and empty["volume_mm3"] == 0.0
    assert "2 components" in niseg.qc_line(qc) and "mm3" in niseg.qc_line(qc)


# ---- controller: config and disabled state
def test_config_fallback_and_field_override(tmp_path, monkeypatch, fake, no_niseg):
    ctl = make_ctl(tmp_path)
    assert not ctl.niseg_enabled()
    cfg = {"fmri": {"niseg": {"model": "cfg-model", "device": "gpu"}}}
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: cfg)
    assert ctl.niseg_settings() == {"model": "cfg-model", "device": "gpu"}
    over = ctl.niseg_settings({"niseg_model": "other", "niseg_device": "  "})
    assert over == {"model": "other", "device": "gpu"}
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: {"fmri": {"niseg": {"model": "m"}}})
    assert ctl.niseg_settings()["device"] == "cpu"


def test_disabled_without_niseg_refuses(tmp_path, no_niseg):
    ctl = make_ctl(tmp_path)
    with pytest.raises(ValueError, match="niseg is not installed"):
        ctl.run_niseg(opts())
    assert ctl.status == niseg.DISABLED_MSG and not ctl.running
    assert "niseg" not in [s["name"] for s in ctl.preprocess_steps({"detrend": 1})]


def test_no_model_refuses(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    with pytest.raises(ValueError, match="model: got none"):
        ctl.run_niseg({"niseg_model": ""})
    assert not ctl.running


# ---- controller: the step
def test_step_adds_layer_selects_mask_and_feeds_glm(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_niseg(opts())
    assert ctl.running == "Brain mask"
    ctl.wait()
    api = ctl.app.viewer_api
    lab = [(k, v) for k, v in api.layers.overlays.items() if v[0] == "brain (niseg)"]
    assert len(lab) == 1 and lab[0][1][2]["kind"] == "label"
    arr = lab[0][1][1]
    assert arr.shape == SHAPE[:3] and set(np.unique(arr)) == {0, 1} and arr[:4].all() and not arr[4:].any()
    assert api.names[(lab[0][0], 1)] == "brain"
    assert ctl.mask_text() == "brain (niseg)" and ctl.mask_sel[0] == "layer"
    assert "brain (niseg)" in ctl.mask_choices()
    assert "mask QC: volume" in ctl.status and "components" in ctl.status
    assert ctl.niseg_record["input"] == "mean" and ctl.niseg_record["qc"]["n_components"] == 1
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert int(np.asarray(ctl.glm_mask).sum()) == 4 * 8 * 4  # the GLM runs inside the brain mask
    ctl.run_niseg(opts(niseg_model="smallunet3d/r2"))  # a second run replaces the layer
    ctl.wait()
    assert len([1 for v in api.layers.overlays.values() if v[0] == "brain (niseg)"]) == 1


def test_device_choice_reaches_niseg(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    ctl.run_niseg(opts(niseg_device="gpu"))
    ctl.wait()
    assert fake.loaded == [("smallunet3d/r1", "gpu")]


def test_step_failure_reports_in_status(tmp_path, fake):
    fake.fail = "boom"
    ctl = make_ctl(tmp_path)
    ctl.run_niseg(opts())
    ctl.wait()
    assert ctl.status == "error: niseg failed: boom"
    assert ctl.mask_sel is None and not ctl.running


def test_preprocess_has_no_mask_step(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    steps = ctl.preprocess_steps(dict(opts(), niseg=True, detrend=1))
    assert [s["name"] for s in steps] == ["detrend"]


# ---- controller: underlay, cache, cancel
def test_underlay_input_is_resampled_to_the_functional_grid(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    with pytest.raises(ValueError, match="underlay: got none"):
        ctl.run_niseg(opts(niseg_input="underlay"))
    ctl.app.viewer_api.underlay = (np.random.default_rng(0).random((16, 16, 8)), np.diag([1.0, 1.0, 1.5, 1.0]))
    ctl.run_niseg(opts(niseg_input="underlay"))
    ctl.wait()
    arr = next(v[1] for v in ctl.app.viewer_api.layers.overlays.values() if v[0] == "brain (niseg)")
    assert arr.shape == SHAPE[:3] and arr[:4].all() and not arr[4:].any()
    assert ctl.niseg_record["input"] == "underlay"


def test_mask_is_cached_and_reused(tmp_path, fake, isolated):
    ctl = make_ctl(tmp_path)
    ctl.run_niseg(opts())
    ctl.wait()
    files = sorted((isolated / "fmri").glob("*_mask-*"))
    assert [f.suffix for f in files] == [".json", ".npy"]
    import json

    rec = json.loads(files[0].read_text())
    assert rec["kind"] == "mask" and rec["record"]["qc"]["n_components"] == 1
    assert len(files[0].stem.split("_mask-")[1]) == 8
    assert "cached" in ctl.status and fake.predicted == 1
    ctl.run_niseg(opts())  # the mask comes from the cache: niseg is not called again
    ctl.wait()
    assert "from the cache" in ctl.status and ctl.mask_text() == "brain (niseg)" and fake.predicted == 1
    ctl.run_niseg(opts(niseg_model="smallunet3d/r2"))  # another model is another key
    ctl.wait()
    assert len(list((isolated / "fmri").glob("*_mask-*.npy"))) == 2 and fake.predicted == 2
    ctl.run_niseg(opts(niseg_device="gpu"))  # and so is another device
    ctl.wait()
    assert len(list((isolated / "fmri").glob("*_mask-*.npy"))) == 3


def test_cancel_during_prediction(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    started, release = threading.Event(), threading.Event()

    def hook():
        started.set()
        release.wait(10)

    fake.hook = hook
    ctl.run_niseg(opts())
    assert started.wait(10)
    ctl.cancel()
    release.set()
    ctl.wait()
    assert ctl.status == "Brain mask cancelled" and not ctl.running and ctl.mask_sel is None


# ---- layout (needs the GUI smoke switch)
@gui
def test_layout_average_data_on_top_and_one_mask_row(tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        app = FakeApp(tmp_path)
        app.viewer_api = LabelAPI(make_data(), tmp_path)
        tab = viewer.hook.build_tab(root, app)
        tab.pack()
        v = tab.fmri_vars
        root.update()
        # Mask, label, Labels and Plot markers share one row
        assert v["marker_box"].master is v["mask_box"].master
        top = v["mask_box"].master.master
        assert top.grid_slaves(row=4) == []
        # the Average data drop-down is the first row of the Average tab, above the epoch window
        data_frame = v["input_boxes"]["average"][1].master
        rows = {w.winfo_class() + str(w.grid_info()["row"]): w for w in data_frame.master.grid_slaves()}
        assert data_frame.grid_info()["row"] == 0
        others = [int(w.grid_info()["row"]) for w in data_frame.master.grid_slaves() if w is not data_frame]
        assert others and min(others) > 0 and rows
    finally:
        root.destroy()


@gui
def test_brain_mask_subtab_disabled_without_niseg(tmp_path, no_niseg):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        app = FakeApp(tmp_path)
        app.viewer_api = LabelAPI(make_data(), tmp_path)
        tab = viewer.hook.build_tab(root, app)
        tab.pack()
        v = tab.fmri_vars
        root.update()
        assert v["niseg_note"].get() == niseg.DISABLED_MSG
        assert "disabled" in v["niseg_model_box"].state()
    finally:
        root.destroy()


@gui
def test_brain_mask_subtab_with_niseg(tmp_path, fake, monkeypatch):
    tk = pytest.importorskip("tkinter")
    monkeypatch.setattr(bconfig, "resolve_config",
                        lambda root=None: {"fmri": {"niseg": {"model": "smallunet3d/r2", "device": "cpu"}}})
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        app = FakeApp(tmp_path)
        app.viewer_api = LabelAPI(make_data(), tmp_path)
        tab = viewer.hook.build_tab(root, app)
        tab.pack()
        v = tab.fmri_vars
        root.update()
        assert set(v["niseg"]) == {"model", "device", "input", "match"}
        assert v["niseg"]["model"].get() == "smallunet3d/r2"  # the last choice in the config
        assert "disabled" not in v["niseg_model_box"].state()
        assert tuple(v["niseg_model_box"].cget("values")) == ("smallunet3d/r1", "smallunet3d/r2")
        o = v["niseg_opts"]()
        assert o == {"niseg_model": "smallunet3d/r2", "niseg_device": "cpu", "niseg_input": "mean", "niseg_match_func": False}
        assert "niseg" not in v["pp_opts"]()
    finally:
        root.destroy()


# ---- underlay: match functional resolution
def test_resample_image_nearest_onto_coarser_grid():
    src_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    src_aff[:3, 3] = [-0.5, 0, 0]
    vol = np.arange(8 * 8 * 4, dtype=float).reshape(8, 8, 4)
    dst_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    out = niseg.resample_image_nearest(vol, src_aff, (4, 4, 2), dst_aff)
    assert out.shape == (4, 4, 2) and out.dtype == np.float32
    # dst voxel (i,j,k) world = 2*(i,j,k); source index = world + 0.5 -> rint
    for i, j, k in ((0, 0, 0), (1, 2, 1), (3, 3, 1)):
        want = vol[int(np.rint(2 * i + 0.5)), 2 * j, 2 * k] if int(np.rint(2 * i + 0.5)) < 8 else 0
        assert out[i, j, k] == want
    far = niseg.resample_image_nearest(vol, np.eye(4) + _shift(100), (4, 4, 2), dst_aff)
    assert not far.any()
    assert niseg.grids_differ((8, 8, 4), AFFINE, (8, 8, 4), AFFINE) is False
    assert niseg.grids_differ((8, 8, 4), AFFINE, (8, 8, 4), AFFINE + 1e-3 * np.eye(4))
    assert niseg.grids_differ((8, 8, 4), AFFINE, (8, 8, 5), AFFINE)
    assert niseg.grid_text((8, 8, 4), AFFINE) == "8x8x4 @ 2x2x3 mm"


@pytest.mark.parametrize("match", [False, True])
def test_underlay_match_option(tmp_path, fake, monkeypatch, match):
    ctl = make_ctl(tmp_path)
    ctl.app.viewer_api.underlay = (np.random.default_rng(0).random((16, 16, 8)) + 1, np.diag([1.0, 1.0, 1.5, 1.0]))
    seen = []
    real = niseg.predict

    def spy(img, aff, **kw):
        seen.append((np.asarray(img).shape, np.asarray(aff)))
        return real(img, aff, **kw)

    monkeypatch.setattr(niseg, "predict", spy)
    ctl.run_niseg(opts(niseg_input="underlay", niseg_match_func=match))
    ctl.wait()
    arr = next(v[1] for v in ctl.app.viewer_api.layers.overlays.values() if v[0] == "brain (niseg)")
    assert arr.shape == SHAPE[:3]
    if match:
        assert seen[0][0] == SHAPE[:3] and np.allclose(seen[0][1], AFFINE)
        assert ctl.niseg_record["resample"] == "nearest-to-functional"
    else:
        assert seen[0][0] == (16, 16, 8)
        assert ctl.niseg_record["resample"] == "native"
    assert ctl.niseg_record["input"] == "underlay"
    assert "resample=" + ("nearest-to-functional" if match else "native") in ctl.status


def test_match_ignored_for_mean_or_equal_grid_and_cache_key(tmp_path, fake, isolated):
    ctl = make_ctl(tmp_path)
    ctl.run_niseg(opts(niseg_match_func=True))  # mean input: option has no effect
    ctl.wait()
    assert "resample" not in ctl.niseg_record
    ctl.app.viewer_api.underlay = (np.ones(SHAPE[:3]), AFFINE)  # equal grid: no resampling needed
    ctl.run_niseg(opts(niseg_input="underlay", niseg_match_func=True))
    ctl.wait()
    assert ctl.niseg_record["resample"] == "native"
    ctl.app.viewer_api.underlay = (np.ones((16, 16, 8)), np.diag([1.0, 1.0, 1.5, 1.0]))
    n0 = len(list((isolated / "fmri").glob("*_mask-*.npy")))
    for m in (False, True):
        ctl.run_niseg(opts(niseg_input="underlay", niseg_match_func=m))
        ctl.wait()
    assert len(list((isolated / "fmri").glob("*_mask-*.npy"))) == n0 + 2  # on/off do not collide
