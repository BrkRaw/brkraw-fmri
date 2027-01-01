import os
import sys
import threading

import numpy as np
import pytest

from brkraw_fmri import paradigm, viewer

TR = 2.0
SHAPE = (8, 8, 4, 120)


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    data = 100.0 + rng.normal(0, 1.0, SHAPE)
    onsets = np.arange(20.0, 220.0, 40.0)
    t = np.arange(SHAPE[3]) * TR
    box = np.zeros(SHAPE[3])
    for o in onsets:
        box[(t >= o) & (t < o + 20)] = 1.0
    data[4, 4, 2, :] += 8.0 * box
    return data


AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])


class FakeLayers:
    def __init__(self, data):
        self.data = data
        self.overlays = {}
        self.n = 0

    def get_image(self, copy=True):
        return (self.data.copy() if copy else self.data), AFFINE

    def add_overlay(self, data, affine, *, name, kind="image", **fields):
        assert data.shape == self.data.shape[:3]
        self.n += 1
        lid = "L%d" % self.n
        self.overlays[lid] = (name, np.array(data), fields)
        return lid

    def remove_overlay(self, lid):
        del self.overlays[lid]


class FakeEvents:
    def __init__(self):
        self.subs = {}
        self.n = 0

    def subscribe(self, name, cb):
        self.n += 1
        self.subs[self.n] = (name, cb)
        return self.n

    def unsubscribe(self, tok):
        del self.subs[tok]

    def emit(self, event, /, **kw):
        for n, cb in list(self.subs.values()):
            if n == event:
                cb(**kw)


class FakeView:
    crosshair = (4, 4, 2)


class FakeAPI:
    api_version = "1.0"

    def __init__(self, data, out):
        self.layers = FakeLayers(data)
        self.view = FakeView()
        self.events = FakeEvents()
        self.out = out
        self.subdirs = []
        self.rois_added = []

    class _R:
        def list(self):
            return []

    rois = _R()

    def output_base(self, scan_id=None, reco_id=None, *, subdir=None):
        self.subdirs.append(subdir)
        base = self.out / "sub-01" / "func" / "sub-01_bold"
        if subdir:
            base = self.out / subdir / "sub-01" / "func" / "sub-01_bold"
        return base

    def output_options(self):
        return {"sidecar": True, "sidecar_format": "json", "compress": True}


class FakeApp:
    def __init__(self, tmp_path, data=None):
        self.viewer_api = FakeAPI(make_data() if data is None else data, tmp_path)


@pytest.fixture
def ctl(tmp_path):
    c = viewer.FmriController(FakeApp(tmp_path))
    c.tr = TR
    c.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return c


def test_hook_object_contract():
    assert viewer.hook.name == "fMRI"
    assert callable(viewer.hook.build_tab)
    assert not callable(viewer.hook)  # the viewer calls callables: it must get the object itself


def test_paradigm_edit_and_events_roundtrip(ctl, tmp_path):
    assert len(ctl.events) == 5
    ctl.add_event(5.0, 1.0, "cue")
    assert ctl.events[0]["trial_type"] == "cue"
    ctl.remove_events([0])
    assert len(ctl.events) == 5
    p = tmp_path / "events.tsv"
    ctl.save_events(p)
    other = viewer.FmriController(FakeApp(tmp_path))
    other.load_events(p)
    assert other.events == paradigm.read_events(p)
    assert len(other.events) == 5


def test_glm_adds_layers_off_main_thread(ctl):
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}], "threshold": 2.0, "cmap": "hot",
                 "derivatives": "time", "ar1": True})
    ctl.wait()
    assert ctl.compute_threads and threading.get_ident() not in ctl.compute_threads
    layers = ctl.app.viewer_api.layers.overlays
    names = sorted(v[0] for v in layers.values())
    assert names == ["GLM t: stim > baseline"]  # only the t map of the first contrast is a layer by default
    assert "stim:z" in ctl.glm_maps and "model:r2" in ctl.glm_maps  # every map is computed
    ctl.update_layers(["stim:t", "stim:z", "stim:beta", "stim:p"], threshold=2.0, cmap="hot")
    names = sorted(v[0] for v in layers.values())
    assert names == ["GLM beta: stim > baseline", "GLM p: stim > baseline", "GLM t: stim > baseline", "GLM z: stim > baseline"]
    z = [v[1] for v in layers.values() if v[0] == "GLM z: stim > baseline"][0]
    assert z[4, 4, 2] > 3
    assert all(v[2]["cmap"] == "hot" for v in layers.values())
    # a second run replaces the layers
    ctl.run_glm({})
    ctl.wait()
    assert len(layers) == 1
    assert "GLM t: stim > baseline" in {v[0] for v in layers.values()}


def test_glm_bad_contrast_reports_error(ctl):
    ctl.run_glm({"contrasts": [{"name": "x", "vector": "1 2 3"}]})
    ctl.wait()
    assert ctl.status.startswith("error")
    assert not ctl.app.viewer_api.layers.overlays


def test_average_for_crosshair(ctl):
    res = ctl.compute_average({"source": "crosshair", "pre": 4.0, "post": 20.0})
    r = res["stim"]
    assert r["epochs"].shape[0] >= 3
    peak = r["mean"][r["time"] >= 4].mean()
    assert peak > 4.0 > r["mean"][r["time"] < 0].mean() + 1
    res = ctl.compute_average({"source": "crosshair", "mode": "block", "block_duration": 20.0,
                               "recovery": 10.0, "pre": 4.0})
    assert "stim" in res


def test_average_follows_crosshair_event(ctl):
    seen = []
    ctl.on_change = seen.append
    ctl.attach()
    ctl.app.viewer_api.events.emit("crosshair_changed", x=1, y=1, z=1)
    assert "crosshair" in seen
    ctl.app.viewer_api.events.emit("viewer_invalidated")
    assert "invalidated" in seen
    ctl.detach()
    assert ctl.app.viewer_api.events.subs == {}


def test_resting_state_refuses_raw_data(ctl):
    with pytest.raises(ValueError, match="Preprocess first"):
        ctl.run_rest({"metrics": ["alff"]})
    assert ctl.status == viewer.REST_MSG


def test_resting_state_calculates_maps_and_view_switches(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"discard": 2, "detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed"
    ctl.run_rest({"low": 0.01, "high": 0.1, "metrics": ["alff", "falff", "reho", "fc_strength", "seed_fc"],
                  "reho_neighbours": 7, "seed": "crosshair"})
    ctl.wait()
    assert threading.get_ident() not in ctl.compute_threads
    ov = ctl.app.viewer_api.layers.overlays
    assert sorted(v[0] for v in ov.values()) == ["RS ALFF"]  # Calculate adds only the first metric's layer
    for k in ("falff", "reho", "fc_strength", "seed_fc"):
        ctl.rest_set(k, show=True)
    names_ = sorted(v[0] for v in ov.values())
    assert names_ == sorted(["RS ALFF", "RS fALFF", "RS ReHo", "RS FC strength", "RS seed FC: crosshair"])
    assert ctl.rest_view_names() == ["Data", "ALFF", "fALFF", "ReHo", "FC strength", "seed FC"]
    api = ctl.app.viewer_api
    ctl.rest_view("ALFF")
    assert api.derived[-1][0] == "ALFF" and api.derived[-1][1].shape == SHAPE[:3]
    ctl.rest_view("ReHo")
    assert api.derived[-1][0] == "ReHo"
    ctl.rest_view("Data")
    assert api.derived[-1][0] == "Preprocessed" and api.closed == 0
    names = {p.name for p in ctl.save(only="rest")}
    assert names == {"sub-01_bold_alff.nii.gz", "sub-01_bold_falff.nii.gz", "sub-01_bold_desc-n7_reho.nii.gz",
                     "sub-01_bold_fcstrength.nii.gz", "sub-01_bold_desc-crosshair_seedfc.nii.gz"}


def test_motion_loading(tmp_path):
    tsv = tmp_path / "m.tsv"
    tsv.write_text("tx\tty\ttz\trx\try\trz\n" + "\n".join("1 2 3 0.1 0.2 0.3" for _ in range(4)))
    m = viewer.load_motion(tsv)
    assert m.shape == (4, 6) and m[0, 0] == 1 and m[0, 3] == 0.1
    par = tmp_path / "m.par"
    par.write_text("\n".join("0.1 0.2 0.3 1 2 3" for _ in range(4)))
    p = viewer.load_motion(par)
    assert list(p[0]) == [1, 2, 3, 0.1, 0.2, 0.3]  # MCFLIRT order reordered to tx..rz
    bad = tmp_path / "b.tsv"
    bad.write_text("1 2 3\n")
    with pytest.raises(ValueError):
        viewer.load_motion(bad)


def test_qc_with_motion_and_spike(tmp_path):
    data = make_data()
    data[..., 50] += 30.0
    ctl = viewer.FmriController(FakeApp(tmp_path, data))
    ctl.tr = TR
    rng = np.random.default_rng(1)
    motion = rng.normal(0, 0.01, (SHAPE[3], 6))
    motion[50, 0] += 2.0
    mp = tmp_path / "motion.tsv"
    np.savetxt(mp, motion)
    ctl.load_motion(mp)
    ctl.run_qc({})
    ctl.wait()
    r = ctl.qc_result
    assert r["fd"] is not None and 50 in r["spikes"]
    assert r["carpet"].shape[1] == SHAPE[3]
    names = sorted(v[0] for v in ctl.app.viewer_api.layers.overlays.values())
    assert names == ["QC tSNR"]


def test_qc_motion_length_mismatch(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    ctl.tr = TR
    ctl.motion = np.zeros((5, 6))
    ctl.run_qc({})
    ctl.wait()
    assert ctl.status.startswith("error")


def test_save_writes_expected_names_and_confirms_overwrite(ctl, tmp_path):
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    ctl.compute_average({"pre": 4.0, "post": 20.0})
    paths = ctl.save()
    base = tmp_path / "sub-01" / "func"
    assert (base / "sub-01_bold_desc-stim_z.nii.gz") in paths
    assert (base / "sub-01_bold_desc-stim_z.json").exists()  # sidecar option honoured
    assert (base / "sub-01_bold_desc-stim_average.tsv") in paths
    assert ctl.app.viewer_api.subdirs  # output_base got the fmri.output_dir subdir argument
    # second save: refused to overwrite when the user declines
    before = (base / "sub-01_bold_desc-stim_z.nii.gz").stat().st_mtime_ns
    assert ctl.save() == []
    assert (base / "sub-01_bold_desc-stim_z.nii.gz").stat().st_mtime_ns == before
    ctl.confirm = lambda msg: True
    assert len(ctl.save()) >= 5


def test_save_rejects_empty(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    ctl.tr = TR
    with pytest.raises(ValueError):
        ctl.save()


def test_qc_save_tables(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    ctl.tr = TR
    ctl.run_qc({})
    ctl.wait()
    paths = ctl.save()
    names = {p.name for p in paths}
    assert "sub-01_bold_qc.json" in names and "sub-01_bold_tsnr.nii.gz" in names
    assert "sub-01_bold_motion.tsv" in names


def test_3d_scan_refused(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path, np.zeros((4, 4, 4))))
    ctl.tr = TR
    with pytest.raises(ValueError):
        ctl.run_glm({})


def test_roi_and_label_series(tmp_path):
    pytest.importorskip("brkraw_viewer", reason="brkraw_viewer is not installed")
    import brkraw_viewer.core.roi  # noqa: F401  (viewer 0.6.1; an older viewer fails here)
    app = FakeApp(tmp_path)

    class Rois:
        def list(self):
            return [{"id": "r1", "shape": "rect", "geometry": (4, 4, 4, 4), "axis": 2, "index": 2}]

    app.viewer_api.rois = Rois()
    ctl = viewer.FmriController(app)
    ctl.tr = TR
    ts, title = ctl.timeseries("roi")
    assert np.allclose(ts, make_data()[4, 4, 2]) and "r1" in title
    with pytest.raises(ValueError, match="label layer"):
        ctl.timeseries("label", layer="Lx", label=7)  # this viewer cannot read the layer


gui = pytest.mark.skipif(os.environ.get("BRKRAW_VIEWER_SMOKE") != "1", reason="needs BRKRAW_VIEWER_SMOKE=1")


@gui
def test_build_tab_in_tk_and_run_glm(tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        app = FakeApp(tmp_path)
        tab = viewer.hook.build_tab(root, app)
        tab.pack()
        ctl = tab.fmri_controller
        nb = [w for w in _walk(tab) if w.winfo_class() == "TNotebook"][0]
        assert [nb.tab(i, "text") for i in range(len(nb.tabs()))] == [
            "Preprocess", "Brain mask", "Paradigm", "Average", "GLM model", "GLM results", "Resting state", "QC"]
        assert len(app.viewer_api.events.subs) == 7
        ctl.tr = TR
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        root.update()
        tree = [w for w in _walk(tab) if w.winfo_class() == "Treeview"][0]
        assert len(tree.get_children()) == 5
        ctl.run_glm({})
        for _ in range(200):
            root.update()
            if app.viewer_api.layers.overlays:
                break
            root.after(50)
            root.update()
        assert app.viewer_api.layers.overlays
        ctl.compute_average({"pre": 4.0, "post": 20.0})
        ctl.run_qc({})
        ctl.wait()
        root.update()
        tab.destroy()
        root.update()
        assert app.viewer_api.events.subs == {}
    finally:
        root.destroy()


def _walk(w):
    yield w
    for c in w.winfo_children():
        yield from _walk(c)


def _shifted_data():
    from brkraw_fmri.motion import rigid_matrix

    vox = (2.0, 2.0, 3.0)  # matches AFFINE
    shape = (24, 24, 12)
    ax = [(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, vox)]
    X = np.stack(np.meshgrid(*ax, indexing="ij")).reshape(3, -1)

    def vol(params):
        M = rigid_matrix(params)
        x, y, z = M[:3, :3] @ X + M[:3, 3:4]
        f = np.exp(-((x - 2) ** 2 / 40 + (y + 1) ** 2 / 30 + (z - 1) ** 2 / 30))
        f += 0.7 * np.exp(-((x + 8) ** 2 / 30 + (y - 6) ** 2 / 30 + (z + 4) ** 2 / 20))
        return (100 * f).reshape(shape)

    frames = [vol([0, 0, 0, 0, 0, 0] if t % 2 == 0 else [-1.5, 0, 0, 0, 0, 0]) for t in range(6)]
    return np.stack(frames, axis=3)


def test_qc_with_motion_correction_and_save(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path, _shifted_data()))
    ctl.tr = TR
    ctl.run_qc({"motion_correct": True})
    ctl.wait()
    r = ctl.qc_result
    assert r is not None and r["motion_estimated"] and r["motion"].shape == (6, 6)
    assert r["fd"] is not None
    assert abs(np.ptp(r["motion"][:, 0]) - 1.5) < 0.5
    assert ctl.estimated_motion is not None
    assert ctl.compute_threads and all(t != threading.get_ident() for t in ctl.compute_threads)
    names = {p.name for p in ctl.save()}
    assert "sub-01_bold_motion.tsv" in names and "sub-01_bold_motionqc.tsv" not in names
    text = (tmp_path / "sub-01" / "func" / "sub-01_bold_motion.tsv").read_text()
    assert text.splitlines()[0].split("\t")[:7] == ["volume", "tx", "ty", "tz", "rx", "ry", "rz"]


def test_preprocess_motion_saves_motion_and_feeds_qc(tmp_path):
    ctl = derived_ctl(tmp_path, _shifted_data())
    ctl.run_preprocess({"motion": True, "detrend": 1})
    ctl.wait()
    assert not ctl.status.startswith("error"), ctl.status
    assert ctl.estimated_motion.shape == (6, 6)
    assert [st["name"] for st in ctl.pipeline_record] == ["motion", "detrend"]
    assert "sub-01_bold_motion.tsv" in {p.name for p in ctl.save()}
    ctl.run_qc({})  # QC on the Preprocessed data uses the motion parameters from Preprocess
    ctl.wait()
    assert ctl.qc_result["fd"] is not None


def _write_nifti(path, data, affine, tr=None):
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    if tr is not None:
        img.header.set_zooms(tuple(img.header.get_zooms()[:3]) + (tr,))
    nib.save(img, str(path))


class ExtAPI(FakeAPI):
    """FakeAPI with the viewer's external image mode."""

    def __init__(self, out):
        super().__init__(np.zeros(SHAPE), out)
        self.external_mode = False
        self.opened = None
        self.rois = self._ExtR()

    class _ExtR:
        def list(self):
            return []

        def timecourse(self, rid, wait=False, timeout=None):
            return None

    def open_external(self, data, affine, *, name, tr=None):
        self.opened = (name, tr)
        self.layers.data = np.asarray(data)
        self.external_mode = True


def ext_ctl(tmp_path):
    app = FakeApp(tmp_path)
    app.viewer_api = ExtAPI(tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    return c


def test_nifti_opens_external_and_results_become_layers(tmp_path):
    ctl = ext_ctl(tmp_path)
    p = tmp_path / "in" / "func.nii.gz"
    p.parent.mkdir()
    _write_nifti(p, make_data(), AFFINE, tr=TR)
    assert ctl.load_nifti(p) == pytest.approx(TR)
    assert ctl.app.viewer_api.opened == ("func.nii.gz", pytest.approx(TR))
    ctl.tr = TR
    assert ctl.external
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    names = sorted(v[0] for v in ctl.app.viewer_api.layers.overlays.values())
    assert names == ["GLM t: stim > baseline"]
    ts, title = ctl.timeseries("crosshair")
    assert title == "voxel 4,4,2" and ts.mean() > 100.5


def test_save_refused_for_external_image(tmp_path):
    ctl = ext_ctl(tmp_path)
    p = tmp_path / "f.nii.gz"
    _write_nifti(p, make_data(), AFFINE)
    ctl.load_nifti(p)
    ctl.run_qc({})
    ctl.wait()
    with pytest.raises(ValueError, match="saving is disabled for an external image"):
        ctl.save()
    assert not (tmp_path / "sub-01").exists()
    # events.tsv still works
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ev = tmp_path / "events.tsv"
    ctl.save_events(ev)
    assert ev.exists()


def test_external_roi_average_is_built_here(tmp_path):
    ctl = ext_ctl(tmp_path)
    p = tmp_path / "f.nii.gz"
    _write_nifti(p, make_data(), AFFINE)
    ctl.load_nifti(p)

    class Rois:
        def list(self):
            return [{"id": "R1", "shape": "rect", "geometry": (3, 4, 3, 4), "axis": 2, "index": 2}]

        def timecourse(self, *a, **k):
            raise AssertionError("not used in external mode")

    ctl.app.viewer_api.rois = Rois()
    pytest.importorskip("brkraw_viewer.core.roi")
    ts, title = ctl.timeseries("roi")
    data = ctl.app.viewer_api.layers.data
    assert title == "ROI R1" and ts.shape == (SHAPE[3],)
    assert ts.mean() == pytest.approx(data[3:5, 3:5, 2].mean(axis=(0, 1)).mean(), abs=1e-3)


def test_external_roi_without_geometry_is_an_error(tmp_path):
    ctl = ext_ctl(tmp_path)
    p = tmp_path / "f.nii.gz"
    _write_nifti(p, make_data(), AFFINE)
    ctl.load_nifti(p)

    class Rois:
        def list(self):
            return [{"id": "R1", "shape": "rect", "axis": 2, "index": 2}]

    ctl.app.viewer_api.rois = Rois()
    with pytest.raises(ValueError, match="ROI R1 cannot be made into a mask"):
        ctl.timeseries("roi")


def test_old_viewer_without_open_external_gives_message(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    ctl.tr = TR
    p = tmp_path / "f.nii.gz"
    _write_nifti(p, make_data(), AFFINE)
    with pytest.raises(RuntimeError, match="too old"):
        ctl.load_nifti(p)
    assert not ctl.external
    ctl.tr = TR
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})  # the scan still works
    ctl.wait()
    assert ctl.app.viewer_api.layers.overlays


def test_nifti_refuses_3d_and_mask_grid(tmp_path):
    ctl = ext_ctl(tmp_path)
    ctl.tr = None
    p3 = tmp_path / "v.nii.gz"
    _write_nifti(p3, np.zeros((4, 4, 4)), AFFINE)
    with pytest.raises(ValueError):
        ctl.load_nifti(p3)
    p4 = tmp_path / "f.nii.gz"
    _write_nifti(p4, make_data(), AFFINE)  # pixdim[4] = 1 by default
    ctl.load_nifti(p4)
    assert ctl.tr is None  # the file's TR is never put in the entry
    assert ctl.header_tr() == pytest.approx(1.0)
    bad = tmp_path / "m.nii.gz"
    _write_nifti(bad, np.ones((4, 4, 4)), AFFINE)
    with pytest.raises(ValueError):
        ctl.load_mask(bad)
    good = tmp_path / "m2.nii.gz"
    _write_nifti(good, np.ones(SHAPE[:3]), AFFINE)
    ctl.load_mask(good)
    lab = np.zeros(SHAPE[:3])
    lab[4, 4, 2] = 3
    lp = tmp_path / "l.nii.gz"
    _write_nifti(lp, lab, AFFINE)
    ctl.load_labels(lp)
    ts, title = ctl.timeseries("label", label=3)
    assert title == "label 3" and ts.shape == (SHAPE[3],)


class SeriesAPI(FakeAPI):
    """A viewer whose layers hold one 3D frame but which offers the full series and the TR."""

    def __init__(self, series, out, tr=None):
        super().__init__(series[..., 0], out)
        self.series = series
        self.repetition_time = tr
        self.series_calls = 0
        self.scan_id = 3
        self.reco_id = 1

    def get_series(self, *, timeout=None):
        self.series_calls += 1
        return self.series.copy(), AFFINE


def _series_ctl(tmp_path, tr=None):
    app = FakeApp(tmp_path)
    app.viewer_api = SeriesAPI(make_data(), tmp_path, tr=tr)
    c = viewer.FmriController(app)
    c.tr = TR
    c.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return c, app.viewer_api


def test_glm_uses_full_series_and_caches_it(tmp_path):
    c, api = _series_ctl(tmp_path)
    c.attach()
    data, _ = c.image()
    assert data.shape == SHAPE
    c.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    c.wait()
    assert c.results
    c.image()
    assert api.series_calls == 1
    api.scan_id = 4
    api.events.emit("scan_changed", scan_id=4, reco_id=1)
    c.image()
    assert api.series_calls == 2


def test_repetition_time_is_a_hint_only(tmp_path):
    c, api = _series_ctl(tmp_path, tr=1.5)
    c.tr = None
    c.attach()
    assert c.tr is None and c.header_tr() == 1.5
    api.repetition_time = 0.5
    api.events.emit("scan_changed", scan_id=5, reco_id=1)
    assert c.tr is None and c.header_tr() == 0.5
    c.use_header_tr()
    assert c.tr == 0.5
    api.events.emit("scan_changed", scan_id=6, reco_id=1)
    assert c.tr == 0.5  # a scan change does not clear the typed value


def test_no_header_tr(tmp_path):
    c, _ = _series_ctl(tmp_path, tr=None)
    c.tr = None
    assert c.header_tr() is None
    c.use_header_tr()
    assert c.tr is None


def test_nifti_load_does_not_fill_tr(tmp_path):
    ctl = ext_ctl(tmp_path)
    ctl.tr = None
    p = tmp_path / "f.nii.gz"
    _write_nifti(p, make_data(), AFFINE, tr=2.0)
    assert ctl.load_nifti(p) == pytest.approx(2.0)
    assert ctl.tr is None and ctl.header_tr() == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [None, 0, -1.0, float("nan"), "x"])
def test_glm_without_valid_tr_is_refused(tmp_path, bad):
    c, _ = _series_ctl(tmp_path)
    c.tr = bad
    with pytest.raises(ValueError, match="enter the volume TR"):
        c.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    with pytest.raises(ValueError, match="enter the volume TR"):
        c.run_qc({})
    with pytest.raises(ValueError, match="enter the volume TR"):
        c.compute_average({})
    with pytest.raises(ValueError, match="enter the volume TR"):
        c.run_rest({})


def test_glm_with_typed_tr_runs(tmp_path):
    c, _ = _series_ctl(tmp_path)
    c.tr = TR
    c.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    c.wait()
    assert c.results


def test_older_viewer_with_one_frame_is_refused(tmp_path):
    c = viewer.FmriController(FakeApp(tmp_path, data=make_data()[..., 0]))
    with pytest.raises(ValueError, match="update brkraw-viewer to 0.5.0b4"):
        c.image()


def test_onset_outside_run_is_refused(ctl):
    ctl.add_event(500.0, 1.0, "late")
    with pytest.raises(ValueError, match=r"onset 500 s is outside the run \(120 volumes x 2 s = 240 s\)"):
        ctl.run_glm({})
    ctl.events = [{"onset": -1.0, "duration": 1.0, "trial_type": "x"}]
    with pytest.raises(ValueError, match="outside the run"):
        ctl.run_glm({})


# ---------------------------------------------------------------- clusters and window averages
class LabelLayers(FakeLayers):
    def add_overlay(self, data, affine, *, name, kind="image", **fields):
        lid = super().add_overlay(data, affine, name=name, kind=kind, **fields)
        self.overlays[lid] = (name, np.array(data), dict(fields, kind=kind))
        return lid

    def list_layers(self):
        from types import SimpleNamespace

        return [SimpleNamespace(id=k, name=v[0], kind=v[2].get("kind", "image"))
                for k, v in self.overlays.items()]

    def get_overlay_array(self, lid, copy=True):
        return self.overlays[lid][1]


class _Plots:
    def __init__(self):
        self.calls = []

    def show(self, title, x, entries, **kw):
        assert isinstance(title, str)
        for e in entries:
            assert isinstance(e["value"], int) and isinstance(e["name"], str)
            c = e["colour"]
            assert c is None or (len(c) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in c))
            assert len(e["mean"]) == len(x)
            assert e.get("sem") is None or len(e["sem"]) == len(x)
        self.calls.append(dict(kw, title=title, x=x, entries=entries))


class LabelAPI(FakeAPI):
    """FakeAPI with label names and colours, label tables and plots.show."""

    def __init__(self, data, out, plots=True):
        super().__init__(data, out)
        self.layers = LabelLayers(data)
        self.names, self.colours = {}, {}
        if plots:
            self.plots = _Plots()

    def set_label_name(self, lid, index, name):
        self.names[(lid, index)] = name

    def set_label_color(self, lid, index, rgb):
        self.colours[(lid, index)] = tuple(rgb)

    def label_table(self, lid):
        arr = self.layers.overlays[lid][1]
        return {int(i): {"name": self.names.get((lid, int(i)), ""),
                         "rgb": self.colours.get((lid, int(i)), (1, 2, 3)),
                         "voxels": int((arr == i).sum())} for i in np.unique(arr) if i > 0}


def label_ctl(tmp_path, data=None, plots=True):
    app = FakeApp(tmp_path)
    app.viewer_api = LabelAPI(make_data() if data is None else data, tmp_path, plots)
    c = viewer.FmriController(app)
    c.tr = TR
    return c


def test_make_clusters_adds_one_named_coloured_label_layer(tmp_path):
    ctl = label_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert ctl.contrast_names() == ["stim"]
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 5.0, "two_sided": True,
                       "min_size": 1, "connectivity": 26})
    assert ctl.compute_threads and threading.get_ident() not in ctl.compute_threads
    ctl.wait()
    api = ctl.app.viewer_api
    lab = [(k, v) for k, v in api.layers.overlays.items() if v[0] == "stim clusters"]
    assert len(lab) == 1
    lid, (_name, arr, fields) = lab[0]
    assert fields["kind"] == "label" and arr.shape == SHAPE[:3]
    assert arr[4, 4, 2] == 1 and ctl.cluster_table[0]["peak_ijk"] == (4, 4, 2)
    n = len(ctl.cluster_table)
    assert n >= 1 and set(np.unique(arr)) == set(range(n + 1))
    for row in ctl.cluster_table:
        assert api.names[(lid, row["label"])] == "cluster%02d" % row["label"]
        r, g, b = api.colours[(lid, row["label"])]
        assert (r > b) == (row["sign"] > 0)  # positive warm, negative cool
    assert len({api.colours[(lid, r["label"])] for r in ctl.cluster_table}) == n
    assert ctl.cluster_layer == lid


def test_make_clusters_needs_a_glm_run(tmp_path):
    ctl = label_ctl(tmp_path)
    with pytest.raises(ValueError):
        ctl.make_clusters({"contrast": "stim"})


def _window_setup(tmp_path, plots=True):
    shape = (4, 4, 2, 60)
    data = np.zeros(shape)
    events = [{"onset": 10.0, "duration": 4.0, "trial_type": "a"},
              {"onset": 30.0, "duration": 6.0, "trial_type": "a"},
              {"onset": 50.0, "duration": 2.0, "trial_type": "b"}]
    for e in events:
        sl = slice(int(e["onset"]), int(e["onset"] + e["duration"]))
        data[0, 0, 0, sl] += 5.0
        data[1, 1, 1, sl] += 10.0
    ctl = label_ctl(tmp_path, data, plots)
    ctl.tr = 1.0
    ctl.events = [dict(e) for e in events]
    seg = np.zeros(shape[:3], dtype=int)
    seg[0, 0, 0] = 1
    seg[1, 1, 1] = 2
    lid = ctl.layers.add_overlay(seg, AFFINE, name="seg", kind="label")
    api = ctl.app.viewer_api
    api.set_label_name(lid, 1, "left")
    api.set_label_color(lid, 1, (255, 0, 0))
    api.set_label_color(lid, 2, (0, 0, 255))
    return ctl, lid


def test_window_average_over_label_layer_one_curve_per_label(tmp_path):
    ctl, lid = _window_setup(tmp_path)
    res = ctl.compute_window({"source": "label", "layer": lid, "condition": "a", "pre": 1.0, "post": 0.0})
    assert [e["name"] for e in res["entries"]] == ["left", "label 2"]
    assert [e["rgb"] for e in res["entries"]] == [(255, 0, 0), (0, 0, 255)]
    t = list(res["time"])
    assert t == [-1.0, 0, 1, 2, 3, 4, 5, 6]  # longest event: duration 6
    left, right = res["entries"]
    assert res["title"] == "a window average" and left["n"] == 2
    assert left["mean"][t.index(0.0)] == pytest.approx(5.0)
    assert left["mean"][t.index(4.0)] == pytest.approx(2.5)  # event 1 (dur 4) is off, event 2 on
    assert left["mean"][t.index(6.0)] == pytest.approx(0.0)  # only event 2: its own sample, after the end
    assert np.isnan(left["sem"][t.index(6.0)])
    assert right["mean"][t.index(0.0)] == pytest.approx(10.0)


def test_window_average_shows_curves_in_viewer(tmp_path):
    ctl, lid = _window_setup(tmp_path)
    ctl.compute_window({"source": "label", "layer": lid, "condition": "all", "pre": 1.0, "post": 1.0})
    assert ctl.show_window() is True
    (call,) = ctl.app.viewer_api.plots.calls
    assert call["title"] == "all events window average [Raw]"
    assert len(call["entries"]) == 2 and call["entries"][0]["colour"] == (255, 0, 0)
    assert np.allclose(call["x"], ctl.window["time"])
    assert set(call["entries"][0]) >= {"value", "name", "colour", "mean", "sem"}


def test_window_average_falls_back_without_plots_show(tmp_path):
    ctl, lid = _window_setup(tmp_path, plots=False)
    seen = []
    ctl.on_change = seen.append
    ctl.compute_window({"source": "label", "layer": lid, "pre": 0.0, "post": 0.0})
    assert ctl.show_window() is False
    assert "plots.show" in ctl.status and "window_canvas" in seen


def test_window_average_crosshair_and_roi(tmp_path):
    ctl, _ = _window_setup(tmp_path)
    ctl.app.viewer_api.view.crosshair = (0, 0, 0)
    res = ctl.compute_window({"source": "crosshair", "condition": "b", "pre": 0.0, "post": 0.0})
    assert [e["name"] for e in res["entries"]] == ["voxel 0,0,0"]
    assert res["entries"][0]["mean"][0] == pytest.approx(5.0)
    pytest.importorskip("brkraw_viewer.core.roi")

    class Rois:
        def list(self):
            return [{"id": "R1", "shape": "rect", "geometry": (0, 0, 0, 0), "axis": 2, "index": 0},
                    {"id": "R2", "shape": "rect", "geometry": (1, 1, 1, 1), "axis": 2, "index": 1,
                     "color": "#00ff00"}]

    ctl.app.viewer_api.rois = Rois()
    res = ctl.compute_window({"source": "roi", "condition": "b", "pre": 0.0, "post": 0.0})
    assert [e["name"] for e in res["entries"]] == ["ROI R1", "ROI R2"]
    assert res["entries"][1]["color"] == "#00ff00"
    assert res["entries"][1]["mean"][0] == pytest.approx(10.0)


def test_window_average_refuses_without_events(tmp_path):
    ctl = label_ctl(tmp_path)
    with pytest.raises(ValueError):
        ctl.compute_window({"source": "crosshair"})


# ---------------------------------------------------------------- v0.3 tab: preprocess, average, GLM, rest
class DerivedAPI(LabelAPI):
    """LabelAPI with show_derived / close_derived like brkraw-viewer's viewer_api."""

    def __init__(self, data, out):
        super().__init__(data, out)
        self.derived = []
        self.closed = 0
        self.derived_name = None

    def show_derived(self, data, affine, *, name, tr=None):
        self.derived.append((name, np.asarray(data), tr))
        self.derived_name = name
        self.events.emit("viewer_invalidated")
        self.events.emit("derived_shown", name=name)

    def close_derived(self):
        self.closed += 1
        self.derived_name = None
        self.events.emit("viewer_invalidated")
        self.events.emit("derived_closed")


def derived_ctl(tmp_path, data=None, events=True):
    app = FakeApp(tmp_path)
    app.viewer_api = DerivedAPI(make_data() if data is None else data, tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    c.attach()
    if events:
        c.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return c


def test_preprocess_runs_selected_steps_in_order_and_reports_progress(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path, _shifted_data())
    labels = []
    orig = viewer.preprocess.run_pipeline

    def spy(data, tr, steps, **kw):
        prog = kw.pop("progress")
        return orig(data, tr, steps, progress=lambda lab, f: (labels.append(lab), prog(lab, f)), **kw)

    monkeypatch.setattr(viewer.preprocess, "run_pipeline", spy)
    ctl.run_preprocess({"smooth": 2.0, "detrend": 1, "motion": True, "discard": 1})  # order is fixed
    assert ctl.running == "Preprocess"
    ctl.wait()
    assert ctl.running is None
    assert [st["name"] for st in ctl.pipeline_record] == ["discard", "motion", "detrend", "smooth"]
    assert labels[0] == "discard" and "motion" in labels and labels[-1] == "done"
    assert ctl.progress[1] == 1.0
    api = ctl.app.viewer_api
    assert api.derived[-1][0] == "Preprocessed" and api.derived[-1][1].shape[3] == 5
    assert ctl.data_kind == "Preprocessed" and ctl.discarded == 1
    assert ctl.available_data() == ["Raw", "Motion corrected", "Preprocessed"]  # motion correction is kept
    assert ctl.shift_seconds() == pytest.approx(TR)


def test_preprocess_needs_a_step_and_filter_units(tmp_path):
    ctl = derived_ctl(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        ctl.run_preprocess({})
    steps = ctl.preprocess_steps({"filter": "highpass", "highpass": 100.0, "highpass_unit": "s"})
    assert steps == [{"name": "highpass", "cutoff_hz": pytest.approx(0.01)}]
    steps = ctl.preprocess_steps({"filter": "bandpass", "low": 0.02, "high": 0.2, "nuisance": 6})
    assert [s["name"] for s in steps] == ["bandpass", "regress"]


def test_preprocess_progress_text_names_volumes(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path, _shifted_data())
    texts = []
    orig = viewer.FmriController.job

    def spy(self, name, fn, done):
        def wrapped(progress, cancel):
            return fn(lambda lab, f: (texts.append(lab), progress(lab, f)), cancel)
        return orig(self, name, wrapped, done)

    monkeypatch.setattr(viewer.FmriController, "job", spy)
    ctl.run_preprocess({"motion": True})
    ctl.wait()
    assert any(t.startswith("motion correction ") and t.endswith("/6") for t in texts), texts


def test_cancel_stops_the_running_action(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path, _shifted_data())
    orig = viewer.preprocess.run_pipeline

    def cancelling(data, tr, steps, **kw):
        ctl.cancel()
        return orig(data, tr, steps, **kw)

    monkeypatch.setattr(viewer.preprocess, "run_pipeline", cancelling)
    ctl.run_preprocess({"motion": True})
    ctl.wait()
    assert ctl.running is None and ctl.preprocessed is None
    assert ctl.status == "Preprocess cancelled"
    assert ctl.data_kind == "Raw"


def test_other_actions_are_refused_while_one_runs(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path)
    gate = threading.Event()
    orig = viewer.preprocess.run_pipeline

    def slow(*a, **kw):
        gate.wait(10)
        return orig(*a, **kw)

    monkeypatch.setattr(viewer.preprocess, "run_pipeline", slow)
    ctl.run_preprocess({"detrend": 1})
    with pytest.raises(ValueError, match="Preprocess is running"):
        ctl.run_glm({})
    gate.set()
    ctl.wait()
    assert ctl.running is None
    ctl.run_glm({})
    ctl.wait()
    assert ctl.results


def test_average_shows_averaged_image_and_fills_single_block(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_average({"pre": 2.0, "post": 20.0, "condition": "all", "percent": True})
    ctl.wait()
    api = ctl.app.viewer_api
    name, avg, _tr = api.derived[-1]
    assert name == "Averaged" and avg.shape == SHAPE[:3] + (12,)
    assert ctl.status.startswith("5 events averaged, 0 skipped")
    assert ctl.data_kind == "Averaged" and list(ctl.averaged["time"][[0, 1]]) == [-2.0, 0.0]
    assert avg[4, 4, 2, 6] > 3.0  # % change during the block at the active voxel
    ctl.glm_on_averaged_block()
    assert ctl.block_events == [{"onset": 2.0, "duration": 20.0, "trial_type": "event"}]
    ctl.run_glm({"contrasts": [{"name": "event", "vector": "1"}]})
    ctl.wait()
    assert not ctl.status.startswith("error"), ctl.status
    assert "event:t" in ctl.glm_maps


def test_average_and_glm_need_events(tmp_path):
    ctl = derived_ctl(tmp_path, events=False)
    for call in (ctl.run_average, ctl.run_glm):
        with pytest.raises(ValueError, match="Add events in Paradigm"):
            call({})
    assert ctl.status == viewer.EVENTS_MSG
    ctl.run_qc({})  # QC, Preprocess and Resting state never need events
    ctl.wait()
    assert ctl.qc_result is not None


def test_onsets_shift_by_discarded_volumes(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"discard": 4})
    ctl.wait()
    assert ctl.events[0]["onset"] == 20.0  # Paradigm keeps seconds from the start of the acquired run
    assert ctl.shifted_events()[0]["onset"] == pytest.approx(20.0 - 4 * TR)
    ctl.run_glm({})
    ctl.wait()
    assert ctl.glm_events_used[0]["onset"] == pytest.approx(12.0)
    ctl.select_data("Raw")
    assert ctl.shifted_events()[0]["onset"] == 20.0


def test_glm_model_text_changes_with_peak(tmp_path):
    ctl = derived_ctl(tmp_path)
    canon = "\n".join(ctl.describe_glm_model({}))
    custom = "\n".join(ctl.describe_glm_model({"peak": 8.0, "derivatives": "time", "ar1": True}))
    assert "SPM canonical" in canon and "peak 6 s" in canon
    assert "peak 8 s" in custom and "(custom)" in custom and "stim_derivative" in custom
    assert "AR(1) prewhitening: on" in custom
    t6, h6 = ctl.hrf_curve({}, 1.0)
    t8, h8 = ctl.hrf_curve({"peak": 8.0}, 1.0)
    assert t8[np.argmax(h8)] > t6[np.argmax(h6)]


def test_update_layers_adds_only_the_checked_maps(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    lay = ctl.app.viewer_api.layers
    assert ctl.map_keys() == ["stim:beta", "stim:se", "stim:t", "stim:z", "stim:p", "stim:-log10p",
                              "model:r2", "model:residual_sd"]
    n = lay.n
    ctl.update_layers(["stim:t", "model:r2"])
    assert lay.n == n + 1  # only r2 was added; t stayed
    assert sorted(v[0] for v in lay.overlays.values()) == ["GLM R\u00b2: model", "GLM t: stim > baseline"]
    ctl.update_layers(["model:r2"])  # unchecking t removes just that layer
    assert [v[0] for v in lay.overlays.values()] == ["GLM R\u00b2: model"]
    assert len(ctl.results) == len(ctl.glm_maps)  # nothing was refitted or dropped


def test_save_writes_every_glm_map_not_only_layers(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    names = {p.name for p in ctl.save()}
    for want in ("desc-stim_t", "desc-stim_z", "desc-stim_p", "desc-stim_beta", "desc-stim_se", "r2", "residual_sd"):
        assert "sub-01_bold_%s.nii.gz" % want in names, want


def test_time_plot_sends_data_and_fit_entries(tmp_path):
    ctl = derived_ctl(tmp_path)
    with pytest.raises(ValueError, match="run it first"):
        ctl.show_time_plot()
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert ctl.show_time_plot("crosshair", per_condition=True) is True
    (call,) = ctl.app.viewer_api.plots.calls
    assert [e["name"] for e in call["entries"]] == ["data", "fitted model", "fit: stim"]
    assert len(call["x"]) == SHAPE[3] and call["x"][1] == TR
    data, fit = call["entries"][0]["mean"], call["entries"][1]["mean"]
    ts, _ = ctl.glm_series("crosshair")
    X = ctl.glm_result.X
    beta = np.linalg.lstsq(X, ts, rcond=None)[0]
    assert np.allclose(fit, X @ beta)  # the plotted fit is exactly X @ beta for this series
    assert np.allclose(data, ts)
    # a boxcar activation seen through a lagged HRF model plus drift columns, with noise: measured 0.56
    assert np.corrcoef(data, fit)[0, 1] > 0.5
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 5.0, "min_size": 1})
    ctl.wait()
    assert ctl.show_time_plot("cluster", 1) is True
    assert ctl.app.viewer_api.plots.calls[-1]["entries"][0]["name"] == "data"


def test_layers_of_the_previous_image_are_removed_automatically(tmp_path):
    ctl = derived_ctl(tmp_path)
    api = ctl.app.viewer_api
    mine = api.layers.add_overlay(np.zeros(SHAPE[:3]), AFFINE, name="user layer", kind="image")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 5.0, "min_size": 1})
    ctl.wait()
    assert len(api.layers.overlays) == 3
    assert all(ctl.layer_tags[lid] is not None for lid in ctl.map_layers.values())
    api.scan_id = 9
    api.events.emit("scan_changed", scan_id=9, reco_id=1)
    assert list(api.layers.overlays) == [mine]  # the user's layer stays, ours are gone
    assert ctl.results == [] and ctl.glm_maps == {} and ctl.map_layers == {} and ctl.cluster_layer is None
    assert ctl.data_kind == "Raw" and "discarded" in ctl.status
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert len(api.layers.overlays) == 2
    api.events.emit("derived_shown", name="Other")  # a foreign change (no tab flag)
    assert list(api.layers.overlays) == [mine]
    ctl.run_glm({})
    ctl.wait()
    api.events.emit("viewer_invalidated")
    assert list(api.layers.overlays) == [mine]


def test_working_data_resets_when_another_scan_is_shown(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed"
    ctl.app.viewer_api.events.emit("scan_changed", scan_id=2, reco_id=1)
    assert ctl.data_kind == "Raw" and ctl.preprocessed is None and ctl.available_data() == ["Raw"]


def test_old_viewer_without_show_derived_falls_back_to_a_layer(tmp_path):
    ctl = label_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert "no show_derived" in ctl.status or "Preprocessed" in ctl.status
    assert [v[0] for v in ctl.app.viewer_api.layers.overlays.values()] == ["Preprocessed (mean)"]
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert len(ctl.app.viewer_api.layers.overlays) == 1  # a re-run replaces it


def test_thresholded_layers_are_nan_below_threshold_and_outside_mask(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    ctl.update_layers(["stim:z", "stim:t", "stim:beta"], threshold=3.0)
    lay = ctl.app.viewer_api.layers
    arrs = {v[0]: v[1] for v in lay.overlays.values()}
    z = np.asarray(ctl.glm_maps["stim:z"])
    mask = np.asarray(ctl.glm_mask, dtype=bool)
    keep = (np.abs(z) >= 3.0) & mask
    assert keep.any() and (~keep).any()
    for name in ("GLM z: stim > baseline", "GLM t: stim > baseline"):
        a = arrs[name]
        assert a.dtype == np.float32
        assert np.isnan(a[~keep]).all() and np.isfinite(a[keep]).all()
    assert np.isnan(arrs["GLM beta: stim > baseline"][~keep]).all()  # every kind follows the same voxels
    assert np.isfinite(np.asarray(ctl.glm_maps["stim:z"])).all()  # saved maps stay unthresholded


def test_own_show_derived_keeps_data_foreign_invalidation_discards(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"discard": 2, "detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed"
    ctl.show_derived(np.zeros((4, 4, 2, 3)), "Other")
    assert ctl.data_kind == "Preprocessed" and ctl.preprocessed is not None
    ctl.app.viewer_api.events.emit("viewer_invalidated")
    assert ctl.data_kind == "Raw" and ctl.preprocessed is None


def test_raw_and_back_keeps_data_and_rest_data_view_shows_preprocessed(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"discard": 2, "detrend": 1})
    ctl.wait()
    ctl.select_data("Raw")
    assert ctl.preprocessed is not None and ctl.data_kind == "Raw"
    ctl.select_data("Preprocessed")
    assert ctl.preprocessed is not None and ctl.data_kind == "Preprocessed"
    api = ctl.app.viewer_api
    n = len(api.derived)
    ctl.rest_view("Data")
    assert len(api.derived) == n + 1 and api.derived[-1][0] == "Preprocessed"
    assert ctl.preprocessed is not None


# ---- tab fixes (WI-0169)
def test_cutoff_other_unit():
    assert viewer.cutoff_other_unit(128, "s") == "128 s = 0.0078 Hz"
    assert viewer.cutoff_other_unit(0.0078, "Hz") == "0.0078 Hz = 128 s"
    assert viewer.cutoff_other_unit(0, "s") == "" and viewer.cutoff_other_unit("x", "s") == ""


def test_event_cycles_and_highpass_warning():
    ev = [{"onset": o, "duration": 30.0, "trial_type": "a"} for o in (0, 60, 120)]
    ev += [{"onset": 10.0, "duration": 5.0, "trial_type": "b"}]
    cyc = viewer.event_cycles(ev, run_end=100.0)
    assert cyc == {"a": 60.0, "b": 90.0}
    assert viewer.event_cycles(ev) == {"a": 60.0}
    assert viewer.highpass_warning(60.0, {"a": 60.0}) == (
        "cutoff 60 s may remove the task signal (cycle 60 s); use >= 120 s")
    assert viewer.highpass_warning(120.0, {"a": 60.0}) is None
    assert viewer.highpass_warning(60.0, {}) is None


@pytest.mark.parametrize("with_viewer", [True, False])
def test_hrf_option_and_layer_cmaps(tmp_path, monkeypatch, with_viewer):
    assert viewer.hrf_option("block (boxcar, no HRF)") == "none"
    assert viewer.hrf_option("double-gamma") == "double-gamma"
    module = "brkraw_viewer.app.controller.viewer"
    if with_viewer:
        pytest.importorskip(module)
    else:
        monkeypatch.setitem(sys.modules, module, None)  # its import fails: the window's own list
    # what the window needs, not the order of the viewer's list (gray_r is second since viewer 0.6.0)
    cmaps = viewer.layer_cmaps(None)
    assert cmaps[0] == "gray"
    assert {"hot", "red", "green", "blue"} <= set(cmaps)
    ctl = viewer.FmriController(FakeApp(tmp_path))
    assert ctl._map_cmap == "hot"
    assert ctl.rest_cmap(diverging=False) == "hot"
    assert viewer.layer_cmaps(type("A", (), {"LAYER_CMAPS": ("x", "y")})()) == ("x", "y")


def test_task_cycles_and_applied_highpass(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    ctl.tr = TR
    assert ctl.task_cycles() == {}
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    assert ctl.task_cycles() == {"stim": 40.0}
    assert ctl.applied_highpass() is None
    ctl.preprocessed = np.zeros((2, 2, 2, 3))
    ctl.data_kind = "Preprocessed"
    ctl.pipeline_record = [{"name": "highpass", "cutoff_hz": 1.0 / 128.0}]
    assert abs(ctl.applied_highpass() - 128.0) < 1e-9


def test_block_hrf_forces_no_derivatives(tmp_path):
    ctl = viewer.FmriController(FakeApp(tmp_path))
    lines = ctl.describe_glm_model({"hrf": "none", "derivatives": "time"},
                                   [{"onset": 0, "duration": 5, "trial_type": "a"}])
    assert lines[0] == "block regressor (boxcar), no HRF convolution"
    assert not any("derivative" in ln for ln in lines)


@gui
def test_tab_fixes_in_tk(tmp_path):
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        tab = viewer.hook.build_tab(root, FakeApp(tmp_path))
        tab.pack()
        ctl, v = tab.fmri_controller, tab.fmri_vars
        ctl.tr = TR
        root.update()
        # 1 hint and Run state follow the events table live
        assert "needs events" in v["avg_hint"].get()
        ctl.add_event(10.0, 10.0, "stim")
        root.update()
        assert v["avg_hint"].get() == ""
        ctl.remove_events([0])
        root.update()
        assert "needs events" in v["avg_hint"].get()
        # 3 block model disables the HRF fields and forces derivatives none
        v["derivatives"].set("time")
        v["hrf"].set(viewer.HRF_BLOCK)
        root.update()
        assert v["derivatives"].get() == "none"
        assert all(str(w.cget("state")) == "disabled" for w in v["hrf_fields"])
        assert str(v["derivatives_box"].cget("state")) == "disabled"
        assert "disabled" in v["reset_button"].state()
        opts = tab.fmri_glm_opts()
        assert opts["hrf"] == "none" and opts["derivatives"] == "none"
        v["hrf"].set(viewer.HRF_DOUBLE_GAMMA)
        root.update()
        assert str(v["hrf_fields"][0].cget("state")) == "normal"
        # 4 live other unit and cycle warning
        v["pp"]["cutoff"].set("128")
        assert v["pp_cutoff_conv"].get() == "128 s = 0.0078 Hz"
        v["glm"]["drift"].set("60")
        assert v["drift_conv"].get() == "60 s = 0.017 Hz"
        ctl.generate_blocks(0.0, 30.0, 30.0, 4, "stim")
        v["pp"]["filt"].set("high-pass")
        v["pp"]["cutoff"].set("60")
        root.update()
        assert "may remove the task signal" in v["pp_warning"].get()
        assert "use >= 120 s" in v["status"].get()
        assert "may remove the task signal" in v["drift_hint"].get()
        # 5 there is no shared colour map: every map row of GLM results has its own (see test_glm_results_layout)
        assert "cmap" not in v and "cmap" not in opts
        # 6 the GLM data drop-down offers no Averaged until an average exists; no averaged-block button
        assert "avg_glm_button" not in v and "Averaged" not in v["input_boxes"]["glm"][1].cget("values")
    finally:
        root.destroy()


class _FakeCanvas:
    def __init__(self):
        self.rects, self.texts = [], []

    def delete(self, *a):
        pass

    def winfo_width(self):
        return 300

    def winfo_height(self):
        return 150

    def winfo_reqwidth(self):
        return 300

    def winfo_reqheight(self):
        return 150

    def create_rectangle(self, *a, **k):
        self.rects.append(a)

    def create_text(self, x, y, **k):
        self.texts.append((x, y, k))

    def create_line(self, *a, **k):
        pass

    def create_polygon(self, *a, **k):
        pass


def test_line_plot_y_labels_left_of_frame():
    cv = _FakeCanvas()
    x = np.linspace(0, 30, 31)
    viewer._line_plot(cv, [(x, x * 12345.678, None, "#000")], "HRF")
    frame_x = cv.rects[0][0]
    ylabels = [t for t in cv.texts if t[2].get("anchor") in ("se", "ne") and t[0] < frame_x + 1]
    assert len(ylabels) == 2
    assert all(t[0] < frame_x for t in ylabels)


# ---- clusters that work out of the box (WI-0183)
def _stim_ctl(tmp_path):
    ctl = label_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return ctl


def test_default_contrasts_are_used_and_recorded(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})  # empty Contrasts box
    ctl.wait()
    assert ctl.glm_contrasts_used == [{"name": "stim", "vector": [1.0]}]
    assert viewer.contrasts_text(ctl.glm_contrasts_used) == "stim: 1"
    assert ctl.contrast_names() == ["stim"]


def test_clusters_with_the_default_contrast_and_threshold(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    ctl.make_clusters({})  # no contrast, default threshold 3.1
    ctl.wait()
    assert ctl.cluster_table and ctl.cluster_table[0]["peak_ijk"] == (4, 4, 2)
    assert ctl.status.startswith("%d clusters (|z| > 3.1, >= 1 voxels)" % len(ctl.cluster_table))
    row = ctl.cluster_table[0]
    assert "volume_mm3" in row and len(row["peak_xyz"]) == 3
    assert row["peak_xyz"] == (8.0, 8.0, 6.0)  # AFFINE is diag(2, 2, 3)


def test_clusters_use_the_glm_mask(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    mask = np.zeros(SHAPE[:3], bool)
    mask[:, :, 0] = True  # excludes the active voxel at z = 2
    ctl.glm_mask = mask
    ctl.make_clusters({"threshold": 3.1})
    ctl.wait()
    assert ctl.cluster_labels is None or not (ctl.cluster_labels[~mask] > 0).any()
    assert all(r["peak_ijk"][2] == 0 for r in ctl.cluster_table)
    assert (4, 4, 2) not in [r["peak_ijk"] for r in ctl.cluster_table]


def test_no_clusters_message_names_the_maximum(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    mask = np.zeros(SHAPE[:3], bool)
    mask[0, 0, 0] = True
    ctl.glm_mask = mask
    ctl.make_clusters({"threshold": 50.0})
    ctl.wait()
    z = next(v for r, lb, v in ctl.results if r == "z" and lb == "stim")
    assert ctl.cluster_table == []
    assert ctl.status == "no clusters: max |z| in the mask is %.3g (threshold 50)" % abs(z[0, 0, 0])


def test_selecting_a_cluster_moves_the_crosshair_and_feeds_the_time_plot(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    ctl.make_clusters({"threshold": 5.0})
    ctl.wait()
    ctl.app.viewer_api.view.crosshair = (0, 0, 0)
    assert ctl.select_cluster(1) == (4, 4, 2)
    assert tuple(ctl.app.viewer_api.view.crosshair) == (4, 4, 2)
    assert ctl.cluster_selected == 1 and ctl.cluster_ids()[0] == 1
    assert ctl.show_time_plot("cluster", ctl.cluster_selected) is True
    assert ctl.app.viewer_api.plots.calls[-1]["entries"][1]["name"] == "fitted model"
    with pytest.raises(ValueError):
        ctl.select_cluster(999)


@gui
def test_results_tab_default_contrasts_and_cluster_table_in_tk(tmp_path):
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
        ctl = tab.fmri_controller
        v = tab.fmri_vars
        ctl.tr = TR
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        root.update()
        assert v["contrasts_text"]() == ""  # grey example only
        v["notebook"].select(v["results_tab"])
        root.update()
        assert not v["results_body"].winfo_ismapped()
        assert v["results_hint"].winfo_manager() != ""
        assert v["results_hint"].winfo_ismapped()
        assert v["results_hint_text"].get() == "Run the GLM in GLM model first"
        v["run_glm"]()
        for _ in range(200):
            root.update()
            if ctl.glm_maps:
                break
            root.after(50)
        root.update()
        assert v["contrasts_text"]().strip() == "stim: 1"
        assert v["notebook"].select() == str(v["results_tab"])
        assert v["contrast"].get() == "stim > baseline"
        v["map"].set("z")
        v["min_size"].set("1")  # the fixture activation is a single voxel, below the default 5
        v["find_clusters"]()
        ctl.wait()
        root.update()
        tree = v["cluster_tree"]
        assert len(tree.get_children()) == len(ctl.cluster_table) >= 1
        app.viewer_api.view.crosshair = (0, 0, 0)
        tree.selection_set(tree.get_children()[0])
        root.update()
        assert tuple(app.viewer_api.view.crosshair) == (4, 4, 2)
        assert v["tp_source"].get() == "cluster" and v["tp_number"].get().startswith("C1 (+, ")
        assert "vox)" in v["tp_number"].get()
        assert tuple(v["tp_box"].cget("values"))[0] == v["tp_number"].get()
        # choosing the cluster in the drop-down moves the crosshair too
        app.viewer_api.view.crosshair = (0, 0, 0)
        v["tp_box"].event_generate("<<ComboboxSelected>>")
        root.update()
        assert tuple(app.viewer_api.view.crosshair) == (4, 4, 2)
    finally:
        root.destroy()


def test_cluster_choices_are_readable_and_go_to_centroid(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    ctl.make_clusters({"threshold": 0.1, "min_size": 1})
    ctl.wait()
    texts = ctl.cluster_choices()
    assert texts and texts[0][1] == ctl.cluster_table[0]["label"]
    row = ctl.cluster_table[0]
    assert texts[0][0] == "C%d (%s, %d vox)" % (row["label"], "+" if row["sign"] > 0 else "-", row["size"])
    ctl.app.viewer_api.view.crosshair = (0, 0, 0)
    ijk = ctl.select_cluster(row["label"], "centroid")
    assert ctl.cluster_labels[ijk] == row["label"]
    assert tuple(ctl.app.viewer_api.view.crosshair) == tuple(ijk)
    with pytest.raises(ValueError, match="go to"):
        ctl.select_cluster(row["label"], "middle")


def test_label_choices_use_names_else_placeholders(tmp_path):
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()
    ctl.make_clusters({"threshold": 5.0, "min_size": 1})
    ctl.wait()
    lid = ctl.cluster_layer
    # cluster labels carry the table names; an unnamed label falls back to "label #n"
    api = ctl.app.viewer_api
    api.names.pop((lid, 1), None)
    assert ctl.label_choices(lid)[0] == ("label #1", 1)
    api.names[(lid, 1)] = "motor"
    assert ctl.label_choices(lid)[0] == ("motor", 1)


def test_roi_choices_and_time_plot_of_a_chosen_roi(tmp_path):
    pytest.importorskip("brkraw_viewer", reason="brkraw_viewer is not installed")
    ctl = _stim_ctl(tmp_path)
    ctl.run_glm({})
    ctl.wait()

    class Rois:
        def list(self):
            return [{"id": "R1", "shape": "rect", "geometry": (1, 1, 1, 1), "axis": 2, "index": 1},
                    {"id": "R2", "shape": "ellipse", "geometry": (2, 2, 1, 1), "axis": 2, "index": 2}]

    ctl.app.viewer_api.rois = Rois()
    assert ctl.roi_choices() == [("R1 (rect)", "R1"), ("R2 (ellipse)", "R2")]
    ts, title = ctl.timeseries("roi", None, "R2")
    assert title == "ROI R2" and ts[0] == pytest.approx(make_data()[[1, 2, 2, 2, 3], [2, 1, 2, 3, 2], 2, 0].mean())
    assert ctl.timeseries("roi")[1] == "ROI R1"


def test_rerun_glm_on_preprocessed_keeps_clusters_and_uses_full_series(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed", ctl.status
    ctl.run_average({"pre": 2.0, "post": 20.0, "condition": "all", "percent": True})
    ctl.wait()
    assert ctl.data_kind == "Averaged", ctl.status
    ctl.glm_on_averaged_block()
    ctl.run_glm({"contrasts": [{"name": "event", "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_maps, ctl.status
    ctl.make_clusters({"contrast": "event", "threshold": 0.1, "min_size": 1})
    ctl.wait()
    assert ctl.cluster_table and ctl.cluster_layer
    layer = ctl.cluster_layer
    n_avg = int(ctl.glm_result.X.shape[0])
    ctl.set_input("glm", "Preprocessed")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_maps, ctl.status
    assert ctl.cluster_layer == layer and ctl.cluster_table
    n_pp = int(np.shape(ctl.preprocessed)[3])
    assert int(ctl.glm_result.X.shape[0]) == n_pp != n_avg
    assert ctl.show_time_plot("cluster", 1) is True
    entries = ctl.app.viewer_api.plots.calls[-1]["entries"]
    sel = ctl.cluster_labels == 1
    expect = np.asarray(ctl.preprocessed[sel].mean(axis=0), dtype=float)
    assert len(entries[0]["mean"]) == n_pp
    assert np.allclose(entries[0]["mean"], expect)
    assert np.allclose(entries[1]["mean"], viewer.glm.fitted(ctl.glm_result, ts=expect))


def _range_ctl(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    lay = ctl.app.viewer_api.layers
    lay.set_calls = []

    def set_overlay(lid, **fields):
        lay.set_calls.append((lid, fields))
        lay.overlays[lid][2].update(fields)

    lay.set_overlay = set_overlay
    return ctl, lay


def test_range_off_sets_and_auto_clears_window_in_place(tmp_path):
    ctl, lay = _range_ctl(tmp_path)
    ctl.update_layers(["stim:t"], range_auto=False, range_min=-4, range_max=6)
    (lid,) = ctl.map_layers.values()
    assert lay.overlays[lid][2]["window"] == (-4.0, 6.0)
    n = lay.n
    ctl.update_layers(["stim:t"], cmap="jet", range_auto=False, range_min=-2, range_max=2)
    assert lay.n == n and list(ctl.map_layers.values()) == [lid]  # same layer id, nothing re-added
    assert lay.set_calls[-1] == (lid, {"cmap": "jet", "window": (-2.0, 2.0)})
    ctl.update_layers(["stim:t"], cmap="jet")
    assert lay.set_calls[-1][1]["window"] is None and lay.n == n


def test_invalid_range_is_refused(tmp_path):
    ctl, lay = _range_ctl(tmp_path)
    ctl.update_layers(["stim:t"])
    before = dict(ctl.map_layers)
    for lo, hi in ((3, 3), (5, 1), (float("nan"), 1), (0, float("inf")), ("a", 1)):
        ctl.update_layers(["stim:t", "stim:z"], range_auto=False, range_min=lo, range_max=hi)
        assert "range:" in ctl.status and ctl.map_layers == before
    assert lay.set_calls == []


def test_symmetric_and_from_data_on_a_toy_map(tmp_path):
    ctl, lay = _range_ctl(tmp_path)
    vol = np.zeros(np.shape(ctl.glm_maps["stim:t"]), dtype=np.float32)
    vol.ravel()[:101] = np.arange(-20, 81)  # 1st and 99th percentile of -20..80, plus zeros elsewhere
    vol.ravel()[101:] = np.nan
    ctl.glm_maps["stim:t"] = vol
    ctl.glm_mask = np.ones(vol.shape, dtype=bool)
    ctl.update_layers(["stim:t"])
    assert ctl.symmetric_range() == (-80.0, 80.0)
    lo, hi = ctl.data_range()
    assert lo == pytest.approx(np.percentile(np.arange(-20, 81), 1))
    assert hi == pytest.approx(np.percentile(np.arange(-20, 81), 99))


def _transparency_ctl(tmp_path):
    ctl = derived_ctl(tmp_path)
    shape = (3, 2, 2)
    mask = np.ones(shape, dtype=bool)
    mask[0, 0, 0] = False
    z = np.full(shape, 5.0)
    z[1, 0, 0] = 1.0  # inside the mask, below the threshold
    ctl.glm_mask = mask
    ctl.glm_maps = {"c:z": z, "c:beta": np.full(shape, 2.0), "c:p": np.full(shape, 0.01),
                    "c:-log10p": np.full(shape, 2.0), "model:r2": np.full(shape, 0.5)}
    return ctl, mask, z


def test_every_map_kind_is_nan_outside_the_mask_without_a_threshold(tmp_path):
    ctl, mask, _ = _transparency_ctl(tmp_path)
    for key in ("c:z", "c:beta", "c:p", "c:-log10p", "model:r2"):
        v = ctl._display_volume(key, 0.0)
        assert np.isnan(v[~mask]).all() and np.isfinite(v[mask]).all()
        assert np.allclose(v[mask], np.asarray(ctl.glm_maps[key])[mask])


def test_threshold_hides_the_same_voxels_for_every_kind_of_a_contrast(tmp_path):
    ctl, mask, z = _transparency_ctl(tmp_path)
    keep = mask & (np.abs(z) >= 3.0)
    assert keep.any() and (~keep).any() and (mask & ~keep).any()
    for key in ("c:z", "c:beta", "c:p", "c:-log10p"):
        v = ctl._display_volume(key, 3.0)
        assert np.isnan(v[~keep]).all()
        assert np.allclose(v[keep], np.asarray(ctl.glm_maps[key])[keep])


def test_model_maps_keep_only_the_mask_rule_and_saved_maps_are_unchanged(tmp_path):
    ctl, mask, z = _transparency_ctl(tmp_path)
    v = ctl._display_volume("model:r2", 3.0)
    assert np.isnan(v[~mask]).all() and np.isfinite(v[mask]).all()
    assert np.isfinite(np.asarray(ctl.glm_maps["c:beta"])).all()
    assert (np.asarray(ctl.glm_maps["c:z"]) == z).all()
