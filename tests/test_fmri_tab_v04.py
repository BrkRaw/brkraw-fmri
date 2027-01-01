"""fMRI tab v0.4: auto cluster size, SEM of averages, motion-corrected data, motion view, QC report, markers."""
import numpy as np
import pytest

from brkraw.core import config as bconfig
from brkraw_fmri import epochs, qc, viewer
from test_fmri_cache import CacheAPI
from test_viewer_hook import (SHAPE, TR, FakeApp, LabelAPI, _shifted_data, _walk, derived_ctl, gui,
                              make_data)


@pytest.fixture(autouse=True)
def brkraw_cache(tmp_path, monkeypatch):
    root = tmp_path / "brkraw_cache"
    monkeypatch.setattr(bconfig, "cache_dir", lambda root_=None: root)
    return root


def _glm(ctl, name="stim"):
    ctl.run_glm({"contrasts": [{"name": name, "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_maps, ctl.status


# ---- 1. auto min size
def test_auto_min_size_runs_extent_threshold_and_adds_p_fwe(tmp_path):
    ctl = derived_ctl(tmp_path)
    _glm(ctl)
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 2.0, "min_size": "auto", "n_sim": 30})
    assert ctl.running == "Clusters"
    ctl.wait()
    ext = ctl.cluster_extent
    assert ext is not None and ext["k"] >= 1 and ext["n_sim"] == 30 and len(ext["fwhm_vox"]) == 3
    assert ctl.extent_text.startswith("auto: k >= %d voxels (FWE p<0.05, FWHM " % ext["k"])
    assert ctl.extent_text.endswith("vox, 30 sims)")
    assert ctl.extent_text in ctl.status
    assert all(r["size"] >= ext["k"] for r in ctl.cluster_table)
    for r in ctl.cluster_table:
        assert 0.0 <= r["p_fwe"] <= 1.0
        assert r["p_fwe"] == pytest.approx(viewer.clusters.cluster_p(r["size"], ext["max_sizes"]))


def test_typed_min_size_skips_the_simulation(tmp_path):
    ctl = derived_ctl(tmp_path)
    _glm(ctl)
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 2.0, "min_size": 3})
    ctl.wait()
    assert ctl.cluster_extent is None and ctl.extent_text == ""
    assert all(r["size"] >= 3 and "p_fwe" not in r for r in ctl.cluster_table)


def test_auto_min_size_can_be_cancelled(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path)
    _glm(ctl)
    orig = viewer.clusters.extent_threshold

    def cancelling(*a, **kw):
        ctl.cancel()
        return orig(*a, **kw)

    monkeypatch.setattr(viewer.clusters, "extent_threshold", cancelling)
    ctl.make_clusters({"threshold": 2.0, "min_size": "auto", "n_sim": 50})
    ctl.wait()
    assert ctl.status == "Clusters cancelled" and ctl.running is None


# ---- 2. SEM of averages
def _averaged(tmp_path, percent=True):
    ctl = derived_ctl(tmp_path)
    ctl.run_average({"pre": 2.0, "post": 20.0, "condition": "all", "percent": percent})
    ctl.wait()
    assert ctl.averaged is not None, ctl.status
    return ctl


def test_average_keeps_sem_and_data_can_show_it(tmp_path):
    ctl = _averaged(tmp_path)
    a = ctl.averaged
    assert a["sem"].shape == a["data"].shape and a["source"] == "Raw" and len(a["onsets"]) == 5
    assert viewer.SEM_NAME in ctl.available_data()
    ctl.select_data(viewer.SEM_NAME)
    api = ctl.app.viewer_api
    assert api.derived[-1][0] == "Averaged SEM" and np.allclose(api.derived[-1][1], a["sem"])
    assert ctl.data_kind == "Averaged" and ctl.sem_shown  # analyses still use the averaged data
    ctl.select_data("Averaged")
    assert not ctl.sem_shown and api.derived[-1][0] == "Averaged"
    ctl.rest_view("Averaged SEM")
    assert api.derived[-1][0] == "Averaged SEM"
    assert "Averaged SEM" in ctl.rest_view_names()
    ctl.rest_view("Data")
    assert api.derived[-1][0] == "Averaged" and not ctl.sem_shown


def test_region_sem_is_across_events_not_the_mean_of_voxel_sems(tmp_path):
    ctl = _averaged(tmp_path)
    labels = np.zeros(SHAPE[:3], dtype=np.int32)
    labels[3:6, 3:6, 1:3] = 1
    ctl.cluster_labels = labels
    reg = ctl.averaged_region("cluster", 1)
    raw = ctl.raw_image()[0]
    want = epochs.region_epoch_average(raw, labels == 1, ctl.averaged["onsets"], TR, pre=2.0, post=20.0,
                                       percent=True)[1]
    assert reg["n_events"] == 5
    assert np.allclose(reg["mean"], want["mean"]) and np.allclose(reg["sem"], want["sem"])
    voxel_mean = ctl.averaged["sem"][labels == 1].mean(axis=0)
    assert not np.allclose(reg["sem"], voxel_mean)  # a region SEM is not the mean of voxel SEMs
    # the crosshair uses the voxel SEM image
    cross = ctl.averaged_region("crosshair")
    assert np.allclose(cross["sem"], ctl.averaged["sem"][4, 4, 2, :])


def test_plots_from_averaged_data_carry_sem_and_n_events(tmp_path):
    ctl = _averaged(tmp_path)
    ctl.glm_on_averaged_block()
    ctl.run_glm({"contrasts": [{"name": "event", "vector": "1"}]})
    ctl.wait()
    labels = np.zeros(SHAPE[:3], dtype=np.int32)
    labels[3:6, 3:6, 1:3] = 1
    ctl.cluster_labels = labels
    assert ctl.show_time_plot("cluster", 1) is True
    call = ctl.app.viewer_api.plots.calls[-1]
    assert "(n=5 events)" in call["title"]
    sem = call["entries"][0]["sem"]
    want = ctl.averaged_region("cluster", 1)["sem"]
    assert sem is not None and np.allclose(sem, want)
    assert ctl.show_time_plot("crosshair") is True
    assert np.allclose(ctl.app.viewer_api.plots.calls[-1]["entries"][0]["sem"],
                       ctl.averaged["sem"][4, 4, 2, :])
    # averaged plots have peri-event time: the axis starts at -pre and the event is at 0
    marks = ctl.app.viewer_api.plots.calls[-1]["markers"]
    assert ctl.app.viewer_api.plots.calls[-1]["x"][0] == -2.0
    assert {"start": 0.0, "end": 20.0, "label": "event"} in marks
    assert {"start": 0.0, "end": None, "label": "event"} in marks


def test_sem_is_cached_with_the_average(tmp_path):
    api = CacheAPI(make_data(), tmp_path)
    app = FakeApp(tmp_path)
    app.viewer_api = api
    ctl = viewer.FmriController(app)
    ctl.tr = TR
    ctl.attach()
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_average({"pre": 2.0, "post": 20.0})
    ctl.wait()
    sem = np.asarray(ctl.averaged["sem"]).copy()
    api.scan_id = 4
    api.events.emit("scan_changed")
    api.scan_id = 3
    api.events.emit("scan_changed")
    ctl.select_data("Averaged (cached)")
    got = ctl.averaged
    assert got["sem"] is not None and np.allclose(got["sem"], sem, atol=1e-4)
    assert got["source"] == "Raw" and len(got["onsets"]) == 5


# ---- 3. motion corrected data
def test_preprocess_keeps_the_motion_corrected_series(tmp_path):
    ctl = derived_ctl(tmp_path, _shifted_data())
    ctl.run_preprocess({"discard": 1, "motion": True, "detrend": 1, "smooth": 4.0})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed" and ctl.motion_corrected is not None
    assert ctl.motion_corrected.shape == ctl.preprocessed.shape  # discarded volumes are gone in both
    assert not np.allclose(ctl.motion_corrected, ctl.preprocessed)  # before the later steps
    assert ctl.available_data() == ["Raw", "Motion corrected", "Preprocessed"]
    ctl.select_data("Motion corrected")
    api = ctl.app.viewer_api
    assert api.derived[-1][0] == "Motion corrected" and ctl.image()[0] is ctl.motion_corrected
    assert ctl.shift_seconds() == pytest.approx(TR)
    ctl.run_qc({})  # QC runs on it, with the motion parameters of Preprocess
    ctl.wait()
    assert ctl.qc_result is not None and ctl.qc_result["fd"] is not None
    ctl.select_data("Raw")
    assert ctl.data_kind == "Raw"


def test_no_motion_step_means_no_motion_corrected_data(tmp_path):
    ctl = derived_ctl(tmp_path, _shifted_data())
    ctl.run_preprocess({"motion": True})
    ctl.wait()
    assert ctl.motion_corrected is not None
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.motion_corrected is None and viewer.MC_NAME not in ctl.available_data()


def test_motion_corrected_is_cached_with_proc_tag_mc(tmp_path, brkraw_cache):
    api = CacheAPI(_shifted_data(), tmp_path)
    app = FakeApp(tmp_path)
    app.viewer_api = api
    ctl = viewer.FmriController(app)
    ctl.tr = TR
    ctl.attach()
    ctl.run_preprocess({"motion": True, "detrend": 1})
    ctl.wait()
    folder = ctl.scan_cache_folder()
    files = sorted(folder.glob("%s_mc-*.npy" % ctl._data_id()))
    assert len(files) == 1 and files[0].with_suffix(".json").is_file()
    mc = ctl.motion_corrected.copy()
    api.scan_id = 4
    api.events.emit("scan_changed")
    assert ctl.motion_corrected is None
    api.scan_id = 3
    api.events.emit("scan_changed")
    assert "Motion corrected (cached)" in ctl.available_data()
    ctl.select_data("Motion corrected (cached)")
    assert ctl.data_kind == "Motion corrected" and ctl.motion_corrected.shape == mc.shape
    assert np.abs(ctl.motion_corrected - mc).max() <= (mc.max() - mc.min()) / 65534.0 * 0.51 + 1e-3


def test_average_of_motion_corrected_data_names_its_source(tmp_path):
    ctl = derived_ctl(tmp_path, _shifted_data(), events=False)
    ctl.generate_blocks(2.0, 4.0, 2.0, 1, "stim")
    ctl.run_preprocess({"motion": True})
    ctl.wait()
    ctl.select_data("Motion corrected")
    ctl.run_average({"pre": 2.0, "post": 2.0, "percent": False})
    ctl.wait()
    assert ctl.averaged is not None and ctl.averaged["source"] == "Motion corrected", ctl.status


# ---- 4. motion parameters view
def test_motion_series_and_plot_in_viewer(tmp_path):
    ctl = derived_ctl(tmp_path)
    assert ctl.motion_series() is None
    with pytest.raises(ValueError, match="motion"):
        ctl.show_motion_plot()
    rng = np.random.default_rng(3)
    par = rng.normal(0, 0.01, (SHAPE[3], 6))
    ctl.motion = par
    ms = ctl.motion_series(5.0)
    assert ms["translations"].shape == (SHAPE[3], 3) and np.allclose(ms["rotations"], np.degrees(par[:, 3:]))
    assert np.allclose(ms["fd"], qc.framewise_displacement(par, 5.0)) and ms["x"][1] == TR
    assert ctl.show_motion_plot() is True
    p_calls = ctl.app.viewer_api.plots.calls[-2:]
    assert [c["title"] for c in p_calls] == ["Motion parameters", "Framewise displacement"]
    assert len(p_calls[0]["entries"]) == 6 and len(p_calls[1]["entries"]) == 1
    assert p_calls[0]["window"] == "motion" and p_calls[1]["window"] == "fd"
    assert [(m["start"], m["end"]) for m in p_calls[0]["markers"]] == [(20.0, 40.0), (60.0, 80.0),
                                                                    (100.0, 120.0), (140.0, 160.0),
                                                                    (180.0, 200.0)]


def test_motion_view_uses_preprocess_estimate_and_shifts_markers(tmp_path):
    ctl = derived_ctl(tmp_path, _shifted_data(), events=False)
    ctl.generate_blocks(4.0, 2.0, 2.0, 1, "stim")
    ctl.run_preprocess({"discard": 1, "motion": True})
    ctl.wait()
    assert ctl.motion_params().shape == (5, 6)
    ctl.show_motion_plot()
    call = ctl.app.viewer_api.plots.calls[-2]
    assert call["markers"][0]["start"] == pytest.approx(4.0 - TR)  # the discarded volume shifts the onset
    assert call["x"][-1] == pytest.approx(4 * TR)


# ---- 5. QC report
def test_qc_report_writes_pdf_and_png_to_the_output_folder(tmp_path):
    pytest.importorskip("matplotlib")
    ctl = derived_ctl(tmp_path)
    with pytest.raises(ValueError, match="run QC first"):
        ctl.save_qc_report()
    ctl.motion = np.random.default_rng(1).normal(0, 0.01, (SHAPE[3], 6))
    ctl.run_qc({})
    ctl.wait()
    ctl.save_qc_report("pdf")
    ctl.wait()
    pdf = tmp_path / "sub-01" / "func" / "sub-01_bold_qc.pdf"
    assert pdf.is_file() and pdf.read_bytes()[:4] == b"%PDF" and str(pdf) in ctl.status
    ctl.save_qc_report("png")
    ctl.wait()
    png = tmp_path / "sub-01" / "func" / "sub-01_bold_qc.png"
    assert png.is_file() and png.read_bytes()[:4] == b"\x89PNG"
    before = pdf.stat().st_mtime_ns
    assert ctl.save_qc_report("pdf") is None  # exists and the user declines
    assert pdf.stat().st_mtime_ns == before


def test_qc_report_without_matplotlib_says_how_to_install(tmp_path, monkeypatch):
    ctl = derived_ctl(tmp_path)
    ctl.run_qc({})
    ctl.wait()

    def no_mpl():
        raise ImportError("install brkraw-fmri[report] (matplotlib) for QC reports")

    monkeypatch.setattr(qc, "_import_mpl", no_mpl)
    assert ctl.save_qc_report() is None
    assert "brkraw-fmri[report]" in ctl.status and ctl.running is None
    with pytest.raises(ValueError, match="pdf or png"):
        ctl.save_qc_report("gif")


# ---- 6. event markers
def test_event_markers_modes():
    ev = [{"onset": 10.0, "duration": 5.0, "trial_type": "a"}, {"onset": 30.0, "duration": 0.0, "trial_type": "b"}]
    assert viewer.event_markers(ev, "bands") == [{"start": 10.0, "end": 15.0, "label": "a"},
                                                 {"start": 30.0, "end": None, "label": "b"}]
    assert viewer.event_markers(ev, "lines") == [{"start": 10.0, "end": None, "label": "a"},
                                                 {"start": 30.0, "end": None, "label": "b"}]
    assert viewer.event_markers(ev, "off") == []
    assert viewer.event_markers(ev[:1], "bands", with_line=True) == [
        {"start": 10.0, "end": 15.0, "label": "a"}, {"start": 10.0, "end": None, "label": "a"}]
    shifted = viewer.event_markers(ev, "bands", shift=4.0)
    assert shifted[0]["start"] == 6.0 and shifted[0]["end"] == 11.0
    assert viewer.event_markers([{"onset": 1.0, "duration": 2.0, "trial_type": "a"}], "bands", shift=4.0) == []
    with pytest.raises(ValueError, match="markers"):
        viewer.event_markers(ev, "dots")


def test_glm_time_plot_has_bands_per_event_and_the_option(tmp_path):
    ctl = derived_ctl(tmp_path)
    _glm(ctl)
    assert ctl.marker_mode == "bands"
    ctl.show_time_plot("crosshair")
    marks = ctl.app.viewer_api.plots.calls[-1]["markers"]
    assert [(m["start"], m["end"], m["label"]) for m in marks] == [
        (20.0 + 40.0 * i, 40.0 + 40.0 * i, "stim") for i in range(5)]
    ctl.set_marker_mode("lines")
    ctl.show_time_plot("crosshair")
    assert all(m["end"] is None for m in ctl.app.viewer_api.plots.calls[-1]["markers"])
    ctl.set_marker_mode("off")
    ctl.show_time_plot("crosshair")
    assert "markers" not in ctl.app.viewer_api.plots.calls[-1]
    with pytest.raises(ValueError, match="markers"):
        ctl.set_marker_mode("dots")


def test_discarded_volumes_shift_the_markers(tmp_path):
    ctl = derived_ctl(tmp_path)  # blocks at 20, 60, ... s, 20 s long
    ctl.run_preprocess({"discard": 4, "detrend": 1})
    ctl.wait()
    _glm(ctl)
    ctl.show_time_plot("crosshair")
    marks = ctl.app.viewer_api.plots.calls[-1]["markers"]
    assert [(m["start"], m["end"]) for m in marks] == [(12.0 + 40.0 * i, 32.0 + 40.0 * i) for i in range(5)]


def test_window_plot_has_a_line_at_zero_and_a_band(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.compute_window({"source": "crosshair", "pre": 2.0, "post": 10.0, "condition": "all"})
    assert ctl.show_window() is True
    marks = ctl.app.viewer_api.plots.calls[-1]["markers"]
    assert {"start": 0.0, "end": 20.0, "label": "all"} in marks
    assert {"start": 0.0, "end": None, "label": "all"} in marks
    ctl.set_marker_mode("off")
    ctl.show_window()
    assert "markers" not in ctl.app.viewer_api.plots.calls[-1]


def test_older_viewer_without_markers_plots_without_them(tmp_path):
    ctl = derived_ctl(tmp_path)
    calls = []

    class OldPlots:
        def show(self, title, x, entries):
            calls.append((title, len(x), len(entries)))

    ctl.app.viewer_api.plots = OldPlots()
    _glm(ctl)
    assert ctl.show_time_plot("crosshair") is True
    ctl.motion = np.zeros((SHAPE[3], 6))
    assert ctl.show_motion_plot() is True
    assert [c[0] for c in calls] == ["GLM fit: voxel 4,4,2 [Raw]", "Motion parameters", "Framewise displacement"]


# ---- the tab
@gui
def test_tab_has_the_new_controls(tmp_path):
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
        ctl, v = tab.fmri_controller, tab.fmri_vars
        ctl.tr = TR
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        assert v["min_size"].get() == "auto" and v["marker_mode"].get() == "bands"
        assert v["report_format"].get() == "pdf"
        ctree = v["cluster_tree"]
        assert "pfwe" in ctree.cget("columns")
        v["marker_mode"].set("lines")
        for w in _walk(tab):
            if w.winfo_class() == "TCombobox" and tuple(w.cget("values")) == viewer.MARKER_MODES:
                w.event_generate("<<ComboboxSelected>>")
        root.update()
        assert ctl.marker_mode == "lines"
        ctl.tr = TR
        ctl.run_glm({})
        for _ in range(200):
            root.update()
            if ctl.glm_maps:
                break
            root.after(50)
        v["map"].set("z")
        v["min_size"].set("auto")
        v["find_clusters"]()
        ctl.wait()
        root.update()
        assert v["cluster_auto"].get() == ctl.extent_text
        ctl.motion = np.zeros((SHAPE[3], 6))
        ctl.on_change("motion")
        root.update()
        tab.destroy()
    finally:
        root.destroy()
