"""GLM results sub-tab: Threshold / Maps / Clusters / Time plot layout, per-layer colour maps and ranges,
the Clusters popup, contrast expressions and condition names."""
import numpy as np
import pytest

from test_viewer_hook import TR, FakeApp, LabelAPI, derived_ctl, gui, make_data, _walk
from brkraw_fmri import viewer


def _build(tmp_path, height=760):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    app = FakeApp(tmp_path)
    app.viewer_api = LabelAPI(make_data(), tmp_path)
    lay = app.viewer_api.layers
    lay.set_calls = []

    def set_overlay(lid, **fields):
        lay.set_calls.append((lid, fields))
        lay.overlays[lid][2].update(fields)

    lay.set_overlay = set_overlay
    tab = viewer.hook.build_tab(root, app)
    tab.pack(fill="both", expand=True)
    root.geometry("560x%d" % height)
    ctl, v = tab.fmri_controller, tab.fmri_vars
    ctl.tr = TR
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    root.update()
    v["run_glm"]()
    ctl.wait()
    root.update()
    v["notebook"].select(v["results_tab"])
    root.update()
    return root, tab, app, lay


def _widget(v, cls, key, name):
    """The Checkbutton / Entry / Combobox of a map row bound to the row's variable."""
    var = str(v["map_rows"][key][name])
    attr = "variable" if cls == "TCheckbutton" else "textvariable"
    for w in _walk(v["map_table"]):
        if w.winfo_class() == cls and str(w.cget(attr)) == var:
            return w
    raise KeyError((key, name))


def _layer_id(ctl, key):
    return ctl.map_layers[key]


@gui
def test_apply_sits_in_threshold_and_rethresholds_shown_layers(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        assert str(v["apply_button"].master.cget("text")) == "Threshold"
        texts = [str(w.cget("text")) for w in _walk(tab) if w.winfo_class() == "TButton"]
        assert "Update layers" not in texts and "Plot time course" not in texts
        assert v["apply_button"].tooltip_text.startswith("hide voxels whose |z| for this contrast")
        _widget(v, "TCheckbutton", "stim:z", "show").invoke()
        v["glm"]["thr"].set("3.0")
        v["apply_button"].invoke()
        z = np.asarray(ctl.glm_maps["stim:z"])
        keep = (np.abs(z) >= 3.0) & np.asarray(ctl.glm_mask, dtype=bool)
        arrs = {n: a for n, a, _f in lay.overlays.values()}
        for name in ("GLM z: stim > baseline", "GLM t: stim > baseline"):
            assert np.isnan(arrs[name][~keep]).all() and np.isfinite(arrs[name][keep]).all()
        # Return in the entry applies too
        v["glm"]["thr"].set("5.0")
        v["threshold_entry"].focus_force()
        root.update()
        v["threshold_entry"].event_generate("<Return>")
        root.update()
        assert ctl.map_threshold == 5.0
    finally:
        root.destroy()


@gui
def test_show_adds_exactly_one_layer_named_as_the_row(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        n = len(lay.overlays)
        _widget(v, "TCheckbutton", "stim:z", "show").invoke()
        assert len(lay.overlays) == n + 1
        assert lay.overlays[ctl.map_layers["stim:z"]][0] == "GLM z: stim > baseline"
        _widget(v, "TCheckbutton", "model:r2", "show").invoke()
        assert lay.overlays[ctl.map_layers["model:r2"]][0] == "GLM R²: model"
        _widget(v, "TCheckbutton", "stim:z", "show").invoke()
        assert "stim:z" not in ctl.map_layers and len(lay.overlays) == n + 1
    finally:
        root.destroy()


@gui
def test_row_colour_map_and_range_apply_to_that_layer_only(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        _widget(v, "TCheckbutton", "stim:z", "show").invoke()
        t_id, z_id = ctl.map_layers["stim:t"], ctl.map_layers["stim:z"]
        t_before = dict(lay.overlays[t_id][2])
        other = next(c for c in viewer.layer_cmaps(None) if c != lay.overlays[z_id][2]["cmap"])
        lay.set_calls.clear()
        v["map_rows"]["stim:z"]["cmap"].set(other)
        assert [c[0] for c in lay.set_calls] == [z_id] and lay.overlays[z_id][2]["cmap"] == other
        assert lay.overlays[t_id][2] == t_before
        # two shown layers keep different ranges
        v["map_rows"]["stim:t"]["vmin"].set("-2")
        v["map_rows"]["stim:t"]["vmax"].set("2")
        e = _widget(v, "TEntry", "stim:t", "vmax")
        e.focus_force()
        root.update()
        e.event_generate("<Return>")
        root.update()
        assert lay.overlays[t_id][2]["window"] == (-2.0, 2.0)
        assert lay.overlays[z_id][2]["window"] != (-2.0, 2.0)
        assert not v["map_rows"]["stim:t"]["auto"].get() and v["map_rows"]["stim:z"]["auto"].get()
        # Sym on the t row: symmetric about 0 again, Auto off
        _widget_btn = next(w for w in _walk(v["map_table"]) if w.winfo_class() == "TButton"
                           and int(w.grid_info()["row"]) == int(_widget(v, "TEntry", "stim:t", "vmin").grid_info()["row"]))
        _widget_btn.invoke()
        lo, hi = lay.overlays[t_id][2]["window"]
        assert lo == -hi and hi > 2.0
    finally:
        root.destroy()


def test_defaults_per_map_kind(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    for k in ("stim:t", "stim:z", "stim:beta"):
        assert ctl.map_style(k)["cmap"] == ctl.map_style("stim:t")["cmap"] and ctl.map_style(k)["auto"]
        lo, hi = ctl.auto_window(k)
        assert lo == -hi and hi > 0  # symmetric
    seq = ctl.map_style("stim:se")["cmap"]
    for k in ("stim:-log10p", "model:r2", "model:residual_sd"):
        assert ctl.map_style(k)["cmap"] == seq
    assert ctl.auto_window("stim:p") == (0.0, 0.05)
    lo, hi = ctl.auto_window("stim:-log10p")
    vals = ctl._shown_values(["stim:-log10p"], None)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(vals, [1, 99])))
    # the default layer (t) was drawn with its own auto window
    lay = ctl.app.viewer_api.layers
    win = lay.overlays[ctl.map_layers["stim:t"]][2]["window"]
    assert win[0] == -win[1]


def test_auto_range_is_recomputed_from_shown_values_after_apply(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    ctl.update_layers(["stim:t", "stim:-log10p"], 0.0, per_layer=True)
    lay = ctl.app.viewer_api.layers
    lid = ctl.map_layers["stim:-log10p"]
    w0 = lay.overlays[lid][2]["window"]
    ctl.update_layers(["stim:t", "stim:-log10p"], 3.0, per_layer=True)
    lid = ctl.map_layers["stim:-log10p"]
    w1 = lay.overlays[lid][2]["window"]
    assert w1 == pytest.approx(ctl.auto_window("stim:-log10p", 3.0)) and w1 != w0


def test_contrast_expression_layer_names_and_log_once(tmp_path):
    cons = [{"name": "a", "vector": [1, 0]}, {"name": "d", "vector": [1, -1]},
            {"name": "w", "vector": "2 -1"}]
    assert [viewer.contrast_expression(c, ["a", "b"]) for c in cons] == ["a > baseline", "a > b", "2*a - b"]
    ctl = derived_ctl(tmp_path)
    lines = []
    ctl.app.viewer_api.log = lambda text, level="info": lines.append(text)
    ctl.run_glm({})
    ctl.wait()
    assert [t for t in lines if t.startswith("all maps are computed and saved")].__len__() == 1
    lay = ctl.app.viewer_api.layers
    assert [v[0] for v in lay.overlays.values()] == ["GLM t: stim > baseline"]
    assert ctl.contrast_label("stim") == "stim > baseline"
    assert ctl.contrast_name_for_label("stim > baseline") == "stim"


def test_renamed_condition_renames_contrast_and_layers(tmp_path):
    ctl = derived_ctl(tmp_path)
    assert ctl.condition_names() == ["stim"]
    ctl.rename_condition("stim", "visual")
    assert {r["trial_type"] for r in ctl.events} == {"visual"}
    ctl.run_glm({})
    ctl.wait()
    assert [v[0] for v in ctl.app.viewer_api.layers.overlays.values()] == ["GLM t: visual > baseline"]
    with pytest.raises(ValueError):
        ctl.rename_condition("nope", "x")
    ctl.block_name = "event"
    assert ctl.glm_block_events() == []  # no average yet


@gui
def test_find_clusters_uses_shared_bar_and_one_popup(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        assert [w for w in _walk(tab) if w.winfo_class() == "TProgressbar"] == [v["shared_bar"]]
        assert "disabled" in v["show_clusters"].state()
        pop = v["cluster_popup"]
        assert pop.state() == "withdrawn"
        v["min_size"].set("1")
        v["find_clusters"]()
        assert ctl.running == "Clusters"
        ctl.wait()
        root.update()
        assert pop.state() == "normal" and pop.title().startswith("Clusters: stim > baseline (|z| >= 3.1, k >= 1)")
        assert "disabled" not in v["show_clusters"].state()
        assert pop.winfo_toplevel() is pop and int(pop.winfo_height()) > 1
        assert ctl.status.endswith(ctl.extent_text) or "clusters" in ctl.status
        pop.withdraw()
        v["find_clusters"]()
        ctl.wait()
        root.update()
        assert pop.state() == "normal"
        assert len([w for w in _walk(tab) if w.winfo_class() == "Toplevel"]) == 1  # the same popup
        assert not [w for w in _walk(pop) if w.winfo_class() == "TButton"]  # no plot button of its own
        pop.withdraw()
        v["show_clusters"].invoke()
        assert pop.state() == "normal"
    finally:
        root.destroy()


@gui
def test_popup_row_sets_time_plot_and_crosshair_and_plot_button_plots(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        v["min_size"].set("1")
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
        v["plot_button"].invoke()
        assert app.viewer_api.plots.calls[-1]["title"] == "GLM fit: cluster 1 [Raw]"
        assert tree.bind("<Double-1>")  # double-click also plots
    finally:
        root.destroy()


@gui
def test_time_plot_visible_without_scrolling_and_columns_line_up(tmp_path):
    root, tab, app, lay = _build(tmp_path, 760)
    try:
        v = tab.fmri_vars
        canvas = v["results_canvas"]()
        tpf = v["time_plot_frame"]
        assert tpf.winfo_rooty() + tpf.winfo_height() <= canvas.winfo_rooty() + canvas.winfo_height()
        labels = {str(w.cget("text")): w for w in _walk(v["results_body"]) if w.winfo_class() == "TLabel"}
        widths = {labels[t].winfo_width() for t in ("contrast", "min voxels", "at")}
        assert len(widths) == 1
        right = {w.winfo_rootx() + w.winfo_width() for w in (v["apply_button"], v["plot_button"], v["show_clusters"])}
        assert max(right) - min(right) <= 3
    finally:
        root.destroy()


@gui
def test_paradigm_names_where_the_condition_comes_from(tmp_path):
    root, tab, app, lay = _build(tmp_path)
    try:
        texts = " ".join(str(w.cget("text")) for w in _walk(tab) if w.winfo_class() == "TLabel")
        assert "trial_type" in texts and "single block" in texts
        buttons = [w for w in _walk(tab) if w.winfo_class() == "TButton" and str(w.cget("text")) == "Rename"]
        assert len(buttons) == 1
    finally:
        root.destroy()
