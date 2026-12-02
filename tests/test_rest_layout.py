"""Resting state sub-tab: whole-brain layers first, per-metric groups, restrict to mask, Seed FC and FC matrix
sections, Results table, FC matrix window."""
import os

import numpy as np
import pytest

from test_fmri_tab_layout import _build, _select
from test_viewer_hook import AFFINE, SHAPE, DerivedAPI, _walk, derived_ctl
from brkraw_fmri import viewer

gui = pytest.mark.skipif(os.environ.get("BRKRAW_VIEWER_SMOKE") != "1", reason="needs BRKRAW_VIEWER_SMOKE=1")


def _pre(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.run_preprocess({"discard": 2, "detrend": 1})
    ctl.wait()
    return ctl


def _lay(ctl):
    return ctl.app.viewer_api.layers


def _seg(ctl, name="atlas"):
    seg = np.zeros(SHAPE[:3], dtype=int)
    seg[1:3, 1:3, 1:3] = 1
    seg[5:7, 5:7, 1:3] = 2
    seg[1:3, 5:7, 1:3] = 3
    return ctl.layers.add_overlay(seg, AFFINE, name=name, kind="label")


def _fake_set_overlay(lay):
    calls = []

    def set_overlay(lid, **fields):
        calls.append((lid, fields))
        lay.overlays[lid][2].update(fields)

    lay.set_overlay = set_overlay
    return calls


def _rs(ctl):
    return {v[0]: v[1] for v in _lay(ctl).overlays.values() if v[0].startswith("RS ")}


def test_only_alff_no_seed_makes_one_whole_brain_layer(tmp_path):
    ctl = _pre(tmp_path)
    ctl.run_rest({"metrics": ["alff"], "mask": True})
    ctl.wait()
    assert list(_rs(ctl)) == ["RS ALFF"]
    assert ctl.rest_keys() == ["alff"] and ctl.rest_visible == "alff"
    vol = _rs(ctl)["RS ALFF"]
    assert vol.shape == SHAPE[:3] and np.isfinite(vol[ctl.analysis_mask(ctl.preprocessed)]).all()


def test_restrict_on_is_nan_outside_the_mask_and_off_finite_everywhere(tmp_path):
    ctl = _pre(tmp_path)
    _seg(ctl)
    ctl.set_mask("atlas")
    mask = ctl.user_mask(SHAPE)
    assert 0 < mask.sum() < mask.size
    ctl.run_rest({"metrics": ["alff", "reho"], "mask": True})
    ctl.wait()
    assert set(_rs(ctl)) == {"RS ALFF"}  # Calculate adds only the first metric's layer
    ctl.rest_set("reho", show=True)
    for name, vol in _rs(ctl).items():
        assert np.isnan(vol[~mask]).all() and np.isfinite(vol[mask]).all(), name
    saved = ctl.rest_results["alff"][2]
    assert np.isfinite(saved).all() and (saved[~mask] == 0).all()  # the NIfTI keeps zeros outside
    ctl.run_rest({"metrics": ["alff"], "mask": False})
    ctl.wait()
    assert np.isfinite(_rs(ctl)["RS ALFF"]).all()  # replaced, not duplicated
    assert len(_rs(ctl)) == 2 and set(_rs(ctl)) == {"RS ALFF", "RS ReHo"}
    assert np.isnan(_rs(ctl)["RS ReHo"][~mask]).all()  # ReHo keeps the restriction of its own Calculate


def test_layers_default_styles_and_selection(tmp_path):
    ctl = _pre(tmp_path)
    ctl.run_rest({"metrics": ["alff", "falff", "seed_fc"], "seed": "crosshair"})
    ctl.wait()
    assert ctl.rest_keys() == ["alff", "falff", "seed_fc"]
    assert ctl.rest_visible == "alff"
    assert [k for k in ctl.rest_keys() if ctl.rest_style[k]["show"]] == ["alff"]
    seed = ctl.rest_style["seed_fc"]
    assert (seed["vmin"], seed["vmax"], seed["auto"], seed["sym"]) == (-1.0, 1.0, False, True)
    assert ctl.rest_style["alff"]["auto"] is True
    lay = _lay(ctl)
    assert set(ctl.rest_layers) == {"alff"}  # only the first metric gets a layer
    # clicking a row: that map is the one RS layer, the others are removed (not hidden)
    ctl.rest_select("falff")
    assert [k for k in ctl.rest_keys() if ctl.rest_style[k]["show"]] == ["falff"]
    assert set(ctl.rest_layers) == {"falff"} and list(lay.overlays)[-1] == ctl.rest_layers["falff"]
    # Show adds a layer, unchecked Show removes it
    ctl.rest_set("alff", show=True)
    assert set(ctl.rest_layers) == {"falff", "alff"}
    ctl.rest_set("alff", show=False)
    assert set(ctl.rest_layers) == {"falff"} and len(lay.overlays) == 1
    name, vol, fields = lay.overlays[ctl.rest_layers["falff"]][:3]
    st = ctl.rest_style["falff"]
    assert name == "RS fALFF" and vol.shape == SHAPE[:3] and st["show"] is True
    assert fields.get("cmap", st["cmap"]) == st["cmap"] and st["vmin"] < st["vmax"]


def test_row_edits_apply_to_their_own_layer_only(tmp_path):
    ctl = _pre(tmp_path)
    lay = _lay(ctl)
    _fake_set_overlay(lay)
    ctl.run_rest({"metrics": ["alff", "reho"]})
    ctl.wait()
    ctl.rest_set("reho", show=True)
    other = dict(lay.overlays[ctl.rest_layers["reho"]][2])
    ctl.rest_set("alff", cmap="jet", vmin=0.0, vmax=2.0)
    f = lay.overlays[ctl.rest_layers["alff"]][2]
    assert f["cmap"] == "jet" and f["window"] == (0.0, 2.0) and ctl.rest_style["alff"]["auto"] is False
    assert lay.overlays[ctl.rest_layers["reho"]][2] == other
    ctl.rest_set("alff", vmin=5.0, vmax=1.0)  # refused
    assert "range" in ctl.status and lay.overlays[ctl.rest_layers["alff"]][2]["window"] == (0.0, 2.0)
    ctl.rest_set("alff", sym=True)
    assert lay.overlays[ctl.rest_layers["alff"]][2]["window"] == (-2.0, 2.0)
    ctl.rest_set("alff", auto=True, sym=False)
    lo, hi = lay.overlays[ctl.rest_layers["alff"]][2]["window"]
    assert lo < hi and ctl.rest_style["alff"]["vmin"] == lo


def test_fc_matrix_calculate_and_save(tmp_path):
    ctl = _pre(tmp_path)
    lid = _seg(ctl)
    ctl.run_rest({"metrics": [], "fc_matrix": True, "fc_layer": lid, "fc_fisher": False})
    ctl.wait()
    fc = ctl.fc_result
    assert fc["labels"] == [1, 2, 3] and np.asarray(fc["matrix"]).shape == (3, 3)
    assert np.allclose(np.diag(fc["matrix"]), 1.0) and fc["layer"] == "atlas"
    assert np.asarray(fc["ts"]).shape == (SHAPE[3] - 2, 3)
    written = {p.name for p in ctl.save(only="rest")}
    assert any(n.endswith("fc_matrix.csv") for n in written)
    assert any(n.endswith("fc_timeseries.csv") for n in written)
    side = [p for p in tmp_path.rglob("*") if p.name.endswith("fc_matrix.json")]
    assert side and '"LabelLayer": "atlas"' in side[0].read_text()
    csv_path = [p for p in tmp_path.rglob("*") if p.name.endswith("fc_matrix.csv")][0]
    head = csv_path.read_text().splitlines()[0].split(",")
    assert len(head) == 4 and head[0] == ""
    out = ctl.save_fc_csv(tmp_path / "m.csv")
    assert out.read_text().count("\n") == 4


def test_fc_matrix_needs_a_layer_and_fisher_has_nan_diagonal(tmp_path):
    ctl = _pre(tmp_path)
    with pytest.raises(ValueError, match="label layer"):
        ctl.run_rest({"metrics": [], "fc_matrix": True, "fc_layer": None})
    lid = _seg(ctl)
    res = ctl.compute_fc_matrix({"fc_layer": lid, "fc_fisher": True})
    assert np.isnan(np.diag(res["matrix"])).all() and res["fisher"] is True
    assert ctl.fc_result is res


def test_png_fallback_writes_a_png(tmp_path):
    fc = {"matrix": np.array([[1.0, -0.5], [-0.5, 1.0]]), "names": ["a", "b"], "fisher": False}
    out = viewer.write_fc_png(tmp_path / "f.png", fc, use_matplotlib=False)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rgb = viewer.fc_rgb(np.array([1.0, 0.0, -1.0, np.nan]), 1.0)
    assert tuple(rgb[1]) == (255, 255, 255) and tuple(rgb[0]) == (255, 0, 0) and tuple(rgb[2]) == (0, 0, 255)
    assert viewer.fc_vmax(np.array([[0.0, 2.5]]), True) == 2.5 and viewer.fc_vmax(np.array([[3.0]]), False) == 1.0


# ---------------------------------------------------------------- GUI
def _rest_tab(tmp_path):
    root, tab, app = _build(tmp_path, DerivedAPI)
    v = tab.fmri_vars
    _select(root, v, "Resting state")
    return root, tab, app, v, v["rest"]


def _inside(w, group):
    while w is not None:
        if w is group:
            return True
        w = w.master
    return False


@gui
def test_gui_groups_and_enabling(tmp_path):
    root, tab, app, v, rw = _rest_tab(tmp_path)
    try:
        rb, rv = v["rest_vars"]
        for w, g in ((rw["band_low"], "alff_group"), (rw["band_high"], "alff_group"),
                     (rw["reho_box"], "reho_group")):
            assert _inside(w, rw[g])
        assert not _inside(rw["band_low"], rw["reho_group"]) and not _inside(rw["reho_box"], rw["alff_group"])
        # ALFF/fALFF on by default: band enabled; ReHo off: neighbours disabled
        assert str(rw["band_low"].cget("state")) == "normal"
        assert str(rw["reho_box"].cget("state")) == "disabled"
        rb["reho"].set(True)
        root.update()
        assert str(rw["reho_box"].cget("state")) == "readonly"
        rb["alff"].set(False)
        rb["falff"].set(False)
        root.update()
        assert str(rw["band_low"].cget("state")) == "disabled" and str(rw["band_high"].cget("state")) == "disabled"
        for g in ("alff_group", "reho_group", "fc_strength_group", "seed_group", "fc_group"):
            assert rw[g].grid_info()["sticky"] == "ew"
    finally:
        root.destroy()


@gui
def test_gui_seed_controls_follow_checks(tmp_path):
    root, tab, app, v, rw = _rest_tab(tmp_path)
    try:
        rb, rv = v["rest_vars"]
        for k in ("seed_combo", "seed_layer_box", "seed_label_box"):
            assert str(rw[k].cget("state")) == "disabled"
        rb["seed"].set(True)
        root.update()
        assert str(rw["seed_combo"].cget("state")) == "readonly"
        assert str(rw["seed_layer_box"].cget("state")) == "disabled"  # crosshair voxel: no label controls
        rv["seed"].set(viewer.SEED_LABEL)
        root.update()
        assert str(rw["seed_layer_box"].cget("state")) == "readonly"
        assert str(rw["seed_label_box"].cget("state")) == "normal"
        rb["seed"].set(False)
        root.update()
        assert all(str(rw[k].cget("state")) == "disabled" for k in ("seed_combo", "seed_layer_box", "seed_label_box"))
        assert str(rw["fc_layer_box"].cget("state")) == "disabled" and str(rw["fc_plot"].cget("state")) == "disabled"
        rb["fcm"].set(True)
        root.update()
        assert str(rw["fc_layer_box"].cget("state")) == "readonly" and str(rw["fc_plot"].cget("state")) == "normal"
    finally:
        root.destroy()


@gui
def test_gui_restrict_label_follows_mask_and_default_on(tmp_path):
    root, tab, app, v, rw = _rest_tab(tmp_path)
    try:
        rb, rv = v["rest_vars"]
        assert rb["mask"].get() is True
        assert v["restrict_text"].get() == "restrict to mask: auto (intensity)"
        assert rw["restrict_tip"] == "use the Mask chosen at the top; off = every voxel of the volume"
        ctl = tab.fmri_controller
        lid = _seg(ctl, "atlas")
        v["mask_box"].configure(values=tuple(ctl.mask_choices()))
        v["mask_box"].set("atlas")
        v["mask_box"].event_generate("<<ComboboxSelected>>")
        root.update()
        assert v["restrict_text"].get() == "restrict to mask: atlas"
    finally:
        root.destroy()


@gui
def test_gui_results_table_and_fc_window(tmp_path):
    root, tab, app, v, rw = _rest_tab(tmp_path)
    try:
        ctl = tab.fmri_controller
        ctl.tr = 2.0
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        ctl.run_preprocess({"discard": 2, "detrend": 1})
        ctl.wait()
        lid = _seg(ctl)
        ctl.run_rest({"metrics": ["alff", "reho"], "fc_matrix": True, "fc_layer": lid})
        ctl.wait()
        root.update()
        rows = rw["result_rows"]
        assert list(rows) == ["alff", "reho"] and rows["alff"]["show"].get() is True
        assert rows["reho"]["show"].get() is False
        rows["reho"]["name"].event_generate("<Button-1>")
        root.update()
        assert rows["reho"]["show"].get() is True and rows["alff"]["show"].get() is False
        rows["alff"]["show"].set(True)
        ctl.rest_set("alff", show=True)
        root.update()
        assert rows["alff"]["show"].get() is True
        rb, rv = v["rest_vars"]
        rv["fclayer"].set("atlas")
        rb["fcm"].set(True)
        rw["plot_fc_matrix"]()
        root.update()
        win = rw["fc_window"]
        assert win.title() == "FC matrix"
        first = win
        rw["plot_fc_matrix"]()
        assert rw["fc_window"] is first  # one instance, refreshed
        texts = [w.cget("text") for w in win.fc_save_buttons]
        assert sorted(texts) == ["Save", "Save CSV"]
        assert [w.cget("text") for w in sorted(win.fc_save_buttons, key=lambda w: w.grid_info()["column"])] == [
            "Save", "Save CSV"]
    finally:
        root.destroy()
