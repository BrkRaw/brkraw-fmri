"""QC sub-tab: tSNR line and histogram, QC maps table, layers (QC tSNR, QC mean, QC SD)."""
import os

import numpy as np
import pytest

from test_fmri_tab_layout import _build, _select
from test_viewer_hook import AFFINE, SHAPE, DerivedAPI, derived_ctl
from brkraw_fmri import viewer

gui = pytest.mark.skipif(os.environ.get("BRKRAW_VIEWER_SMOKE") != "1", reason="needs BRKRAW_VIEWER_SMOKE=1")


def _names(ctl):
    return {v[0]: v[1] for v in ctl.app.viewer_api.layers.overlays.values()}


def _qc(ctl):
    ctl.run_qc({})
    ctl.wait()


def test_qc_shows_tsnr_nan_outside_mask_and_keeps_other_layers(tmp_path):
    ctl = derived_ctl(tmp_path)
    ctl.layers.add_overlay(np.ones(SHAPE[:3]), AFFINE, name="GLM test", kind="image")
    _qc(ctl)
    names = _names(ctl)
    assert set(names) == {"GLM test", "QC tSNR"}
    assert ctl.qc_visible == "tsnr" and ctl.qc_keys() == ["tsnr", "mean", "std"]
    mask = ctl.qc_result["mask"]
    vol = names["QC tSNR"]
    assert np.isnan(vol[~mask]).all() and np.isfinite(vol[mask]).all()
    _qc(ctl)  # replaces only the QC layers
    assert set(_names(ctl)) == {"GLM test", "QC tSNR"}


def test_qc_line_matches_summary_and_click_switches_map(tmp_path):
    ctl = derived_ctl(tmp_path)
    _qc(ctl)
    s = ctl.qc_result["summary"]
    line = ctl.qc_tsnr_line()
    assert line.startswith("tSNR (inside ") and "5th-95th percentile" in line
    assert "mean %.4g" % s["tsnr_mean"] in line and "median %.4g" % s["tsnr_median"] in line
    ctl.qc_select("mean")
    assert set(_names(ctl)) == {"QC mean"} and ctl.qc_visible == "mean"
    ctl.qc_select("std")
    assert set(_names(ctl)) == {"QC SD"}


def test_qc_user_mask_is_nan_outside(tmp_path):
    ctl = derived_ctl(tmp_path)
    seg = np.zeros(SHAPE[:3], dtype=int)
    seg[2:4, 2:4, 1:3] = 1
    ctl.layers.add_overlay(seg, AFFINE, name="seg", kind="label")
    ctl.set_mask("seg", 1)
    _qc(ctl)
    vol = _names(ctl)["QC tSNR"]
    assert np.isfinite(vol).sum() == 8 and viewer is not None


@gui
def test_gui_qc_table_and_histogram(tmp_path):
    root, tab, app = _build(tmp_path, DerivedAPI)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        v["tr_var"].set("2.0")
        _select(root, v, "QC")
        rw = v["rest"]
        ctl.tr = 2.0
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        ctl.run_qc({})
        ctl.wait()
        root.update()
        rows = rw["qc_rows"]
        assert list(rows) == ["tsnr", "mean", "std"]
        assert rows["tsnr"]["show"].get() and not rows["mean"]["show"].get()
        assert rw["qc_line"].get().startswith("tSNR (inside ")
        assert len(rw["qc_hist"].find_all()) > 5
        rows["mean"]["name"].event_generate("<Button-1>")
        root.update()
        assert rows["mean"]["show"].get() and not rows["tsnr"]["show"].get()
        assert set(v_[0] for v_ in app.viewer_api.layers.overlays.values()) == {"QC mean"}
    finally:
        root.destroy()
