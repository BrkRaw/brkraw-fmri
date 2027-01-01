"""Curves belong to the chosen image: data, time and events never mix between Raw, Motion corrected,
Preprocessed (with discarded volumes) and Averaged."""
import itertools

import numpy as np
import pytest

from brkraw_fmri import epochs, viewer
from test_viewer_hook import AFFINE, SHAPE, TR, derived_ctl

KINDS = ("Raw", "Motion corrected", "Preprocessed", "Averaged")
DISCARD = 4
RECT = (3, 5, 3, 5)
OPTS = {"pre": 4.0, "post": 20.0}


class Rois:
    """A viewer's ROIs; its own timecourse answers for the image shown (here: always junk)."""

    def __init__(self, geometry=RECT):
        self.geometry = geometry

    def list(self):
        roi = {"id": "R1", "shape": "rect", "axis": 2, "index": 2}
        if self.geometry is not None:
            roi["geometry"] = self.geometry
        return [roi]

    def timecourse(self, rid, wait=False, timeout=None):
        return {"mean": [-999.0] * SHAPE[3]}


class Recorder:
    def __init__(self):
        self.calls, self.closed = [], []

    def show(self, title, x, entries, *, markers=None, window="extension"):
        self.calls.append({"title": title, "x": list(x), "entries": entries, "markers": markers or [],
                           "window": window})

    def close(self, key):
        self.closed.append(key)


def _setup(tmp_path, monkeypatch):
    pytest.importorskip("brkraw_viewer.core.roi")
    from brkraw.core import config as bconfig

    monkeypatch.setattr(bconfig, "cache_dir", lambda root_=None: tmp_path / "cache")
    ctl = derived_ctl(tmp_path)
    ctl.app.viewer_api.rois = Rois()
    ctl.app.viewer_api.plots = Recorder()
    ctl.run_preprocess({"discard": DISCARD, "motion": True, "detrend": 1, "normalise": "percent"})
    ctl.wait()
    assert ctl.preprocessed is not None and ctl.motion_corrected is not None, ctl.status
    ctl.run_average(OPTS)
    ctl.wait()
    assert ctl.averaged is not None, ctl.status
    seg = np.zeros(SHAPE[:3], dtype=int)
    seg[4, 3:5, 2] = 1
    lid = ctl.layers.add_overlay(seg, AFFINE, name="seg", kind="label")
    ctl.set_labels("seg")
    clusters = np.zeros(SHAPE[:3], dtype=int)
    clusters[3:5, 4, 2] = 1
    return ctl, lid, seg, clusters


def _expected(ctl, kind):
    """(data, seconds the onsets move earlier) of one image, from the arrays the controller holds."""
    if kind == "Raw":
        return ctl.raw_image()[0], 0.0
    if kind == "Motion corrected":
        return ctl.motion_corrected, DISCARD * TR
    if kind == "Preprocessed":
        return ctl.preprocessed, DISCARD * TR
    return np.asarray(ctl.averaged["data"]), None


@pytest.mark.parametrize("first,second", list(itertools.permutations(KINDS, 2)))
def test_curves_of_every_ordered_pair(tmp_path, monkeypatch, first, second):
    ctl, _lid, seg, clusters = _setup(tmp_path, monkeypatch)
    ctl.select_data(first)
    ctl.select_data(second)
    data, shift = _expected(ctl, second)
    regions = {"crosshair": np.asarray(data[4, 4, 2]),
               "roi": np.nanmean(data[3:6, 3:6, 2].reshape(9, -1), axis=0),
               "label": np.nanmean(data[seg == 1], axis=0)}
    for source, want in regions.items():
        ts, _ = ctl.timeseries(source)
        assert np.allclose(ts, want), source
    peri = second != "Averaged"
    if peri:
        onsets = [20.0 + 40.0 * i - shift for i in range(5)]
        for source, want in regions.items():
            got = ctl.compute_average(dict(OPTS, source=source))["stim"]
            ref = epochs.epoch_average(want, onsets, TR, **OPTS)
            assert np.allclose(got["mean"], ref["mean"]), source
    else:
        with pytest.raises(ValueError, match="cannot be averaged again"):
            ctl.compute_average(OPTS)
        with pytest.raises(ValueError, match="cannot be averaged again"):
            ctl.compute_window(dict(OPTS, source="crosshair"))
    # the time plot of a GLM on the second image, with a cluster curve
    contrast = "stim" if peri else "event"
    ctl.run_glm({"contrasts": [{"name": contrast, "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_maps, ctl.status
    ctl.cluster_labels = clusters
    ts, _ = ctl.glm_series("cluster", 1)
    assert np.allclose(ts, np.nanmean(data[clusters == 1], axis=0))
    ctl.select_data(first)  # another image shown: the plot still belongs to the GLM's image
    assert ctl.show_time_plot("cluster", 1) is True
    call = ctl.app.viewer_api.plots.calls[-1]
    assert call["title"].endswith("[%s]" % second)
    assert np.allclose(call["entries"][0]["mean"], ts)
    start = -4.0 if not peri else 0.0
    assert call["x"][0] == start and len(call["x"]) == data.shape[3]
    first_band = 0.0 if not peri else 20.0 - shift
    assert call["markers"][0]["start"] == pytest.approx(first_band)


def test_time_plot_keeps_the_data_of_the_glm_after_a_new_preprocess(tmp_path, monkeypatch):
    ctl = _setup(tmp_path, monkeypatch)[0]
    ctl.set_input("glm", "Preprocessed")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    want = np.asarray(ctl.preprocessed[4, 4, 2]).copy()
    ctl.run_preprocess({"discard": 1, "detrend": 1})
    ctl.wait()
    ctl.show_time_plot("crosshair")
    call = ctl.app.viewer_api.plots.calls[-1]
    assert np.allclose(call["entries"][0]["mean"], want)
    assert call["markers"][0]["start"] == pytest.approx(20.0 - DISCARD * TR)


def test_state_after_a_choice_has_no_history(tmp_path, monkeypatch):
    ctl = _setup(tmp_path, monkeypatch)[0]
    block = ctl.glm_block_events()
    ctl.select_data("Raw")
    ctl.select_data("Averaged")
    assert ctl.shifted_events() == block and ctl.block_events == block
    ctl.select_data("Preprocessed")
    assert ctl.block_events == [] and ctl.shifted_events()[0]["onset"] == 20.0 - DISCARD * TR
    before = (ctl.data_kind, ctl.sem_shown, ctl.block_events, dict(ctl.inputs))
    ctl.inputs["glm"] = "Averaged"
    state = (ctl.data_kind, ctl.sem_shown, ctl.block_events)
    with pytest.raises(RuntimeError):
        with ctl.input_scope("glm"):
            raise RuntimeError("boom")
    with ctl.input_scope("average"):
        pass
    assert (ctl.data_kind, ctl.sem_shown, ctl.block_events) == state
    ctl.inputs.clear()
    assert (ctl.data_kind, ctl.sem_shown, ctl.block_events, ctl.inputs) == before


def test_region_mean_leaves_out_nan_voxels(tmp_path, monkeypatch):
    ctl, lid, seg, _clusters = _setup(tmp_path, monkeypatch)
    avg = np.array(ctl.averaged["data"], dtype=float)
    avg[4, 3, 2] = np.nan  # outside the mask of the average
    ctl.averaged = dict(ctl.averaged, data=avg)
    ctl.select_data("Averaged")
    ts, _ = ctl.timeseries("label")
    assert np.allclose(ts, avg[4, 4, 2])
    avg[4, 4, 2] = np.nan
    for source in ("label",):
        with pytest.raises(ValueError, match="NaN"):
            ctl.timeseries(source)


def test_roi_without_a_mask_is_an_error(tmp_path, monkeypatch):
    ctl = _setup(tmp_path, monkeypatch)[0]
    ctl.app.viewer_api.rois = Rois(geometry=None)
    for kind in KINDS:
        ctl.select_data(kind)
        with pytest.raises(ValueError, match="cannot be made into a mask"):
            ctl.timeseries("roi")


def test_late_result_of_another_image_is_dropped(tmp_path, monkeypatch):
    ctl = _setup(tmp_path, monkeypatch)[0]
    ctl.run_glm({"contrasts": [{"name": "event", "vector": "1"}]})
    ctl.app.viewer_api.events.emit("viewer_invalidated")  # another scan, before the job is delivered
    ctl.wait()
    assert not ctl.glm_maps and ctl.glm_working is None
    assert "dropped" in ctl.status and ctl.running is None


def test_change_of_view_clears_the_open_plot(tmp_path, monkeypatch):
    ctl = _setup(tmp_path, monkeypatch)[0]
    plots = ctl.app.viewer_api.plots
    ctl.select_data("Raw")
    ctl.compute_window({"source": "crosshair", "pre": 2.0, "post": 2.0})
    assert ctl.show_window() is True
    assert plots.calls[-1]["title"] == "all events window average [Raw]"
    ctl.select_data("Raw")
    assert plots.closed == []
    ctl.select_data("Preprocessed")
    assert plots.closed == [plots.calls[-1]["window"]]
