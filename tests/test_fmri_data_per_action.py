"""fMRI tab: the input data is chosen per action; GLM on Averaged sets its block; Preprocess normalise."""
import numpy as np
import pytest

from brkraw_fmri import epochs, preprocess, viewer
from test_fmri_tab_v04 import _averaged, brkraw_cache  # noqa: F401 (autouse fixture)
from test_viewer_hook import TR, derived_ctl


def _with_pp(tmp_path):
    ctl = _averaged(tmp_path)
    ctl.run_preprocess({"detrend": 1})
    ctl.wait()
    assert ctl.preprocessed is not None, ctl.status
    return ctl


def test_lists_per_action(tmp_path):
    ctl = _with_pp(tmp_path)  # Raw, Preprocessed, Averaged (preprocess dropped the average: rerun it)
    ctl.run_average({"pre": 2.0, "post": 20.0, "condition": "all", "percent": True})
    ctl.wait()
    assert ctl.averaged is not None
    assert ctl.input_options("average") == ["Raw", "Preprocessed"]
    assert ctl.input_options("glm") == ["Raw", "Preprocessed", "Averaged"]
    assert ctl.input_options("rest") == ["Preprocessed"]
    assert ctl.input_options("qc") == ["Raw", "Preprocessed"]
    with pytest.raises(ValueError):
        ctl.set_input("average", "Averaged")  # an average cannot be averaged again


def test_defaults_are_the_most_processed(tmp_path):
    ctl = _with_pp(tmp_path)
    assert ctl.input_for("average") == "Preprocessed" and ctl.input_for("rest") == "Preprocessed"
    assert ctl.input_for("glm") == "Preprocessed" and ctl.input_for("qc") == "Preprocessed"
    ctl.run_average({"pre": 2.0, "post": 20.0, "percent": True})
    ctl.wait()
    assert ctl.input_for("glm") == "Averaged" and ctl.input_for("average") == "Preprocessed"


def test_view_is_independent_of_inputs(tmp_path):
    ctl = _with_pp(tmp_path)
    ctl.set_input("glm", "Raw")
    ctl.set_input("qc", "Raw")
    assert ctl.data_kind == "Preprocessed" and ctl.input_for("glm") == "Raw"
    ctl.select_data("Preprocessed")
    ctl.select_data("Raw")  # the view changes, the chosen inputs stay
    assert ctl.input_for("glm") == "Raw" and ctl.input_for("qc") == "Raw"
    assert ctl.inputs == {"glm": "Raw", "qc": "Raw"}
    ctl.select_data("Preprocessed")
    ctl.run_qc({})
    ctl.wait()
    assert ctl.data_kind == "Preprocessed"  # running an action leaves the view alone


def test_glm_on_averaged_sets_the_block_and_back_restores_events(tmp_path):
    ctl = _averaged(tmp_path)
    paradigm = [dict(r) for r in ctl.events]
    ctl.set_input("glm", "Averaged")
    a = ctl.averaged
    assert ctl.block_events == [{"onset": a["pre"], "duration": a["duration"], "trial_type": "block"}]
    text = "\n".join(ctl.describe_glm_model({}))
    assert "GLM on: Averaged (5 events, -2..20 s)" in text and "Paradigm events are not used" in text
    ctl.run_glm({"contrasts": [{"name": "block", "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_maps, ctl.status
    assert ctl.glm_events_used == ctl.block_events and ctl.glm_kind == "Averaged"
    assert not hasattr(ctl, "avg_glm_button")
    ctl.set_input("glm", "Raw")
    assert ctl.block_events == [] and ctl.events == paradigm
    assert "GLM on: Raw" in "\n".join(ctl.describe_glm_model({}))
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert ctl.glm_events_used[0]["trial_type"] == "stim" and ctl.glm_kind == "Raw"


def test_rest_refuses_raw_only(tmp_path):
    ctl = derived_ctl(tmp_path)
    assert ctl.input_for("rest") is None
    with pytest.raises(ValueError):
        ctl.run_rest({"metrics": ["alff"]})
    assert ctl.status == viewer.REST_MSG


# ---- normalise
def _vol():
    rng = np.random.default_rng(1)
    return 50.0 + 10.0 * rng.random((3, 3, 2, 12))


def test_normalise_math():
    d = _vol()
    g = preprocess.normalise(d, "grand-mean")
    assert g.mean() == pytest.approx(100.0)
    p = preprocess.normalise(d, "percent")
    assert np.allclose(p.mean(axis=3), 0.0)
    mu = d.mean(axis=3, keepdims=True)
    assert np.allclose(p, (d - mu) / mu * 100.0)
    z = preprocess.normalise(d, "zscore")
    assert np.allclose(z.mean(axis=3), 0.0) and np.allclose(z.std(axis=3), 1.0)
    assert np.array_equal(preprocess.normalise(d, "none"), d)
    flat = np.zeros((2, 2, 1, 5))
    assert np.all(preprocess.normalise(flat, "percent") == 0) and np.all(preprocess.normalise(flat, "zscore") == 0)
    with pytest.raises(ValueError):
        preprocess.normalise(d, "bogus")


def test_normalise_step_record_and_cache_key(tmp_path):
    ctl = derived_ctl(tmp_path)
    plain = ctl.preprocess_steps({"detrend": 1})
    normed = ctl.preprocess_steps({"detrend": 1, "normalise": "percent"})
    assert normed[-1] == {"name": "normalise", "method": "percent"} and plain == normed[:-1]
    k1 = ctl._proc_key("preprocessed", {"steps": plain, "tr": TR, "mask": ctl._mask_key()})
    k2 = ctl._proc_key("preprocessed", {"steps": normed, "tr": TR, "mask": ctl._mask_key()})
    assert k1 != k2
    out, rec = preprocess.run_pipeline(_vol(), 1.0, [{"name": "normalise", "method": "percent"}],
                                       voxel_size=(1, 1, 1))
    assert rec[0]["method"] == "percent" and rec[0]["units"] == "% signal change"
    assert np.allclose(out.mean(axis=3), 0.0)
    with pytest.raises(ValueError):
        ctl.preprocess_steps({"detrend": 1, "normalise": "bogus"})


def test_model_text_and_average_on_percent_data(tmp_path):
    ctl = _averaged(tmp_path)
    ctl.run_preprocess({"detrend": 1, "normalise": "percent"})
    ctl.wait()
    assert ctl.preprocessed is not None, ctl.status
    assert ctl.data_units("Preprocessed") == "% signal change"
    assert "data: % signal change (Preprocess)" in "\n".join(ctl.describe_glm_model({}))
    ctl.run_average({"pre": 2.0, "post": 20.0, "percent": True})
    ctl.wait()
    a = ctl.averaged
    assert a is not None and a["subtract"] is True and "subtracted" in ctl.status
    ev = [float(r["onset"]) - ctl.shift_seconds() for r in ctl.events]
    want = epochs.image_epoch_average(ctl.preprocessed, ev, TR, pre=2.0, post=20.0, percent=True,
                                      subtract=True)
    assert np.allclose(a["data"], want["data"])
    # the pre-window mean of the subtracted average is ~0
    n_pre = int(round(2.0 / TR))
    assert np.allclose(np.asarray(a["data"])[..., :n_pre].mean(axis=3), 0.0, atol=1e-6)
