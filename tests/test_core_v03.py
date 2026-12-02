"""Tests for the v0.3 core: progress/cancel, image epoch average, GLM model and maps, calculate."""
import threading

import numpy as np
import pytest

from brkraw_fmri import Cancelled, epochs, glm, metrics, motion, preprocess


def _data(shape=(6, 6, 4), nt=40, seed=0):
    rng = np.random.default_rng(seed)
    return 100.0 + rng.normal(size=shape + (nt,))


def _cancelled():
    ev = threading.Event()
    ev.set()
    return ev


def test_cancelled_is_runtime_error():
    assert issubclass(Cancelled, RuntimeError)


def test_pipeline_progress_and_cancel():
    d = _data()
    calls = []
    out, rec = preprocess.run_pipeline(
        d, 1.0, [{"name": "detrend", "order": 1}, {"name": "highpass", "cutoff_hz": 0.02}],
        voxel_size=(1, 1, 1), progress=lambda s, f: calls.append((s, f)))
    assert out.shape == d.shape and [r["name"] for r in rec] == ["detrend", "highpass"]
    assert {c[0] for c in calls} >= {"detrend", "highpass"}
    assert all(0.0 <= f <= 1.0 for _, f in calls)
    with pytest.raises(Cancelled):
        preprocess.run_pipeline(d, 1.0, [{"name": "detrend"}], voxel_size=(1, 1, 1),
                                cancel=_cancelled())


def test_pipeline_motion_step_feeds_regress():
    d = _data(shape=(8, 8, 6), nt=4)
    out, rec = preprocess.run_pipeline(
        d, 1.0, [{"name": "motion", "reference": "first"}, {"name": "regress", "motion": 6}],
        voxel_size=(1, 1, 1))
    assert out.shape == d.shape
    assert np.asarray(rec[0]["params"]).shape == (4, 6)


def test_realign_progress_per_volume_and_cancel():
    d = _data(shape=(8, 8, 6), nt=3)
    calls = []
    motion.realign(d, voxel_size=(1, 1, 1), progress=lambda s, f: calls.append(f))
    assert len(calls) >= 3
    with pytest.raises(Cancelled):
        motion.realign(d, voxel_size=(1, 1, 1), cancel=_cancelled())


def test_image_epoch_average():
    nt, tr = 60, 2.0
    d = np.zeros((2, 2, 1, nt))
    d += 10.0
    onsets = [20.0, 60.0, 100.0, 1000.0]
    for o in onsets[:3]:
        d[..., int(o / tr)] = 20.0
    r = epochs.image_epoch_average(d, onsets, tr, pre=4.0, post=6.0)
    assert r["data"].shape == (2, 2, 1, 6)
    assert r["time"][0] == -4.0 and r["time"][-1] == 6.0 and len(r["time"]) == 6
    assert r["n_events"] == 3 and r["n_skipped"] == 1
    assert np.allclose(r["data"][..., 2], 20.0)
    p = epochs.image_epoch_average(d, onsets, tr, pre=4.0, post=6.0, percent=True)
    assert np.allclose(p["data"][..., 2], 100.0)
    with pytest.raises(ValueError):
        epochs.image_epoch_average(d, onsets, tr, pre=0.0, post=6.0, percent=True)
    with pytest.raises(Cancelled):
        epochs.image_epoch_average(d, onsets, tr, pre=4.0, post=6.0, cancel=_cancelled())
    calls = []
    epochs.image_epoch_average(d, onsets, tr, pre=4.0, post=6.0, progress=lambda s, f: calls.append(f))
    assert calls


def test_single_block_events():
    ev = epochs.single_block_events(10.0, 20.0)
    assert ev == [{"onset": 10.0, "duration": 20.0, "trial_type": "event"}]


def test_hrf_peak_moves_and_describe():
    t, h = glm.hrf(1.0)
    assert abs(h.sum() - 1.0) < 1e-12
    assert np.allclose(h, glm.spm_hrf(1.0))
    t2, h2 = glm.hrf(1.0, peak=9.0)
    assert t2[np.argmax(h2)] > t[np.argmax(h)] + 1.0
    assert glm.describe_hrf() == "double-gamma HRF: peak 6 s, undershoot 16 s, ratio 1/6 (SPM canonical)"
    assert glm.describe_hrf(peak=8).endswith("(custom)")
    assert "peak 8 s" in glm.describe_hrf(peak=8)


def test_design_matrix_hrf_params_and_none():
    ft = np.arange(100) * 1.0
    ev = [(10.0, 10.0, "a")]
    X1, _ = glm.design_matrix(ft, ev)
    X2, _ = glm.design_matrix(ft, ev, hrf_params={"peak": 9.0})
    assert np.argmax(X2[:, 0]) > np.argmax(X1[:, 0])
    X3, n3 = glm.design_matrix(ft, ev, hrf_model="none", drift_cutoff=0)
    assert set(np.unique(X3[:, 0])) == {0.0, 1.0}
    assert X3[10:20, 0].all()
    Xd, nd = glm.design_matrix(ft, ev, derivatives=("time",), hrf_params={"peak": 7.0})
    assert nd[:2] == ["a", "a_derivative"]


def test_describe_model():
    ft = np.arange(200) * 1.0
    X, names = glm.design_matrix(ft, [(10.0, 10.0, "a")], derivatives=("time",),
                                 confounds=np.random.default_rng(0).normal(size=(200, 1)),
                                 confound_names=["m1"])
    lines = glm.describe_model(names, hrf_params=None, hrf_model="spm", drift_cutoff=1 / 128.0,
                               ar1=True, derivatives=("time",), confound_names=["m1"])
    text = "\n".join(lines)
    assert "a: condition convolved with HRF" in text
    assert "a_derivative: derivative" in text
    assert "m1: confound" in text and "drift1: drift cosine" in text
    assert "constant: constant" in text and "128 s" in text
    assert "AR(1) prewhitening: on" in text and "SPM canonical" in text


def _fit(ar1=False):
    n, tr = 120, 1.0
    ft = np.arange(n) * tr
    X, names = glm.design_matrix(ft, [(10.0, 10.0, "a"), (60.0, 10.0, "a")])
    rng = np.random.default_rng(1)
    data = rng.normal(size=(3, 3, 2, n))
    data[0, 0, 0] += 3 * X[:, 0]
    mask = np.ones((3, 3, 2), dtype=bool)
    res = glm.fit_glm_4d(data, mask, X, ar1=ar1, names=names)
    return data, mask, X, names, res


def test_fit_progress_cancel():
    calls = []
    n = 60
    X = np.column_stack([np.sin(np.arange(n)), np.ones(n)])
    glm.fit_glm(np.random.default_rng(0).normal(size=(n, 4)), X, progress=lambda s, f: calls.append(f))
    assert calls
    with pytest.raises(Cancelled):
        glm.fit_glm(np.ones((n, 2)), X, cancel=_cancelled())


@pytest.mark.parametrize("ar1", [False, True])
def test_fitted_and_condition_fit(ar1):
    data, mask, X, names, res = _fit(ar1)
    assert res.X is not None and res.names == names
    f0 = glm.fitted(res, voxel=0)
    assert np.allclose(f0, X @ res.beta[:, 0])
    ts = data[0, 0, 0]
    assert glm.fitted(res, ts=ts).shape == (X.shape[0],)
    if not ar1:
        assert np.allclose(glm.fitted(res, ts=ts), f0)
    c = glm.condition_fit(res, "a", voxel=0)
    assert np.allclose(c, X[:, 0] * res.beta[0, 0])
    with pytest.raises(ValueError):
        glm.condition_fit(res, "zzz", voxel=0)


def test_result_maps_keys():
    data, mask, X, names, res = _fit()
    c = np.zeros(len(names))
    c[0] = 1
    F = np.zeros((1, len(names)))
    F[0, 0] = 1
    F2 = np.zeros((2, len(names)))
    F2[0, 0] = 1
    F2[1, -1] = 1
    maps = glm.result_maps(res, mask, {"a": c, "f": F2})
    for k in ("beta", "se", "t", "z", "p", "-log10p"):
        assert f"a:{k}" in maps
    for k in ("F", "z", "p", "-log10p"):
        assert f"f:{k}" in maps
    assert "model:r2" in maps and "model:residual_sd" in maps
    assert maps["a:t"].shape == mask.shape
    assert maps["model:r2"][0, 0, 0] > maps["model:r2"][2, 2, 1]
    assert maps["a:-log10p"][0, 0, 0] > 3
    assert glm.MAP_KINDS[0] == "beta" and "-log10p" in glm.MAP_KINDS


def test_calculate_keys_progress_cancel():
    d = _data()
    mask = np.ones(d.shape[:3], dtype=bool)
    calls = []
    out = metrics.calculate(d, 2.0, mask, seed_ts=d[0, 0, 0], progress=lambda s, f: calls.append(s))
    assert set(out) == {"alff", "falff", "reho", "fc_strength", "seed_fc"}
    assert out["alff"].shape == mask.shape and calls
    out2 = metrics.calculate(d, 2.0, mask, which=("alff",))
    assert set(out2) == {"alff"}
    with pytest.raises(Cancelled):
        metrics.calculate(d, 2.0, mask, cancel=_cancelled())


def test_describe_hrf_tolerance_and_block_model_text():
    assert glm.describe_hrf(ratio=0.1667).endswith("(SPM canonical)")
    assert glm.describe_hrf(ratio=0.17).endswith("(custom)")
    assert glm.describe_hrf(undershoot=15).endswith("(custom)")
    lines = glm.describe_model(["a", "drift1", "constant"], hrf_model="none")
    assert lines[0] == "block regressor (boxcar), no HRF convolution"


def test_default_condition_name_is_event():
    from brkraw_fmri import epochs, viewer
    assert epochs.single_block_events(0.0, 5.0)[0]["trial_type"] == "event"
    assert viewer.FmriController.block_name if hasattr(viewer.FmriController, "block_name") else True
    assert viewer.HRF_BLOCK.startswith("block")  # the block averaging/regressor wording is unchanged
