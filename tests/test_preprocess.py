import numpy as np
import pytest

from brkraw_fmri import preprocess as pp


def _data(t=100, shape=(4, 4, 3), seed=0):
    rng = np.random.default_rng(seed)
    return 100 + rng.normal(size=shape + (t,))


def test_discard():
    d = _data()
    out = pp.discard_volumes(d, 5)
    assert out.shape[-1] == 95 and np.array_equal(out, d[..., 5:])
    with pytest.raises(ValueError):
        pp.discard_volumes(d, 100)


def test_detrend_removes_linear_keeps_mean():
    t = np.arange(100)
    d = _data() + 0.5 * t
    out = pp.detrend(d, 1)
    x = np.linspace(-1, 1, 100)
    assert abs(np.corrcoef(out[0, 0, 0], x)[0, 1]) < 1e-9
    assert abs(out.mean() - d.mean()) < 1e-6


def test_detrend_mask_leaves_outside():
    d = _data() + np.arange(100)
    m = np.zeros(d.shape[:3], bool)
    m[1, 1, 1] = True
    out = pp.detrend(d, 1, m)
    assert np.array_equal(out[0, 0, 0], d[0, 0, 0])
    assert not np.allclose(out[1, 1, 1], d[1, 1, 1])


def test_regress_nuisance():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(100, 2))
    d = _data() + 3 * c[:, 0]
    out = pp.regress_nuisance(d, c)
    flat = out.reshape(-1, 100)
    assert np.abs(flat @ (c - c.mean(0))).max() < 1e-6
    with pytest.raises(ValueError):
        pp.regress_nuisance(d, c[:50])


def test_motion_confounds():
    p = np.random.default_rng(2).normal(size=(20, 6))
    assert pp.motion_confounds(p, 6).shape == (20, 6)
    c12 = pp.motion_confounds(p, 12)
    assert c12.shape == (20, 12) and np.all(c12[0, 6:] == 0)
    assert np.allclose(c12[1, 6:], p[1] - p[0])
    c24 = pp.motion_confounds(p, 24)
    assert c24.shape == (20, 24) and np.allclose(c24[:, 12:], c12 ** 2)
    with pytest.raises(ValueError):
        pp.motion_confounds(p, 7)


def test_bandpass_keeps_inband_removes_outband():
    tr = 1.0
    t = np.arange(200) * tr
    d = np.zeros((2, 2, 2, 200)) + 10
    d += np.sin(2 * np.pi * 0.05 * t) + np.sin(2 * np.pi * 0.3 * t)
    out = pp.bandpass(d, tr, 0.01, 0.1)
    expect = 10 + np.sin(2 * np.pi * 0.05 * t)
    assert np.allclose(out[0, 0, 0], expect, atol=1e-8)


def test_smooth_preserves_mean_and_widens():
    d = np.zeros((15, 15, 15, 2))
    d[7, 7, 7, :] = 1.0
    out = pp.smooth(d, 4.0, (1.0, 1.0, 1.0))
    assert abs(out[..., 0].sum() - 1.0) < 1e-9
    assert out[7, 7, 7, 0] < 1.0 and out[8, 7, 7, 0] > 0
    # FWHM check: half max at ~ 2 voxels along x
    prof = out[:, 7, 7, 0]
    assert prof[9] < prof[7] * 0.7 and prof[5] == pytest.approx(prof[9])
    assert np.array_equal(pp.smooth(d, 0, (1, 1, 1)), d)


def test_smooth_voxel_size_anisotropic():
    d = np.zeros((15, 15, 15))
    d[7, 7, 7] = 1.0
    out = pp.smooth(d, 4.0, (1.0, 4.0, 1.0))
    # large voxel along y -> sigma < 1 voxel there: less spread than x
    assert out[7, 8, 7] < out[8, 7, 7]


def test_intensity_mask_and_mask_mean():
    d = np.zeros((6, 6, 2, 10))
    d[1:5, 1:5, :, :] = 100.0
    m = pp.intensity_mask(d)
    assert m.sum() == 4 * 4 * 2 and m.dtype == bool
    assert pp.intensity_mask(d, 50.0).sum() == m.sum()
    assert np.allclose(pp.mask_mean(d, m), 100.0)
    assert pp.mask_mean(d, None).shape == (10,)


def test_run_pipeline_order_and_record():
    d = _data(t=60) + np.arange(60) * 0.3
    mot = np.random.default_rng(3).normal(size=(60, 6)) * 0.01
    mask = np.ones(d.shape[:3], bool)
    steps = [{"name": "discard", "n": 4}, {"name": "detrend", "order": 1},
             {"name": "regress", "motion": 6, "global": True},
             {"name": "bandpass"}, {"name": "smooth", "fwhm_mm": 1.0}]
    out, rec = pp.run_pipeline(d, 2.0, steps, voxel_size=(1, 1, 1), mask=mask, motion=mot)
    assert out.shape[-1] == 56
    assert [r["name"] for r in rec] == ["discard", "detrend", "regress", "bandpass", "smooth"]
    with pytest.raises(ValueError):
        pp.run_pipeline(d, 2.0, [{"name": "bogus"}], voxel_size=(1, 1, 1))
    with pytest.raises(ValueError):
        pp.run_pipeline(d, 2.0, [{"name": "regress", "motion": 6}], voxel_size=(1, 1, 1))


def _prog_run(steps, split=None):
    got = []
    mot = np.zeros((20, 6))

    def sink(label, frac):
        got.append((label, frac))

    d = _data(t=20)
    kw = dict(voxel_size=(1, 1, 1), motion=mot)
    if split is None:
        pp.run_pipeline(d, 2.0, steps, progress=sink, **kw)
    else:
        cur, _ = pp.run_pipeline(d, 2.0, steps[:split], progress=sink, full_steps=steps, **kw)
        pp.run_pipeline(cur, 2.0, steps[split:], progress=sink, full_steps=steps, start=split, **kw)
    return got


def test_progress_weighted_and_split(monkeypatch):
    import brkraw_fmri.motion as motion_mod

    def fake_realign(cur, *, voxel_size, reference, mask, progress, cancel):
        n = cur.shape[3]
        for k in range(n + 1):
            progress("realign", k / n)
        return cur, np.zeros((n, 6))

    monkeypatch.setattr(motion_mod, "realign", fake_realign)
    steps = [{"name": "discard", "n": 2}, {"name": "motion"}, {"name": "detrend", "order": 1},
             {"name": "smooth", "fwhm_mm": 1.0}]
    full = _prog_run(steps)
    fr = [f for _, f in full]
    assert fr == sorted(fr) and fr[-1] == 1.0
    total = 20.0 + 3.0
    start = 1.0 / total
    n = 18
    k = [i for i, (lab, _) in enumerate(full) if lab == "motion"]
    assert abs(full[k[1 + n // 2]][1] - (start + 20.0 / total * (n // 2) / n)) < 0.01
    assert _prog_run(steps, split=2) == full
