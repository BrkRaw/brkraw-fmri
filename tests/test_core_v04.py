import numpy as np
import pytest

from brkraw_fmri import clusters, epochs, glm, motion, qc


def test_extent_threshold_basic_and_cache():
    mask = np.ones((12, 12, 8), bool)
    a = clusters.extent_threshold(mask, 1.64, fwhm_vox=(2, 2, 2), n_sim=20, seed=1)
    b = clusters.extent_threshold(mask, 1.64, fwhm_vox=(2, 2, 2), n_sim=20, seed=1)
    assert a["k"] >= 1 and len(a["max_sizes"]) == 20
    assert a["k"] == b["k"]
    assert clusters.cluster_p(0, a["max_sizes"]) == 1.0
    assert clusters.cluster_p(10 ** 6, a["max_sizes"]) == 0.0
    assert clusters.cluster_p(a["k"], a["max_sizes"]) <= 0.05
    # smoother noise gives larger clusters
    c = clusters.extent_threshold(mask, 1.64, fwhm_vox=(4, 4, 4), n_sim=20, seed=1)
    assert c["max_sizes"].mean() > a["max_sizes"].mean()


def test_extent_threshold_one_sided_and_cancel():
    mask = np.ones((8, 8, 6), bool)
    r = clusters.extent_threshold(mask, 1.0, fwhm_vox=(1, 1, 1), two_sided=False, n_sim=5)
    assert r["n_sim"] == 5
    import threading
    ev = threading.Event()
    ev.set()
    from brkraw_fmri import Cancelled
    with pytest.raises(Cancelled):
        clusters.extent_threshold(mask, 1.0, fwhm_vox=(1, 1, 1), n_sim=3, seed=99, cancel=ev)


def test_residual_fwhm_tracks_smoothness():
    rng = np.random.default_rng(0)
    shape = (16, 16, 8)
    mask = np.ones(shape, bool)
    out = []
    for f in (0.0, 3.0):
        sig = f / np.sqrt(8 * np.log(2))
        vols = np.stack([clusters._smooth(rng.standard_normal(shape), (sig,) * 3) for _ in range(60)])
        res = vols.reshape(60, -1)
        r = glm.GLMResult(None, res, None, 50.0, None)
        out.append(glm.residual_fwhm(r, mask, shape))
    assert out[1].mean() > out[0].mean() + 1.0
    assert out[0].shape == (3,)


def test_image_epoch_average_sem():
    t = 40
    data = np.zeros((2, 2, 2, t))
    # events at frames 5, 15, 25 with different amplitudes
    for k, onset in enumerate((5, 15, 25)):
        data[..., onset] = float(k)
    res = epochs.image_epoch_average(data, [5, 15, 25], 1.0, pre=1, post=2)
    assert res["n_events"] == 3 and res["sem"].shape == res["data"].shape
    # value at onset frame (index 1): 0,1,2 -> sd 1, sem 1/sqrt(3)
    np.testing.assert_allclose(res["sem"][0, 0, 0, 1], 1 / np.sqrt(3))
    one = epochs.image_epoch_average(data, [5], 1.0, pre=1, post=2)
    assert np.isnan(one["sem"]).all()


def test_region_epoch_average_sem_across_events():
    t = 30
    rng = np.random.default_rng(2)
    data = rng.normal(0, 1, (3, 3, 2, t)) + 10
    mask = np.zeros((3, 3, 2), bool)
    mask[:2, :2, 0] = True
    onsets = [5, 12, 20]
    r = epochs.region_epoch_average(data, mask, onsets, 1.0, pre=2, post=3)
    sig = data[mask].mean(axis=0)
    eps = np.stack([sig[o - 2:o + 4] for o in onsets])
    np.testing.assert_allclose(r[1]["mean"], eps.mean(0))
    np.testing.assert_allclose(r[1]["sem"], eps.std(0, ddof=1) / np.sqrt(3))
    assert r[1]["n_events"] == 3
    labels = mask.astype(int) * 2
    assert set(epochs.region_epoch_average(data, labels, onsets, 1.0, pre=2, post=3)) == {2}
    p = epochs.region_epoch_average(data, mask, onsets, 1.0, pre=2, post=3, percent=True)
    assert abs(p[1]["mean"][:2].mean()) < 5


def test_motion_plot_data():
    p = np.zeros((4, 6))
    p[:, 3] = np.pi / 180
    pd = motion.plot_data(p)
    np.testing.assert_allclose(pd["rotations"][:, 0], 1.0)
    assert pd["translations"].shape == (4, 3) and len(pd["rotation_labels"]) == 3
    with pytest.raises(ValueError):
        motion.plot_data(np.zeros((4, 5)))


@pytest.mark.parametrize("ext", ["pdf", "png"])
def test_qc_report(tmp_path, ext):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    data = rng.normal(100, 5, (8, 8, 4, 20))
    mask = np.ones((8, 8, 4), bool)
    mot = rng.normal(0, 0.01, (20, 6))
    out = tmp_path / ("qc." + ext)
    s = qc.report(data, mask, 1.0, motion=mot, title="t", info={"scan": "s1"}, out_path=str(out))
    assert out.stat().st_size > 1000
    assert s["tsnr_mean"] > 0


def test_qc_report_no_matplotlib(monkeypatch, tmp_path):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="brkraw-fmri\\[report\\]"):
        qc.report(np.zeros((2, 2, 2, 3)), None, 1.0, out_path=str(tmp_path / "a.pdf"))
