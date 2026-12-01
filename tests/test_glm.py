"""Synthetic tests for brkraw_fmri.glm and stats."""
import math

import numpy as np

from brkraw_fmri import glm, stats


def test_hrf_sum_and_peak():
    h = glm.spm_hrf(1.0, 16)
    assert abs(h.sum() - 1.0) < 1e-12
    peak = np.argmax(h) * (1.0 / 16)
    assert 4.0 <= peak <= 6.0


def test_stats_known_values():
    assert abs(stats.t_sf(0.0, 10) - 0.5) < 1e-12
    assert abs(stats.t_sf(2.228138852, 10) - 0.025) < 1e-6
    assert abs(stats.f_sf(4.9646, 1, 10) - 0.05) < 1e-4
    assert abs(stats.norm_isf(0.025) - 1.959963985) < 1e-7
    assert abs(stats.norm_isf(0.5)) < 1e-12
    assert abs(stats.t_to_z(-2.0, 1000) + stats.t_to_z(2.0, 1000)) < 1e-9
    assert abs(stats.t_to_z(1.0, 1e6) - 1.0) < 1e-3


def _setup(n=300, tr=1.5, seed=0):
    ft = np.arange(n) * tr
    events = [(onset, 10.0, "a") for onset in range(20, int(ft[-1]) - 20, 60)]
    X, names = glm.design_matrix(ft, events)
    return ft, X, names


def test_design_names():
    ft, X, names = _setup()
    assert names[0] == "a" and names[-1] == "constant"
    assert X.shape == (len(ft), len(names))
    X2, n2 = glm.design_matrix(ft, [(10, 5, "a")], derivatives=("time", "dispersion"))
    assert n2[:3] == ["a", "a_derivative", "a_dispersion"]


def test_beta_within_3se_and_null():
    ft, X, names = _setup()
    rng = np.random.default_rng(1)
    n = 200
    true = 2.0
    Y = rng.normal(0, 1, (len(ft), n)) + 100.0
    Y[:, :100] += true * X[:, 0:1]
    res = glm.fit_glm(Y, X)
    c = np.zeros(X.shape[1]); c[0] = 1
    r = glm.t_contrast(res, c)
    err = np.abs(r["effect"][:100] - true) / r["se"][:100]
    assert (err < 3.5).mean() > 0.97
    assert np.abs(r["z"][100:]).max() < 4.0
    assert (np.abs(r["z"][100:]) < 3).mean() > 0.97
    assert abs(r["effect"][:100].mean() - true) < 0.1
    f = glm.f_contrast(res, c[None, :])
    assert np.all(f["p"] >= 0) and np.all(f["p"] <= 1)
    assert f["dof2"] == res.dof


def test_ar1_and_maps():
    ft, X, _ = _setup()
    rng = np.random.default_rng(2)
    shape = (3, 3, 2)
    e = rng.normal(0, 1, shape + (len(ft),))
    for t in range(1, len(ft)):
        e[..., t] += 0.4 * e[..., t - 1]
    data = e + 50
    mask = np.ones(shape, bool)
    res = glm.fit_glm_4d(data, mask, X, ar1=True)
    assert res.ar1_rho is not None and res.XtX_inv.shape[0] == mask.sum()
    c = np.zeros(X.shape[1]); c[0] = 1
    maps = glm.contrast_maps(res, mask, c)
    assert maps["z"].shape == shape and set(maps) >= {"beta", "t", "z", "p"}
    assert np.abs(maps["z"]).max() < 4.5
    assert abs(res.ar1_rho.mean() - 0.4) < 0.15
