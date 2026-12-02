import numpy as np
import pytest

from brkraw_fmri import metrics


def test_alff_sine_and_falff():
    tr, nt = 1.0, 200
    t = np.arange(nt) * tr
    data = np.zeros((3, 3, 3, nt))
    data[1, 1, 1] = 2 * np.sin(2 * np.pi * 0.05 * t)  # 10 cycles, in band
    data[0, 0, 0] = np.sin(2 * np.pi * 0.3 * t)  # out of band
    a = metrics.alff(data, tr)
    fa = metrics.falff(data, tr)
    assert a[1, 1, 1] > 10 * a[0, 0, 0]
    assert fa[1, 1, 1] == pytest.approx(1.0, abs=1e-6)
    assert fa[0, 0, 0] < 1e-6
    mask = np.zeros((3, 3, 3), bool)
    mask[1, 1, 1] = True
    assert metrics.alff(data, tr, mask=mask)[0, 0, 0] == 0


def test_reho_identical_vs_independent():
    rng = np.random.default_rng(0)
    nt = 100
    base = rng.standard_normal(nt)
    same = np.broadcast_to(base, (5, 5, 5, nt)).copy()
    same = same * rng.uniform(1, 2, (5, 5, 5, 1)) + 10.0  # monotone: ranks unchanged
    ind = rng.standard_normal((5, 5, 5, nt))
    assert metrics.reho(same, None, 27)[2, 2, 2] == pytest.approx(1.0, abs=1e-9)
    assert metrics.reho(ind, None, 27)[2, 2, 2] < 0.2
    for nb in (7, 19):
        assert metrics.reho(same, None, nb)[2, 2, 2] == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        metrics.reho(same, None, 5)


def test_fc_strength_planted_cluster():
    rng = np.random.default_rng(1)
    nt = 150
    data = rng.standard_normal((4, 4, 2, nt))
    common = rng.standard_normal(nt)
    data[:2, :2, 0] += 3 * common
    mask = np.ones((4, 4, 2), bool)
    s = metrics.fc_strength(data, mask)
    assert s[0, 0, 0] > s[3, 3, 1] + 0.05
    st = metrics.fc_strength(data, mask, threshold=0.5)
    assert st[0, 0, 0] > 1.0
    assert st[3, 3, 1] < 0.5


def test_seed_correlation():
    rng = np.random.default_rng(2)
    nt = 100
    seed = rng.standard_normal(nt)
    data = rng.standard_normal((2, 2, 2, nt))
    data[0, 0, 0] = seed
    data[1, 0, 0] = -seed
    r = metrics.seed_correlation(data, seed, fisher=False)
    assert r[0, 0, 0] == pytest.approx(1.0)
    assert r[1, 0, 0] == pytest.approx(-1.0)
    assert metrics.seed_correlation(data, seed)[0, 0, 0] > 5


def test_roi_and_matrix():
    rng = np.random.default_rng(3)
    nt = 120
    a = rng.standard_normal(nt)
    b = rng.standard_normal(nt)
    data = np.zeros((2, 2, 2, nt))
    labels = np.zeros((2, 2, 2), int)
    labels[0, 0, 0] = 1
    labels[0, 0, 1] = 1
    labels[1, 0, 0] = 2
    labels[1, 1, 1] = 3
    data[0, 0, 0] = a
    data[0, 0, 1] = a
    data[1, 0, 0] = a + 0.01 * b
    data[1, 1, 1] = b
    ts = metrics.roi_timeseries(data, labels)
    assert sorted(ts) == [1, 2, 3]
    assert np.allclose(ts[1], a)
    m, labs = metrics.connectivity_matrix(ts, fisher=False)
    assert labs == [1, 2, 3]
    assert np.allclose(np.diag(m), 1) and np.allclose(m, m.T)
    assert m[0, 1] > 0.99 and abs(m[0, 2]) < 0.4
    mz, _ = metrics.connectivity_matrix(ts)
    assert mz[0, 1] > 3 and np.all(np.diag(mz) == 0)


def _fc_case():
    rng = np.random.default_rng(1)
    nt = 80
    a = rng.standard_normal(nt)
    data = rng.standard_normal((4, 4, 2, nt)) * 0.01 + 5.0
    labels = np.zeros((4, 4, 2), int)
    labels[0, 0, 0], labels[1, 0, 0] = 1, 2
    labels[2, 0, 0], labels[3, 0, 0] = 3, 4
    data[0, 0, 0] = 5.0 + a
    data[1, 0, 0] = 7.0 + 2.0 * a  # same signal as label 1
    data[2, 0, 0] = 5.0 - a  # anti-correlated with label 1
    data[3, 0, 0] = 9.0  # constant
    return data, labels


def test_fc_matrix_same_anti_and_constant_label():
    data, labels = _fc_case()
    r, used = metrics.fc_matrix(data, labels, None, False)
    assert used == [1, 2, 3]  # the constant label 4 is dropped
    assert r.shape == (3, 3)
    assert r[0, 1] == pytest.approx(1.0, abs=1e-9)
    assert r[0, 2] == pytest.approx(-1.0, abs=1e-9)
    assert np.allclose(np.diag(r), 1.0) and np.allclose(r, r.T)
    series, skipped = metrics.label_timeseries(data, labels, None)
    assert skipped == [(4, "constant time course")] and sorted(series) == [1, 2, 3]


def test_fc_matrix_fisher_and_mask():
    data, labels = _fc_case()
    z, used = metrics.fc_matrix(data, labels, None, True)
    assert np.isnan(np.diag(z)).all() and np.isfinite(z[0, 2])
    assert z[0, 1] > 5 and z[0, 2] < -5
    mask = np.ones(labels.shape, bool)
    mask[2, 0, 0] = False  # label 3 has no voxel inside the mask
    _r, used = metrics.fc_matrix(data, labels, mask, False)
    assert used == [1, 2]
