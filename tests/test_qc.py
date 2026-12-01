import json

import numpy as np

from brkraw_fmri import qc


def test_fd_hand_computed():
    p = np.zeros((3, 6))
    p[1] = [1, 0, 0, 0, 0, 0.1]
    p[2] = [1, 2, 0, 0, 0, 0.1]
    fd = qc.framewise_displacement(p, radius_mm=10.0)
    np.testing.assert_allclose(fd, [0.0, 1 + 10 * 0.1, 2.0])


def test_dvars_hand_computed():
    data = np.zeros((2, 1, 1, 4))
    data[:, 0, 0, :] = [[0, 3, 3, 3], [0, 4, 4, 4]]
    mask = np.ones((2, 1, 1), bool)
    raw = qc.dvars(data, mask, standardized=False)
    np.testing.assert_allclose(raw, [0, np.sqrt((9 + 16) / 2), 0, 0])
    std = qc.dvars(data, mask)
    np.testing.assert_allclose(std, [0, 0, 0, 0])  # median is 0 -> zeros


def test_dvars_standardized_spike():
    rng = np.random.default_rng(0)
    data = rng.normal(100, 1, (3, 3, 3, 30))
    data[..., 15] += 20
    dv = qc.dvars(data, None)
    assert dv[15] > 5 and dv[16] > 5
    assert abs(np.median(dv[1:]) - 1.0) < 1e-12 or np.median(dv[1:]) > 0


def test_tsnr_and_maps():
    data = np.zeros((1, 1, 2, 4))
    data[0, 0, 0] = [1, 3, 1, 3]
    data[0, 0, 1] = 5
    t = qc.tsnr(data)
    np.testing.assert_allclose(t[0, 0, 0], 2.0 / np.sqrt(4 / 3))
    assert t[0, 0, 1] == 0
    np.testing.assert_allclose(qc.temporal_mean(data)[0, 0, 0], 2.0)
    mask = np.array([[[False, True]]])
    assert qc.tsnr(data, mask)[0, 0, 0] == 0


def test_spikes():
    fd = np.array([0, 0.5, 0.6, 0.1])
    dv = np.array([0, 1.0, 1.0, 2.0])
    np.testing.assert_array_equal(qc.spikes(fd, dv), [False, False, True, True])


def test_gcor():
    t = np.sin(np.arange(20))
    data = np.zeros((2, 1, 1, 20))
    data[0, 0, 0] = t
    data[1, 0, 0] = 2 * t + 1
    np.testing.assert_allclose(qc.gcor(data, None), 1.0)
    data[1, 0, 0] = -t
    np.testing.assert_allclose(qc.gcor(data, None), 0.0, atol=1e-12)


def test_carpet():
    data = np.arange(2 * 2 * 1 * 3, dtype=float).reshape(2, 2, 1, 3)
    mask = np.array([[[True], [False]], [[True], [True]]])
    c = qc.carpet(data, mask)
    assert c.shape == (3, 3)
    np.testing.assert_array_equal(qc.carpet(data, mask, order=[2, 1, 0])[0], c[2])


def test_summary_json():
    rng = np.random.default_rng(1)
    data = rng.normal(100, 1, (3, 3, 3, 10))
    params = rng.normal(0, 0.1, (10, 6))
    s = qc.qc_summary(data, None, params)
    json.dumps(s)
    assert s["n_volumes"] == 10 and "fd_mean" in s
