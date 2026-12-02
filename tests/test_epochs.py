import numpy as np
import pytest

from brkraw_fmri.epochs import block_average, condition_averages, epoch_average

TR = 1.0


def _series(onsets, shape, n=60, offset=5.0):
    ts = np.full(n, offset)
    for o in onsets:
        ts[o : o + len(shape)] += shape
    return ts


def test_epoch_known_response():
    shape = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    ts = _series([10, 30], shape)
    r = epoch_average(ts, [10.0, 30.0], TR, pre=2, post=4)
    assert list(r["time"]) == [-2, -1, 0, 1, 2, 3, 4]
    np.testing.assert_allclose(r["mean"], [0, 0, 1, 2, 3, 2, 1])
    np.testing.assert_allclose(r["sem"], 0, atol=1e-12)
    assert r["epochs"].shape == (2, 7)


def test_sem_and_drop_out_of_range():
    ts = np.zeros(20)
    ts[5] = 1.0
    ts[12] = 3.0
    r = epoch_average(ts, [5, 12, 19], TR, pre=1, post=2, baseline=None)
    assert r["epochs"].shape[0] == 2
    assert r["mean"][1] == pytest.approx(2.0)
    assert r["sem"][1] == pytest.approx(1.0)


def test_baseline_none_and_multichannel():
    ts = np.stack([np.arange(30.0), 2 * np.arange(30.0)], axis=1)
    r = epoch_average(ts, [10], TR, pre=2, post=2, baseline=(-2.0, -1.0))
    assert r["mean"].shape == (5, 2)
    np.testing.assert_allclose(r["mean"][:, 0], [-0.5, 0.5, 1.5, 2.5, 3.5])
    assert np.isnan(r["sem"]).all()


def test_block_average():
    ts = np.zeros(50)
    ts[10:15] = 4.0
    r = block_average(ts, [10], TR, block_duration=4, recovery=3, pre=2, baseline=(None, -1.0))
    assert len(r["time"]) == 10
    np.testing.assert_allclose(r["mean"], [0, 0, 4, 4, 4, 4, 4, 0, 0, 0])


def test_condition_averages():
    ts = np.zeros(40)
    ts[5:7] = 1.0
    ts[20:22] = 5.0
    events = [
        {"onset": 5.0, "duration": 2.0, "trial_type": "a"},
        {"onset": 20.0, "duration": 2.0, "trial_type": "b"},
    ]
    out = condition_averages(ts, events, TR, pre=1, post=2)
    assert set(out) == {"a", "b"}
    np.testing.assert_allclose(out["a"]["mean"], [0, 1, 1, 0])
    np.testing.assert_allclose(out["b"]["mean"], [0, 5, 5, 0])


def test_bad_args():
    with pytest.raises(ValueError):
        epoch_average(np.zeros(10), [3], 0.0, pre=1, post=1)


def test_window_average_variable_durations():
    from brkraw_fmri.epochs import window_average

    ts = np.zeros(60)
    ts[10:14] = 2.0   # event 1: onset 10 s, duration 3 s
    ts[30:36] = 4.0   # event 2: onset 30 s, duration 5 s
    events = [{"onset": 10.0, "duration": 3.0}, {"onset": 30.0, "duration": 5.0}]
    r = window_average(ts, events, TR, pre=2, post=1)
    np.testing.assert_allclose(r["time"], np.arange(-2, 7))  # longest event: 2 + 5 + 1 + 1 samples
    assert r["n"] == 2 and r["epochs"].shape == (2, 9)
    assert np.isnan(r["epochs"][0, 7:]).all()  # event 1 ends after sample 6
    np.testing.assert_allclose(r["mean"], [0, 0, 3, 3, 3, 3, 2, 4, 0])
    assert np.isfinite(r["sem"][:7]).all() and np.isnan(r["sem"][7:]).all()
    assert r["sem"][2] == pytest.approx(1.0)  # std([2, 4], ddof=1) / sqrt(2)


def test_window_average_multi_series_and_edges():
    from brkraw_fmri.epochs import window_average

    ts = np.stack([np.arange(20.0), -np.arange(20.0)], axis=1)
    r = window_average(ts, [{"onset": 1.0, "duration": 0.0}], TR, pre=2, post=1)
    assert r["mean"].shape == (4, 2)
    assert np.isnan(r["mean"][0]).all()  # frame -1 is outside the series
    np.testing.assert_allclose(r["mean"][1:, 0], [0, 1, 2])
    none = window_average(ts, [], TR, pre=1, post=1)
    assert none["n"] == 0 and np.isnan(none["mean"]).all()
    with pytest.raises(ValueError):
        window_average(ts, [], 0.0, pre=1, post=1)
