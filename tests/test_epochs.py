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
