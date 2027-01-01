import json
import math
import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, lags

TR = 2.0


def _delayed(delays, n=300, seed=0):
    """``(reference, copies)``: noise of 0.01 to 0.1 Hz and its copies delayed by ``delays`` s."""
    total = n + 200
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(total, TR)
    spec = rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)
    spec[(f < 0.01) | (f > 0.1)] = 0

    def shifted(d):
        return 100.0 + 10.0 * np.fft.irfft(spec * np.exp(-2j * np.pi * f * d), n=total)[100:100 + n]

    return shifted(0.0), np.array([shifted(d) for d in delays])


def _last_line(request, line):
    """Print ``line`` after the test summary, so that measured numbers end the test log."""
    request.config.add_cleanup(lambda: print(line, flush=True))


@pytest.mark.parametrize("censored", [False, True])
def test_known_delays_are_recovered(censored):
    delays = [0.0, 2.0, -4.0, 0.5, 1.0, -1.3, 2.6, -3.5, 5.0]
    ref, copies = _delayed(delays)
    keep = None
    if censored:
        keep = np.random.default_rng(1).random(ref.size) > 0.2
        ref[~keep] = np.nan
        copies[:, ~keep] = 1e9
        copies[0, ~keep] = np.nan
    res = lags.lag_map(copies.reshape(-1, 1, 1, ref.size), ref, TR, keep=keep, max_lag=10)
    np.testing.assert_allclose(res.lag[:, 0, 0], delays, atol=TR / 4)
    assert (res.peak_r > 0.7).all() and (res.peak_r <= 1).all()
    assert sum(res.counts.values()) == 0
    assert res.info["reference"] == "series" and res.info["max_lag_volumes"] == 5
    json.dumps(res.record(), allow_nan=False)


def test_default_range_from_band():
    delays = [0.0, 1.0, -1.5, 2.0, 7.0]
    ref, copies = _delayed(delays)
    res = lags.lag_map(copies.reshape(-1, 1, 1, ref.size), ref, TR, band=(0.01, 0.1))
    assert res.info["max_lag"] == pytest.approx(5.0) and res.info["max_lag_volumes"] == 2
    np.testing.assert_allclose(res.lag[:4, 0, 0], delays[:4], atol=TR / 4)
    assert math.isnan(res.lag[4, 0, 0]) and res.counts["peak_at_end"] == 1
    with pytest.raises(ValueError):
        lags.lag_map(copies.reshape(-1, 1, 1, ref.size), ref, TR)


def test_each_reason_is_counted():
    ref, copies = _delayed([0.0, 12.0])
    data = np.stack([copies[0], copies[0], np.full(ref.size, 5.0), copies[1], copies[0]])
    data[1, 17] = np.nan
    data = data.reshape(-1, 1, 1, ref.size)
    mask = np.ones((5, 1, 1), bool)
    mask[4] = False
    res = lags.lag_map(data, ref, TR, mask=mask, max_lag=10)
    assert res.counts == {"nan": 1, "constant": 1, "too_few_volumes": 0,
                          "peak_not_positive": 0, "peak_at_end": 1}
    assert np.isfinite(res.lag[0]).all() and np.isnan(res.lag[1:]).all()
    assert np.isnan(res.peak_r[1:]).all()
    assert res.info["voxels_in_mask"] == 4 and res.info["voxels_with_value"] == 1

    flipped = (200.0 - copies[0]).reshape(1, 1, 1, -1)
    res = lags.lag_map(flipped, ref, TR, max_lag=TR)
    assert res.counts["peak_not_positive"] == 1 and math.isnan(res.lag[0, 0, 0])

    nine = np.arange(ref.size) < 9
    res = lags.lag_map(data[:1], ref, TR, keep=nine, max_lag=10)
    assert res.counts["too_few_volumes"] == 1 and math.isnan(res.lag[0, 0, 0])
    every_other = np.arange(ref.size) % 2 == 0  # no common volume at an odd lag
    res = lags.lag_map(data[:1], ref, TR, keep=every_other, max_lag=TR)
    assert res.counts["too_few_volumes"] == 1


def _by_loop(x, y, keep, steps):
    """``(lag in volumes, peak r)`` of one voxel, one lag at a time."""
    n = x.size
    r = []
    for lag in range(-steps, steps + 1):
        t = [i for i in range(n) if 0 <= i + lag < n and keep[i] and keep[i + lag]]
        r.append(np.corrcoef(x[t], y[[i + lag for i in t]])[0, 1])
    best = int(np.argmax(r))
    if r[best] <= 0 or best in (0, 2 * steps):
        return np.nan, np.nan
    a, b, c = r[best - 1 : best + 2]
    return best - steps + 0.5 * (a - c) / (a - 2 * b + c), b


@pytest.mark.parametrize("mean_reference", [False, True])
def test_agrees_with_a_plain_loop(mean_reference):
    rng = np.random.default_rng(4)
    ref, copies = _delayed(rng.uniform(-6, 6, 18), n=80)
    data = (copies + 4 * rng.standard_normal(copies.shape)).astype(np.float32)
    data = data.reshape(3, 3, 2, 80)
    keep = rng.random(80) > 0.15
    if mean_reference:
        ref = data.reshape(18, 80).astype(float).mean(axis=0)
    res = lags.lag_map(data, None if mean_reference else ref, TR, keep=keep, max_lag=8)
    want = np.array([_by_loop(ref, v.astype(float), keep, 4)
                     for v in data.reshape(18, 80)])
    np.testing.assert_allclose(res.lag.ravel(), want[:, 0] * TR, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(res.peak_r.ravel(), want[:, 1], rtol=1e-5)
    if mean_reference:
        assert res.info["reference"] == "mean over the mask"
        assert res.info["reference_voxels"] == 18
        assert "global signal regression" in res.info["note"]
        json.dumps(res.record(), allow_nan=False)


def test_progress_cancel_and_bad_input():
    ref, copies = _delayed([0.0])
    data = copies.reshape(1, 1, 1, -1)
    seen = []
    lags.lag_map(data, "mean", TR, max_lag=4, progress=lambda label, f: seen.append(f))
    assert seen[-1] == 1.0
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        lags.lag_map(data, ref, TR, max_lag=4, cancel=stop)
    for kwargs in ({"max_lag": 1.0}, {"max_lag": -4}, {"band": (0.1, 0.01)}):
        with pytest.raises(ValueError):
            lags.lag_map(data, ref, TR, **kwargs)
    with pytest.raises(ValueError):
        lags.lag_map(data, np.ones(ref.size), TR, max_lag=4)


def test_full_size_time_and_memory(request):
    data = np.random.default_rng(7).standard_normal((96, 96, 24, 900), dtype=np.float32)
    start = time.process_time()
    res = lags.lag_map(data, None, 1.0, max_lag=10)
    seconds = time.process_time() - start
    del res
    tracemalloc.start()
    res = lags.lag_map(data, None, 1.0, max_lag=10)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    megabytes = (peak - res.lag.nbytes - res.peak_r.nbytes) / 1e6
    line = ("G8 lag_map 96x96x24x900, +-10 volumes: %.1f s CPU, %.0f MB besides input and output"
            % (seconds, megabytes))
    _last_line(request, line)
    assert seconds < 60, line
    assert megabytes < 400, line
