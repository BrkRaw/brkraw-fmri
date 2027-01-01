import json
import math
import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, dynamics, rest

TR = 2.0
BAND = (0.01, 0.1)


def _last_line(request, line):
    """Print ``line`` after the test summary, so that measured numbers end the test log."""
    request.config.add_cleanup(lambda: print(line, flush=True))


def _exact(rng, n, r):
    """Two series of n volumes whose sample correlation is exactly ``r``."""
    x = rng.standard_normal((n, 2))
    x -= x.mean(axis=0)
    x = np.linalg.solve(np.linalg.cholesky(x.T @ x / n), x.T).T
    return x @ np.linalg.cholesky([[1.0, r], [r, 1.0]]).T


def _band_noise(rng, n, r, burn=200):
    """Stationary pair of noise limited to BAND, with correlation ``r``."""
    x = rng.standard_normal((n + 2 * burn, 2)) @ np.linalg.cholesky([[1.0, r], [r, 1.0]]).T
    f = np.fft.rfftfreq(x.shape[0], TR)
    spec = np.fft.rfft(x, axis=0)
    spec[(f < BAND[0]) | (f > BAND[1])] = 0
    return np.fft.irfft(spec, n=x.shape[0], axis=0)[burn : burn + n]


def test_two_halves_give_their_correlation():
    rng = np.random.default_rng(0)
    n = 900
    series = np.vstack([_exact(rng, n, 0.8), _exact(rng, n, 0.0)])
    res = dynamics.sliding(series, TR, window=200)
    z = res.course("region 1", "region 2")
    starts = np.arange(z.size)
    for inside, r in ((starts + 100 <= n, 0.8), (starts >= n, 0.0)):
        assert inside.sum() == n - 99
        assert abs(np.tanh(z[inside]).mean() - r) < 0.1
        assert abs(z[inside].mean() - math.atanh(r)) < 0.1
    np.testing.assert_allclose(res.times[:2], [99.0, 101.0])
    np.testing.assert_allclose(res.mean[0, 1], z.mean())
    np.testing.assert_allclose(res.sd[0, 1], z.std())
    assert np.isnan(np.diag(res.sd)).all()


def _by_loop(x, y, keep, weight):
    rows = [(a, b, w) for a, b, k, w in zip(x, y, keep, weight) if k]
    total = sum(w for _, _, w in rows)
    mx = sum(w * a for a, _, w in rows) / total
    my = sum(w * b for _, b, w in rows) / total
    sxy = sum(w * (a - mx) * (b - my) for a, b, w in rows)
    sxx = sum(w * (a - mx) ** 2 for a, _, w in rows)
    syy = sum(w * (b - my) ** 2 for _, b, w in rows)
    return math.atanh(sxy / math.sqrt(sxx * syy))


@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("shape", ["rectangular", "hamming"])
def test_agrees_with_a_plain_loop(shape, censored):
    rng = np.random.default_rng(1)
    n, length, step = 120, 20, 3
    series = rng.standard_normal((n, 4)) @ rng.standard_normal((4, 4)) + 100
    keep = np.ones(n, bool)
    if censored:
        keep = rng.random(n) > 0.2
        series[~keep] = 1e9
        series[np.flatnonzero(~keep)[0]] = np.nan
    res = dynamics.sliding(series, TR, window=length * TR, step=step, shape=shape, keep=keep)
    weight = [1.0] * length
    if shape == "hamming":
        weight = [0.54 - 0.46 * math.cos(2 * math.pi * i / (length - 1)) for i in range(length)]
    starts = range(0, n - length + 1, step)
    want = np.array([[_by_loop(series[a : a + length, i], series[a : a + length, j],
                               keep[a : a + length], weight)
                      for i, j in res.pairs] for a in starts])
    np.testing.assert_allclose(res.z, want, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(res.n_kept, [keep[a : a + length].sum() for a in starts])
    for p, (i, j) in enumerate(res.pairs):
        np.testing.assert_allclose(res.mean[i, j], want[:, p].mean(), rtol=1e-6)
        np.testing.assert_allclose(res.sd[j, i], want[:, p].std(), rtol=1e-6)


def test_names_and_regions_without_a_value():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((3, 1, 1, 100)) + 10
    labels = np.array([1, 2, 3]).reshape(3, 1, 1)
    data[1] = 5.0  # region b is constant
    series = rest.region_series(data, labels, {1: "a", 2: "b", 3: "c"})
    res = dynamics.sliding(series, TR, window=40)
    assert res.names == ["a", "b", "c"]
    assert res.info["regions_without_values"] == ["b"]
    assert np.isnan(res.course("a", "b")).all() and np.isnan(res.sd[1]).all()
    np.testing.assert_allclose(res.course("c", "a"), res.course("a", "c"))
    assert np.isfinite(res.course("a", "c")).all()
    for a, b in (("a", "x"), ("a", "a")):
        with pytest.raises(ValueError):
            res.course(a, b)
    out = dynamics.chance(series, TR, window=40, runs=5)
    assert np.isnan(out.low[1]).all() and np.isfinite(out.high[0, 2])
    assert out.static_difference < 1e-10
    json.dumps(res.record(), allow_nan=False)
    json.dumps(out.record(), allow_nan=False)


def test_edge_cases():
    series = np.random.default_rng(3).standard_normal((200, 2))
    with pytest.raises(ValueError, match="at least 10"):
        dynamics.sliding(series, TR, window=18)
    assert dynamics.sliding(series, TR, window=20).info["window_volumes"] == 10
    with pytest.raises(ValueError, match="half of the kept"):
        dynamics.sliding(series, TR, window=202)
    assert dynamics.sliding(series, TR, window=200).info["windows"] == 101
    keep = np.ones(200, bool)
    keep[:20] = False
    with pytest.raises(ValueError, match="half of the kept"):
        dynamics.sliding(series, TR, window=182, keep=keep)
    with pytest.raises(ValueError, match="must be given"):
        dynamics.sliding(series, TR)
    with pytest.raises(ValueError, match="must be given"):
        dynamics.sliding(series, TR, band=(0.0, 0.1))
    default = dynamics.sliding(series, TR, band=BAND)
    assert default.info["window"] == 100 and default.info["warnings"] == []
    assert dynamics.sliding(series, 3.0, band=BAND).info["warnings"] == []
    short = dynamics.sliding(series, TR, window=60, band=BAND)
    assert "below 1 / lower band edge" in short.info["warnings"][0]
    for kwargs in ({"shape": "hann"}, {"step": 0}, {"step": 1.5}, {"step": 31}):
        with pytest.raises(ValueError):
            dynamics.sliding(series, TR, window=60, **kwargs)
    for kwargs in ({"runs": 0}, {"seed": None}):
        with pytest.raises(ValueError):
            dynamics.chance(series, TR, window=60, **kwargs)


def test_windows_with_too_few_volumes_are_nan_and_counted():
    series = np.random.default_rng(4).standard_normal((200, 2))
    keep = np.ones(200, bool)
    keep[50:90] = False
    for length, need in ((30, 15), (16, 10)):
        res = dynamics.sliding(series, TR, window=length * TR, keep=keep)
        kept = np.array([keep[a : a + length].sum() for a in range(200 - length + 1)])
        np.testing.assert_array_equal(np.isnan(res.z[:, 0]), kept < need)
        assert res.info["windows_without_value"] == (kept < need).sum() > 0
        np.testing.assert_allclose(res.mean[0, 1], np.nanmean(res.z[:, 0]))
        json.dumps(res.record(), allow_nan=False)


def test_chance_seed_static_correlation_and_record():
    rng = np.random.default_rng(5)
    for n in (200, 201):  # with and without a Nyquist term
        series = _band_noise(rng, n, 0.5)
        a = dynamics.chance(series, TR, band=BAND, runs=20, seed=7)
        b = dynamics.chance(series, TR, band=BAND, runs=20, seed=7)
        np.testing.assert_array_equal(a.high, b.high)
        assert a.high[0, 1] != dynamics.chance(series, TR, band=BAND, runs=20, seed=8).high[0, 1]
        assert a.static_difference < 1e-10
        assert a.low[0, 1] <= a.median[0, 1] <= a.high[0, 1]
        np.testing.assert_array_equal(a.sd, dynamics.sliding(series, TR, band=BAND).sd)
    keep = rng.random(201) > 0.15
    series[~keep] = np.nan
    out = dynamics.chance(series, TR, band=BAND, keep=keep, runs=20, seed=7)
    assert 0 < out.static_difference < 0.5 and np.isfinite(out.low[0, 1])
    record = out.record()
    text = json.dumps(record, allow_nan=False).lower()
    assert record["seed"] == 7 and "stationary series also varies" in record["meaning"]
    assert "dynamic" not in text and "significan" not in text


def test_progress_and_cancel():
    series = np.random.default_rng(6).standard_normal((100, 3))
    for function, kwargs in ((dynamics.sliding, {}), (dynamics.chance, {"runs": 3})):
        seen = []
        function(series, TR, window=40, progress=lambda label, f: seen.append(f), **kwargs)
        assert seen[-1] == 1.0 and seen == sorted(seen)
        stop = threading.Event()
        stop.set()
        with pytest.raises(Cancelled):
            function(series, TR, window=40, cancel=stop, **kwargs)


def test_stationary_pair_lies_inside_the_chance_range(request):
    rng = np.random.default_rng(8)
    scans, inside = 200, 0
    for scan in range(scans):
        out = dynamics.chance(_band_noise(rng, 600, 0.4), TR, band=BAND, runs=200, seed=scan)
        inside += bool(out.low[0, 1] <= out.sd[0, 1] <= out.high[0, 1])
    share = inside / scans
    _last_line(request, "D5 stationary pair inside the chance range: %.1f percent of %d scans"
               % (100 * share, scans))
    assert 0.90 <= share <= 0.99


def test_full_size_time_and_memory(request):
    series = np.random.default_rng(9).standard_normal((900, 100))
    tracemalloc.start()
    start = time.process_time()
    out = dynamics.chance(series, TR, window=100, runs=200)
    seconds = time.process_time() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert out.measured.z.shape == (851, 4950)
    line = ("D6 100 regions, 900 volumes, window 100 s, step 1, 200 runs: %.1f s CPU, %.0f MB"
            % (seconds, peak / 1e6))
    _last_line(request, line)
    assert seconds < 120, line
    assert peak / 1e6 < 500, line
