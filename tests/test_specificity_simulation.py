"""Simulations T1 to T5, T7, T8 and T10 of the specificity method (design 6.4), the claim under a
global signal, and the speed.

Run with ``pytest -s``: the measured shares and biases are printed at the very end of the log.
The runs are spread over 4 processes with one BLAS thread each. Set SPECIFICITY_RUNS to change
the number of runs per condition (400, as the design says; never below 200 for a result). The
coverage of the index interval, which the module does not show, takes at most 200 runs; the
numbers in the module's recorded reason come from 400.

To stay within 10 minutes, surrogates are drawn only where a number needs them: T10, and runs
whose interval lies above 0 (without that the module claims nothing, whatever chance is).

The simulated series are band-limited (0.01 to 0.1 Hz, TR 2 s). Signals with a chosen population
correlation share one spectrum, and the noise, set by the signal to noise variance ratio inside
the band (``snr``), has that spectrum too, so the long-run value of S is exact. "falling" series
get the same filter in every region, a power of about 1/f, which leaves the correlations.
"""
import atexit
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from brkraw_fmri import specificity as sp

TR = 2.0
BAND = (0.01, 0.1)
RUNS = int(os.environ.get("SPECIFICITY_RUNS", "400"))
INDEX_INTERVAL_RUNS = min(RUNS, 200)
WORKERS = 4
NAMES = ["S1_L", "S1_R", "RSC"]
PAIR = (("S1_L", "S1_R"), ("S1_L", "RSC"))
BASE = 0.2  # population correlation of the unconnected terms in T1 and T4
MINUTES_5, MINUTES_10, MINUTES_30 = 150, 300, 900  # volumes

_LINES = []


def _print_lines():
    print("\n".join(["", "=== specificity simulations ==="] + _LINES), flush=True)


def _note(line):
    if not _LINES:
        atexit.register(_print_lines)  # after the summary of pytest: the last lines of the log
    _LINES.append(line)


# --- generators -------------------------------------------------------------------------------

def _band_noise(rng, n, p):
    """(n, p) independent series of unit variance with power inside the band only."""
    long = 2 * n + 256
    spectrum = np.fft.rfft(rng.standard_normal((long, p)), axis=0)
    freqs = np.fft.rfftfreq(long, d=TR)
    inside = (freqs >= BAND[0]) & (freqs <= BAND[1])
    spectrum[~inside] = 0.0
    x = np.fft.irfft(spectrum, n=long, axis=0)[:n]
    return x / math.sqrt(2.0 * inside.sum() / long)


def _series(rng, n, cov, snr):
    cov = np.asarray(cov, dtype=float)
    x = _band_noise(rng, n, len(cov)) @ np.linalg.cholesky(cov).T
    if snr is not None:
        x = x + _band_noise(rng, n, len(cov)) / math.sqrt(snr)
    return x


def _falling(x):
    """The same filter for every column: power about 1/f above 0.005 Hz."""
    spectrum = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(len(x), d=TR)
    gain = np.sqrt(0.01 / np.maximum(freqs, 0.005))
    gain[0] = 0.0
    return np.fft.irfft(spectrum * gain[:, None], n=len(x), axis=0)


def _triple(ab, ac):
    return [[1, ab, ac], [ab, 1, ac], [ac, ac, 1]]


def _connected_r(specificity, base=BASE):
    return math.tanh(math.atanh(base) + specificity)


def _truth(ab, ac, snr):
    shrink = 1.0 if snr is None else 1.0 / (1.0 + 1.0 / snr)
    return math.atanh(ab * shrink) - math.atanh(ac * shrink)


def _make(condition, rng):
    """``(series, keep)`` of one run."""
    n, kind = condition["n"], condition.get("kind")
    if kind == "white":
        return rng.standard_normal((n, 3)), None
    x = _series(rng, n, _triple(condition["ab"], condition["ac"]), condition.get("snr"))
    if condition.get("falling"):
        x = _falling(x)
    keep = None
    if kind in ("spikes", "censored"):
        at = rng.choice(n - 1, size=max(1, n // 40), replace=False)
        jolt = rng.choice([-1.0, 1.0], size=at.size) * 6.0
        for step, share in ((0, 1.0), (1, 0.5)):
            x[at + step] += share * jolt[:, None] * np.array([1.0, 1.0, 0.2])
        if kind == "censored":
            keep = np.ones(n, dtype=bool)
            keep[at] = keep[at + 1] = False
    elif kind == "scattered":
        keep = np.ones(n, dtype=bool)
        for start in rng.choice(n - 5, size=4, replace=False):
            keep[start : start + 5] = False
    elif kind == "global":
        x = x + _band_noise(rng, n, 1) * np.asarray(condition["gains"])[None]
    return x, keep


def _s_passes(out):
    """The rules of S alone: the lower end above 0 and S above the 97.5th percentile of chance."""
    return bool(out.interval and out.chance and out.interval[0] > 0 and out.s > out.chance[1])


def _pair_run(job):
    """Value, interval, chance and whether S passes its two rules, for one run of a condition.

    The interval is computed first, without surrogates. A pass is reported only for equal true
    correlations and for conditions without a truth, and needs a lower end above 0: only such
    runs, and every run of T10 (``chance``), are computed again with surrogates. The seed is the
    same, so value and interval do not change.
    """
    condition, number, run = job
    rng = np.random.default_rng([2026, number, run])
    x, keep = _make(condition, rng)
    claims = not condition.get("truth") or condition["ab"] == condition["ac"]
    options = dict(names=NAMES, tr=TR, keep=keep, band=BAND, seed=1000 * number + run)
    out = sp.pair_specificity(x, *PAIR, surrogates=0, **options)
    if condition.get("chance") or (claims and out.interval and out.interval[0] > 0):
        out = sp.pair_specificity(x, *PAIR, **options)
    return out.s, out.interval, out.chance, _s_passes(out)


# Twelve left-right pairs; the population correlation of a pair is BASE plus a step that depends
# on the specificity, all other correlations are BASE.
_PAIRS = 12


def _layout():
    names, centroids = [], {}
    for k in range(_PAIRS):
        for side, x in (("L", -2.0), ("R", 2.0)):
            names.append("r%d_%s" % (k, side))
            centroids[names[-1]] = (x, 0.15 * k, 0.0)
    return names, centroids


def _index_cov(steps):
    """Population correlations: every pair has its own step of specificity, all else BASE."""
    cov = np.full((2 * _PAIRS,) * 2, BASE)
    for k, step in enumerate(steps):
        cov[2 * k, 2 * k + 1] = cov[2 * k + 1, 2 * k] = _connected_r(step)
    np.fill_diagonal(cov, 1.0)
    return cov


# (share of the pairs, step) with index truths below 1: a pair above all unlike pairs scores 1,
# equal to them 0.5, below them 0
_INDEX_TRUTHS = {
    "all pairs equal": ((1.0, 0.0),),
    "half above, half equal": ((0.5, 0.5), (0.5, 0.0)),
    "half above, half below": ((0.5, 0.5), (0.5, -0.2)),
    "3/4 above, 1/4 below": ((0.75, 0.5), (0.25, -0.2)),
}


def _steps(parts):
    return [step for share, step in parts for _ in range(int(round(share * _PAIRS)))]


def _index_truth(parts):
    return sum(share * (1.0 if step > 0 else 0.5 if step == 0 else 0.0) for share, step in parts)


def _index_run(job):
    specificity, run = job
    rng = np.random.default_rng([2027, int(1000 * specificity), run])
    names, centroids = _layout()
    x = _series(rng, MINUTES_10, _index_cov([specificity] * _PAIRS), None)
    out = sp.homotopic_index(x, centroids, names=names, tr=TR, replicates=0, surrogates=0)
    return out.index


def _index_interval_run(job):
    case, n, number, run = job
    rng = np.random.default_rng([2028, number, run])
    names, centroids = _layout()
    x = _series(rng, n, _index_cov(_steps(_INDEX_TRUTHS[case])), None)
    # the module shows no index interval: measure the one the draws give
    shown, sp._SHOW_INDEX_INTERVAL = sp._SHOW_INDEX_INTERVAL, True
    try:
        out = sp.homotopic_index(x, centroids, names=names, tr=TR, band=BAND, surrogates=0,
                                 seed=1000 * number + run)
    finally:
        sp._SHOW_INDEX_INTERVAL = shown
    return out.index, out.interval


# --- conditions -------------------------------------------------------------------------------

def _conditions():
    out = {}
    for minutes, n in (("5 min", MINUTES_5), ("10 min", MINUTES_10)):
        for s in (0.0, 0.2, 0.5, 1.0):
            out["S=%.1f %s" % (s, minutes)] = dict(n=n, ab=_connected_r(s), ac=BASE, truth=True)
    out["S=0.5 10 min snr 1"] = dict(n=MINUTES_10, ab=_connected_r(0.5), ac=BASE, snr=1.0,
                                     truth=True)
    out["S=0.5 10 min, 20 volumes left out"] = dict(n=MINUTES_10, ab=_connected_r(0.5), ac=BASE,
                                                    kind="scattered", truth=True)
    for r in (0.0, 0.8):
        for minutes, n in (("5 min", MINUTES_5), ("10 min", MINUTES_10)):
            out["equal r=%.1f %s" % (r, minutes)] = dict(n=n, ab=r, ac=r, truth=True,
                                                         chance=r == 0.0)  # T10
    for minutes, n in (("5 min", MINUTES_5), ("30 min", MINUTES_30)):
        for s in (0.0, 0.5):
            out["falling S=%.1f %s" % (s, minutes)] = dict(n=n, ab=_connected_r(s), ac=BASE,
                                                           falling=True, truth=True)
        out["falling equal r=0.8 %s" % minutes] = dict(n=n, ab=0.8, ac=0.8, falling=True,
                                                       truth=True)
    for s in (0.0, 0.5):
        out["S=%.1f 30 min" % s] = dict(n=MINUTES_30, ab=_connected_r(s), ac=BASE, truth=True)
    out["equal r=0.8 30 min"] = dict(n=MINUTES_30, ab=0.8, ac=0.8, truth=True)
    for name, n in (("T5 2 min", 60), ("T5 198 s", 99), ("T5 200 s", 100)):
        out[name] = dict(n=n, kind="white", ab=0.0, ac=0.0)
    for name, kind in (("T7 spikes, not censored", "spikes"),
                       ("T7 spikes, censored", "censored")):
        out[name] = dict(n=MINUTES_10, ab=0.3, ac=0.3, kind=kind)
    for name, gains in (("T8 global equal", (1.0, 1.0, 1.0)),
                        ("T8 global unequal", (1.5, 1.5, 0.5))):
        out[name] = dict(n=MINUTES_10, ab=0.3, ac=0.3, kind="global", gains=gains)
    return out


@pytest.fixture(scope="module")
def pool():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"  # read by the spawned processes when they import numpy
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as workers:
        yield workers


@pytest.fixture(scope="module")
def sims(pool):
    """name -> (condition, dict of arrays over the runs)."""
    start, out = time.time(), {}
    for number, (name, condition) in enumerate(_conditions().items()):
        jobs = [(condition, number, run) for run in range(RUNS)]
        rows = list(pool.map(_pair_run, jobs, chunksize=10))
        s, interval, chance, claim = zip(*rows)
        out[name] = (condition, {
            "s": np.array(s), "interval": interval, "claim": np.array(claim),
            "outside_chance": np.array([c is not None and not c[0] <= v <= c[1]
                                        for v, c in zip(s, chance)])})
    _note("runs per condition: %d; %d pair conditions in %.0f s on %d processes"
          % (RUNS, len(out), time.time() - start, WORKERS))
    return out


def _coverage(condition, result):
    truth = _truth(condition["ab"], condition["ac"], condition.get("snr"))
    got = [i for i in result["interval"] if i is not None]
    held = sum(i[0] <= truth <= i[1] for i in got)
    return truth, (held / len(got) if got else math.nan), 1.0 - len(got) / len(result["interval"])


# --- the simulations --------------------------------------------------------------------------

def test_t1_both_indices_rise_with_the_truth(sims, pool):
    means = []
    for s in (0.0, 0.2, 0.5, 1.0):
        value = sims["S=%.1f 10 min" % s][1]["s"].mean()
        index = np.mean(list(pool.map(_index_run, [(s, r) for r in range(RUNS)], chunksize=10)))
        means.append((value, index))
        _note("T1 truth %.1f: mean S %.3f (bias %+.3f), mean homotopic index %.3f"
              % (s, value, value - s, index))
    assert np.all(np.diff(np.array(means), axis=0) > 0)


def test_t2_a_group_does_not_change_the_subject():
    x = _series(np.random.default_rng(1), MINUTES_5, _triple(0.6, 0.2), None)
    other = _series(np.random.default_rng(2), MINUTES_5, _triple(0.1, 0.1), None)

    def numbers(group):
        results = [sp.pair_specificity(v, *PAIR, names=NAMES, tr=TR, seed=5) for v in group]
        return results[[v is x for v in group].index(True)].record()

    alone = numbers([x])
    assert numbers([other, x]) == alone and numbers([x, other, other]) == alone
    _note("T2: bit-identical in groups of 1, 2 and 3")


def test_t3_false_claims_at_no_specificity(sims):
    shares = {}
    for name, (condition, result) in sims.items():
        if condition.get("truth") and condition["ab"] == condition["ac"]:
            shares[name] = result["claim"].mean()
            _note("T3 %s: S passes its rules in %.1f percent" % (name, 100 * shares[name]))
    assert max(shares.values()) <= 0.075, shares


def test_t4_coverage_of_the_interval(sims):
    coverage = {}
    for name, (condition, result) in sims.items():
        if not condition.get("truth"):
            continue
        truth, coverage[name], without = _coverage(condition, result)
        _note("T4 %s: coverage %.1f percent of %.3f, bias %+.3f, without interval %.1f percent"
              % (name, 100 * coverage[name], truth, result["s"].mean() - truth, 100 * without))
    assert all(0.90 <= v <= 0.98 for v in coverage.values()), coverage


def test_t5_too_short(sims):
    for name in ("T5 2 min", "T5 198 s"):
        result = sims[name][1]
        assert all(i is None for i in result["interval"]) and not result["claim"].any()
        _note("%s: no interval and no pass in every run" % name)
    result = sims["T5 200 s"][1]
    assert all(i is not None for i in result["interval"])
    _note("T5 200 s: an interval in every run")


def test_coverage_of_the_index_interval(pool):
    """Printed, not asserted: below 90 percent the module shows no interval."""
    _note("index interval: %d runs per condition" % INDEX_INTERVAL_RUNS)
    number = 0
    for case, parts in _INDEX_TRUTHS.items():
        truth = _index_truth(parts)
        for minutes, n in (("5 min", MINUTES_5), ("10 min", MINUTES_10),
                           ("30 min", MINUTES_30)):
            number += 1
            rows = list(pool.map(_index_interval_run,
                                 [(case, n, number, r) for r in range(INDEX_INTERVAL_RUNS)],
                                 chunksize=10))
            index, interval = zip(*rows)
            got = [i for i in interval if i is not None]
            line = "index interval, %s, %s, truth %.2f: mean %.3f" % (case, minutes, truth,
                                                                      np.mean(index))
            if got:
                held = np.mean([i[0] - 1e-9 <= truth <= i[1] + 1e-9 for i in got])
                line += ", coverage %.1f percent" % (100 * held)
            _note(line + ", without interval %.1f percent" % (100 * (1 - len(got) / len(interval))))


def test_t7_motion_spikes(sims):
    for name in ("T7 spikes, not censored", "T7 spikes, censored"):
        result = sims[name][1]
        _note("%s: S passes its rules in %.1f percent, mean S %+.3f (truth 0)"
              % (name, 100 * result["claim"].mean(), result["s"].mean()))


def test_t8_global_signal(sims):
    for name in ("T8 global equal", "T8 global unequal"):
        result = sims[name][1]
        _note("%s: S passes its rules in %.1f percent, error of S %+.3f"
              % (name, 100 * result["claim"].mean(), result["s"].mean()))


def test_t10_chance(sims):
    for name in ("equal r=0.0 5 min", "equal r=0.0 10 min"):
        share = sims[name][1]["outside_chance"].mean()
        _note("T10 %s: S outside the chance band in %.1f percent" % (name, 100 * share))


# --- the claim under a global signal ----------------------------------------------------------

# S1 left and right, RSC and four other left-right pairs: 11 regions
_REGIONS = NAMES + ["p%d_%s" % (k, side) for k in range(4) for side in ("L", "R")]
# gains of the global signal: S1, S1, RSC, the four pairs
_GLOBAL = {
    "none": (0.0,) * 11,
    "equal": (1.0,) * 11,
    "S1 high, two pairs too": (1, 1, .2, 1, 1, .9, .9, .5, .5, .3, .3),
    "S1 highest of all": (1, 1, .2, .5, .5, .4, .4, .3, .3, .2, .2),
    "RSC high": (.3, .3, 1, .3, .3, .5, .5, .8, .8, 1, 1),
}
_TRUE_R = (0.2, 0.4, 0.6, 0.8)  # of S1, against BASE; 0.2 is no true difference


def _claim_run(job):
    """``(claimed, cannot be judged, first failed rule)`` of one run, both series sets."""
    case, r, number, run = job
    rng = np.random.default_rng([2029, number, run])
    cov = np.full((11, 11), BASE)
    for k in range(3, 11, 2):
        cov[k, k + 1] = cov[k + 1, k] = 0.6
    cov[0, 1] = cov[1, 0] = r
    np.fill_diagonal(cov, 1.0)
    x = _series(rng, MINUTES_10, cov, 4.0)
    x = x + _band_noise(rng, MINUTES_10, 1) * np.asarray(_GLOBAL[case], dtype=float)[None]
    signal = x.mean(axis=1)
    centered = signal - signal.mean()
    cleaned = x - x.mean(axis=0)
    cleaned -= np.outer(centered, centered @ cleaned / (centered @ centered))
    options = dict(names=_REGIONS, tr=TR, band=BAND, seed=1000 * number + run)
    scans = [sp.Scan(cleaned, TR, _REGIONS, global_signal=signal),
             sp.Scan(x, TR, _REGIONS, global_signal=signal)]
    del options["names"], options["tr"]
    out = sp.with_and_without_gsr(*scans, *PAIR, surrogates=0, **options)
    # surrogates only where nothing but the chance band stands between the run and a claim
    if out.reason and "no chance band" in out.reason:
        out = sp.with_and_without_gsr(*scans, *PAIR, **options)
    return out.claim is not None, out.status == sp.CANNOT_JUDGE, out.reason


def test_claims_under_a_global_signal(pool):
    shares, number = {}, 0
    _note("claim under a global signal, 11 regions, 10 min, %d runs: percent claimed "
          "(percent that cannot be judged)" % RUNS)
    _note("%-24s" % "global signal" + "".join("  r %.1f/%.1f   " % (r, BASE) for r in _TRUE_R))
    for case in _GLOBAL:
        cells = []
        for r in _TRUE_R:
            number += 1
            rows = list(pool.map(_claim_run, [(case, r, number, i) for i in range(RUNS)],
                                 chunksize=10))
            claimed, cannot = 100 * np.mean([row[:2] for row in rows], axis=0)
            shares[case, r] = claimed
            cells.append("%5.1f (%4.1f)" % (claimed, cannot))
        _note("%-24s" % case + "  ".join(cells))
    false = {c: shares[c, BASE] for c in _GLOBAL if c != "S1 highest of all"}
    assert max(false.values()) <= 7.5, false
    power = {c: shares[c, 0.6] for c in ("none", "equal")}
    assert min(power.values()) >= 70.0, power


# --- speed ------------------------------------------------------------------------------------

def test_speed_of_100_regions_and_900_volumes():
    """S1 to S4 in this one process (one BLAS thread when the environment says so)."""
    rng = np.random.default_rng(0)
    names, centroids = [], {}
    for k in range(50):
        y, z = rng.uniform(0, 8), rng.uniform(0, 5)
        x = rng.uniform(0.5, 4)
        for side, sign in (("L", -1), ("R", 1)):
            names.append("r%d_%s" % (k, side))
            centroids[names[-1]] = (sign * x, y, z)
    series = _series(rng, 900, np.eye(100) * 0.8 + 0.2, None)
    start = time.time()
    out = sp.specificity(series, ("r0_L", "r0_R"), ("r0_L", "r1_L"), centroids, names=names,
                         tr=TR, seed=1)
    seconds = time.time() - start
    assert out.pair.interval is not None and out.index.interval is None
    assert out.index.chance is not None
    _note("speed: S1 to S4, 100 regions, 900 volumes: %.1f s (limit 60; %d pairs of the index "
          "used; OPENBLAS_NUM_THREADS=%s)" % (seconds, len(out.index.pairs_used),
                                              os.environ.get("OPENBLAS_NUM_THREADS")))
    assert seconds < 60
