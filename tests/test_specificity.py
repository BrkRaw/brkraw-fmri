import json
import math

import numpy as np
import pytest

from brkraw_fmri import rest
from brkraw_fmri import specificity as sp

PAIR = (("S1_L", "S1_R"), ("S1_L", "RSC"))
NAMES = ["S1_L", "S1_R", "RSC"]


def _known(cov, n=400, seed=3):
    """Series whose sample covariance (ddof 0) is exactly ``cov``."""
    x = np.random.default_rng(seed).standard_normal((n, len(cov)))
    x -= x.mean(axis=0)
    white = np.linalg.solve(np.linalg.cholesky(x.T @ x / n), x.T).T
    return white @ np.linalg.cholesky(np.asarray(cov, dtype=float)).T


def _cov(ab, ac, bc):
    return [[1, ab, ac], [ab, 1, bc], [ac, bc, 1]]


def _run(x, **kwargs):
    kwargs.setdefault("tr", 2.0)
    kwargs.setdefault("seed", 1)
    kwargs.setdefault("names", NAMES)
    return sp.pair_specificity(x, *PAIR, **kwargs)


def test_pair_value_known_truth():
    out = _run(_known(_cov(0.6, 0.0, 0.0)))
    assert out.s == pytest.approx(math.atanh(0.6), abs=1e-9)
    assert out.connected["r"] == pytest.approx(0.6)
    assert out.unconnected["r"] == pytest.approx(0.0, abs=1e-9)
    assert out.connected["z"] == pytest.approx(math.atanh(0.6))
    assert out.connected["n_eff"] > 100 and out.unconnected["first"]["n_eff"] > 100
    assert out.interval[0] > 0 and out.interval[0] < out.s < out.interval[1]
    assert out.chance[0] < 0 < out.chance[1] < out.s
    # one series set claims nothing, and three regions hold no two matched regions
    assert not hasattr(out, "claim") and out.own_rules == sp.DOES_NOT_PASS
    assert out.own_rules_reason == sp.CANNOT_JUDGE and math.isnan(out.s_matched)
    flat = _run(_known(_cov(0.5, 0.5, 0.5)))
    assert flat.s == pytest.approx(0.0, abs=1e-9)
    assert flat.own_rules == sp.DOES_NOT_PASS


def test_unconnected_may_be_the_mean_of_both_sides():
    x = np.random.default_rng(0).standard_normal((300, 4))
    names = ["a", "b", "c_L", "c_R"]
    out = sp.pair_specificity(x, ("a", "b"), ("a", ["c_L", "c_R"]), names=names, tr=2.0,
                              surrogates=0)
    res = rest.matrix(np.column_stack([x[:, 0], x[:, 1], x[:, 2:].mean(axis=1)]))
    assert out.s == pytest.approx(res.z[0, 1] - (res.z[0, 2] + res.z[1, 2]) / 2)
    assert out.own_rules == sp.DOES_NOT_PASS and out.chance_reason == "not requested"
    with pytest.raises(ValueError):
        sp.pair_specificity(x, ("a", "b"), ("a", "b"), names=names, tr=2.0)


def test_region_without_value_is_not_computed():
    x = np.random.default_rng(0).standard_normal((300, 3))
    x[:, 2] = 5.0
    out = _run(x)
    assert out.status == "not computed" and "RSC" in out.reason
    assert math.isnan(out.s) and out.interval is None and "RSC" in out.own_rules_reason
    missing = _run(x[:, :2], names=NAMES[:2])
    assert missing.status == "not computed" and "not in the series" in missing.reason
    json.dumps(out.record(), allow_nan=False)


def _s_of(spectra):
    c = (spectra.T @ spectra.conj()).real
    r = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    z = np.arctanh(np.clip(r, -1 + 1e-12, 1 - 1e-12))
    return z[0, 1] - (z[0, 2] + z[1, 2]) / 2


@pytest.mark.parametrize("band", [None, (0.02, 0.1)])
def test_interval_is_the_jackknife_over_frequencies(band):
    n = 160
    x = np.random.default_rng(5).standard_normal((n, 3))
    keep = np.ones(n, dtype=bool)
    keep[[0, 40, 41, 159]] = False
    t = np.arange(n)
    y = x - x[keep].mean(axis=0)
    y = np.stack([np.interp(t, t[keep], y[keep, c]) for c in range(3)], axis=1)
    freqs = np.arange(n // 2 + 1) / (n * 2.0)
    step = 1.0 / (n * 2.0)
    use = freqs > 0 if band is None else \
        (freqs >= band[0] - step / 2) & (freqs <= band[1] + step / 2)
    spectra = np.fft.rfft(y, axis=0)[use]
    m, share = len(spectra), keep.sum() / n
    left = np.array([_s_of(np.delete(spectra, k, axis=0)) for k in range(m)])
    error = math.sqrt((m - 1) / m * ((left - left.mean()) ** 2).sum() / share)
    out = _run(x, keep=keep, band=band, surrogates=0)
    assert out.standard_error == pytest.approx(error)
    assert out.degrees_of_freedom == pytest.approx(m * share - 1)
    assert out.scans[0]["jackknife"]["frequencies"] == m
    half = sp._t975(m * share - 1) * error
    assert out.interval == pytest.approx([out.s - half, out.s + half])


def test_student_t_quantile():
    for dof, want in ((10, 2.228139), (18, 2.100922), (30, 2.042272), (1000, 1.962339)):
        assert sp._t975(dof) == pytest.approx(want, abs=2e-4)


def test_drawn_frequencies_match_explicit_draws():
    rng = np.random.default_rng(1)
    spectra = rng.standard_normal((30, 3)) + 1j * rng.standard_normal((30, 3))
    got = sp._drawn_z(spectra, sp._LEFT, sp._RIGHT, 7, np.random.default_rng(2))
    counts = np.random.default_rng(2).multinomial(30, np.full(30, 1 / 30), size=7)
    assert (counts.sum(axis=1) == 30).all()
    for row, count in zip(got, counts):
        picked = np.repeat(spectra, count, axis=0)
        assert row @ sp._S == pytest.approx(_s_of(picked))


def test_left_out_volumes_never_enter_and_seed_repeats():
    x = _known(_cov(0.6, 0.2, 0.2), n=500)
    keep = np.ones(500, dtype=bool)
    keep[100:110] = False
    keep[300] = False
    dirty = x.copy()
    dirty[~keep] = 1e6
    dirty[300] = np.nan
    one = _run(x, keep=keep, seed=None)
    two = _run(dirty, keep=keep, seed=one.parameters["seed"])
    assert two.record() == one.record()
    assert one.scans[0]["share_left_out"] == pytest.approx(11 / 500)


def test_too_short_below_200_s_or_10_degrees_of_freedom():
    x = np.random.default_rng(0).standard_normal((100, 3))
    ok = _run(x)
    assert ok.interval is not None and ok.degrees_of_freedom >= 10
    for n in (99, 60):
        out = _run(x[:n])
        assert out.interval is None and out.matched_interval is None and out.standard_error is None
        assert out.interval_reason.startswith("too short for an interval")
        assert out.chance is not None and math.isfinite(out.s)
    narrow = _run(x, band=(0.02, 0.06), surrogates=0)  # 9 frequencies: 8 degrees of freedom
    assert narrow.scans[0]["jackknife"]["frequencies"] == 9
    assert narrow.interval is None and "8.0 degrees of freedom" in narrow.interval_reason


def test_n_eff_below_4_gives_no_interval_and_no_claim():
    x = _known(_cov(0.8, 0.0, 0.0), n=200)
    out = _run(x, dof_used=197)  # n_eff is at most 200 - 197
    assert out.connected["n_eff"] == 3
    assert out.interval is None and "n_eff below 4" in out.interval_reason
    assert math.isfinite(out.s) and out.chance is not None


def test_surrogates_keep_each_spectrum_and_remove_the_correlation():
    x = _known(_cov(0.8, 0.0, 0.0), n=200)
    keep = np.ones(200, dtype=bool)
    rows = np.concatenate(list(sp._surrogates(x, keep, 2.0, None, 2000,
                                              np.random.default_rng(0))))
    assert rows.shape == (2000, 200, 3)
    want = np.abs(np.fft.rfft(x - x.mean(axis=0), axis=0))
    got = np.abs(np.fft.rfft(rows[:5], axis=1))
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), atol=1e-8)
    z = sp._surrogate_z(x, keep, 2.0, None, sp._LEFT, sp._RIGHT, 2000, np.random.default_rng(0))
    assert abs(z[:, 0].mean()) < 0.02
    one = next(sp._surrogates(x, keep, 2.0, (0.02, 0.1), 1, np.random.default_rng(0)))[0]
    freqs = np.fft.rfftfreq(200, d=2.0)
    outside = (freqs < 0.02) | (freqs > 0.1)
    np.testing.assert_allclose(np.fft.rfft(one, axis=0)[outside],
                               np.fft.rfft(x - x.mean(axis=0), axis=0)[outside], atol=1e-8)


def test_halves_show_a_change_between_them():
    x = np.concatenate([_known(_cov(0.8, 0.0, 0.0), n=300, seed=1),
                        _known(_cov(0.0, 0.0, 0.0), n=300, seed=2)])
    first, second = _run(x, surrogates=0).halves
    assert first["s"] == pytest.approx(math.atanh(0.8), abs=1e-6)
    assert second["s"] == pytest.approx(0.0, abs=1e-6)


def test_weighted_means_of_scans():
    def value(v, weight, left_out=None):
        return sp._ScanValue(value=v, weight=weight, left_out=left_out)

    pair = sp._combine([value(1.0, 1 / 0.01), value(0.0, 1 / 0.03),
                        value(9.0, 0.0, "n_eff below 4")], True, ["x", "y", "z"],
                       "standard_error")
    assert pair["value"] == pytest.approx(0.75)
    assert pair["left_out_scans"] == [{"scan": "z", "reason": "n_eff below 4"}]
    index = sp._combine([value(1.0, 10.0), value(0.6, 30.0)], True, ["x", "y"], "replicates")
    assert index["value"] == pytest.approx(0.7)


def test_standard_errors_of_scans_and_welch_satterthwaite():
    scans = [sp._ScanValue(value=1.0, weight=3.0, standard_error=0.2, dof=12.0),
             sp._ScanValue(value=0.0, weight=1.0, standard_error=0.4, dof=30.0)]
    out = sp._combine(scans, True, ["x", "y"], "standard_error")
    a, b = (0.75 * 0.2) ** 2, (0.25 * 0.4) ** 2
    dof = (a + b) ** 2 / (a**2 / 12 + b**2 / 30)
    assert out["standard_error"] == pytest.approx(math.sqrt(a + b))
    assert out["degrees_of_freedom"] == pytest.approx(dof)
    half = sp._t975(dof) * math.sqrt(a + b)
    assert out["interval"] == pytest.approx([0.75 - half, 0.75 + half])


def test_every_record_holds_the_global_signal_caution():
    names, centroids = _layout()
    x = np.random.default_rng(0).standard_normal((200, 16))
    out = sp.with_and_without_gsr(x, x, ("r0_L", "r0_R"), ("r0_L", "r1_L"), centroids,
                                  names=names, tr=2.0, replicates=20, surrogates=20)
    record = out.record()
    side = record["with_global_signal_regression"]
    for part in (record, side, side["pair"], side["homotopic_index"]):
        assert part["caution"] == sp.GLOBAL_SIGNAL_CAUTION


def test_several_scans():
    good = _known(_cov(0.6, 0.0, 0.0), n=400, seed=1)
    weak = _known(_cov(0.2, 0.0, 0.0), n=300, seed=2)
    bad = good.copy()
    bad[:, 2] = 1.0
    scans = {"one": sp.Scan(good, 2.0, NAMES), "two": sp.Scan(weak, 2.0, NAMES),
             "three": sp.Scan(bad, 2.0, NAMES)}
    out = sp.pair_specificity(scans, *PAIR, seed=1)
    weights = []
    for entry in out.scans[:2]:
        terms = (entry["connected"], entry["unconnected"]["first"], entry["unconnected"]["second"])
        weights.append(1.0 / sum(1.0 / (t["n_eff"] - 3) for t in terms))
    want = np.dot(weights, [out.scans[0]["s"], out.scans[1]["s"]]) / sum(weights)
    assert out.s == pytest.approx(want)
    assert [e["scan"] for e in out.left_out_scans] == ["three"]
    assert out.interval is not None and out.chance is not None and out.halves is None
    assert "no variation between scans" in out.record()["note"]
    short = dict(scans, two=sp.Scan(weak[:60], 2.0, NAMES))
    out = sp.pair_specificity(short, *PAIR, seed=1)
    assert out.interval is None and out.own_rules == sp.DOES_NOT_PASS
    assert out.interval_reason.startswith("two: too short")
    json.dumps(out.record(), allow_nan=False)


def _layout(pairs=8):
    names, centroids = [], {}
    for k in range(pairs):
        for side, x in (("L", -1.0), ("R", 1.0)):
            names.append("r%d_%s" % (k, side))
            centroids[names[-1]] = (x, 0.1 * k, 0.0)
    return names, centroids


def _homotopic_cov(size, inside, outside):
    cov = np.full((size, size), outside)
    for k in range(0, size, 2):
        cov[k, k + 1] = cov[k + 1, k] = inside
    np.fill_diagonal(cov, 1.0)
    return cov


def test_homotopic_index_known_truth_and_dropped_pairs():
    names, centroids = _layout()
    for inside, want in ((0.8, 1.0), (0.2, 0.5)):
        x = _known(_homotopic_cov(16, inside, 0.2))
        out = sp.homotopic_index(x, centroids, names=names, tr=2.0, seed=1, replicates=200,
                                 surrogates=200)
        assert out.index == pytest.approx(want)
        assert len(out.pairs_used) == 8 and not out.pairs_dropped
    assert out.interval is None and out.interval_reason == sp.INDEX_NO_INTERVAL
    assert out.chance is not None
    assert out.record()["interval_reason"] == sp.INDEX_NO_INTERVAL
    far = dict(centroids, r7_L=(-20.0, 0, 0), r7_R=(20.0, 0, 0))
    out = sp.homotopic_index(x, far, names=names, tr=2.0, replicates=0, surrogates=0)
    assert [d["name"] for d in out.pairs_dropped] == ["r7"]
    assert "fewer than 5" in out.pairs_dropped[0]["reason"] and len(out.pairs_used) == 7
    record = out.record()
    assert record["status_of_method"] == "own proposal, no source found"
    json.dumps(record, allow_nan=False)


def _mixed_index(names):
    """The index of four left-right pairs of unlike strength, the columns in the order of names."""
    rng = np.random.default_rng(11)
    shared = rng.standard_normal((400, 4))
    x = rng.standard_normal((400, 8)) + 0.4 * rng.standard_normal((400, 1))
    x += np.repeat(shared * [0.9, 0.5, 0.3, 0.1], 2, axis=1)
    centroids = [(side, 0.1 * k, 0.0) for k in range(4) for side in (-1.0, 1.0)]
    return sp.homotopic_index(x, centroids, names=names, tr=2.0, seed=5, replicates=0,
                              surrogates=200)


def test_homotopic_index_of_names_read_before_keeps_its_numbers():
    # the numbers were made once with commit 0dcb885, before rest.homotopic read -L/-R
    out = _mixed_index(["S1_L", "S1_R", "L_M1", "R_M1", "left RSC", "right RSC", "V1_l", "V1_r"])
    assert out.pairs_used == ["s1", "m1", "rsc", "v1"] and not out.pairs_dropped
    assert out.index == pytest.approx(0.9583333333333334, abs=1e-9)
    assert out.chance == pytest.approx([0.18697916666666667, 0.8333333333333334], abs=1e-9)


def test_homotopic_index_counts_a_pair_of_the_new_forms_now():
    # before 0.2.0 V1-L/V1-R was no pair: three pairs counted and the index was 1.0
    before = ["S1_L", "S1_R", "M1_L", "M1_R", "RSC_L", "RSC_R"]
    out = _mixed_index(before + ["V1-L", "V1-R"])
    same = _mixed_index(before + ["V1_L", "V1_R"])
    assert len(out.pairs_used) == 4 and not out.pairs_dropped
    assert out.index == pytest.approx(0.9583333333333334, abs=1e-9)
    assert out.index == same.index and out.chance == same.chance


def test_index_interval_of_drawn_frequencies(monkeypatch):
    monkeypatch.setattr(sp, "_SHOW_INDEX_INTERVAL", True)
    names, centroids = _layout()
    x = _known(_homotopic_cov(16, 0.8, 0.2))
    out = sp.homotopic_index(x, centroids, names=names, tr=2.0, seed=4, replicates=200,
                             surrogates=0)
    assert out.interval[0] <= out.index <= out.interval[1]
    again = sp.homotopic_index(x, centroids, names=names, tr=2.0, seed=4, replicates=200,
                               surrogates=0)
    assert again.interval == out.interval
    short = sp.homotopic_index(x[:99], centroids, names=names, tr=2.0, surrogates=0)
    assert short.interval is None and short.interval_reason.startswith("too short")


def test_companions_and_side_by_side():
    names, centroids = _layout()
    x = np.random.default_rng(0).standard_normal((400, 16))
    signal = x[:, 2].copy()
    keep = np.ones(400, dtype=bool)
    keep[:20] = False
    pair = (("r0_L", "r0_R"), ("r0_L", "r1_L"))
    scan = sp.Scan(x, 2.0, names, keep=keep, mean_fd=0.05, global_signal=signal,
                   tsnr={"r0_L": 40.0, "r0_R": 41.0, "r1_L": 12.0})
    other = sp.Scan(x - x.mean(axis=1, keepdims=True), 2.0, names, keep=keep,
                    global_signal=signal)
    out = sp.with_and_without_gsr(other, scan, *pair, centroids=centroids, seed=3,
                                  replicates=100, surrogates=100)
    entry = out.without_gsr.pair.scans[0]
    assert entry["mean_fd"] == 0.05 and entry["share_left_out"] == pytest.approx(0.05)
    assert entry["minutes_kept"] == pytest.approx(380 * 2 / 60)
    assert entry["companions"]["tsnr"] == {"r0_L": 40.0, "r0_R": 41.0, "r1_L": 12.0}
    assert entry["companions"]["global_signal_correlation_of_unconnected"] == pytest.approx(1.0)
    assert out.with_gsr.pair.s != out.without_gsr.pair.s
    assert out.with_gsr.pair.parameters["seed"] == 3 == out.without_gsr.index.parameters["seed"]
    json.dumps(out.record(), allow_nan=False)


def test_own_proposals_are_marked_as_such():
    for key in ("jackknife", "frequency_draws"):
        assert sp._LITERATURE[key] == sp.OWN_PROPOSAL
    assert not any("Chave" in value for value in sp._LITERATURE.values())


# --- matched regions and the claim ------------------------------------------------------------

REGIONS = ["S1_L", "S1_R", "RSC", "M1_L", "M1_R", "X"]


def _with_signal(cov, loads, n=400, seed=3):
    """Region series and a global signal whose sample correlations are exactly the given ones."""
    cov, loads = np.asarray(cov, dtype=float), np.asarray(loads, dtype=float)
    full = np.block([[cov, loads[:, None]], [loads[None], np.ones((1, 1))]])
    x = _known(full, n=n, seed=seed)
    return x[:, :-1], x[:, -1]


def _five(ab=0.6, am=0.0, mm=0.0, loads=(0.4, 0.4, 0.0, 0.5, 0.5), **kwargs):
    """S1_L, S1_R, RSC, M1_L, M1_R: ``am`` between S1 and M1, ``mm`` between the two M1."""
    cov = np.eye(5)
    cov[0, 1] = cov[1, 0] = ab
    cov[3, 4] = cov[4, 3] = mm
    cov[:2, 3:] = cov[3:, :2] = am
    return _with_signal(cov, loads, **kwargs)


FIVE = REGIONS[:5]


def _chosen(out, scan=0):
    return [r["name"] for r in out.matched_regions[scan]["regions"]]


def test_matched_regions_by_their_correlation_with_the_global_signal():
    loads = [0.5, 0.6, 0.46, 0.44, 0.7, 0.451]  # weaker of the pair 0.5: at least 0.45
    x, signal = _with_signal(np.eye(6) * 0.3 + 0.7, np.array(loads))
    out = _run(x, names=REGIONS, global_signal=signal, surrogates=0)
    assert _chosen(out) == ["RSC", "M1_R", "X"]  # c may be one, a and b never
    got = out.matched_regions[0]
    assert got["least_correlation"] == pytest.approx(0.45)
    assert [r["correlation_with_global_signal"] for r in got["regions"]] == \
        pytest.approx([0.46, 0.7, 0.451])
    assert got["global_signal"].startswith("passed in") and got["chosen_on"] == sp._GIVEN
    keep = np.ones(400, dtype=bool)
    keep[:7] = False
    dirty = signal.copy()
    dirty[~keep] = 1e9  # only kept volumes count
    part = _run(x, names=REGIONS, global_signal=dirty, keep=keep, surrogates=0)
    want = np.corrcoef(signal[keep], x[keep, 2])[0, 1]
    assert part.matched_regions[0]["regions"][0]["correlation_with_global_signal"] == \
        pytest.approx(want)


def test_without_a_global_signal_the_mean_of_all_regions():
    x = np.random.default_rng(4).standard_normal((300, 6))
    x[:, [0, 1, 2, 4]] += np.random.default_rng(5).standard_normal((300, 1))
    out = _run(x, names=REGIONS, surrogates=0)
    got = out.matched_regions[0]
    assert got["global_signal"] == "mean of all region series"
    mean = x.mean(axis=1)
    corr = [np.corrcoef(mean, x[:, i])[0, 1] for i in range(6)]
    assert _chosen(out) == [REGIONS[i] for i in range(2, 6) if corr[i] >= min(corr[:2]) - 0.05]
    assert got["pair_correlations"]["S1_R"] == pytest.approx(corr[1])


def test_the_mirror_of_a_or_b_is_never_matched():
    x, signal = _with_signal(np.eye(6), np.full(6, 0.3))
    out = sp.pair_specificity(x, ("S1_L", "M1_L"), ("S1_L", "RSC"), names=REGIONS, tr=2.0,
                              global_signal=signal, surrogates=0)
    assert _chosen(out) == ["RSC", "X"]
    assert out.matched_regions[0]["mirror_regions_not_counted"] == ["S1_R", "M1_R"]


def test_s_matched_is_the_mean_of_z_with_the_jackknife_interval():
    cov = np.eye(5)
    for i, j, r in ((0, 1, 0.6), (0, 3, 0.5), (1, 3, 0.3), (0, 4, 0.1), (1, 4, 0.2),
                    (3, 4, 0.3)):
        cov[i, j] = cov[j, i] = r
    x, signal = _with_signal(cov, [0.4, 0.4, 0.0, 0.5, 0.5], n=200)
    out = _run(x, names=FIVE, global_signal=signal, surrogates=0)
    assert _chosen(out) == ["M1_L", "M1_R"]
    z = np.arctanh
    want = z(0.6) - ((z(0.5) + z(0.3)) / 2 + (z(0.1) + z(0.2)) / 2) / 2
    assert out.s_matched == pytest.approx(want)

    def of(spectra):
        c = (spectra.T @ spectra.conj()).real
        r = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        f = z(np.clip(r, -1 + 1e-12, 1 - 1e-12))
        return f[0, 1] - (f[0, 3] + f[1, 3] + f[0, 4] + f[1, 4]) / 4

    spectra = np.fft.rfft(x - x.mean(axis=0), axis=0)[1:]
    m = len(spectra)
    left = np.array([of(np.delete(spectra, k, axis=0)) for k in range(m)])
    error = math.sqrt((m - 1) / m * ((left - left.mean()) ** 2).sum())
    assert out.matched_standard_error == pytest.approx(error)
    half = sp._t975(m - 1) * error
    assert out.matched_interval == pytest.approx([want - half, want + half])
    assert len(out.scans[0]["s_matched"]["terms"]) == 2


def _sides(without, with_gsr, names=FIVE, **kwargs):
    def scan(made):
        return None if made is None else sp.Scan(made[0], 2.0, names, global_signal=made[1])

    kwargs.setdefault("seed", 1)
    return sp.with_and_without_gsr(scan(with_gsr), scan(without), *PAIR, **kwargs)


def test_claim_needs_every_rule_on_both_sides():
    good = _five()
    out = _sides(good, _five(seed=9))
    assert out.claim == "specific" and out.status == "judged" and out.reason is None
    for side in (out.without_gsr, out.with_gsr):
        assert side.pair.own_rules == sp.PASSES and side.pair.own_rules_reason is None
    flat = _five(ab=0.0)
    out = _sides(good, flat)
    assert out.claim is None and out.status == "judged"
    assert out.reason == ("with global signal regression: the lower end of the interval of S "
                          "is not above 0")
    assert _sides(flat, good).reason.startswith("without global signal regression: the lower")
    # S passes, S_matched does not: the matched regions are as close to the pair as it is itself
    close = _five(ab=0.5, am=0.55, mm=0.5)
    out = _sides(close, close)
    assert out.without_gsr.pair.interval[0] > 0 > out.without_gsr.pair.s_matched
    assert out.claim is None and out.reason == (
        "without global signal regression: the lower end of the interval of S_matched is not "
        "above 0")
    out = _sides(good, good, surrogates=0)
    assert out.claim is None and "no chance band" in out.reason


@pytest.mark.parametrize("high", ["without", "with"])
def test_the_chance_rule_counts_only_with_global_signal_regression(monkeypatch, high):
    without, with_gsr = _five(), _five(seed=9)
    marked = (without if high == "without" else with_gsr)[0][:, :3]
    real = sp._surrogate_z

    def surrogate_z(values, *args):
        z = real(values, *args)
        if np.allclose(values, marked):
            z[:] = (10.0, 0.0, 0.0)  # a chance band far above S
        return z

    monkeypatch.setattr(sp, "_surrogate_z", surrogate_z)
    out = _sides(without, with_gsr)
    if high == "without":
        assert out.without_gsr.pair.chance == pytest.approx([10.0, 10.0])
        assert out.claim == "specific" and out.without_gsr.pair.own_rules == sp.PASSES
        assert out.record()["without_global_signal_regression"]["pair"]["chance_rule"] == \
            "not judged without global signal regression"
    else:
        assert out.claim is None and out.reason == (
            "with global signal regression: S is not above the 97.5th percentile of chance")


def test_regions_are_chosen_without_global_signal_regression():
    without = _five()
    other = _five(loads=(0.3, 0.3, 0.7, 0.0, 0.0), seed=8)
    out = _sides(without, other)
    for side in (out.without_gsr, out.with_gsr):
        assert [r["name"] for r in side.pair.matched_regions[0]["regions"]] == ["M1_L", "M1_R"]
        assert side.pair.matched_regions[0]["chosen_on"] == sp._WITHOUT


def test_fewer_than_2_matched_regions_cannot_be_judged():
    one = _five(loads=(0.4, 0.4, 0.0, 0.5, 0.0))
    out = _sides(one, one)
    assert out.claim is None and out.status == sp.CANNOT_JUDGE == out.reason
    assert out.reason == ("cannot be judged: fewer than 2 regions carry the global signal as "
                          "strongly")
    assert math.isnan(out.with_gsr.pair.s_matched) and out.with_gsr.pair.interval[0] > 0


def test_one_series_set_alone_needs_both():
    good = _five()
    for without, with_gsr in ((good, None), (None, good)):
        out = _sides(without, with_gsr)
        assert out.claim is None and out.reason == "needs both"
        json.dumps(out.record(), allow_nan=False)
    with pytest.raises(ValueError):
        _sides(None, None)


def test_a_scan_with_fewer_than_2_matched_regions_is_left_out_of_s_matched():
    made = {"one": _five(), "two": _five(ab=0.3, seed=5),
            "three": _five(loads=(0.4, 0.4, 0.0, 0.5, 0.0), seed=6)}
    scans = {k: sp.Scan(x, 2.0, FIVE, global_signal=g) for k, (x, g) in made.items()}
    out = sp.with_and_without_gsr(scans, scans, *PAIR, seed=1)
    pair = out.without_gsr.pair
    assert pair.matched_left_out_scans == [{"scan": "three", "reason": sp.CANNOT_JUDGE}]
    weights = [e["weight_share"] for e in pair.scans[:2]]
    values = [e["s_matched"]["value"] for e in pair.scans[:2]]
    assert pair.s_matched == pytest.approx(np.dot(weights, values) / sum(weights))
    assert [m["scan"] for m in pair.matched_regions] == ["one", "two", "three"]
    assert pair.matched_interval is not None and out.claim == "specific"


def test_record_holds_the_rules_the_regions_and_the_known_limit():
    good = _five()
    record = _sides(good, good).record()
    json.dumps(record, allow_nan=False)
    assert record["claim"] == "specific"
    assert [r["name"] for r in record["matched_regions"][0]["regions"]] == ["M1_L", "M1_R"]
    for text in (record["caution"], sp.GLOBAL_SIGNAL_CAUTION):
        assert "own proposal, no source found; decided by the project" in text
        assert "S1 carries more than any other region cannot be told from a connection" in text
        assert "@" not in text
    pair = record["without_global_signal_regression"]["pair"]
    assert "claim" not in pair and pair["own_rules"] == "passes its own rules"
    assert pair["s_matched"]["value"] is not None and pair["s_matched"]["interval_95"]
    assert '"specific"' not in json.dumps(pair)
