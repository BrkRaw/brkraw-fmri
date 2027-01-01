import json
import math
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import rest


def _ar(rng, n, m, a=0.8, burn=100):
    e = rng.standard_normal((n + burn, m))
    x = np.zeros_like(e)
    for t in range(1, n + burn):
        x[t] = a * x[t - 1] + e[t]
    return x[burn:]


def _known(cov, n=400, seed=3):
    """Series whose sample covariance (ddof 0) is exactly ``cov``."""
    x = np.random.default_rng(seed).standard_normal((n, len(cov)))
    x -= x.mean(axis=0)
    white = np.linalg.solve(np.linalg.cholesky(x.T @ x / n), x.T).T
    return white @ np.linalg.cholesky(cov).T


COV = np.array([[2.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.5]])


def test_region_series_order_counts_and_empty():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((3, 2, 1, 50)) + 10
    labels = np.array([1, 1, 2, 2, 3, 7]).reshape(3, 2, 1)
    data[0, 1, 0, 4] = np.nan  # region 1, second voxel
    data[1, 0, 0] = 5.0  # region 2, constant
    mask = np.ones((3, 2, 1), bool)
    mask[2, 0, 0] = False  # region 3 has no voxel
    res = rest.region_series(data, labels, {3: "c", 1: "a", 2: "b", 9: "d"}, mask=mask)
    assert res.names == ["c", "a", "b", "d", "label 7"]
    assert res.unlisted == [7]
    assert list(res.voxels) == [0, 1, 1, 0, 1]
    assert res.status == ["no voxel", "ok", "ok", "no voxel", "ok"]
    assert list(res.left_nan) == [0, 1, 0, 0, 0]
    assert list(res.left_constant) == [0, 0, 1, 0, 0]
    assert np.isnan(res.series[:, 0]).all()
    np.testing.assert_allclose(res.series[:, 1], data[0, 0, 0])
    out = rest.matrix(res)
    assert np.isnan(out.r[0]).all() and np.isnan(out.z[:, 3]).all()
    assert out.info["regions_without_values"] == ["c", "d"]
    json.dumps(res.record(), allow_nan=False)
    json.dumps(out.record(), allow_nan=False)


def test_matrix_and_partial_known_covariance():
    x = _known(COV)
    res = rest.matrix(x)
    sd = np.sqrt(np.diag(COV))
    np.testing.assert_allclose(res.r, COV / np.outer(sd, sd), atol=1e-10)
    np.testing.assert_allclose(res.z[0, 1], math.atanh(res.r[0, 1]))
    assert (np.diag(res.z) == 0).all()
    prec = np.linalg.inv(COV)
    d = np.sqrt(np.diag(prec))
    want = -prec / np.outer(d, d)
    np.fill_diagonal(want, 1.0)
    part = rest.partial_matrix(x)
    np.testing.assert_allclose(part.r, want, atol=1e-10)
    assert part.info["shrinkage"] == "none" and part.info["shrinkage_weight"] == 0.0
    np.testing.assert_allclose(part.n_eff[0, 1], res.n_eff[0, 1] - 1)
    json.dumps(part.record(), allow_nan=False)
    same = rest.matrix(np.stack([x[:, 0], x[:, 0]], axis=1))
    np.testing.assert_allclose(same.z[0, 1], math.atanh(1 - 1e-7))


def test_partial_shrinkage_singular_and_left_out_regions():
    x = _known(COV)
    double = np.column_stack([x, x[:, 0]])
    with pytest.raises(ValueError, match="singular without shrinkage"):
        rest.partial_matrix(double)
    asked = rest.partial_matrix(double, shrink=True)
    assert asked.info["shrinkage"] == "ledoit-wolf"
    assert 0 < asked.info["shrinkage_weight"] <= 1
    assert np.isnan(asked.p).all()
    many = np.random.default_rng(1).standard_normal((30, 11))
    assert rest.partial_matrix(many).info["shrinkage"] == "ledoit-wolf"
    assert rest.partial_matrix(many[:, :10]).info["shrinkage"] == "none"
    holed = np.column_stack([x, np.full(len(x), np.nan)])
    res = rest.partial_matrix(holed)
    assert res.info["regions_without_values"] == ["region 4"]
    assert np.isnan(res.r[3]).all() and np.isfinite(res.r[:3, :3]).all()


def test_ledoit_wolf_weight_by_hand():
    x = np.random.default_rng(2).standard_normal((12, 4))
    x -= x.mean(axis=0)
    cov = x.T @ x / 12
    mu = np.trace(cov) / 4
    d2 = ((cov - mu * np.eye(4)) ** 2).sum()
    b2 = sum(((np.outer(v, v) - cov) ** 2).sum() for v in x) / 12**2
    res = rest.partial_matrix(x, shrink=True)
    np.testing.assert_allclose(res.info["shrinkage_weight"], min(b2, d2) / d2)


def _neff_by_hand(x, y, keep, dof_used=0):
    k = int(keep.sum())

    def rho(v, lag):
        c = np.where(keep, v - v[keep].mean(), np.nan)
        prod = c[lag:] * c[:-lag]
        if np.isnan(prod).all():
            return None
        return max(-1.0, min(1.0, np.nanmean(prod) / np.nanmean(c**2)))

    total = 0.0
    for lag in range(1, k // 5 + 1):
        a = rho(x, lag)
        if a is None:
            continue
        term = a * rho(y, lag)
        if term <= 0:
            break
        total += term
    return max(min(k / (1 + 2 * total), k - dof_used), 0.0)


def test_effective_dof_by_hand_with_gaps():
    rng = np.random.default_rng(4)
    x, y = _ar(rng, 120, 2).T
    keep = rng.random(120) > 0.3
    res = rest.effective_dof(x, y, keep, dof_used=3)
    np.testing.assert_allclose(res.n_eff, _neff_by_hand(x, y, keep, 3))
    np.testing.assert_allclose(res.se, 1 / math.sqrt(res.n_eff - 3))
    np.testing.assert_allclose(res.p, math.erfc(abs(res.z) * math.sqrt(res.n_eff - 3) / 2**0.5))
    every_other = np.arange(120) % 2 == 0
    np.testing.assert_allclose(rest.effective_dof(x, y, every_other).n_eff,
                               _neff_by_hand(x, y, every_other))
    low = rest.effective_dof(x, y, dof_used=117)
    assert low.n_eff == 3 and low.mark == rest.TOO_FEW
    assert math.isnan(low.se) and math.isnan(low.p)
    none = rest.effective_dof(x, y, dof_used=500)
    assert none.n_eff == 0 and math.isnan(none.p)
    assert rest.effective_dof(x, np.ones(120)).mark == rest.NO_VALUE
    json.dumps(low.record(), allow_nan=False)


def _last_line(request, line):
    """Print ``line`` after the test summary, so that measured numbers end the test log."""
    request.config.add_cleanup(lambda: print(line, flush=True))


def test_false_positive_share_with_autocorrelation(request):
    rng = np.random.default_rng(5)
    n, pairs = 300, 2000
    x, y = _ar(rng, n, pairs), _ar(rng, n, pairs)
    with_neff, with_k = 0, 0
    for i in range(pairs):
        res = rest.effective_dof(x[:, i], y[:, i])
        with_neff += res.p < 0.05
        with_k += math.erfc(abs(res.z) * math.sqrt(n - 3) / 2**0.5) < 0.05
    line = ("R10 share of p < 0.05: %.4f with n_eff, %.4f with k"
            % (with_neff / pairs, with_k / pairs))
    _last_line(request, line)
    assert 0.03 <= with_neff / pairs <= 0.08, line
    assert with_k / pairs > 0.15, line


def test_seed_maps_match_matrix_and_raise_by_name():
    rng = np.random.default_rng(6)
    data = _ar(rng, 100, 24).T.reshape(2, 3, 4, 100).copy()
    data[0, 0, 1] = 1.0
    data[0, 0, 2, 7] = np.nan
    mask = np.ones((2, 3, 4), bool)
    mask[1] = False
    seed_mask = np.zeros_like(mask)
    seed_mask[0, 1, :2] = True
    series = _ar(rng, 100, 1)[:, 0]
    keep = rng.random(100) > 0.2
    keep[7] = True  # the NaN of voxel (0, 0, 2) is in a kept volume
    res = rest.seed_maps(data, {"s": series, "m": seed_mask}, mask, keep, dof_used=2)
    mean = data[0, 1, :2].mean(axis=0)
    for i, seed in enumerate((series, mean)):
        one = rest.effective_dof(seed, data[0, 2, 3], keep, 2)
        np.testing.assert_allclose(res.r[i, 0, 2, 3], one.r)
        np.testing.assert_allclose(res.z[i, 0, 2, 3], one.z)
        np.testing.assert_allclose(res.n_eff[i, 0, 2, 3], one.n_eff)
    for arr in (res.r, res.z, res.n_eff):
        assert np.isnan(arr[:, 1]).all() and np.isnan(arr[:, 0, 0, 1:3]).all()
    assert res.record()["seeds"][1]["seed_voxels"] == 2
    json.dumps(res.record(), allow_nan=False)
    outside = np.zeros_like(mask)
    outside[1, 0, 0] = True
    with pytest.raises(ValueError, match="'far' is outside the mask"):
        rest.seed_maps(data, {"far": outside}, mask)
    flat = np.zeros_like(mask)
    flat[0, 0, 1] = True
    with pytest.raises(ValueError, match="'flat' has no value"):
        rest.seed_maps(data, {"flat": flat}, mask)
    with pytest.raises(ValueError, match="'c' has no value"):
        rest.seed_maps(data, {"c": np.ones(100)}, mask)


@pytest.mark.parametrize("a", [0.0, 0.8, 0.97])
@pytest.mark.parametrize("gaps", [False, True])
def test_seed_maps_n_eff_agrees_with_effective_dof(a, gaps):
    # a = 0.97 keeps sums running past the lags that seed_maps computes one by one
    rng = np.random.default_rng(12)
    n, nvox = 600, 40
    data = _ar(rng, n, nvox, a=a).T.astype(np.float32).reshape(nvox, 1, 1, n)
    keep = np.ones(n, bool)
    if gaps:
        keep = rng.random(n) > 0.2
        keep[200:260] = False
    seeds = [data[0, 0, 0].astype(float), _ar(rng, n, 1, a=a)[:, 0]]
    res = rest.seed_maps(data, seeds, keep=keep, dof_used=4)
    for s, seed in enumerate(seeds):
        want = [rest.effective_dof(seed, data[v, 0, 0], keep, 4).n_eff for v in range(nvox)]
        np.testing.assert_allclose(res.n_eff[s, :, 0, 0], want, rtol=1e-4)


def test_seed_maps_full_size_time_and_memory(request):
    rng = np.random.default_rng(7)
    data = rng.standard_normal((96, 96, 24, 900), dtype=np.float32)
    seeds = [data[10 * i, 40, 12].astype(float) for i in range(1, 6)]
    mask = np.ones(data.shape[:3], bool)
    start = time.perf_counter()
    res = rest.seed_maps(data, seeds, mask)
    seconds = time.perf_counter() - start
    del res
    tracemalloc.start()
    res = rest.seed_maps(data, seeds, mask)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    output = res.r.nbytes + res.z.nbytes + res.n_eff.nbytes
    megabytes = (peak - output) / 1e6
    line = ("R5 seed_maps 5 x 96x96x24x900: %.1f s, %.0f MB besides input and output"
            % (seconds, megabytes))
    _last_line(request, line)
    assert seconds < 15, line
    assert megabytes < 400, line


def test_homotopic_names_and_pairs():
    names = ["S1_L", "S1_R", "l_M1", "R_M1", "Left Hippocampus", "right hippocampus",
             "CPu_L", "midline", "bright"]
    res = rest.matrix(np.random.default_rng(8).standard_normal((60, len(names))))
    res.names[:] = names
    out = rest.homotopic(res)
    assert [(p["left"], p["right"]) for p in out.pairs] == [
        ("S1_L", "S1_R"), ("l_M1", "R_M1"), ("Left Hippocampus", "right hippocampus")]
    assert out.unpaired == ["CPu_L", "midline", "bright"]
    assert out.pairs[0]["z"] == res.z[0, 1] and out.pairs[0]["n_eff"] == res.n_eff[0, 1]
    given = rest.homotopic(res, pairs=[("midline", "bright")])
    assert given.pairs[0]["r"] == res.r[7, 8] and len(given.unpaired) == 7
    with pytest.raises(ValueError):
        rest.homotopic(res, pairs=[("midline", "nothing")])
    json.dumps(out.record(), allow_nan=False)


SIDE_FORMS = ("SSp-bfd_%s", "%s_SSp-bfd", "SSp-bfd-%s", "SSp-bfd %s", "SSp-bfd.%s", "%s-SSp-bfd")


def test_side_forms_have_one_key():
    for form in SIDE_FORMS:
        for hand in "LRlr":
            assert rest._side(form % hand) == (hand.lower(), "ssp bfd"), form % hand
    assert rest._side("Left SSp-bfd") == rest._side("SSp-bfd left") == ("l", "ssp bfd")


@pytest.mark.parametrize("name", ["VAL", "MDl", "AON", "GRN", "VISl", "VISrl", "L", "R", "RSPd",
                                  "S1.LX", "layer", "bright-spot"])
def test_names_without_a_side(name):
    assert rest._side(name) is None


def test_names_read_before_keep_their_side():
    # side and key as they were read before the forms with "-", " " and "."
    for name, side in (("S1_L", ("l", "s1")), ("r_M1", ("r", "m1")), ("L_x-R", ("l", "x r")),
                       ("a-L_R", ("r", "a l")), ("left x-R", ("l", "x r")),
                       ("Right.Hippocampus", ("r", "hippocampus")), ("x R left", ("l", "x r"))):
        assert rest._side(name) == side, name


def test_homotopic_reads_the_allen_names():
    names = ["SSp-bfd-L", "SSp-bfd-R", "RSPd-L", "VISl-R", "VISl-L", "VAL-R", "layer-l"]
    res = rest.matrix(np.random.default_rng(8).standard_normal((60, len(names))))
    res.names[:] = names
    out = rest.homotopic(res)
    assert [(p["name"], p["left"], p["right"]) for p in out.pairs] == [
        ("ssp bfd", "SSp-bfd-L", "SSp-bfd-R"), ("visl", "VISl-L", "VISl-R")]
    assert out.unpaired == ["RSPd-L", "VAL-R", "layer-l"]
    assert out.pairs[1]["r"] == res.r[4, 3]


def test_join_scans_by_hand():
    rng = np.random.default_rng(9)
    labels = np.arange(1, 4).reshape(3, 1, 1)
    one = rest.region_series(rng.standard_normal((3, 1, 1, 100)), labels, ["a", "b", "c"])
    two = rest.region_series(rng.standard_normal((3, 1, 1, 200)), labels, ["b", "a", "d"])
    a = rest.matrix(one, tr=1.5)
    b = rest.matrix(two, tr=1.5)
    short = rest.matrix(one, dof_used=99, tr=1.5)
    out = rest.join_scans({"a": a, "b": b, "short": short})
    assert out.names == ["a", "b", "c", "d"]
    wa, wb = a.n_eff[0, 1] - 3, b.n_eff[1, 0] - 3
    z = (wa * a.z[0, 1] + wb * b.z[1, 0]) / (wa + wb)
    np.testing.assert_allclose(out.z[0, 1], z)
    np.testing.assert_allclose(out.r[0, 1], math.tanh(z))
    np.testing.assert_allclose(out.se[0, 1], 1 / math.sqrt(wa + wb))
    np.testing.assert_allclose(out.z[0, 2], a.z[0, 2])
    np.testing.assert_allclose(out.z[0, 3], b.z[1, 2])
    assert np.isnan(out.z[2, 3]) and np.isnan(out.se[2, 3])
    assert out.info["scans_used"] == 2
    np.testing.assert_allclose(out.info["minutes"], 300 * 1.5 / 60)
    assert out.info["left_out_scans"][0]["scan"] == "short"
    assert out.info["left_out_scans"][0]["reason"] == "n_eff below 4 in every pair"
    json.dumps(out.record(), allow_nan=False)


def test_spectra_sinusoid_and_unit_variance():
    tr, n, amp = 2.0, 200, 3.0
    t = np.arange(n) * tr
    x = amp * np.sin(2 * np.pi * 10 / (n * tr) * t) + 7
    res = rest.spectra(x, tr)
    df = 1 / (n * tr)
    np.testing.assert_allclose(res.power[:, 0].sum() * df, amp**2 / 2)
    for length in (101, 102):
        y = np.random.default_rng(10).standard_normal(length)
        got = rest.spectra(y, tr).power.sum() / (length * tr)
        np.testing.assert_allclose(got, y.var())
    keep = np.ones(n, bool)
    keep[[0, 5, 6]] = False
    held = rest.spectra(x, tr, keep)
    filled = np.interp(np.arange(n), np.arange(n)[keep], x[keep])
    np.testing.assert_allclose(held.power.sum() * df, filled.var())
    assert held.interpolated_share == pytest.approx(3 / n)
    json.dumps(held.record(), allow_nan=False)


def test_left_out_volumes_do_not_matter():
    rng = np.random.default_rng(11)
    data = rng.standard_normal((3, 2, 2, 80))
    labels = np.repeat(np.arange(1, 4), 4).reshape(3, 2, 2)
    keep = rng.random(80) > 0.25
    other = data.copy()
    other[..., ~keep] = 1e6
    other[0, ..., ~keep] = np.nan

    def run(d):
        series = rest.region_series(d, labels, keep=keep)
        maps = rest.seed_maps(d, [labels == 1], keep=keep)
        np.testing.assert_array_equal(np.isnan(series.series).all(axis=1), ~keep)
        return [rest.matrix(series).record(), rest.partial_matrix(series).record(),
                rest.spectra(series, 1.0).record(), maps.record(), maps.z, maps.n_eff]

    first, second = run(data), run(other)
    assert first[:4] == second[:4]
    np.testing.assert_array_equal(first[4], second[4])
    np.testing.assert_array_equal(first[5], second[5])


def test_records_name_confirmed_sources():
    series = np.random.default_rng(0).standard_normal((100, 3))
    partial = rest.partial_matrix(series).info["literature"]
    assert "10.1016/S0047-259X(03)00096-4" in partial["shrinkage"]
    assert "10.1016/j.neuroimage.2005.12.057" in partial["partial"]
    assert "10.1029/TM003i001p00013" in rest.spectra(series, 1.0).record()["literature"]
    pairs = rest.homotopic(rest.matrix(series, tr=1.0), pairs=[])
    assert "10.1523/JNEUROSCI.2612-10.2010" in pairs.record()["literature"]
