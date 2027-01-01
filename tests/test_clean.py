import json
import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled
from brkraw_fmri import clean as cl

N, TR = 200, 2.0
STEP = 1.0 / (N * TR)  # 0.0025 Hz
T = np.arange(N) * TR


def wave(k, phase=0.3):
    return np.sin(2 * np.pi * k * STEP * T + phase)


def cosine(m):
    """Column m of the type II discrete cosine transform; frequency m * STEP / 2."""
    return np.cos(np.pi * m * (2 * np.arange(N) + 1) / (2 * N))


def noise(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def direct(y, columns):
    """Least squares on the full matrix; the residual plus the mean."""
    beta = np.linalg.lstsq(columns, y.T, rcond=None)[0]
    return y - (columns @ beta).T + y.mean(axis=1, keepdims=True)


@pytest.mark.parametrize("flt, kept, lost", [
    (cl.Filter("high", low=20 * STEP), (40, 41, 140), (1, 3, 39)),
    (cl.Filter("low", high=40 * STEP), (3, 80), (81, 180, 199)),
    (cl.Filter("band", low=10 * STEP, high=40 * STEP), (20, 51, 80), (19, 81, 199)),
    (cl.Filter("none", notch=[(50 * STEP, 4 * STEP)]), (95, 105, 21), (96, 101, 104)),
    (cl.Filter("band", 10 * STEP, 80 * STEP, [(50 * STEP, 4 * STEP)]), (20, 95, 105), (19, 100, 181)),
])
def test_filter_keeps_and_removes(flt, kept, lost):
    want = 10.0 + sum(cosine(m) for m in kept)
    data = (want + sum(cosine(m) for m in lost))[None, :]
    out = cl.clean(data, cl.build_model(N, TR, flt, drift=None)).data
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], want, atol=1e-5, rtol=0)


def test_one_cosine_column_per_removed_frequency():
    model = cl.build_model(N, TR, cl.Filter("low", high=40 * STEP), drift=None)
    assert model.groups.count("filter") == 199 - 80
    assert model.rank == np.linalg.matrix_rank(model.columns) and not model.dropped
    np.testing.assert_allclose(model.columns[:, 1], cosine(81), atol=1e-12)


@pytest.mark.parametrize("flt", [cl.Filter("high", low=0.01), cl.Filter("band", 0.01, 0.1)])
def test_drift_does_not_ring_at_the_ends(flt):
    ramp = 10.0 * np.arange(N) / (N - 1)
    want = cosine(60)
    y = (100 + ramp + want)[None, :]
    out = cl.clean(y, cl.build_model(N, TR, flt, drift=None)).data[0] - y.mean()
    ends = np.r_[0:10, N - 10:N]
    assert np.abs(out - want)[ends].max() < 0.5
    # the same removed band with sines and cosines of the Fourier frequencies does ring
    columns = [np.ones(N)]
    for k in range(1, N // 2):
        if k * STEP < flt.low or (flt.high is not None and k * STEP > flt.high):
            columns += [np.cos(2 * np.pi * k * STEP * T), np.sin(2 * np.pi * k * STEP * T)]
    fourier = direct(y, np.column_stack(columns))[0] - y.mean()
    assert np.abs(fourier - want)[ends].max() > 3.0


@pytest.mark.parametrize("n", [200, 900])
@pytest.mark.parametrize("hz, gain", [(0.004, 0), (0.008, 0), (0.08, 1), (0.1, 1), (0.22, 0)])
def test_plain_sines_well_inside_and_outside_the_band(n, hz, gain):
    """Within 5 % at every phase in 900 volumes, within 10 % in 200."""
    # A shorter run has a wider frequency step, so more of a sine that is not a column of the basis
    # leaks into its neighbors: the usual spectral leakage, hence a limit per run length.
    limit = {200: 0.10, 900: 0.05}[n]
    model = cl.build_model(n, TR, cl.Filter("band", 0.02, 0.15), drift=None)
    misses = []
    for degrees in range(0, 181, 15):
        sine = np.sin(2 * np.pi * hz * TR * np.arange(n) + np.radians(degrees))
        out = cl.clean((10 + sine)[None, :], model).data[0] - (10 + sine).mean()
        error = np.std(out - gain * (sine - sine.mean())) / np.std(sine)
        if not error < limit:
            misses.append("%g Hz, phase %d degrees: %.4f" % (hz, degrees, error))
    assert not misses, "; ".join(misses)


def edge_mean_line(row, used, m):
    """Step (1) written out gap by gap; the values of ``row`` where not ``used`` are not read."""
    out = np.where(used, row, 0.0)
    steps = np.diff(np.r_[1, used.astype(int), 1])
    for a, b in zip(np.flatnonzero(steps == -1), np.flatnonzero(steps == 1)):
        left, right = np.arange(max(0, a - m), a), np.arange(b, min(used.size, b + m))
        left, right = left[used[left]], right[used[right]]
        lo = row[left if left.size else right].mean()
        hi = row[right if right.size else left].mean()
        u = np.arange(1, b - a + 1) / (b - a + 1)
        out[a:b] = lo * (1 - u) + hi * u
    return out


def four_steps(y, leave_out, flt, motion, extra, tr=TR, m=1):
    """The order for volumes left out with a filter (drift 1), written out with least squares."""
    used = np.ones(N, dtype=bool)
    used[leave_out] = False
    first = np.column_stack([np.ones(N), np.linspace(-1, 1, N)]
                            + [cosine(k) for k in np.flatnonzero(flt.removed(tr, N))])

    def filtered(rows):
        rows = np.array([edge_mean_line(row, used, m) for row in rows])
        return (rows - (first @ np.linalg.lstsq(first, rows.T, rcond=None)[0]).T)[:, used]

    data = filtered(y)
    nuisance = filtered(np.column_stack([motion, extra]).T)
    columns = np.column_stack([np.ones(used.sum()), nuisance.T])
    return data - (columns @ np.linalg.lstsq(columns, data.T, rcond=None)[0]).T


@pytest.mark.parametrize("keep_mean", [True, False])
@pytest.mark.parametrize("scale", ["none", "percent", "zscore"])
def test_left_out_volume_holds_the_mean_on_the_scale_of_its_neighbors(keep_mean, scale):
    out_at = [0, 17, 150]
    y = 100 + noise(23, 3, N)
    model = cl.build_model(N, TR, cl.Filter("band", 0.01, 0.1), 1, noise(24, N, 6), None, out_at)
    out = cl.clean(y, model, keep_mean=keep_mean, scale=scale).data
    used = np.setdiff1d(np.arange(N), out_at)
    if keep_mean and scale == "none":
        means = y[:, used].mean(axis=1)[:, None]
        np.testing.assert_allclose(out[:, out_at], np.repeat(means, len(out_at), axis=1),
                                   rtol=1e-6)
    else:
        np.testing.assert_array_equal(out[:, out_at], 0.0)  # exactly 0: the mean is removed
        np.testing.assert_allclose(out[:, used].astype(float).mean(axis=1), 0, atol=1e-4)


@pytest.mark.parametrize("kwargs, text", [
    (dict(kind="all"), "kind"),
    (dict(kind="high"), "low"),
    (dict(kind="low"), "high"),
    (dict(kind="band", low=0.01), "high"),
    (dict(kind="high", low=0.01, high=0.1), "high"),
    (dict(kind="high", low=-1), "low"),
    (dict(kind="band", low=0.1, high=0.1), "low"),
    (dict(notch=[0.1]), "notch"),
    (dict(notch=[(0.1, 0)]), "notch width"),
])
def test_filter_values_refused(kwargs, text):
    with pytest.raises(ValueError, match="^%s: got" % text):
        cl.Filter(**kwargs)


@pytest.mark.parametrize("flt, text", [
    (cl.Filter("high", low=0.25), "low"),
    (cl.Filter("low", high=0.3), "high"),
    (cl.Filter("band", low=0.02, high=0.02 + STEP / 4), "high"),
    (cl.Filter(notch=[(0.249, 0.01)]), "notch"),
    (cl.Filter(notch=[(0.001, 0.01)]), "notch"),
])
def test_filter_does_not_fit_the_run(flt, text):
    with pytest.raises(ValueError, match="^%s: got" % text):
        flt.removed(TR, N)


def test_describe_and_response():
    flt = cl.Filter("band", 0.01, 0.1)
    assert flt.describe(TR, N) == (
        "The filter keeps 0.01 to 0.1 Hz (100 to 10 s per cycle): 73 of the 199 frequencies of this "
        "run are kept and 126 removed, with a frequency step of 0.00125 Hz.")
    freqs, gain = cl.response(TR, N, flt)
    assert freqs.size == N and freqs[1] == pytest.approx(0.00125) and gain[0] == 1
    assert int(gain[1:].sum()) == 73 and set(gain) == {0.0, 1.0}
    assert "except 0.12 to 0.13 Hz" in cl.Filter(notch=[(0.125, 0.01)]).describe(TR, N)


def test_one_model_equals_direct_least_squares():
    motion = np.cumsum(noise(1, N, 24), axis=0) * 0.01
    extra = noise(2, N, 2)
    y = 100 + noise(3, 5, N) + (motion[:, :3] @ noise(4, 3, 5)).T
    flt = cl.Filter("band", 0.01, 0.1)
    model = cl.build_model(N, TR, flt, 2, motion, extra)
    waves = [cosine(m) for m in np.flatnonzero(flt.removed(TR, N))]
    x = np.linspace(-1, 1, N)
    full = np.column_stack([np.ones(N), x, x ** 2, motion, extra] + waves)
    np.testing.assert_allclose(cl.clean(y, model).data, direct(y, full), atol=1e-5, rtol=0)
    assert model.dof == N - model.rank == N - np.linalg.matrix_rank(model.columns)


def test_filtered_motion_does_not_come_back():
    motion = np.cumsum(noise(5, N, 6), axis=0)
    y = 50 + noise(6, 3, N) + (motion @ noise(7, 6, 3)).T
    flt = cl.Filter("high", low=10 * STEP)
    out = cl.clean(y, cl.build_model(N, TR, flt, None, motion)).data.astype(float)
    out -= out.mean(axis=1, keepdims=True)
    removed = np.column_stack([cosine(m) for m in np.flatnonzero(flt.removed(TR, N))])
    assert np.abs(out @ removed).max() / N < 1e-5
    assert np.abs(out @ (motion - motion.mean(axis=0))).max() / N < 1e-4


@pytest.mark.parametrize("flt", [cl.Filter("high", low=0.01), cl.Filter("band", 0.01, 0.1)])
def test_left_out_values_do_not_matter(flt):
    motion = noise(8, N, 6)
    out_at = [0, 17, 18, 19, 150]
    y = 100 + noise(9, 4, N)
    other = y.copy()
    other[:, out_at] = 1e6
    other[0, 17] = np.nan
    model = cl.build_model(N, TR, flt, 1, motion, None, out_at)
    a, b = cl.clean(y, model), cl.clean(other, model)
    np.testing.assert_allclose(a.data, b.data, atol=1e-6, rtol=0)
    assert a.censor.dtype == bool and list(np.flatnonzero(~a.censor)) == out_at
    assert a.record["censor"] == a.censor.tolist()
    assert b.record["clean"]["not_finite_voxels"] == 0
    used = a.censor
    means = y[:, used].mean(axis=1)[:, None]
    np.testing.assert_allclose(a.data[:, out_at], np.repeat(means, len(out_at), axis=1), rtol=1e-6)
    # nor do the values of the motion columns there
    moved = motion.copy()
    moved[out_at] = 1e6
    moved[17] = np.nan
    again = cl.clean(y, cl.build_model(N, TR, flt, 1, moved, None, out_at)).data
    np.testing.assert_allclose(again, a.data, atol=1e-6, rtol=0)
    assert model.rank == np.linalg.matrix_rank(model.columns)
    # what mean, filter and drift leave of all volumes, the share kept, minus the motion columns
    free = N - 1 - 1 - model.groups.count("filter")
    assert model.dof == free * (N - len(out_at)) // N - 6
    flags = np.isin(np.arange(N), out_at)
    for given in (np.eye(N)[:, out_at], flags):
        assert list(cl.build_model(N, TR, leave_out=given).left_out) == list(flags)


@pytest.mark.parametrize("flt", [cl.Filter("high", low=0.01), cl.Filter("band", 0.01, 0.1),
                                 cl.Filter(notch=[(0.05, 0.01)])])
def test_left_out_with_a_filter_interpolates_for_the_filter_only(flt):
    motion, extra = np.cumsum(noise(30, N, 6), axis=0), noise(31, N, 2)
    out_at = [0, 1, 17, 90, 91, 92, 199]
    y = 100 + noise(32, 4, N)
    used = np.setdiff1d(np.arange(N), out_at)
    res = cl.clean(y, cl.build_model(N, TR, flt, 1, motion, extra, out_at), keep_mean=False)
    np.testing.assert_allclose(res.data[:, used], four_steps(y, out_at, flt, motion, extra),
                               atol=1e-5, rtol=0)
    np.testing.assert_array_equal(res.data[:, out_at], 0.0)
    assert res.record["interpolated_volumes"] == len(out_at)
    assert "interpolation" in res.record["left_out_way"]


def test_edge_means_counted_by_hand():
    """m = 3: gaps at both ends and in the middle, two of them with one kept volume between."""
    used = np.ones(14, dtype=bool)
    used[[0, 1, 4, 5, 7, 12, 13]] = False
    kept = np.array([3.0, 6.0, 12.0, 30.0, 9.0, 15.0, 21.0])  # volumes 2, 3, 6, 8, 9, 10, 11
    # edge means: before volume 2: 4.5; 3 and 6: 4.5 and 21; 6 and 8: 12 and 18; after 11: 15
    want = [4.5, 4.5, 3, 6, 10, 15.5, 12, 15, 30, 9, 15, 21, 15, 15]
    assert cl._edge_volumes(1 / 3) == 3
    np.testing.assert_allclose(cl._interpolate(kept, used, 3), want, rtol=1e-12)
    two = cl._interpolate(np.stack([kept, -kept]), used, 3)
    np.testing.assert_allclose(two, [want, np.negative(want)], rtol=1e-12)


@pytest.mark.parametrize("tr", [0.7, 1.0, 2.0])
def test_one_edge_volume_is_the_old_formula_bit_for_bit(tr):
    used = noise(40, N) > -0.8
    used[[0, -1]] = False
    values = noise(41, 3, int(used.sum()))
    at, t = np.flatnonzero(used), np.arange(N)
    j = np.clip(np.searchsorted(at, t, side="right") - 1, 0, at.size - 2)
    w = np.clip((t - at[j]) / (at[j + 1] - at[j]), 0.0, 1.0)
    old = values[..., j] * (1.0 - w) + values[..., j + 1] * w
    np.testing.assert_array_equal(cl._interpolate(values, used, cl._edge_volumes(tr)), old)


def test_short_tr_data_and_columns_use_the_edge_means():
    tr, flt = 0.25, cl.Filter("band", 0.05, 0.4)  # m = 4
    motion, extra = np.cumsum(noise(42, N, 6), axis=0), noise(43, N, 2)
    out_at = [0, 1, 17, 19, 90, 91, 92, 199]
    used = np.setdiff1d(np.arange(N), out_at)
    y = 100 + noise(44, 4, N)
    model = cl.build_model(N, tr, flt, 1, motion, extra, out_at)
    res = cl.clean(y, model, keep_mean=False)
    want = four_steps(y, out_at, flt, motion, extra, tr, 4)
    np.testing.assert_allclose(res.data[:, used], want, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(res.data[:, out_at], 0.0)
    y[:, out_at] = 1e6
    motion[out_at] = 1e6
    again = cl.clean(y, cl.build_model(N, tr, flt, 1, motion, extra, out_at), keep_mean=False)
    np.testing.assert_allclose(again.data, res.data, atol=1e-6, rtol=0)


def test_record_names_the_edge_volumes_and_old_records():
    flt = cl.Filter("band", 0.05, 0.2)
    for tr, m in ((0.25, 4), (2.0, 1)):
        record = cl.build_model(N, tr, flt, leave_out=[5]).record()
        assert record["edge_volumes"] == m
        assert ("linear interpolation for the filter, from the mean of the kept volumes within "
                "1 s of each edge") in record["left_out_way"]
        assert cl.from_record(record).record() == record
        del record["edge_volumes"]
        if m == 1:
            assert cl.from_record(record).record()["edge_volumes"] == 1
        else:
            with pytest.raises(ValueError, match="^record: made by an earlier version"):
                cl.from_record(record)
    record = cl.build_model(N, 0.25, leave_out=[5]).record()  # no filter: no interpolation
    assert record.pop("edge_volumes") == 0
    assert cl.from_record(record).filter_basis is None


def stretches(n, tr, seed):
    """Kept volumes of a run with 20 % left out in stretches of 2 to 8 s."""
    g = np.random.default_rng([seed, n])
    used = np.ones(n, dtype=bool)
    while (~used).sum() < 0.2 * n:
        at = g.integers(0, n)
        used[at:at + int(round(g.uniform(2, 8) / tr))] = False
    return used


def spread_of_r(n, tr, used, pairs):
    """SD of r between unrelated noise after build_model and clean, band 0.01 to 0.1 Hz."""
    y = np.random.default_rng([1, n]).standard_normal((2 * pairs, n)).astype(np.float32)
    model = cl.build_model(n, tr, cl.Filter("band", 0.01, 0.1), 1, leave_out=~used)
    d = cl.clean(y, model, keep_mean=False).data[:, used].astype(float)
    d -= d.mean(axis=1, keepdims=True)
    d /= np.sqrt((d ** 2).sum(axis=1, keepdims=True))
    return (d[:pairs] * d[pairs:]).sum(axis=1).std(), model.dof


def test_edge_means_lower_the_spread_of_r_at_a_short_tr(monkeypatch):
    tr, n = 0.1, 6000  # 10 min
    used = stretches(n, tr, 0)
    edge, _ = spread_of_r(n, tr, used, 200)
    monkeypatch.setattr(cl, "_edge_volumes", lambda _tr: 1)
    one, _ = spread_of_r(n, tr, used, 200)
    assert edge <= 0.9 * one


def test_degrees_of_freedom_with_volumes_left_out_and_a_filter():
    """10 min, 20 % left out: 108 frequencies besides the drift, 0.8 of them, at every TR."""
    flt = cl.Filter("band", 0.01, 0.1)
    for tr, n in ((1.0, 600), (1.5, 400), (2.0, 300), (3.0, 200)):
        model = cl.build_model(n, tr, flt, 1, leave_out=np.arange(0, n, 5))
        assert model.dof == model.record()["degrees_of_freedom"] == 86, tr
        assert not model.warnings
        # motion columns are taken off whole
        assert cl.build_model(n, tr, flt, 1, noise(50, n, 6), None,
                              np.arange(0, n, 5)).dof == 80
    for tr, n in ((0.1, 6000), (1.0, 600)):
        assert cl.build_model(n, tr, flt, 1, leave_out=~stretches(n, tr, 2)).dof > 80
    few = cl.build_model(600, 1.0, flt, 1, None, noise(51, 600, 70), np.arange(0, 600, 5))
    assert few.dof == 16 and "of the 108 that mean, filter and drift leave" in few.warnings[0]


def test_own_columns_that_take_all_that_is_left_are_refused():
    out_at = np.arange(0, 600, 5)
    with pytest.raises(ValueError, match="take 492 and leave 108, of which the 480 kept volumes "
                                         "give 86, and motion and own columns take 86; .*extra 86"):
        cl.build_model(600, 1.0, cl.Filter("band", 0.01, 0.1), 1, None, noise(52, 600, 86), out_at)


def test_spread_of_r_fits_the_degrees_of_freedom():
    spread, dof = spread_of_r(600, 1.0, stretches(600, 1.0, 3), 2000)
    assert spread == pytest.approx(1.0 / np.sqrt(dof), rel=0.2)


def test_speed_at_a_short_tr():
    n, tr = 6000, 0.1
    motion, y = noise(53, n, 24), noise(54, 400, n).astype(np.float32)
    used = stretches(n, tr, 4)
    began = time.perf_counter()
    model = cl.build_model(n, tr, cl.Filter("band", 0.01, 0.1), 1, motion, None, ~used)
    built = time.perf_counter() - began
    out = cl.clean(y, model, n_jobs=2).data
    took = time.perf_counter() - began
    print("build %.1f s, build and clean %.1f s" % (built, took))
    assert np.isfinite(out).all()
    assert took < 20


def test_left_out_without_a_filter_is_one_fit_on_the_kept_volumes():
    motion = np.cumsum(noise(33, N, 6), axis=0)
    out_at = [0, 17, 90, 91, 199]
    y = 100 + noise(34, 4, N)
    used = np.setdiff1d(np.arange(N), out_at)
    res = cl.clean(y, cl.build_model(N, TR, None, 1, motion, None, out_at), keep_mean=False)
    columns = np.column_stack([np.ones(N), np.linspace(-1, 1, N), motion])[used]
    want = y[:, used] - (columns @ np.linalg.lstsq(columns, y[:, used].T, rcond=None)[0]).T
    np.testing.assert_allclose(res.data[:, used], want, atol=1e-5, rtol=0)
    assert res.record["interpolated_volumes"] == 0
    assert res.record["left_out_way"] == "one fit on the kept volumes"
    assert cl.build_model(N, TR).record()["left_out_way"] == "no volumes left out: one fit"


def test_connectivity_after_censoring_beats_one_fit_without_the_rows():
    """Synthetic pairs as in censor_compare.py of the site notes: 20 % of 200 volumes, rho 0.3."""
    pairs, flt = 60, cl.Filter("band", 0.02, 0.15)
    gone = flt.removed(TR, N)
    scale = np.sqrt(2.0 / N)
    inside = np.column_stack([cosine(m) * scale for m in range(1, N) if not gone[m]])
    outside = np.column_stack([cosine(m) * scale for m in range(1, N) if gone[m]])

    def corr(rows):
        z = rows - rows.mean(axis=1, keepdims=True)
        a, b = z[:pairs], z[pairs:]
        return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))

    new, old = [], []
    for rep in range(8):
        g = np.random.default_rng([rep, N])
        s = inside @ g.standard_normal((inside.shape[1], 3 * pairs))
        s /= s.std(0)
        shared = np.sqrt(0.3) * s[:, :pairs]
        signal = np.hstack([shared + np.sqrt(0.7) * s[:, pairs:2 * pairs],
                            shared + np.sqrt(0.7) * s[:, 2 * pairs:]])
        e = g.standard_normal((N + 50, 2 * pairs))
        for i in range(1, N + 50):
            e[i] += 0.4 * e[i - 1]
        real = signal + e[50:] / e[50:].std(0)
        keep = np.ones(N, dtype=bool)
        while (~keep).sum() < 0.2 * N:
            at = g.integers(0, N - 4)
            keep[at:at + g.integers(1, 5)] = False
        motion = np.cumsum(g.standard_normal((N, 6)), 0)
        motion = (motion - motion.mean(0)) / motion.std(0)
        y = real + motion @ g.normal(0, 0.5, (6, 2 * pairs))
        bad = int((~keep).sum())
        y[~keep] += 5 * g.standard_normal((bad, 1)) + g.standard_normal((bad, 2 * pairs))
        truth = corr((inside @ (inside.T @ real)).T)
        res = cl.clean(y.T, cl.build_model(N, TR, flt, 1, motion, None, ~keep), keep_mean=False)
        new.append(corr(res.data[:, keep].astype(float)) - truth)
        columns = np.column_stack([np.ones(N), np.linspace(-1, 1, N), outside, motion])[keep]
        rest = y[keep] - columns @ np.linalg.lstsq(columns, y[keep], rcond=None)[0]
        old.append(corr(rest.T) - truth)
    assert np.sqrt(np.mean(np.square(new))) < np.sqrt(np.mean(np.square(old)))


def test_bad_columns_are_named():
    motion = noise(10, N, 6)
    motion[:, 1] = 3.0
    motion[:, 2] = 2 * motion[:, 0] + 1
    motion[5, 3] = np.nan
    model = cl.build_model(N, TR, motion=motion)
    assert {d["name"]: d["reason"] for d in model.dropped} == {
        "ty": "constant", "tz": "collinear", "rx": "not finite"}
    assert np.isfinite(model.columns).all() and "tz (collinear)" in model.warnings[0]
    assert model.rank == np.linalg.matrix_rank(model.columns)
    # a value that is not finite in a volume left out does not matter
    assert "rx" in cl.build_model(N, TR, motion=motion, leave_out=[5]).names


def test_degrees_of_freedom():
    model = cl.build_model(30, TR, drift=1, extra=noise(11, 30, 12))
    assert model.dof == 16 and "degrees of freedom" in model.warnings[0]
    with pytest.raises(ValueError, match="mean 1, drift 1, motion 24, left_out 5"):
        cl.build_model(30, TR, drift=1, motion=noise(12, 30, 24), leave_out=range(5))


def test_voxels_without_a_scale_are_nan():
    y = np.tile([1.0, -1.0], N // 2)[None, :]  # mean 0: no percent
    res = cl.clean(y, cl.build_model(N, TR, drift=0), scale="percent")
    assert np.isnan(res.data).all() and res.record["clean"]["unscalable_voxels"] == 1


def test_scale_mask_and_bad_voxels():
    y = 200 + noise(13, 2, 3, 2, N)
    y[0, 0, 0] = 7.0
    y[0, 0, 1, 3] = np.nan
    before = y.copy()
    mask = np.ones((2, 3, 2), dtype=bool)
    mask[1, 2, 1] = False
    model = cl.build_model(N, TR, drift=0)
    res = cl.clean(y, model, mask=mask, scale="percent")
    np.testing.assert_array_equal(y, before)
    assert res.record["clean"]["constant_voxels"] == 1
    assert res.record["clean"]["not_finite_voxels"] == 1
    for bad in ((0, 0, 0), (0, 0, 1), (1, 2, 1)):
        assert np.isnan(res.data[bad]).all()
    assert np.isfinite(res.data[1, 0, 0]).all()
    mean = y[1, 0, 0].mean()
    np.testing.assert_allclose(res.data[1, 0, 0], 100 * (y[1, 0, 0] - mean) / mean, atol=1e-5)
    z = cl.clean(y, model, scale="zscore").data[1, 0, 0]
    assert z.std() == pytest.approx(1, abs=1e-5) and abs(z.mean()) < 1e-5
    assert abs(cl.clean(y, model, keep_mean=False).data[1, 0, 0].mean()) < 1e-5


def test_blocks_jobs_and_layout_change_nothing(monkeypatch):
    y = (10 + noise(14, 4, 5, 3, N)).astype(np.float32)
    model = cl.build_model(N, TR, cl.Filter("band", 0.01, 0.1), 3, noise(15, N, 12), leave_out=[4])
    mask = noise(16, 4, 5, 3) > -0.5
    whole = cl.clean(y, model, mask=mask).data
    monkeypatch.setattr(cl, "_BLOCK_BYTES", 8 * N * 14)
    for data, jobs in ((y, None), (y, 3), (np.asfortranarray(y), 2)):
        np.testing.assert_allclose(cl.clean(data, model, mask=mask, n_jobs=jobs).data, whole,
                                   atol=1e-6, rtol=0)
    np.testing.assert_allclose(cl.clean(y.reshape(-1, N), model, mask=mask.ravel()).data,
                               whole.reshape(-1, N), atol=1e-6, rtol=0)


@pytest.mark.parametrize("jobs", [None, 2])
def test_progress_and_cancel(monkeypatch, jobs):
    monkeypatch.setattr(cl, "_BLOCK_BYTES", 8 * N * 4)
    y = noise(17, 40, N)
    model = cl.build_model(N, TR)
    seen = []
    cl.clean(y, model, progress=lambda label, f: seen.append(f), n_jobs=jobs)
    assert seen == sorted(seen) and seen[-1] == 1.0
    stop = threading.Event()
    with pytest.raises(Cancelled):
        cl.clean(y, model, progress=lambda label, f: stop.set() if f > 0 else None,
                 cancel=stop, n_jobs=jobs)


def test_extra_memory_is_bounded():
    y = noise(18, 20000, N).astype(np.float32)
    model = cl.build_model(N, TR, cl.Filter("band", 0.01, 0.1))
    tracemalloc.start()
    try:
        out = cl.clean(y, model).data
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak - out.nbytes < 300e6


def test_record_round_trip():
    motion = noise(19, N, 6)
    extra = {"csf": noise(20, N), "wm": noise(21, N)}
    model = cl.build_model(N, TR, cl.Filter("band", 0.01, 0.1, [(0.05, 0.01)]), 2, motion, extra, [3])
    record = json.loads(json.dumps(cl.clean(noise(22, 2, N), model).record))
    again = cl.from_record(record, motion, extra)
    np.testing.assert_array_equal(again.columns, model.columns)
    assert again.names == model.names and again.record() == model.record()
    assert record["columns_per_group"]["motion"] == 6 and record["versions"]["numpy"]
    table = np.column_stack([extra["csf"], extra["wm"]])
    np.testing.assert_array_equal(cl.from_record(record, motion, table).columns, model.columns)
    with pytest.raises(ValueError, match="motion"):
        cl.from_record(record, None, extra)
    with pytest.raises(ValueError, match="extra"):
        cl.from_record(record, motion)
