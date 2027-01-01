"""A censored volume never enters a result as a measured value.

One made scan with 20 percent of its volumes left out in stretches. Every calculation must give the
same result whatever the left-out volumes hold (0, 1e6, NaN) and, where the measure does not depend
on the time between volumes, the result of the shortened series.
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest

from brkraw_fmri import data as fmri_data
from brkraw_fmri import dynamics, epochs, glm, graph, ica, lags, metrics, qc, rest, specificity

TR = 2.0
N = 300
SHAPE = (6, 4, 3)
NAMES = ["a_L", "a_R", "b_L", "b_R", "c_L", "c_R"]
FILLS = (0.0, 1e6, np.nan)


def _keep():
    keep = np.ones(N, bool)
    for start in (0, 40, 101, 160, 222, 290):
        keep[start : start + 10] = False
    return keep


KEEP = _keep()
AT = np.flatnonzero(KEEP)
PAIR = KEEP & np.concatenate([[False], KEEP[:-1]])  # a kept volume after a kept volume


def _scan():
    """(x, y, z, N): region x of the grid holds its own slow signal, pairs L/R share one."""
    rng = np.random.default_rng(0)
    shared = rng.standard_normal((3, N))
    own = rng.standard_normal((6, N))
    common = rng.standard_normal(N)
    data = np.empty(SHAPE + (N,))
    for x in range(6):
        signal = shared[x // 2] + 0.6 * own[x] + 0.5 * common
        signal = np.convolve(signal, np.ones(4) / 4, mode="same")
        data[x] = 100.0 + 3.0 * signal + rng.standard_normal(SHAPE[1:] + (N,))
    return data


def _filled(values, fill, axis=-1, keep=KEEP):
    out = np.array(values, dtype=float)
    index = [slice(None)] * out.ndim
    index[axis] = ~keep
    out[tuple(index)] = fill
    return out


CLEAN = _scan()
LABELS = np.broadcast_to(np.arange(1, 7)[:, None, None], SHAPE).copy()
MASK = np.ones(SHAPE, bool)
SHORT = CLEAN[..., KEEP]
REGIONS = np.stack([CLEAN[x].mean(axis=(0, 1)) for x in range(6)], axis=1)  # (N, 6)
SEED = REGIONS[:, 0]
MOTION = np.cumsum(np.random.default_rng(1).standard_normal((N, 6)) * 0.01, axis=0)
EVENTS = [{"onset": float(t), "trial_type": "task"} for t in range(20, 560, 36)]
ONSETS = [e["onset"] for e in EVENTS]
BLOCKS = [dict(e, duration=10.0) for e in EVENTS]
CENTROIDS = {n: ((-1.0) ** i * 2.0, float(i // 2) * 0.1, 0.0) for i, n in enumerate(NAMES)}
FRAMES = np.arange(N) * TR
X, COLUMNS = glm.design_matrix(FRAMES, [(t, 10.0, "task") for t in range(10, 580, 40)],
                               drift_cutoff=1.0 / 128.0)


def _same(a, b, path="result"):
    """Equal to 1e-6 (relative), NaN where NaN, through containers and dataclasses."""
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            _same(getattr(a, f.name), getattr(b, f.name), "%s.%s" % (path, f.name))
    elif isinstance(a, dict) or hasattr(a, "keys"):
        assert list(a.keys()) == list(b.keys()), path
        for key in a.keys():
            _same(a[key], b[key], "%s[%r]" % (path, key))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (u, v) in enumerate(zip(a, b)):
            _same(u, v, "%s[%d]" % (path, i))
    elif a is None or isinstance(a, str):
        assert a == b, path
    else:
        u, v = np.asarray(a), np.asarray(b)
        assert u.shape == v.shape, path
        if u.dtype.kind in "biu":
            assert np.array_equal(u, v), path
        elif u.dtype.kind in "USO":
            assert u.tolist() == v.tolist(), path
        else:
            np.testing.assert_allclose(u, v, rtol=1e-6, atol=1e-10, err_msg=path)


def _series_of(data):
    return {i + 1: data[i].mean(axis=(0, 1)) for i in range(6)}


def _scan_of(values):
    return specificity.Scan(series=values, names=NAMES, tr=TR, keep=KEEP,
                            global_signal=values.mean(axis=1))


def _regions_of(values):
    return rest.RegionSeries(
        names=NAMES, labels=list(range(1, 7)), series=values, voxels=np.full(6, 12),
        status=["ok"] * 6, left_nan=np.zeros(6, int), left_constant=np.zeros(6, int), keep=KEEP,
        unlisted=[])


def _options_of(values):
    return dict(names=NAMES, tr=TR, keep=KEEP, global_signal=values.mean(axis=1))


def _specificity_of(series, **options):
    return specificity.specificity(
        series, ("a_L", "a_R"), ("a_L", "b_L"), CENTROIDS, tolerance=2.0, least_mm=5.0,
        least_partners=1, replicates=20, **options, **_SPEC)


def _both_of(series, **options):
    return specificity.with_and_without_gsr(
        series, series, ("a_L", "a_R"), ("a_L", "b_L"), **options, **_SPEC)


def _fit(series):
    return glm.fit_glm(series, X, names=COLUMNS, keep=KEEP)


def _working(data):
    return fmri_data.from_arrays(data, np.eye(4), tr=TR, events=EVENTS, kept=KEEP)


def _ica(data):
    return ica.decompose(data, TR, MASK, components=3, keep=KEEP)


_SPEC = dict(seed=1, surrogates=20)

# name -> calculation of (4D data, (N, 6) region series); the left-out volumes of both are filled
CALCULATIONS = {
    "reho": lambda d, r: metrics.reho(d, MASK, keep=KEEP),
    "reho_map": lambda d, r: metrics.reho_map(d, MASK, source="made", keep=KEEP)[0],
    "fc_strength": lambda d, r: metrics.fc_strength(d, MASK, keep=KEEP),
    "seed_correlation": lambda d, r: metrics.seed_correlation(d, r[:, 0], MASK, keep=KEEP),
    "roi_timeseries": lambda d, r: metrics.roi_timeseries(d, LABELS, keep=KEEP),
    "label_timeseries": lambda d, r: metrics.label_timeseries(d, LABELS, MASK, keep=KEEP),
    "connectivity_matrix": lambda d, r: metrics.connectivity_matrix(_series_of(d), keep=KEEP),
    "fc_matrix": lambda d, r: metrics.fc_matrix(d, LABELS, MASK, keep=KEEP),
    "calculate": lambda d, r: metrics.calculate(
        d, TR, MASK, which=("alff", "falff", "reho", "fc_strength"), seed_ts=r[:, 0], keep=KEEP),
    "alff": lambda d, r: metrics.alff(d, TR, mask=MASK, keep=KEEP),
    "falff": lambda d, r: metrics.falff(d, TR, mask=MASK, keep=KEEP),
    "dvars": lambda d, r: qc.dvars(d, MASK, keep=KEEP),
    "temporal_mean": lambda d, r: qc.temporal_mean(d, keep=KEEP),
    "temporal_std": lambda d, r: qc.temporal_std(d, keep=KEEP),
    "tsnr": lambda d, r: qc.tsnr(d, MASK, keep=KEEP),
    "gcor": lambda d, r: qc.gcor(d, MASK, keep=KEEP),
    "carpet": lambda d, r: qc.carpet(d, MASK, keep=KEEP),
    "qc_summary": lambda d, r: qc.qc_summary(d, MASK, MOTION, keep=KEEP),
    "fit_glm": lambda d, r: glm.fit_glm(r, X, names=COLUMNS, keep=KEEP),
    "fit_glm_ar1": lambda d, r: glm.fit_glm(r, X, ar1=True, names=COLUMNS, keep=KEEP),
    "fit_glm_4d": lambda d, r: glm.fit_glm_4d(d, MASK, X, ar1=True, keep=KEEP),
    "fitted": lambda d, r: glm.fitted(_fit(r), ts=r[:, 1]),
    "condition_fit": lambda d, r: glm.condition_fit(_fit(r), "task", ts=r[:, 1]),
    "epoch_average": lambda d, r: epochs.epoch_average(r, ONSETS, TR, pre=8.0, post=16.0, keep=KEEP),
    "block_average": lambda d, r: epochs.block_average(
        r, ONSETS, TR, block_duration=10.0, recovery=6.0, pre=8.0, keep=KEEP),
    "condition_averages": lambda d, r: epochs.condition_averages(
        r, EVENTS, TR, pre=8.0, post=16.0, keep=KEEP),
    "window_average": lambda d, r: epochs.window_average(r, BLOCKS, TR, pre=8.0, post=6.0, keep=KEEP),
    "image_epoch_average": lambda d, r: epochs.image_epoch_average(
        d, ONSETS, TR, pre=8.0, post=16.0, percent=True, keep=KEEP),
    "region_epoch_average": lambda d, r: epochs.region_epoch_average(
        d, LABELS, ONSETS, TR, pre=8.0, post=16.0, percent=True, keep=KEEP),
    "region_series": lambda d, r: rest.region_series(d, LABELS, keep=KEEP),
    "matrix": lambda d, r: rest.matrix(r, keep=KEEP, tr=TR),
    "partial_matrix": lambda d, r: rest.partial_matrix(r, keep=KEEP),
    "effective_dof": lambda d, r: rest.effective_dof(r[:, 0], r[:, 1], keep=KEEP),
    "seed_maps": lambda d, r: rest.seed_maps(d, {"seed": r[:, 0], "region": LABELS == 1},
                                             keep=KEEP),
    "spectra": lambda d, r: rest.spectra(r, TR, keep=KEEP),
    "sliding": lambda d, r: dynamics.sliding(r, TR, window=30.0, keep=KEEP),
    "chance": lambda d, r: dynamics.chance(r, TR, window=30.0, keep=KEEP, runs=5),
    "lag_map": lambda d, r: lags.lag_map(d, None, TR, keep=KEEP, max_lag=6.0),
    "lag_map_series": lambda d, r: lags.lag_map(d, r[:, 0], TR, keep=KEEP, max_lag=6.0),
    "decompose": lambda d, r: _ica(d),
    "ica_remove": lambda d, r: ica.remove(d, _ica(d), [0]).data[..., KEEP],
    "pair_specificity": lambda d, r: specificity.pair_specificity(
        _scan_of(r), ("a_L", "a_R"), ("a_L", "b_L"), **_SPEC),
    "homotopic_index": lambda d, r: specificity.homotopic_index(
        _scan_of(r), CENTROIDS, 2.0, 5.0, 1, replicates=20, **_SPEC),
    "specificity_options": lambda d, r: _specificity_of(r, **_options_of(r)),
    "specificity_scan": lambda d, r: _specificity_of(_scan_of(r)),
    "specificity_region_series": lambda d, r: _specificity_of(
        _regions_of(r), tr=TR, global_signal=r.mean(axis=1)),
    "with_and_without_gsr_options": lambda d, r: _both_of(r, **_options_of(r)),
    "with_and_without_gsr_scan": lambda d, r: _both_of(_scan_of(r)),
    "with_and_without_gsr_region_series": lambda d, r: _both_of(
        _regions_of(r), tr=TR, global_signal=r.mean(axis=1)),
    "graph_input": lambda d, r: graph.measures(
        graph.binarize(rest.matrix(r, keep=KEEP), density=0.4)),
    "peri_event": lambda d, r: epochs.peri_event(d, TR, EVENTS, 8.0, 16.0, censored=~KEEP),
    "working_curve": lambda d, r: _working(d).curve(LABELS == 2),
    "working_average": lambda d, r: _working(d).average(8.0, 16.0).data,
}


@pytest.mark.parametrize("name", list(CALCULATIONS))
def test_the_left_out_values_do_not_matter(name):
    calculation = CALCULATIONS[name]
    results = [calculation(_filled(CLEAN, f), _filled(REGIONS, f, axis=0)) for f in FILLS]
    for other in results[1:]:
        _same(results[0], other)


def test_the_result_is_that_of_the_shortened_series():
    d, r = _filled(CLEAN, np.nan), _filled(REGIONS, np.nan, axis=0)
    short = REGIONS[KEEP]
    seed = SEED[KEEP]
    for name in ("reho", "fc_strength"):
        _same(CALCULATIONS[name](d, r), getattr(metrics, name)(SHORT, MASK))
    _same(CALCULATIONS["reho_map"](d, r), metrics.reho_map(SHORT, MASK, source="made")[0])
    _same(CALCULATIONS["seed_correlation"](d, r), metrics.seed_correlation(SHORT, seed, MASK))
    for key, ts in metrics.roi_timeseries(d, LABELS, keep=KEEP).items():
        assert ts.shape == (N,) and np.isnan(ts[~KEEP]).all()
        _same(ts[KEEP], metrics.roi_timeseries(SHORT, LABELS)[key])
    series, skipped = CALCULATIONS["label_timeseries"](d, r)
    assert skipped == [] and np.isnan(series[1][~KEEP]).all()
    _same({k: v[KEEP] for k, v in series.items()},
          metrics.label_timeseries(SHORT, LABELS, MASK)[0])
    _same(CALCULATIONS["connectivity_matrix"](d, r),
          metrics.connectivity_matrix(_series_of(SHORT)))
    _same(CALCULATIONS["fc_matrix"](d, r), metrics.fc_matrix(SHORT, LABELS, MASK))
    maps = CALCULATIONS["calculate"](d, r)
    part = metrics.calculate(SHORT, TR, MASK, which=("reho", "fc_strength"), seed_ts=seed)
    for name in part:
        _same(maps[name], part[name])
    _same(maps["alff"], metrics.alff(d, TR, mask=MASK, keep=KEEP))
    _same(maps["falff"], metrics.falff(d, TR, mask=MASK, keep=KEEP))
    for name in ("temporal_mean", "temporal_std"):
        _same(CALCULATIONS[name](d, r), getattr(qc, name)(SHORT))
    _same(CALCULATIONS["tsnr"](d, r), qc.tsnr(SHORT, MASK))
    _same(CALCULATIONS["gcor"](d, r), qc.gcor(SHORT, MASK))
    carpet = CALCULATIONS["carpet"](d, r)
    assert np.isnan(carpet[:, ~KEEP]).all()
    _same(carpet[:, KEEP], qc.carpet(SHORT, MASK))

    matrix, other = rest.matrix(r, keep=KEEP), rest.matrix(short)
    _same([matrix.r, matrix.z], [other.r, other.z])
    partial, other = rest.partial_matrix(r, keep=KEEP), rest.partial_matrix(short)
    _same(partial.r, other.r)
    maps, other = CALCULATIONS["seed_maps"](d, r), rest.seed_maps(
        SHORT, {"seed": seed, "region": LABELS == 1})
    _same([maps.r, maps.z], [other.r, other.z])
    regions = CALCULATIONS["region_series"](d, r)
    _same(regions.series[KEEP], rest.region_series(SHORT, LABELS).series)

    found, other = _ica(d), ica.decompose(SHORT, TR, MASK, components=3)
    _same(found.maps, other.maps)
    _same(found.time_courses[0][KEEP], other.time_courses[0])
    _same(CALCULATIONS["ica_remove"](d, r), ica.remove(SHORT, other, [0]).data)

    whole = CALCULATIONS["specificity_options"](d, r)
    cut = specificity.specificity(
        short, ("a_L", "a_R"), ("a_L", "b_L"), CENTROIDS, tolerance=2.0, least_mm=5.0,
        least_partners=1, replicates=20, names=NAMES, tr=TR, **_SPEC)
    assert whole.pair.status == "ok" and whole.index.status == "ok"
    _same([whole.pair.s, whole.pair.s_matched, whole.index.index],
          [cut.pair.s, cut.pair.s_matched, cut.index.index])


@pytest.mark.parametrize("function", ["specificity", "with_and_without_gsr"])
def test_every_way_to_give_the_mask_gives_the_same_result(function):
    d, r = _filled(CLEAN, np.nan), _filled(REGIONS, np.nan, axis=0)
    scan = CALCULATIONS[function + "_scan"](d, r)
    for way in ("_options", "_region_series"):
        _same(CALCULATIONS[function + way](d, r), scan)


def test_dvars_and_summary_use_neighbors_that_are_both_kept():
    d = _filled(CLEAN, np.nan)
    raw = qc.dvars(d, MASK, standardized=False, keep=KEEP)
    assert raw.shape == (N,) and np.array_equal(np.isfinite(raw), PAIR)
    whole = qc.dvars(CLEAN, MASK, standardized=False)
    _same(raw[PAIR], whole[PAIR])
    standard = qc.dvars(d, MASK, keep=KEEP)
    _same(np.median(standard[PAIR]), 1.0)
    summary = qc.qc_summary(d, MASK, MOTION, keep=KEEP)
    fd = qc.framewise_displacement(MOTION)
    assert summary["n_volumes"] == N and summary["volumes_kept"] == KEEP.sum()
    assert summary["volumes_left_out"] == N - KEEP.sum()
    _same([summary["dvars_mean"], summary["dvars_max"]], [standard[PAIR].mean(), standard[PAIR].max()])
    _same([summary["fd_mean"], summary["fd_max"], summary["fd_mean_kept"], summary["fd_max_kept"]],
          [fd.mean(), fd.max(), fd[KEEP].mean(), fd[KEEP].max()])


def test_motion_in_left_out_volumes_is_still_reported(tmp_path):
    moved = MOTION.copy()
    moved[5, 0] += 9.0  # volume 5 is left out: FD jumps at volumes 5 and 6
    results = [qc.qc_summary(CLEAN, MASK, moved, keep=KEEP)]
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        pass
    else:
        results.append(qc.report(CLEAN, MASK, TR, motion=moved, keep=KEEP,
                                 out_path=tmp_path / "moved.png"))
    fd = qc.framewise_displacement(moved)
    for found in results:
        assert found["fd_max"] > 8.0 > found["fd_max_kept"]
        _same([found["fd_mean"], found["fd_mean_kept"]], [fd.mean(), fd[KEEP].mean()])
        assert found["n_spikes"] >= found["n_spikes_kept"] + 2
        assert found["volumes_kept"] + found["volumes_left_out"] == N
    assert {5, 6} <= set(results[0]["spike_indices"]) - set(results[0]["spike_indices_kept"])
    assert all(KEEP[i] for i in results[0]["spike_indices_kept"])


def test_report_does_not_read_the_left_out_volumes(tmp_path):
    pytest.importorskip("matplotlib")
    results = [qc.report(_filled(CLEAN, f), MASK, TR, motion=MOTION, keep=KEEP,
                         out_path=tmp_path / "qc.png") for f in FILLS]
    for other in results[1:]:
        _same(results[0], other)
    assert results[0]["volumes_kept"] == KEEP.sum()


def test_without_a_left_out_volume_nothing_changes():
    every = np.ones(N, bool)
    for name in ("reho", "fc_strength", "tsnr", "dvars"):
        module = metrics if hasattr(metrics, name) else qc
        assert np.array_equal(getattr(module, name)(CLEAN, MASK, keep=every),
                              getattr(module, name)(CLEAN, MASK))
    assert qc.qc_summary(CLEAN, MASK, keep=every) == qc.qc_summary(CLEAN, MASK)
    assert qc.dvars(CLEAN, MASK, keep=every)[0] == 0.0
    a, b = glm.fit_glm(REGIONS, X, ar1=True, keep=every), glm.fit_glm(REGIONS, X, ar1=True)
    assert np.array_equal(a.beta, b.beta) and a.dof == b.dof and a.keep is None


REFUSING = {
    "reho": (3, lambda k: metrics.reho(CLEAN, MASK, keep=k)),
    "reho_map": (3, lambda k: metrics.reho_map(CLEAN, MASK, source="made", keep=k)),
    "fc_strength": (3, lambda k: metrics.fc_strength(CLEAN, MASK, keep=k)),
    "seed_correlation": (3, lambda k: metrics.seed_correlation(CLEAN, SEED, MASK, keep=k)),
    "roi_timeseries": (1, lambda k: metrics.roi_timeseries(CLEAN, LABELS, keep=k)),
    "label_timeseries": (2, lambda k: metrics.label_timeseries(CLEAN, LABELS, keep=k)),
    "connectivity_matrix": (3, lambda k: metrics.connectivity_matrix(_series_of(CLEAN), keep=k)),
    "fc_matrix": (3, lambda k: metrics.fc_matrix(CLEAN, LABELS, keep=k)),
    "alff": (3, lambda k: metrics.alff(CLEAN, TR, keep=k)),
    "falff": (3, lambda k: metrics.falff(CLEAN, TR, keep=k)),
    "temporal_mean": (1, lambda k: qc.temporal_mean(CLEAN, keep=k)),
    "temporal_std": (2, lambda k: qc.temporal_std(CLEAN, keep=k)),
    "tsnr": (2, lambda k: qc.tsnr(CLEAN, MASK, keep=k)),
    "dvars": (2, lambda k: qc.dvars(CLEAN, MASK, keep=k)),
    "qc_summary": (3, lambda k: qc.qc_summary(CLEAN, MASK, keep=k)),
}


@pytest.mark.parametrize("name", list(REFUSING))
def test_a_bad_mask_is_refused_with_its_numbers(name):
    least, call = REFUSING[name]
    with pytest.raises(ValueError, match="%d.*shape \\(%d,\\)" % (N, N - 1)):
        call(np.ones(N - 1, bool))
    with pytest.raises(ValueError, match="boolean"):
        call(np.ones(N, int))
    few = np.zeros(N, bool)
    few[: least - 1] = True
    with pytest.raises(ValueError, match="at least %d kept.*%d of %d" % (least, least - 1, N)):
        call(few)


def test_glm_is_least_squares_on_the_kept_rows():
    y = _filled(REGIONS, np.nan, axis=0)
    result = glm.fit_glm(y, X, names=COLUMNS, keep=KEEP)
    beta = np.linalg.lstsq(X[KEEP], REGIONS[KEEP], rcond=None)[0]
    _same(result.beta, beta)
    residual = REGIONS[KEEP] - X[KEEP] @ beta
    dof = KEEP.sum() - np.linalg.matrix_rank(X[KEEP])
    assert result.dof == dof
    _same(result.sigma2, (residual**2).sum(axis=0) / dof)
    assert result.residuals.shape == (N, 6) and np.isnan(result.residuals[~KEEP]).all()
    _same(result.residuals[KEEP], residual)

    short = glm.fit_glm(REGIONS[KEEP], X[KEEP], names=COLUMNS)
    c = np.eye(len(COLUMNS))[0]
    _same(glm.t_contrast(result, c), glm.t_contrast(short, c))
    _same(glm.f_contrast(result, c[None]), glm.f_contrast(short, c[None]))
    _same(glm.percent_effect(result, c), glm.percent_effect(short, c))
    for get in (glm.fitted, lambda res: glm.condition_fit(res, "task")):
        assert get(result).shape == (N, 6)
        _same(get(result)[KEEP], get(short))
    _same(glm.fitted(result, ts=y[:, 1]), glm.fitted(result, voxel=1))

    fit = glm.fit_glm_4d(_filled(CLEAN, np.nan), MASK, X, names=COLUMNS, keep=KEEP)
    other = glm.fit_glm_4d(SHORT, MASK, X[KEEP], names=COLUMNS)
    maps, short_maps = (glm.result_maps(v, MASK, {"task": c}) for v in (fit, other))
    _same(maps, short_maps)
    _same(glm.residual_fwhm(fit, MASK), glm.residual_fwhm(other, MASK))


def test_ar1_with_one_gap_is_the_direct_calculation():
    keep = np.ones(N, bool)
    keep[100:130] = False
    y = _filled(REGIONS[:, 0], np.nan, axis=0, keep=keep)
    result = glm.fit_glm(y, X, ar1=True, keep=keep)

    xk, yk = X[keep], REGIONS[keep, 0]
    e = yk - xk @ np.linalg.lstsq(xk, yk, rcond=None)[0]
    k = yk.size
    pairs = [t for t in range(1, k) if t != 100]  # row 100 is the first after the gap
    rho = sum(e[t] * e[t - 1] for t in pairs) / len(pairs) * (k - 1) / (e**2).sum()
    rho = round(float(np.clip(rho, -0.99, 0.99)) * 100) / 100
    w = np.eye(k) - rho * np.eye(k, k=-1)
    for first in (0, 100):
        w[first] = 0.0
        w[first, first] = math.sqrt(1 - rho**2)
    beta = np.linalg.lstsq(w @ xk, w @ yk, rcond=None)[0]
    dof = k - np.linalg.matrix_rank(xk)

    assert result.ar1_rho[0] == rho and result.dof == dof
    _same(result.beta[:, 0], beta)
    _same(result.sigma2[0], ((w @ yk - w @ xk @ beta) ** 2).sum() / dof)


def test_glm_names_what_the_kept_volumes_no_longer_determine():
    spike = np.zeros(N)
    spike[5] = 1.0  # volume 5 is left out: nothing determines this column
    with pytest.raises(ValueError, match=r"regressor\(s\) spike "):
        glm.fit_glm(REGIONS, np.column_stack([X, spike]), names=COLUMNS + ["spike"], keep=KEEP)
    twin = X[:, 0].copy()
    twin[~KEEP] += 1.0  # differs from the task regressor only where nothing is kept
    with pytest.raises(ValueError, match=r"regressor\(s\) task, twin "):
        glm.fit_glm(REGIONS, np.column_stack([X, twin]), names=COLUMNS + ["twin"], keep=KEEP)
    few = np.zeros(N, bool)
    few[10 : 10 + X.shape[1]] = True
    with pytest.raises(ValueError):
        glm.fit_glm(REGIONS, X, names=COLUMNS, keep=few)
    every_other = np.arange(N) % 2 == 0
    with pytest.raises(ValueError, match="two neighboring"):
        glm.fit_glm(REGIONS, X, ar1=True, keep=every_other)
    with pytest.raises(ValueError, match="two neighboring"):
        qc.dvars(CLEAN, MASK, keep=every_other)


_MODULES = (metrics, glm, qc, rest, dynamics, lags, ica, specificity, epochs, graph, fmri_data)
# parameter names under which these modules take a series over time
_SERIES = {"data", "data4d", "series", "series_4d", "ts", "Y", "x", "y", "seed_ts", "ts_dict",
           "scans", "with_gsr", "without_gsr", "confounds", "params", "fd", "dvars"}
# only functions that run before the censoring or take no measured series
WITHOUT_KEEP = {
    "glm.design_matrix": "builds the design before any fit; no image series",
    "qc.framewise_displacement": "motion parameters; the censoring is made from its result",
    "qc.spikes": "flags the volumes to censor from FD and DVARS",
}
# these have keep, but not as a parameter of that name: each way to get it, with the entry of
# CALCULATIONS that shows that the left-out values do not matter on that way
_SPECIFICITY_WAYS = {"keep in **options": "options", "Scan.keep": "scan",
                     "RegionSeries.keep": "region_series"}
KEEP_FROM_ELSEWHERE = {
    "glm.fitted": {"the GLMResult": "fitted"},
    "glm.condition_fit": {"the GLMResult": "condition_fit"},
    "ica.remove": {"the ICA result": "ica_remove"},
    "specificity.specificity": {
        way: "specificity_" + end for way, end in _SPECIFICITY_WAYS.items()},
    "specificity.with_and_without_gsr": {
        way: "with_and_without_gsr_" + end for way, end in _SPECIFICITY_WAYS.items()},
}


def test_every_public_function_that_takes_a_series_takes_keep():
    without = set()
    for module in _MODULES:
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or function.__module__ != module.__name__:
                continue
            parameters = {n for n, p in inspect.signature(function).parameters.items()
                          if p.kind is not p.VAR_KEYWORD}
            if parameters & _SERIES and not parameters & {"keep", "kept", "censored"}:
                without.add("%s.%s" % (module.__name__.split(".")[-1], name))
    assert without == set(WITHOUT_KEEP) | set(KEEP_FROM_ELSEWHERE)
    missing = [entry for ways in KEEP_FROM_ELSEWHERE.values() for entry in ways.values()
               if entry not in CALCULATIONS]
    assert not missing


def _mean_sem(samples):
    n = len(samples)
    mean = sum(samples) / n if n else np.nan
    sem = np.std(samples, ddof=1) / math.sqrt(n) if n > 1 else np.nan
    return mean, sem


def _direct(series, pre, post, base=True, percent=False):
    """Event by event and time by time: mean and SEM of the kept samples of one series."""
    samples = [[] for _ in range(pre + post + 1)]
    events = 0
    for onset in ONSETS:
        start = int(round(onset / TR)) - pre
        if start < 0 or start + pre + post >= N:
            continue
        before = [series[t] for t in range(start, start + pre) if KEEP[t]]
        if not any(KEEP[start : start + pre + post + 1]) or (base and not before):
            continue
        events += 1
        b = sum(before) / len(before) if base else 0.0
        for k in range(pre + post + 1):
            if KEEP[start + k]:
                value = series[start + k] - b
                samples[k].append(100.0 * value / b if percent else value)
    mean, sem = zip(*(_mean_sem(s) for s in samples))
    return np.array(mean), np.array(sem), events


def test_older_averages_are_the_direct_calculation():
    d, r = _filled(CLEAN, np.nan), _filled(REGIONS, np.nan, axis=0)
    every = sum(1 for t in ONSETS if 4 <= t / TR < N - 8)

    mean, sem, events = _direct(REGIONS[:, 2], 4, 8)
    assert events < every  # an event without a kept baseline volume is left out
    for found in (CALCULATIONS["epoch_average"](d, r),
                  CALCULATIONS["block_average"](d, r),
                  CALCULATIONS["condition_averages"](d, r)["task"]):
        assert found["epochs"].shape[0] == events
        _same([found["mean"][:, 2], found["sem"][:, 2]], [mean, sem])

    # 10 s blocks: pre 4, block 5, post 3 volumes, no baseline
    mean, sem, events = _direct(REGIONS[:, 2], 4, 8, base=False)
    found = CALCULATIONS["window_average"](d, r)
    assert found["n"] == events
    _same([found["mean"][:, 2], found["sem"][:, 2]], [mean, sem])

    voxel = (1, 2, 0)
    mean, sem, events = _direct(CLEAN[voxel], 4, 8, percent=True)
    found = CALCULATIONS["image_epoch_average"](d, r)
    assert found["n_events"] == events and found["n_events"] + found["n_skipped"] == len(ONSETS)
    _same([found["data"][voxel], found["sem"][voxel]], [mean, sem])

    mean, sem, events = _direct(REGIONS[:, 2], 4, 8, percent=True)
    found = CALCULATIONS["region_epoch_average"](d, r)[3]
    assert found["n_events"] == events
    _same([found["mean"], found["sem"]], [mean, sem])


def test_a_time_without_a_sample_is_nan_and_keep_of_all_changes_nothing():
    keep = np.ones(N, bool)
    keep[52] = False
    series = _filled(REGIONS[:, 0], np.nan, axis=0, keep=keep)
    found = epochs.epoch_average(series, [100.0], TR, pre=4.0, post=8.0, keep=keep)
    assert np.array_equal(np.isnan(found["mean"]), np.arange(-2, 5) == 2)
    none = epochs.epoch_average(series, [100.0], TR, pre=4.0, post=8.0, keep=np.zeros(N, bool) | (
        np.arange(N) == 0))
    assert none["epochs"].shape[0] == 0 and np.isnan(none["mean"]).all()

    every = np.ones(N, bool)
    for call in (
        lambda **k: epochs.epoch_average(REGIONS, ONSETS, TR, pre=8.0, post=16.0, **k),
        lambda **k: epochs.window_average(REGIONS, BLOCKS, TR, pre=8.0, post=6.0, **k),
        lambda **k: epochs.image_epoch_average(CLEAN, ONSETS, TR, pre=8.0, post=16.0, **k),
        lambda **k: epochs.region_epoch_average(CLEAN, LABELS, ONSETS, TR, pre=8.0, post=16.0, **k),
    ):
        _same(call(keep=every), call())
        with pytest.raises(ValueError, match="boolean"):
            call(keep=np.ones(N, int))
