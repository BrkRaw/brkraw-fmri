"""Synthetic tests for brkraw_fmri.glm and stats."""
import math

import numpy as np
import pytest

from brkraw_fmri import glm, hrf, stats


def test_hrf_sum_and_peak():
    h = glm.spm_hrf(1.0, 16)
    assert abs(h.sum() - 1.0) < 1e-12
    peak = np.argmax(h) * (1.0 / 16)
    assert 4.0 <= peak <= 6.0


def test_stats_known_values():
    assert abs(stats.t_sf(0.0, 10) - 0.5) < 1e-12
    assert abs(stats.t_sf(2.228138852, 10) - 0.025) < 1e-6
    assert abs(stats.f_sf(4.9646, 1, 10) - 0.05) < 1e-4
    assert abs(stats.norm_isf(0.025) - 1.959963985) < 1e-7
    assert abs(stats.norm_isf(0.5)) < 1e-12
    assert abs(stats.t_to_z(-2.0, 1000) + stats.t_to_z(2.0, 1000)) < 1e-9
    assert abs(stats.t_to_z(1.0, 1e6) - 1.0) < 1e-3


def _setup(n=300, tr=1.5, seed=0):
    ft = np.arange(n) * tr
    events = [(onset, 10.0, "a") for onset in range(20, int(ft[-1]) - 20, 60)]
    X, names = glm.design_matrix(ft, events)
    return ft, X, names


def test_design_names():
    ft, X, names = _setup()
    assert names[0] == "a" and names[-1] == "constant"
    assert X.shape == (len(ft), len(names))
    X2, n2 = glm.design_matrix(ft, [(10, 5, "a")], derivatives=("time", "dispersion"))
    assert n2[:3] == ["a", "a_derivative", "a_dispersion"]


def test_beta_within_3se_and_null():
    ft, X, names = _setup()
    rng = np.random.default_rng(1)
    n = 200
    true = 2.0
    Y = rng.normal(0, 1, (len(ft), n)) + 100.0
    Y[:, :100] += true * X[:, 0:1]
    res = glm.fit_glm(Y, X)
    c = np.zeros(X.shape[1]); c[0] = 1
    r = glm.t_contrast(res, c)
    err = np.abs(r["effect"][:100] - true) / r["se"][:100]
    assert (err < 3.5).mean() > 0.97
    assert np.abs(r["z"][100:]).max() < 4.0
    assert (np.abs(r["z"][100:]) < 3).mean() > 0.97
    assert abs(r["effect"][:100].mean() - true) < 0.1
    f = glm.f_contrast(res, c[None, :])
    assert np.all(f["p"] >= 0) and np.all(f["p"] <= 1)
    assert f["dof2"] == res.dof


def test_ar1_and_maps():
    ft, X, _ = _setup()
    rng = np.random.default_rng(2)
    shape = (3, 3, 2)
    e = rng.normal(0, 1, shape + (len(ft),))
    for t in range(1, len(ft)):
        e[..., t] += 0.4 * e[..., t - 1]
    data = e + 50
    mask = np.ones(shape, bool)
    res = glm.fit_glm_4d(data, mask, X, ar1=True)
    assert res.ar1_rho is not None and res.XtX_inv.shape[0] == mask.sum()
    c = np.zeros(X.shape[1]); c[0] = 1
    maps = glm.contrast_maps(res, mask, c)
    assert maps["z"].shape == shape and set(maps) >= {"beta", "t", "z", "p"}
    assert np.abs(maps["z"]).max() < 4.5
    assert abs(res.ar1_rho.mean() - 0.4) < 0.15


def response_by_hand(model, frames, tr, onset, duration, start=0.0):
    """The regressor of one event on a time grid that begins at ``start``."""
    spec = hrf.make(model)
    dt = tr / spec.samples_per_tr(tr)
    grid = np.arange(start, frames[-1] + tr + spec.length, dt)
    box = np.zeros(grid.size)
    first = int(round((onset - start) / dt))
    box[first:max(first + 1, int(round((onset + duration - start) / dt)))] = 1.0
    conv = np.convolve(box, spec.kernel(tr)[1])[:grid.size] * spec.regressor_factor(tr)
    return np.interp(frames, grid, conv)


def gamma_by_hand(n, tr, onset, duration):
    """The gamma regressor of one event, every step taken from ``tr``."""
    spec = hrf.make("gamma")
    dt = tr / spec.samples_per_tr(tr)
    grid = np.arange(0.0, (n - 1) * tr + tr + spec.length, dt)
    box = np.zeros(grid.size)
    first = int(round(onset / dt))
    box[first:max(first + 1, int(round((onset + duration) / dt)))] = 1.0
    conv = np.convolve(box, spec.kernel(tr)[1])[:grid.size] * spec.regressor_factor(tr)
    return np.interp(np.arange(n) * tr, grid, conv)


def test_the_given_tr_is_used():
    frames = np.arange(10) * 0.1  # the median of the steps is 0.09999999999999998
    events = [(0.003125, 0.3, "a")]
    X, names = glm.design_matrix(frames, events, hrf_model="gamma", drift_cutoff=0, tr=0.1)
    np.testing.assert_array_equal(X[:, 0], gamma_by_hand(10, 0.1, 0.003125, 0.3))
    inferred = glm.design_matrix(frames, events, hrf_model="gamma", drift_cutoff=0)[0]
    assert not np.allclose(inferred[:, 0], X[:, 0], rtol=1e-6, atol=0)  # onset on the next sample


@pytest.mark.parametrize("model", ["spm", "boxcar", "fir"])
def test_one_frame_with_a_tr(model):
    many = glm.design_matrix(np.arange(40) * 2.0, [(0.0, 10.0, "a")], hrf_model=model,
                             drift_cutoff=0.01, tr=2.0,
                             hrf_params={"length": 2.0} if model == "fir" else None)
    X, names = glm.design_matrix([0.0], [(0.0, 10.0, "a")], hrf_model=model, drift_cutoff=0.01,
                                 tr=2.0, hrf_params={"length": 2.0} if model == "fir" else None)
    assert names == [many[1][0], "constant"]  # one frame holds no drift column
    np.testing.assert_array_equal(X[0], [many[0][0, 0], 1.0])
    assert glm.cosine_drift([0.0], 0.01, tr=2.0).shape == (1, 0)
    with pytest.raises(ValueError, match="^tr: got None"):
        glm.design_matrix([0.0], [(0.0, 10.0, "a")], hrf_model=model)


@pytest.mark.parametrize("tr", [0, -2.0, float("nan"), float("inf"), "x", True, [1.0, 2.0]])
def test_a_wrong_tr_is_refused(tr):
    frames = np.arange(20) * 2.0
    with pytest.raises(ValueError, match="^tr: got"):
        glm.design_matrix(frames, [(0.0, 10.0, "a")], tr=tr)
    with pytest.raises(ValueError, match="^tr: got"):
        glm.cosine_drift(frames, 0.01, tr=tr)


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("n, tr, cutoff, count", [
    (430, 2.0, 0.005, 8),  # 8.6
    (150, 2.0, 1.0 / 128.0, 4),  # 4.69
    (100, 2.0, 0.0125, 5),  # exactly column 5
    (300, 0.7, 7 / (2 * 300 * 0.7), 7),  # exactly column 7, with rounding
    (100, 2.0, 0.0124999, 4),
    (100, 2.0, 0.0024, 0),  # below the first column, 0.0025 Hz
    (100, 2.0, 0.0025, 1),
    (10, 2.0, 5.0, 9),  # at most n - 1
    (100, 2.0, 0.0, 0),
])
def test_the_drift_holds_every_cosine_up_to_the_cutoff(n, tr, cutoff, count, given):
    drift = glm.cosine_drift(np.arange(n) * tr, cutoff, tr=tr if given else None)
    assert drift.shape == (n, count)
    np.testing.assert_allclose(drift.T @ drift, np.eye(count), atol=1e-9)
    for k in range(1, count + 1):
        wave = np.cos(2 * np.pi * k / (2 * n * tr) * (np.arange(n) + 0.5) * tr)
        assert abs(drift[:, k - 1] @ wave) > 0.999999 * np.linalg.norm(wave)


def test_a_slow_wave_below_the_cutoff_is_taken_out():
    n, tr = 430, 2.0
    drift = glm.cosine_drift(np.arange(n) * tr, 0.005)
    wave = np.cos(2 * np.pi * 0.00465 * (np.arange(n) + 0.5) * tr)

    def left(columns):
        X = np.column_stack([columns, np.ones(n)])
        return np.std(wave - X @ np.linalg.lstsq(X, wave, rcond=None)[0]) / np.std(wave)

    assert left(drift) < 0.01
    assert left(drift[:, :7]) > 0.99  # what the count of before left in the series


@pytest.mark.parametrize("model", ["double-gamma", "gamma", "boxcar"])
@pytest.mark.parametrize("onset, duration, start", [
    (0.0, 0.0, 0.0), (0.0, 10.0, 0.0),  # the first frame lies at 1 s, inside the TR
    (-6.0, 0.0, -6.0), (-6.0, 10.0, -6.0),  # begins before the scan
])
def test_the_part_of_an_event_before_the_first_frame_counts(model, onset, duration, start):
    tr, frames = 2.0, np.arange(40) * 2.0 + 1.0
    X, _ = glm.design_matrix(frames, [(onset, duration, "a")], hrf_model=model, drift_cutoff=0,
                             tr=tr)
    hand = response_by_hand(model, frames, tr, onset, duration, start)
    if model == "boxcar" and onset == duration == 0:  # no frame in it: the volume it begins in
        hand[0] = 1.0
    np.testing.assert_allclose(X[:, 0], hand, atol=1e-12)
    if model != "boxcar":
        assert X[:, 0].any()
    elif duration:  # the frames at 1, 3, ... s inside the block
        assert X[:, 0].sum() == (5 if onset == 0 else 2)
    # the same event and frames, all 20 s later: nothing lies before the scan
    later, _ = glm.design_matrix(np.arange(50) * 2.0 + 1.0, [(onset + 20.0, duration, "a")],
                                 hrf_model=model, drift_cutoff=0, tr=tr)
    np.testing.assert_allclose(X[:, 0], later[10:, 0], atol=1e-12)


@pytest.mark.parametrize("onset, duration, held", [
    (50.0, 4.0, [25, 26]),  # the frame at the onset counts, the one at the end does not
    (50.02, 4.0, [26, 27]), (49.98, 4.0, [25, 26]),
    (-3.0, 4.0, [0]), (118.0, 50.0, [59]), (119.0, 50.0, [59]),
    # no frame inside: the frame whose span of one TR holds the onset, as for duration 0
    (50.02, 1.9, [25]), (0.3, 0.3, [0]), (50.0, 0.001, [25]), (50.5, 0.5, [25]), (-0.5, 0.3, []),
    (118.5, 0.5, [59]), (120.0, 0.5, []),
    (50.0, 0.0, [25]), (50.02, 0.0, [25]), (49.98, 0.0, [24]), (51.0, 0.0, [25]),
    (0.0, 0.0, [0]), (118.5, 0.0, [59]), (120.0, 0.0, []), (-0.5, 0.0, []),
])
def test_a_boxcar_holds_the_frames_inside_the_event(onset, duration, held):
    frames = np.arange(60) * 2.0
    X, names = glm.design_matrix(frames, [(onset, duration, "a")], hrf_model="none", drift_cutoff=0)
    assert names == ["a", "constant"]
    np.testing.assert_array_equal(X[:, 0], np.isin(np.arange(60), held).astype(float))


def test_a_boxcar_is_not_moved_by_the_rounding_of_the_times():
    # 3 * 0.1 is above 0.3 and 0.1 + 0.2 is above 0.3
    for events, held in (([(0.3, 0.3, "a")], [3, 4, 5]), ([(0.1, 0.2, "a")], [1, 2]),
                         ([(0.1, 0.2, "a"), (0.2, 0.5, "a")], [1, 2, 3, 4, 5, 6]),
                         ([(0.3, 0.0, "a"), (0.6, 0.0, "a"), (0.7, 0.0, "a")], [3, 6, 7])):
        X, _ = glm.design_matrix(np.arange(10) * 0.1, events, hrf_model="boxcar", drift_cutoff=0,
                                 tr=0.1)
        np.testing.assert_array_equal(X[:, 0], np.isin(np.arange(10), held).astype(float))


@pytest.mark.parametrize("model", ["double-gamma", "gamma", "boxcar"])
def test_a_design_from_frame_zero_is_as_before(model):
    tr, frames = 2.0, np.arange(60) * 2.0
    events = [(0.0, 0.0, "a"), (31.3, 10.0, "a"), (70.7, 4.0, "a")]
    X, _ = glm.design_matrix(frames, events, hrf_model=model, drift_cutoff=0, tr=tr)
    # the calculation as it was: the grid begins at the first frame
    spec = hrf.make(model)
    dt = tr / spec.samples_per_tr(tr)
    grid = np.arange(frames[0], frames[-1] + tr + spec.length, dt)
    box = np.zeros(grid.size)
    for onset, duration, _ in events:
        i0 = int(round((onset - frames[0]) / dt))
        box[i0:max(i0 + 1, int(round((onset + duration - frames[0]) / dt)))] = 1.0
    conv = np.convolve(box, spec.kernel(tr)[1])[:grid.size] * spec.regressor_factor(tr)
    assert X[:, 0].tobytes() == np.interp(frames, grid, conv).tobytes()


def test_an_event_long_before_the_scan_adds_nothing():
    frames = np.arange(40) * 2.0
    X, _ = glm.design_matrix(frames, [(-1e9, 10.0, "a"), (20.0, 10.0, "a")], drift_cutoff=0)
    alone, _ = glm.design_matrix(frames, [(20.0, 10.0, "a")], drift_cutoff=0)
    np.testing.assert_allclose(X, alone, atol=1e-6)


def _check_an_early_event_moves_no_other(frames, tr, early, late, model):
    def column(events):
        return glm.design_matrix(frames, events, hrf_model=model, drift_cutoff=0, tr=tr)[0][:, 0]

    np.testing.assert_allclose(column(early + late) - column(early), column(late),
                               rtol=0, atol=1e-9)


def test_an_event_in_the_left_out_volumes_moves_no_other_event():
    # two volumes of 2 s left out: impulses at 0.8 s and 60 s of the scan
    _check_an_early_event_moves_no_other(np.arange(100) * 2.0, 2.0, [(0.8 - 4.0, 0.0, "a")],
                                         [(60.0 - 4.0, 0.0, "a")], "double-gamma")


def test_random_early_events_move_no_other_event():
    rng = np.random.default_rng(906)
    trs = (2.0, 1.6, 1.5, 1.5910009069463404, 0.5905, 1 / 3)
    for case in range(200):
        tr = trs[case % len(trs)]
        frames = np.arange(120) * tr + (0.0, tr / 2)[case // 6 % 2]
        model = ("double-gamma", "gamma")[case // 12 % 2]
        dt = tr / hrf.make(model).samples_per_tr(tr)
        start = -round(float(rng.uniform(0.001, 5 * tr)), 3)
        early = [(start, round(float(rng.uniform(0, -start)), 3) * (case % 3 > 0), "a")]
        onsets = np.round(rng.uniform([5, 40, 80], [35, 75, 110]) * tr, 3)
        if case % 4 == 0:  # as far from the grid point before as from the one after
            onsets = (np.floor(onsets / dt) + 0.5) * dt
        late = [(float(t), round(float(rng.uniform(0, 4 * tr)), 3), "a") for t in onsets]
        _check_an_early_event_moves_no_other(frames, tr, early, late, model)


# -- J1, J5: time axes and shapes that are refused ------------------------------------------

@pytest.mark.parametrize("tr", [None, 2.0])
@pytest.mark.parametrize("frames, said", [
    ([0.0, 2.0, 2.0, 4.0], "2 s at frame 2"), ([6.0, 4.0, 2.0, 0.0], "4 s at frame 1"),
    ([0.0, 2.0, 1.0, 6.0, 8.0], "1 s at frame 2"),  # the median step alone is above 0
    ([0.0, float("nan"), 4.0], "nan at frame 1"), ([0.0, 2.0, float("inf")], "inf at frame 2"),
    ([[0.0, 2.0]], "shape"), (["0", "2"], "type"), ([False, True], "type"), (None, "type"),
    ([[0.0], [2.0, 4.0]], "list"),
])
def test_frame_times_that_do_not_increase_are_refused(frames, said, tr):
    match = "^frame_times: got .*%s.*allowed: " % said
    with pytest.raises(ValueError, match=match):
        glm.design_matrix(frames, [(0.0, 10.0, "a")], tr=tr)
    with pytest.raises(ValueError, match=match):
        glm.cosine_drift(frames, 0.01, tr=tr)


def test_a_tr_worked_out_is_judged_like_a_given_one():
    frames = [-1e308, 1e308]  # finite and rising, and the step is not finite
    with pytest.raises(ValueError, match="^tr: got inf, allowed: "):
        glm.design_matrix(frames, [(0.0, 10.0, "a")])
    with pytest.raises(ValueError, match="^tr: got inf, allowed: "):
        glm.cosine_drift(frames, 0.01)


@pytest.mark.parametrize("cutoff", [0.0, 0.01, 1.0])
@pytest.mark.parametrize("frames", [[], [0.0], [6.0]])
def test_a_tr_is_not_worked_out_from_less_than_two_frames(frames, cutoff):
    match = r"^tr: got None with %d frame.*allowed: " % len(frames)
    with pytest.raises(ValueError, match=match):
        glm.cosine_drift(frames, cutoff)
    with pytest.raises(ValueError, match=match):
        glm.design_matrix(frames, [(0.0, 10.0, "a")], drift_cutoff=cutoff)


def test_no_frame_is_refused():
    with pytest.raises(ValueError, match="^frame_times: got no frame, allowed: "):
        glm.design_matrix([], [(0.0, 10.0, "a")], tr=2.0)


@pytest.mark.parametrize("events", [
    "ab", {"onset": 1.0}, 5, [(1.0, 2.0)], [(1.0, 2.0, "a", 3.0)], [(1.0, -2.0, "a")],
    [(float("nan"), 1.0, "a")], [(1.0, float("inf"), "a")], [{"duration": 1.0}],
    [{"onset": [1.0]}], ["abc"], [None], [(True, 1.0, "a")],
])
def test_events_of_a_wrong_form_are_refused(events):
    with pytest.raises(ValueError, match="^events: got .*allowed: "):
        glm.design_matrix(np.arange(20) * 2.0, events)


def test_shapes_that_do_not_fit_are_refused():
    frames, events = np.arange(20) * 2.0, [(4.0, 6.0, "a")]
    for confounds in (np.ones((19, 2)), np.ones((20, 2, 1))):
        with pytest.raises(ValueError, match="^confounds: got .*allowed: .*20 frames"):
            glm.design_matrix(frames, events, confounds=confounds)
    for names in (["x"], ["x", "y", "z"]):
        with pytest.raises(ValueError, match="^confound_names: got .*allowed: .*2 confounds"):
            glm.design_matrix(frames, events, confounds=np.ones((20, 2)), confound_names=names)
    X, names = glm.design_matrix(frames, events)
    data = np.random.default_rng(904).normal(100.0, 1.0, (3, 3, 2, 20))
    mask = np.ones((3, 3, 2), dtype=bool)
    keep = np.arange(20) > 1
    for given in (None, keep):
        with pytest.raises(ValueError, match="^X: got .*allowed: .*20 volumes"):
            glm.fit_glm_4d(data, mask, X[1:], keep=given)
    with pytest.raises(ValueError, match="^names: got .*allowed: "):
        glm.fit_glm_4d(data, mask, X, names=names[1:])
    for wrong in (mask[1:], mask[0]):
        with pytest.raises(ValueError, match="^mask: got .*allowed: "):
            glm.fit_glm_4d(data, wrong, X)
    with pytest.raises(ValueError, match="^data: got .*allowed: "):
        glm.fit_glm_4d(data[0], mask[0], X)


@pytest.mark.parametrize("series", [1, 4])
def test_a_mask_of_another_size_than_the_fit_is_refused(series):
    X, _ = glm.design_matrix(np.arange(20) * 2.0, [(4.0, 6.0, "a")])
    data = np.random.default_rng(905).normal(100.0, 1.0, (3, 3, 2, 20))
    c = np.eye(X.shape[1])

    def first(voxels):
        return (np.arange(18) < voxels).reshape(3, 3, 2)

    fit = glm.fit_glm_4d(data, first(series), X)
    calls = (lambda mask: glm.contrast_maps(fit, mask, c[0]),
             lambda mask: glm.contrast_maps(fit, mask, c[:2]),
             lambda mask: glm.percent_effect(fit, c[0], mask))
    for call in calls:
        call(first(series))
        for voxels in (0, series - 1, series + 1, 18):
            with pytest.raises(ValueError, match=r"^mask: got %d voxel\(s\), allowed: .* %d fitted "
                                                 "series$" % (voxels, series)):
                call(first(voxels))
