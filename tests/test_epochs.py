import json
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import epochs
from brkraw_fmri.epochs import block_average, condition_averages, epoch_average, peri_event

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


# ---- peri_event ----


def _ev(*onsets, name="a"):
    return [{"onset": float(o), "duration": 0.0, "trial_type": name} for o in onsets]


@pytest.mark.parametrize("tr, step", [(1.0, None), (2.0, 0.5), (1.5, 0.4)])
def test_peri_event_recovers_known_shape_off_the_grid(tr, step):
    amp, center, width = 3.0, 6.0, 2.0

    def shape(u):
        return amp * np.exp(-0.5 * ((u - center) / width) ** 2)

    onsets = [20.3, 61.71, 103.05]
    volumes = np.arange(int(150 / tr)) * tr
    ts = 10.0 + sum(shape(volumes - o) for o in onsets)
    r = peri_event(ts, tr, _ev(*onsets), pre=4.0, post=14.0, step=step, baseline="none")
    # linear interpolation: |error| <= h^2 / 8 * max|f''|; for this Gaussian max|f''| = amp / width^2
    bound = tr ** 2 / 8.0 * amp / width ** 2
    got = r.conditions["a"]
    # the neighbor events add less than 1e-9 inside a window
    np.testing.assert_allclose(got.events, np.tile(10.0 + shape(r.time), (3, 1)), rtol=0, atol=bound + 1e-9)
    np.testing.assert_allclose(got.mean, 10.0 + shape(r.time), rtol=0, atol=bound + 1e-9)
    assert got.n_events == 3 and got.events.shape == (3, r.time.size)
    assert r.time[0] == -4.0 and r.time[-1] == 14.0
    np.testing.assert_allclose(np.diff(r.time), tr if step is None else step)


@pytest.mark.parametrize("pre, post, step, count", [
    (0.3, 0.6, 0.1, 10), (2.0, 5.0, 0.1, 71), (1.2, 2.4, 1.2, 4), (3.6, 8.4, 1.2, 11),
    (1.0, 1.0, 1.0 / 3.0, 7), (2.0, 4.0, 2.0, 4), (2.0, 0.0, 1.0, 3),
])
def test_peri_event_times_run_from_minus_pre_to_post(pre, post, step, count):
    r = peri_event(np.arange(40.0), 1.0, _ev(15), pre=pre, post=post, step=step, baseline="none")
    assert r.time.size == count
    assert r.time[0] == -pre and r.time[-1] == post
    np.testing.assert_allclose(np.diff(r.time), step)
    np.testing.assert_allclose(r.conditions["a"].mean, 15 + r.time)


@pytest.mark.parametrize("pre, post, step, times", [
    (2.0, 5.0, 2.0, [-2, 0, 2, 4]),
    (5.0, 5.0, 2.0, [-4, -2, 0, 2, 4]),
    (3.0, 0.5, 2.0, [-2, 0]),
    (0.5, 3.0, 2.0, [-2, 0, 2]),  # at least one before the onset
    (0.3, 0.65, 0.1, [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
    (0.0, 3.0, 2.0, [0, 2]),
])
def test_peri_event_times_are_the_whole_steps_inside_the_range(pre, post, step, times):
    r = peri_event(np.arange(40.0), 1.0, _ev(15), pre=pre, post=post, step=step, baseline="none")
    np.testing.assert_allclose(r.time, times, atol=1e-12)
    np.testing.assert_allclose(r.conditions["a"].mean, 15 + r.time)
    used = json.loads(json.dumps(r.record()))["settings"]
    assert used["times_s"] == r.time.tolist() and used["n_times"] == len(times)
    assert (used["pre_s"], used["post_s"]) == (pre, post)


def test_peri_event_window_ends_with_the_times_it_reads():
    # the times are -2 .. 2 s: an event 2 s after the start and before the end lies inside
    r = peri_event(np.arange(21.0), 1.0, _ev(2, 18), pre=2.9, post=2.9, baseline="none")
    assert r.conditions["a"].onsets == (2.0, 18.0)


def test_peri_event_is_flat_before_a_step_at_the_onset_for_any_window():
    rng = np.random.default_rng(2)
    for k in range(200):
        tr, pre = float(rng.uniform(0.3, 4.0)), float(rng.uniform(0.1, 20.0))
        post = float(rng.uniform(0.0, 30.0))
        at = 100.0 + (0.0 if k % 2 else float(rng.uniform(0.01, 0.99)))  # in volumes, 3 ms or more beside one
        ts = np.where(np.arange(250) >= at, 1020.0, 1000.0)
        r = peri_event(ts, tr, _ev(at * tr), pre=pre, post=post)
        mean = np.asarray(r.conditions["a"].mean)
        said = "TR %r, pre %r, post %r, onset at volume %r" % (tr, pre, post, at)
        assert (r.time < 0).any() and np.abs(mean[r.time < 0]).max() < 1e-9, said
        np.testing.assert_allclose(r.time / tr, np.rint(r.time / tr), atol=1e-6, err_msg=said)
        np.testing.assert_allclose(mean[r.time >= tr * 0.999], 2.0, err_msg=said)


def test_peri_event_interpolates_and_does_not_round_onsets():
    ts = np.arange(30.0)
    r = peri_event(ts, 1.0, _ev(10.25), pre=2, post=2, baseline="none")
    np.testing.assert_allclose(r.conditions["a"].mean, 10.25 + np.arange(-2, 3))


def test_peri_event_percent_and_zscore():
    ts = np.full(30, 50.0)
    ts[8], ts[9], ts[10] = 49.0, 51.0, 75.0
    r = peri_event(ts, 1.0, _ev(10), pre=2, post=1)
    np.testing.assert_allclose(r.conditions["a"].mean, [-2, 2, 50, 0])
    z = peri_event(ts, 1.0, _ev(10), pre=2, post=1, baseline="zscore")
    np.testing.assert_allclose(z.conditions["a"].mean, np.array([-1, 1, 25, 0]) / np.sqrt(2))


@pytest.mark.parametrize("baseline, ts", [
    ("percent", np.zeros(30)),
    ("zscore", np.full(30, 0.1)),
    ("percent", np.where(np.arange(30) == 9, np.nan, 5.0)),
    ("zscore", np.where(np.arange(30) == 9, np.inf, 5.0)),
])
def test_peri_event_unusable_baseline_is_nan_never_inf(baseline, ts):
    got = peri_event(ts, 1.0, _ev(10.0), pre=3, post=3, baseline=baseline).conditions["a"]
    assert np.isnan(got.mean).all() and (got.n == 0).all() and got.n_events == 1
    assert np.isnan(got.events).all()


@pytest.mark.parametrize("baseline", ["percent", "zscore", "subtract"])
def test_peri_event_baseline_needs_pre(baseline):
    with pytest.raises(ValueError, match="pre > 0"):
        peri_event(np.arange(30.0), 1.0, _ev(10), pre=0, post=3, baseline=baseline)
    peri_event(np.arange(30.0), 1.0, _ev(10), pre=0, post=3, baseline="none")


def test_peri_event_left_out_counts_and_censored_times():
    ts = np.arange(60.0)
    censored = np.zeros(60, dtype=bool)
    censored[[18, 19, 20, 22, 37, 38, 39, 52]] = True
    # windows of 10 volumes: two outside the run; 21 has 4 censored; 40 has 3 (all of
    # its baseline); 50 has 1 and is kept
    events = _ev(1, 58, 21, 40, 50)
    r = peri_event(ts, 1.0, events, pre=3, post=6, censored=censored, max_censored=0.3)
    got = r.conditions["a"]
    assert got.left_out == {"outside_run": 2, "too_censored": 1, "no_baseline": 1}
    assert got.n_events == 1 and got.onsets == (50.0,)
    assert [row["reason"] for row in r.left_out] == ["outside_run", "outside_run", "too_censored", "no_baseline"]
    expected = 100.0 * (50.0 + r.time - 48.0) / 48.0
    expected[r.time == 2] = np.nan
    np.testing.assert_allclose(got.mean, expected)
    # without a baseline there is no baseline frame to miss
    r = peri_event(ts, 1.0, events, pre=3, post=6, censored=censored, max_censored=0.3, baseline="none")
    assert r.conditions["a"].left_out["no_baseline"] == 0 and r.conditions["a"].n_events == 2


def test_peri_event_censored_volume_is_not_interpolated_over():
    ts = np.arange(30.0)
    censored = np.zeros(30, dtype=bool)
    censored[12] = True
    r = peri_event(ts, 1.0, _ev(10.5), pre=2, post=4, baseline="none", censored=censored)
    np.testing.assert_array_equal(np.isnan(r.conditions["a"].mean), np.isin(r.time, [1.0, 2.0]))


def test_peri_event_max_censored_is_more_than():
    censored = np.zeros(30, dtype=bool)
    censored[[10, 11]] = True  # 2 of the 10 volumes 8..17
    kw = dict(pre=2, post=7, baseline="none", censored=censored)
    assert peri_event(np.arange(30.0), 1.0, _ev(10), max_censored=0.2, **kw).conditions["a"].n_events == 1
    with pytest.raises(ValueError, match="too_censored=1"):
        peri_event(np.arange(30.0), 1.0, _ev(10), max_censored=0.19, **kw)


def test_peri_event_sem_uses_n_of_each_time():
    ts = np.zeros(60)
    ts[10:13], ts[25:28], ts[40:43] = 2.0, 4.0, 9.0
    censored = np.zeros(60, dtype=bool)
    censored[41] = True
    got = peri_event(ts, 1.0, _ev(10, 25, 40), pre=2, post=5, baseline="none", censored=censored).conditions["a"]
    np.testing.assert_array_equal(got.n, [3, 3, 3, 2, 3, 3, 3, 3])
    assert got.mean[2] == pytest.approx(5.0) and got.mean[3] == pytest.approx(3.0)
    assert got.sem[2] == pytest.approx(np.std([2, 4, 9], ddof=1) / np.sqrt(3))
    assert got.sem[3] == pytest.approx(np.std([2, 4], ddof=1) / np.sqrt(2))
    np.testing.assert_allclose(got.sd, got.sem * np.sqrt(got.n))


def test_peri_event_one_event_has_no_sem_and_none_left_raises():
    got = peri_event(np.arange(30.0), 1.0, _ev(10), pre=2, post=2, baseline="none").conditions["a"]
    np.testing.assert_allclose(got.mean, [8, 9, 10, 11, 12])
    assert np.isnan(got.sem).all()
    with pytest.raises(ValueError, match="outside_run=2"):
        peri_event(np.arange(30.0), 1.0, _ev(0, 29), pre=2, post=2)
    with pytest.raises(ValueError, match="no event left: 0"):
        peri_event(np.arange(30.0), 1.0, [], pre=2, post=2)


def test_peri_event_conditions_and_record():
    ts = np.stack([np.arange(40.0), 2 * np.arange(40.0)])
    events = _ev(10, 20, name="a") + _ev(15, name="b") + _ev(39, name="c")
    r = peri_event(ts, 1.0, events, pre=2, post=3, baseline="none")
    assert list(r.conditions) == ["a", "b", "c"]
    assert r.conditions["a"].mean.shape == (2, 6) and r.conditions["a"].events.shape == (2, 2, 6)
    np.testing.assert_allclose(r.conditions["b"].mean[1], 2 * (15 + r.time))
    assert r.conditions["c"].n_events == 0 and np.isnan(r.conditions["c"].mean).all()
    record = json.loads(json.dumps(r.record(), allow_nan=False))
    assert record["kind"] == "peri_event_average" and record["settings"]["step_s"] == 1.0
    assert record["counts"]["c"] == {
        "events": 1, "used": 0, "left_out": {"outside_run": 1, "too_censored": 0, "no_baseline": 0}}
    assert record["left_out"] == [{"condition": "c", "onset": 39.0, "reason": "outside_run"}]
    assert list(peri_event(ts, 1.0, events, 2, 3, conditions=["b", "a"]).conditions) == ["b", "a"]
    with pytest.raises(ValueError, match="'z'"):
        peri_event(ts, 1.0, events, 2, 3, conditions=["z"])


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("baseline", ["percent", "zscore", "subtract", "none"])
def test_peri_event_4d_equals_curves_and_keeps_input(order, baseline):
    data = np.array(np.random.default_rng(0).normal(100, 5, (3, 4, 5, 50)), dtype=np.float32, order=order)
    before = data.copy()
    censored = np.zeros(50, dtype=bool)
    censored[12] = True
    kw = dict(pre=6, post=12, step=1.5, baseline=baseline, censored=censored)
    events = _ev(8.3, 21.1, 33.9)
    r = peri_event(data, 2.0, events, **kw)
    c = peri_event(data.reshape(60, 50), 2.0, events, **kw)
    np.testing.assert_array_equal(data, before)
    assert r.conditions["a"].events is None
    for name in ("mean", "sd", "sem", "n"):
        got = getattr(r.conditions["a"], name)
        assert got.shape == (3, 4, 5, r.time.size)
        np.testing.assert_allclose(got.reshape(60, -1), getattr(c.conditions["a"], name))


def test_peri_event_refuses_its_own_result():
    events = _ev(10, 20)
    r = peri_event(np.random.default_rng(1).normal(100, 1, (2, 2, 2, 40)), 1.0, events, pre=2, post=5)
    assert r.kind == "peri_event_average" and r.time[0] == -2.0
    for again in (r, r.conditions["a"], r.conditions["a"].mean, r.conditions["a"].sem):
        with pytest.raises(ValueError, match="already a peri-event average"):
            peri_event(again, 1.0, events, pre=2, post=5)


@pytest.mark.parametrize("kw", [
    {"tr": 0.0}, {"pre": -1}, {"post": np.nan}, {"step": 0}, {"baseline": "mean"},
    {"max_censored": 2}, {"censored": np.zeros(5, dtype=bool)}, {"censored": [1, 2]},
    {"data": np.zeros((3, 3, 30))},
])
def test_peri_event_bad_args(kw):
    args = dict(data=np.arange(30.0), tr=1.0, events=_ev(10), pre=2, post=2)
    args.update(kw)
    with pytest.raises(ValueError):
        peri_event(**args)


def _slow_reference(data, tr, onsets, time, baseline, censored, max_censored):
    """Mean, sd, sem and n of one condition, one series and one event at a time."""
    nt = data.shape[-1]

    def needs_censored(at):
        i = int(np.floor(at))
        return censored[i] or (at > i and censored[i + 1])

    kept = []
    for onset in onsets:
        first, last = (onset + time[0]) / tr, (onset + time[-1]) / tr
        if first < 0 or last > nt - 1:
            continue
        if censored[int(np.ceil(first)) : int(np.floor(last)) + 1].mean() > max_censored:
            continue
        if baseline != "none" and all(needs_censored((onset + u) / tr) for u in time if u < 0):
            continue
        kept.append(onset)
    mean, sd, sem = [np.full(data.shape[:-1] + (time.size,), np.nan) for _ in range(3)]
    n = np.zeros(mean.shape, dtype=int)
    for voxel in np.ndindex(data.shape[:-1]):
        values = np.full((len(kept), time.size), np.nan)
        for k, onset in enumerate(kept):
            base = []
            for t, u in enumerate(time):
                at = (onset + u) / tr
                if not needs_censored(at):
                    i = int(np.floor(at))
                    w = at - i
                    values[k, t] = float(data[voxel + (i,)])
                    if w > 0:
                        values[k, t] += w * (float(data[voxel + (i + 1,)]) - values[k, t])
                    if u < 0:
                        base.append(values[k, t])
            # a NaN voxel in the baseline makes its mean, and so the whole event, NaN
            if baseline == "percent":
                values[k] = 100.0 * (values[k] - np.mean(base)) / np.mean(base)
            elif baseline == "zscore":
                sd_base = np.std(base, ddof=1) if len(base) > 1 else np.nan
                values[k] = (values[k] - np.mean(base)) / sd_base
            elif baseline == "subtract":
                values[k] = values[k] - np.mean(base)
        for t in range(time.size):
            have = values[:, t][np.isfinite(values[:, t])]
            at = voxel + (t,)
            n[at] = have.size
            if have.size:
                mean[at] = have.mean()
            if have.size > 1:
                sd[at] = have.std(ddof=1)
                sem[at] = sd[at] / np.sqrt(have.size)
    return mean, sd, sem, n


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("baseline", ["percent", "zscore", "subtract", "none"])
def test_peri_event_4d_agrees_with_a_plain_reference(monkeypatch, layout, baseline):
    monkeypatch.setattr(epochs, "_CHUNK_VALUES", 70)  # several chunks, the last one short
    rng = np.random.default_rng(3)
    data = np.array(rng.normal(100, 5, (3, 4, 2, 80)), dtype=np.float32)
    data[0, 1, 1, :] = np.nan
    data[2, 3, 0, 17] = np.nan
    data[1, 0, 1, 40:44] = np.nan
    if layout == "F":
        data = np.asfortranarray(data)
    elif layout == "strided":
        wide = np.zeros((3, 8, 2, 80), dtype=np.float32)
        wide[:, ::2] = data
        data = wide[:, ::2]
        assert not (data.flags.c_contiguous or data.flags.f_contiguous)
    censored = np.zeros(80, dtype=bool)
    censored[[12, 31, 55, 56, 57, 58]] = True
    onsets = {"a": [1.0, 17.3, 57.9, 81.1, 117.7], "b": [33.35, 90.2, 157.0]}
    events = [row for name, at in onsets.items() for row in _ev(*at, name=name)]
    r = peri_event(data, 2.0, events, pre=6, post=14, step=2.5,
                   baseline=baseline, censored=censored, max_censored=0.3)
    # one event outside the run; with a baseline, one more has all its baseline censored
    assert r.conditions["a"].n_events == (4 if baseline == "none" else 3)
    assert r.conditions["b"].n_events == 2
    for name, at in onsets.items():
        got = r.conditions[name]
        mean, sd, sem, n = _slow_reference(data, 2.0, at, r.time, baseline, censored, 0.3)
        np.testing.assert_array_equal(got.n, n)
        for value, expected in ((got.mean, mean), (got.sd, sd), (got.sem, sem)):
            np.testing.assert_allclose(value.astype(np.float32), expected.astype(np.float32),
                                       rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("baseline", ["percent", "zscore", "subtract", "none"])
def test_peri_event_4d_series_and_events_without_values(order, baseline):
    """All-zero, constant and NaN series, and an event left with one baseline time (no z score)."""
    data = np.array(np.random.default_rng(5).normal(100, 5, (2, 3, 2, 60)), dtype=np.float32, order=order)
    data[0, 0, 0, :] = 0.0
    data[0, 0, 1, :] = 7.0
    data[0, 1, 0, :] = np.nan
    censored = np.zeros(60, dtype=bool)
    censored[[27, 28]] = True  # 2 of the 3 baseline volumes of the event at 30 s
    onsets = [10.4, 30.0, 45.6]
    r = peri_event(data, 1.0, _ev(*onsets), pre=3, post=5, baseline=baseline,
                   censored=censored, max_censored=0.5)
    got = r.conditions["a"]
    mean, sd, sem, n = _slow_reference(data, 1.0, onsets, r.time, baseline, censored, 0.5)
    np.testing.assert_array_equal(got.n, n)
    assert n.max() == (2 if baseline == "zscore" else 3)
    for value, expected in ((got.mean, mean), (got.sd, sd), (got.sem, sem)):
        np.testing.assert_allclose(value.astype(np.float32), expected.astype(np.float32),
                                   rtol=1e-6, atol=1e-9)


@pytest.mark.slow
def test_peri_event_4d_memory_and_time(request):
    """96x96x24x900, 20 events of 30 s at TR 2 s: < 500 MB besides the output, < 20 s of one core."""
    data = np.full((96, 96, 24, 900), 100.0, dtype=np.float32, order="F")
    data += np.arange(900, dtype=np.float32) % 7
    events = [{"onset": 21.3 + 85.0 * i, "duration": 30.0, "trial_type": "a"} for i in range(20)]
    tracemalloc.start()
    try:
        start, clock = tracemalloc.get_traced_memory()[0], time.process_time()
        r = peri_event(data, 2.0, events, pre=10.0, post=50.0)
        seconds = time.process_time() - clock
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    got = r.conditions["a"]
    assert got.n_events == 20
    output = sum(a.nbytes for a in (got.mean, got.sd, got.sem, got.n))
    extra = peak - start - output
    line = "peri_event 4D: extra %.0f MB (limit 500), %.1f s of CPU (limit 20)" % (extra / 1e6, seconds)
    # printed after the summary of pytest, so a passing run has it at the end of its log
    request.config.add_cleanup(lambda: print(line, flush=True))
    assert extra < 500e6
    assert seconds < 20.0
