"""The time of a volume: its middle without slice timing, else that of the slice timing."""
from __future__ import annotations

import dataclasses
from functools import lru_cache

import numpy as np
import pytest
import scan_like

from brkraw_fmri import analysis, epochs, steps, timing, window_model_analysis

TR, N, SLICES = 2.0, 160, 10
AFFINE = np.diag([0.3, 0.3, 0.3, 1.0])
MASK = np.ones((3, 3, SLICES), dtype=bool)
TIMES = timing.slice_times("interleaved", TR, n_slices=SLICES)
EVENTS = [{"onset": float(t), "duration": 10.0, "trial_type": "a"} for t in (20, 80, 140, 200, 260)]
MIDDLE = {"time_s": 1.0, "why": "middle of the volume, no slice timing"}
SETTINGS = analysis.TaskSettings(min_cluster=1)
pytestmark = pytest.mark.filterwarnings("ignore:double-gamma. the response lasts")


def planted(t):
    """The response in percent at the times ``t``: 2 percent, blocks through the double gamma."""
    return 2.0 * scan_like.response([(e["onset"], e["duration"]) for e in EVENTS], t)


@lru_cache(maxsize=None)
def scan(sliced, mode="task"):
    """Every slice sampled at its own time, with hardly any noise."""
    raw = np.random.default_rng(1).normal(1000.0, 0.01, MASK.shape + (N,))
    raw += 10.0 * planted(np.arange(N) * TR + TIMES[:, None])
    settings = steps.PreprocessSettings(
        mode, TR, motion=False, smooth_mm=0.0, spikes=False, filter_kind="none",
        slice_times=tuple(TIMES) if sliced else None, slice_axis=2)
    return raw, steps.preprocess(raw, AFFINE, settings, mask=MASK, keep_unsmoothed=True)


def run(sliced):
    return analysis.run_task(scan(sliced)[1], AFFINE, MASK, SETTINGS, EVENTS)


def at_its_start(monkeypatch):
    """A volume without slice timing counts at its start, as before 0.2.0."""
    real = timing.volume_time
    monkeypatch.setattr(timing, "volume_time", lambda tr, slice_reference=None: (
        (0.0, "start") if slice_reference is None else real(tr, slice_reference)))


def saved_before(task):
    """A result as it was saved when a volume counted at its start."""
    record = {k: v for k, v in task.record.items() if k != "volume_time"}
    return dataclasses.replace(task, reference=0.0, record=dict(record, slice_reference_s=0.0),
                               model=dataclasses.replace(task.model, time=np.arange(N) * TR))


# -- V1, V3: one place, and the record -------------------------------------------------

def test_one_place_says_the_time_of_a_volume():
    assert timing.volume_time(2.0) == (1.0, "middle of the volume, no slice timing")
    assert timing.volume_time(2.0, 0.8) == (0.8, "time of the slice timing")
    assert timing.volume_time(2.0, 0.0) == (0.0, "time of the slice timing")
    with pytest.raises(ValueError):
        timing.volume_time(0.0)


@pytest.mark.parametrize("sliced", [False, True])
def test_model_curves_quality_and_records_have_one_time(sliced):
    raw, result = scan(sliced)
    task = run(sliced)
    said = MIDDLE
    if sliced:
        said = {"time_s": result.record["modules"]["slice_timing"]["reference_s"],
                "why": "time of the slice timing"}
    fit, around = analysis.fit_curve(task, (1, 1, 4)), analysis.event_curves(task, (1, 1, 4))
    frames = np.arange(N) * TR + said["time_s"]
    np.testing.assert_array_equal(task.model.time, frames)
    np.testing.assert_array_equal(fit.time, frames)
    late = analysis.run_quality("task", raw, result, AFFINE, MASK, events=EVENTS)
    for record in (task.record, task.model.record, fit.record, around.record, late.record):
        assert record["volume_time"] == said
    for record in (task.record, late.record):
        assert record["slice_reference_s"] == (said["time_s"] if sliced else None)
    # before the preprocessing no slice is moved yet
    early = analysis.run_quality("task", raw, None, AFFINE, MASK, events=EVENTS, tr=TR)
    assert early.record["volume_time"] == MIDDLE


def test_the_quality_check_takes_the_middle_too():
    """An event that ends in the first half of the first kept volume is over before its time."""
    raw = scan(False)[0]
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        "task", TR, leave_out=2, motion=False, smooth_mm=0.0, spikes=False), mask=MASK)
    settings = analysis.TaskSettings(response="boxcar")
    events = [{"onset": 2.5, "duration": 2.0, "trial_type": "a"}] + EVENTS
    model = analysis.task_model(result, settings, events, AFFINE, MASK)
    assert [e["onset"] for e in model.dropped] == [2.5]
    for given in (dict(result=result), dict(result=None, tr=TR, leave_out=2)):
        found = analysis.run_quality("task", raw, affine=AFFINE, mask=MASK, events=events,
                                     task_settings=settings, **given)
        item, = found.block("timing").items
        assert (item.value["kept"], item.value["dropped"]) == (len(EVENTS), 1)


# -- V2: the points of the average are the volumes ----------------------------------------

def test_the_first_point_after_the_event_lies_at_the_middle_of_its_volume():
    task = run(False)
    around = analysis.event_curves(task, (1, 1, 4))
    np.testing.assert_array_equal(around.time, np.arange(-3, 15) * TR + 1.0)
    np.testing.assert_array_equal(task.average.time, around.time)
    # onsets at the start of a volume: each point is that volume of the measured series itself
    fit = analysis.fit_curve(task, (1, 1, 4))
    first = [int(e["onset"] / TR) for e in EVENTS]
    np.testing.assert_allclose(fit.time[first] - [e["onset"] for e in EVENTS], 1.0)
    volumes = np.stack([fit.series[k - 3:k + 15] for k in first])
    volumes -= volumes[:, :3].mean(axis=1, keepdims=True)
    np.testing.assert_allclose(around.conditions["a"]["mean"], volumes.mean(axis=0), atol=0.02)


@pytest.mark.parametrize("onset", [40.0, 40.3, 41.0, 41.7])
def test_an_average_with_an_offset(onset):
    """A ramp is read at its own times; no point before the onset is read from a volume after it."""
    n, reference = 60, 1.0
    times = np.arange(n) * TR + reference
    event = [{"onset": onset - reference, "trial_type": "a"}]
    ramp = epochs.peri_event(times, TR, event, 6.0, 8.0, baseline="none", offset=reference)
    np.testing.assert_array_equal(ramp.time, [-5, -3, -1, 1, 3, 5, 7])
    assert ramp.record()["settings"]["times_s"] == ramp.time.tolist()
    # at -1 s 40.3 and 41.0 need the volume at 41 s, which is not before them; 41.7 comes after it
    lost = onset in (40.3, 41.0)
    want = onset + ramp.time
    want[ramp.time == -1] = np.nan if lost else onset - 1.0
    np.testing.assert_allclose(np.asarray(ramp.conditions["a"].mean), want)
    step = epochs.peri_event(np.where(times >= onset, 1.0, 0.0), TR, event, 6.0, 8.0,
                             baseline="none", offset=reference)
    before = np.asarray(step.conditions["a"].mean)[step.time < 0]
    np.testing.assert_array_equal(before, [0, 0, np.nan if lost else 0])


# the last point before the event: onsets, then mean, SEM and count at -1 s of a ramp that is its time
LAST_POINT = {"at the start of a volume": ((40.0, 60.0), 49.0, 10.0, 2),
              "between volumes": ((40.3, 60.3), np.nan, np.nan, 0),
              "mixed": ((40.0, 60.3), 39.0, np.nan, 1)}


@pytest.mark.parametrize("case", list(LAST_POINT))
def test_the_last_point_before_the_event(case):
    onsets, mean, sem, count = LAST_POINT[case]
    given = dict(tr=TR, events=[{"onset": t - 1.0, "trial_type": "a"} for t in onsets], pre=6.0,
                 post=8.0, offset=1.0)
    ramp = epochs.peri_event(np.arange(60) * TR + 1.0, baseline="none", **given)
    found, k = ramp.conditions["a"], 2
    assert ramp.time[k] == -1.0 and found.n_events == 2
    np.testing.assert_allclose([found.mean[k], found.sem[k]], [mean, sem])
    assert found.n.tolist() == [2, 2, count, 2, 2, 2, 2]
    others = ramp.time != -1.0
    np.testing.assert_allclose(np.asarray(found.mean)[others],
                               np.mean(onsets) + ramp.time[others])
    said = ramp.record()["no_value"]
    assert said["time_s"] == -1.0 and said["events"] == {"a": 2 - count}
    # the baseline takes the points that have a value: 100, 110, 120, else 101.5, 111.5
    level = np.full(60, 200.0)
    for t in onsets:
        level[int(t / TR) - 4:int(t / TR)] = 90.0, 100.0, 110.0, 120.0
    base = np.array([106.5 if t % 1 else 110.0 for t in onsets])
    percent = epochs.peri_event(level, baseline="percent", **given).conditions["a"]
    np.testing.assert_allclose(percent.mean[k + 1], np.mean(100.0 * (200.0 / base - 1.0)))


@pytest.mark.parametrize("case", list(LAST_POINT))
def test_measured_and_fitted_lose_the_same_point(case):
    onsets, _mean, _sem, count = LAST_POINT[case]
    events = [{"onset": t, "duration": 10.0, "trial_type": "a"} for t in onsets]
    task = analysis.run_task(scan(False)[1], AFFINE, MASK, SETTINGS, events)
    found = window_model_analysis.place_curves(task, (1, 1, 4))
    for made in (found["around"], found["model"]):
        curve, k = made.conditions["a"], int(np.flatnonzero(made.time == -1.0)[0])
        others = np.arange(made.time.size) != k
        assert curve["used"] == 2 and not curve["left_out"]
        assert curve["n"][k] == count and (curve["n"][others] == 2).all()
        assert np.isfinite(curve["mean"][others]).all() and np.isfinite(curve["sem"][others]).all()
        assert np.isfinite(curve["mean"][k]) == (count > 0)
        assert np.isfinite(curve["sem"][k]) == (count > 1)
        if count:  # the events that lie at the start of a volume, and no other
            assert curve["mean"][k] == pytest.approx(curve["events"][:count, k].mean())
        assert np.isnan(curve["events"][count:, k]).all()
        assert made.record["modules"]["peri_event"]["no_value"]["events"] == {"a": 2 - count}
    assert task.record["modules"]["peri_event"]["no_value"]["events"] == {"a": 2 - count}
    image = task.average.conditions["a"]
    assert (image.n[..., k] == count).all() and np.isfinite(image.mean[..., k]).all() == (count > 0)


def test_an_event_with_only_that_point_before_it_has_no_baseline():
    given = dict(data=np.arange(60.0) + 100.0, tr=TR, pre=2.0, post=8.0, offset=1.0)
    events = [{"onset": 39.0, "trial_type": "a"}, {"onset": 59.3, "trial_type": "a"}]
    found = epochs.peri_event(events=events, **given)
    assert found.left_out == ({"condition": "a", "onset": 59.3, "reason": "no_baseline"},)
    kept = epochs.peri_event(events=events, baseline="none", **given)
    assert not kept.left_out and kept.conditions["a"].n[0] == 1


def test_the_window_and_the_offset_of_an_average():
    given = dict(data=np.arange(40.0), tr=TR, events=[{"onset": 40.0}], baseline="none")
    times = {(0.0, 0.0): [1], (0.5, 0.5): [-1, 1], (3.0, 3.0): [-3, -1, 1, 3], (4.0, 4.0): [-3, -1, 1, 3]}
    for (pre, post), want in times.items():
        assert epochs.peri_event(pre=pre, post=post, offset=1.0, **given).time.tolist() == want
    for wrong in (-0.5, 2.0, np.nan):
        with pytest.raises(ValueError, match="offset"):
            epochs.peri_event(pre=4.0, post=4.0, offset=wrong, **given)


# -- V3: a result that was saved before ------------------------------------------------------

def test_a_result_saved_before_keeps_its_time():
    old = saved_before(run(False))
    around, fit = (f(old, (1, 1, 4)) for f in (analysis.event_curves, analysis.fit_curve))
    np.testing.assert_array_equal(around.time, np.arange(-3, 16) * TR)
    np.testing.assert_array_equal(fit.time, np.arange(N) * TR)
    assert "volume_time" not in around.record and "volume_time" not in fit.record
    assert "volume_time" not in analysis.rethreshold(old, p=0.01, correction="none",
                                                     min_cluster=1).record


# -- V4: known truth ---------------------------------------------------------------------------

def errors(task):
    """How far the mean effect, the fitted curve and the average lie from what was planted."""
    slices = [(1, 1, z) for z in range(SLICES)]
    fits = [analysis.fit_curve(task, at) for at in slices]
    curves = [analysis.event_curves(task, at) for at in slices]
    fitted = np.mean([c.fitted for c in fits], axis=0)
    truth = planted(fits[0].time)
    average = np.mean([c.conditions["a"]["mean"] for c in curves], axis=0)
    around = planted(EVENTS[1]["onset"] + curves[0].time)
    return (abs(task.maps["a"]["effect"].mean() - 2.0),
            np.abs(fitted - fitted.mean() - truth + truth.mean()).max(),
            np.abs(average - around).max())


def test_the_middle_is_nearer_to_the_truth_than_the_start(monkeypatch):
    new = errors(run(False))
    at_its_start(monkeypatch)
    task = run(False)
    assert task.reference == 0.0
    old = errors(task)
    print("effect, fitted curve, average: off by %s at the middle, by %s at the start" % (
        np.round(new, 4), np.round(old, 4)))
    assert all(a < 0.7 * b for a, b in zip(new, old)) and new[2] < 0.2 * old[2]


def test_with_slice_timing_nothing_changes(monkeypatch):
    new = run(True)
    curves = analysis.event_curves(new, (1, 1, 4))
    np.testing.assert_array_equal(curves.time, np.arange(-3, 16) * TR)  # as before
    at_its_start(monkeypatch)
    old = run(True)
    np.testing.assert_array_equal(new.model.X, old.model.X)
    np.testing.assert_array_equal(new.maps["a"]["effect"], old.maps["a"]["effect"])
    np.testing.assert_array_equal(curves.conditions["a"]["mean"],
                                  analysis.event_curves(old, (1, 1, 4)).conditions["a"]["mean"])


def test_a_resting_state_does_not_change(monkeypatch):
    result = scan(False, "rest")[1]
    new = analysis.run_rest(result, AFFINE, MASK, analysis.RestSettings())
    assert "volume_time" not in new.record and new.record["slice_reference_s"] == 0.0
    at_its_start(monkeypatch)
    old = analysis.run_rest(result, AFFINE, MASK, analysis.RestSettings())
    assert new.record == old.record
    for name in ("alff", "falff", "reho"):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
