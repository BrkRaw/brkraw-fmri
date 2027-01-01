"""A task from the made scan of scan_like through preprocessing, quality check, GLM, FIR and average.

What the effects have to be is worked out here from the known curves alone: the noise-free signal of
a region is fitted with a design made by hand. Of the package only the motion parameters and the
censored volumes go into that design.
"""
from __future__ import annotations

from functools import lru_cache

import nibabel as nib
import numpy as np
import pytest

import scan_like
from brkraw_fmri import analysis, paradigm, steps

LEFT, RIGHT = 11, 12  # the regions that answer to the conditions a and b
PRE, POST = 3, 9  # volumes of the average before and after the onset
CASES = [(species, slices, moved) for species in ("mouse", "rat") for slices in (False, True)
         for moved in (False, True)]
cases = pytest.mark.parametrize("species, slices, moved", CASES)
pytestmark = pytest.mark.filterwarnings("ignore:double-gamma. the response lasts")


def settings_of(s, slices, moved):
    return steps.PreprocessSettings(
        "task", s.tr, leave_out=s.left_out, motion=moved, smooth_mm=0.0, filter_kind="high",
        low=1.0 / 128.0, slice_times=tuple(s.slice_times) if slices else None)


def inner_mask(s):
    """The brain without the faces of the volume, where a moved voxel can only hold the nearest
    measured value."""
    out = np.zeros_like(s.mask)
    out[1:-1, 1:-1, 1:-1] = s.mask[1:-1, 1:-1, 1:-1]
    return out


@lru_cache(maxsize=None)
def made(species, slices, moved, small=True):
    """``moved`` False: the images stay as they are and the known motion is in the model."""
    s = scan_like.scan(species, "task", small=small)
    mask = inner_mask(s)
    return s, mask, steps.preprocess(s.data(), s.affine, settings_of(s, slices, moved), mask=mask,
                                     motion_params=None if moved else s.motion, keep_unsmoothed=True)


@lru_cache(maxsize=None)
def task_of(species, slices, moved, response="spm", small=True):
    s, mask, result = made(species, slices, moved, small)
    return analysis.run_task(result, s.affine, mask, analysis.TaskSettings(
        response=response, min_cluster=5, average=small, pre=PRE * s.tr, post=POST * s.tr),
        s.events, s.labels, dict(s.names))


def inside_of(s, label):
    """The voxels of a region whose neighbors are all of the region, before and after the jump."""
    core = s.truth.core == label
    out = core.copy()
    for axis in range(3):
        out &= np.roll(core, 1, axis) & np.roll(core, -1, axis)
    return out if out.sum() >= 5 else core


def calm(s, mask):
    """Voxels with a signal and no response, not beside a region."""
    near = s.labels > 0
    for axis in range(3):
        near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)
    return mask & ~near & (s.truth.baseline > 700.0)


def frames_of(s, slices):
    """The times of the kept volumes, from the first volume of the scan: the middle of the volume
    without slice timing."""
    return np.arange(s.left_out, s.volumes) * s.tr + (s.slice_times.mean() if slices else s.tr / 2)


def rows_of(s, name):
    return [(e["onset"], e["duration"]) for e in s.events if e["trial_type"] == name]


def first_of(frames, onset):
    return next(k for k, t in enumerate(frames) if t >= onset - 0.0015)


def hand_responses(s, slices, response):
    """condition -> columns. In a FIR an event that begins in the volumes left out counts from the
    first kept volume on; a smooth response sees it at its true time."""
    frames = frames_of(s, slices)
    out = {}
    for name in "ab":
        if response == "fir":
            columns = np.zeros((frames.size, int(np.ceil(20.0 / s.tr))))
            for onset, _duration in rows_of(s, name):
                at = first_of(frames, onset)
                for j in range(columns.shape[1]):
                    if at + j < frames.size:
                        columns[at + j, j] = 1.0
        else:
            columns = scan_like.response(rows_of(s, name), frames)[:, None]
        out[name] = columns
    return out


def expected(s, slices, response, result):
    """(condition, region) -> the effect in percent that the noise-free signal gives."""
    columns = hand_responses(s, slices, response)
    n = s.volumes - s.left_out
    edge = int(np.ceil(2 * n * s.tr / 128.0))  # the cosines below 1/128 Hz are 1 to edge - 1
    slow = [np.cos(np.pi * (np.arange(n) + 0.5) * k / n) for k in range(edge)]
    X = np.column_stack([columns["a"], columns["b"]] + slow + list(result.motion.T))[result.censor]
    bins = columns["a"].shape[1]
    out = {}
    for name, label in (("a", LEFT), ("b", RIGHT)):
        truth = s.truth.percent[name] * s.truth.curves[name][:, s.left_out:]
        if slices:  # every slice moved to the middle of the volume
            truth = np.tile(s.truth.percent[name] * scan_like.response(
                rows_of(s, name), frames_of(s, slices)), (truth.shape[0], 1))
        share = inside_of(s, label).sum(axis=(0, 1))
        y = share @ truth / share.sum()
        beta = np.linalg.lstsq(X, y[result.censor], rcond=None)[0]
        out["a", label], out["b", label] = beta[:bins].mean(), beta[bins:2 * bins].mean()
    for name in "ab":
        out[name, 37] = 0.0
    return out


def found_effects(s, mask, out):
    """The mean effect inside each region over that of the rest of the brain, which has the global
    signal alone."""
    return {(name, label): (out.maps[name]["effect"][inside_of(s, label)].mean()
                            - out.maps[name]["effect"][calm(s, mask)].mean())
            for name in "ab" for label in s.names}


def check_side(s, out):
    for name, label, sign in (("a", LEFT, -1), ("b", RIGHT, 1)):
        top = max(out.clusters[name]["table"], key=lambda row: abs(row["peak"]))
        assert top["peak"] > 0 and top["peak_region_name"] == s.names[label]
        assert np.sign((s.affine @ np.append(top["centroid_ijk"], 1.0))[0]) == sign


@cases
def test_two_percent_in_the_right_region(species, slices, moved):
    s, mask, result = made(species, slices, moved)
    out = task_of(species, slices, moved)
    assert out.model.counts == {"a": {"used": 4, "dropped": 0}, "b": {"used": 4, "dropped": 0}}
    found, want = found_effects(s, mask, out), expected(s, slices, "spm", result)
    for key, value in want.items():
        assert found[key] == pytest.approx(value, abs=0.3), key
        assert value == pytest.approx(2.0 if key in (("a", LEFT), ("b", RIGHT)) else 0.0, abs=0.4)
    check_side(s, out)


@pytest.mark.parametrize("species", ["mouse", "rat"])
@pytest.mark.parametrize("small", [True, False])
def test_an_event_in_the_startup_volumes_counts_at_its_true_time(species, small):
    """Without noise, drift and motion. One event of a goes on into the kept volumes and one of b
    is over before them; the answers to both reach into the run."""
    s = scan_like.scan(species, "task", small=small)
    events = [dict(e) for e in s.events]
    events.append({"onset": round(0.4 * s.tr, 3), "duration": round(2.3 * s.tr, 3), "trial_type": "b"})
    start = s.left_out * s.tr
    assert events[0]["trial_type"] == "a" and events[0]["onset"] < start
    assert events[0]["onset"] + events[0]["duration"] > start
    assert events[-1]["onset"] + events[-1]["duration"] < start - 1.0
    data = np.repeat(s.truth.baseline[..., None], s.volumes, axis=3)
    for name, label in (("a", LEFT), ("b", RIGHT)):
        rows = [(e["onset"], e["duration"]) for e in events if e["trial_type"] == name]
        data[s.labels == label] *= 1.0 + s.truth.percent[name] / 100.0 * scan_like.response(
            rows, (np.arange(s.volumes) + 0.5) * s.tr)
    mask = s.mask & ~s.truth.no_signal
    result = steps.preprocess(data, s.affine, settings_of(s, False, False), mask=mask,
                              motion_params=np.zeros((s.volumes, 6)))
    out = analysis.run_task(result, s.affine, mask, analysis.TaskSettings(
        min_cluster=5, motion_columns=0, pre=PRE * s.tr, post=POST * s.tr), events)
    for name, own in (("a", LEFT), ("b", RIGHT)):
        for label in s.names:
            effect = out.maps[name]["effect"][mask & (s.labels == label)]
            np.testing.assert_allclose(effect, 2.0 if label == own else 0.0, atol=0.02,
                                       err_msg="%s in %s" % (name, s.names[label]))
    assert out.model.dropped == [] and out.model.counts["b"]["dropped"] == 0
    assert [e["onset"] for e in out.model.events] == [e["onset"] - start for e in events]
    # the average keeps the rule of the volumes: no window for the event that is over before them
    left = analysis.event_curves(out, s.labels == RIGHT).conditions["b"]["left_out"]
    assert {"onset": events[-1]["onset"], "reason": "over before the first kept volume"} in left


@cases
def test_fir_bins_and_effects(species, slices, moved):
    s, mask, result = made(species, slices, moved)
    out = task_of(species, slices, moved, "fir")
    for name, columns in hand_responses(s, slices, "fir").items():
        np.testing.assert_array_equal(out.model.regressors[name], columns)
    found, want = found_effects(s, mask, out), expected(s, slices, "fir", result)
    for key, value in want.items():
        assert found[key] == pytest.approx(value, abs=0.3), key


@cases
def test_average_around_the_events(species, slices, moved):
    s, mask, result = made(species, slices, moved)
    out = task_of(species, slices, moved)
    frames = frames_of(s, slices)
    at = 0.0 if slices else s.tr / 2  # the first point after the event
    steps_of = np.arange(-PRE, POST + 1 if slices else POST)
    rest = analysis.event_curves(out, calm(s, mask))
    for name, label in (("a", LEFT), ("b", RIGHT)):
        got = analysis.event_curves(out, inside_of(s, label))
        np.testing.assert_allclose(got.time, steps_of * s.tr + at)
        y = 100.0 + s.truth.percent[name] * scan_like.response(
            rows_of(s, name), np.arange(s.left_out, s.volumes) * s.tr + s.slice_times.mean())
        y[~result.censor] = np.nan
        curves, reasons = [], {}
        for onset, _duration in rows_of(s, name):
            after = first_of(frames, onset + at)
            on = frames[after] - onset - at <= 0.0015
            part = 1.0 if on else (onset + at - frames[after - 1]) / s.tr if after else 0.0
            v = steps_of + after
            if v[0] - (not on) < 0 or v[-1] >= frames.size:
                reasons[onset] = "outside_run"
                continue
            if (~result.censor[v[0]:v[-1] + (1 if on else 0)]).mean() > 0.2:
                reasons[onset] = "too_censored"
                continue
            values = y[v] if on else (1 - part) * y[v - 1] + part * y[v]
            late = (steps_of < 0) & (v >= first_of(frames, onset))
            if not on:
                values[late] = np.nan  # it would need a volume after the event
            if np.isnan(values[:PRE]).all():
                reasons[onset] = "no_baseline"
                continue
            base = np.nanmean(values[:PRE])
            curves.append(100.0 * (values / base - 1.0))
        entry = got.conditions[name]
        assert {r["onset"]: r["reason"] for r in entry["left_out"]} == reasons
        assert entry["used"] == len(curves) >= 1
        count = np.isfinite(curves).sum(axis=0)
        np.testing.assert_array_equal(entry["n"], count)
        want = np.where(count, np.nansum(curves, axis=0) / np.maximum(count, 1), np.nan)
        have = entry["mean"] - rest.conditions[name]["mean"]
        np.testing.assert_allclose(have, want, atol=0.8 / np.sqrt(len(curves)))


@cases
def test_quality_before_and_after(species, slices, moved):
    s, mask, result = made(species, slices, moved)
    given = dict(labels=s.labels, table=dict(s.names), events=s.events, template_mask=mask)
    early = analysis.run_quality("task", s.data(), None, s.affine, mask, tr=s.tr,
                                 leave_out=s.left_out, motion_params=s.motion, **given)
    late = analysis.run_quality("task", s.data(), result, s.affine, mask,
                                task_settings=analysis.TaskSettings(), **given)
    at = s.truth.jump - s.left_out
    for q in (early, late):
        items = {i.key: i for b in q.blocks for i in b.items}
        timing = items["stimulus_timing"]
        assert (timing.value["kept"], timing.value["dropped"], timing.level) == (8, 0, "none")
        assert items["steady_start"].value > 0.9 and items["steady_start"].level != "none"
        fd = np.asarray(items["motion_fd"].value["fd"])
        assert int(np.argmax(fd)) == at and np.delete(fd, at).max() < 0.05 < fd[at]
        lost = np.flatnonzero(~np.asarray(items["motion_fd"].value["keep"], dtype=bool))
        assert set(range(at - 1, at + 3)) <= set(lost)
    items = {i.key: i for b in late.blocks for i in b.items}
    assert not result.censor[at - 1:at + 3].any()
    step = result.motion[at:].mean(axis=0) - result.motion[:at].mean(axis=0)
    true = s.motion[s.truth.jump:].mean(axis=0) - s.motion[s.left_out:s.truth.jump].mean(axis=0)
    assert np.all(np.abs(step - true)[:3] < 0.1 * np.array(s.voxel))
    for row in items["volumes_lost"].value:
        x = hand_responses(s, slices, "spm")[row["condition"]][:, 0]
        volumes = x > 0.1 * x.max()
        assert row["volumes"] == pytest.approx(volumes.sum(), abs=1)
        assert row["censored"] == pytest.approx((volumes & ~result.censor).sum(), abs=1)
    # conditions, motion columns, constant and the cosines below 1/128 Hz
    columns = 2 + 6 + int(np.ceil(2 * result.censor.size * s.tr / 128.0))
    assert items["degrees_of_freedom"].value["dof"] == result.censor.sum() - columns


@pytest.mark.parametrize("species", ["mouse", "rat"])
def test_without_any_motion_correction_the_sides_are_right(species):
    s = scan_like.scan(species, "task", small=True)
    result = steps.preprocess(s.data(), s.affine, settings_of(s, True, False), mask=s.mask)
    out = analysis.run_task(result, s.affine, s.mask, analysis.TaskSettings(
        min_cluster=5, average=False), s.events, s.labels, dict(s.names))
    assert result.motion is None and "motion_tx" not in out.model.names
    check_side(s, out)


def test_a_brain_at_the_face_of_the_volume_keeps_its_signal():
    s = scan_like.scan("mouse", "task", small=True)
    result = steps.preprocess(s.data(), s.affine, settings_of(s, True, True), mask=s.mask)
    assert (result.series[s.mask & ~s.truth.no_signal] != 0).all()


@pytest.mark.parametrize("species", ["mouse", "rat"])
def test_a_scan_from_files_and_as_integers(species, tmp_path):
    """The stored integers with their slope, read from the file, give what the values give."""
    s, mask, result = made(species, True, True)
    written = scan_like.write_study(tmp_path, species, small=True, scans=((5, "task"),))[5]
    image = nib.load(str(written.image))
    again = steps.preprocess(np.asanyarray(image.dataobj), image.affine, settings_of(s, True, True),
                             mask=mask)
    np.testing.assert_allclose(again.series, result.series, atol=0.05)
    assert np.array_equal(again.censor, result.censor)
    out = analysis.run_task(again, image.affine, mask, task_of(species, True, True).settings,
                            paradigm.read_events(written.events), s.labels, dict(s.names))
    for name in "ab":
        np.testing.assert_allclose(out.maps[name]["effect"][mask],
                                   task_of(species, True, True).maps[name]["effect"][mask], atol=0.02)
    whole = np.rint(s.data()).astype(np.int16)  # integers without a slope
    for slices, moved in ((False, False), (True, True)):
        one, two = (steps.preprocess(values, s.affine, settings_of(s, slices, moved), mask=mask)
                    for values in (whole, whole.astype(np.float64)))
        np.testing.assert_allclose(one.series, two.series, atol=1e-3)
        np.testing.assert_allclose(one.cleaned[mask], two.cleaned[mask], atol=0.01)


def test_the_whole_mouse_scan():
    s, mask, result = made("mouse", True, True, False)
    out = task_of("mouse", True, True, small=False)
    truth = np.flatnonzero(s.truth.censored) - s.left_out
    assert not result.censor[truth].any() and result.censor.mean() > 0.9
    found = found_effects(s, mask, out)
    for (name, label), value in found.items():
        assert value == pytest.approx(2.0 if (name, label) in (("a", LEFT), ("b", RIGHT)) else 0.0,
                                      abs=0.2), (name, label)
    check_side(s, out)
    for name, label in (("a", LEFT), ("b", RIGHT)):
        inside, region = out.clusters[name]["labels"] > 0, s.labels == label
        assert 2.0 * (inside & region).sum() / (inside.sum() + region.sum()) > 0.75
