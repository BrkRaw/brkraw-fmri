"""Tests of brkraw_fmri.analysis (steps 3 and 4 without a window) on made scans of known truth."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import re
import threading
import time
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from brkraw_fmri import (Cancelled, __version__, analysis, clean, clusters, epochs, glm, hrf,
                         metrics, output, preprocess, rest, space, specificity, stats, steps, study_mask,
                         timing)
from brkraw_fmri.quality import common as qcommon
from brkraw_fmri.quality import rest as qrest
from brkraw_fmri.quality import task as qtask

SHAPE = (16, 16, 6)
AFFINE = np.diag([0.3, 0.3, 0.3, 1.0])
TR = 2.0
MIDDLE = TR / 2.0  # the time of a volume without slice timing
N = 150  # volumes of the task scan after the four that may be left out
LOW = 1.0 / 128.0
BOX_A = (slice(3, 7), slice(3, 7), slice(2, 4))
BOX_B = (slice(9, 13), slice(9, 13), slice(2, 4))
EVENTS = [{"onset": float(t), "duration": 10.0, "trial_type": name}
          for t, name in ((20, "a"), (60, "b"), (100, "a"), (140, "b"), (180, "a"), (220, "b"),
                          (260, "a"))]
NAMES = {1: "S1_L", 2: "S1_R", 3: "RSC_L"}
BOXES = {1: (slice(2, 6), slice(2, 6), slice(2, 4)), 2: (slice(10, 14), slice(2, 6), slice(2, 4)),
         3: (slice(6, 10), slice(10, 14), slice(2, 4))}
REST_N = 200


def made_mask():
    out = np.zeros(SHAPE, dtype=bool)
    out[1:15, 1:15, :] = True
    return out


def made_labels():
    out = np.zeros(SHAPE, dtype=np.int16)
    for label, box in BOXES.items():
        out[box] = label
    return out


def near(box):
    """The box and one voxel around it."""
    out = np.zeros(SHAPE, dtype=bool)
    out[tuple(slice(s.start - 1, s.stop + 1) for s in box)] = True
    return out


def inside(box):
    out = np.zeros(SHAPE, dtype=bool)
    out[box] = True
    return out


def response(times, name):
    """The made response to the events of one condition: its own convolution (double gamma)."""
    dt = 0.01
    s = np.arange(0.0, 32.0, dt)
    with np.errstate(divide="ignore"):
        kernel = sum(w * np.where(s > 0, np.exp((k - 1) * np.log(s) - s), 0.0)
                     / float(np.prod(np.arange(1, k))) for k, w in ((6, 1.0), (16, -1.0 / 6.0)))
    grid = np.arange(0.0, times[-1] + 2.0, dt)
    box = np.zeros(grid.size)
    for event in EVENTS:
        if event["trial_type"] == name:
            box[(grid >= event["onset"]) & (grid < event["onset"] + event["duration"])] = 1.0
    return np.interp(times, grid, np.convolve(box, kernel / kernel.sum())[:grid.size])


def made_motion(n, jump):
    out = np.random.default_rng(3).normal(0.0, 0.003, (n, 6))
    out[:, 3:] *= 0.1
    out[jump:, 0] += 0.2
    return out


def task_scan():
    """2 percent in box A for "a" and in box B for "b", drift, a motion effect, noise."""
    n = N + 4
    t = np.arange(n) * TR + MIDDLE
    params = made_motion(n, 80)
    drift = 8.0 * np.cos(np.pi * (np.arange(n) + 0.5) / n) + 2.0 * np.linspace(-1, 1, n)
    raw = np.random.default_rng(5).normal(0.0, 1.0, SHAPE + (n,)) + 1000.0 + drift + 300.0 * params[:, 0]
    raw[BOX_A] += 20.0 * response(t, "a")
    raw[BOX_B] += 20.0 * response(t, "b")
    return raw, params


def preprocess_task(leave_out=0, **changes):
    raw, params = task_scan()
    values = dict(mode="task", tr=TR, leave_out=leave_out, motion=False, smooth_mm=0.0,
                  filter_kind="high", low=LOW)
    values.update(changes)
    settings = steps.PreprocessSettings(**values)
    return steps.preprocess(raw, AFFINE, settings, mask=made_mask(), motion_params=params,
                            keep_unsmoothed=True)


def rest_scan(global_sd=0.0):
    """Box 1 and 2 correlate with r 0.8, box 3 with neither; all signals lie in the band."""
    rng = np.random.default_rng(11)
    frequencies = np.arange(5, 36) / (REST_N * TR)
    phase = 2 * np.pi * np.outer(np.arange(REST_N) * TR, frequencies)
    waves = np.hstack([np.cos(phase), np.sin(phase)])
    q = np.linalg.qr(waves @ rng.standard_normal((waves.shape[1], 4)))[0] * np.sqrt(REST_N)
    signals = {1: q[:, 0], 2: 0.8 * q[:, 0] + 0.6 * q[:, 1], 3: q[:, 2]}
    raw = rng.normal(0.0, 1.0, SHAPE + (REST_N,)) + 1000.0 + global_sd * q[:, 3]
    for label, box in BOXES.items():
        raw[box] += 10.0 * signals[label]
    return raw, made_motion(REST_N, 100)


def preprocess_rest(global_sd=0.0, **changes):
    raw, params = rest_scan(global_sd)
    values = dict(mode="rest", tr=TR, motion=False, smooth_mm=0.3, filter_kind="band", low=0.01,
                  high=0.1)
    values.update(changes)
    settings = steps.PreprocessSettings(**values)
    return steps.preprocess(raw, AFFINE, settings, mask=made_mask(), motion_params=params,
                            keep_unsmoothed=True)


TASK = dict(n_sim=200, cluster_alpha=0.01)
REST = dict(seeds=["S1_L"], connected=("S1_L", "S1_R"), unconnected="RSC_L", surrogates=100)


@pytest.fixture(scope="module")
def task_data():
    return preprocess_task()


@pytest.fixture(scope="module")
def task(task_data):
    return analysis.run_task(task_data, AFFINE, made_mask(), analysis.TaskSettings(**TASK), EVENTS,
                             made_labels(), NAMES)


@pytest.fixture(scope="module")
def rest_data():
    return preprocess_rest()


@pytest.fixture(scope="module")
def resting(rest_data):
    return analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(**REST),
                             made_labels(), NAMES)


def test_rest_not_restricted_to_the_mask_is_as_without_a_mask(rest_data):
    off, none = (analysis.run_rest(rest_data, AFFINE, mask, analysis.RestSettings(
        restrict_to_mask=flag, **REST), made_labels(), NAMES)
        for mask, flag in ((made_mask(), False), (None, True)))
    assert off.record["settings"]["restrict_to_mask"] is False

    def arrays(found):
        out = {name: getattr(found, name) for name in ("alff", "falff", "reho")}
        for variant, one in found.matrices.items():
            out["matrix " + variant] = one.r
            out["regions " + variant] = found.regions[variant].series
        for variant, seeds in found.seed_values.items():
            out.update({"%s %s" % (variant, name): v for name, v in seeds.items()})
        return out

    before, after = arrays(off), arrays(none)
    assert set(before) == set(after)
    for name, values in before.items():
        np.testing.assert_array_equal(values, after[name], name)
    masked = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(**REST),
                               made_labels(), NAMES)
    assert not np.array_equal(masked.reho, off.reho, equal_nan=True)


# -- A17: known truth -------------------------------------------------------------

def test_task_effect_and_clusters(task):
    assert 0 < (~task.keep).sum() < 30
    for name, box, other in (("a", BOX_A, BOX_B), ("b", BOX_B, BOX_A)):
        effect = task.maps[name]["effect"]
        assert abs(effect[box].mean() - 2.0) < 0.1
        assert np.abs(effect[box] - 2.0).max() < 0.2
        assert np.abs(effect[other].mean()) < 0.1
        found = task.clusters[name]["labels"] > 0
        assert found[box].all()
        assert not (found & ~near(box)).any()
        row = task.clusters[name]["table"][0]
        assert row["shares"] and row["peak_region_name"]
        item = task.quality[name]
        assert item.key == "activation_map" and item.value["min_cluster_voxels"] == task.min_cluster
        np.testing.assert_array_equal(item.value["map"], task.maps[name]["z"])
        p = task.maps[name]["p"]
        np.testing.assert_array_equal(found[box], p[box] < 0.001)


def shifted(events):
    """The events from the time of the first volume, as ``epochs.peri_event`` counts."""
    return [dict(e, onset=e["onset"] - MIDDLE) for e in events]


def test_task_average_is_the_made_curve(task):
    curves = analysis.event_curves(task, inside(BOX_A))
    n = task.keep.size
    made = 1000.0 + 20.0 * response(np.arange(n) * TR + MIDDLE, "a")
    truth = epochs.peri_event(made, TR, shifted([e for e in EVENTS if e["trial_type"] == "a"]), 6.0,
                              task.settings.post, censored=~task.keep,
                              offset=MIDDLE).conditions["a"].mean
    truth = np.asarray(truth)
    measured = curves.conditions["a"]["mean"]
    good = np.isfinite(truth)
    assert np.abs(measured[good] - truth[good]).max() < 0.05 * np.abs(truth[good]).max()
    assert curves.conditions["a"]["total"] == 4
    assert curves.conditions["a"]["used"] + len(curves.conditions["a"]["left_out"]) == 4
    assert curves.conditions["a"]["events"].shape == (curves.conditions["a"]["used"],
                                                      curves.time.size)
    image = np.asarray(task.average.conditions["a"].mean)
    assert np.nanmax(np.abs(image[BOX_A].mean(axis=(0, 1, 2)) - measured)) < 0.1
    # pre 5 s and post the longest event + 20 s, both up to a whole number of TR; the points are
    # the middles of the volumes in between
    assert (task.settings.pre, task.settings.post) == (6.0, 30.0)
    np.testing.assert_array_equal(curves.time, np.arange(-5.0, 30.0, 2.0))


def test_leaving_volumes_out_gives_the_same_effect(task):
    other = analysis.run_task(preprocess_task(leave_out=4), AFFINE, made_mask(),
                              analysis.TaskSettings(average=False, **TASK), EVENTS)
    assert other.average is None and other.keep.size == N
    assert abs(other.maps["a"]["effect"][BOX_A].mean()
               - task.maps["a"]["effect"][BOX_A].mean()) < 0.04
    assert abs(other.maps["a"]["effect"][BOX_A].mean() - 2.0) < 0.1
    assert other.model.events[0]["onset"] == 20.0 - 4 * TR


def test_fit_curve(task):
    curve = analysis.fit_curve(task, inside(BOX_A))
    assert np.isnan(curve.series[~task.keep]).all() and np.isnan(curve.fitted[~task.keep]).all()
    assert np.corrcoef(curve.series[task.keep], curve.fitted[task.keep])[0, 1] > 0.99
    assert abs(curve.series[task.keep].mean()) < 1e-9
    assert curve.time.size == task.keep.size


def test_dropped_events_and_contrast_expressions():
    result = preprocess_task(leave_out=4)
    events = EVENTS + [{"onset": 0.0, "duration": 2.0, "trial_type": "a"},
                       {"onset": 2000.0, "duration": 2.0, "trial_type": "b"}]
    settings = analysis.TaskSettings(contrasts={"d": "a - b", "e": "2*a - b - b*1", "w": [1, -1],
                                                "m": {"a": 1.0, "b": -1.0}})
    model = analysis.task_model(result, settings, events, AFFINE, made_mask())
    # the answer to the event at 0 s reaches into the run: a smooth response counts it
    assert model.counts == {"a": {"used": 5, "dropped": 0}, "b": {"used": 3, "dropped": 1}}
    assert [r["reason"] for r in model.dropped] == ["starts at or after the end of the run"]
    assert model.events[-1] == {"onset": -4 * TR, "duration": 2.0, "trial_type": "a",
                                "scan_onset": 0.0}
    for response_ in ("boxcar", "fir"):
        by_volumes = analysis.task_model(result, dataclasses.replace(settings, response=response_),
                                         events, AFFINE, made_mask())
        assert by_volumes.counts == {"a": {"used": 4, "dropped": 1}, "b": {"used": 3, "dropped": 1}}
        assert [r["reason"] for r in by_volumes.dropped] == ["over before the first kept volume",
                                                             "starts at or after the end of the run"]
    with pytest.raises(ValueError, match="a response of 'c' that the run does not hold"):
        analysis.task_model(result, analysis.TaskSettings(), EVENTS + [
            {"onset": -60.0, "duration": 2.0, "trial_type": "c"}], AFFINE, made_mask())
    np.testing.assert_array_equal(model.vectors["d"], model.vectors["w"])
    np.testing.assert_array_equal(model.vectors["d"], model.vectors["m"])
    np.testing.assert_array_equal(model.vectors["e"], 2 * model.vectors["d"])


def test_default_contrasts_notch_and_per_condition_response():
    result = preprocess_task(notch=[(0.2, 0.01)])
    settings = analysis.TaskSettings(response={"a": {"name": "spm", "params": {"peak": 5.0}}},
                                     derivatives=("time",))
    model = analysis.task_model(result, settings, EVENTS, AFFINE, made_mask())
    assert list(model.vectors) == ["a", "b", "all conditions (mean)"]
    assert any(n.startswith("notch_cos_") for n in model.names)
    assert "a_derivative" in model.names
    assert model.settings.response["conditions"]["a"]["params"]["peak"] == 5.0
    assert model.settings.response["conditions"]["b"]["params"]["peak"] == 6.0
    again = analysis.TaskSettings.from_mapping(json.loads(json.dumps(model.record["settings"])))
    np.testing.assert_array_equal(
        analysis.task_model(result, again, EVENTS, AFFINE, made_mask()).X, model.X)


def test_rest_finds_the_made_pair(resting):
    r = resting.matrices["without_gsr"].r
    assert abs(r[0, 1] - 0.8) < 0.1
    assert abs(r[0, 2]) < 0.2 and abs(r[1, 2]) < 0.2
    seed = resting.seed_maps["without_gsr"].r[0]
    assert seed[BOXES[2]].mean() > 0.6
    assert abs(seed[BOXES[3]].mean()) < 0.25
    np.testing.assert_array_equal(resting.seed_values["without_gsr"]["S1_L"],
                                  resting.seed_maps["without_gsr"].z[0])
    assert resting.homotopic["without_gsr"].pairs[0]["left"] == "S1_L"
    link, both = resting.quality
    assert link.key == "link_to_motion" and abs(link.value) < 0.5
    assert both.value[0]["without_gsr"] == r[0, 1]
    assert both.value[0]["with_gsr"] == resting.matrices["with_gsr"].r[0, 1]
    assert resting.specificity.without_gsr.pair.s > 0
    background = made_mask() & ~(near(BOXES[1]) | near(BOXES[2]) | near(BOXES[3]))
    for volume in (resting.alff, resting.reho):
        assert volume[BOXES[1]].mean() > 2 * volume[background].mean()
    assert resting.falff[BOXES[1]].mean() > resting.falff[background].mean()


def test_left_right_of_the_chosen_regions_only(rest_data, monkeypatch):
    """Left against right of the chosen regions by hand; nothing over the whole atlas."""
    def refused(*args, **kwargs):
        raise AssertionError("the index of the whole atlas was computed")

    monkeypatch.setattr(specificity, "homotopic_index", refused)
    labels = made_labels()
    labels[10:13, 10:13, 2:4] = 4
    labels[1:3, 12:14, 4:6] = 5
    labels[12:14, 12:14, 4:6] = 6
    labels[7:9, 7:9, 0:1] = 7
    table = {1: "SSp-ul-L", 2: "SSp-ul-R", 3: "RSPd-L", 4: "RSPd-R", 5: "MOp-L", 6: "MOp-R",
             7: "RSPv-L"}
    base = dict(REST, seeds=[], connected=("SSp-ul-L", "SSp-ul-R"), alff=False, falff=False,
                reho=False)
    found = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(**dict(
        base, unconnected=("RSPd-L", "RSPd-R", "RSPv-L"))), labels, table)
    chosen = found.record["modules"]["specificity"]["chosen_left_right"]
    json.dumps(chosen, allow_nan=False)
    assert set(chosen["variants"]) == {"without_gsr", "with_gsr"}
    for variant, rows in chosen["variants"].items():
        assert [(p["name"], p["left"], p["right"]) for p in rows] == [
            ("ssp ul", "SSp-ul-L", "SSp-ul-R"), ("rspd", "RSPd-L", "RSPd-R")]  # no MOp
        series, matrix = found.regions[variant].series[rest_data.censor], found.matrices[variant]
        for row, (i, j) in zip(rows, ((0, 1), (2, 3))):
            r = np.corrcoef(series[:, i], series[:, j])[0, 1]
            assert row["r"] == pytest.approx(r, abs=1e-9)
            assert row["z"] == pytest.approx(np.arctanh(r), abs=1e-9)
            assert row["n_eff"] == matrix.n_eff[i, j] and row["reason"] is None
    assert chosen["without_other_side"] == [
        {"name": "RSPv-L", "reason": "no region of the same name on the other side in the atlas"}]
    assert found.specificity.with_gsr.index is None and found.specificity.without_gsr.index is None
    # the other side is in the atlas but has no voxel on this scan: no number, with the reason
    empty = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(**dict(
        base, unconnected="RSPd-L")), np.where(labels == 4, 0, labels), table)
    row = empty.record["modules"]["specificity"]["chosen_left_right"]["variants"]["with_gsr"][1]
    assert row["name"] == "rspd" and row["r"] is None and "no voxel" in row["reason"]


def test_pair_and_claim_do_not_need_the_index(resting):
    """The call with the centers of the whole atlas gives the same pair and the same claim."""
    scans = [specificity.Scan(series=resting.regions[v], tr=TR,
                              dof_used=resting.record["modules"][v]["dof_used"])
             for v in ("with_gsr", "without_gsr")]
    given = (scans[0], scans[1], ("S1_L", "S1_R"), ("S1_L", ["RSC_L"]))
    options = dict(seed=0, surrogates=100, band=(0.01, 0.1))
    before = specificity.with_and_without_gsr(
        *given, space.region_centers(made_labels(), AFFINE, NAMES), **options)
    after = specificity.with_and_without_gsr(*given, **options)
    assert (after.claim, after.status, after.reason) == (before.claim, before.status,
                                                         before.reason)
    for side in ("with_gsr", "without_gsr"):
        old, new = getattr(before, side), getattr(after, side)
        assert old.index is not None and new.index is None
        assert new.pair.record() == old.pair.record()
        run = getattr(resting.specificity, side).pair
        assert (run.s, run.interval, run.chance) == (old.pair.s, old.pair.interval,
                                                     old.pair.chance)


def test_rest_global_signal():
    result = preprocess_rest(global_sd=20.0)
    found = analysis.run_rest(result, AFFINE, made_mask(),
                              analysis.RestSettings(alff=False, falff=False, reho=False),
                              made_labels(), NAMES)
    assert found.matrices["without_gsr"].r[0, 2] > 0.6
    assert abs(found.matrices["with_gsr"].r[0, 2]) < 0.3
    assert found.alff is None and found.reho is None and found.specificity is None
    assert "connected" in found.reasons["specificity"]
    # step 2 took it out already: the other way round
    taken = analysis.run_rest(preprocess_rest(global_sd=20.0, global_signal=True), AFFINE,
                              made_mask(), analysis.RestSettings(alff=False, falff=False,
                                                                 reho=False, both=False),
                              made_labels(), NAMES)
    assert list(taken.matrices) == ["with_gsr"]
    assert abs(taken.matrices["with_gsr"].r[0, 2]) < 0.3


def test_rest_maps_with_the_global_signal_taken_out_follow_their_definitions():
    """ALFF, fALFF and ReHo against plain numpy when step 2 takes the global signal out; the four
    volumes left out at the start hold a value that would show in every map."""
    raw, params = rest_scan(global_sd=20.0)
    raw[..., :4] = 1e6
    mask = made_mask()
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        mode="rest", tr=TR, leave_out=4, motion=False, smooth_mm=0.0, filter_kind="band", low=0.01,
        high=0.1, global_signal=True), mask=mask, motion_params=params, keep_unsmoothed=True)
    found = analysis.run_rest(result, AFFINE, mask, analysis.RestSettings(both=False))
    keep, n = result.censor, REST_N - 4
    assert keep.size == n and 0 < (~keep).sum() < n // 4, (~keep).sum()
    # amplitudes: constant, line and mask mean out on the kept volumes, gaps filled by a line
    at, y = np.arange(n), raw[mask][:, 4:]
    X = np.column_stack([np.ones(n), at, y.mean(axis=0)])[keep]
    rest_of = y[:, keep] - (X @ np.linalg.lstsq(X, y[:, keep].T, rcond=None)[0]).T
    filled = np.array([np.interp(at, at[keep], one) for one in rest_of])
    size = np.abs(np.fft.rfft(filled - filled.mean(axis=1, keepdims=True), axis=1)) / n
    f = np.fft.rfftfreq(n, TR)
    band = (f >= 0.01) & (f <= 0.1)
    np.testing.assert_allclose(found.alff[mask], size[:, band].mean(axis=1), rtol=1e-4)
    np.testing.assert_allclose(found.falff[mask], size[:, band].sum(axis=1)
                               / size[:, 1:].sum(axis=1), rtol=1e-4)
    # ReHo: Kendall's W of the 27 neighbors inside the mask, kept volumes of the cleaned series
    ranks = np.argsort(np.argsort(result.cleaned[..., keep], axis=3), axis=3) + 1.0
    k = int(keep.sum())
    for voxel in np.argwhere(mask)[::7]:
        box = tuple(slice(max(i - 1, 0), i + 2) for i in voxel)
        own = ranks[box][mask[box]]
        total = own.sum(axis=0)
        w = 12 * ((total - total.mean()) ** 2).sum() / (len(own) ** 2 * (k ** 3 - k))
        assert found.reho[tuple(voxel)] == pytest.approx(w, rel=1e-3), voxel
    # the common part would be in every map: without the regression they are others
    plain = analysis.run_rest(steps.preprocess(raw, AFFINE, dataclasses.replace(
        steps.PreprocessSettings.from_mapping(result.record["settings"]), global_signal=False),
        mask=mask, motion_params=params, keep_unsmoothed=True), AFFINE, mask,
        analysis.RestSettings(both=False))
    for name in ("alff", "reho"):
        assert np.median(getattr(plain, name)[mask]) > 2 * np.median(getattr(found, name)[mask])


def test_rest_without_labels_and_partial_matrix(rest_data):
    seed = {"mine": inside(BOXES[1])}
    found = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(
        seeds=dict(seed, S1_L=None), alff=False, falff=False, reho=False))
    assert not found.matrices and found.specificity is None
    assert list(found.seed_values["without_gsr"]) == ["mine"]
    assert "labels" in found.reasons["seed S1_L"] and "labels" in found.reasons["regions"]
    assert all(i.value is None and i.reason.startswith("not computed") for i in found.quality)
    partial = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(
        matrix="partial", fisher=False, alff=False, falff=False, reho=False, both=False,
        connected=("S1_L", "S1_R"), unconnected="nowhere"), made_labels(), NAMES)
    assert partial.matrices["without_gsr"].info["kind"] == "partial_matrix"
    assert "nowhere" in partial.reasons["specificity"]


def test_seed_map_and_join(rest_data, resting):
    one = analysis.seed_map(rest_data, AFFINE, made_mask(), "S1_L", made_labels(), NAMES)
    np.testing.assert_array_equal(one.r, resting.seed_maps["without_gsr"].r[0])
    np.testing.assert_array_equal(one.values, one.z)
    voxel = analysis.seed_map(rest_data, AFFINE, made_mask(), (3, 3, 2), fisher=False,
                              global_signal=True)
    assert voxel.global_signal and voxel.r[3, 3, 2] == pytest.approx(1.0)
    joined = analysis.join([resting, resting])
    np.testing.assert_allclose(joined.matrices["without_gsr"].r, resting.matrices["without_gsr"].r)
    assert set(joined.matrices) == {"without_gsr", "with_gsr"}
    json.dumps(joined.record, allow_nan=False)


# names of the Allen table, in its order
ALLEN = [n + side for n in ("FRP", "MOp", "SSp-n", "SSp-bfd", "SSp-ll", "SSp-ul", "SSp-un", "SSs",
                            "VISl", "VISrl", "RSPagl", "RSPd", "RSPv", "AON", "MDl", "VAL", "GRN")
         for side in ("-L", "-R")]
RSP = ("RSPagl-L", "RSPagl-R", "RSPd-L", "RSPd-R", "RSPv-L", "RSPv-R")


@pytest.mark.parametrize("names, expected", [
    (["S1_L", "S1_R", "RSC_L", "M1_L"], (("S1_L", "S1_R"), ("RSC_L",))),
    (["left primary somatosensory", "right primary somatosensory", "Retrosplenial area"],
     (("left primary somatosensory", "right primary somatosensory"), ("Retrosplenial area",))),
    (["L_S1BF", "R_S1BF", "RSG_L", "RSD_R"], (("L_S1BF", "R_S1BF"), ("RSG_L", "RSD_R"))),
    (["S1_L", "RSC_L"], None),
    (["S1_L", "S1_R"], None),
    (ALLEN, (("SSp-ul-L", "SSp-ul-R"), RSP)),
    ([n for n in ALLEN if "-ul" not in n], (("SSp-bfd-L", "SSp-bfd-R"), RSP)),
    (ALLEN + ["SSp-L", "SSp-R", "RSP-L"], (("SSp-L", "SSp-R"), RSP + ("RSP-L",))),
    ([n for n in ALLEN if n not in RSP], None),
    (["SSp-ul-L", "RSPd-L"], None),
    (["SSp-ul-L", "SSp-ul-R", "S1FL_L", "S1FL_R", "RSPd-L", "RSC_L"],
     (("S1FL_L", "S1FL_R"), ("RSC_L",))),
])
def test_propose_pairs(names, expected):
    found = analysis.propose_pairs(names)
    assert found == (None if expected is None else
                     {"connected": expected[0], "unconnected": expected[1]})


# -- A16: quality check -----------------------------------------------------------

def items(found):
    return {i.key: i for b in found.blocks for i in b.items}


def test_quality_of_a_task_scan(task_data):
    raw, _ = task_scan()
    found = analysis.run_quality("task", raw, task_data, AFFINE, made_mask(),
                                 labels=made_labels(), table=NAMES, template_mask=made_mask(),
                                 header={"tr": TR}, protocol={"tr": TR}, events=EVENTS)
    assert [b.key for b in found.blocks] == ["scan", "raw", "alignment", "motion", "signal", "dof",
                                             "timing", "motion_stimulus", "lost", "overlap"]
    got = items(found)
    assert got["protocol"].level == "none"
    assert got["alignment"].value["dice"] == 1.0
    assert got["stimulus_timing"].value["kept"] == len(EVENTS)
    assert got["degrees_of_freedom"].value["frames"] == task_data.censor.size
    assert got["tsnr_map"].value is not None and got["volumes_lost"].value
    assert not got["motion_fd"].value["keep"].all()
    json.dumps(found.record, allow_nan=False)


def test_quality_without_inputs(task_data):
    raw, _ = task_scan()
    bare = dataclasses.replace(task_data, motion=None, fd=None, unsmoothed=None)
    found = analysis.run_quality("task", raw, bare, AFFINE, made_mask())
    got = items(found)
    for key in ("protocol", "alignment", "motion_curves", "motion_fd", "motion_fd_power",
                "tsnr_regions", "stimulus_timing", "motion_with_stimulus", "volumes_lost",
                "regressor_overlap", "degrees_of_freedom"):
        assert got[key].reason.startswith("not computed"), key
        assert got[key].level is None, key
    json.dumps(found.record, allow_nan=False)


def test_quality_of_a_rest_scan(rest_data):
    raw, _ = rest_scan()
    found = analysis.run_quality("rest", raw, rest_data, AFFINE, made_mask(),
                                 labels=made_labels(), table=NAMES)
    assert [b.key for b in found.blocks][-2:] == ["global_signal", "motion_explained"]
    got = items(found)
    assert got["gcor"].value is not None and got["motion_explained"].value["columns"] == 6
    assert got["degrees_of_freedom"].value["dof"] == rest_data.dof_left
    bare = items(analysis.run_quality("rest", raw, rest_data, AFFINE, made_mask()))
    assert bare["motion_explained"].reason.startswith("not computed")
    json.dumps(found.record, allow_nan=False)


# -- A18: the modules by hand, bit for bit ----------------------------------------

def same(found, expected, path="result"):
    """Every field, key and element equal, bit for bit (NaN equals NaN)."""
    if dataclasses.is_dataclass(expected):
        assert type(found) is type(expected), path
        for f in dataclasses.fields(expected):
            same(getattr(found, f.name), getattr(expected, f.name), path + "." + f.name)
    elif isinstance(expected, dict):
        assert set(found) == set(expected), (path, sorted(found), sorted(expected))
        for key in expected:
            same(found[key], expected[key], "%s[%r]" % (path, key))
    elif isinstance(expected, (list, tuple)):
        assert len(found) == len(expected), (path, found, expected)
        for i, (a, b) in enumerate(zip(found, expected)):
            same(a, b, "%s[%d]" % (path, i))
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(found, expected, err_msg=path)
    elif isinstance(expected, float) and np.isnan(expected):
        assert np.isnan(found), path
    else:
        assert found == expected, (path, found, expected)


def hand_head(step, result):
    """The part of a record that says what it was made from."""
    keep, mask = result.censor, made_mask()
    timed = {"slice_reference_s": 0.0} if step == "rest" else {
        "slice_reference_s": None,
        "volume_time": {"time_s": 1.0, "why": "middle of the volume, no slice timing"}}
    return {"step": step, "version": __version__, "volumes": keep.size,
            "volumes_kept": int(keep.sum()), "leave_out": 0, **timed,
            "mask_voxels": int(mask.sum()), "mask_id": study_mask.master_id(mask, AFFINE),
            "affine": AFFINE.tolist(),
            "preprocess_settings": steps.PreprocessSettings.from_mapping(
                result.record["settings"]).as_dict(),
            "censor_left_out": np.flatnonzero(~keep).tolist(),
            "table": {str(k): v for k, v in NAMES.items()}}


def same_record(found, expected):
    same(found, analysis._plain(expected), "record")

def test_task_equals_the_modules_by_hand(task_data, task):
    result, keep, mask = task_data, task_data.censor, made_mask()
    frames = timing.time_axis(result.series.shape[3], TR, reference=MIDDLE)
    drift = glm.cosine_drift(frames, LOW)
    columns = np.column_stack([preprocess.motion_confounds(result.motion, 6), drift])
    names = ["motion_%s" % v for v in ("tx", "ty", "tz", "rx", "ry", "rz")]
    names += ["drift%d" % (j + 1) for j in range(drift.shape[1])]
    X, names = glm.design_matrix(frames, EVENTS, drift_cutoff=0.0, confounds=columns,
                                 confound_names=names)
    np.testing.assert_array_equal(task.model.X, X)
    fit = glm.fit_glm_4d(result.series, mask, X, names=names, keep=keep)
    contrast = np.zeros(len(names))
    contrast[0] = 1.0
    maps = glm.contrast_maps(fit, mask, contrast)
    np.testing.assert_array_equal(task.maps["a"]["t"], maps["t"])
    np.testing.assert_array_equal(task.maps["a"]["z"], maps["z"])
    np.testing.assert_array_equal(task.maps["a"]["effect"],
                                  glm.percent_effect(fit, contrast, mask)["effect"])
    threshold = float(stats.norm_isf(0.001 / 2.0))
    size = clusters.extent_threshold(mask, threshold, fwhm_vox=task.fwhm, alpha=0.01,
                                     n_sim=200, seed=0)["k"]
    assert size == task.min_cluster
    np.testing.assert_allclose(task.fwhm, np.minimum(glm.residual_fwhm(fit, mask), SHAPE),
                               rtol=1e-12, atol=0)
    grid, _ = clusters.find_clusters(maps["z"], threshold, min_size=size, mask=mask,
                                     voxel_size=space.voxel_size(AFFINE))
    np.testing.assert_array_equal(task.clusters["a"]["labels"], grid)

    done = preprocess.regress_nuisance(result.series[..., keep],
                                       np.ascontiguousarray(columns[keep]), mask,
                                       together=np.ascontiguousarray(X[keep][:, :2]))
    series = np.full(result.series.shape, np.nan)
    values = done[mask]
    full = np.repeat(values.mean(axis=1, keepdims=True), keep.size, axis=1)
    full[:, keep] = values
    series[mask] = full
    average = epochs.peri_event(series, TR, shifted(EVENTS), 6.0, 30.0, censored=~keep,
                                offset=MIDDLE)
    same(task.average, average, "average")
    assert task.average_reason is None

    # every other output of the model, the fit, the maps, the clusters and the record
    mean = "all conditions (mean)"
    vectors = {}
    for name, weights in (("a", (1.0, 0.0)), ("b", (0.0, 1.0)), (mean, (0.5, 0.5))):
        vectors[name] = np.zeros(len(names))
        vectors[name][:2] = weights
    spm = hrf.make("spm")
    used = [dict(e, scan_onset=e["onset"]) for e in EVENTS]
    counts = {"a": {"used": 4, "dropped": 0}, "b": {"used": 3, "dropped": 0}}
    warned = list(spm.warnings(TR, 40.0))
    settings = dataclasses.replace(
        analysis.TaskSettings(**TASK), motion_columns=6, pre=6.0, post=30.0,
        contrasts={"a": {"a": 1.0}, "b": {"b": 1.0}, mean: {"a": 0.5, "b": 0.5}})
    model = task.model
    same(model.names, names, "names")
    same(model.conditions, ["a", "b"], "conditions")
    same(model.regressors, {"a": X[:, 0], "b": X[:, 1]}, "regressors")
    same(model.response_columns, [0, 1], "response_columns")
    same(model.nuisance_columns, list(range(2, len(names) - 1)), "nuisance_columns")
    same(model.vectors, vectors, "vectors")
    same(model.events, used, "events")
    same(model.dropped, [], "dropped")
    same(model.counts, counts, "counts")
    same(model.time, frames, "time")
    same(model.settings, settings, "model.settings")
    same(task.settings, settings, "settings")
    same(list(model.warnings), warned, "warnings")
    same(task.fit, fit, "fit")
    all_maps, all_clusters, quality = {}, {}, {}
    fwhm = np.minimum(glm.residual_fwhm(fit, mask), SHAPE)
    simulation = clusters.extent_threshold(mask, threshold, fwhm_vox=fwhm, alpha=0.01, n_sim=200,
                                           seed=0)
    for name, c in vectors.items():
        found = glm.contrast_maps(fit, mask, c)
        p = np.ones(SHAPE)
        p[mask] = np.minimum(2.0 * stats.t_sf(np.abs(found["t"][mask]), fit.dof), 1.0)
        all_maps[name] = {"effect": glm.percent_effect(fit, c, mask)["effect"], "t": found["t"],
                          "z": found["z"], "p": p}
        grid, rows = clusters.find_clusters(found["z"], threshold, min_size=size, mask=mask,
                                            voxel_size=space.voxel_size(AFFINE))
        regions = {r["label"]: r for r in
                   clusters.cluster_regions(grid, found["z"], made_labels(), NAMES)}
        for row in rows:
            row["p_fwe"] = (1 + int((simulation["max_sizes"] >= row["size"]).sum())) / 201
            row.update({k: regions[row["label"]][k]
                        for k in ("peak_region", "peak_region_name", "shares")})
        all_clusters[name] = {"labels": grid, "table": rows}
        quality[name] = qtask.activation_map(found["z"], threshold, p=0.001,
                                             correction="cluster", min_cluster=size)
    same(task.maps, all_maps, "maps")
    same(task.clusters, all_clusters, "clusters")
    same(task.quality, quality, "quality")
    assert task.threshold == threshold and task.tr == TR and task.reference == MIDDLE
    np.testing.assert_allclose(task.fwhm, fwhm, rtol=1e-12, atol=0)
    same(task.series, result.series, "series")
    same(task.keep, keep, "keep")
    same(task.mask, mask, "mask")
    same(task.labels, made_labels(), "labels")
    same(task.names, NAMES, "names")
    same(task.voxel, space.voxel_size(AFFINE), "voxel")

    whole = glm.result_maps(fit, mask, {})
    same(task.more_maps, {
        "log10p": {name: glm.minus_log10_p(entry["p"], entry["t"], fit.dof)
                   for name, entry in all_maps.items()},
        "r2": whole["model:r2"], "residual_sd": whole["model:residual_sd"]}, "more_maps")

    model_modules = {"response": {c: spm.record(TR) for c in ("a", "b")},
                     "design": {"rank": int(np.linalg.matrix_rank(X[keep])),
                                "drift_cutoff_hz": LOW, "drift_columns": drift.shape[1]}}
    rows = [dict(e) for e in EVENTS]
    same_record(model.record, dict(
        hand_head("task model", result), names=names, conditions=["a", "b"],
        events_count=counts, warnings=warned, modules=model_modules,
        settings=settings.as_dict(), events=rows, events_dropped=[]))
    # the smoothness of the fit by slabs: within rounding, then taken as the record holds it
    held = task.record["modules"]["glm"]["fwhm_vox"]
    simulated = task.record["modules"]["clusters"]["simulation"]["fwhm_vox"]
    np.testing.assert_allclose(held, fwhm, rtol=1e-12, atol=0)
    np.testing.assert_allclose(simulated, simulation["fwhm_vox"], rtol=1e-12, atol=0)
    same_record(task.record, dict(
        hand_head("task", result), names=names, events_count=counts, warnings=warned,
        average_reason=None, settings=settings.as_dict(), events=rows, events_dropped=[],
        quality={name: item.record() for name, item in quality.items()},
        modules={"task_model": model_modules,
                 "glm": {"ar1": False, "dof": fit.dof, "fwhm_vox": held},
                 "clusters": {"threshold_z": threshold, "min_cluster": size,
                              "simulation": {**{k: simulation[k] for k in ("k", "alpha", "n_sim")},
                                             "fwhm_vox": simulated},
                              "correction": "cluster",
                              "tables": {n: c["table"] for n, c in all_clusters.items()}},
                 "peri_event": average.record()}))


def test_rest_equals_the_modules_by_hand(rest_data, resting):
    result, keep, mask, labels = rest_data, rest_data.censor, made_mask(), made_labels()
    n = result.series.shape[3]
    kept = int(keep.sum())

    def dof(model):
        return max(kept - model.dof - 1, 0)

    values = np.ascontiguousarray(
        np.array(result.series[mask], dtype=float)[:, keep]).mean(axis=0)
    signal = np.full(n, values.mean())
    signal[keep] = values
    flt = clean.Filter("band", 0.01, 0.1)
    model = clean.build_model(n, TR, flt, drift=None, extra={"global_signal": signal},
                              leave_out=~keep)
    with_gsr = clean.clean(result.series, model, mask=mask).data
    for variant, series, used in (("without_gsr", result.cleaned, dof(result.model)),
                                  ("with_gsr", with_gsr, dof(model))):
        regions = rest.region_series(series, labels, NAMES, mask, keep)
        np.testing.assert_array_equal(resting.matrices[variant].r,
                                      rest.matrix(regions, dof_used=used, tr=TR).r)
        seeds = rest.seed_maps(series, {"S1_L": (labels == 1) & mask}, mask, keep, used)
        np.testing.assert_array_equal(resting.seed_maps[variant].z, seeds.z)
        np.testing.assert_array_equal(resting.seed_maps[variant].n_eff, seeds.n_eff)
    partial = analysis.run_rest(rest_data, AFFINE, made_mask(), analysis.RestSettings(
        matrix="partial", alff=False, falff=False, reho=False), made_labels(), NAMES)
    for variant, series, used in (("without_gsr", result.cleaned, dof(result.model)),
                                  ("with_gsr", with_gsr, dof(model))):
        regions = rest.region_series(series, labels, NAMES, mask, keep)
        np.testing.assert_array_equal(partial.matrices[variant].r,
                                      rest.partial_matrix(regions, dof_used=used, tr=TR).r)
    plain = clean.clean(result.series, clean.build_model(n, TR, drift=1, leave_out=~keep),
                        mask=mask).data
    np.testing.assert_array_equal(resting.alff, metrics.alff(plain, TR, 0.01, 0.1, mask, keep))
    np.testing.assert_array_equal(resting.falff, metrics.falff(plain, TR, 0.01, 0.1, mask, keep))
    unsmoothed = clean.clean(result.unsmoothed, result.model, mask=mask).data
    reho, _ = metrics.reho_map(unsmoothed, mask, 27, source="by hand", fwhm_mm=0.3,
                               voxel_size=space.voxel_size(AFFINE), keep=keep)
    np.testing.assert_array_equal(resting.reho, reho)

    # every other output, and the record
    variants = ("without_gsr", "with_gsr")
    done = clean.clean(result.series, model, mask=mask)
    every = {"without_gsr": (result.cleaned, dof(result.model), None),
             "with_gsr": (done.data, dof(model), done.record)}
    regions, matrices, homotopic, seed_maps, seed_values, modules = {}, {}, {}, {}, {}, {}
    for variant, (series, used, record) in every.items():
        regions[variant] = rest.region_series(series, labels, NAMES, mask, keep)
        matrices[variant] = rest.matrix(regions[variant], dof_used=used, tr=TR)
        homotopic[variant] = rest.homotopic(matrices[variant])
        seed_maps[variant] = rest.seed_maps(series, {"S1_L": (labels == 1) & mask}, mask, keep,
                                            used)
        seed_values[variant] = {"S1_L": seed_maps[variant].z[0]}
        modules[variant] = {"dof_used": used, "clean": record,
                            "regions": regions[variant].record(),
                            "matrix": matrices[variant].record(),
                            "homotopic": homotopic[variant].record(),
                            "seed_maps": seed_maps[variant].record()}
    same(resting.regions, regions, "regions")
    same(resting.matrices, matrices, "matrices")
    same(resting.homotopic, homotopic, "homotopic")
    same(resting.seed_maps, seed_maps, "seed_maps")
    same(resting.seed_values, seed_values, "seed_values")

    unfiltered = clean.clean(result.series, clean.build_model(n, TR, drift=1, leave_out=~keep),
                             mask=mask)
    info = {}
    metrics.alff(unfiltered.data, TR, 0.01, 0.1, mask, keep, info=info)
    _, reho_record = metrics.reho_map(
        unsmoothed, mask, 27, fwhm_mm=0.3, voxel_size=space.voxel_size(AFFINE), keep=keep,
        source="series before smoothing, cleaned with the model of the preprocessing")

    tsnr_item = qcommon.tsnr(result.unsmoothed[..., keep], mask, labels, NAMES,
                             times=np.flatnonzero(keep))[1]
    tsnr = {r["name"]: r["median"] for r in tsnr_item.value if np.isfinite(r["median"])}
    later = keep.copy()
    later[0] = False
    scans = {v: specificity.Scan(series=regions[v], tr=TR, dof_used=every[v][1], tsnr=tsnr,
                                 mean_fd=float(result.fd[later].mean()), global_signal=signal)
             for v in variants}
    claim = specificity.with_and_without_gsr(
        scans["with_gsr"], scans["without_gsr"], ("S1_L", "S1_R"), ("S1_L", ["RSC_L"]),
        seed=0, surrogates=100, band=(0.01, 0.1))
    same(resting.specificity.record(), claim.record(), "specificity")
    chosen = {
        "kind": "chosen_left_right",
        "method": "connectivity (matrix) of left and right region of the same name, chosen "
                  "regions only; no chance band, no claim",
        "variants": {v: [dict(homotopic[v].pairs[0], reason=None)] for v in variants},
        "without_other_side": [{"name": "RSC_L", "reason": "no region of the same name on the "
                                                           "other side in the atlas"}]}
    modules.update(amplitude_clean=unfiltered.record, alff=info, reho=reho_record,
                   specificity=dict(claim.record(), chosen_left_right=chosen))

    pair = [regions["without_gsr"].names.index(name) for name in ("S1_L", "S1_R")]
    link = qrest.link_to_motion(regions["without_gsr"].series[:, pair], result.fd, keep)
    np.testing.assert_allclose(link.value, np.corrcoef(
        regions["without_gsr"].series[later][:, pair].mean(axis=1), result.fd[later])[0, 1])
    both = qrest.with_without_gsr(*({"S1_L / S1_R": matrices[v].r[pair[0], pair[1]]}
                                    for v in variants))
    same(resting.quality, [link, both], "quality")
    assert resting.reasons == {}
    settings = dataclasses.replace(analysis.RestSettings(**REST), band=(0.01, 0.1),
                                   reho_smooth_mm=0.3)
    same(resting.settings, settings, "settings")
    same_record(resting.record, dict(
        hand_head("rest", result), variants=list(variants), reasons={}, modules=modules,
        settings=settings.as_dict(),
        quality={item.key: item.record() for item in (link, both)}))


def test_records_make_the_same_call_again(task_data, task, rest_data, resting):
    record = json.loads(json.dumps(task.record, allow_nan=False))
    again = analysis.run_task(task_data, AFFINE, made_mask(),
                              analysis.TaskSettings.from_mapping(record["settings"]),
                              record["events"], made_labels(), NAMES)
    assert again.settings == task.settings
    for name in task.maps:
        for kind in task.maps[name]:
            np.testing.assert_array_equal(again.maps[name][kind], task.maps[name][kind])
        np.testing.assert_array_equal(again.clusters[name]["labels"],
                                      task.clusters[name]["labels"])
    record = json.loads(json.dumps(resting.record, allow_nan=False))
    settings = analysis.RestSettings.from_mapping(record["settings"])
    assert settings == resting.settings
    other = analysis.run_rest(rest_data, AFFINE, made_mask(), settings, made_labels(), NAMES)
    np.testing.assert_array_equal(other.alff, resting.alff)
    np.testing.assert_array_equal(other.reho, resting.reho)
    for variant in resting.matrices:
        np.testing.assert_array_equal(other.matrices[variant].r, resting.matrices[variant].r)
    assert other.specificity.record() == resting.specificity.record()
    masked = analysis.RestSettings(seeds={"mine": inside(BOXES[1])}, band=(0.02, 0.08))
    assert analysis.RestSettings.from_mapping(json.loads(json.dumps(masked.as_dict()))) == masked
    quality = analysis.QualitySettings(saturation_bits=12)
    assert analysis.QualitySettings.from_mapping(quality.as_dict()) == quality


def test_rethreshold(task):
    strict = analysis.rethreshold(task, p=1e-6, correction="none", min_cluster=3)
    assert strict.min_cluster == 3 and strict.settings.p == 1e-6
    assert strict.maps is task.maps and strict.fit is task.fit
    assert strict.quality["a"].value["min_cluster_voxels"] == 3
    assert (strict.clusters["a"]["labels"] > 0).sum() <= (task.clusters["a"]["labels"] > 0).sum()
    back = analysis.rethreshold(strict, p=0.001, correction="cluster")
    np.testing.assert_array_equal(back.clusters["a"]["labels"], task.clusters["a"]["labels"])
    json.dumps(strict.record, allow_nan=False)


# -- A1: cancel and refusals ------------------------------------------------------

def calls(task_data, task, rest_data, resting):
    raw, _ = rest_scan()
    mask = made_mask()
    return {
        "task_model": lambda **k: analysis.task_model(task_data, analysis.TaskSettings(), EVENTS,
                                                      AFFINE, mask, **k),
        "run_task": lambda **k: analysis.run_task(task_data, AFFINE, mask,
                                                  analysis.TaskSettings(**TASK), EVENTS, **k),
        "rethreshold": lambda **k: analysis.rethreshold(task, p=0.01, **k),
        "event_curves": lambda **k: analysis.event_curves(task, (4, 4, 2), **k),
        "fit_curve": lambda **k: analysis.fit_curve(task, (4, 4, 2), **k),
        "run_rest": lambda **k: analysis.run_rest(rest_data, AFFINE, mask, **k),
        "seed_map": lambda **k: analysis.seed_map(rest_data, AFFINE, mask, (3, 3, 2), **k),
        "join": lambda **k: analysis.join([resting], **k),
        "propose_pairs": lambda **k: analysis.propose_pairs(["S1_L", "S1_R", "RSC_L"], **k),
        "run_quality": lambda **k: analysis.run_quality("rest", raw, rest_data, AFFINE, mask, **k),
    }


def test_cancel_in_every_function(task_data, task, rest_data, resting):
    for name, call in calls(task_data, task, rest_data, resting).items():
        event = threading.Event()
        event.set()
        with pytest.raises(Cancelled):
            call(cancel=event)
        for stop in (1, 2):
            event = threading.Event()
            seen = []

            def progress(text, fraction, event=event, seen=seen, stop=stop):
                seen.append(fraction)
                if len(seen) >= stop:
                    event.set()

            with pytest.raises(Cancelled):
                call(progress=progress, cancel=event)
            assert seen and all(0 <= f <= 1 for f in seen), name


@pytest.mark.parametrize("name, value", [
    ("response", 5), ("derivatives", ("third",)), ("contrasts", []), ("contrasts", {"c": 5}),
    ("p", 0), ("correction", "fdr"), ("cluster_alpha", 1), ("min_cluster", 0), ("n_sim", 0),
    ("seed", -1), ("ar1", 1), ("motion_columns", 7), ("global_signal", "no"), ("average", None),
    ("pre", 0), ("post", -1), ("unit", "raw"), ("two_sided", 1), ("averaged", "yes"),
])
def test_task_setting_refusals(name, value):
    with pytest.raises(ValueError, match="^%s.*got .*allowed: " % name):
        analysis.TaskSettings(**{name: value})


@pytest.mark.parametrize("name, value", [
    ("seeds", "S1_L"), ("fisher", 1), ("matrix", "full"), ("band", (0.1, 0.01)), ("alff", 1),
    ("falff", None), ("reho", "x"), ("reho_neighbors", 6), ("reho_smooth_mm", 9),
    ("connected", ("a", "a")), ("unconnected", []), ("seed", -1), ("surrogates", -1), ("both", 0),
])
def test_rest_setting_refusals(name, value):
    with pytest.raises(ValueError, match="^%s: got .*allowed: " % name):
        analysis.RestSettings(**{name: value})


def test_quality_setting_refusals_and_unknown_keys():
    for name, value in (("saturation_bits", 8), ("tr_limit", -1)):
        with pytest.raises(ValueError, match="^%s:" % name):
            analysis.QualitySettings(**{name: value})
    for cls in (analysis.TaskSettings, analysis.RestSettings, analysis.QualitySettings):
        with pytest.raises(ValueError, match="^settings:.*nonsense"):
            cls.from_mapping({"nonsense": 1})
        with pytest.raises(ValueError, match="^mapping:"):
            cls.from_mapping(1)


@pytest.mark.parametrize("match, events, changes", [
    ("^events:", [], {}),
    ("^events:", [{"duration": 1}], {}),
    ("^events:", [{"onset": 1, "duration": -1}], {}),
    ("^events:.*inside the run", [{"onset": 5000}], {}),
    ("^events:.*nuisance", [{"onset": 10, "trial_type": "constant"}], {}),
    ("^response:", EVENTS, {"response": {"c": "spm"}}),
    ("^contrasts.*no constant", EVENTS, {"contrasts": {"c": "a + 1"}}),
    ("^contrasts", EVENTS, {"contrasts": {"c": "a * b"}}),
    ("^contrasts", EVENTS, {"contrasts": {"c": "a - z"}}),
    ("^contrasts.*weights", EVENTS, {"contrasts": {"c": [1.0]}}),
    ("^contrasts.*conditions", EVENTS, {"contrasts": {"c": {"z": 1.0}}}),
    ("^contrasts.*other than 0", EVENTS, {"contrasts": {"c": "a - a"}}),
    ("^contrasts.*determine", EVENTS + [dict(e, trial_type="c") for e in EVENTS
                                        if e["trial_type"] == "a"], {}),
])
def test_task_refusals_from_the_data(task_data, match, events, changes):
    with pytest.raises(ValueError, match=match):
        analysis.task_model(task_data, analysis.TaskSettings(**changes), events, AFFINE,
                            made_mask())


def test_other_refusals(task_data, task, rest_data, resting):
    mask, labels, task_settings = made_mask(), made_labels(), analysis.TaskSettings()
    raw, _ = rest_scan()

    def refuse(match, function, *args, **kwargs):
        with pytest.raises(ValueError, match=match):
            function(*args, **kwargs)

    model = analysis.task_model
    refuse("^result:", model, None, task_settings, EVENTS, AFFINE, mask)
    refuse("^settings:", model, task_data, {}, EVENTS, AFFINE, mask)
    refuse("^settings:", analysis.run_task, task_data, AFFINE, mask, {}, EVENTS)
    refuse("^settings:", analysis.run_rest, rest_data, AFFINE, mask, {})
    band = dataclasses.replace(task_data, record=dict(task_data.record, settings=dict(
        task_data.record["settings"], filter_kind="low", low=None, high=0.1)))
    refuse("^filter_kind.*'none' or 'high'", model, band, task_settings, EVENTS, AFFINE, mask)
    still = dataclasses.replace(task_data, motion=None)
    refuse("^motion_columns:", model, still, analysis.TaskSettings(motion_columns=6), EVENTS,
           AFFINE, mask)
    short = steps.preprocess(np.random.default_rng(1).normal(100, 1, SHAPE + (12,)), AFFINE,
                             steps.PreprocessSettings("task", TR, motion=False, spikes=False),
                             mask=mask, motion_params=np.random.default_rng(2).normal(0, 0.01, (12, 6)))
    refuse("^events and settings:", model, short, analysis.TaskSettings(motion_columns=24),
           [{"onset": 2, "duration": 6}], AFFINE, mask)
    refuse("^affine:", analysis.run_rest, rest_data, np.zeros((4, 4)), mask)
    refuse("^mask:", analysis.run_rest, rest_data, AFFINE, mask[:4])
    refuse("^labels:", analysis.run_rest, rest_data, AFFINE, mask, None, labels[:8])
    refuse("^table:", analysis.run_rest, rest_data, AFFINE, mask, None, labels, {1: "x", 2: "x"})
    refuse("^seeds:", analysis.run_rest, rest_data, AFFINE, mask,
           analysis.RestSettings(seeds=["nowhere"]), labels, NAMES)
    refuse("^seeds:", analysis.run_rest, rest_data, AFFINE, mask,
           analysis.RestSettings(seeds={"corner": np.arange(mask.size).reshape(SHAPE) == 0}))
    refuse("^band:", analysis.run_rest, rest_data, AFFINE, mask,
           analysis.RestSettings(band=(0.3, 0.4)))
    refuse("^reho:", analysis.run_rest, dataclasses.replace(rest_data, unsmoothed=None), AFFINE,
           mask)
    for where in ((99, 0, 0), np.zeros(SHAPE, dtype=bool), 7):
        refuse("^where:", analysis.event_curves, task, where)
        refuse("^where:", analysis.fit_curve, task, where)
    refuse("^where:", analysis.seed_map, rest_data, AFFINE, mask, "nowhere", labels, NAMES)
    refuse("^where:", analysis.seed_map, rest_data, AFFINE, mask, (0, 0, 0))
    holes = np.array(task.series)
    holes[4, 4, 2] = np.nan
    refuse("^where:", analysis.fit_curve, dataclasses.replace(task, series=holes), (4, 4, 2))
    refuse("^task_result:", analysis.rethreshold, None)
    refuse("^min_cluster:", analysis.rethreshold, task, min_cluster=0)
    renamed = analysis.run_rest(rest_data, AFFINE, mask, analysis.RestSettings(
        alff=False, falff=False, reho=False), labels, {1: "x", 2: "S1_R", 3: "RSC_L"})
    refuse("^results:.*S1_L", analysis.join, [resting, renamed])
    refuse("^results:", analysis.join, [])
    refuse("^results:", analysis.join, 5)
    refuse("^names:", analysis.propose_pairs, "S1_L")
    refuse("^mode:", analysis.run_quality, "other", raw, rest_data, AFFINE, mask)
    refuse("^raw:", analysis.run_quality, "rest", raw[..., 1:], rest_data, AFFINE, mask)
    refuse("^header:", analysis.run_quality, "rest", raw, rest_data, AFFINE, mask, header=1)
    refuse("^task_settings:", analysis.run_quality, "task", raw, rest_data, AFFINE, mask,
           task_settings={})
    refuse("^settings:", analysis.run_quality, "rest", raw, rest_data, AFFINE, mask, {})


# -- speed -------------------------------------------------------------------------

def best(function, runs=3):
    seconds = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        seconds.append(time.perf_counter() - start)
    return min(seconds)


def test_speed_of_one_curve(task):
    n = 900
    model = dataclasses.replace(task.model, X=np.tile(task.model.X, (6, 1))[:n],
                                time=np.arange(n) * TR)
    series = np.random.default_rng(4).normal(1000.0, 1.0, SHAPE + (n,)).astype(np.float32)
    long = dataclasses.replace(task, model=model, series=series, keep=np.ones(n, dtype=bool))
    assert best(lambda: analysis.event_curves(long, (4, 4, 2))) < 0.2


def test_speed_of_one_seed_map(rest_data):
    shape, n = (40, 30, 25), 900
    series = np.random.default_rng(6).standard_normal(shape + (n,)).astype(np.float32) + 100.0
    model = clean.build_model(n, TR)
    large = dataclasses.replace(rest_data, series=series, cleaned=series, unsmoothed=series,
                                model=model, censor=np.ones(n, dtype=bool), motion=None, fd=None,
                                fd_power=None, dvars=None)
    mask = np.ones(shape, dtype=bool)
    # A14 aims at 1 s on a machine of its own; a shared test machine needs more (A29)
    assert best(lambda: analysis.seed_map(large, AFFINE, mask, (20, 15, 12)), 2) < 2.0


# -- A20 to A22 --------------------------------------------------------------------
@pytest.mark.parametrize("where", [(3.5, 3, 2), (3, 3, 1.5), (float("nan"), 3, 2)])
def test_voxel_index_that_is_no_whole_number_is_refused(task, rest_data, where):
    mask = made_mask()
    for function, args in ((analysis.event_curves, (task,)), (analysis.fit_curve, (task,)),
                           (analysis.seed_map, (rest_data, AFFINE, mask))):
        with pytest.raises(ValueError, match="^where:"):
            function(*args, where)
    for seed in ({"shape": list(SHAPE), "voxels": [1.5]}, {"shape": [16.5, 16, 6], "voxels": [1]}):
        with pytest.raises(ValueError, match="^seeds:"):
            analysis.RestSettings(seeds=[dict(seed, name="one")])


def test_whole_float_voxel_index(task, rest_data):
    mask = made_mask()
    np.testing.assert_array_equal(analysis.fit_curve(task, (3.0, 3.0, 2.0)).series,
                                  analysis.fit_curve(task, (3, 3, 2)).series)
    np.testing.assert_array_equal(
        analysis.seed_map(rest_data, AFFINE, mask, (3.0, 3.0, 2.0)).r,
        analysis.seed_map(rest_data, AFFINE, mask, (3, 3, 2)).r)
    seeds = [{"name": "one", "shape": [16.0, 16.0, 6.0], "voxels": [1.0]}]
    assert analysis.RestSettings(seeds=seeds).as_dict()["seeds"][0]["voxels"] == [1]


@pytest.mark.parametrize("params", [{"peak": 5.0}, "peak=5"])
def test_response_params_as_mapping_and_text(params):
    one = {"name": "spm", "params": params}
    for response in (one, {"a": one}):
        settings = analysis.TaskSettings(response=response)
        kept = settings.as_dict()["response"]
        filled = kept["conditions"]["a"] if "conditions" in kept else kept
        assert filled["params"]["peak"] == 5.0
        assert analysis.TaskSettings.from_mapping(settings.as_dict()) == settings
        assert analysis.TaskSettings.from_mapping({"response": response}) == settings


@pytest.mark.parametrize("model", ["gamma", {"name": "gamma", "params": {"delay": 6.0}}])
def test_response_of_a_trial_type_named_conditions(model):
    settings = analysis.TaskSettings(response={"conditions": model}, correction="none",
                                     average=False)
    assert settings.response["conditions"]["conditions"]["name"] == "gamma"
    assert analysis.TaskSettings.from_mapping(settings.as_dict()) == settings
    result = quiet_scan(False, False)
    events = [dict(e, trial_type="conditions") for e in EVENTS if e["trial_type"] == "a"]
    regressors = analysis.task_model(result, settings, events, AFFINE, made_mask()).regressors
    series = np.array(result.series, dtype=float)
    series[PLANT_A] += 20.0 * regressors["conditions"]
    found = analysis.run_task(dataclasses.replace(result, series=series), AFFINE, made_mask(),
                              settings, events)
    assert abs(found.maps["conditions"]["effect"][PLANT_A].mean() - 2.0) <= 0.1


def mean_fds(record):
    """Every "mean_fd" inside a record."""
    if isinstance(record, dict):
        return [v for k, v in record.items() if k == "mean_fd"] + \
            [f for v in record.values() for f in mean_fds(v)]
    if isinstance(record, list):
        return [f for v in record for f in mean_fds(v)]
    return []


def test_displacement_is_the_same_with_spikes_on_and_off():
    mask, labels = made_mask(), made_labels()
    found = []
    for spikes in (True, False):
        # limits that mark no volume: both runs then use the same volumes
        never = dict(spikes=spikes, fd_limit=100.0, dvars_z=1e6)
        data, scan = preprocess_rest(**never), preprocess_task(**never)
        assert (data.fd is None) is not spikes and data.censor.all() and scan.censor.all()
        rested = analysis.run_rest(data, AFFINE, mask, analysis.RestSettings(**REST), labels, NAMES)
        quality = analysis.run_quality("rest", rest_scan()[0], data, AFFINE, mask)
        checks = analysis.run_quality("task", task_scan()[0], scan, AFFINE, mask, events=EVENTS)
        link = next(i for i in rested.quality if i.key == "link_to_motion")
        stimulus = items(checks)["motion_with_stimulus"]
        found.append({
            "block": items(quality)["motion_fd"].value["fd"],
            "stimulus": [row["r"] for row in stimulus.value["pairs"] if row["motion"] == "fd"],
            "link": link.record()["value"],
            "specificity": mean_fds(rested.record["modules"]["specificity"])})
    on, off = found
    assert on["stimulus"] and on["link"] is not None
    assert on["specificity"] and None not in on["specificity"]
    np.testing.assert_array_equal(on["block"], off["block"])
    for key in ("stimulus", "link", "specificity"):
        assert on[key] == off[key], key


# -- A23 to A26 --------------------------------------------------------------------

def renamed_events(first, second):
    return [dict(e, trial_type=first if e["trial_type"] == "a" else second) for e in EVENTS]


@pytest.mark.parametrize("first, second, settings", [
    ("a", "a_derivative", {"derivatives": ("time",)}),
    ("a", "a_dispersion", {"derivatives": ("dispersion",)}),
    ("a", "a_fir01", {"response": {"conditions": {"a": "fir"}}}),
])
def test_two_columns_of_one_name_are_refused(task_data, first, second, settings):
    events = renamed_events(first, second)
    match = "^events: .*%r and %r both make the column" % (first, second)
    for function, args in (
            (analysis.task_model, (task_data, analysis.TaskSettings(**settings), events, AFFINE,
                                   made_mask())),
            (analysis.run_task, (task_data, AFFINE, made_mask(),
                                 analysis.TaskSettings(**settings), events))):
        with pytest.raises(ValueError, match=match):
            function(*args)


def test_names_that_look_alike_without_derivatives(task_data):
    model = analysis.task_model(task_data, analysis.TaskSettings(),
                                renamed_events("a", "a_derivative"), AFFINE, made_mask())
    plain = analysis.task_model(task_data, analysis.TaskSettings(), EVENTS, AFFINE, made_mask())
    np.testing.assert_array_equal(model.regressors["a"], plain.regressors["a"])
    np.testing.assert_array_equal(model.regressors["a_derivative"], plain.regressors["b"])


@pytest.mark.parametrize("match, settings, events, changes", [
    ("^motion_columns:", {"motion_columns": 6}, EVENTS, {"motion": None}),
    ("^motion_columns:", {"motion_columns": 6}, None, {"motion": None}),
    ("^response:", {"response": {"c": "spm"}}, EVENTS, {}),
    ("^contrasts.*conditions", {"contrasts": {"c": {"z": 1.0}}}, EVENTS, {}),
    ("^derivatives:", {"response": "fir", "derivatives": ("time",)}, None, {}),
])
def test_quality_refuses_settings_before_any_calculation(task_data, match, settings, events,
                                                          changes):
    seen = []
    with pytest.raises(ValueError, match=match):
        analysis.run_quality("task", task_scan()[0], dataclasses.replace(task_data, **changes),
                             AFFINE, made_mask(), events=events,
                             task_settings=analysis.TaskSettings(**settings),
                             progress=lambda text, fraction: seen.append(text))
    assert not seen


def test_quality_with_events_outside_the_run(task_data):
    found = items(analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                       events=[{"onset": 5000.0, "duration": 1.0}]))
    assert found["stimulus_timing"].value["dropped"] == 1
    assert "no event inside the run" in found["degrees_of_freedom"].reason
    assert "no volume shows a response" in found["volumes_lost"].reason


def test_regions_are_those_of_the_table(rest_data):
    mask, labels = made_mask(), made_labels()
    table = {1: "S1_L", 3: "RSC_L", 9: "S1_R"}  # label 2 has no entry, label 9 has no voxel
    for seed in ("label 2", "S1_R"):
        with pytest.raises(ValueError, match="^seeds:"):
            analysis.run_rest(rest_data, AFFINE, mask, analysis.RestSettings(seeds=[seed]),
                              labels, table)
        with pytest.raises(ValueError, match="^where:"):
            analysis.seed_map(rest_data, AFFINE, mask, seed, labels, table)
    for other, reason in (("label 2", "not in the table"), ("S1_R", "no voxel")):
        found = analysis.run_rest(rest_data, AFFINE, mask, analysis.RestSettings(
            connected=("S1_L", other), unconnected="RSC_L", alff=False, falff=False,
            reho=False), labels, table)
        assert found.specificity is None
        assert found.reasons["specificity"].startswith(reason)
        assert "label 2" in found.matrices["without_gsr"].names
        link = next(i for i in found.quality if i.key == "link_to_motion")
        assert link.value is None


def test_cluster_size_is_simulated_once_for_a_pair(task, monkeypatch):
    calls_seen = []
    real = clusters.extent_threshold

    def counted(*args, **kwargs):
        calls_seen.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(clusters, "extent_threshold", counted)
    first = dataclasses.replace(task, sizes=dict(task.sizes))
    analysis.rethreshold(first, p=0.001, correction="cluster")
    analysis.rethreshold(first, p=0.01, correction="none")
    analysis.rethreshold(first, p=0.01, min_cluster=4)
    assert not calls_seen
    new = analysis.rethreshold(first, p=0.01)
    assert first.sizes == task.sizes  # the input is not written to
    assert len(new.sizes) == len(first.sizes) + 1
    again = analysis.rethreshold(analysis.rethreshold(new, p=0.001), p=0.01)
    assert len(calls_seen) == 1
    assert again.min_cluster == new.min_cluster
    assert again.record["modules"]["clusters"] == new.record["modules"]["clusters"]


def test_cluster_simulation_reports_progress_and_stops(task):
    event = threading.Event()
    seen = []

    def progress(text, fraction):
        seen.append(text)
        if seen.count("cluster simulation") == 3:
            event.set()

    fresh = dataclasses.replace(task, sizes={})
    with pytest.raises(Cancelled):
        analysis.rethreshold(fresh, p=0.0123, progress=progress, cancel=event)
    assert seen.count("cluster simulation") == 3 and not fresh.sizes


def test_cancel_after_the_simulation_leaves_the_input_as_it_was(task):
    event = threading.Event()
    seen = []

    def progress(text, fraction):
        seen.append(text)
        if text == "clusters":
            event.set()

    fresh = dataclasses.replace(task, sizes={})
    with pytest.raises(Cancelled):
        analysis.rethreshold(fresh, p=0.0131, progress=progress, cancel=event)
    assert "cluster simulation" in seen and not fresh.sizes


@pytest.mark.parametrize("match, settings, names", [
    ("^contrasts", {"contrasts": {"x": "a - nothing"}}, ["a"]),
    ("^events", {}, ["constant"]),
    ("^events", {"derivatives": ("time",)}, ["a", "a_derivative"]),
    ("^derivatives", {"derivatives": ("time",), "response": {"a": {"name": "fir"}}}, ["a"]),
])
def test_quality_checks_conditions_without_an_event_in_the_run(task_data, match, settings,
                                                                names):
    events = [{"onset": 5000.0, "duration": 1.0, "trial_type": name} for name in names]
    seen = []
    with pytest.raises(ValueError, match=match):
        analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                             events=events, task_settings=analysis.TaskSettings(**settings),
                             progress=lambda text, fraction: seen.append(text))
    assert not seen


# -- A31: known truth for every choice ----------------------------------------------

PLANT_A = (slice(3, 5), slice(3, 5), slice(2, 4))
PLANT_B = (slice(9, 11), slice(9, 11), slice(2, 4))
CURVE = [[0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0], [0.0, 0.4, 1.0, 0.8, 0.4, 0.1, 0.0]]
FORMULA = {"name": "formula", "formula": "t**5*exp(-t)"}
OWN_CURVE = {"name": "curve", "curve": CURVE}
T, TD = ("time",), ("time", "dispersion")
# response, derivatives, motion columns, ar1, global signal, high-pass, spikes, two conditions
CHOICES = [
    ("double-gamma", (), 0, False, False, True, True, True),
    ("double-gamma", T, 6, True, False, True, False, True),
    ("double-gamma", TD, 12, False, True, False, True, True),
    ("gamma", (), 24, True, True, True, False, False),
    ("gamma", T, 0, False, True, False, False, True),
    ("gamma", TD, 6, True, False, False, True, False),
    ("gaussian", (), 12, False, False, True, True, False),
    ("gaussian", T, 24, False, False, False, True, True),
    ("gaussian", TD, 6, True, True, True, True, True),
    ("boxcar", (), 6, False, True, True, False, True),
    (FORMULA, (), 0, True, False, False, False, True),
    (FORMULA, T, 12, False, True, True, True, False),
    (OWN_CURVE, (), 24, True, False, True, True, True),
    (OWN_CURVE, T, 6, False, False, True, False, True),
]


def quiet_scan(high_pass, spikes):
    """Noise around 1000 with a common part (the global signal) and no response."""
    rng = np.random.default_rng(17)
    raw = 1000.0 + rng.normal(0.0, 0.3, SHAPE + (N,)) + rng.normal(0.0, 1.0, N)
    settings = steps.PreprocessSettings(mode="task", tr=TR, motion=False, smooth_mm=0.0,
                                        spikes=spikes, filter_kind="high" if high_pass else "none",
                                        low=LOW if high_pass else None)
    return steps.preprocess(raw, AFFINE, settings, mask=made_mask(),
                            motion_params=made_motion(N, 80))


@pytest.mark.parametrize("response_, derivatives, motion, ar1, gs, high_pass, spikes, two",
                         CHOICES)
def test_two_percent_comes_back_for_every_choice(response_, derivatives, motion, ar1, gs,
                                                 high_pass, spikes, two):
    result = quiet_scan(high_pass, spikes)
    assert bool((~result.censor).any()) == spikes
    events = EVENTS if two else [e for e in EVENTS if e["trial_type"] == "a"]
    values = dict(response=response_, derivatives=derivatives, motion_columns=motion, ar1=ar1,
                  global_signal=gs, correction="none", average=False)
    plain = analysis.TaskSettings(**values)
    regressors = analysis.task_model(result, plain, events, AFFINE, made_mask()).regressors
    series = np.array(result.series, dtype=float)
    series[PLANT_A] += 20.0 * regressors["a"]
    truth = {"a": (2.0,)}
    chosen = [plain]
    if two:
        series[PLANT_B] += 20.0 * regressors["b"]
        truth = {"a": (2.0, 0.0), "b": (0.0, 2.0), "all conditions (mean)": (1.0, 1.0),
                 "a - b": (2.0, -2.0), "half": (1.0, 1.0)}
        chosen.append(analysis.TaskSettings(
            contrasts={"a - b": "a - b", "half": "0.5*a + 0.5*b"}, **values))
    planted = dataclasses.replace(result, series=series)
    quiet = made_mask()
    quiet[PLANT_A] = quiet[PLANT_B] = False
    for settings in chosen:
        found = analysis.run_task(planted, AFFINE, made_mask(), settings, events)
        for name, maps in found.maps.items():
            for box, value in zip((PLANT_A, PLANT_B), truth[name]):
                assert abs(maps["effect"][box].mean() - value) <= (0.05 * abs(value) or 0.1), name
            assert abs(maps["effect"][quiet].mean()) < 0.1, name


@pytest.mark.parametrize("settings, match", [
    ({"response": "boxcar", "derivatives": T}, "^derivatives:"),
    ({"response": {"a": "boxcar"}, "derivatives": T}, "^derivatives:"),
    ({"response": OWN_CURVE, "derivatives": TD}, "^derivatives:"),
])
def test_what_a_module_refuses_is_refused_first(task_data, settings, match):
    raw = task_scan()[0]
    task_settings = analysis.TaskSettings(**settings)
    runs = [EVENTS, [{"onset": 5000.0, "duration": 1.0, "trial_type": "a"}], None]
    seen = []

    def progress(text, fraction):
        seen.append(text)

    for events in runs:
        with pytest.raises(ValueError, match=match):
            analysis.run_quality("task", raw, task_data, AFFINE, made_mask(), events=events,
                                 task_settings=task_settings, progress=progress)
    with pytest.raises(ValueError, match=match):
        analysis.task_model(task_data, task_settings, EVENTS, AFFINE, made_mask(), progress=progress)
    with pytest.raises(ValueError, match=match):
        analysis.run_task(task_data, AFFINE, made_mask(), task_settings, EVENTS, progress=progress)
    assert not seen


# -- A33: a bad scan is reported, not refused, by the quality check ----------------------

MOTION_ITEMS = ("motion_curves", "motion_fd", "motion_fd_power", "motion_share_left", "dvars")


def moving_from(n, first):
    """Motion parameters that jump at every volume from ``first`` on."""
    out = made_motion(n, n)
    out[first::2, 0] += 0.2
    return out


def assert_bad_scan(found, kept):
    assert found.block("dof").level == "fail"
    got = items(found)
    for key in MOTION_ITEMS:
        assert got[key].value is not None, key
    dof = got["degrees_of_freedom"]
    assert dof.value["dof"] is not None and "%d of" % kept in dof.reason
    assert got["tsnr_map"].value is not None and "steady_start" in got
    json.dumps(found.record, allow_nan=False)


def test_quality_of_a_task_scan_with_heavy_motion():
    raw, _ = task_scan()
    settings = steps.PreprocessSettings(mode="task", tr=TR, motion=False, smooth_mm=0.0,
                                        filter_kind="high", low=LOW)
    result = steps.preprocess(raw, AFFINE, settings, mask=made_mask(),
                              motion_params=moving_from(N + 4, 31), keep_unsmoothed=True)
    kept = int(result.censor.sum())
    assert kept <= 0.2 * result.censor.size  # condition "b" starts after the kept volumes
    found = analysis.run_quality("task", raw, result, AFFINE, made_mask(), events=EVENTS)
    assert_bad_scan(found, kept)
    assert "cannot run" in items(found)["degrees_of_freedom"].reason
    assert items(found)["volumes_lost"].value
    assert found.block("timing") and found.block("overlap")
    with pytest.raises(ValueError, match="^contrasts.*kept volumes"):
        analysis.task_model(result, analysis.TaskSettings(), EVENTS, AFFINE, made_mask())
    with pytest.raises(ValueError, match="^contrasts.*kept volumes"):
        analysis.run_task(result, AFFINE, made_mask(), analysis.TaskSettings(), EVENTS)


def test_quality_of_a_rest_scan_with_heavy_motion():
    raw, _ = rest_scan()
    settings = steps.PreprocessSettings(mode="rest", tr=TR, motion=False, smooth_mm=0.3,
                                        filter_kind="none")
    result = steps.preprocess(raw, AFFINE, settings, mask=made_mask(),
                              motion_params=moving_from(REST_N, 40), keep_unsmoothed=True)
    kept = int(result.censor.sum())
    assert kept <= 0.2 * REST_N
    found = analysis.run_quality("rest", raw, result, AFFINE, made_mask(), labels=made_labels(),
                                 table=NAMES)
    assert_bad_scan(found, kept)
    assert items(found)["gcor"].value is not None


@pytest.mark.parametrize("settings, leave_out, alternate, extra, match", [
    ({"motion_columns": 24, "response": "boxcar"}, 130, False, [],
     "^events: .*no event of 'b' inside the run"),
    # the response to the last event of b is over at 262 s, two volumes before the first kept one
    ({"motion_columns": 24}, 132, False, [], "^events: .*a response of 'b' that the run does not hold"),
    ({"motion_columns": 24}, 130, False, [{"onset": 280.0, "duration": 10.0, "trial_type": "b"}],
     "^events and settings:"),
    ({"ar1": True}, 0, True, [], "^ar1:"),
])
def test_a_bad_scan_is_refused_by_the_analysis_only(task_data, settings, leave_out, alternate,
                                                     extra, match):
    data = preprocess_task(leave_out=leave_out) if leave_out else task_data
    if alternate:
        data = dataclasses.replace(data, censor=np.arange(data.censor.size) % 2 == 0)
    task_settings = analysis.TaskSettings(**settings)
    events = EVENTS + extra
    found = analysis.run_quality("task", task_scan()[0], data, AFFINE, made_mask(),
                                 events=events, task_settings=task_settings)
    assert found.block("dof").level == "fail"
    assert "cannot run" in items(found)["degrees_of_freedom"].reason
    with pytest.raises(ValueError, match=match):
        analysis.task_model(data, task_settings, events, AFFINE, made_mask())


def test_quality_of_a_rest_scan_with_one_volume_left(rest_data):
    data = dataclasses.replace(rest_data, censor=np.arange(REST_N) == 50)
    found = analysis.run_quality("rest", rest_scan()[0], data, AFFINE, made_mask(),
                                 labels=made_labels(), table=NAMES)
    assert found.block("dof").level == "fail"
    got = items(found)
    for key in ("gcor", "global_map", "motion_explained"):
        assert got[key].reason.startswith("not computed"), key
    assert got["motion_fd"].value is not None


# -- N9, A35, A36: every FIR bin in the quality items, all events checked, a missing response --

def task_items(monkeypatch, data, events, settings, **changes):
    """The items of run_quality; those of the images are left out, for speed."""
    empty = qcommon.Item("none", "none")
    for name in ("raw_views", "tsnr"):
        monkeypatch.setattr(analysis._common, name, lambda *a, **k: [])
    for name in ("dvars", "steady_start"):
        monkeypatch.setattr(analysis._common, name, lambda *a, **k: empty)
    monkeypatch.setattr(analysis, "_series_id", lambda data: {})
    return items(analysis.run_quality("task", data.series, changes.pop("result", data), AFFINE,
                                      made_mask(), events=events, task_settings=settings,
                                      **changes))


def lost_volumes(monkeypatch, data, events, settings):
    """``{condition: (volumes, censored, percent)}`` as run_quality reports it, without
    the motion items, for speed."""
    found = task_items(monkeypatch, dataclasses.replace(data, motion=None), events, settings)
    return {row["condition"]: (row["volumes"], row["censored"], row["percent"])
            for row in found["volumes_lost"].value}


def fir_events(onsets):
    return [{"onset": float(t), "duration": 2.0, "trial_type": c} for c in onsets
            for t in onsets[c]]


def fir_bins(onsets, n, step=TR, length=20.0):
    """(volumes, bins) by hand: how many events began ``k * step`` to ``(k + 1) * step`` ago."""
    since = np.arange(n)[:, None] * TR + MIDDLE - np.asarray(onsets, dtype=float)[None, :]
    since += timing.SLACK  # an onset up to 1.5 ms after the time of a volume is on it
    return np.stack([((since >= k * step) & (since < (k + 1) * step)).sum(axis=1)
                     for k in range(int(length / step))], axis=1).astype(float)


def plain_r(x, y):
    """Pearson r in plain numpy; NaN for a constant series."""
    x, y = x - x.mean(), y - y.mean()
    size = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return (x * y).sum() / size if size > 1e-12 else np.nan


def test_overlap_of_fir_conditions_a_fixed_time_apart(task_data, monkeypatch):
    """"b" always 6 s after "a": bin 4 of "a" is bin 1 of "b", which the mean of the bins hides.
    The same before the preprocessing, where the overlap needs no other result."""
    onsets = {"a": np.arange(20.0, 260.0, 40.0)}
    onsets["b"] = onsets["a"] + 6.0
    settings = analysis.TaskSettings(response="fir")
    a, b = (fir_bins(onsets[c], N + 4) for c in "ab")
    assert abs(plain_r(a.mean(axis=1), b.mean(axis=1))) < 0.7
    for changes in ({}, {"result": None, "tr": TR}):
        found = task_items(monkeypatch, task_data, fir_events(onsets), settings, **changes)
        (row,) = found["regressor_overlap"].value
        assert (row["a"], row["b"]) == ("a", "b") and row["abs_r"] == pytest.approx(1.0)


def test_overlap_and_motion_of_random_fir_events(task_data, monkeypatch):
    """20 random event lists: motion with stimulus and regressor overlap over every bin of a
    condition, against plain numpy on the kept volumes."""
    rng = np.random.default_rng(901)
    n = task_data.censor.size
    settings = analysis.TaskSettings(response="fir")
    apart = 0
    for _ in range(20):
        keep = rng.random(n) > rng.uniform(0.02, 0.3)
        onsets = {c: np.sort(rng.uniform(0.0, 250.0, int(rng.integers(3, 20)))) for c in "ab"}
        data = dataclasses.replace(task_data, censor=keep)
        found = task_items(monkeypatch, data, fir_events(onsets), settings)
        bins = {c: fir_bins(onsets[c], n) for c in "ab"}
        want = max(abs(plain_r(x[keep], y[keep])) for x in bins["a"].T for y in bins["b"].T)
        assert found["regressor_overlap"].value[0]["abs_r"] == pytest.approx(want)
        mean = abs(plain_r(bins["a"][keep].mean(axis=1), bins["b"][keep].mean(axis=1)))
        apart += want - mean > 0.05

        later = keep & (np.arange(n) > 0)  # the displacement starts at volume 1
        series = {"fd": (found["motion_fd"].value["fd"], later)}
        for k, name in enumerate(qtask._PARAMS):
            series[name] = (task_data.motion[:, k], keep)
        hand = {(c, k, name): plain_r(values[use], bins[c][use, k])
                for c in "ab" for k in range(10) for name, (values, use) in series.items()}
        value = found["motion_with_stimulus"].value
        got = {(row["condition"], row["bin"], row["motion"]): row["r"] for row in value["pairs"]}
        assert len(got) == len(value["pairs"]) == 2 * 10 * 7 and set(got) == set(hand)
        for key in hand:
            assert got[key] == pytest.approx(hand[key], abs=1e-9, nan_ok=True), key
        assert value["largest_abs_r"] == pytest.approx(np.nanmax(np.abs(list(hand.values()))))
    assert apart >= 5  # lists that tell the bins from their mean


def test_overlap_names_the_fir_bin_without_a_volume(task_data, monkeypatch):
    events = EVENTS + [{"onset": 2.0 * (N - 2), "duration": 0.0, "trial_type": "c"}]
    for changes in ({}, {"result": None, "tr": TR}):
        item = task_items(monkeypatch, task_data, events, analysis.TaskSettings(response="fir"),
                          **changes)["regressor_overlap"]
        assert item.value is None
        assert re.match("not computed: .*FIR bin 7 of 'c' holds no volume", item.reason)


def test_volumes_lost_of_overlapping_fir_events(task_data, monkeypatch):
    """Ten bins of 2 s, events every 2 s from 20 to 38 s and one at 80 s: volumes 10 to 28 and
    40 to 49 hold a response, many of them in one bin only."""
    keep = np.arange(task_data.censor.size) != 40
    data = dataclasses.replace(task_data, censor=keep)
    events = fir_events({"a": list(range(20, 40, 2)) + [80]})
    got = lost_volumes(monkeypatch, data, events, analysis.TaskSettings(response="fir"))
    assert got == {"a": (29, 1, pytest.approx(100.0 / 29))}


def test_volumes_lost_of_random_fir_events(task_data, monkeypatch):
    """100 random event lists against a count by hand, bin by bin. Every other list holds a burst
    of overlapping events, beside which the mean of the bins hides an event on its own."""
    rng = np.random.default_rng(900)
    n = task_data.censor.size
    hidden = 0
    for turn in range(100):
        step = float(rng.choice([2.0, 4.0]))
        keep = rng.random(n) > rng.uniform(0.02, 0.3)
        onsets = {c: np.sort(rng.uniform(0.0, 250.0, int(rng.integers(1, 25)))) for c in "ab"}
        if turn % 2:
            burst = rng.uniform(0.0, 100.0) + 2.0 * np.arange(12) + rng.uniform(0.0, 0.5, 12)
            onsets["a"] = np.append(burst, rng.uniform(150.0, 250.0, 2))
        settings = analysis.TaskSettings(response={"name": "fir", "params": {"step": step}})
        data = dataclasses.replace(task_data, censor=keep)
        got = lost_volumes(monkeypatch, data, fir_events(onsets), settings)
        for c in "ab":
            bins = fir_bins(onsets[c], n, step)
            inside = (bins > 0.1 * bins.max(axis=0)).any(axis=1)
            mean = bins.mean(axis=1)
            hidden += int((inside & (mean <= 0.1 * mean.max())).any())
            volumes, lost = int(inside.sum()), int((inside & ~keep).sum())
            assert got[c] == (volumes, lost, pytest.approx(100.0 * lost / volumes))
    assert hidden >= 10  # lists that tell the two ways apart


@pytest.mark.parametrize("match, settings, names", [
    ("^response:", {"response": {"name": "fir", "params": {"step": 0.05}}}, None),
    ("^response:", {"response": {"name": "fir", "params": {"step": 0.05}}}, ["a"]),
    ("^contrasts", {"contrasts": {"x": "a - nothing"}}, ["a"]),
    ("^events.*nuisance", {}, ["constant"]),
])
def test_settings_are_checked_against_all_events(task_data, match, settings, names):
    """The first event lies inside the run, those of ``names`` outside it; None: no events."""
    events = None if names is None else \
        [EVENTS[0]] + [{"onset": 5000.0, "trial_type": name} for name in names]
    seen = []
    with pytest.raises(ValueError, match=match):
        analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                             events=events, task_settings=analysis.TaskSettings(**settings),
                             progress=lambda text, fraction: seen.append(text))
    assert not seen


# -- A39 to A41: what is not used is not judged, the record, the FIR weights -------------

@pytest.mark.parametrize("events", [None, []])
@pytest.mark.parametrize("contrasts", [{"x": [0]}, {"x": {"constant": 1.0}}, {"x": "a - a"},
                                       {"x": [1], "y": [1, -1]}])
def test_contrasts_are_not_judged_without_events(task_data, events, contrasts):
    found = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                 events=events,
                                 task_settings=analysis.TaskSettings(contrasts=contrasts))
    assert found.record["task_settings"]["contrasts"] is None


@pytest.mark.parametrize("task_settings", [
    analysis.TaskSettings(response="boxcar", derivatives=("time",)),
    analysis.TaskSettings(contrasts={"x": [0]}), {"nothing": 1}])
def test_rest_quality_uses_no_task_settings(rest_data, task_settings):
    found = analysis.run_quality("rest", rest_scan()[0], rest_data, AFFINE, made_mask(),
                                 events=EVENTS, task_settings=task_settings)
    assert found.record["task_settings"] is None


def test_task_quality_records_the_resolved_settings(task_data):
    model = analysis.task_model(task_data, analysis.TaskSettings(), EVENTS, AFFINE, made_mask())
    found = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                 events=EVENTS)
    used = found.record["task_settings"]
    assert used == model.settings.as_dict()
    assert used["motion_columns"] == 6 and used["post"] > 0 and "a" in used["contrasts"]
    bare = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask())
    used = bare.record["task_settings"]
    assert used["motion_columns"] == 6
    assert used["contrasts"] is None and used["post"] is None
    analysis.TaskSettings.from_mapping(json.loads(json.dumps(used)))


def test_fir_weights_are_those_of_glm(task_data):
    model = analysis.task_model(task_data, analysis.TaskSettings(response="fir"), EVENTS, AFFINE,
                                made_mask())
    for c in ("a", "b"):
        expected, _F = glm.fir_contrasts(model.names, c)
        np.testing.assert_array_equal(model.vectors[c], expected)


def assert_missing_response(found):
    assert found.block("dof").level == "fail"
    got = items(found)
    assert "cannot run" in got["degrees_of_freedom"].reason
    for key in ("motion_curves", "motion_fd", "stimulus_timing", "volumes_lost", "tsnr_map"):
        assert got[key].value is not None, key
    json.dumps(found.record, allow_nan=False)


@pytest.mark.parametrize("extra, settings, match", [
    ([(2.0 * (N + 3) + 1.5, "c")], {}, "^events: .*'c'.*column of zeros"),
    ([(5000.0, "c")], {}, "^events: .*no event of 'c' inside the run"),
    ([(5000.0, "c")], {"response": "fir"}, "^events: .*no event of 'c' inside the run"),
    ([(2.0 * (N - 2), "c")], {"response": "fir"}, "^response: .*holds no volume"),
    ([(2.0 * (N + 3) + 1.5, "c")], {"contrasts": {"x": "a"}}, "^events: .*column of zeros"),
])
def test_a_response_the_run_does_not_hold(task_data, extra, settings, match):
    """``N + 3`` is the last volume of the run of N + 4 volumes; its time is 1 s after its start."""
    events = EVENTS + [{"onset": onset, "duration": 0.0, "trial_type": name}
                       for onset, name in extra]
    task_settings = analysis.TaskSettings(**settings)
    for function, args in (
            (analysis.task_model, (task_data, task_settings, events, AFFINE, made_mask())),
            (analysis.run_task, (task_data, AFFINE, made_mask(), task_settings, events))):
        with pytest.raises(ValueError, match=match):
            function(*args)
    found = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                 events=events, task_settings=task_settings)
    assert_missing_response(found)
    assert [row["condition"] for row in items(found)["volumes_lost"].value] == ["a", "b", "c"]


def test_one_event_at_the_last_frame(task_data):
    events = [{"onset": 2.0 * (N + 3) + 1.5, "duration": 0.0}]  # after the time of the last one
    with pytest.raises(ValueError, match="^events: .*column of zeros"):
        analysis.task_model(task_data, analysis.TaskSettings(), events, AFFINE, made_mask())
    assert_missing_response(analysis.run_quality("task", task_scan()[0], task_data, AFFINE,
                                                 made_mask(), events=events))


# -- A42 to A44: no window left, events of any iterable, finite weights -------------------

def assert_no_window(curves, given, reason):
    a = curves.conditions["a"]
    assert a["used"] == 0 and a["total"] == len(given)
    assert a["events"].shape == (0, curves.time.size) and curves.time.size > 1
    assert np.isnan(a["mean"]).all() and np.isnan(a["sem"]).all()
    assert a["left_out"] == [{"onset": onset, "reason": reason} for onset in given]
    json.dumps(curves.record, allow_nan=False)


def test_event_curves_with_the_one_window_left_out(task_data):
    events = [{"onset": 0.0, "duration": 10.0, "trial_type": "a"}]
    found = analysis.run_task(task_data, AFFINE, made_mask(), analysis.TaskSettings(), events)
    assert found.average is None
    assert_no_window(analysis.event_curves(found, (4, 4, 2)), [0.0], "outside_run")


def test_event_curves_with_every_window_censored(task_data):
    events = [{"onset": 100.0, "duration": 10.0, "trial_type": "a"}]
    found = analysis.run_task(task_data, AFFINE, made_mask(), analysis.TaskSettings(), events)
    keep = found.keep.copy()
    keep[35:75] = False
    censored = dataclasses.replace(found, keep=keep)
    assert_no_window(analysis.event_curves(censored, (4, 4, 2)), [100.0], "too_censored")


@pytest.mark.parametrize("others", [[], [100.0]])
def test_events_moved_to_one_time_keep_their_own_onset(others):
    data = preprocess_task(leave_out=4)
    events = [{"onset": onset, "duration": 10.0, "trial_type": "a"}
              for onset in [2.0, 4.0] + others]
    found = analysis.run_task(data, AFFINE, made_mask(), analysis.TaskSettings(), events)
    a = analysis.event_curves(found, (4, 4, 2)).conditions["a"]
    assert a["used"] == len(others) and a["total"] == len(events)
    assert [row["onset"] for row in a["left_out"]] == [2.0, 4.0]


@pytest.mark.parametrize("make", [list, tuple, set, dict, iter,
                                  lambda _: (e for e in []), lambda _: np.array([])])
def test_an_empty_iterable_is_no_events(task_data, make):
    found = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                 events=make([]))
    assert found.record["events"] is None
    assert items(found)["stimulus_timing"].reason == "not computed: no events were given"
    for function, args in (
            (analysis.task_model, (task_data, analysis.TaskSettings(), make([]), AFFINE,
                                   made_mask())),
            (analysis.run_task, (task_data, AFFINE, made_mask(), analysis.TaskSettings(),
                                 make([])))):
        with pytest.raises(ValueError, match="^events: .*no event"):
            function(*args)


def test_events_of_a_generator_are_read_once(task_data):
    settings = analysis.TaskSettings()
    model = analysis.task_model(task_data, settings, (e for e in EVENTS), AFFINE, made_mask())
    assert model.record["events"] == EVENTS
    found = analysis.run_task(task_data, AFFINE, made_mask(), settings, iter(EVENTS))
    assert found.record["events"] == EVENTS
    checked = analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                                   events=(e for e in EVENTS))
    assert checked.record["events"] == EVENTS


@pytest.mark.parametrize("contrast", ["1e309*a", "1e309*a - 1e309*b", "0*1e309*a + b",
                                      "1e308*a + 1e308*a", [float("inf"), 0],
                                      {"a": float("nan")}])
def test_a_weight_that_is_not_finite_is_refused(task_data, contrast):
    with pytest.raises(ValueError, match="^contrasts"):
        analysis.task_model(task_data, analysis.TaskSettings(contrasts={"x": contrast}), EVENTS,
                            AFFINE, made_mask())


# -- A45: a name is refused only for a column that this design has ----------------------

def named(first, second):
    return [dict(e, trial_type=first if e["trial_type"] == "a" else second) for e in EVENTS]


@pytest.mark.parametrize("first, second", [("motion_left", "drift_grating"),
                                           ("notch_a", "motion_tx_left")])
@pytest.mark.parametrize("motion", [0, 6])
def test_names_that_begin_like_nuisance_columns_pass(first, second, motion):
    result = quiet_scan(True, False)
    events = named(first, second)
    settings = analysis.TaskSettings(motion_columns=motion, correction="none", average=False)
    regressors = analysis.task_model(result, settings, events, AFFINE, made_mask()).regressors
    series = np.array(result.series, dtype=float)
    series[PLANT_A] += 20.0 * regressors[first]
    planted = dataclasses.replace(result, series=series)
    found = analysis.run_task(planted, AFFINE, made_mask(), settings, events)
    assert abs(found.maps[first]["effect"][PLANT_A].mean() - 2.0) < 0.1
    assert abs(found.maps[second]["effect"][PLANT_A].mean()) < 0.1
    raw = np.zeros(SHAPE + (N,)) + 1000.0
    lost, plain = (items(analysis.run_quality(
        "task", raw, planted, AFFINE, made_mask(), events=chosen,
        task_settings=settings))["volumes_lost"].value for chosen in (events, EVENTS))
    by_name = {row["condition"]: row for row in lost}
    assert set(by_name) == {first, second}
    for name, row in zip((first, second), plain):
        assert by_name[name]["volumes"] == row["volumes"] > 0


@pytest.mark.parametrize("name, settings, refused", [
    ("motion_tx", {"motion_columns": 6}, True),
    ("motion_tx", {"motion_columns": 0}, False),
    ("motion_tx_diff", {"motion_columns": 6}, False),
    ("motion_tx_diff", {"motion_columns": 12}, True),
    ("global_signal", {"global_signal": True}, True),
    ("global_signal", {"global_signal": False}, False),
    ("drift1", {}, True),
    ("drift999", {}, False),
    ("constant", {}, True),
])
def test_a_name_of_a_nuisance_column_of_this_design_is_refused(task_data, name, settings,
                                                               refused):
    events = named(name, "b")
    chosen = analysis.TaskSettings(**settings)
    if not refused:
        model = analysis.task_model(task_data, chosen, events, AFFINE, made_mask())
        assert name in model.conditions and model.names.count(name) == 1
        return
    match = "^events:.*%r is a nuisance column" % name
    with pytest.raises(ValueError, match=match):
        analysis.task_model(task_data, chosen, events, AFFINE, made_mask())
    with pytest.raises(ValueError, match=match):
        analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                             events=events, task_settings=chosen)


def cosines_below(n, tr=TR):
    """How many cosines of a run of ``n`` volumes lie below the high-pass edge."""
    return sum(k / (2.0 * n * tr) < LOW for k in range(1, n))


# -- A48: names, contrasts and weights are judged before any column is made -----------

def test_a_contrast_is_judged_before_any_cosine_is_made(monkeypatch):
    result = preprocess_task(notch=((0.1, 0.02),))

    def never(*args, **kwargs):
        raise AssertionError("a cosine column was made before the refusal")

    monkeypatch.setattr(glm, "cosine_drift", never)
    monkeypatch.setattr(clean, "build_model", never)
    settings = analysis.TaskSettings(contrasts={"x": "a - nothing"})
    for call in (
            lambda: analysis.task_model(result, settings, EVENTS, AFFINE, made_mask()),
            lambda: analysis.run_task(result, AFFINE, made_mask(), settings, EVENTS),
            lambda: analysis.run_quality("task", task_scan()[0], result, AFFINE, made_mask(),
                                         events=EVENTS, task_settings=settings)):
        with pytest.raises(ValueError, match="^contrasts"):
            call()


@pytest.mark.parametrize("changes", [{}, {"leave_out": 4}, {"notch": ((0.1, 0.02),)},
                                     {"filter_kind": "none", "low": None,
                                      "notch": ((0.003, 0.004),)}])
def test_the_names_without_cosines_are_those_of_the_columns(changes):
    result = preprocess_task(**changes)
    model = analysis.task_model(result, analysis.TaskSettings(), EVENTS, AFFINE, made_mask())
    base = analysis._base(result, AFFINE, made_mask())
    names = analysis._filter_names(base)[2]
    drifts = cosines_below(base.n) if base.s.filter_kind == "high" else 0
    assert sum(n.startswith("drift") for n in names) == (drifts or 1)
    assert ("drift_linear" in names) == (not drifts)
    assert [n for n in model.names if n.startswith(("drift", "notch_"))] == names


# -- A49: the quality check before and after the preprocessing ------------------------

@pytest.mark.parametrize("mode", ["task", "rest"])
def test_quality_before_and_after_the_preprocessing(mode):
    raw, params = task_scan()
    result = preprocess_task(leave_out=4, smooth_mm=0.5)
    # a series that is not the raw one, so that a value of it would be seen in the first report
    moved = result.unsmoothed + np.random.default_rng(31).normal(0.0, 3.0, result.unsmoothed.shape)
    result = dataclasses.replace(result, unsmoothed=moved)
    shared = dict(labels=made_labels(), table=NAMES, template_mask=made_mask(),
                  header={"tr": TR}, protocol={"tr": TR},
                  events=EVENTS if mode == "task" else None)
    early = analysis.run_quality(mode, raw, None, AFFINE, made_mask(), tr=TR, leave_out=4,
                                 motion_params=params, **shared)
    late = analysis.run_quality(mode, raw, result, AFFINE, made_mask(), **shared)
    assert early.record["stage"] == "before-preprocess" and early.record["preprocess"] is None
    assert late.record["stage"] == "after-preprocess"
    assert late.record["preprocess"] == output.settings_hash(result.record["settings"], {})
    assert early.record["preprocess_settings"] is None
    assert [b.key for b in early.blocks] == [b.key for b in late.blocks]
    before, after = items(early), items(late)
    assert list(before) == list(after)
    for key in before:
        assert before[key].unit == after[key].unit, key
    later = ["degrees_of_freedom"] + (["motion_with_stimulus", "volumes_lost"] if mode == "task"
                                      else ["gcor", "global_map", "motion_explained"])
    for key in later:
        assert before[key].reason == "not computed: after preprocessing", key
        assert before[key].value is None and before[key].level is None, key
    for key in ("protocol", "alignment", "motion_fd", "dvars", "tsnr_map", "tsnr_regions"):
        assert before[key].value is not None, key
    if mode == "task":
        assert before["stimulus_timing"].value["kept"] == len(EVENTS)
        assert before["regressor_overlap"].value
    # the raw series and not the preprocessed one: nothing of the result is in the first report
    mask = made_mask()
    np.testing.assert_array_equal(before["tsnr_map"].value,
                                  qcommon.tsnr(raw[..., 4:].astype(float), mask)[0].value)
    assert not np.allclose(before["tsnr_map"].value[mask], after["tsnr_map"].value[mask])
    assert not np.allclose(before["dvars"].value["raw"][1:], after["dvars"].value["raw"][1:])
    # displacement (mean over the voxels of the mask) and DVARS of both stages by plain numpy
    points = AFFINE @ np.column_stack([np.argwhere(mask), np.ones(mask.sum())]).T
    for found, series, moves in ((before, raw[..., 4:], params[4:]),
                                 (after, result.unsmoothed, result.motion)):
        placed = np.array([(m @ points)[:3] for m in space.motion_matrices(moves, AFFINE, SHAPE)])
        fd = np.linalg.norm(np.diff(placed, axis=0), axis=1).mean(axis=1)
        assert fd.max() > 0.15  # the jump of 0.2 mm
        np.testing.assert_allclose(found["motion_fd"].value["fd"], np.append(0.0, fd), atol=1e-9)
        np.testing.assert_allclose(
            found["dvars"].value["raw"][1:],
            np.sqrt((np.diff(series[mask].astype(float), axis=1) ** 2).mean(axis=0)), rtol=1e-6)
    json.dumps(early.record, allow_nan=False)


def test_quality_before_the_preprocessing_without_motion_parameters():
    raw, _ = task_scan()
    found = analysis.run_quality("task", raw, None, AFFINE, made_mask(), tr=TR, events=EVENTS,
                                 task_settings=analysis.TaskSettings(motion_columns=6))
    got = items(found)
    for key in ("motion_curves", "motion_fd", "motion_fd_power", "motion_share_left"):
        assert got[key].reason == "not computed: after preprocessing", key
        assert got[key].level is None, key
    assert got["regressor_overlap"].value
    assert found.record["task_settings"]["motion_columns"] == 6
    assert found.record["leave_out"] == 0


@pytest.mark.parametrize("match, changes", [
    ("^tr:", {"tr": None}),
    ("^leave_out:", {"leave_out": 154}),
    ("^motion_params:", {"motion_params": np.zeros((9, 6))}),
    ("^contrasts", {"events": EVENTS,
                    "task_settings": analysis.TaskSettings(contrasts={"x": "nothing"})}),
])
def test_quality_before_the_preprocessing_refuses(match, changes):
    seen = []
    values = dict(tr=TR, progress=lambda text, fraction: seen.append(text))
    values.update(changes)
    with pytest.raises(ValueError, match=match):
        analysis.run_quality("task", task_scan()[0], None, AFFINE, made_mask(), **values)
    assert not seen


@pytest.mark.parametrize("name, value", [("tr", TR + 1), ("leave_out", 2),
                                         ("motion_params", np.zeros((154, 6)))])
def test_quality_after_the_preprocessing_takes_nothing_else(task_data, name, value):
    with pytest.raises(ValueError, match="^%s:" % name):
        analysis.run_quality("task", task_scan()[0], task_data, AFFINE, made_mask(),
                             **{name: value})


# -- A51, A52: the record before the preprocessing; one volume left -------------------

@pytest.mark.parametrize("mode", ["task", "rest"])
def test_quality_before_the_preprocessing_with_one_volume_left(mode):
    raw, params = task_scan()
    total = raw.shape[3]
    events = [{"onset": (total - 1) * TR, "duration": 10.0, "trial_type": "a"}]
    call = dict(events=events if mode == "task" else None)
    found = analysis.run_quality(mode, raw, None, AFFINE, made_mask(), tr=TR,
                                 leave_out=total - 1, motion_params=params, **call)
    for key, item in items(found).items():
        assert item.reason or item.value is not None, key
    saved = json.loads(json.dumps(found.record, allow_nan=False))
    assert saved["tr"] == TR and saved["leave_out"] == total - 1
    assert saved["motion_params"]["shape"] == [1, 6]
    again = analysis.run_quality(saved["mode"], raw, None, AFFINE, made_mask(), tr=saved["tr"],
                                 leave_out=saved["leave_out"], motion_params=params,
                                 events=saved["events"])
    assert again.record == found.record
    other = analysis.run_quality(mode, raw, None, AFFINE, made_mask(), tr=TR,
                                 leave_out=total - 1, motion_params=params + 1.0, **call)
    assert other.record["motion_params"]["sha256"] != saved["motion_params"]["sha256"]
    without = analysis.run_quality(mode, raw, None, AFFINE, made_mask(), tr=TR, **call)
    assert without.record["motion_params"] is None


# -- A55, A57, A58: the TR given, the arrays named, a reason for every missing number -----

def test_the_tr_is_never_worked_out_again(task_data, rest_data, monkeypatch):
    given = glm._tr_of

    def only_given(frames, tr):
        assert tr is not None, "a call of glm without the TR"
        return given(frames, tr)

    monkeypatch.setattr(glm, "_tr_of", only_given)
    raw, params = task_scan()
    events = EVENTS + [{"onset": 2000.0, "duration": 1.0, "trial_type": "late"}]
    analysis.run_task(task_data, AFFINE, made_mask(),
                      analysis.TaskSettings(correction="none", average=False), EVENTS)
    analysis.run_quality("task", raw, task_data, AFFINE, made_mask(), events=events)
    analysis.run_quality("task", raw, None, AFFINE, made_mask(), events=events, tr=TR)
    analysis.run_quality("rest", rest_scan()[0], rest_data, AFFINE, made_mask())


def test_a_short_tr_gives_the_regressor_of_the_hand_calculation():
    tr, n, onset = 0.1, 10, 0.003125
    raw = np.random.default_rng(37).normal(1000.0, 1.0, (4, 4, 3, n))
    mask = np.ones(raw.shape[:3], dtype=bool)
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        mode="task", tr=tr, motion=False, smooth_mm=0.0, filter_kind="none", spikes=False),
        mask=mask)
    events = [{"onset": onset, "duration": 0.3, "trial_type": "a"}]
    model = analysis.task_model(result, analysis.TaskSettings(response="gamma"), events, AFFINE,
                                mask)
    spec = hrf.make("gamma")
    dt = tr / spec.samples_per_tr(tr)
    grid = np.arange(0.0, (n - 1) * tr + tr + spec.length, dt)
    box = np.zeros(grid.size)
    box[int(round(onset / dt)):int(round((onset + 0.3) / dt))] = 1.0
    hand = np.interp(np.arange(n) * tr + tr / 2, grid, np.convolve(box, spec.kernel(tr)[1])[:grid.size]
                     * spec.regressor_factor(tr))
    np.testing.assert_array_equal(model.regressors["a"], hand)
    # a boxcar holds the volumes with their middle at 0.05, 0.15 and 0.25 s
    model = analysis.task_model(result, analysis.TaskSettings(response="boxcar"), events, AFFINE,
                                mask)
    np.testing.assert_array_equal(model.regressors["a"], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("duration", [0.0, 10.0])
def test_an_event_at_the_start_counts_in_full_with_slice_timing(duration):
    n = 60
    raw = np.random.default_rng(41).normal(1000.0, 1.0, (4, 4, 3, n))
    mask = np.ones(raw.shape[:3], dtype=bool)
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        mode="task", tr=TR, motion=False, smooth_mm=0.0, filter_kind="none", spikes=False,
        slice_times=(0.0, 0.8, 1.6), slice_axis=2, slice_reference=1.0), mask=mask)
    events = [{"onset": 0.0, "duration": duration, "trial_type": "a"}]
    model = analysis.task_model(result, analysis.TaskSettings(), events, AFFINE, mask)
    spec = hrf.make("double-gamma")
    dt = TR / spec.samples_per_tr(TR)
    frames = np.arange(n) * TR + 1.0  # every slice was moved to 1 s inside the TR
    grid = np.arange(0.0, frames[-1] + TR + spec.length, dt)
    box = np.zeros(grid.size)
    box[:max(1, int(round(duration / dt)))] = 1.0
    hand = np.interp(frames, grid, np.convolve(box, spec.kernel(TR)[1])[:grid.size])
    np.testing.assert_allclose(model.regressors["a"], hand, atol=1e-12)
    assert hand.any()


@pytest.mark.parametrize("early", [True, False])
def test_the_quality_record_names_the_arrays(task_data, early):
    raw, params = task_scan()
    labels, template = made_labels(), made_mask()
    fixed = dict(tr=TR, motion_params=params) if early else {}

    def ids(raw=raw, labels=labels, template=template, **more):
        record = analysis.run_quality("task", raw, None if early else task_data, AFFINE,
                                      made_mask(), labels=labels, table=NAMES,
                                      template_mask=template, **dict(fixed, **more)).record
        json.dumps(record, allow_nan=False)
        return {key: record[key] for key in ("raw", "labels", "template_mask", "motion_params")}

    first = ids()
    assert first == ids(raw=raw.copy(), labels=labels.astype(float))
    assert first["raw"]["shape"] == list(raw.shape) and first["raw"]["dtype"] == "float64"
    assert first["raw"]["digest_of"] == "all values"
    assert first["labels"]["shape"] == first["template_mask"]["shape"] == list(SHAPE)
    assert first["motion_params"]["shape"] == [raw.shape[3], 6]
    changed_raw, changed_labels, changed_template = raw.copy(), labels.copy(), template.copy()
    changed_raw[5, 5, 3, 7] += 1.0
    changed_labels[2, 2, 2] = 2
    changed_template[1, 1, 1] = False
    for key, more in (("raw", {"raw": changed_raw}), ("labels", {"labels": changed_labels}),
                      ("template_mask", {"template": changed_template})):
        other = ids(**more)
        assert [k for k in first if first[k] != other[k]] == [key]
    assert ids(labels=None, template=None)["labels"] is None
    assert ids(labels=None, template=None)["template_mask"] is None


def test_the_digest_of_a_large_series_is_of_a_fixed_sample(monkeypatch):
    raw, _ = task_scan()
    monkeypatch.setattr(analysis, "_DIGEST_VALUES", raw.size - 1)
    monkeypatch.setattr(analysis, "_DIGEST_VOXELS", 200)
    one = analysis._series_id(raw)
    assert one == analysis._series_id(np.asfortranarray(raw))
    assert "200 voxels of 1536" in one["digest_of"] and one["shape"] == list(raw.shape)
    assert one != analysis._series_id(raw + 1.0)
    # the voxels lie in every slice, row and column
    count, total, step, _ = (int(v) for v in re.findall(r"\d+", one["digest_of"]))
    at = np.unravel_index(np.arange(count) * step % total, SHAPE)
    assert [np.unique(a).size for a in at] == list(SHAPE)
    assert len(set(zip(*at))) == count


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_a_region_without_a_signal_has_its_reason(mode):
    raw, params = task_scan()
    raw[BOXES[3]] = 1000.0
    raw[8, 2, 0, 5] = np.nan
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        mode=mode, tr=TR, motion=False, smooth_mm=0.0, filter_kind="none"), mask=made_mask(),
        motion_params=params, keep_unsmoothed=True)
    for given, more in ((None, dict(tr=TR, motion_params=params)), (result, {})):
        found = analysis.run_quality(mode, raw, given, AFFINE, made_mask(), labels=made_labels(),
                                     table=NAMES, events=EVENTS if mode == "task" else None,
                                     **more)
        assert_explained(found)
        got = items(found)
        assert got["tsnr_regions"].reason.startswith("not computed for RSC_L:")
        assert "volume 0 has no value" in " ".join(got["dvars"].notes)
        assert "1 voxels without a value" in " ".join(got["temporal_mean"].notes)
        if mode == "rest" and given is not None:
            assert "share not computed for RSC_L" in " ".join(got["motion_explained"].notes)


# -- A50: random settings -------------------------------------------------------------

POOL = ("a", "b", "a_derivative", "a_dispersion", "motion_left", "motion_tx", "drift1",
        "drift_grating", "notch_a", "constant", "global_signal", "conditions",
        "all conditions (mean)", "left hand", "1back", "a-b")
MODELS = ("spm", "gamma", {"name": "gaussian"}, "boxcar", "fir")
FILTERS = ({"filter_kind": "high", "low": LOW}, {"filter_kind": "high", "low": LOW},
           {"filter_kind": "high", "low": LOW}, {"filter_kind": "none", "low": None},
           {"filter_kind": "none", "low": None}, {"filter_kind": "none", "low": None},
           {"filter_kind": "low", "low": None, "high": 0.2},
           {"filter_kind": "band", "low": 0.01, "high": 0.2})
SMALL = (6, 6, 3)
SPOT = (2, 2, 1)
_PREPROCESSED: dict = {}


def small_scan(leave_out, filter_at, notch, moved):
    """A preprocessed result of a small scan; only its settings, censor and motion are used."""
    key = (leave_out, filter_at, notch, moved)
    if key not in _PREPROCESSED:
        n = N + leave_out
        raw = np.random.default_rng(23).normal(1000.0, 1.0, SMALL + (n,))
        values = dict(mode="task", tr=TR, leave_out=leave_out, motion=False, smooth_mm=0.0,
                      notch=((0.1, 0.02),) if notch else ())
        values.update(FILTERS[filter_at])
        _PREPROCESSED[key] = steps.preprocess(
            raw, AFFINE, steps.PreprocessSettings(**values), mask=np.ones(SMALL, dtype=bool),
            motion_params=made_motion(n, 80) if moved else None)
    return _PREPROCESSED[key]


def draw(seed):
    """One random call, as plain values."""
    rng = random.Random(seed)
    names = rng.sample(POOL, rng.choice((1, 2, 2, 3)))
    leave_out = rng.choice((0, 0, 3))
    start, end = leave_out * TR, (leave_out + N) * TR
    events = []
    for name in names:
        outside = rng.random() < 0.04  # no event of this condition inside the run
        for _ in range(rng.choice((3, 4))):
            duration = rng.choice((0.0, 2.0, 10.0, 30.0))
            onset = end + rng.uniform(0, 50) if outside else rng.uniform(start, end - 60.0)
            events.append({"onset": round(onset, 3), "duration": duration, "trial_type": name})
        if rng.random() < 0.15:  # one more that lies outside
            events.append({"onset": end + 7.0, "duration": 2.0, "trial_type": name})
        if leave_out and rng.random() < 0.3:  # over before the first kept volume, or cut by it
            events.append({"onset": round(rng.uniform(0, start), 3),
                           "duration": rng.choice((0.0, 2.0, 30.0)), "trial_type": name})
    rng.shuffle(events)
    if rng.random() < 0.6:
        response_ = rng.choice(MODELS[:3] if rng.random() < 0.8 else MODELS[3:])
    else:
        keys = rng.sample(names, rng.randint(1, len(names)))
        if rng.random() < 0.08:
            keys.append("nope")
        response_ = {k: rng.choice(MODELS) for k in keys}
    settings = dict(
        response=response_,
        derivatives=rng.choice(((), (), ("time",), ("time", "dispersion"))),
        motion_columns=rng.choice((None, None, 0, 6, 12, 24)),
        global_signal=rng.random() < 0.3, ar1=rng.random() < 0.2,
        average=rng.random() < 0.3, correction="none" if rng.random() < 0.5 else "cluster",
        min_cluster=1)
    contrasts, wrong = draw_contrasts(rng, names)
    if contrasts is not None:
        settings["contrasts"] = contrasts
    return dict(names=names, events=events, settings=settings, wrong_contrast=wrong,
                leave_out=leave_out, filter_at=rng.randrange(len(FILTERS)),
                notch=rng.random() < 0.2, moved=rng.random() < 0.85)


def draw_contrasts(rng, names):
    """``(contrasts or None, True when one of them is wrong)``."""
    kind = rng.choice(("none", "none", "expression", "list", "mapping"))
    if kind == "none":
        return None, False
    wrong = rng.random() < 0.15
    ordered = sorted(names)
    if kind == "list":
        value = [rng.choice((1.0, -1.0, 0.5)) for _ in ordered]
        if wrong:
            value = rng.choice((value + [1.0], [0.0] * len(ordered)))
        return {"x": value}, wrong
    chosen = rng.sample(ordered, rng.randint(1, len(ordered)))
    weights = {c: rng.choice((1.0, -1.0, 0.5, 2.0)) for c in chosen}
    if kind == "mapping":
        if wrong:
            weights = rng.choice((dict(weights, nope=1.0), {c: 0.0 for c in chosen}))
        return {"x": weights}, wrong
    text = " ".join("%s %g*%s" % ("-" if w < 0 else "+", abs(w), c) for c, w in weights.items())
    if wrong:
        text = rng.choice((text + " + nope", "%s - %s" % (chosen[0], chosen[0])))
    return {"x": text}, wrong


def weights_of(case):
    """contrast name -> condition -> weight, as the requirements say."""
    names = sorted(case["names"])
    given = case["settings"].get("contrasts")
    if given is None:
        out = {c: {c: 1.0} for c in names}
        if len(names) > 1:
            mean = "all conditions (mean)"
            while mean in out:
                mean += " "
            out[mean] = {c: 1.0 / len(names) for c in names}
        return out
    value = given["x"]
    if isinstance(value, list):
        return {"x": dict(zip(names, value))}
    if isinstance(value, dict):
        return {"x": dict(value)}
    found = re.findall(r"([+-]) ([\d.]+)\*(.+?)(?= [+-] [\d.]+\*|$)", value)
    return {"x": {name: float(sign + factor) for sign, factor, name in found}}


def model_of(case, name):
    given = case["settings"]["response"]
    if isinstance(given, dict) and "name" not in given:
        given = given.get(name, "spm")
    return hrf.make(given["name"] if isinstance(given, dict) else given)


def refused_setting(case, result):
    """Why the requirements refuse these settings whatever the volumes hold, or None."""
    settings, names, tr = case["settings"], case["names"], case.get("tr", TR)
    if result.record["settings"]["filter_kind"] in ("low", "band"):
        return "filter"
    motion = settings["motion_columns"]
    if motion and result.motion is None:
        return "motion columns"
    motion = (0 if result.motion is None else 6) if motion is None else motion
    response_ = settings["response"]
    if isinstance(response_, dict) and "name" not in response_ and set(response_) - set(names):
        return "response of no condition"
    if settings["derivatives"] and any(model_of(case, c).name in ("fir", "boxcar")
                                       for c in names):
        return "derivatives"
    taken = ["constant"] + (["global_signal"] if settings["global_signal"] else [])
    axes = ["tx", "ty", "tz", "rx", "ry", "rz"]
    if motion >= 12:
        axes += [a + "_diff" for a in axes]
    if motion == 24:
        axes += [a + "_sq" for a in axes]
    taken += ["motion_" + a for a in axes] if motion else []
    if result.record["settings"]["filter_kind"] == "high":
        taken += ["drift%d" % (k + 1) for k in range(cosines_below(N, tr))]
    for c in names:
        spec = model_of(case, c)
        if spec.name == "fir":
            bins = len(spec.model.kernel(np.zeros(1), spec.length, tr))
            taken += ["%s_fir%02d" % (c, k + 1) for k in range(bins)]
        else:
            taken += [c] + [c + ("_derivative" if d == "time" else "_dispersion")
                            for d in settings["derivatives"]]
    if len(set(taken)) != len(taken):
        return "two columns of one name"
    if case["wrong_contrast"]:
        return "contrast"
    return None


def own_columns(case, name):
    """The columns of one condition, convolved here; None without an event inside the run. A
    smooth response counts an event before the run too, at its true time."""
    start, times = case["leave_out"] * TR, np.arange(N) * TR + MIDDLE
    spec = model_of(case, name)
    smooth = spec.name not in ("fir", "boxcar")
    rows = []
    for e in case["events"]:
        onset, duration = e["onset"] - start, e["duration"]
        if e["trial_type"] != name or onset >= N * TR:
            continue
        if onset < 0 and not smooth:
            if onset + duration <= MIDDLE:  # over before the time of the first volume
                continue
            onset, duration = 0.0, duration + onset
        rows.append((onset, duration))
    if not rows:
        return None
    if spec.name == "fir":
        return list(sum(spec.model.kernel(times - onset, spec.length, TR) for onset, _ in rows))
    if spec.name == "boxcar":  # 1e-6 s for the rounding of the times
        held = np.zeros(N)
        for onset, duration in rows:
            first, end = (math.ceil((t - MIDDLE - 1e-6) / TR) for t in (onset, onset + duration))
            first, end = min(first, N), min(end, N)
            if first == end:  # no volume in it: the volume it falls in
                first, end = int((onset + 1e-6) // TR), int((onset + 1e-6) // TR) + 1
            held[first:end] = 1.0
        return [held]
    kernels = [spec.kernel(TR)[1]]
    kernels += [spec.derivative(d, TR) for d in case["settings"]["derivatives"]]
    dt = TR / spec.samples_per_tr(TR)
    begin = min(0.0, min(onset for onset, _ in rows))
    grid = np.arange(begin, times[-1] + TR + spec.length, dt)
    box = np.zeros(grid.size)
    for onset, duration in rows:
        first = int(round((onset - begin) / dt))
        box[first:max(first + 1, int(round((onset + duration - begin) / dt)))] = 1.0
    return [np.interp(times, grid, np.convolve(box, k)[:grid.size] * spec.regressor_factor(TR))
            for k in kernels]


def planted_scan(case, result, columns):
    """``result`` with a series of its own: 2 percent of each condition on its response columns
    in one voxel, a common part when the global signal is a regressor, hardly any noise."""
    rng = np.random.default_rng(29)
    series = 1000.0 + rng.normal(0.0, 0.001, SMALL + (N,))
    if case["settings"]["global_signal"]:
        series += rng.normal(0.0, 1.0, N)
    for name, own in columns.items():
        planted = own if model_of(case, name).name == "fir" else own[:1]
        series[SPOT] += 20.0 * np.sum(planted, axis=0)
    return dataclasses.replace(result, series=series)


def bad_scan(case, result, columns):
    """Whether these volumes cannot give the analysis: a condition without an event inside the
    run, or a contrast or a regressor that the kept volumes do not determine."""
    if any(own is None for own in columns.values()):
        return True
    settings, keep = case["settings"], result.censor
    cols, at = [], {}
    for name in sorted(case["names"]):
        own = columns[name]
        fir = model_of(case, name).name == "fir"
        at[name] = list(range(len(cols), len(cols) + (len(own) if fir else 1)))
        cols += own
    motion = settings["motion_columns"]
    motion = (0 if result.motion is None else 6) if motion is None else motion
    if motion:
        cols += list(preprocess.motion_confounds(result.motion, motion).T)
    if settings["global_signal"]:
        mean = result.series.reshape(-1, N).mean(axis=0)
        cols.append(np.where(keep, mean, mean[keep].mean()))
    pre = result.record["settings"]
    cut = 0
    if pre["filter_kind"] == "high":
        cut = cosines_below(N)
        cols += [np.cos(np.pi * (np.arange(N) + 0.5) * k / N) for k in range(1, cut + 1)]
    else:
        cols.append(np.linspace(-1.0, 1.0, N))
    if pre["notch"]:
        model = clean.build_model(N, TR, clean.Filter("none", notch=pre["notch"]), drift=None)
        cols += [model.columns[:, j] for j, name in enumerate(model.names)
                 if name.startswith("cos_") and int(name[4:]) > cut]
    X = np.column_stack(cols + [np.ones(N)])
    norms = np.linalg.norm(X, axis=0)
    if not norms.all():  # a column of zeros: a response that the run does not hold
        return True
    X = X / norms
    rank = np.linalg.matrix_rank(X[keep])
    if rank >= keep.sum() or rank < np.linalg.matrix_rank(X):
        return True
    for weights in weights_of(case).values():
        c = np.zeros(X.shape[1])
        for name, value in weights.items():
            c[at[name]] = value / len(at[name])
        if np.linalg.matrix_rank(np.vstack([X[keep], c / np.linalg.norm(c)])) > rank:
            return True
    return False


def outcome(call):
    """``(result, refusal, progress texts)`` of ``call(progress)``."""
    seen = []
    try:
        return call(lambda text, fraction: seen.append(text)), None, seen
    except ValueError as exc:
        return None, exc, seen


def check_after(seed):
    """The draw of ``seed`` with a preprocessing result."""
    case = draw(seed)
    result = small_scan(case["leave_out"], case["filter_at"], case["notch"], case["moved"])
    refused = refused_setting(case, result)
    bad = False
    if refused is None:
        columns = {name: own_columns(case, name) for name in case["names"]}
        held = {name: own for name, own in columns.items() if own is not None}
        result = planted_scan(case, result, held)
        bad = bad_scan(case, result, columns)
    settings = analysis.TaskSettings(**case["settings"])
    events, mask = case["events"], np.ones(SMALL, dtype=bool)
    raw = np.full(SMALL + (N + case["leave_out"],), 1000.0)
    model, run, quality = (outcome(call) for call in (
        lambda p: analysis.task_model(result, settings, events, AFFINE, mask, progress=p),
        lambda p: analysis.run_task(result, AFFINE, mask, settings, events, progress=p),
        lambda p: analysis.run_quality("task", raw, result, AFFINE, mask, events=events,
                                       task_settings=settings, progress=p)))
    said = "expected %s; task_model: %s; run_task: %s; run_quality: %s" % (
        refused or ("a bad scan" if bad else "a result"), model[1], run[1], quality[1])
    for found in (model, run):
        assert (found[1] is not None) == bool(refused or bad), said
        assert found[1] is None or not found[2], "progress before a refusal; " + said
    assert (quality[1] is not None) == bool(refused), said
    if refused:
        assert not quality[2], "progress before a refusal; " + said
        return
    assert_explained(quality[0])
    if bad:
        assert quality[0].block("dof").level == "fail", said
        return
    found = run[0]
    for name, weights in weights_of(case).items():
        truth = 2.0 * sum(weights.values())
        scale = 2.0 * sum(abs(w) for w in weights.values())
        value = found.maps[name]["effect"][SPOT]
        allowed = 0.05 * (abs(truth) if abs(truth) > 1e-9 else scale)
        assert abs(value - truth) <= allowed, "%r: %.4g, planted %.4g" % (name, value, truth)
    saved = json.loads(json.dumps(found.record["settings"], allow_nan=False))
    again = analysis.run_task(result, AFFINE, mask, analysis.TaskSettings.from_mapping(saved),
                              events)
    assert again.record == found.record
    for name, maps in found.maps.items():
        np.testing.assert_array_equal(again.maps[name]["effect"], maps["effect"])


LENGTHS = (1, 1, 2, 3, 10, 40)  # volumes of a scan that is not preprocessed


def before_preprocessing(seed):
    """Whether the draw of ``seed`` calls the quality check without a result."""
    return random.Random("stage %d" % seed).random() < 0.5


def draw_early(seed):
    """One random quality check before the preprocessing, as plain values."""
    rng = random.Random("early %d" % seed)
    case = draw(seed)  # its names, response, derivatives, motion columns and contrasts
    total = rng.choice(LENGTHS)
    tr = round(rng.uniform(0.1, 3.0), 4)
    leave_out = rng.choice((0, rng.randrange(total), rng.randrange(total), total - 1))
    if rng.random() < 0.06:
        leave_out = total  # no volume left: refused
    n = max(total - leave_out, 1)
    events = []
    for name in case["names"]:
        for _ in range(rng.choice((1, 2))):
            onset = rng.choice((0.0, leave_out * tr, rng.uniform(0, total * tr),
                                (total - 1) * tr, total * tr + 5.0))
            events.append({"onset": round(float(onset), 3),
                           "duration": rng.choice((0.0, 2.0, 10.0)), "trial_type": name})
    described = {"tr": tr, "volumes": total}
    return dict(mode="task" if rng.random() < 0.7 else "rest", names=case["names"],
                events=None if rng.random() < 0.2 else events, settings=case["settings"],
                wrong_contrast=case["wrong_contrast"], total=total, leave_out=leave_out,
                moved=rng.choice((None, "kept", "all")),
                still=rng.random() < 0.1, constant=rng.random() < 0.1,
                stored=rng.random() < 0.2, bits=rng.choice((None, 12)),
                header=rng.choice((None, described)),
                protocol=rng.choice((None, described, {"tr": 2 * tr})), tr=tr,
                atlas=rng.random() < 0.7, table=rng.random() < 0.7,
                template=rng.random() < 0.5, n=n,
                dead=rng.random() < 0.25)  # one region without a signal


def early_refusal(case):
    """Why the requirements refuse the call, or None."""
    if case["leave_out"] >= case["total"]:
        return "no volume left"
    if case["mode"] == "rest":
        return None  # no task setting is used
    settings = dict(case["settings"])
    if case["moved"] is None:  # the parameters may come with the preprocessing
        settings["motion_columns"] = 0
    result = SimpleNamespace(record={"settings": {"filter_kind": "none"}},
                             motion=None if case["moved"] is None else True)
    if case["events"] is None:  # only what needs no condition names
        response_ = settings["response"]
        models = [response_]
        if isinstance(response_, dict) and "name" not in response_:
            models = list(response_.values())
        names = [m["name"] if isinstance(m, dict) else m for m in models]
        return "derivatives" if settings["derivatives"] and {"fir", "boxcar"} & set(names) \
            else None
    return refused_setting(dict(case, settings=settings), result)


def has_finite(value):
    if isinstance(value, dict):
        return any(has_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_finite(v) for v in value)
    if isinstance(value, np.ndarray):
        return bool(value.size and np.isfinite(value).any())
    if isinstance(value, str):
        return False  # a name is no measurement
    return value is not None and bool(np.isfinite(value))


def unexplained(item):
    """The numbers of ``item`` that are not finite and have no reason, as texts. A curve or a map
    needs a sentence that says which of its values are missing; a number in a table needs one
    that names its row, or that counts the pairs that were not computed."""
    text = " ".join([item.reason] + list(item.notes))
    out = []

    def look(value, rows):
        if isinstance(value, dict):
            own = [str(value[k]) for k in ("name", "condition") if k in value]
            for key, one in value.items():
                look(one, own or (["the whole brain"] if key == "whole_brain" else rows))
        elif isinstance(value, (list, tuple)):
            for one in value:
                look(one, rows)
        elif isinstance(value, np.ndarray) and value.dtype.kind == "f":
            if np.isnan(value).any() and not re.search("no value|without a value", text):
                out.append("a missing value of a curve or map")
            if np.isinf(value).any() and not re.search("infinite", text):
                out.append("an infinite value of a curve or map")
        elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
            named = [part for part in [item.reason] + list(item.notes)
                     if re.search("not computed for", part) and any(r in part for r in rows)]
            if not named and not re.search(r"\d+ pair\(s\) not computed", text):
                out.append("%r of %s" % (value, rows))

    look(item.value, [])
    return out


def assert_explained(found):
    """Every item has a finite value or a reason, and each number that is not finite its own."""
    for key, item in items(found).items():
        assert item.reason or has_finite(item.value), \
            "%s has neither a finite value nor a reason: %r" % (key, item.value)
        assert not unexplained(item), "%s: no reason for %s" % (key, unexplained(item)[:3])


def assert_same(one, two):
    if isinstance(one, dict):
        assert list(one) == list(two)
        for key in one:
            assert_same(one[key], two[key])
    elif isinstance(one, (list, tuple)):
        assert len(one) == len(two)
        for a, b in zip(one, two):
            assert_same(a, b)
    else:
        np.testing.assert_array_equal(one, two)


def check_early(seed):
    """The draw of ``seed`` without a preprocessing result."""
    case = draw_early(seed)
    refused = early_refusal(case)
    total, n = case["total"], case["n"]
    shape = SMALL + (total,)
    raw = np.random.default_rng(seed).normal(1000.0, 3.0, shape)
    if case["constant"]:
        raw = np.full(shape, 1000.0)
    if case["dead"]:
        raw[3:5] = 1000.0
    if case["stored"]:
        raw = raw.astype(np.int16)
    params = None
    if case["moved"] is not None:
        params = made_motion(total, total // 2)[0 if case["moved"] == "all" else -n:]
        if case["still"]:
            params = np.zeros_like(params)
    mask = np.ones(SMALL, dtype=bool)
    labels = None
    if case["atlas"]:
        labels = np.zeros(SMALL, dtype=np.int16)
        labels[:3], labels[3:5] = 1, 2
    fixed = dict(labels=labels, table=NAMES if case["table"] else None,
                 template_mask=mask if case["template"] else None)
    found, refusal, seen = outcome(lambda p: analysis.run_quality(
        case["mode"], raw, None, AFFINE, mask, motion_params=params, progress=p, tr=case["tr"],
        leave_out=case["leave_out"], header=case["header"], protocol=case["protocol"],
        events=case["events"], settings=analysis.QualitySettings(saturation_bits=case["bits"]),
        task_settings=analysis.TaskSettings(**case["settings"]), **fixed))
    said = "expected %s; got %s" % (refused or "a report", refusal)
    assert (refusal is not None) == bool(refused), said
    if refused:
        assert not seen, "progress before a refusal; " + said
        assert ", allowed: " in str(refusal), said
        return
    assert_explained(found)
    saved = json.loads(json.dumps(found.record, allow_nan=False))
    assert (saved["motion_params"] is None) == (params is None)
    if params is not None:
        assert saved["motion_params"]["shape"] == [n, 6]
    task = saved["task_settings"]
    again = analysis.run_quality(
        saved["mode"], raw, None, AFFINE, mask, motion_params=params, tr=saved["tr"],
        leave_out=saved["leave_out"], header=saved["header"], protocol=saved["protocol"],
        events=saved["events"], settings=analysis.QualitySettings.from_mapping(saved["settings"]),
        task_settings=None if task is None else analysis.TaskSettings.from_mapping(task),
        **fixed)
    assert again.record == found.record
    for block in found.blocks:
        for item, other in zip(block.items, again.block(block.key).items):
            assert_same(item.value, other.value)


def check_draw(seed):
    """Raise AssertionError when the draw of ``seed`` does not behave as the requirements say."""
    (check_early if before_preprocessing(seed) else check_after)(seed)


def failures_of(seeds):
    """One text for every draw that fails; a crash is a failure too."""
    out = []
    for seed in seeds:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                check_draw(seed)
        except Exception as exc:
            case = draw_early(seed) if before_preprocessing(seed) else draw(seed)
            out.append("BRKRAW_FMRI_SEED=%d BRKRAW_FMRI_DRAWS=1: %s: %s\n  %r"
                       % (seed, type(exc).__name__, exc,
                          {k: v for k, v in case.items() if k != "events"}))
    return out


def test_random_task_settings():
    first = int(os.environ.get("BRKRAW_FMRI_SEED", "0"))
    count = int(os.environ.get("BRKRAW_FMRI_DRAWS", "40"))
    failed = failures_of(range(first, first + count))
    assert not failed, "%d of %d draws failed\n%s" % (len(failed), count, "\n".join(failed[:20]))


# -- A63: every field of the settings and of the quality call in each wrong form ----------

REFUSED = object()


def one_forms(good):
    """A single value (number, flag or word) in each wrong form."""
    return {"too many": [good, good], "in a list": [good], "nested": [[good]],
            "an array of one": np.array([good]), "no value": [], "text": str(good),
            "a mapping": {"x": good}, "a generator": (v for v in [good]), "None": None}


def list_forms(good):
    """A sequence of values in each wrong form."""
    good = list(good)
    return {"too many": good + good[-1:], "too few": good[:-1], "no value": [],
            "nested": [good], "nested inside": [[v] for v in good],
            "text inside": [str(v) for v in good], "text": ",".join(str(v) for v in good),
            "None inside": good[:-1] + [None], "a mapping": dict(enumerate(good)),
            "a generator": (v for v in good), "None": None}


def array_forms(good):
    """An array in each wrong form."""
    return {"too many": np.concatenate([good, good[-1:]]), "too few": good[:-1],
            "one axis less": good[0], "nested": good[None], "nested inside": good[..., None],
            "text": good.astype(str), "a mapping": dict(enumerate(good)),
            "a generator": (v for v in good), "None": None, "one number": 1.0}


CURVE = ([0.0, 1.0, 2.0], [0.0, 1.0, 0.0])


def curve_forms():
    """A response curve in each wrong form."""
    t, v = CURVE
    return {"three sequences": [t, v, v], "rows of pairs": [list(p) for p in zip(t, v)],
            "rows of pairs, two columns": [[0, 1], [1, 2], [2, 0]], "one sequence": [t],
            "no value": [], "nested": [[t, v]], "nested inside": [[t], [v]],
            "each value nested": [[[x] for x in t], [[x] for x in v]],
            "times too many": [t + [3.0], v], "values too many": [t, v + [1.0]],
            "text inside": [[str(x) for x in t], [str(x) for x in v]],
            "two texts": ["012", "010"], "None inside": [t, [0.0, None, 0.0]],
            "flags": [t, [False, True, False]], "numbers for lists": [1.0, 2.0],
            "named": {"time": t, "value": v}, "a mapping": {0: t, 1: v},
            "mappings inside": [dict(enumerate(t)), v], "a generator": (x for x in (t, v)),
            "generators inside": [(x for x in t), (x for x in v)],
            "an array nested": np.array([[t, v]]), "an array of three rows": np.array([t, v, v]),
            "text of three columns": "0 0 1\n1 1 1\n2 0 1", "text of one column": "0\n1\n2",
            "None": None}


def plain_rows():
    """The fields that hold one value or a list: ``(class, field, form, value, REFUSED or the
    value that was meant)``."""
    task, rest_ = analysis.TaskSettings, analysis.RestSettings
    ones = {task: dict(p=0.01, correction="none", cluster_alpha=0.1, min_cluster=5, n_sim=50,
                       seed=3, ar1=True, motion_columns=6, global_signal=True, average=False,
                       pre=4.0, post=10.0, unit="zscore", two_sided=False, averaged=True,
                       connectivity=6),
            rest_: dict(fisher=False, matrix="partial", alff=False, falff=False, reho=False,
                        reho_neighbors=7, reho_smooth_mm=0.5, seed=3, surrogates=10, both=False),
            analysis.QualitySettings: dict(saturation_bits=12, tr_limit=0.02)}
    may_be_none = {"min_cluster", "motion_columns", "pre", "post", "reho_smooth_mm",
                   "saturation_bits"}
    for cls, values in ones.items():
        for name, good in values.items():
            for form, value in one_forms(good).items():
                meant = REFUSED
                if form == "None" and name in may_be_none:
                    meant = None
                if form == "text" and isinstance(good, str):
                    meant = good
                yield cls, name, form, value, meant
    pair = {"too few": ("a",), "no value": (), "text inside": ("a", "b")}
    lists = {(task, "derivatives"): (["time", "dispersion"],
                                     {"too few": ("time",), "no value": (),
                                      "text inside": ("time", "dispersion")}),
             (rest_, "seeds"): (["a", "b"], pair),
             (rest_, "band"): ([0.01, 0.1], {"None": None}),
             (rest_, "connected"): (["a", "b"], {"None": None, "text inside": ("a", "b")}),
             (rest_, "unconnected"): (["a", "b"], {
                 "too few": ("a",), "text inside": ("a", "b"), "None": None, "text": ("a,b",),
                 "too many": ("a", "b", "b")})}
    for (cls, name), (good, meant) in lists.items():
        for form, value in list_forms(good).items():
            yield cls, name, form, value, meant.get(form, REFUSED)


def seed_rows():
    """Seeds given as masks: as an array and as ``as_dict`` writes them."""
    where = np.zeros((2, 2, 2), dtype=bool)
    where[0, 0, 1] = True
    for form, value in array_forms(where).items():
        # a mask of another size is judged with the scan; None is the region of that name
        if form not in ("too many", "too few", "None"):
            yield "mask, " + form, {"m": value}
    saved = {"name": "m", "shape": [2, 2, 2], "voxels": [1, 2]}
    for key in ("shape", "voxels"):
        for form, value in list_forms(saved[key]).items():
            if (key, form) not in (("voxels", "too few"), ("voxels", "too many")):
                yield "%s, %s" % (key, form), [dict(saved, **{key: value})]
    yield "a shape below 0", [dict(saved, shape=[-2, -2, 2])]
    yield "one key more", [dict(saved, radius=2)]
    yield "one key less", [{"name": "m", "shape": [2, 2, 2]}]
    yield "two names", {"other": saved}


def contrast_rows():
    for form, value in list_forms([1.0, -1.0]).items():
        meant = {"too many": {"c": [1.0, -1.0, -1.0]}, "too few": {"c": [1.0]},
                 "text": {"c": "1.0,-1.0"}}.get(form, REFUSED)  # judged with the conditions
        yield "weights, " + form, {"c": value}, meant
    for form, value in one_forms(2.0).items():
        yield "weight, " + form, {"c": {"a": value}}, REFUSED
    for form, value in (("a list", ["a - b"]), ("an expression", "a - b"), ("nothing", {}),
                        ("a generator", (v for v in ["a"])), ("a number", 1.0)):
        yield form, value, REFUSED
    yield "None", None, None


def response_rows():
    def filled(**model):
        return analysis.TaskSettings(response=model).response

    for form, value in curve_forms().items():
        yield "curve, " + form, {"name": "curve", "curve": value}, REFUSED
        yield "curve in params, " + form, {"name": "curve", "params": {"curve": value}}, REFUSED
        yield "curve of a spec, " + form, hrf.HRFSpec("curve", {}, 2.0, curve=value), REFUSED
        yield "curve of one condition, " + form, {"a": {"name": "curve", "curve": value}}, REFUSED
    whole = filled(name="curve", curve=CURVE)
    for form, value in (("tuples", tuple(map(tuple, CURVE))), ("an array", np.array(CURVE)),
                        ("arrays", [np.array(v) for v in CURVE]), ("text", "0 0\n1 1\n2 0")):
        yield "curve, " + form, {"name": "curve", "curve": value}, whole
    five, plain = filled(name="gamma", params={"delay": 5.0}), filled(name="gamma")
    for form, value in one_forms(5.0).items():
        yield "delay, " + form, {"name": "gamma", "params": {"delay": value}}, \
            five if form == "text" else REFUSED
    for form, value in (("a list of texts", ["delay=5"]), ("text", "delay=5"),
                        ("a number", 5.0), ("zero", 0), ("False", False), ("nested", [["delay=5"]]),
                        ("a list of numbers", [5.0]), ("twice", "delay=4,delay=5"),
                        ("no value", "delay"), ("a generator", (v for v in ["delay=5"])),
                        ("None", None), ("pairs", [("delay", 5.0)])):
        yield "params, " + form, {"name": "gamma", "params": value}, \
            {"a list of texts": five, "text": five, "None": plain}.get(form, REFUSED)
    for key, good in (("oversampling", 20), ("length", 30.0)):
        meant = {"text": filled(name="gamma", params={key: good}), "None": plain}
        for form, value in one_forms(good).items():
            yield "%s, %s" % (key, form), {"name": "gamma", "params": {key: value}}, \
                meant.get(form, REFUSED)
    for form, value in (("2.7", {"oversampling": 2.7}), ("2.7 as text", "oversampling=2.7")):
        yield "oversampling, " + form, {"name": "gamma", "params": value}, REFUSED
    for key, name, good in (("scaling", "gamma", "peak"), ("formula", "formula", "exp(-t)")):
        meant = {"text": filled(name=name, **{key: good})}
        if key == "scaling":
            meant["None"] = plain
        for form, value in dict(one_forms(good), empty="", zero=0, no=False).items():
            wanted = meant.get(form, REFUSED)
            yield "%s, %s" % (key, form), {"name": name, key: value}, wanted
            yield "%s in params, %s" % (key, form), {"name": name, "params": {key: value}}, wanted
        yield key + " twice", {"name": name, key: good, "params": {key: good}}, REFUSED
    for form, value in one_forms("gamma").items():  # {"x": "gamma"}: that of a condition x
        yield form, value, {"text": plain,
                            "a mapping": {"conditions": {"x": plain}}}.get(form, REFUSED)


def settings_rows():
    yield from plain_rows()
    for form, value in seed_rows():
        yield analysis.RestSettings, "seeds", form, value, REFUSED
    yield analysis.RestSettings, "seeds", "a region in a mapping", {"m": None}, ("m",)
    for form, value, meant in contrast_rows():
        yield analysis.TaskSettings, "contrasts", form, value, meant
    for form, value, meant in response_rows():
        yield analysis.TaskSettings, "response", form, value, meant


def named_refusal(name, exc):
    return re.match(r"%s\b.*: got .*allowed: " % name, str(exc), re.DOTALL)


def test_settings_in_every_wrong_form():
    wrong = []
    for cls, name, form, value, meant in settings_rows():
        what = "%s.%s, %s" % (cls.__name__, name, form)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = getattr(cls(**{name: value}), name)
        except ValueError as exc:
            if meant is not REFUSED or not named_refusal(name, exc):
                wrong.append("%s: refused: %s" % (what, exc))
        except Exception as exc:
            wrong.append("%s: %s: %s" % (what, type(exc).__name__, exc))
        else:
            if meant is REFUSED or got != meant:
                wrong.append("%s: taken as %r" % (what, got))
    assert not wrong, "%d\n%s" % (len(wrong), "\n".join(wrong))


def small_quality_scan():
    raw = np.random.default_rng(31).normal(1000.0, 3.0, SMALL + (12,))
    labels = np.zeros(SMALL, dtype=np.int16)
    labels[:3], labels[3:] = 1, 2
    return raw, np.ones(SMALL, dtype=bool), labels, made_motion(12, 6)


def quality_rows():
    """``(argument, form, value, True when it is what was meant)`` of a quality check before
    the preprocessing."""
    raw, mask, labels, params = small_quality_scan()
    arrays = {"raw": raw, "affine": AFFINE, "mask": mask, "labels": labels,
              "template_mask": mask, "motion_params": params}
    for name, good in arrays.items():
        for form, value in array_forms(good).items():
            if name == "raw" and form in ("too many", "too few"):
                continue  # a scan of another size, which the mask does not fit
            yield name, form, value, \
                form == "None" and name in ("labels", "template_mask", "motion_params")
    for name, good in (("mode", "task"), ("tr", 2.0), ("leave_out", 1)):
        for form, value in one_forms(good).items():
            yield name, form, value, (name, form) in (("mode", "text"), ("leave_out", "None"))
    for form, value in list(one_forms(1.0).items()) + [
            ("a label of text", {"1": "S1_L"}), ("a name in a list", {1: ["S1_L"]}),
            ("pairs", [(1, "S1_L")]), ("no name", {1: None}), ("nested", {1: {1: "S1_L"}})]:
        yield "table", form, value, form == "None"
    for name in ("settings", "task_settings"):
        for form, value in one_forms(1.0).items():
            yield name, form, value, form == "None"
        yield name, "a mapping of settings", {"seed": 1}, False
    for name in ("header", "protocol"):
        for form, value in one_forms(1.0).items():  # a key that is not compared is no fault
            yield name, form, value, form in ("None", "a mapping")
        for key, good in (("tr", 2.0), ("volumes", 12), ("slices", 3), ("scan_time", 24.0)):
            for form, value in one_forms(good).items():
                yield name, "%s, %s" % (key, form), {"tr": 2.0, key: value}, form == "None"
        for key, good in (("matrix", [6, 6]), ("voxel_size", [0.3, 0.3, 0.3])):
            for form, value in list_forms(good).items():
                yield name, "%s, %s" % (key, form), {"tr": 2.0, key: value}, form == "None"
            yield name, key + ", an array", {key: np.array(good)}, True
    event = {"onset": 4.0, "duration": 2.0, "trial_type": "a"}
    for form, value in list_forms([event]).items():
        yield "events", form, value, \
            form in ("too many", "too few", "no value", "a generator", "None")
    yield "events", "one event", event, False
    for key in event:
        for form, value in one_forms(event[key]).items():
            yield "events", "%s, %s" % (key, form), [dict(event, **{key: value})], \
                (key, form) in (("duration", "None"), ("trial_type", "text"))
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings("task", 2.0, motion=False),
                              mask=mask, motion_params=params)
    for name, good in (("result", result), ("progress", lambda text, fraction: None),
                       ("cancel", threading.Event())):
        for form, value in one_forms(good).items():
            yield name, form, value, form == "None"
        yield name, "a flag", False, False
        yield name, "a number", 0, False
    yield "result", "the class", steps.PreprocessResult, False
    yield "cancel", "the class", threading.Event, False


def judge_quality(rows, result):
    raw, mask, labels, params = small_quality_scan()
    out = []
    for name, form, value, fine in rows:
        given = dict(mode="task", raw=raw, result=result, affine=AFFINE, mask=mask, labels=labels,
                     table={1: "S1_L", 2: "S1_R"}, template_mask=mask, header={"tr": 2.0},
                     protocol={"tr": 2.0}, events=[{"onset": 4.0, "duration": 2.0}])
        if result is None:
            given.update(tr=2.0, motion_params=params, leave_out=0)
        given[name] = value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _found, refusal, seen = outcome(
                    lambda p, given=given: analysis.run_quality(**dict({"progress": p}, **given)))
            except Exception as exc:
                out.append("%s, %s: %s: %s" % (name, form, type(exc).__name__, exc))
                continue
        if refusal is None:
            if not fine:
                out.append("%s, %s: taken" % (name, form))
        elif fine or seen or not named_refusal(name, refusal):
            out.append("%s, %s: refused%s: %s" % (name, form, " after progress" if seen else "",
                                                  refusal))
    return out


def test_the_quality_call_in_every_wrong_form():
    wrong = judge_quality(quality_rows(), None)
    raw, mask, _labels, params = small_quality_scan()
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings("task", 2.0, motion=False),
                              mask=mask, motion_params=params)
    rows = [("tr", form, value) for form, value in one_forms(2.0).items()]
    rows += [("leave_out", form, value) for form, value in one_forms(0).items()]
    rows += [("leave_out", "a flag", False)]
    rows += [("motion_params", form, value) for form, value in array_forms(params).items()]
    rows += [("raw", form, value) for form, value in array_forms(raw).items()]
    wrong += ["with a result: " + text for text in judge_quality(
        [row + (row[1] == "None" and row[0] != "raw",) for row in rows], result)]
    assert not wrong, "%d\n%s" % (len(wrong), "\n".join(wrong))


# -- J3, J5: names of blanks and shapes that do not fit together ----------------------------

@pytest.mark.parametrize("blank", ["", " ", "\t"])
def test_a_name_of_blanks_is_refused(blank):
    for name, value in (("response", {blank: "spm"}), ("contrasts", {blank: "a"})):
        with pytest.raises(ValueError, match="^%s: got .*allowed: " % name):
            analysis.TaskSettings(**{name: value})
    for name, value in (("seeds", [blank]), ("seeds", {blank: None}), ("connected", ("a", blank)),
                        ("unconnected", blank), ("unconnected", ["a", blank])):
        with pytest.raises(ValueError, match="^%s: got .*allowed: " % name):
            analysis.RestSettings(**{name: value})


@pytest.mark.parametrize("cls, names", [
    (analysis.TaskSettings, ("p", "cluster_alpha", "min_cluster", "n_sim", "seed", "motion_columns",
                             "pre", "post")),
    (analysis.RestSettings, ("reho_neighbors", "reho_smooth_mm", "seed", "surrogates")),
])
def test_a_setting_that_is_no_plain_finite_number_is_refused(cls, names):
    for name in names:
        for value in (float("nan"), float("inf"), -float("inf"), True, 1 + 0j, b"1", 10 ** 400):
            with pytest.raises(ValueError, match="^%s: got .*allowed: " % name):
                cls(**{name: value})


@pytest.mark.parametrize("name, cut", [
    ("series", lambda a: a[..., 1:]), ("series", lambda a: a[1:]), ("series", lambda a: a[0]),
    ("censor", lambda a: a[1:]), ("censor", lambda a: a.astype(int)),
    ("motion", lambda a: a[1:]), ("motion", lambda a: a[:, :5]),
    ("cleaned", lambda a: a[..., 1:]), ("unsmoothed", lambda a: a[1:]),
])
def test_a_result_whose_parts_do_not_fit_is_refused(task_data, name, cut):
    whole = dataclasses.replace(task_data, unsmoothed=task_data.series)
    wrong = dataclasses.replace(whole, **{name: cut(getattr(whole, name))})
    seen = []
    with pytest.raises(ValueError, match="^result: got .*shape.*allowed: "):
        analysis.run_task(wrong, AFFINE, made_mask(), analysis.TaskSettings(), EVENTS,
                          progress=lambda text, fraction: seen.append(text))
    assert not seen


@pytest.mark.parametrize("flag", [True, False, np.True_, np.array(True)])
def test_a_flag_among_whole_numbers_is_refused(task, rest_data, flag):
    for key, value in (("voxels", [flag, 2]), ("voxels", (2, flag)), ("shape", [flag, 2, 2])):
        seed = dict({"name": "m", "shape": [2, 2, 2], "voxels": [1, 2]}, **{key: value})
        for seeds in ([seed], {"m": seed}):
            with pytest.raises(ValueError, match="^seeds: got .*allowed: .*whole numbers"):
                analysis.RestSettings(seeds=seeds)
    for where in ([flag, 4, 2], (4, 4, flag)):
        for function, args in ((analysis.event_curves, (task,)), (analysis.fit_curve, (task,)),
                               (analysis.seed_map, (rest_data, AFFINE, made_mask()))):
            with pytest.raises(ValueError, match="^where: got .*allowed: "):
                function(*args, where)


@pytest.mark.parametrize("key, value, shown", [
    ("shape", [True, 2, 2], "[True, 2, 2]"), ("shape", [2, 2.5, 2], "[2, 2.5, 2]"),
    ("shape", [2, 2], "[2, 2]"), ("shape", [2, 2, 2, 2], "[2, 2, 2, 2]"),
    ("shape", [2, 0, 2], "[2, 0, 2]"),
    ("voxels", [True, 2], "[True, 2]"), ("voxels", [1, 2.5], "[1, 2.5]"), ("voxels", [], "[]"),
    ("voxels", [1, 8], "[1, 8]"), ("voxels", [-1, 2], "[-1, 2]"),
    ("voxels", list(range(1000)), str(list(range(1000)))[:60] + "..."),
])
def test_a_wrong_part_of_a_seed_is_named_with_its_value(key, value, shown):
    allowed = {"shape": "three whole numbers of 1 or more",
               "voxels": "one or more whole numbers from 0 to 7 (the size of the shape less 1)"}
    seed = dict({"name": "m", "shape": [2, 2, 2], "voxels": [0, 7]}, **{key: value})
    for seeds in ([seed], {"m": seed}):
        with pytest.raises(ValueError) as error:
            analysis.RestSettings(seeds=seeds)
        assert str(error.value) == "seeds: got %s %s for the seed 'm', allowed: %s" % (
            key, shown, allowed[key])


@pytest.mark.parametrize("name", ["mask", "labels"])
@pytest.mark.parametrize("cut", [lambda a: a[1:], lambda a: a[..., 1:], lambda a: a[0],
                                 lambda a: a[..., None]])
def test_a_mask_or_labels_beside_a_result_that_do_not_fit_are_refused(task_data, rest_data, name,
                                                                      cut):
    given = {"mask": made_mask(), "labels": made_labels()}
    given[name] = cut(given[name])
    mask, more = given["mask"], {"labels": given["labels"], "table": NAMES}
    for call in (
            lambda: analysis.run_task(task_data, AFFINE, mask, analysis.TaskSettings(), EVENTS,
                                      **more),
            lambda: analysis.run_rest(rest_data, AFFINE, mask, analysis.RestSettings(), **more),
            lambda: analysis.seed_map(rest_data, AFFINE, mask, 1, **more),
            lambda: analysis.run_quality("task", task_scan()[0], task_data, AFFINE, mask, **more)):
        with pytest.raises(ValueError, match="^%s: got .*allowed: " % name):
            call()


@pytest.mark.parametrize("name, cut", [
    ("mask", lambda a: a[1:]), ("mask", lambda a: a[0]), ("mask", lambda a: a.astype(int)),
    ("mask", lambda a: None), ("keep", lambda a: a[1:]), ("keep", lambda a: a[None]),
    ("keep", lambda a: a.astype(int)), ("keep", lambda a: None),
    ("labels", lambda a: a[1:]), ("labels", lambda a: a[..., 1:]), ("labels", lambda a: a[0]),
    ("X", lambda a: a[1:]), ("X", lambda a: a[:, 1:]), ("time", lambda a: a[1:]),
])
def test_a_task_result_whose_parts_do_not_fit_is_refused(task, name, cut):
    if name in ("X", "time"):
        wrong = dataclasses.replace(task, model=dataclasses.replace(
            task.model, **{name: cut(getattr(task.model, name))}))
    else:
        wrong = dataclasses.replace(task, **{name: cut(getattr(task, name))})
    seen = []

    def refused(function, *args, **kwargs):
        with pytest.raises(ValueError, match="^task_result: got .*shape.*allowed: "):
            function(wrong, *args, progress=lambda text, fraction: seen.append(text), **kwargs)

    for where in (1, (4, 4, 2)):
        refused(analysis.event_curves, where)
        refused(analysis.fit_curve, where)
    if name in ("mask", "labels"):  # new clusters use neither the volumes nor the model
        refused(analysis.rethreshold, p=0.01, correction="none")
    assert not seen


def test_new_clusters_of_a_map_that_does_not_fit_are_refused(task):
    maps = dict(task.maps, a=dict(task.maps["a"], z=task.maps["a"]["z"][1:]))
    with pytest.raises(ValueError, match="^task_result: got .*map z of 'a' of shape.*allowed: "):
        analysis.rethreshold(dataclasses.replace(task, maps=maps), p=0.01, correction="none")


def test_curves_of_a_series_that_does_not_fit_are_refused(task):
    for series in (task.series[..., 1:], task.series[1:], None):
        wrong = dataclasses.replace(task, series=series)
        for function in (analysis.event_curves, analysis.fit_curve):
            with pytest.raises(ValueError, match="^task_result: got .*shape.*allowed: "):
                function(wrong, (4, 4, 2))


@pytest.mark.parametrize("name", ["header", "protocol"])
def test_a_header_value_that_is_no_finite_number_is_refused(name):
    raw, mask, _labels, _params = small_quality_scan()
    for value in (float("nan"), float("inf"), "abc"):
        given = dict({"header": {"tr": 2.0}, "protocol": {"tr": 2.0}}, **{name: {"tr": value}})
        with pytest.raises(ValueError, match=r"^%s\['tr'\]: got .*allowed: " % name):
            analysis.run_quality("rest", raw, None, AFFINE, mask, tr=2.0, **given)


# -- A64: the average shows no rise before the event ---------------------------------------

@pytest.mark.parametrize("tr, pre", [(0.8, 5.6), (1.0, 5.0), (1.5, 6.0), (2.0, 6.0), (3.0, 6.0)])
def test_the_average_is_flat_before_a_step_at_the_onset(tr, pre):
    n, first, length = 200, (30, 80, 130), 10  # volumes
    series = np.full(SMALL + (n,), 1000.0)
    for at in first:
        series[..., at:at + length] = 1020.0
    mask = np.ones(SMALL, dtype=bool)
    result = steps.preprocess(series, AFFINE, steps.PreprocessSettings(
        "task", tr, motion=False, smooth_mm=0.0, spikes=False), mask=mask)
    events = [{"onset": at * tr, "duration": length * tr, "trial_type": "a"} for at in first]
    # the model of the step itself, so that the linear drift fitted beside it takes nothing
    found = analysis.run_task(result, AFFINE, mask, analysis.TaskSettings(
        response="boxcar", min_cluster=1), events)
    curves = analysis.event_curves(found, SPOT)
    assert curves.conditions["a"]["used"] == 3
    before = curves.time < -1e-9
    assert before.sum() == round(pre / tr) and abs(curves.time[0] + pre - tr / 2) < 1e-9
    image = np.asarray(found.average.conditions["a"].mean)[SPOT]
    for mean in (curves.conditions["a"]["mean"], image):
        assert np.abs(mean[before]).max() < 1e-6
        assert abs(mean[np.flatnonzero(~before)[0]] - 2.0) < 1e-6  # the onset volume itself
    assert abs(found.settings.pre - pre) < 1e-9
    assert found.record["settings"]["pre"] == curves.record["settings"]["pre"] == found.settings.pre


def test_a_pre_that_is_given_stays():
    raw, mask, _labels, _params = small_quality_scan()
    events = [{"onset": 8.0, "duration": 2.0, "trial_type": "a"}]
    for given, used in ((None, 6.0), (5.0, 5.0), (3.0, 3.0)):
        for rows in (events, None):  # the default needs no events
            found = analysis.run_quality("task", raw, None, AFFINE, mask, tr=2.0, events=rows,
                                         task_settings=analysis.TaskSettings(pre=given))
            assert found.record["task_settings"]["pre"] == used
    assert analysis.TaskSettings().as_dict()["pre"] is None


# -- N2: the design holds the drift of the preprocessing, for every filter kind -------------

EDGES = {"none": {}, "low": {"high": 0.2}, "high": {"low": LOW}, "band": {"low": LOW, "high": 0.2}}
LATE = [{"onset": t, "duration": 10.0, "trial_type": "a"} for t in (200.0, 230.0, 260.0)]


def late_scan(kind, notch, added=0.0):
    """A preprocessed scan with 2 percent on events late in the run, noise and ``added``."""
    noise = np.random.default_rng(1).normal(0.0, 1.0, SMALL + (N,))
    made = np.convolve(np.isin(np.arange(N) * TR, [e["onset"] + s for e in LATE
                                                   for s in (0.0, 2.0, 4.0, 6.0, 8.0)]),
                       [0.0, 0.1, 0.3, 0.3, 0.2, 0.1])[:N]
    return steps.preprocess(1000.0 + noise + 20.0 * made + added, AFFINE, steps.PreprocessSettings(
        "task", TR, motion=False, smooth_mm=0.0, spikes=False, filter_kind=kind, notch=notch,
        **EDGES[kind]), mask=np.ones(SMALL, dtype=bool))


def late_fit(result):
    """``(effect, t)`` of the design that the preprocessing of ``result`` gives. A task refuses a
    low-pass and a band-pass, so the plan of the events is made without a filter for them."""
    mask, settings = np.ones(SMALL, dtype=bool), analysis.TaskSettings(min_cluster=1, average=False)
    if result.record["settings"]["filter_kind"] in ("none", "high"):
        maps = analysis.run_task(result, AFFINE, mask, settings, LATE).maps["a"]
        return maps["effect"], maps["t"]
    with pytest.raises(ValueError, match="^filter_kind"):
        analysis.run_task(result, AFFINE, mask, settings, LATE)
    plan = analysis._task_plan(analysis._base(late_scan("none", ()), AFFINE, mask), settings, LATE)
    X, names = analysis._design(analysis._base(result, AFFINE, mask), plan, None, None)[:2]
    fit = glm.fit_glm_4d(result.series, mask, X, names=names)
    c = (np.arange(X.shape[1]) == 0).astype(float)
    return glm.percent_effect(fit, c, mask)["effect"], glm.contrast_maps(fit, mask, c)["t"]


def off(found, truth):
    return max(np.abs(a / b - 1.0).max() for a, b in zip(found, truth))


@pytest.mark.parametrize("notch", [(), ((0.1, 0.02),)])
@pytest.mark.parametrize("kind", sorted(EDGES))
def test_a_slow_signal_does_not_change_a_late_effect(kind, notch):
    truth = late_fit(late_scan(kind, notch))
    ramp = np.linspace(-1.0, 1.0, N)
    if kind in ("none", "low"):  # the linear column holds a ramp of any size
        assert off(late_fit(late_scan(kind, notch, 10.0 * ramp)), truth) < 1e-6
        return
    # a high-pass holds every slow cosine of the run up to its edge ...
    for k in range(1, cosines_below(N) + 1):
        wave = np.cos(np.pi * (np.arange(N) + 0.5) * k / N)
        assert off(late_fit(late_scan(kind, notch, 10.0 * wave)), truth) < 1e-6, k
    # ... and of a ramp just what the preprocessing removes; a ramp of the noise stays below 1 %
    assert off(late_fit(late_scan(kind, notch, ramp)), truth) < 0.01
    base = analysis._base(late_scan(kind, notch), AFFINE, np.ones(SMALL, dtype=bool))
    X = np.column_stack(analysis._drift_columns(base)[1] + [np.ones(N)])
    left = ramp - X @ np.linalg.lstsq(X, ramp, rcond=None)[0]
    model = clean.build_model(N, TR, clean.Filter("high", LOW, notch=notch), drift=None)
    np.testing.assert_allclose(left, clean.clean(ramp[None], model).data[0] - ramp.mean(),
                               atol=1e-9)


# -- N6: no rise before the event, for any window -------------------------------------------

def test_the_average_is_flat_before_a_step_for_any_window():
    rng = np.random.default_rng(6)
    n, shape = 80, (3, 3, 2)
    mask = np.ones(shape, dtype=bool)
    for k in range(200):
        tr, pre = round(float(rng.uniform(0.3, 4.0)), 3), float(rng.uniform(0.01, 12.0))
        post = float(rng.uniform(0.0, 12.0))
        first = np.array([25.0, 52.0]) + (0.0 if k % 2 else rng.uniform(0.1, 0.9, 2))  # volumes
        pre, post = min(pre, 20 * tr), min(post, 20 * tr)
        on = np.zeros(n, dtype=bool)
        for at in first:
            on |= (np.arange(n) + 0.5 >= at) & (np.arange(n) + 0.5 < at + 8)
        result = steps.preprocess(np.where(on, 1020.0, 1000.0) * np.ones(shape + (1,)), AFFINE,
                                  steps.PreprocessSettings("task", tr, motion=False, smooth_mm=0.0,
                                                           spikes=False), mask=mask)
        events = [{"onset": at * tr, "duration": 8 * tr, "trial_type": "a"} for at in first]
        found = analysis.run_task(result, AFFINE, mask, analysis.TaskSettings(
            response="boxcar", min_cluster=1, pre=pre, post=post), events)
        curves = analysis.event_curves(found, (1, 1, 1))
        said = "TR %r, pre %r, post %r, onsets at volumes %r" % (tr, pre, post, first)
        before = np.flatnonzero(curves.time < 0)
        assert before.size == max(int(pre / tr + 0.5), 1), said  # middles of volumes
        # after the start and not after the middle of its volume: the last point before the event
        # needs that volume and has no value; where it is the only one there is no baseline
        a, lost = curves.conditions["a"], int(((first % 1 > 0) & (first % 1 <= 0.5)).sum())
        reasons = [r["reason"] for r in a["left_out"]]
        assert reasons == ["no_baseline"] * (lost if before.size == 1 else 0), said
        assert a["used"] == 2 - len(reasons) and a["n"][before[-1]] == 2 - lost, said
        if found.average is None:
            assert not a["used"], said
            continue
        image = np.asarray(found.average.conditions["a"].mean)[1, 1, 1]
        for mean in (a["mean"], image):
            assert np.isnan(mean[before[-1]]) == (lost == 2), said
            assert np.nanmax(np.abs(mean[before])) < 1e-6, said
        assert found.record["modules"]["peri_event"]["settings"]["times_s"] == curves.time.tolist()


# -- N2: a cosine exactly at the edge is kept by the preprocessing and is no column ---------

def edge_scan(n, tr, low, notch=()):
    raw = 1000.0 + np.random.default_rng(n).normal(0.0, 1.0, (2, 2, 2, n))
    mask = np.ones((2, 2, 2), dtype=bool)
    return steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        "task", tr, motion=False, smooth_mm=0.0, spikes=False, filter_kind="high", low=low,
        notch=notch), mask=mask), mask


def test_the_design_and_the_preprocessing_take_the_same_cosines():
    rng = np.random.default_rng(8)
    for i in range(200):
        n = int(rng.integers(40, 300))
        tr = float(rng.choice([0.7, 1.1, 2.0, rng.uniform(0.3, 4.0)]))
        k, step = int(rng.integers(1, 15)), 1 / (2 * n * tr)
        # every second edge is the frequency of cosine k itself, the others lie above it
        low = k * step if i % 2 else (k + float(rng.uniform(0.01, 0.99))) * step
        notch = ((12 * step, 8 * step),) if i % 4 > 1 else ()  # cosines 8 to 16
        result, mask = edge_scan(n, tr, low, notch)
        said = "n %d, TR %r, edge %r, notch %r" % (n, tr, low, notch)
        columns = analysis._drift_columns(analysis._base(result, AFFINE, mask))[1]
        every = np.cos(np.pi * np.outer(np.arange(1, n), np.arange(n) + 0.5) / n)
        held = []
        for column in columns:  # each column is one cosine of the run
            weight = np.abs(every @ column) / np.linalg.norm(column) / np.sqrt(n / 2.0)
            held.append(int(np.argmax(weight)) + 1)
            assert abs(weight.max() - 1.0) < 1e-9, said
        gone = np.flatnonzero(clean.Filter("high", low, notch=notch).removed(tr, n)).tolist()
        below = set(range(1, k if i % 2 else k + 1))
        assert held == gone == sorted(below | (set(range(8, 17)) if notch else set())), said


def test_the_cosine_at_the_usual_edge_is_no_column():
    result, mask = edge_scan(160, 2.0, 1.0 / 128.0)  # the edge is cosine 5
    events = [{"onset": t, "duration": 10.0, "trial_type": "a"} for t in (20.0, 90.0, 200.0)]
    model = analysis.task_model(result, analysis.TaskSettings(), events, AFFINE, mask)
    assert [m for m in model.names if m.startswith("drift")] == ["drift1", "drift2", "drift3",
                                                                 "drift4"]
    assert model.record["modules"]["design"]["drift_columns"] == 4


# -- N1, N6: the boxcar follows the times of the volumes ------------------------------------

def test_a_boxcar_beside_a_volume_is_that_of_the_hand_calculation():
    rng = np.random.default_rng(9)
    n, length, shape = 80, 8, (2, 2, 2)
    mask = np.ones(shape, dtype=bool)
    for i in range(200):
        tr, left_out = round(float(rng.uniform(0.3, 4.0)), 3), int(rng.choice([0, 3]))
        volumes = rng.integers([20, 45], [30, 55])
        # where the onset lies from the time of its volume, its middle, in TR: beside it (both sides,
        # 3 ms or more), on it, anywhere
        near = max(0.001, 0.003 / tr)
        offsets = [rng.choice([-1, 1], 2) * 10.0 ** rng.uniform(np.log10(near), -1, 2),
                   rng.choice([-1, 1], 2) * near, np.zeros(2), rng.uniform(0.01, 0.99, 2)][i % 4]
        hand = np.zeros(n)
        for volume, offset in zip(volumes, offsets):
            first = volume + (1 if offset > 0 else 0)  # the first volume at or after the onset
            hand[first:first + length] = 1.0
        series = np.concatenate([np.zeros(left_out), hand]) * 20.0 + 1000.0
        result = steps.preprocess(series * np.ones(shape + (1,)), AFFINE, steps.PreprocessSettings(
            "task", tr, leave_out=left_out, motion=False, smooth_mm=0.0, spikes=False), mask=mask)
        events = [{"onset": float((left_out + v + 0.5 + o) * tr), "duration": length * tr,
                   "trial_type": "a"} for v, o in zip(volumes, offsets)]
        found = analysis.run_task(result, AFFINE, mask, analysis.TaskSettings(
            response="boxcar", min_cluster=1, pre=4 * tr, post=12 * tr), events)
        said = "TR %r, left out %d, onsets at volumes %r + %r" % (tr, left_out, volumes, offsets)
        np.testing.assert_array_equal(found.model.regressors["a"], hand, err_msg=said)
        curves = analysis.event_curves(found, (1, 1, 1))
        before = np.flatnonzero(curves.time < 0)
        assert before.size > 1 and curves.conditions["a"]["used"] == 2, said
        # the last point before an onset in the first half of its volume, or at its middle, has no
        # value: it needs that volume
        lost = int(((offsets % 1 == 0) | (offsets % 1 > 0.5)).sum())
        assert curves.conditions["a"]["n"][before[-1]] == 2 - lost, said
        for mean in (curves.conditions["a"]["mean"],
                     np.asarray(found.average.conditions["a"].mean)[1, 1, 1]):
            assert np.isnan(mean[before[-1]]) == (lost == 2), said
            assert np.nanmax(np.abs(mean[before])) < 1e-6, said
        # the same onsets with duration 0: the volume that the onset falls in
        model = analysis.task_model(result, analysis.TaskSettings(response="boxcar"),
                                    [dict(e, duration=0.0) for e in events], AFFINE, mask)
        hand = np.isin(np.arange(n), [v + int(o >= 0.5) for v, o in zip(volumes, offsets)])
        np.testing.assert_array_equal(model.regressors["a"], hand.astype(float), err_msg=said)


# -- an event and a volume meet by the number of the first volume ----------------------------

def test_events_and_volumes_meet_by_the_count_of_volumes():
    """Every time is made from the number of a volume and a side of it, so the volumes are counted
    by hand in whole numbers; onset and duration are written to the millisecond. After 300 cases
    from volume to volume come 300 each with a duration of 1 ms, 0.1 s and 0.5 s."""
    rng = np.random.default_rng(10)
    n, seen = 40, dict.fromkeys(("cut", "over", "late", "last", "instant", "short instant",
                                 "volume to volume", "fir", "empty bin", "outside", "whole"), 0)

    def written(volume, side, ms):
        """(ms from the first volume of the scan, first volume at or after, last at or before)"""
        exact = volume * ms
        if side == "on":
            return round(exact), volume, volume
        if side == "before":
            return math.floor(exact - 3), volume, volume - 1
        beside = 3 if side == "after" else rng.uniform(3, float(ms) - 4)
        return math.ceil(exact + Fraction(beside)), volume + 1, volume

    def counted(first, at, end):
        """(why the event is dropped, the volumes that a boxcar holds)"""
        if at >= n:
            return "starts at or after the end of the run", []
        first, end = min(first, n), min(end, n)
        if first == end:  # it holds no volume, whatever its duration: the one it begins in
            return (None, [at]) if at >= 0 else ("over before the first kept volume", [])
        held = list(range(max(first, 0), end))
        return (None if end > 0 else "over before the first kept volume"), held

    for i in range(1200):
        short = (None, 1, 100, 500)[i // 300]
        exact = [Fraction(2), Fraction(1.5910009069463404), Fraction(0.5910009069463404),
                 Fraction(5905, 10000), Fraction(15905, 10000), Fraction(3, 2), Fraction(1, 3)][i % 7]
        tr, ms, left_out = float(exact), exact * 1000, int(rng.integers(0, 6))
        j = int(rng.integers(1, left_out + n + 2) if i % 3 else rng.integers(1, left_out + 3))
        k = j + int(rng.integers(0, 9))
        sides = ["on", "on", "before", "after", "anywhere"]
        side, side_of_end = (sides[int(rng.integers(0, 5))] for _ in range(2))
        onset, first, at = written(j, side, ms)
        stop, end, _at = written(k, side_of_end, ms)
        if side == side_of_end == "on":
            stop = onset + round((k - j) * ms)
        if stop <= onset or i % 6 == 0:
            stop, end = onset, first
        ends = {end}
        if short:  # an end between 1 and 3 ms after a volume may count as on it or as after it
            stop = onset + short
            ends = {math.ceil((stop - beside) / ms) for beside in (1, 3)}
        event = {"onset": onset / 1000, "duration": (stop - onset) / 1000, "trial_type": "a"}
        said = "case %d: TR %r, left out %d, %r" % (i, tr, left_out, event)
        # the volumes from here on without those left out
        first, at = first - left_out, at - left_out
        found = [counted(first, at, end - left_out) for end in ends]
        if found[0] != found[-1]:
            continue  # not judged
        reason, held = found[0]
        if at >= n:
            seen["late"] += 1
        elif at < 0:
            seen["over" if reason else "cut"] += 1
            first = at = 0
        used, dropped = analysis._shift([event], SimpleNamespace(tr=tr, leave_out=left_out), n)
        assert [d["reason"] for d in dropped] == ([reason] if reason else []), said
        value = qtask.stimulus_timing([event], tr, n, left_out=left_out).value
        assert (value["kept"], value["dropped"]) == (int(not reason), int(bool(reason))), said
        assert [d["why"] for d in value["dropped_events"]] == ([reason] if reason else []), said
        if reason:
            assert not used, said
            continue
        seen["instant"] += stop == onset
        seen["short instant"] += stop > onset and held == [at] and at < first
        seen["last"] += first == n < max(ends) - left_out  # it lasts beyond the end of the run
        seen["volume to volume"] += side == side_of_end == "on" and stop > onset and not short
        time = timing.time_axis(left_out + n, tr, left_out)
        X, _names = glm.design_matrix(time, used, hrf_model="none", drift_cutoff=0, tr=tr)
        assert np.flatnonzero(X[:, 0]).tolist() == held, said
        # FIR, 5 bins of one TR: one volume each, from the first one at or after the onset
        fir = hrf.make("fir", {"length": 5 * tr})
        if first + 4 < n:
            X, _names = glm.design_matrix(time, used, hrf_model=fir, drift_cutoff=0, tr=tr)
            assert [np.flatnonzero(x).tolist() for x in X.T[:-1]] == [
                [v] for v in range(first, first + 5)], said
            seen["fir"] += 1
        else:
            with pytest.raises(ValueError, match="holds no volume"):
                glm.design_matrix(time, used, hrf_model=fir, drift_cutoff=0, tr=tr)
            seen["empty bin"] += 1
        # the average: 3 volumes before to 4 after; a ramp says which volumes a time is read from
        given = dict(tr=tr, events=used, pre=3 * tr, post=4 * tr)
        if at < 3 or first + 4 > n - 1:
            with pytest.raises(ValueError, match="outside_run=1"):
                epochs.peri_event(np.arange(float(n)), baseline="none", **given)
            seen["outside"] += 1
            continue
        part = 0.0 if at == first else float(onset / ms) - left_out - at
        ramp = epochs.peri_event(np.arange(float(n)), baseline="none", **given)
        np.testing.assert_allclose(ramp.conditions["a"].mean, at + part + np.arange(-3, 5),
                                   rtol=0, atol=1e-9, err_msg=said)
        step = np.where(np.arange(n) >= first, 1020.0, 1000.0)
        mean = np.asarray(epochs.peri_event(step, **given).conditions["a"].mean)
        assert (mean[:3] == 0).all(), said  # nothing of the step before the event
        seen["whole"] += 1
    assert seen.pop("last") >= 3 and min(seen.values()) >= 5, seen


def test_an_event_that_holds_no_volume_marks_the_one_it_begins_in():
    """Short events and events beyond the end, with and without the reference of a slice timing,
    at both ends of the run and with volumes left out. The count by hand is in whole numbers:
    volume v begins at v TR, its time is v TR + reference."""
    rng = np.random.default_rng(11)
    result, mask = edge_scan(12, 2.0, 1.0 / 20.0)
    base = analysis._base(result, AFFINE, mask)
    seen = dict.fromkeys(("nothing left out", "begins left out, kept", "over", "late", "last",
                          "before the frame", "instant", "several", "reference"), 0)
    for i in range(1500):
        tr = [2.0, 1.5910009069463404, 0.5910009069463404, 0.5905, 1.5905, 1.5, 1 / 3][i % 7]
        left_out = int(rng.integers(0, 4))
        reference = [0.0, 0.5, float(rng.uniform(0.02, 0.95))][i % 3] * tr
        ms, moved, n = Fraction(tr) * 1000, Fraction(reference) * 1000, left_out + base.n
        # at an end of the run or anywhere: where a volume begins, at its time or in between
        volume = int([left_out + rng.integers(-1, 2), n - rng.integers(0, 3),
                      rng.integers(-1, n + 1)][int(rng.integers(0, 3))])
        onset = round(volume * ms + [0, moved, Fraction(rng.uniform(0, 1)) * ms][
            int(rng.integers(0, 3))])
        length = [0, 1, 100, 500, round(float(ms) * rng.uniform(1, 5))][i % 5]

        def by_hand(slack):
            """(volumes held, volume it begins in); a time up to ``slack`` ms after one is on it"""
            first, end = (min(max(math.ceil((t - moved - slack) / ms), 0), n)
                          for t in (onset, onset + length))
            begins = math.floor((onset + slack) / ms)
            if first == end:
                first, end = begins, begins + 1
            return [v - left_out for v in range(first, end) if left_out <= v < n], begins

        held, begins = by_hand(1)
        if (held, begins) != by_hand(Fraction(29, 10)):
            continue  # 1 to 3 ms beside a volume: not judged
        event = {"onset": onset / 1000, "duration": length / 1000, "trial_type": "a"}
        said = "case %d: TR %r, left out %d, reference %r, %r" % (i, tr, left_out, reference, event)
        case = dataclasses.replace(base, reference=reference, s=dataclasses.replace(
            base.s, tr=tr, leave_out=left_out, filter_kind="none", low=None))
        plan = analysis._task_plan(case, analysis.TaskSettings(response="boxcar"),
                                   analysis._events([event]))
        X = analysis._design(case, plan, None, None)[0]
        assert np.flatnonzero(X[:, 0]).tolist() == held, said
        why = [] if held else ["starts at or after the end of the run" if begins >= n else
                               "over before the first kept volume"]
        assert [d["reason"] for d in plan.dropped] == why, said
        value = qtask.stimulus_timing([event], tr, base.n, left_out=left_out,
                                      reference=reference).value
        assert [d["why"] for d in value["dropped_events"]] == why, said
        assert value["kept"] == len(plan.used) == bool(held), said
        if not held:
            seen["late" if begins >= n else "over"] += 1
        seen["nothing left out"] += left_out == 0
        seen["begins left out, kept"] += begins < left_out and bool(held)
        seen["last"] += onset > (n - 1) * ms + moved + 3 and begins == n - 1 and length > ms
        seen["before the frame"] += begins >= left_out and onset + length < begins * ms + moved
        seen["instant"] += length == 0
        seen["several"] += len(held) > 1
        seen["reference"] += reference > 0
    assert seen.pop("last") >= 5 and min(seen.values()) >= 20, seen


def test_the_quality_check_counts_events_with_the_reference_of_the_slice_timing():
    raw = np.random.default_rng(41).normal(1000.0, 1.0, (4, 4, 3, 60))
    mask = np.ones(raw.shape[:3], dtype=bool)
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        "task", 2.0, leave_out=2, motion=False, smooth_mm=0.0, filter_kind="none", spikes=False,
        slice_times=(0.0, 0.8, 1.6), slice_axis=2, slice_reference=1.0), mask=mask)
    # the first kept volume begins at 4 s and its time is 5 s
    events = [{"onset": onset, "duration": 1.0, "trial_type": "a"} for onset in (3.5, 40.2)]
    settings = analysis.TaskSettings(response="boxcar")
    model = analysis.task_model(result, settings, events, AFFINE, mask)
    assert np.flatnonzero(model.regressors["a"]).tolist() == [18]
    assert [d["onset"] for d in model.dropped] == [3.5]
    found = items(analysis.run_quality("task", raw, result, AFFINE, mask, events=events,
                                       task_settings=settings))["stimulus_timing"].value
    assert (found["kept"], found["dropped"]) == (1, 1)


@pytest.mark.parametrize("tr", [0.590999, 0.591, 0.591001])  # volume 20 at 11.81998 to 11.82002 s
@pytest.mark.parametrize("reference", [0.0, 0.25])
def test_an_onset_written_to_the_millisecond_is_on_its_volume(tr, reference):
    raw = 1000.0 + np.random.default_rng(3).normal(0.0, 1.0, (2, 2, 2, 83))
    raw[..., 20:] += 1000.0
    settings = steps.PreprocessSettings("task", tr, leave_out=3, motion=False, smooth_mm=0.0,
                                        spikes=False)
    result = steps.preprocess(raw, AFFINE, settings, mask=np.ones((2, 2, 2), dtype=bool))
    base = dataclasses.replace(analysis._base(result, AFFINE, np.ones((2, 2, 2), dtype=bool)), reference=reference)
    events = [{"onset": 11.82 + reference, "duration": 0.591, "trial_type": "a"}]
    for response in ("boxcar", "fir"):
        plan = analysis._task_plan(base, analysis.TaskSettings(response=response),
                                   analysis._events(events))
        X = analysis._design(base, plan, None, None)[0]
        assert np.flatnonzero(X[:, 0]).tolist() == [17], response
    onset = [{"onset": 11.82 - 3 * tr, "trial_type": "a"}]
    found = epochs.peri_event(raw[..., 3:], tr, onset, 2.0, 2.0)
    mean = np.asarray(found.conditions["a"].mean)[0, 0, 0]
    assert np.abs(mean[found.time < 0]).max() < 2.0 and mean[found.time == 0] > 90.0


def test_a_smooth_response_takes_the_times_as_given():
    tr, n = 0.5910009069463404, 80
    raw = 1000.0 + np.random.default_rng(3).normal(0.0, 1.0, (2, 2, 2, n + 3))
    mask = np.ones((2, 2, 2), dtype=bool)
    result = steps.preprocess(raw, AFFINE, steps.PreprocessSettings(
        "task", tr, leave_out=3, motion=False, smooth_mm=0.0, spikes=False), mask=mask)
    events = [{"onset": t, "duration": 4.0004, "trial_type": "a"} for t in (1.0, 11.8204, 25.0)]
    model = analysis.task_model(result, analysis.TaskSettings(), events, AFFINE, mask)
    start = 3 * tr
    given = [(t - start, 4.0004, "a") for t in (1.0, 11.8204, 25.0)]  # the first is not cut
    X, _names = glm.design_matrix((np.arange(n) + 0.5) * tr, given, drift_cutoff=0, tr=tr)
    np.testing.assert_allclose(model.regressors["a"], X[:, 0], rtol=1e-9, atol=0)


def test_a_boxcar_that_begins_in_no_volume_is_refused():
    result, mask = edge_scan(80, 2.0, 1.0 / 128.0)
    settings = analysis.TaskSettings(response="boxcar")
    events = [{"onset": 159.0, "duration": 5.0, "trial_type": "a"}]  # at the last time, 159 s
    model = analysis.task_model(result, settings, events, AFFINE, mask)
    assert np.flatnonzero(model.regressors["a"]).tolist() == [79]
    events[0]["onset"] = 160.0
    with pytest.raises(ValueError, match="^events: .*no event inside the run"):
        analysis.task_model(result, settings, events, AFFINE, mask)


# -- N7: volumes left out at the start and censored volumes count in nothing -----------------

WILD = (50, 0, -20, 50)  # times the signal, volume after volume: far above, zeros, negative
WILD_N, WILD_OUT = 90, 4
# what may differ, as the paths of leaves(): the steady start and the digest that names the raw
# data; for censored volumes what shows the scan itself or why they were censored
START_MAY = (r"(early|late|late_smoothed)\.(record\.)?blocks\.signal\.items\.steady_start\..*",
             r"(early|late|late_smoothed)\.record\.raw\.sha256")
CENSORED_MAY = (r"late(_smoothed)?\.(record\.)?blocks\.raw\.(level|items\..*)",
                r"late(_smoothed)?\.(record\.)?blocks\.motion\.(level|items\..*)",
                r"late(_smoothed)?\.record\.raw\.sha256",
                r"preprocess\.dvars", r"preprocess\.record\.modules\.dvars\..*")
WILD_CASES = {
    "task": ("task", dict(filter_kind="high", low=LOW, smooth_mm=0.3, regress_motion=6,
                          global_signal=True),
             dict(ar1=True, global_signal=True, derivatives=("time",), motion_columns=6)),
    "task fir": ("task", dict(filter_kind="none", smooth_mm=0.0),
                 dict(response="fir", unit="zscore")),
    "rest": ("rest", dict(filter_kind="band", low=0.01, high=0.1, smooth_mm=0.3, regress_motion=6,
                          global_signal=True), dict(both=True)),
    "rest partial": ("rest", dict(filter_kind="none", smooth_mm=0.0), dict(matrix="partial")),
}


def leaves(value, path, out):
    """Every number, text and array inside ``value`` as ``out[path]``, whatever holds it. What
    is of no known kind is an error, so that nothing is passed over."""
    if value is None or isinstance(value, (str, bool, int, float, np.generic, np.ndarray)):
        out[path] = value
    elif isinstance(value, analysis._Residuals):  # what they give, not what they are made from
        out[path] = np.asarray(value)
    elif isinstance(value, dict):
        out[path + ".length"] = len(value)
        for key, one in value.items():
            leaves(one, "%s.%s" % (path, key), out)
    elif isinstance(value, (list, tuple)):
        out[path + ".length"] = len(value)
        for i, one in enumerate(value):  # blocks and items by their key
            leaves(one, "%s.%s" % (path, getattr(one, "key", i)), out)
    elif dataclasses.is_dataclass(value) or hasattr(value, "__dict__"):
        for name, one in vars(value).items():
            leaves(one, "%s.%s" % (path, name), out)
    else:
        raise TypeError("%s holds a %s" % (path, type(value).__name__))
    return out


def equal_leaf(a, b):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    return type(a) is type(b) and bool(a == b or (a != a and b != b))


def differing(one, two, at_least=500):
    """The paths at which two results of every_call() are not equal, bit for bit."""
    a, b = ({p: v for name, r in every.items() for p, v in leaves(r, name, {}).items()}
            for every in (one, two))
    assert len(a) > at_least
    return sorted(p for p in set(a) | set(b)
                  if p not in a or p not in b or not equal_leaf(a[p], b[p]))


def wild_scan():
    """A stored scan with an uneven start, three regions of which two go together, and motion
    that censors volumes 29 to 32 and 54 to 57 of those that are kept at the start."""
    n = WILD_N + WILD_OUT
    rng = np.random.default_rng(71)
    waves = np.cumsum(rng.normal(0.0, 1.0, (2, n)), axis=1)
    raw = 500.0 + rng.normal(0.0, 3.0, SMALL + (n,))
    raw[:4] += 2.0 * waves[0]
    raw[4:] += 2.0 * waves[1]
    raw[:, :3, :, 0] += 60.0
    params = rng.normal(0.0, 0.0005, (n, 6)) * [1, 1, 1, 0.1, 0.1, 0.1]
    for at in (30, 55):
        params[WILD_OUT + at:, 0] += 0.2
    return np.rint(raw).astype(np.int16), params


def made_wild(series, at):
    """``series`` with wild values in the volumes ``at``."""
    out = series.copy()
    out[..., at] = np.resize(WILD, len(at)) * series[..., at]
    return out


def every_call(case, raw, params, early=True, change=None, **more):
    """The result of every public call on a scan, by name."""
    mode, given, own = WILD_CASES[case]
    mask = np.ones(SMALL, dtype=bool)
    mask[0, 0] = False
    labels = np.zeros(SMALL, dtype=np.int16)
    labels[:2], labels[2:4], labels[4:] = 1, 2, 3
    labels[:, 4:] = 0  # the regions do not add up to the whole mask
    settings = steps.PreprocessSettings(mode, TR, leave_out=WILD_OUT,
                                        **dict(dict(motion=False), **dict(given, **more)))
    result = steps.preprocess(raw, AFFINE, settings, mask=mask, keep_unsmoothed=True,
                              motion_params=None if settings.motion else params)
    out = {"preprocess": result}
    used = result if change is None else change(result)
    shared = dict(labels=labels, table=NAMES)
    if mode == "task":
        events = [{"onset": t, "duration": 8.0, "trial_type": name} for t, name in (
            (2.0, "a"), (15.0, "a"), (36.0, "b"), (58.0, "a"), (81.0, "b"), (103.0, "a"),
            (127.0, "b"), (150.0, "a"))]
        task = analysis.TaskSettings(n_sim=20, p=0.05, **own)
        out["task"] = found = analysis.run_task(used, AFFINE, mask, task, events, **shared)
        out["task_model"] = analysis.task_model(used, task, events, AFFINE, mask)
        out["rethreshold"] = analysis.rethreshold(found, p=0.2, correction="none")
        out["event_curves"] = analysis.event_curves(found, 1)
        out["fit_curve"] = analysis.fit_curve(found, 1)
        shared.update(events=events, task_settings=task)
    else:
        out["rest"] = found = analysis.run_rest(used, AFFINE, mask, analysis.RestSettings(
            seeds=["S1_L"], connected=("S1_L", "S1_R"), unconnected="RSC_L", surrogates=20,
            **own), **shared)
        assert found.specificity is not None and found.quality[0].value is not None
        out["seed_map"] = analysis.seed_map(used, AFFINE, mask, "S1_L", global_signal=False,
                                            **shared)
        out["join"] = analysis.join({"one": found, "two": found})
    shared.update(template_mask=mask, header={"tr": TR}, protocol={"tr": TR},
                  settings=analysis.QualitySettings(saturation_bits=12))
    if early:
        out["early"] = analysis.run_quality(mode, raw, None, AFFINE, mask, tr=TR,
                                            leave_out=WILD_OUT, motion_params=params, **shared)
    out["late"] = analysis.run_quality(mode, raw, used, AFFINE, mask, **shared)
    if settings.smooth_mm:  # the series before smoothing was not kept
        out["late_smoothed"] = analysis.run_quality(
            mode, raw, dataclasses.replace(used, unsmoothed=None), AFFINE, mask, **shared)
    return out


def assert_only(paths, allowed):
    """Every difference is allowed, and every exception is one that is seen."""
    wrong = [p for p in paths if not any(re.fullmatch(a, p) for a in allowed)]
    assert not wrong, "%d differ:\n%s" % (len(wrong), "\n".join(wrong))
    for one in allowed:
        assert any(re.fullmatch(one, p) for p in paths), one


@pytest.mark.parametrize("case", list(WILD_CASES))
def test_wild_values_in_volumes_that_do_not_count_change_nothing(case):
    """Wild values in the volumes left out at the start, then in the censored volumes: every
    number, table, map and text of every result stays, but for the exceptions listed above. The
    censoring comes from the motion parameters alone (a DVARS limit that no volume reaches), so
    that it stays as it is. The series themselves are compared at the kept volumes."""
    raw, params = wild_scan()
    keep = np.ones(WILD_N, dtype=bool)
    keep[29:33] = keep[54:58] = False
    censored = np.flatnonzero(~keep)

    plain = every_call(case, raw, params, dvars_z=1e6)
    moved = params.copy()
    moved[:WILD_OUT] = 7.0
    start = np.arange(WILD_OUT)
    assert_only(differing(plain, every_call(case, made_wild(raw, start), moved, dvars_z=1e6)),
                START_MAY)

    # censored volumes
    def compared(results):
        assert np.array_equal(results["preprocess"].censor, keep)
        cut = {name: one for name, one in results.items() if name != "early"}  # no censoring yet
        for name in {"preprocess", "task", "rethreshold"} & set(cut):
            cut[name] = dataclasses.replace(cut[name], **{
                f: getattr(cut[name], f)[..., keep] for f in ("series", "unsmoothed")
                if hasattr(cut[name], f)})
        return cut

    wild = every_call(case, made_wild(raw, WILD_OUT + censored), params, dvars_z=1e6, early=False,
                      change=lambda result: dataclasses.replace(
                          result, cleaned=made_wild(result.cleaned, censored)))
    assert_only(differing(compared(plain), compared(wild)), CENSORED_MAY)
    # every item that a censored or a left-out volume is in says so
    for key, item in items(plain["late"]).items():
        listed = key in ("temporal_mean", "temporal_min", "temporal_max", "saturation", "dvars",
                         "motion_curves", "motion_fd", "motion_fd_power", "motion_share_left",
                         "volumes_lost", "steady_start")
        said = " ".join(item.notes)
        assert ("left out at the start" in said and "censored" in said) == listed, key


def test_volumes_left_out_at_the_start_are_not_in_slice_timing_and_realignment():
    raw = wild_scan()[0][..., :WILD_OUT + 10]
    settings = steps.PreprocessSettings("rest", TR, leave_out=WILD_OUT, fd_limit=5.0,
                                        slice_times=(0.0, 1.0, 0.5))
    one, two = ({"preprocess": steps.preprocess(r, AFFINE, settings)}
                for r in (raw, made_wild(raw, np.arange(WILD_OUT))))
    assert np.abs(one["preprocess"].motion).max() > 0
    assert differing(one, two, 50) == []


@pytest.mark.parametrize("early", [True, False])
def test_the_raw_views_are_those_of_the_volumes_after_the_start(early):
    """Four volumes of 500 before a hundred of 1000: the mean is 1000, and so is the minimum."""
    raw = np.full(SMALL + (104,), 1000, dtype=np.int16)
    raw[..., :4] = 500
    raw[2, 2, 1, 4::2] += 2
    raw[3, 3, 1, 0] = 4095
    mask, params = np.ones(SMALL, dtype=bool), np.zeros((104, 6))
    result = None if early else steps.preprocess(
        raw, AFFINE, steps.PreprocessSettings("rest", TR, leave_out=4, motion=False,
                                              smooth_mm=0.0), mask=mask, motion_params=params)
    got = items(analysis.run_quality("rest", raw, result, AFFINE, mask,
                                     analysis.QualitySettings(saturation_bits=12),
                                     **(dict(tr=TR, leave_out=4) if early else {})))
    for key, planted in (("mean", 1001), ("min", 1000), ("max", 1002)):
        expected = np.full(SMALL, 1000.0)
        expected[2, 2, 1] = planted
        np.testing.assert_array_equal(got["temporal_" + key].value, expected)
    assert got["saturation"].value == 0 and got["saturation"].level == "none"


# -- the choices of the earlier tab: one side, the averaged block, more maps ---------------

def test_one_side_is_the_positive_one(task_data):
    """C1: the same fit; p, threshold, correction and clusters are of the positive side."""
    mask = made_mask()
    one, both = (analysis.run_task(
        task_data, AFFINE, mask, analysis.TaskSettings(two_sided=sides, contrasts={"a - b": "a - b"},
                                                       **TASK), EVENTS) for sides in (False, True))
    for kind in ("t", "z", "effect"):
        same(one.maps["a - b"][kind], both.maps["a - b"][kind], kind)
    assert one.threshold == float(stats.norm_isf(0.001)) < both.threshold
    p, t = one.maps["a - b"]["p"], one.maps["a - b"]["t"]
    np.testing.assert_array_equal(p[mask], stats.t_sf(t[mask], one.fit.dof))
    assert (p[mask] > 0.5).any() and (p[~mask] == 1.0).all()
    labels = one.clusters["a - b"]["labels"] > 0
    assert labels[BOX_A].all() and not labels[BOX_B].any()  # b is larger there: below 0
    assert (both.clusters["a - b"]["labels"] > 0)[BOX_B].all()
    assert (one.maps["a - b"]["z"][labels] > one.threshold).all()
    size = clusters.extent_threshold(mask, one.threshold, fwhm_vox=one.fwhm, two_sided=False,
                                     alpha=0.01, n_sim=200, seed=0)["k"]
    assert one.min_cluster == size
    assert "drawn at z >" in one.quality["a - b"].notes[0]
    assert "drawn at |z| >" in both.quality["a - b"].notes[0]
    assert one.record["settings"]["two_sided"] is False
    again = analysis.rethreshold(one, p=0.01)
    assert again.threshold == float(stats.norm_isf(0.01)) and not again.settings.two_sided
    assert not (again.clusters["a - b"]["labels"] > 0)[BOX_B].any()


def test_one_side_refuses_a_p_above_a_half():
    """C1: above 0.5 the z threshold of one side is below 0 and lets negative voxels in."""
    for wrong in (0.51, 0.9):
        with pytest.raises(ValueError, match=re.escape(analysis.ONE_SIDED_P)):
            analysis.TaskSettings(two_sided=False, p=wrong)
        assert analysis.TaskSettings(p=wrong).p == wrong  # two-sided: any p below 1
    assert analysis.TaskSettings(two_sided=False, p=0.5).p == 0.5


def test_settings_saved_before_have_the_values_fixed_then():
    old = {k: v for k, v in analysis.TaskSettings().as_dict().items()
           if k not in ("two_sided", "averaged")}
    found = analysis.TaskSettings.from_mapping(old)
    assert found.two_sided is True and found.averaged is False


@pytest.mark.parametrize("two_sided", [True, False])
def test_minus_log10_p_is_finite_for_every_t(two_sided):
    """C3: also where p is 0 as a number; the two ways to it meet; it rises with t."""
    t = np.concatenate([[-1e200, -50.0, -2.0, 0.0], np.linspace(0.1, 60.0, 400),
                        [1e3, 1e8, 1e100, 1e200]])
    for dof in (3.0, 80.0, 700.0):
        with np.errstate(over="ignore"):
            p = np.asarray(stats.t_sf(np.abs(t) if two_sided else t, dof))
        p = np.minimum(p * (2.0 if two_sided else 1.0), 1.0)
        found = glm.minus_log10_p(p, t, dof, two_sided)
        assert np.isfinite(found).all() and (found >= 0).all() and not np.signbit(found).any()
        good = p > 1e-280
        np.testing.assert_allclose(found[good], -np.log10(p[good]), rtol=1e-8, atol=1e-12)
        assert (np.diff(found[4:]) > 0).all()
        assert (p == 0).any()  # it is needed


def test_minus_log10_p_of_a_far_t_is_the_exact_one():
    """dof 2 has a closed form: the upper tail is (1 - t / sqrt(2 + t^2)) / 2, for a large t
    1 / (2 t^2)."""
    for power in (20, 100, 150):
        found = glm.minus_log10_p([0.0], [10.0 ** power], 2.0, False)[0]
        assert abs(found - (2 * power + math.log10(2.0))) < 1e-9 * found


def test_the_maps_of_the_whole_model(task):
    mask, more = made_mask(), task.more_maps
    y = task.series[mask][:, task.keep]
    left = ((y - (task.model.X[task.keep] @ task.fit.beta).T) ** 2).sum(axis=1)
    np.testing.assert_allclose(more["residual_sd"][mask], np.sqrt(left / task.fit.dof), rtol=1e-6)
    np.testing.assert_allclose(more["r2"][mask], 1 - left / (
        (y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1), atol=1e-6)
    assert more["r2"][BOX_A].mean() > 0.9 and not more["r2"][~mask].any()


@pytest.fixture(scope="module")
def on_average(task_data):
    return analysis.run_task(task_data, AFFINE, made_mask(),
                             analysis.TaskSettings(averaged=True, **TASK), EVENTS)


def test_the_glm_on_the_averaged_block(task, on_average):
    """C2: the planted 2 percent come back; the record says what the p values rest on."""
    found = on_average
    for name, box_, other in (("a", BOX_A, BOX_B), ("b", BOX_B, BOX_A)):
        effect = found.maps[name]["effect"]
        assert abs(effect[box_].mean() - 2.0) < 0.15 and abs(effect[other].mean()) < 0.15
        assert (found.clusters[name]["labels"] > 0)[box_].mean() > 0.9
    about = found.record["modules"]["averaged"]
    assert about["note"] == analysis.AVERAGED_NOTE
    assert "no test over the whole run" in about["note"] and found.record["settings"]["averaged"]
    assert [b["condition"] for b in about["blocks"]] == ["a", "b"]
    assert found.record["modules"]["glm"]["dof"] == about["volumes"] - len(about["names"])
    assert found.fit.dof < task.fit.dof
    assert "averaged" not in task.record["modules"]
    same(found.model.X, task.model.X, "X")  # the design of the run cleaned it
    same(found.average, task.average, "average")
    json.dumps(found.record, allow_nan=False)


def test_the_averaged_block_by_hand(on_average):
    """The fit is that of the modules on the average: one block and one level per condition."""
    found, mask = on_average, made_mask()
    time_ = found.average.time
    columns, values = [], []
    for name in "ab":
        X, _ = glm.design_matrix(time_, epochs.single_block_events(0.0, 10.0, name),
                                 drift_cutoff=0.0, tr=TR)
        columns.append(X)
        values.append(np.asarray(found.average.conditions[name].mean))
    zero = np.zeros((time_.size, 2))
    X = np.vstack([np.hstack([columns[0], zero]), np.hstack([zero, columns[1]])])
    fit = glm.fit_glm_4d(np.concatenate(values, axis=3), mask, X)
    for name, contrast in (("a", [1, 0, 0, 0]), ("b", [0, 0, 1, 0])):
        by_hand = glm.contrast_maps(fit, mask, np.array(contrast, dtype=float))
        for kind, other in (("t", "t"), ("z", "z"), ("effect", "beta")):
            np.testing.assert_allclose(found.maps[name][kind], by_hand[other], atol=1e-6)


def test_the_curve_of_the_averaged_block(on_average):
    curve = analysis.fit_curve(on_average, inside(BOX_A))
    first, second = curve.record["blocks"]
    assert (first["condition"], first["first"], second["condition"]) == ("a", 0, "b")
    assert curve.time.size == first["volumes"] + second["volumes"] + 1
    assert np.isnan(curve.series[first["volumes"]]) and np.isnan(curve.fitted[first["volumes"]])
    here = slice(0, first["volumes"])
    assert np.abs(curve.series[here] - curve.fitted[here]).max() < 0.3
    assert curve.series[here].max() > 1.5 > 0.5 > np.abs(curve.series[second["first"]:]).max()
    around = analysis.event_curves(on_average, inside(BOX_A))
    np.testing.assert_allclose(curve.series[here], around.conditions["a"]["mean"], atol=1e-6)


@pytest.mark.parametrize("settings", [dict(ar1=True), dict(two_sided=False), dict(unit="zscore"),
                                      dict(derivatives=("time",)), dict(average=False),
                                      dict(response="gamma"), dict(correction="none")])
def test_the_averaged_block_with_every_other_choice(task_data, settings):
    found = analysis.run_task(task_data, AFFINE, made_mask(), analysis.TaskSettings(
        **dict(TASK, averaged=True, **settings)), EVENTS)
    assert np.isfinite(found.maps["a"]["t"]).all()
    assert (found.clusters["a"]["labels"] > 0)[BOX_A].mean() > 0.9
    assert (found.average is None) == (settings.get("average") is False)
    assert np.isfinite(found.more_maps["log10p"]["a"]).all()


def test_the_averaged_block_is_refused_in_plain_words(task_data):
    def run_(events=EVENTS, **settings):
        return analysis.run_task(task_data, AFFINE, made_mask(),
                                 analysis.TaskSettings(averaged=True, **TASK, **settings), events)

    with pytest.raises(ValueError, match="^no GLM on the averaged block: no event"):
        run_(pre=200.0, post=200.0)  # longer than the run
    with pytest.raises(ValueError, match="^no GLM on the averaged block: the average"):
        run_(pre=2.0, post=2.0)
    uneven = [dict(e, duration=8.0 if i == 0 else 10.0) for i, e in enumerate(EVENTS)]
    assert "The events of a have different durations" in " ".join(run_(uneven).model.warnings)


def test_the_averaged_block_has_the_middle_duration_of_the_earlier_tab(task_data):
    """C2: of 2, 2 and 8 s the block is 2 s, as that of glm_block_events, not 8 s."""
    durations = [2.0, 2.0, 8.0]
    events = [{"onset": t, "duration": d, "trial_type": "a"}
              for t, d in zip((20.0, 100.0, 180.0), durations)]
    events += [e for e in EVENTS if e["trial_type"] == "b"]
    found = analysis.run_task(task_data, AFFINE, made_mask(),
                              analysis.TaskSettings(averaged=True, **TASK), events)
    a, b = found.record["modules"]["averaged"]["blocks"]
    assert a["duration_s"] == sorted(durations)[len(durations) // 2] == 2.0
    assert b["duration_s"] == 10.0


def test_a_voxel_without_a_percent_change_has_no_effect_on_the_average(task_data):
    """As in the fit of the run: a mean of 0 or below has no percent."""
    series = task_data.series.copy()
    series[2, 12, 1] = -series[2, 12, 1]
    found = analysis.run_task(dataclasses.replace(task_data, series=series), AFFINE, made_mask(),
                              analysis.TaskSettings(averaged=True, **TASK), EVENTS)
    assert np.isnan(found.maps["a"]["effect"][2, 12, 1])
    assert found.maps["a"]["t"][2, 12, 1] == 0 and np.isfinite(found.maps["a"]["z"]).all()
