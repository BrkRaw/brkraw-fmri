"""Step 4 (GLM) of the fMRI window: the model on made data with a planted response, then with Tk."""
import colorsys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_window_steps as made
from test_hrf import BROKEN, broken
from test_window_lock import LOCKED, STEPS
from test_window_model import FakeApp, visu

from brkraw_fmri import (
    Cancelled,
    analysis,
    clusters,
    glm,
    hrf,
    session,
    stats,
    steps,
    window_model,
    window_model_analysis,
)
from brkraw_fmri.window_model import FmriModel

try:
    import tkinter as tk

    from test_window_gui import (  # noqa: F401
        check_layout,
        finish,
        open_part,
        pick,
        press,
        settle,
        steps_window,
        viewer,
    )
    from test_window_gui import window

    from brkraw_fmri import window_analysis
except ImportError:
    tk = None

N, TR = 90, 2.0
EVENTS = [{"onset": float(t), "duration": 10.0, "trial_type": name}
          for t, name in ((20, "a"), (40, "b"), (60, "a"), (80, "b"), (100, "a"), (120, "b"),
                          (140, "a"))]
BOX_A = (slice(6, 9), slice(8, 11), slice(3, 5))  # low x: the left side in subject_ras
BOX_B = (slice(14, 17), slice(8, 11), slice(3, 5))


def response(name):
    """The made response to a condition: its boxes convolved with a double gamma, 0 to about 1."""
    dt = 0.05
    s = np.arange(0.0, 32.0, dt)
    kernel = s ** 5 * np.exp(-s) / 120.0 - s ** 15 * np.exp(-s) / 1307674368000.0 / 6.0
    grid = np.arange(0.0, N * TR, dt)
    box = np.zeros(grid.size)
    for event in EVENTS:
        if event["trial_type"] == name:
            box[(grid >= event["onset"]) & (grid < event["onset"] + event["duration"])] = 1.0
    return np.interp(np.arange(N) * TR + TR / 2, grid, np.convolve(box, kernel / kernel.sum())[:grid.size])


def planted():
    """The body with 5 percent in box A for "a", 4 percent in box B for "b", and noise."""
    base = made.body()
    out = np.repeat(base[..., None], N, axis=3)
    out[BOX_A] *= 1.0 + 0.05 * response("a")
    out[BOX_B] *= 1.0 + 0.04 * response("b")
    noise = np.random.default_rng(4).normal(0.0, 1.0, out.shape)
    return (out + (base > 0)[..., None] * noise).astype(np.float32)


STUDY = {5: made.STUDY[5], 12: visu(slices=8, cycles=N, protocol="EPI task", uid="u12"),
         15: visu(slices=8, cycles=N, protocol="EPI again", uid="u15")}


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(made, "series", planted)
    monkeypatch.setattr(made, "STUDY", STUDY)


@pytest.fixture
def ready(data, monkeypatch, tmp_path):
    """``ready(space)`` -> (model, api) with a scan whose step 2 is done, without a mask."""
    affine = made.AFFINE.copy()
    affine[:3, 3] = (-4.0, -7.0, -1.5)  # off center
    monkeypatch.setattr(made, "AFFINE", affine)
    monkeypatch.setattr(made, "body", made.notched)
    models = []

    def build(space="subject_ras", motion=False):
        path = str(tmp_path / "study")
        made.install(monkeypatch, path, tmp_path)
        made.stand_ins(monkeypatch, tmp_path)
        api = made.StepsAPI(path)
        api.view.space = space
        model = FmriModel(FakeApp(api))
        models.append(model)
        model.attach()
        model.wait()
        prepare(model, motion)
        return model, api

    yield build
    for model in models:
        model.close()


def prepare(model, motion=False, events=EVENTS, **fields):
    """From the open first step to the open step 4, as a user goes; the mask stays as it is."""
    made.go(model, "scan")
    model.set_mode("task")
    assert model.set_events(events, model.key) == ""
    made.go(model, "preprocess")
    for name, value in dict(fields, motion=motion).items():
        assert model.set_field(name, value) == "", name
    model.run_preprocess()
    model.wait(120)
    assert model.can_show(), model.message2
    made.go(model, "glm")
    assert model._loaded.steps.open_step(model.key) == "glm"


def run(model):
    model.run_glm()
    model.wait(120)
    assert model.glm_result() is not None, (model.message4, model.status)
    return model.glm_result()


def maps(api):
    return [v for v in api.layers.items.values() if v["name"].startswith("GLM")]


def curves(model):
    model.results_open, model._glm_time, model._glm_due = True, 0.0, True
    model.open_part = "four"
    model.glm_tick()
    return model.glm_curves()


def box(which):
    out = np.zeros(made.SHAPE, dtype=bool)
    out[which] = True
    return out


def by_hand(model, mask, **settings):
    """The same analysis without the window: steps.preprocess, then analysis.run_task."""
    pre = steps.preprocess(planted(), made.AFFINE,
                           steps.PreprocessSettings.from_mapping(model.settings_mapping()),
                           cycle=40.0)
    contrasts = {"a > rest": "a", "b > rest": "b", "a > b": "a - b"}
    return analysis.run_task(pre, made.AFFINE, mask,
                             analysis.TaskSettings(contrasts=contrasts, **settings), EVENTS)


# -- pieces ----------------------------------------------------------------------

def test_signal_voxels():
    grid = np.indices((30, 30, 20)).astype(float)
    away = np.sqrt(sum((grid[i] - c) ** 2 for i, c in enumerate((14, 14, 10))))
    image = np.where(away < 8, 100.0, 0.0)
    image[away < 3] = 0.0  # a hole
    image[25:29, 25:29, 2:6] = 100.0  # a part of its own
    image += np.random.default_rng(0).normal(0, 2, image.shape)
    found, threshold = window_model_analysis.signal_voxels(image, np.diag([0.2, 0.2, 0.2, 1]))
    assert 20 < threshold < 80
    assert found[away < 7].all() and not found[away > 9.5].any()
    with pytest.raises(ValueError, match="^No voxel with signal$") as found:
        window_model_analysis.signal_voxels(np.ones((5, 5, 5)), np.eye(4))
    assert "same value everywhere" in window_model_analysis.whole(
        window_model_analysis.reason(found.value))


def test_signal_voxels_of_one_slice():
    image = np.zeros((20, 20, 1))
    image[4:16, 4:16] = 100.0
    image[8:12, 8:12] = 0.0
    found, _ = window_model_analysis.signal_voxels(image, np.eye(4))
    assert found[5:15, 5:15].all() and not found[:2].any()


def test_comparisons():
    rows = [dict(EVENTS[0], trial_type=n) for n in ("rest", "b", "a")]
    found = window_model_analysis.comparisons(rows)
    assert list(found.values())[:3] == [{"a": 1.0}, {"b": 1.0}, {"rest": 1.0}]
    assert found["a > b"] == {"a": 1.0, "b": -1.0} and len(found) == 6
    assert list(window_model_analysis.comparisons(EVENTS[:1])) == ["a > rest"]


# -- the step ----------------------------------------------------------------------

def test_a_label_signal_goes_out_in_the_glm(ready, monkeypatch):
    """A signal of the CSF that looks like the response and leaks: a false activation goes, the
    true one stays; the columns are in the design, and in one fit with the global signal."""
    csf, leak = (slice(9, 13), slice(9, 14), slice(2, 6)), (slice(9, 13), slice(3, 6), slice(3, 5))

    def leaking(make=planted):
        out = make().astype(float)
        grid = made.body() > 0
        for where, share in ((csf, 0.10), (leak, 0.05)):
            part = np.zeros(made.SHAPE, dtype=bool)
            part[where] = True
            out[part & grid] *= 1.0 + share * response("b")
        return out.astype(np.float32)

    monkeypatch.setattr(made, "series", leaking)
    model, api = ready()
    without = run(model)
    assert not model._glm_settings().global_signal
    names = list(without.result.model.names)
    assert not any("label" in name for name in names)
    z = without.result.maps["b > rest"]["z"]
    assert np.nanmean(z[leak]) > 5

    drawn = np.zeros(made.SHAPE, dtype=np.int32)
    drawn[csf] = 3
    lid = api.layers.put(*api.turned(drawn), "ventricles", {3: "CSF"})
    made.go(model, "preprocess")
    model.look_at_labels(lid)
    model.choose_labels([3])
    assert model.can_change("preprocess") and not model.can_show()
    prepare(model)
    kept = run(model)
    design = kept.result.model
    assert sorted(design.names) == sorted(names + ["label_CSF"])
    signal = leaking().astype(float)[10:12, 10:13, 3:5].mean(axis=(0, 1, 2))
    keep = kept.result.keep
    np.testing.assert_allclose(design.X[keep, list(design.names).index("label_CSF")], signal[keep],
                               rtol=1e-5)
    z = kept.result.maps["b > rest"]["z"]
    assert abs(np.nanmean(z[leak])) < 2
    assert np.nanmean(kept.result.maps["a > rest"]["z"][BOX_A]) > 5


def test_label_and_global_signal_are_in_one_fit(ready):
    model, api = ready()
    made.with_mask(model)
    lid = api.layers.put(*api.turned(np.where(np.indices(made.SHAPE)[0] < 11, made.body() > 0, 0)
                                     .astype(np.int32)), "half", {1: "half"})
    made.go(model, "scan")
    model.set_mode("task")
    made.go(model, "preprocess")
    model.look_at_labels(lid)
    model.choose_labels(None)
    prepare(model, global_signal=True)
    names = list(run(model).result.model.names)
    assert "global_signal" in names and "label_half" in names


def test_the_global_signal_of_step_two_is_in_the_glm(ready):
    """L8: a ticked global signal is a column of the model, and the numbers are of a fit with it."""
    model, _ = ready()
    made.with_mask(model)
    prepare(model)
    without = run(model).result
    assert "global_signal" not in without.model.names
    assert model.reset("preprocess") == ""
    prepare(model, global_signal=True)
    kept = run(model).result
    assert sorted(kept.model.names) == sorted(list(without.model.names) + ["global_signal"])

    series, affine = window_model_analysis.read_preprocessed(
        model.session.step("preprocess")["files"][0])
    contrasts = {"a > rest": "a", "b > rest": "b", "a > b": "a - b"}
    hand = analysis.run_task(series, affine, kept.mask, analysis.TaskSettings(
        contrasts=contrasts, global_signal=True), EVENTS)
    for name in contrasts:
        np.testing.assert_allclose(kept.maps[name]["z"], hand.maps[name]["z"], equal_nan=True)
    assert not np.allclose(kept.maps["a > rest"]["z"], without.maps["a > rest"]["z"],
                           equal_nan=True)
    column = kept.model.X[:, list(kept.model.names).index("global_signal")]
    mean = series.series[kept.mask > 0].mean(axis=0, dtype=float)
    assert np.corrcoef(column[kept.keep], mean[kept.keep])[0, 1] > 0.999999


def test_what_is_missing(ready):
    model, _ = ready()
    assert model.glm_missing() == "" and model.can_change("glm")
    assert model.reset("preprocess") == ""
    assert model.glm_missing() == "Requires: 2 Preprocess" and not model.can_change("glm")
    model.run_glm()
    assert model.message4 == model.glm_missing() and not model.step_busy
    assert model.session.state("glm") == "not done"
    model.choose(model.scans()[1][0])
    assert model.glm_missing() == "Requires: 2 Preprocess"  # resting state
    model.set_mode("task")
    assert model.glm_missing() == "Requires: events, 2 Preprocess"
    prepare(model, filter_kind="low")
    assert model.glm_missing() == "Requires: filter None or High-pass (step 2)"
    model.run_glm()
    assert model.message4 == model.glm_missing() and not model.step_busy


def test_fields_and_their_defaults(ready):
    model, _ = ready()
    base = analysis.TaskSettings()
    fields = model.glm_fields()
    assert (fields["p"], fields["correction"]) == (base.p, base.correction)
    assert fields["response"] == base.response["name"] and fields["compare"] == "a > rest"
    assert list(model.glm_comparisons()) == ["a > rest", "b > rest", "a > b"]
    for wrong in ("0", "1", "x", "nan"):
        assert model.set_glm_field("p", wrong) == "p: above 0, below 1"
    assert model.set_glm_field("p", "0.01") == "" and model.glm_fields()["p"] == 0.01
    for name, _text in model.glm_options()["response"]:
        assert model.set_glm_field("response", name) == ""
        assert model.glm_fields()["response"] == name
        assert hrf.make(model._glm_settings().response["name"],
                        model._glm_settings().response["params"]) == hrf.chosen(name).spec
    assert model.set_glm_field("response", "curve").startswith("Not taken: ")
    from brkraw_fmri.analysis import ONE_SIDED_P

    assert model.set_glm_field("p", "0.7") == ""  # two-sided
    assert model.set_glm_field("two_sided", False) == ONE_SIDED_P
    assert model.glm_fields()["two_sided"] is True
    assert model.set_glm_field("p", "0.01") == "" and model.set_glm_field("two_sided", False) == ""
    assert model.set_glm_field("p", "0.7") == ONE_SIDED_P and model.glm_fields()["p"] == 0.01
    assert model.set_glm_field("two_sided", True) == ""


def test_as_by_hand_without_a_mask(ready):
    """W9: opening, step 2 and step 4 as a user does them, compared with run_task by hand."""
    model, api = ready()
    kept = run(model)
    body = made.body() > 0
    used = kept.result.mask
    assert (used & body).sum() > 0.95 * body.sum() and (used & ~body).sum() < 0.25 * body.sum()
    assert "No brain mask: %d voxels with signal" % used.sum() in model.glm_lines()
    record = kept.result.record["voxels_used"]
    assert "Otsu" in record["from"] and record["voxels"] == used.sum()
    assert "brain mask" not in record["from"].lower() and not api.layers.named("Brain mask")

    hand = by_hand(model, used)
    for name in ("a > rest", "b > rest", "a > b"):
        for kind in ("z", "effect"):  # the files of step 2 hold 16 bit
            assert np.allclose(kept.result.maps[name][kind], hand.maps[name][kind], atol=0.05,
                               equal_nan=True)
        mine, other = kept.result.clusters[name]["table"], hand.clusters[name]["table"]
        assert [r["peak_ijk"] for r in mine] == [r["peak_ijk"] for r in other]
        assert all(abs(a["size"] - b["size"]) <= 1 for a, b in zip(mine, other))

    (layer,) = maps(api)
    z = kept.result.maps["a > rest"]["z"]
    passed = kept.result.clusters["a > rest"]["labels"] > 0
    assert np.array_equal(np.isfinite(layer["data"]), passed)
    assert np.allclose(layer["data"][passed], z[passed])
    assert layer["window"] == pytest.approx((np.abs(z[passed]).min(), np.abs(z[passed]).max()))
    assert "%.3g to %.3g" % layer["window"] in model.glm_lines()
    assert passed[BOX_A].mean() > 0.9

    first = model.glm_table()[0]
    assert box(BOX_A)[first["at"]]
    model.show_cluster(0)
    assert api.view.crosshair == first["at"]
    shown = curves(model)
    fit, around = (f(hand, first["at"]) for f in (analysis.fit_curve, analysis.event_curves))
    assert np.allclose(shown["fit"].series, fit.series, atol=0.02, equal_nan=True)
    assert np.allclose(shown["fit"].fitted, fit.fitted, atol=0.02, equal_nan=True)
    # 5 s before the event up to whole volumes, 10 s of event and 20 s after it: the middles of
    # these volumes
    assert np.allclose(shown["around"].time, np.arange(-6.0, 30.0, TR) + TR / 2)
    assert np.allclose(shown["fit"].time, np.arange(shown["fit"].time.size) * TR + TR / 2)
    for name in "ab":
        assert np.allclose(shown["around"].conditions[name]["mean"],
                           around.conditions[name]["mean"], atol=0.02, equal_nan=True)
    api.view.crosshair = (0, 0, 0)
    api.events.emit("crosshair_changed")
    outside = curves(model)
    assert outside["fit"] is None and "outside the voxels used" in outside["line"]


def test_a_new_comparison_or_map_replaces_the_layer(ready):
    """They only choose what is shown of the result, so they are free while the step is locked."""
    model, api = ready()
    kept = run(model)
    model.set_glm_view("compare", "b > rest")
    (layer,) = maps(api)
    assert np.isfinite(layer["data"][BOX_B]).mean() > 0.9 and model.glm_result() is kept
    model.set_glm_view("map", "percent")
    (layer,) = maps(api)
    inner = layer["data"][15, 9, 3]
    assert 3.0 < inner < 5.0 and "% change" in layer["name"]  # 4 percent planted
    model.set_glm_view("compare", "a > b")
    (layer,) = maps(api)
    assert np.nanmedian(layer["data"][BOX_A]) > 0 > np.nanmedian(layer["data"][BOX_B])
    assert layer["negative"] and "below 0" in model.glm_lines()
    model.set_glm_view("compare", "c > rest")  # no such comparison
    assert model.glm_fields()["compare"] == "a > b" and model.glm_result() is kept


def test_the_brain_mask_is_used(ready):
    model, _ = ready()
    made.with_mask(model)
    assert model.glm_missing().startswith("Requires: ")
    prepare(model)
    kept = run(model)
    assert kept.masked and np.array_equal(kept.result.mask, model._loaded.master.mask)
    assert "Brain mask: %d voxels" % kept.voxels in model.glm_lines()
    assert "signal" not in model.glm_lines()
    hand = by_hand(model, kept.result.mask)
    for name in hand.maps:
        assert np.allclose(kept.result.maps[name]["z"], hand.maps[name]["z"], atol=0.05,
                           equal_nan=True)


@pytest.mark.parametrize("space", sorted(made.SPACES))
def test_left_stays_left(ready, space):
    model, api = ready(space)
    model.set_glm_field("correction", "none")
    run(model)
    for turned in (space, "raw" if space != "raw" else "scanner"):  # as run, then another space
        api.view.space = turned
        api.events.emit("viewer_ready")
        (layer,) = maps(api)
        planted_at = api.turned(box(BOX_A).astype(np.float32))[0] > 0
        assert np.isfinite(layer["data"][planted_at]).mean() > 0.9
        affine = np.linalg.inv(made.SPACES[turned]) @ api.layers.get_image()[1]
        x = (np.argwhere(np.abs(np.nan_to_num(layer["data"])) > 6) @ affine[:3, :3].T
             + affine[:3, 3])[:, 0]
        middle = float((made.AFFINE @ [11.5, 0, 0, 1])[0])
        assert x.size and np.median(x) < middle
        model.show_cluster(0)
        assert planted_at[api.view.crosshair]
        found = curves(model)
        assert found["fit"] is not None and np.nanmax(found["fit"].fitted) > 2.0


def shown_of(model, api, kept):
    return (model.glm_result() is kept, len(maps(api)), bool(model.glm_table()),
            model.glm_curves() is not None, model.glm_panel())


THERE, GONE = (True, 1, True, True, True), (False, 0, False, False, False)


def word_of(model, part="four"):
    return {p.key: w for p, _t, _c, w in model.parts()}[part]


def test_a_locked_step_takes_no_change(ready):
    """Every input of the result is locked as long as the result is there."""
    model, api = ready()
    kept = run(model)
    assert curves(model)["fit"] is not None and shown_of(model, api, kept) == THERE
    assert model._loaded.steps.status(model.key, "glm") == LOCKED
    assert not any(model.can_change(s) for s in STEPS)
    before = made.kept_of(model)
    for change in (lambda: model.set_events(EVENTS[:-1], model.key),
                   lambda: model.set_left_out("2", model.key),
                   lambda: model.set_tr("2.5", model.key),
                   lambda: model.set_field("smooth_mm", 1.3),
                   lambda: model.set_field("filter_kind", "none"),
                   lambda: model.set_glm_field("response", "gamma"),
                   lambda: model.set_glm_field("p", "0.01"),
                   lambda: model.set_glm_field("correction", "none")):
        assert "is locked" in change()
    model.set_mode("rest")
    model.run_glm()
    assert "is locked" in model.message4 and not model.step_busy
    assert made.kept_of(model) == before and shown_of(model, api, kept) == THERE


@pytest.mark.parametrize("step", ["glm", "preprocess", "mask", "scan"])
def test_a_reset_takes_the_result_away(ready, step):
    """J3: the question names it, and nothing old is shown afterwards."""
    model, api = ready()
    assert model.set_glm_field("p", "0.002") == ""
    kept = run(model)
    curves(model)
    assert shown_of(model, api, kept) == THERE
    assert any("4  GLM" in line and "removed" in line for line in model.lost(step))
    assert model.reset(step) == ""
    assert model.glm_result() is None and shown_of(model, api, kept) == GONE
    assert not model._loaded.glm and model.session.state("glm") == "not done"
    assert word_of(model) == "not done" and "Map:" not in model.glm_lines()
    assert model.can_show() == (step == "glm")  # its own result only
    assert model.glm_fields()["p"] == 0.002  # the fields stay
    if step == "glm":
        assert model.set_glm_field("p", "0.01") == ""
        again = run(model)
        assert again is not kept and again.result.settings.p == 0.01
        assert maps(api)[0]["window"][0] < 3.0  # z of p 0.01 is 2.58


def test_another_scan_and_back(ready, monkeypatch):
    model, api = ready()
    kept, first = run(model), model.key
    monkeypatch.setattr(analysis, "run_task", None)
    model.choose(model.scans()[1][0])
    assert model.key != first and model.glm_result() is None and not maps(api)
    model.choose(first)
    assert model.glm_result() is kept and len(maps(api)) == 1 and model.glm_table()
    api.open_nifti("/nowhere/other.nii.gz")  # another image in the viewer
    assert not maps(api)
    model.show_cluster(0)
    assert model.message4 == "Requires: scan 12 in the viewer"


def test_a_run_ends_while_another_scan_is_shown(ready, monkeypatch):
    model, api = ready()
    first, real, go_on = model.key, analysis.run_task, threading.Event()

    def held(*args, **kwargs):
        assert go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "run_task", held)
    model.run_glm()
    assert model.step_busy and model.reset("preprocess") != "" and model.can_show()
    model.choose(model.scans()[1][0])
    go_on.set()
    model.wait(120)
    assert model.key != first and model.glm_result() is None and not maps(api)
    model.choose(first)
    assert model.glm_result() is not None and len(maps(api)) == 1
    assert model._loaded.steps.status(first, "glm") == LOCKED


def test_a_failure_is_one_sentence(ready):
    model, api = ready()
    # after the time of the last volume, its middle at 179 s, and before the end of the run, 180 s
    prepare(model, events=[{"onset": 179.5, "duration": 0.25, "trial_type": "a"}])
    model.run_glm()
    model.wait(120)
    assert model.message4.startswith("The GLM was not made: it needs")
    assert model.message4.count("\n") == 0 and model.session.state("glm") == "not done"
    assert model.can_change("glm") and not maps(api)  # the step is open as before
    prepare(model)
    assert model.message4 == ""
    Path(model.session.step("preprocess")["files"][0]).unlink()
    model.run_glm()
    model.wait(120)
    assert "step 2" in model.message4 and "\n" not in model.message4 and not maps(api)


def test_a_refusal_of_the_analysis_is_said(ready, monkeypatch):
    """A comparison of a condition without an event: run_task refuses it, in one line here."""
    model, api = ready()
    chosen = model._glm_settings
    monkeypatch.setattr(model, "_glm_settings",
                        lambda *a: replace(chosen(*a), contrasts={"c > rest": {"c": 1.0}}))
    model.run_glm()
    model.wait(120)
    assert model.message4 == ("The GLM was not made: it needs the conditions of the events: 'a', 'b'; "
                              "found: ['c'].")
    assert model.message4 in model.glm_lines() and not maps(api)
    assert model.session.state("glm") == "not done" and model.can_change("glm")
    # a range of the average that is no whole number of TR is not refused
    monkeypatch.setattr(model, "_glm_settings", lambda *a: replace(chosen(*a), pre=6.0, post=5.0))
    settings = run(model).result.settings
    assert (settings.pre, settings.post) == (6.0, 5.0) and model.message4 == ""


def test_cancel(ready, monkeypatch):
    model, api = ready()
    running = threading.Event()

    def asks(*args, cancel=None, **kwargs):
        running.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled("glm")

    monkeypatch.setattr(analysis, "run_task", asks)
    model.run_glm()
    assert running.wait(20) and model.session.state("glm") == "running"
    worker = model._threads[-1]
    model.cancel()
    worker.join(1.0)
    assert not worker.is_alive()
    model.wait()
    assert model.session.state("glm") == "not done" and not maps(api)
    assert model.can_change("glm")


def test_with_the_defaults_of_step_two(ready):
    """W10: nothing changed in any step; motion correction is on."""
    model, api = ready(motion=True)
    run(model)
    assert np.isfinite(maps(api)[0]["data"][BOX_A]).mean() > 0.9
    assert box(BOX_A)[model.glm_table()[0]["at"]]


# -- the place the curves are of -----------------------------------------------------

class Rois:
    """``viewer_api.rois``: as in the viewer, only the ROIs of the image that is shown are listed."""

    def __init__(self):
        self.items, self.selected, self.waiting = [], None, []

    def list(self):
        return list(self.items)

    def other_image(self):
        """The viewer shows another image: what was listed waits, what waited is listed."""
        self.items, self.waiting = self.waiting, self.items

    def draw(self, api, mask):
        """A rectangle over the box ``mask`` (on the grid of the scan), as the viewer lists it."""
        at = np.argwhere(api.turned(mask.astype(np.float32))[0] > 0)
        (u0, v0, low), (u1, v1, high) = at.min(axis=0), at.max(axis=0)
        assert (high - low) % 2 == 0
        self.items.append({"id": "R%d" % (len(self.items) + 1), "shape": "rect", "axis": 2,
                           "geometry": [float(v) for v in (u0, u1, v0, v1)], "color": "#fff",
                           "index": int(low + high) // 2, "thickness": int(high - low) + 1,
                           "n": len(at)})


@pytest.fixture
def with_atlas(ready):
    """``with_atlas(space)`` -> (model, api) with the atlas of left (1) and right (2), GLM done."""
    def build(space="subject_ras", **fields):
        model, api = ready(space)
        model.load_sources()
        model.wait()
        made.aligned(model)
        prepare(model, **fields)
        run(model)
        return model, api

    return build


def curves_of(model, what, region=None):
    if region is not None:
        assert model.set_glm_view("region", region) == ""
    assert model.set_glm_view("curves", what) == ""
    found = curves(model)
    assert found["what"] == what
    return found


def average_by_hand(result, series, name, rows=EVENTS):
    """Percent of the 6 s before each event, averaged; what the design explains but for the
    response is taken out. Every onset lies on a volume; an event with more than a fifth of its
    volumes left out is not used, as in ``epochs.peri_event``."""
    keep, X = result.keep, result.model.X
    beta = np.linalg.lstsq(X[keep], series[keep], rcond=None)[0]
    other = X[:, result.model.nuisance_columns] @ beta[result.model.nuisance_columns]
    clean = np.where(keep, series - other + other[keep].mean(), np.nan)
    windows = []
    for row in rows:
        at = int(row["onset"] / TR)
        if row["trial_type"] == name:
            # 18 volumes: the points stand at the middles of the volumes and the window ends 30 s
            # after the event; the middle of the 19th volume, 31 s, lies beyond it
            window = clean[at - 3:at + 15]
            if np.isnan(window).mean() > 0.2:
                continue
            base = np.nanmean(window[:3])
            windows.append(100.0 * (window - base) / base)
    return np.nanmean(windows, axis=0)


def assert_curves(model, found, where):
    """All curves of ``found`` against the mean over ``where`` made here."""
    result = model.glm_result().result
    assert np.array_equal(found["where"], where)
    mean = np.mean([result.series[tuple(at)].astype(float) for at in np.argwhere(where)], axis=0)
    level = mean[result.keep].mean()
    fit = found["fit"]
    np.testing.assert_allclose(fit.series, np.where(result.keep, 100 * (mean / level - 1), np.nan),
                               atol=1e-9)
    for name in "ab":
        np.testing.assert_allclose(found["around"].conditions[name]["mean"],
                                   average_by_hand(result, mean, name), atol=1e-6)
        # the fitted curve of the whole run, averaged by hand
        run_fit = level * (1 + np.nan_to_num(fit.fitted) / 100)
        np.testing.assert_allclose(found["model"].conditions[name]["mean"],
                                   average_by_hand(result, run_fit, name), atol=1e-6)


def on_result(api, kept, layer_data):
    """A layer of the viewer in the voxel order of the result, which depends on the space."""
    shown = api.layers.get_image()[1]
    affine = np.linalg.inv(made.SPACES[api.view.space]) @ shown
    return window_model._regrid(layer_data, affine, kept.mask.shape, kept.affine)


def box_on(kept, which):
    """``box`` in the voxel order of the result."""
    return window_model._regrid(box(which), made.AFFINE, kept.mask.shape, kept.affine)


@pytest.mark.parametrize("space", sorted(made.SPACES))
def test_curves_of_a_cluster_and_of_two_regions(with_atlas, space):
    """C1, C2, C4, C7: the voxels, the names, the mean and both averages, in every space."""
    model, api = with_atlas(space)
    kept = model.glm_result()
    (layer,) = api.layers.named("Atlas")
    atlas = on_result(api, kept, layer["data"])
    model.show_cluster(0)
    row, table = model.glm_table()[0], kept.result.clusters["a > rest"]
    cluster = table["labels"] == table["table"][0]["label"]
    assert cluster[box_on(kept, BOX_A)].mean() > 0.9 and row["size"] == cluster.sum()

    found = curves_of(model, "voxel")
    assert found["title"] == "Voxel %d, %d, %d" % row["at"] and not found["note"]
    one = np.zeros(made.SHAPE, dtype=bool)
    one[found["voxel"]] = True
    assert_curves(model, dict(found, where=one), one)

    found = curves_of(model, "cluster")
    assert_curves(model, found, cluster)
    assert found["title"] == "Cluster 1, %d voxels" % cluster.sum()
    assert found["name"] == "Cluster 1 of a > rest"  # in its table
    assert "shown, not a test" in found["note"]
    assert np.nanmax(found["around"].conditions["a"]["mean"]) > 3.5

    under = curves_of(model, "region")  # the crosshair is in the left region
    assert model.set_glm_view("region", "1") == ""
    left, right = curves(model), curves_of(model, "region", "2")
    assert left["title"].startswith("cortex, ") and under["title"] == left["title"]
    for found, number, name in ((left, 1, "cortex"), (right, 2, "thalamus")):
        where = (atlas == number) & kept.mask
        assert_curves(model, found, where)
        assert found["title"] == "%s, %d voxels" % (name, where.sum()) and not found["note"]
    for value, expected in (("part", "thalamus has no voxel of this cluster."),):
        assert curves_of(model, value)["line"] == expected
    assert model.set_glm_view("region", "77") == "" and model.glm_fields()["region"] == "2"

    api.view.crosshair = (0, 0, 0)
    api.events.emit("crosshair_changed")
    assert curves_of(model, "region")["fit"] is not None  # picked by name
    assert "outside the voxels used" in curves_of(model, "region", "")["line"]


def test_a_cluster_over_two_regions(with_atlas, monkeypatch):
    """C2: the atlas takes it apart; its regions are listed, the largest first."""
    both = (slice(8, 14), slice(8, 11), slice(3, 5))

    def wide():
        out = made.body()[..., None] + np.zeros(N)
        out[both] *= 1.0 + 0.05 * response("a")
        noise = np.random.default_rng(4).normal(0.0, 1.0, out.shape)
        return (out + (made.body() > 0)[..., None] * noise).astype(np.float32)

    monkeypatch.setattr(made, "series", wide)
    model, api = with_atlas()
    kept = model.glm_result()
    model.show_cluster(0)
    whole = curves_of(model, "cluster")["where"]
    assert whole[both].mean() > 0.9
    (layer,) = api.layers.named("Atlas")
    parts = {n: whole & (on_result(api, kept, layer["data"]) == n) for n in (1, 2)}
    rows = [row for row in model.glm_regions() if row["label"]]
    assert [(row["name"], row["voxels"]) for row in rows] == [
        ("cortex", parts[1].sum()), ("thalamus", parts[2].sum())]
    assert parts[1].sum() > parts[2].sum() > 0
    assert sum(row["voxels"] for row in model.glm_regions()) == whole.sum()
    for number, name in ((1, "cortex"), (2, "thalamus")):
        found = curves_of(model, "part", str(number))
        assert_curves(model, found, parts[number])
        assert found["title"] == "Cluster 1 in %s, %d voxels" % (name, parts[number].sum())
        assert found["name"] == "Cluster 1 of a > rest in %s" % name
        assert "shown, not a test" in found["note"]


def test_the_smallest_cluster_by_hand(ready):
    """C3: only what is shown changes, and never below the size of the correction."""
    model, api = ready()
    assert model.set_glm_field("p", "0.01") == ""
    kept = run(model)
    least = kept.result.min_cluster
    full = model.glm_table()
    assert "Smallest cluster: %d voxels" % least in model.glm_lines().splitlines()
    for wrong in ("0", "-3", "2.5", "x"):
        assert model.set_glm_view("smallest", wrong) == "Smallest cluster: 1 or more"
    assert model.set_glm_view("smallest", "1") == ""
    assert model.glm_table() == full
    assert "Smallest cluster: %d voxels" % least in model.glm_lines().splitlines()
    assert any("%d voxels, from the correction (1 by hand" % least in text for text in api.logged)
    big = full[0]["size"]
    assert model.set_glm_view("smallest", str(big)) == ""
    assert model.glm_table() == [row for row in full if row["size"] >= big]
    (layer,) = maps(api)
    assert np.isfinite(layer["data"]).sum() == sum(row["size"] for row in model.glm_table())
    assert "Smallest cluster: %d voxels (by hand)" % big in model.glm_lines().splitlines()
    assert any("%d voxels, set by hand (the correction gives %d)" % (big, least) in text
               for text in api.logged)
    assert model.set_glm_view("smallest", str(big + 1)) == ""
    assert not model.glm_table() and not maps(api)
    needs = {value: need for value, _text, need in model.curve_options()["curves"]}
    assert needs["cluster"] == "Requires: cluster"
    assert model.set_glm_view("smallest", "") == "" and model.glm_table() == full
    assert model.glm_result() is kept and len(maps(api)) == 1


def test_what_is_not_possible_says_what_it_requires(ready):
    """C1, without an atlas and without a ROI."""
    model, _api = ready()
    assert model.curve_options() == {"curves": [], "region": []}
    run(model)
    assert model.glm_fields()["curves"] == "voxel"
    options = model.curve_options()
    assert [text for _value, text, _need in options["curves"]] == [
        "Voxel", "Cluster", "Atlas region", "Cluster in region", "ROI"]
    assert [need for *_more, need in options["curves"]] == [
        "", "", "Requires: atlas", "Requires: atlas", "Requires: ROI drawn in the viewer"]
    assert model.glm_regions() == []
    for value, _text, need in options["curves"][2:]:
        found = curves_of(model, value)
        assert found["fit"] is None and found["line"] == need
    model.keep_curves(True)
    assert not model.curves_kept() and not model.glm_result().places


@pytest.mark.parametrize("space", sorted(made.SPACES))
def test_curves_of_a_roi_of_the_viewer(ready, monkeypatch, space):
    model, api = ready(space)
    api.rois = Rois()
    kept = run(model)
    drawn_at = (slice(6, 9), slice(8, 11), slice(3, 6))
    lone = box_on(kept, drawn_at)
    api.rois.draw(api, box(drawn_at))
    api.events.emit("roi_added", id="R1")
    found = curves_of(model, "roi")
    assert_curves(model, found, lone & kept.mask)
    assert found["title"].startswith("ROI 1, %d voxels" % (lone & kept.mask).sum())
    assert not found["note"]
    # another one is drawn, then the first is selected
    api.rois.draw(api, box((slice(0, 9), slice(8, 11), slice(3, 6))))
    api.events.emit("roi_added", id="R2")
    found = curves(model)
    assert found["title"].startswith("ROI 2, ") and found["title"].endswith(" (81 drawn)")
    api.rois.selected = "R1"
    api.events.emit("roi_selected", id="R1")
    assert curves(model)["title"].startswith("ROI 1, ")
    # one whose voxels are not those the viewer counts, and one that is outside
    api.rois.items[0]["n"] += 1
    api.events.emit("roi_changed", id="R1")
    assert "drawn on another image" in curves(model)["line"] and curves(model)["fit"] is None
    api.rois.items = []
    api.rois.draw(api, box((slice(0, 2), slice(0, 2), slice(0, 1))))
    api.events.emit("roi_changed", id="R1")
    # wholly outside the voxels used: gray; the refusal after the choice is the second guard
    need = "Requires: ROI on the voxels used"
    assert ("roi", "ROI", need) in model.curve_options()["curves"]
    assert curves(model)["line"] == need and curves(model)["fit"] is None
    with monkeypatch.context() as patch:
        patch.setattr(model, "_roi_need", lambda _kept: "")
        assert curves(model)["line"] == "ROI 1 is outside the voxels used."
    # one voxel of it inside is enough
    inside = np.argwhere(window_model._regrid(kept.mask, kept.affine, made.SHAPE, made.AFFINE))[0]
    api.rois.items = []
    api.rois.draw(api, box(tuple(slice(v, v + 1) for v in inside)))
    api.events.emit("roi_changed", id="R1")
    assert ("roi", "ROI", "") in model.curve_options()["curves"]
    assert curves(model)["title"].startswith("ROI 1, 1 voxel")


def test_a_roi_of_another_scan_is_refused(ready):
    """Also when it has as many voxels on the grid of this scan as the viewer counts."""
    model, api = ready()
    api.rois = Rois()
    kept = run(model)
    api.open_nifti("/nowhere/other.nii.gz")
    api.rois.draw(api, box(BOX_A[:2] + (slice(3, 6),)))
    (drawn,) = api.rois.list()
    shape = model._four_grid(kept)[0]
    assert window_model_analysis.roi_voxels(drawn, shape).sum() == drawn["n"]
    found = curves_of(model, "roi")
    assert found["fit"] is None and found["line"] == "Requires: scan 12 in the viewer"
    assert ("roi", "ROI", found["line"]) in model.curve_options()["curves"]
    # this scan again: the viewer does not list it any more
    api.rois.other_image()
    api.look_at(12)
    found = curves(model)
    assert found["fit"] is None and found["line"] == "Requires: ROI drawn in the viewer"


def test_a_roi_of_another_scan_with_the_same_grid(ready, monkeypatch):
    """It marks the same place: the curve is that of the scan in the window, with its values."""
    model, api = ready()
    api.rois = Rois()
    kept, key, own = run(model), model.key, api.data
    # scan 15: the same grid, other values. Shifted by 5 volumes, not reversed in time: with the
    # volumes at their middles the reversed responses fall almost on the responses themselves
    other = (3.0 * np.roll(planted(), 5, axis=3)).astype(np.float32)
    monkeypatch.setattr(made, "series", lambda: other)
    drawn_at = (slice(6, 9), slice(8, 11), slice(3, 6))
    api.data, api.scan = other, 15  # the viewer shows it already, its event is still to come
    api.rois.draw(api, box(drawn_at))
    found = curves_of(model, "roi")
    assert found["fit"] is None and found["line"] == "Requires: scan 12 in the viewer"
    api.look_at(15)
    assert model.key != key and model.glm_result() is None and curves(model) is None
    prepare(model)
    second = run(model)
    there = curves_of(model, "roi")
    assert_curves(model, there, box_on(second, drawn_at) & second.mask)
    # back to the first scan: the viewer still lists the ROI, for the grid is the same
    api.data = own
    api.look_at(12)
    assert model.key == key and model.glm_result() is kept
    here = curves_of(model, "roi")
    assert here["title"].startswith("ROI 1, ")
    assert_curves(model, here, box_on(kept, drawn_at) & kept.mask)
    mine = kept.result.series[here["where"]].astype(float).mean(axis=0)
    theirs = second.result.series[there["where"]].astype(float).mean(axis=0)
    assert 2.5 < theirs.mean() / mine.mean() < 3.5
    assert here["fit"].record["mean"] == pytest.approx(mine[kept.result.keep].mean())
    assert np.nanmax(np.abs(here["fit"].series - there["fit"].series)) > 1.0


def test_roi_voxels_are_those_of_the_viewer():
    shape = (9, 8, 5)
    roi = {"id": "R1", "shape": "ellipse", "axis": 1, "index": 0, "thickness": 3,
           "geometry": [4.0, 2.0, 2.5, 1.5], "n": 0}
    hand = np.zeros(shape, dtype=bool)
    for x, y, z in np.ndindex(shape):  # the first of the three slices is outside the image
        hand[x, y, z] = y <= 1 and ((x - 4) / 2.5) ** 2 + ((z - 2) / 1.5) ** 2 <= 1
    roi["n"] = int(hand.sum())
    assert np.array_equal(window_model_analysis.roi_voxels(roi, shape), hand)
    for other in (dict(roi, index=4), dict(roi, index=20)):  # three slices, none
        with pytest.raises(ValueError, match="another image"):
            window_model_analysis.roi_voxels(other, shape)
    with pytest.raises(ValueError, match="another image"):
        window_model_analysis.roi_voxels(roi, (9, 1, 5))
    # two slices at the other end: as many voxels, and a ROI like any other of this grid
    found = window_model_analysis.roi_voxels(dict(roi, index=7), shape)
    assert np.array_equal(found, hand[:, ::-1])


def test_a_large_place_is_made_in_a_thread(with_atlas, monkeypatch):
    """The window works on and shows the former curves, and what was chosen last comes last."""
    model, api = with_atlas()
    model.show_cluster(0)
    first, real, threads, go_on = curves(model), window_model_analysis.place_curves, [], (
        threading.Event())

    def held(result, where):
        threads.append(threading.current_thread())
        assert go_on.wait(20)
        return real(result, where)

    monkeypatch.setattr(window_model_analysis, "place_curves", held)
    monkeypatch.setattr(window_model_analysis, "_AT_ONCE", 100 * N)  # a region is above it
    model.set_glm_view("region", "1")
    model.set_glm_view("curves", "region")
    assert curves(model) is first and model.busy.startswith("Making the curves of cortex")
    model.set_glm_view("region", "2")
    assert curves(model) is first and len(threads) == 1  # one at a time
    go_on.set()
    model.wait()
    assert model.glm_curves()["title"].startswith("cortex, ")
    curves(model)
    model.wait()
    assert model.glm_curves()["title"].startswith("thalamus, ") and not model.busy
    assert threading.main_thread() not in threads
    go_on.clear()
    model.set_glm_view("region", "1")
    curves(model)
    model.cancel()
    go_on.set()
    model.wait()
    assert model.glm_curves()["title"].startswith("thalamus, ")
    api.events.emit("crosshair_changed")
    curves(model)
    model.wait()
    assert model.glm_curves()["title"].startswith("cortex, ")


def test_a_region_of_5000_voxels_is_quick():
    """Its computing alone, under 0.3 s on 430 volumes; in the window it is done in a thread."""
    volumes, shape, affine = 430, (60, 60, 8), np.diag([0.2, 0.2, 0.5, 1.0])
    mask = np.zeros(shape, dtype=bool)
    mask[5:55, 5:55, 3:5] = True
    assert mask.sum() == 5000 and 5000 * volumes > window_model_analysis._AT_ONCE
    data = np.random.default_rng(0).normal(1000.0, 5.0, shape + (volumes,)).astype(np.float32)
    pre = steps.preprocess(data, affine, steps.PreprocessSettings(
        "task", TR, motion=False, smooth_mm=0.0, filter_kind="high", low=0.005), mask=mask)
    result = analysis.run_task(
        pre, affine, mask, analysis.TaskSettings(correction="none", average=False),
        [{"onset": float(t), "duration": 20.0, "trial_type": "a"} for t in range(60, 800, 80)])
    took = []
    for _ in range(5):
        start = time.perf_counter()
        window_model_analysis.place_curves(result, mask)
        took.append(time.perf_counter() - start)
    assert min(took) < 0.3, took


def test_keep_takes_the_shown_curves_once(with_atlas):
    """C5, before the save."""
    model, _api = with_atlas()
    kept = model.glm_result()
    found = curves_of(model, "region", "1")
    assert not model.curves_kept()
    for _ in range(2):
        model.keep_curves(True)
    (one,) = kept.places
    assert model.curves_kept() and one.place == "cortex" and one.voxels == found["where"].sum()
    rows = [row for row in one.rows if row[2] == "a"]
    curve = found["around"].conditions["a"]
    assert np.allclose([row[3] for row in rows], found["around"].time)
    assert np.allclose([row[4:6] for row in rows], np.stack([curve["mean"], curve["sem"]], axis=1))
    assert [row[6] for row in rows] == curve["n"].tolist()
    curves_of(model, "region", "2")
    assert not model.curves_kept()
    model.keep_curves(True)
    assert [one.place for one in kept.places] == ["cortex", "thalamus"]
    assert "curves of 2 places too: cortex; thalamus." in model.output_line()
    curves_of(model, "region", "1")
    model.keep_curves(False)
    assert [one.place for one in kept.places] == ["thalamus"] and not model.curves_kept()


# -- the choices of the earlier tab ------------------------------------------------

def test_the_defaults_give_the_numbers_of_before(ready):
    """G1: bit for bit what the modules gave before there was a choice: a fit of the run, both
    sides, and no trace of the new choices but their settings."""
    model, _api = ready()
    kept = run(model).result
    s = kept.settings
    assert s.two_sided is True and s.averaged is False
    assert (s.connectivity, s.n_sim) == (26, 1000)
    series, _affine = window_model_analysis.read_preprocessed(
        model.session.step("preprocess")["files"][0])
    fit = glm.fit_glm_4d(series.series, kept.mask, kept.model.X, keep=kept.keep)
    threshold = float(stats.norm_isf(s.p / 2.0))
    size = clusters.extent_threshold(kept.mask, threshold, fwhm_vox=kept.fwhm,
                                     alpha=s.cluster_alpha, n_sim=s.n_sim, seed=s.seed)["k"]
    assert (kept.threshold, kept.min_cluster) == (threshold, size)
    for name, c in kept.model.vectors.items():
        found = glm.contrast_maps(fit, kept.mask, c)
        p = np.ones(kept.mask.shape)
        p[kept.mask] = np.minimum(
            2.0 * np.asarray(stats.t_sf(np.abs(found["t"][kept.mask]), fit.dof)), 1.0)
        grid, rows = clusters.find_clusters(found["z"], threshold, min_size=size, mask=kept.mask,
                                            voxel_size=kept.voxel)
        for kind, values in (("t", found["t"]), ("z", found["z"]), ("p", p), (
                "effect", glm.percent_effect(fit, c, kept.mask)["effect"])):
            np.testing.assert_array_equal(kept.maps[name][kind], values, kind)
        np.testing.assert_array_equal(kept.clusters[name]["labels"], grid)
        assert [row["size"] for row in kept.clusters[name]["table"]] == [
            row["size"] for row in rows]
    assert set(kept.record["modules"]) == {"task_model", "glm", "clusters", "peri_event"}
    assert set(kept.record["modules"]["glm"]) == {"ar1", "dof", "fwhm_vox"}


def test_one_side_in_the_step(ready):
    """C1, G2: the choice is locked with the result, and is said."""
    model, api = ready()
    kept = run(model)
    assert (kept.result.clusters["a > b"]["labels"][BOX_B] > 0).any()
    before = model.glm_fields()
    assert model.set_glm_field("two_sided", False)  # locked: it says why not
    assert model.glm_fields() == before and model.glm_result() is kept
    assert model.reset("glm") == "" and model.set_glm_field("two_sided", False) == ""
    assert model.set_glm_field("two_sided", "no").startswith("Not taken: ")
    model.set_glm_view("compare", "a > b")
    one = run(model).result
    assert one.threshold < kept.result.threshold and not one.settings.two_sided
    assert not (one.clusters["a > b"]["labels"][BOX_B] > 0).any()
    np.testing.assert_array_equal(one.maps["a > b"]["z"], kept.result.maps["a > b"]["z"])
    (layer,) = maps(api)
    assert not (layer["data"] < 0).any()
    assert "One-sided: only above 0" in model.glm_lines()
    assert "the same below 0" not in model.glm_lines()


@pytest.mark.parametrize("name, value", [("correction", "none"), ("two_sided", False),
                                         ("averaged", True), ("connectivity", 6),
                                         ("n_sim", 200)])
def test_a_changed_choice_needs_a_new_run(ready, name, value):
    """G5: the new choices do what the correction does."""
    assert name in session.CHANGES
    model, _api = ready()
    run(model)
    held = model._loaded.steps
    assert held.holds(model.key, "glm") and model.reset("glm") == ""
    assert model.set_glm_field(name, value) == "" and model.glm_result() is None
    kept = run(model)
    assert getattr(kept.result.settings, name) == value
    assert held.get(model.key, "glm")["choices"][name] == value


def test_the_p_of_a_cluster_from_the_simulations():
    """D2: (1 + number at least as large) / (1 + number of simulations)."""
    largest = np.array([0, 1, 3, 5])
    assert clusters.simulated_p(3, largest) == 3 / 5
    assert clusters.simulated_p(6, largest) == 1 / 5
    assert clusters.simulated_p(0, largest) == 1.0


@pytest.mark.parametrize("connectivity, sizes", [(6, [27, 27, 27]), (18, [54, 27]), (26, [81])])
def test_connectivity_and_simulations_hold_for_clusters_and_size(monkeypatch, connectivity, sizes):
    """D1, D2: three blocks, the second at an edge of the first, the third at a corner of the
    second. Without a simulation there is no p."""
    z = np.zeros((14, 14, 14))
    z[1:4, 1:4, 1:4] = z[4:7, 4:7, 1:4] = z[7:10, 7:10, 4:7] = 8.0
    mask = np.ones(z.shape, dtype=bool)
    seen, real = [], clusters.extent_threshold

    def spy(*args, **kwargs):
        seen.append((kwargs["connectivity"], kwargs["n_sim"], real(*args, **kwargs)))
        return seen[-1][2]

    monkeypatch.setattr(clusters, "extent_threshold", spy)

    def made_of(**settings):
        s = analysis.TaskSettings(connectivity=connectivity, **settings)
        return analysis._clusters_of({"a": {"z": z}}, mask, (1.0, 1.0, 1.0), None, None,
                                     (0.0, 0.0, 0.0), s, {}, None, None)

    out, _threshold, _size, record = made_of(n_sim=40)
    assert [(c, n) for c, n, _found in seen] == [(connectivity, 40)]
    rows = out["a"]["table"]
    assert [row["size"] for row in rows] == sizes
    largest = seen[0][2]["max_sizes"]
    for row in rows:
        assert row["p_fwe"] == (1 + int((largest >= row["size"]).sum())) / 41 == 1 / 41
    assert record["tables"]["a"][0]["p_fwe"] == rows[0]["p_fwe"]
    for without in (dict(correction="none"), dict(min_cluster=5)):
        assert not any("p_fwe" in row for row in made_of(**without)[0]["a"]["table"])


@pytest.mark.parametrize("wrong", [0, 8, 27, "26", True, 6.5])
def test_a_connectivity_that_is_not_one_is_refused(wrong):
    """G3: in plain words."""
    with pytest.raises(ValueError, match="connectivity.*6, 18 or 26"):
        analysis.TaskSettings(connectivity=wrong)


def test_connectivity_and_simulations_in_the_step(ready):
    """D1, D2, G2: the two settings of step 4, the p of the table and what the report says."""
    from brkraw_fmri import window_model_output

    model, _api = ready()
    fields = model.glm_fields()
    assert (fields["connectivity"], fields["n_sim"]) == (26, 1000)
    assert [value for value, _text in model.glm_options()["connectivity"]] == [6, 18, 26]
    for wrong in ("0", "x", "-3", "1.5", ""):
        assert model.set_glm_field("n_sim", wrong) == "Simulations: a whole number of 1 or more"
    assert model.set_glm_field("connectivity", 8).startswith("Not taken: ")
    assert model.set_glm_field("n_sim", " 199 ") == ""
    assert model.set_glm_field("connectivity", 6) == ""
    result = run(model).result
    assert (result.settings.connectivity, result.settings.n_sim) == (6, 199)
    record = result.record
    assert record["settings"]["connectivity"] == 6 and record["settings"]["n_sim"] == 199
    assert window_model_output._simulation_facts(result) == [("Simulations", "199")]
    largest = clusters.extent_threshold(
        result.mask, result.threshold, fwhm_vox=result.fwhm, connectivity=6,
        alpha=result.settings.cluster_alpha, n_sim=199, seed=result.settings.seed)["max_sizes"]
    rows = model.glm_table()
    assert rows
    for row in rows:
        assert row["p_fwe"] == (1 + int((largest >= row["size"]).sum())) / 200
        assert window_model_analysis.cluster_texts(row)[4] == "%.2g" % row["p_fwe"]
    assert model.reset("glm") == "" and model.set_glm_field("correction", "none") == ""
    result = run(model).result
    assert window_model_output._simulation_facts(result) == [("Simulations", "199, not used")]
    rows = model.glm_table()
    assert rows and {window_model_analysis.cluster_texts(row)[4] for row in rows} == {""}


def test_the_averaged_block_in_the_step(ready):
    """C2: the planted effects come back, the step says what p rests on, the curves are of it."""
    model, api = ready()
    assert model.set_glm_field("averaged", True) == ""
    kept = run(model)
    effect = kept.result.maps["a > rest"]["effect"]
    assert np.nanmean(effect[BOX_A]) == pytest.approx(5.0, abs=1.0)
    for _ in range(2):
        assert "Averaged block: p is no test over the whole run" in model.glm_lines()
    (told,) = [text for text in api.logged if "averaged block" in text]
    assert analysis.AVERAGED_NOTE in told
    model.show_cluster(0)
    found = curves(model)
    assert window_model_analysis.run_title(found) == "Averaged blocks, one after another"
    for name in "ab":
        own = found["turn"] == name
        np.testing.assert_allclose(found["fit"].fitted[own],
                                   found["model"].conditions[name]["mean"])
        np.testing.assert_allclose(found["fit"].series[own],
                                   found["around"].conditions[name]["mean"], atol=1e-3)
    assert sorted(set(found["turn"])) == ["", "a", "b"]
    model.keep_curves(True)
    assert len(kept.places) == 1


def test_more_maps(ready):
    """C3: -log10 p in the clusters, the maps of the whole model in all voxels used."""
    model, api = ready()
    kept = run(model)
    result = kept.result
    passed = result.clusters["a > rest"]["labels"] > 0
    model.set_glm_view("map", "log10p")
    (layer,) = maps(api)
    assert np.array_equal(np.isfinite(layer["data"]), passed)
    assert layer["name"] == "GLM -log10 p: a > rest" and layer["cmap"] == "hot"
    p = result.maps["a > rest"]["p"][passed]
    good = p > 1e-300
    np.testing.assert_allclose(layer["data"][passed][good], -np.log10(p[good]), rtol=1e-6)
    assert not layer["negative"]
    for what in ("r2", "residual_sd"):
        model.set_glm_view("map", what)
        (layer,) = maps(api)
        shown = np.isfinite(layer["data"])
        assert np.array_equal(shown, result.mask) and "whole model" in layer["name"]
        np.testing.assert_allclose(layer["data"][shown], result.more_maps[what][shown], rtol=1e-6)
        assert layer["window"][0] < layer["window"][1]
    assert model.glm_result() is kept
    # a result without them (saved before) says so and has no layer
    del result.more_maps["r2"]
    model.set_glm_view("map", "r2")
    assert not maps(api) and "R2: not in this save, run the GLM again" in model.glm_lines()


def test_the_curve_of_the_response(ready):
    """C4: the picture is the kernel that goes into the design, scaled and sampled as there."""
    model, _api = ready()
    seen = 0
    for name, _text in model.glm_options()["response"]:
        assert model.set_glm_field("response", name) == ""
        response_ = model._glm_settings().response
        spec, curve = hrf.make(response_["name"], response_["params"]), model.response_curve()
        if spec.name in ("fir", "boxcar"):
            assert curve is None
            continue
        seen += 1
        for one, other in zip(curve, spec.kernel(TR)):
            np.testing.assert_array_equal(one, other)
        assert curve[0][0] == 0 and curve[1].max() > 0
    assert seen >= 2


def shown_maps(model):
    return [(one["compare"], one["map"]) for one in model.glm_shown()]


def test_several_maps_at_the_same_time(ready):
    """C5: each has its layer and colors; one alone is drawn or taken away, the others stay."""
    model, api = ready()
    assert model.glm_shown() == []
    kept = run(model)
    assert shown_maps(model) == [("a > rest", "z")]
    model.set_glm_view("keep", "")
    model.set_glm_view("keep", "")  # once is enough
    (first,) = maps(api)
    assert shown_maps(model) == [("a > rest", "z")] and model.glm_shown()[0]["beside"]
    model.set_glm_view("compare", "b > rest")
    assert len(maps(api)) == 2 and any(one is first for one in maps(api))  # not drawn again
    model.set_glm_view("keep", "")
    model.set_glm_view("map", "r2")
    layers = {layer["name"]: layer for layer in maps(api)}
    assert set(layers) == {"GLM z: a > rest", "GLM z: b > rest", "GLM R2, whole model"}
    assert len({layer["cmap"] for layer in layers.values()}) == 3
    assert layers["GLM z: a > rest"] is first and first["cmap"] == "autumn"
    for one in model.glm_shown():
        layer = layers["GLM " + one["text"]]
        assert layer["cmap"] in one["about"] and "%.3g to %.3g" % layer["window"] in one["about"]
    model.set_glm_view("compare", "a > rest")  # the map of the whole model is the same one
    assert len(maps(api)) == 3

    model.set_glm_view("away", ("a > rest", "z"))
    assert {layer["name"] for layer in maps(api)} == set(layers) - {"GLM z: a > rest"}
    model.set_glm_view("away", ("b > rest", "r2"))  # of the whole model: of any comparison
    assert [layer["name"] for layer in maps(api)] == ["GLM z: b > rest"]
    assert "No map on the scan: choose one" in model.glm_lines() and model.glm_table()
    model.set_glm_view("away", ("b > rest", "z"))
    assert not maps(api) and model.glm_shown() == [] and model.glm_result() is kept
    model.set_glm_view("map", "z")
    assert [layer["name"] for layer in maps(api)] == ["GLM z: a > rest"]


def test_kept_maps_follow_the_scan_and_the_result(ready):
    model, api = ready()
    run(model)
    model.set_glm_view("keep", "")
    model.set_glm_view("compare", "b > rest")
    before, first = sorted((v["name"], v["data"].tobytes()) for v in maps(api)), model.key
    model.choose(model.scans()[1][0])
    assert model.key != first and not maps(api) and not model._four_beside
    model.choose(first)
    assert sorted((v["name"], v["data"].tobytes()) for v in maps(api)) == before
    model.set_glm_view("smallest", "99999")  # it is of every map
    assert not maps(api) and [one["about"] for one in model.glm_shown()] == ["No voxel"] * 2
    model.set_glm_view("smallest", "")
    assert len(maps(api)) == 2
    lid = next(lid for lid, v in api.layers.items.items() if v["name"] == "GLM z: a > rest")
    del api.layers.items[lid]  # taken away in the viewer: drawn again with the next change
    model.changed()
    assert len(maps(api)) == 2
    assert model.reset("glm") == "" and not maps(api)


def test_task_maps_leave_with_an_image_of_another(ready):
    model, api = ready(motion=True)
    run(model)
    model.set_glm_view("keep", "")
    model.set_glm_view("compare", "b > rest")
    before = sorted(v["name"] for v in maps(api))
    assert len(before) == 2
    data, affine = api.layers.get_image()  # the grid of the shown scan
    own = api.layers.add_overlay(np.zeros(data.shape[:3]), affine, name="mine", kind="image")
    api.show_derived(api.data[..., 0], made.AFFINE, name="Template")
    assert not maps(api) and not model._four_beside and own in api.layers.items
    api.close_derived()
    assert sorted(v["name"] for v in maps(api)) == before and own in api.layers.items

    # over the images of the window itself the maps stay
    model.show_result()
    assert api.derived_name == "Preprocessed" and len(maps(api)) == 2
    model.close_result()
    model.show_motion()
    model.wait(120)
    assert model.shown_motion() and len(maps(api)) == 2, model.message2
    model.close_motion()
    model.show_average("b")
    model.wait(120)
    assert model.shown_average() and len(maps(api)) == 2, model.message4


# -- with Tk -----------------------------------------------------------------------

def _display():
    if tk is None:
        return False
    try:
        tk.Tk().destroy()
    except tk.TclError:
        return False
    return True


if tk is not None:
    needs_display = pytest.mark.skipif(not _display(), reason="no display")

    @needs_display
    def test_connectivity_and_simulations_in_the_window(data, steps_window):  # noqa: F811
        """G4: both under "More options"; the table has p (FWE) and is not wider."""
        root, view, _api = steps_window()
        view.mode_buttons[0].invoke()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        box_, field = view.glm_connectivity.box, view.glm_n_sim
        assert not box_.winfo_ismapped()
        view.glm_more_button.invoke()
        root.update()
        assert box_.winfo_ismapped() and field.entry.winfo_ismapped()
        assert box_.get() == "26 neighbors" and field.var.get() == "1000"
        for widget in view.glm_more.winfo_children():
            assert widget.winfo_reqwidth() <= widget.winfo_width()
        field.var.set("0")
        field.commit()
        root.update()
        assert "Simulations: a whole number" in view.glm_text.cget("text")
        view.glm_run.invoke()  # not with a number that is not taken
        assert not view.model.step_busy and view.model.glm_result() is None
        tree = view.glm_tree
        assert tree.heading("p_fwe", "text") == "p (FWE)"
        # not the column widths on screen: the table is placed in a holder of fixed width, and Tk
        # stretches the columns to fill it, which asks for nothing and widens nothing
        assert view.glm_holder.winfo_reqwidth() <= view.px(280) + 2
        assert sum(width for _name, _text, width in window_analysis._TABLE) <= 280

    @needs_display
    def test_the_step_in_the_window(data, steps_window, monkeypatch):  # noqa: F811
        root, view, api = steps_window()
        open_part(root, view, "four")
        shown = [w.cget("text") for w in (view.glm_missing, view.parts["four"]["closed"])]
        assert "Requires: 2 Preprocess" in shown  # resting state
        view.mode_buttons[0].invoke()
        root.update()
        # the line of a closed part is the window's own, as for every step
        assert view.parts["four"]["closed"].cget("text") == "Requires: events, 2 Preprocess"
        assert not view.glm_form.winfo_ismapped()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        assert view.glm_choices["response"].box.instate(["!disabled"])
        view.glm_p.var.set("2")
        view.glm_p.commit()
        root.update()
        assert "p: above 0, below 1" in view.glm_text.cget("text")
        view.glm_run.invoke()  # not with a p that is not taken
        assert not view.model.step_busy and view.model.glm_result() is None
        view.glm_p.var.set("0.001")
        view.glm_p.commit()
        root.update()
        assert view.glm_form.winfo_ismapped() and not view.glm_missing.winfo_ismapped()
        assert not view.glm_clusters.winfo_ismapped()
        view.glm_run.invoke()
        view.model.wait(120)
        finish(root, view)
        # the events are close together, which is a warning
        assert view.parts["four"]["word"].cget("text") == "look at it", view.glm_text.cget("text")
        assert len(maps(api)) == 1 and view.glm_clusters.winfo_ismapped()
        assert "voxels with signal" in view.glm_text.cget("text")
        rows = view.glm_tree.get_children()
        assert len(rows) == len(view.model.glm_table())
        view.glm_tree.selection_set(rows[0])
        root.update()
        assert api.view.crosshair == view.model.glm_table()[0]["at"]
        end = time.monotonic() + 10
        while view.curves_canvas is None:
            assert time.monotonic() < end, view.curves_text.cget("text")
            root.update()
            time.sleep(0.02)
        assert len(view.curves_canvas.figure.axes) == 2
        line = view.curves_canvas.figure.axes[0].lines[0].get_xdata()
        # from 6 s before to 30 s after the event; the points are the middles of volumes of 2 s
        assert (line[0], line[-1]) == (-5.0, 29.0)
        assert "Voxel" in view.curves_text.cget("text")
        for label in [w for w in view.glm_form.winfo_children() if w.winfo_ismapped()]:
            assert label.winfo_reqwidth() <= label.winfo_width()
        # J4: a locked step looks locked, what only shows the result stays active
        choices = view.glm_choices
        for widget in (choices["response"].box, choices["correction"].box, view.glm_p.entry,
                       view.glm_run):
            assert widget.instate(["disabled"])
        for widget in (choices["compare"].box, choices["map"].box, view.parts["four"]["reset"]):
            assert widget.instate(["!disabled"])
        asked = []
        monkeypatch.setattr(window.messagebox, "askokcancel",
                            lambda title, text, **k: asked.append(text) or len(asked) > 1)
        press(root, view, "four", "reset")
        assert len(maps(api)) == 1 and "4  GLM" in asked[0]  # said no
        press(root, view, "four", "reset")
        assert not maps(api) and view.curves_frame is None and view.model.can_show()
        assert view.glm_run.instate(["!disabled"]) and view.glm_p.entry.instate(["!disabled"])
        assert not view.glm_clusters.winfo_ismapped()
        root.destroy()
        assert view.closed and not maps(api)

    @needs_display
    @pytest.mark.parametrize("scaling", [96.0 / 72.0, 2 * 96.0 / 72.0])
    def test_the_choices_of_the_earlier_tab_in_the_window(data, steps_window, scaling):  # noqa: F811
        """G4, C4, C5: under "More options", nothing cut at 100 and 200 %, the panel not wider."""
        root, view, api = steps_window(scaling)
        view.mode_buttons[0].invoke()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        body = view.parts["four"]["body"]
        field = view.glm_choices["map"].box.winfo_reqwidth()
        usual = view.names_width + field + view.px(8)

        def whole():
            settle(root)
            check_layout(view, body)
            tree = view.glm_clusters.winfo_reqwidth()
            for one, limit in ((view.response_picture, field), (view.glm_more, usual),
                               (view.glm_maps, max(usual, tree))):
                assert one.winfo_reqwidth() <= limit, str(one)

        whole()
        picture = view.response_picture
        assert picture.winfo_ismapped() and len(picture.find_withtag("response")) == 1
        points = picture.coords("response")
        time_, values = view.model.response_curve()
        assert len(points) == 2 * time_.size
        assert np.argmin(points[1::2]) == values.argmax()  # y points down
        assert min(points) >= 0 and max(points[1::2]) <= int(picture.cget("height"))
        assert max(points[::2]) <= int(picture.cget("width"))
        assert view.glm_more_button.cget("text") == "\u25b8 More options"
        assert not view.glm_more.winfo_ismapped()
        view.glm_more_button.invoke()
        whole()
        assert view.glm_more_button.cget("text") == "\u25be More options"
        two, averaged = (view.glm_checks[n] for n in ("two_sided", "averaged"))
        assert two[1].get() and not averaged[1].get()
        assert "no test over the whole run" in averaged[0].tooltip_text
        averaged[0].invoke()
        two[0].invoke()
        assert view.model.glm_fields()["averaged"] and not view.model.glm_fields()["two_sided"]
        assert view.glm_keep.instate(["disabled"])
        view.glm_run.invoke()
        view.model.wait(120)
        finish(root, view)
        assert len(maps(api)) == 1, view.glm_text.cget("text")
        assert two[0].instate(["disabled"]) and averaged[0].instate(["disabled"])
        assert "Averaged block" in view.glm_text.cget("text")
        whole()

        view.glm_keep.invoke()
        assert view.glm_keep.instate(["disabled"])
        view._on_glm_choice("compare", "b > rest")
        view.glm_keep.invoke()
        view._on_glm_choice("map", "residual_sd")
        whole()
        texts = [name.cget("text") for name, _about, _button in view.glm_map_rows]
        assert texts == [one["text"] for one in view.model.glm_shown()] and len(texts) == 3
        assert len(maps(api)) == 3
        view.glm_map_rows[0][2].invoke()
        whole()
        assert len(view.glm_map_rows) == len(maps(api)) == 2
        view.glm_map_rows[1][2].invoke()
        assert view.glm_keep.cget("text") == "Show map" and len(maps(api)) == 1
        whole()
        view.glm_keep.invoke()
        assert view.glm_keep.cget("text") == "Keep map" and len(maps(api)) == 2
        assert view.model.reset("glm") == ""
        view.refresh()
        settle(root)
        assert not view.glm_maps.winfo_ismapped() and not view.glm_map_rows
        root.destroy()
        assert view.closed and not maps(api) and not view.glm_checks

    def test_the_title_of_the_plots_follows_the_result(ready):
        """A figure that is there takes the values of a GLM on the averaged block, and its title."""
        figure = pytest.importorskip("matplotlib.figure").Figure()
        model, _api = ready()
        for averaged, title in ((False, "Whole run"), (True, "Averaged blocks, one after another")):
            assert model.set_glm_field("averaged", averaged) == ""
            run(model)
            model.show_cluster(0)
            data_ = curves(model)
            if not averaged:
                window_analysis.AnalysisBodies._draw_curves(None, figure, data_)
            else:
                assert window_analysis.AnalysisBodies._update_curves(None, figure, data_)
            assert [axes.get_title() for axes in figure.axes] == ["Event average", title]
            assert model.reset("glm") == ""

    def drawn(data):
        """The two plots of curves, drawn without a window."""
        figure = pytest.importorskip("matplotlib.figure").Figure()
        window_analysis.AnalysisBodies._draw_curves(None, figure, data)
        return figure.axes

    def looks(axes):
        return [(line.get_color(), line.get_linewidth()) for line in axes.lines]

    @pytest.mark.parametrize("several", [False, True])
    def test_both_plots_compare_measured_and_fitted(ready, several):
        """C7: the same colors in both, one per condition where there are several."""
        model, _api = ready()
        if not several:
            prepare(model, events=[e for e in EVENTS if e["trial_type"] == "a"])
        run(model)
        model.show_cluster(0)
        data = curves(model)
        average, whole = drawn(data)
        names = ["a", "b"] if several else ["a"]
        for number, name in enumerate(names):
            mean, fitted = average.lines[2 * number:2 * number + 2]
            np.testing.assert_array_equal(mean.get_ydata(), data["around"].conditions[name]["mean"])
            np.testing.assert_array_equal(fitted.get_ydata(), data["model"].conditions[name]["mean"])
        assert [axes.get_title() for axes in (average, whole)] == ["Event average", "Whole run"]
        assert [[text.get_text() for text in axes.get_legend().get_texts()]
                for axes in (average, whole)] == [
            ["a measured", "a fitted", "b measured", "b fitted"] if several
            else ["measured", "fitted"], ["measured", "fitted"]]
        np.testing.assert_array_equal(whole.lines[0].get_ydata(), data["fit"].series)
        np.testing.assert_array_equal(whole.lines[1].get_ydata(), data["fit"].fitted)
        if not several:
            assert looks(average) == looks(whole) and len(set(looks(whole))) == 2
            return
        assert looks(whole)[2:] == looks(average)
        assert len({color for color, _width in looks(average)}) == 2
        at = data["fit"].time
        inside = np.isfinite(whole.lines[3].get_ydata())  # of "a": its events, not those of "b"
        assert inside[(at > 20) & (at < 34)].all() and not inside[(at > 40) & (at < 58)].any()

    @pytest.mark.parametrize("count", [1, 6, 7, 12])
    def test_no_two_conditions_share_a_color(count):
        """In both plots, against each other and against the curves of the whole run."""
        names = ["c%02d" % n for n in range(count)]
        colors = window_analysis.curve_colors(names)
        assert list(colors) == names
        assert len({fitted for _measured, fitted in colors.values()}) == count
        if count == 1:
            assert colors == {"c00": ("#8a8a8a", "#d95f1e")}
        elif count == 6:
            assert [pair[0] for pair in colors.values()] == [
                "#d95f1e", "#2a78d6", "#14a514", "#8e44ad", "#b8860b", "#008b8b"]
        else:  # evenly spaced hues
            hues = [colorsys.rgb_to_hsv(*(int(color[n:n + 2], 16) / 255 for n in (1, 3, 5)))[0]
                    for color, _fitted in colors.values()]
            np.testing.assert_allclose(hues, np.arange(count) / count, atol=0.01)
        at, whole = np.arange(5.0), np.arange(float(count))
        curve = {name: {"mean": at, "sem": at, "used": 2} for name in names}
        average, run = drawn({
            "around": SimpleNamespace(time=at, conditions=curve),
            "model": SimpleNamespace(conditions=curve), "turn": np.array(names),
            "fit": SimpleNamespace(time=whole, series=whole, fitted=whole),
            "kept": SimpleNamespace(result=SimpleNamespace(
                model=SimpleNamespace(events=[{"duration": 1.0}])))})
        pairs = [(a.get_color(), b.get_color())
                 for a, b in zip(average.lines[::2], average.lines[1::2])]
        assert pairs == list(colors.values())
        shown = [line.get_color() for line in run.lines]
        if count > 1:
            assert shown[2:] == [color for pair in pairs for color in pair]
            assert len(set(shown)) == count + 2
        else:
            assert shown == list(pairs[0])

    @pytest.mark.parametrize("several", [False, True])
    def test_other_values_in_the_plots_that_are_there(ready, several):
        """The lines get the new values: the same picture as one drawn anew, to the pixel."""
        figure_of = pytest.importorskip("matplotlib.figure").Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        model, _api = ready()
        if not several:
            prepare(model, events=[e for e in EVENTS if e["trial_type"] == "a"])
        run(model)
        model.show_cluster(0)
        first = curves(model)
        second = curves_of(model, "cluster")
        assert first["same"] != second["same"]
        view, pictures, limits = window_analysis.AnalysisBodies(), [], []
        for steps_of in ((first, second), (second,)):
            figure = figure_of(figsize=(5, 5))
            canvas = FigureCanvasAgg(figure)
            for number, data in enumerate(steps_of):
                assert view._update_curves(figure, data) is (number > 0)
                if not number:
                    view._draw_curves(figure, data)
                canvas.draw()
            pictures.append(np.array(canvas.buffer_rgba()))
            limits.append([axes.axis() for axes in figure.axes])
        assert limits[0] == limits[1]
        np.testing.assert_array_equal(*pictures)
        figure.clear()  # as for the picture of another step
        assert not view._update_curves(figure, first)

    def test_a_point_without_a_value_is_a_gap(ready):
        """Events between two volumes: no point at -1 s, in new plots and in those that are there."""
        figure = pytest.importorskip("matplotlib.figure").Figure()
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        view = window_analysis.AnalysisBodies()
        for number, shift in enumerate((0.0, 0.3)):
            model, _api = ready()
            if number:
                prepare(model, events=[dict(e, onset=e["onset"] + shift) for e in EVENTS])
            run(model)
            model.show_cluster(0)
            data = curves(model)
            at = int(np.flatnonzero(np.isclose(data["around"].time, -1.0))[0])
            if number:
                assert view._update_curves(figure, data)
            else:
                view._draw_curves(figure, data)
            FigureCanvasAgg(figure).draw()
            for lines in (figure.axes[0].lines, drawn(data)[0].lines):
                assert len(lines) == 4  # measured and fitted of two conditions
                for line in lines:
                    gap = np.isnan(np.asarray(line.get_ydata(), dtype=float))
                    assert np.flatnonzero(gap).tolist() == [at] * number
            assert np.isfinite([axes.axis() for axes in figure.axes]).all()
        model.keep_curves(True)
        (one,) = model.glm_result().places
        rows = [row for row in one.rows if row[2] == "a"]
        assert rows[at][6] == 0 and np.isnan([rows[at][n] for n in (4, 5, 7)]).all()
        assert [row[6] for row in rows] == data["around"].conditions["a"]["n"].tolist()

    @needs_display
    @pytest.mark.parametrize("scaling", [1.0, 2.0])
    def test_the_place_of_the_curves_in_the_window(data, steps_window, scaling):  # noqa: F811
        root, view, api = steps_window(scaling)
        model = view.model
        assert model.set_events(EVENTS, model.key) == "" or model.mode == "rest"
        view.mode_buttons[0].invoke()
        assert model.set_events(EVENTS, model.key) == ""
        model.load_sources()
        finish(root, view)
        made.aligned(model)
        prepare(model)
        if not model.results_open:
            view.toggle_results()
        run(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        model.show_cluster(0)

        def settled(title):
            end = time.monotonic() + 10
            while not (model.glm_curves() and model.glm_curves()["title"].startswith(title)):
                assert time.monotonic() < end, view.curves_text.cget("text")
                root.update()
                time.sleep(0.02)
            finish(root, view)

        def check_top():
            """C4: two rows above the plots, nothing cut off."""
            root.update()
            rows = [w for w in view.curves_frame.winfo_children() if w.winfo_ismapped()]
            plots = view.curves_picture
            assert sorted(map(str, rows)) == sorted(map(str, (
                view.curves_bar, view.curves_text, plots)))
            font = view.curves_text.winfo_reqheight()
            assert font < 1.7 * view.curves_keep.winfo_reqheight()  # one line
            assert not view.curves_text.cget("text").endswith(".")
            assert view.curves_text.winfo_reqwidth() <= view.curves_text.winfo_width()
            edge = view.panel.winfo_rootx() + view._granted
            for widget in view.curves_bar.winfo_children():
                if widget.winfo_ismapped():
                    assert widget.winfo_rootx() + widget.winfo_width() <= edge, str(widget)
                    bar = view.curves_bar
                    assert widget.winfo_x() + widget.winfo_width() <= bar.winfo_width()
            row = view.curves_events
            assert row.winfo_ismapped() and len(row.winfo_children()) == 4  # two names, two boxes
            for widget in row.winfo_children():
                assert widget.winfo_ismapped(), str(widget)
                assert widget.winfo_rootx() + widget.winfo_width() <= edge, str(widget)
                assert widget.winfo_x() + widget.winfo_width() <= row.winfo_width(), str(widget)
            for widget in (view.curves_keep, view.curves_button, *row.winfo_children()):
                assert widget.winfo_width() >= widget.winfo_reqwidth(), str(widget)

        settled("Voxel")
        check_top()
        menu = view.curves_menu
        texts = [menu.entrycget(n, "label") for n in range(menu.index("end") + 1)]
        states = [str(menu.entrycget(n, "state")) for n in range(menu.index("end") + 1)]
        assert texts == ["Voxel", "Cluster", "Atlas region", "Cluster in region",
                         "ROI (Requires: ROI drawn in the viewer)"]
        assert states == ["normal"] * 4 + ["disabled"]
        assert not view.curves_region.box.winfo_ismapped()
        menu.invoke(1)
        settled("Cluster 1")
        assert view.curves_text.cget("text") == model.glm_curves()["title"]
        assert view.curves_keep.instate(["!disabled"]) and not view.curves_keep_var.get()
        view.curves_keep.invoke()
        assert model.curves_kept() and view.curves_keep_var.get()
        menu.invoke(2)
        settled("cortex")
        assert view.curves_region.box.winfo_ismapped() and not view.curves_keep_var.get()
        assert view.curves_text.cget("text") == model.glm_curves()["title"]
        assert len(view.curves_canvas.figure.axes) == 2
        check_top()
        menu.invoke(3)
        settled("Cluster 1 in cortex")
        assert view.curves_region.box.winfo_ismapped()
        check_top()
        labels, names, why = model.glm_result().regions
        long = "a region of the atlas with a name " + "that is very long " * 5
        model.glm_result().regions = (labels, {**names, 1: long}, why)
        model._glm_curve = None
        model._glm_moved()
        settled("Cluster 1 in a region")
        title, said = model.glm_curves()["title"], view.curves_text.cget("text")
        assert "..." in said and said.endswith(title[-12:])
        assert view.curves_tip.text == title + "\nNot a test"
        check_top()
        assert view.glm_parts.winfo_ismapped() and view.glm_regions.get_children()
        rows = view.glm_tree.get_children()
        view.glm_smallest.var.set("x")
        view.glm_smallest.commit()
        assert "Smallest cluster: 1 or more" in view.glm_text.cget("text")
        view.glm_smallest.var.set("100000")
        view.glm_smallest.commit()
        finish(root, view)
        assert rows and not view.glm_tree.get_children() and not maps(api)
        assert str(menu.entrycget(1, "state")) == "disabled"
        assert menu.entrycget(1, "label") == "Cluster (Requires: cluster)"
        root.destroy()
        assert view.closed

    @needs_display
    def test_a_move_of_the_crosshair_does_not_freeze_the_window(data, steps_window,  # noqa: F811
                                                                monkeypatch, capsys):
        """What the user feels: the longest time without an answer of the event loop, computing and
        drawing both plots included; 430 volumes, regions of 5000 voxels, two conditions. Of ten
        moves the median is under 0.3 s and none is above 1 s."""
        volumes, shape = 430, (62, 40, 8)
        events = [{"onset": 60.0 + 80 * n, "duration": 20.0, "trial_type": "ab"[n % 2]}
                  for n in range(10)]
        body = np.zeros(shape, dtype=np.float32)
        body[5:57, 2:38, 1:7] = 1000.0
        on = np.zeros(volumes)
        for event in events:
            at = int(event["onset"] / TR) + 2
            on[at:at + 10] = 0.03

        def series():
            noise = np.random.default_rng(0).normal(0.0, 5.0, shape + (volumes,))
            return (body[..., None] * (1.0 + on) + (body > 0)[..., None] * noise).astype(np.float32)

        monkeypatch.setattr(made, "SHAPE", shape)
        monkeypatch.setattr(made, "body", lambda shift=0: body)
        monkeypatch.setattr(made, "series", series)
        monkeypatch.setattr(made, "STUDY", {
            5: made.STUDY[5], 12: visu(slices=8, cycles=volumes, protocol="EPI task", uid="u12")})
        root, view, api = steps_window()
        model = view.model
        view.mode_buttons[0].invoke()
        prepare(model, events=events)
        kept = run(model)
        # two regions side by side; how an atlas comes on the scan is tested elsewhere
        middle = int(np.median(np.argwhere(kept.mask)[:, 0]))
        labels = np.where(np.indices(kept.mask.shape)[0] <= middle, 1, 2) * kept.mask
        kept.regions = (labels, {1: "left", 2: "right"}, "")
        grid = model._four_grid(kept)[1]
        places = []
        for n in (1, 2):
            where = np.argwhere(labels == n)
            assert len(where) >= 5000
            places.append(window_model_analysis._moved(where[len(where) // 2], kept.affine, grid))
        parts = {"computing": [], "drawing": []}

        def timed(name, real):
            def call(*args):
                start = time.perf_counter()
                try:
                    return real(*args)
                finally:
                    parts[name].append(round(time.perf_counter() - start, 3))
            return call

        monkeypatch.setattr(window_model_analysis, "place_curves",
                            timed("computing", window_model_analysis.place_curves))
        monkeypatch.setattr(view, "_show_figure", timed("drawing", view._show_figure))

        def silence(at):
            """The longest time between two answers of the event loop after a move to ``at``."""
            before, gaps, end = view._curves_drawn, [], time.monotonic() + 30
            last = [time.perf_counter(), None]  # of the last answer, of the first with new curves

            def tick():
                now = time.perf_counter()
                gaps.append(now - last[0])
                last[0] = now
                if last[1] is None and not model.busy and (
                        view._curves_drawn is not None and view._curves_drawn is not before):
                    last[1] = now
                if time.monotonic() > end or (last[1] is not None and now - last[1] > 0.2):
                    root.quit()
                else:
                    root.after(1, tick)

            root.after(1, tick)
            api.view.crosshair = at
            api.events.emit("crosshair_changed")
            root.mainloop()
            assert last[1] is not None, view.curves_text.cget("text")
            return max(gaps)

        if model.open_part != "four":
            open_part(root, view, "four")
        if not model.results_open:
            view.toggle_results()
        model.set_glm_view("curves", "region")
        silence(places[1])  # the first picture, with the import of matplotlib
        for found in parts.values():
            found.clear()
        took = []
        for n in range(10):
            took.append(round(silence(places[n % 2]), 3))
            shown = model.glm_curves()
            assert shown["title"] == "%s, %d voxels" % (
                ("left", "right")[n % 2], (labels == n % 2 + 1).sum())
            whole = view.curves_canvas.figure.axes[1].lines
            np.testing.assert_array_equal(whole[0].get_ydata(), shown["fit"].series)
            np.testing.assert_array_equal(whole[1].get_ydata(), shown["fit"].fitted)
        with capsys.disabled():  # the times are in the log also when the test passes
            print("\nwithout an answer: %s s, median %.3f, %s" % (took, np.median(took), parts))
        assert len(took) == len(parts["computing"]) == 10
        assert np.median(took) < 0.3 and max(took) <= 1.0, (took, parts)

    @needs_display
    def test_every_locked_step_is_gray(data, steps_window):  # noqa: F811
        root, view, _api = steps_window()
        prepare(view.model)
        fields = {
            "scan": [view.tr_field.entry, view.left_field.entry, view.edit_button]
            + list(view.mode_buttons),
            "mask_atlas": [view.anatomy_choice.box, view.mask_choice.box, view.atlas_button],
            "preprocess": [view.run_button, view.filter_choice.box]}
        for part, widgets in fields.items():
            if view.model.open_part != part:
                open_part(root, view, part)
            for widget in widgets:
                assert widget.instate(["disabled"]), (part, str(widget))
            assert view.parts[part]["reset"].instate(["!disabled"]), part
        assert view.show_button.instate(["!disabled"])
        assert view.model.reset("scan") == ""
        if view.model.open_part != "scan":
            open_part(root, view, "scan")
        finish(root, view)
        assert view.tr_field.entry.instate(["!disabled"])

    @pytest.fixture
    def long_scan(data, monkeypatch):
        import test_window_gui

        monkeypatch.setattr(test_window_gui, "series", planted)
        monkeypatch.setattr(test_window_gui, "VOLUMES", N)

    @needs_display
    def test_the_map_in_the_real_viewer(long_scan, viewer):  # noqa: F811
        _root, model, api = viewer
        assert model.set_tr("2", model.key) == ""
        prepare(model)
        run(model)

        def layers():
            return [li for li in api.layers.list_layers() if li.name.startswith("GLM")]

        (layer,) = layers()
        assert layer.negative and layer.window[0] > 3.0, model.glm_lines()
        turned = np.linalg.inv(made.SPACES[model._space()]) @ layer.affine
        inside = box(BOX_A)
        model.show_cluster(0)
        raw = np.linalg.inv(made.AFFINE) @ turned @ np.append(api.view.crosshair, 1.0)
        assert inside[tuple(np.rint(raw[:3]).astype(int))]
        assert np.nanmax(curves(model)["fit"].fitted) > 2.0
        model.set_glm_view("map", "percent")
        assert len(layers()) == 1 and "% change" in layers()[0].name
        model.show_result()
        assert api.derived_name == "Preprocessed" and len(layers()) == 1
        assert curves(model)["fit"] is not None
        model.close_result()
        assert len(layers()) == 1
        assert model.reset("glm") == "" and not layers()


    @needs_display
    def test_the_timecourse_panel_of_the_viewer_follows_beside_the_curves(  # noqa: F811
            long_scan, viewer, monkeypatch):
        """C6, C7: the viewer's own panel is not touched and works while the window shows curves."""
        from brkraw_viewer.app.workers import convert_worker
        from brkraw_viewer.app.workers.protocol import TimecourseRequest

        root, model, api = viewer
        model.close()  # the window has its own
        ctrl, load = api._ctl, api._ctl._worker.submit

        def submit(request):
            if not isinstance(request, TimecourseRequest):
                return load(request)
            out = []
            convert_worker._process_timecourse(request, SimpleNamespace(put=out.append))
            root.after(1, ctrl._on_timecourse_result, out[0])  # as it comes from the worker

        ctrl._worker.submit = submit
        monkeypatch.setattr(window.FmriWindow, "screen_width", lambda self: 3000)
        top = tk.Toplevel(root)
        tab = window.FmriWindowHook().build_tab(top, SimpleNamespace(viewer_api=api))
        tab.pack(fill="both", expand=True)
        view = tab.fmri_window
        model = view.model
        finish(root, view)
        assert model.set_tr("2", model.key) == ""
        prepare(model)
        run(model)
        if model.open_part != "four":
            open_part(root, view, "four")
        if not model.results_open:
            view.toggle_results()
        api.timecourse.is_open = True
        api.timecourse.selected = "voxel"
        panel, data = ctrl._timecourse_panel(), planted()
        tabs = list(panel.pages)
        turned = np.linalg.inv(made.SPACES[model._space()]) @ api.layers.get_image()[1]

        def follow(at):
            """Both, after a move of the crosshair: the series of the scan here, the curves there."""
            api.view.crosshair = at
            raw = tuple(window_model_analysis._moved(at, turned, made.AFFINE))
            title, end = "Voxel %d, %d, %d" % at, time.monotonic() + 20

            def shown():
                kind, args, _more = panel.voxel._draw
                return kind == "lines" and len(args[1][0]) == N and np.allclose(
                    args[1][0], data[raw], rtol=1e-5)

            while not (shown() and model.glm_curves() and model.glm_curves()["title"] == title
                       and view._curves_drawn is model.glm_curves()):
                assert time.monotonic() < end, (panel.voxel._draw, view.curves_text.cget("text"))
                root.update()
                time.sleep(0.01)
            return data[raw]

        first = follow(model.glm_table()[0]["at"])
        assert view.curves_canvas is not None
        follow(tuple(v + 1 for v in model.glm_table()[0]["at"]))  # outside the body: no plots
        assert view.curves_canvas is None
        assert view.curves_text.cget("text") == "The crosshair is outside the voxels used"
        second = follow(tuple(v - 1 for v in model.glm_table()[0]["at"]))  # and they come back
        assert not np.allclose(first, second)
        assert api.timecourse.is_open and api.timecourse.selected == "voxel"
        assert list(panel.pages) == tabs
        assert len(view.curves_canvas.figure.axes) == 2
        top.destroy()
        assert view.closed


# -- the responses -----------------------------------------------------------------

@pytest.fixture
def own_file(monkeypatch, tmp_path):
    """The file of the own responses in a settings folder of its own; it is not there yet."""
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    return tmp_path / "settings" / "fmri_responses.json"


def names(model):
    return [text for _value, text in model.glm_options()["response"]]


LISTED = ["human (SPM)", "mouse", "rat", "rat, 1 s stimulus", "gamma", "gaussian", "FIR", "boxcar"]


@pytest.mark.parametrize("name, given", [
    ("double-gamma", "spm"),
    ("mouse", {"name": "double-gamma", "params": {
        "peak": 4.95, "undershoot": 8.69, "ratio": 1 / 1.8, "dispersion": 1.1,
        "u_dispersion": 1.1}})])
def test_the_glm_takes_the_response_that_is_chosen(ready, own_file, name, given):
    """Cases 2 and 3: bit for bit the GLM with the same parameters by hand; for the human one that
    is the double gamma of before."""
    model, _ = ready()
    assert names(model) == LISTED  # P3
    if name != "double-gamma":  # the default stays human
        assert model.set_glm_field("response", name) == ""
    kept = run(model).result
    series, affine = window_model_analysis.read_preprocessed(
        model.session.step("preprocess")["files"][0])
    hand = analysis.run_task(series, affine, kept.mask, analysis.TaskSettings(
        contrasts=model.glm_comparisons(), response=given), EVENTS)
    np.testing.assert_array_equal(kept.model.X, hand.model.X)
    for one in hand.maps:
        for kind in ("z", "effect"):
            np.testing.assert_array_equal(kept.maps[one][kind], hand.maps[one][kind])
    assert kept.settings.response == hand.settings.response
    record = kept.record["response"]
    assert record == hrf.chosen(name).record() and record["Name"] == hrf.chosen(name).name
    assert ("paper prints 3.35 and 3.25 s" in record["Note"]) == (name == "mouse")


def test_an_own_response_is_there_after_a_start(ready, own_file):
    """Cases 4 and 5: listed with the same kernel; a name that is taken overwrites nothing."""
    model, _ = ready()
    assert model.set_glm_field("response", "mouse") == ""
    base = model.response_shown()
    assert model.save_response(base, "ours", {"peak": "5.5"}, model.key) == ""
    assert model.glm_fields()["response"] == "ours" and names(model) == LISTED + ["ours"]
    spec = model._glm_settings().response
    assert spec["params"] == dict(base.spec.params, peak=5.5, length=32.0)
    before = own_file.read_bytes()
    for name in ("ours", " OURS", "Mouse", "spm", "FIR"):
        why = model.save_response(base, name, {}, model.key)
        assert why.startswith("Name taken: ") and "\n" not in why
    assert model.save_response(base, "", {}, model.key) == "Requires: name"
    assert "from 0.1 to 100" in model.save_response(base, "wide", {"peak": "500"}, model.key)
    assert own_file.read_bytes() == before and model.glm_fields()["response"] == "ours"

    again = FmriModel(FakeApp(model.api))  # another start of the program
    try:
        assert again.own_responses() == ["ours"]
        (own,) = again._own()
        np.testing.assert_array_equal(own.spec.kernel(TR)[1], model.response_shown().spec.kernel(TR)[1])
    finally:
        again.close()


def test_a_broken_file_of_responses(ready, own_file):
    """Case 6: one line in the Log, the good entries are there, and nothing of the file is lost."""
    good = hrf.own_preset(hrf.chosen("rat"), "good").record()
    hrf.write_own(own_file, [{"Name": "bad", "more": 1}, good, 7])
    model, api = ready()
    for _ in range(3):
        assert names(model) == LISTED + ["good"]
    (line,) = [text for text in api.logged if "own responses" in text]
    assert str(own_file) in line and "entry 1" in line and "entry 3" in line and "\n" not in line
    assert model.save_response(hrf.chosen("rat"), "bad", {}) == "Name taken: bad"
    assert model.save_response(hrf.chosen("rat"), "new", {}, model.key) == ""
    assert model.remove_response() == "" and model.own_responses() == ["good"]
    assert hrf.read_own(own_file)[2] == [{"Name": "bad", "more": 1}, good, 7]

    own_file.write_text("somebody's own notes")
    del api.logged[:]
    assert names(model) == names(model) == LISTED
    assert len([text for text in api.logged if "own responses" in text]) == 1
    assert model.save_response(hrf.chosen("rat"), "new", {}).startswith("Not readable: ")
    assert own_file.read_text() == "somebody's own notes"


def test_own_responses_without_all_parameters(ready, own_file, tmp_path):
    """Case 6, own file and import: such an entry is left out, never filled in with the values of
    the human response; one line in the Log names the file, each entry and its field."""
    good = hrf.own_preset(hrf.chosen("mouse"), "good").record()
    entries = [dict(good, Name="bad %d" % n, Response=broken(good["Response"], field, there))
               for n, (field, there) in enumerate(BROKEN)] + [good]
    hrf.write_own(own_file, entries)
    before = own_file.read_bytes()
    model, api = ready()

    def told(path):
        (line,) = [text for text in api.logged if str(path) in text]
        for number, (field, _there) in enumerate(BROKEN, 1):
            assert "entry %d: %s" % (number, field) in line
        assert "\n" not in line

    assert names(model) == names(model) == LISTED + ["good"]
    told(own_file)
    assert model.set_glm_field("response", "bad 0").startswith("Not taken: ")
    assert model.set_glm_field("response", "good") == ""
    assert model._glm_settings().response["params"]["peak"] == 4.95
    assert own_file.read_bytes() == before

    own_file.unlink()
    out = tmp_path / "from elsewhere.json"
    hrf.write_own(out, entries)
    assert model.import_responses(str(out)) == (
        "Imported: good\nNot readable: %d, see Log" % len(BROKEN))
    told(out)
    assert model.own_responses() == ["good"] and len(hrf.read_own(own_file)[2]) == 1


def test_own_responses_go_out_and_come_in(ready, own_file, tmp_path):
    """Case 7."""
    model, api = ready()
    out = tmp_path / "out.json"
    assert model.export_responses(str(out)) == "Requires: own response" and not out.exists()
    base = hrf.chosen("rat")
    for name, peak in (("one", "3.123456789"), ("two", "3.5")):
        assert model.save_response(base, name, {"peak": peak}, model.key) == ""
    first = {one.name: one for one in model._own()}
    assert model.export_responses(str(own_file)) == "Not exported: choose another file"
    assert model.export_responses(str(out)) == ""
    assert model.remove_response() == ""  # "two" is chosen
    assert model.own_responses() == ["one"]
    assert model.glm_fields()["response"] == "double-gamma"
    assert model.remove_response() == "Requires: own response"
    assert model.import_responses(str(out)) == "Imported: two\nName taken: one"
    assert {one.name: one for one in model._own()} == first
    np.testing.assert_array_equal(first["two"].spec.kernel(TR)[1],
                                  model._own()[1].spec.kernel(TR)[1])
    here = own_file.read_bytes()
    foreign = tmp_path / "foreign.json"
    foreign.write_text('{"a": 1}')
    del api.logged[:]
    assert model.import_responses(str(foreign)) == "Not imported: see Log"
    assert model.import_responses(str(tmp_path / "gone.json")) == "Not imported: see Log"
    assert len(api.logged) == 2 and "not a file of responses" in api.logged[0]
    hrf.write_own(foreign, [3, hrf.own_preset(base, "three").record()])
    assert model.import_responses(str(foreign)) == "Imported: three\nNot readable: 1, see Log"
    assert model.own_responses() == ["one", "two", "three"] and own_file.read_bytes() != here


def test_a_result_keeps_the_response_it_was_made_with(ready, own_file):
    """P7 and case 10: the preset is removed, then another one takes its name; the result, what is
    said of it and the locked choice stay. Another response needs the reset, and the result goes."""
    model, api = ready()
    mouse = hrf.chosen("mouse")
    assert model.save_response(mouse, "ours", {"peak": "5.5"}, model.key) == ""
    kept, made_with = run(model), model.response_shown()
    assert model.remove_response() == ""
    assert model.glm_result() is kept and model.response_shown() == made_with
    assert model.glm_fields()["response"] == "ours" and names(model) == LISTED + ["ours"]
    assert model.own_responses() == []
    assert model.save_response(mouse, "ours", {"peak": "7"}, model.key) == ""
    assert model.glm_result() is kept and model.response_shown() == made_with
    assert model._glm_settings().response["params"]["peak"] == 5.5
    assert model.remove_response() == ""

    assert "is locked" in model.set_glm_field("response", "rat")
    assert model.glm_result() is kept and len(maps(api)) == 1
    assert model.reset("glm") == ""
    assert model.response_shown() == made_with  # it was removed, and is still this scan's choice
    assert model.set_glm_field("response", "rat") == ""
    assert model.glm_result() is None and not maps(api) and names(model) == LISTED
    assert run(model).result.record["response"]["Name"] == "rat"


if tk is not None:
    @needs_display
    def test_the_responses_in_the_window(data, steps_window, own_file, monkeypatch, tmp_path):  # noqa: F811
        """P3, P5, P6 and P8 as a user does them."""
        root, view, _api = steps_window()
        view.mode_buttons[0].invoke()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        choice, buttons = view.glm_choices["response"], view.response_buttons

        def choose(name):
            choice.box.current(choice.texts.index(name))
            choice.box.event_generate("<<ComboboxSelected>>")
            root.update()

        assert choice.texts == LISTED and choice.box.current() == 0
        assert view.response_line.cget("text") == "Peak 5.0 s, width 5.3 s"
        assert buttons["Remove"].instate(["disabled"]) and buttons["Export..."].instate(["disabled"])
        choose("FIR")
        assert not view.response_line.winfo_ismapped()
        assert "FIR, step %g s (one TR)" % TR in choice.box.tooltip_text.splitlines()
        with monkeypatch.context() as patch:  # no TR is known
            patch.setattr(view.model, "response_tr", lambda: None)
            view._refresh_response(True, "")
            assert "FIR, step one TR" in choice.box.tooltip_text.splitlines()
        choose("mouse")
        assert view.response_line.winfo_ismapped()
        assert view.response_line.cget("text") == "Peak 3.5 s, width 3.8 s"
        tip = choice.box.tooltip_text
        assert "10.3389/fnins.2023.1187328" in tip and "paper prints 3.35 and 3.25 s" in tip
        assert "recommend" not in tip.lower()

        view.response_save.invoke()
        root.update()
        editor = view.response_editor
        assert list(editor.entries) == ["peak", "undershoot", "ratio", "dispersion", "u_dispersion"]
        editor.name.insert(0, "mouse")
        editor.save()
        assert editor.message.cget("text") == "Name taken: mouse" and not own_file.exists()
        editor.name.insert("end", " of ours")
        entry = editor.entries["peak"][0]
        entry.delete(0, "end")
        entry.insert(0, "5.5")
        editor.save()
        root.update()
        assert not editor.window.winfo_exists()
        assert choice.texts == LISTED + ["mouse of ours"]
        assert view.model.glm_fields()["response"] == "mouse of ours"
        # the ratio was not touched: all of its digits are there
        assert view.model.response_shown().spec.params["ratio"] == 1 / 1.8

        for row in (view.response_save.master, buttons["Remove"].master):
            for widget in row.winfo_children():
                assert widget.winfo_reqwidth() <= widget.winfo_width()
        out = tmp_path / "out.json"
        monkeypatch.setattr(window_analysis.filedialog, "asksaveasfilename", lambda **_: str(out))
        monkeypatch.setattr(window_analysis.filedialog, "askopenfilename", lambda **_: str(out))
        answers = [False, True]
        monkeypatch.setattr(window_analysis.messagebox, "askokcancel",
                            lambda *_args, **_more: answers.pop(0))
        buttons["Export..."].invoke()
        buttons["Remove"].invoke()  # said no
        assert view.model.own_responses() == ["mouse of ours"]
        buttons["Remove"].invoke()
        root.update()
        assert choice.texts == LISTED and choice.box.current() == 0
        buttons["Import..."].invoke()
        root.update()
        assert choice.texts == LISTED + ["mouse of ours"]
        assert "Imported: mouse of ours" in view.glm_text.cget("text")
        root.destroy()


# -- B3: the event average and its SEM as 4D images --------------------------------

def _same_as_curve(made_, result, where, name, voxel):
    curve = window_model_analysis.place_curves(result, where)["around"]
    np.testing.assert_array_equal(made_["time"], curve.time)
    image = made_["images"][name]
    assert image["used"] == curve.conditions[name]["used"]
    for kind in ("mean", "sem"):
        np.testing.assert_allclose(image[kind][voxel], curve.conditions[name][kind],
                                   rtol=1e-5, atol=1e-5)


def test_the_average_images_equal_the_curves(ready, monkeypatch):
    """At voxels, with rejected volumes: the same events, time points and values as the curve."""
    model, _api = ready()
    result = run(model).result
    keep = result.keep.copy()
    keep[[12, 23, 41, 42, 43, 44, 45]] = False  # single points, and an event of "b" left out
    result = replace(result, keep=keep)
    monkeypatch.setattr(window_model_analysis, "_IMAGE_VOXELS", 7)  # in many parts
    found = window_model_analysis.average_images(result)
    assert sorted(found["images"]) == ["a", "b"] and found["tr"] == TR
    assert found["images"]["b"]["used"] < 3  # an event was rejected
    n = window_model_analysis.place_curves(result, (7, 9, 3))["around"].conditions["a"]["n"]
    assert len(set(n.tolist())) > 1  # a rejected volume takes an event from single points
    for voxel in ((7, 9, 3), (15, 9, 4)):
        assert result.mask[voxel]
        for name in ("a", "b"):
            _same_as_curve(found, result, voxel, name, voxel)
    for image in found["images"].values():
        assert image["mean"].shape == made.SHAPE + (found["time"].size,)
        assert not image["mean"][~result.mask].any()
    only = window_model_analysis.average_images(result, ["b"], ("sem",))
    assert list(only["images"]) == ["b"] and "mean" not in only["images"]["b"]
    np.testing.assert_array_equal(only["images"]["b"]["sem"], found["images"]["b"]["sem"])


def test_the_average_images_equal_the_curve_of_a_region(ready):
    """A region whose voxels change by the same share: its mean in the images is its curve. (For
    other voxels the mean of percent changes is not the percent change of the mean series.)"""
    model, _api = ready()
    result = run(model).result
    region = box(BOX_A) & result.mask
    series = result.series.copy()
    factors = np.linspace(0.5, 1.5, int(region.sum()))[:, None]
    series[region] = factors * series[7, 9, 3]
    result = replace(result, series=series)
    found = window_model_analysis.average_images(result)
    averaged = {"time": found["time"], "images": {
        name: {"used": image["used"], "mean": image["mean"][region].mean(axis=0)[None],
               "sem": image["sem"][region].mean(axis=0)[None]}
        for name, image in found["images"].items()}}
    for name in ("a", "b"):
        _same_as_curve(averaged, result, region, name, 0)


def test_the_average_choice_is_kept_when_the_result_is_hidden(ready, monkeypatch):
    model, _api = ready()
    run(model)
    for choice in ("", "b"):
        if choice:
            assert model.set_glm_view("average_condition", choice) == ""
        assert model.glm_fields()["average_condition"] == choice
        with monkeypatch.context() as patch:
            patch.setattr(model, "glm_result", lambda: None)
            assert model.average_options() == []
            assert model.glm_fields()["average_condition"] == choice


def test_the_average_is_shown_as_a_4d_image(ready, monkeypatch):
    model, api = ready()
    kept = run(model)
    found = window_model_analysis.average_images(kept.result)
    shown, show = [], api.show_derived

    def spy(data, affine, *, name, tr=None):
        shown.append((name, np.asarray(data), tr))
        show(data, affine, name=name, tr=tr)

    monkeypatch.setattr(api, "show_derived", spy)
    assert model.average_options() == [("a", "a"), ("b", "b")] and model.average_missing() == ""
    for kind, name in (("mean", "Event average, b"), ("sem", "SEM of the event average, b")):
        model.show_average("b", kind)
        model.wait(120)
        assert model.message4 == "" and model.shown_average() == kind
        assert shown[-1][0] == name and shown[-1][2] == TR
        np.testing.assert_array_equal(shown[-1][1], found["images"]["b"][kind])
        first = "points from %.6g to " % found["time"][0]
        assert any(line.startswith("fMRI, %s:" % name) and first in line for line in api.logged)
    assert model.average_missing() == "" and curves(model)["fit"] is not None
    model.close_average()
    assert model.shown_average() == "" and api.derived_name is None
    model.reset("glm")  # the image was closed before: the result is not held for it
    model.wait(120)
    assert model._average_of is None
    run(model)
    model.show_average("b")
    model.wait(120)
    model.reset("glm")  # its result goes, and the image with it
    model.wait(120)
    assert model.glm_result() is None and api.derived_name is None
    assert model.average_options() == [] and model.average_missing() == "Requires: result"


if tk is not None:
    @needs_display
    @pytest.mark.parametrize("scaling", [96.0 / 72.0, 2 * 96.0 / 72.0])
    def test_the_average_image_in_the_window(data, steps_window, scaling):  # noqa: F811
        root, view, api = steps_window(scaling)
        view.mode_buttons[0].invoke()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        view.glm_run.invoke()
        view.model.wait(120)
        view.glm_more_button.invoke()
        finish(root, view)
        body = view.parts["four"]["body"]
        settle(root)
        check_layout(view, body)
        label, = [w for w in view.glm_more.winfo_children()
                  if w.winfo_class() == "TLabel" and w.cget("text") == "Average of"]
        tip = " ".join(label.tooltip_text.split())
        assert "voxel by voxel" in tip and "can differ" in tip
        assert "percent change of the region's mean series" in tip
        assert view.average_choice.box.get() == "a"
        pick(view.average_choice, "b")
        finish(root, view)
        assert view.model.glm_fields()["average_condition"] == "b"
        button = view.average_buttons["mean"]
        assert button.cget("text") == "Show average image"
        button.invoke()
        view.model.wait(120)
        finish(root, view)
        assert view.model.shown_average() == "mean"
        assert api.derived_name == "Event average, b"
        assert button.cget("text") == "Close average image"
        check_layout(view, body)
        button.invoke()
        finish(root, view)
        assert view.model.shown_average() == ""


# -- how the curves show the events (B1) and one name for a condition (B2) ----------

def patches_and_dashes(axes):
    """(bands, dashed lines) of one plot."""
    return len(axes.patches), sum(line.get_linestyle() == "--" for line in axes.lines)


def plots(data):
    figure = pytest.importorskip("matplotlib.figure").Figure()
    average, run_ = figure.subplots(2, 1)
    window_model_analysis.draw_curves(average, run_, data)
    return average, run_


def test_the_events_as_bands_lines_or_not(ready):
    """B1 and G1: drawn as before unless chosen; a choice changes no number and no lock."""
    model, _api = ready()
    kept = run(model)
    first = curves(model)
    assert model.event_marks() == {"average": "bands", "run": "none"}
    assert [patches_and_dashes(axes) for axes in plots(first)] == [(1, 0), (0, 0)]
    for way, average, run_ in (("lines", (0, 1), (0, len(EVENTS))),
                               ("none", (0, 0), (0, 0)),
                               ("bands", (1, 0), (len(EVENTS), 0))):
        assert model.set_event_marks("average", way) == ""
        assert model.set_event_marks("run", way) == ""
        data = model.glm_curves()
        assert data["fit"] is first["fit"]
        assert [patches_and_dashes(axes) for axes in plots(data)] == [average, run_], way
    assert model.glm_result() is kept
    assert model._loaded.steps.status(model.key, "glm") == LOCKED
    for wrong in (("average", "dots"), ("matrix", "bands")):
        assert "bands, lines or none" in model.set_event_marks(*wrong)


def test_an_event_after_the_last_point_of_the_run():
    """B1: 90 volumes of 2 s end at 180 s; the last point lies at 179 s, within its volume."""
    events = [{"onset": 179.5, "duration": 10.0, "trial_type": "a"}]
    result = SimpleNamespace(model=SimpleNamespace(events=events), tr=2.0)
    data = {"kept": SimpleNamespace(result=result), "around": SimpleNamespace(conditions={"a": {}}),
            "fit": SimpleNamespace(time=np.arange(90) * 2.0 + 1.0, record={})}
    for way, end in (("lines", None), ("bands", 180.0)):
        data["marks"] = {"average": "none", "run": way}
        marks = window_model_analysis.event_marks(data)
        assert [mark[:3] for mark in marks] == [(1, 179.5, end)], way


def test_the_events_of_averaged_blocks(ready):
    """B1: in the plot of the averaged blocks each block shows its one event."""
    model, _api = ready()
    assert model.set_glm_field("averaged", True) == ""
    run(model)
    data = curves(model)
    assert model.set_event_marks("run", "bands") == ""
    _average, run_ = plots(model.glm_curves())
    blocks = data["fit"].record["blocks"]
    assert len(run_.patches) == len(blocks) == 2
    zero = -data["around"].time[0]
    for patch, block in zip(run_.patches, blocks):
        assert patch.get_x() == pytest.approx(data["fit"].time[block["first"]] + zero)
        assert patch.get_width() == pytest.approx(10.0)


def test_the_way_of_the_events_is_kept_with_the_study(ready):
    """B1: one choice for all scans of the study, there again after another scan."""
    model, api = ready()
    first = model.key
    assert model.set_event_marks("run", "lines") == ""
    api.look_at(15)
    model.wait()
    assert model.key != first and model.event_marks() == {"average": "bands", "run": "lines"}


def test_a_condition_is_renamed_in_all_events():
    """B2: all events at once; a name in use is taken only when the two may become one."""
    rows = [dict(e) for e in EVENTS]
    out = window_model.renamed_events(rows, "a", " light ")
    assert [r["trial_type"] for r in out] == [
        "light" if r["trial_type"] == "a" else "b" for r in EVENTS]
    assert rows == EVENTS
    assert window_model.renamed_events(rows, "a", "b") is None
    merged = window_model.renamed_events(rows, "a", "b", merge=True)
    assert {r["trial_type"] for r in merged} == {"b"} and len(merged) == len(EVENTS)
    for old, new in (("a", "  "), ("c", "d")):
        with pytest.raises(ValueError):
            window_model.renamed_events(rows, old, new)


def test_a_renamed_condition_needs_a_new_run(ready):
    """B2: what was made from the old names is gone or marked; the new run has the new one."""
    model, _api = ready()
    run(model)
    assert model.reset("scan") == ""
    assert model.glm_result() is None
    renamed = window_model.renamed_events(model.events(), "a", "light")
    assert model.set_events(renamed, model.key) == ""
    assert "light > rest" in model.glm_comparisons()
    assert "a > rest" not in model.glm_comparisons()


# -- clusters by atlas region, the label layer and the table ----------------------

def test_clusters_by_region_need_an_atlas(ready):
    model, _api = ready()
    assert model.glm_fields()["clusters_by"] == "voxels"
    assert model.cluster_region_options() == []
    assert model.set_glm_field("clusters_by", "region") == "Requires: atlas"
    assert model.glm_fields()["clusters_by"] == "voxels"


def by_region(with_atlas, **choices):
    model, api = with_atlas()
    assert model.reset("glm") == "" and model.set_glm_field("clusters_by", "region") == ""
    for name, value in choices.items():
        assert model.set_glm_field(name, value) == "", name
    run(model)
    return model, api


def test_clusters_by_region_in_the_step(with_atlas):
    """K2, K3, K5, K6, G2, G5."""
    from brkraw_fmri import window_model_output

    model, _api = by_region(with_atlas)
    kept = model.glm_result()
    rows = model.glm_table()
    assert rows and {row["name"] for row in rows} <= {"cortex", "thalamus"}
    assert all(row["p_fwe"] is not None for row in rows)
    assert kept.result.record["settings"]["clusters_by"] == "region"
    assert "a > rest" in kept.result.record["modules"]["clusters"]["no_region"]
    assert model.set_glm_field("drop_small_parts", False) != ""  # G5: locked until Reset
    view = model._glm_view(kept, "scan 12", None, {}, {})
    facts = dict(window_model_output._cluster_facts(kept.result, "a > rest", view))
    assert facts["Clusters"] == "By atlas region" and facts["Atlas regions"] == "all"
    assert facts["Parts below the size"] == "dropped"
    assert model.reset("glm") == "" and model.set_glm_field("cluster_regions", [2]) == ""
    run(model)
    assert {row["name"] for row in model.glm_table()} <= {"thalamus"}


def test_the_atlas_taken_away_gives_connected_voxels(with_atlas):
    """K1."""
    model, _api = with_atlas()
    assert model.reset("glm") == "" and model.set_glm_field("clusters_by", "region") == ""
    model._rest_regions = dict  # no labels
    model.changed()
    assert model.glm_fields()["clusters_by"] == "voxels"
    del model._rest_regions
    assert model.glm_fields()["clusters_by"] == "voxels"


@pytest.mark.parametrize("way", ["voxels", "region"])
@pytest.mark.parametrize("space", ["subject_ras", "scanner"])
def test_the_clusters_as_a_label_layer(with_atlas, way, space):
    """D3, K7: editable, with names and colors, on the voxels of the clusters."""
    model, api = with_atlas(space)
    if way == "region":
        assert model.reset("glm") == "" and model.set_glm_field("clusters_by", "region") == ""
        run(model)
    model.make_cluster_layer()
    (layer,) = api.layers.named("Clusters: a > rest")
    assert layer["kind"] == "label" and layer["editable"]
    rows = model.glm_table()
    assert sorted(layer["names"]) == sorted(row["label"] for row in rows) == sorted(layer["colors"])
    for row in rows:
        assert (layer["data"] == row["label"]).sum() == row["size"]
        wanted = row["name"] if way == "region" else "cluster %d" % row["label"]
        assert layer["names"][row["label"]].startswith(wanted)
    assert len(set(layer["names"].values())) == len(rows)
    assert model.reset("glm") == ""  # the layer is the user's
    assert api.layers.named("Clusters: a > rest")


def test_the_table_is_sorted_and_a_click_goes_where_chosen(with_atlas):
    """D4."""
    model, api = with_atlas()
    first = model.glm_table()
    assert model.set_glm_view("sort", ["peak", False]) == ""
    assert [row["peak"] for row in model.glm_table()] == sorted(row["peak"] for row in first)
    for column in window_model_analysis.SORT_COLUMNS[1:]:
        model.set_glm_view("sort", [column, True])
        values = [row[column] for row in model.glm_table()]
        assert values == sorted(values, reverse=True), column
    model.set_glm_view("sort", None)
    model.show_cluster(0)
    assert api.view.crosshair == first[0]["at"]
    assert model.set_glm_view("goto", "centroid") == ""
    model.show_cluster(0)
    assert api.view.crosshair == first[0]["centroid"] and model.message4 == ""


def test_a_centroid_outside_its_cluster_is_said():
    labels = np.zeros((5, 5, 1), dtype=int)
    labels[0, :, 0] = labels[4, :, 0] = labels[:, 0, 0] = 1
    row = {"label": 1, "centroid_ijk": (2.0, 2.0, 0.0)}
    assert window_model_analysis.centroid_outside(labels, row)
    assert not window_model_analysis.centroid_outside(labels, dict(row, centroid_ijk=(0, 2, 0)))


def test_rows_without_a_value_come_last():
    rows = [{"p_fwe": None, "name": "b"}, {"p_fwe": 0.5, "name": "A"}, {"p_fwe": 0.1, "name": "c"}]
    out = window_model_analysis.sorted_clusters(rows, ["p_fwe", True])
    assert [row["p_fwe"] for row in out] == [0.5, 0.1, None]
    assert [row["name"] for row in window_model_analysis.sorted_clusters(rows, ["name", False])] == [
        "A", "b", "c"]


if tk is not None:
    @needs_display
    @pytest.mark.parametrize("scaling", [96.0 / 72.0, 2 * 96.0 / 72.0])
    def test_the_clusters_by_region_in_the_window(data, steps_window, scaling):  # noqa: F811
        """G4, K1, D3, D4: the new rows at 100 and 200 %, the panel not wider."""
        root, view, api = steps_window(scaling)
        view.mode_buttons[0].invoke()
        prepare(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        finish(root, view)
        body = view.parts["four"]["body"]
        radio = view.glm_by["region"]
        assert radio.instate(["disabled"]) and radio.tooltip_text == "Requires: atlas"
        assert not view.glm_by_region.winfo_ismapped()
        view.model._rest_regions = lambda: {1: "cortex", 2: "thalamus"}
        view.refresh()
        settle(root)
        radio.invoke()
        settle(root)
        assert view.glm_by_region.winfo_ismapped() and view.glm_drop_var.get()
        check_layout(view, body)
        del view.model._rest_regions
        view.glm_by["voxels"].invoke()
        view.glm_run.invoke()
        view.model.wait(120)
        finish(root, view)
        assert view.glm_clusters.winfo_ismapped() and view.glm_layer_button.winfo_ismapped()
        check_layout(view, body)
        width = body.winfo_width()
        view._on_glm_sort("size")
        assert view.model.glm_fields()["sort"] == ["size", True]
        view.glm_goto["centroid"].invoke()
        assert view.model.glm_fields()["goto"] == "centroid"
        view.glm_layer_button.invoke()
        assert api.layers.named("Clusters: a > rest")
        view._set_table(True)
        view.glm_sideways.grid()
        settle(root)
        check_layout(view, body)
        assert body.winfo_width() == width
        root.destroy()


@pytest.mark.parametrize("image", ["other", "the scan itself"])
def test_layers_come_back_when_another_program_closes_its_derived_image(with_atlas, image):
    model, api = with_atlas()
    made.as_the_viewer_derives(api)
    model.changed()
    before = made.on_the_scan(api)
    assert before[:2] == ["Brain mask", "Atlas"] and len(maps(api)) == 1
    if image == "other":
        api.show_derived(np.zeros((5, 6, 7), np.float32), np.eye(4), name="Another program")
    else:  # layers can be drawn on it while it closes, and the viewer clears those too
        api.show_derived(*api.layers.get_image(), name="Another program")
    assert made.on_the_scan(api) == []
    api.close_derived()
    assert made.on_the_scan(api) == before


def test_own_results_shown_as_derived_images_open_and_close(with_atlas):
    model, api = with_atlas()
    made.as_the_viewer_derives(api)
    model.changed()
    before = made.on_the_scan(api)
    for show, close, name in ((model.show_result, model.close_result, "Preprocessed"),
                              (lambda: model.show_average(""), model.close_average, "")):
        show()
        model.wait()
        assert api.derived_name and api.derived_name.startswith(name)
        assert not {"Brain mask", "Atlas"} & set(made.on_the_scan(api))
        close()
        assert api.derived_name is None and made.on_the_scan(api) == before


def test_a_viewer_without_derived_closed(ready, monkeypatch):
    _, api = ready()
    events = type(api.events)()
    subscribe = events.subscribe

    def old(name, callback):
        if name == "derived_closed":
            raise ValueError("unknown event %r" % name)
        return subscribe(name, callback)

    monkeypatch.setattr(events, "subscribe", old)
    monkeypatch.setattr(api, "events", events)
    older = FmriModel(FakeApp(api))
    older.attach()
    names = {name for name, _ in events.subs.values()}
    assert "viewer_invalidated" in names and "derived_closed" not in names
    older.wait()
    older.close()
    assert events.subs == {}


@pytest.mark.parametrize("emits", [False, True])
@pytest.mark.parametrize("maps_at_redraw", ["kept", "cleared"])
def test_maps_lie_above_the_atlas_above_the_mask_after_a_redraw(with_atlas, monkeypatch,
                                                                maps_at_redraw, emits):
    model, api = with_atlas()
    model.set_glm_view("keep", "")
    model.set_glm_view("compare", "b > rest")  # the chosen map, beside the kept one
    model.run_qc()
    model.wait(120)
    model.open_part = "qc"  # the tSNR map too
    model.changed()

    def check():
        names = made.on_the_scan(api)
        assert names[:2] == ["Brain mask", "Atlas"], names
        assert len(names) == len(set(names)) == 5, names
        assert sorted(name.split()[0] for name in names[2:]) == ["GLM", "GLM", "tSNR"], names

    check()
    add = api.layers.add_overlay

    def add_overlay(data, affine, **fields):
        lid = add(data, affine, **fields)
        if emits and fields["name"] == "Brain mask":  # as the real viewer does
            api.events.emit("viewer_invalidated")
        return lid

    monkeypatch.setattr(api.layers, "add_overlay", add_overlay)
    if maps_at_redraw == "cleared":
        api.layers.items.clear()
        api.layers.added.clear()
    api.events.emit("derived_closed", name="Another program")  # mask and atlas are drawn anew
    check()
