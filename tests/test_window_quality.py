"""Step 3 (data quality) of the fMRI window on the made scans of scan_like, then with Tk.

Every number is compared with that of brkraw_fmri.analysis called by hand on the scan as stored.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from scan_like import LEFT_OUT
from test_scan_like_rest_window import user  # noqa: F401
from test_window_lock import OPEN
from test_window_model import FakeApp
from test_window_steps import go

from brkraw_fmri import Cancelled, analysis, motion, quality_pdf, steps, window_model_quality
from brkraw_fmri.held import Held
from brkraw_fmri.window_model_quality import AFTER, BEFORE

try:
    import tkinter as tk
except ImportError:
    tk = None

SCANS = {"task": 5, "rest": 8}


def begin(user, mode, mask=True):  # noqa: F811
    """A made scan with step 1 locked (or passed over): step 2 is open."""
    model, viewer, _folders = user(scan=SCANS[mode])
    set_up(model, viewer, mode, mask)
    return model, viewer


def set_up(model, viewer, mode, mask=True):
    model.set_mode(mode)
    assert model.set_left_out(str(LEFT_OUT), model.key) == ""
    if mode == "task":
        assert model.set_events([dict(e) for e in viewer.made.events], model.key) == ""
    if mask:
        go(model, "mask")
        model.make_mask("file", str(viewer.studies[viewer.path][viewer.scan].mask))
        model.wait()
        assert model._loaded.master is not None, model.message1
    go(model, "preprocess")


def step_two(model, mode, **fields):
    for name, value in fields.items():
        assert model.set_field(name, value) == "", name
    model.run_preprocess()
    model.wait(60)
    assert model.can_show(), model.message2
    go(model, "glm" if mode == "task" else "rest")


def judge(model):
    model.run_qc()
    model.wait(60)
    assert model.qc_report() is not None, (model.message3, model.status)
    return model.qc_report()


def by_hand(model, viewer, mode, after):
    """key -> item of ``run_quality``, called with the made scan and its true mask."""
    made, given, result = viewer.made, {}, None
    if after:
        result = steps.preprocess(made.data(), made.affine, steps.PreprocessSettings.from_mapping(
            model.settings_mapping()), mask=made.mask, keep_unsmoothed=mode == "rest")
    else:
        _series, moved = motion.realign(made.data()[..., LEFT_OUT:], voxel_size=made.voxel)
        given = {"tr": made.tr, "leave_out": LEFT_OUT, "motion_params": moved}
    shared = dict(given, labels=made.mask.astype(int), table={1: "brain"})
    events = {"events": [dict(e) for e in made.events]} if mode == "task" else {}
    found = analysis.run_quality(mode, made.data(), result, made.affine, made.mask, **shared,
                                 **events)
    items = {i.key: i for b in found.blocks for i in b.items}
    if mode == "task":  # the global signal does not depend on the mode
        rest = analysis.run_quality("rest", made.data(), result, made.affine, made.mask, **shared)
        items["gcor"] = rest.block("global_signal").items[0]
    if mode == "task" and after:
        items["dvars"].value["marked"] = result.record["modules"]["dvars"]["value"]["marked"]
    return items


def layers(viewer):
    return [v for v in viewer.layers.items.values() if v["name"].startswith("tSNR")]


def layer_on_scan(viewer):
    """The one tSNR map in the viewer, on the grid of the scan as it is stored."""
    (layer,) = layers(viewer)
    shape = viewer.made.mask.shape
    x, y, z = viewer.shown_at(np.indices(shape).reshape(3, -1))
    return layer["data"][x, y, z].reshape(shape)


def state(model):
    return {p.key: w for p, _t, _c, w in model.parts()}["qc"]


# -- Q1 and the numbers of Q2 ------------------------------------------------------

@pytest.mark.parametrize("mode", ["task", "rest"])
def test_before_and_after(user, mode):  # noqa: F811
    """Run works at both stages, gives the numbers of ``run_quality`` and changes no step."""
    model, viewer, _ = user(scan=SCANS[mode])
    model.set_mode("task")  # without events
    model.run_qc()
    assert model.message3 == model.qc_missing() == "Requires: events"
    assert not model.step_busy and not model._loaded.quality
    set_up(model, viewer, mode)
    model.open_part = "qc"
    for stage in (BEFORE, AFTER):
        if stage == AFTER:
            step_two(model, mode)
            model.open_part = "qc"
            viewer.turn("raw")  # another voxel order than step 2 was run in
        held = model._loaded.steps
        locks = repr((held._shared, held._scans))
        others = model.session.states()
        assert model.qc_stage() == stage and model.qc_report() is None
        assert state(model) == "not done"
        report = judge(model)
        assert repr((held._shared, held._scans)) == locks and model.session.states() == others
        assert report.stage == stage and state(model) in ("done", "look at it")
        assert report.voxels == viewer.made.mask.sum() and report.masked

        hand = by_hand(model, viewer, mode, stage == AFTER)
        found = report.items
        # step 4 makes it, not run_quality; a task has none
        assert ("specificity" in found) == (mode == "rest" and stage == AFTER)
        if "specificity" in found:
            assert ("Specificity", "Requires: step 4", "not graded") in model.qc_rows()
        for key, item in found.items():
            if key == "specificity":
                continue
            assert found[key].level == hand[key].level, key
            assert (item.value is None) == (hand[key].value is None), key
        assert found["tsnr_regions"].value[0]["median"] == pytest.approx(
            hand["tsnr_regions"].value[0]["median"], rel=0.01)
        assert np.allclose(layer_on_scan(viewer), hand["tsnr_map"].value, rtol=0.05, equal_nan=True)
        assert list(report.marked) == hand["dvars"].value["marked"]
        assert np.allclose(report.curves["dvars"], hand["dvars"].value["dvars"], atol=0.02,
                           equal_nan=True)
        if stage == BEFORE:
            assert np.allclose(report.curves["motion"], hand["motion_fd"].value["fd"], atol=1e-4)
            continue
        # estimated from the file of the scan: the limit of the displacement is 0.002 voxel
        assert np.allclose(report.curves["motion"], hand["motion_fd"].value["fd"],
                           atol=2e-3 * float(np.min(viewer.made.voxel)))
        assert viewer.made.truth.jump - LEFT_OUT in report.curves["motion_marked"]
        assert found["gcor"].value == pytest.approx(hand["gcor"].value, rel=0.02)
        assert found["motion_share_left"].value == hand["motion_share_left"].value
        if mode == "task":
            for key, name in (("motion_with_stimulus", "largest_abs_r"),
                              ("stimulus_timing", "kept")):
                # with motion estimated, A7 of rust-prep3a-reqs.md: a number of the record that
                # follows from it within 2e-3 absolute; the events alone give "kept" exactly
                limit = 2e-3 if key == "motion_with_stimulus" else 1e-6
                assert found[key].value[name] == pytest.approx(hand[key].value[name],
                                                               abs=limit), key
            assert found["volumes_lost"].value == hand["volumes_lost"].value


# -- Q2: what is shown -----------------------------------------------------------

def test_table_rule_curves_and_map(user):  # noqa: F811
    model, viewer = begin(user, "task", mask=False)
    before = judge(model)
    rows = {title: (text, level) for title, text, level in before.rows()}
    assert rows["FD"][0].startswith("largest ")
    for title in ("Global signal", "Motion with stimulus", "Volumes lost"):
        assert rows[title] == ("not computed: after preprocessing", "not graded"), title
    shown = {title: (text, level) for title, text, level in model.qc_rows()}
    waits = [title for title in rows if rows[title][0] == "not computed: after preprocessing"]
    assert all(shown[title] == ("Requires: step 2", "not graded") for title in waits)
    assert all(shown[title] == rows[title] for title in rows if title not in waits)
    record = window_model_quality.report_record(before)
    assert {r["item"] for r in record["table"]
            if r["reason"] == "not computed: after preprocessing"} == set(waits)
    timing = before.items["stimulus_timing"].value
    count = len(viewer.made.events)
    assert timing["kept"] + timing["dropped"] == count and rows["Stimulus timing"][0].startswith(
        "%d of %d events" % (timing["kept"], count))
    assert rows["tSNR"][0].startswith("median ")
    step_two(model, "task")
    after = judge(model)
    rows = {title: (text, level) for title, text, level in after.rows()}
    assert len(rows) == 9 and not any("not computed" in text for text, _ in rows.values()), rows
    keep = after.items["motion_fd"].value["keep"]
    assert rows["Volumes left"][0].startswith("%d of %d" % (keep.sum(), keep.size))
    count = "%d of %d" % (len(after.marked), keep.size)
    assert rows["DVARS"][0] == count + " marked"  # the count is in the table only
    assert ("DVARS",) + rows["DVARS"] in model.qc_rows()
    text = model.qc_lines()
    assert "volumes marked" not in text
    for words in ("No brain mask", "\nsmoothed"):
        assert words in text, words
    assert "tSNR %.3g to %.3g" % after.window in text.splitlines()
    # T2, rows with a P: the method is in the record of the report
    record = window_model_quality.report_record(after)
    (rule,) = [row["rule"] for row in record["table"] if row["key"] == "dvars"]
    said = " ".join([rule, record["tsnr_map_colors_rule"]] + record["notes"])
    for words in ("z is 2.5 or more", "more than 5 percent", "Desrosiers-Gregoire", "Afyouni",
                  "2nd to 98th percentile", "of the smoothed series"):
        assert words in said and words not in text, words
    assert "Step 2 left out %d of" % (~model._loaded.results[model.key]["censor"]).sum() in text
    assert after.curves["volume"][0] == LEFT_OUT
    # the map is there while the step is open, and the one of this scan only
    model.open_part = "scan"
    model.changed()
    assert not layers(viewer) and not model.qc_panel()
    model.toggle("qc")
    assert len(layers(viewer)) == 1 and layers(viewer)[0]["name"] == "tSNR " + AFTER
    assert layers(viewer)[0]["cmap"] == "hot"
    assert model.qc_panel() and model.results_title() == "Results: scan 5, Data quality " + AFTER
    model.toggle("qc")
    assert not layers(viewer)


def test_the_tsnr_map_leaves_with_an_image_of_another(user):  # noqa: F811
    model, viewer = begin(user, "task", mask=False)
    judge(model)
    model.open_part = "qc"
    model.changed()
    assert len(layers(viewer)) == 1
    viewer.derived_name = "Template"  # another program shows its image over the scan
    viewer.events.emit("viewer_ready")
    assert not layers(viewer)
    viewer.derived_name = None  # and closes it
    viewer.events.emit("viewer_ready")
    assert len(layers(viewer)) == 1


def test_a_task_with_a_filter_that_no_glm_takes(user):  # noqa: F811
    """The items of the scan are there, and one line says why those of the task are not."""
    model, _viewer = begin(user, "task")
    step_two(model, "task", filter_kind="low")
    report = judge(model)
    assert report.items["gcor"].value is not None and "volumes_lost" not in report.items
    assert "Requires: filter None or High-pass (step 2)" in model.qc_lines().splitlines()
    assert any("Items of the task: not computed" in note for note in report.notes)


# -- Q3: stage, scan and reset -----------------------------------------------------

def test_a_report_belongs_to_its_stage_and_scan(user):  # noqa: F811
    model, viewer = begin(user, "rest")
    model.open_part = "qc"
    before, key = judge(model), model.key
    assert model.qc_head() == "Report before preprocessing"
    step_two(model, "rest")
    model.open_part = "qc"
    model.changed()
    assert model.qc_report() is None and not layers(viewer) and not model.qc_panel()
    assert model.qc_head() == "" and model.qc_stage() == AFTER
    model.set_qc_stage(BEFORE)  # both can be judged now
    assert model.qc_stage() == BEFORE and model.qc_report() is before
    # K4: step 2 is done, so the rows that waited for it point to the other series
    waited = [title for title, text, _level in before.rows()
              if text == "not computed: after preprocessing"]
    shown = {title: text for title, text, _level in model.qc_rows()}
    assert waited and all(shown[title] == "See: preprocessed" for title in waited)
    assert "Requires: step 2" not in shown.values()
    model.set_qc_stage(AFTER)
    after = judge(model)
    assert after is not before and model.qc_head() == "Report after preprocessing"
    viewer.look_at(SCANS["task"])
    assert model.key != key and model.qc_report() is None and not layers(viewer)
    viewer.look_at(SCANS["rest"])
    assert model.qc_report() is after and len(layers(viewer)) == 1
    assert model.reset("preprocess") == ""
    assert model._loaded.quality == {(key, BEFORE): before} and model.qc_report() is before
    assert {text for title, text, _level in model.qc_rows() if title in waited} == {
        "Requires: step 2"}
    step_two(model, "rest")
    judge(model)
    assert len(model._loaded.quality) == 2
    assert model.reset("mask") == ""
    assert not model._loaded.quality and model.qc_report() is None and not layers(viewer)
    assert state(model) == "not done" and model.qc_missing() == ""
    assert model.qc_stage() == BEFORE and model.qc_after_requires() == "Requires: 2 Preprocess"


# -- Q4: thread, Cancel and errors ---------------------------------------------------

@pytest.mark.parametrize("end", ["cancel", "reset"])
def test_cancel_and_a_reset_while_it_runs(user, monkeypatch, end):  # noqa: F811
    model, _viewer = begin(user, "rest")
    running, threads = threading.Event(), []

    def asks(*args, cancel=None, progress=None, **kwargs):
        threads.append(threading.current_thread())
        progress("half", 0.5)
        running.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled("quality")

    monkeypatch.setattr(analysis, "run_quality", asks)
    model.run_qc()
    assert running.wait(20) and state(model) == "running" and model.busy
    # the estimate of the motion takes the first 0.6 of the bar
    assert model.progress_fraction == pytest.approx(0.8)
    assert threads[0] is not threading.main_thread()
    if end == "cancel":
        model.cancel()
    else:
        assert model.reset("scan") == ""
    threads[0].join(5.0)
    assert not threads[0].is_alive()
    model.wait()
    assert not model._loaded.quality and state(model) == "not done" and model.message3 == ""
    assert not model.step_busy
    if end == "cancel":
        assert model._loaded.steps.status(model.key, "preprocess") == OPEN


def test_an_error_is_one_sentence(user, monkeypatch):  # noqa: F811
    model, _viewer = begin(user, "rest")

    def fails(*args, **kwargs):
        raise ValueError("no room\nfor it")

    with monkeypatch.context() as patch:
        patch.setattr(window_model_quality, "voxels_used", fails)
        model.run_qc()
        model.wait(60)
    assert model.message3 == "The report was not made: no room for it."
    assert model.qc_lines() == model.message3 and state(model) == "not done"
    judge(model)
    assert model.message3 == ""


# -- carpet, histogram and the map choice ------------------------------------------

def drawn(data, width=250, dpi=96):
    """The figure of step 3 at the smallest width of the panel, with its canvas drawn."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from brkraw_fmri import window_picture, window_quality

    figure = Figure(figsize=(width / dpi, 420 / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    window_picture.plain(figure)
    window_quality.QualityBodies._draw_qc(None, figure, data)
    figure.set_figheight(figure.fmri_need / 72.0)
    figure.fmri_layout()
    canvas.draw()
    return figure


def titled(figure, start):
    (axes,) = [a for a in figure.axes if a.get_title().startswith(start)]
    return axes


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_carpet_histogram_and_maps_at_both_stages(user, mode):  # noqa: F811
    pytest.importorskip("matplotlib")
    from brkraw_fmri import window_picture, window_quality
    from brkraw_fmri.quality.common import _detrend

    model, viewer = begin(user, mode)
    for stage in (BEFORE, AFTER):
        if stage == AFTER:
            step_two(model, mode)
        model.open_part = "qc"
        report = judge(model)
        rows, most = quality_pdf.carpet_numbers(report.carpet)
        kept, kept_most = report.curves["carpet"]
        assert kept is report.carpet_picture()[0] and kept_most == most
        np.testing.assert_array_equal(kept, rows)
        bars = report.histogram()
        assert bars is report.curves["histogram"] and bars["count"] == len(report.tsnr_values())
        assert bars["median"] == report.tsnr_percentiles()[50]

        figure = drawn(report.curves)
        carpet, hist = titled(figure, "Signal of"), titled(figure, "tSNR of")
        assert carpet.get_title() == window_quality._CARPET % (len(rows), most, most)
        np.testing.assert_array_equal(carpet.images[0].get_array(), rows)
        times = figure.axes[:figure.axes.index(carpet) + 1]
        assert figure.axes.index(hist) == len(times) and times[-2].get_title().startswith("DVARS")
        for axes in times:
            assert axes.get_xlim() == carpet.get_xlim()
            box, under = axes.get_position(), carpet.get_position()
            assert (box.x0, box.width) == pytest.approx((under.x0, under.width))
        assert carpet.get_xlabel() == "volume of the scan"
        np.testing.assert_allclose([p.get_height() for p in hist.patches], bars["share"])
        assert [t.get_text() for t in hist.texts] == ["median %.3g" % bars["median"]]
        assert list(hist.lines[0].get_xdata()) == [bars["median"]] * 2
        renderer = figure.canvas.get_renderer()
        for axes in figure.axes:
            for text in [axes.title, axes.xaxis.label] + list(axes.texts):
                box = text.get_window_extent(renderer)
                assert not text.get_text() or (
                    box.x0 >= -0.5 and box.x1 <= figure.bbox.width + 0.5), text.get_text()
        # "Save picture..." draws the same data with the same function
        png, why = window_picture.render(
            lambda f, d: window_quality.QualityBodies._draw_qc(None, f, d), report.curves,
            800, 2400, 150.0)
        assert why == "" and png[1:4] == b"PNG"

        # the map choice: one layer, no new report
        tsnr, mask = report.items["tsnr_map"].value, report.mask
        mean, sd = report.map_of("mean")[0], report.map_of("sd")[0]
        known = np.isfinite(tsnr)
        np.testing.assert_allclose(mean[known] / sd[known], tsnr[known], rtol=1e-4)
        if stage == BEFORE:
            series = viewer.made.data()[..., LEFT_OUT:][mask].astype(float)
            by_hand_sd = np.sqrt((_detrend(series) ** 2).sum(axis=1) / (series.shape[1] - 1))
            np.testing.assert_allclose(sd[known], by_hand_sd[known[mask]], rtol=1e-3)
        assert model.qc_map_choice() == ("tsnr" if stage == BEFORE else "none")
        for choice, name in (("mean", "Mean"), ("sd", "SD"), ("tsnr", "tSNR"), ("none", "")):
            model.set_qc_map(choice)
            assert model.qc_report() is report and not model.step_busy
            there = [v for v in viewer.layers.items.values()
                     if v["name"] == "%s %s" % (name, stage)]
            if choice == "none":
                assert not there and len(model.qc_map_options()) == 4
                continue
            (layer,) = there
            values, limits = report.map_of(choice)
            assert tuple(layer["window"]) == limits
            assert limits == pytest.approx(np.percentile(values[np.isfinite(values)], (2, 98)))
            assert "%s %.3g to %.3g" % ((name,) + limits) in model.qc_lines().splitlines()
    # the choice stays with the scan
    key = model.key
    model.set_qc_map("sd")
    viewer.look_at(SCANS["rest" if mode == "task" else "task"])
    assert model.key != key and model.qc_map_choice() == "tsnr"
    viewer.look_at(SCANS[mode])
    assert model.qc_map_choice() == "sd"


@pytest.mark.parametrize("case", ["no finite voxel", "one volume", "no tSNR"])
def test_a_picture_without_numbers_is_left_out(case):
    pytest.importorskip("matplotlib")
    from brkraw_fmri.quality import common

    volumes = 1 if case == "one volume" else 20
    tsnr = np.full((2, 2, 2), 30.0)
    carpet = np.random.default_rng(0).random((5, volumes)) + 100
    if case == "no finite voxel":
        carpet[:] = np.nan
    items = {"motion_fd": common.Item("motion_fd", "FD", reason="none"),
             "dvars": common.Item("dvars", "DVARS", {"dvars": np.ones(volumes), "marked": []}),
             "tsnr_map": common.Item("tsnr_map", "tSNR map",
                                     None if case == "no tSNR" else tsnr)}
    report = window_model_quality.QualityReport(
        BEFORE, items, np.ones((2, 2, 2), dtype=bool), np.eye(4), False, (), 0, volumes, (),
        mean=np.ones((2, 2, 2), dtype=np.float32), carpet=np.float32(carpet))
    assert (report.curves["carpet"] is None) == (case != "no tSNR")
    assert (report.curves["histogram"] is None) == (case == "no tSNR")
    figure = drawn(report.curves)
    assert len(figure.axes) == 2  # DVARS and the one picture that is left
    assert (report.map_of("sd") is None) == (case == "no tSNR")
    assert report.map_of("mean") is not None


# -- with Tk -----------------------------------------------------------------------

def _display():
    if tk is None:
        return False
    try:
        tk.Tk().destroy()
    except tk.TclError:
        return False
    return True


@pytest.mark.skipif(not _display(), reason="no display")
def test_the_step_in_the_window(user, monkeypatch):  # noqa: F811
    pytest.importorskip("matplotlib")
    from test_window_gui import check_layout, finish, open_part, settle

    from brkraw_fmri import window

    model, viewer, _folders = user(scan=SCANS["task"])
    model.close()
    monkeypatch.setattr(window.FmriWindow, "screen_width", lambda self: 3000)
    root, errors = tk.Tk(), []
    root.report_callback_exception = lambda *args: errors.append(args)
    try:
        root.maxsize(4000, 4000)
        tab = window.FmriWindowHook().build_tab(root, FakeApp(viewer))
        tab.pack(fill="both", expand=True)
        view = tab.fmri_window
        finish(root, view)
        open_part(root, view, "qc")
        assert view.qc_form.winfo_ismapped() and view.qc_run.instate(["!disabled"])
        view.model.set_mode("task")
        finish(root, view)
        assert view.qc_missing.cget("text") == "Requires: events"
        assert not view.qc_form.winfo_ismapped()
        set_up(view.model, viewer, "task")
        # motion, translations, rotations, DVARS, carpet, histogram
        for stage, pictures in ((BEFORE, 6), (AFTER, 6)):
            if stage == AFTER:
                step_two(view.model, "task")
            if view.model.open_part != "qc":
                open_part(root, view, "qc")
            assert view.qc_head.cget("text") == "" and view.qc_var.get() == stage
            assert view.qc_stages[AFTER].instate(["disabled" if stage == BEFORE else "!disabled"])
            assert not view.qc_table.winfo_ismapped()
            view.qc_run.invoke()
            assert view.qc_run.instate(["disabled"])
            assert view.progress_row.winfo_manager() and view.model.busy
            view.model.wait(60)
            finish(root, view)
            report = view.model.qc_report()
            assert report is not None and report.stage == stage, view.qc_text.cget("text")
            cells = [w.cget("text") for w in view.qc_table.winfo_children()]
            assert cells == [text for row in view.model.qc_rows() for text in row]
            assert ("Requires: step 2" in cells) == (stage == BEFORE)
            marked = "%d of %d marked" % (len(report.marked), report.volumes)
            assert any(cell.startswith(marked) for cell in cells)
            assert view.qc_table.winfo_ismapped() and view.qc_run.instate(["!disabled"])
            assert "tSNR %.3g to %.3g" % report.window in view.qc_text.cget("text").splitlines()
            assert "marked" not in view.qc_text.cget("text")
            assert stage in view.results_title.cget("text")
            axes = view.curves_canvas.figure.axes
            assert len(axes) == pictures
            # the curve, and one line for every marked volume
            assert len(axes[-3].lines) == 1 + len(report.marked)
            assert view.qc_map_choice.box.winfo_ismapped()
            assert view.qc_map_choice.box.get() == "tSNR"
            assert len(layers(viewer)) == 1
            check_layout(view, view.parts["qc"]["body"])
        open_part(root, view, "scan")
        assert view.curves_frame is None and not layers(viewer)
        settle(root)
    finally:
        root.destroy()
    assert view.closed and errors == []


def test_the_report_names_the_response(user, monkeypatch, tmp_path):  # noqa: F811
    """P2: the note is in the record and the PDF of the report."""
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    model, _viewer = begin(user, "task", mask=False)
    step_two(model, "task")
    assert model.set_glm_field("response", "mouse") == ""
    report = judge(model)
    assert "Response of the task items: mouse." in report.notes
    assert report.made_with["response"]["DOI"] == "10.3389/fnins.2023.1187328"
    assert report.made_with["task_settings"]["response"]["params"]["peak"] == 4.95


@pytest.mark.parametrize("parameters, graphs", [(True, 4), (False, 2)])
def test_every_graph_has_its_height(parameters, graphs):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from brkraw_fmri import window_picture, window_quality

    zeros, three = np.zeros(20), np.zeros((20, 3))
    moved = {"translations": three, "rotations": three, "translation_labels": ["x", "y", "z"],
             "rotation_labels": ["rx", "ry", "rz"]} if parameters else None
    data = {"volume": np.arange(20), "motion": zeros, "motion_marked": [3], "motion_limit": 0.1,
            "parameters": moved, "dvars": zeros + 1, "dvars_marked": []}
    figure = Figure(figsize=(478 / 96.0, 420 / 96.0), dpi=96)
    canvas = FigureCanvasAgg(figure)
    window_picture.plain(figure)
    window_quality.QualityBodies._draw_qc(None, figure, data)
    assert not figure.fmri_fill
    figure.set_figheight(figure.fmri_need / 72.0)
    figure.fmri_layout()
    canvas.draw()
    assert len(figure.axes) == graphs
    for axes in figure.axes:
        assert axes.get_window_extent().height >= 110
    # fewer graphs take less height
    assert figure.fmri_need == 54 + graphs * 86 + (graphs - 1) * 34


# -- the motion of the original scan -------------------------------------------------

ONLY = "Motion is shown only; this report uses the images without correction."


def counted(monkeypatch):
    """One entry for every call of ``motion.realign_file``."""
    calls, real = [], motion.realign_file

    def realign(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(motion, "realign_file", realign)
    return calls


def original(model):
    """The report of the original scan."""
    model.set_qc_stage(BEFORE)  # only when both stages can be judged
    report = judge(model)
    assert report.stage == BEFORE
    return report


def blobs(shape, voxel, params):
    """A smooth series: volume t is the object moved by ``params[t]`` (tx ty tz rx ry rz)."""
    grid = motion._grid_mm(shape, voxel)
    half = (np.array(shape) * voxel / 2.0)[:, None]
    out = np.empty(shape + (len(params),))
    for t, row in enumerate(params):
        back = np.linalg.inv(motion.rigid_matrix(row))
        u = (back[:3, :3] @ grid + back[:3, 3:]) / half
        value = sum(a * np.exp(-((u - np.array(c)[:, None]) ** 2).sum(axis=0) / (2 * s * s))
                    for a, c, s in ((1000.0, (0.0, 0.0, 0.0), 0.45),
                                    (600.0, (0.35, 0.2, 0.2), 0.25),
                                    (500.0, (-0.3, -0.35, -0.2), 0.25)))
        out[..., t] = value.reshape(shape)
    return out


def test_a_known_shift_and_rotation_come_back(user, monkeypatch):  # noqa: F811
    model, viewer = begin(user, "rest", mask=False)
    real = viewer.get_series
    voxel = np.asarray(viewer.made.voxel, dtype=float)
    volumes = viewer.made.data().shape[3]
    moved = np.zeros((volumes, 6))
    at = LEFT_OUT + (volumes - LEFT_OUT) // 2
    step = np.array([0.3 * voxel[0], -0.25 * voxel[1], 0.0, 0.0, 0.0, 0.03])
    moved[at:] = step

    def series():
        data, affine = real()
        return blobs(data.shape[:3], voxel, moved), affine

    monkeypatch.setattr(viewer, "get_series", series)
    report = original(model)
    at -= LEFT_OUT
    found = report.parameters[at:].mean(axis=0) - report.parameters[:at].mean(axis=0)
    assert np.allclose(found[:3], step[:3], atol=0.1 * voxel.min()), found
    assert np.allclose(found[3:], step[3:], atol=0.008), found


def test_the_motion_is_shown_and_no_image_is_corrected(user, monkeypatch):  # noqa: F811
    model, _viewer = begin(user, "rest")
    with monkeypatch.context() as patch:
        def fails(*args, **kwargs):
            raise ValueError("no motion here")

        patch.setattr(motion, "realign_file", fails)
        plain = original(model)
    rows = {title: text for title, text, _level in plain.rows()}
    assert rows["FD"] == "not computed: the motion could not be estimated (no motion here)"
    assert plain.parameters is None and not model.can_plot_motion() and ONLY not in plain.notes
    report = original(model)
    assert report.parameters.shape == (report.volumes, 6) and model.can_plot_motion()
    assert np.array_equal(report.mean, plain.mean) and np.array_equal(report.carpet, plain.carpet)
    assert np.array_equal(report.items["tsnr_map"].value, plain.items["tsnr_map"].value,
                          equal_nan=True)
    assert np.array_equal(report.curves["dvars"], plain.curves["dvars"], equal_nan=True)
    assert report.marked == plain.marked
    rows = {title: text for title, text, _level in model.qc_rows()}
    assert rows["FD"].startswith("largest ")
    assert rows["Global signal"] == "Requires: step 2"
    lines = model.qc_lines()
    assert ONLY in lines and "Translation (mm): " in lines and "Rotation (deg): " in lines
    record = window_model_quality.report_record(report)
    assert record["numbers"]["motion_fd"] and ONLY in record["notes"]
    table, _columns = window_model_quality.report_curves(report)
    assert all(row[1] is not None for row in table)
    pytest.importorskip("matplotlib")
    figure = drawn(report.curves)
    titles = [a.get_title() or a.get_title(loc="left") for a in figure.axes]
    assert titles[1:3] == ["Translation", "Rotation"] and "DVARS" not in titles[0]


def test_one_slice_says_why_there_is_no_motion(user, monkeypatch):  # noqa: F811
    model, viewer = begin(user, "rest", mask=False)
    real = viewer.get_series

    def series():
        data, affine = real()
        return data[:, :, :1], affine

    monkeypatch.setattr(viewer, "get_series", series)
    calls = counted(monkeypatch)
    report = original(model)
    assert not calls and report.parameters is None
    assert report.items["motion_fd"].reason == (
        "not computed: a scan of one slice has no motion estimate")
    assert report.items["tsnr_map"].value is not None


def test_a_second_press_does_not_estimate_again(user, monkeypatch):  # noqa: F811
    model, _viewer = begin(user, "rest")
    calls = counted(monkeypatch)
    first = original(model)
    second = original(model)
    assert len(calls) == 1 and np.array_equal(first.parameters, second.parameters)
    assert model.reset("scan") == ""
    assert model.set_left_out(str(LEFT_OUT + 1), model.key) == ""
    go(model, "preprocess")
    assert len(original(model).parameters) == len(first.parameters) - 1 and len(calls) == 2


def test_cancel_while_the_motion_is_estimated(user, monkeypatch):  # noqa: F811
    model, _viewer = begin(user, "rest")
    running, threads = threading.Event(), []

    def asks(*args, cancel=None, **kwargs):
        threads.append(threading.current_thread())
        running.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled("realign")

    monkeypatch.setattr(motion, "realign_file", asks)
    model.run_qc()
    assert running.wait(20) and "Estimating motion" in model.busy
    model.cancel()
    threads[0].join(5.0)
    model.wait()
    assert not model._loaded.quality and model._loaded.moved is None
    assert not model._loaded.motion_found and model.message3 == ""


def result_of_step_two(model):
    """(arrays by role, record) of the result of step 2: the role is what its JSON says a file is."""
    shown = Path(model.session.step("preprocess")["files"][0])
    about = json.loads(shown.with_suffix(".json").read_text())
    arrays = {role: np.asarray(Held.open(shown.with_name(name)))
              for role, name in about["files"].items()}
    return arrays, about["record"]


@pytest.mark.parametrize("smooth", [True, False])
def test_step_two_takes_the_kept_series(user, monkeypatch, smooth):  # noqa: F811
    model, viewer = begin(user, "rest")
    calls = counted(monkeypatch)
    assert model.motion_done() == ""
    original(model)
    assert model.motion_done() == "already done, step 3"
    assert model.set_field("smooth_on", smooth) == ""
    step_two(model, "rest")
    assert len(calls) == 1
    arrays, record = result_of_step_two(model)
    taken = model._loaded.results[model.key]["motion"]
    assert record.pop("motion_made_in") == "step 3 Data quality"
    assert model.reset("preprocess") == ""
    model._loaded.moved = None  # now from the start
    step_two(model, "rest")
    assert len(calls) == 2
    again, from_start = result_of_step_two(model)
    assert "motion_made_in" not in from_start and record == from_start
    assert arrays and set(arrays) == set(again)
    # the kept motion comes from an estimate in the number form of the cache (B8)
    limit = 2e-4 * float(np.mean(viewer.made.data()[viewer.made.mask]))
    for name, value in arrays.items():
        assert np.allclose(value, again[name], rtol=0, atol=limit, equal_nan=True), name
    assert np.array_equal(taken, model._loaded.results[model.key]["motion"])


@pytest.mark.parametrize("case", ["reference", "slice timing", "reset of the scan",
                                  "another scan", "motion file", "unchecked"])
def test_a_kept_series_that_does_not_fit_is_not_used(user,  # noqa: F811
                                                     monkeypatch, tmp_path, case):
    model, viewer = begin(user, "rest")
    calls = counted(monkeypatch)
    original(model)
    if case == "reference":
        assert model.set_field("motion_reference", "first") == ""
    elif case == "slice timing":
        model.set_order("ascending")
    elif case == "unchecked":
        assert model.set_field("motion", False) == ""
    elif case == "another scan":
        viewer.look_at(SCANS["task"])
        viewer.look_at(SCANS["rest"])
        assert model._loaded.moved is None
    elif case == "motion file":
        rows = tmp_path / "motion.txt"
        np.savetxt(str(rows), np.zeros((model._loaded.volumes[model.key] - LEFT_OUT, 6)))
        model.set_motion_file(str(rows))
    else:
        assert model.reset("scan") == ""
        assert model._loaded.moved is None
        go(model, "preprocess")
    assert model.motion_done() == ""
    step_two(model, "rest")
    assert len(calls) == (1 if case in ("unchecked", "motion file") else 2)
    _arrays, record = result_of_step_two(model)
    assert "motion_made_in" not in record


def test_the_original_scan_takes_the_motion_of_step_two(user, monkeypatch):  # noqa: F811
    model, _viewer = begin(user, "rest")
    calls = counted(monkeypatch)
    step_two(model, "rest")
    report = original(model)
    assert len(calls) == 1 and model._loaded.moved is None
    assert np.allclose(report.parameters, model._loaded.results[model.key]["motion"])


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_fd_by_its_name_and_the_radius_in_the_report(user, mode):  # noqa: F811
    """S1 to S4 at both stages: the row, the plot, the limit and the radius of the sum of Power."""
    model, _viewer = begin(user, mode)
    for stage in (BEFORE, AFTER):
        if stage == AFTER:
            step_two(model, mode)
        model.open_part = "qc"
        report = judge(model)
        titles = [title for title, _text, _level in report.rows()]
        assert "FD" in titles and "Motion" not in titles
        record = window_model_quality.report_record(report)
        (row,) = [r for r in record["table"] if r["key"] == "motion_fd"]
        assert row["item"] == "FD" and row["limit"] == 0.05 and "mouse data" in row["rule"]
        volume = model._loaded.master.volume
        (note,) = [n for n in record["notes"] if n.startswith("Sum of Power")]
        assert note.startswith("Sum of Power: head radius ") and note.endswith("(brain mask).")
        radius = float(note.split()[5])
        assert radius == pytest.approx((3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0), rel=0.2)


def test_the_head_radius_field(user):  # noqa: F811
    """S3: empty is automatic, a typed radius counts, 0 is refused."""
    model, _viewer = begin(user, "rest")
    assert model.fields()["radius_mm"] is None
    assert model.set_field("radius_mm", "5") == "" and model.fields()["radius_mm"] == 5.0
    assert model.settings_mapping()["radius_mm"] == 5.0
    assert model.set_field("radius_mm", "0") != "" and model.fields()["radius_mm"] == 5.0
    report = judge_at(model)
    assert "Sum of Power: head radius 5 mm (typed)." in report.notes
    assert model.set_field("radius_mm", "") == "" and model.fields()["radius_mm"] is None


def judge_at(model):
    model.open_part = "qc"
    return judge(model)


def test_the_plot_is_named_fd_and_the_median_is_over_the_bars(user):  # noqa: F811
    """S1 and S7 in the window."""
    pytest.importorskip("matplotlib")
    from brkraw_fmri.window_model_analysis import Say

    model, _viewer = begin(user, "rest")
    report = judge_at(model)
    figure = drawn(report.curves)
    assert Say.MOTION == "FD (mean voxel displacement, mm)"
    titled(figure, Say.MOTION)
    hist = titled(figure, "tSNR of")
    (text,) = hist.texts
    low = text.get_window_extent(figure.canvas.get_renderer()).y0
    assert low > max(bar.get_window_extent().y1 for bar in hist.patches)
