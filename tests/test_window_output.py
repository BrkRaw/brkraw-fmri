"""Step 5 of the fMRI window: save, close, open saved; on the made scans, then with Tk."""
import copy
import csv
import gc
import hashlib
import itertools
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import test_window_steps as made_steps
from test_hrf import BROKEN, GONE, broken
from test_scan_like_window import MadeAPI, bench, turned  # noqa: F401
from test_window_analysis import STUDY as PLANTED_STUDY
from test_window_analysis import curves as ticked
from test_window_analysis import (  # noqa: F401
    EVENTS,
    curves_of,
    data,
    planted,
    prepare,
    ready,
    with_atlas,
)
from test_window_analysis import run as run_glm
from test_window_lock import LOCKED
from test_window_model import FakeApp
from test_window_rest import _display, settle
from test_window_steps import go, lying, set_events_of  # noqa: F401

from brkraw_fmri import (
    analysis,
    motion,
    niseg,
    output,
    output_read,
    paradigm,
    quality_pdf,
    resample,
    steps,
    timing,
    window_model,
    window_model_analysis,
    window_model_output,
    window_model_quality,
)
from brkraw_fmri.quality import common
from brkraw_fmri.window_model import FmriModel
from brkraw_fmri.window_model_quality import AFTER, BEFORE, QualityReport, report_record

try:
    import tkinter as tk

    from test_window_gui import check_layout, finish, open_part, pick, steps_window  # noqa: F401

    from brkraw_fmri import window, window_output
except ImportError:
    tk = None


def curves(model):
    """The curves of the present place, those of a large one too, which are made in a thread."""
    ticked(model)
    model.wait()
    return model.glm_curves()


def did(model, call, *args):
    said = call(*args)
    assert not said, (call.__name__, args, said)
    model.wait(120)


def with_mask(bench):  # noqa: F811
    """Mask of the anatomy, an atlas from the library and both alignments, of a scan that is set."""
    model = bench.model
    go(model, "mask")
    did(model, model.set_anatomy, "scan:3:1")
    did(model, model.make_mask, "niseg:unet/r1")
    go(model, "atlas")
    did(model, model.choose_atlas, "tmpl:mouse|made|1|regions")
    did(model, model.auto_atlas)
    did(model, model.auto_scan)
    assert model.scan_alignment()[0] == "green", model.step_one_text


def preprocessed(bench, mode, step_one=None, **fields):  # noqa: F811
    model = bench.model
    did(model, model.set_mode, mode)
    did(model, model.set_left_out, "4", model.key)
    if mode == "task":
        rows = paradigm.read_events(str(bench.world.written["mouse"][5].events))
        did(model, model.set_events, rows, model.key)
    if step_one is not None:
        step_one(bench)
    go(model, "preprocess")
    for name, value in fields.items():
        did(model, model.set_field, name, value)
    did(model, model.run_preprocess)
    assert model.can_show(), model.message2


def aligned(bench):  # noqa: F811
    """The mask and the atlas are there: only this scan is aligned."""
    go(bench.model, "align")
    did(bench.model, bench.model.auto_scan)
    assert bench.model.scan_alignment()[0] == "green", bench.model.step_one_text


def task(bench, step_one=None):  # noqa: F811
    model = bench.model
    preprocessed(bench, "task", step_one, slice_on=True)
    go(model, "glm")
    did(model, model.set_glm_field, "p", "0.01")
    did(model, model.run_glm)
    assert model.glm_result() is not None, model.message4
    model.set_glm_view("compare", "b > rest")
    model.show_cluster(0)


def rest(bench):  # noqa: F811
    model = bench.model
    bench.api.look_at(8)
    preprocessed(bench, "rest", aligned, smooth_on=True, smooth_mm="0.8")
    go(model, "rest")
    label = next(n for n, name in bench.api.made().names.items() if name == "cortex_left")
    did(model, model.set_rest_field, "seed", "region:%d" % label)
    did(model, model.run_rest)
    assert model.rest_result() is not None, model.message4
    settle(model)
    model.pick_pair(0, 1)


def saved(model):
    model.save_output()
    model.wait(120)
    return model.output_line()


def opened(model):
    model.open_output()
    model.wait(120)
    return model.output_line()


def word(model):
    return {part.key: word for part, _title, _color, word in model.parts()}["output"]


def started_again(bench, monkeypatch, species="mouse", space="subject_ras"):  # noqa: F811
    """The program closed and opened: another model and viewer, an empty cache, no analysis."""
    bench.model.close()
    shutil.rmtree(window_model._cache_root(), ignore_errors=True)

    def computes(*args, **kwargs):
        raise AssertionError("it computes")

    for where, name in ((steps, "preprocess"), (steps, "preprocess_files"),
                        (steps, "align_atlas"), (analysis, "run_task"),
                        (analysis, "run_rest"), (analysis, "seed_map"), (niseg, "predict"),
                        (resample, "mask_affine")):
        monkeypatch.setattr(where, name, computes)
    bench.api = MadeAPI(bench.world, species, 5)
    bench.api.view.space = space
    model = bench.model = FmriModel(FakeApp(bench.api))
    model.attach()
    model.wait()
    model.load_sources()
    model.wait()
    return model


def seen(bench):  # noqa: F811
    """What the user sees of a scan, in the voxel order of the made scan."""
    model = bench.model
    out = {"parts": [(title, color, word) for _part, title, color, word in model.parts()],
           "step 1": (model.step_one_reasons(), model.scan_alignment()[:2],
                      model.atlas_alignment()[:2], model.mask_text(), model.species),
           "scan": (model.tr_field(), model.left_out_text(), model.events()),
           "step 2": (model.fields(), model.estimate()),
           "layers": {v["name"]: (bench.layer(v["name"])[0], v.get("window"), v["names"])
                      for v in bench.api.layers.items.values()}}
    if model.mode == "task":
        found = curves(model)
        out["step 4"] = (model.glm_fields(), model.glm_lines(),
                         [{k: v for k, v in row.items() if k not in ("at", "centroid")}
                          for row in model.glm_table()])
        out["curve"] = [found["voxel"], found["fit"].series, found["fit"].fitted] + [
            c[k] for c in found["around"].conditions.values() for k in ("mean", "sem")]
    else:
        settle(model)
        matrix = model.rest_matrix()
        out["step 4"] = (model.rest_fields(), model.rest_lines(), model.matrix_line(),
                         matrix["names"])
        out["curve"] = [matrix["keep"], matrix["out"]]
    return out


def same(now, before):
    assert set(now) == set(before)
    for part in set(now) - {"layers", "curve"}:
        assert now[part] == before[part], part
    assert set(now["layers"]) == set(before["layers"]) and len(now["layers"]) == 3
    for name, (data, window, names) in before["layers"].items():
        np.testing.assert_array_equal(now["layers"][name][0], data, name)
        assert now["layers"][name][1:] == (window, names)
    assert len(now["curve"]) == len(before["curve"])
    for one, other in zip(now["curve"], before["curve"]):
        np.testing.assert_array_equal(one, other)


def content(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(folder).rglob("*") if p.is_file()}


def test_the_specificity_is_reported_and_saved(bench, monkeypatch, tmp_path):  # noqa: F811
    """S3, S4, cases 6, 7, 8, 10: the row follows step 4, a task has none; what is saved is what
    the panel shows, a second time too, and comes back."""
    from brkraw_fmri.window_model_rest import specificity_of, specificity_rows

    model = bench.model
    bench.api.look_at(8)
    preprocessed(bench, "rest", with_mask, motion=False)
    go(model, "rest")

    def row():
        return {name: (text, level) for name, text, level in model.qc_rows()}.get("Specificity")

    judged(model, BEFORE)
    assert row() is None
    report = judged(model, AFTER)
    assert row() == ("Requires: step 4", "not graded")
    did(model, model.set_rest_field, "specificity", True)
    for field, name in (("pair_a", "cortex_left"), ("pair_b", "cortex_right"),
                        ("against", "thalamus")):
        did(model, model.set_rest_field, field, name)
    # the crosshair of this viewer is outside the brain, where there is no seed map
    label = next(n for n, name in bench.api.made().names.items() if name == "cortex_left")
    did(model, model.set_rest_field, "seed", "region:%d" % label)
    did(model, model.run_rest)
    settle(model)
    assert model.rest_result().seed is not None, model.rest_lines()
    found, shown = specificity_of(model.rest_result().result), model.rest_specificity()
    text, level = row()
    assert model.qc_report() is report and level == "not graded"
    # T6: two numbers here, the intervals and the claim in the PDF
    assert text == "S %.2f | %.2f" % (found["keep"]["s"], found["out"]["s"])
    ((full, _level),) = [(text, level) for name, text, level in model._qc_with_four(
        model.key, report).rows() if name == "Specificity"]
    assert full.endswith("claim: " + (found["claim"] or "none; " + found["reason"]))
    assert saved(model).startswith("Saved"), model.output_line()

    (func,) = Path(model.output_folder()).glob("sub-*/**/func")
    (table,), (record,) = func.glob("*_desc-specificity.tsv"), func.glob("*_desc-specificity.json")
    assert json.loads(record.read_text()) == json.loads(output._json_text(found["record"]))
    for side in ("with_global_signal_regression", "without_global_signal_regression"):
        assert found["record"][side]["homotopic_index"] is None
    lines = rows_of(table)
    assert not [name for name in lines[0] if "homotopic" in name]
    panel = {row[0]: row[1:] for row in specificity_rows(found)}
    for at, line in enumerate(lines):
        for column, name in (("r_connected", "r of cortex_left and cortex_right"),
                             ("r_not_connected", "r of both with thalamus"),
                             ("left_right_1_r", "Left against right: cortex_left, cortex_right")):
            assert "%.2f" % float(line[column]) == panel[name][at], column
        value, low, high = (line[c] for c in ("s", "s_ci95_low", "s_ci95_high"))
        start = "%.2f " % float(value) + ("(no interval: " if low == high == "n/a" else
                                          "[%.2f, %.2f]" % (float(low), float(high)))
        assert panel["Difference S [95 % interval]"][at].startswith(start)
        assert line["left_right_1"] == "cortex_left; cortex_right"
        assert (line["left_right_2"], line["left_right_2_r"], line["left_right_2_reason"]) == (
            "thalamus", "n/a", "the name gives no side")
    assert panel["Left against right: thalamus"] == ("-", "-")
    assert [line["global_signal"] for line in lines] == ["kept", "taken out"]
    for line, side in zip(lines, ("keep", "out")):
        one = found[side]
        assert (line["connected_1"], line["connected_2"], line["not_connected"]) == (
            "cortex_left", "cortex_right", "thalamus")
        for column, value in (("r_connected", one["r_connected"]), ("s", one["s"]),
                              ("r_not_connected", one["r_unconnected"]),
                              ("n_eff_connected", one["n_eff_connected"]),
                              ("tsnr_not_connected", found["tsnr"]["thalamus"])):
            assert line[column] == cell(value), column
        assert (line["claim"], line["reason"]) == (found["claim"] or "n/a", found["reason"])
    (after,) = func.glob("*_desc-qcafter_qc.json")
    (entry,) = [r for r in json.loads(after.read_text())["table"] if r["key"] == "specificity"]
    assert (entry["shown"], entry["level"]) == (full, level)
    if not quality_pdf.missing():
        (pdf,), (plain,) = (func.rglob("*_desc-qc%s_report.pdf" % s) for s in ("after", "before"))
        count = [len(re.findall(rb"/Type /Page\b", p.read_bytes())) for p in (pdf, plain)]
        assert count[0] >= count[1] + 2
    # T2, rows with a P: the rule of the colors is in the record of the maps
    (settings,) = func.glob("*_provenance.json")
    colors = [text for path in [settings] + sorted(func.glob("*.json"))
              for text in [path.read_text()] if "map_colors" in text]
    assert any("the same below 0" in text for text in colors)
    assert any("2nd to 98th percentile" in text for text in colors)
    fields, first = model.rest_fields(), model.output_folder()
    assert model.set_output_folder(str(tmp_path / "again")) == ""
    assert saved(model).startswith("Saved"), model.output_line()
    for one in (table, record):
        (other,) = (tmp_path / "again").rglob(one.name)
        assert other.read_bytes() == one.read_bytes()
    assert model.set_output_folder(first) == ""

    bench.api.look_at(5)
    preprocessed(bench, "task", aligned, motion=False)
    judged(model, AFTER)
    assert row() is None and model.qc_rows()

    model = started_again(bench, monkeypatch)
    bench.api.look_at(8)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.rest_specificity() == shown and model.rest_fields() == fields
    did(model, model.reset, "rest")
    assert model.rest_specificity() is None
    judged(model, AFTER)
    assert row() == ("Requires: step 4", "not graded")


def take_result(model):
    """Only a locked step is saved: a result to look at is taken first."""
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.continue_step("preprocess") == ""


@pytest.mark.parametrize("with_file", [True, False])
def test_the_order_of_a_par_file_and_the_motion_series_come_back(bench, monkeypatch, tmp_path,  # noqa: F811
                                                               with_file):
    model = bench.model
    preprocessed(bench, "rest", with_mask)
    if with_file:
        go(model, "preprocess")
        par = tmp_path / "motion.par"
        par.write_text("0 0 0 0 0 0\n" * model._loaded.volumes[model.key])
        model.set_motion_file(str(par))
        did(model, model.run_preprocess)
    take_result(model)
    assert saved(model).startswith("Saved"), model.output_line()
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    if with_file:
        assert model.motion_file_note() == motion.PAR_NOTE
        assert model.motion_requires() == "Requires: motion correction (step 2)"
    else:
        assert model.motion_file_note() == "" and model.motion_requires() == ""
        did(model, model.show_motion)
        assert model.shown_motion(), model.message2


def test_folder_and_names_are_proposed_and_can_be_changed(bench, tmp_path):  # noqa: F811
    """S1"""
    model = bench.model
    assert model.output_folder() == str(output.study_root(str(tmp_path / "mouse")).path)
    assert model.output_names() == {"subject": "mouse", "session": "", "task": "rest", "run": "1"}
    did(model, model.set_mode, "task")
    assert model.output_names()["task"] == "EPItask"
    for name, text in (("subject", "m 1"), ("run", "x"), ("task", "a_b")):
        assert model.set_output_name(name, text).startswith("Not taken")
    for name, text in (("subject", "m1"), ("session", "2"), ("task", "stim"), ("run", "3")):
        assert model.set_output_name(name, text) == ""
    assert model.set_output_folder(str(tmp_path / "mouse")).startswith("Not taken")
    assert model.set_output_folder(str(tmp_path / "other")) == ""
    assert saved(model) == "Not saved: no result of this scan is locked yet."
    assert not (tmp_path / "other").exists()
    preprocessed(bench, "task", motion=False)
    go(model, "glm")
    assert "2  Preprocess" in saved(model) and "GLM" not in model.output_line()
    (found,) = (tmp_path / "other").glob("sub-m1/ses-2/func/*_provenance.json")
    assert found.name.startswith("sub-m1_ses-2_task-stim_run-3_")
    bench.api.look_at(8)  # the subject is of the study, the task of the scan
    assert model.output_names() == {"subject": "m1", "session": "2", "task": "rest", "run": "1"}


def test_save_says_where_and_overwrites_nothing(bench, monkeypatch, tmp_path):  # noqa: F811
    """S2"""
    model = bench.model
    task(bench)
    folder, threads, real = model.output_folder(), [], output.save_scan

    def save_scan(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(output, "save_scan", save_scan)
    assert word(model) == "not saved"
    line = saved(model)
    assert line.startswith("Saved in %s" % folder) and "4  GLM" in line and "2  Preprocess" in line
    assert threads and threads[0] is not threading.main_thread()
    assert word(model) == "saved"
    before = content(folder)
    assert "uality" not in line and not [name for name in before if "desc-qc" in name]
    for subject in ("", "another"):  # another name does not save it twice either
        assert model.set_output_name("subject", subject) == ""
        assert saved(model) == "Saved already: choose another folder" == model.output_line()
        assert content(folder) == before
    assert model.set_output_folder(str(tmp_path / "second")) == ""
    assert saved(model).startswith("Saved in %s" % (tmp_path / "second"))
    assert content(folder) == before
    did(model, model.reset, "glm")
    assert word(model) == "not saved"


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_open_saved_shows_the_same(bench, monkeypatch, space):  # noqa: F811
    """S3: a task and a resting scan of one study, saved in one space and opened in another."""
    bench.api.view.space = "scanner"
    bench.api.events.emit("viewer_ready")
    task(bench, with_mask)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    before = seen(bench)
    rest(bench)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    at_rest, kept = seen(bench), bench.model.rest_result()

    model = started_again(bench, monkeypatch, space=space)
    assert model.glm_result() is None and not bench.api.layers.items
    assert opened(model).startswith("Opened from"), model.output_line()
    now = seen(bench)
    same(now, before)
    for one, other in zip(now["curve"], before["curve"]):  # the voxel, its series, the fit
        np.testing.assert_array_equal(one, other)
    assert all(model._loaded.steps.status(model.key, step) == LOCKED
               for step in ("scan", "mask", "atlas", "align", "preprocess", "glm"))
    assert "is locked" in opened(model)  # work is never replaced
    bench.api.look_at(8)
    assert opened(model).startswith("Opened from"), model.output_line()
    same(seen(bench), at_rest)
    for name in ("alff", "falff", "reho"):
        np.testing.assert_array_equal(getattr(model.rest_result().result, name),
                                      np.float32(getattr(kept.result, name)))


def test_clusters_by_region_are_saved_and_opened(bench, monkeypatch):  # noqa: F811
    """G2, K6: the way, the regions, the drop and the table come back."""
    task(bench, with_mask)
    model = bench.model
    did(model, model.reset, "glm")
    did(model, model.set_glm_field, "clusters_by", "region")
    did(model, model.run_glm)
    chosen = model.glm_table()[0]["name"]  # a region that has voxels above the threshold
    label = next(n for n, name in bench.api.made().names.items() if name == chosen)
    did(model, model.reset, "glm")
    did(model, model.set_glm_field, "cluster_regions", [label])
    did(model, model.set_glm_field, "drop_small_parts", False)
    did(model, model.run_glm)
    model.set_glm_view("sort", ["name", False])
    model.set_glm_view("goto", "centroid")
    fields = model.glm_fields()
    table = [{k: v for k, v in row.items() if k not in ("at", "centroid")}
             for row in model.glm_table()]
    assert table and {row["name"] for row in table} == {chosen}
    assert saved(model).startswith("Saved"), model.output_line()

    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.glm_fields() == fields
    settings = model.glm_result().result.settings
    assert (settings.clusters_by, settings.cluster_regions, settings.drop_small_parts) == (
        "region", (label,), False)
    assert [{k: v for k, v in row.items() if k not in ("at", "centroid")}
            for row in model.glm_table()] == table


def test_kept_curves_are_saved_and_opened(bench, monkeypatch, tmp_path):  # noqa: F811
    """C5: one table per place with Keep; opened again they are there, and count as saved."""
    task(bench, with_mask)
    model, shown = bench.model, {}
    label = next(n for n, name in bench.api.made().names.items() if name == "cortex_left")
    for what, region in (("cluster", ""), ("region", str(label))):
        model.set_glm_view("region", region)
        model.set_glm_view("curves", what)
        found = shown[curves(model)["name"]] = curves(model)
        assert found["fit"] is not None, found["line"]
        model.keep_curves(True)
    assert "Save writes the curves of 2 places too" in model.output_line()
    line = saved(model)
    assert line.startswith("Saved in") and "curves of 2 places" in line
    assert "Save writes" not in line and word(model) == "saved" and model.unsaved() == []
    files = sorted(Path(model.output_folder()).rglob("*_place-*_desc-perievent_timeseries.tsv"))
    assert len(files) == 2
    seen_places = set()
    for file in files:
        head, *rows = [line.split("\t") for line in file.read_text().splitlines()]
        # how a cluster was chosen stands in its table only
        cluster = rows[0][0].startswith("Cluster ")
        assert head == ["place", "voxels", "condition", "time", "mean", "sem", "events",
                        "fitted"] + ["note"] * cluster
        assert not cluster or all("the same data" in row[8] and len(row) == 9 for row in rows)
        (place,), (voxels,) = {row[0] for row in rows}, {int(row[1]) for row in rows}
        seen_places.add(place)
        found = shown[place]
        assert voxels == found["where"].sum()
        for name, curve in found["around"].conditions.items():
            own = np.array([[np.nan if v == "n/a" else float(v) for v in row[3:8]]
                            for row in rows if row[2] == name])
            np.testing.assert_array_equal(own, np.column_stack([
                found["around"].time, curve["mean"], curve["sem"],
                curve["n"], found["model"].conditions[name]["mean"]]))
    assert seen_places == set(shown)
    fields, kept = model.glm_fields(), model.glm_result().places

    model = started_again(bench, monkeypatch, space="scanner")
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.glm_fields() == fields and word(model) == "saved" and model.unsaved() == []
    again = model.glm_result().places
    assert [(o.place, o.voxels, o.of, o.id) for o in again] == [
        (o.place, o.voxels, o.of, o.id) for o in kept]
    for one, other in zip(again, kept):
        assert repr(one.rows) == repr(other.rows)
    found = curves(model)
    assert found["title"] == shown["cortex_left"]["title"] and model.curves_kept()
    np.testing.assert_array_equal(found["where"], shown["cortex_left"]["where"])
    np.testing.assert_array_equal(found["fit"].series, shown["cortex_left"]["fit"].series)
    places = []
    with monkeypatch.context() as patch:
        patch.setattr(quality_pdf, "missing", lambda: "")
        patch.setattr(quality_pdf, "write_glm", lambda report, *args: places.append(
            report.places) or b"%PDF")
        assert model.set_output_folder(str(tmp_path / "again")) == ""
        assert saved(model).startswith("Saved in"), model.output_line()
    assert len(places) == len(list((tmp_path / "again").rglob("*_desc-report.pdf"))) > 1
    assert {one.name for one in places[0]} == set(shown)
    for one in places[0]:  # the PDF after "Open saved" has the same curves
        assert one.voxels == shown[one.name]["where"].sum()
        np.testing.assert_array_equal(one.curves["fit"].series, shown[one.name]["fit"].series)
    model.keep_curves(False)
    assert word(model) == "not saved" and model.unsaved()
    assert model.set_output_folder(str(tmp_path / "second")) == ""
    assert "curves of 1 place" in saved(model)
    assert len(list((tmp_path / "second").rglob("*_place-*.tsv"))) == 1


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_label_signals_are_saved_and_opened(bench, monkeypatch, space):  # noqa: F811
    """L6: names, layer, voxels and signals come back without the layer, and it can run again."""
    model, api = bench.model, bench.api
    drawn = np.array(api.made().labels, dtype=np.int32)
    numbers = sorted(int(n) for n in np.unique(drawn) if n and (drawn == n).sum() >= 10)[:2]
    preprocessed(bench, "task", None, motion=False)
    go(model, "preprocess")
    view, shown = turned(drawn, api.made().affine, api.view.space)
    lid = api.layers.put(view, shown, "my atlas", {n: "region %d" % n for n in numbers})
    items, chosen = model.look_at_labels(lid)
    assert chosen == [] and len(items) >= 2
    model.choose_labels(numbers)
    did(model, model.run_preprocess)
    assert model.can_show(), model.message2
    first = bench.calls[-1][4].record["label_signal"]
    kept, order = model._vals()["labels"], model.estimate()
    go(model, "glm")
    did(model, model.run_glm)
    assert "label_region %d" % numbers[0] in model.glm_result().result.model.names
    fields, choice = model.fields(), model.label_choice()
    assert saved(model).startswith("Saved"), model.output_line()

    real = steps.preprocess_files  # the spy of the bench, which notes each call
    model = started_again(bench, monkeypatch, space=space)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert not model.signal_layers()
    assert (model.fields(), model.label_choice(), model.estimate()) == (fields, choice, order)
    again = model._vals()["labels"]
    assert again["labels"] == kept["labels"] and again["source"] == "my atlas"
    assert again["id"] == kept["id"] and np.allclose(again["affine"], kept["affine"])
    assert np.array_equal(again["data"], kept["data"])
    monkeypatch.setattr(steps, "preprocess_files", real)
    did(model, model.reset, "preprocess")
    did(model, model.run_preprocess)
    second = bench.calls[-1][4].record["label_signal"]
    for one, other in zip(first["labels"], second["labels"]):
        assert (one["name"], one["used"], one["voxels"]) == (other["name"], other["used"], other["voxels"])
        np.testing.assert_allclose(one["signal"], other["signal"], rtol=1e-4)


def test_labels_of_the_atlas_go_stale_after_open_saved(bench, monkeypatch):  # noqa: F811
    """L6: opened again, the labels of the atlas of step 1 still know where it lay."""
    preprocessed(bench, "task", with_mask, motion=False)
    model = bench.model
    go(model, "preprocess")
    lid, name = model.signal_layers()[0]
    assert name == "Atlas"
    data = bench.api.layers.items[lid]["data"]
    found = model.look_at_labels(lid)
    assert found is not None, model.message2
    counts = {n: int((data == n).sum()) for n, _name in found[0]}
    model.choose_labels(sorted(counts, key=counts.get)[-2:])
    did(model, model.run_preprocess)
    assert model.can_show(), model.message2
    go(model, "glm")
    choice, kept = model.label_choice(), model._vals()["labels"]
    assert saved(model).startswith("Saved"), model.output_line()

    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    again = model._vals()["labels"]
    assert model.label_choice() == choice and kept["placed"] is not None
    assert again["placed"] == kept["placed"]
    did(model, model.reset, "preprocess")
    assert model._inputs().labels["id"] == kept["id"]  # nothing is stale yet
    did(model, model.reset, "align")
    moved = np.eye(4)
    moved[0, 3] = 1.0
    run = model._begin("align", "message1")
    assert model._keep_alignment(model._loaded, run, moved, "by hand") == ""
    model.changed()
    go(model, "preprocess")
    assert model.estimate()[1][0] == "Atlas changed: choose the labels again"
    model.run_preprocess()
    model.wait()
    assert model.message2 == "Atlas changed: choose the labels again" and not model.can_show()


def test_the_work_goes_on_after_open_saved(bench, monkeypatch):  # noqa: F811
    """S3: the steps are as they were: a reset and a new run give the same map."""
    task(bench)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    first, run_task = bench.model.glm_result().result, analysis.run_task
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    monkeypatch.setattr(analysis, "run_task", run_task)
    did(model, model.reset, "glm")
    assert model.glm_fields()["p"] == 0.01
    did(model, model.run_glm)
    again = model.glm_result().result
    for name in first.maps:
        np.testing.assert_allclose(again.maps[name]["z"], first.maps[name]["z"], atol=2e-3)


def test_a_save_of_the_old_volume_time_keeps_it(bench, monkeypatch):  # noqa: F811
    """A result saved when a volume counted at its start is read with its times, not computed again."""
    now, head = timing.volume_time, analysis._head

    def before(*args, **kwargs):
        record = head(*args, **kwargs)
        record.pop("volume_time", None)
        return record

    monkeypatch.setattr(timing, "volume_time", lambda tr, slice_reference=None: (0.0, "start"))
    monkeypatch.setattr(analysis, "_head", before)
    task(bench)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    shown = curves(bench.model)
    monkeypatch.setattr(timing, "volume_time", now)
    monkeypatch.setattr(analysis, "_head", head)
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    result, again = model.glm_result().result, curves(model)
    assert result.reference == 0.0 and "volume_time" not in result.record
    assert again["fit"].time[0] == 0.0 and (again["around"].time == 0.0).any()
    for name in ("fit", "around"):
        np.testing.assert_array_equal(again[name].time, shown[name].time)


def test_a_point_without_a_value_is_saved_and_read(bench, monkeypatch):  # noqa: F811
    """Without slice timing an event between two volumes has no value at the last point before it."""
    model = bench.model
    preprocessed(bench, "task")
    go(model, "glm")
    did(model, model.set_glm_field, "p", "0.01")
    did(model, model.run_glm)
    model.show_cluster(0)
    shown = curves(model)
    around = shown["around"]
    at = int(np.flatnonzero(around.time < 0)[-1])
    lost = {name: c["used"] - int(c["n"][at]) for name, c in around.conditions.items()}
    assert lost["a"] == around.conditions["a"]["used"] > 0  # each needs a volume after it
    assert np.isnan(around.conditions["a"]["mean"][at])
    assert np.isnan(shown["model"].conditions["a"]["mean"][at])
    model.keep_curves(True)
    assert saved(model).startswith("Saved"), model.output_line()
    (table,) = Path(model.output_folder()).rglob("*_place-*_desc-perievent_timeseries.tsv")
    rows = [line.split("\t") for line in table.read_text().splitlines()[1:]]
    row = [r for r in rows if r[2] == "a"][at]
    assert row[4:8] == ["n/a", "n/a", "0", "n/a"]

    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    result, again = model.glm_result().result, curves(model)
    said = result.record["modules"]["peri_event"]["no_value"]
    assert said["time_s"] == pytest.approx(around.time[at])
    # a volume left out by motion at that point is counted for itself
    assert said["events"]["a"] == lost["a"] and said["events"]["b"] <= lost["b"]
    for made in ("around", "model"):
        for name, curve in shown[made].conditions.items():
            np.testing.assert_allclose(again[made].conditions[name]["mean"], curve["mean"],
                                       atol=1e-4)
    assert model.curves_kept()


def told(bench, model):  # noqa: F811
    """"Open saved": (the line, the texts of level WARNING in the Log)."""
    logged = []
    bench.api.log = lambda text, level="INFO", source=None: logged.append((level, text))
    line = opened(model)
    return line, "\n".join(text for level, text in logged if level == "WARNING")


def one_line(line):
    """What the window says when something was left out: no file and no reason."""
    return re.fullmatch(r"Opened, saved \d{4}-\d\d-\d\d \d\d:\d\d: something was left out, "
                        r"see the log\.", line) is not None


def rewritten(record, change, fits=False):
    """The provenance file changed; ``fits``: with the checksum of its settings."""
    data = json.loads(record.read_text())
    change(data)
    if fits:
        data["settings_hash"] = window_model_output._settings_hash(data["steps"])
    record.write_text(json.dumps(data))


def test_what_does_not_fit_is_named_and_not_shown(bench, monkeypatch):  # noqa: F811
    """S4, O1 to O3: without step 1; the GLM is damaged, or its settings, or all, or none of it."""
    task(bench)
    folder = Path(bench.model.output_folder())
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    (z,) = folder.rglob("*contrast-aVsrest_stat-z_statmap.nii.gz")
    (record,) = folder.rglob("*_provenance.json")
    (series,) = folder.rglob("*_desc-preproc_bold.nii.gz")
    (log,) = folder.rglob("*_log.txt")
    whole = {path: path.read_bytes() for path in (z, record, series, log)}

    def refused(*words, log=""):
        line, logged = told(bench, model)
        assert line.startswith("Not opened") and all(w in line for w in words), line
        assert log in logged and bool(log) == bool(logged), logged
        assert model.glm_result() is None and not bench.api.layers.items
        assert model._loaded.steps.open_step(model.key) == "scan"
        assert not list(Path(window_model._cache_root()).rglob("*.nii"))

    def left_out(name, glm=False):
        line, logged = told(bench, model)
        assert one_line(line), line
        assert name in logged, logged
        assert model.can_show() and (model.glm_result() is not None) == glm
        assert model._loaded.steps.open_step(model.key) == (None if glm else "glm")
        assert glm or not bench.api.layers.items
        assert model.glm_fields()["p"] == 0.01 and model.unsaved() == []
        did(model, model.reset, "scan")
        for path, data in whole.items():
            path.write_bytes(data)

    z.write_bytes(whole[z][:-1] + b"x")
    left_out(z.name + " is changed")
    z.unlink()
    left_out(z.name + " is missing")
    assert '"p": 0.01' in record.read_text()
    record.write_text(record.read_text().replace('"p": 0.01', '"p": 0.05'))
    left_out(record.name + " is changed")
    log.write_bytes(whole[log][:-1] + b"x")  # it is of no step
    left_out(log.name + " is changed", glm=True)
    log.unlink()
    left_out(log.name + " is missing", glm=True)
    rewritten(record, lambda data: data.update(settings_hash="0" * 12))
    left_out(record.name + " is changed", glm=True)
    rewritten(record, lambda data: data["steps"].pop("4_glm"))
    left_out(record.name + " is changed")

    series.write_bytes(whole[series][:-1] + b"x")
    refused("nothing saved of scan 5", "is intact, see the log", log=series.name)
    series.write_bytes(whole[series])
    rewritten(record, lambda data: data["steps"].pop("2_preprocess"))
    refused("nothing saved of scan 5", log="2_preprocess, from which it was computed, is missing")
    record.write_text("{")
    refused("see the log", log=record.name + ": the provenance file is damaged")
    record.unlink()
    refused("see the log", log=record.name + " is missing")
    record.write_bytes(whole[record])
    log.with_name("my_log.txt").write_text("a file of the user stops nothing")
    before = content(folder)

    model = started_again(bench, monkeypatch, species="rat")
    refused("no saved results")
    assert model.set_output_folder(str(folder)) == ""
    refused("scan 5", "another study")
    model = started_again(bench, monkeypatch)
    line, logged = told(bench, model)
    assert line == "Opened from %s." % folder and logged == ""
    assert content(folder) == before  # opening changes nothing


def test_the_steps_before_the_damaged_one_are_opened(bench, monkeypatch, tmp_path):  # noqa: F811
    """O1, O4: with all steps; what is opened is what was saved, the rest is open with its settings
    and can be run."""
    computing = {name: getattr(where, name) for where, name in (
        (steps, "preprocess_files"), (analysis, "run_task"))}
    motion = tmp_path / "motion.txt"

    def step_one(bench):  # noqa: F811
        with_mask(bench)
        go(bench.model, "preprocess")
        np.savetxt(str(motion), np.zeros((bench.model._loaded.volumes[bench.model.key], 6)))
        bench.model.set_motion_file(str(motion))
        assert bench.model.motion_file() == str(motion), bench.model.message2
        report = judged(bench.model, BEFORE)
        assert report.items

    task(bench, step_one)
    folder = Path(bench.model.output_folder())
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    before, master = seen(bench), bench.model._loaded.master
    series = bench.model.glm_result().result.series
    model = started_again(bench, monkeypatch)
    fresh = model.glm_fields()
    slots = ("mask", "atlas", "align", "preprocess", "glm")

    def file(end):
        (found,) = folder.rglob("*" + end)
        return found

    def damaged(path, count, *others):
        """The save opened with a damaged file: the first ``count`` slots are locked."""
        whole = {one: one.read_bytes() for one in (path,) + others}
        for one, data in whole.items():
            one.write_bytes(data[:-1] + b"x")
        line, logged = told(bench, model)
        for one, data in whole.items():
            one.write_bytes(data)
            assert one.name + " is changed" in logged, logged
        status = [model._loaded.steps.status(model.key, slot) for slot in slots]
        assert status[:count] == [LOCKED] * count and LOCKED not in status[count:], status
        assert model.glm_result() is None or count == 5
        assert model.can_show() == (count > 3)
        return line

    # step 1: nothing is left to show, nothing changes
    line = damaged(file("space-anat_desc-brain_mask.nii.gz"), 0)
    assert line.startswith("Not opened: nothing saved of scan 5"), line
    assert model.glm_fields() == fresh and not bench.api.layers.items
    assert model._loaded.steps.open_step(model.key) == "scan"
    assert not list(Path(window_model._cache_root()).rglob("*.nii"))

    def again():
        did(model, model.reset, "mask")
        did(model, model.reset, "scan")

    # step 2, without and with its JSON file; the files of step 4 are intact and not shown
    image, side = file("_desc-preproc_bold.nii.gz"), file("_desc-preproc_bold.json")

    def without_two(*others):
        assert one_line(damaged(image, 3, *others))
        assert model._loaded.steps.open_step(model.key) == "preprocess"
        assert model.motion_file() == ("" if others else str(motion))
        assert (model.fields(), model.glm_fields()) == (before["step 2"][0], before["step 4"][0])
        assert {v["name"] for v in bench.api.layers.items.values()} <= {"Brain mask", "Atlas"}
        assert not list(Path(window_model._cache_root()).rglob("*.nii"))

    without_two(side)
    again()
    without_two()
    again()
    # step 4, and a file that belongs to no step that is shown
    assert one_line(damaged(file("contrast-aVsrest_stat-z_statmap.nii.gz"), 4))
    assert (model.fields(), model.glm_fields()) == (before["step 2"][0], before["step 4"][0])
    np.testing.assert_array_equal(model._loaded.master.mask, master.mask)
    again()
    assert one_line(damaged(file("_desc-qcbefore_curves.tsv"), 5))
    same(dict(seen(bench), parts=before["parts"]), before)  # the report is not put back
    again()
    without_two()
    monkeypatch.setattr(steps, "preprocess_files", computing["preprocess_files"])
    monkeypatch.setattr(analysis, "run_task", computing["run_task"])
    did(model, model.run_preprocess)
    go(model, "glm")
    did(model, model.run_glm)
    assert model.glm_result() is not None, model.message4
    np.testing.assert_allclose(model.glm_result().result.series, series, rtol=1e-4, atol=1e-3)


def test_a_step_without_the_one_it_was_made_from_is_not_shown(bench, monkeypatch):  # noqa: F811
    """O4: the entry of step 1 is gone from the provenance file; the series has its mask."""
    preprocessed(bench, "task", with_mask, motion=False)
    go(bench.model, "glm")
    folder = Path(bench.model.output_folder())
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    (record,) = folder.rglob("*_provenance.json")
    rewritten(record, lambda data: data["steps"].pop("1_mask-atlas"))
    model = started_again(bench, monkeypatch)
    line, logged = told(bench, model)
    assert line.startswith("Not opened: nothing saved of"), line
    assert "1_mask-atlas, from which it was computed, is missing" in logged
    assert not model.can_show() and model._loaded.steps.open_step(model.key) == "scan"


def test_a_broken_response_is_no_setting_of_the_open_step(bench, monkeypatch, tmp_path):  # noqa: F811
    """O4: "where they can be read"; the steps before it are opened and the window goes on."""
    from brkraw_fmri import hrf

    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    model = bench.model
    preprocessed(bench, "task")
    go(model, "glm")
    did(model, model.save_response, hrf.chosen("mouse"), "ours", {}, model.key)
    did(model, model.run_glm)
    assert saved(model).startswith("Saved"), model.output_line()
    (record,) = Path(model.output_folder()).rglob("*_provenance.json")

    def change(data):
        for name in ("chosen", "fields"):
            del data["steps"]["4_glm"]["settings"][name]["own"]["Response"]

    rewritten(record, change, fits=True)
    model = started_again(bench, monkeypatch)
    fresh = model.glm_fields()
    line, logged = told(bench, model)
    assert one_line(line) and "the settings of 4_glm cannot be used" in logged, (line, logged)
    assert model.can_show() and model.glm_result() is None and model.response_shown()
    assert {k: v for k, v in model.glm_fields().items() if k != "compare"} == {
        k: v for k, v in fresh.items() if k != "compare"}


#: What a save leaves in the folder and "Open saved" does not check, with the reason.
NOT_CHECKED = {
    "history.tsv": "later saves change it",
    "summary.tsv": "later saves change it",
    ".brkraw-fmri-tables.json": "later saves change it: the checksums of the two tables",
    "dataset_description.json": "of the folder, not of a scan; no checksum is recorded",
    ".bidsignore": "of the folder, not of a scan; no checksum is recorded",
    ".brkraw-fmri.lock": "of the folder, empty; no checksum is recorded",
}


def changed_settings(data):
    """(where, the record) with the value and then the name of every setting changed, in turn."""
    def inside(value, where):
        for key in list(value) if isinstance(value, dict) else range(len(value)):
            kept, at = value[key], where + (key,)
            value[key] = "changed"
            yield at, data
            value[key] = kept
            if isinstance(value, dict):
                items = list(value.items())
                value.clear()
                value.update((k + "x" if k == key else k, v) for k, v in items)
                yield at + ("(name)",), data
                value.clear()
                value.update(items)
            if isinstance(kept, (dict, list)):
                yield from inside(kept, at)

    for step, one in data["steps"].items():
        yield from inside(one["settings"], (step,))


@pytest.mark.parametrize("runs", [("preprocess",), ("task", "rest")])
def test_every_file_of_a_save_is_checked(bench, tmp_path, runs):  # noqa: F811
    """S4, O1, O4: each file on the disk, changed by one byte and taken away in turn; each setting
    too. The steps that are left are those before it, all of them when it is of no such step.

    A scan is saved as task or as rest: one of each has every kind of result between them. A save
    of the preprocessing alone names its scan in one step only.
    """
    model, kinds = bench.model, set()
    run = {"preprocess": lambda: preprocessed(bench, "task"),
           "task": lambda: task(bench, with_mask), "rest": lambda: rest(bench)}
    for name in runs:
        run[name]()
        folder = tmp_path / ("saved-" + name)
        assert model.set_output_folder(str(folder)) == ""
        assert saved(model).startswith("Saved"), model.output_line()
        asked = model._scan_is()
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        (func,) = {p.parent for p in files} - {folder}
        assert {p.name for p in files if p.parent == folder} <= set(NOT_CHECKED)

        def check():
            """(what was left out, the steps that can be shown)"""
            notes = []
            try:
                (found,) = window_model_output._find(str(folder), *asked, notes)
            except ValueError:
                return "\n".join(notes), set()
            return "\n".join(notes + found.notes), set(found.steps)

        (record,) = folder.rglob("*_provenance.json")
        steps = json.loads(record.read_text())["steps"]
        names = set(steps)

        def before(step):
            """The steps that are left when ``step`` is damaged; there is no report here."""
            return {name for name in names if name < step}

        assert check() == ("", names)
        for path in files:
            data = path.read_bytes()
            if path.name.endswith("_provenance.json"):  # its settings have the checksum
                at = data.index(b'"first_volume": "') + len(b'"first_volume": "')
            else:
                at = len(data) // 2
            for how in ("changed", "missing"):
                if how == "missing":
                    path.unlink()
                elif data:
                    path.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1:])
                line, shown = check()
                path.write_bytes(data)
                if path.parent == folder:
                    assert (line, shown) == ("", names), (path.name, how, line)
                    continue
                assert "%s is %s" % (path.name, how) in line, (path.name, how, line)
                if path == record:  # the first setting of that name is of the first step
                    assert shown == set(), (how, shown)
                    continue
                of = [step for step, one in steps.items() if path.name in one["files"]]
                assert shown == (before(of[0]) if of else names), (path.name, how, shown)
        whole, tried = record.read_bytes(), set()
        assert name != "preprocess" or list(steps) == ["2_preprocess"]
        for at, data in changed_settings(json.loads(whole)):
            record.write_text(json.dumps(data))
            line, shown = check()
            assert "%s is changed" % record.name in line, (at, line)
            assert shown == before(at[0]), (at, shown)
            tried.add(at)
        record.write_bytes(whole)
        for step, one in steps.items():
            assert {(step, key) + end for key in one["settings"]
                    for end in ((), ("(name)",))} <= tried
        kinds |= {p.name for p in files if p.parent == func}
        (func / "my_log.txt").write_text("a file of the user")
        (func / "mine").mkdir()
        (folder / "mine").mkdir()
        assert check() == ("", names)
    if runs == ("preprocess",):
        return
    for end in ("_mask.nii.gz", "_dseg.nii.gz", "_bold.nii.gz", "_statmap.nii.gz", "relmat.tsv",
                "_mask.json", "_log.txt", "_provenance.json"):
        assert any(kind.endswith(end) for kind in kinds), (end, sorted(kinds))


def test_a_whole_save_of_another_program_is_not_called_changed(bench, tmp_path):  # noqa: F811
    """S4: with an input file and a session record, which the saves of this window do not have."""
    folder, events = tmp_path / "old", tmp_path / "events.tsv"
    events.write_text("onset\tduration\n1\t2\n")
    asked, name = bench.model._scan_is(), "sub-m_task-stim_desc-confounds_timeseries.tsv"
    folder.mkdir()
    output.save_scan(
        folder, output.labels("m"), output.Entities("stim"), {"2_preprocess": {
            "files": {name: "a\n1\n"}, "inputs": {"events": events},
            "settings": {"smooth": 1.0, "session": {"preprocess": {"hash": "abc"}}}}},
        {"mode": "task", "scan_id": int(asked[1][0]), "reco_id": asked[1][1]}, [])
    notes = []
    with pytest.raises(ValueError, match="was not saved by this window"):
        window_model_output._find(str(folder), *asked, notes)
    assert notes == []
    (record,) = folder.rglob("*_provenance.json")
    assert '"smooth": 1.0' in record.read_text()
    record.write_text(record.read_text().replace('"smooth": 1.0', '"smooth": 2.0'))
    (found,) = window_model_output._find(str(folder), *asked, notes)
    assert not found.steps and "%s is changed" % record in found.notes


def test_a_damaged_newer_save_stops_no_intact_one(bench, monkeypatch, tmp_path):  # noqa: F811
    """S4, O1: the intact save of the scan opens with its own values; the Log names the rest.

    Every damage: beside the intact save, alone, and beside an intact save of another study: then
    the steps before the damaged one are opened, if there are any.
    """
    both, later, rat, whole = (tmp_path / n for n in ("both", "later", "of rat", "whole rat"))

    def save_in(folder, subject):
        assert bench.model.set_output_folder(str(folder)) == ""
        assert bench.model.set_output_name("subject", subject) == ""
        assert saved(bench.model).startswith("Saved"), bench.model.output_line()

    task(bench)
    save_in(both, "first")
    z = bench.model.glm_result().result.maps["a > rest"]["z"].copy()
    scan_is = bench.model._scan_is()[0]
    did(bench.model, bench.model.reset, "glm")
    did(bench.model, bench.model.set_glm_field, "p", "0.05")
    did(bench.model, bench.model.run_glm)
    save_in(later, "second")
    with monkeypatch.context() as patch:
        started_again(bench, patch, species="rat")
    preprocessed(bench, "rest", motion=False)
    save_in(rat, "second")
    save_in(whole, "third")

    def record_of(func):
        (path,) = func.glob("*_provenance.json")
        return path

    def edit(func, change):
        data = json.loads(record_of(func).read_text())
        change(data)
        record_of(func).write_text(json.dumps(data))

    def claims(func):
        def change(data):
            assert data["steps"]["2_preprocess"]["settings"]["scan is"] != scan_is
            data["steps"]["2_preprocess"]["settings"]["scan is"] = scan_is
        edit(func, change)

    def image(func):
        (path,) = func.glob("*contrast-aVsrest_stat-z_statmap.nii.gz")
        path.write_bytes(path.read_bytes()[:-1] + b"x")

    def setting(func):
        edit(func, lambda data: data["steps"]["4_glm"]["settings"]["fields"].update(p=0.02))

    def gone(func):
        next(func.glob("*contrast-aVsrest_stat-z_statmap.nii.gz")).unlink()

    def entry(func):
        edit(func, lambda data: data["steps"].pop("4_glm"))

    def version(func):
        def change(data):
            for step in data["steps"].values():
                step["settings"]["window"] = "0.0.1"
            data["settings_hash"] = window_model_output._settings_hash(data["steps"])
        edit(func, change)

    edit(both / "sub-first" / "func", lambda data: data.update(time="2026-12-28T15:51:30+00:00"))
    time = datetime.fromisoformat("2026-12-28T15:51:30+00:00").astimezone()
    time = time.strftime("%Y-%m-%d %H:%M")
    late = datetime.fromisoformat("2099-01-01T00:00:00+00:00").astimezone()
    late = late.strftime("%Y-%m-%d %H:%M")
    said = "Opened, saved %s: something was left out, see the log."
    model = started_again(bench, monkeypatch)
    assert model.set_output_folder(str(both)) == ""
    for source, damage, why, partly in (
            (rat, claims, "_provenance.json is changed", False),
            (later, image, "_statmap.nii.gz is changed", True),
            (later, setting, "_provenance.json is changed", True),
            (later, gone, "_statmap.nii.gz is missing", True),
            (later, entry, "_provenance.json is changed", True),
            (later, version, "it was saved by another version of brkraw-fmri", False),
            (later, lambda func: record_of(func).unlink(), "_provenance.json is missing", False),
            (later, lambda func: record_of(func).write_text("{"), "file is damaged", False)):
        shutil.copytree(source / "sub-second", both / "sub-second")
        func = both / "sub-second" / "func"
        edit(func, lambda data: data.update(time="2099-01-01T00:00:00+00:00"))
        damage(func)
        line, logged = told(bench, model)
        assert line == said % time and "sub-second" in logged and why in logged, (line, logged)
        for text in ("9", ""):  # the line stays until the next Save or Open saved
            assert model.set_output_name("session", text) == ""
        assert model.set_output_folder(str(both)) == "" and model.output_line() == line
        assert model.glm_fields()["p"] == 0.01
        np.testing.assert_array_equal(
            model.glm_result().result.maps["a > rest"]["z"], np.float32(z))
        did(model, model.reset, "scan")
        (both / "sub-first").rename(tmp_path / "away")
        for beside in (False, True):
            if beside:
                shutil.copytree(whole / "sub-third", both / "sub-third")
            line, logged = told(bench, model)
            assert line == said % late if partly else line.startswith("Not opened"), line
            assert why in logged and "sub-third" not in logged, logged
            assert model.glm_result() is None and not bench.api.layers.items
            assert model.can_show() == partly
            if partly:
                assert model.glm_fields()["p"] == (0.01 if damage is entry else 0.05)
                did(model, model.reset, "scan")
        shutil.rmtree(both / "sub-third")
        (tmp_path / "away").rename(both / "sub-first")
        shutil.rmtree(both / "sub-second")
    # the other way around: an intact newer save opens, and nothing is said of the older one
    shutil.copytree(later / "sub-second", both / "sub-second")
    edit(both / "sub-second" / "func", lambda data: data.update(time="2099-01-01T00:00:00+00:00"))
    image(both / "sub-first" / "func")
    assert opened(model) == "Opened from %s." % both
    assert model.glm_fields()["p"] == 0.05


def test_a_save_that_cannot_be_read_stops_no_older_one(bench, monkeypatch, tmp_path):  # noqa: F811
    """O5: the file list of a step lacks its series, and all checksums fit; the next save opens."""
    task(bench)
    folder = tmp_path / "both"
    for name in ("first", "second"):
        assert bench.model.set_output_folder(str(tmp_path / name)) == ""
        assert bench.model.set_output_name("subject", name) == ""
        assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    shutil.copytree(tmp_path / "first", folder)
    shutil.copytree(tmp_path / "second" / "sub-second", folder / "sub-second")
    older, newer = (next((folder / name).rglob("*_provenance.json"))
                    for name in ("sub-first", "sub-second"))
    rewritten(older, lambda data: data.update(time="2026-12-28T15:51:30+00:00"))
    (z,) = older.parent.glob("*contrast-aVsrest_stat-z_statmap.nii.gz")
    (series,) = newer.parent.glob("*_desc-preproc_bold.nii.gz")
    (used,) = newer.parent.glob("*_desc-used_mask.nii.gz")
    whole = {path: path.read_bytes() for path in (newer, z)}

    def unlisted(step, path):
        def change(data):
            assert path.name in data["files"]
            data["steps"][step]["files"].remove(path.name)
        rewritten(newer, change)

    model = started_again(bench, monkeypatch)
    assert model.set_output_folder(str(folder)) == ""
    # the steps that are left of the older save; of the newer one step 2, then step 4 is not read
    for damage, glm, shown in (
            (lambda: unlisted("2_preprocess", series), True, older),
            (lambda: (unlisted("2_preprocess", series), z.write_bytes(b"x")), False, older),
            (lambda: unlisted("4_glm", used), True, older),
            (lambda: (unlisted("4_glm", used), z.write_bytes(b"x")), False, newer)):
        damage()
        line, logged = told(bench, model)
        time = datetime.fromisoformat(json.loads(shown.read_text())["time"]).astimezone()
        assert one_line(line) and time.strftime("%Y-%m-%d %H:%M") in line, (line, logged)
        assert "of %s was not opened: not a file of this step" % newer in logged, logged
        assert model.can_show() and (model.glm_result() is not None) == glm
        # nothing is left in the cache of a save that was tried and is not shown
        kept = [str(path) for path in Path(window_model._cache_root()).rglob("*.nii")]
        used_now = model._loaded.results[model.key]["folder"]
        assert kept and all(path.startswith(used_now + os.sep) for path in kept), kept
        did(model, model.reset, "scan")
        for path, data in whole.items():
            path.write_bytes(data)
    # nothing after the last one: one sentence, and nothing changes
    unlisted("2_preprocess", series)
    shutil.rmtree(folder / "sub-first")
    line, logged = told(bench, model)
    assert line.startswith("Not opened: nothing saved of scan 5") and series.name in logged
    assert not model.can_show() and model._loaded.steps.open_step(model.key) == "scan"
    assert not list(Path(window_model._cache_root()).rglob("*.nii"))


def test_the_newest_save_of_another_mask_opens_nothing(bench, tmp_path):  # noqa: F811
    """O7: an older save has the locked mask, but it is not opened in place of the newest."""
    model, first, second = bench.model, tmp_path / "first", tmp_path / "second"

    def take(source, path=None):
        """Step 1 is reset when it is locked, and this mask is locked."""
        go(model, "mask")
        did(model, model.make_mask, source, path)
        if model._loaded.steps.status(model.key, "mask") != LOCKED:
            did(model, model.continue_step, "mask")

    def save_in(folder):
        assert model.set_output_folder(str(folder)) == ""
        assert model.set_output_name("subject", folder.name) == ""
        assert saved(model).startswith("Saved"), model.output_line()

    def state():
        held = model._loaded.steps
        return {"mask": (model._loaded.master.id, model.mask_text()),
                "steps": {slot: held.get(model.key, slot) for slot in (
                    "scan", "mask", "atlas", "t2a", "align", "preprocess", "glm")},
                "open": (held.open_step(model.key), model.open_part),
                "results": (model.can_show(), model.glm_result(), dict(model._loaded.results))}

    def layers():
        return {lid: (one["name"], one["data"].copy())
                for lid, one in bench.api.layers.items.items()}

    task(bench, lambda bench: take("niseg:unet/r1"))
    master = model._loaded.master
    z = model.glm_result().result.maps["a > rest"]["z"].copy()
    save_in(first)
    smaller = master.mask.astype(np.uint8)
    smaller[tuple(np.argwhere(smaller)[:10].T)] = 0
    nib.save(nib.Nifti1Image(smaller, master.affine), str(tmp_path / "b.nii.gz"))
    did(model, model.reset, "scan")  # so that task() can go through all steps again
    task(bench, lambda bench: take("file", str(tmp_path / "b.nii.gz")))
    assert model._loaded.master.id != master.id
    save_in(second)
    shutil.copytree(second / "sub-second", first / "sub-second")
    older, newer = (json.loads(next((first / name).rglob("*_provenance.json")).read_text())
                    for name in ("sub-first", "sub-second"))
    assert datetime.fromisoformat(older["time"]) < datetime.fromisoformat(newer["time"])

    take("niseg:unet/r1")
    did(model, model.reset, "scan")  # Open saved needs it open; the mask stays locked
    assert model._loaded.master.id == master.id
    assert model._loaded.steps.status(model.key, "mask") == LOCKED
    assert model.set_output_folder(str(first)) == ""
    before, drawn, files, logged = state(), layers(), content(first), []
    assert before["open"][0] == "scan" and before["results"] == (False, None, {})
    assert "Brain mask" in [name for name, _data in drawn.values()]
    bench.api.log = lambda text, level="INFO", source=None: logged.append(text)
    line = opened(model)
    assert line == "Requires: step 1 (changed)", line
    assert 'press "Reset..." of step 1 first' in "\n".join(logged), logged
    assert state() == before and content(first) == files
    now = layers()
    assert set(now) == set(drawn)
    for lid, (name, data) in drawn.items():
        assert now[lid][0] == name
        np.testing.assert_array_equal(now[lid][1], data, name)

    # the older save was whole and of the locked mask: without the newer one it opens
    shutil.rmtree(first / "sub-second")
    assert opened(model) == "Opened from %s." % first
    assert model._loaded.master.id == master.id
    np.testing.assert_array_equal(
        model.glm_result().result.maps["a > rest"]["z"], np.float32(z))


def test_the_screen_shows_one_line(bench, monkeypatch):  # noqa: F811
    """O2, O6: a damaged file, another atlas and another position; all reasons are in the Log."""
    task(bench)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    (z,) = Path(bench.model.output_folder()).rglob("*contrast-aVsrest_stat-z_statmap.nii.gz")
    z.write_bytes(z.read_bytes()[:-1] + b"x")
    model = started_again(bench, monkeypatch)
    atlas = next(value for value, _text, usable in model.atlas_options() if usable)
    did(model, model.choose_atlas, atlas)
    name = model.atlas().name
    monkeypatch.setattr(model, "opened_position", lambda: " Position A as saved, the viewer has B.")
    if model._loaded.steps.status(model.key, "scan") == LOCKED:
        did(model, model.reset, "scan")
    line, logged = told(bench, model)
    assert one_line(line) and "\n" not in line, line
    for text in (z.name + " is changed", "atlas %s, chosen before: not used." % name,
                 "Position A as saved, the viewer has B."):
        assert text in logged, logged


def test_a_changed_large_file_is_named_and_not_shown(bench, monkeypatch):  # noqa: F811
    """S4: also above the limit of hashing, with the saved size and time stamp."""
    task(bench)
    folder = Path(bench.model.output_folder())
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    monkeypatch.setattr(output_read, "_BIG", 0)  # every file counts as big
    (z,) = folder.rglob("*contrast-aVsrest_stat-z_statmap.nii.gz")
    was, data = z.stat(), bytearray(z.read_bytes())
    data[4] ^= 1  # the time in the gzip header: the image is still readable
    z.write_bytes(data)
    os.utime(z, ns=(was.st_atime_ns, was.st_mtime_ns))
    now = z.stat()
    assert (now.st_size, now.st_mtime_ns) == (was.st_size, was.st_mtime_ns)
    line, logged = told(bench, model)
    assert one_line(line) and z.name + " is changed" in logged, (line, logged)
    assert model.can_show() and model.glm_result() is None and not bench.api.layers.items


def locked(bench, mode, step_one=None, **fields):  # noqa: F811
    """Step 2 with its result taken, also when it said "look at it"."""
    preprocessed(bench, mode, step_one, **fields)
    go(bench.model, "glm" if mode == "task" else "rest")


def test_unsaved_is_kept_per_scan_and_study(bench):  # noqa: F811
    """U1"""
    model = bench.model
    assert model.unsaved() == []
    locked(bench, "task", with_mask, motion=False)
    first = model._loaded.labels[model.key]
    assert model.unsaved() == [first]
    bench.api.look_at(8)
    second = model._loaded.labels[model.key]
    assert model.unsaved() == [first]  # not the scan that is only looked at
    did(model, model.set_mode, "rest")
    did(model, model.continue_step, "scan")
    assert model.unsaved() == [first, second]  # the mask is of both
    bench.api.look_at(5)
    assert saved(model).startswith("Saved"), model.output_line()
    assert model.unsaved() == []
    bench.api.look_at(8)
    did(model, model.reset, "scan")
    locked(bench, "rest", aligned)
    assert model.unsaved() == [second]

    bench.api.open_study(bench.world.study("rat"), 5)  # the work of the other study stays (U3)
    model.wait()
    assert model.unsaved() == ["mouse: " + second]
    locked(bench, "task", motion=False)
    assert model.unsaved() == ["mouse: " + second, "rat: " + model._loaded.labels[model.key]]
    assert saved(model).startswith("Saved"), model.output_line()
    bench.api.open_study(bench.world.study("mouse"), 8)
    model.wait()
    assert model.can_show() and model.unsaved() == ["mouse: " + second]
    assert saved(model).startswith("Saved"), model.output_line()
    assert model.unsaved() == []
    did(model, model.reset, "preprocess")
    assert model.unsaved() == []  # what is left is saved
    did(model, model.run_preprocess)
    go(model, "rest")
    assert model.unsaved() == ["mouse: " + second]


def test_a_run_that_passed_step_one_over_is_saved_and_opened(bench, monkeypatch):  # noqa: F811
    """N2, N5: as with "No mask, no atlas" of the menu; an atlas that waited is named."""
    model = bench.model
    did(model, model.set_mode, "rest")
    did(model, model.run_preprocess)  # nothing was pressed before
    assert model.can_show() and model._loaded.steps.passed, model.message2
    if model.continues("preprocess")[0]:
        assert model.continue_step("preprocess") == ""
    assert model.unsaved() == [model._loaded.labels[model.key]]
    assert saved(model).startswith("Saved"), model.output_line()
    assert model.unsaved() == []

    model = started_again(bench, monkeypatch)
    atlas = next(value for value, _text, usable in model.atlas_options() if usable)
    did(model, model.choose_atlas, atlas)
    name = model.atlas().name
    if model._loaded.steps.status(model.key, "scan") == LOCKED:
        assert model.reset("scan") == ""  # a scan that is not begun is opened
    line, logged = told(bench, model)
    assert line == "Opened from %s." % model.output_folder()  # O6: the notice is in the Log
    assert logged == "Open saved: atlas %s, chosen before: not used." % name
    assert model._loaded.steps.passed and model.atlas() is None and model.can_show()


def test_nothing_is_unsaved_after_open_saved(bench, monkeypatch):  # noqa: F811
    """U1"""
    task(bench, with_mask)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.glm_result() is not None and model.unsaved() == []


def test_a_mask_without_a_begun_scan_is_unsaved(bench):  # noqa: F811
    """U1: every scan was reset, the mask of the study would still be lost."""
    model = bench.model
    did(model, model.set_mode, "rest")
    with_mask(bench)
    did(model, model.continue_step, "align")
    did(model, model.reset, "scan")
    assert model._loaded.steps.status(model.key, "mask") == LOCKED
    assert model.unsaved() == [model._loaded.labels[model.key]]


# -- the reports of the data quality -------------------------------------------------

def judged(model, stage):
    """The report of a stage, made by Run of step 3."""
    model.set_qc_stage(stage)
    model.run_qc()
    model.wait(120)
    report = model.qc_report()
    assert report is not None and report.stage == stage, (model.message3, model.status)
    return report


def rows_of(path):
    lines = path.read_text().splitlines()
    return [dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]


def cell(value):
    return "n/a" if value is None or not np.isfinite(value) else repr(float(value))


def check_reports(folder, reports, preprocess_run, drawn=None):
    """The files of a save hold these reports ({"before" or "after": report}) and no other, and all
    that its record says of them is true."""
    (record,) = Path(folder).glob("sub-*/**/func/*_provenance.json")
    func, stem = record.parent, record.name[:-len(output._PROVENANCE)]
    data = json.loads(record.read_text())
    found = {name.rsplit("/")[-1] for name in data["files"] if "desc-qc" in name}
    assert found == {path.name for path in func.rglob("*desc-qc*")}
    drawn = quality_pdf.missing() == "" if drawn is None else drawn
    (scan,) = output_read.read(folder, verify=True).scans
    qc = scan.steps["3_qc"]
    assert qc.reason is None and not qc.missing and not qc.changed and not scan.others
    assert {name.rsplit("/")[-1] for name in qc.files} == found
    ends = ["_qc.json", "_tsnr_map.nii.gz", "_tsnr_map.json", "_curves.tsv"] + [
        "_report.pdf"] * drawn
    assert found == {"%s_desc-qc%s%s" % (stem, stage, end) for stage in reports for end in ends}
    assert data["qc_runs"] == {stage: None if stage == "before" else preprocess_run
                               for stage in reports}
    rows = {row["qc_stage"]: row for row in rows_of(Path(folder) / "summary.tsv")}
    assert set(rows) == set(reports)
    for stage, report in reports.items():
        start = "%s_desc-qc%s" % (stem, stage)
        saved_ = json.loads((func / (start + "_qc.json")).read_text())
        assert saved_["stage"] == report.stage and saved_["notes"] == list(report.notes)
        assert [(r["item"], r["shown"], r["level"]) for r in saved_["table"]] == report.rows()
        for row in saved_["table"]:
            item = report.items[row["key"]]
            assert (row["unit"], row["limit"], row["reason"]) == (item.unit, item.limit, item.reason)
            assert set(row["sources"]) == set(item.sources)
            assert row["rule"] == (report.rule() if row["key"] == "dvars" else item.limit_origin)
            assert (row["value"] is None) == (item.value is None)
        median = report.items["tsnr_regions"].value[0]["median"]
        assert saved_["numbers"]["tsnr_regions"]["median"] == median
        assert float(rows[stage]["3_qc.numbers.tsnr_regions.median"]) == median
        assert int(rows[stage]["3_qc.numbers.dvars.marked"]) == len(report.marked)

        values = report.items["tsnr_map"].value[report.mask]
        values = values[np.isfinite(values)]
        beside = json.loads((func / (start + "_tsnr_map.json")).read_text())
        assert beside["Description"].startswith("tSNR ") and ":" not in beside["Description"]
        assert "mean over standard deviation of the detrended series" in beside["Method"]
        assert set(saved_["tsnr_percentiles"]) == {"p5", "p25", "p50", "p75", "p95"}
        assert saved_["tsnr_percentiles"]["p50"] == median
        for q in (5, 25, 50, 75, 95):
            assert saved_["tsnr_percentiles"]["p%d" % q] == pytest.approx(np.percentile(values, q))

        curves = report.curves
        table = rows_of(func / "figures" / (start + "_curves.tsv"))
        assert [int(row["volume"]) for row in table] == list(curves["volume"])
        for name, column in (("motion", "fd_mm"), ("dvars", "dvars")):
            values = [None] * report.volumes if curves[name] is None else curves[name]
            assert [row[column] for row in table] == [cell(v) for v in values]
            marked = [int(row["volume"]) for row in table if name in row["marked"].split("+")]
            assert marked == [int(curves["volume"][at]) for at in curves[name + "_marked"]]
            assert saved_["marked_volumes"][name] == marked

        image = nib.load(str(func / (start + "_tsnr_map.nii.gz")))
        assert np.allclose(image.affine, report.affine, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(image.dataobj),
                                      np.float32(report.items["tsnr_map"].value))
        if drawn:
            pdf = (func / "figures" / (start + "_report.pdf")).read_bytes()
            assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")
            # curves, distribution, twice two maps, and the table, which may need a second page
            assert len(re.findall(rb"/Type /Page\b", pdf)) in (7, 8)


def check_pdf_text(report):
    """All that the json of a report holds of its table and its notes is read in the PDF."""
    def joined(text):
        return "".join(text.split())

    columns = {}  # (left end, size) -> what stands there, over the pages
    for figure in quality_pdf.pages(report, "scan 5", "sub-1"):
        if not figure.texts[0].get_text().startswith("Data quality"):
            continue
        for text in figure.texts:
            at = round(text.get_position()[0] * quality_pdf.PAGE[0], 2), text.get_fontsize()
            columns[at] = columns.get(at, "") + joined(text.get_text().replace("\\$", "$"))
    names, seen, values = columns[0.47, 10.5], columns[2.62, 10], columns[3.85, 10]
    small, under = columns.get((3.85, 8), ""), columns[0.47, 8]
    saved_ = json.loads(output._json_text(report_record(report)))
    for row in saved_["table"]:
        dvars, limit = row["key"] == "dvars", row["limit"]
        for column, text in ((names, row["item"]), (values, row["shown"]),
                             (values, row["reason"]), (seen, row["level"])):
            assert joined(text) in column, (row["key"], text)
        told = []
        if limit is not None:
            told.append("Limit: " + (limit if isinstance(limit, str) else
                                     ("z %g" if dvars else "%.3g") % limit))
        told.append(report.items["dvars"].limit_origin if dvars else row["rule"])
        told += ["Unit: " + row["unit"]] * bool(row["unit"]) + row["notes"]
        at = 0
        for text in told:  # in this order, each after the one before
            at = small.find(joined(text), at)
            assert at >= 0, (row["key"], text)
            at += len(joined(text))
        numbers, left = [], [row["value"]]
        while left:
            one = left.pop()
            if isinstance(one, dict):
                left += one.values()
            elif one is not None:
                numbers.append(one)
        end = small.find("Limit:", at)
        written = re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?",
                             row["shown"] + " " + small[:end if end >= 0 else None])
        for number in numbers:
            forms = {str(number)} if isinstance(number, int) else {
                form % number for form in ("%.3g", "%.2g", "%.2f")}
            assert forms & set(written), (row["key"], number)
        small = small[at:]  # nothing of a row is taken for the next one
        if dvars:
            assert joined(row["rule"]) in under
        for name, source in row["sources"].items():
            assert joined("%s: %s" % (name, source)) in under
    for note in saved_["notes"]:
        assert joined(note) in under


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_the_reports_before_and_after_are_saved_apart(bench, monkeypatch, tmp_path, mode):  # noqa: F811
    """Q1 to Q5: one report, then both, then the one that is left after a reset."""
    from brkraw.core import config

    monkeypatch.setattr(config, "load_config", lambda *args: None)
    model = bench.model
    if mode == "rest":
        bench.api.look_at(8)
    did(model, model.set_mode, mode)
    did(model, model.set_left_out, "4", model.key)
    if mode == "task":
        rows = paradigm.read_events(str(bench.world.written["mouse"][5].events))
        did(model, model.set_events, rows, model.key)
    go(model, "preprocess")
    assert model.output_line() == "" and model.requires("output") == "Requires: result of a step"
    name = model._loaded.labels[model.key]
    before = judged(model, BEFORE)
    assert model.unsaved() == [name] and model.requires("output") == ""
    assert model.output_line() == "Save writes the quality report before preprocessing too."
    assert model.set_output_folder(str(tmp_path / "one")) == ""
    line = saved(model)
    assert line.startswith("Saved in") and "3  Data quality before preprocessing" in line
    why = quality_pdf.missing()
    assert "Save writes" not in line and ("PDF not written" in line) == bool(why) and why in line
    assert model.unsaved() == [] and word(model) == "saved"
    check_reports(tmp_path / "one", {"before": before}, None)

    fields = {"smooth_on": True, "smooth_mm": "0.8"} if mode == "task" else {}
    for field, value in fields.items():
        did(model, model.set_field, field, value)
    did(model, model.run_preprocess)
    go(model, "glm" if mode == "task" else "rest")
    after = judged(model, AFTER)
    assert after.smoothed == (mode == "task")
    assert word(model) == "not saved" and model.unsaved() == [name]
    assert "quality reports before and after preprocessing" in model.output_line()
    assert model.set_output_folder(str(tmp_path / "both")) == ""
    line = saved(model)
    assert "2  Preprocess" in line and "3  Data quality after preprocessing" in line
    run = model._loaded.steps.get(model.key, "preprocess")["id"]
    check_reports(tmp_path / "both", {"before": before, "after": after}, run)
    if not quality_pdf.missing():
        for report in (before, after):
            check_pdf_text(report)
    assert model.unsaved() == [] and word(model) == "saved"

    again = judged(model, AFTER)  # made again: not saved yet
    assert again is not after and model.unsaved() == [name] and word(model) == "not saved"
    did(model, model.reset, "preprocess")  # it goes with the run it judged
    assert model.unsaved() == []
    assert model.set_output_folder(str(tmp_path / "reset")) == ""
    assert saved(model).startswith("Saved in"), model.output_line()
    check_reports(tmp_path / "reset", {"before": before}, None)

    model = started_again(bench, monkeypatch)
    if mode == "rest":
        bench.api.look_at(8)
    assert model.set_output_folder(str(tmp_path / "both")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.can_show() and not model._loaded.quality and model.unsaved() == []
    # the pictures whose numbers were saved; the carpet is named in one line
    model.open_part = "qc"
    model.changed()
    for stage, report in ((BEFORE, before), (AFTER, after)):
        model.set_qc_stage(stage)
        shown = model.qc_saved()
        assert model.qc_report() is None and model.qc_panel() and model.qc_rows() == []
        assert model.qc_head() == "Saved pictures " + stage
        for name in ("volume", "motion", "dvars"):
            if report.curves[name] is None:
                assert shown.curves[name] is None
            else:
                np.testing.assert_allclose(shown.curves[name], report.curves[name], rtol=1e-4)
        assert shown.curves["dvars_marked"] == list(report.curves["dvars_marked"])
        assert shown.curves["carpet"] is None
        assert shown.left_out() == "Not saved: carpet, Mean and SD maps%s. Run shows them." % (
            "" if report.curves["motion"] is None else ", translations and rotations")
        assert shown.curves["histogram"]["count"] == report.histogram()["count"]
        assert shown.curves["histogram"]["median"] == pytest.approx(
            report.histogram()["median"], rel=1e-5)
        assert model.qc_map_options() == [("tsnr", "tSNR"), ("none", "None")]
    assert model.unsaved() == []
    # Run gives what the save does not hold
    for stage, report in ((BEFORE, before), (AFTER, after)):
        made = judged(model, stage)
        assert model.qc_saved() is None and model.qc_shown() is made
        assert model.qc_map_options() == [
            ("tsnr", "tSNR"), ("mean", "Mean"), ("sd", "SD"), ("none", "None")]
        assert all(made.map_of(choice) is not None for choice in ("tsnr", "mean", "sd"))
        assert made.curves["carpet"][0].shape == report.curves["carpet"][0].shape
        assert made.curves["histogram"]["count"] == report.histogram()["count"]


def test_the_results_are_saved_when_the_pdf_cannot_be_made(bench, monkeypatch, tmp_path):  # noqa: F811
    """A wrong entry of the config file is named in the Log; a failed drawing beside the save, with
    the way to the PDF: a report made again, and a save of its own."""
    from brkraw.core import config

    given, log, roots, real = [], [], [], output.save_scan
    monkeypatch.setattr(config, "load_config", lambda *args: {"fmri": {"quality_report": {
        "view": "mosaic", "orientation": "oblique", "distance": 0.5}}})
    monkeypatch.setattr(bench.api, "log", lambda text, *more, **kw: log.append(text))
    monkeypatch.setattr(quality_pdf, "missing", lambda: "")

    def save_scan(root, *args):
        roots.append(Path(root))
        return real(root, *args)

    def write(report, scan, stem, chosen):
        given.append(chosen)
        raise RuntimeError("no font")

    monkeypatch.setattr(output, "save_scan", save_scan)
    monkeypatch.setattr(quality_pdf, "write", write)
    model = bench.model
    did(model, model.set_mode, "rest")
    go(model, "preprocess")
    before = judged(model, BEFORE)
    name, first = model._loaded.labels[model.key], Path(model.output_folder())
    line = saved(model)
    assert line.startswith("Saved in") and line.splitlines()[1:] == [
        "PDF not written: before preprocessing (no font)", "Requires: report (step 3)"]
    assert given == [{"view": "mosaic", "orientation": ("coronal",), "distance": 0.5}]
    assert len(log) == 2 and "fmri.quality_report.orientation: 'oblique'" in log[0]
    assert log[1] == line.splitlines()[0] + (
        " Not written: the PDF of the data quality before preprocessing (no font). To get it, make "
        "the report again in step 3, choose another folder and press Save.")
    assert model.unsaved() == [] and word(model) == "saved"  # its numbers are all there
    check_reports(first, {"before": before}, None, drawn=False)

    kept = content(first)
    monkeypatch.setattr(quality_pdf, "write", lambda *args: b"%PDF of the report")
    assert saved(model) == "Saved already: choose another folder" and content(first) == kept
    again = judged(model, BEFORE)
    assert again is not before and model.unsaved() == [name] and word(model) == "not saved"
    assert saved(model).splitlines() == [
        "Saved already: choose another folder",
        "Save writes the quality report before preprocessing too."] and content(first) == kept
    assert model.unsaved() == [name]
    second = tmp_path / "second"
    assert model.set_output_folder(str(second)) == ""
    line = saved(model)
    assert line.startswith("Saved in") and "not written" not in line
    assert model.unsaved() == [] and word(model) == "saved"
    (pdf,) = second.glob("sub-*/**/figures/*_desc-qcbefore_report.pdf")
    assert pdf.read_bytes() == b"%PDF of the report"
    (numbers,) = second.glob("sub-*/**/*_desc-qcbefore_qc.json")
    assert json.loads(numbers.read_text())["made"] == again.made
    (scan,) = output_read.read(second, verify=True).scans
    assert scan.steps["3_qc"].reason is None and not scan.steps["3_qc"].missing
    assert roots == [first, second] and content(first) == kept


def test_no_error_of_a_pdf_ends_the_save(bench, monkeypatch, tmp_path):  # noqa: F811
    """Q2c: each kind of error in each step of making the PDF of one report of two."""
    pytest.importorskip("matplotlib")
    import builtins

    from brkraw.core import config
    from matplotlib.backends import backend_pdf

    monkeypatch.setattr(config, "load_config", lambda *args: None)
    model = bench.model
    did(model, model.set_mode, "rest")
    go(model, "preprocess")
    judged(model, BEFORE)
    did(model, model.run_preprocess)
    go(model, "rest")
    judged(model, AFTER)
    run = model._loaded.steps.get(model.key, "preprocess")["id"]
    real_write, real_save, real_import = quality_pdf.write, output.save_scan, builtins.__import__
    drawn, now = [], []  # the PDF that no error is put into is drawn once

    def write(report, *args):
        now[:] = [report.stage]
        if report.stage == BEFORE:
            return real_write(report, *args)
        if not drawn:
            drawn.append(real_write(report, *args))
        return drawn[0]

    def save_scan(*args):
        now[:] = ["saving"]  # no step of a PDF may come after this
        return real_save(*args)

    monkeypatch.setattr(quality_pdf, "write", write)
    monkeypatch.setattr(output, "save_scan", save_scan)
    pdf_steps = [(quality_pdf, "missing"), (builtins, "__import__"), (quality_pdf._Book, "page")]
    pdf_steps += [(quality_pdf, name) for name in (
        "_table", "_curves", "_carpet", "_distribution", "_Brain", "_orthogonal", "_mosaic",
        "pages")]
    pdf_steps += [(backend_pdf.PdfPages, "savefig"), (backend_pdf.PdfPages, "close")]
    for where, name in pdf_steps:
        errors = [(kind("it broke"), "it broke") for kind in (ImportError, OSError, ValueError)]
        if name == "__import__":  # the command that installs it only when all of it is missing
            for module, install in (
                    ("matplotlib", '; to install it: pip install "brkraw-fmri[report]"'),
                    ("matplotlib.backends.backend_pdf", "")):
                text = "No module named %r" % module
                errors.append((ModuleNotFoundError(text, name=module), text + install))
        for number, (error, why) in enumerate(errors):
            hit = []

            def fails(*args, _error=error, _hit=hit, _name=name, **kwargs):
                if _name == "__import__":
                    if args[0] != "matplotlib.backends.backend_pdf" or _hit:
                        return real_import(*args, **kwargs)
                elif _name == "missing":
                    if _hit:
                        return ""
                else:
                    assert now == [BEFORE], (_name, now)
                _hit.append(1)
                raise _error

            folder = tmp_path / ("%s_%s" % (name.strip("_"), number))
            assert model.set_output_folder(str(folder)) == ""
            with monkeypatch.context() as patch:
                patch.setattr(where, name, fails)
                line = saved(model)
            assert hit and line.startswith("Saved in"), (name, error, line)
            why = "matplotlib cannot be loaded: " * (name == "__import__") + why
            assert line.splitlines()[1:] == ["PDF not written: before preprocessing (%s)" % why,
                                             "Requires: report (step 3)"]
            assert model.unsaved() == [] and word(model) == "saved"
            (pdf,) = folder.rglob("*_report.pdf")
            assert "_desc-qcafter_" in pdf.name and pdf.read_bytes() == drawn[0]
            assert {path.name.split("_desc-qc")[1] for path in folder.rglob("*_desc-qc*")} == {
                stage + end for stage in ("before", "after") for end in (
                    "_qc.json", "_tsnr_map.nii.gz", "_tsnr_map.json", "_curves.tsv")} | {
                "after_report.pdf"}
            (scan,) = output_read.read(folder, verify=True).scans
            assert {"2_preprocess", "3_qc"} <= set(scan.steps)
            assert all(one.reason is None and not one.missing and not one.changed
                       for one in scan.steps.values())
            assert scan.qc_runs == {"before": None, "after": run}


def test_the_settings_of_the_report():
    """Q2b"""
    def read(**entries):
        return quality_pdf.settings({"fmri": {"quality_report": entries}})

    usual = dict(quality_pdf.DEFAULTS)
    for cfg in (None, {}, {"fmri": None}, {"fmri": {"niseg": {}}}, {"fmri": {"quality_report": {}}}):
        assert quality_pdf.settings(cfg) == (usual, [])
    assert read(view=" Mosaic", orientation="axial, coronal", distance="0.5") == (
        {"view": "mosaic", "orientation": ("axial", "coronal"), "distance": 0.5}, [])
    assert read(orientation=["sagittal", "axial"], distance="Auto")[0] == dict(
        usual, orientation=("sagittal", "axial"))
    for name, value in (("view", "3d"), ("view", 2), ("orientation", ["coronal", "up"]),
                        ("orientation", {"a": 1}), ("distance", 0), ("distance", -1.0),
                        ("distance", True), ("distance", "far"), ("distance", float("nan")),
                        ("distance", [1]), ("view", ""), ("view", []), ("orientation", ""),
                        ("orientation", " "), ("orientation", []), ("distance", ""),
                        ("distance", [])):
        chosen, wrong = read(**{name: value})
        assert chosen == usual and len(wrong) == 1, (name, value)
        assert "fmri.quality_report.%s" % name in wrong[0] and repr(value) in wrong[0]
    for name in usual:
        chosen, wrong = read(**{name: None})
        assert chosen == usual and len(wrong) == 1 and "%s: an empty entry" % name in wrong[0]
    for section in ("both", "", [], None):
        chosen, wrong = quality_pdf.settings({"fmri": {"quality_report": section}})
        assert chosen == usual and len(wrong) == 1


def drawn_report(smoothed=False, conditions=2, shape=(40, 50, 30), voxel=(0.3, 0.25, 0.4)):
    """A report with every item, long texts and a brain that is an ellipsoid."""
    x, y, z = np.indices(shape)
    mask = sum(((a - n / 2.0) / (0.4 * n)) ** 2 for a, n in zip((x, y, z), shape)) <= 1.0
    rng, n = np.random.default_rng(1), 120
    lost = [{"condition": "condition $%d$ with_a_long_name" % c, "volumes": 40, "censored": c,
             "percent": 2.5 * c} for c in range(conditions)]
    reason = "a sentence that says why, " * 6
    curve = np.append(np.nan, rng.random(n - 1))
    items = [
        common.Item("motion_fd", "FD", {"fd": np.abs(curve[::-1]) * 0.1, "marked": [3, 50]}, "mm",
                    None, 0.05, "a rule", sources=["RAB"]),
        common.Item("dvars", "DVARS", {"dvars": curve, "marked": [7]}, "", None, 2.5, "a rule",
                    sources=["RAB", "AN18"]),
        common.Item("tsnr_regions", "tSNR", [{"median": 21.0}], sources=["TV"]),
        common.Item("motion_share_left", "Left", 0.95, "0 to 1", "none", 2 / 3.0, "a rule",
                    notes=["a note " * 40]),
        common.Item("gcor", "GCOR", reason=reason),
        common.Item("volumes_lost", "Lost", lost, "percent", "severe", reason=reason),
        common.Item("tsnr_map", "tSNR map", np.where(mask, 20.0 + x, np.nan))]
    affine = np.diag(voxel + (1.0,))
    affine[:3, 3] = -5.0
    return QualityReport(
        AFTER if smoothed else BEFORE, {item.key: item for item in items}, mask, affine, True, (7,),
        4, n, ("a note",), tr=2.0, smoothed=smoothed, mean=np.float32(2e4 + 100 * y),
        carpet=np.float32(100 + rng.random((200, n))))


def made_specificity(regions=12, name="cortex", alone=()):
    """The value of the item "specificity": the first pair shares a signal, the others do not.
    ``alone``: names more for the left against right."""
    from types import SimpleNamespace

    from brkraw_fmri import rest, specificity
    from brkraw_fmri.window_model_quality import _specificity_item

    rng, n = np.random.default_rng(4), 300
    names = ["%s %d %s" % (name, i // 2, ("left", "right")[i % 2]) for i in range(regions)]
    whole = rng.standard_normal((n, 1))
    series = 0.5 * whole + rng.standard_normal((n, regions))
    series[:, :2] = 0.3 * whole + 1.5 * rng.standard_normal((n, 1)) + 0.5 * series[:, :2]
    sides = [specificity.Scan(series=rest.RegionSeries(
        names=names, labels=list(range(regions)), series=data, voxels=np.full(regions, 9),
        status=["ok"] * regions, left_nan=np.zeros(regions), left_constant=np.zeros(regions),
        keep=np.ones(n, dtype=bool), unlisted=[]), tr=2.0, dof_used=5,
        tsnr=dict.fromkeys(names, 31.5), global_signal=whole[:, 0])
        for data in (series - series.mean(axis=1, keepdims=True), series)]
    found = specificity.with_and_without_gsr(*sides, names[:2], (names[0], names[2:4]),
                                             seed=0, surrogates=100)
    matrices = {name: rest.matrix(one.series, tr=2.0)
                for name, one in zip(("with_gsr", "without_gsr"), sides)}
    record = dict(found.record(), chosen_left_right=analysis._chosen_left_right(
        tuple(names[:2] + names[2:4]) + alone, matrices,
        {name: rest.homotopic(one) for name, one in matrices.items()}))
    result = SimpleNamespace(record={"modules": {"specificity": rest._plain(record)}}, reasons={},
                             matrices=matrices)
    return _specificity_item(SimpleNamespace(result=result)).value


@pytest.mark.parametrize("regions, name, alone", [
    (6, "cortex", ()), (6, "cortex", ("PAG",)), (90, "area", tuple("nucleus %d" % n for n in range(9))),
    (30, "a_very_long_name_of_a_region_of_the_brain_of_the_mouse", ())])
def test_the_specificity_in_the_pdf(regions, name, alone):
    """S4, cases 4 and 10: both correlations, S and S matched with intervals, left against right of
    the chosen regions, the matrix, the claim of the module and its limits; no text covers another."""
    pytest.importorskip("matplotlib")
    from brkraw_fmri.window_model_rest import specificity_lines, specificity_rows

    report, found = drawn_report(), made_specificity(regions, name, alone)
    report.items["specificity"] = common.Item("specificity", "Specificity", found, "Fisher z")
    pages = quality_pdf.pages(report, "scan 5", "sub-1")
    titles = [figure.texts[0].get_text() for figure in pages]
    at = titles.index("Specificity")
    assert titles[at + 1] == "Specificity, numbers and limits"
    numbers = [one for one, title in zip(pages, titles) if title.startswith(titles[at + 1])]
    for figure in pages[at:at + 1] + numbers:
        written = texts_of(figure)
        for n, (text, box) in enumerate(written):
            assert box.x0 >= 0 and box.y0 >= 0, text
            assert box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1, text
            for other, there in written[n + 1:]:
                assert (min(box.x1, there.x1) - max(box.x0, there.x0) <= 1
                        or min(box.y1, there.y1) - max(box.y0, there.y0) <= 1), (text, other)
    first = [text.get_text() for text in pages[at].texts]
    second = "".join("".join(  # without the title and the foot of a page
        text.get_text() for figure in numbers for text in figure.texts
        if quality_pdf.TOP - 0.1 <= quality_pdf.PAGE[1] * (1 - text.get_position()[1])
        <= quality_pdf.BOTTOM + 0.01).split())
    for side in ("keep", "out"):
        one = found[side]
        for value, span in ((one["r_connected"], None), (one["r_unconnected"], None),
                            (one["s"], one["s_interval"]),
                            (one["matched"], one["matched_interval"])):
            assert "%.2f" % value + ("  [%.2f, %.2f]" % tuple(span) if span else "") in first
        for beside in found["left_right"] if len(alone) < 9 else ():
            assert ("-" if beside[side] is None else "%.2f" % beside[side]) in first
    assert ("Left against right, correlation r: next page" in first) == (len(alone) == 9)
    assert "omotopic" not in "".join(first) + second
    for line in specificity_lines(found):
        assert "".join(line.split()) in second
    for row in specificity_rows(found):
        if name == "cortex":  # a cell on one line
            assert all("".join(text.split()) in second for text in row), row
    assert "".join(found["caution"].split()) in second
    claim = found["claim"] or "none; " + found["reason"]
    assert "".join(first).startswith("SpecificityClaim: " + claim)
    axes = next(one for one in pages[at].axes if one.images)
    r = np.array(found["matrix"][1])
    np.fill_diagonal(r, np.nan)
    np.testing.assert_array_equal(np.ma.filled(axes.images[0].get_array(), np.nan), r)


def texts_of(figure):
    """(text, its box in pixels) of all that is written on a page."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    found = list(figure.texts)
    for axes in figure.axes:
        found += axes.texts
        for axis in (axes.xaxis, axes.yaxis):
            low, high = sorted(axis.get_view_interval())
            found += [label for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high
                      for label in (tick.label1, tick.label2)]
    return [(t.get_text(), t.get_window_extent(canvas.get_renderer()))
            for t in found if t.get_visible() and t.get_text().strip()]


@pytest.mark.parametrize("smoothed, conditions, chosen", [
    (False, 2, {}), (False, 200, {}), (True, 90, {"orientation": ("sagittal", "axial")}),
    (True, 1, {"view": "mosaic", "orientation": ("coronal",), "distance": 0.25})])
def test_no_text_of_the_pdf_is_cut_or_covers_another(smoothed, conditions, chosen):
    pytest.importorskip("matplotlib")
    pages = quality_pdf.pages(drawn_report(smoothed, conditions), "a_long_name_of_a_scan" * 5,
                              "sub-01_task-" + "x" * 150, chosen)
    titles = []
    for number, figure in enumerate(pages, 1):
        found = texts_of(figure)
        titles.append(found[0][0])
        assert any(text.endswith("page %d of %d" % (number, len(pages))) for text, _box in found)
        # the note stands beside the title of every page that shows the smoothed series
        assert any("smoothed series" in text for text, _box in found[:2]) == (
            smoothed and not titles[-1].startswith("Data quality"))
        for at, (text, box) in enumerate(found):
            assert box.x0 >= 0 and box.y0 >= 0, text
            assert box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1, text
            for other, there in found[at + 1:]:
                assert (min(box.x1, there.x1) - max(box.x0, there.x0) <= 1
                        or min(box.y1, there.y1) - max(box.y0, there.y0) <= 1), (text, other)
    maps = [title for title in titles if title.startswith(("Mean image", "tSNR, "))]
    assert titles.count("tSNR distribution" + " (smoothed series)" * smoothed) == 1
    view = chosen.get("view", "both")
    assert [t for t in maps if "orthogonal" in t] == (
        ["Mean image, orthogonal", "tSNR, orthogonal"] if view == "both" else [])
    assert [t for t in maps if "orthogonal" not in t and "continued" not in t] == [
        "%s, %s" % (title, name) for name in chosen.get("orientation", ("coronal",))
        for title in ("Mean image", "tSNR")]
    assert conditions < 90 or titles[1].startswith("Data quality") and "continued" in titles[1]


@pytest.mark.parametrize("conditions", [2, 12, 90, 200])
def test_no_value_of_the_table_is_shortened(conditions):
    """Q2d: a value that is longer than a page goes on under the name of its item."""
    pytest.importorskip("matplotlib")
    report = drawn_report(conditions=conditions)
    report.items["gcor"].notes = ["a note that is longer than a page " * 400]
    column = {"name": [], "value": [], "small": []}
    for figure in quality_pdf.pages(report, "scan 5", "sub-1"):
        for text in figure.texts if figure.texts[0].get_text().startswith("Data quality") else ():
            x, size = text.get_position()[0] * quality_pdf.PAGE[0], text.get_fontsize()
            kind = {(3.85, 10): "value", (3.85, 8): "small", (0.47, 10.5): "name"}.get(
                (round(x, 2), size))
            if kind:
                column[kind].append(text.get_text().replace("\\$", "$"))

    def joined(texts):
        return "".join("".join(texts).split())

    rows = {key: row for key, row in report.shown()}
    assert joined(column["value"]) == joined(value or "-" for _name, value, _level in rows.values())
    assert joined(report.items["gcor"].notes) in joined(column["small"])
    names = joined(column["name"])
    assert all(joined([name]) in names for name, _value, _level in rows.values())
    assert (joined([rows["volumes_lost"][0], ", continued"]) in names) == (conditions >= 90)


def test_the_pdf_tells_all_of_the_table():
    """Q2: every value, unit, limit, level, rule, source, note and reason, for every item: with a
    value, with a value and a reason, without a value; and the notes the calculation gives."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(2)
    data = 100 + rng.random((4, 4, 4, 30))
    data[0, 0, 0, 5], data[1, 1, 1, 6] = np.nan, np.inf
    found = common.dvars(data, np.ones((4, 4, 4), dtype=bool))
    assert "2 voxels with missing or infinite values left out" in found.notes
    lost = [{"condition": "a", "volumes": 40, "censored": 3, "percent": 7.5},
            {"condition": "b", "volumes": 0, "censored": 0, "percent": float("nan")}]
    values = {
        "motion_fd": ({"fd": np.linspace(0, 0.0876, 120), "marked": [3, 50]}, "mm", 0.05),
        "dvars": ({"dvars": rng.random(120), "marked": [7]}, "dimensionless", 2.5),
        "tsnr_regions": ([{"median": 21.37}], "dimensionless (median)", None),
        "motion_share_left": (0.6647, "0 to 1", 2 / 3.0),
        "gcor": (0.0123, "dimensionless, 0 to 1", 0.1),
        "stimulus_timing": ({"kept": 9, "dropped": 2}, "counts, s", "no event dropped"),
        "motion_with_stimulus": ({"largest_abs_r": 0.31}, "Pearson r", 0.2),
        "volumes_lost": (lost, "percent", None),
        "regressor_overlap": ([{"abs_r": 0.123}, {"abs_r": 0.456}], "abs Pearson r", 0.7),
        "specificity": (made_specificity(), "Fisher z", None)}
    assert set(values) == {key for key, _title in window_model_quality._ROWS}
    grades = (None, "none", "undecided", "mild", "medium", "severe")
    for turn in range(6):
        report = drawn_report(smoothed=turn % 2 == 1)
        for number, (key, (value, unit, limit)) in enumerate(values.items()):
            kind = (turn + number) % 3
            report.items[key] = common.Item(
                key, key, None if kind == 2 else value, unit, grades[(turn + number) % 6], limit,
                "" if turn == 5 else "the rule of %s, 100 $ of it" % key,
                "the reason of %s" % key if kind else "",
                ["note %d of %s" % (n, key) for n in range(turn % 3)]
                + found.notes * (key == "dvars"), ["RAB", "AN18"] if number % 2 else ["TV"])
        report.items["tsnr_regions"].sources = list(common.SOURCES)
        report.notes = ("a note of the report", "another one, " * 60)
        report.__post_init__()
        check_pdf_text(report)


def test_the_slices_of_a_mosaic():
    """Q2b: position in mm, the chosen distance, and "auto": the smallest one with 6 cm a slice."""
    pytest.importorskip("matplotlib")
    from matplotlib.collections import LineCollection

    report = drawn_report()
    through = np.flatnonzero(report.mask.any(axis=(0, 2)))  # coronal

    def look(distance):
        figure = quality_pdf.pages(report, "scan 5", "sub-1", {
            "view": "mosaic", "distance": distance})[4]
        slices = [axes for axes in figure.axes if axes.findobj(LineCollection)]
        shown = [float(text[2:-3]) for text, _box in texts_of(figure)
                 if re.fullmatch(r"A [+-][0-9.]+ mm", text)]
        assert len(shown) == len(slices)
        assert all(axes.images[0].get_cmap().name == "hot" for axes in slices)
        assert all(axes.get_facecolor()[:3] == (0, 0, 0) for axes in slices)
        return shown, min(a.get_position().width * figure.get_figwidth() * 2.54 for a in slices)

    shown, _wide = look(1.0)
    assert np.allclose(np.diff(shown), -1.0, atol=0.11)
    ends = 0.25 * through[[-1, 0]] - 5.0
    assert ends[0] - 1.0 < shown[0] < ends[0] + 0.06  # the text has one digit
    assert ends[1] - 0.06 < shown[-1] < ends[1] + 1.0
    first, wide = look("auto")
    assert wide >= 6.0
    step = round((first[0] - first[-1]) / (len(first) - 1) / 0.25)
    assert step == 1 or look(0.25 * (step - 1))[1] < 6.0


def test_the_distribution_of_tsnr():
    """The bars are the share of the voxels, all of them; the line is at the median."""
    pytest.importorskip("matplotlib")
    report = drawn_report()
    figure = quality_pdf.pages(report, "scan 5", "sub-1")[2]
    (axes,) = figure.axes
    values = report.items["tsnr_map"].value[report.mask]
    assert sum(bar.get_height() for bar in axes.patches) == pytest.approx(100.0)
    middle = [bar.get_height() for bar in axes.patches if bar.get_x() < np.median(values)]
    assert sum(middle) == pytest.approx(50.0, abs=5.0)
    assert axes.lines[0].get_xdata()[0] == np.median(values)
    said = [text.get_text() for text in figure.texts]
    assert said[0] == "tSNR distribution" and "median %.3g" % np.median(values) in said
    for q in (5, 25, 50, 75, 95):
        assert "%.3g" % np.percentile(values, q) in said
    report.items["tsnr_map"].value = None  # no map: no page of it
    assert not any("tSNR" in f.texts[0].get_text()
                   for f in quality_pdf.pages(report, "scan 5", "sub-1"))


def test_the_maps_lie_as_the_affine_says():
    """Another voxel order in the file changes no picture; right, anterior and superior are at the
    right and at the top."""
    pytest.importorskip("matplotlib")
    one, other = drawn_report(), drawn_report()
    x, y, z = np.indices(one.mask.shape)
    one.mean = np.float32(x + 100 * y + 10000 * z)
    other.mean = one.mean[::-1, :, ::-1].transpose(2, 0, 1)
    other.mask = one.mask[::-1, :, ::-1].transpose(2, 0, 1)
    tsnr = other.items["tsnr_map"]
    tsnr.value = tsnr.value[::-1, :, ::-1].transpose(2, 0, 1)
    index = np.zeros((4, 4))  # voxel of the other order -> voxel of the first
    index[0, 1], index[0, 3], index[1, 2] = -1, one.mask.shape[0] - 1, 1
    index[2, 0], index[2, 3], index[3, 3] = -1, one.mask.shape[2] - 1, 1
    other.affine = one.affine @ index
    pictures = [[axes.images[0].get_array() for figure in quality_pdf.pages(r, "scan 5", "sub-1")[3:]
                 for axes in figure.axes] for r in (one, other)]
    assert len(pictures[0]) == len(pictures[1]) > 6
    for a, b in zip(*pictures):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for picture, across in zip(pictures[0], (1, 100, 1)):  # coronal, sagittal, axial
        assert np.all(np.diff(picture, axis=1) == across) and np.all(np.diff(picture, axis=0) > 0)


# -- the PDF of the GLM --------------------------------------------------------------

def glm_saved(model, folder, monkeypatch):
    """(what Save says, {comparison: (its report, its pages)}, the folder of the maps)."""
    from brkraw.core import config

    drawn, real = {}, quality_pdf.write_glm
    Path(model._loaded.key[1]).mkdir(exist_ok=True)  # the made study has no folder of its own

    def write_glm(report, scan, stem, chosen):
        drawn[report.stage] = report, quality_pdf.glm_pages(report, scan, stem, chosen)
        return real(report, scan, stem, chosen)

    assert model.set_output_folder(str(folder)) == ""
    with monkeypatch.context() as patch:
        patch.setattr(quality_pdf, "write_glm", write_glm)
        patch.setattr(config, "load_config", lambda *args: None)
        line = saved(model)
    assert line.startswith("Saved in"), line
    (func,) = Path(folder).glob("sub-*/**/func")
    return line, drawn, func


def words(figure):
    return [text.get_text().replace("\\$", "$") for text in figure.texts]


def titles(pages):
    return [words(page)[0] for page in pages]


def nothing_covered(pages):
    """No text of a page is cut or covers another."""
    for figure in pages:
        found = texts_of(figure)
        for at, (text, box) in enumerate(found):
            assert box.x0 >= 0 and box.y0 >= 0, text
            assert box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1, text
            for other, there in found[at + 1:]:
                assert (min(box.x1, there.x1) - max(box.x0, there.x0) <= 1
                        or min(box.y1, there.y1) - max(box.y0, there.y0) <= 1), (text, other)


def check_glm_pdf(model, api, name, report, pages, func):
    """Every number of a PDF is that of the window, which shows ``name`` now, and of the files."""
    assert model.set_glm_view("compare", name) == ""
    kept, (tag,) = model.glm_result(), [
        t for n, t in window_model_output._tags(list(model.glm_result().result.maps)).items()
        if n == name]
    table = model.glm_table()
    (record,) = func.glob("*_contrast-%s_desc-clusters_statmap.json" % tag)
    in_file = json.loads(record.read_text())["table"]
    labels = np.asarray(nib.load(str(record.with_suffix(".nii.gz"))).dataobj)
    first = [text for page in pages if words(page)[0].startswith("GLM result")
             for text in words(page)]
    assert len(report.clusters) == len(table) == len(in_file)
    for (number, texts, regions), row, saved_row in zip(report.clusters, table, in_file):
        assert texts == ("%d" % row["size"], "%.3g" % row["volume"], "%.2f" % row["peak"],
                         "%d, %d, %d" % row["at"], "%.2g" % row["p_fwe"])
        assert row["p_fwe"] == saved_row["p_fwe"]
        assert set(texts) <= set(first)
        assert (number, row["size"], row["volume"], row["peak"]) == tuple(
            saved_row[key] for key in ("label", "size", "volume_mm3", "peak"))
        assert (labels == number).sum() == row["size"]
        api.view.crosshair = row["at"]
        assert regions is None or regions == model.glm_regions()
    found = model.glm_map()
    np.testing.assert_array_equal(report.data, found["data"])
    assert any("%d of %d voxels" % (found["voxels"], kept.voxels) in text for text in first)
    (layer,) = [v for v in api.layers.items.values() if v["name"].startswith("GLM")] or [None]
    assert (None if layer is None else layer["window"]) == report.window
    maps = [page for page in pages if words(page)[0].startswith("Activation")]
    assert maps and titles(pages)[:1] == ["GLM result"]
    for page in maps if layer is not None else ():
        shown = [image for axes in page.axes for image in axes.images]
        assert {image.get_cmap().name for image in shown} == {
            "gray", layer["cmap"], layer["neg_cmap"]}
        assert all(image.get_clim() == pytest.approx(layer["window"]) for image in shown
                   if image.get_cmap().name != "gray")
    return first


def check_curve_page(page, found, func):
    """The curves of a page are those of the window (``found``) and of the saved table, at the same
    times."""
    order = sorted(window_model_analysis.curve_parts(found)[1], key=lambda line: line[0])
    drawn = [(number, line) for number, axes in enumerate(page.axes) for line in axes.lines]
    assert [number for number, _line in drawn] == [line[0] for line in order]
    for (_number, line), (_plot, x, y, _look) in zip(drawn, order):
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), y)
    result = found["kept"].result
    np.testing.assert_allclose(page.axes[1].lines[0].get_xdata(),
                               np.arange(result.keep.size) * result.tr + result.reference)
    (table,) = [p for p in func.glob("*_desc-perievent_timeseries.tsv")
                if rows_of(p)[0]["place"] == found["name"]]
    for number, condition in enumerate(sorted(found["around"].conditions)):
        own = [row for row in rows_of(table) if row["condition"] == condition]
        for at, column in enumerate(("mean", "fitted")):
            line = page.axes[0].lines[2 * number + at]
            for values, name in ((line.get_xdata(), "time"), (line.get_ydata(), column)):
                np.testing.assert_array_equal(
                    values, [float(row[name].replace("n/a", "nan")) for row in own])


def test_the_glm_goes_into_a_pdf(with_atlas, monkeypatch, tmp_path):  # noqa: F811
    """Cases 1, 2, 5 and 10: one PDF beside the maps of each comparison, with their numbers, both
    signs and the places that were kept; a second time the same file."""
    pytest.importorskip("matplotlib")
    model, api = with_atlas()
    model.show_cluster(0)
    shown = {}
    for what, region in (("region", "1"), ("cluster", None)):
        found = curves_of(model, what, region)
        shown[found["name"]] = found
        model.keep_curves(True)
    line, drawn, func = glm_saved(model, tmp_path / "one", monkeypatch)
    assert "Not written" not in line
    names = ["a > rest", "b > rest", "a > b"]
    assert list(drawn) == names
    for name, tag in zip(names, ("aVsrest", "bVsrest", "aVsb")):
        (pdf,), (_map,) = (func.glob("*_contrast-%s_%s" % (tag, end))
                           for end in ("desc-report.pdf", "stat-z_statmap.nii.gz"))
        assert pdf.read_bytes().startswith(b"%PDF")
        report, pages = drawn[name]
        first = check_glm_pdf(model, api, name, report, pages, func)
        nothing_covered(pages)
        assert titles(pages) == ["GLM result", "Activation, orthogonal", "Activation, coronal",
                                 "Curves", "Curves"]
        r = model.glm_result().result
        spikes = r.record["censor_left_out"]  # volumes whose noise is above the limit of DVARS
        assert spikes and r.record["leave_out"] == 0
        for text in ("human (SPM)", name, "scan 12", "p < 0.001, two-sided: z above 3.29 or below -3.29",
                     "cluster (alpha 0.05)", "0.5 mm", "%d of the 90 volumes" % len(spikes), "not recorded",
                     "%d voxels, from the correction" % r.min_cluster):
            assert text in first, text
        assert any(re.match(r"cortex \d+ %", text) for text in first) or name == "b > rest"
        for page, place in zip(pages[3:], shown.values()):
            assert place["name"] in words(page)
            assert any(text.startswith("%d voxels" % place["where"].sum()) for text in words(page))
            assert any("shown, not a test" in text for text in words(page)) == bool(place["note"])
            check_curve_page(page, place, func)
    report, pages = drawn["a > b"]
    assert report.negative and {texts[2][0] == "-" for _n, texts, _r in report.clusters} == {
        True, False}
    assert model.set_glm_view("compare", "a > rest") == ""
    _line, _drawn, again = glm_saved(model, tmp_path / "two", monkeypatch)
    for pdf in func.glob("*.pdf"):
        assert (again / pdf.name).read_bytes() == pdf.read_bytes()


@pytest.mark.parametrize("sliced, moved", [(False, 0.0), (False, 0.3), (True, 0.0)])
def test_the_pdf_draws_the_curves_at_the_times_of_the_window(ready, monkeypatch, tmp_path,  # noqa: F811
                                                             sliced, moved):
    """G5: a volume counts at its middle, or at the time of the slice timing; an event between two
    volumes has no value at the last point before it, in the PDF as in the window and the table."""
    pytest.importorskip("matplotlib")
    model, _api = ready()
    events = [dict(event, onset=event["onset"] + moved) for event in EVENTS]
    prepare(model, events=events, slice_on=sliced)
    run_glm(model)
    result = model.glm_result().result
    why = result.record["volume_time"]["why"]
    assert why == (timing.SLICE_TIMING if sliced else timing.MIDDLE)
    model.show_cluster(0)
    found = curves_of(model, "cluster")
    model.keep_curves(True)
    _line, drawn, func = glm_saved(model, tmp_path / "one", monkeypatch)
    for _report, pages in drawn.values():
        (page,) = [page for page in pages if words(page)[0] == "Curves"]
        check_curve_page(page, found, func)
        times, mean = page.axes[0].lines[0].get_data()
        assert (0.0 in times) == sliced
        if not sliced:
            assert times[times > 0][0] == result.tr / 2
            assert np.isnan(mean[times < 0][-1]) == (moved > 0)


def test_the_pdf_of_the_glm_without_atlas_kept_place_or_cluster(ready, monkeypatch, tmp_path):  # noqa: F811
    """Cases 3, 4 and 7."""
    pytest.importorskip("matplotlib")
    model, api = ready()
    run_glm(model)
    _line, drawn, func = glm_saved(model, tmp_path / "one", monkeypatch)
    for name, (report, pages) in drawn.items():
        first = check_glm_pdf(model, api, name, report, pages, func)
        assert first.count("no atlas") == len(report.clusters) > 0
        assert titles(pages)[-1] == "Curves" and len(pages) == 4
        assert words(pages[-1])[1] == "largest cluster, nothing was kept"
        assert any("shown, not a test" in text for text in words(pages[-1]))
        model.show_cluster(0)
        found = curves_of(model, "voxel")
        assert any("Peak of cluster 1 of %s, voxel %d, %d, %d" % ((name,) + found["at"]) == text
                   for text in words(pages[-1]))
        np.testing.assert_array_equal(pages[-1].axes[1].lines[0].get_ydata(), found["fit"].series)
        nothing_covered(pages)
    big = max(int(texts[0]) for report, _p in drawn.values() for _n, texts, _r in report.clusters)
    assert model.set_glm_view("smallest", str(big + 1)) == ""
    _line, drawn, func = glm_saved(model, tmp_path / "none", monkeypatch)
    for report, pages in drawn.values():
        assert "No cluster above the threshold" in words(pages[0])
        assert "0 of %d voxels (no brain mask, voxels with signal)" % (
            model.glm_result().voxels) in words(pages[0])
        assert titles(pages) == ["GLM result", "Activation, orthogonal", "Activation, coronal"]
        assert all(words(page)[1] == "No cluster above the threshold" for page in pages[1:])
        nothing_covered(pages)
    model.keep_curves(True)  # the voxel that is shown
    assert model.glm_result().places
    _line, drawn, _func = glm_saved(model, tmp_path / "kept", monkeypatch)
    assert all(titles(pages)[3:] == ["Curves"] for _report, pages in drawn.values())


def test_the_pdf_of_the_glm_shows_percent_and_a_smallest_cluster_by_hand(ready, monkeypatch,  # noqa: F811
                                                                         tmp_path):
    """G5: what is chosen in the window holds in the PDF; the first volumes are told apart from
    those with spikes."""
    pytest.importorskip("matplotlib")
    model, api = ready()
    made_steps.go(model, "scan")
    assert model.set_left_out("4", model.key) == ""
    prepare(model)
    assert model.set_glm_field("p", "0.01") == ""
    least = run_glm(model).result.min_cluster
    big = model.glm_table()[0]["size"]
    assert model.set_glm_view("smallest", str(big)) == ""
    assert model.set_glm_view("map", "percent") == ""
    _line, drawn, _func = glm_saved(model, tmp_path / "one", monkeypatch)
    report, pages = drawn["a > rest"]
    np.testing.assert_array_equal(report.data, model.glm_map()["data"])
    assert [texts[0] for _n, texts, _r in report.clusters] == [
        "%d" % row["size"] for row in model.glm_table()]
    assert "%d voxels, set by hand (the correction gives %d)" % (big, least) in words(pages[0])
    assert "% change" in words(pages[1])
    spikes = model.glm_result().result.record["censor_left_out"]
    assert "the first 4" + (", %d of the 86 after them" % len(spikes) if spikes else "") in words(
        pages[0])


def test_the_position_in_the_pdf_of_the_glm():
    """G2: where the position is from; one that the viewer does not tell is not recorded."""
    def text(source, pose="Head_Supine", header="Head_Supine"):
        return window_model_output._position_words({
            "type": "Quadruped", "position": pose, "from": source,
            "header": {"type": "Quadruped", "position": header}})

    assert text("header") == "Head Supine (header)"
    assert text("by hand", "Head_Prone") == "Head Prone, set by hand (header: Head Supine)"
    untold = window_model._UNTOLD_WORDS
    assert text(untold) == "not recorded (header: Head Supine)"
    assert text(untold, "", "") == "not recorded"


def test_the_pdf_of_the_glm_lies_as_the_position_by_hand(lying, monkeypatch, tmp_path):  # noqa: F811
    """Case 6: the response planted at the left is at the L of the pictures, as in the window."""
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(made_steps, "series", planted)
    monkeypatch.setattr(made_steps, "STUDY", PLANTED_STUDY)
    model, api, _seen = lying()
    api.position(made_steps.TRUE)
    model.position_tick()
    prepare(model)
    run_glm(model)
    _line, drawn, _func = glm_saved(model, tmp_path / "out", monkeypatch)
    report, pages = drawn["a > rest"]
    assert "Head Prone, set by hand (header: Head Supine)" in words(pages[0])
    assert model.set_glm_view("compare", "a > rest") == ""
    (layer,) = [v["name"] for v in api.layers.items.values() if v["name"].startswith("GLM")]
    window_ = np.isfinite(api.stored(layer))  # in true axes: x rises to the right
    x = np.argwhere(window_)[:, 0].mean()
    assert x < made_steps.SHAPE[0] / 2 - 2
    coronal = pages[1].axes[0]
    assert [text for text in words(pages[1]) if text in "LR"][:2] == ["L", "R"]
    picture = np.isfinite(np.asarray(np.ma.filled(coronal.images[1].get_array(), np.nan)))
    assert picture.any() and np.argwhere(picture)[:, 1].mean() < picture.shape[1] / 2 - 1
    mean = np.asarray(coronal.images[0].get_array())  # the bright part of the body is at high z
    assert mean[mean.shape[0] // 2:].mean() > mean[:mean.shape[0] // 2].mean()


def test_the_maps_are_saved_when_the_pdf_of_the_glm_cannot_be_made(ready, monkeypatch, tmp_path):  # noqa: F811
    """Case 9: without matplotlib, and with an error in one of the PDFs."""
    model, _api = ready()
    Path(model._loaded.key[1]).mkdir(exist_ok=True)
    run_glm(model)
    why = 'matplotlib cannot be loaded: none; to install it: pip install "brkraw-fmri[report]"'
    end = " To get it, choose another folder and press Save."

    def broken(report, *args):
        if report.stage == "b > rest":
            raise RuntimeError("no font.")
        return b"%PDF"

    for number, (missing, names, reason) in enumerate((
            (why, "a > rest, b > rest, a > b", why), ("", "b > rest", "no font"))):
        folder = tmp_path / str(number)
        assert model.set_output_folder(str(folder)) == ""
        with monkeypatch.context() as patch:
            patch.setattr(quality_pdf, "missing", lambda: missing)
            patch.setattr(quality_pdf, "write_glm", broken)
            line = saved(model)
        assert line.startswith("Saved in") and line.endswith(
            "Not written: the PDF of the GLM %s (%s).%s" % (names, reason, end)), line
        assert model.unsaved() == [] and word(model) == "saved"
        # effect, t, z, p, -log10 p and the clusters of each comparison; R2 and the residual SD
        assert len(list(folder.rglob("*_statmap.nii.gz"))) == 3 * 6 + 2
        assert len(list(folder.rglob("*_desc-report.pdf"))) == 2 * number
        (scan,) = output_read.read(folder, verify=True).scans
        assert all(one.reason is None and not one.missing and not one.changed
                   for one in scan.steps.values())


def region_rows(*voxels):
    return [{"label": n, "name": "a region of the atlas with a long name %d" % n if n else
             "no region", "voxels": count} for n, count in voxels]


def test_the_regions_of_a_cluster_in_its_row():
    """Case 8: the largest shares, what lies in no region, then how many more."""
    pytest.importorskip("matplotlib")
    few = " ".join(quality_pdf._region_lines(region_rows((1, 60), (2, 10), (0, 30)), 100))
    assert few == ("a region of the atlas with a long name 1 60 %; "
                   "a region of the atlas with a long name 2 10 %; no region 30 %")
    lines = quality_pdf._region_lines(
        region_rows(*[(n, 21 - n) for n in range(1, 21)], (0, 1)), 211)
    text = " ".join(lines)
    count = text.count("a region")
    assert len(lines) <= 2 and 1 <= count < 20 and "; no region <1 %; +" in text
    assert text.endswith("+ %d more" % (20 - count))
    long = [{"label": 1, "name": "word " * 80, "voxels": 5}]
    assert " ".join(quality_pdf._region_lines(long, 5)) == ("word " * 80 + "100 %")
    assert quality_pdf._region_lines(region_rows((0, 5)), 5) == ["no region 100 %"]
    assert " ".join(quality_pdf._region_lines(
        region_rows((1, 197), (2, 2), (0, 1)), 200)).endswith("name 2 1 %; no region <1 %")


@pytest.mark.parametrize("conditions", [1, 7, 40])
def test_no_text_of_the_pdf_of_the_glm_is_cut_or_covers_another(conditions):
    """Cases 5, 8 and 11: long names, many clusters and regions, both signs, more than six
    conditions."""
    pytest.importorskip("matplotlib")
    from types import SimpleNamespace

    whole = drawn_report()
    names = ["condition $%d$ with_a_long_name" % n for n in range(conditions)]
    time_, long = np.arange(-4.0, 20.0, 2.0), np.arange(120.0)
    curve = {name: {"mean": np.sin(time_ + n), "sem": 0 * time_ + 0.1, "used": 2}
             for n, name in enumerate(names)}
    curves_ = {
        "around": SimpleNamespace(time=time_, conditions=curve),
        "model": SimpleNamespace(conditions=curve), "turn": np.array((names * 120)[:120]),
        "fit": SimpleNamespace(time=long, series=np.sin(long), fitted=np.cos(long)),
        "kept": SimpleNamespace(result=SimpleNamespace(
            model=SimpleNamespace(events=[{"duration": 4.0}])))}
    x = np.indices(whole.mask.shape)[0] - 20.0
    data = np.where(whole.mask & (np.abs(x) > 10), x, np.nan)
    rows = region_rows(*[(n, 21 - n) for n in range(1, 21)], (0, 1))
    report = window_model_output.GlmReport(
        stage=" > ".join(names[:2] * 3), facts=[("Contrast", " > ".join(names[:2] * 3)),
                                                ("Position", "Head Prone")],
        clusters=[(n, ("211", "1.23e+03", "-12.34", "120, 121, 122"), None if n == 5 else rows)
                  for n in range(1, 90)],
        no_regions="no atlas", mask=whole.mask, masked=True, affine=whole.affine, mean=whole.mean,
        data=data, window=(11.0, 14.0), negative=True, voxels=100, unit="z",
        threshold=10.8, limit=10.8,
        peak=(8, 25, 15), places=[window_model_output.PlaceReport(
            "Cluster 1 of " + " > ".join(names[:2] * 3), 1234, "a note", "largest cluster", curves_),
            window_model_output.PlaceReport("another", 1, "", line="The curves cannot be made: x.")])
    pages = quality_pdf.glm_pages(report, "a_long_name_of_a_scan" * 5, "sub-1_task-" + "x" * 150)
    nothing_covered(pages)
    first = [text for page in pages if words(page)[0].startswith("GLM") for text in words(page)]
    assert [text for text in first if text.isdigit() and text != "211"] == [
        str(n) for n in range(1, 90)]
    (page,) = [page for page in pages if page.axes and words(page)[0] == "Curves"]
    colors = [pair[1] for pair in window_model_analysis.curve_colors(sorted(names)).values()]
    assert [line_.get_color() for line_ in page.axes[0].lines[1::2]] == colors
    legend = [line_.get_color() for line_ in page.artists if line_.get_linewidth() == 1.8]
    assert legend[1:] == (colors if conditions > 1 else [])  # the first is that of "fitted"
    for page in pages:
        if words(page)[0].startswith("Activation, orthogonal"):
            for axes in page.axes[:3]:
                gray, up, down = axes.images
                up, down = (np.ma.filled(one.get_array(), np.nan) for one in (up, down))
                assert not (np.isfinite(up) & np.isfinite(down)).any()
            assert np.isfinite(np.ma.filled(page.axes[1].images[2].get_array(), np.nan)).any()


# -- the extra files of step 5 (E3, E4) -------------------------------------------------------

def pdf_pages(path):
    return len(re.findall(rb"/Type /Page\b", Path(path).read_bytes()))


def chosen_all(model):
    for name, _text, _tip in window_model_output.ALSO:
        did(model, model.set_output_also, name, True)


def png_size(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_the_csv_reads_back_with_any_name(tmp_path):
    names = ["a, b", 'say "c"', "two\nlines", "cr\rhere", "same", "same"]
    series = np.array([[0.1, 1.0 / 3.0, -2.5, 4.0, 5.0, np.nan]] * 3)
    path = tmp_path / "x.csv"
    window_model_output._write_csv(path, names, series, np.array([4.0, 6.0, 8.0]))
    found = window_model_output._read_csv(path)
    assert found.names == names
    np.testing.assert_array_equal(found.series, series)
    with open(path, newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0][0] == "time_s" and [row[0] for row in rows[1:]] == ["4.0", "6.0", "8.0"]


def test_the_matrix_has_every_name_and_grows(tmp_path):
    pytest.importorskip("matplotlib")
    sizes = []
    for count in (3, 120):
        matrix = np.eye(count)
        matrix[0, 1] = np.nan
        data = quality_pdf.matrix_png(matrix, ["region $%d" % i for i in range(count)], "r")
        (tmp_path / "m.png").write_bytes(data)
        sizes.append(png_size(tmp_path / "m.png"))
    assert sizes[1][0] > 2 * sizes[0][0]


def test_an_extra_file_is_a_choice_of_step_five(bench):  # noqa: F811
    model = bench.model
    assert set(model.output_also().values()) == {False}
    assert model.set_output_also("matrix_png", "yes").startswith("Not taken")
    assert model.set_output_also("other", True).startswith("Not taken")
    assert set(model.output_also().values()) == {False}


def test_matrix_series_and_report_pages_are_saved_and_opened(bench, monkeypatch,  # noqa: F811
                                                             tmp_path):
    pytest.importorskip("matplotlib")
    from brkraw.core import config

    monkeypatch.setattr(config, "load_config", lambda *args: None)
    model = bench.model
    bench.api.look_at(8)
    preprocessed(bench, "rest", with_mask, smooth_on=True, smooth_mm="0.8")  # 4 volumes left out
    go(model, "rest")
    judged(model, AFTER)
    did(model, model.run_rest)
    settle(model)
    found = model.rest_result().result
    tr, left = float(model.session.value("tr")), int(model.session.value("left_out"))

    # as now without a choice: no file and no word of it in the settings
    assert model.set_output_folder(str(tmp_path / "usual")) == ""
    assert saved(model).startswith("Saved in"), model.output_line()
    (record,) = (tmp_path / "usual").rglob("*_provenance.json")
    steps_usual = json.loads(record.read_text())["steps"]
    assert all("also" not in one["settings"] for one in steps_usual.values())
    assert not list((tmp_path / "usual").rglob("*.csv"))
    assert not list((tmp_path / "usual").rglob("*.png"))

    chosen_all(model)
    assert model.set_output_folder(str(tmp_path / "all")) == ""
    line = saved(model)
    assert line.startswith("Saved in") and "Not written" not in line, line
    matrices = sorted((tmp_path / "all").rglob("*_relmat.png"))
    tables = sorted((tmp_path / "all").rglob("*_timeseries.csv"))
    assert len(matrices) == len(tables) == len(found.matrices) > 0
    for variant, regions in found.regions.items():
        (path,) = [p for p in tables if p.name.endswith("Gsr_timeseries.csv")
                   == (variant == "with_gsr")]
        back = window_model_output._read_csv(path)
        assert back.names == list(regions.names)
        np.testing.assert_array_equal(back.series, regions.series)
        with open(path, newline="") as file:
            times = [float(row[0]) for row in list(csv.reader(file))[1:]]
        assert times == [(left + i) * tr for i in range(len(regions.series))]
    (pdf,) = (tmp_path / "all").rglob("*_desc-qcafter_report.pdf")
    pages = list((tmp_path / "all").rglob("*_desc-qcafter_report*.png"))
    assert len(pages) == pdf_pages(pdf) > 1

    model = started_again(bench, monkeypatch)
    bench.api.look_at(8)
    assert set(model.output_also().values()) == {False}
    assert model.set_output_folder(str(tmp_path / "all")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    assert set(model.output_also().values()) == {True}
    assert model.set_output_folder(str(tmp_path / "again")) == ""
    assert saved(model).startswith("Saved in"), model.output_line()
    for path in tables:
        (other,) = (tmp_path / "again").rglob(path.name)
        assert other.read_bytes() == path.read_bytes()

    # a save without them opens as before; its series are not there to be written
    model = started_again(bench, monkeypatch)
    bench.api.look_at(8)
    assert model.set_output_folder(str(tmp_path / "usual")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    assert set(model.output_also().values()) == {False}
    did(model, model.set_output_also, "series_csv", True)
    assert model.set_output_folder(str(tmp_path / "late")) == ""
    line = saved(model)
    assert line.startswith("Saved in") and "Not written: the time series" in line, line
    assert not list((tmp_path / "late").rglob("*.csv"))


def test_the_report_of_the_glm_is_saved_as_png_pages(ready, monkeypatch, tmp_path):  # noqa: F811
    pytest.importorskip("matplotlib")
    model, _api = ready()
    run_glm(model)
    did(model, model.set_output_also, "report_png", True)
    _line, drawn, func = glm_saved(model, tmp_path / "out", monkeypatch)
    reports = list(func.glob("*_desc-report.pdf"))
    assert drawn and reports
    for report in reports:
        tag = report.name[:-len("_desc-report.pdf")]
        pages = list(func.glob(tag + "_page-*_desc-report.png"))
        assert len(pages) == pdf_pages(report) > 0
    for _report, figures in drawn.values():
        assert any("Files chosen" in text for text in words(figures[0]))


class Closing:
    """The window over the made scans, opened by the viewer's own manager of extensions; the main
    window closes as that of the viewer does."""

    def __init__(self, bench, monkeypatch):  # noqa: F811
        extensions = pytest.importorskip("brkraw_viewer.ui.tabs.extensions.window")
        from brkraw_fmri import window

        monkeypatch.setattr(extensions, "load_viewer_hooks", lambda: [window.FmriWindowHook()])
        monkeypatch.setattr(window.FmriWindow, "screen_width", lambda self: 3000)
        self.closed, self.errors, self.seen = [], [], []
        self.root = root = tk.Tk()
        root.report_callback_exception = lambda *args: self.errors.append(args)

        def close():
            self.closed.append(self.view.closed)
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", close)
        root.tk.eval("namespace eval ::tk::mac {}")
        root.tk.createcommand("::tk::mac::Quit", close)  # as the viewer does on a Mac
        self.before = root.protocol("WM_DELETE_WINDOW")
        app = FakeApp(bench.api)
        self.windows = extensions.ExtensionWindows(root, app)
        app._view = type("Main", (), {"extensions": self.windows})()
        self.windows.set_data_open(True)
        self.top = self.windows.open("fMRI")
        self.view = self.top.winfo_children()[0].fmri_window
        bench.model.close()
        self.model = bench.model = self.view.model
        self.model.wait()
        self.model.load_sources()
        finish(root, self.view)

    def asked(self, close, answer):
        """Close and answer the question; its text, None when nothing was asked."""
        self.seen, waits = [], []

        def look():
            box = self.view.before_closing.question
            if box is None or not box.winfo_viewable():
                waits[:] = [self.root.after(20, look)]
                return
            waits.clear()
            self.seen.append(box.text.cget("text"))
            answer(box)

        waits.append(self.root.after(20, look))
        close()
        for wait in waits:
            self.root.tk.call("after", "cancel", wait)
        assert len(self.seen) < 2 and self.errors == []
        return self.seen[0] if self.seen else None

    def main(self):
        self.root.tk.eval(self.root.protocol("WM_DELETE_WINDOW"))

    def quit(self):
        self.root.tk.eval("::tk::mac::Quit")

    def own(self):
        self.root.tk.eval(self.top.protocol("WM_DELETE_WINDOW"))

    def study(self):
        """The viewer has no study open any more."""
        self.windows.set_data_open(False)
        self.windows.set_data_open(False)
        self.later()

    def later(self):
        end = time.monotonic() + 0.3
        while time.monotonic() < end and not self.closed:
            self.root.update()
            time.sleep(0.01)


def escape(box):
    box.focus_force()
    box.update()
    box.event_generate("<Escape>")


ANSWERS = {"button": lambda box: box.back.invoke(), "escape": escape,
           "close button": lambda box: box.tk.eval(box.protocol("WM_DELETE_WINDOW"))}


if tk is not None:
    @pytest.fixture
    def closing(bench, monkeypatch):  # noqa: F811
        if not _display():
            pytest.skip("no display")
        made = Closing(bench, monkeypatch)
        yield made
        if not made.closed:
            made.root.destroy()
        gc.collect()
        assert made.errors == []

    def test_closing_the_program_asks_once(closing, bench):  # noqa: F811
        """U2: two scans, one of them saved; every answer; then the viewer closes once."""
        model = closing.model
        locked(bench, "task", motion=False)
        assert saved(model).startswith("Saved"), model.output_line()
        first = model._loaded.labels[model.key]
        bench.api.look_at(8)
        locked(bench, "rest")
        second = model._loaded.labels[model.key]
        for close in (closing.main, closing.quit, closing.own):
            for name, answer in ANSWERS.items():
                text = closing.asked(close, answer)
                assert text and second in text and first not in text, (name, text)
                assert "Save is still running" not in text
                assert closing.closed == [] and not closing.view.closed
                assert closing.top.winfo_exists() and closing.windows.open_names() == ["fMRI"]
                assert model.can_show() and model.unsaved() == [second]

        def again(box):  # closing again while it asks is no second question and no answer
            closing.main()
            closing.quit()
            assert closing.view.before_closing.question is box and closing.closed == []
            box.close.invoke()

        assert closing.asked(closing.main, again)
        assert closing.closed == [False] and closing.view.closed  # asked before anything went

    def test_a_result_that_waits_for_the_user_is_asked_for(closing, bench):  # noqa: F811
        """U1: step 2 with a warning is not locked; it is lost all the same."""
        model = closing.model
        preprocessed(bench, "rest")  # the short scan leaves few degrees of freedom
        name, steps_ = model._loaded.labels[model.key], model._loaded.steps
        assert model.continues("preprocess") == ("preprocess", "Confirm")
        made = steps_.get(model.key, "preprocess")
        waits = name + " (not finished, cannot be saved yet: 2 Preprocess)"
        text = closing.asked(closing.main, ANSWERS["button"])
        assert text and "- " + waits in text
        assert closing.closed == [] and not closing.view.closed and model.can_show()
        assert steps_.get(model.key, "preprocess") == made and not made["locked"]
        assert model.continues("preprocess") == ("preprocess", "Confirm")
        assert saved(model) and model.unsaved() == [waits]  # a save holds only what is locked
        did(model, model.continue_step, "preprocess")
        assert model.unsaved() == [name]
        assert saved(model).startswith("Saved"), model.output_line()
        assert model.unsaved() == []
        assert closing.asked(closing.main, ANSWERS["button"]) is None and closing.closed == [False]

    def test_of_many_scans_the_not_finished_are_named_first(closing, monkeypatch):
        """U2: 12 names fit; the last line says what the rest is."""
        done = ["scan %d" % n for n in range(14)]
        waits = [name + window_model_output.NOT_FINISHED + "2 Preprocess)" for name in done]
        for names, named, last in (
                (done[:11] + waits[11:], waits[11:] + done[:9], "and 2 more, all of them finished"),
                (done[:1] + waits[1:], waits[1:13],
                 "and 2 more, 1 of them not finished and cannot be saved yet"),
                (done[:2] + waits[2:12], waits[2:12] + done[:2], None)):
            monkeypatch.setattr(closing.model, "unsaved", lambda names=names: names)
            lines = closing.asked(closing.main, ANSWERS["button"]).splitlines()
            assert lines[2:] == ["- " + name for name in named] + ([last] if last else [])

    def test_command_q_closes_the_program(closing, bench):  # noqa: F811
        """U2"""
        locked(bench, "rest")
        assert closing.asked(closing.quit, lambda box: box.close.invoke())
        assert closing.closed == [False]

    def test_nothing_is_asked_without_unsaved_work(closing, bench):  # noqa: F811
        """U2"""
        locked(bench, "rest")
        assert saved(closing.model).startswith("Saved"), closing.model.output_line()
        assert closing.asked(closing.main, lambda box: box.back.invoke()) is None
        assert closing.closed == [False]

    def test_the_question_says_that_a_save_runs(closing, bench, monkeypatch):  # noqa: F811
        """U2"""
        locked(bench, "rest")
        go_on, real = threading.Event(), output.save_scan
        monkeypatch.setattr(output, "save_scan",
                            lambda *args, **kw: go_on.wait(60) and real(*args, **kw))
        closing.model.save_output()
        try:
            text = closing.asked(closing.main, ANSWERS["button"])
        finally:
            go_on.set()
        assert text and "A Save is still running" in text
        closing.model.wait(120)
        assert "Saved in" in closing.model.output_line() and closing.model.unsaved() == []

    def test_the_viewer_gets_its_closing_back(closing, bench):  # noqa: F811
        """U2: the fMRI window is closed alone; then the main window closes as before."""
        locked(bench, "rest")
        assert closing.root.protocol("WM_DELETE_WINDOW") != closing.before
        assert closing.asked(closing.own, lambda box: box.close.invoke())
        assert closing.view.closed and closing.windows.open_names() == []
        assert closing.root.protocol("WM_DELETE_WINDOW") == closing.before
        assert closing.windows.close.__self__ is closing.windows
        assert closing.asked(closing.quit, lambda box: box.back.invoke()) is None
        assert closing.closed == [True]

    def test_closing_the_study_asks(closing, bench):  # noqa: F811
        """U3: the viewer closes the window when no study is open; not when another one is."""
        model = closing.model
        locked(bench, "rest")

        def another():
            closing.windows.set_data_open(False)
            closing.windows.set_data_open(True)
            closing.later()

        assert closing.asked(another, ANSWERS["button"]) is None
        assert model.can_show() and not closing.view.closed
        text = closing.asked(closing.study, ANSWERS["button"])
        assert text and model._loaded.labels[model.key] in text
        assert model.can_show() and closing.windows.open_names() == ["fMRI"]
        assert closing.asked(closing.study, ANSWERS["button"]) is None  # it was said
        closing.windows.set_data_open(True)
        assert closing.asked(closing.study, lambda box: box.close.invoke())
        assert closing.view.closed and closing.windows.open_names() == []

    def test_closing_a_study_without_unsaved_work(closing):
        """U3"""
        assert closing.asked(closing.study, ANSWERS["button"]) is None
        assert closing.view.closed and closing.windows.open_names() == []

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_step_in_the_window(steps_window, tmp_path):  # noqa: F811
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window()
        go(view.model, "preprocess")
        view.model.run_preprocess()
        finish(root, view)
        go(view.model, "rest")
        open_part(root, view, "output")
        fields = view.output_fields
        assert fields["folder"].var.get() == view.model.output_folder() != ""
        assert (fields["subject"].var.get(), fields["run"].var.get()) == ("study", "1")
        fields["run"].var.set("x")
        view.output_save.invoke()  # not with a name that is not taken
        finish(root, view)
        assert "Not taken" in view.output_text.cget("text")
        assert not Path(view.model.output_folder()).exists()
        fields["run"].var.set("7")
        view.output_save.invoke()
        finish(root, view)
        assert "Saved in" in view.output_text.cget("text"), view.output_text.cget("text")
        assert view.parts["output"]["word"].cget("text") == "saved"
        assert list(tmp_path.rglob("sub-study_task-rest_run-7_*_provenance.json"))
        for widget in view.parts["output"]["body"].winfo_children():
            if widget.winfo_ismapped():  # "More options" is closed
                assert widget.winfo_reqwidth() <= widget.winfo_width()
        root.destroy()

        root, view, _api = steps_window()
        open_part(root, view, "output")
        buttons, rest = [], [view.parts["output"]["body"]]
        while rest:
            widget = rest.pop()
            rest += widget.winfo_children()
            if widget.winfo_class() == "TButton":
                buttons.append(widget.cget("text"))
        assert sorted(buttons) == ["Folder...", "Open saved", "Save", "\u25b8 More options"]
        view.toggle_results()
        view.model.open_output()
        view.refresh()
        finish(root, view)
        assert view.model.can_show(), view.output_text.cget("text")
        assert view.parts["preprocess"]["word"].cget("text") in ("done", "look at it")
        assert view.model.open_part == "four" and view.model.results_open
        root.destroy()

    @pytest.mark.skipif(not _display(), reason="no display")
    @pytest.mark.parametrize("scaling", [96.0 / 72.0, 2 * 96.0 / 72.0])
    def test_more_options_of_step_five(steps_window, tmp_path, scaling):  # noqa: F811
        """G4: nothing is cut at 100 and 200 %."""
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window(scaling)
        go(view.model, "preprocess")
        view.model.run_preprocess()
        finish(root, view)
        open_part(root, view, "output")
        body = view.parts["output"]["body"]
        assert view.output_more is None  # made when first opened
        view.output_more_button.invoke()
        finish(root, view)
        check, var = view.output_checks["average_4d"]
        assert check.winfo_ismapped() and not var.get()
        check.invoke()
        finish(root, view)
        assert view.model.output_also()["average_4d"]
        check_layout(view, body)
        root.destroy()


# -- the response of a saved GLM ----------------------------------------------------

def facts_of(model):
    """The rows of the response in the PDF of the shown result."""
    return dict(window_model_output._response_facts(model.glm_result().result))


def test_a_saved_glm_keeps_the_response_whose_preset_is_gone(bench, monkeypatch, tmp_path):  # noqa: F811
    """P4, P7 and case 8: name, parameters, source and state are in the json and come back, also
    when the preset was removed or another one has its name."""
    from brkraw_fmri import hrf

    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    model = bench.model
    preprocessed(bench, "task", slice_on=True)
    go(model, "glm")
    mouse = hrf.chosen("mouse")
    did(model, model.save_response, mouse, "ours", {}, model.key)
    did(model, model.run_glm)
    made_with, facts, fields = model.response_shown(), facts_of(model), model.glm_fields()
    assert facts["Response"] == "ours" and mouse.doi in facts["Source"]
    assert mouse.state in facts["Measured in"] and "peak 4.95 s" in facts["Parameters"]
    assert facts["Kernel"] == (
        "applied kernel: peak 3.5 s, width 3.8 s; paper prints 3.35 and 3.25 s")
    assert saved(model).startswith("Saved in"), model.output_line()
    (file,) = Path(model.output_folder()).rglob("*_provenance.json")
    step = json.loads(file.read_text())["steps"]["4_glm"]["settings"]
    assert step["response"] == made_with.record()
    assert step["response"]["Response"]["Parameters"] == mouse.spec.params
    did(model, model.remove_response)

    for change in (None, {"peak": "7"}):
        model = started_again(bench, monkeypatch)
        if change:
            did(model, model.save_response, mouse, "ours", change)
        assert opened(model).startswith("Opened from"), model.output_line()
        assert model.response_shown() == made_with and facts_of(model) == facts
        assert model.glm_fields() == fields
        assert model.glm_result().result.settings.response["params"]["peak"] == 4.95
        assert "ours" in dict(model.glm_options()["response"])


def test_the_step_of_a_fir_is_the_applied_one(bench, monkeypatch, tmp_path):  # noqa: F811
    """P4: the PDF says the TR for the step 0, which stays 0 in the save; so after opening it."""
    from brkraw_fmri import hrf

    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    model = bench.model
    preprocessed(bench, "task", slice_on=True)
    go(model, "glm")
    did(model, model.set_glm_field, "response", "fir")
    tr = model.session.value("tr")
    assert model.response_tr() == tr
    did(model, model.run_glm)
    result = model.glm_result().result
    text = "FIR, step %.4g s (one TR)" % tr
    assert result.tr == model.response_tr() == tr and facts_of(model)["Parameters"] == text
    fitted = result.model.record["modules"]["response"]
    assert {one["Parameters"]["step"] for one in fitted.values()} == {tr}
    assert result.record["response"] == hrf.chosen("fir").record()
    assert result.settings.response["params"]["step"] == 0.0
    assert saved(model).startswith("Saved in"), model.output_line()
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert facts_of(model)["Parameters"] == text


def places_of(value, path=()):
    """Every place below ``value`` with parameters of a response, {path: the key of them}, and what
    stands under the keys "response" and "own" without any, {path: value}."""
    places, bare = {}, {}
    key = [k for k in ("params", "Parameters") if isinstance(value, dict) and k in value]
    if key:
        return {path: key[0]}, {}
    for name, one in (value.items() if isinstance(value, dict)
                      else enumerate(value) if isinstance(value, list) else ()):
        for whole, part in zip((places, bare), places_of(one, path + (name,))):
            whole.update(part)
    if path and path[-1] in ("response", "own") and not places:
        bare[path] = value
    return places, bare


def at(top, path):
    for key in path:
        top = top[key]
    return top


#: Names of conditions that are keys by which a response is looked for, a row for each case.
NAMED = [tuple(sorted(keys)) for keys, _read in window_model_output._RESPONSES] + [
    ("response",), ("own",), ("conditions",)]


def renamed(value, new):
    """``value`` with the conditions under other names: {old: those it becomes}."""
    if isinstance(value, dict):
        return {name: renamed(one, new) for key, one in value.items()
                for name in new.get(key, [key])}
    if isinstance(value, list):
        return [name for one in value for name in (
            new[one] if isinstance(one, str) and one in new else [renamed(one, new)])]
    return value


def check_named(kept):
    """The saved GLM of the conditions "a" and "b" under each row of NAMED: it opens, and with a
    damaged response it is refused with the place and the field."""
    from brkraw_fmri import analysis

    def check(top):
        saved = SimpleNamespace(settings=top["settings"], names={"used": "used"},
                                step=SimpleNamespace(path=Path("glm")))
        window_model_output._check_responses(saved, top["result"])
        return analysis.TaskSettings.from_mapping(top["result"]["settings"])

    def refused(top, path, there, text):
        with pytest.raises(ValueError) as error:
            check(changed_at(top, path, there))
        assert text in error.value.args[0].full, text

    for names in NAMED:
        new = {"a": names[::2], "b": names[1::2] or names}
        base = {"settings": kept[0], "result": kept[1][2]["result"]}
        top = renamed(base, new)
        texts = copy.deepcopy(top)  # contrasts as expressions, under the names of the conditions
        texts["result"]["settings"]["contrasts"] = {name: name for name in names}
        check(texts)
        check(top)
        # found in the save as it was: among the new names are the keys places_of looks for
        # "Response" is the part of a preset record; a condition can be called so only after this
        places = {path: (key, old[-1] == "Response") for old, key in places_of(base)[0].items()
                  for path in itertools.product(*(new.get(part, [part]) for part in old))}
        for number, (path, (key, part)) in enumerate(sorted(places.items(), key=str)):
            entry = ".".join(path[:-1] if part else path)
            field, there = BROKEN[number % len(BROKEN)]
            refused(top, path, broken(at(top, path), field, there, name=key),
                    "%s: %s" % (entry, field))
            # a text under "name" would make a map of conditions look like one response
            refused(top, path, [] if path[-1] in ("name", "Name") else "spm", entry + ": ")


def changed_at(top, path, there):
    """A copy of ``top`` with ``there`` at ``path``, without it for GONE."""
    if not path:
        return there
    out = copy.copy(top)
    if there is GONE and len(path) == 1:
        del out[path[0]]
    else:
        out[path[0]] = changed_at(top[path[0]], path[1:], there)
    return out


@pytest.mark.parametrize("way", ["preset", "own", "conditions", "names"])
def test_a_saved_glm_whose_response_is_not_whole(bench, monkeypatch, tmp_path, way):  # noqa: F811
    """Case 6 for a saved GLM: wherever a response stands in it, a damaged one is not taken with the
    values of another, and the steps before are opened; one line in the Log names the file, the
    entry and the field. The same save
    without the damage opens, also when conditions are called as the keys that are looked for."""
    from dataclasses import replace

    from brkraw_fmri import hrf

    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    model, mouse, out = bench.model, hrf.chosen("mouse"), window_model_output
    a, b = ("response", "own") if way == "names" else ("a", "b")
    each = way in ("conditions", "names")
    read_events = paradigm.read_events
    with monkeypatch.context() as patch:
        patch.setattr(paradigm, "read_events", lambda *args: [
            dict(row, trial_type={"a": a, "b": b}[row["trial_type"]])
            for row in read_events(*args)])
        preprocessed(bench, "task", slice_on=True)
        go(model, "glm")
        if way == "own":
            did(model, model.save_response, mouse, "ours", {}, model.key)
        else:
            did(model, model.set_glm_field, "response", "mouse")
        if each:  # the window has one response for all, the settings can have one for each
            settings = FmriModel._glm_settings
            patch.setattr(FmriModel, "_glm_settings", lambda self, fields=None: replace(
                settings(self, fields), response={a: mouse.spec, b: hrf.chosen("rat").spec}))
        did(model, model.run_glm)
        if each:
            del model.glm_result().result.record["response"]
        assert saved(model).startswith("Saved in"), model.output_line()

    kept, damage, read = [], [], out._Saved.image

    def image(self, role):
        if role != "used":
            return read(self, role)
        if not damage:
            kept[:] = [copy.deepcopy(self.settings), read(self, role)]
            return copy.deepcopy(kept[1])
        ((path, value),) = damage  # what follows never changes what was read
        data, affine, facts = kept[1]
        wrong = changed_at({"settings": kept[0], "result": facts["result"]}, path, value)
        self.settings = wrong["settings"]
        return data, affine, dict(facts, result=wrong["result"])

    def opens():
        assert opened(model).startswith("Opened from"), model.output_line()
        response = model.glm_result().result.settings.response
        assert (response["conditions"][a] if each else response)["params"]["peak"] == 4.95

    monkeypatch.setattr(out._Saved, "image", image)
    model = started_again(bench, monkeypatch)
    opens()

    if way in ("preset", "conditions"):  # one response for all, and one for each
        check_named(kept)

    top = {"settings": kept[0], "result": kept[1][2]["result"]}
    places, bare = places_of(top)
    entries = {path: ".".join(path[:-1] if path[-1] == "Response" else path) for path in places}
    expected = {where + end for end in ([".conditions." + a, ".conditions." + b] if each else [""])
                for where in ("result.settings.response", "settings.analysis.response",
                              "result.record.settings.response",
                              "result.model.record.settings.response")}
    expected |= {where + "." + name for name in (a, b) for where in (
        "result.model.record.modules.response", "result.record.modules.task_model.response")}
    if not each:
        expected |= {"result.record.response", "settings.response"}
    if way == "own":
        expected |= {"settings.chosen.own", "settings.fields.own"}
    assert expected <= set(entries.values()), expected - set(entries.values())

    alone = {".".join(map(str, path)): value for path, value in bare.items()}
    if way == "names":  # counts, weights and curves of the conditions "response" and "own"
        alone = {name: value for name, value in alone.items() if name.startswith("settings.")
                 and not name.startswith("settings.analysis.contrasts.")}
    name = "ours" if way == "own" else "mouse"
    # these hold the name that was chosen in the window, and that there is no own response
    assert alone.pop("settings.chosen.response") == alone.pop("settings.fields.response") == name
    assert not [entry for entry, value in alone.items()
                if value is not None or not entry.endswith(".own")], alone

    wrong = []
    for path, key in places.items():
        wrong += [(path, broken(at(top, path), field, there, name=key),
                   "%s: %s" % (entries[path], field)) for field, there in BROKEN]
        wrong += [(path, there, entries[path] + ": ") for there in ({}, [], "spm")]
        if path[-1] != "own":  # None there: no own response
            wrong.append((path, None, entries[path] + ": "))
        if path[-1] == "response" and key == "params" and path[-2] != "conditions":
            # the settings would take their default
            wrong.append((path, GONE, entries[path] + ": "))
    assert len(wrong) > len(BROKEN) * len(expected)
    model = started_again(bench, monkeypatch)
    (found,) = out._find(model.output_folder(), *model._scan_is(), [])
    with monkeypatch.context() as patch:  # many are read: the steps before without their files
        patch.setattr(out, "_read_mask", lambda saved: None)
        patch.setattr(out, "_read_preprocessed", lambda *args: {"series": None})
        for path, there, text in wrong:
            damage[:] = [(path, there)]
            notes = []
            parts = out._read_saved(found, {}, "", threading.Event(), notes)
            assert "2_preprocess" in parts and "4_glm" not in parts, text
            (line,) = [one for one in notes if "4_glm" in one]
            assert "desc-used_mask.nii.gz, " + text in line
    line, logged = told(bench, model)  # the last of them in the window
    assert one_line(line) and "desc-used_mask.nii.gz, " + text in logged, (line, logged)
    assert model.can_show() and model.glm_result() is None and not bench.api.layers.items
    did(model, model.reset, "scan")
    del damage[:]
    opens()


def test_a_glm_saved_before_the_presets_opens_as_before(bench, monkeypatch, tmp_path):  # noqa: F811
    """Case 9: such a save has neither the record of the response nor the field of an own one."""
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    task(bench, with_mask)
    model = bench.model
    del model.glm_result().result.record["response"]
    model._vals()["glm"].pop("own", None)
    now = FmriModel.glm_fields
    with monkeypatch.context() as patch:
        patch.setattr(FmriModel, "glm_fields", lambda self: {
            k: v for k, v in now(self).items() if k != "own"})
        assert facts_of(model) == {"Response": "double-gamma"}
        assert saved(model).startswith("Saved in"), model.output_line()
        before = seen(bench)  # with "saved" at step 5, as an opened one has it
    (file,) = Path(model.output_folder()).rglob("*_provenance.json")
    assert '"own"' not in file.read_text() and "PaperPrints" not in file.read_text()

    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert facts_of(model) == {"Response": "double-gamma"}
    assert dict(model.glm_options()["response"])[model.glm_fields()["response"]] == "human (SPM)"
    with monkeypatch.context() as patch:
        patch.setattr(FmriModel, "glm_fields", lambda self: {
            k: v for k, v in now(self).items() if k != "own"})
        same(seen(bench), before)


def seen_glm(bench):  # noqa: F811
    model = bench.model
    return model.glm_fields(), model.glm_shown(), {
        v["name"]: bench.layer(v["name"])[0] for v in bench.api.layers.items.values()
        if v["name"].startswith("GLM")}


def test_the_choices_of_the_glm_are_saved_and_opened(bench, monkeypatch, tmp_path):  # noqa: F811
    """G2, C3, C5: one side, the averaged block, the new maps and the maps on the scan come back;
    the PDF and the files say them."""
    pytest.importorskip("matplotlib")
    model = bench.model
    preprocessed(bench, "task", with_mask, slice_on=True)
    go(model, "glm")
    for name, value in (("p", "0.01"), ("two_sided", False), ("averaged", True),
                        ("connectivity", 18), ("n_sim", "200")):
        did(model, model.set_glm_field, name, value)
    did(model, model.run_glm)
    assert model.glm_result() is not None, model.message4
    model.set_glm_view("keep", "")
    model.set_glm_view("compare", "b > rest")
    model.set_glm_view("map", "log10p")
    _line, drawn, func = glm_saved(model, tmp_path / "out", monkeypatch)
    before, more = seen_glm(bench), model.glm_result().result.more_maps
    table = model.glm_table()
    assert table and all(row["p_fwe"] is not None for row in table)
    assert len(before[1]) == 2
    for _report, pages in drawn.values():
        nothing_covered(pages)
        text = " ".join(" ".join(one for page in pages for one in words(page)).split())
        assert "one-sided: z above" in text and "two-sided" not in text
        assert "no test over the whole run" in text and "Maps on the scan" in text
        assert "18 neighbors" in text and "Simulations" in text and "p (FWE)" in text
    for end in ("contrast-aVsrest_desc-log10p_statmap.nii.gz", "desc-r2_statmap.nii.gz",
                "desc-residualsd_statmap.nii.gz"):
        (file,) = func.glob("*_" + end)
        assert np.isfinite(np.asarray(nib.load(str(file)).dataobj)).all()
    model = started_again(bench, monkeypatch)
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    now = seen_glm(bench)
    assert now[0] == before[0] and now[1] == before[1] and set(now[2]) == set(before[2])
    for name, layer in before[2].items():
        np.testing.assert_allclose(now[2][name], layer, rtol=1e-6, err_msg=name)
    settings = model.glm_result().result.settings
    assert settings.averaged and not settings.two_sided
    assert (settings.connectivity, settings.n_sim) == (18, 200)
    assert [row["p_fwe"] for row in model.glm_table()] == [row["p_fwe"] for row in table]
    again = model.glm_result().result.more_maps
    np.testing.assert_allclose(again["r2"], more["r2"], rtol=1e-6)
    np.testing.assert_allclose(again["log10p"]["a > rest"], more["log10p"]["a > rest"], rtol=1e-6)


@pytest.mark.parametrize("older", [False, True])
def test_the_choices_of_rest_are_saved_and_opened(bench, monkeypatch, older):  # noqa: F811
    """E1, E2, G2: the two choices are in the record, the report and the files, and come back; a
    save from before them opens with the mask and 27 neighbors."""
    model, fields = bench.model, FmriModel.rest_fields
    settings = analysis.RestSettings.as_dict
    bench.api.look_at(8)
    preprocessed(bench, "rest", with_mask, motion=False)
    go(model, "rest")
    judged(model, AFTER)
    with monkeypatch.context() as patch:
        if older:
            class Before(Older):
                new = {"restrict_to_mask": True, "reho_neighbors": 27}

            patch.setattr(FmriModel, "rest_fields", lambda self: Before(fields(self)))
            patch.setattr(analysis.RestSettings, "as_dict", lambda self: Before(settings(self)))
        else:
            did(model, model.set_rest_field, "restrict_to_mask", False)
            did(model, model.set_rest_field, "reho_neighbors", 7)
        did(model, model.run_rest)
        settle(model)
        assert model.rest_result() is not None, model.message4
        assert saved(model).startswith("Saved"), model.output_line()
    want = (True, 27) if older else (False, 7)
    note = "Step 4: Restrict to mask %s (%s); ReHo neighbors: %d." % (
        "on" if want[0] else "off", "brain mask" if want[0] else "voxels with signal", want[1])
    (func,) = Path(model.output_folder()).glob("sub-*/**/func")
    (after,) = func.glob("*_desc-qcafter_qc.json")
    assert [n for n in json.loads(after.read_text())["notes"] if n.startswith("Step 4: ")] == [note]
    (record,) = func.glob("*_provenance.json")
    assert ('"restrict_to_mask"' in record.read_text()) != older
    reho = model.rest_result().result.reho

    model = started_again(bench, monkeypatch)
    bench.api.look_at(8)
    assert opened(model).startswith("Opened from"), model.output_line()
    now = model.rest_result()
    assert (now.result.settings.restrict_to_mask, now.result.settings.reho_neighbors) == want
    chosen = model.rest_fields()
    assert (chosen["restrict_to_mask"], chosen["reho_neighbors"]) == want and now.masked == want[0]
    assert (model.session.value("restrict_to_mask"), model.session.value("reho_neighbors")) == want
    np.testing.assert_array_equal(now.result.reho, np.float32(reho))


def test_a_specificity_saved_before_the_ticks_opens_ticked(bench, monkeypatch):  # noqa: F811
    """C8: an earlier version computed it without a tick; what it saved opens as it was."""
    model, fields = bench.model, FmriModel.rest_fields
    bench.api.look_at(8)
    preprocessed(bench, "rest", with_mask, motion=False)
    go(model, "rest")
    for field, name in (("specificity", True), ("pair_a", "cortex_left"),
                        ("pair_b", "cortex_right"), ("against", "thalamus")):
        did(model, model.set_rest_field, field, name)
    did(model, model.run_rest)
    settle(model)
    shown = model.rest_specificity()
    assert shown["rows"]

    class Before(Older):
        new = {"seed_map": True, "region_matrix": True, "specificity": True}

    with monkeypatch.context() as patch:
        del model._vals()["rest"]["specificity"]
        patch.setattr(FmriModel, "rest_fields", lambda self: Before(fields(self)))
        assert saved(model).startswith("Saved"), model.output_line()

    model = started_again(bench, monkeypatch)
    bench.api.look_at(8)
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.rest_fields()["specificity"] and model.rest_specificity() == shown


def test_a_cut_event_keeps_its_listed_duration_in_the_averaged_block(bench, monkeypatch, tmp_path):  # noqa: F811
    """C2: of 8 s (6 s of them before the first kept volume), 4 and 10 s the block is 8 s, as in
    the earlier tab, also with the result that "Open saved" read."""
    pytest.importorskip("matplotlib")
    model = bench.model
    did(model, model.set_mode, "task")
    did(model, model.set_left_out, "4", model.key)
    rows = paradigm.read_events(str(bench.world.written["mouse"][5].events))
    start = 4 * float(model.session.value("tr"))
    later = [r for r in rows if r["trial_type"] == "a" and r["onset"] >= start + 10.0]
    events = [dict(later[0], onset=start - 6.0, duration=8.0), dict(later[0], duration=4.0),
              dict(later[1], duration=10.0)] + [r for r in rows if r["trial_type"] != "a"]
    did(model, model.set_events, events, model.key)
    with_mask(bench)
    go(model, "preprocess")
    did(model, model.set_field, "slice_on", True)
    did(model, model.run_preprocess)
    go(model, "glm")
    for name, value in (("response", "boxcar"), ("averaged", True)):
        did(model, model.set_glm_field, name, value)
    did(model, model.run_glm)

    def blocks():
        result = model.glm_result().result
        (cut,) = [r for r in result.model.events if "listed_duration" in r]
        assert cut["listed_duration"] == 8.0 and cut["duration"] == pytest.approx(2.0)
        curve = analysis.fit_curve(result, result.mask)
        for found in (result.record["modules"]["averaged"]["blocks"], curve.record["blocks"]):
            assert {b["condition"]: b["duration_s"] for b in found}["a"] == 8.0

    assert model.glm_result() is not None, model.message4
    blocks()
    glm_saved(model, tmp_path / "out", monkeypatch)
    model = started_again(bench, monkeypatch)
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    blocks()


@pytest.mark.parametrize("what", ["r2", "residual_sd", "log10p", "z"])
def test_the_new_maps_in_the_pdf(ready, monkeypatch, tmp_path, what):  # noqa: F811
    pytest.importorskip("matplotlib")
    model, _api = ready()
    run_glm(model)
    assert model.set_glm_view("map", what) == ""
    _line, drawn, _func = glm_saved(model, tmp_path / "out", monkeypatch)
    for report, pages in drawn.values():
        nothing_covered(pages)
        assert report.unit in " ".join(words(pages[1]))
        assert report.colors == window_model_analysis.map_look(what)[0]
        assert report.whole == (what in ("r2", "residual_sd"))
        assert "%d of %d voxels" % (report.voxels, model.glm_result().voxels) in " ".join(
            words(pages[0]))


class Older(dict):
    """Fields or settings as an older version had them; the code of now still finds the others."""

    new = {"two_sided": True, "averaged": False, "beside": [], "off": False, "connectivity": 26}

    def __init__(self, given):
        super().__init__({k: v for k, v in given.items() if k not in self.new})

    def __missing__(self, name):
        return self.new[name]


class OlderFields(Older):
    """The fields of an older version: the number of simulations was not one of them."""

    new = dict(Older.new, n_sim=1000)


def test_a_glm_saved_before_the_new_choices_opens_as_it_was(bench, monkeypatch, tmp_path):  # noqa: F811
    """G2: such a save has none of the fields, settings and maps: both sides, the whole run."""
    from brkraw_fmri.session import Session

    model, fields = bench.model, FmriModel.glm_fields
    settings, change = analysis.TaskSettings.as_dict, Session.change
    preprocessed(bench, "task", with_mask, slice_on=True)
    go(model, "glm")
    did(model, model.set_glm_field, "p", "0.01")
    with monkeypatch.context() as patch:
        patch.setattr(FmriModel, "glm_fields", lambda self: OlderFields(fields(self)))
        patch.setattr(analysis.TaskSettings, "as_dict", lambda self: Older(settings(self)))
        patch.setattr(Session, "change", lambda self, what, *args, **more: {}
                      if what in OlderFields.new else change(self, what, *args, **more))
        did(model, model.run_glm)
        assert model.glm_result() is not None, model.message4
        result = model.glm_result().result
        p, log10p = result.maps["a > rest"]["p"], result.more_maps["log10p"]["a > rest"]
        result.more_maps.clear()
        for found in result.clusters.values():  # such a table has no p (FWE)
            for row in found["table"]:
                row.pop("p_fwe", None)
        assert saved(model).startswith("Saved in"), model.output_line()
    (file,) = Path(model.output_folder()).rglob("*_provenance.json")
    assert not [name for name in Older.new if '"%s"' % name in file.read_text()]
    assert len(list(Path(model.output_folder()).rglob("*_statmap.nii.gz"))) % 5 == 0

    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    now = model.glm_result().result
    assert now.settings.two_sided is True and now.settings.averaged is False
    assert {name: model.glm_fields()[name] for name in OlderFields.new} == OlderFields.new
    assert all(row["p_fwe"] is None for row in model.glm_table())
    assert set(now.more_maps) == {"log10p"}  # it follows from t; the others need the fit
    np.testing.assert_allclose(now.more_maps["log10p"]["a > rest"], log10p, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(now.maps["a > rest"]["p"], np.float32(p))
    model.set_glm_view("map", "r2")
    assert "R2: not in this save, run the GLM again" in model.glm_lines()


@pytest.mark.parametrize("source", ["niseg", "file"])
def test_an_edited_mask_is_saved_and_opened(bench, monkeypatch, tmp_path, source):  # noqa: F811
    """Case 10 of mask-edit-reqs.md."""
    def step_one(bench):  # noqa: F811
        with_mask(bench)
        model = bench.model
        if source == "file":
            master = model._loaded.master
            nib.save(nib.Nifti1Image(master.mask.astype(np.uint8), master.affine),
                     str(tmp_path / "mine.nii.gz"))
            assert model.reset("mask") == ""
            did(model, model.make_mask, "file", str(tmp_path / "mine.nii.gz"))
        model.edit_mask()
        (layer,) = [v for v in bench.api.layers.list_layers()
                    if v.name == window_model.EDIT_LAYER]
        data = bench.api.layers.items[layer.id]["data"]
        data[tuple(np.argwhere(data == 0)[:10].T)] = 1
        data[tuple(np.argwhere(data == 1)[-4:].T)] = 0
        assert model.use_mask(), model.message1
        go(model, "atlas")
        did(model, model.choose_atlas, "none")

    preprocessed(bench, "rest", step_one)
    model = bench.model
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        did(model, model.continue_step, "preprocess")
    before = model._loaded.master
    assert before.niseg["edited"] is True and before.source.endswith(", edited")
    assert (before.niseg["voxels_added"], before.niseg["voxels_removed"]) == (10, 4)
    assert ("model" in before.niseg) == (source == "niseg")
    held = model._loaded.steps.get(model.key, "mask")["result"]
    assert saved(model).startswith("Saved"), model.output_line()
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    now = model._loaded.master
    np.testing.assert_array_equal(now.mask, before.mask)
    assert (now.id, now.source, now.niseg, now.anat) == (before.id, before.source, before.niseg,
                                                         before.anat)
    assert model.mask_text() == before.source
    assert model._loaded.steps.get(model.key, "mask")["result"] == held


if tk is not None:
    def test_closing_with_a_painted_mask_asks(closing, bench):  # noqa: F811
        """Case 11 of mask-edit-reqs.md: the window, the program and the study."""
        model, view = closing.model, closing.view
        did(model, model.make_mask, "niseg:unet/r1")
        first = model._loaded.master
        view._on_edit_mask()
        data = bench.api.layers.items[model.hand["layer"]]["data"]
        data[tuple(np.argwhere(data == 0)[:10].T)] = 1
        painted, asked, answers = data > 0, [], []
        view._ask_edit = lambda lost: asked.append(lost) or answers.pop()
        for close in (closing.main, closing.quit, closing.own, closing.study):
            answers.append("stay")
            assert closing.asked(close, ANSWERS["button"]) is None and not answers
            assert closing.closed == [] and not view.closed and model.mask_edit
            assert np.array_equal(model.hand["voxels"], painted)
            closing.windows.set_data_open(True)
        assert len(asked) == 4 and model._loaded.master is first
        answers.append("use")  # then the edited mask is a result that is not saved
        assert closing.asked(closing.main, ANSWERS["button"])
        assert np.array_equal(model._loaded.master.mask, painted) and closing.closed == []
        view._on_edit_mask()
        data = bench.api.layers.items[model.hand["layer"]]["data"]
        data[:] = 1
        answers.append("discard")
        assert closing.asked(closing.main, lambda box: box.close.invoke())
        assert closing.closed == [False] and np.array_equal(model._loaded.master.mask, painted)


# -- the button "Open saved" (open-saved-button-reqs.md) ------------------------------

if tk is not None:
    def step_five(root, view):
        """Its part is open, also when another one was opened by what came before."""
        if view.model.open_part != "output":
            open_part(root, view, "output")
        view.refresh()

    def save_by_button(root, view, folder):
        """The GLM is computed and saved in ``folder`` as a user does it."""
        model = view.model
        view.mode_buttons[0].invoke()
        assert set_events_of(model, "1") == ""
        for step, run in (("preprocess", model.run_preprocess), ("glm", model.run_glm)):
            go(model, step)
            run()
            finish(root, view)
        assert model.glm_result() is not None, (model.message2, model.message4)
        step_five(root, view)
        view.output_fields["folder"].var.set(str(folder))
        view.output_save.invoke()
        finish(root, view)
        assert "Saved in" in view.output_text.cget("text"), view.output_text.cget("text")

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_button_opens_a_save(steps_window, monkeypatch, tmp_path):  # noqa: F811
        """U1, U2, U4, U6: in a fresh window with only a scan; nothing is computed."""
        (tmp_path / "study").mkdir()
        folder = tmp_path / "out"
        root, view, _api = steps_window()
        save_by_button(root, view, folder)
        maps = view.model.glm_result().result.maps
        root.destroy()
        (record,) = folder.rglob("*_provenance.json")
        when = datetime.fromisoformat(json.loads(record.read_text())["time"])
        shutil.rmtree(window_model._cache_root())

        root, view, _api = steps_window()

        def computes(*args, **kwargs):
            raise AssertionError("it computes")

        for where, name in ((steps, "preprocess_files"), (analysis, "run_task")):
            monkeypatch.setattr(where, name, computes)
        open_part(root, view, "output")
        model, need = view.model, view.output_need
        assert view.output_save.instate(["disabled"]) and view.output_open.instate(["!disabled"])
        assert need.winfo_ismapped() and need.cget("text") == "Save requires: result of a step"
        assert view.output_open.tooltip_text == ""
        assert not model.can_show() and not model.results_open
        view.output_fields["folder"].var.set(str(folder))  # typed, taken by the click
        view.output_open.invoke()
        finish(root, view)
        assert model.can_show() and model.glm_result() is not None, view._output_said
        now = model.glm_result().result.maps
        assert set(now) == set(maps)
        for name in maps:
            np.testing.assert_array_equal(now[name]["z"], np.float32(maps[name]["z"]))
        for part, step in (("scan", "scan"), ("preprocess", "preprocess"), ("four", "glm")):
            assert model._loaded.steps.status(model.key, step) == LOCKED
            assert view.parts[part]["reset"].winfo_ismapped()
        assert model.results_open and view.panel.winfo_ismapped()
        assert view.results_title.cget("text") == "Results: scan 12, GLM"
        end = time.monotonic() + 20
        while view.curves_canvas is None:  # the curves of the crosshair, from the saved result
            assert time.monotonic() < end, view.curves_text.cget("text")
            root.update()
            time.sleep(0.01)
        step_five(root, view)
        assert "Opened from" in view._output_said
        assert when.strftime("It was saved %Y-%m-%d %H:%M.") in view.output_text.cget("text")
        assert view.parts["output"]["word"].cget("text") == "saved"
        assert view.output_open.instate(["disabled"])  # U3: the scan is locked now
        assert view.output_open.tooltip_text == 'Requires: "Reset..." of Scan'

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_open_saved_says_what_to_do(steps_window, monkeypatch, tmp_path):  # noqa: F811
        """U3: no folder, a locked scan, no scan, and while something runs."""
        study = tmp_path / ("s" * 250)  # too long for the name of a folder beside it
        study.mkdir()
        (study / "derivatives").write_text("")  # and none can be made inside: none is proposed
        root, view, _api = steps_window(folder=study.name)
        model = view.model
        open_part(root, view, "output")
        assert model.output_folder() == ""
        view.output_open.invoke()
        finish(root, view)
        assert "Not opened: choose a folder." in view.output_text.cget("text")
        assert not model.busy and not model.results_open
        view.output_fields["folder"].var.set(str(tmp_path / "empty"))
        view.output_open.invoke()
        finish(root, view)
        assert "Not opened: there are no saved results in" in view._output_said
        go(model, "preprocess")
        step_five(root, view)
        assert view.output_open.instate(["disabled"])
        assert view.output_need.cget("text") == (
            'Save requires: result of a step\nOpen saved requires: "Reset..." of Scan')
        assert model.reset("scan") == ""
        step_five(root, view)
        assert view.output_open.instate(["!disabled"])
        with monkeypatch.context() as patch:
            patch.setattr(FmriModel, "key", None)
            view._refresh_output()
            assert view.output_open.instate(["disabled"])
            assert view.output_need.cget("text") == "Requires: scan"  # of both buttons

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_open_saved_runs_beside_the_window(steps_window, monkeypatch, tmp_path):  # noqa: F811
        """U3, U4: the window goes on while it reads; Cancel opens nothing."""
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window()
        model, release, read = view.model, threading.Event(), window_model_output._find
        save_by_button(root, view, tmp_path / "out")
        assert model.reset("scan") == ""
        finish(root, view)
        step_five(root, view)

        def slow(*args):
            assert threading.current_thread() is not threading.main_thread()
            release.wait(20)
            return read(*args)

        monkeypatch.setattr(window_model_output, "_find", slow)
        view.output_open.invoke()
        root.update()
        assert view.progress_row.winfo_ismapped()
        assert view.status.cget("text") == "Opening the saved results..."
        for button in (view.output_open, view.output_save):
            assert button.instate(["disabled"])
        assert view.output_open.tooltip_text == "Requires: end of the running work"
        view.cancel_button.invoke()
        root.update()
        assert "Canceled: nothing was opened." in view.output_text.cget("text")
        assert not view.progress_row.winfo_ismapped() and view.output_open.instate(["!disabled"])
        release.set()
        finish(root, view)
        assert model.glm_result() is None
        view.output_open.invoke()
        finish(root, view)
        assert model.glm_result() is not None, view._output_said

    @pytest.mark.skipif(not _display(), reason="no display")
    @pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
    def test_both_buttons_are_whole(steps_window, scaling):  # noqa: F811
        """U5: in the narrowest window; 96 / 72 is 100 %."""
        root, view, _api = steps_window(scaling)
        narrowest = root.winfo_reqwidth()
        open_part(root, view, "output")
        root.geometry("%dx%d" % (narrowest, 700))
        finish(root, view)
        assert root.winfo_width() == narrowest and root.winfo_reqwidth() <= narrowest
        check_layout(view, view.parts["output"]["body"])
        view.output_more_button.invoke()  # the extra files of the save
        finish(root, view)
        assert root.winfo_width() == narrowest and root.winfo_reqwidth() <= narrowest
        check_layout(view, view.parts["output"]["body"])
        for check, _var in view.output_checks.values():
            assert check.winfo_ismapped() and check.winfo_width() >= check.winfo_reqwidth()
            check.invoke()
        assert set(view.model.output_also().values()) == {True}
        save, other = view.output_save, view.output_open
        assert save.winfo_ismapped() and other.winfo_ismapped()
        assert save.winfo_rooty() == other.winfo_rooty()
        assert save.winfo_rootx() + save.winfo_width() <= other.winfo_rootx()
        assert other.winfo_rootx() + other.winfo_width() <= view.canvas.winfo_rootx() + (
            view.canvas.winfo_width())

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_average_condition_in_a_fresh_window(data, steps_window, tmp_path):  # noqa: F811
        """The viewer choice comes back even when step 5 did not write the optional images."""
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window()
        view.mode_buttons[0].invoke()
        prepare(view.model)
        run_glm(view.model)
        if view.model.open_part != "four":
            open_part(root, view, "four")
        view.glm_more_button.invoke()
        finish(root, view)
        pick(view.average_choice, "b")
        finish(root, view)
        step_five(root, view)
        view.output_save.invoke()
        finish(root, view)
        assert "Saved in" in view._output_said, view._output_said
        root.destroy()

        root, view, _api = steps_window()
        step_five(root, view)
        view.output_open.invoke()
        finish(root, view)
        assert view.model.glm_result() is not None, view._output_said
        view.glm_more_button.invoke()
        finish(root, view)
        assert view.average_choice.box.winfo_ismapped()
        assert view.average_choice.box.get() == "b"


def test_changing_the_average_condition_needs_only_a_new_save(bench, monkeypatch):  # noqa: F811
    """G5: the report and record change even without the optional images."""
    task(bench)
    model = bench.model
    fit = model.glm_result()
    state = model.session.state("glm")
    assert saved(model).startswith("Saved in"), model.output_line()
    assert word(model) == "saved"

    def no_fit(*args, **kwargs):
        pytest.fail("Changing the average condition ran the GLM again")

    monkeypatch.setattr(analysis, "run_task", no_fit)
    for condition, expected in (("b", "run again"), ("a", "saved")):
        did(model, model.set_glm_view, "average_condition", condition)
        assert word(model) == expected
        assert model.glm_result() is fit and model.session.state("glm") == state


def test_the_average_images_are_saved_and_opened(bench, monkeypatch, tmp_path):  # noqa: F811
    """B3: chosen in step 5 both are written, named in record and report; Open saved brings the
    choice back. Without the choice nothing of it is there."""
    task(bench, with_mask)
    model = bench.model
    assert saved(model).startswith("Saved in"), model.output_line()
    plain = Path(model.output_folder())
    assert not list(plain.rglob("*eventAverage*"))
    assert not any('"also"' in file.read_text() for file in plain.rglob("*.json"))

    did(model, model.set_glm_view, "average_condition", "b")
    did(model, model.set_output_also, "average_4d", True)
    assert model.set_output_folder(str(tmp_path / "with")) == ""
    facts = []
    with monkeypatch.context() as patch:
        patch.setattr(quality_pdf, "missing", lambda: "")
        patch.setattr(quality_pdf, "write_glm", lambda report, *args: facts.append(
            dict(report.facts)) or b"%PDF")
        line = saved(model)
    assert line.startswith("Saved in") and "Not written" not in line, line
    assert facts and all(f["Files chosen in step 5"] == "Event average as 4D images"
                         for f in facts)
    assert all(f["Average of (viewer)"] == "b" for f in facts)
    (record,) = (tmp_path / "with").rglob("*_provenance.json")
    settings = json.loads(record.read_text())["steps"]["4_glm"]["settings"]
    assert settings["fields"]["average_condition"] == "b"
    assert settings["chosen"]["average_condition"] == "b"
    result = model.glm_result().result
    voxel = tuple(int(v) for v in np.argwhere(result.mask)[result.mask.sum() // 2])
    curve = window_model_analysis.place_curves(result, voxel)["around"]
    conditions = sorted(curve.conditions)
    for kind, desc in (("mean", "eventAverage"), ("sem", "eventAverageSem")):
        files = sorted((tmp_path / "with").rglob("*_desc-%s_statmap.nii.gz" % desc))
        assert len(files) == len(conditions)
        for file in files:
            side = json.loads(Path(str(file)[:-len(".nii.gz")] + ".json").read_text())
            image = nib.load(str(file))
            assert image.header.get_zooms()[3] == pytest.approx(result.tr)
            assert side["TimesFromEvent"] == [float(t) for t in curve.time]
            np.testing.assert_allclose(image.dataobj[voxel],
                                       curve.conditions[side["Condition"]][kind],
                                       rtol=1e-5, atol=1e-5)
    assert any('"average_4d"' in file.read_text()
               for file in (tmp_path / "with").rglob("*.json"))

    model = started_again(bench, monkeypatch)
    assert model.set_output_folder(str(tmp_path / "with")) == ""
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.output_also()["average_4d"]
    assert model.glm_fields()["average_condition"] == "b"
    assert word(model) == "saved"
    did(model, model.set_glm_view, "average_condition", "a")
    assert word(model) == "run again"
    did(model, model.set_glm_view, "average_condition", "b")
    assert word(model) == "saved"


@pytest.mark.parametrize("condition", [None, "gone"])
def test_open_saved_uses_the_first_average_condition(
        bench, monkeypatch, condition, tmp_path):  # noqa: F811
    """An older save has no choice. A saved condition may no longer be available."""
    plan_of = window_model_output.StepOutput._plan_of

    def plan(*args):
        out = plan_of(*args)
        settings = out["4_glm"][0]
        for key in ("fields", "chosen"):
            if condition is None:
                settings[key].pop("average_condition", None)
            else:
                settings[key]["average_condition"] = condition
        return out

    task(bench)
    with monkeypatch.context() as patch:
        patch.setattr(window_model_output.StepOutput, "_plan_of", plan)
        assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    assert opened(model).startswith("Opened from"), model.output_line()
    stored = model.glm_fields()["average_condition"]
    assert stored == (condition or "")
    assert word(model) == "saved"
    assert model.session.step("output")["settings"]["average_condition"] == "a"
    did(model, model.show_average, stored)
    assert bench.api.derived_name == "Event average, a", model.message4
    model.close_average()

    assert model.set_output_folder(str(tmp_path / "again")) == ""
    facts = []
    monkeypatch.setattr(quality_pdf, "missing", lambda: "")
    monkeypatch.setattr(quality_pdf, "write_glm", lambda report, *args: facts.append(
        dict(report.facts)) or b"%PDF")
    assert saved(model).startswith("Saved"), model.output_line()
    (record,) = (tmp_path / "again").rglob("*_provenance.json")
    settings = json.loads(record.read_text())["steps"]["4_glm"]["settings"]
    assert settings["fields"]["average_condition"] == "a"
    assert settings["chosen"].get("average_condition") == (None if condition is None else "a")
    assert facts and all(f["Average of (viewer)"] == "a" for f in facts)
    assert model.glm_fields()["average_condition"] == stored


def test_the_choices_of_steps_one_and_two_come_back(bench, monkeypatch):  # noqa: F811
    """G2 of A1, A3 and A4: the label of the mask, the device and Normalize."""
    from brkraw_fmri.window_model_rest import shown_series

    def labeled(bench):  # noqa: F811
        model = bench.model
        go(model, "mask")
        did(model, model.set_anatomy, "scan:3:1")
        did(model, model.make_mask, "niseg:unet/r1")
        data, affine = model._loaded.master.mask.astype(np.int32) * 7, model._loaded.master.affine
        go(model, "mask")
        model._loaded.niseg_device = "gpu"
        monkeypatch.setattr(model, "_read_layer", lambda key, lid: (
            SimpleNamespace(name="drawn"), data, affine))
        monkeypatch.setattr(bench.api.layers, "label_table", lambda lid: {7: {"name": "brain"}},
                            raising=False)
        did(model, model.make_mask, "label:7:layer-1")
        go(model, "atlas")
        did(model, model.choose_atlas, "none")

    preprocessed(bench, "task", labeled, slice_on=True, normalize="percent")
    model = bench.model
    go(model, "glm")
    did(model, model.run_glm)
    label, facts = dict(model._loaded.master.label), model._choice_facts(model.key)
    assert [name for name, _ in facts] == ["Mask label", "niseg for the mask", "Normalize"]
    shown = shown_series(model.session.step("preprocess")["files"][0]).copy()
    assert saved(model).startswith("Saved"), model.output_line()
    (found,) = Path(model.output_folder()).rglob("*desc-normalized_bold.nii.gz")
    assert dict(facts)["niseg for the mask"] == (
        "not used (chosen: gpu; model of the settings: none)")
    model = started_again(bench, monkeypatch)
    monkeypatch.setattr(window_model, "_niseg_settings",
                        lambda: {"model": "another", "device": "cpu"})
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model._loaded.master.label == label and model._loaded.niseg_device == "gpu"
    assert model.fields()["normalize"] == "percent" and model._choice_facts(model.key) == facts
    np.testing.assert_allclose(shown_series(model.session.step("preprocess")["files"][0]), shown,
                               atol=0.01 * np.abs(shown).max())


def test_the_way_of_the_events_comes_back_with_open_saved(bench, monkeypatch):  # noqa: F811
    """B1 and G2: in the record of the save."""
    task(bench)
    did(bench.model, bench.model.set_event_marks, "run", "lines")
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    assert model.event_marks() == {"average": "bands", "run": "none"}
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.event_marks() == {"average": "bands", "run": "lines"}


def test_a_save_from_before_the_way_of_the_events_opens_with_the_defaults(
        bench, monkeypatch):  # noqa: F811
    """G2: nothing of the choice in the record: as it was fixed then."""
    now = window_model_output.StepOutput._plan_of

    def before(*args):
        plan = now(*args)
        plan["4_glm"][0].pop("marks")
        return plan

    monkeypatch.setattr(window_model_output.StepOutput, "_plan_of", before)
    task(bench)
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    did(model, model.set_event_marks, "run", "bands")
    assert opened(model).startswith("Opened from"), model.output_line()
    assert model.event_marks() == {"average": "bands", "run": "none"}


def test_a_condition_with_one_event_has_no_sem_and_says_so(bench):  # noqa: F811
    """B3: the line after saving and the record name it; the sidecar and the help say what the
    mean of such an image over a region is not."""
    conditions = []

    def one_event(bench):  # noqa: F811
        model = bench.model
        rows = model.events()
        first = sorted({r["trial_type"] for r in rows})[0]
        conditions.append(first)
        rows = ([r for r in rows if r["trial_type"] == first][1:2]  # one with a whole window
                + [r for r in rows if r["trial_type"] != first])
        did(model, model.set_events, rows, model.key)

    preprocessed(bench, "task", one_event, slice_on=True)
    model = bench.model
    go(model, "glm")
    did(model, model.run_glm)
    did(model, model.set_output_also, "average_4d", True)
    line = saved(model)
    name, = conditions
    assert "No SEM of the event average of %s: one event was used." % name in line, line
    folder = Path(model.output_folder())
    records = [f.read_text() for f in folder.rglob("*.json") if '"no_sem"' in f.read_text()]
    assert records, "nothing in the record says that there is no SEM"
    sems = [json.loads(Path(str(f)[:-len(".nii.gz")] + ".json").read_text())["Condition"]
            for f in folder.rglob("*_desc-eventAverageSem_statmap.nii.gz")]
    assert sems and name not in sems
    for file in folder.rglob("*_desc-eventAverage_statmap.json"):
        assert "not the curve of the region" in json.loads(file.read_text())["Description"]
    (tip,) = [tip for key, _text, tip in window_model_output.ALSO if key == "average_4d"]
    tip = " ".join(tip.split())
    assert "voxel by voxel" in tip and "can differ" in tip
    assert "percent change of the region's mean series" in tip


# -- a new folder in step 5 (fmri-new-folder-reqs.md) ---------------------------------

def test_where_the_folder_window_starts(monkeypatch, tmp_path):
    """N2"""
    study, home = tmp_path / "study", tmp_path / "home"
    (tmp_path / "out").mkdir()
    study.mkdir()
    home.mkdir()
    (tmp_path / "study.zip").write_text("")
    monkeypatch.setenv("HOME", str(home))
    start = window_model_output.start_folder
    assert start(str(tmp_path / "out"), str(study)) == str(tmp_path / "out")
    assert start(str(tmp_path / "out" / "a" / "b"), str(study)) == str(tmp_path / "out")
    assert start("", str(study)) == str(study)
    assert start("relative", str(study)) == str(study)
    assert start("", str(tmp_path / "study.zip")) == str(tmp_path)
    assert start("", "") == str(home)


def test_the_list_of_the_folder_window(tmp_path):
    """N2, N3"""
    for name in ("b", "A", ".hidden"):
        (tmp_path / name).mkdir()
    (tmp_path / "file").write_text("")
    assert window_model_output.sub_folders(str(tmp_path)) == (["A", "b"], "")
    assert ".hidden" in window_model_output.sub_folders(str(tmp_path), ".hidden")[0]
    names, why = window_model_output.sub_folders(str(tmp_path / "none"))
    assert names == [] and why.startswith("This folder cannot be read")


@pytest.mark.parametrize("name, why", [
    ("", "Type a name"), ("  ", "Type a name"), ("a/b", "path separator"), (".", "cannot be named"),
    ("..", "cannot be named"), ("there", "exists already"), ("file", "exists already"),
    ("x" * 300, "cannot be made here")])
def test_a_folder_that_is_not_made(tmp_path, name, why):
    """N4"""
    (tmp_path / "there").mkdir()
    (tmp_path / "file").write_text("kept")
    path, said = window_model_output.make_folder(str(tmp_path), name)
    assert path == "" and why in said and "\n" not in said
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file", "there"]
    assert (tmp_path / "file").read_text() == "kept"


def test_a_place_that_cannot_be_written(tmp_path):
    """N4"""
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o500)
    try:
        if os.access(str(closed), os.W_OK):
            pytest.skip("this user writes everywhere")
        path, said = window_model_output.make_folder(str(closed), "new")
        assert path == "" and said.startswith("The folder cannot be made here")
    finally:
        closed.chmod(0o700)


if tk is not None:
    def key(widget, sequence):
        widget.focus_force()
        widget.update()
        widget.event_generate(sequence)
        widget.update()

    def folder_window(view):
        view.output_folder.invoke()
        return view.folder_window

    def new_folder(shown, name):
        shown.new.invoke()
        shown.name.insert(0, name)
        shown.create_button.invoke()

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_a_save_in_a_new_folder_from_an_empty_field(steps_window, monkeypatch,  # noqa: F811
                                                        tmp_path):
        """N1, N2, N3, N7"""
        real = output.study_root

        def none_proposed(source, override=None):
            if override is None:
                raise output.OutputError("none is proposed")
            return real(source, override=override)

        monkeypatch.setattr(output, "study_root", none_proposed)
        study = tmp_path / "study"
        study.mkdir()
        root, view, _api = steps_window()
        go(view.model, "preprocess")
        view.model.run_preprocess()
        finish(root, view)
        go(view.model, "rest")
        open_part(root, view, "output")
        field = view.output_fields["folder"]
        assert field.var.get() == "" and view.output_save.instate(["disabled"])
        shown = folder_window(view)
        assert shown.folder == str(study) == shown.path.get()
        shown.up.invoke()
        assert shown.folder == str(tmp_path) and shown.chosen() == str(tmp_path)
        shown.list.selection_set(shown.names.index("study"))
        key(shown.list, "<Return>")
        assert shown.folder == str(study)
        new_folder(shown, "results")
        assert (study / "results").is_dir()
        assert shown.chosen() == str(study / "results")
        assert shown.list.get(shown.list.curselection()[0]) == "results"
        assert "results" in shown.chosen_line.cget("text")
        assert shown.new.winfo_manager() and not shown.naming.winfo_manager()
        shown.choose_button.invoke()
        finish(root, view)
        assert not shown.box.winfo_exists()
        assert field.var.get() == str(study / "results") == view.model.output_folder()
        assert view.output_save.instate(["!disabled"])
        view.output_save.invoke()
        finish(root, view)
        assert "Saved in" in view.output_text.cget("text"), view.output_text.cget("text")
        assert list((study / "results").rglob("*_provenance.json"))

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_folder_window(steps_window, tmp_path):  # noqa: F811
        """N2, N4, N5, N6"""
        (tmp_path / "study").mkdir()
        out = tmp_path / "out"
        (out / "there").mkdir(parents=True)
        root, view, _api = steps_window()
        open_part(root, view, "output")
        field = view.output_fields["folder"]
        field.var.set(str(out / "not yet"))  # typed, as before
        field.commit()
        assert not field.error and view.model.output_folder() == str(out / "not yet")

        shown = folder_window(view)
        assert shown.folder == str(out) and shown.names == ["there"]
        for name, why in (("", "Type a name"), ("a/b", "path separator"), ("..", "named"),
                          ("there", "exists already")):
            new_folder(shown, name)
            assert why in shown.message.cget("text"), name
            assert shown.name.get() == name and shown.naming.winfo_manager()
            shown.name_cancel.invoke()
        shown.new.invoke()
        shown.name.insert(0, "made")
        key(shown.name, "<Return>")
        assert (out / "made").is_dir() and shown.chosen() == str(out / "made")
        shown.path.delete(0, "end")
        shown.path.insert(0, str(out / "nowhere"))
        key(shown.path, "<Return>")
        assert shown.folder == str(out) and "no folder" in shown.message.cget("text")
        shown.path.delete(0, "end")
        shown.path.insert(0, "there")
        key(shown.path, "<Return>")
        assert shown.folder == str(out / "there") == shown.chosen()

        for leave in (lambda s: s.cancel_button.invoke(), lambda s: key(s.list, "<Escape>"),
                      lambda s: s.box.tk.call(s.box.protocol("WM_DELETE_WINDOW"))):
            if not shown.box.winfo_exists():
                shown = folder_window(view)
            leave(shown)
            finish(root, view)
            assert not shown.box.winfo_exists()
            assert field.var.get() == str(out / "not yet") == view.model.output_folder()
        assert (out / "made").is_dir()

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_folder_window_is_small(steps_window, tmp_path):  # noqa: F811
        """N8"""
        (tmp_path / "study" / ("a long name of a folder " * 8).strip()).mkdir(parents=True)
        root, view, _api = steps_window()
        open_part(root, view, "output")
        shown = folder_window(view)
        box = shown.box
        box.update_idletasks()
        assert int(shown.list.cget("height")) == 8 and int(shown.path.cget("width")) == 40
        assert not shown.message.winfo_manager() and not shown.naming.winfo_manager()
        row = shown.choose_button.grid_info()
        assert shown.new.grid_info()["in"] == row["in"]
        assert shown.new.grid_info()["row"] == row["row"] == shown.cancel_button.grid_info()["row"]
        assert int(shown.new.grid_info()["column"]) < int(row["column"])
        # less than the former window: 12 rows of the list and a row of its own for "New folder..."
        former = (shown.path.winfo_reqheight() + shown.list.winfo_reqheight() * 12 // 8
                  + 2 * shown.choose_button.winfo_reqheight())
        assert box.winfo_reqheight() < former

        width = box.winfo_reqwidth()
        shown.list.selection_set(0)
        shown._say_chosen()
        box.update_idletasks()
        assert box.winfo_reqwidth() == width  # a long path
        shown.new.invoke()
        box.update_idletasks()
        assert shown.naming.grid_info()["row"] == 2 and box.winfo_reqwidth() == width
        assert shown.name.grid_info()["row"] == shown.create_button.grid_info()["row"] \
            == shown.name_cancel.grid_info()["row"]
        shown.name.insert(0, "a/b")
        shown.create_button.invoke()
        box.update_idletasks()
        assert shown.message.winfo_manager() and box.winfo_reqwidth() == width
        shown.name_cancel.invoke()

        box.update()
        rows = shown.list.winfo_height()
        box.geometry("%dx%d" % (box.winfo_width() + 100, box.winfo_height() + 200))
        box.update()
        assert shown.list.winfo_height() > rows
        box.destroy()

    @pytest.mark.skipif(not _display(), reason="no display")
    def test_the_name_field_of_the_folder_window(steps_window, tmp_path):  # noqa: F811
        """N9"""
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window()
        open_part(root, view, "output")
        shown = folder_window(view)
        new_folder(shown, "a/b")
        assert "path separator" in shown.message.cget("text") and shown.message.winfo_manager()
        shown.name.delete(1, "end")
        assert shown.message.cget("text") == "" and not shown.message.winfo_manager()
        key(shown.name, "<Escape>")
        assert shown.box.winfo_exists() and not shown.naming.winfo_manager()
        assert shown.new.instate(["!disabled"])
        key(shown.list, "<Escape>")
        assert not shown.box.winfo_exists()

    @pytest.mark.skipif(not _display(), reason="no display")
    @pytest.mark.parametrize("system", ["win32", "aqua"])
    def test_windows_and_macos_keep_their_dialog(steps_window, monkeypatch, tmp_path,  # noqa: F811
                                                 system):
        """N1, N7"""
        (tmp_path / "study").mkdir()
        root, view, _api = steps_window()
        open_part(root, view, "output")
        asked = []

        def ask(**options):
            asked.append(options)
            return str(tmp_path / "picked")

        monkeypatch.setattr(window.FmriWindow, "_windowing_system", lambda self: system)
        monkeypatch.setattr(window_output.filedialog, "askdirectory", ask)
        view.output_folder.invoke()
        finish(root, view)
        assert len(asked) == 1 and view.folder_window is None
        assert view.model.output_folder() == str(tmp_path / "picked")


def test_the_pages_name_fd_and_the_median_is_over_the_bars():
    """S1 and S7 in the saved report."""
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    report = drawn_report()
    pages = quality_pdf.pages(report, "scan 5", "sub-1")
    said = [text.get_text() for figure in pages for text in figure.texts]
    assert "FD (mean voxel displacement, mm)" in said
    assert "FD, DVARS and signal over time" in said
    figure = [f for f in pages if f.texts[0].get_text().startswith("tSNR distribution")][0]
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    (axes,) = figure.axes
    (text,) = [t for t in figure.texts if t.get_text().startswith("median ")]
    low = text.get_window_extent(canvas.get_renderer()).y0
    assert low > max(bar.get_window_extent().y1 for bar in axes.patches)


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_a_saved_series_opens_in_the_float32_form(bench, monkeypatch, mode):  # noqa: F811
    """T9: save, close, open: the same result, in the new form."""
    from brkraw_fmri.window_model_rest import kept_result

    def read(model):
        files = model.session.step("preprocess")["files"]
        assert all(Path(name).is_file() for name in files)
        kept = kept_result(files[0])
        assert kept.meta["form"] == "float32"
        return {role: np.array(kept.series(role)) for role in kept.names}

    if mode == "rest":
        bench.api.look_at(8)
    locked(bench, mode, with_mask, motion=False)  # only a locked step is saved
    first = read(bench.model)
    folder = Path(bench.model.output_folder())
    assert saved(bench.model).startswith("Saved"), bench.model.output_line()
    model = started_again(bench, monkeypatch)
    if mode == "rest":
        bench.api.look_at(8)
        model.wait()
    assert model.set_output_folder(str(folder)) == ""
    assert opened(model).startswith("Opened"), model.output_line()
    again = read(model)
    # the cleaned series of a task is not saved
    assert set(again) == set(first) - ({"cleaned"} if mode == "task" else set())
    for role, data in again.items():
        np.testing.assert_allclose(data, first[role], rtol=1e-6, atol=1e-5, err_msg=role)
