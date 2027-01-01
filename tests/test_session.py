import json
import sys
import threading

import pytest

from brkraw_fmri import session as fs

SCAN = {"dataset_path": "/d/s", "scan_id": 3, "reco_id": 1, "visu_uid": "1.2"}
TASK4 = {"glm", "peri_event"}
REST4 = {"seed", "matrix", "specificity", "alff", "reho", "ica", "dynamic", "graph", "lag"}
ALL4 = TASK4 | REST4
NOISE = {"take_out": True, "components": [1]}

# the rows of the design table: what, new value, steps marked
ROWS = [(name, "new", {"preprocess", "qc", "output"} | ALL4)
        for name in ("mask", "atlas", "template", "alignment",
                     "tr", "left_out", "preprocessing", "motion_file")]
ROWS += [(name, "new", {"qc", "output"} | TASK4) for name in ("events", "response")]
ROWS += [("contrast", "new", {"glm", "output"})]
ROWS += [(name, "new", {"glm", "output"}) for name in ("threshold", "correction", "two_sided",
                                                       "averaged", "connectivity", "n_sim",
                                                       "clusters_by", "cluster_regions",
                                                       "drop_small_parts")]
ROWS += [("seed", "new", {"seed", "output"}), ("pairs", "new", {"specificity", "output"}),
         ("joined", "new", {"output"} | REST4),
         ("restrict_to_mask", False, {"output"} | REST4),
         ("reho_neighbors", 7, {"output", "seed", "reho"})]
ROWS += [("ica_noise", NOISE, {"output"} | (REST4 - {"ica"}))]
ROWS += [("window", 100, {"dynamic", "output"}), ("graph_threshold", 0.2, {"graph", "output"}),
         ("lag_reference", "seed", {"lag", "output"}), ("largest_lag", 4, {"lag", "output"}),
         ("qc_decision", "new", {"output"}), ("note", "new", {"output"})]


def run(session, step, **kw):
    token = session.start(step, **kw)
    assert session.finish(token)
    return token


def full(mode="rest", cache=None):
    s = fs.Session(SCAN, cache, mode)
    # the quality check last, after all of step 4
    for step in [x for x in fs.STEP_NAMES if x != "qc"] + ["qc"]:
        run(s, step)
    return s


def marked(s):
    return {step for step in fs.STEP_NAMES if s.state(step) == "run again"}


def test_table_covers_every_change():
    assert {row[0] for row in ROWS} | {"method"} == set(fs.CHANGES)


@pytest.mark.parametrize("what, value, steps", ROWS)
@pytest.mark.parametrize("mode", ["task", "rest"])
def test_each_row_forth_and_back(mode, what, value, steps):
    s = full(mode)
    changed = s.change(what, value)
    assert marked(s) == steps and set(changed) == steps
    s.change(what, None)
    assert marked(s) == set()


@pytest.mark.parametrize("first_back", [0, 1])
def test_two_changes_undone_in_either_order(first_back):
    s = full()
    changes = [("window", 100), ("seed", "S1")]
    for what, value in changes:
        s.change(what, value)
    s.change(changes[first_back][0], None)
    assert marked(s)
    s.change(changes[1 - first_back][0], None)
    assert not marked(s)


def test_only_steps_with_a_result_are_marked():
    s = fs.Session(SCAN)
    run(s, "preprocess")
    assert s.change("mask", "m") == {"preprocess": "run again"}
    assert s.state("matrix") == "not done"


def test_preprocess_without_mask_is_not_marked_by_it():
    s = fs.Session(SCAN)
    run(s, "preprocess", uses_mask=False)
    run(s, "matrix")
    s.change("mask", "m")
    assert marked(s) == {"matrix"}


def test_ica_marks_count_only_with_take_out():
    s = full()
    assert s.change("ica_noise", {"take_out": False, "components": [1]}) == {}


def test_method_change_marks_its_steps():
    s = full()
    s.change("method", 2, steps=["reho"])
    assert marked(s) == {"reho"}
    s.change("method", 1, steps=["reho"])
    assert not marked(s)


def test_cached_result_comes_back_with_its_state():
    s = fs.Session(SCAN)
    s.change("window", 100)
    s.finish(s.start("dynamic"), look=True)
    s.change("window", 60)
    run(s, "dynamic")
    s.change("window", 100)
    assert s.state("dynamic") == "look at it"


def test_own_settings_and_inputs(tmp_path):
    source = tmp_path / "in.txt"
    source.write_text("a")
    s = fs.Session(SCAN)
    run(s, "mask_atlas", settings={"model": "a"}, inputs={"underlay": source})
    s.configure("mask_atlas", settings={"model": "b"})
    assert s.state("mask_atlas") == "run again"
    s.configure("mask_atlas", settings={"model": "a"})
    assert s.state("mask_atlas") == "done"
    source.write_text("b")
    s.configure("mask_atlas", inputs={"underlay": source})
    assert s.state("mask_atlas") == "run again"


@pytest.mark.parametrize("mode, four", [("task", "glm"), ("rest", "matrix")])
def test_the_quality_check_does_not_wait_for_step_4(mode, four):
    s = fs.Session(SCAN, mode=mode)
    run(s, "qc")
    run(s, four)
    assert s.state("qc") == "done" and s.stale_parts("qc") == ()
    s.change("method", 2, steps=[four])
    run(s, four)
    assert s.state("qc") == "done"


def test_new_events_mark_the_stimulus_blocks_and_a_proposed_filter():
    assert fs.SCAN_VALUES == ("events", "tr", "left_out") and "scan" not in fs.STEP_NAMES
    typed, proposed = fs.Session(SCAN, mode="task"), fs.Session(SCAN, mode="task")
    for session, from_cycle in ((typed, False), (proposed, True)):
        run(session, "preprocess", events_in_filter=from_cycle)
        run(session, "qc")
        run(session, "glm")
        session.change("events", [1])
        assert session.state("qc") == "run again" and session.stale_parts("qc") == ("stimulus",)
        assert session.state("glm") == "run again"
    assert typed.state("preprocess") == "done"
    assert proposed.state("preprocess") == "run again"


def test_a_new_response_marks_the_stimulus_blocks():
    s = fs.Session(SCAN, mode="task")
    run(s, "preprocess", events_in_filter=True)
    run(s, "qc")
    run(s, "glm")
    s.change("response", "new")
    assert s.stale_parts("qc") == ("stimulus",) and s.state("glm") == "run again"
    assert s.state("preprocess") == "done"


@pytest.mark.parametrize("what", ["threshold", "correction", "two_sided", "connectivity",
                                  "n_sim"])
def test_a_new_threshold_marks_maps_and_tables_only(what):
    s = fs.Session(SCAN, mode="task")
    run(s, "glm")
    run(s, "qc")
    s.change(what, 0.01)
    assert s.state("qc") == "done" and s.stale_parts("glm") == ("maps", "tables")
    run(s, "glm")
    assert s.state("qc") == "done" and s.state("glm") == "done"


def test_fail_and_cancel_return_to_the_state_before():
    s = fs.Session(SCAN)
    token = s.start("reho")
    assert s.state("reho") == "running"
    s.fail(token, "boom")
    assert s.state("reho") == "not done" and s.step("reho")["messages"] == ["boom"]
    run(s, "reho")
    s.cancel(s.start("reho"))
    assert s.state("reho") == "done"


def test_late_results_are_not_taken():
    s = fs.Session(SCAN)
    old = s.start("alff")
    new = s.start("alff")
    outcome = s.finish(old)
    assert not outcome and "newer" in outcome.reason
    assert s.finish(new)
    token = s.start("alff")
    s.change("tr", 2.0)
    outcome = s.finish(token)
    assert not outcome and "changed" in outcome.reason
    assert s.state("alff") == "run again"


def test_preview_changes_no_state():
    s = full()
    before = s.states()
    s.preview("preprocess", [1, 2])
    assert s.states() == before and s.previewed("preprocess") == [1, 2]


def test_decision_marks_output_only():
    s = full()
    assert s.decide("Good", ratings={"Motion": "pass"}, note="ok") == {"output": "run again"}
    assert s.decision["decision"] == "Good" and s.decision["date"]


def test_study_rows(tmp_path):
    study = fs.Study(tmp_path)
    a = study.add(SCAN, label="a", mode="task", ticked=True)
    study.add(dict(SCAN, scan_id=4), label="b")
    c = study.add(dict(SCAN, scan_id=5), label="c", ticked=True)
    assert study.add(SCAN) is a and study.ticked() == [a, c]
    run(a, "mask_atlas")
    before = [a.states(), c.states()]
    study.select(c.key)
    study.select(a.identity)
    assert [a.states(), c.states()] == before
    rows = study.rows()
    assert [r["label"] for r in rows] == ["a", "b", "c"]
    assert [r["next"] for r in rows] == ["preprocess", "mask and atlas", "mask and atlas"]
    assert rows[0]["steps"]["mask_atlas"] == "done" and "matrix" not in rows[0]["steps"]


def test_save_read_and_damaged_results(tmp_path):
    cache = tmp_path / "cache"
    s = fs.Session(SCAN, cache)
    files = {}
    for step in ("alff", "reho", "matrix"):
        token = s.start(step)
        folder = s.result_folder(token)
        folder.mkdir(parents=True)
        files[step] = folder / "out.bin"
        files[step].write_bytes(b"abcd")
        assert s.finish(token, files=[files[step]])
    s.save()
    again = fs.Session(SCAN, cache)
    assert [again.state(x) for x in files] == ["done"] * 3
    files["alff"].unlink()
    files["reho"].write_bytes(b"abce")
    again = fs.Session(SCAN, cache)
    assert again.state("alff") == "not done" and again.state("reho") == "run again"
    assert again.state("matrix") == "done"


def test_forget_removes_listed_cache_files_only(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    listed, saved, foreign = cache / "a.bin", tmp_path / "saved.bin", cache / "other.bin"
    for path in (listed, saved, foreign):
        path.write_bytes(b"12345")
    s = fs.Session(SCAN, cache)
    s.finish(s.start("alff"), files=[listed])
    s.finish(s.start("output"), files=[saved])
    s.save()
    assert s.cache_size() == 5
    assert s.forget() == [str(listed)]
    assert not listed.exists() and saved.exists() and foreign.exists()
    assert s.state("alff") == "not done" and s.state("output") == "done"


@pytest.mark.parametrize("text", [json.dumps({"kind": "brkraw-fmri-session", "version": 99}), "{"])
def test_unknown_or_damaged_file_is_not_overwritten(tmp_path, text):
    s = fs.Session(SCAN, tmp_path)
    s.path.write_text(text)
    with pytest.raises(fs.SessionFileError):
        fs.Session(SCAN, tmp_path)
    with pytest.raises(fs.SessionFileError):
        s.save()
    assert s.path.read_text() == text


def test_threads(tmp_path):
    s = fs.Session(SCAN, tmp_path)
    errors = []

    def work(step):
        try:
            for i in range(100):
                token = s.start(step)
                s.change("window", i % 3)
                s.finish(token)
                s.states()
                if i % 20 == 0:
                    s.save()
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        threads = [threading.Thread(target=work, args=(step,))
                   for step in ("alff", "reho", "dynamic", "lag")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert not errors
    assert "running" not in s.states().values()
    fs.Session(SCAN, tmp_path)


def test_what_the_window_remembers_is_kept_in_the_session_file(tmp_path):
    from brkraw_fmri.session import Session

    source = {"dataset_path": "/study", "scan_id": 1, "reco_id": 1, "visu_uid": "u",
              "visu_hash": ""}
    first = Session(source, tmp_path)
    first.save()
    assert "window" not in first.path.read_text(encoding="utf-8")  # the former format
    first.window["steps"] = {"scan": {"locked": True}}
    first.save()
    assert Session(source, tmp_path).window == first.window
