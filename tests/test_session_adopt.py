import json
from pathlib import Path

import pytest

from brkraw_fmri import output, output_read
from brkraw_fmri import session as fs

MASTER, OTHER = "0123456789ab", "ba9876543210"


def scan(dataset="/d/s", scan_id=3):
    return {"dataset_path": str(dataset), "scan_id": scan_id, "reco_id": 1, "visu_uid": "1.%d" % scan_id}


def run(session, step, **kw):
    assert session.finish(session.start(step, **kw))


def file_of(root, mode, name):
    """The saved file ``<name>.txt`` of the scan."""
    stem = output.stem(output.labels("01"), output.Entities(mode))
    return Path(root) / "sub-01" / "func" / f"{stem}_{name}.txt"


def save(root, session, folders, scan_id=3, settings=None):
    """One save of the scan. ``folders`` maps step names of the results to the session steps
    whose records they hold; a step has one file per session step, else one of its own name.
    """
    steps = {}
    for folder, names in folders.items():
        given = {"session": {step: session.record(step) for step in names}}
        files = {file_of(root, session.mode, name).name: "result" for name in names or [folder]}
        steps[folder] = {"files": files, "settings": given if settings is None else settings}
    output.save_scan(root, output.labels("01"), output.Entities(session.mode), steps,
                     {"scan_id": scan_id, "reco_id": 1, "mode": session.mode}, ["done"])


def read(root, mode):
    (found,) = [s for s in output_read.read(root).scans if s.mode == mode]
    return list(found.steps.values())


def saved_task(root, **kw):
    s = fs.Session(scan(**kw), mode="task")
    s.change("events", [1, 2])
    s.change("tr", 2.0)
    run(s, "preprocess", settings={"smooth": 1})
    run(s, "glm")
    run(s, "peri_event")
    save(root, s, {"2_preprocess": ["preprocess"], "4_glm": ["glm", "peri_event"]})
    return s


def saved_rest(root):
    s = fs.Session(scan(), mode="rest")
    s.change("window", 100)
    run(s, "dynamic")
    s.finish(s.start("alff"), look=True)
    save(root, s, {"4_maps": ["dynamic", "alff"]})
    return s


def taken(lines):
    return {line.step for line in lines if line.taken}


def reasons(lines):
    assert lines and not any(line.taken for line in lines)
    return " | ".join(line.reason for line in lines)


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_a_new_session_takes_the_saved_results(tmp_path, mode):
    root = tmp_path / "out"
    old = saved_task(root) if mode == "task" else saved_rest(root)
    new = fs.Session(scan(), mode=mode)
    lines = new.adopt(read(root, mode))
    assert taken(lines) == ({"preprocess", "glm", "peri_event"} if mode == "task" else {"dynamic", "alff"})
    assert all(line.taken and line.reason == "" for line in lines)
    assert new.states() == old.states()
    assert new.value("tr" if mode == "task" else "window") == old.value("tr" if mode == "task" else "window")
    for line in lines:
        assert new.step(line.step)["settings"] == old.step(line.step)["settings"]
        assert all(Path(f).parent == Path(line.folder) for f in new.step(line.step)["files"])
        assert new.record(line.step) == old.record(line.step)


def test_record_is_plain_json_without_the_place_of_the_study():
    s = fs.Session(scan())
    assert s.record("reho") is None
    run(s, "reho")
    record = s.record("reho")
    assert json.loads(json.dumps(record)) == record
    assert "dataset_path" not in record["identity"] and record["present"]["method:reho"] == 1
    s.change("tr", 2.0)
    assert s.record("reho") is None


def test_a_moved_study_is_taken(tmp_path):
    study = tmp_path / "study"
    study.mkdir()
    saved_task(study / "derivatives" / "brkraw-fmri", dataset=study)
    moved = tmp_path / "moved"
    study.rename(moved)
    new = fs.Session(scan(moved), mode="task")
    assert taken(new.adopt(read(moved / "derivatives" / "brkraw-fmri", "task")))
    assert new.state("glm") == "done"


def test_folders_that_are_not_taken(tmp_path):
    root = tmp_path / "out"
    saved_task(root)
    steps = read(root, "task")
    assert "another scan" in reasons(fs.Session(scan(scan_id=4), mode="task").adopt(steps))
    assert "not a step of the rest mode" in reasons(
        fs.Session(scan(), mode="rest").adopt([s for s in steps if s.step == "4_glm"]))
    assert "cache folder" in reasons(fs.Session(scan(), tmp_path, "task").adopt(steps))

    own = fs.Session(scan(), mode="task")
    run(own, "glm")
    own.start("peri_event")
    text = reasons(own.adopt([s for s in steps if s.step == "4_glm"]))
    assert "already has a result" in text and "is running" in text

    file_of(root, "task", "glm").unlink()
    lines = fs.Session(scan(), mode="task").adopt(read(root, "task"))
    assert "not whole" in " ".join(line.reason for line in lines) and taken(lines) == {"preprocess"}


@pytest.mark.parametrize("given, word", [
    ({}, "no session record"),
    ({"session": []}, "damaged"),
    ({"session": {"reho": {"step": "reho"}}}, "another shape"),
    ({"session": {"unknown": {}}}, "damaged"),
])
def test_a_missing_or_damaged_record(tmp_path, given, word):
    root = tmp_path / "out"
    s = fs.Session(scan())
    save(root, s, {"4_maps": []}, settings=given)
    assert word in reasons(s.adopt(read(root, "rest")))


@pytest.mark.parametrize("field, value", [
    ("values", []), ("present", {}), ("time", "yesterday"), ("own", "0" * 12), ("look", 1)])
def test_a_changed_field_of_a_record(tmp_path, field, value):
    root = tmp_path / "out"
    s = fs.Session(scan())
    run(s, "reho")
    record = dict(s.record("reho"), **{field: value})
    save(root, s, {"4_maps": []}, settings={"session": {"reho": record}})
    new = fs.Session(scan())
    assert "damaged" in reasons(new.adopt(read(root, "rest")))
    assert new.state("reho") == "not done"


def test_values_and_settings_of_the_session_stay(tmp_path):
    root = tmp_path / "out"
    saved_task(root)
    same = fs.Session(scan(), mode="task")
    same.change("tr", 2.0)
    assert taken(same.adopt(read(root, "task")))
    assert same.state("glm") == "done" and same.value("events") == [1, 2]

    different = fs.Session(scan(), mode="task")
    different.change("tr", 3.0)
    different.configure("preprocess", settings={"smooth": 2})
    assert taken(different.adopt(read(root, "task"))) == {"preprocess", "glm", "peri_event"}
    assert different.value("tr") == 3.0
    assert different.state("preprocess") == different.state("glm") == "run again"
    different.change("tr", 2.0)
    assert different.state("glm") == "done" and different.state("preprocess") == "run again"
    different.configure("preprocess", settings={"smooth": 1})
    assert different.state("preprocess") == "done"


def test_a_value_an_own_result_was_made_without_is_not_filled(tmp_path):
    root = tmp_path / "out"
    saved_task(root)
    own = fs.Session(scan(), mode="task")
    run(own, "glm")  # without events and tr
    assert taken(own.adopt(read(root, "task"))) == {"preprocess", "peri_event"}
    assert own.value("tr") is None and own.value("events") is None
    assert own.state("glm") == "done" and own.state("peri_event") == "run again"


@pytest.mark.parametrize("flip", [False, True])
def test_the_later_of_two_records_gives_an_unset_value(tmp_path, flip):
    root = tmp_path / "out"
    records = {}
    for step, window, time in (("alff", 50, "2026-01-01T10:00:00+00:00"),
                               ("reho", 60, "2026-01-02T10:00:00+00:00")):
        s = fs.Session(scan())
        s.change("joined", window)
        run(s, step)
        records[step] = dict(s.record(step), time=time)
        save(root / step, s, {"4_maps": []}, settings={"session": {step: records[step]}})
    steps = read(root / "alff", "rest") + read(root / "reho", "rest")
    new = fs.Session(scan())
    assert taken(new.adopt(steps[::-1] if flip else steps)) == {"alff", "reho"}
    assert new.value("joined") == 60
    assert new.state("reho") == "done" and new.state("alff") == "run again"


def test_an_older_method_version_is_run_again(tmp_path, monkeypatch):
    root = tmp_path / "out"
    saved_task(root)
    monkeypatch.setitem(fs.METHODS, "glm", 2)
    new = fs.Session(scan(), mode="task")
    assert "glm" in taken(new.adopt(read(root, "task")))
    assert new.state("glm") == "run again" and new.state("peri_event") == "done"


def test_files_of_an_output_folder_are_not_of_the_cache(tmp_path):
    root, cache = tmp_path / "out", tmp_path / "cache"
    saved_task(root)
    new = fs.Session(scan(), cache, "task")
    assert taken(new.adopt(read(root, "task")))
    files = new.step("glm")["files"]
    assert files and new.cache_size() == 0 and new.forget() == []
    assert all(Path(f).is_file() for f in files) and new.state("glm") == "done"
    new.save()
    again = fs.Session(scan(), cache, "task")
    assert again.states() == new.states() and again.step("glm")["files"] == files
    file_of(root, "task", "glm").write_text("changed", encoding="utf-8")
    again.check_files()
    assert again.state("glm") == "run again"
    for name in ("glm", "peri_event"):
        file_of(root, "task", name).unlink()
    again.check_files()
    assert again.state("glm") == "not done"


def test_one_mask_for_the_study(tmp_path):
    study = fs.Study(tmp_path)
    a = study.add(scan(), mode="task")
    assert study.master() is None and study.set_master(MASTER) == {}
    assert study.master() == {"master": MASTER, "min_share": 0.5} == a.value("mask")
    run(a, "glm")
    assert study.set_master(MASTER) == {}
    assert study.set_master(OTHER) == {a.key: {"glm": "run again"}}
    assert study.set_master(MASTER) == {a.key: {"glm": "done"}}
    assert study.set_master(MASTER, 0.7) == {a.key: {"glm": "run again"}}
    study.set_master(MASTER)

    b_alone = fs.Session(scan(scan_id=4), tmp_path)
    b_alone.change("mask", "old")
    b_alone.save()
    b = study.add(scan(scan_id=4))
    assert b.value("mask") == study.master()

    a.change("mask", "by hand")
    assert study.add(scan()) is a and a.value("mask") == "by hand" and a.state("glm") == "run again"
    assert study.set_master(MASTER) == {a.key: {"glm": "done"}}

    study.set_master(None)
    assert study.master() is None and a.value("mask") is None and b.value("mask") is None
    assert study.add(scan(scan_id=5)).value("mask") is None


@pytest.mark.parametrize("master, share", [
    ("xyz", 0.5), ("0123456789AB", 0.5), (12, 0.5), (MASTER, 0), (MASTER, 1.5),
    (MASTER, float("nan")), (MASTER, "0.5"), (MASTER, True)])
def test_a_wrong_master_is_refused(master, share):
    study = fs.Study()
    with pytest.raises(ValueError):
        study.set_master(master, share)
    assert study.master() is None


def test_a_result_of_an_older_master_is_run_again(tmp_path):
    root = tmp_path / "out"
    before = fs.Study()
    s = before.add(scan(), mode="task")
    before.set_master(MASTER)
    run(s, "glm")
    save(root, s, {"4_glm": ["glm"]})
    after = fs.Study()
    new = after.add(scan(), mode="task")
    after.set_master(OTHER)
    assert taken(new.adopt(read(root, "task"))) == {"glm"}
    assert new.value("mask")["master"] == OTHER and new.state("glm") == "run again"
    after.set_master(MASTER)
    assert new.state("glm") == "done"
