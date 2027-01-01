"""The model of the fMRI window: no Tk, a fake viewer API and a fake brkraw loader."""
import io
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from brkraw_fmri import window_model
from brkraw_fmri.window_model import PARTS, FmriModel, events_text, find_scans, series_volumes


def visu(slices=16, cycles=1, protocol="EPI", uid="uid", dim=2, kinds=None):
    groups = [[n, name, "<>", 0, 0]
              for n, name in ((slices, "FG_SLICE"), (cycles, "FG_CYCLE")) if n > 1]
    out = {"VisuCoreDim": dim, "VisuCoreSize": [64] * dim,
           "VisuCoreDimDesc": kinds or ["spatial"] * dim,
           "VisuAcquisitionProtocol": "<%s>" % protocol}
    if groups:
        out.update(VisuFGOrderDescDim=len(groups), VisuFGOrderDesc=groups)
    if uid:
        out["VisuUid"] = uid
    return out


@pytest.fixture(autouse=True)
def own_cache(monkeypatch, tmp_path):
    """Nothing is read from or written to the cache of the person who runs the tests."""
    monkeypatch.setattr(window_model, "_cache_root", lambda: str(tmp_path / "cache"))


class FakeFS:
    def open_binary(self, relpath):
        return io.BytesIO(relpath.encode("ascii"))


class FakeReco:
    def __init__(self, scan_id, params):
        self.file_visu_pars = params
        self.relroot = "%d/pdata/1" % scan_id
        self.fs = FakeFS()


class FakeScan:
    def __init__(self, scan_id, params):
        self.avail = {1: FakeReco(scan_id, params)}
        self.file_acqp = {}


class FakeLoader:
    def __init__(self, scans):
        self.avail = {sid: FakeScan(sid, params) for sid, params in scans.items()}


STUDY = {
    1: visu(slices=9, protocol="Localizer", uid="u1"),
    5: visu(slices=20, protocol="T2", uid="u5"),
    12: visu(cycles=120, protocol="EPI task", uid="u12"),
    15: visu(cycles=100, slices=1, dim=3, protocol="EPI rest", uid="u15"),
}


class FakeEvents:
    def __init__(self):
        self.subs = {}
        self.n = 0

    def subscribe(self, name, callback):
        self.n += 1
        self.subs[self.n] = (name, callback)
        return self.n

    def unsubscribe(self, token):
        del self.subs[token]

    def emit(self, event, **payload):
        for name, callback in list(self.subs.values()):
            if name == event:
                callback(**payload)


class FakeView:
    def __init__(self, api):
        self.api = api
        self.refuse = False
        self.shown = []

    def show(self, scan_id, reco_id=None):
        self.shown.append((scan_id, reco_id))
        if not self.refuse:
            self.api.look_at(scan_id, reco_id or 1)


class FakeAPI:
    def __init__(self, path, scan_id=12, tr=2.0):
        self.events = FakeEvents()
        self.view = FakeView(self)
        self.path, self.scan, self.reco = path, scan_id, 1
        self.external = None
        self.trs = {12: tr, 15: tr}
        self.derived_name = None

    def scan_identity(self):
        if self.external is not None:
            return {"external": os.path.basename(self.external), "path": self.external}
        return {"dataset_path": self.path, "scan_id": self.scan, "reco_id": self.reco,
                "visu_uid": "u%d" % self.scan, "study_uid": "s"}

    @property
    def repetition_time(self):
        return self.trs.get("external" if self.external is not None else self.scan)

    def look_at(self, scan_id, reco_id=1):
        self.external = None
        self.scan, self.reco = scan_id, reco_id
        self.events.emit("scan_changed", scan_id=scan_id, reco_id=reco_id)

    def open_study(self, path, scan_id):
        self.path = path
        self.look_at(scan_id)

    def open_nifti(self, path):
        self.external = path
        self.events.emit("external_opened", name=os.path.basename(path))


class FakeApp:
    def __init__(self, api):
        self.viewer_api = api


def install_study(monkeypatch, studies):
    """``brkraw.load`` gives the fake loader of a folder; returns the threads that loaded."""
    import brkraw

    table = {os.path.abspath(path): scans for path, scans in studies.items()}
    threads = []

    def load(path):
        threads.append(threading.get_ident())
        return FakeLoader(table[os.path.abspath(path)])

    monkeypatch.setattr(brkraw, "load", load)
    return threads


@pytest.fixture
def study(monkeypatch, tmp_path):
    path = str(tmp_path / "study")
    other = str(tmp_path / "other")
    threads = install_study(monkeypatch, {path: STUDY, other: STUDY})
    return path, other, threads


def opened(path, scan_id=12, **kwargs):
    api = FakeAPI(path, scan_id, **kwargs)
    model = FmriModel(FakeApp(api))
    model.attach()
    model.wait()
    return model, api


def words(model):
    return {part.key: (color, word) for part, _, color, word in model.parts()}


def test_model_does_not_import_tkinter():
    env = dict(os.environ, PYTHONPATH=str(Path(window_model.__file__).parents[1]))
    code = ("import sys, brkraw_fmri.window_model; "
            "sys.exit('tkinter' in sys.modules or 'matplotlib' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


@pytest.mark.parametrize("params, volumes", [
    (visu(slices=16), 1),
    (visu(slices=16, cycles=120), 120),
    (visu(slices=1, cycles=50), 50),
    (visu(dim=3, cycles=30, slices=1), 30),
    (visu(dim=3, slices=1), 1),
    (visu(cycles=30, kinds=["spectroscopic", "spatial"]), 0),
    (visu(dim=1, cycles=30), 0),
])
def test_series_volumes(params, volumes):
    assert series_volumes(params) == volumes


def test_find_scans_and_identity_without_uid(monkeypatch, tmp_path):
    install_study(monkeypatch, {str(tmp_path): {3: visu(cycles=10, uid=None, protocol="x")}})
    (found,) = find_scans(str(tmp_path))
    assert (found.scan_id, found.reco_id, found.volumes, found.name) == (3, 1, 10, "x")
    assert not found.visu_uid and len(found.visu_hash) == 64


def test_scans_of_the_study_are_listed_in_a_thread(study):
    path, _, threads = study
    model, _ = opened(path)
    assert [label for _, label in model.scans()] == ["12  EPI task", "15  EPI rest"]
    assert threads and threading.get_ident() not in threads
    assert model.busy == ""
    assert [row["ticked"] for row in model.rows()] == [True, False]
    assert model.ticked_count() == 1
    assert model.session.identity.scan_id == 12
    assert model.session.value("tr") == 2.0 and model.session.value("left_out") == 0
    assert model.tr_field() == ("2.00 s", "from the scan")


def test_window_follows_the_viewer(study):
    path, _, _ = study
    model, api = opened(path)
    api.look_at(15)
    assert model.session.identity.scan_id == 15 and model.note == ""
    api.look_at(5)
    assert model.session.identity.scan_id == 15
    assert model.note == "Scan 5 in the viewer has no series"
    api.look_at(12)
    assert model.note == "" and [r["ticked"] for r in model.rows()] == [True, False]


def test_first_scan_of_the_viewer_without_a_series(study):
    path, _, _ = study
    model, _ = opened(path, scan_id=1)
    assert model.session is None and model.note == "Scan 1 in the viewer has no series"
    assert words(model)["scan"] == ("white", "no scan")
    model.choose(model.scans()[1][0])
    assert model.session.identity.scan_id == 15
    assert [r["ticked"] for r in model.rows()] == [False, True]


def test_choose_shows_the_scan_and_stays_when_the_viewer_does(study):
    path, _, _ = study
    model, api = opened(path)
    first, second = (key for key, _ in model.scans())
    api.view.refuse = True
    model.choose(second)
    assert api.view.shown == [(15, 1)] and model.key == first
    api.view.refuse = False
    model.choose(second)
    assert api.scan == 15 and model.key == second


def test_another_study_is_a_new_study(study):
    path, other, _ = study
    model, api = opened(path)
    before = model.session
    model.set_tr("3", model.key)
    api.open_study(other, 12)
    model.wait()
    assert model.session is not before and model.session.value("tr") == 2.0
    assert before.value("tr") == 3.0


def test_parts_and_their_words(study):
    path, _, _ = study
    model, api = opened(path)
    assert [p.key for p in PARTS] == ["scan", "mask_atlas", "preprocess", "qc", "four", "output"]
    titles = [t for _, t, _, _ in model.parts()]
    assert titles[0] == "Scan" and titles[4] == "4  Connectivity"
    assert words(model)["scan"] == ("green", "ready")
    assert words(model)["output"] == ("white", "not saved")
    assert words(model)["four"] == ("white", "not done")
    assert words(model)["mask_atlas"] == ("white", "optional")
    model.set_mode("task")
    assert [t for _, t, _, _ in model.parts()] == [
        "Scan & events", "1  Mask, atlas, align", "2  Preprocess", "3  Data quality", "4  GLM",
        "5  Output"]
    assert words(model)["scan"] == ("white", "no events")
    assert model.results_title() == "Results: scan 12, GLM"
    api.trs.clear()
    model.session.change("tr", None)
    assert words(model)["scan"] == ("white", "TR missing")


@pytest.mark.parametrize("states, want", [
    ({}, ("white", "not done")),
    ({"alff": "done", "seed": "not done"}, ("green", "done")),
    ({"alff": "done", "seed": "look at it"}, ("orange", "look at it")),
    ({"alff": "look at it", "seed": "run again"}, ("orange", "run again")),
    ({"alff": "run again", "seed": "running"}, ("blue", "running")),
])
def test_step_four_sums_up_its_steps(states, want):
    four = [p for p in PARTS if p.key == "four"][0]
    states = dict({"mask_atlas": "done", "qc": "running", "output": "done"}, **states)
    assert window_model.step_summary(four, states) == want
    assert window_model.step_summary(PARTS[-1], {"output": "done"}) == ("green", "saved")


def test_one_part_is_open_at_a_time(study):
    model, _ = opened(study[0])
    assert model.open_part == "scan"
    model.toggle("qc")
    assert model.open_part == "qc"
    model.toggle("qc")
    assert model.open_part is None


def test_tr_and_left_out(study):
    model, _ = opened(study[0])
    key = model.key
    assert model.set_tr("1.5 s", key) == "" and model.tr_field() == ("1.50 s", "typed")
    for wrong in ("x", "0", "-1", "inf", "nan"):
        assert model.set_tr(wrong, key)
    assert model.session.value("tr") == 1.5
    assert model.set_tr("", key) == "" and model.tr_field() == ("2.00 s", "from the scan")
    assert model.set_left_out("4", key) == "" and model.left_out_text() == "4"
    for wrong in ("120", "-1", "1.5", "a"):
        assert model.set_left_out(wrong, key)
    assert model.session.value("left_out") == 4


def test_no_tr_in_the_scan(study):
    model, _ = opened(study[0], tr=None)
    assert model.tr_field() == ("", "not known")
    assert words(model)["scan"] == ("white", "TR missing")


def test_events(study):
    model, _ = opened(study[0])
    key = model.key
    rows = [{"onset": 40.0 * i, "duration": 20.0, "trial_type": "stim"} for i in range(5)]
    assert events_text(None) == "none"
    assert events_text(rows) == "stim: 5 x 20 s"
    assert events_text(rows[:1] + [dict(rows[1], duration=1.0)]) == "stim: 2 events"
    assert events_text(rows + [dict(rows[0], trial_type="cue")]) == "2 conditions, 6 events"
    assert model.set_events(rows[::-1], key) == ""
    assert model.events() == rows
    late = rows + [dict(rows[0], onset=240.0), dict(rows[0], onset=300.0)]
    assert model.set_events(late, key) == "2 events begin after the end of the run (240 s)"
    assert model.set_events([dict(rows[0], duration=-1.0)], key)
    assert model.events() == rows
    assert model.set_events([], key) == "" and model.session.value("events") is None
    assert model.set_events(rows, "gone")


def test_leaving_out_volumes_keeps_the_end_of_the_run(study):
    model, _ = opened(study[0])
    key = model.key
    last = [{"onset": 239.0, "duration": 1.0, "trial_type": "stim"}]
    at_end = [dict(last[0], onset=240.0)]
    refused = "1 event begins after the end of the run (240 s)"
    assert model.set_events(at_end, key) == refused
    assert model.set_left_out("10", key) == ""
    assert model.set_events(last, key) == "" and model.events() == last
    assert model.set_events(at_end, key) == refused
    assert model.events() == last


def test_table_rows(study):
    model, _ = opened(study[0])
    second = model.scans()[1][0]
    model.tick(second, True)
    model.set_mode("task", second)
    row = model.rows()[1]
    assert row["ticked"] and row["mode"] == "task" and row["next"] == "mask and atlas"
    assert row["dots"] == [("white", "optional")] + [("white", "not done")] * 3 + [
        ("white", "not saved")]
    assert model.ticked_count() == 2


def nifti(path, shape):
    import nibabel as nib

    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(path))
    return str(path)


def test_a_nifti_file_is_one_scan_of_its_own(study, tmp_path):
    path, _, _ = study
    model, api = opened(path)
    before = model.session
    api.trs["external"] = 1.0
    api.open_nifti(nifti(tmp_path / "bold.nii", (4, 4, 1, 6)))
    model.wait()
    assert [label for _, label in model.scans()] == ["bold.nii"]
    assert model.session.identity.kind == "nifti" and model.session.value("tr") == 1.0
    assert model.results_title() == "Results: bold.nii, Connectivity"
    api.look_at(12)  # back to the study behind the file: the same sessions
    assert model.session is before
    api.open_nifti(nifti(tmp_path / "anat.nii", (4, 4, 4)))
    model.wait()
    assert model.session is before and model.note == "anat.nii has no series"
    api.look_at(12)
    assert model.note == ""


def test_an_image_without_series_never_replaces_the_study(study, tmp_path):
    model, api = opened(study[0])
    before, scans = model.session, model.scans()
    broken = tmp_path / "broken.nii"
    broken.write_bytes(b"not an image")
    for path in (nifti(tmp_path / "anat.nii", (4, 4, 4)), str(broken)):
        api.open_nifti(path)
        model.wait()
        assert model.session is before and model.scans() == scans
        assert model.note.endswith("has no series")
    # a file with a series is a study of its own; an anatomy over it keeps it too
    api.open_nifti(nifti(tmp_path / "bold.nii", (4, 4, 1, 6)))
    model.wait()
    of_file = model.session
    assert of_file.identity.kind == "nifti" and model._shown_is(model.key)
    api.open_nifti(str(tmp_path / "anat.nii"))
    model.wait()
    assert model.session is of_file and not model._shown_is(model.key)


def test_cancel(monkeypatch, tmp_path):
    release = threading.Event()

    def slow(path, cancelled):
        release.wait(10)
        return []

    monkeypatch.setattr(window_model, "find_scans", slow)
    model = FmriModel(FakeApp(FakeAPI(str(tmp_path))))
    model.attach()
    assert model.busy == "Looking for scans..."
    model.cancel()
    assert model.busy == "" and model.status == "Canceled"
    release.set()
    model.wait()
    assert model.scans() == []


def test_close_unsubscribes_and_applies_nothing_more(study):
    seen = []
    api = FakeAPI(study[0])
    model = FmriModel(FakeApp(api), on_change=lambda: seen.append(1))
    model.attach()
    model.close()
    assert api.events.subs == {}
    seen.clear()
    model.wait()
    assert seen == [] and model.scans() == []


def test_wait_has_one_limit_for_the_call(study):
    release = threading.Event()
    model = FmriModel(FakeApp(FakeAPI(study[0])))
    model.run("Slow...", None, lambda stop: release.wait(10), lambda result, error: None)
    with pytest.raises(TimeoutError):
        model.wait(0.1)
    model.close()
    release.set()
    model.wait()


# -- the volume TR of the scan's parameters ---------------------------------------

_SORDINO = {"Method": "<User:sordino_v1_2>", "NPro": 3200, "PVM_RepetitionTime": 0.625,
            "PVM_NRepetitions": 430}


def with_method(monkeypatch, path, method, tr=0.000625):
    """A model of a study whose scan 12 has this method file; the viewer reports ``tr``."""
    import brkraw

    def load(_path):
        params = visu(cycles=430, protocol="task", uid="u12")
        params["VisuAcqScanTime"] = 860000.6
        loader = FakeLoader({12: params})
        loader.avail[12].file_method = method
        return loader

    monkeypatch.setattr(brkraw, "load", load)
    model, _ = opened(path, tr=tr)
    return model


@pytest.mark.parametrize("method, source", [
    (_SORDINO, "3200 spokes x 0.625 ms"),
    (dict(_SORDINO, Method="<Bruker:ZTE>"), "3200 spokes x 0.625 ms"),
    ({"Method": "<Bruker:EPI>", "PVM_RepetitionTime": 2000.0, "PVM_NRepetitions": 430},
     "from the scan"),
])
def test_the_tr_of_the_parameters_is_used(monkeypatch, tmp_path, method, source):
    model = with_method(monkeypatch, str(tmp_path), method)
    assert model.session.value("tr") == pytest.approx(2.0)
    assert model.tr_field() == ("2.00 s", source) and model.tr_note() == ""
    assert model.settings_mapping()["tr"] == pytest.approx(2.0)
    assert model.set_tr("3", model.key) == "" and model.tr_field() == ("3.00 s", "typed")
    assert model._tr_typed() == {"tr_typed": True}
    assert model.set_tr("", model.key) == "" and model.session.value("tr") == pytest.approx(2.0)
    assert model._tr_typed() == {}


def test_without_spokes_the_tr_must_be_typed(monkeypatch, tmp_path):
    method = {k: v for k, v in _SORDINO.items() if k != "NPro"}
    model = with_method(monkeypatch, str(tmp_path), method)
    assert model.session.value("tr") is None and model.tr_field() == ("", "not known")
    assert model.tr_note() == window_model.Say.TYPE_TR
    assert words(model)["scan"] == ("white", "TR missing")


def test_a_tr_that_differs_from_the_scan_time_is_said(monkeypatch, tmp_path):
    method = {"Method": "<Bruker:EPI>", "PVM_RepetitionTime": 500.0, "PVM_NRepetitions": 430}
    model = with_method(monkeypatch, str(tmp_path), method)
    assert model.session.value("tr") == 0.5
    assert "differs from scan time / repetitions" in model.tr_note()


def test_a_save_made_with_the_spoke_tr_is_left_out(monkeypatch, tmp_path):
    model = with_method(monkeypatch, str(tmp_path), _SORDINO)

    def save(**scan):
        return {"scan": dict({"tr": 0.000625}, **scan), "left": {}, "2_preprocess": {},
                "4_glm": {}, "1_mask-atlas": {}}

    saved, notes = save(), []
    model._drop_other_tr(saved, notes)
    assert set(saved) == {"scan", "left", "1_mask-atlas"} and len(notes) == 1
    assert saved["scan"]["tr"] == pytest.approx(2.0)
    typed, notes = save(tr_typed=True), []
    model._drop_other_tr(typed, notes)
    assert "2_preprocess" in typed and typed["scan"]["tr"] == 0.000625 and not notes
    # the field has another TR than the scan: the save is compared with that of the scan
    assert model.set_tr("0.000625", model.key) == ""
    saved, notes = save(), []
    model._drop_other_tr(saved, notes)
    assert "2_preprocess" not in saved and len(notes) == 1 and "is 2 s" in notes[0]
    assert model.set_tr("3", model.key) == ""
    saved, notes = save(), []
    saved["scan"]["tr"] = 2.0
    model._drop_other_tr(saved, notes)
    assert "2_preprocess" in saved and not notes


def test_a_typed_tr_of_a_save_is_shown_as_typed(monkeypatch, tmp_path):
    model = with_method(monkeypatch, str(tmp_path), _SORDINO)
    scan = {"mode": "rest", "tr": 0.000625, "tr_typed": True,
            "left_out": model.session.value("left_out"), "events": model.session.value("events")}
    model._put_back({"scan": scan, "left": {}}, [])
    assert model.tr_field() == ("0.000625 s", "typed")


def test_a_save_is_compared_with_the_viewer_tr_without_a_rule_value(monkeypatch, tmp_path):
    model = with_method(monkeypatch, str(tmp_path), {"Method": "<Bruker:EPI>"}, tr=1.5)
    assert model.session.value("tr") == 1.5
    saved, notes = {"scan": {"tr": 2.0}, "left": {}, "2_preprocess": {}}, []
    model._drop_other_tr(saved, notes)
    assert "2_preprocess" not in saved and saved["scan"]["tr"] == 1.5 and len(notes) == 1
