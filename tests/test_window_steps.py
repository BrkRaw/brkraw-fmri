"""Steps 1 and 2 of the fMRI window without Tk: a fake viewer, brkraw, niseg and library."""
import contextlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scan_like
from test_window_lock import CLOSED, LOCKED, OPEN, STEPS, Expect
from test_window_lock import run as run_slot
from test_window_model import FakeAPI, FakeApp, FakeLoader, visu

from brkraw_fmri import analysis, motion, niseg, steps, templates, window_lock, window_model
from brkraw_fmri import window_model_analysis, window_model_output, window_model_quality, window_model_rest
from brkraw_fmri.held import Held
from brkraw_fmri.window_model import FmriModel
from brkraw_fmri.window_model_analysis import Say, Short, joined, reason, said, short, whole

SHAPE, VOLUMES, VOXEL = (24, 24, 8), 40, 0.5
AFFINE = np.diag([VOXEL, VOXEL, VOXEL, 1.0])
ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
# the spaces brkraw writes, from subject_ras: "scanner" is a mirror, "raw" a half turn about x
SPACES = {"subject_ras": np.eye(4), "scanner": np.diag([-1.0, 1.0, 1.0, 1.0]),
          "raw": np.diag([1.0, -1.0, -1.0, 1.0])}


def body(shift=0):
    """An asymmetric body: an ellipsoid with a bright part toward high x, y and z."""
    grid = np.indices(SHAPE).astype(float)
    center = (np.array(SHAPE) - 1) / 2.0 + [shift, 0, 0]
    half = (7.0, 8.0, 3.0)
    inside = sum(((grid[i] - center[i]) / half[i]) ** 2 for i in range(3)) <= 1.0
    out = inside * (100.0 + 3 * grid[0] + 2 * grid[1] + 5 * grid[2])
    return out.astype(np.float32)


def series():
    rng = np.random.default_rng(1)
    base = body()
    return (base[..., None] + (base > 0)[..., None] * rng.normal(0, 1.0, SHAPE + (VOLUMES,))
            ).astype(np.float32)


def labels():
    out = (body() > 0).astype(np.int16)
    out[12:][out[12:] > 0] = 2
    return out


STUDY = {5: visu(slices=8, protocol="RARE anatomy of a rather long protocol name", uid="u5"),
         12: visu(slices=8, cycles=VOLUMES, protocol="EPI task", uid="u12"),
         15: visu(slices=8, cycles=VOLUMES, protocol="EPI rest", uid="u15")}


class Layers:
    def __init__(self, api):
        self.api, self.items, self.n = api, {}, 0
        self.added = set()

    def get_image(self, copy=True):
        if self.api.shown is not None:
            return np.array(self.api.shown[0]), np.array(self.api.shown[1])
        return self.api.turned(body() if self.api.scan == 5 else self.api.data[..., 0])

    def add_overlay(self, data, affine, **fields):
        grid_data, grid = self.get_image()
        assert np.shape(data)[:3] == grid_data.shape[:3] and np.allclose(affine, grid)
        self.n += 1
        lid = "layer-%d" % self.n
        self.items[lid] = dict(fields, data=np.array(data), names={}, colors={},
                               affine=np.array(affine))
        self.added.add(lid)
        return lid

    def put(self, data, affine, name, names=None, transform=None):
        """A label layer that is not of the window, on any grid: drawn, an atlas or a file."""
        self.n += 1
        lid = "layer-%d" % self.n
        self.items[lid] = dict(name=name, kind="label", data=np.array(data), names={}, colors={},
                               affine=np.array(affine), own=dict(names or {}), transform=transform)
        return lid

    def remove_overlay(self, lid):
        if lid not in self.added:
            raise ValueError("layer_id: got %r, expected an overlay added through this handle" % lid)
        self.added.remove(lid)
        del self.items[lid]

    def set_overlay(self, lid, **fields):
        self.items[lid].update(fields)

    def list_layers(self):
        return [SimpleNamespace(id=k, name=v["name"], kind=v["kind"], affine=v["affine"])
                for k, v in self.items.items()]

    def get_overlay_array(self, lid, copy=True):
        return self.items[lid]["data"].copy()

    def label_table(self, lid):
        values = np.unique(self.items[lid]["data"])
        names = {**self.items[lid].get("own", {}), **self.items[lid]["names"]}
        return {int(v): {"name": names.get(int(v), "r%d" % v), "rgb": (int(v), 0, 0)}
                for v in values if v}

    def set_label_name(self, lid, index, name):
        self.items[lid]["names"][index] = name

    def set_label_color(self, lid, index, rgb):
        self.items[lid]["colors"][index] = tuple(rgb)

    def named(self, name):
        return [v for v in self.items.values() if v["name"] == name]


class Registration:
    def __init__(self, api):
        self.api, self.layer = api, None

    def get_transform(self, lid):
        return self.api.layers.items[lid].get("transform")

    def enter(self, layer):
        assert layer in self.api.layers.items
        self.layer = layer

    def finish(self, applied, transform=None):
        layer, self.layer = self.layer, None
        self.api.events.emit("registration_finished", layer_id=layer, applied=applied,
                             transform=transform)

    def cancel(self):
        self.finish(False)


class StepsAPI(FakeAPI):
    def __init__(self, path, scan_id=12, tr=2.0):
        super().__init__(path, scan_id, tr)
        self.trs[15] = tr
        self.data, self.shown = series(), None
        self.layers, self.registration = Layers(self), Registration(self)
        self.view.space, self.view.crosshair = "subject_ras", (12, 12, 4)
        self.underlay = None
        self.series_threads, self.logged = [], []

    def log(self, text, level="INFO", source=None):
        self.logged.append(text)

    def turned(self, data):
        """``data`` as the viewer shows it in its space: RAS voxel order."""
        return window_model._canonical(data, SPACES[self.view.space] @ AFFINE)

    def get_series(self):
        self.series_threads.append(threading.current_thread())
        return self.turned(self.data)

    def show_derived(self, data, affine, *, name, tr=None):
        self.shown = window_model._canonical(data, affine)
        self.derived_name, self.derived_tr = name, tr
        self.events.emit("viewer_ready")

    def close_derived(self):
        self.shown, self.derived_name = None, None
        self.events.emit("viewer_ready")


def install(monkeypatch, path, tmp_path):
    """The fake study of ``path`` with image data; returns the threads that read images."""
    import brkraw

    threads = []

    def load(folder):
        loader = FakeLoader(STUDY)
        for sid, scan in loader.avail.items():
            def data(reco_id, sid=sid):
                threads.append((sid, threading.current_thread()))
                return body() if sid == 5 else series()

            scan.get_dataobj = data
            scan.get_affine = lambda reco_id, space=None: SPACES[space or "subject_ras"] @ AFFINE
            scan.file_acqp = {"ACQ_obj_order": ORDER}
        return loader

    monkeypatch.setattr(brkraw, "load", load)
    monkeypatch.setattr(window_model, "_cache_root", lambda: str(tmp_path / "cache"))
    return threads


def predict(image, affine, *, model, device="cpu", cancel=None, progress=None, species=""):
    return image > 50, {"model": model, "device": device}


def stand_ins(monkeypatch, tmp_path, problem=""):
    """niseg with two models and a library with one atlas of the rat."""
    import nibabel as nib

    # the made brain has 91 mm3: every mask of it fits a rat, only the whole one a mouse
    monkeypatch.setattr(window_model, "BRAIN_MM3", {"rat": (50.0, 150.0, "made"),
                                                    "mouse": (85.0, 150.0, "made")})

    monkeypatch.setattr(niseg, "available", lambda: (True, ""))
    monkeypatch.setattr(niseg, "models", lambda: [("unet/r2", "unet", "", ""),
                                                  ("unet/r1", "unet", "", "rat_v1")])
    monkeypatch.setattr(niseg, "predict", predict)
    files = {}
    for name, data in (("mask", (body() > 0).astype(np.uint8)), ("labels", labels())):
        files[name] = tmp_path / (name + ".nii.gz")
        nib.save(nib.Nifti1Image(data, AFFINE), str(files[name]))
    entries = [templates.Entry("rat", "WHS", "1", ("regions",), True, "rat  WHS  1"),
               templates.Entry("mouse", "bad", "1", (), False, "mouse  bad  1", "no mask")]
    regions = (templates.Region(1, "cortex", "#ff0000", None),
               templates.Region(2, "thalamus", "#00ff00", None),
               templates.Region(3, "nowhere", None, None))

    def chosen(name, species=None, version=None, atlas=None, root=None):
        named = regions if atlas != "other" else (templates.Region(1, "left", None, None),)
        return SimpleNamespace(label_path=files["labels"], mask_path=files["mask"],
                               labels=named)

    monkeypatch.setattr(templates, "available", lambda: True)
    monkeypatch.setattr(templates, "choices", lambda species=None, root=None: list(entries))
    monkeypatch.setattr(templates, "chosen", chosen)
    return files


TEMPLATE = "tmpl:rat|WHS|1|regions"


@pytest.fixture
def opened(monkeypatch, tmp_path):
    path = str(tmp_path / "study")
    threads = install(monkeypatch, path, tmp_path)
    stand_ins(monkeypatch, tmp_path)
    api = StepsAPI(path)
    model = FmriModel(FakeApp(api))
    model.attach()
    model.wait()
    model.load_sources()
    model.wait()
    yield model, api, threads
    model.close()


def step_one_state(model):
    """The state of step 1 that the list shows for the shown scan."""
    return next(r for r in model.rows() if r["key"] == model.key)["steps"]["mask_atlas"]


def done(model, call, *args):
    call(*args)
    model.wait()
    assert model.message2 == "" or call.__name__ == "run_preprocess", model.message2


def go(model, step, shared=False):
    """Open a step of the shown scan as a user does: reset it, or lock what comes before it."""
    held = model._loaded.steps
    if held.status(model.key, "t2a" if shared else step) == LOCKED:
        assert model.reset(step, shared) == ""
    for earlier in STEPS[:STEPS.index(step)]:
        if earlier in window_lock.MODES or held.status(model.key, earlier) == LOCKED:
            continue
        if earlier == "mask" and model._loaded.master is None:
            assert model.pass_over() == ""
        elif earlier == "atlas" and model.atlas() is None:
            model.choose_atlas("none")
        else:
            assert model.continue_step(earlier) == "", earlier


def with_mask(model, source="niseg:unet/r1", path=None):
    go(model, "mask")
    model.make_mask(source, path)
    model.wait()


def test_anatomy_list_and_first_choice(opened):
    model, api, threads = opened
    options = model.anatomy_options()
    assert [v for v, _ in options] == ["scan:5:1", "mean"]
    assert options[-1][1] == "mean of this scan" and model.anatomy() == "mean"
    api.underlay = {"scan_id": 5, "reco_id": 1}
    assert model.anatomy() == "scan:5:1"
    assert [label.split()[0] for _, label in model.scans()] == ["12", "15"]
    with_mask(model)
    assert model._loaded.master.anat == "scan:5:1"
    anatomy = [t for sid, t in threads if sid == 5]
    assert anatomy and all(t is not threading.main_thread() for t in anatomy)


def test_view_turn_finds_a_turned_world_and_the_slice_axis():
    raw = body()
    turn = np.diag([-1.0, 1.0, -1.0, 1.0])
    view, affine = window_model._canonical(raw, turn @ AFFINE)
    world, axis, flipped = window_model.view_turn(raw, AFFINE, view, affine)
    assert np.allclose(world, turn) and axis == 2 and flipped


def test_mask_choices_and_missing_niseg(opened, monkeypatch):
    model, api, _ = opened
    assert [t for _, t in model.mask_options()] == ["niseg: rat_v1", "niseg: unet r2", "File...",
                                                     "No mask, no atlas"]
    monkeypatch.setattr(niseg, "available", lambda: (False, niseg.DISABLED_MSG))
    model.sources = None
    model.load_sources()
    model.wait()
    assert [t for _, t in model.mask_options()] == ["File...", "No mask, no atlas"]
    assert model.sources["niseg_line"] == "Requires: niseg"
    assert any(niseg.DISABLED_MSG in line for line in api.logged)


@pytest.fixture
def sources_view(opened, monkeypatch):
    """The two widgets below the source menus, without a Tk root or display."""
    from brkraw_fmri.window_steps import StepBodies

    view = StepBodies()
    view.model, view.root, view.closed = opened[0], object(), False
    view.source_lines, view.niseg_button = SimpleNamespace(), SimpleNamespace()
    view._set_line = lambda widget, text: setattr(widget, "text", text)
    view.more1_open = False
    view.model.on_change = view.refresh = view._refresh_sources
    monkeypatch.setattr(window_model, "_niseg_settings", lambda: {"model": "", "device": "cpu"})
    monkeypatch.setattr(niseg, "device_problem", lambda device: "")
    view.refresh()
    return view


def test_niseg_plugin_manager_and_sources(sources_view, monkeypatch):
    from brkraw_fmri import window_steps

    view, model = sources_view, sources_view.model
    assert not view.niseg_button.text  # installed with models
    installed, runs = False, []
    monkeypatch.setattr(niseg, "available", lambda: (installed, "" if installed else niseg.DISABLED_MSG))
    monkeypatch.setattr(niseg, "models", lambda: list(runs))
    opened, raised, invalidated = [], [], []
    manager = SimpleNamespace(winfo_exists=lambda: True, lift=lambda: raised.append(True))

    def bind(event, callback, add):
        assert event == "<Destroy>" and add == "+"
        manager.gone = callback

    def show(parent, *, on_changed, kinds):
        assert parent is view.root and kinds == ["companion"]
        opened.append(parent)
        manager.changed = on_changed
        return manager

    manager.bind = bind
    monkeypatch.setitem(sys.modules, "brkraw_viewer.ui.windows.plugin_manager",
                        SimpleNamespace(open_plugin_manager=show))
    monkeypatch.setattr(window_steps, "importlib", SimpleNamespace(
        invalidate_caches=lambda: invalidated.append(True)))
    model.sources = None
    model.load_sources()
    model.wait()
    assert view.source_lines.text == "Requires: niseg"
    assert view.niseg_button.text == "Install niseg..." and not opened
    view._on_niseg()
    view._on_niseg()
    assert opened == [view.root] and raised == [True]
    manager.gone(SimpleNamespace(widget=object()))  # a child of the manager
    assert not invalidated
    manager.changed()
    model.wait()
    assert view.source_lines.text == "Restart the viewer to use niseg"
    installed = True
    manager.changed()
    model.wait()
    assert view.niseg_button.text == "Add model..." and view.source_lines.text == Say.NO_MODEL
    runs.append(("unet/r1", "unet", "", "rat_v1"))
    manager.changed()
    model.wait()
    assert not view.niseg_button.text and model.mask_options()[0][0] == "niseg:unet/r1"
    installed = False
    manager.changed()
    model.wait()
    assert view.source_lines.text == "Requires: niseg"
    installed = True
    manager.gone(SimpleNamespace(widget=manager))
    model.wait()
    assert len(invalidated) == 5 and not view.niseg_button.text
    assert view._plugin_manager is None


def test_niseg_without_plugin_manager(sources_view, monkeypatch):
    view = sources_view
    monkeypatch.setitem(sys.modules, "brkraw_viewer.ui.windows.plugin_manager", None)
    monkeypatch.setattr(niseg, "available", lambda: (False, niseg.DISABLED_MSG))
    view.model.sources = None
    view.model.load_sources()
    view.model.wait()
    view._on_niseg()
    assert "pip install niseg" in view.source_lines.text


def test_late_source_list_cannot_undo_a_newer_refresh(opened, monkeypatch):
    model, _, _ = opened
    jobs = []
    monkeypatch.setattr(model, "run", lambda text, loaded, work, done: jobs.append((work, done)))
    model.sources = None
    model.load_sources(after_install=True)
    model.sources = None  # manager closed before the first result arrived
    model.load_sources()
    (first, finish_first), (last, finish_last) = jobs
    monkeypatch.setattr(niseg, "available", lambda: (False, niseg.DISABLED_MSG))
    finish_last(last(threading.Event()), None)
    finish_first(first(threading.Event()), None)
    assert model.sources["niseg_line"] == "Requires: niseg"


@pytest.mark.parametrize("outcome, wanted", [
    ("success", ""), ("exists", ""), ("bad", ""), ("bad", "absent"), ("cancel", ""),
])
def test_add_niseg_model(sources_view, monkeypatch, outcome, wanted):
    from zipfile import BadZipFile

    from brkraw_fmri import window_steps

    view, model = sources_view, sources_view.model
    runs, calls = [], []

    def choose(*, parent, title, filetypes):
        assert parent is view.root and filetypes[0][1] == "*.zip"
        return "" if outcome == "cancel" else "model.zip"

    def import_run(path):
        calls.append((path, threading.current_thread()))
        if outcome == "bad":
            raise BadZipFile("bad zip\nno model")
        runs.append(("unet/r1", "unet", "", "rat_v1"))
        if outcome == "exists":
            raise FileExistsError(path)

    monkeypatch.setattr(window_steps.filedialog, "askopenfilename", choose)
    monkeypatch.setitem(sys.modules, "niseg.models.package", SimpleNamespace(import_run=import_run))
    monkeypatch.setattr(niseg, "models", lambda: list(runs))
    monkeypatch.setattr(window_model, "_niseg_settings", lambda: {"model": wanted, "device": "cpu"})
    model.sources = None
    model.load_sources()
    model.wait()
    assert view.niseg_button.text == "Add model..." and not calls
    original, before = model.sources, dict(model.sources)
    view._on_niseg()
    if outcome == "cancel":
        assert not calls and not model.busy and model.sources is original and model.sources == before
        return
    model.wait()
    assert model.sources is not original and model.sources["ready"]
    ((path, thread),) = calls
    assert path == "model.zip" and thread is not threading.current_thread()
    if outcome == "bad":
        lines = [Say.NO_MODEL]
        if wanted:
            lines.append("Model of the settings: not installed: absent")
        assert view.source_lines.text.splitlines() == lines + ["Could not add niseg model: bad zip no model"]
        assert view.niseg_button.text == "Add model..."
    else:
        assert not view.niseg_button.text and not view.source_lines.text
        assert model.mask_options()[0] == ("niseg:unet/r1", "niseg: rat_v1")


@pytest.mark.parametrize("outcome", ["success", "bad zip", "another study", "closed"])
def test_cancel_add_niseg_model(sources_view, monkeypatch, tmp_path, outcome):
    from zipfile import BadZipFile

    view, model = sources_view, sources_view.model
    started, release = threading.Event(), threading.Event()
    runs, calls = [], []

    def import_run(path):
        calls.append(path)
        started.set()
        assert release.wait(10)
        if outcome == "bad zip":
            raise BadZipFile("broken archive")
        runs.append(("unet/r1", "unet", "", "rat_v1"))

    monkeypatch.setitem(sys.modules, "niseg.models.package", SimpleNamespace(import_run=import_run))
    monkeypatch.setattr(niseg, "models", lambda: list(runs))
    model.sources = None
    model.load_sources()
    model.wait()
    assert view.niseg_button.text == "Add model..."
    model.add_niseg_model("model.zip")
    try:
        assert started.wait(5)
        model.cancel()
        model.load_sources()  # even a refresh must wait for the import
        assert not model.busy and not view.niseg_button.text
        model.add_niseg_model("second.zip")
        if outcome == "another study":
            model.api.open_study(str(tmp_path / "other"), 12)
        elif outcome == "closed":
            model.close()
        before = dict(model.sources)
    finally:
        release.set()
        model.wait()
    assert calls == ["model.zip"]
    if outcome == "bad zip":
        assert view.source_lines.text == Say.NO_MODEL
        assert view.niseg_button.text == "Add model..."
        assert not any("broken archive" in line for line in model.api.logged)
    elif outcome == "success":
        assert model.mask_options()[0] == ("niseg:unet/r1", "niseg: rat_v1")
        assert not view.niseg_button.text
    else:
        assert model.sources == before and not model.message1
        if outcome == "another study":
            model.load_sources()
            model.wait()
            assert model.mask_options()[0][0] == "niseg:unet/r1"


def test_cancel_still_discards_other_jobs(opened):
    model, _, _ = opened
    results = []
    model.run("Other work", None, lambda stop: stop.wait(5),
              lambda result, error: results.append(result))
    model.cancel()
    model.wait()
    assert not results and not model.busy and model.status == Say.CANCELED


@pytest.mark.parametrize("wanted, first", [("", "r2"), ("absent", "r2"), ("rat_v1", "r1")])
def test_trained_model_preset(opened, monkeypatch, wanted, first):
    model, _, _ = opened
    monkeypatch.setitem(niseg.TRAINED_ON, "r2", ("LAS", 25.6, "made"))
    monkeypatch.setattr(window_model, "_niseg_settings", lambda: {"model": wanted, "device": "cpu"})
    model.sources = None
    model.load_sources()
    model.wait()
    go(model, "mask")
    assert model.mask_options()[0][0] == "niseg:unet/" + first
    assert model.mask_preset() == model.mask_options()[0]
    assert model.sources["niseg_line"] == (
        "Model of the settings: not installed: absent" if wanted == "absent" else "")


def test_mask_file_must_be_on_the_grid(opened, tmp_path):
    import nibabel as nib

    model, api, _ = opened
    other = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.uint8), np.eye(4)), str(other))
    with_mask(model, "file", str(other))
    assert model._loaded.master is None and model.message1 == Say.MASK_GRID == model.mask_note
    (line,) = [text for text in api.logged if "mask file is on another grid" in text]
    assert line.startswith("The mask was not made: ") and "4 x 4 x 4" in line and "mm apart" in line
    with_mask(model, "file", str(tmp_path / "mask.nii.gz"))
    assert np.array_equal(model._loaded.master.mask, body() > 0)


def test_one_mask_for_the_study_and_one_outline(opened):
    model, api, _ = opened
    with_mask(model)
    first = model._loaded.master.id
    assert model._loaded.study.master()["master"] == first
    assert len(api.layers.named("Brain mask")) == 1
    with_mask(model)
    api.look_at(15)
    assert len(api.layers.named("Brain mask")) == 1 and len(api.layers.items) == 1
    outline = api.layers.named("Brain mask")[0]
    assert outline["borders"] and not outline["fill"]


def test_atlas_choices(opened, monkeypatch):
    model, api, _ = opened
    assert model.species_options() == ["mouse", "rat"]
    options = model.atlas_options()
    assert options[0] == (TEMPLATE, "rat  WHS  1  regions", True)
    assert options[1] == ("", "mouse  bad  1 (no mask)", False)
    assert [v for v, _, _ in options[-2:]] == ["file", "none"]
    go(model, "mask")
    model.set_species("Rat")
    assert len(model.atlas_options()) == 3
    assert FmriModel(FakeApp(None)).species == "rat"  # remembered
    model.set_species("fish")
    assert model.atlas_line() == model.atlas_line() == Say.NO_TEMPLATE
    assert sum("No template for fish" in text for text in api.logged) == 1  # not at every look
    monkeypatch.setattr(templates, "available", lambda: False)
    model.sources = None
    model.load_sources()
    model.wait()
    assert model.atlas_line() == Say.NO_TMPL
    assert sum("pip install brkraw-tmpl" in text for text in api.logged) == 1
    assert [v for v, _, _ in model.atlas_options()] == ["file", "none"]


def aligned(model):
    with_mask(model)
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    assert model.atlas_alignment() == ("white", "not aligned", True)
    model.auto_atlas()
    model.wait()


def test_automatic_atlas_and_step_done(opened):
    model, api, _ = opened
    aligned(model)
    color, number, _ = model.atlas_alignment()
    assert color == "green" and number.startswith("overlap 0.9") or number == "overlap 1.00"
    (layer,) = api.layers.named("Atlas")
    assert layer["kind"] == "label" and layer["names"] == {1: "cortex", 2: "thalamus"}
    assert layer["colors"][1] == (255, 0, 0)
    # "nowhere" is in the table and on no voxel
    assert step_one_state(model) == "look at it" and "nowhere" in model.step_one_text
    go(model, "preprocess")  # "Confirm": the reasons are recorded
    assert "nowhere" in model.session.step("mask_atlas")["messages"][-1]
    assert model.session.state("mask_atlas") == "look at it"
    api.look_at(15)
    assert step_one_state(model) == "look at it"
    assert model.session.state("mask_atlas") == "not done"  # not looked at on this scan yet
    assert len(api.layers.named("Atlas")) == 1


def test_a_reset_of_the_mask_takes_the_results_of_all_scans(opened, tmp_path):
    model, api, _ = opened
    aligned(model)
    rest_run(model)
    first = model.session
    api.look_at(15)
    smaller = np.zeros(SHAPE, np.uint8)
    smaller[8:16, 8:16, 2:6] = 1
    import nibabel as nib

    nib.save(nib.Nifti1Image(smaller, AFFINE), str(tmp_path / "small.nii.gz"))
    with_mask(model, "file", str(tmp_path / "small.nii.gz"))
    assert first.state("preprocess") == "not done" and first.state("mask_atlas") == "not done"
    assert not run_folders(tmp_path)


def shift(x):
    out = np.eye(4)
    out[0, 3] = x
    return out


def test_by_hand_and_back(opened):
    model, api, _ = opened
    aligned(model)
    before = model._loaded.t2a["matrix"]
    go(model, "align")
    model.by_hand("atlas")
    model.wait()
    assert model.hand and api.derived_name == "Anatomy"
    assert api.layers.named("Atlas (to move)")
    api.registration.finish(False, shift(5))  # Cancel changes nothing
    assert model.hand is None and api.derived_name is None
    assert model._loaded.t2a["matrix"] is before
    for step in (shift(2.0), shift(-2.0)):  # there and back
        go(model, "align")
        model.by_hand("atlas")
        model.wait()
        api.registration.finish(True, step)
        found = model._loaded.t2a
        assert found["how"] == "by hand"
        if step[0, 3] > 0:
            assert np.allclose(found["matrix"], step @ before)
            assert model._facts(model.key)["atlas"] < 0.8
            assert model.atlas_alignment()[0] == "orange"
    assert np.allclose(found["matrix"], before)
    assert not api.layers.named("Atlas (to move)")


def test_scan_to_anatomy_by_hand_then_automatic(opened, monkeypatch):
    from brkraw_fmri import preprocess, resample

    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    assert model.scan_alignment()[1].startswith("not moved")
    go(model, "align")
    model.by_hand("scan")
    model.wait()
    api.registration.finish(True, shift(1.0))
    assert model.scan_alignment()[1] == "moved 1.00 mm"
    calls = []
    real = resample.mask_affine

    def spy(moving, moving_affine, fixed, fixed_affine, model="affine"):
        calls.append((moving_affine, model))
        return real(moving, moving_affine, fixed, fixed_affine, model=model)

    def never(*args, **kwargs):
        raise AssertionError("the intensity mask is not used")

    monkeypatch.setattr(resample, "mask_affine", spy)
    monkeypatch.setattr(preprocess, "intensity_mask", never)
    go(model, "align")
    model.auto_scan()
    model.wait()
    assert np.allclose(calls[0][0], shift(1.0) @ AFFINE), "it starts from the place set by hand"
    assert calls[0][1] == "rigid"
    assert "overlap" in model.scan_alignment()[1] and model.scan_auto_note() == ""


def test_mean_anatomy_needs_no_scan_alignment(opened):
    model, _, _ = opened
    with_mask(model)
    assert model.scan_alignment() == ("white", "the same image", False)


def test_fields_of_step_two(opened):
    model, _, _ = opened
    go(model, "preprocess")
    fields = model.fields()
    assert fields["motion"] and not fields["motion_on"] and not fields["global_signal"]
    assert fields["filter_kind"] == "band"
    assert model.settings_mapping()["slice_times"] is None
    assert model.slice_order() == "from the scan"
    assert model.set_field("slice_on", True) == ""
    mapping = model.settings_mapping()
    assert mapping["slice_times"][ORDER[1]] == pytest.approx(2.0 / 8)
    assert model.set_field("low", "9")  # above half the sampling rate
    assert model.fields()["low"] != 9
    assert model.set_field("filter_kind", "none") == ""
    assert model.settings_mapping()["low"] is None
    left, _ = model.estimate()
    started = time.time()
    assert model.set_field("motion_on", True) == "" and model.set_field("motion_model", 24) == ""
    changed, _ = model.estimate()
    assert time.time() - started < 1.0 and changed != left and changed.startswith("about ")
    assert model.set_field("notch_on", True) == ""
    assert model.estimate() == ("not known", ("Requires: notch frequency",))
    api_key = model.key
    model.choose(model.scans()[1][0])
    assert model.fields()["motion_model"] == 6
    model.choose(api_key)
    assert model.fields()["motion_model"] == 24  # kept per scan


def test_motion_file_par_has_the_rotations_first(tmp_path):
    params = 0.001 * np.random.default_rng(3).normal(size=(VOLUMES, 6))
    text, par = tmp_path / "motion.txt", tmp_path / "motion.PAR"
    np.savetxt(str(text), params)
    np.savetxt(str(par), params[:, [3, 4, 5, 0, 1, 2]])
    assert np.array_equal(window_model.read_motion_file(str(par)), window_model.read_motion_file(str(text)))
    degrees = np.zeros((VOLUMES, 6))
    degrees[:, 0] = 2.0
    np.savetxt(str(par), degrees)
    with pytest.raises(ValueError, match="radians"):
        window_model.read_motion_file(str(par))


def test_an_error_of_a_motion_file_names_its_columns(tmp_path):
    for name, columns, rotations in (("m.txt", "tx ty tz in mm, rx ry rz", "columns 4 to 6"),
                                     ("m.par", "rx ry rz in radians, then tx ty tz",
                                      "columns 1 to 3 of a .par file")):
        path = tmp_path / name
        path.write_text("0 0 0 0 0\n" * 3)
        with pytest.raises(ValueError) as short_one:
            window_model.read_motion_file(str(path))
        assert columns in whole(reason(short_one.value))
        rows = np.zeros((3, 6))
        rows[:, 0 if name.endswith(".par") else 3] = 2.0
        np.savetxt(str(path), rows)
        with pytest.raises(ValueError) as short_one:
            window_model.read_motion_file(str(path))
        assert rotations in whole(reason(short_one.value))


def test_a_par_file_says_how_it_was_read(opened, tmp_path):
    model, _, _ = opened
    go(model, "preprocess")
    text, par = tmp_path / "motion.txt", tmp_path / "motion.par"
    text.write_text("0 0 0 0 0 0\n" * VOLUMES)
    par.write_text("0 0 0 0 0 0\n" * VOLUMES)
    for path, note in ((par, motion.PAR_NOTE), (text, ""), (par, motion.PAR_NOTE)):
        model.set_motion_file(str(path))
        assert model.motion_file_note() == note
    model.set_motion_file(None)
    assert model.motion_file_note() == ""


def test_the_motion_corrected_series_is_shown_after_a_run_with_more_on(opened):
    model, api, _ = opened
    go(model, "preprocess")
    assert model.motion_requires() == "Requires: 2 Preprocess"
    assert model.set_field("smooth_mm", "1") == ""
    done(model, model.run_preprocess)
    assert model.motion_requires() == "", model.message2
    done(model, model.show_motion)
    assert model.shown_motion() and not model.shown_result() and model.message2 == ""
    meta = json.loads(Path(model.session.step("preprocess")["files"][0]).with_suffix(
        ".json").read_text())
    expected = steps.motion_corrected(
        series(), AFFINE, steps.PreprocessSettings.from_mapping(meta["record"]["settings"]),
        np.asarray(meta["record"]["motion"], dtype=float)).astype(np.float32)
    assert np.allclose(api.shown[0], expected) and api.derived_tr == 2.0
    model.show_result()  # one after the other
    assert model.shown_result() and not model.shown_motion()
    done(model, model.show_motion)
    model.close_motion()
    assert api.derived_name is None
    done(model, model.show_motion)
    model.set_field("smooth_mm", "0.5")  # the result goes, and its series with it
    assert api.derived_name is None and model.motion_requires() == "Requires: 2 Preprocess"


def test_no_motion_corrected_series_without_motion_correction(opened):
    model, api, _ = opened
    go(model, "preprocess")
    assert model.set_field("motion", False) == ""
    done(model, model.run_preprocess)
    assert model.motion_requires() == "Requires: motion correction (step 2)"
    model.show_motion()
    assert api.derived_name is None and not model.busy


def test_step_three_has_the_motion_and_plots_it(opened, tmp_path):
    model, api, _ = opened
    plotted = []
    api.plots = SimpleNamespace(show=lambda *args, **more: plotted.append((args, more)))
    go(model, "preprocess")
    rows = np.zeros((VOLUMES, 6))  # rotations first
    rows[1] = [0.01, 0.0, 0.0, 0.2, 0.0, -0.1]
    par = tmp_path / "motion.par"
    np.savetxt(str(par), rows)
    model.set_motion_file(str(par))
    done(model, model.run_preprocess)
    assert not model.can_plot_motion()  # no report yet
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:  # a result to look at
        assert model.continue_step("preprocess") == ""
    done(model, model.run_qc)
    report = model.qc_report()
    assert report is not None, model.message3
    degrees = float(np.degrees(0.01))
    found = {name: (unit, low, high) for name, unit, low, high in report.motion_ranges()}
    assert found["tx"] == ("mm", 0.0, pytest.approx(0.2))
    assert found["tz"] == ("mm", pytest.approx(-0.1), 0.0)
    assert found["rx"] == ("deg", 0.0, pytest.approx(degrees))
    lines = model.qc_lines()
    assert "Translation (mm): tx 0 to 0.2, ty 0 to 0, tz -0.1 to 0" in lines
    assert "Rotation (deg): rx 0 to %.2g" % degrees in lines and motion.PAR_NOTE in lines
    assert report.curves["parameters"]["translations"].shape == (VOLUMES, 3)
    model.plot_motion()
    (args, more), = plotted
    assert args[1] == list(range(VOLUMES)) and [e["name"] for e in args[2]] == [
        "tx (mm)", "ty (mm)", "tz (mm)", "rx (deg)", "ry (deg)", "rz (deg)"]
    assert args[2][3]["mean"][1] == pytest.approx(degrees) and more["window"] == "motion"
    del api.plots
    model.plot_motion()
    assert model.message3 == "Requires: a viewer with a plot window"


def test_motion_file(opened, tmp_path):
    model, _, _ = opened
    go(model, "preprocess")
    good = tmp_path / "motion.txt"
    good.write_text("tx ty tz rx ry rz\n" + "0 0 0 0 0 0\n" * VOLUMES)
    model.set_motion_file(str(good))
    assert model.motion_file() == str(good) and model.message2 == ""
    bad = tmp_path / "bad.txt"
    bad.write_text("0 0 0 0 0 0\n" * 3)
    model.set_motion_file(str(bad))
    assert "3 rows" in model.message2 and model.motion_file() == str(good)


def test_run_writes_float32_shows_and_closes(opened):
    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    api.series_threads.clear()
    done(model, model.run_preprocess)
    assert model.session.state("preprocess") in ("done", "look at it"), model.message2
    files = model.session.step("preprocess")["files"]
    meta = json.loads(Path(files[0]).with_suffix(".json").read_text())
    assert meta["form"] == "float32" and Held.open(files[0]).dtype == np.float32
    assert "cache" in files[0]
    assert api.series_threads == [threading.main_thread()]
    assert model.can_show()
    model.show_result()
    assert api.derived_name == "Preprocessed" and api.derived_tr == 2.0
    model.close_result()
    assert api.derived_name is None
    assert model.set_tr("3", model.key) != "" and model.can_show()  # it is locked
    model.set_field("smooth_mm", "1")
    assert model.session.state("preprocess") == "not done" and not model.can_show()
    assert not Path(files[0]).exists()
    done(model, model.run_preprocess)
    go(model, "scan")
    assert not model.can_show() and model.fields()["smooth_mm"] == 1
    assert model.set_tr("3", model.key) == ""


@pytest.mark.parametrize("how", ["cancel", "other scan", "other settings"])
def test_a_run_is_taken_unless_it_is_canceled(opened, monkeypatch, how):
    model, api, _ = opened
    go(model, "preprocess")
    release = threading.Event()
    real = steps.preprocess_files

    def slow(*args, **kwargs):
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(steps, "preprocess_files", slow)
    first = model.session
    model.run_preprocess()
    assert first.state("preprocess") == "running"
    if how == "cancel":
        started = time.time()
        model.cancel()
        assert time.time() - started < 1 and not model.busy
    elif how == "other scan":
        api.look_at(15)
    else:  # refused while it runs
        assert model.set_field("smooth_mm", "1") != "" and model.fields()["smooth_mm"] == 0.5
    release.set()
    model.wait()
    assert (first.state("preprocess") == "not done") == (how == "cancel")
    assert (first.key in model._loaded.results) == (how != "cancel")


def test_preview_and_peaks(opened):
    model, api, _ = opened
    go(model, "preprocess")
    model.results_open = True
    model.preview()
    model.wait()
    data = model.preview_data
    assert data["at"] == (12, 12, 4) and data["before"].size == VOLUMES
    assert model.session.state("preprocess") == "not done"
    api.view.crosshair = (10, 12, 4)
    api.events.emit("crosshair_changed")
    model._preview_time = time.monotonic()
    model.preview_tick()  # too soon after the last one
    assert model.preview_data["at"] == (12, 12, 4)
    time.sleep(0.21)
    model.preview_tick()
    assert model.preview_data["at"] == (10, 12, 4)
    model.set_field("global_signal", True)
    model.preview()
    assert model.preview_data is None or "mask" in model.preview_line
    assert "Requires: brain mask (step 1)" in model.preview_line
    model.set_field("global_signal", False)
    api.data[12, 12, 4] += 30 * np.sin(2 * np.pi * 0.18 * 2.0 * np.arange(VOLUMES))
    api.view.crosshair = (12, 12, 4)
    model._preview_cache = {}
    model.set_field("smooth_mm", "0")
    found = []
    model.find_peaks(found.extend)
    model.wait()
    assert abs(found[0][0] - 0.18) < 0.02


def test_global_signal_is_computed_once(opened, monkeypatch):
    from brkraw_fmri import preprocess

    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    model.set_field("global_signal", True)
    calls = []
    real = preprocess.mask_mean
    monkeypatch.setattr(preprocess, "mask_mean",
                        lambda *a: calls.append(threading.current_thread()) or real(*a))
    model.results_open = True
    model.preview()
    model.wait()
    api.view.crosshair = (10, 12, 4)
    model.preview()
    assert model.preview_data["at"] == (10, 12, 4)
    assert len(calls) == 1 and calls[0] is not threading.main_thread()


def test_the_mask_mean_is_kept_per_scan(opened, monkeypatch):
    from brkraw_fmri import preprocess

    model, _, _ = opened
    with_mask(model)
    calls = []
    real = preprocess.mask_mean
    monkeypatch.setattr(preprocess, "mask_mean", lambda *a: calls.append(1) or real(*a))
    model.results_open = True
    first, second = model.key, model.scans()[1][0]
    for key, count in ((first, 1), (second, 2), (first, 2)):
        model.choose(key)
        model.wait()
        go(model, "preprocess")
        model.set_field("global_signal", True)
        model.preview()
        model.wait()
        assert model.preview_data is not None, model.preview_line
        assert len(calls) == count


@pytest.mark.parametrize("after, before", [(0.75, 0.5), (0.85, 0.9)])
def test_a_worse_automatic_scan_alignment_is_not_taken(opened, monkeypatch, after, before):
    from brkraw_fmri import resample

    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    model.by_hand("scan")
    model.wait()
    api.registration.finish(True, shift(1.0))
    kept = model._s2a(model.key)
    monkeypatch.setattr(resample, "mask_affine", lambda *a, **k: SimpleNamespace(
        matrix=shift(3.0), dice_before=before, dice_after=after, reasons=[]))
    go(model, "align")
    model.auto_scan()
    model.wait()
    assert model._s2a(model.key) is kept
    assert model.message1 == "Overlap: %.2f, needed: %.2f" % (after, max(0.8, before))
    (line,) = [text for text in api.logged if "was not taken" in text]
    assert "%.3f" % after in line and "%.3f" % before in line
    assert all(part.endswith(".") for part in line.splitlines())


def small_mask(tmp_path):
    import nibabel as nib

    mask = np.zeros(SHAPE, np.uint8)
    mask[10:14, 10:14, 2:6] = 1
    nib.save(nib.Nifti1Image(mask, AFFINE), str(tmp_path / "small.nii.gz"))
    return str(tmp_path / "small.nii.gz")


def test_automatic_scan_needs_a_niseg_mask(opened, tmp_path, monkeypatch):
    from brkraw_fmri import resample

    model, _, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model, "file", small_mask(tmp_path))
    note = model.scan_auto_note()
    assert "requires: mask of a niseg model" in note and "scanner position" in note
    monkeypatch.setattr(resample, "mask_affine", lambda *a, **k: pytest.fail("no search"))
    go(model, "align")
    model.auto_scan()
    model.wait()
    assert model.message1 == note and model.scan_alignment()[1].startswith("not moved")


def test_a_mask_far_from_the_template_volume(opened, tmp_path):
    model, api, _ = opened
    with_mask(model, "file", small_mask(tmp_path))
    assert model.mask_volume_text() == "8 mm3"  # 64 voxels of 0.125 mm3
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    template = "%.0f mm3" % ((body() > 0).sum() * VOXEL ** 3)
    small = Say.MASK_SIZE % "8"
    assert small in model.step_one_text and "probably wrong" not in model.step_one_text
    assert any("8 mm3" in text and template in text and "probably wrong" in text
               for text in api.logged)
    # said by the state before any alignment
    assert model.atlas_alignment()[1] == "not aligned"
    assert step_one_state(model) == "look at it"
    model.auto_atlas()
    model.wait()
    assert step_one_state(model) == "look at it"
    lines = model.step_one_text.splitlines()
    assert lines[0] == "Look at it:" and small in lines
    assert all(line.endswith(".") for line in lines[1:] if line[:9] not in (small[:9], "Overlap: "))


def rest_run(model):
    go(model, "preprocess")
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2


@pytest.mark.parametrize("what", ["scan", "atlas"])
def test_a_reset_of_an_alignment_takes_the_result(opened, what):
    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    if what == "atlas":
        aligned(model)
    else:
        with_mask(model)  # without any atlas
    rest_run(model)
    model.by_hand(what)
    assert model.hand is None and "Reset" in model.message1 and model.can_show()
    go(model, "align", shared=what == "atlas")
    assert model.session.state("preprocess") == "not done" and not model.can_show()
    model.by_hand(what)
    model.wait()
    api.registration.finish(True, shift(1.0))
    rest_run(model)


def test_an_unaligned_atlas_turns_step_one_back(opened):
    model, api, _ = opened
    aligned(model)
    assert step_one_state(model) == "look at it"
    go(model, "atlas")
    model.choose_atlas("tmpl:rat|WHS|1|other")
    model.wait()
    words = {part.key: word for part, _title, _color, word in model.parts()}
    assert words["mask_atlas"] == "not done"
    assert model.rows()[0]["steps"]["mask_atlas"] == "not done"
    assert not api.layers.named("Atlas")
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    assert model.atlas_alignment()[1] == "not aligned"  # the former place is not used again


def test_species_is_one_for_the_study(opened):
    model, api, _ = opened
    go(model, "mask")
    model.set_species("rat")
    api.look_at(15)
    assert model.species == "rat"
    go(model, "mask")
    model.set_species("mouse")
    api.look_at(12)
    assert model.species == "mouse"


def test_preview_uses_only_the_censor_list_of_the_same_settings(opened, monkeypatch):
    model, _, _ = opened
    go(model, "preprocess")
    assert model.set_field("spikes", True) == ""
    done(model, model.run_preprocess)
    used = []
    real = steps.preview

    def spy(*args, **kwargs):
        if "censor" in kwargs:
            used.append(kwargs["censor"])
        return real(*args, **kwargs)

    monkeypatch.setattr(steps, "preview", spy)
    model.results_open = True

    def look():
        model.preview()
        model.wait()
        return used[-1], model.preview_line

    censor, line = look()
    assert censor is not None and "No volumes are censored" not in line
    assert model.results_title() == "Preview: scan 12, voxel 12, 12, 4"
    # any other setting: the result and its list are gone, until the next run
    for name, other, back in (("fd_limit", "0.01", None), ("spikes", False, True),
                              ("smooth_mm", "1", None)):
        old = model.fields()[name]
        assert model.set_field(name, other) == ""
        censor, line = look()
        assert censor is None and "No volumes are censored" in line, name
        assert model.set_field(name, old if back is None else back) == ""
        assert look()[0] is None
        done(model, model.run_preprocess)
        assert look()[0] is not None


def test_cancel_ends_a_worker_that_asks(opened, monkeypatch):
    from brkraw_fmri import Cancelled

    model, _, _ = opened
    go(model, "preprocess")
    running = threading.Event()

    def asks(*args, cancel=None, **kwargs):
        running.set()
        while not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled("preprocess")

    monkeypatch.setattr(steps, "preprocess_files", asks)
    model.run_preprocess()
    assert running.wait(5)
    worker = model._threads[-1]
    model.cancel()
    worker.join(1.0)
    assert not worker.is_alive()
    model.wait()
    assert model.session.state("preprocess") == "not done"


def notched():
    """``body()`` with a notch on the side of high x and high y: no left-right symmetry."""
    out = _whole_body()
    out[15:, 12:] = 0.0
    return out


_whole_body = body


def shown_labels(api, turn):
    """(x in subject_ras of the voxels of label 1, of label 2) of the atlas layer."""
    (layer,) = api.layers.named("Atlas")
    affine = np.linalg.inv(turn) @ api.layers.get_image()[1]
    return tuple((np.argwhere(layer["data"] == n) @ affine[:3, :3].T + affine[:3, 3])[:, 0]
                 for n in (1, 2))


def assert_sides(api, turn, middle):
    left, right = shown_labels(api, turn)
    assert left.size and right.size
    assert np.median(left) < middle < np.median(right)
    assert (left < middle).mean() > 0.95 and (right > middle).mean() > 0.95


@pytest.fixture
def sided(monkeypatch, tmp_path):
    """``sided(space)``: a brain without left-right symmetry and an atlas of left (1) and right."""
    import sys

    affine = AFFINE.copy()
    affine[:3, 3] = (-4.0, -7.0, -1.5)  # off center
    monkeypatch.setattr(sys.modules[__name__], "AFFINE", affine)
    monkeypatch.setattr(sys.modules[__name__], "body", notched)
    models = []

    def build(space):
        path = str(tmp_path / "study")
        install(monkeypatch, path, tmp_path)
        files = stand_ins(monkeypatch, tmp_path)
        api = StepsAPI(path)
        api.view.space = space
        model = FmriModel(FakeApp(api))
        models.append(model)
        model.attach()
        model.wait()
        model.load_sources()
        model.wait()
        middle = float((affine @ [11.75, 0, 0, 1])[0])
        return model, api, files, middle

    yield build
    for model in models:
        model.close()


@pytest.mark.parametrize("space", sorted(SPACES))
@pytest.mark.parametrize("source", ["template", "file"])
def test_left_stays_left_in_every_space(sided, space, source):
    model, api, files, middle = sided(space)
    turn = SPACES[space]
    if source == "template":
        with_mask(model)
        go(model, "atlas")
        model.choose_atlas(TEMPLATE)
    else:
        with_mask(model, "file", str(files["mask"]))
        assert "fits scan 12 in subject_ras" in model.message1
        assert model._loaded.master is not None, model.message1
        go(model, "atlas")
        model.choose_atlas("file", str(files["labels"]))
    model.wait()
    atlas = model.atlas()
    assert np.allclose(model._orient(model.key)[0], turn)
    model.auto_atlas()
    model.wait()
    assert model._loaded.t2a["how"] == "automatic", model.message1
    assert_sides(api, turn, middle)
    start = model._loaded.t2a["matrix"]
    move = shift(0.5)  # in the shown world
    go(model, "align")
    model.by_hand("atlas")
    model.wait()
    assert model.hand, model.message1
    api.registration.finish(True, move)
    found = model._loaded.t2a["matrix"]
    assert np.allclose(found, np.linalg.inv(turn) @ move @ turn @ start)
    go(model, "align")
    model.by_hand("atlas")
    model.wait()
    api.registration.finish(True, np.linalg.inv(move))
    assert np.allclose(model._loaded.t2a["matrix"], start)
    assert_sides(api, turn, middle)


def test_changing_the_space_changes_nothing(sided):
    model, api, _, middle = sided("subject_ras")
    aligned(model)
    go(model, "preprocess")
    assert model.set_field("slice_on", True) == ""
    done(model, model.run_preprocess)
    states = dict(model.session.states())
    matrix = model._loaded.t2a["matrix"]
    master = model._loaded.master.id
    for space in ("scanner", "raw", "subject_ras"):
        api.view.space = space
        api.events.emit("viewer_ready")
        model.changed()
        assert model.session.states() == states, space
        assert_sides(api, SPACES[space], middle)
    assert model._loaded.master.id == master
    assert model._loaded.t2a["matrix"] is matrix


@pytest.mark.parametrize("space", ["scanner", "raw"])
def test_a_file_written_in_another_space_fits_by_index(sided, tmp_path, space):
    import nibabel as nib

    model, api, _, middle = sided("scanner")
    affine = SPACES[space] @ AFFINE
    nib.save(nib.Nifti1Image((body() > 0).astype(np.uint8), affine), str(tmp_path / "m.nii.gz"))
    nib.save(nib.Nifti1Image(labels(), affine), str(tmp_path / "l.nii.gz"))
    with_mask(model, "file", str(tmp_path / "m.nii.gz"))
    assert "fits scan 12 in %s" % space in model.message1
    master = model._loaded.master
    assert np.allclose(master.affine, AFFINE) and np.array_equal(master.mask, body() > 0)
    go(model, "atlas")
    model.choose_atlas("file", str(tmp_path / "l.nii.gz"))
    model.wait()
    assert "fits scan 12 in %s" % space in model.message1
    assert model.atlas_alignment()[1].startswith("on the grid of the image")
    assert_sides(api, SPACES["scanner"], middle)


def test_an_atlas_file_on_no_grid_is_not_aligned(opened, tmp_path):
    import nibabel as nib

    model, api, _ = opened
    with_mask(model)
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.int16), np.eye(4)), str(tmp_path / "a.nii.gz"))
    go(model, "atlas")
    model.choose_atlas("file", str(tmp_path / "a.nii.gz"))
    model.wait()
    assert model.message1 == Say.ATLAS_GRID
    assert any("fits no image of this study in any space" in text for text in api.logged)
    assert model.atlas_alignment() == ("white", "not aligned", True)
    assert not api.layers.named("Atlas")


def two_orders():
    """(values, affine, refs) of a file whose grid fits an image in two voxel orders."""
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[0, 3] = -0.5 * (SHAPE[0] - 1) / 2  # centered in x: the mirror has the same grid
    mask = (body() > 0).astype(float)
    mask[15:] = 0
    flip = np.eye(4)  # a copy with another voxel order along y: it is the grid of neither space
    flip[1, 1], flip[1, 3] = -1.0, SHAPE[1] - 1
    refs = [("scan 1", "anatomy", SHAPE,
             {space: SPACES[space] @ affine for space in SPACES})]
    return mask[:, ::-1], affine @ flip, refs


def test_a_file_that_fits_two_voxel_orders_is_refused(opened, tmp_path, monkeypatch):
    """K2: the atlas has its own short text; a mask file keeps the whole one, which names no atlas."""
    import nibabel as nib

    model, api, _ = opened
    fit, file = window_model._fit_file, two_orders()
    with pytest.raises(ValueError, match="left and right") as found:
        fit(*file)
    full = whole(reason(found.value))
    assert "in different voxel orders, so left and right cannot be told" in full
    nib.save(nib.Nifti1Image(labels(), AFFINE), str(tmp_path / "a.nii.gz"))
    go(model, "mask")
    with monkeypatch.context() as patch:
        patch.setattr(window_model, "_fit_file", lambda *_args: fit(*file))
        model.make_mask("file", str(tmp_path / "a.nii.gz"))
        model.wait()
    assert model._loaded.master is None and full in model.message1
    assert "Atlas" not in model.message1
    with_mask(model)
    go(model, "atlas")
    del api.logged[:]
    monkeypatch.setattr(window_model, "_fit_file", lambda *_args: fit(*file))
    model.choose_atlas("file", str(tmp_path / "a.nii.gz"))
    model.wait()
    assert model.message1 == Say.ATLAS_ORDER and model.atlas() is None
    assert [text for text in api.logged if "voxel orders" in text] == [
        "The atlas was not taken: " + full]


# -- R19 to R25 -----------------------------------------------------------------

def write_nifti(path, data):
    import nibabel as nib

    nib.save(nib.Nifti1Image(data, AFFINE), str(path))


def write_atlas(path, content):
    data = labels()
    if content == "B":
        data = np.where(data == 1, 2, np.where(data == 2, 1, 0)).astype(np.int16)
    write_nifti(path, data)


def write_table(path, content):
    names = ("alpha", "beta") if content == "A" else ("gamma", "delta")
    path.write_text("index\tname\n1\t%s\n2\t%s\n" % names)


def write_mask(path, content):
    mask = body() > 0
    if content == "B":
        mask = mask.copy()
        mask[:8] = False
    write_nifti(path, mask.astype(np.uint8))


def write_motion(path, content):
    rng = np.random.default_rng(3 if content == "A" else 4)
    params = 0.001 * rng.normal(size=(VOLUMES, 6))
    params[10 if content == "A" else 20, 0] += 2.0  # one volume to censor
    np.savetxt(str(path), params)


WRITERS = {"atlas": write_atlas, "table": write_table, "mask": write_mask, "motion": write_motion}


def files_in(folder, contents):
    folder.mkdir(exist_ok=True)
    out = {}
    for name, suffix in (("atlas", ".nii.gz"), ("table", ".tsv"), ("mask", ".nii.gz"),
                         ("motion", ".txt")):
        out[name] = folder / (name + suffix)
        WRITERS[name](out[name], contents.get(name, "A"))
    return out


def settle_preview(model):
    model.wait()
    for _ in range(3):
        if model._preview_due:
            model._preview_time = 0.0
            model.preview_tick()
            model.wait()


def settle_seed(model):
    """The seed map of the resting state, without its pause."""
    for _ in range(4):
        if model._rest_due:
            model._rest_time = 0.0
            model.rest_tick()
            model.wait()


def choose(model, files, what):
    if what in ("atlas", "table"):
        go(model, "atlas")
        model.choose_atlas("file", str(files["atlas"]), str(files["table"]))
    elif what == "mask":
        go(model, "mask")
        model.make_mask("file", str(files["mask"]))
    else:
        go(model, "preprocess")
        model.set_motion_file(str(files["motion"]))
    settle_preview(model)


def align_and_run(model):
    go(model, "align", shared=model._loaded.steps.status(model.key, "t2a") == LOCKED)
    model.auto_atlas()  # an atlas file on the grid of the scan too
    model.wait()
    rest_run(model)
    model.preview()
    settle_preview(model)


def prepared(model, files):
    go(model, "preprocess")
    model.results_open = True
    # 40 volumes are too short for the band filter and motion together
    for name, value in (("filter_kind", "none"), ("spikes", True), ("motion_on", True),
                        ("fd_limit", "1"), ("dvars_z", "20")):
        assert model.set_field(name, value) == ""
    for what in ("mask", "atlas", "motion"):
        choose(model, files, what)
    align_and_run(model)


def snapshot(model, api):
    layers = [(v["name"], v["data"].tobytes(), sorted(v["names"].items()),
               sorted(v["colors"].items())) for v in api.layers.items.values()]
    preview = model.preview_data
    if preview is not None:
        preview = (preview["before"].tobytes(), preview["after"].tobytes(), model.preview_line)
    censor = model._loaded.results.get(model.key, {}).get("censor")
    return {"layers": sorted(layers), "preview": preview,
            "censor": None if censor is None else np.asarray(censor).tolist(),
            "states": dict(model.rows()[0]["steps"])}


def fresh_model(tmp_path, name, files):
    api = StepsAPI(str(tmp_path / "study"))
    model = FmriModel(FakeApp(api))
    model.attach()
    model.wait()
    model.load_sources()
    model.wait()
    prepared(model, files)
    return model, api


@pytest.mark.parametrize("what", ["atlas", "table", "mask", "motion"])
def test_a_file_is_read_once_when_it_is_chosen(opened, tmp_path, what):
    model, api, _ = opened
    files = files_in(tmp_path / "chosen", {})
    prepared(model, files)
    assert model.preview_data is not None, model.preview_line
    before = snapshot(model, api)
    # replaced on disk, not chosen again: nothing changes
    WRITERS[what](files[what], "B")
    model.changed()
    model.preview()
    settle_preview(model)
    assert snapshot(model, api) == before
    other, other_api = fresh_model(tmp_path, "a", files_in(tmp_path / "a", {}))
    assert snapshot(model, api) == snapshot(other, other_api)
    other.close()
    # the same path chosen again: the new content, as a fresh model that got it
    choose(model, files, what)
    assert snapshot(model, api) != before
    align_and_run(model)
    other, other_api = fresh_model(tmp_path, "b", files_in(tmp_path / "b", {what: "B"}))
    assert snapshot(model, api) == snapshot(other, other_api)
    other.close()


@pytest.mark.parametrize("change", ["mask", "alignment"])
def test_a_reset_closes_the_preview_and_the_next_one_is_new(opened, tmp_path, change):
    model, api, _ = opened
    if change == "alignment":
        go(model, "mask")
        model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "preprocess")
    assert model.set_field("global_signal", True) == ""
    model.results_open = True
    model.preview()
    settle_preview(model)
    before = model.preview_data["after"]
    if change == "mask":
        write_mask(tmp_path / "m.nii.gz", "B")
        with_mask(model, "file", str(tmp_path / "m.nii.gz"))
        settle_preview(model)
    else:
        go(model, "align")
        model.by_hand("scan")
        model.wait()
        api.registration.finish(True, shift(2.0))
        settle_preview(model)
    assert not model.preview_on and model.preview_data is None
    go(model, "preprocess")
    model.preview()
    settle_preview(model)
    assert model.preview_data is not None, model.preview_line
    assert not np.allclose(model.preview_data["after"], before)


def test_automatic_atlas_starts_from_a_place_set_by_hand_only(opened, monkeypatch, tmp_path):
    model, api, _ = opened
    starts = []
    real = steps.align_atlas

    def spy(*args, start=None, **kwargs):
        starts.append(start)
        return real(*args, start=start, **kwargs)

    monkeypatch.setattr(steps, "align_atlas", spy)
    aligned(model)

    def again():
        go(model, "align")
        model.auto_atlas()
        model.wait()
        return starts[-1]

    assert starts == [None] and again() is None
    go(model, "align")
    model.by_hand("atlas")
    model.wait()
    api.registration.finish(True, shift(0.5))
    by_hand = model._loaded.t2a["matrix"]
    assert np.allclose(again(), by_hand)
    go(model, "align")
    model.by_hand("atlas")
    model.wait()
    api.registration.finish(True, shift(0.5))
    write_mask(tmp_path / "m.nii.gz", "B")
    with_mask(model, "file", str(tmp_path / "m.nii.gz"))
    assert again() is None


def test_a_file_converted_with_an_earlier_brkraw_fits():
    mask = (body() > 0).astype(float)
    mask[15:] = 0
    turned = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    refs = [("scan 1", "anatomy", SHAPE, {"subject_ras": AFFINE, "Biped": turned @ AFFINE})]
    values, affine, ref, words = window_model._fit_file(mask, turned @ AFFINE, refs)
    assert np.array_equal(values, mask) and np.allclose(affine, AFFINE)
    assert (ref, words) == ("anatomy", "scan 1, converted with an earlier brkraw")


@pytest.mark.parametrize("recorded", [None, "Quadruped"])
def test_the_earlier_affines_are_read_without_a_recorded_type(monkeypatch, recorded):
    import brkraw

    params = visu(slices=8, uid="u")
    if recorded:
        params["VisuSubjectType"] = recorded

    def load(folder):
        loader = FakeLoader({5: params})
        scan = loader.avail[5]
        scan.get_dataobj = lambda reco_id, frames=None: body()
        scan.get_affine = lambda reco_id, space=None, override_subject_type=None: AFFINE
        return loader

    monkeypatch.setattr(brkraw, "load", load)
    _data, affines = window_model.read_image("study", 5, 1)
    assert ("Biped" in affines, "Quadruped" in affines) == (not recorded, not recorded)


def test_a_momentary_other_image_changes_nothing(opened, caplog):
    model, api, _ = opened
    aligned(model)
    layers = dict(api.layers.items)
    message = model.message1
    api.shown = window_model._canonical(np.ones((5, 5, 5)), np.eye(4))  # still changing
    caplog.clear()
    api.events.emit("viewer_ready")
    assert api.layers.items == layers and model.message1 == message
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    api.shown = None
    api.events.emit("viewer_ready")
    assert len(api.layers.items) == 2


def test_the_names_of_the_mask(opened, tmp_path):
    model, api, _ = opened
    write_mask(tmp_path / "my_mask.nii.gz", "A")
    with_mask(model, "file", str(tmp_path / "my_mask.nii.gz"))
    assert model.mask_text() == "my_mask.nii.gz"
    (layer,) = api.layers.named("Brain mask")
    assert layer["names"] == {1: "brain"}


# -- R26 and R27 ----------------------------------------------------------------

def step_one(model, api):
    layers = sorted((v["name"], v["data"].tobytes()) for v in api.layers.items.values())
    return {"layers": layers, "atlas": model.atlas_alignment(), "scan": model.scan_alignment(),
            "message": model.step_one_text.partition("Look at it:")[2],
            "volume": model.mask_volume_text(),
            "state": model.rows()[0]["steps"]["mask_atlas"]}


def test_a_reset_of_the_mask_forgets_the_place_and_its_warnings(opened, tmp_path, monkeypatch):
    model, api, _ = opened
    real = steps.align_atlas

    def limited(*args, **kwargs):
        found = real(*args, **kwargs)
        found.warnings = ("Alignment: iteration limit.",)
        return found

    monkeypatch.setattr(steps, "align_atlas", limited)
    aligned(model)
    assert "iteration limit" in model.step_one_text and model.atlas_alignment()[0] == "green"
    atlas = model.atlas()
    model.make_mask("file", small_mask(tmp_path))  # the mask is locked
    model.wait()
    assert "Reset" in model.message1 and model.mask_volume_text() != "8 mm3"
    with_mask(model, "file", small_mask(tmp_path))
    assert model.atlas() is atlas and not model.atlas_alignment()[2]  # kept, to be confirmed
    go(model, "align")
    assert model.atlas_alignment() == ("white", "not aligned", True)
    assert "iteration limit" not in model.step_one_text and not api.layers.named("Atlas")


def test_without_an_atlas_a_low_overlap_of_the_scan_is_said(opened, tmp_path):
    model, api, _ = opened
    go(model, "mask")
    model.set_species("rat")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    model.auto_scan()
    model.wait()
    assert model.atlas() is None and "Look at it" not in model.step_one_text
    assert model.scan_alignment()[0] == "green"
    model.by_hand("scan")
    model.wait()
    api.registration.finish(True, shift(4.0))
    color, number, _ = model.scan_alignment()
    assert color == "orange" and "overlap" in number
    assert re.search(r"(?m)^Overlap: 0\.\d\d, needed: 0\.80$", model.step_one_text)
    assert any("overlap of scan and anatomy is 0." in text for text in api.logged)
    assert step_one_state(model) == "look at it"


@pytest.mark.parametrize("first, left_out, rows, taken", [
    (0, 10, 40, True), (10, 10, 30, True), (10, 15, 30, False), (15, 15, 25, True),
    (0, 15, 40, True), (10, 0, 30, False)])
def test_preview_estimate_and_run_take_the_same_inputs(opened, tmp_path, first, left_out, rows,
                                                       taken):
    """The file of ``rows`` rows is chosen with ``first`` volumes left out, then ``left_out``."""
    model, api, _ = opened
    go(model, "preprocess")
    model.results_open = True
    for name, value in (("filter_kind", "none"), ("motion_on", True)):
        assert model.set_field(name, value) == ""
    go(model, "scan")
    assert model.set_left_out(str(first), model.key) == ""
    go(model, "preprocess")
    path = tmp_path / "motion.txt"
    np.savetxt(str(path), 0.001 * np.random.default_rng(3).normal(size=(rows, 6)))
    model.set_motion_file(str(path))
    assert model.motion_file() == str(path), model.message2
    go(model, "scan")
    assert model.set_left_out(str(left_out), model.key) == ""
    go(model, "preprocess")
    model.preview()
    settle_preview(model)
    left, warnings = model.estimate()
    done(model, model.run_preprocess)
    if taken:
        assert model.preview_data is not None, model.preview_line
        assert left != "not known" and model.can_show(), model.message2
    else:
        (line,) = warnings
        assert line == "Motion file: %d rows, scan: 40 volumes" % rows and left == "not known"
        assert model.preview_data is None and model.preview_line == line
        assert model.message2 == line and not model.can_show()
        assert any(text.startswith("Not run: The motion file has %d rows" % rows)
                   for text in api.logged)


# -- R31 and R32 ----------------------------------------------------------------

def test_the_text_of_step_one_holds_the_present_reasons(opened, tmp_path):
    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    small = small_mask(tmp_path)

    def by_hand():
        go(model, "align")
        model.by_hand("atlas")
        model.wait()
        api.registration.finish(True, shift(6.0))

    def atlas():
        go(model, "atlas")
        model.choose_atlas(TEMPLATE)

    def aligning(call):
        go(model, "align")
        call()

    actions = [  # (what is done, whether the mask is the small one after it)
        (lambda: with_mask(model), False),
        (lambda: model.auto_atlas(), False),  # nothing is chosen
        (atlas, False),
        (lambda: aligning(model.auto_atlas), False),
        (lambda: aligning(model.auto_scan), False),
        (lambda: with_mask(model, "file", small), True),
        (lambda: with_mask(model, "file", small), True),  # the same mask again
        (lambda: aligning(model.auto_scan), True),  # refused: no niseg model
        (lambda: model.auto_atlas(), True),
        (by_hand, True),
        (lambda: with_mask(model), False),
        (atlas, False),
    ]
    for number, (action, is_small) in enumerate(actions):
        action()
        model.wait()
        look = model.step_one_text.partition("Look at it:")[2]
        facts = model._facts(model.key)
        low = [window_model._overlap_text(facts[what], 0.8, "") for what in ("atlas", "scan")
               if facts[what] is not None and facts[what] < 0.8]
        assert [line for line in look.splitlines() if "Overlap" in line] == low, (number, look)
        expected = {"nowhere": bool(api.layers.named("Atlas")),
                    "check its size": is_small or model.atlas() is None}  # no species is chosen
        assert {words: words in look for words in expected} == expected, (number, look)
        assert model.step_one_text.count("Look at it:") == int(bool(look))
        assert "Look at it:" not in model.message1


def test_degrees_of_freedom_use_the_known_motion_and_the_result(opened, tmp_path, monkeypatch):
    model, _, _ = opened
    with_mask(model)
    go(model, "preprocess")
    for name, value in (("filter_kind", "none"), ("motion_on", True), ("spikes", False),
                        ("fd_limit", "1")):
        assert model.set_field(name, value) == ""
    params = 0.001 * np.random.default_rng(3).normal(size=(VOLUMES, 6))
    params[:, 3:] = 0.0
    params[10, 0] += 2.0
    path = tmp_path / "motion.txt"
    np.savetxt(str(path), params)
    model.set_motion_file(str(path))
    real, made = steps.preprocess_files, []

    def spy(data, *args, **kwargs):
        found = real(data, *args, **kwargs)
        if data.shape[:3] == SHAPE:
            made.append(found)
        return found

    monkeypatch.setattr(steps, "preprocess_files", spy)
    before, _ = model.estimate()
    assert model.left_note == ""
    done(model, model.run_preprocess)
    assert before == "about %d of %d" % (made[-1].dof_left, VOLUMES)
    assert model.set_field("spikes", True) == ""
    unread, _ = model.estimate()
    assert "spikes" in model.left_note and unread == before
    done(model, model.run_preprocess)
    result = "%d of %d" % (made[-1].dof_left, VOLUMES)
    assert result != unread and model.estimate()[0] == result and model.left_note == ""


# -- R33 ------------------------------------------------------------------------

def test_an_atlas_off_the_mask_leaves_the_mask_and_records_the_step(opened):
    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    aligned(model)
    assert api.layers.named("Atlas") and api.layers.named("Brain mask")

    def by_hand(x):
        go(model, "align")
        model.by_hand("atlas")
        model.wait()
        api.registration.finish(True, shift(x))
        model.wait()

    by_hand(100.0)
    assert api.layers.named("Brain mask") and not api.layers.named("Atlas")
    assert step_one_state(model) == "look at it"
    for words in ("No voxel of the labels", "Overlap: 0.00, needed: 0.80"):
        assert words in model.step_one_text
    assert "did not finish" not in model.step_one_text
    by_hand(0.0)  # "By hand" opens with the atlas on the brain again; Apply keeps it there
    assert api.layers.named("Brain mask") and api.layers.named("Atlas")
    assert "No voxel" not in model.step_one_text
    by_hand(100.0)
    shown, full = model.step_one_text, whole(window_model.sentences(model.step_one_reasons()))
    assert "Overlap: 0.00, needed: 0.80" in shown and full in api.logged
    assert "The overlap of atlas and anatomy is 0.00, below 0.8." in full.splitlines()
    go(model, "preprocess")  # the user goes on with it: the whole text is recorded
    assert model.session.state("mask_atlas") == "look at it"
    assert model.session.step("mask_atlas")["messages"][-1] == full


def test_a_mask_off_the_scan_is_a_reason_and_is_recorded(opened):
    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    model.by_hand("scan")
    model.wait()
    api.registration.finish(True, shift(100.0))
    model.wait()
    assert not api.layers.named("Brain mask")
    assert "No voxel of the mask" in model.step_one_text
    go(model, "preprocess")
    assert model.session.state("mask_atlas") == "look at it"
    assert "No voxel of the mask" in model.session.step("mask_atlas")["messages"][-1]



# -- R34 and R35 ----------------------------------------------------------------

def test_a_mask_off_the_scan_is_refused_alike_by_preview_estimate_and_run(opened):
    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    model.results_open = True
    go(model, "align")
    model.by_hand("scan")
    model.wait()
    api.registration.finish(True, shift(100.0))
    model.wait()
    go(model, "preprocess")
    assert model.set_field("filter_kind", "none") == ""
    assert not model.settings_mapping()["global_signal"]
    model.preview()
    settle_preview(model)
    left, warnings = model.estimate()
    done(model, model.run_preprocess)
    (line,) = warnings
    assert "No voxel of the mask" in line and left == "not known"
    assert model.preview_data is None and model.preview_line == line
    assert model.message2 == "Not run: %s" % line and not model.can_show()


#: what every public method that is not in GATED does, so that a new one must be sorted in
FREE = {
    "shows": """alignment_requires anatomy anatomy_options atlas atlas_alignment atlas_line
        atlas_locked atlas_options atlas_text mask_line no_mask qc_after_requires requires why_off
        can_change can_show continues estimate events fields four_panel four_result
        average_missing average_options shown_average
        cluster_region_options curve_options curves_kept event_marks glm_comparisons glm_curves
        glm_regions
        glm_fields glm_lines glm_map glm_missing glm_options glm_panel glm_result glm_shown glm_table
        label_choice label_look_fits signal_layers left_out_text lost mask_options mask_text matrix_line
        preview_place preview_places
        own_responses response_curve response_shown response_tr
        can_plot_motion motion_file_note motion_requires shown_motion
        opened_position position_line position_record position_refusal position_waits
        mask_volume_text motion_done motion_file output_also output_folder output_line output_names
        output_start_folder parts
        qc_head qc_lines qc_map_choice qc_map_options qc_missing qc_panel qc_report qc_rows
        qc_saved qc_shown qc_stage
        resets rest_fields rest_lines rest_map rest_matrix
        rest_missing rest_nothing rest_options rest_panel_text rest_result rest_seed_curve
        rest_specificity specificity_needs results_title rows scan_alignment
        scan_auto_note scans seed_works settings_mapping shown_result slice_order slice_orders
        species_options step_line step_one_reasons ticked_count tr_field tr_note
        unsaved
        edit_lost edit_painted edit_question
        underlay_line mask_label_options mask_label_text mask_label_off mask_preset niseg_device
        device_off device_made""",
    "the viewer and the lists": """attach cancel changed choose close close_result find_peaks
        save_response remove_response import_responses export_responses
        glm_tick keep_curves load_sources add_niseg_model make_glm_curves pick_pair position_question position_tick
        preview preview_tick pump rest_tick run
        run_qc save_output set_qc_map
        set_event_marks set_qc_stage set_glm_view set_output_also set_output_folder
        set_output_name set_preview_place set_rest_view
        make_cluster_layer show_cluster show_result sync task tick toggle wait edit_tick
        close_average close_motion plot_motion show_average show_motion set_niseg_device""",
    "the end of an edit of the mask, which edit_mask began": "answer_edit cancel_edit use_mask",
    "the locks": "continue_step reset",
}
#: slot -> (method, arguments) of everything that changes a choice of it or starts its work
GATED = {
    "scan": [("set_mode", "task"), ("set_tr", "3", None), ("set_left_out", "5", None),
             ("set_events", [{"onset": 1.0, "duration": 2.0, "condition": "x"}], None),
             ("open_output",)],
    "mask": [("set_anatomy", "scan:5:1"), ("make_mask", "niseg:unet/r1"), ("pass_over",)],
    "atlas": [("set_species", "mouse"), ("choose_atlas", TEMPLATE), ("choose_atlas", "none")],
    "t2a": [("auto_atlas",), ("by_hand", "atlas")],
    "align": [("auto_scan",), ("by_hand", "scan")],
    "edit": [("edit_mask",)],
    "preprocess": [("set_field", "smooth_mm", "1"), ("set_order", "descending"),
                   ("set_motion_file", None), ("look_at_labels", "layer-1"),
                   ("choose_labels", [1]), ("run_preprocess",)],
    "glm": [("set_glm_field", "p", "0.2"), ("run_glm",)],
    "rest": [("set_rest_field", "reho", False), ("set_rest_field", "radius", "1"), ("run_rest",)],
}


def fields_of(model):
    """The fields of step 2; the reason, as the window shows it, for a scan without a TR."""
    try:
        return model.fields()
    except ValueError as exc:
        return str(exc)


def kept_of(model):
    """All that the model keeps of a study, to see that nothing changed."""
    loaded = model._loaded
    return repr((model.mode, model.species, fields_of(model), model.slice_order(),
                 model.motion_file(), model.anatomy(), model.events(),
                 [model._session_of(k).value(n) for k in loaded.order
                  for n in ("tr", "left_out", "events")],
                 [model._session_of(k).states() for k in loaded.order],
                 None if loaded.master is None else id(loaded.master), id(loaded.atlas),
                 id(loaded.t2a), sorted((k, id(v)) for k, v in loaded.s2a.items()),
                 sorted((k, id(v)) for k, v in loaded.results.items()),
                 model.glm_fields(), sorted((k, id(v)) for k, v in loaded.glm.items()),
                 model.rest_fields(), sorted((k, id(v)) for k, v in loaded.rest.items()),
                 sorted(loaded.preview_places.items()),
                 loaded.steps._shared, loaded.steps._scans))


def test_every_method_that_changes_a_step_has_the_gate():
    """A public method is known here: it changes a step and is gated, or it does not."""
    import inspect

    gated = {one[0] for calls in GATED.values() for one in calls}
    free = {n for names in FREE.values() for n in names.split()}
    public = {n for n, f in inspect.getmembers(FmriModel, inspect.isfunction) if n[0] != "_"}
    assert public == gated | free
    for name in gated:
        assert "self._gate(" in inspect.getsource(getattr(FmriModel, name)), name


def test_a_locked_or_closed_step_refuses_and_changes_nothing(opened):
    model, api, _ = opened

    def refuse(slots):
        before = kept_of(model)
        for slot in slots:
            for name, *args in GATED[slot]:
                args = [model.key if a is None and name != "set_motion_file" else a for a in args]
                model.message1 = model.message2 = model.message4 = model.status = ""
                model._loaded.output.pop("lines", None)
                said = getattr(model, name)(*args) or "Not opened: " in model.output_line()
                assert not model.busy and model.hand is None, name
                assert said or any((model.message1, model.message2, model.message4, model.status)), name
                assert kept_of(model) == before, name

    # closed: the scan has no events yet; one that is ready is taken as given (N3)
    model.set_mode("task")
    refuse(["mask", "atlas", "t2a", "align", "edit", "preprocess", "glm", "rest"])
    model.set_mode("rest")
    refuse(["t2a", "align", "edit", "glm", "rest"])
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    aligned(model)
    refuse(["scan", "mask", "atlas", "preprocess", "glm", "rest"])
    rest_run(model)
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.continue_step("preprocess") == ""
    refuse([slot for slot in GATED if slot not in ("rest", "edit")])
    model.run_rest()
    model.wait()
    assert model.rest_result() is not None, model.message4
    refuse([slot for slot in GATED if slot != "edit"])
    assert model.can_show()


def test_another_study_and_back_keeps_the_work(opened, tmp_path, monkeypatch):
    model, api, _ = opened
    aligned(model)
    rest_run(model)
    path, before = api.path, kept_of(model)
    api.path = str(tmp_path / "other")
    api.look_at(12)
    model.wait()
    assert model._loaded.master is None and not model.can_show()
    api.path = path
    api.look_at(12)
    model.wait()
    assert kept_of(model) == before and len(api.layers.items) == 2


#: the attributes that are of the window, and why; all else is a field of a study (_Loaded)
OF_THE_WINDOW = {
    "the viewer": """app on_change _tokens _closed note
        _position_raw _position_again _position_unread _position_tells
        _following _amid_viewer _held_back""",
    "the running jobs and their line": """_jobs _threads _queue _step_job _model_import progress_fraction
        _underlay_seen _reading hand status _qc_run _glm_job""",
    "what the Log has of the lines on the screen": "_told_now",
    "what is on the screen now": """_drawn _position_drawn _layers results_open _preview_time _four_layer _four_drawn
        _four_beside _drawing
        _four_draw_error _glm_curve _glm_due _glm_time _rest_shown
        _qc_layer _qc_drawn _qc_draw_error _average_of""",
    "the crosshair and the seed map that follows it": """_rest_due _rest_new _rest_time _rest_line
        _rest_job _rest_skip _rest_back""",
    "the same for every study": "sources _settings_file",
    "the file of the own responses, which is of the user and of no study": "_own_seen _own_bad",
    "the first species of a new study": "_last_species",
    "the studies": "_loaded _studies _before",
    "the files in the cache, of which only one scan file, that of the shown scan, exists":
        "_cache _scan_file _scan_turn _scan_lock",
    "a copied layer, taken for the scan it was copied for only": "_label_look",
    "made anew when it is shown, kept for speed or a tooltip": """_preview_cache left_note
        _rest_ready _rest_names _rest_proposed""",
}


def test_every_attribute_is_of_the_study_or_of_the_window():
    """A new attribute is sorted in here, or becomes a field of the study."""
    known = {n for names in OF_THE_WINDOW.values() for n in names.split()}
    assert set(vars(FmriModel(FakeApp(None)))) == known


def test_a_choice_in_another_study_leaves_a_locked_one_alone(opened, tmp_path):
    """A mouse study is locked; rat is chosen in another one: the light stays green."""
    import nibabel as nib

    model, api, _ = opened
    go(model, "mask")
    model.set_species("mouse")
    with_mask(model, "file", str(tmp_path / "mask.nii.gz"))
    go(model, "atlas")
    atlas = tmp_path / "own.nii"
    nib.save(nib.Nifti1Image(labels(), AFFINE), str(atlas))
    model.choose_atlas("file", str(atlas))
    model.wait()
    path, before, part = api.path, kept_of(model), model.open_part
    model.message1 = "a note"
    light = model.atlas_alignment()
    assert light[0] == "green" and part == "mask_atlas"
    api.open_study(str(tmp_path / "other"), 12)
    model.wait()
    assert model.species == "mouse"  # chosen last: the first one of a new study
    assert model.open_part == "scan" and model.message1 == ""
    go(model, "mask")
    model.set_species("rat")
    window_model.BRAIN_MM3["rat"] = (287.0, 765.0, "made")
    api.open_study(path, 12)
    model.wait()
    assert model.species == "mouse" and model.atlas_alignment() == light
    assert kept_of(model) == before
    assert model.open_part == part and model.message1 == "a note"
    api.open_study(str(tmp_path / "other"), 12)
    assert model.species == "rat"


def test_a_step_that_fails_while_another_study_is_shown(opened, tmp_path, monkeypatch):
    model, api, _ = opened
    go(model, "mask")
    path, go_on = api.path, threading.Event()

    def fails(*_args, **_kwargs):
        assert go_on.wait(10)
        raise RuntimeError("no brain")

    monkeypatch.setattr(niseg, "predict", fails)
    model.make_mask("niseg:unet/r1")
    api.open_study(str(tmp_path / "other"), 12)
    go_on.set()
    model.wait()
    assert model.message1 == "" and model.status == "study: The mask was not made: no brain"
    api.open_study(path, 12)
    assert model.message1 == "The mask was not made: no brain"


def test_a_green_light_needs_a_brain_volume_too(opened, monkeypatch):
    """Measured on a real mouse: a wrong mask with an overlap of 0.81 was shown green."""
    model, api, _ = opened
    aligned(model)
    model.atlas().volume = 0.0  # only the table judges
    model.changed()

    def light(table, species):
        monkeypatch.setattr(window_model, "BRAIN_MM3", table)
        model.atlas().species = species
        return model.atlas_alignment()[0], model.step_one_text

    assert light({"rat": (50.0, 150.0, "made")}, "rat")[0] == "green"
    color, text = light({"rat": (287.0, 765.0, "the source")}, "rat")
    assert color == "orange" and step_one_state(model) == "look at it"
    assert Say.MASK_SIZE % "91" in text
    assert any("rat brain has 287 to 765 mm3 (the source)" in line and "probably wrong" in line
               for line in api.logged)
    model.species = ""
    color, text = light({"rat": (50.0, 150.0, "made")}, "")
    assert color == "orange" and Say.MASK_SIZE % "91" in text
    assert any("no species is chosen" in line for line in api.logged)


def test_step_one_can_be_passed_over(opened):
    model, api, _ = opened
    go(model, "mask")
    assert model.pass_over() == ""
    assert model.mask_text() == "No mask, no atlas" and model.atlas() is None
    assert api.layers.items == {} and model._loaded.study.master() is None
    api.look_at(15)  # it holds for the study
    go(model, "preprocess")
    assert model.set_field("global_signal", True) == ""
    assert model.estimate()[1] == ("Requires: brain mask (step 1)",) and model.no_mask()
    model.set_field("global_signal", False)
    rest_run(model)
    assert [t for t, _, _ in model.resets("mask_atlas")] == ["Step 1 (No mask, no atlas)"]
    assert model.reset("mask") == ""
    assert not model.can_show() and model.mask_text() == ""
    with_mask(model)
    assert len(api.layers.named("Brain mask")) == 1


# -- R36 to R39 -----------------------------------------------------------------

def own_grid_of_15(api, monkeypatch):
    """Scan 15 gets a grid of its own: the same voxels, 1.5 mm further along x."""
    moved = shift(1.5) @ AFFINE
    real_read, real_turned = window_model.read_image, api.turned

    def read(path, sid, rid):
        data, affines = real_read(path, sid, rid)
        if sid == 15:
            affines = {name: turn @ moved for name, turn in SPACES.items()}
        return data, affines

    def turned(data):
        if api.scan != 15:
            return real_turned(data)
        return window_model._canonical(data, SPACES[api.view.space] @ moved)

    monkeypatch.setattr(window_model, "read_image", read)
    monkeypatch.setattr(api, "turned", turned)


def look_at(model, api, scan_id):
    api.look_at(scan_id)
    model.wait()


@pytest.mark.parametrize("master_on_b", [False, True])
def test_an_atlas_file_fits_the_one_image_it_fits(opened, tmp_path, monkeypatch, master_on_b):
    model, api, _ = opened
    own_grid_of_15(api, monkeypatch)
    write_nifti(tmp_path / "atlas.nii.gz", labels())
    first = model.key
    if master_on_b:
        look_at(model, api, 15)
    with_mask(model)
    look_at(model, api, 12)
    go(model, "atlas")
    model.choose_atlas("file", str(tmp_path / "atlas.nii.gz"))
    model.wait()
    # it lies where scan 12 lies: as the anatomy, or as a scan on the anatomy of another one
    assert model.atlas().fit == ("" if master_on_b else "mean:") + first
    assert model._loaded.t2a["from"] == (first if master_on_b else None)
    assert np.allclose(model._loaded.t2a["matrix"], np.eye(4)) and api.layers.named("Atlas")


def test_the_atlas_is_one_for_the_study(opened):
    model, api, _ = opened
    with_mask(model)
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    taken = model.atlas().id
    look_at(model, api, 15)
    assert model.atlas().id == taken
    go(model, "atlas")
    model.choose_atlas("tmpl:rat|WHS|1|other")
    model.wait()
    other = model.atlas().id
    look_at(model, api, 12)
    assert model.atlas().id == other != taken


def test_all_warnings_of_the_result_stand_below_the_estimate(opened, monkeypatch):
    model, _, _ = opened
    with_mask(model)
    go(model, "preprocess")
    assert model.set_field("filter_kind", "none") == ""
    real = steps.preprocess_files

    def warned(data, *args, **kwargs):
        found = real(data, *args, **kwargs)
        if data.shape[:3] == SHAPE:
            found.warnings = ("Task cycle warning.", "Notch warning.")
        return found

    monkeypatch.setattr(steps, "preprocess_files", warned)
    done(model, model.run_preprocess)
    assert model.estimate()[1] == ("Task cycle warning.", "Notch warning.")
    assert model.message2 == ""
    assert model.set_field("smooth_mm", "0.9") == ""
    assert "Notch warning." not in model.estimate()[1]


@pytest.mark.parametrize("masked", [True, False], ids=["mask", "no mask"])
def test_an_unreadable_scan_grid_is_refused_alike(opened, monkeypatch, masked):
    model, _, _ = opened
    if masked:
        with_mask(model)
    go(model, "preprocess")
    model.results_open = True
    assert model.set_field("filter_kind", "none") == ""

    def unreadable(key):
        raise ValueError("show the scan in the viewer first")

    monkeypatch.setattr(model, "_grid", unreadable)
    model.preview()
    settle_preview(model)
    left, warnings = model.estimate()
    done(model, model.run_preprocess)
    (line,) = warnings
    assert "grid of the scan cannot be read" in line and left == "not known"
    assert model.preview_data is None and model.preview_line == line
    assert model.message2 == "Not run: %s" % line and not model.can_show()


def test_an_uncompressed_atlas_is_kept_as_a_copy(opened, tmp_path):
    import nibabel as nib

    model, api, _ = opened
    with_mask(model)
    path = tmp_path / "atlas.nii"
    shifted = AFFINE.copy()
    shifted[:3, 3] += 0.3  # on no grid of the study: the labels are not resampled on reading
    nib.save(nib.Nifti1Image(labels().astype(np.int16), shifted), str(path))
    go(model, "atlas")
    model.choose_atlas("file", str(path))
    model.wait()
    model.auto_atlas()
    model.wait()
    atlas = model.atlas()
    layer = [v["data"].copy() for v in api.layers.named("Atlas")]
    assert layer
    kept, ident = atlas.labels.copy(), atlas.id
    stored = nib.load(str(path)).dataobj  # offset: where the labels start in the file
    with open(str(path), "r+b") as fh:  # in place: the same file, other labels
        fh.seek(int(stored.offset))
        size = int(np.prod(stored.shape)) * stored.dtype.itemsize
        fh.write(bytes(size))
    model.changed()
    assert np.array_equal(atlas.labels, kept) and model.atlas().id == ident
    assert window_model._content_id(atlas.labels) == window_model._content_id(kept)
    now = [v["data"] for v in api.layers.named("Atlas")]
    assert len(now) == len(layer) and all(np.array_equal(a, b) for a, b in zip(now, layer))


def run_folders(tmp_path):
    """Every file of the runs in the cache, with its bytes and time."""
    return {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in (tmp_path / "cache").glob("*/preprocess-*/*")}


@pytest.mark.parametrize("how", ["cancel", "fail"])
def test_a_run_that_is_not_taken_keeps_the_accepted_files(opened, monkeypatch, tmp_path, how):
    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    done(model, model.run_preprocess)
    first = model.session
    accepted = first.step("preprocess")["files"]
    before = run_folders(tmp_path)
    assert set(accepted) <= set(before)
    written, release = threading.Event(), threading.Event()
    real = window_model_rest.write_kept

    def write(*args, **kwargs):  # holds the run after its files are written
        files = real(*args, **kwargs)
        written.set()
        release.wait(10)
        if how == "fail":
            raise OSError("disk")
        return files

    monkeypatch.setattr(window_model_rest, "write_kept", write)
    model.run_preprocess()
    assert written.wait(10)
    assert len(run_folders(tmp_path)) == 2 * len(before)
    if how == "cancel":
        model.cancel()
    release.set()
    model.wait()
    for thread in model._threads:
        thread.join(10)
    assert run_folders(tmp_path) == before
    assert first.step("preprocess")["files"] == accepted


def test_the_same_settings_run_again_replace_the_files(opened, tmp_path):
    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    done(model, model.run_preprocess)
    first = model.session.step("preprocess")["files"]
    done(model, model.run_preprocess)
    second = model.session.step("preprocess")["files"]
    assert first != second and model.can_show()
    assert set(run_folders(tmp_path)) >= set(second)
    assert not set(run_folders(tmp_path)) & set(first)



def test_a_run_that_ends_while_the_anatomy_is_shown_is_taken(opened, monkeypatch):
    from pathlib import Path

    model, api, _ = opened
    aligned(model)
    go(model, "preprocess")
    session, key = model.session, model.key
    assert len(api.layers.items) == 2  # mask and atlas on the series
    written, release = threading.Event(), threading.Event()
    real = window_model_rest.write_kept

    def write(*args, **kwargs):  # holds the run until the viewer has gone to the anatomy
        files = real(*args, **kwargs)
        written.set()
        release.wait(10)
        return files

    monkeypatch.setattr(window_model_rest, "write_kept", write)
    model.run_preprocess()
    assert written.wait(10)
    api.look_at(5)  # the anatomy is no series: the series stays selected
    assert model.key == key and api.layers.items == {}
    release.set()
    model.wait()
    assert model.message2 == "" and session.state("preprocess") in ("done", "look at it")
    files = session.step("preprocess")["files"]
    assert files and all(Path(name).is_file() for name in files)
    assert api.layers.items == {} and api.derived_name is None and api.shown is None


def test_a_nifti_anatomy_opened_during_a_run_keeps_study_preview_and_run(
        opened, monkeypatch, tmp_path):
    model, api, _ = opened
    aligned(model)
    go(model, "preprocess")
    model.results_open = True
    model.preview()
    settle_preview(model)
    session, key, scans = model.session, model.key, model.scans()
    written, release = threading.Event(), threading.Event()
    real = window_model_rest.write_kept

    def write(*args, **kwargs):
        files = real(*args, **kwargs)
        written.set()
        release.wait(10)
        return files

    monkeypatch.setattr(window_model_rest, "write_kept", write)
    model.run_preprocess()
    assert written.wait(10)
    write_nifti(tmp_path / "anat.nii.gz", body())
    api.open_nifti(str(tmp_path / "anat.nii.gz"))
    assert model.session is session and model.key == key and model.scans() == scans
    assert api.layers.items == {} and model.note == "anat.nii.gz has no series"
    assert model.preview_on and model.preview_data is None
    assert model.preview_line == "Show scan 12 to see the preview at the crosshair"
    release.set()
    model.wait()
    assert model.message2 == "" and session.state("preprocess") in ("done", "look at it")
    api.look_at(12)
    settle_preview(model)
    assert model.session is session and model.preview_data is not None
    assert len(api.layers.items) == 2


def test_the_preview_takes_no_voxel_of_another_image(opened, monkeypatch):
    from brkraw_fmri import preprocess

    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    model.set_field("global_signal", True)
    calls = []
    real = preprocess.mask_mean
    monkeypatch.setattr(preprocess, "mask_mean", lambda *a: calls.append(1) or real(*a))
    model.results_open = True
    model.preview()
    settle_preview(model)
    before = model.preview_data["before"]
    # the anatomy on another grid: its voxel indices are others
    get_image = api.layers.get_image

    def other_grid(copy=True):
        if api.scan != 5:
            return get_image(copy)
        data, affine = get_image()
        return np.repeat(data, 2, axis=0), affine @ np.diag([0.5, 1.0, 1.0, 1.0])

    monkeypatch.setattr(api.layers, "get_image", other_grid)
    api.look_at(5)
    line = "Show scan 12 to see the preview at the crosshair"
    assert model.preview_data is None and model.preview_line == line
    api.view.crosshair = (10, 12, 4)  # a voxel that the series has too
    api.events.emit("crosshair_changed")
    time.sleep(0.21)
    model.preview_tick()
    assert model.preview_data is None and model.preview_line == line
    model.preview()  # the button
    assert model.preview_data is None and model.preview_line == line
    found = []
    model.find_peaks(found.extend)
    assert found == [] and line in model.message2
    api.look_at(12)
    settle_preview(model)
    assert model.preview_data["at"] == (10, 12, 4)
    assert not np.allclose(model.preview_data["before"], before)
    assert len(calls) == 1


def test_the_preview_comes_back_when_the_image_is_there_without_an_event(opened, monkeypatch):
    model, api, _ = opened
    with_mask(model)
    go(model, "preprocess")
    model.results_open = True
    model.preview()
    settle_preview(model)
    before = model.preview_data["before"]

    def tick():
        time.sleep(0.21)
        model.preview_tick()
        model.wait()

    get_image = api.layers.get_image
    late = []

    def still_the_anatomy(copy=True):  # the anatomy is on another grid than the series
        if api.scan != 5 and not late:
            return get_image(copy)
        data, affine = api.turned(body())
        return np.repeat(data, 2, axis=0), affine @ np.diag([0.5, 1.0, 1.0, 1.0])

    monkeypatch.setattr(api.layers, "get_image", still_the_anatomy)
    api.look_at(5)
    tick()
    assert model.preview_data is None
    late.append(True)
    api.look_at(12)  # the viewer names the series and still shows the anatomy
    tick()
    assert model.preview_data is None
    late.clear()  # the image is there; no event tells
    tick()
    assert model.preview_data["at"] == tuple(api.view.crosshair)
    np.testing.assert_allclose(model.preview_data["before"], before)


@pytest.mark.parametrize("texts", [
    ["a" * 30 + "one.nii", "a" * 30 + "two.nii"],
    ["s" * 25 + "A" + "e" * 25, "s" * 25 + "B" + "e" * 25],
    ["layer: labels", "layer: labels", "layer: labels (1)"],
    ["b" * 40, "b" * 40],
])
def test_no_two_entries_of_a_list_read_the_same(texts):
    from brkraw_fmri.window_steps import shown_texts

    shown = shown_texts(texts, 22)
    assert len(set(shown)) == len(texts)
    assert all(len(text) <= 22 for text in shown)


# -- random orders of all actions on the real model ---------------------------------
#
# ``Stand`` knows, apart from the code under test, which steps are locked and which choices stand
# after every action. After every action what the model shows and keeps equals that of a fresh
# model that is given only those choices, and a locked or closed step refuses. There are two
# studies with the same scan numbers; every action is played and compared in either.

FINE = np.diag([0.5, 1.0, 1.0, 1.0])  # the anatomy has twice the voxels along x
STUDIES = {"study": STUDY,
           "other": {5: visu(slices=8, protocol="RARE other", uid="other5"),
                     12: visu(slices=8, cycles=VOLUMES, protocol="EPI other", uid="other12"),
                     15: visu(slices=8, cycles=VOLUMES, protocol="EPI third", uid="other15")}}
#: study -> scan -> (how bright, mm along x)
LOOKS = {"study": {5: (1.0, 0.0), 12: (1.0, 0.0), 15: (1.2, 1.5)},
         "other": {5: (0.97, 0.0), 12: (0.96, 0.0), 15: (1.1, -1.0)}}
FIELDS = (("filter_kind", "none"), ("smooth_mm", "0"), ("spikes", False),
          ("global_signal", False), ("motion", False), ("motion_on", False))
EVENTS_OF = {"1": [(0, 5, "x"), (20, 5, "x"), (40, 5, "x")], "2": [(5, 10, "x"), (35, 10, "y")]}
COMPARE_OF = {None: [], "1": ["x > rest"], "2": ["x > rest", "y > rest", "x > y"]}
#: where the made scans answer to the events "1"; every mask holds it
ANSWERS = (slice(13, 16), slice(12, 15), slice(4, 6))
CROSSHAIRS = ((12, 12, 4), (10, 12, 4), (14, 10, 3))


class WorldAPI(StepsAPI):
    """A viewer over scans that differ in data and grid, and over NIfTI files."""

    images, turned_images = {}, {}

    def raw(self):
        return self.images[self.shows()]

    def shows(self):
        return "nifti" if self.external is not None else (os.path.basename(self.path), self.scan)

    def first(self):
        """The first volume as the viewer shows it, turned once per image and space."""
        name = (self.shows(), self.view.space)
        if name not in self.turned_images:
            data, affine = self.raw()
            self.turned_images[name] = window_model._canonical(
                data[..., 0] if data.ndim == 4 else data, SPACES[name[1]] @ affine)
        return self.turned_images[name]

    def get_series(self):
        self.series_threads.append(threading.current_thread())
        data, affine = self.raw()
        return window_model._canonical(data, SPACES[self.view.space] @ affine)


class WorldLayers(Layers):
    def get_image(self, copy=True):
        if self.api.shown is not None:
            return np.array(self.api.shown[0]), np.array(self.api.shown[1])
        data, affine = self.api.first()
        return np.array(data) if copy else data, np.array(affine)


class Setting:
    """The stand-ins that all models of a play share, on a folder of its own."""

    def __init__(self, monkeypatch, folder):
        import brkraw
        import nibabel as nib
        from brkraw_fmri import atlas as atlas_tools
        from brkraw_fmri import resample

        self.folder, self.count = folder, 0
        self.root = folder / "cache"
        self.release = threading.Event()
        self.release.set()
        self.holding = threading.Event()
        self.starts = []
        rng = np.random.default_rng(7)
        images = {}
        for study, scans in LOOKS.items():
            level = scans[5][0]
            images[study, 5] = level * np.repeat(body(), 2, axis=0), AFFINE @ FINE
            for scan in (12, 15):
                level, x = scans[scan]
                noise = rng.normal(0, 1.0, SHAPE + (VOLUMES,))
                data = level * body()[..., None] + (body() > 0)[..., None] * noise
                data[ANSWERS] *= 1.0 + 0.06 * scan_like.response(
                    [(a, b) for a, b, _name in EVENTS_OF["1"]], np.arange(VOLUMES) * 2.0 + 1.0)
                images[study, scan] = data.astype(np.float32), shift(x) @ AFFINE
        images["nifti"] = images["study", 5]
        self.images = WorldAPI.images = images
        WorldAPI.turned_images = {}
        stand_ins(monkeypatch, folder)
        # another mask than the files hold
        monkeypatch.setattr(niseg, "predict", lambda image, affine, **_: (image > 160, {}))

        def load(path):
            study = os.path.basename(str(path))
            loader = FakeLoader(STUDIES[study])
            for sid, scan in loader.avail.items():
                data, affine = images[study, sid]
                scan.get_dataobj = lambda reco_id, data=data, **_: data
                scan.get_affine = (lambda reco_id, space=None, affine=affine, **_:
                                   SPACES[space or "subject_ras"] @ affine)
                scan.file_acqp = {"ACQ_obj_order": ORDER}
            return loader

        monkeypatch.setattr(brkraw, "load", load)
        monkeypatch.setattr(window_model, "_cache_root", lambda: str(self.root))
        nib.save(nib.Nifti1Image(*images["nifti"]), str(folder / "anat.nii.gz"))

        def align_atlas(fixed, fixed_affine, moving, moving_affine, start=None, **_):
            """The centers on each other, or half a voxel from the start: what it starts from
            is seen in the result."""
            self.starts.append(start)
            matrix = centers(fixed, fixed_affine, moving, moving_affine, start)
            try:
                placed = steps.place_mask(moving, moving_affine, fixed.shape, fixed_affine,
                                          scan_to_anatomy=np.linalg.inv(matrix)).mask
                dice = atlas_tools.dice(placed, fixed)
            except ValueError:  # wholly off
                dice = 0.0
            return SimpleNamespace(template_to_anatomy=matrix, dice=dice, warnings=(), reasons=())

        def mask_affine(moving, moving_affine, fixed, fixed_affine, model="affine"):
            """Always to 1 mm from the scanner position."""
            middle = np.append((np.array(np.shape(moving)) - 1) / 2.0, 1.0)
            here = (moving_affine @ middle)[0] - self.scan_x
            return SimpleNamespace(matrix=shift(1.0 - here), dice_before=0.5, dice_after=0.95,
                                   reasons=[])

        class Thread(threading.Thread):
            """Works at once, unless a run is held: the models of a play are many."""

            def start(own):
                if self.release.is_set():
                    own._target()
                else:
                    super().start()

            def join(own, timeout=None):
                if own.ident is not None:
                    super().join(timeout)

        self.scan_x = None
        monkeypatch.setattr(window_model, "threading", SimpleNamespace(
            Thread=Thread, Event=threading.Event, current_thread=threading.current_thread))
        monkeypatch.setattr(steps, "align_atlas", align_atlas)
        monkeypatch.setattr(resample, "mask_affine", mask_affine)
        real = steps.preprocess_files

        def held(data, *args, **kwargs):
            if np.shape(data)[:3] == SHAPE:
                self.holding.set()
                assert self.release.wait(20)
            return real(data, *args, **kwargs)

        monkeypatch.setattr(steps, "preprocess_files", held)
        self.run_task, self.run_rest = analysis.run_task, analysis.run_rest  # for the call by hand

        def held_four(real):
            def call(*args, **kwargs):
                self.holding.set()
                assert self.release.wait(20)
                return real(*args, **kwargs)

            return call

        monkeypatch.setattr(analysis, "run_task", held_four(self.run_task))
        monkeypatch.setattr(analysis, "run_rest", held_four(self.run_rest))

    def middle_x(self, study, scan):
        """Where the middle of a scan lies along x."""
        return (self.images[study, scan][1] @ np.append((np.array(SHAPE) - 1) / 2.0, 1.0))[0]

    def write(self, folder, contents):
        """The files of the user with these contents, written in place."""
        folder.mkdir(exist_ok=True)
        out = {"atlas": folder / "atlas.nii", "table": folder / "table.tsv",
               "fit": folder / "fit.nii.gz",
               "mask": folder / "mask.nii.gz", "motion": folder / "motion.txt"}
        for name, content in contents.items():
            if name == "fit":  # on the grid of scan 12
                write_atlas(out[name], content)
                continue
            if name != "atlas":
                WRITERS[name](out[name], content)
                continue
            import nibabel as nib

            data = labels() if content == "A" else np.where(labels() == 1, 2, labels() // 2)
            affine = shift(0.3) @ AFFINE  # on the grid of no image; read as a memory map
            image = nib.Nifti1Image(data.astype(np.int16), affine)
            if out[name].exists():
                offset = nib.load(str(out[name])).dataobj.offset
                with open(str(out[name]), "r+b") as fh:
                    fh.seek(int(offset))
                    fh.write(np.asfortranarray(data.astype("<i2")).tobytes("F"))
            else:
                nib.save(image, str(out[name]))
        return out

    def model(self, space, study="study", view=12):
        self.count += 1
        self.root = self.folder / ("cache%d" % self.count)
        api = WorldAPI(str(self.folder / study), view)
        api.layers = WorldLayers(api)
        api.view.space = space
        model = FmriModel(FakeApp(api))
        model.attach()
        model.wait()
        model.results_open = True
        model.load_sources()
        model.wait()
        return model, api


def centers(fixed, fixed_affine, moving, moving_affine, start=None):
    if start is not None:
        return shift(0.25) @ start
    out = np.eye(4)
    goal, source = (affine[:3, :3] @ np.argwhere(np.asarray(m) > 0).mean(axis=0) + affine[:3, 3]
                    for m, affine in ((fixed, fixed_affine), (moving, moving_affine)))
    out[:3, 3] = goal - source
    return out


def hand(model, api, what, target):
    """Align by hand to ``target`` (subject_ras); False when it does not start."""
    model.by_hand(what)
    model.wait()
    if model.hand is None:
        return False
    start = model.hand["start"]
    turn = SPACES[api.view.space]
    api.registration.finish(True, turn @ target @ np.linalg.inv(start) @ np.linalg.inv(turn))
    model.wait()
    return True


def key_of(model, scan):
    return model._loaded.at[(scan, 1)]


def set_events_of(model, which):
    return model.set_events(event_rows(which), model.key)


def event_rows(which):
    return [{"onset": float(a), "duration": float(b), "trial_type": name}
            for a, b, name in EVENTS_OF.get(which, ())]


def kept_files(names):
    """{file: (bytes, time)}, None for one that is gone."""
    return {n: (Path(n).read_bytes(), Path(n).stat().st_mtime_ns) if Path(n).exists() else None
            for n in names}


def leaves(value, name, out):
    """Every single value in ``value``, by its place; what cannot be looked into raises."""
    if value is None or isinstance(value, (str, bytes, int, float, np.generic, Path)):
        out[name] = repr(value)
    elif isinstance(value, np.ndarray):
        out[name] = value.dtype.str, value.shape, hash(value.tobytes())
    elif isinstance(value, dict):
        out[name] = sorted(map(repr, value))
        for key, one in value.items():
            leaves(one, "%s/%s" % (name, key), out)
    elif isinstance(value, (list, tuple)):
        out[name] = len(value)
        for number, one in enumerate(value):
            leaves(one, "%s/%d" % (name, number), out)
    elif isinstance(value, (set, frozenset)):
        out[name] = sorted(map(repr, value))
    elif not isinstance(value, type(threading.RLock())):
        for key, one in vars(value).items():
            leaves(one, "%s/%s" % (name, key), out)
    return out


def state_of(loaded):
    """All that is kept of a study, field by field, and the files of its results."""
    out = {}
    for name, value in vars(loaded).items():
        leaves(value, name, out)
    for key, result in loaded.results.items():
        for file in sorted(Path(result["folder"]).rglob("*")):
            found = file.stat()
            out["files/%s/%s" % (key, file.name)] = found.st_size, found.st_mtime_ns
    for key, (scan, _reco) in loaded.numbers.items():  # a key is another one in every folder
        out = {name.replace(key, "scan %d" % scan): value for name, value in out.items()}
    return out


#: the slots a job holds, and what it may write in its own study when it ends while another
#: study is shown
JOB_SLOTS = {"hand": ("align", "t2a"), "mask": ("mask",), "atlas": ("atlas",),
             "run": ("preprocess",), "glm": ("glm",), "rest": ("rest",)}
_TOLD = "|study/_sessions/[^/]*/_values(/(mask|atlas|template|alignment)|$)"
WRITES = {"": "(?!)",
          "hand": "steps/_run",
          # an atlas that waited for the mask is laid and locked with it
          "mask": "steps/_run|steps/_shared/(mask|atlas)|atlas|master|mask_source|mask_note"
                  "|chosen_anatomy|message1|study/_master" + _TOLD,
          "atlas": "steps/_run|steps/_shared/atlas|atlas|message1" + _TOLD,
          "run": "steps/_run|steps/_scans/[^/]*/preprocess|results|files|message2"
                 "|study/_sessions/[^/]*/(_results|_running|_messages)",
          "glm": "steps/_run|steps/_scans/[^/]*/glm|glm|message4"
                 "|study/_sessions/[^/]*/(_results|_running|_messages)"}
WRITES["rest"] = WRITES["glm"].replace("glm", "rest")


def flat(matrix):
    return None if matrix is None else np.round(matrix, 6).tolist()


NAME = {12: "A", 15: "B"}  # of the scans in test_window_lock.Expect
VALUES = {"mode": "rest", "tr": "2", "left": "0", "events": None}


class Stand:
    """The choices that stand in one study (written apart from the model); ``lock`` knows the
    locks."""

    def __init__(self, study="study", scan=12, species=""):
        self.study, self.lock = study, Expect()
        self.scans = {n: dict(VALUES, fields={}, motion=None, seen=n == scan, glm={},
                              rest={})
                      for n in (12, 15)}
        self.species = species
        self.anatomy = None  # ("mean", scan) or "scan:5:1"
        self.mask = None  # (source, content, scan, anatomy)
        self.atlas = None  # what was chosen last: a tuple, "template" or "none"
        self.fit = None  # of an atlas file: the anatomy or the scan it fits
        self.waits = None  # an atlas chosen ahead of the mask: (what, the scan shown, anatomy)
        self.t2a, self.s2a = None, {}  # (matrix, how, from)
        self.brains = set()
        self.glms, self.rests = set(), set()  # the scans with a result of step 4
        self.runs = {}  # scan -> [whether "Continue" was pressed, the space of the viewer then]
        self.selected, self.view = scan, scan
        self.preview, self.crosshair, self.space = False, CROSSHAIRS[0], "subject_ras"
        self.disk = {"atlas": "A", "table": "A", "mask": "A", "motion": "A", "fit": "A"}

    @property
    def here(self):
        return self.scans[self.selected]

    @property
    def name(self):
        return NAME[self.selected]

    @property
    def anat(self):
        return self.mask[3] if self.mask else self.anatomy or ("mean", self.selected)

    def on_series(self):
        return self.view == self.selected

    def may(self, slot, scan=None):
        """Whether the slot can be changed now."""
        scan = scan or self.selected
        if (slot == "align" and self.t2a is not None and self.t2a[2] == scan
                and self.lock.locked("A", "t2a")):
            return False  # another scan uses the atlas that lies where this scan lies
        return self.lock.may_change(NAME[scan], slot) or self.before(slot, scan) is not None

    def before(self, slot, scan=None):
        """What a run of a slot that is closed takes by itself: "scan", "pass"; None when it is
        not closed, or when something is missing that only the user can give (N2, N3, N5)."""
        scan = scan or self.selected
        name, lock = NAME[scan], self.lock
        if (slot not in ("mask", "atlas", "preprocess") or lock.locked(name, slot)
                or lock.held(name, slot) or lock.first_open(name) == slot):
            return None
        out = []
        if not lock.locked(name, "scan"):
            if self.scans[scan]["mode"] == "task" and not self.scans[scan]["events"]:
                return None
            out.append("scan")
        if slot == "preprocess":
            if not lock.locked(name, "mask"):
                if self.mask is not None or self.atlas not in (None, "none"):
                    return None
                out.append("pass")
            elif not lock.locked(name, "align"):
                return None
        return out

    def take(self, slot):
        for what in self.before(slot) or ():
            if what == "scan":
                assert self.lock.lock(self.name, "scan")
            else:
                assert self.lock.pass_over(self.name)
        self.follow()

    def fits(self, scan):
        """Where the atlas of the file "fit" lies; its grid is that of scan 12."""
        return ("mean", 12) if self.anat == ("mean", 12) else 12 if scan == 12 else None

    def lock_atlas(self):
        """The atlas that waited is locked with the mask."""
        if self.waits is not None and self.lock.locked("A", "mask") and not self.lock.passed:
            value, self.waits = self.waits[0], None
            assert self.lock.choose(self.name, "atlas", None if value == "none" else repr(value))
            assert self.lock.lock(self.name, "atlas")

    def is_open(self, scan, slot):
        return self.lock.locked(NAME[scan], slot) or self.lock.first_open(NAME[scan]) == slot

    def finish(self, slot, result, look=False):
        assert self.lock.start(self.name, slot)
        self.lock.finish(result, look)
        self.follow()

    def follow(self):
        """What the locks do not hold any more is gone."""
        at = self.lock.at
        if at[("", "mask")][2] is None:
            self.mask = None
        if at[("", "t2a")][2] is None:
            self.t2a = None
        for scan, name in NAME.items():
            if at[(name, "align")][2] is None:
                self.s2a.pop(scan, None)
                self.brains.discard(scan)
            if at[(name, "preprocess")][2] is None:
                self.runs.pop(scan, None)
            elif not at[(name, "preprocess")][0]:
                self.runs[scan][0] = False
            if at[(name, "glm")][2] is None:
                self.glms.discard(scan)
            if at[(name, "rest")][2] is None:
                self.rests.discard(scan)

    def lies_by_grid(self):
        """An atlas on the grid of an image lies there until it is aligned."""
        if self.mask is None or self.fit is None or not self.lock.may_change(self.name, "t2a"):
            return
        own = self.fit == self.anat
        matrix = np.eye(4) if own else self.s2a.get(self.fit, (np.eye(4),))[0]
        if self.t2a is None or (self.t2a[2] is not None and flat(self.t2a[0]) != flat(matrix)):
            origin = None if own else self.fit
            self.finish("t2a", {"how": "grid", "from": NAME.get(origin)})
            self.t2a = (matrix, "grid", origin)

    def key(self):
        shown = dict(vars(self), lock=repr(sorted(self.lock.at.items(), key=str)),
                     passed=self.lock.passed)
        del shown["disk"]
        shown["t2a"] = self.t2a and (flat(self.t2a[0]),) + self.t2a[1:]
        shown["s2a"] = {k: flat(v[0]) for k, v in self.s2a.items()}
        return repr(shown)


ACTIONS = (["next"] * 25 + ["continue"] * 2 + ["reset"] * 2 + ["pass"]
           + ["mode", "tr", "left", "events", "species"] + ["field"] * 3
           + ["motion", "anatomy"] + ["mask"] * 3 + ["atlas"] * 3
           + ["auto atlas"] * 2 + ["auto scan", "hand", "hand"] + ["run"] * 5 + ["scan"] * 3
           + ["anatomy image", "nifti", "back"] + ["other study"] * 4
           + ["glm"] * 3 + ["glm field"] * 2 + ["glm view"] * 2 + ["preview"] * 2 + ["crosshair", "space"] + ["disk"] * 2)


def random_actions(seed, count):
    rng = random.Random(seed)
    values = {
        "next": range(100),
        # no random order runs the connectivity: test_the_rest_in_every_order_that_matters does
        "reset": [(s, False) for s in STEPS if s != "rest"] + [("align", True)],
        "mode": ("rest", "task"), "tr": ("2", "3"), "left": ("0", "2", "5"),
        "events": ("1", "2"), "species": ("rat", "mouse", ""),
        "field": (("filter_kind", "none"), ("filter_kind", "high"), ("smooth_mm", "0"),
                  ("smooth_mm", "1"), ("spikes", True), ("spikes", False),
                  ("global_signal", True), ("global_signal", False), ("motion_on", True),
                  ("motion_on", False), ("motion", False), ("motion", True)),
        "motion": (True, True, False), "anatomy": ("mean", "scan:5:1"),
        "mask": ("niseg:unet/r1", "niseg:unet/r1", "file", "file", ("niseg:unet/r1", "leave"),
                 ("file", "leave")),
        "atlas": ("template", "file", "file", "fit", "fit", "none", ("fit", "leave"),
                  ("template", "leave")),
        "hand": (("scan", 0.5), ("scan", 2.0), ("atlas", 0.0), ("atlas", 2.0), ("atlas", 100.0),
                 ("scan", 100.0), ("scan", "cancel"), ("atlas", "scan"), ("atlas", "other study")),
        "run": (None, None, None, "cancel", "scan", "anatomy", "nifti", "other study", "change",
                "reset"),
        "glm": (None, None, None, "cancel", "scan", "anatomy", "nifti", "other study", "change",
                "reset"),
        "glm field": (("p", "0.01"), ("p", "0.001"), ("correction", "none"),
                      ("correction", "cluster"), ("response", "gamma"),
                      ("response", "double-gamma")),
        "glm view": (("map", "percent"), ("map", "z"), ("compare", "x > rest"),
                     ("compare", "y > rest"), ("compare", "x > y")),
        "other study": (None, None, 12, 15), "crosshair": CROSSHAIRS, "space": tuple(sorted(SPACES)),
        "disk": ("atlas", "table", "mask", "motion", "fit"),
    }
    return [(kind, rng.choice(values.get(kind, (None,))))
            for kind in (rng.choice(ACTIONS) for _ in range(count))]


class Play:
    """One model that takes the actions, beside the :class:`Stand`."""

    def __init__(self, setting):
        self.setting = setting
        self.model, self.api = setting.model("subject_ras")
        self.root = setting.root
        self.stand = Stand()  # of the study that is shown
        self.stands = {"study": self.stand}
        self.remembered = ""  # the species chosen last, the first one of a study
        self.files = setting.write(setting.folder / "mine", self.stand.disk)
        self.known, self.ignore, self.seen = {}, (), set()
        self.hand_made = {}  # id of a result of step 4 -> (it, the same made by hand)
        self.at_seed = {}  # key -> (its resting-state result, the seed map it had when last shown)
        self.pointed = False  # the last action moved the crosshair
        self.hidden = {}  # study -> its state and its running job; None for the one shown
        self.unchanged()

    def unchanged(self, job=""):
        """No study is gone, and nothing of one that is not shown has changed, but what its own
        ``job`` wrote: one that was running there when it was last looked at and has ended."""
        gone = sorted(set(self.hidden) - set(self.model._studies))
        assert not gone, "a study is gone: %s" % os.path.basename(gone[0][1])
        for key, loaded in self.model._studies.items():
            now = None if loaded is self.model._loaded else self.kept(loaded)
            former = self.hidden.get(key)
            if now is not None and former is not None:
                (state, run), (old, ran) = now, former
                ended = ran is not None and run is None and ran.slot in JOB_SLOTS.get(job, ())
                may = WRITES[job if ended else ""]
                other = sorted(n for n in set(state) | set(old) if state.get(n) != old.get(n)
                               and not re.match(may, n))
                assert not other, "the study not shown was changed: %s" % other[0]
            self.hidden[key] = now

    @staticmethod
    def kept(loaded):
        return state_of(loaded), loaded.steps._run

    def close(self):
        self.model.close()

    def settle(self):
        """Wait for the work, but not for a run that is held."""
        if self.setting.release.is_set():
            self.model.wait()
        else:
            end = time.monotonic() + 20
            while self.model.pump() or not self.model.scans():  # until the study is listed
                assert time.monotonic() < end, "the study was not listed"
                time.sleep(0.005)

    @contextlib.contextmanager
    def leaving(self, leave, job):
        """The work that begins in here ends while another study is shown (``leave``)."""
        if leave:
            self.setting.release.clear()
        try:
            yield
            if leave:
                self._other_study(None, job)
        finally:
            self.setting.release.set()
        self.model.wait()
        if leave:
            self.unchanged(job)

    # -- the actions ---------------------------------------------------------------

    def do(self, action):
        kind, value = action
        self.setting.root = self.root
        self.pointed = kind == "crosshair"
        getattr(self, "_" + kind.replace(" ", "_"))(value)
        settle_preview(self.model)
        settle_seed(self.model)
        self.unchanged()
        self.stand.lies_by_grid()

    def refused(self, slot, why):
        """Whether the slot refuses, which the model must have said too."""
        free = self.stand.may(slot)
        assert bool(why) == (not free), "%s: %r, but it is %s" % (
            slot, why, "free" if free else "locked or closed")
        if free:
            self.seen.add(slot)
        return not free

    def _next(self, value):
        """What a user does next: something of the open step, that all steps are reached."""
        stand = self.stand
        step = stand.lock.first_open(stand.name)
        if not stand.on_series():
            self._back(None)
        elif step == "scan" and stand.here["mode"] == "rest" and value % 2:
            self._mode("task")
        elif step == "scan" and stand.here["mode"] == "task" and not stand.here["events"]:
            self._events("12"[value % 4 == 3])
        elif step == "mask" and stand.mask is None:
            self._mask(("file", "niseg:unet/r1")[value % 2])
        elif step == "atlas" and stand.lock.at[("", "atlas")][1] == "unset":
            self._atlas(("file", "fit", "template")[value % 3])
        elif step == "align" and stand.t2a is None and stand.atlas != "none":
            (self._auto_atlas if value % 2 else self._hand)(("atlas", 0.5))
        elif step == "align" and value % 3 == 0 and stand.selected not in stand.s2a:
            (self._auto_scan if value % 2 else self._hand)(("scan", 0.5))
        elif step == "preprocess" and stand.selected not in stand.runs:
            self._run(None)
        elif step == "glm":
            self._glm(None)
        elif step in (None, "rest"):
            if value % 2:
                self._scan(None)
        else:
            self._continue(None)

    def _continue(self, _value):
        stand, lock = self.stand, self.stand.lock
        step = lock.first_open(stand.name)
        offered = [self.model.continues(part.key)[0] for part in window_model.PARTS]
        if step is None:
            assert not any(offered)
            return
        ready = not (step == "scan" and stand.here["mode"] == "task" and not stand.here["events"])
        locked = ready and lock.lock(stand.name, step)
        why = self.model.continue_step(step)
        assert (why == "") == locked, "continue %s: %r" % (step, why)
        assert not locked or step in offered, "no button for %s" % step
        if locked and step == "mask":
            stand.lock_atlas()
        if locked and step == "preprocess":
            stand.runs[stand.selected][0] = True

    def _reset(self, value):
        stand = self.stand
        done = stand.lock.reset(stand.name, *value)
        lines = self.model.lost(*value)
        why = self.model.reset(*value)
        assert (why == "") == done, "reset %s %s: %r" % (value + (why,))
        if done:
            assert lines, "the question names nothing"
            self.seen.add(("reset",) + value)
            stand.preview = False
            stand.follow()

    def _pass(self, _value):
        if not self.refused("mask", self.model.pass_over()):
            self.stand.take("mask")
            self.stand.lock.pass_over(self.stand.name)
            self.stand.follow()

    def _mode(self, value):
        self.model.set_mode(value)
        if self.stand.may("scan"):
            self.stand.here["mode"] = value
            self.stand.lock.choose(self.stand.name, "scan", value)

    def _tr(self, value):
        if not self.refused("scan", self.model.set_tr(value, self.model.key)):
            self.stand.here["tr"] = value

    def _left(self, value):
        if not self.refused("scan", self.model.set_left_out(value, self.model.key)):
            self.stand.here["left"] = value

    def _events(self, value):
        if not self.refused("scan", set_events_of(self.model, value)):
            self.stand.here["events"] = value

    def _species(self, value):
        self.model.set_species(value)
        if value != self.stand.species and (self.stand.may("mask") or self.stand.may("atlas")):
            self.stand.species = self.remembered = value

    def _field(self, value):
        before = self.model.fields()[value[0]]
        why = self.model.set_field(*value)
        if not self.stand.may("preprocess"):
            assert why, "a locked field took a value"
            return
        if why == "":
            self.stand.here["fields"][value[0]] = value[1]
            if self.model.fields()[value[0]] != before:
                self.new_choice()

    def new_choice(self):
        self.stand.lock.empty(self.stand.name, "preprocess")
        self.stand.follow()

    def _motion(self, value):
        self.model.set_motion_file(str(self.files["motion"]) if value else None)
        if self.stand.may("preprocess"):
            content = self.stand.disk["motion"] if value else None
            if content != self.stand.here["motion"]:
                self.stand.here["motion"] = content
                self.new_choice()

    def _anatomy(self, value):
        self.model.set_anatomy(value)
        stand = self.stand
        if stand.may("mask"):
            chosen = ("mean", stand.selected) if value == "mean" else value
            if chosen != stand.anat:
                stand.lock.empty("", "mask")
                stand.follow()
            stand.anatomy = chosen

    def _mask(self, value):
        value, leave = value if isinstance(value, tuple) else (value, "")
        stand, model = self.stand, self.model
        anat = stand.anat
        path = str(self.files["mask"]) if value == "file" else None
        with self.leaving(leave, "mask"):
            model.make_mask(value, path)
        if not stand.may("mask"):
            return
        stand.take("mask")
        mean = isinstance(anat, tuple)
        if mean and (anat[1] != stand.selected or not stand.on_series()):
            return  # the mean of a scan that is not shown
        if value == "file" and stand.selected != 12:
            return  # it fits only scan 12
        content = stand.disk["mask"] if value == "file" else ""
        # niseg finds the whole brain in scan 15 only, which is brighter
        whole = content == "A" or (value != "file" and anat == ("mean", 15))
        look = stand.species == "mouse" and not whole
        stand.finish("mask", {"n": 1}, look)
        stand.mask, stand.anatomy = (value, content, stand.selected, anat), anat
        if stand.waits is not None and stand.waits[0][0] == "fit" and stand.waits[2] != anat:
            stand.fit = stand.fits(stand.waits[1])
            stand.waits = (stand.waits[0], stand.waits[1], anat)
        stand.lock_atlas()

    def _atlas(self, value):
        value, leave = value if isinstance(value, tuple) else (value, "")
        stand, files = self.stand, self.files
        with self.leaving(leave, "atlas"):
            if value in ("template", "none"):
                self.model.choose_atlas(TEMPLATE if value == "template" else value)
            else:
                content = stand.disk[{"file": "atlas"}.get(value, value)], stand.disk["table"]
                name = "atlas" if value == "file" else "fit"
                self.model.choose_atlas("file", str(files[name]), str(files["table"]))
                value = (value,) + content
        if stand.may("atlas"):
            stand.take("atlas")
            stand.atlas, stand.fit = value, None
            stand.waits = value, stand.selected, stand.anat
            if value[0] == "fit":
                stand.fit = stand.fits(stand.selected)
            stand.lock_atlas()

    def _auto_atlas(self, _value):
        stand = self.stand
        count = len(self.setting.starts)
        self.model.auto_atlas()
        self.model.wait()
        started = self.setting.starts[count:]
        assert len(started) == int(stand.may("t2a")), "auto atlas"
        if not started:
            return
        start = stand.t2a[0] if stand.t2a and stand.t2a[1] == "by hand" else None
        assert flat(started[0]) == flat(start), "the start of the automatic alignment"
        own, master = self.model.atlas(), self.model._loaded.master
        stand.finish("t2a", {"how": "automatic", "from": None})
        stand.t2a = (centers(master.mask, master.affine, own.mask, own.mask_affine, start),
                     "automatic", None)

    def _auto_scan(self, _value):
        stand = self.stand
        self.setting.scan_x = self.setting.middle_x(stand.study, stand.selected)
        self.model.auto_scan()
        self.model.wait()
        far = stand.selected in stand.s2a and stand.s2a[stand.selected][0][0, 3] > 50
        if (stand.may("align") and stand.on_series() and stand.anat != ("mean", stand.selected)
                and stand.mask[0].startswith("niseg") and not far):
            stand.finish("align", {"how": "automatic"})
            stand.s2a[stand.selected] = (shift(1.0), "automatic", None)
            stand.brains.add(stand.selected)

    def _hand(self, value):
        what, target = value
        stand, model = self.stand, self.model
        slot = "align" if what == "scan" else "t2a"
        free = stand.may(slot) and stand.on_series() and not (
            what == "scan" and stand.anat == ("mean", stand.selected))
        model.by_hand(what)
        model.wait()
        assert (model.hand is not None) == free, "by hand: %s" % model.message1
        if not free:
            return
        present = stand.s2a.get(stand.selected) if what == "scan" else stand.t2a
        made_for = {"anatomy": stand.anat, "atlas": stand.atlas if what == "atlas" else ""}
        former = stand.lock.at[(stand.name if what == "scan" else "", slot)][3]
        if present is not None:
            expected = present[0]
        elif former is not None and former["for"] == made_for:
            expected = np.array(former["matrix"])
        else:
            expected = np.eye(4) if what == "scan" else None
        # wholly off the anatomy it starts where it can be seen
        if expected is not None and not (what == "atlas" and expected[0, 3] > 50):
            assert flat(model.hand["start"]) == flat(expected), "the start by hand"
        if target in ("scan", "other study"):
            if target == "scan":
                self._scan(None)
            else:
                self._other_study(None, "hand")
            assert model.hand is None
            return
        if target == "cancel":
            self.api.registration.finish(False, shift(3.0))
            return
        turn, matrix = SPACES[self.api.view.space], shift(target)
        self.api.registration.finish(True, turn @ matrix @ np.linalg.inv(model.hand["start"])
                                     @ np.linalg.inv(turn))
        model.wait()
        stand.finish(slot, {"how": "by hand", "matrix": flat(matrix), "for": made_for})
        if what == "scan":
            stand.s2a[stand.selected] = (matrix, "by hand", None)
        else:
            stand.t2a = (matrix, "by hand", None)

    def _run(self, how):
        stand, model, setting = self.stand, self.model, self.setting
        scan, name, key = stand.selected, stand.name, model.key
        loaded = model._loaded
        before, space = loaded.results.get(key), self.api.view.space
        kept = kept_files(loaded.study.session(key).step("preprocess")["files"])
        setting.holding.clear()
        if how is not None:
            setting.release.clear()
        try:
            model.run_preprocess()
            self.taken()
            running = model.step_busy or loaded.results.get(key) is not before
            assert not running or stand.may("preprocess"), "a run of a closed step"
            if running and how is not None:
                assert setting.holding.wait(20)
                assert stand.lock.start(name, "preprocess")
            if how == "cancel":
                model.cancel()
            elif how == "change":
                other = "1" if model.fields()["smooth_mm"] == 0 else "0"
                self._field(("smooth_mm", other))
            elif how == "reset" and running:
                for step in STEPS:
                    assert model.reset(step), "a reset during a run"
            elif how in ("scan", "anatomy", "nifti", "other study"):
                {"scan": self._scan, "anatomy": self._anatomy_image, "nifti": self._nifti,
                 "other study": self._other_study}[how](None)
                if how == "other study":  # the other one is worked on meanwhile
                    self._species("rat" if self.stand.species == "mouse" else "mouse")
                    self.unchanged()
        finally:
            setting.release.set()
        model.wait()
        for thread in model._threads:
            thread.join(20)
        self.unchanged("run" if running and how == "other study" else "")
        if not running:
            return
        if how is None:
            assert stand.lock.start(name, "preprocess")
        after = loaded.results.get(key)
        if how == "cancel" or after is before:
            stand.lock.run = None
            assert how == "cancel" or after is before is not None or "failed" in model.message2 \
                or "failed" in model.status, "the run was lost"
            assert kept_files(kept) == kept, "the files after a run that was not taken"
            return
        self.seen.add(("run", stand.study))
        stand.lock.finish({"n": 1}, bool(after["warnings"]))
        stand.runs[scan] = [False, space]
        stand.follow()

    def _glm(self, how):
        if self._four("glm", how, self.model.run_glm, lambda: self.model.set_glm_field("p", "0.2")):
            self.seen.add(("glm", "mask" if self.stand.mask else "no mask"))

    def _rest(self, how):
        if self._four("rest", how, self.model.run_rest,
                      lambda: self.model.set_rest_field("radius", "1")):
            self.seen.add(("rest", "mask" if self.stand.mask else "no mask"))

    def _four(self, slot, how, run, change):
        """A run of step 4; whether it gave a result."""
        stand, model, setting = self.stand, self.model, self.setting
        scan, name, key, loaded = stand.selected, stand.name, model.key, model._loaded
        results = getattr(loaded, slot)
        before, free = results.get(key), stand.may(slot)
        setting.holding.clear()
        if how is not None:
            setting.release.clear()
        try:
            run()
            if not free:
                assert not model.step_busy and results.get(key) is before and model.message4
                return False
            assert stand.lock.start(name, slot)
            if how is not None:
                assert setting.holding.wait(20)
            if how == "cancel":
                model.cancel()
            elif how == "change":
                assert change(), "a field during a run"
            elif how == "reset":
                for step in STEPS:
                    assert model.reset(step), "a reset during a run"
            elif how is not None:
                {"scan": self._scan, "anatomy": self._anatomy_image, "nifti": self._nifti,
                 "other study": self._other_study}[how](None)
                if how == "other study":  # the other one is worked on meanwhile
                    self._species("rat" if self.stand.species == "mouse" else "mouse")
                    self.unchanged()
        finally:
            setting.release.set()
        model.wait()
        for thread in model._threads:
            thread.join(20)
        self.unchanged(slot if how == "other study" else "")
        if how == "cancel":
            stand.lock.run = None
            assert key not in results, "a canceled run gave a result"
            return False
        assert key in results, "step 4 was lost: %s %s" % (loaded.message4, model.status)
        stand.lock.finish({"n": 1}, False)
        stand.follow()
        (stand.glms if slot == "glm" else stand.rests).add(scan)
        return True

    def _glm_field(self, value):
        why = self.model.set_glm_field(*value)
        assert (why == "") == self.stand.may("glm"), "GLM field: %r" % why
        if not why:
            self.stand.here["glm"][value[0]] = value[1]

    def _rest_field(self, value):
        why = self.model.set_rest_field(*value)
        assert (why == "") == self.stand.may("rest"), "resting-state field: %r" % why
        if not why:
            self.stand.here["rest"][value[0]] = value[1]

    def _rest_view(self, value):
        self.model.set_rest_view(value)
        assert self.model.rest_fields()["map"] == value
        self.stand.here["rest"]["map"] = value

    def _pair(self, value):
        self.model.pick_pair(*value)
        self.seen.add(("pair", self.model.matrix_line().count("without global signal")))

    def used_by_hand(self, made, affine):
        """The voxels of step 4."""
        if self.stand.mask is None:
            return window_model_analysis.signal_voxels(made.mean, affine)[0]
        master, scan = self.model._loaded.master, self.stand.selected
        return steps.place_mask(
            master.mask, master.affine, made.series.shape[:3], affine,
            scan_to_anatomy=self.stand.s2a.get(scan, (np.eye(4),))[0]).mask > 0

    def rest_by_hand(self):
        """What of the resting state is not as rest and analysis called by hand give it."""
        stand, model, api = self.stand, self.model, self.api
        kept, loaded = model.rest_result(), model._loaded
        for key, (result, seed) in list(self.at_seed.items()):
            if key != model.key and key in loaded.rest and (
                    loaded.rest[key] is not result or result.seed is not seed):
                return "the seed map of another scan"
        layers = [v for v in api.layers.items.values()
                  if v["name"].startswith(("Seed map", "ALFF", "fALFF", "ReHo"))]
        if (kept is not None) != (stand.selected in stand.rests):
            return "the resting-state result"
        if kept is None:
            self.at_seed.pop(model.key, None)
            return "an old resting-state map" if layers or model.rest_matrix() else ""
        self.at_seed[model.key] = kept, kept.seed
        fields = dict({"seed": "crosshair", "radius": None, "map": "seed", "reho": True,
                       "signal": "out" if stand.here["fields"].get("global_signal") else "keep"},
                      **stand.here["rest"])
        if id(kept) not in self.hand_made:
            made, affine = window_model_rest.read_rest(model.session.step("preprocess")["files"][0])
            used, atlas, labels = self.used_by_hand(made, affine), model.atlas(), None
            if atlas is not None:
                labels = steps.place_atlas(
                    atlas.labels, atlas.affine, used.shape, affine, mask=used, table=atlas.table,
                    atlas_to_anatomy=stand.t2a[0],
                    scan_to_anatomy=stand.s2a.get(stand.selected, (np.eye(4),))[0]).labels
            out = bool(made.record["settings"]["global_signal"])
            made = window_model_rest._with_model(made, affine, used, out)
            self.hand_made[id(kept)] = kept, made, affine, used, labels, self.setting.run_rest(
                made, affine, used, analysis.RestSettings(both=labels is not None,
                                                          reho=fields["reho"]),
                labels, None if labels is None else atlas.table)
        _kept, made, affine, used, labels, hand = self.hand_made[id(kept)]
        if not np.array_equal(kept.mask, used):
            return "the voxels of the resting state"
        for name in ("alff", "falff", "reho"):
            mine, other = getattr(kept.result, name), getattr(hand, name)
            if (mine is None) != (other is None) or (
                    mine is not None and not np.allclose(mine, other, equal_nan=True)):
                return "the map " + name
        matrix = model.rest_matrix()
        if (matrix is None) != (labels is None):
            return "the matrix"
        if fields["map"] == "seed":
            if kept.seed is None:
                return "no seed map" if self.pointed else ""
            out, kind, at, radius = kept.seed.place
            if out != (fields["signal"] == "out") or kind != (
                    "voxel" if fields["seed"] == "crosshair" else "region"):
                return "a seed of other settings"
            if kind == "voxel":
                size = 0.5 * 1.5 if fields["radius"] is None else float(fields["radius"])
                if radius != size:
                    return "the radius"
                place = np.linalg.inv(SPACES[api.view.space] @ affine) @ api.layers.get_image()[1]
                place = tuple(int(v) for v in np.rint(
                    (place @ np.append(api.view.crosshair, 1.0))[:3]))
                if self.pointed and stand.on_series() and used[place] and at != place:
                    return "the place of the seed"
                away = (np.indices(used.shape).T - at).T * 0.5
                where = used & (np.sqrt((away ** 2).sum(axis=0)) < size + 1e-3)
            else:
                where = used & (labels == at)
            if kept.seed not in self.hand_made:
                self.hand_made[kept.seed] = analysis.seed_map(made, affine, used, where,
                                                              global_signal=out).values
            values = self.hand_made[kept.seed]
        else:
            values = getattr(hand, fields["map"])
        if len(layers) != int(stand.on_series()):
            return "%d resting-state layers" % len(layers)
        if layers:
            shown = window_model._canonical(np.where(used, values, np.nan),
                                            SPACES[api.view.space] @ affine)[0]
            if not np.allclose(np.tanh(layers[0]["data"]), np.tanh(shown), atol=1e-3,
                               equal_nan=True):
                return "the resting-state map that is shown"
        return ""

    def _glm_view(self, value):
        self.model.set_glm_view(*value)
        if value[0] == "map" or value[1] in COMPARE_OF[self.stand.here["events"]]:
            self.stand.here["glm"][value[0]] = value[1]

    def glm_by_hand(self):
        """What of step 4 is not as run_task called by hand gives it, "" when all is."""
        stand, model, api = self.stand, self.model, self.api
        kept = model.glm_result()
        layers = [v for v in api.layers.items.values() if v["name"].startswith("GLM")]
        model.make_glm_curves()
        curves = model.glm_curves()
        if (kept is not None) != (stand.selected in stand.glms):
            return "the GLM result"
        if kept is None:
            return "an old map, table or curve" if layers or model.glm_table() or curves else ""
        here = stand.here
        fields = dict({"p": 0.001, "correction": "cluster", "response": "double-gamma", "map": "z"},
                      **here["glm"])
        if id(kept) not in self.hand_made:
            made, affine = window_model_analysis.read_preprocessed(
                model.session.step("preprocess")["files"][0])
            used = self.used_by_hand(made, affine)
            weights = {"x > rest": {"x": 1.0}, "y > rest": {"y": 1.0}, "x > y": {"x": 1.0, "y": -1.0}}
            self.hand_made[id(kept)] = kept, affine, self.setting.run_task(
                made, affine, used, analysis.TaskSettings(
                    response=fields["response"], p=float(fields["p"]),
                    correction=fields["correction"],
                    global_signal=bool(here["fields"].get("global_signal")),
                    contrasts={n: weights[n] for n in COMPARE_OF[here["events"]]}),
                event_rows(here["events"]))
        _kept, affine, hand = self.hand_made[id(kept)]
        # what the run was given, also where another value would give the same maps and tables
        given, wanted = kept.result.settings.as_dict(), hand.settings.as_dict()
        other = sorted(n for n in wanted if given[n] != wanted[n])
        if other:
            return "the GLM setting " + ", ".join(other)
        if not np.array_equal(kept.result.mask, hand.mask):
            return "the voxels of the GLM"
        for name, found in hand.maps.items():
            for kind in ("z", "effect"):
                if not np.allclose(kept.result.maps[name][kind], found[kind], equal_nan=True):
                    return "the GLM map %s of %s" % (kind, name)
        name = fields.get("compare")
        if name not in hand.maps:
            name = "x > rest"
        rows = hand.clusters[name]["table"]
        if [r["size"] for r in model.glm_table()] != [r["size"] for r in rows]:
            return "the GLM table"
        passed = hand.clusters[name]["labels"] > 0
        if len(layers) != int(stand.on_series() and passed.any()):
            return "%d GLM layers" % len(layers)
        if layers:
            values = hand.maps[name]["effect" if fields["map"] == "percent" else "z"]
            shown = window_model._canonical(np.where(passed, values, np.nan),
                                            SPACES[api.view.space] @ affine)[0]
            if not np.allclose(layers[0]["data"], shown, equal_nan=True):
                return "the GLM map that is shown"
        if stand.on_series():
            at = np.append(api.view.crosshair, 1.0)
            voxel = np.linalg.inv(SPACES[api.view.space] @ affine) @ api.layers.get_image()[1] @ at
            voxel = tuple(int(v) for v in np.rint(voxel[:3]))
            if (curves["fit"] is not None) != bool(hand.mask[voxel]):
                return "the GLM curve"
            if curves["fit"] is not None and not np.allclose(
                    curves["fit"].fitted, analysis.fit_curve(hand, voxel).fitted, equal_nan=True):
                return "the GLM curve"
        elif curves["fit"] is not None:
            return "a GLM curve of another image"
        return ""

    def _scan(self, _value):
        self._look(15 if self.stand.selected == 12 else 12)

    def _back(self, _value):
        self._look(self.stand.selected)

    def _look(self, scan):
        self.api.look_at(scan)
        self.settle()
        self.looked(scan)

    def looked(self, scan):
        """The viewer shows this scan of the study now."""
        stand = self.stand
        stand.view = scan
        if scan in stand.scans:
            if scan != stand.selected:
                stand.preview = False
            stand.selected = scan
            stand.here["seen"] = True

    def _anatomy_image(self, _value):
        self._look(5)

    def _nifti(self, _value):
        self.api.open_nifti(str(self.setting.folder / "anat.nii.gz"))
        self.settle()
        self.stand.view = "nifti"

    def _other_study(self, value, job=""):
        """The other study, at a scan or at the one it was left with; ``job`` of the study that
        is left can end meanwhile."""
        self.unchanged()
        self.hidden[self.model._loaded.key] = self.kept(self.model._loaded)
        former = self.stand
        study = "other" if former.study == "study" else "study"
        if study not in self.stands:
            self.stands[study] = Stand(study, value or 12, self.remembered)
        stand = self.stand = self.stands[study]
        stand.crosshair, stand.space, stand.disk = former.crosshair, former.space, former.disk
        scan = value or stand.selected
        self.api.open_study(str(self.setting.folder / study), scan)
        self.settle()
        self.unchanged(job)
        self.looked(scan)

    def _preview(self, _value):
        self.model.preview()
        self.taken()
        if self.stand.is_open(self.stand.selected, "preprocess"):
            self.stand.preview = True

    def taken(self):
        """Step 2 was run or previewed: what was ready before it is taken, or it is refused."""
        stand, model = self.stand, self.model
        if stand.before("preprocess") is not None:
            if model._loaded.steps.status(model.key, "preprocess") == CLOSED:
                assert model.message2, "step 2 was refused without a word"
            else:
                stand.take("preprocess")
                self.seen.add("taken")

    def _crosshair(self, value):
        self.api.view.crosshair = self.stand.crosshair = value
        self.api.events.emit("crosshair_changed")

    def _space(self, value):
        self.api.view.space = self.stand.space = value
        self.api.events.emit("viewer_ready")

    def _disk(self, value):
        content = "B" if self.stand.disk[value] == "A" else "A"
        self.stand.disk[value] = content
        self.setting.write(self.setting.folder / "mine", {value: content})
        self.model.changed()

    # -- the comparison ------------------------------------------------------------

    def check(self):
        """The first difference from the fresh model, "" when there is none."""
        stand, steps = self.stand, self.model._loaded.steps
        for scan, name in NAME.items():
            first = stand.lock.first_open(name)
            for step in STEPS:
                expected = (LOCKED if stand.lock.locked(name, step)
                            else OPEN if step == first else CLOSED)
                if steps.status(key_of(self.model, scan), step) != expected:
                    return "%s of scan %d is not %s" % (step, scan, expected)
        key = stand.key()
        if key not in self.known:
            self.known[key] = fresh_of(self.setting, stand)
        want = self.known[key]
        have = seen_of(self.model, self.api, stand)
        self.last = have, want
        wrong = self.glm_by_hand() or self.rest_by_hand()
        if wrong:
            return wrong
        where = "" if stand.on_series() else " (off the series)"
        return ", ".join(n + where for n in want
                         if have[n] != want[n] and n + where not in self.ignore)


def fresh_of(setting, stand):
    """What a fresh model shows that is given only the choices of ``stand``."""
    seen = [n for n, one in stand.scans.items() if one["seen"]]
    model, api = setting.model(stand.space, stand.study, seen[0])
    lock = stand.lock

    def do(why):
        assert why == "", "the fresh model: %s" % why

    def look(scan):
        api.look_at(scan)
        model.wait()

    def give(one):
        do(model.set_tr(one["tr"], model.key))
        do(model.set_left_out(one["left"], model.key))
        if one["events"]:
            do(set_events_of(model, one["events"]))
        model.set_mode(one["mode"])

    def set_anatomy():
        if stand.anatomy is not None:
            if isinstance(stand.anatomy, tuple):
                look(stand.anatomy[1])
            model.set_anatomy("mean" if isinstance(stand.anatomy, tuple) else stand.anatomy)

    def make_mask():
        source, content, scan, anat = stand.mask
        look(scan)
        model.set_anatomy("mean" if isinstance(anat, tuple) else anat)
        model.make_mask(source, str(setting.write(setting.folder / ("mask" + content), {
            "mask": content})["mask"]) if source == "file" else None)
        model.wait()
        assert model._loaded.master is not None, "the fresh model: %s" % model.message1

    try:
        api.view.crosshair = stand.crosshair
        model.set_species("")
        first = [n for n in seen if lock.locked(NAME[n], "scan")]
        for scan in seen:  # an open "Scan & events" is opened again at the end
            look(scan)
            if scan in first:
                give(stand.scans[scan])
            do(model.continue_step("scan"))
        if lock.passed:
            set_anatomy()
            do(model.pass_over())
        locked = lock.locked("A", "mask") and not lock.passed
        if locked:
            make_mask()
        elif stand.atlas is not None and not lock.passed:  # an atlas kept by a reset of 1a
            with_mask(model)
        scan = stand.selected
        if stand.atlas is not None and not lock.passed:
            if stand.fit in stand.scans:
                scan = stand.fit
            elif isinstance(stand.fit, tuple):
                scan = stand.fit[1]
            elif stand.atlas[0] == "fit" and stand.fit is None:
                scan = 15
            if locked:
                model.set_species(stand.species)
            look(scan)
            if stand.atlas == "none":
                model.choose_atlas("none")
            elif stand.atlas == "template":
                model.choose_atlas(TEMPLATE)
            else:
                kind, content, table = stand.atlas
                name = "atlas" if kind == "file" else "fit"
                files = setting.write(setting.folder / "".join(stand.atlas),
                                      {name: content, "table": table})
                model.choose_atlas("file", str(files[name]), str(files["table"]))
            model.wait()
            assert model._loaded.steps.status(model.key, "atlas") == LOCKED, model.message1
            if not lock.locked("A", "atlas"):
                if stand.atlas != "none":
                    model._loaded.atlas.fit = {("mean", 12): "mean:%s" % key_of(model, 12),
                                               12: key_of(model, 12), None: ""}[stand.fit]
                do(model.reset("atlas"))
        for scan in seen:
            look(scan)
            if scan in stand.brains:
                setting.scan_x = setting.middle_x(stand.study, scan)
                model.auto_scan()
                model.wait()
            here = model._s2a(model.key)["matrix"]
            if scan in stand.s2a and flat(stand.s2a[scan][0]) != flat(here):
                assert hand(model, api, "scan", stand.s2a[scan][0])
        if stand.t2a is not None and stand.t2a[1] != "grid":
            assert hand(model, api, "atlas", stand.t2a[0])
        aligned = [n for n in seen if lock.at[(NAME[n], "align")][0]]
        for scan in aligned:
            look(scan)
            do(model.continue_step("align"))
        if lock.at[("", "t2a")][0] and not aligned:  # locked, and this scan opened again
            free = [n for n in seen if n != stand.t2a[2]]
            look(free[0])
            moved = stand.s2a.get(free[0])
            do(model.continue_step("align"))
            do(model.reset("align"))
            if moved is not None:
                if free[0] in stand.brains:
                    setting.scan_x = setting.middle_x(stand.study, free[0])
                    model.auto_scan()
                    model.wait()
                assert hand(model, api, "scan", moved[0])
        if not locked and not lock.passed:
            if stand.atlas is not None:
                do(model.reset("mask"))
            model.set_species(stand.species)
            if stand.mask is not None:
                make_mask()
            set_anatomy()
        elif not lock.locked("A", "atlas"):
            model.set_species(stand.species)
        model.species = stand.species  # it is kept through "No mask, no atlas"
        for scan in seen:
            if scan not in first:
                look(scan)
                do(model.reset("scan"))
                give(stand.scans[scan])
        look(stand.selected)
        if stand.t2a is None and model._loaded.t2a is not None:
            # reset where step 1c is closed: the grid places it again once another scan is shown
            look(next(n for n in seen if n != stand.selected))
            do(model.continue_step("align"))
            look(stand.selected)
            do(model.reset("align", True))
        if stand.is_open(stand.selected, "preprocess"):
            for name, value in stand.here["fields"].items():
                do(model.set_field(name, value))
            if stand.here["motion"]:
                content = stand.here["motion"]
                files = setting.write(setting.folder / ("motion" + content), {"motion": content})
                model.set_motion_file(str(files["motion"]))
            if stand.selected in stand.runs:
                again, space = stand.runs[stand.selected]
                api.view.space = space  # motion correction resamples in its voxel order
                api.events.emit("viewer_ready")
                model.run_preprocess()
                model.wait()
                api.view.space = stand.space
                api.events.emit("viewer_ready")
                if again:
                    model.continue_step("preprocess")
        if stand.is_open(stand.selected, "glm"):
            for name, value in stand.here["glm"].items():
                if name in ("map", "compare"):
                    model.set_glm_view(name, value)
                else:
                    do(model.set_glm_field(name, value))
            if stand.selected in stand.glms:
                model.run_glm()
                model.wait()
                assert model.glm_result() is not None, "the fresh model: %s" % model.message4
        if stand.is_open(stand.selected, "rest"):
            for name, value in stand.here["rest"].items():
                if name == "map":
                    model.set_rest_view(value)
                else:
                    do(model.set_rest_field(name, value))
            if stand.selected in stand.rests:
                model.run_rest()
                model.wait()
                assert model.rest_result() is not None, "the fresh model: %s" % model.message4
        if stand.preview:
            model.preview()
            settle_preview(model)
        if stand.view == 5:
            look(5)
        elif stand.view == "nifti":
            api.open_nifti(str(setting.folder / "anat.nii.gz"))
            model.wait()
        settle_preview(model)
        return seen_of(model, api, stand)
    finally:
        model.close()


def seen_of(model, api, stand):
    """What is shown and kept, by name."""

    layers = sorted((v["name"], v["data"].tobytes(), sorted(v["names"].items()),
                     sorted(v["colors"].items())) for v in api.layers.items.values()
                    # Play.glm_by_hand and Play.rest_by_hand look at the map of step 4
                    if not v["name"].startswith(("GLM", "Seed map", "ALFF", "fALFF", "ReHo")))
    assert model.key is not None and model._loaded.numbers[model.key] == (stand.selected, 1)
    steps, two = model._loaded.steps, stand.is_open(stand.selected, "preprocess")
    text, atlas = model.step_one_text, model.atlas()
    out = {
        "layers": layers, "anatomy": model.anatomy(), "scans": model.scans(),
        "mask": (model.mask_volume_text(), model.mask_text() if model._loaded.master else ""),
        "atlas": None if atlas is None else (
            atlas.name, atlas.fit, atlas.table,
            window_model._content_id(atlas.labels, atlas.affine)),
        "atlas place": model.atlas_alignment(), "scan place": model.scan_alignment(),
        "reasons": text.partition("Look at it:")[2], "species": model.species,
        "values": (model.mode, model.session.value("tr"), model.session.value("left_out"),
                   repr(model.events())),
        "fields": None, "left": None, "preview": None, "result": None,
        # without the note of the last click, which a fresh model has no reason to show
        "glm": (sorted(model.glm_fields().items()),
                [t for t in model.glm_lines().split("\n") if t != model.message4])
        if stand.is_open(stand.selected, "glm") else None,
        "rest": sorted((n, str(v)) for n, v in model.rest_fields().items())
        if stand.is_open(stand.selected, "rest") else None,
        "step 1": [row["steps"]["mask_atlas"] for row in model.rows()],
        "parts": [(part.key, color, word) for part, _title, color, word in model.parts()],
        "buttons": [(model.step_line(p.key), model.resets(p.key), model.continues(p.key))
                    for p in window_model.PARTS],
        "locks": [steps.status(model.key, s) for s in STEPS + ("t2a",)]}
    if not two:
        assert not model.preview_on and model.preview_data is None, "a preview of a closed step"
        return out
    fields = model.fields()
    out["fields"] = (sorted((n, str(v)) for n, v in fields.items() if n != "low_chosen"),
                     model.motion_file().rpartition("/")[2])
    out["left"] = model.estimate()
    data = model.preview_data
    if model.preview_on:
        out["preview"] = model.preview_line if data is None else (
            data["at"], data["before"].tobytes(), np.round(data["after"], 5).tolist(),
            model.preview_line)
    if model.can_show():
        files = model.session.step("preprocess")["files"]
        kept = window_model_rest.kept_result(files[0])
        data, meta = kept.shown(), kept.meta
        data, affine = window_model._canonical(np.asarray(data), np.asarray(meta["affine"]))
        out["result"] = np.round(affine, 6).tolist(), np.round(data, 1).tobytes()
    return out


def play_model(order, folder, ignore=(), last_only=False, seen=None):
    """Play the actions; (number of the action, what differs) of the first difference.

    ``last_only``: compare after the last action only.
    """
    monkeypatch = pytest.MonkeyPatch()
    play = None
    try:
        setting = Setting(monkeypatch, folder)
        play = Play(setting)
        play.ignore = ignore
        play.seen = play.seen if seen is None else seen
        for number, action in enumerate(order):
            try:
                play.do(action)
                found = play.check() if not last_only or number == len(order) - 1 else ""
            except AssertionError as exc:
                found = "refused otherwise: %s" % (str(exc).splitlines() or ["?"])[0]
            except Exception as exc:  # noqa: BLE001 - nothing the user does may raise
                found = "raised %s: %s" % (type(exc).__name__, exc)
            if found:
                return number, found
        return None
    finally:
        if play is not None:
            play.close()
        monkeypatch.undo()


def failing(order, ignore=(), last_only=False, seen=None):
    folder = Path(tempfile.mkdtemp())
    try:
        return play_model(order, folder, ignore, last_only, seen)
    finally:
        shutil.rmtree(str(folder), ignore_errors=True)


def shortest_order(order, what, ignore=()):
    """Drop actions while the same difference is still found."""
    step = max(1, len(order) // 2)
    while True:
        at, shorter = 0, False
        while at < len(order):
            fewer = order[:at] + order[at + step:]
            found = failing(fewer, ignore, True) if fewer else None
            if found is not None and found[1] == what:
                order, shorter = fewer[:found[0] + 1], True
            else:
                at += step
        if step == 1 and not shorter:
            return order
        step = max(1, step // 2)


#: what 15 random orders do not reach: step 1 passed over, and a reset of a locked step 2
SELDOM = [("mode", "task"), ("events", "2"), ("continue", None), ("pass", None), ("run", None),
          ("continue", None), ("reset", ("preprocess", False))]


#: the steps in another order than their numbers: step 2 at once, the atlas before the mask
AHEAD = [[("run", None), ("continue", None), ("reset", ("scan", False)), ("preview", None)],
         [("atlas", "fit"), ("run", None), ("other study", None), ("other study", None),
          ("anatomy", "scan:5:1"), ("mask", "niseg:unet/r1"), ("hand", ("atlas", 0.5))],
         [("atlas", "template"), ("atlas", "file"), ("mask", ("file", "leave")),
          ("reset", ("mask", False)), ("mask", "niseg:unet/r1")],
         [("atlas", "none"), ("run", None), ("reset", ("mask", False)), ("mask", "file"),
          ("continue", None), ("run", None)],
         [("species", "mouse"), ("atlas", "fit"), ("mask", "niseg:unet/r1"), ("run", None),
          ("continue", None), ("hand", ("atlas", 0.0)), ("continue", None), ("run", None)]]


def test_random_orders_of_all_actions():
    """BRKRAW_FMRI_ACTIONS=5000 plays more orders, from BRKRAW_FMRI_SEED on."""
    count = int(os.environ.get("BRKRAW_FMRI_ACTIONS", "300"))
    first = int(os.environ.get("BRKRAW_FMRI_SEED", "1"))
    seen = set()
    # step 4 is reached for certain by the tests of every order that matters
    reached = {"scan", "mask", ("reset", "align", True)} | {
        ("reset", s, False) for s in STEPS if s not in window_lock.MODES} | {
        ("run", study) for study in STUDIES}
    assert failing(SELDOM, seen=seen) is None
    for order in AHEAD:
        assert failing(order, seen=seen) is None, order
    assert "taken" in seen
    assert {"mask", ("reset", "preprocess", False)} <= seen
    orders = max(1, count // 60)
    for number, seed in enumerate(range(first, first + max(orders, 15))):
        if number >= orders and (count != 300 or reached <= seen):
            break  # at least that many, and as many as reach every reset and run
        order = random_actions(seed, 60)
        found = failing(order, seen=seen)
        if found is not None:
            short = shortest_order(order[:found[0] + 1], found[1])
            pytest.fail("seed %d, %s after %r" % (seed, found[1], short))
    if count == 300:
        assert reached <= seen, reached - seen


#: a scan from opening to the GLM, step after step; "2": without a mask and an atlas
TO_THE_GLM = {
    "mask": [("mode", "task"), ("events", "1"), ("continue", None), ("mask", "file"),
             ("atlas", "fit"), ("continue", None), ("run", None), ("continue", None)],
    "no mask": [("mode", "task"), ("events", "2"), ("continue", None), ("pass", None),
                ("run", None), ("continue", None)]}


@pytest.mark.parametrize("how", sorted(TO_THE_GLM))
def test_the_glm_in_every_order_that_matters(how):
    """Run, cancel, reset, every field, another scan and back and two studies, step by step."""
    to_glm = TO_THE_GLM[how]
    order = to_glm + [("glm field", ("p", "0.2")), ("glm", "cancel"), ("glm", None)]
    order += [("glm view", v) for v in (("map", "percent"), ("compare", "x > y"), ("map", "z"))]
    order += [("glm field", ("p", "0.01")), ("scan", None), ("scan", None), ("anatomy image", None),
              ("back", None), ("space", "raw"), ("crosshair", CROSSHAIRS[2]), ("glm", None)]
    for field in (("response", "gamma"), ("correction", "none"), ("p", "0.01")):
        order += [("reset", ("glm", False)), ("glm field", field), ("glm", None)]
    order += [("other study", 12)] + to_glm + [("glm", "other study"), ("other study", None),
                                               ("reset", ("glm", False)), ("glm", "scan"),
                                               ("scan", None), ("reset", ("glm", False)),
                                               ("glm", "reset"), ("reset", ("preprocess", False)),
                                               ("field", ("smooth_mm", "1")), ("run", None),
                                               ("continue", None), ("glm", "change"),
                                               ("reset", ("mask", False)), ("other study", None)]
    seen = set()
    assert failing(order, seen=seen) is None
    assert ("glm", how) in seen and ("reset", "glm", False) in seen


@pytest.mark.parametrize("change", ["kept", "field"])
def test_the_driver_sees_a_fault_of_the_glm(monkeypatch, change):
    """An old result that stays after a reset, and a field that does not reach the run."""
    order = TO_THE_GLM["no mask"] + [("glm field", ("p", "0.2")), ("glm", None),
                                     ("reset", ("glm", False))]
    if change == "kept":
        real = FmriModel._follow_lock

        def faulty(model, loaded):
            kept = dict(loaded.glm)
            real(model, loaded)
            loaded.glm.update(kept)

        monkeypatch.setattr(FmriModel, "_follow_lock", faulty)
        assert failing(order)[0] == len(order) - 1
    else:
        real_settings = FmriModel._glm_settings
        monkeypatch.setattr(FmriModel, "_glm_settings", lambda model, fields=None: real_settings(
            model, dict(fields or model.glm_fields(), p=0.001)))
        number, what = failing(order)
        assert number == len(order) - 2 and what == "the GLM setting p"


#: a resting scan from opening to the connectivity
TO_THE_REST = {how: [a for a in order if a[0] not in ("mode", "events")]
               for how, order in TO_THE_GLM.items()}


@pytest.mark.parametrize("how", sorted(TO_THE_REST))
def test_the_rest_in_every_order_that_matters(how):
    """K2 to K4: as the GLM; the crosshair and the map are free while the step is locked."""
    to_rest = TO_THE_REST[how]
    order = to_rest + [("rest field", ("radius", 1.0)), ("rest", "cancel"), ("rest", None)]
    order += [("crosshair", c) for c in CROSSHAIRS] + [("rest view", "reho"), ("rest view", "seed")]
    order += [("pair", (0, 1)), ("rest field", ("radius", 0.0)), ("rest", None),
              ("scan", None), ("crosshair", CROSSHAIRS[0]), ("scan", None),
              ("anatomy image", None), ("back", None), ("space", "raw"),
              ("crosshair", CROSSHAIRS[2])]
    seed = "region:1" if how == "mask" else "crosshair"
    order += [("reset", ("rest", False)), ("rest field", ("signal", "out")),
              ("rest field", ("seed", seed)), ("rest field", ("reho", False)), ("rest", None),
              ("crosshair", CROSSHAIRS[1])]
    order += [("other study", 12)] + to_rest + [
        ("rest", "other study"), ("crosshair", CROSSHAIRS[0]), ("other study", None),
        ("crosshair", CROSSHAIRS[2]), ("reset", ("rest", False)), ("rest", "scan"), ("scan", None),
        ("reset", ("rest", False)), ("rest", "reset"), ("reset", ("preprocess", False)),
        ("field", ("smooth_mm", "1")), ("run", None), ("continue", None), ("rest", "change"),
        ("reset", ("mask", False)), ("other study", None)]
    seen = set()
    assert failing(order, seen=seen) is None
    assert {("rest", how), ("reset", "rest", False), ("pair", int(how == "mask"))} <= seen


@pytest.mark.parametrize("fault", ["kept", "field", "other scan"])
def test_the_driver_sees_a_fault_of_the_rest(monkeypatch, fault):
    """An old result after a reset, a field that does not reach the run, a wrong scan's seed map."""
    order = TO_THE_REST["no mask"] + [("rest field", ("radius", 1.0)), ("rest", None)]
    if fault == "kept":
        order.append(("reset", ("rest", False)))
        real = FmriModel._follow_lock

        def faulty(model, loaded):
            kept = dict(loaded.rest)
            real(model, loaded)
            loaded.rest.update(kept)

        monkeypatch.setattr(FmriModel, "_follow_lock", faulty)
    elif fault == "field":
        real_fields = FmriModel.rest_fields
        monkeypatch.setattr(FmriModel, "rest_fields",
                            lambda model: dict(real_fields(model), radius=0.0))
    else:
        order += [("scan", None), ("crosshair", CROSSHAIRS[0])]
        real_moved = FmriModel._rest_moved

        def moved(model):
            real_moved(model)
            for key, kept in model._loaded.rest.items():
                if key != model.key:
                    kept.seed = None

        monkeypatch.setattr(FmriModel, "_rest_moved", moved)
    number, what = failing(order)
    assert number == len(order) - 1
    assert what == {"kept": "the resting-state result", "field": "the radius",
                    "other scan": "the seed map of another scan"}[fault]


def first_key(loaded):
    return loaded.order[0]


#: a fault put into a method: what it does to every study that is not shown, and where it is seen
FAULTS = {
    "species": ("set_species", ("species", "rat"), "species",
                lambda one: setattr(one, "species", "cat")),
    "field": ("set_field", ("field", ("smooth_mm", "1")), "vals",
              lambda one: one.vals.setdefault(first_key(one), {}).update(smooth_mm="9")),
    "TR": ("set_tr", ("tr", "3"), "study",
           lambda one: one.study.session(first_key(one)).change("tr", 3.0)),
    "lock": ("set_mode", ("mode", "task"), "steps",
             lambda one: one.steps._scans[first_key(one)]["scan"].update(locked=False)),
    "file": ("set_left_out", ("left", "2"), "files",
             lambda one: os.utime(str(next(Path(one.results[first_key(one)]["folder"])
                                           .rglob("*"))), ns=(1, 1))),
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_the_driver_sees_a_change_of_the_study_not_shown(monkeypatch, name):
    """At the very action that makes it, not when that study is shown again."""
    method, action, place, harm = FAULTS[name]
    order = [("continue", None), ("pass", None), ("run", None), ("other study", 12), action]
    assert failing(order) is None
    real = getattr(FmriModel, method)

    def faulty(model, *args):
        out = real(model, *args)
        for one in model._studies.values():
            if one is not model._loaded:
                harm(one)
        return out

    monkeypatch.setattr(FmriModel, method, faulty)
    number, what = failing(order)
    assert number == 4 and "the study not shown was changed: %s" % place in what
    if name == "species":  # and while a run of the study that is not shown goes on
        number, what = failing(order[:2] + [("run", "other study")])
        assert number == 2 and "the study not shown was changed: species" in what


def on_leaving(monkeypatch, harm):
    """Plant a fault: ``harm(model, study)`` for the study that is left for another one."""
    real = FmriModel._switch

    def faulty(model, key):
        former = model._loaded
        out = real(model, key)
        if former is not None and former is not out:
            harm(model, former)
        return out

    monkeypatch.setattr(FmriModel, "_switch", faulty)


@pytest.mark.parametrize("kind, value, place", [
    ("mask", ("file", "leave"), "master"), ("atlas", ("fit", "leave"), "atlas")])
def test_the_driver_excuses_no_job_that_did_not_run(monkeypatch, kind, value, place):
    """A refused mask or atlas writes nothing: a change by the switch itself is a fault."""
    order = [("continue", None), ("pass", None), (kind, value)]  # locked by "No mask, no atlas"
    assert failing(order) is None
    on_leaving(monkeypatch, lambda model, one: setattr(one, place, "planted"))
    number, what = failing(order)
    assert number == 2 and "the study not shown was changed: %s" % place in what


def test_the_driver_sees_a_study_that_is_gone(monkeypatch):
    order = [("continue", None), ("other study", 12)]
    assert failing(order) is None
    on_leaving(monkeypatch, lambda model, one: model._studies.pop(one.key))
    number, what = failing(order)
    assert number == 1 and "a study is gone: study" in what


# -- niseg on the grid of its training images ----------------------------------

EPI_LINE = "SORDINO model: use the anatomy"


def found_at_once(monkeypatch):
    """The search for the place of a scan ends where it starts, with a good overlap."""
    from brkraw_fmri import resample

    monkeypatch.setattr(resample, "mask_affine", lambda *_args, **_more: SimpleNamespace(
        matrix=np.eye(4), dice_before=0.9, dice_after=0.9, reasons=[]))


@pytest.mark.parametrize("space", sorted(SPACES))
def test_niseg_is_told_the_same_at_both_places(opened, monkeypatch, space):
    """The species, and the true affine whatever space the viewer shows."""
    model, api, _ = opened
    asked = []

    def spy(image, affine, *, species="", **more):
        asked.append((np.array(image), np.array(affine), species))
        return predict(image, affine, **more)

    monkeypatch.setattr(niseg, "predict", spy)
    api.view.space = space
    api.events.emit("viewer_ready")
    go(model, "mask")
    model.set_species("rat")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    model.auto_scan()
    model.wait()
    assert len(asked) == 2, model.message1
    right, grid = window_model._canonical(body(), AFFINE)
    for image, affine, species in asked:
        assert species == "rat" and np.allclose(affine, grid, atol=1e-6)
        assert np.corrcoef(image.ravel(), right.ravel())[0, 1] > 0.99


def test_the_species_of_the_template_is_told_when_none_is_chosen(opened, monkeypatch):
    model, _, _ = opened
    told = []
    monkeypatch.setattr(niseg, "predict", lambda image, affine, species="", **more: (
        told.append(species) or predict(image, affine, **more)))
    with_mask(model)
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    assert model.species == "" and model.atlas().species == "rat"
    with_mask(model)
    go(model, "mask")
    model.set_species("mouse")  # what the user says goes first
    with_mask(model)
    assert told == ["", "rat", "mouse"]


@pytest.mark.parametrize("method, said", [("Bruker:EPI", True), ("User:sordino", False), ("", False)])
def test_the_line_about_epi(monkeypatch, tmp_path, method, said):
    """Only for a model of the table on the mean of an EPI; it changes nothing else."""
    monkeypatch.setitem(niseg.TRAINED_ON, "r1", ("LAS", 25.6, "made"))
    monkeypatch.setitem(STUDY, 12, dict(STUDY[12], VisuAcqSequenceName="<%s>" % method))
    path = str(tmp_path / "study")
    install(monkeypatch, path, tmp_path)
    stand_ins(monkeypatch, tmp_path)
    if "sordino" in method:  # its volume TR is that of the spokes, never the viewer's
        import brkraw

        load = brkraw.load

        def with_spokes(folder):
            loader = load(folder)
            loader.avail[12].file_method = {"NPro": 3200, "PVM_RepetitionTime": 0.625}
            return loader

        monkeypatch.setattr(brkraw, "load", with_spokes)
    model = FmriModel(FakeApp(StepsAPI(path)))
    model.attach()
    model.wait()
    model.load_sources()
    model.wait()
    assert model.anatomy() == "mean"
    with_mask(model)
    assert (EPI_LINE in model.step_one_text) == said and model._loaded.master is not None
    assert sum("it finds about half the brain" in text for text in model.api.logged) == int(said)
    assert not any("EPI" in r for r in model.step_one_reasons())  # a line, no reason to look
    with_mask(model, "niseg:unet/r2")  # not in the table
    assert model._loaded.master is not None and EPI_LINE not in model.step_one_text
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    assert EPI_LINE not in model.step_one_text
    go(model, "align")
    found_at_once(monkeypatch)
    model.auto_scan()  # niseg looks at the EPI itself
    model.wait()
    assert model._s2a(model.key)["how"] == "automatic"
    assert model.step_one_text.count(EPI_LINE) == int(said)
    go(model, "mask")
    model.set_anatomy("mean")
    monkeypatch.setattr(niseg, "predict", lambda image, affine, **_: (image > 1e9, {}))
    with_mask(model)
    assert "holds no voxel" in model.message1 and model.message1.count(EPI_LINE) == int(said)
    model.close()


def test_the_method_of_a_scan_is_read_from_the_study(monkeypatch):
    import brkraw

    loader = FakeLoader(STUDY)
    loader.avail[12].file_method = {"Method": "<User:sordino>"}
    loader.avail[15].avail[1].file_visu_pars = dict(STUDY[15], VisuAcqSequenceName="<Bruker:EPI>")
    monkeypatch.setattr(brkraw, "load", lambda path: loader)
    assert [(s.scan_id, s.method) for s in window_model.find_scans("x")] == [
        (5, ""), (12, "User:sordino"), (15, "Bruker:EPI")]


def test_the_grid_of_niseg_is_in_the_records(opened, monkeypatch):
    import json

    model, _, _ = opened
    told = {"model": "unet/r1", "grid": {"axes": "LAS", "size_mm": 25.6}, "kept part": 0.98}
    monkeypatch.setattr(niseg, "predict", lambda image, affine, **_: (image > 50, dict(told)))
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    held = model._loaded.steps
    assert held.get(model.key, "mask")["result"]["niseg"] == told
    go(model, "align")
    found_at_once(monkeypatch)
    model.auto_scan()
    model.wait()
    assert held.get(model.key, "align")["result"]["niseg"] == told
    go(model, "preprocess")
    done(model, model.run_preprocess)
    (file,) = Path(model._loaded.results[model.key]["folder"]).rglob("*.json")
    assert json.loads(file.read_text())["niseg"] == told


# -- the signal of labels --------------------------------------------------------

CSF, VEIN = 5, 8


def drawn():
    """Two labels on the scan as stored: CSF on the side of low x, a thin vein at high x."""
    out = np.zeros(SHAPE, dtype=np.int32)
    out[7:11, 9:14, 2:6] = CSF
    out[15:18, 9:14, 4] = VEIN
    return out


def labels_in_view(api, data=None):
    """``data`` (as stored) as the viewer shows it: (array, affine)."""
    return api.turned(drawn() if data is None else data)


def rest_labels(model, chosen, lid):
    """Choose labels of a layer for a resting scan, from the open step 2."""
    go(model, "scan")
    model.set_mode("rest")
    go(model, "preprocess")
    assert model.set_field("motion", False) == ""
    items, _before = model.look_at_labels(lid)
    model.choose_labels(chosen)
    assert model.message2 == ""
    return items


def as_stored(kept):
    """The kept labels in the voxel order of the scan as stored."""
    return window_model._regrid(kept["data"], kept["affine"], SHAPE, AFFINE)


def record_of(model):
    """(series, meta) of the result of step 2 in the cache."""
    kept = window_model_rest.kept_result(model.session.step("preprocess")["files"][0])
    return kept.shown(), kept.meta


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_label_signal_of_a_drawn_segment(opened, space):
    """L1 to L4: the choice, its text, the run, the Log; the voxels are those that were drawn."""
    model, api, _ = opened
    api.view.space = space
    api.events.emit("viewer_ready")
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF", VEIN: "vein"})
    assert model.signal_layers() == [(lid, "segment")]
    go(model, "scan")
    model.set_mode("rest")
    go(model, "preprocess")
    assert not model.fields()["label_signal"] and model.label_choice() == ("", "")
    assert "choose a label first" in model.set_field("label_signal", True)
    before = model.estimate()[0]
    assert rest_labels(model, [CSF], lid) == [(CSF, "CSF"), (VEIN, "vein")]
    assert model.label_choice()[0] == "CSF" and "segment" in model.label_choice()[1]
    assert model.fields()["label_signal"]
    assert np.array_equal(as_stored(model._vals()["labels"]), np.where(drawn() == CSF, CSF, 0))
    left = [int(line.split()[1]) for line in (before, model.estimate()[0])]
    assert left[1] == left[0] - 1 and "label_CSF" in model.left_note
    model.choose_labels(None)
    assert model.label_choice()[0] == "2 labels" and "vein" in model.label_choice()[1]
    assert int(model.estimate()[0].split()[1]) == left[0] - 2
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    data, meta = record_of(model)
    csf, vein = meta["record"]["label_signal"]["labels"]
    assert (csf["voxels"], csf["used"], csf["smaller"]) == (80, 2 * 3 * 2, True)
    assert (vein["voxels"], vein["used"], vein["smaller"]) == (15, 15, False)
    (line,) = [t for t in api.logged if "label signal" in t]
    assert "CSF 12 of 80" in line and "vein 15 of 15" in line and "segment" in line
    raw = series().astype(float)
    np.testing.assert_allclose(csf["signal"], raw[8:10, 10:13, 3:5].mean(axis=(0, 1, 2)), rtol=1e-4)
    np.testing.assert_allclose(vein["signal"], raw[drawn() == VEIN].mean(axis=0), rtol=1e-4)
    at = np.zeros(int(np.prod(data.shape[:3])), dtype=bool)
    at[csf["at"]] = True
    assert np.array_equal(window_model._regrid(at.reshape(data.shape[:3]), np.asarray(meta["affine"]),
                                               SHAPE, AFFINE), drawn() == CSF)


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_label_layer_on_another_grid_and_moved(opened, space):
    """L2: the layer has its own voxels and a transform; what is taken lies where it is shown."""
    model, api, _ = opened
    api.view.space = space
    api.events.emit("viewer_ready")
    data, shown = labels_in_view(api)
    fine = np.repeat(np.repeat(data, 2, axis=0), 2, axis=1)[::-1]  # half voxels, the other way round
    half = np.diag([-0.5, 0.5, 1.0, 1.0])
    half[:3, 3] = (data.shape[0] - 1 + 0.25, -0.25, 0.0)
    way = np.eye(4)
    turn = np.deg2rad(20.0)
    way[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    way[:3, 3] = (1.5, -2.0, 0.7)
    for transform in (None, way):
        own = shown @ half if transform is None else np.linalg.inv(transform) @ shown @ half
        lid = api.layers.put(fine, own, "atlas", {CSF: "CSF"}, transform)
        rest_labels(model, None, lid)
        assert np.array_equal(as_stored(model._vals()["labels"]), drawn())


def layer_forms(shown_data, shown):
    """name -> (voxels, affine, transform) of layers that the viewer shows at the same place."""
    fine = np.repeat(np.repeat(shown_data, 2, axis=0), 2, axis=1)[::-1]  # turned left to right
    half = np.diag([-0.5, 0.5, 1.0, 1.0])
    half[:3, 3] = (shown_data.shape[0] - 1 + 0.25, -0.25, 0.0)
    way, turn = np.eye(4), np.deg2rad(20.0)
    way[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    way[:3, 3] = (1.5, -2.0, 0.7)
    back = np.linalg.inv(way)
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    mirror[0, 3] = shown_data.shape[0] - 1
    return {"same": (shown_data, shown, None), "mirrored": (shown_data[::-1], shown @ mirror, None),
            "fine": (fine, shown @ half, None), "moved": (shown_data, back @ shown, way),
            "fine and moved": (fine, back @ shown @ half, way)}


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
@pytest.mark.parametrize("form", ["same", "mirrored", "fine", "moved", "fine and moved"])
def test_mask_and_atlas_from_a_layer_lie_where_it_is_shown(opened, space, form):
    """L9: as mask and as atlas a layer is placed by its own grid and transform, on its side."""
    model, api, _ = opened
    api.view.space = space
    api.events.emit("viewer_ready")
    data, affine, way = layer_forms(*labels_in_view(api))[form]
    lid = api.layers.put(data, affine, "regions", {CSF: "CSF", VEIN: "vein"}, way)
    go(model, "mask")
    model.set_anatomy("mean")
    model.make_mask("layer:" + lid)
    model.wait()
    master = model._loaded.master
    assert master is not None, model.message1
    assert np.array_equal(window_model._regrid(master.mask, master.affine, SHAPE, AFFINE),
                          drawn() > 0)
    go(model, "atlas")
    model.choose_atlas("layer:" + lid)
    model.wait()
    assert model.atlas() is not None, model.message1
    assert model.atlas().table == {CSF: "CSF", VEIN: "vein"}
    laid, grid = model._lay(model.key), model._grid(model.key)[1]
    assert np.array_equal(window_model._regrid(laid.atlas.labels, grid, SHAPE, AFFINE), drawn())
    assert np.array_equal(window_model._regrid(laid.mask, grid, SHAPE, AFFINE) > 0, drawn() > 0)
    # the label signal is of the same voxels
    rest_labels(model, None, lid)
    assert np.array_equal(as_stored(model._vals()["labels"]), drawn())


def test_a_changed_or_removed_layer_changes_nothing(opened):
    """L2: only "Choose..." reads the layer; a label that is gone from it is named."""
    model, api, _ = opened
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF", VEIN: "vein"})
    rest_labels(model, [CSF, VEIN], lid)
    kept = model._vals()["labels"]["id"]
    painted = api.layers.items[lid]["data"]
    painted[painted == VEIN] = 0
    painted[0, 0, 0] = CSF
    model.changed()
    done(model, model.run_preprocess)
    assert model.can_show() and model._vals()["labels"]["id"] == kept
    go(model, "preprocess")
    assert model.look_at_labels(lid) == ([(CSF, "CSF")], [CSF])
    assert model.label_choice()[0] == "CSF" and "vein" in model.message2
    assert np.count_nonzero(model._vals()["labels"]["data"]) == 81 and not model.can_show()
    del api.layers.items[lid]
    model.changed()
    assert model.signal_layers() == [] and model.fields()["label_signal"]
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    go(model, "preprocess")
    assert model.look_at_labels(lid) is None and "not in the viewer" in model.message2
    assert model.label_choice()[0] == "CSF"


def with_atlas_file(model, tmp_path, data, name="regions"):
    """The atlas of step 1 from a file with a table, on the mean of the scan."""
    write_nifti(tmp_path / (name + ".nii.gz"), data)
    table = tmp_path / (name + ".tsv")
    table.write_text("index\tname\n%d\tCSF\n%d\tvein\n" % (CSF, VEIN))
    go(model, "atlas")
    model.choose_atlas("file", str(tmp_path / (name + ".nii.gz")), str(table))
    model.wait()
    assert model.atlas() is not None and model._loaded.t2a is not None, model.message1


def rest_atlas(model, tmp_path, data, anatomy="mean"):
    """A resting scan with a mask and the atlas of a file."""
    go(model, "scan")
    model.set_mode("rest")
    go(model, "mask")
    model.set_anatomy(anatomy)
    with_mask(model)
    with_atlas_file(model, tmp_path, data)


def choose_of_atlas(model, chosen):
    """Choose labels of the layer of the atlas, from the open step 2."""
    go(model, "preprocess")
    assert model.set_field("motion", False) == ""
    found = model.look_at_labels(atlas_layer(model))
    assert found is not None, model.message2
    model.choose_labels(chosen)
    assert model.message2 == ""
    return found[0]


def atlas_layer(model):
    """The layer of the atlas, which is offered first; the brain mask is not offered."""
    (lid, name), *_others = model.signal_layers()
    assert name == "Atlas" and lid == model._layers["atlas"]
    assert "Brain mask" not in [text for _lid, text in model.signal_layers()]
    return lid


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_label_signal_of_the_atlas_of_step_one(opened, tmp_path, space):
    """L2: two regions of the atlas taken from a file; the columns are the means by hand."""
    model, api, _ = opened
    api.view.space = space
    api.events.emit("viewer_ready")
    more = drawn()
    more[9:12, 3:7, 3:6] = 3  # a region that is not chosen
    rest_atlas(model, tmp_path, more)
    other = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF"})
    model.changed()
    assert model.signal_layers()[1:] == [(other, "segment")]
    assert "Atlas" not in " ".join(text for _value, text in model.mask_options())
    items = choose_of_atlas(model, [CSF, VEIN])
    assert {(CSF, "CSF"), (VEIN, "vein")} < set(items) and 3 in dict(items)
    assert model.label_choice()[0] == "2 labels" and "layer Atlas" in model.label_choice()[1]
    assert np.array_equal(as_stored(model._vals()["labels"]), drawn())
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    found = record_of(model)[1]["record"]["label_signal"]
    assert found["source"] == "Atlas" and [r["name"] for r in found["labels"]] == ["CSF", "vein"]
    raw = series().astype(float)
    for row, voxels in zip(found["labels"], (raw[8:10, 10:13, 3:5].reshape(-1, raw.shape[3]),
                                             raw[drawn() == VEIN])):
        np.testing.assert_allclose(row["signal"], voxels.mean(axis=0), rtol=1e-4)


def test_the_choice_of_the_atlas_is_found_again(opened, tmp_path):
    """L2: the layer is another one when it is drawn anew; a layer with its name is not it."""
    model, api, _ = opened
    rest_atlas(model, tmp_path, drawn())
    choose_of_atlas(model, [CSF])
    first = atlas_layer(model)
    kept = model._vals()["labels"]["id"]
    look_at(model, api, 15)
    look_at(model, api, 12)
    again = atlas_layer(model)
    assert again != first and model.label_choice()[0] == "CSF"
    model.estimate()
    assert "label_CSF" in model.left_note and model._inputs().labels["id"] == kept
    assert model.look_at_labels(again)[1] == [CSF] and model.message2 == ""
    assert model._vals()["labels"]["id"] == kept
    same_name = api.layers.put(*labels_in_view(api), "Atlas", {CSF: "CSF", VEIN: "vein"})
    assert model.look_at_labels(same_name)[1] == []
    assert model._vals()["labels"]["id"] == kept
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2


@pytest.mark.parametrize("change", ["realigned", "the scan realigned", "replaced", "without names",
                                    "none", "passed over"])
def test_a_changed_atlas_makes_the_choice_stale(opened, tmp_path, change):
    """L6: the old place is never used without a word; "Choose..." takes the labels anew."""
    model, api, _ = opened
    rest_atlas(model, tmp_path, drawn(),
               "scan:5:1" if change == "the scan realigned" else "mean")
    choose_of_atlas(model, [CSF, VEIN])
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    way = np.eye(4)
    way[:3, 3] = AFFINE[:3, 1]  # one voxel along the second axis
    moved = np.roll(drawn(), 1, axis=1)
    if change in ("realigned", "the scan realigned"):
        shared = change == "realigned"
        go(model, "align", shared)
        run = model._begin("t2a" if shared else "align", "message1")
        assert model._keep_alignment(model._loaded, run, way if shared else np.linalg.inv(way),
                                     "by hand") == ""
        model.changed()
    elif change == "replaced":
        with_atlas_file(model, tmp_path, moved, "other")
    elif change == "without names":
        write_nifti(tmp_path / "plain.nii.gz", moved)
        go(model, "atlas")
        model.choose_atlas("file", str(tmp_path / "plain.nii.gz"))
        model.wait()
    elif change == "none":
        go(model, "atlas")
        model.choose_atlas("none")
    else:
        go(model, "mask")
        model.make_mask("none")
    assert not model.can_show()
    go(model, "preprocess")
    assert model.fields()["label_signal"] and model.label_choice()[0] == "2 labels"
    text = Say.ATLAS_CHANGED
    assert text in model.estimate()[1][0]
    model.run_preprocess()
    model.wait()
    assert text in model.message2 and not model.can_show()
    assert any("is not the one that the label signal (2 labels) was chosen from" in line
               for line in api.logged)
    model.results_open = True
    model.preview()
    assert text in model.preview_line
    if change in ("none", "passed over"):
        assert model.signal_layers() == []
        assert model.set_field("label_signal", False) == ""
    else:
        chosen = model.look_at_labels(atlas_layer(model))[1]
        if change == "without names":  # no label of these names is there: none is taken for them
            assert chosen == [] and "CSF" in model.message2
            assert not model.fields()["label_signal"] and model.label_choice() == ("", "")
        else:
            assert chosen == [CSF, VEIN]
            assert np.array_equal(as_stored(model._vals()["labels"]), moved)
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2


def test_a_label_with_few_voxels_is_refused(opened):
    """L4: one sentence with the name and the number, for the run, the estimate and the preview."""
    model, api, _ = opened
    small = drawn()
    small[small == VEIN] = 0
    small[15, 9:14, 4] = VEIN
    lid = api.layers.put(*labels_in_view(api, small), "segment", {VEIN: "vein"})
    rest_labels(model, None, lid)
    text = "vein: 5 voxels, needed: 10"
    assert text == model.estimate()[1][0]
    model.run_preprocess()
    assert text in model.message2 and not model.step_busy and not model.can_show()
    model.results_open = True
    model.preview()
    assert text in model.preview_line
    model.choose_labels([])
    assert not model.fields()["label_signal"] and model.label_choice() == ("", "")
    done(model, model.run_preprocess)
    assert model.can_show() and "label_signal" not in record_of(model)[1]["record"]


def test_labels_and_the_locks(opened):
    """L6: a new choice takes the result away, a reset keeps the choice, each scan has its own."""
    model, api, _ = opened
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF"})
    rest_labels(model, [CSF], lid)
    done(model, model.run_preprocess)
    assert model.can_show()
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.continue_step("preprocess") == ""
    model.choose_labels([VEIN])
    assert model.can_show() and model.label_choice()[0] == "CSF" and "locked" in model.message2
    assert model.reset("preprocess") == "" and model.label_choice()[0] == "CSF"
    done(model, model.run_preprocess)
    assert model.can_show()
    if model._loaded.steps.status(model.key, "preprocess") == LOCKED:
        assert model.reset("preprocess") == ""
    model.choose_labels([VEIN])
    assert not model.can_show() and model.label_choice()[0] == "r8"
    api.look_at(15)
    assert model.label_choice() == ("", "") and not model.label_look_fits()
    model.choose_labels([CSF])
    assert model.label_choice() == ("", "")
    api.look_at(12)
    assert model.label_choice()[0] == "r8"


def test_label_signal_in_the_preview(opened):
    """The curve at the crosshair is fitted with the signals of the labels, from before smoothing."""
    model, api, _ = opened
    with_mask(model)
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF"})
    rest_labels(model, [CSF], lid)
    assert model.set_field("global_signal", True) == ""
    model.results_open = True
    model.preview()
    model.wait()
    data = model.preview_data
    assert data is not None, model.preview_line
    raw = series().astype(float)
    signal = raw[8:10, 10:13, 3:5].mean(axis=(0, 1, 2))
    wanted = steps.preview(data["before"], steps.PreprocessSettings.from_mapping(data["settings"]),
                           global_series=model._preview_cache["global"], label_series=[signal])
    np.testing.assert_allclose(data["after"], wanted.after, atol=1e-3)
    model.choose_labels([VEIN])
    model.wait()
    model.preview()
    model.wait()
    assert not np.allclose(model.preview_data["after"], data["after"])


def test_without_labels_the_settings_are_the_same(opened):
    """L7: the mapping, and with it the hash of the run, has no trace of an option that is off."""
    model, api, _ = opened
    go(model, "preprocess")
    before = model.settings_mapping()
    assert not any("label" in name for name in before)
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF"})
    model.look_at_labels(lid)
    model.choose_labels([CSF])
    assert model.set_field("label_signal", False) == ""
    assert model.settings_mapping() == before and model.label_choice()[0] == "CSF"


# -- the window without knowing its order (N2 to N5, N7) ---------------------------

def maps_of(model, mode):
    """The numbers of step 4 after a run of it."""
    if mode == "task":
        model.run_glm()
        model.wait()
        assert model.glm_result() is not None, model.message4
        return {(name, kind): np.asarray(data)
                for name, kinds in model.glm_result().result.maps.items()
                for kind, data in kinds.items()}
    model.run_rest()
    model.wait()
    found = model.rest_result()
    assert found is not None, model.message4
    return {name: np.asarray(getattr(found.result, name)) for name in ("alff", "falff", "reho")}


@pytest.mark.parametrize("first", ["run", "preview"])
@pytest.mark.parametrize("mode", ["task", "rest"])
def test_step_two_at_once_gives_the_same_numbers(opened, mode, first):
    """N2, N3: Run of step 2 alone, then step 4, bit by bit as Continue and "No mask, no atlas"."""
    model, _, _ = opened
    model.results_open = True
    model.set_mode(mode)
    if mode == "task":
        assert set_events_of(model, "1") == ""
    found = []
    for by_hand in (False, True):
        if by_hand:
            assert model.reset("scan") == "" and model.reset("mask") == ""
            assert model.continue_step("scan") == "" and model.pass_over() == ""
        else:
            model.toggle("preprocess")
            assert model.requires("preprocess") == "" and model.can_change("preprocess")
            if first == "preview":
                model.preview()
                settle_preview(model)
                assert model.preview_data is not None, model.preview_line
        model.run_preprocess()
        model.wait()
        assert model.can_show(), model.message2
        assert model.open_part in ("preprocess", "four")
        assert {p.key: w for p, _t, _c, w in model.parts()}["mask_atlas"] == "without a mask"
        assert model._loaded.steps.passed
        data = np.array(record_of(model)[0])
        if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
            assert model.continue_step("preprocess") == ""
        found.append((data, maps_of(model, mode)))
    (data, maps), (again, others) = found
    assert np.array_equal(data, again, equal_nan=True) and set(maps) == set(others)
    for name in maps:
        assert np.array_equal(maps[name], others[name], equal_nan=True), name


def test_a_refused_run_takes_nothing(opened):
    """N3: what refuses the run itself is said before the scan or step 1 is taken."""
    model, _, _ = opened
    assert model.set_field("notch_on", True) == ""
    for call in (model.run_preprocess, model.preview):
        call()
        assert model.message2 == model.requires("preprocess") == "Requires: notch frequency"
        assert model.can_change("scan") and not model._loaded.steps.passed


def test_a_result_that_waits_is_never_taken(opened, monkeypatch):
    """N3: a mask nobody confirmed stops step 2, is named, and is still there."""
    model, _, _ = opened
    monkeypatch.setattr(window_model, "BRAIN_MM3", {"mouse": (287.0, 765.0, "made")})
    model.set_species("mouse")
    with_mask(model)
    held = model._loaded.steps
    assert held.holds(model.key, "mask") and held.status(model.key, "mask") != LOCKED
    master, before = model._loaded.master, kept_of(model)
    need = 'Requires: confirm "1 Mask, atlas, align"'
    for call in (model.run_preprocess, model.preview):
        call()
        assert model.message2 == need and not model.step_busy
    assert model.step_line("preprocess") == model.why_off("preprocess") == need
    assert model._loaded.master is master and kept_of(model) == before
    assert model.continues("mask_atlas") == ("mask", "Confirm")
    assert model.continue_step("mask") == ""
    model.choose_atlas("none")
    assert model.step_line("preprocess") == need  # the alignment waits
    assert model.continue_step("align") == "" and model.step_line("preprocess") == ""


def test_a_mask_after_the_run_without_one(opened):
    """N4: step 1 says how, Reset names what goes, and the mask is made."""
    model, api, _ = opened
    rest_run(model)
    assert model.mask_line() == model.why_off("mask") == 'Requires: "Reset..." of step 1'
    assert any("2  Preprocess" in line for line in model.lost("mask"))
    assert model.reset("mask") == "" and model.mask_line() == ""
    with_mask(model)
    assert "mm3" in model.mask_line() and len(api.layers.named("Brain mask")) == 1


def atlas_of(model):
    """What the atlas is and where it lies."""
    atlas, laid = model.atlas(), model._loaded.t2a
    return (atlas.name, atlas.fit, atlas.table, window_model._content_id(atlas.labels, atlas.affine),
            None if laid is None else (laid["how"], np.round(laid["matrix"], 9).tolist()))


@pytest.mark.parametrize("anatomy", ["mean", "scan:5:1"])
@pytest.mark.parametrize("when", ["first", "while the mask is made", "last"])
def test_the_atlas_can_come_first(opened, tmp_path, monkeypatch, when, anatomy):
    """N5: chosen before the mask, or while it is made, it lies as in the order mask, atlas."""
    model, _, _ = opened
    write_nifti(tmp_path / "regions.nii.gz", drawn())
    table = tmp_path / "regions.tsv"
    table.write_text("index\tname\n%d\tCSF\n%d\tvein\n" % (CSF, VEIN))
    file = "file", str(tmp_path / "regions.nii.gz"), str(table)

    def make():
        model.set_anatomy(anatomy)  # with another anatomy the file is laid again
        model.make_mask("niseg:unet/r1")

    def order(how):
        if how == "first":
            model.choose_atlas(*file)
            model.wait()
            assert model.atlas() is not None and model.atlas_text() == "regions.nii.gz"
            assert model.alignment_requires("atlas") == "Requires: brain mask"
            assert model._loaded.steps.status(model.key, "atlas") != LOCKED
            assert model.step_line("preprocess") == "Requires: brain mask (step 1)"
            model.run_preprocess()  # an atlas is never dropped by a run
            assert model.message2 == "Requires: brain mask (step 1)" and not model.step_busy
        make()
        if how == "while the mask is made":
            assert model.mask_line() == "being made..."
            model.choose_atlas(*file)
            assert model.atlas_text() == "after the mask: regions.nii.gz"
        model.wait()
        if how == "last":
            model.choose_atlas(*file)
            model.wait()
        assert model._loaded.steps.status(model.key, "atlas") == LOCKED, model.message1
        return atlas_of(model), model._loaded.master.id, model.step_one_text

    mine = order(when)
    assert model.reset("scan") == "" and model.reset("mask") == ""
    model._loaded.atlas = None  # as if none had been chosen
    model._loaded.steps._shared["atlas"]["choices"].clear()
    assert mine == order("last")


@pytest.mark.parametrize("end", ["canceled", "failed"])
def test_an_atlas_outlives_a_mask_that_is_not_made(opened, monkeypatch, end):
    """N5: Cancel or a failure of the mask is said under it; the atlas that waited is taken."""
    model, _, _ = opened
    real, asked = niseg.predict, threading.Event()

    def held(*args, cancel=None, **kwargs):
        asked.set()
        if end == "failed":
            raise RuntimeError("no memory")
        while not cancel.is_set():
            time.sleep(0.005)
        raise RuntimeError("canceled")

    monkeypatch.setattr(niseg, "predict", held)
    model.make_mask("niseg:unet/r1")
    model.choose_atlas(TEMPLATE)
    assert asked.wait(20)
    if end == "canceled":
        model.cancel()
    model.wait()
    said = "canceled" if end == "canceled" else "no memory"
    assert "The mask was not made" in model.mask_line() and said in model.mask_line()
    assert model.atlas() is not None and model._loaded.atlas_next is None
    monkeypatch.setattr(niseg, "predict", real)
    atlas = model.atlas()
    model.make_mask("niseg:unet/r1")
    model.wait()
    assert model.atlas() is atlas and "not made" not in model.mask_line()
    assert model._loaded.steps.status(model.key, "atlas") == LOCKED
    assert model.reset("mask") == ""  # the mask made anew: the atlas stays
    model.make_mask("niseg:unet/r1")
    model.wait()
    assert model.atlas() is atlas and model.atlas_text() == atlas.name


def test_every_requirement_comes_and_goes(opened):
    """N7: one line, only while something is missing; the most urgent one first, at most three."""
    model, _, _ = opened
    assert window_model.requires(["a", "b", "c", "d"]) == "Requires: a, b, c"
    assert window_model.requires([]) == ""
    model.set_mode("task")
    assert model.requires("scan") == model.requires("mask_atlas") == model.requires("preprocess") \
        == model.requires("qc") == "Requires: events"
    assert model.requires("four") == "Requires: events, 2 Preprocess"
    assert model.continue_step("scan") == "Requires: events"
    assert set_events_of(model, "1") == ""
    for part in ("scan", "mask_atlas", "preprocess", "qc"):
        assert model.requires(part) == ""
    assert model.requires("four") == model.qc_after_requires() == "Requires: 2 Preprocess"
    assert "result of a step" in model.requires("output")
    for name, value, need in (("global_signal", True, "brain mask (step 1)"),
                              ("motion_on", True, "motion correction or motion file"),
                              ("notch_on", True, "notch frequency")):
        if name == "motion_on":
            assert model.set_field("motion", False) == ""
        assert model.set_field(name, value) == ""
        assert model.requires("preprocess") == "Requires: " + need
        assert model.set_field(name, False) == "" and model.requires("preprocess") == ""
    assert model.set_field("filter_kind", "low") == "" and model.set_field("high", "0.1") == ""
    model.run_preprocess()
    model.wait()
    assert model.can_show(), model.message2
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.requires("four") == 'Requires: confirm "2 Preprocess"'
        assert model.continue_step("preprocess") == ""
    assert model.requires("four") == "Requires: filter None or High-pass (step 2)"
    assert model.requires("preprocess") == 'Requires: "Reset..." of step 2'
    assert model.reset("preprocess") == "" and model.set_field("filter_kind", "high") == ""
    model.run_preprocess()
    assert model.requires("four") != "" and model.requires("qc") == "Requires: end of the running work"
    model.wait()
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.continue_step("preprocess") == ""
    assert model.requires("four") == "" and "result of a step" not in model.requires("output")


def test_the_volume_tr_is_required(opened, monkeypatch):
    model, _, _ = opened
    real = type(model.session).value
    monkeypatch.setattr(type(model.session), "value",
                        lambda self, name: None if name == "tr" else real(self, name))
    assert model.requires("scan") == model.step_line("preprocess") == "Requires: volume TR"
    assert model.continue_step("scan") == "Requires: volume TR"


# -- the position of the animal -------------------------------------------------
# The mouse of `body` lay prone, AFFINE is its true place (dorsal toward high z, right toward high
# x), and the header says supine. The affines are those of the real functions of brkraw.

TRUE, WRONG = ("Quadruped", "Head_Prone"), ("Quadruped", "Head_Supine")
AS_HEADER = "Position: Head Supine (by hand, as in the header)"
NOT_TOLD = "header or by hand (this viewer does not tell)"
UNTOLD = "Position: Head Supine (header: Head Supine), from: " + NOT_TOLD


def placed(position, space="subject_ras"):
    """The affine of the stored voxels as brkraw gives it for a type and position."""
    from brkraw.resolver.affine import wrap_to_subject_ras

    way = np.array(wrap_to_subject_ras(np.eye(4), *TRUE))
    scanner = np.linalg.inv(way) @ AFFINE
    if space == "subject_ras":
        return np.array(wrap_to_subject_ras(scanner, *position))
    return scanner if space == "scanner" else np.diag([1.0, -1.0, -1.0, 1.0]) @ scanner


class PositionAPI(StepsAPI):
    """A viewer with the panel Orientation; ``state`` and ``_pose_hand`` are those of brkraw-viewer."""

    old = False  # 0.6.1rc1 and older: no _pose_hand, back to the header with every scan

    def __init__(self, path):
        super().__init__(path)
        self._ctl = self
        self.state = SimpleNamespace(viewer=SimpleNamespace())
        self.header()

    def header(self):
        self.position(WRONG)
        if not self.old:
            self._pose_hand = None

    def position(self, chosen):
        """What the panel does; in the spaces "scanner" and "raw" no event follows."""
        self.state.viewer.subject_type, self.state.viewer.subject_pose = chosen
        if not self.old:
            self._pose_hand = chosen
        if self.view.space == "subject_ras":
            self.events.emit("viewer_ready")

    def look_at(self, scan_id, reco_id=1):
        if self.old:
            self.state.viewer.subject_type, self.state.viewer.subject_pose = WRONG
        super().look_at(scan_id, reco_id)

    def now(self):
        return placed((self.state.viewer.subject_type, self.state.viewer.subject_pose),
                      self.view.space)

    def turned(self, data):
        return window_model._canonical(data, self.now())

    def stored(self, name):
        """A layer in the voxel order of ``body``."""
        (layer,) = self.layers.named(name)
        return window_model._regrid(layer["data"], layer["affine"], SHAPE, self.now())


class OldPositionAPI(PositionAPI):
    old = True


def install_position(monkeypatch, path, tmp_path):
    """The study with the wrong header; returns the images that niseg gets."""
    import brkraw

    Path(path).mkdir(exist_ok=True)  # the folder of the results lies beside it
    install(monkeypatch, path, tmp_path)
    stand_ins(monkeypatch, tmp_path)
    load = brkraw.load

    def affine_of(reco_id, space="subject_ras", override_subject_type=None,
                  override_subject_pose=None):
        return placed((override_subject_type or WRONG[0], override_subject_pose or WRONG[1]), space)

    def wrong(folder):
        loader = load(folder)
        for scan in loader.avail.values():
            scan.avail[1].file_visu_pars = dict(
                scan.avail[1].file_visu_pars, VisuSubjectType=WRONG[0],
                VisuSubjectPosition=WRONG[1])
            scan.get_affine = affine_of
        return loader

    seen = []

    def predict_seen(image, affine, **more):
        seen.append((np.array(image), np.array(affine)))
        return predict(image, affine, **more)

    monkeypatch.setattr(brkraw, "load", wrong)
    monkeypatch.setattr(niseg, "predict", predict_seen)
    return seen


@pytest.fixture
def lying(monkeypatch, tmp_path):
    """``lying(api class, prepare)`` -> (model, api, images that niseg got). The settings folder is
    one of the test, with one own response."""
    from brkraw_fmri import hrf

    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "settings"))
    hrf.write_own(FmriModel._own_file(), [hrf.own_preset(hrf.chosen("mouse"), "ours").record()])
    models = []

    def build(kind=PositionAPI, prepare=lambda api: None):
        path = str(tmp_path / "study")
        seen = install_position(monkeypatch, path, tmp_path)
        api = kind(path)
        prepare(api)
        model = FmriModel(FakeApp(api))
        models.append(model)
        model.attach()
        model.wait()
        model.position_tick()
        model.load_sources()
        model.wait()
        return model, api, seen

    yield build
    for model in models:
        model.close()


def in_true_axes(image, affine):
    """Whether an image of the head lies as the animal does: dorsal up, left on the left."""
    data, grid = window_model._canonical(image, affine)
    return np.allclose(grid, AFFINE, atol=1e-5) and np.allclose(data, body(), atol=1e-3)


def mean_in_true_axes(image, affine):
    """The same of the mean of a series, which has noise."""
    data, grid = window_model._canonical(image, affine)
    return (np.allclose(grid, AFFINE, atol=1e-5)
            and np.corrcoef(data.ravel(), body().ravel())[0, 1] > 0.99)


def position_step_one(model, anatomy="scan:5:1"):
    go(model, "mask")
    model.set_anatomy(anatomy)
    model.make_mask("niseg:unet/r1")
    model.wait()
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    model.auto_atlas()
    model.wait()
    assert model._loaded.t2a is not None, model.step_one_text


def position_preprocess(model):
    model.set_mode("rest")
    go(model, "preprocess")
    assert model.set_field("motion", False) == "" and model.set_field("smooth_on", False) == ""
    model.run_preprocess()
    model.wait()
    assert model.can_show(), model.message2
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        assert model.continue_step("preprocess") == ""


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_a_position_by_hand_holds_for_all_that_is_computed_and_saved(lying, tmp_path, space):
    import json

    import nibabel as nib

    model, api, seen = lying()
    assert model.position_line()[0] == "Position: Head Supine (header)"
    api.view.space = space
    api.events.emit("viewer_ready")
    api.position(TRUE)
    model.position_tick()  # there is no event in the other spaces
    line, tip = model.position_line()
    assert line == "Position: Head Prone (header: Head Supine)" and tip == Say.POSITION_CHANGE
    position_step_one(model)
    master = model._loaded.master
    assert in_true_axes(*seen[-1]) and in_true_axes(master.image, master.affine)
    assert np.array_equal(api.stored("Brain mask") > 0, body() > 0)
    inside = body() > 0
    # 1 lies on the left, 2 on the right
    assert np.mean(api.stored("Atlas")[inside] == labels()[inside]) > 0.95
    position_preprocess(model)
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    files = {p.name: p for p in (tmp_path / "out").rglob("*.nii.gz")}

    def saved(part):
        (name,) = [n for n in files if part in n]
        image = nib.load(str(files[name]))
        return np.asarray(image.dataobj, dtype=np.float32), image.affine

    assert in_true_axes(*saved("space-anat_boldref"))
    data, grid = window_model._canonical(*saved("space-anat_desc-brain_mask"))
    assert np.allclose(grid, AFFINE, atol=1e-5) and np.array_equal(data > 0, inside)
    data, affine = saved("desc-preproc_bold")
    assert mean_in_true_axes(data.mean(axis=3), affine)
    (record,) = (tmp_path / "out").rglob("*_provenance.json")
    for step in json.loads(record.read_text())["steps"].values():
        assert step["settings"]["position"] == {
            "type": "Quadruped", "position": "Head_Prone", "from": "by hand",
            "header": {"type": "Quadruped", "position": "Head_Supine"}}


def test_every_scan_and_the_mean_get_the_position(lying):
    model, api, seen = lying()
    api.position(TRUE)
    api.look_at(15)
    model.wait()
    position_step_one(model, "mean")
    assert mean_in_true_axes(*seen[-1])
    for key in model._loaded.order:
        assert np.allclose(model._raw(key)[1]["subject_ras"], AFFINE, atol=1e-5)


@pytest.mark.parametrize("kind", [PositionAPI, OldPositionAPI])
def test_a_position_kept_by_the_viewer_is_followed_at_opening(lying, kind):
    model, _api, _ = lying(kind, lambda api: api.position(TRUE))
    assert model.position_line()[0] == "Position: Head Prone (header: Head Supine)"


def test_a_viewer_that_forgets_the_position_with_every_scan(lying):
    model, api, seen = lying(OldPositionAPI)
    api.position(TRUE)
    position_step_one(model)
    assert in_true_axes(*seen[-1])
    for scan_id in (15, 12):
        api.look_at(scan_id)
        model.wait()
        model.position_tick()
        assert not model.position_waits() and model._loaded.master is not None
        assert np.array_equal(api.stored("Brain mask") > 0, body() > 0)
    api.position(TRUE)
    api.position(WRONG)  # by hand
    assert model.position_waits() and not api.layers.items


@pytest.mark.parametrize("space", ["subject_ras", "scanner"])
@pytest.mark.parametrize("step", [1, 2, 4])
def test_a_position_changed_after_a_step_uses_no_former_result(lying, step, space):
    model, api, seen = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    position_step_one(model)
    assert not in_true_axes(*seen[-1])
    if step > 1:
        position_preprocess(model)
    if step == 4:
        model.run_rest()
        model.wait()
        assert model.rest_result() is not None, model.message4
    before = len(api.layers.items)
    assert before >= 2
    api.position(TRUE)
    model.position_tick()
    # nothing is drawn, changed or lost before the answer
    assert model.position_waits() and not api.layers.items and model._loaded.master is not None
    assert model.position_line()[0] == "Position: Head Supine (header); viewer: Head Prone"
    assert not model.can_change("mask") and "position Head Supine" in model.requires("output")
    assert model.continue_step("align") != "" and not model.can_show()
    model.save_output()
    assert model.output_line().startswith("Position changed: Head Prone, results: Head Supine")
    question = model.position_question()
    assert question == ("Take the position Head Prone (now Head Supine)", "position", False)
    assert model.position_question() is None  # once
    assert model.resets("scan") == [question] and model.resets("mask_atlas") == []
    assert any("mask" in line for line in model.lost("position"))
    # back in the viewer: all is there again
    api.header()
    model.position_tick()
    model.sync()
    assert not model.position_waits() and len(api.layers.items) == before
    api.position(TRUE)
    model.position_tick()
    assert model.position_question() == question  # asked anew
    assert model.reset("position") == ""
    loaded = model._loaded
    assert not model.position_waits() and loaded.master is None and loaded.t2a is None
    assert not (loaded.results or loaded.rest or loaded.s2a or loaded.quality or api.layers.items)
    assert loaded.steps.lost_axes() == []
    position_step_one(model)
    assert in_true_axes(*seen[-1]) and np.array_equal(api.stored("Brain mask") > 0, body() > 0)


def test_a_mask_in_doubt_and_a_place_by_hand_go_with_the_position(lying):
    model, api, _ = lying()
    model.set_species("mouse")
    window_model.BRAIN_MM3["mouse"] = (1.0, 2.0, "made")  # the volume is doubted: not locked
    go(model, "mask")
    model.make_mask("niseg:unet/r1")
    model.wait()
    held = model._loaded.steps
    assert held.holds(model.key, "mask") and held.status(model.key, "mask") != LOCKED
    held._shared["t2a"]["choices"]["start"] = {"matrix": np.eye(4).tolist()}
    api.position(TRUE)
    assert model.position_waits() and model.reset("position") == ""
    assert not held.holds(model.key, "mask") and model._loaded.master is None
    assert "start" not in held.get(model.key, "t2a")["choices"]


def test_a_position_chosen_while_the_mask_is_made(lying):
    model, api, seen = lying()
    go(model, "mask")
    model.make_mask("niseg:unet/r1")
    api.position(TRUE)
    model.position_tick()
    model.wait()
    model.position_tick()
    assert model.position_waits() and model.position_question() is not None  # made as supine
    assert not mean_in_true_axes(*seen[-1]) and not api.layers.items


def test_a_file_atlas_in_another_position_is_chosen_again(lying, tmp_path):
    import nibabel as nib

    model, api, _ = lying()
    path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(labels(), placed(WRONG)), str(path))  # as brkraw converts it
    model.choose_atlas("file", str(path))
    model.wait()
    assert model.atlas() is not None, model.message1
    api.position(TRUE)
    assert not model.position_waits() and model.atlas() is None  # no result to ask about
    assert "choose again: atlas atlas.nii.gz" in model.status
    # converted with the wrong header, it still goes by its voxels
    model.choose_atlas("file", str(path))
    model.wait()
    atlas = model.atlas()
    assert atlas is not None and "by the header" in atlas.note, model.message1
    data, grid = window_model._canonical(atlas.labels, atlas.affine)
    assert np.allclose(grid, AFFINE, atol=1e-5) and np.array_equal(data, labels())


def test_open_saved_takes_the_position_of_the_save(lying, tmp_path):
    model, api, _ = lying()
    api.position(TRUE)
    position_step_one(model)
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    if model._loaded.steps.status(model.key, "align") != LOCKED:
        assert model.continue_step("align") == ""
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    master = model._loaded.master
    model.close()

    model, api, _ = lying()
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    model.open_output()
    model.wait()
    assert model.output_line() == "Opened from %s." % (tmp_path / "out")
    assert "Open saved: Position Head Prone as saved, the viewer has Head Supine." in api.logged
    assert model.position_line()[0] == (
        "Position: Head Prone (header: Head Supine); viewer: Head Supine")
    model.position_tick()
    assert not model.position_waits() and model.position_question() is None
    assert np.array_equal(api.stored("Brain mask") > 0, body() > 0)
    assert np.allclose(model._loaded.master.affine, master.affine)
    assert np.allclose(model._raw(model.key)[1]["subject_ras"], AFFINE, atol=1e-5)
    api.position(TRUE)  # the viewer follows
    assert not model.position_waits() and len(api.layers.items) == 2
    api.header()
    model.sync()
    assert model.position_waits() and not api.layers.items


def test_the_position_of_the_header_or_one_not_told_changes_nothing(lying, opened):
    model, api, _ = lying()
    position_step_one(model)
    first = model._loaded.master
    assert np.allclose(first.affine, window_model._canonical(body(), placed(WRONG))[1])
    layers = len(api.layers.items)
    for choose, line, source in (
            (lambda: api.position(WRONG), AS_HEADER, "by hand"),  # by hand, but as recorded
            (api.header, "Position: Head Supine (header)", "header"),
            (lambda: api.position(WRONG), AS_HEADER, "by hand")):
        choose()
        model.position_tick()
        assert not model.position_waits() and model._loaded.master is first
        assert model.position_question() is None and len(api.layers.items) == layers == 2
        assert model.position_line()[0] == line
        assert model.position_record() == {
            "type": "Quadruped", "position": "Head_Supine", "from": source,
            "header": {"type": "Quadruped", "position": "Head_Supine"}}
    other, other_api, _ = opened  # a viewer that tells nothing
    assert sum("does not tell the position" in t for t in other_api.logged) == 1
    assert Say.POSITION_HEADER in other.position_line()[1] and not other.position_waits()
    assert sum(t.startswith("This viewer does not tell") for t in other_api.logged) == 1


def saved_as_the_header(lying, folder, kind, by_hand):
    """Step 1 in the position of the header, chosen ``by_hand`` or not, saved; what was recorded."""
    import json

    model, api, _ = lying(kind)
    if by_hand:
        api.position(WRONG)
        model.position_tick()
    position_step_one(model)
    if model._loaded.steps.status(model.key, "align") != LOCKED:
        assert model.continue_step("align") == ""
    line = model.position_line()[0]
    assert model.set_output_folder(str(folder)) == ""
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    assert model.position_line()[0] == line
    model.close()
    (record,) = folder.rglob("*_provenance.json")
    (found,) = {step["settings"]["position"]["from"]
                for step in json.loads(record.read_text())["steps"].values()}
    return line, found


def open_as_the_header(lying, folder, kind, by_hand):
    model, api, _ = lying(kind)
    if by_hand:
        api.position(WRONG)
        model.position_tick()
    assert model.set_output_folder(str(folder)) == ""
    model.open_output()
    model.wait()
    line = model.output_line()
    assert line.startswith("Opened") and "as saved, the viewer" not in line, line
    assert not model.position_waits() and len(api.layers.items) == 2
    return model, api


@pytest.mark.parametrize("kind, by_hand, line, source", [
    (PositionAPI, False, "Position: Head Supine (header)", "header"),
    (PositionAPI, True, AS_HEADER, "by hand"),
    (OldPositionAPI, False, UNTOLD, NOT_TOLD),
    (OldPositionAPI, True, UNTOLD, NOT_TOLD)])
def test_a_choice_equal_to_the_header_is_told_before_and_after_a_save(
        lying, tmp_path, kind, by_hand, line, source):
    out = tmp_path / "out"
    assert saved_as_the_header(lying, out, kind, by_hand) == (line, source)
    model, api = open_as_the_header(lying, out, kind, False)
    for look in (model.position_tick, model.sync, lambda: api.look_at(15), lambda: api.look_at(12)):
        look()
        model.wait()
        assert model.position_line()[0] == line and model.position_record()["from"] == source
    master = model._loaded.master
    if kind is PositionAPI:  # chosen now and taken back: the viewer holds again
        api.position(WRONG)
        assert model.position_line()[0] == AS_HEADER
        api.header()
        model.position_tick()
        assert model.position_line()[0] == "Position: Head Supine (header)"
        assert model.position_record()["from"] == "header"
        assert model._loaded.master is master and len(api.layers.items) == 2


def test_a_choice_equal_to_the_header_stays_when_a_save_is_opened(lying, tmp_path):
    out = tmp_path / "out"
    assert saved_as_the_header(lying, out, PositionAPI, False)[1] == "header"
    model, _api = open_as_the_header(lying, out, PositionAPI, True)
    model.position_tick()
    assert model.position_line()[0] == AS_HEADER and model.position_record()["from"] == "by hand"


def test_by_hand_of_a_save_goes_with_its_results(lying, tmp_path):
    out = tmp_path / "out"
    saved_as_the_header(lying, out, PositionAPI, True)
    model, _api = open_as_the_header(lying, out, PositionAPI, False)
    assert model.position_record()["from"] == "by hand"
    assert model.reset("mask") == "" and not model._on_axes(model._loaded)
    model.position_tick()
    assert model.position_line()[0] == "Position: Head Supine (header)"


@pytest.mark.parametrize("words", [NOT_TOLD, "header", None])
def test_a_save_of_a_viewer_that_does_not_tell_and_an_older_one(lying, tmp_path, monkeypatch, words):
    """Opened where the viewer tells: the words stay those of the save; older saves open too."""
    out = tmp_path / "out"
    if words == NOT_TOLD:
        assert saved_as_the_header(lying, out, OldPositionAPI, True) == (UNTOLD, NOT_TOLD)
    else:  # as written before: without the entry of the header, or no position
        former = {"type": "Quadruped", "position": "Head_Supine", "from": words}
        model, _api, _ = lying(OldPositionAPI)
        position_step_one(model)
        if model._loaded.steps.status(model.key, "align") != LOCKED:
            assert model.continue_step("align") == ""
        assert model.set_output_folder(str(out)) == ""
        with monkeypatch.context() as patch:
            patch.setattr(model, "position_record", lambda: former if words else None)
            model.save_output()
            model.wait()
        assert model.output_line().startswith("Saved"), model.output_line()
        model.close()
    model, api = open_as_the_header(lying, out, PositionAPI, False)
    line = UNTOLD if words == NOT_TOLD else "Position: Head Supine (header)"
    assert model.position_line()[0] == line
    assert model.position_record()["from"] == (words or "header")
    assert np.allclose(model._image_source(model.key)()[1]["subject_ras"], placed(WRONG))
    api.position(WRONG)  # chosen now: the viewer holds again
    assert model.position_line()[0] == AS_HEADER and len(api.layers.items) == 2
    model, _api = open_as_the_header(lying, out, OldPositionAPI, False)
    assert model.position_line()[0] == UNTOLD


# -- every result, every method, and a position that is not theirs -----------------

STUDY_KEPT = ("master", "atlas", "t2a")
SCAN_KEPT = ("s2a", "results", "glm", "rest", "quality")
#: public methods that the class test does not call, and why
NOT_CALLED = {"attach": "it follows the viewer a second time", "close": "it ends the window",
              "wait": "called after every method", "reset": "called with every step instead",
              "position_question": "asked once, at the change",
              "make_cluster_layer": "its label layer is the user's; test_window_analysis.py tries it",
              "task": "watched: no work may start", "run": "watched: no work may start"}


def in_the_middle(api):
    """The crosshair in the brain, whatever the order of the axes in this space."""
    api.view.crosshair = tuple(n // 2 for n in api.layers.get_image()[0].shape[:3])


def everything(model, api, atlas=(TEMPLATE,), automatic=()):
    """Every kind of result: scan 12 at rest and scan 15 with a task, each judged twice.

    ``automatic``: the scans that are aligned by niseg, not by hand.
    """
    in_the_middle(api)
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "atlas")
    model.choose_atlas(*atlas)
    model.wait()
    if model._loaded.t2a is None:  # a file lies on the grid of the anatomy already
        model.auto_atlas()
        model.wait()
    for scan_id, mode in ((12, "rest"), (15, "task")):
        api.look_at(scan_id)
        model.wait()
        go(model, "scan")
        model.set_mode(mode)
        if mode == "task":
            assert model.set_events([{"onset": t, "duration": 6.0, "trial_type": "a"}
                                     for t in (8.0, 32.0, 56.0)], model.key) == ""
        assert model.continue_step("scan") == ""
        if scan_id in automatic:
            model.auto_scan()
        else:
            model.by_hand("scan")
            model.wait()
            api.registration.finish(True)
        model.wait()
        assert model.continue_step("align") == "", model.message1
        model.open_part = "qc"
        model.run_qc()
        model.wait()
        assert model.set_field("motion", False) == "" and model.set_field("smooth_on", False) == ""
        model.run_preprocess()
        model.wait()
        assert model.can_show(), model.message2
        if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
            assert model.continue_step("preprocess") == ""
        model.run_qc()
        model.wait()
        if mode == "rest":
            model.run_rest()
        else:
            for name, value in (("correction", "none"), ("p", "0.2")):
                assert model.set_glm_field(name, value) == ""
            model.run_glm()
        model.wait()
        assert model.four_result() is not None, model.message4
    loaded = model._loaded
    assert loaded.master and loaded.atlas and loaded.t2a and len(loaded.s2a) == 2
    assert len(loaded.quality) == 4 and len(loaded.results) == 2 and loaded.glm and loaded.rest


def tick_all(model):
    for _ in range(4):
        model._preview_time = model._glm_time = model._rest_time = 0.0
        for tick in (model.position_tick, model.preview_tick, model.glm_tick, model.rest_tick):
            tick()
        model.wait()


#: public names that give a map, a curve or a report of a result
SHOWN = ("four_result", "four_panel", "glm_result", "rest_result", "glm_map", "rest_map", "glm_table",
         "glm_shown",
         "glm_regions", "curves_kept",
         "glm_curves", "rest_matrix", "rest_specificity", "qc_report", "qc_rows", "qc_panel", "can_show", "preview_data")


def shown_now(model):
    """What a user can see of results, by :data:`SHOWN`."""
    out = {}
    for name in SHOWN:
        value = getattr(model, name)
        out[name] = value() if callable(value) else value
    return out


def picture(model, api):
    """The layers on the screen and what the panel shows, to compare."""
    seen = {n: v if isinstance(v, bool) else v is not None and v != []
            for n, v in shown_now(model).items() if n != "glm_table"}
    return (sorted((v["name"], v["kind"], v["data"].tobytes(), v["affine"].tobytes())
                   for v in api.layers.items.values()), seen, len(model.glm_table()))


def nothing_shown(model, api, after):
    assert not api.layers.items, (after, [v["name"] for v in api.layers.items.values()])
    assert api.derived_name is None and api.registration.layer is None and model.hand is None, after
    left = {n: v for n, v in shown_now(model).items() if v is not None and v is not False and v != []}
    assert not model.position_waits() or "Save writes" not in model.output_line(), after
    assert not left, (after, list(left))


def every_call(model):
    """(name, call) of everything public: found on the class, so that a new one is there too."""
    import inspect

    from brkraw_fmri import hrf

    other = next(key for key in model._loaded.order if key != model.key)
    given = {name: [args for one, *args in sum(GATED.values(), []) if one == name]
             for name in {one[0] for calls in GATED.values() for one in calls}}
    parts = [part.key for part in window_model.PARTS]
    compare = next(iter(model.glm_comparisons()), "")
    atlas = model._loaded.atlas
    region = "region:%s:1" % (atlas.id if atlas is not None else "none")
    # with what is chosen already, so that everything looks as before afterwards
    given.update({
        "can_change": [[s] for s in GATED], "why_off": [[s] for s in GATED],
        "alignment_requires": [["scan"], ["atlas"]], "continue_step": [[s] for s in STEPS],
        "requires": [[p] for p in parts], "step_line": [[p] for p in parts],
        "continues": [[p] for p in parts], "resets": [[p] for p in parts],
        "lost": [[s] for s in STEPS], "toggle": [[p] for p in parts for _ in range(2)],
        "tick": [[model.key, True]], "choose": [[other], [model.key]],
        "answer_edit": [["stay"]], "set_niseg_device": [[model.niseg_device()[0]]],
        "add_niseg_model": [[""]],  # canceled file dialog
        "find_peaks": [[lambda found: None]], "pick_pair": [[0, 1]], "show_cluster": [[0]],
        "set_qc_stage": [[model._stage_of(model._loaded, model.key)]],
        "set_qc_map": [[value] for value, _text in model.qc_map_options()],
        "set_event_marks": [[plot, way] for plot, way in model.event_marks().items()],
        "keep_curves": [[True], [False]],
        "set_glm_view": [["compare", compare], ["map", model.glm_fields()["map"]]],
        "set_rest_view": [[model.rest_fields()["map"]]],
        # the three kinds of place; the chosen one last
        "set_preview_place": [["brain"], [region], ["crosshair"], [model.preview_place()]],
        # beside the file of the own ones, in the settings folder of the test
        "export_responses": [[model._own_file() + ".out"]],
        "import_responses": [[model._own_file() + ".out"]],
        "save_response": [[hrf.chosen("mouse"), name, {}, model.key] for name in ("ours", "new")],
        "set_output_folder": [[model.output_folder()]],
        "output_start_folder": [[model.output_folder()]],
        "set_output_name": [[n, v] for n, v in model.output_names().items()],
        "set_output_also": [[n, v] for n, v in model.output_also().items()],
        "show_average": [["a", kind] for kind in ("mean", "sem")]})
    for name in sorted(n for n in dir(FmriModel) if n[0] != "_" and n not in NOT_CALLED):
        found = inspect.getattr_static(FmriModel, name)
        if not inspect.isfunction(found) and not isinstance(found, staticmethod):
            yield name, lambda name=name: getattr(model, name)
            continue
        if name not in given:
            needed = [p for p in inspect.signature(getattr(model, name)).parameters.values()
                      if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            assert not needed, "%s needs arguments here, or a reason in NOT_CALLED" % name
        for args in given.get(name, [[]]):
            args = [model.key if a is None and name != "set_motion_file" else a for a in args]
            yield "%s%r" % (name, tuple(args)), lambda n=name, a=args: getattr(model, n)(*a)
    for step in list(STEPS) + ["t2a"]:
        yield "reset %s" % step, lambda step=step: model.reset(
            "align" if step == "t2a" else step, step == "t2a")


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_no_method_uses_a_result_of_another_position(lying, tmp_path, monkeypatch, space):
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    everything(model, api)
    model.results_open = True
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    before = {}
    for scan_id in (12, 15):
        api.look_at(scan_id)
        for part in ("qc", "four", "preprocess"):
            model.open_part = part
            model.changed()
            if part == "preprocess":
                model.preview()
            tick_all(model)
            before[scan_id, part] = picture(model, api)
        names = {name.split()[0] for name, *_ in before[scan_id, "qc"][0]}
        assert {"Brain", "Atlas", "tSNR"} <= names and len(names) == 4, names
        assert before[scan_id, "qc"][1]["qc_panel"] and before[scan_id, "four"][1]["four_panel"]
        assert before[scan_id, "preprocess"][1]["preview_data"], model.preview_line
        assert "Save writes the quality reports" in model.output_line()
    assert before[12, "four"][1]["rest_matrix"] and before[15, "four"][1]["glm_curves"]
    held, position = {}, model._loaded.position
    for scan_id in (12, 15):
        api.look_at(scan_id)
        held[scan_id] = kept_of(model)

    api.position(TRUE)
    model.toggle("qc")  # before the window looked at the viewer again
    nothing_shown(model, api, "the first toggle")
    model.position_tick()
    assert model.position_waits() and model.position_question() is not None  # declined
    started, work = [], model.run

    def watched(text, *args):
        started.append(text)
        work(text, *args)

    monkeypatch.setattr(model, "run", watched)
    called = set()
    for scan_id in (12, 15, 12):
        api.look_at(scan_id)
        nothing_shown(model, api, "scan %d" % scan_id)
        for open_part in ("qc", "four"):
            model.open_part = open_part
            for name, call in every_call(model):
                call()
                nothing_shown(model, api, name)
                model.wait()
                tick_all(model)
                nothing_shown(model, api, name)
                assert not started and model.position_waits(), (name, started)
                called.add(name.partition("(")[0])
            assert kept_of(model) == held[scan_id]
    assert not (tmp_path / "out").exists() and model._loaded.position == position
    public = {n for n in dir(FmriModel) if n[0] != "_"}
    assert public - set(NOT_CALLED) <= called and set(NOT_CALLED) <= public

    api.header()  # taken back: all of it is there again
    model.position_tick()
    assert not model.position_waits()
    for (scan_id, part), former in before.items():
        api.look_at(scan_id)
        model.open_part = part
        model.changed()
        if part == "preprocess":
            model.preview()  # it ends with its scan
        tick_all(model)
        assert picture(model, api) == former, (scan_id, part)

    api.position(TRUE)
    model.position_tick()
    assert model.reset("position") == ""
    loaded = model._loaded
    assert loaded.master is None and loaded.t2a is None and not loaded.quality
    assert not (loaded.s2a or loaded.results or loaded.glm or loaded.rest)
    for scan_id in (12, 15):
        api.look_at(scan_id)
        for part in window_model.PARTS:
            model.open_part = part.key
            model.changed()
            tick_all(model)
            nothing_shown(model, api, "reset, %s" % part.key)


#: what gives a value that is neither the one without results nor the refusal, and why that is right
SAYS_ELSE = {
    "position_line": "the position itself", "position_waits": "that nothing works",
    "opened_position": "the position itself", "resets": "the question about the position",
    "mask_text": "the choice in its menu", "atlas_text": "the choice in its menu",
    "atlas_locked": "that a choice was made", "preview_on": "whether the preview is open",
    "results_title": "that the preview is open, or the part",
    "glm_missing": "the filter chosen in step 2",
    "unsaved": "the names of the scans, so that closing the window loses no work unasked",
    "session": "the record itself, which the model keeps and a run reads after the gate",
    "api": "the viewer", "app": "the viewer"}
#: words instead of a value, beside the refusal
NO_VALUE = ("not known", "not done", "other position", "position", "white")


def plain(value, depth=0):
    """Any value in a form that can be compared and shown."""
    if isinstance(value, np.ndarray):
        return "array %s %s" % (value.shape, hash(value.tobytes()))
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, depth + 1) for v in value]
    if value is None or isinstance(value, (str, int, float, np.generic)):
        return value
    if hasattr(value, "__dict__") and depth < 6:
        return dict({k: plain(v, depth + 1) for k, v in vars(value).items()},
                    type=type(value).__name__)
    return type(value).__name__


def every_value(model, leave=()):
    """name -> what it gives back, of all public methods, properties and attributes."""
    out = {}
    for name, call in list(every_call(model)):
        if not name.startswith("reset ") and name.partition("(")[0] not in leave:
            out[re.sub(" at 0x[0-9a-f]+", "", name)] = plain(call())
            model.wait()
    for name in sorted(n for n in vars(model) if n[0] != "_"):
        out[name] = plain(getattr(model, name))
    return out


def of_results(after, without, refusals):
    """The parts of a value that are neither those ``without`` results nor a refusal."""
    if after is None or after is False or after in ("", [], {}) or after == without:
        return []
    if isinstance(after, str):
        for line in refusals:
            after = after.replace(line, "")
        return [] if after in ("", "Not saved: ", "Not opened: ") + NO_VALUE else [after]
    if isinstance(after, dict):
        without = without if isinstance(without, dict) else {}
        return [part for k, v in after.items() for part in of_results(v, without.get(k), refusals)]
    if isinstance(after, list):
        without = without if isinstance(without, list) else []
        without = without + [None] * (len(after) - len(without))
        return [part for v, w in zip(after, without) for part in of_results(v, w, refusals)]
    return [after]


def not_of(bare, values, refusals):
    """name -> what of ``values`` is neither a refusal nor given by ``bare``, a window without any
    result."""
    found, calls = {}, {re.sub(" at 0x[0-9a-f]+", "", n): c for n, c in every_call(bare)}
    for name, value in values.items():
        if name.partition("(")[0] in SAYS_ELSE or not of_results(value, None, refusals):
            continue
        if name == "atlas()" and value["position"] == window_model._ANY:
            continue  # a template, which has a world of its own
        kept = kept_of(bare)
        without = plain(calls[name]() if name in calls else getattr(bare, name, None))
        assert kept_of(bare) == kept, "%s is an action and gives %r" % (name, value)
        left = of_results(value, without, refusals)
        if left:
            found[name] = left
    return found


@pytest.mark.parametrize("space, atlas", [("subject_ras", "template"), ("scanner", "file")])
def test_no_value_is_of_a_result_of_another_position(lying, tmp_path, space, atlas):
    """Every value of every public name: with results, after the change, and without any."""
    import nibabel as nib

    path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(labels(), placed(WRONG)), str(path))
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    everything(model, api, (TEMPLATE,) if atlas == "template" else ("file", str(path)), (15,))
    model.results_open = True
    assert model.set_output_folder(str(tmp_path / "out")) == ""

    def values(leave=()):
        found = {}
        for scan_id in (12, 15):
            api.look_at(scan_id)
            in_the_middle(api)  # not where a cluster was looked at
            model.wait()
            for part in ("qc", "four"):
                model.open_part = part
                model.changed()
                tick_all(model)
                found[scan_id, part] = every_value(model, leave)
        return found

    new = ("save_output", "run_qc")  # they work here, and make something new
    values(new)  # messages of the first calls are there from now on
    before = values(new)
    assert before[12, "qc"]["scan_alignment()"][1] == "moved 0.00 mm"
    assert ", overlap 1.00" in before[15, "qc"]["scan_alignment()"][1]
    assert atlas == "file" or "overlap 1.00" in before[12, "qc"]["atlas_alignment()"][1]
    assert before[12, "qc"]["mask_volume_text()"].endswith(" mm3")
    api.position(TRUE)
    after = values()
    assert model.position_waits()
    refusals = [model.position_refusal(), model.requires("scan")]
    assert all(refusals)

    api.header()  # taken back: the same values again
    model.position_tick()
    again = values(new)
    # the last message of an action is its refusal by now
    last = ("message1", "message2", "message3", "message4", "status", "step_one_text",
            "output_line()", "glm_lines()", "rest_lines()", "qc_lines()")
    for at, former in before.items():
        other = {n: (v, again[at][n]) for n, v in former.items()
                 if n not in last + ("api", "app", "session") and again[at][n] != v}
        assert not other, (at, other)
    model.close()

    bare, api, _ = lying()  # the same choices, and never a result
    in_the_middle(api)
    api.view.space = space
    api.events.emit("viewer_ready")
    bare.results_open = True
    assert bare.set_output_folder(str(tmp_path / "out")) == ""
    bare.set_anatomy("scan:5:1")
    found = {}
    for scan_id, mode in ((12, "rest"), (15, "task")):
        api.look_at(scan_id)
        bare.wait()
        bare.set_mode(mode)
        bare.tick(bare.key, True)
        if mode == "task":
            assert bare.set_events([{"onset": t, "duration": 6.0, "trial_type": "a"}
                                    for t in (8.0, 32.0, 56.0)], bare.key) == ""
            for name, value in (("correction", "none"), ("p", "0.2")):
                bare._loaded.vals.setdefault(bare.key, {}).setdefault("glm", {})[name] = (
                    float(value) if name == "p" else value)
        assert bare.set_field("motion", False) == "" and bare.set_field("smooth_on", False) == ""
        bare._raw(bare.key)  # its voxel size, which gives the usual radius of a seed
    for (scan_id, part), values_ in after.items():
        api.look_at(scan_id)
        bare.wait()
        bare.open_part = part
        bare.changed()
        found.update({(scan_id, name): left
                      for name, left in not_of(bare, values_, refusals).items()})
    assert not bare._loaded.stored() and not bare.position_waits()
    assert not found, "\n".join("%s: %s" % one for one in found.items())


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
@pytest.mark.parametrize("step, text", [
    ("mask", "Confirm"), ("atlas", "Continue with this atlas"), ("align", "Confirm")])
def test_nothing_unconfirmed_of_another_position_is_offered(
        lying, tmp_path, monkeypatch, step, text, space):
    """A mask, atlas or alignment is made and waits for its "Confirm" while the position changes."""
    import nibabel as nib

    path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(labels(), placed(WRONG)), str(path))
    model, api, _ = lying()
    monkeypatch.setitem(window_model.BRAIN_MM3, "mouse", (1.0, 2.0, "made"))
    api.view.space = space
    api.events.emit("viewer_ready")
    for scan_id in (15, 12):  # a scan takes its TR when it is shown first
        api.look_at(scan_id)
        model.wait()
    model.set_species("mouse")
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    model.choose_atlas("file", str(path))  # ahead of the mask
    model.wait()
    model.make_mask("niseg:unet/r1")  # its volume is doubted: it is not locked
    model.wait()
    if step != "mask":
        assert model.continue_step("mask") == ""
        model.wait()
    if step == "atlas":
        assert model.reset("atlas") == ""
    model.open_part = "mask_atlas"
    model.changed()
    parts = [part.key for part in window_model.PARTS]
    offered = {part: model.continues(part) for part in parts}
    assert offered["mask_atlas"] == (step, text), model.step_one_text
    assert model._loaded.master is not None and model._loaded.atlas is not None
    lines, held = {part: model.step_line(part) for part in parts}, kept_of(model)

    def same():
        return kept_of(model) == held and model._loaded.steps.open_step(model.key) == step

    api.position(TRUE)
    # the button that is still on the screen: what it offers is asked at the press
    assert model.continue_step(model.continues("mask_atlas")[0]) == model.position_refusal() != ""
    refusal = model.position_refusal()
    assert model.status == refusal and same()
    model.position_tick()
    model.position_question()  # put off
    for one in STEPS:
        assert model.continue_step(one) == refusal and same(), one
    assert [model.continues(part) for part in parts] == [("", "")] * len(parts)
    for part in ("mask_atlas", "preprocess", "four"):
        assert model.step_line(part) == refusal, part
    assert model.alignment_requires("scan") == model.alignment_requires("atlas") == refusal
    assert model.requires("scan").startswith("Requires: position Head Supine")
    started, work = [], FmriModel.run
    with monkeypatch.context() as patch:
        patch.setattr(FmriModel, "run", lambda self, label, *args: (
            started.append(label), work(self, label, *args))[1])
        after = every_value(model)
        assert not started and same() and not api.layers.items
    refusals = [refusal, model.requires("scan")]

    api.header()  # taken back: offered again, and it can be pressed
    model.position_tick()
    model.open_part = "mask_atlas"
    assert {part: model.continues(part) for part in parts} == offered
    assert {part: model.step_line(part) for part in parts} == lines
    assert model.continue_step(step) == "", model.status
    assert model._loaded.steps.status(model.key, step) == LOCKED
    model.close()

    bare, api, _ = lying()  # the same choices, and never a result
    api.view.space = space
    api.events.emit("viewer_ready")
    bare.set_species("mouse")
    bare.set_anatomy("scan:5:1")
    bare._raw(bare.key)  # its voxel size, which gives the usual radius of a seed
    assert bare.continue_step("scan") == "" and not bare._loaded.stored()
    left = not_of(bare, after, refusals)
    assert not left, "\n".join("%s: %s" % one for one in left.items())


def test_a_message_of_a_result_waits_with_it(lying):
    model, api, _ = lying()
    api.view.space = "scanner"  # no event follows
    api.events.emit("viewer_ready")
    position_step_one(model)
    if model._loaded.steps.status(model.key, "align") != LOCKED:
        assert model.continue_step("align") == ""
    names = ("message1", "message2", "message3", "message4", "mask_note", "preview_line")
    for name in names:
        setattr(model, name, "Its overlap is 0.500")
    model._four_draw_error = model._qc_draw_error = model._draw_error = "It lies 0.500 mm off."
    texts = (lambda: model.step_one_text, model.mask_line, model.glm_lines, model.rest_lines,
             model.qc_lines)
    api.position(TRUE)
    for name in names:
        assert getattr(model, name) == model.position_refusal() != "", name
    assert not any("0.500" in text() for text in texts)
    words = {part.key: (color, word) for part, _title, color, word in model.parts()}
    assert words["mask_atlas"] == ("white", "other position"), words
    assert words["preprocess"] == ("white", "not done")
    assert model.rows()[0]["next"] == "position"
    api.header()
    assert [getattr(model, name) for name in names] == ["Its overlap is 0.500"] * len(names)
    assert model.scan_alignment()[1] == "not moved (scanner position)"
    assert "overlap 1.00" in model.atlas_alignment()[1] and "91 mm3" in model.mask_line()


def test_a_seed_map_that_ends_in_another_position_says_so(lying):
    model, api, _ = lying()
    api.view.space = "scanner"  # no event follows
    api.events.emit("viewer_ready")
    in_the_middle(api)
    position_preprocess(model)
    model.run_rest()
    model.wait()
    kept = model.rest_result()
    assert kept is not None, model.message4
    kept.seed = None
    model.changed()
    model._rest_time = 0.0
    model.rest_tick()
    assert model.step_busy and model._rest_job is not None
    api.position(TRUE)
    model.wait()
    assert model.position_waits() and kept.seed is None and model.rest_map() is None
    assert model.status == model.position_refusal() == Say.POSITION % (
        "Head Prone", "Head Supine")
    assert any(t.startswith("Not shown: The viewer has the position Head Prone, the results here "
                            "are in Head Supine") for t in api.logged)
    api.header()
    model.position_tick()
    tick_all(model)
    assert model.status == "" and model.rest_result() is kept and kept.seed is not None


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_every_method_sees_a_change_that_nobody_looked_at(lying, tmp_path, monkeypatch, space):
    """The same without position_tick between the change and the call: each call finds it itself."""
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    everything(model, api)
    model.results_open = True
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    drawn, started, work = [], [], model.run
    add, show = api.layers.add_overlay, api.show_derived

    def add_overlay(*args, **more):
        drawn.append(more.get("name"))
        return add(*args, **more)

    def show_derived(*args, **more):
        drawn.append(more.get("name"))
        return show(*args, **more)

    def watched(text, *args):
        started.append(text)
        work(text, *args)

    for scan_id, open_part in ((12, "four"), (15, "qc")):
        api.look_at(scan_id)
        model.wait()
        held, position, name = kept_of(model), model._loaded.position, ""
        count = len(list(every_call(model)))
        for i in range(count):
            api.header()  # all of it is there and drawn again
            api.look_at(scan_id)
            model.open_part = open_part
            model.changed()
            model.position_tick()
            names = {layer["name"].split()[0] for layer in api.layers.items.values()}
            assert {"Brain", "Atlas"} <= names and not model.position_waits(), (
                scan_id, open_part, name, names)
            assert ("tSNR" in names) == (open_part == "qc")
            name, call = list(every_call(model))[i]
            with monkeypatch.context() as patch:
                patch.setattr(api.layers, "add_overlay", add_overlay)
                patch.setattr(api, "show_derived", show_derived)
                patch.setattr(model, "run", watched)
                api.position(TRUE)
                made = call()
                left = set(api.layers.items)
                assert not drawn and not started, (name, drawn, started)
                assert name not in SHOWN and name.partition("(")[0] not in SHOWN \
                    or made is None or made is False or made == [], name
                model.wait()
                model.position_tick()
                nothing_shown(model, api, (name, left))
                assert not drawn and not started, (name, drawn, started)
            api.look_at(scan_id)  # after "choose"
            assert kept_of(model) == held and model._loaded.position == position, name
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("space", ["subject_ras", "scanner"])
@pytest.mark.parametrize("what", ["mask", "atlas", "scan", "quality", "preprocess", "glm", "rest"])
def test_a_position_changed_during_a_run(lying, tmp_path, what, space):
    """The run keeps the position of its start; its result waits, with one line why."""
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    in_the_middle(api)
    model.results_open = True
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    if what in ("atlas", "scan"):
        go(model, "mask")
        model.set_anatomy("scan:5:1")
        model.make_mask("niseg:unet/r1")
        model.wait()
        go(model, "atlas")
        model.choose_atlas(TEMPLATE)
        model.wait()
    if what in ("glm", "rest"):
        model.set_mode("task" if what == "glm" else "rest")
        if what == "glm":
            assert model.set_events([{"onset": t, "duration": 6.0, "trial_type": "a"}
                                     for t in (8.0, 32.0, 56.0)], model.key) == ""
        go(model, "preprocess")
        assert model.set_field("motion", False) == "" and model.set_field("smooth_on", False) == ""
        model.run_preprocess()
        model.wait()
        if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
            assert model.continue_step("preprocess") == ""
    if what == "preprocess":
        model.set_mode("rest")
        go(model, "preprocess")
        assert model.set_field("motion", False) == "" and model.set_field("smooth_on", False) == ""
    model.open_part = {"quality": "qc", "glm": "four", "rest": "four"}.get(what, model.open_part)
    before = list(model._loaded.stored())
    {"mask": lambda: model.make_mask("niseg:unet/r1"), "atlas": model.auto_atlas,
     "scan": model.auto_scan, "quality": model.run_qc, "preprocess": model.run_preprocess,
     "glm": model.run_glm, "rest": model.run_rest}[what]()
    assert model.step_busy, (model.message1, model.message2, model.message3, model.message4)
    api.position(TRUE)  # nobody looks at the viewer until the run has ended
    model.wait()
    made = [one for one in model._loaded.stored() if not any(one is had for had in before)]
    assert len(made) == 1, (model.message1, model.message2, model.message3, model.message4)
    assert model._position_of(made[0]) is None and model.position_waits()
    if what in ("mask", "quality", "glm", "rest"):
        there = made[0].items["tsnr_map"].value if what == "quality" else made[0].mask
        assert np.allclose(window_model._canonical(there, made[0].affine)[1],
                           window_model._canonical(body(), placed(WRONG))[1], atol=1e-5)
    assert model.status.startswith("Position changed: Head Prone, results: ")
    assert any(t.startswith("Not shown: The viewer has the position Head Prone") for t in api.logged)
    nothing_shown(model, api, what)
    model.show_result()
    model.save_output()
    nothing_shown(model, api, what)
    assert model.output_line().startswith("Position changed") and not (tmp_path / "out").exists()
    api.header()
    model.position_tick()
    assert not model.position_waits() and not model.status.startswith("Position changed")
    assert any(one is made[0] for one in model._loaded.stored())
    if what == "quality":
        assert model.qc_report() is made[0]
    if what in ("glm", "rest"):
        assert model.four_result() is made[0]


def test_a_position_changed_while_the_first_preview_is_prepared(lying):
    """Without a result the new position is taken at once; what was prepared is not used."""
    model, api, _ = lying()
    api.view.space = "scanner"
    api.events.emit("viewer_ready")
    in_the_middle(api)
    model.results_open = True
    model.set_mode("rest")
    go(model, "preprocess")
    model.preview()
    api.position(TRUE)
    model.wait()
    assert not model.position_waits() and model._loaded.position == TRUE
    assert model.preview_data is None and not model._preview_cache
    assert model.status == Say.PREVIEW_AGAIN
    model.preview()
    settle_preview(model)
    assert model.preview_data is not None and model._preview_cache["position"] == TRUE


def test_a_position_changed_in_the_middle_of_a_save(lying, tmp_path, monkeypatch):
    import json

    import nibabel as nib

    from brkraw_fmri import output, window_model_output

    model, api, _ = lying()
    api.view.space = "scanner"  # no event follows
    api.events.emit("viewer_ready")
    position_step_one(model)
    position_preprocess(model)
    for stage in ("before preprocessing", "after preprocessing"):
        model.set_qc_stage(stage)
        model.run_qc()
        model.wait()
        assert model.qc_report() is not None, model.message3
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    write, files = output.save_scan, window_model_output._series_files

    def between(*args):  # the mask is ready, the series and the reports are not
        api.position(TRUE)
        return files(*args)

    def last(*args, **more):
        assert api._pose_hand == TRUE
        return write(*args, **more)

    monkeypatch.setattr(window_model_output, "_series_files", between)
    monkeypatch.setattr(output, "save_scan", last)
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    assert model.position_waits() and not api.layers.items
    (record,) = (tmp_path / "out").rglob("*_provenance.json")
    steps = json.loads(record.read_text())["steps"]
    assert set(steps) == {"1_mask-atlas", "2_preprocess", "3_qc"}
    for step in steps.values():
        assert step["settings"]["position"] == {
            "type": "Quadruped", "position": "Head_Supine", "from": "header",
            "header": {"type": "Quadruped", "position": "Head_Supine"}}
    want = window_model._canonical(body(), placed(WRONG))[1]
    images = [nib.load(str(p)) for p in (tmp_path / "out").rglob("*.nii.gz")
              if "space-atlas" not in p.name]  # a template has a world of its own
    assert len(images) == 6 and sum("_tsnr_map" in image.get_filename() for image in images) == 2
    for image in images:
        volume = np.asarray(image.dataobj).reshape(image.shape[:3] + (-1,))[..., 0]
        assert np.allclose(window_model._canonical(volume, image.affine)[1], want, atol=1e-4)
    model.save_output()  # the next one is asked anew
    assert model.output_line().startswith("Position changed")


def test_a_quality_report_alone_is_saved_in_its_position_only(lying, tmp_path):
    import json

    model, api, _ = lying()
    api.view.space = "scanner"  # no event follows
    api.events.emit("viewer_ready")
    out = tmp_path / "out"
    assert model.set_output_folder(str(out)) == ""
    go(model, "preprocess")
    model.run_qc()
    model.wait()
    assert model.qc_report() is not None, model.message3
    assert "Save writes the quality report before" in model.output_line()
    api.position(TRUE)
    assert model.output_line() == ""
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Position changed: Head Prone, results: ")
    assert any(t.startswith("Not saved: The viewer has the position Head Prone") for t in api.logged)
    assert not out.exists() and model.unsaved()
    api.header()
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    (record,) = out.rglob("*_provenance.json")
    steps = json.loads(record.read_text())["steps"]
    assert list(steps) == ["3_qc"]
    assert steps["3_qc"]["settings"]["position"]["position"] == "Head_Supine"
    model.close()
    # opened where another position is chosen: no result comes back, and none is spoken of
    model, api, _ = lying()
    api.position(TRUE)
    assert model.set_output_folder(str(out)) == ""
    model.open_output()
    model.wait()
    assert "Position" not in model.output_line() and not model._loaded.quality
    assert not model.position_waits() and model._loaded.position == TRUE


def test_the_gate_does_not_call_itself_or_draw_amid_a_drawing(lying, monkeypatch):
    model, api, _ = lying()
    api.view.space = "scanner"
    api.events.emit("viewer_ready")
    position_step_one(model)
    assert len(api.layers.items) == 2
    add, depth, look = api.layers.add_overlay, [0], model._read_position

    def looks(*args):
        depth[0] += 1
        assert depth[0] == 1
        try:
            return look(*args)
        finally:
            depth[0] -= 1

    def changes(*args, **more):  # another position between the first layer and the second
        api.position(TRUE)
        return add(*args, **more)

    monkeypatch.setattr(model, "_read_position", looks)
    monkeypatch.setattr(api.layers, "add_overlay", changes)
    model._remove_layers()
    model.changed()
    assert model._loaded.position is None and "Atlas" not in [
        layer["name"] for layer in api.layers.items.values()]
    model.position_tick()
    nothing_shown(model, api, "amid a drawing")
    monkeypatch.setattr(api.layers, "add_overlay", add)
    api.header()
    model.position_tick()
    assert len(api.layers.items) == 2 and not model._draw_error


def test_every_kept_result_carries_its_position(lying):
    """One whose position is another one, or not known, is not used, whatever put it there."""
    model, api, _ = lying()
    everything(model, api)
    loaded = model._loaded
    assert len(loaded.stored()) == 3 + 2 + 2 + 1 + 1 + 4
    for name in STUDY_KEPT + SCAN_KEPT:
        kept = getattr(loaded, name)
        one = kept if name in STUDY_KEPT else next(iter(kept.values()))

        def put(position, one=one):
            if isinstance(one, dict):
                one["position"] = position
            else:
                one.position = position

        former = one["position"] if isinstance(one, dict) else one.position
        assert former == ("any" if name == "atlas" else None)
        model.changed()
        there = len(api.layers.items)
        for wrong in (TRUE, ""):
            put(wrong)
            model.changed()
            assert model.position_waits() and not api.layers.items, name
            model.save_output()
            assert model.output_line().startswith("Position changed"), name
        put(former)
        model.changed()
        assert not model.position_waits() and len(api.layers.items) == there, name


@pytest.mark.parametrize("space", ["subject_ras", "scanner"])
@pytest.mark.parametrize("what", ["scan", "atlas"])
def test_a_position_changed_during_an_alignment_by_hand(lying, what, space):
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    model.by_hand(what)
    api.position(TRUE)  # while it is prepared
    model.wait()
    model.position_tick()
    nothing_shown(model, api, "prepared")
    api.header()
    model.position_tick()
    model.by_hand(what)
    model.wait()
    assert model.hand is not None and api.layers.items, model.message1
    api.position(TRUE)  # while it is moved: as "Cancel"
    model.position_tick()
    nothing_shown(model, api, "moved")
    assert not model._loaded.s2a and model._loaded.t2a is None and not model._loaded.steps.running
    api.header()
    model.position_tick()
    assert [v["name"] for v in api.layers.items.values()] == ["Brain mask"]


@pytest.mark.parametrize("space", ["subject_ras", "scanner"])
def test_a_shown_result_and_a_preview_on_its_way_end_with_the_position(lying, space):
    model, api, _ = lying()
    api.view.space = space
    api.events.emit("viewer_ready")
    in_the_middle(api)
    model.results_open = True
    position_preprocess(model)
    model.show_result()
    assert api.derived_name == "Preprocessed", model.message2
    api.position(TRUE)
    model.position_tick()
    nothing_shown(model, api, "shown")
    model.show_result()
    nothing_shown(model, api, "shown again")
    api.header()
    model.position_tick()
    model.preview()
    api.position(TRUE)
    model.wait()
    model.position_tick()
    nothing_shown(model, api, "preview")
    api.header()
    model.position_tick()
    settle_preview(model)
    assert model.preview_data is not None, model.preview_line



# What the viewer can hold: the header, chosen by hand (as the header or not), or not readable.
# Each path takes every change from one to another once, and comes back at once from each.
CHANGES = {
    PositionAPI: ("header", "same", "other", "unread", "other", "header", "other", "same",
                  "unread", "same", "header", "unread", "header"),
    OldPositionAPI: ("header", "other", "unread", "other", "header", "unread", "header")}
CHOICE = {"header": None, "unread": None, "same": WRONG, "other": TRUE}
LINES = {None: "Position: Head Supine (header)", WRONG: AS_HEADER,
         TRUE: "Position: Head Prone (header: Head Supine)"}


def put_viewer(model, api, state):
    told, tell = [], model.on_change
    model.on_change = lambda: told.append(tell())
    api._ctl = object() if state == "unread" else api  # nothing known is in it
    if state == "header":
        api.header()
    elif state != "unread":
        api.position(CHOICE[state])
    model.position_tick()
    model.on_change = tell
    assert told  # the window shows the line and its tooltip anew


def check_position(model, api, chosen, viewer, log):
    """``chosen`` is in force (None: the header), the viewer holds ``viewer``; all agrees."""
    axes, seen = chosen or WRONG, CHOICE[viewer] or WRONG
    line, tip = model.position_line()
    untold = chosen is None and (api.old or viewer == "unread")
    assert line == (UNTOLD if untold else LINES[chosen]) + ("" if axes == seen else "; viewer: %s"
                                    % seen[1].replace("_", " "))
    assert model.position_record() == {"type": axes[0], "position": axes[1],
                                       "from": "by hand" if chosen else
                                       NOT_TOLD if untold else "header",
                                       "header": {"type": WRONG[0], "position": WRONG[1]}}
    for key in model._loaded.order:  # read anew, and as kept
        for affines in (model._image_source(key)()[1], model._raw(key)[1]):
            assert np.allclose(affines["subject_ras"], placed(axes), atol=1e-5)
    # the Log: once each time it cannot be read, and true with results in another position too
    told = [text for text in api.logged if "does not tell the position" in text]
    assert len(told) == log and all(
        text.endswith("until it does, the position of the header counts as the one chosen there.")
        for text in told)
    assert (Say.POSITION_HEADER in tip) == (viewer == "unread" and not chosen)
    assert ("does not tell" in tip) == (viewer == "unread" and bool(chosen))


def check_results(model, api, axes, moment):
    """The results held lie on ``axes`` and are drawn on the voxels they were made of."""
    grid = window_model._canonical(body(), placed(axes))[1]
    assert np.allclose(model._loaded.master.affine, grid, atol=1e-5)
    assert np.array_equal(api.stored("Brain mask") > 0, body() > 0)
    if moment == "step 4":
        found = model.rest_result().affine
        assert np.allclose(window_model._canonical(body(), found)[1], grid, atol=1e-5)


def make_results(model, moment, out):
    if moment.startswith("saved"):
        for step in ("mask", "scan"):  # what was opened before
            if model._loaded.steps.status(model.key, step) == LOCKED:
                assert model.reset(step) == "", step
        model.open_output()
        model.wait()
        assert model.output_line().startswith("Opened"), model.output_line()
        return
    position_step_one(model)
    if moment == "step 4":
        position_preprocess(model)
        model.run_rest()
        model.wait()
        assert model.rest_result() is not None, model.message4


@pytest.mark.parametrize("moment", ["no result", "step 1", "step 4", "saved as the header",
                                    "saved by hand"])
@pytest.mark.parametrize("kind", [PositionAPI, OldPositionAPI])
def test_every_change_of_the_position(lying, tmp_path, kind, moment):
    out, saved = tmp_path / "out", None
    if moment.startswith("saved"):
        saved = TRUE if moment == "saved by hand" else None
        model, api, _ = lying()
        if saved:
            api.position(saved)
        position_step_one(model)
        if model._loaded.steps.status(model.key, "align") != LOCKED:
            assert model.continue_step("align") == ""
        assert model.set_output_folder(str(out)) == ""
        model.save_output()
        model.wait()
        assert model.output_line().startswith("Saved"), model.output_line()
        model.close()
    model, api, _ = lying(kind)
    assert model.set_output_folder(str(out)) == ""
    path, log, made = CHANGES[kind], 0, False
    check_position(model, api, None, path[0], log)
    for before, after in zip(path, path[1:]):
        held, now = CHOICE[before], CHOICE[after]
        if moment != "no result" and (saved or not made or moment.startswith("saved")):
            make_results(model, moment, out)
            made = True
            if moment.startswith("saved") and (saved or WRONG) != (held or WRONG):
                held = saved  # the save holds, whatever the viewer has
            check_position(model, api, held, before, log)
        in_force, kept = held or WRONG, model._loaded.master
        layers = len(api.layers.items)
        put_viewer(model, api, after)
        log += after == "unread"
        there, seen = now or WRONG, CHOICE[before] or WRONG
        if moment == "no result" or there == in_force:
            check_position(model, api, now, after, log)
            assert not model.position_waits() and model.position_question() is None
        elif there == seen:  # an opened save, and no other choice in the viewer
            check_position(model, api, held, after, log)
            assert not model.position_waits() and model.position_question() is None
        else:
            check_position(model, api, held, after, log)
            assert model.position_waits() and not api.layers.items and not model.can_show()
            assert model._gate("scan") != "" and "position" in model.requires("output")
            assert model._loaded.master is kept
            question = model.position_question()
            assert question is not None and question[1] == "position"
            assert model.reset("position") == ""
            check_position(model, api, now, after, log)
            assert not model.position_waits() and not model._on_axes(model._loaded)
            assert model._loaded.master is None and not api.layers.items
            made = False
        if made:
            assert model._loaded.master is kept and len(api.layers.items) == layers
            check_results(model, api, in_force, moment)


def test_without_a_mask_the_position_holds_too(lying, tmp_path):
    model, api, _ = lying()
    position_preprocess(model)
    model.toggle("qc")
    model.run_qc()
    model.wait()
    assert model.qc_report() is not None, model.message3
    affine = model.qc_report().affine
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    model.save_output()
    model.wait()
    assert model.output_line().startswith("Saved"), model.output_line()
    api.position(TRUE)
    lost = "\n".join(model.lost("position"))
    assert model.position_waits() and "Preprocess" in lost and "Data quality" in lost
    assert model.qc_missing().startswith("Position changed: Head Prone, results: ")
    assert model.reset("position") == "" and not model._loaded.quality and not model._loaded.results
    assert model._loaded.steps.passed  # that is no result
    position_preprocess(model)
    model.run_qc()
    model.wait()
    assert np.allclose(window_model._canonical(body(), model.qc_report().affine)[1], AFFINE)
    assert not np.allclose(model.qc_report().affine, affine)
    # a save of the other position does not go beside results of this one
    api.look_at(15)
    api.look_at(12)
    assert model.reset("scan") == ""
    api.look_at(15)
    model.wait()
    position_preprocess(model)
    api.look_at(12)
    model.wait()
    model.open_output()
    model.wait()
    line = model.output_line()
    assert line == Say.POSITION % ("Head Supine", "Head Prone")
    assert any(t.startswith("Not opened: it is in the position Head Supine") for t in api.logged)
    assert model._loaded.position == TRUE


@pytest.mark.parametrize("position", [TRUE, WRONG, ("Biped", "Head_Prone"),
                                      ("Quadruped", "Foot_Left")])
def test_the_affine_of_a_position_is_that_of_the_convert_of_brkraw(monkeypatch, position):
    import brkraw
    from brkraw.apps.loader import helper

    turn = np.eye(4)
    turn[:2, :2] = [[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]]
    scan = FakeLoader(STUDY).avail[5]
    scan.scan_id = 5
    scan.avail[1].file_visu_pars = dict(scan.avail[1].file_visu_pars, VisuSubjectType=WRONG[0],
                                        VisuSubjectPosition=WRONG[1])
    monkeypatch.setattr(helper, "get_file", lambda reco, _name: reco.file_visu_pars)
    scan.image_info = {1: {"slope": 1.0, "offset": 0.0, "sliceorder_scheme": None,
                           "num_cycles": 1, "time_per_cycle": None}}
    scan.affine_info = {1: {"num_slice_packs": 1, "num_slices": [SHAPE[2]],
                            "affines": [turn @ AFFINE]}}
    scan.get_dataobj = lambda reco_id, **_more: body()
    scan.get_affine = lambda reco_id, **more: helper.get_affine(scan, reco_id, **more)
    monkeypatch.setattr(brkraw, "load", lambda path: SimpleNamespace(avail={5: scan}))
    image = helper.convert(scan, 1, override_subject_type=position[0],
                           override_subject_pose=position[1])
    data, affines = window_model.read_image("study", 5, 1, position)
    assert np.allclose(affines["subject_ras"], image.affine, atol=1e-5)
    assert np.allclose(data, np.asarray(image.dataobj))
    plain = window_model.read_image("study", 5, 1)[1]["subject_ras"]
    assert np.allclose(affines["header"], plain)
    assert np.allclose(plain, image.affine, atol=1e-5) == (position == WRONG)


# -- the short texts of the window -------------------------------------------------

#: The table of the requirements: (name in Say, what the window shows, parts of the former texts,
#: whether the former text goes to the Log).
TEXTS = [
    ("VIEW_ONLY", "View only: open in another window",
     ["This window can only look", "This study is open in another window"], True),
    ("STUDY_EMPTY", "Mask and atlas: empty", ["The mask and atlas of this study start empty"], True),
    ("ALIGN_AGAIN", "Requires: alignment (step 1)", ["the alignment is open again"], True),
    ("OPEN_AGAIN", "%s: open again", ["can be changed again"], False),
    ("TOO_NARROW", "Window too narrow for the results", ["No room for the results"], True),
    ("ONSETS", "Onsets: seconds from the first stored volume", ["also with volumes left out"], False),
    ("ONSET_WRONG", "Onset: a number, duration: 0 or more",
     ["nsets must be numbers", "Onset and duration must be"], False),
    ("NOT_FOR_EPI", "SORDINO model: use the anatomy", ["This model was trained on SORDINO"], True),
    ("THIS_SCAN", "Requires: this scan in the viewer",
     ["not on a grid of this scan", "does not look like this scan",
      "has another grid than the result"], True),
    ("ANOTHER_SCAN", "Another scan is shown: choose this scan",
     ["the viewer shows another scan", "another scan was chosen while the series"], True),
    ("LABEL_TABLE", "Label table: columns index, name", ["not a label table"], True),
    ("MOTION_COLUMNS", "Motion file: 6 numbers per row", ["must hold 6 numbers"], True),
    ("MOTION_RADIANS", "Motion file: rotations in radians", ["are above 0.6"], True),
    ("MOTION_ROWS", "Motion file: %d rows, scan: %d volumes", ["the motion file has %d rows"], True),
    ("MOTION_FORM", "One row per volume: tx ty tz (mm), rx ry rz (rad)", ["Text table, one row"],
     False),
    ("POSITION", "Position changed: %s, results: %s",
     ["The viewer has the position %s", "it is in the position %s"], True),
    ("POSITION_CHANGE", "Change: Orientation panel of the viewer", ["Change it in the viewer"], False),
    ("ATLAS_IN_USE", 'Atlas in use by another scan: reset "%s" first',
     ["The atlas lies where this scan lies"], True),
    ("NO_TMPL", "Requires: brkraw-tmpl", ["brkraw-tmpl is not installed"], True),
    ("NO_NISEG", "Requires: niseg", ["A file or a layer works without it."], True),
    ("NO_MODEL", "Requires: niseg model", ["No niseg model is installed"], True),
    ("NO_TEMPLATE", "No template: choose a file or a layer",
     ["The template library is empty", "No template for %s in the library"], True),
    ("MASK_SIZE", "Mask: %s mm3, check its size",
     ["The study mask has %s mm3 and", "The study mask has %s mm3; a", "The mask has %s mm3"], True),
    ("ATLAS_GRID", "Atlas on another grid: align it (Automatic or By hand)",
     ["The grid of the atlas file fits no image"], True),
    ("ATLAS_ORDER", "Atlas file: left and right not clear, convert it with brkraw",
     ["in different voxel orders"], True),
    ("MASK_GRID", "Mask on another grid: choose another mask", ["the mask file is on another grid"],
     True),
    ("NEWER_VIEWER", "Requires: newer brkraw-viewer", ["Alignment by hand needs a newer"], True),
    ("NOT_PLACED", "Mask and atlas do not fit this scan",
     ["The mask and atlas cannot be placed on this scan"], True),
    ("PREVIEW_AGAIN", "Position changed: open the preview again",
     ["No preview: the position was changed"], False),
    ("LIST_CANCELED", "List canceled: open the step again", ["Listing models and templates was"],
     False),
    ("LEAVE_OUT", "Leave out: 0 to %d", ["Leave out must be"], False),
    ("SLICE_TIMING", "Slice timing: direction not known", ["the slice direction of this scan"], True),
    ("FEW_VOLUMES", "%d volumes left, needed: %d", ["volumes are left after leaving out"], False),
    ("MOTION_REFERENCE", "Motion reference: 0 to %d", ["the motion reference must be"], False),
    ("ATLAS_CHANGED", "Atlas changed: choose the labels again", ["is not the one that the label"],
     True),
    ("LABEL_SMALL", "%s: %d voxels, needed: %d", ["voxels on the scan; %d or more"], False),
    ("NO_SIGNAL", "No voxel with signal", ["the mean image has the same value everywhere"], True),
    ("NOT_READABLE", "Result not readable: run step 2 again",
     ["the result of step 2 could not be read"], True),
    ("SMALLEST_WRONG", "Smallest cluster: 1 or more", ["the smallest cluster must be"], False),
    ("P_WRONG", "p: above 0, below 1", ["p must be a number above"], False),
    ("STEP_TWO", "Requires: step 2", ["not computed: after"], False),
    ("NO_CLUSTER", "No cluster here", ["No cluster is under the crosshair"], False),
    ("SMALLEST", "Smallest cluster: %d voxels", ["Smallest cluster: "], True),
    ("STEP_ONE", "Requires: step 1 (changed)", ["of the study is another one now"], True),
    ("CANCELED", "Canceled", ["Canceled; a save that was"], True),
    ("NOT_OPENED", "Not opened: %s",
     ["a save there cannot be read and was", "the settings in the provenance file do not fit"], True),
    ("SAVED_ALREADY", "Saved already: choose another folder", ["is saved already as %s"], True),
    ("TSNR", "tSNR %s", ["tSNR %s: mean over"], False),
    ("COLORS", "%s %.3g to %.3g", ["Map: tSNR, colors", "Colors: "], False),
    ("PAIR", "%s, %s: r %s, without global signal %s", ["with the global signal kept, "], False),
    ("REGIONS", "%d of %d regions", ["with a value. Click a cell"], False),
    ("RADIUS_WRONG", "Radius: 0 mm or more", ["the radius must be a number"], False),
    ("REGION_TWICE", "Region chosen twice", ["can be chosen only once"], False),
    ("MARKED", "Orange: marked volumes", ["Orange: the marked volumes"], False),
    ("MOTION", "FD (mean voxel displacement, mm)",
     ["Motion: mean displacement", "Motion (mm)"], False),
]
#: Beside these the whole text is made elsewhere: the Log line of a save or of the config file, the
#: notes and the rule of a report (its record and PDF), the tooltip of the position.
OTHER_TEXTS = {
    "POSITION_HEADER": "Position: from the header", "NOT_A_TEST": "Not a test",
    "REPORT": "Requires: report (step 3)", "SEE_AFTER": "See: preprocessed",
    "AVERAGED": "Averaged block: p is no test over the whole run",
    "NOT_SAVED": "%s: not in this save, run the GLM again",
    "MAP_OFF": "No map on the scan: choose one",
    "NO_PDF": "PDF not written: %s",
    "CONFIG": "Config not readable: usual pages", "SMOOTHED": "smoothed", "BY_HAND": " (by hand)",
    "FILTER": "filter None or High-pass (step 2)",
    "SIMULATIONS_WRONG": "Simulations: a whole number of 1 or more",
    "NO_REGION": "In no region: %d voxels", "CENTROID_OUT": "Centroid is outside its cluster",
    "WAIT": "Wait for the running work, or press Cancel",
    "RESTART_NISEG": "Restart the viewer to use niseg",
    "TYPE_TR": "Type the volume TR: NPro or PVM_RepetitionTime is missing"}


def window_sources():
    """{file name: its syntax tree without the documentation} of the window."""
    import ast

    found = {}
    for path in sorted(Path(window_model.__file__).parent.glob("window*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                node.value = ast.Constant(None)
        found[path.name] = tree
    return found


def words_in(*nodes):
    """(names of ``Say``, texts) in the nodes."""
    import ast

    inside = [one for node in nodes for one in ast.walk(node)]
    return ({n.attr for n in inside if isinstance(n, ast.Attribute)
             and isinstance(n.value, ast.Name) and n.value.id == "Say"},
            [n.value for n in inside if isinstance(n, ast.Constant) and isinstance(n.value, str)])


def test_the_window_says_the_texts_of_the_table():
    """T1: what is shown is the text of the table, and no former one is left to be shown."""
    import ast

    known = {**{name: now for name, now, _former, _log in TEXTS}, **OTHER_TEXTS}
    assert {n: v for n, v in vars(Say).items() if n.isupper()} == known
    sources = window_sources()
    used = {name for file, tree in sources.items() for name in words_in(tree)[0]}
    assert used == set(known)
    behind = set()  # what goes to the Log only
    for tree in sources.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "short":
                behind |= {id(one) for more in node.args[1:] for one in ast.walk(more)}
    for name, _now, former, _log in TEXTS:
        for part in former:
            left = [(file, node.lineno) for file, tree in sources.items() for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and part in node.value and id(node) not in behind
                    and node.value not in known.values()]
            assert not left, (name, part, left)


def test_the_whole_former_text_is_behind_the_short_one():
    """T2: of every row with an L; the other tests see it arrive in the Log."""
    import ast

    behind = {}
    for tree in window_sources().values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "short" \
                    and len(node.args) == 2:
                for name in words_in(node.args[0])[0]:
                    behind.setdefault(name, []).extend(words_in(node.args[1])[1])
    for name, _now, former, log in TEXTS:
        for part in former:
            assert any(part in text for text in behind.get(name, [])) == log, (name, part)


def test_a_text_of_the_table_is_written_once():
    """T3: a text in two places is one constant."""
    texts = [text for tree in window_sources().values() for text in words_in(tree)[1]]
    for name, now in vars(Say).items():
        if name.isupper():
            assert texts.count(now) == 1, (name, now)
            if len(now) > 20:  # a shorter one can be a part of a text that is not of the table
                assert sum(now in text for text in texts) == 1, (name, now)


def test_a_short_text_and_its_whole_one(opened):
    """T2: the whole text is in the Log when the short one is taken, once as long as it stays."""
    model, api, _ = opened
    del api.logged[:]
    model.message1 = short("Requires: this", "it needs this, because of that")
    model.message1 = short("Requires: this", "it needs this, because of that")
    assert model.message1 == "Requires: this" and api.logged == ["it needs this, because of that"]
    model.message1 = ""
    model.status = short("Requires: this", "it needs this, because of that")  # it is said again
    model.message2 = "a plain line"
    assert api.logged == ["it needs this, because of that"] * 2
    error = ValueError(short("Short", "the whole reason"))
    assert reason(error) == "Short" and whole(reason(error)) == "the whole reason"
    line = said("Not run: %s.", error)
    assert isinstance(line, Short) and (line, line.full) == ("Short", "Not run: the whole reason.")
    assert said("Not run: %s.", ValueError("no room.")) == "Not run: no room."
    both = joined("one", "", line)
    assert (both, both.full) == ("one\nShort", "one\nNot run: the whole reason.")
    assert not isinstance(joined("one", "two"), Short)
    api.log = None  # a viewer without a Log
    model.status = short("Short", "another whole reason")
    assert model.status == "Short"


@pytest.mark.parametrize("found, needed, text", [
    (0.7234, 0.8, "Overlap: 0.72, needed: 0.80"), (0.7999, 0.8, "Overlap: 0.7999, needed: 0.8000"),
    (0.912, 0.934, "Overlap: 0.91, needed: 0.93")])
def test_an_overlap_that_is_too_low_never_looks_enough(found, needed, text):
    assert window_model._overlap_text(found, needed, "") == text


def test_an_alignment_that_is_not_taken_says_the_two_numbers(opened, monkeypatch):
    from brkraw_fmri import resample

    model, api, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    monkeypatch.setattr(resample, "mask_affine", lambda *_args, **_more: SimpleNamespace(
        matrix=np.eye(4), dice_before=0.95, dice_after=0.9, reasons=[]))
    model.auto_scan()
    model.wait()
    assert "Overlap: 0.90, needed: 0.95" in model.message1
    (line,) = [text for text in api.logged if "was not taken" in text]
    for words in ("Its overlap is 0.900, at the start it was 0.950.", "at least 0.8",
                  "The earlier position stays."):
        assert words in line


# -- the lines of the locks in the Log ---------------------------------------------

def held_before(folder, model, how, given):
    """What another window left in ``folder``, then damaged; returns its steps while it is open."""
    if how == "folder":
        folder.write_text("a file, no folder")
        return None
    if how == "disk":
        return None
    held = window_lock.Steps(folder, "window")
    key = held.add(model._loaded.steps._sessions[model.key].identity)
    assert key == model.key
    if how == "window":
        return held
    if how == "given":
        given.write_text("one")
        assert held.choose(key, "scan", "mode", "task", given=given) == ""
    assert held.lock(key, "scan") == ""
    if how in ("scan", "given"):
        held.close()
        if how == "given":
            given.write_text("two")
        else:
            (folder / ("session-%s.json" % key)).write_text("{not json")
        return None
    run_slot(held, key, "mask")
    assert held.choose(key, "atlas", "atlas", None) == "" and held.lock(key, "atlas") == ""
    assert held.lock(key, "align") == ""
    mask = folder / held.get(key, "mask")["files"][0]["path"]
    held.close()
    if how == "study":
        (folder / "study-window.json").write_text("{not json")
    elif how == "between":  # a kill between the writes of the two manifests
        (folder / "study-window.json").unlink()
    elif how == "file":
        mask.unlink()
    return None


@pytest.mark.parametrize("how, words", [
    ("window", "This study is open in another window: here it can only be looked at."),
    ("folder", "The work cannot be remembered: "),
    ("study", "The mask and atlas of this study start empty: "),
    ("scan", "EPI task starts empty: "),
    ("between", "the alignment is open again, the mask or atlas of the study changed."),
    ("file", "1a  Anatomy and mask is open again: "),
    ("given", "Scan & events is open again: "),
    ("disk", "The work could not be remembered: ")])
def test_every_line_of_the_locks_is_in_the_log_once(opened, tmp_path, monkeypatch, how, words):
    """T2, K5: the whole text, at the moment it arises, and not again at a later refresh."""
    first, former, _ = opened
    folder = tmp_path / "locks"
    other = held_before(folder, first, how, tmp_path / "events.tsv")
    api = StepsAPI(former.path)
    model = FmriModel(FakeApp(api))
    monkeypatch.setattr(window_model, "Steps",
                        lambda _folder, study: window_lock.Steps(folder, study))
    try:
        model.attach()
        model.wait()
        held = model._loaded.steps
        assert held.cache_dir == folder and model.key == first.key

        def check():
            assert sum(words in whole(line) for line in held.lines) == 1, held.lines
            for line in held.lines:
                assert api.logged.count(whole(line)) == 1, (line, api.logged)

        if how == "disk":
            assert held.lines == []

            def full(_fd):
                raise OSError(28, "No space left on device")

            monkeypatch.setattr(os, "fsync", full)
            assert model.continue_step("scan") == ""
            check()
            assert model.pass_over() == ""  # it is written again, and fails again
        check()
        for _ in range(2):
            api.events.emit("viewer_ready")
            model.changed()
            model.wait()
            check()
    finally:
        model.close()
        for one in (model._loaded and model._loaded.steps, other):
            if one:
                one.close()


def test_the_locks_have_one_way_to_say_a_line():
    """K5: nothing gets into ``Steps.lines`` past the one place that tells the Log."""
    import ast

    tree = window_sources()["window_lock.py"]
    into = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute) and node.value.attr == "lines"]
    assert [node.attr for node in into] == ["append"]


# -- the brain mask corrected in the viewer: the cases of mask-edit-reqs.md --------------

EDIT = window_model.EDIT_LAYER


def edit_layer(api):
    (layer,) = api.layers.named(EDIT)
    return layer


def paint(api, add=10, remove=4):
    """Paint as the Segment tool does, in the array of the layer; returns its voxels > 0."""
    data = edit_layer(api)["data"]
    empty, full = np.argwhere(data == 0)[:add], np.argwhere(data == 1)[:remove]
    data[tuple(empty.T)] = 2  # any label counts
    data[tuple(full.T)] = 0
    return data > 0


def edited(model, api, add=10, remove=4):
    model.edit_mask()
    assert model.mask_edit, model.message1
    painted = paint(api, add, remove)
    assert model.use_mask(), model.message1
    return painted


def edit_record(model):
    return {k: model._loaded.master.niseg.get(k)
            for k in ("edited", "voxels_added", "voxels_removed")}


def test_edit_1_the_painted_voxels_are_the_mask(opened):
    model, api, _ = opened
    model.set_anatomy("scan:5:1")
    with_mask(model)
    first = model._loaded.master
    assert api.layers.named("Brain mask")
    model.edit_mask()
    layer = edit_layer(api)
    assert layer["editable"] and layer["kind"] == "label" and api.derived_name == "Anatomy"
    assert np.array_equal(layer["data"], first.mask) and np.allclose(layer["affine"], first.affine)
    assert not api.layers.named("Brain mask") and model._loaded.master is first
    painted = paint(api)
    assert model.hand is not None and api.derived_name == "Anatomy" and api.layers.named(EDIT)
    assert model._loaded.steps.running
    assert model.use_mask()
    master = model._loaded.master
    assert np.array_equal(master.mask, painted) and master.mask.dtype == bool
    assert np.array_equal(master.affine, first.affine) and master.anat == first.anat
    assert master.id != first.id == steps_id(first.mask, first.affine)
    assert master.id == steps_id(painted, first.affine)
    assert master.volume == pytest.approx(first.volume * painted.sum() / first.mask.sum())
    assert master.source == "niseg: rat_v1, edited" == model.mask_text()
    assert master.niseg == {"model": "unet/r1", "device": "cpu", "edited": True,
                            "voxels_added": 10, "voxels_removed": 4}
    held = model._loaded.steps.get(model.key, "mask")
    assert held["locked"] and held["result"]["niseg"] == master.niseg
    assert held["result"]["source"] == master.source and held["result"]["id"] == master.id
    assert model._loaded.study.master()["master"] == master.id
    assert model._loaded.steps.open_step(model.key) == "atlas"
    assert model.hand is None and api.derived_name is None and not model._loaded.steps.running
    assert [v["name"] for v in api.layers.items.values()] == ["Brain mask"]


def steps_id(mask, affine):
    from brkraw_fmri import study_mask

    return study_mask.master_id(mask, affine)


@pytest.mark.parametrize("brush", [(10, 4), (0, 0)])
def test_edit_2_and_3_cancel_and_nothing_painted_change_nothing(opened, brush):
    model, api, _ = opened
    aligned(model)
    before, kept = kept_of(model), model._loaded.t2a
    model.edit_mask()
    paint(api, *brush)
    assert kept_of(model) == before and model.edit_painted() == (brush != (0, 0))
    assert model.hand is not None and api.derived_name == "Anatomy" and api.layers.named(EDIT)
    if brush != (0, 0):
        assert model.edit_lost()  # the alignment of the atlas was there to be lost
    if brush == (0, 0):
        assert model.edit_lost() == [] and model.use_mask()
    else:
        model.cancel_edit()
    assert kept_of(model) == before and model._loaded.t2a is kept and model.hand is None
    assert not api.layers.named(EDIT) and api.derived_name is None
    assert sorted(v["name"] for v in api.layers.items.values()) == ["Atlas", "Brain mask"]


def test_edit_4_an_empty_mask_is_not_taken(opened):
    model, api, _ = opened
    aligned(model)
    before = kept_of(model)
    model.edit_mask()
    paint(api)
    assert model.edit_lost()  # painted voxels would take the alignment of the atlas
    edit_layer(api)["data"][:] = 0
    assert model.edit_lost() == [] and not model.use_mask()
    assert "the mask holds no voxel" in model.message1
    assert model.mask_edit and edit_layer(api) and kept_of(model) == before
    edit_layer(api)["data"][3:9, 3:9, 2:5] = 1
    assert model.use_mask() and model._loaded.master.mask.sum() == 6 * 6 * 3


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_edit_5_an_anatomy_on_a_grid_of_its_own(opened, monkeypatch, space):
    """The anatomy has other voxels, another order of its axes and another place than the EPI."""
    model, api, _ = opened
    api.view.space = space
    api.events.emit("viewer_ready")
    real = window_model.read_image
    fine = np.repeat(body(), 2, axis=2).transpose(1, 0, 2)[:, ::-1]  # as stored
    index = np.array([[0.0, -1, 0, SHAPE[0] - 1], [1, 0, 0, 0], [0, 0, 0.5, -0.25], [0, 0, 0, 1]])

    def read(path, sid, rid):
        if sid != 5:
            return real(path, sid, rid)
        return fine, {name: turn @ AFFINE @ index for name, turn in SPACES.items()}

    monkeypatch.setattr(window_model, "read_image", read)
    model.set_anatomy("scan:5:1")
    with_mask(model)
    master = model._loaded.master
    assert master.mask.shape == (SHAPE[0], SHAPE[1], 2 * SHAPE[2]) != SHAPE, model.message1

    def point():
        return (api.layers.get_image(copy=False)[1] @ np.append(api.view.crosshair, 1))[:3]

    # Loading either image recentres the viewer. The edit must follow the world point instead.
    api.events.subscribe("viewer_ready", lambda: setattr(api.view, "crosshair", (0, 0, 0)))
    api.view.crosshair = (5, 9, 2)
    start = point()
    model.edit_mask()
    assert np.allclose(point(), start, atol=0.125)  # half a slice of the anatomy
    layer = edit_layer(api)
    want, grid = window_model._canonical(master.mask, SPACES[space] @ master.affine)
    assert np.array_equal(layer["data"], want) and np.allclose(layer["affine"], grid)
    # voxels found by their place in the world, not by the order of the axes
    where = np.zeros(master.mask.shape, bool)
    where[2:5, 3:7, 4:9] = True
    points = np.argwhere(where) @ master.affine[:3, :3].T + master.affine[:3, 3]
    to = np.linalg.inv(grid) @ SPACES[space]
    voxels = np.rint(points @ to[:3, :3].T + to[:3, 3]).astype(int)
    layer["data"][:] = 0
    layer["data"][tuple(voxels.T)] = 1
    api.view.crosshair = (10, 6, 11)  # follow where the user painted on exit
    end = point()
    assert model.use_mask()
    assert np.allclose(point(), end, atol=0.25)  # half a slice of the scan
    assert np.array_equal(model._loaded.master.mask, where)
    laid = steps.place_mask(where, master.affine, SHAPE, AFFINE).mask
    assert np.array_equal(model._lay(model.key).mask > 0, window_model._regrid(
        laid, AFFINE, *model._grid(model.key)[:2]) > 0)


@pytest.fixture
def fixed_underlay(opened):
    """Changing the underlay, even briefly, is visible to the user."""
    model, api, _ = opened
    with_mask(model)
    ctl = api._ctl = SimpleNamespace(_ul_file=None, _ul_visible=True, selected=None)
    ctl.select_layer = lambda lid: setattr(ctl, "selected", lid)

    def unexpected(*args, **kwargs):
        pytest.fail("Edit mask changed the viewer's underlay")

    api.set_underlay = api.clear_underlay = unexpected
    ctl.set_underlay_file = ctl.on_viewer_layer_visible = unexpected
    return model, api, ctl


@pytest.mark.parametrize("source, visible, end", [
    ("scan", False, "use"), ("file", False, "cancel"), ("scan", True, "discard"),
    ("file", True, "removed"), ("scan", False, "close"), ("file", False, "scan left"),
    ("scan", True, "scan left"), ("file", True, "unchanged")])
def test_edit_leaves_the_underlay_alone(fixed_underlay, tmp_path, source, visible, end):
    model, api, ctl = fixed_underlay
    scan = {"scan_id": 5, "reco_id": 1} if source == "scan" else None
    path = tmp_path / "fine.nii.gz" if source == "file" else None
    api.underlay, ctl._ul_file, ctl._ul_visible = scan, path, visible

    def unchanged():
        assert (api.underlay, ctl._ul_file, ctl._ul_visible) == (scan, path, visible)

    unchanged()
    api.view.crosshair = (4, 5, 6)
    first, before = model._loaded.master, kept_of(model)
    model.edit_mask()
    unchanged()
    assert model.mask_edit and ctl.selected == model.hand["layer"]
    image, affine = api.layers.get_image(copy=False)
    layer = edit_layer(api)
    assert layer["data"].shape == image.shape and np.array_equal(layer["affine"], affine)
    assert api.view.crosshair == (4, 5, 6) and kept_of(model) == before
    api.view.crosshair = (7, 8, 3)
    if end not in ("unchanged", "scan left"):
        painted = paint(api)
    if end in ("use", "unchanged"):
        assert model.use_mask()
    elif end == "cancel":
        model.cancel_edit()
    elif end == "discard":
        api.look_at(15)
        unchanged()
        assert model.edit_question() and not model.answer_edit("stay")
        model.edit_tick()
        unchanged()
        assert ctl.selected == model.hand["layer"]
        assert np.array_equal(edit_layer(api)["data"] > 0, painted)
        assert model.answer_edit("discard")
    elif end == "removed":
        api.layers.remove_overlay(model.hand["layer"])
        model.edit_tick()
    elif end == "close":
        model.close()
    else:
        api.look_at(15)
    unchanged()
    assert not model.mask_edit
    assert api.view.crosshair == (7, 8, 3) and model._loaded.master.anat.startswith("mean:")
    if end == "use":
        assert np.array_equal(model._loaded.master.mask, painted)
    else:
        assert model._loaded.master is first
        if end not in ("scan left", "discard"):  # visiting 15 initializes that scan's fields
            assert kept_of(model) == before


def test_edit_cannot_show_the_anatomy(fixed_underlay, monkeypatch):
    model, api, ctl = fixed_underlay
    api.underlay = {"scan_id": 5, "reco_id": 1}
    ctl._ul_visible = False
    api.view.crosshair = (3, 6, 4)
    before = kept_of(model)

    def fail(*args, **kwargs):
        raise ValueError("cannot show anatomy")

    monkeypatch.setattr(api, "show_derived", fail)
    model.edit_mask()
    assert "cannot show anatomy" in model.message1 and not model.mask_edit
    assert api.underlay == {"scan_id": 5, "reco_id": 1} and not ctl._ul_visible
    assert api.view.crosshair == (3, 6, 4) and kept_of(model) == before


@pytest.mark.parametrize("feature", [True, False])
def test_edit_layer_is_temporary_also_when_shown_again(opened, feature):
    model, api, _ = opened
    with_mask(model)
    if feature:
        api.features = {"layers.add_overlay.keep"}
    dirty = set()
    api._ctl = SimpleNamespace(_layer_dirty=dirty)

    def check_layer():
        layer = edit_layer(api)
        if feature:
            assert layer["keep"] is False
        else:
            assert "keep" not in layer
        lid = model.hand["layer"]
        dirty.add(lid)
        return lid

    model.edit_mask()
    first = check_layer()
    painted = paint(api)
    api.look_at(15)
    assert model.edit_question() and not model.answer_edit("stay")
    model.edit_tick()
    second = check_layer()
    assert first != second and first not in api.layers.items
    assert np.array_equal(edit_layer(api)["data"] > 0, painted)
    model.cancel_edit()
    assert second not in api.layers.items
    # Only the legacy viewer needs the model to discard dirty flags.
    assert dirty == ({first, second} if feature else set())


@pytest.mark.parametrize("earlier", ["same", "mirrored", "empty", "painted", "other grid", "moved",
                                     "refused", "ignored"])
def test_edit_handles_a_layer_from_an_earlier_session(fixed_underlay, earlier):
    model, api, ctl = fixed_underlay
    master = model._loaded.master
    data, affine = master.mask.astype(np.uint8), master.affine.copy()
    if earlier == "empty":
        data[:] = 0
    elif earlier == "painted":
        data[0, 0, 0] = 2
    elif earlier == "other grid":
        affine[0, 3] += 1
    elif earlier == "mirrored":
        data, affine, _ = layer_forms(data, affine)["mirrored"]
    old = api.layers.put(data, affine, EDIT, transform=shift(1) if earlier == "moved" else None)
    api.layers.items[old]["visible"] = True
    ctl._layer_dirty = {old, "other"}
    deletes = []

    def delete(lid):
        deletes.append((lid, ctl._layer_dirty.copy()))
        if earlier == "refused":
            raise ValueError("cannot delete the layer")
        if earlier != "ignored":
            del api.layers.items[lid]

    ctl.on_viewer_layer_delete = delete
    model.edit_mask()
    assert model.mask_edit and ctl.selected == model.hand["layer"] != old
    assert np.array_equal(edit_layer(api)["data"], master.mask)
    if earlier in ("painted", "other grid", "moved"):
        assert not deletes
    else:
        assert deletes == [(old, {"other"})]
    model.cancel_edit()
    name = "Brain mask (earlier edit)"
    lines = [text for text in api.logged if name in text]
    if earlier in ("same", "mirrored", "empty"):
        assert old not in api.layers.items and not lines
        assert ctl._layer_dirty == {"other"}
    else:
        assert ctl._layer_dirty == {old, "other"}
        kept = api.layers.items[old]
        assert kept["name"] == name and kept["visible"] is False
        assert np.array_equal(kept["data"], data) and np.array_equal(kept["affine"], affine)
        assert len(lines) == 1 and "\n" not in lines[0]


def test_edit_6_off_with_its_reason(opened, monkeypatch):
    model, api, _ = opened

    def off(why):
        assert not model.can_change("edit") and model.why_off("edit") == why
        before = kept_of(model)
        model.edit_mask()
        assert model.hand is None and kept_of(model) == before

    model.set_mode("task")
    off("Requires: brain mask")
    model.set_mode("rest")
    off("Requires: brain mask")
    go_on, real = threading.Event(), niseg.predict
    monkeypatch.setattr(niseg, "predict", lambda *a, **k: go_on.wait(30) and real(*a, **k))
    model.make_mask("niseg:unet/r1")
    try:
        off("Requires: end of the running work")
    finally:
        go_on.set()
    model.wait()
    assert model.can_change("edit") and model.why_off("edit") == ""
    go(model, "preprocess")
    assert model.can_change("edit") and model.why_off("edit") == ""
    held = model._loaded.steps
    run, why = held.start(model.key, "preprocess")
    assert run and not why
    off("Requires: end of the running work")
    held.cancel(run)
    held.read_only = True
    off(Say.VIEW_ONLY)
    held.read_only = False
    assert model.reset("mask") == "" and model.pass_over() == ""
    off("Requires: brain mask")


@pytest.mark.parametrize("waiting", [False, True])
def test_edit_a_shared_mask_before_the_other_scan_has_events(opened, monkeypatch, waiting):
    model, api, _ = opened
    if waiting:
        monkeypatch.setattr(window_model, "BRAIN_MM3", {"rat": (1.0, 2.0, "made")})
        model.set_species("rat")
    with_mask(model)
    api.look_at(15)
    model.set_mode("task")
    assert model.requires("scan") == "Requires: events"
    assert not model.step_line("mask_atlas")
    assert model.can_change("edit") and not model.why_off("edit")
    painted = edited(model, api)
    assert np.array_equal(model._loaded.master.mask, painted)
    assert model.can_change("scan") and model.requires("scan") == "Requires: events"


@pytest.mark.parametrize("source", ["file", "layer", "edited"])
def test_edit_a_confirmed_mask_from_other_sources(opened, tmp_path, source):
    model, api, _ = opened
    if source == "file":
        with_mask(model, "file", str(tmp_path / "mask.nii.gz"))
    elif source == "layer":
        with_mask(model, "layer:%s" % two_labels(api)[0])
    else:
        with_mask(model)
        edited(model, api)
    go(model, "preprocess")
    assert model._loaded.steps.status(model.key, "align") == LOCKED
    model.results_open = True
    assert model.set_field("global_signal", True) == ""
    model.preview()
    settle_preview(model)
    preview, line = model.preview_data, model.preview_line
    assert preview is not None
    model.edit_mask()
    assert model.preview_data is preview and model.preview_line == line
    model.cancel_edit()
    assert model.preview_data is preview and model.preview_line == line
    painted = edited(model, api)
    assert model.preview_data is None and not model._loaded.means
    assert np.array_equal(model._loaded.master.mask, painted)


@pytest.mark.parametrize("by_hand", [False, True])
def test_edit_7_the_atlas_is_kept_as_after_another_new_mask(opened, tmp_path, by_hand):
    """The same painted mask by the edit, and from a file after a reset."""
    model, api, _ = opened

    def atlas_part():
        loaded = model._loaded
        held = {slot: loaded.steps.get(model.key, slot) for slot in ("atlas", "t2a", "align")}
        for one in held.values():
            one["id"] = one["time"] = ""
        return (loaded.atlas.id, loaded.t2a, model.atlas_text(), model.atlas_alignment(), held,
                loaded.steps.open_step(model.key), model.open_part)

    def begin():
        aligned(model)
        if by_hand:
            model.by_hand("atlas")
            model.wait()
            api.registration.finish(True, shift(1.0))
        assert model._loaded.t2a is not None

    begin()
    painted = edited(model, api)
    now = atlas_part()
    write_nifti(tmp_path / "painted.nii.gz", painted.astype(np.uint8))
    begin()
    assert model.reset("mask") == ""
    model.make_mask("file", str(tmp_path / "painted.nii.gz"))
    model.wait()
    assert np.array_equal(model._loaded.master.mask, painted)
    assert atlas_part() == now


def test_edit_7_an_atlas_that_waits_goes_with_the_edited_mask(opened, monkeypatch):
    """A mask in doubt is not locked, and the atlas chosen before it waits with it."""
    model, api, _ = opened
    model.set_species("mouse")
    model.choose_atlas(TEMPLATE)
    model.wait()
    with_atlas, held = model._loaded.atlas, model._loaded.steps

    def half(image, affine, **more):  # half a brain: too small for the species
        mask = image > 50
        mask[:12] = False
        return mask, {"model": "unet/r1"}

    monkeypatch.setattr(niseg, "predict", half)
    model.make_mask("niseg:unet/r1")
    model.wait()
    for add in (1, None):  # still in doubt, then the whole brain
        assert held.status(model.key, "mask") == OPEN and held.atlas_waits()
        assert model.continues("mask_atlas") == ("mask", "Confirm")
        model.edit_mask()
        edit_layer(api)["data"][11:13, 11:13, 3:5] = 1
        if add is None:
            edit_layer(api)["data"][:] = body() > 0
        assert model.edit_lost() == [] and model.use_mask() and model._loaded.atlas is with_atlas
    assert held.status(model.key, "mask") == held.status(model.key, "atlas") == LOCKED


def test_edit_8_twice(opened):
    model, api, _ = opened
    with_mask(model)
    second = edited(model, api)
    assert edit_record(model) == {"edited": True, "voxels_added": 10, "voxels_removed": 4}
    model.edit_mask()
    assert np.array_equal(edit_layer(api)["data"] > 0, second)
    third = paint(api, 3, 1)
    assert model.use_mask() and np.array_equal(model._loaded.master.mask, third)
    assert edit_record(model) == {"edited": True, "voxels_added": 3, "voxels_removed": 1}
    assert model.mask_text() == "niseg: rat_v1, edited"


@pytest.mark.parametrize("mode, slot", [("task", "glm"), ("rest", "rest")])
@pytest.mark.parametrize("after_four", [False, True])
def test_edit_after_preprocessing_and_analysis(opened, tmp_path, mode, slot, after_four):
    """Only accepting changed voxels takes the locked results of the shown scan."""
    model, api, _ = opened
    model.set_mode(mode)
    if mode == "task":
        assert set_events_of(model, "1") == ""
    aligned(model)
    go(model, "preprocess")
    assert model.set_field("motion", False) == ""
    rest_run(model)
    go(model, slot)
    if mode == "task":
        assert model.set_glm_field("correction", "none") == ""
        assert model.set_glm_field("p", "0.2") == ""
    else:
        assert model.set_rest_field("radius", "1") == ""
    if after_four:
        maps_of(model, mode)
    (tmp_path / "study").mkdir()
    assert model.set_output_folder(str(tmp_path / "out")) == ""
    loaded, key = model._loaded, model.key
    assert loaded.steps.status(key, "preprocess") == LOCKED
    assert (loaded.steps.status(key, slot) == LOCKED) == after_four
    model.message1, model.message2, model.message3, model.message4 = "one", "two", "three", "four"

    def choices():
        return (loaded.steps.get(key, "scan"), model.events(), loaded.atlas,
                loaded.steps.get(key, "preprocess")["choices"],
                loaded.steps.get(key, slot)["choices"],
                model.output_folder(), model.output_names(), model.output_also())

    def state():
        return (kept_of(model), run_folders(tmp_path), model.message1, model.message2,
                model.message3, model.message4, model.mask_note, model.preview_line)

    before, keep = state(), choices()
    assert run_folders(tmp_path)
    for end in ("unpainted", "cancel", "discard", "removed"):
        model.edit_mask()
        assert model.mask_edit and state() == before
        if end == "unpainted":
            assert not model.edit_lost() and model.use_mask()
        else:
            paint(api)
            assert model.edit_lost() and state() == before
            if end == "cancel":
                model.cancel_edit()
            elif end == "discard":
                assert model.answer_edit("discard")
            else:
                api.layers.remove_overlay(model.hand["layer"])
                assert not model.edit_lost() and model.use_mask()  # before the next tick
        assert model.hand is None and not loaded.steps.running and state() == before

    model.edit_mask()
    painted = paint(api)
    lost = model.edit_lost()
    assert any(line.startswith("2  Preprocess") for line in lost)
    assert any(line.startswith(window_lock.TITLES[slot]) for line in lost) == after_four
    assert not model.answer_edit("stay") and model.mask_edit
    assert np.array_equal(edit_layer(api)["data"] > 0, painted)
    assert state() == before and model.edit_lost() == lost
    assert model.answer_edit("use")
    assert np.array_equal(loaded.master.mask, painted) and choices() == keep
    assert not model.can_show() and model.four_result() is None and not run_folders(tmp_path)
    assert loaded.steps.open_step(key) == "atlas" and loaded.t2a is None
    assert not any((model.message1, model.message2, model.message3, model.message4))


@pytest.mark.parametrize("end", ["cancel", "use"])
@pytest.mark.parametrize("begun, holder", [(15, "rest"), (12, "glm")])
def test_edit_9_no_former_result_stays(opened, tmp_path, end, begun, holder):
    """The shared mask can be edited with both connectivity and the GLM locked."""
    model, api, _ = opened
    everything(model, api)
    loaded = model._loaded
    keys = dict(zip((12, 15), loaded.order))
    other_id = 27 - begun
    other = keys[other_id]
    api.look_at(begun)
    model.wait()
    assert model.can_change("edit") and not model.why_off("edit")

    def alive():
        assert other in getattr(loaded, holder) and loaded.steps.holds(other, holder)
        assert other in loaded.results and other in loaded.s2a and len(loaded.quality) == 4
        assert loaded.steps.open_step(other) != "atlas" and run_folders(tmp_path)

    def shown():
        """The other scan in the viewer: its result is the current one."""
        api.look_at(other_id)
        model.wait()
        assert model.key == other and model.can_show() and model.four_result() is not None
        assert (model.glm_result() if holder == "glm" else model.rest_result()) is not None

    alive()
    assert api.layers.named("Atlas")
    model.edit_mask()
    alive()
    former = loaded.master
    painted = paint(api)
    lost = model.edit_lost()
    assert any(line.startswith("%s of %d" % (window_lock.TITLES[holder], other_id))
               for line in lost), lost
    assert any(line.startswith("2  Preprocess of %d" % other_id) for line in lost)
    assert sum(line.startswith("3  Data quality of %d" % other_id) for line in lost) == 2
    for scan_id, slot in ((12, "rest"), (15, "glm")):
        assert loaded.steps.status(keys[scan_id], slot) == LOCKED
        for step in ("align", "preprocess", slot):
            assert "%s of %s: removed" % (window_lock.TITLES[step],
                                          loaded.labels[keys[scan_id]]) in lost
    assert "1c  Atlas to anatomy of the study: removed" in lost
    assert len(lost) == 11  # atlas alignment, three steps and two reports per scan
    shown()  # the edit waits for its answer
    assert model.edit_question() and not model.answer_edit("stay")
    model.edit_tick()
    assert model.key == keys[begun] and model.mask_edit
    alive()
    if end == "cancel":
        model.cancel_edit()
        assert loaded.master is former
        alive()
        shown()
        return
    assert model.use_mask() and np.array_equal(loaded.master.mask, painted)
    assert not (loaded.results or loaded.glm or loaded.rest or loaded.s2a)
    assert not loaded.quality  # judged with the former mask
    assert not loaded.steps.holds(other, holder) and not run_folders(tmp_path)
    for scan_id in (12, 15):
        api.look_at(scan_id)
        model.wait()
        assert loaded.steps.open_step(model.key) == "atlas" and not model.can_show()
        assert model.four_result() is None and not api.layers.named("Atlas")
        assert model.glm_result() is None and model.rest_result() is None


def test_edit_names_kept_glm_curves_of_another_scan(opened):
    model, api, _ = opened
    everything(model, api)
    loaded, task = model._loaded, model.key  # scan 15
    assert model.set_glm_view("curves", "region") == ""
    for region in ("1", "2"):
        assert model.set_glm_view("region", region) == ""
        model.make_glm_curves()
        model.wait()
        model.keep_curves(True)
    places = loaded.glm[task].places
    assert [one.place for one in places] == ["cortex", "thalamus"]

    api.look_at(12)
    model.wait()
    assert model.key != task
    model.edit_mask()
    painted = paint(api)
    lost = model.edit_lost()
    assert [line for line in lost if "curves" in line] == [
        "4  Kept GLM curves of %s, cortex: removed" % loaded.labels[task],
        "4  Kept GLM curves of %s, thalamus: removed" % loaded.labels[task]]
    assert not model.answer_edit("stay") and model.edit_lost() == lost
    assert loaded.glm[task].places is places
    assert np.array_equal(edit_layer(api)["data"] > 0, painted)
    assert model.answer_edit("use") and task not in loaded.glm
    assert np.array_equal(loaded.master.mask, painted)


@pytest.mark.parametrize("by", ["window", "viewer"])
def test_edit_11_another_scan_asks_first(opened, by):
    model, api, _ = opened
    with_mask(model)
    first, other = model._loaded.master, model._loaded.order[1]
    key = model.key

    def leave():
        if by == "window":
            model.choose(other)
            assert model.key == key  # not before the answer
        else:
            api.look_at(15)
            assert model.key == other

    model.edit_mask()
    leave_free = model.hand
    if by == "viewer":  # nothing painted: as the alignment by hand
        api.look_at(15)
        assert leave_free is not None and model.hand is None and not model.edit_question()
        api.look_at(12)
        model.edit_mask()
    painted = paint(api)
    leave()
    assert model.edit_question() and model.mask_edit and model._loaded.master is first
    assert not model.answer_edit("stay") and not model.edit_question()
    model.edit_tick()
    assert model.key == key and model.mask_edit and api.derived_name == "Anatomy"
    assert np.array_equal(edit_layer(api)["data"] > 0, painted)
    leave()
    assert model.hand is not None and api.layers.named(EDIT)
    assert model.answer_edit("discard") and model._loaded.master is first and model.hand is None
    assert model.key == other and not api.layers.named(EDIT)
    model.choose(key)
    model.edit_mask()
    painted = paint(api)
    leave()
    assert api.layers.named(EDIT)
    assert model.answer_edit("use") and model.key == other and not api.layers.named(EDIT)
    assert np.array_equal(model._loaded.master.mask, painted)


@pytest.mark.parametrize("answer", ["use", "discard", "stay"])
def test_edit_11_another_study_drops_the_layer_but_not_the_voxels(opened, tmp_path, answer):
    model, api, _ = opened
    with_mask(model)
    study, first, path = model._loaded, model._loaded.master, api.path
    model.edit_mask()
    painted = paint(api)
    model.edit_tick()
    if answer == "stay":
        model.edit_painted()
    keep = api.layers.items.pop(model.hand["layer"])  # the viewer drops the layers of a study
    model.hand["view"] = keep["data"]  # it gives a view, not a copy as this one
    api.shown = api.derived_name = None
    api.open_study(str(tmp_path / "other"), 12)
    model.wait()
    assert model._loaded is not study and model.edit_question()
    if answer == "stay":
        assert not model.answer_edit("stay")
        assert "again to go on with the mask" in model.status  # this viewer opens no study
        assert model.mask_edit and not model.can_change("scan")  # nor is this study free
        assert model.why_off("scan") == "Requires: end of the running work"
        api.open_study(path, 12)
        model.wait()
        model.edit_tick()
        assert np.array_equal(edit_layer(api)["data"] > 0, painted)
        assert model.use_mask() and model.message1 == ""
    else:
        assert model.hand is not None and study.steps.running
        assert model.answer_edit(answer) and model.hand is None and not study.steps.running
    assert (study.master is first) == (answer == "discard")
    if answer != "discard":
        assert np.array_equal(study.master.mask, painted)


def test_edit_12_the_layer_was_removed_by_the_user(opened):
    model, api, _ = opened
    aligned(model)
    before = kept_of(model)
    model.edit_mask()
    paint(api)
    assert api.derived_name == "Anatomy" and model._loaded.steps.running
    api.layers.remove_overlay(model.hand["layer"])
    model.edit_tick()
    assert model.hand is None and model.status == "Edit canceled: the layer was removed"
    assert kept_of(model) == before and api.derived_name is None
    assert not model._loaded.steps.running and api.layers.named("Brain mask")


#: a call that has to wait says one of the two lines that begin so
WAITS = "Wait for the running "


def changes(key):
    """(method, arguments) of everything that changes a step or starts its work, for ``key``."""
    out = []
    for calls in GATED.values():
        for name, *args in calls:
            args = [key if a is None and name != "set_motion_file" else a for a in args]
            out.append((name, args + [key] * (name == "set_mode")))
    out += [("run_qc", []), ("save_output", [])]
    out += [("continue_step", [step]) for step in STEPS]
    return out + [("reset", [step]) for step in tuple(STEPS[::-1]) + ("position",)] + [
        ("reset", ["align", True])]


def answer_of(model, name, args):
    """What a call says at once: what it returns and the lines of the steps."""
    model.message1 = model.message2 = model.message3 = model.message4 = model.status = ""
    out = getattr(model, name)(*args)
    return " ".join([str(out or ""), model.message1, model.message2, model.message3,
                     model.message4, model.status]).strip()


def gates(model):
    """(can be changed, why not) of every slot of every scan."""
    return {(key, slot): (model.can_change(slot, key), model.why_off(slot, key))
            for key in model._loaded.order for slot in GATED}


def all_wait(model):
    """Nothing of any scan can be changed, by the fields or by a call."""
    before, held = kept_of(model), model.hand
    modes = [model._session_of(k).mode for k in model._loaded.order]
    assert all(not free and why for free, why in gates(model).values())
    for key in model._loaded.order:
        for name, args in changes(key):
            assert answer_of(model, name, args), (name, args)
            assert not model.busy and model.hand is held, (name, args)
            assert kept_of(model) == before, (name, args)
            assert [model._session_of(k).mode for k in model._loaded.order] == modes, (name, args)


def none_waits(model):
    """The same calls once more: whatever a step says now, none waits for an edit."""
    assert not any("running work" in why or WAITS in why for _, why in gates(model).values())
    for key in list(model._loaded.order):
        model.choose(key)
        model.wait()
        assert model.key == key
        for name, args in changes(key):
            assert WAITS not in answer_of(model, name, args), (name, args)
            model.wait()
            model._cancel_hand()  # an alignment by hand or an edit that began


@pytest.mark.parametrize("end", ["cancel", "use"])
def test_everything_else_waits_during_the_edit(opened, end):
    """Of the scan of the edit and of another one that is not locked; and it is free again."""
    model, api, _ = opened
    aligned(model)
    key, other = model._loaded.order
    before = gates(model)
    assert before[other, "scan"] == (True, "") and model.key == key
    model.edit_mask()
    all_wait(model)
    assert gates(model)[other, "scan"] == (False, "Requires: end of the running work")
    model.set_mode("task", other)
    assert model.status.startswith(WAITS) and model._session_of(other).mode == "rest"
    assert model.requires("mask_atlas").startswith("Requires: ")
    assert api.layers.named(EDIT)  # a layer of the viewer, yet no choice of a mask
    assert EDIT not in " ".join(text for _, text in model.mask_options())
    painted = paint(api)
    api.look_at(15)  # the other scan is shown, and the edit waits for its answer
    model.wait()
    assert model.key == other and model.edit_question()
    all_wait(model)
    assert not model.answer_edit("stay")
    model.edit_tick()
    assert model.key == key and np.array_equal(edit_layer(api)["data"] > 0, painted)
    if end == "cancel":
        model.cancel_edit()
        assert gates(model) == before
    else:
        assert model.use_mask() and np.array_equal(model._loaded.master.mask, painted)
        assert model.can_change("scan", other)
    model.set_mode("task", other)
    assert model._session_of(other).mode == "task"
    none_waits(model)


def test_the_results_of_another_scan_wait_too(opened):
    """Scan 12 has every result and is shown while the edit of scan 15 waits for its answer."""
    model, api, _ = opened
    everything(model, api)
    api.look_at(15)
    model.wait()
    assert model.reset("align") == ""
    model.edit_mask()
    paint(api)
    api.look_at(12)
    model.wait()
    assert model.edit_question() and model.can_show()
    all_wait(model)
    assert model.reset("preprocess").startswith(WAITS) and model.can_show()
    assert model.answer_edit("discard") and model.can_show()
    assert model.reset("preprocess") == "" and not model.can_show()


def test_an_edit_and_another_position(lying):
    model, api, _ = lying()
    with_mask(model)
    first = model._loaded.master
    model.edit_mask()
    assert model.hand is not None and api.layers.named(EDIT)
    api.position(TRUE)  # nothing is painted: as "Cancel"
    model.position_tick()
    assert model.hand is None and not api.layers.named(EDIT)
    assert not model.can_change("edit") and model.why_off("edit") == model.position_refusal()
    api.header()
    model.position_tick()
    model.edit_mask()
    painted = paint(api)
    api.position(TRUE)
    model.position_tick()
    assert model.edit_question()
    assert not model.answer_edit("use") and model._loaded.master is first  # of other axes
    model.edit_tick()
    assert model.mask_edit
    api.header()
    model.position_tick()
    model.edit_tick()
    assert np.array_equal(edit_layer(api)["data"] > 0, painted)
    assert model.use_mask() and np.array_equal(model._loaded.master.mask, painted)


# -- the choices of the earlier tab in steps 1 and 2 (A1 to A4) ----------------


def two_labels(api):
    """A label layer on the scan: the brain, 1 where x is low and 2 elsewhere."""
    data, affine = api.turned(body())
    data = np.where(np.asarray(data) > 50, 2, 0).astype(np.int32)
    low = data[: data.shape[0] // 2]
    low[low == 2] = 1
    return api.layers.put(data, affine, "drawn", names={2: "cortex"}), data


def test_one_label_of_the_mask_layer(opened):
    model, api, _ = opened
    lid, data = two_labels(api)
    go(model, "mask")
    assert (model.mask_label_off(), model.mask_label_text()) == ("", "every voxel above 0")
    assert ("label:2:%s" % lid, "drawn: 2 cortex") in model.mask_label_options()
    done(model, model.make_mask, "layer:%s" % lid)
    every = model._loaded.master
    assert every.mask.sum() == (data > 0).sum() and every.label == {}
    assert dict(model._choice_facts(model.key))["Mask label"] == "every voxel above 0"
    go(model, "mask")
    done(model, model.make_mask, "label:2:%s" % lid)
    master = model._loaded.master
    assert master.mask.sum() == (data == 2).sum() < every.mask.sum()
    assert master.label == {"number": 2, "name": "cortex", "layer": "drawn"}
    assert model.mask_label_text() == "2 cortex" and master.id != every.id
    assert model._loaded.steps.get(model.key, "mask")["result"]["label"] == master.label
    assert dict(model._choice_facts(model.key))["Mask label"] == "2 cortex, layer drawn"


def test_step_one_names_another_grid_of_the_underlay(opened):
    model, api, _ = opened
    assert model.underlay_line() == ""  # a viewer without get_underlay
    found = [None]
    api.get_underlay = lambda: found[0]
    assert model.underlay_line() == ""
    shape, affine = model._view_grid(model.key)
    for number, (grid, expected) in enumerate((
            ((np.zeros(shape), affine), ""),
            ((np.zeros((8, 8, 4)), np.diag([2.0, 2.0, 3.0, 1.0])), "8x8x4 @ 2x2x3 mm"))):
        found[0], api.underlay = grid, {"scan_id": number, "reco_id": 1}
        line = model.underlay_line()
        assert (expected in line and niseg.grid_text(shape, affine) in line) if expected \
            else line == ""


def test_the_model_and_the_device_of_the_settings(opened, monkeypatch):
    model, api, _ = opened
    monkeypatch.setattr(window_model, "_niseg_settings",
                        lambda: {"model": "rat_v1", "device": "gpu"})
    monkeypatch.setattr(niseg, "device_problem",
                        lambda device: "gpu unavailable: no device" if device == "gpu" else "")
    model.sources = None
    model.load_sources()
    model.wait()
    go(model, "mask")
    assert model.mask_preset() == ("niseg:unet/r1", "niseg: rat_v1")
    assert model.niseg_device() == ("gpu", "gpu unavailable: no device")
    ran = []
    monkeypatch.setattr(niseg, "predict", lambda image, affine, **more: ran.append(more) or (
        predict(image, affine, **more)))
    model.make_mask("niseg:unet/r1")
    model.wait()
    assert not ran and model._loaded.master is None
    assert "gpu unavailable" in model.mask_line()
    assert dict(model._choice_facts(model.key))["niseg for the mask"] == (
        "not used (chosen: gpu; model of the settings: rat_v1)")
    model.set_niseg_device("tpu")
    assert "cpu or gpu" in model.message1
    model.set_niseg_device("cpu")
    assert model.niseg_device() == ("cpu", "")
    done(model, model.make_mask, "niseg:unet/r1")
    assert ran[0]["device"] == "cpu" and ran[0]["model"] == "unet/r1"
    assert model.mask_preset() == ("", "")
    assert dict(model._choice_facts(model.key))["niseg for the mask"] == (
        "on the cpu, model unet/r1 (chosen: cpu; model of the settings: rat_v1)")


@pytest.mark.parametrize("source", ["niseg", "layer"])
def test_another_device_and_a_mask_that_waits_for_a_look(opened, monkeypatch, source):
    """G5: a mask of niseg is to be made again, one of a layer stays."""
    model, api, _ = opened
    monkeypatch.setattr(window_model, "BRAIN_MM3", {"rat": (1.0, 2.0, "made")})
    go(model, "mask")
    model.set_species("rat")
    source = "layer:%s" % two_labels(api)[0] if source == "layer" else "niseg:unet/r1"
    done(model, model.make_mask, source)
    held, niseg_made = model._loaded.steps, source.startswith("niseg")
    assert model._loaded.master is not None and held.status(model.key, "mask") != LOCKED
    model.set_niseg_device("gpu")
    assert (model._loaded.master is None) == niseg_made == (not held.holds(model.key, "mask"))
    if niseg_made:  # the same change counts again for a new mask
        model.set_niseg_device("cpu")
        done(model, model.make_mask, source)
        model.set_niseg_device("gpu")
        assert model._loaded.master is None


def test_another_device_leaves_a_mask_edited_by_hand(opened, monkeypatch):
    model, api, _ = opened
    monkeypatch.setattr(window_model, "BRAIN_MM3", {"rat": (1.0, 2.0, "made")})
    go(model, "mask")
    model.set_species("rat")
    done(model, model.make_mask, "niseg:unet/r1")
    edited(model, api)
    held, master = model._loaded.steps, model._loaded.master
    voxels, status = master.mask.copy(), held.status(model.key, "mask")
    model.set_niseg_device("gpu")
    assert model._loaded.master is master and (master.mask == voxels).all()
    assert held.status(model.key, "mask") == status and held.holds(model.key, "mask")
    assert model.device_made() == "niseg: brain mask on the cpu, edited."
    assert dict(model._choice_facts(model.key))["niseg for the mask"].startswith(
        "on the cpu, edited, model unet/r1 (chosen: gpu;")


def test_another_device_leaves_the_brain_of_the_scan(opened):
    model, _, _ = opened
    go(model, "mask")
    model.set_anatomy("scan:5:1")
    with_mask(model)
    go(model, "align")
    model.auto_scan()
    model.wait()
    held, master = model._loaded.steps, model._loaded.master
    assert held.get(model.key, "align")["result"]["niseg"]["device"] == "cpu", model.message1
    assert "brain of the scan for its alignment: on the cpu" in dict(
        model._choice_facts(model.key))["niseg for the mask"]
    model.set_niseg_device("gpu")
    assert not held.holds(model.key, "align") and model.key not in model._loaded.brains
    assert model._loaded.master is master  # its step is locked
    assert model.device_made() == "niseg: brain mask on the cpu."


@pytest.mark.parametrize("method", ["grand-mean", "percent", "zscore"])
def test_normalize_of_a_task_leaves_the_series_of_the_glm(opened, method):
    from brkraw_fmri import steps
    from brkraw_fmri.window_model_analysis import read_preprocessed
    from brkraw_fmri.window_model_rest import shown_series

    model, api, _ = opened
    model.set_mode("task")
    assert set_events_of(model, "1") == ""
    with_mask(model)
    go(model, "preprocess")
    assert model.fields()["normalize"] == "none"
    assert "normalize" not in model.settings_mapping()
    done(model, model.run_preprocess)
    file = model.session.step("preprocess")["files"][0]
    plain = read_preprocessed(file)[0].series.copy()
    assert shown_series(file) is None
    assert dict(model._choice_facts(model.key))["Normalize"] == "none"
    go(model, "preprocess")  # open again
    assert model.set_field("normalize", method) == ""
    assert model.session.state("preprocess") == "not done"  # it is run again
    done(model, model.run_preprocess)
    file = model.session.step("preprocess")["files"][0]
    np.testing.assert_array_equal(read_preprocessed(file)[0].series, plain)
    keep = model._loaded.results[model.key]["censor"]
    shown, plain = shown_series(file), plain.astype(np.float32)
    if method == "grand-mean":  # one factor for the whole series
        bright = plain > plain.max() / 2
        factor = np.median(shown[bright] / plain[bright])
        np.testing.assert_allclose(shown[bright], factor * plain[bright], rtol=0.01)
    else:  # both sides went through int16 files
        expected = steps.normalize(plain, method, keep=keep)
        bright = plain.mean(axis=3) > plain.max() / 2  # elsewhere the int16 step is too coarse
        np.testing.assert_allclose(shown[bright], expected[bright],
                                   atol=0.02 * np.abs(expected[bright]).max())
    assert not np.allclose(shown_series(file), plain)
    model.show_result()
    assert api.derived_name == "Preprocessed"
    assert np.allclose(np.sort(api.shown[0], axis=None),
                       np.sort(shown_series(file), axis=None), rtol=1e-2, atol=0.05)
    assert "the GLM reads" in dict(model._choice_facts(model.key))["Normalize"]


def test_normalize_is_the_last_step_of_a_resting_scan(opened):
    model, _api, _ = opened
    with_mask(model)
    model.set_mode("rest")
    go(model, "preprocess")
    assert model.set_field("normalize", "percent") == ""
    done(model, model.run_preprocess)
    series, meta = record_of(model)
    assert meta["record"]["normalize"]["order"][-1] == "normalize"
    assert abs(float(np.nanmean(series))) < 1.0  # percent change around 0
    assert dict(model._choice_facts(model.key))["Normalize"].endswith("last step")


def test_open_saved_restores_the_label_of_a_locked_mask_of_the_same_voxels(opened, tmp_path):
    """Saved with one label, opened while the mask of the same voxels is of "every voxel"."""
    model, api, _ = opened
    (tmp_path / "study").mkdir()  # the save is written beside a study that is there
    data, affine = api.turned(body())
    data = np.where(np.asarray(data) > 50, 2, 0).astype(np.int32)
    lid = api.layers.put(data, affine, "drawn", names={2: "cortex"})

    def save(folder):
        assert model.set_output_folder(str(folder)) == ""
        model.save_output()
        model.wait(120)
        (path,) = folder.rglob("*_provenance.json")
        return path.read_text()

    go(model, "mask")
    done(model, model.make_mask, "label:2:%s" % lid)
    model._loaded.niseg_device = "cpu"
    first = save(tmp_path / "one")
    go(model, "mask")
    done(model, model.make_mask, "layer:%s" % lid)
    every = model._loaded.master
    assert model.mask_label_text() == "every voxel above 0"
    assert model.reset("scan") == ""  # Open saved needs it open; the mask stays locked
    assert model.set_output_folder(str(tmp_path / "one")) == ""
    model.open_output()
    model.wait(120)
    assert model.output_line().startswith("Opened"), (model.output_line(), api.logged)
    assert model._loaded.master is every and model.mask_label_text() == "2 cortex"
    assert model._loaded.niseg_device == "cpu"
    second = save(tmp_path / "two")
    for text in (first, second):
        assert '"cortex"' in text
    assert dict(model._choice_facts(model.key))["Mask label"] == "2 cortex, layer drawn"


def as_the_viewer_derives(api):
    """``api`` shows and closes a derived image with the events of brkraw-viewer, in its order:
    viewer_invalidated while the former image is still returned by get_image, the layers gone,
    then viewer_ready and derived_shown, or (closing) derived_closed only."""
    def cleared():
        api.events.emit("viewer_invalidated")
        api.layers.items.clear()
        api.layers.added.clear()

    def show_derived(data, affine, *, name, tr=None):
        cleared()
        api.shown = window_model._canonical(data, affine)
        api.derived_name, api.derived_tr = name, tr
        api.events.emit("viewer_ready")
        api.events.emit("derived_shown", name=name)

    def close_derived():
        name = api.derived_name
        if name is None:
            return
        api.derived_name = None
        cleared()
        api.shown = None
        api.events.emit("derived_closed", name=name)

    api.show_derived, api.close_derived = show_derived, close_derived


def on_the_scan(api):
    return [layer["name"] for layer in api.layers.items.values()]


def test_the_anatomy_of_the_edit_closes_and_the_mask_is_drawn_once(opened):
    model, api, _ = opened
    as_the_viewer_derives(api)
    model.set_anatomy("scan:5:1")
    with_mask(model)
    before = on_the_scan(api)
    assert before == ["Brain mask"]
    model.edit_mask()
    assert api.derived_name == "Anatomy" and "Brain mask" not in on_the_scan(api)
    model.cancel_edit()
    assert api.derived_name is None and on_the_scan(api) == before


# -- the place of the preview: the crosshair, the whole brain or a region of the atlas ------------

def preview_of(model, name):
    """Choose a place by its name and make the preview."""
    values = {text: value for value, text in model.preview_places()[0]}
    model.set_preview_place(values[name])
    model.preview()
    settle_preview(model)


def place_names(model):
    return [text for _value, text in model.preview_places()[0]]


def test_the_preview_of_the_whole_brain_and_of_a_region(opened, monkeypatch):
    from brkraw_fmri import preprocess

    model, api, _ = opened
    aligned(model)
    go(model, "preprocess")
    assert model.set_field("smooth_mm", "0") == ""
    model.results_open = True
    assert place_names(model) == ["the crosshair", "whole brain", "cortex", "thalamus", "nowhere"]
    assert model.preview_places()[1] == "" and model.preview_place() == "crosshair"
    model.preview()
    settle_preview(model)
    assert model.preview_data["at"] == (12, 12, 4)
    calls, real = [], preprocess.mask_mean
    monkeypatch.setattr(preprocess, "mask_mean", lambda *a: calls.append(1) or real(*a))
    reads = len(api.series_threads)
    laid = model._lay(model.key)
    brain = np.asarray(laid.mask) > 0
    data = series()[..., model.settings_mapping()["leave_out"]:]
    for name, mask in (("whole brain", brain),
                       ("cortex", (np.asarray(laid.atlas.labels) == 1) & brain),
                       ("thalamus", (np.asarray(laid.atlas.labels) == 2) & brain)):
        preview_of(model, name)
        curves = model.preview_data
        assert curves is not None, model.preview_line
        np.testing.assert_allclose(curves["before"], data[mask].mean(axis=0), rtol=1e-5)
        named = "%s, %d voxels" % (name, mask.sum())
        assert curves["name"] == named and model.results_title().endswith(named)
    assert len(calls) == 3 and len(api.series_threads) == reads
    preview_of(model, "whole brain")
    assert len(calls) == 3  # a mean once per place
    # only the crosshair follows the crosshair
    curves = model.preview_data
    api.view.crosshair = (10, 12, 4)
    api.events.emit("crosshair_changed")
    model._preview_time = 0.0
    model.preview_tick()
    assert model.preview_data is curves
    # a field makes it anew, and the choice alone does while it is open
    assert model.set_field("smooth_mm", "1") == ""
    settle_preview(model)
    assert not np.allclose(model.preview_data["before"], curves["before"])
    model.set_preview_place("crosshair")
    settle_preview(model)
    assert model.preview_data["at"] == (10, 12, 4)
    preview_of(model, "nowhere")
    assert model.preview_data is None
    assert model.preview_line == "No preview: nowhere has no voxel on this scan"
    assert model.session.state("preprocess") == "not done"


def test_the_places_that_are_missing_are_not_offered(opened):
    model, _, _ = opened
    go(model, "preprocess")
    model.results_open = True
    assert place_names(model) == ["the crosshair"]
    missing = model.preview_places()[1]
    assert "brain mask (step 1)" in missing and "atlas aligned with the scan" in missing
    model.set_preview_place("brain")
    model.preview()
    settle_preview(model)
    assert model.preview_data["at"] == (12, 12, 4)
    with_mask(model)
    go(model, "preprocess")
    assert place_names(model) == ["the crosshair", "whole brain"]
    assert "brain mask" not in model.preview_places()[1]
    assert "atlas aligned with the scan" in model.preview_places()[1]


def test_the_place_is_kept_for_the_scan(opened):
    model, _, _ = opened
    with_mask(model)
    go(model, "preprocess")
    model.results_open = True
    first, second = model.key, model.scans()[1][0]
    preview_of(model, "whole brain")
    assert model.preview_data["at"] is None
    model.choose(second)
    model.wait()
    assert model.preview_data is None and model.preview_place() == "crosshair"
    model.choose(first)
    model.wait()
    assert model.preview_place() == "brain"


def test_the_whole_brain_without_its_global_signal_is_flat(opened):
    model, _, _ = opened
    with_mask(model)
    go(model, "preprocess")
    model.results_open = True
    preview_of(model, "whole brain")
    assert "flat" not in model.preview_line
    assert model.set_field("global_signal", True) == ""
    settle_preview(model)
    curves = model.preview_data
    assert "the whole brain is flat after cleaning" in model.preview_line
    assert np.ptp(curves["after"]) < 1e-3 * np.ptp(curves["before"])
    model.set_preview_place("crosshair")
    settle_preview(model)
    assert "flat" not in model.preview_line


def no_curve_stays(model):
    """Step 1 was reset: the preview is closed and nothing brings the former curve back."""
    model._preview_time = 0.0
    model.preview_tick()
    model.wait()
    assert model.preview_data is None and not model.preview_on
    assert not model.results_title().startswith("Preview")


def assert_the_mean_over(model, mask):
    """The curve of the preview is the numpy mean of the made scan over ``mask``."""
    data = series()[..., model.settings_mapping()["leave_out"]:]
    curves = model.preview_data
    assert curves is not None and curves["at"] is None, model.preview_line
    np.testing.assert_allclose(curves["before"], data[mask].mean(axis=0), rtol=1e-5)
    assert curves["name"].endswith(", %d voxels" % mask.sum())


def test_a_new_mask_under_the_open_preview_of_the_whole_brain(opened, tmp_path):
    model, _, _ = opened
    with_mask(model)
    go(model, "preprocess")
    assert model.set_field("smooth_mm", "0") == ""
    model.results_open = True
    preview_of(model, "whole brain")
    former = np.asarray(model._lay(model.key).mask) > 0
    assert_the_mean_over(model, former)
    go(model, "mask")  # "Reset..." of step 1
    no_curve_stays(model)
    with_mask(model, "file", small_mask(tmp_path))
    no_curve_stays(model)
    go(model, "preprocess")
    no_curve_stays(model)
    assert model.set_field("smooth_mm", "0") == ""
    brain = np.asarray(model._lay(model.key).mask) > 0
    assert not np.array_equal(brain, former)
    model.preview()  # the next press, with the place chosen before
    settle_preview(model)
    assert_the_mean_over(model, brain)


def brain_and_cortex(model):
    """The voxels of the two places on the grid of the scan, as they are laid now."""
    laid = model._lay(model.key)
    brain = np.asarray(laid.mask) > 0
    return brain, (np.asarray(laid.atlas.labels) == 1) & brain


def test_a_new_alignment_under_the_open_preview_of_a_region(opened):
    model, api, _ = opened
    aligned(model)
    go(model, "preprocess")
    assert model.set_field("smooth_mm", "0") == ""
    model.results_open = True
    former_brain, former = brain_and_cortex(model)
    preview_of(model, "whole brain")
    assert_the_mean_over(model, former_brain)
    preview_of(model, "cortex")
    assert_the_mean_over(model, former)
    go(model, "align", shared=True)  # "Reset..." of the atlas on the anatomy
    no_curve_stays(model)
    model.by_hand("atlas")
    model.wait()
    api.registration.finish(True, shift(2.0))
    no_curve_stays(model)
    go(model, "preprocess")
    no_curve_stays(model)
    assert model.set_field("smooth_mm", "0") == ""
    brain, region = brain_and_cortex(model)
    assert region.any() and not np.array_equal(region, former)
    model.preview()  # the next press: the region is still the chosen place
    settle_preview(model)
    assert_the_mean_over(model, region)
    assert model.preview_data["name"].startswith("cortex, ")
    preview_of(model, "whole brain")
    assert_the_mean_over(model, brain)
    assert model.preview_data["name"].startswith("whole brain, ")


def test_a_new_mask_after_the_previews_of_the_whole_brain_and_of_a_region(opened, tmp_path):
    model, _, _ = opened
    aligned(model)
    go(model, "preprocess")
    assert model.set_field("smooth_mm", "0") == ""
    model.results_open = True
    former_brain, former = brain_and_cortex(model)
    preview_of(model, "whole brain")
    assert_the_mean_over(model, former_brain)
    preview_of(model, "cortex")
    assert_the_mean_over(model, former)
    go(model, "mask")  # "Reset..." of step 1
    no_curve_stays(model)
    with_mask(model, "file", small_mask(tmp_path))
    no_curve_stays(model)
    go(model, "align", shared=True)  # the new mask took the alignment of the atlas with it
    model.auto_atlas()
    model.wait()
    no_curve_stays(model)
    go(model, "preprocess")
    no_curve_stays(model)
    assert model.set_field("smooth_mm", "0") == ""
    brain, region = brain_and_cortex(model)
    assert not np.array_equal(brain, former_brain)
    assert region.any() and not np.array_equal(region, former)
    model.preview()  # the next press: the region is still the chosen place
    settle_preview(model)
    assert_the_mean_over(model, region)
    assert model.preview_data["name"].startswith("cortex, ")
    preview_of(model, "whole brain")
    assert_the_mean_over(model, brain)
    assert model.preview_data["name"].startswith("whole brain, ")


def pair_study(monkeypatch, method="EPI", reverse=-1):
    """A reversed EPI in the study listing, without a reader for the normal series."""
    import brkraw
    import nibabel as nib

    loader = FakeLoader(STUDY)
    scaling = {12: (0.5, 2.0), 15: (0.25, -3.0)}

    def convert(scan_id, reco_id):
        image = nib.Nifti1Image(loader.avail[scan_id].get_dataobj(reco_id), AFFINE)
        image.header.set_slope_inter(*scaling[scan_id])
        return image

    loader.convert = convert
    for sid, sign in ((12, 1), (15, reverse)):
        scan = loader.avail[sid]
        scan.file_method = {"Method": "<Bruker:%s>" % method, "PVM_EpiBlipOddGrad": sign}
        scan.avail[1].file_visu_pars = dict(STUDY[sid], VisuAcqGradEncoding=["read_enc", "phase_enc"])
        scan.get_affine = lambda reco, **kwargs: AFFINE
    monkeypatch.setattr(brkraw, "load", lambda path: loader)
    return loader


def test_reversed_choices_need_an_epi_pair_and_the_compiled_module(monkeypatch):
    from brkraw_fmri import distortion

    def choices():
        return next(s.reversed_scans for s in window_model.find_scans("study") if s.scan_id == 12)

    def missing():
        raise ImportError("missing")

    pair_study(monkeypatch)
    monkeypatch.setattr(distortion, "compiled", missing)
    assert choices() == ()
    monkeypatch.setattr(distortion, "compiled", lambda: (None, None, "test"))
    assert choices() == ((15, "EPI rest"),)
    pair_study(monkeypatch, reverse=1)
    assert choices() == ()
    pair_study(monkeypatch, method="SORDINO")
    assert choices() == ()
    pair_study(monkeypatch, method="RARE")
    assert choices() == ()


def test_choose_and_run_a_reversed_scan(opened, monkeypatch, tmp_path):
    from brkraw_fmri import distortion

    model, api, _ = opened
    go(model, "preprocess")
    assert not model._reversed_choices()
    study = pair_study(monkeypatch)
    study.avail[12].get_dataobj = lambda *a, **kw: series()
    model._loaded.reversed_scans[model.key] = ((15, "EPI rest"),)
    calls = []

    def read(reco):
        calls.append((reco, threading.current_thread()))
        return series()[..., 0]

    def correct_file(source, out, partner, axis, *, skip=0, **kwargs):
        from brkraw_fmri import held

        assert axis == 1 and kwargs["cancel"] is not None
        assert source.shape == SHAPE + (VOLUMES,)
        np.testing.assert_array_equal(partner(), api.turned(series()[..., 0] * 0.25 - 3.0)[0])
        held._write_float(out, np.asarray(source)[..., skip:], source.affine, source.tr)
        return np.zeros(SHAPE, dtype=np.float32), (-1.25, 0.3)

    study.avail[15].get_dataobj = read
    monkeypatch.setattr(distortion, "correct_file", correct_file)
    assert model.fields()["reversed_scan"] is None
    assert "reversed_scan" not in model.settings_mapping()
    assert model.set_field("reversed_scan", "15") == ""
    assert model.settings_mapping()["reversed_scan"] == [15, 1]
    with monkeypatch.context() as patch:
        # The step 3 result of the uncorrected scan would otherwise be reused.
        patch.setattr(model._loaded, "moved", {"signature": (model.key, 0, "mean")})
        assert model._kept_motion(model.settings_mapping(), SHAPE + (VOLUMES,), AFFINE) is None
        assert not model.motion_done()
    model.preview()
    model.wait()
    assert "distortion correction" in model.preview_line, model.preview_line
    assert not calls
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    assert len(calls) == 1 and calls[0][0] == 1 and calls[0][1] is not threading.current_thread()
    step = model.session.step("preprocess")
    assert step["settings"]["reversed_scan"] == [15, 1]
    record = json.loads(Path(step["files"][0]).with_suffix(".json").read_text())["record"]
    assert record["modules"]["distortion"]["max_displacement_voxels"] == 1.25
    (tmp_path / "study").mkdir(exist_ok=True)
    folder = tmp_path / "pair"
    assert model.set_output_folder(str(folder)) == ""
    assert model.continue_step("preprocess") == ""
    model.save_output()
    model.wait(120)
    assert model.output_line().startswith("Saved"), model.output_line()
    assert any("max_displacement_voxels" in path.read_text() for path in folder.rglob("*.json"))
    go(model, "preprocess")
    assert model.set_field("reversed_scan", "") == ""
    assert not model.can_show() and "reversed_scan" not in model.settings_mapping()
    assert model.reset("scan") == ""
    model.open_output()
    model.wait(120)
    assert model.output_line().startswith("Opened"), model.output_line()
    assert model.settings_mapping()["reversed_scan"] == [15, 1]
    assert len(calls) == 1  # reopening does not rerun correction


def test_reversed_scan_follows_the_phase_axis_on_a_turned_grid(monkeypatch):
    loader = pair_study(monkeypatch)
    partner = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    loader.avail[15].get_dataobj = lambda reco: partner
    # Window (i, j, k) = stored (4-y, z, x).
    index = np.array([[0, 0, 1, 0], [-1, 0, 0, 4], [0, 1, 0, 0], [0, 0, 0, 1]])
    args = ("study", (12, 1), (15, 1), None, (5, 6, 4), AFFINE @ index)
    pair = window_model._reversed_input(*args)
    assert pair["phase_axis"] == 0
    values = pair["reversed_series"]()
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, partner.transpose(1, 2, 0)[::-1] * 0.25 - 3.0)
    loader.avail[15].get_affine = lambda *a, **kw: np.eye(4)
    with pytest.raises(ValueError, match="grid"):
        window_model._reversed_input(*args)


def test_reversed_input_matches_correction_of_both_scaled_scans(monkeypatch):
    from test_distortion import _accel_or_skip, _made

    from brkraw_fmri import cli, distortion

    _accel_or_skip()
    loader = pair_study(monkeypatch)
    normal, other = (a.swapaxes(1, 2) for a in _made()[:2])
    stored = np.rint((np.stack([normal, normal * 1.1], axis=3) - 2.0) / 0.5).astype(np.int16)
    partner = np.rint((other + 3.0) / 0.25).astype(np.int16)
    loader.avail[12].get_dataobj = lambda reco: stored
    loader.avail[15].get_dataobj = lambda reco: partner
    expected = distortion.correct(stored.astype(np.float32) * 0.5 + 2.0,
                                  partner.astype(np.float32) * 0.25 - 3.0, 1)
    series = cli._physical(loader.convert(12, reco_id=1), np.float32)
    pair = window_model._reversed_input("study", (12, 1), (15, 1), None, series.shape[:3], AFFINE)
    result = distortion.correct(series, pair["reversed_series"], pair["phase_axis"])
    np.testing.assert_array_equal(result.corrected, expected.corrected)


def test_no_reversed_choice_for_a_nifti_series(opened, monkeypatch):
    model, _, _ = opened
    monkeypatch.setattr(model._loaded, "key", ("nifti", "series.nii"))
    model._loaded.reversed_scans[model.key] = ((15, "EPI rest"),)
    assert model._reversed_choices() == ()


def test_cancel_of_a_pair_does_not_publish_a_result(opened, monkeypatch):
    from brkraw_fmri import Cancelled, distortion

    model, _, _ = opened
    go(model, "preprocess")
    study = pair_study(monkeypatch)
    study.avail[12].get_dataobj = lambda *a, **kw: series()
    study.avail[15].get_dataobj = lambda reco: series()[..., 0]
    model._loaded.reversed_scans[model.key] = ((15, "EPI rest"),)
    entered = threading.Event()

    def correct_file(source, out, partner, axis, *, skip, cancel, progress):
        progress("field", 0.25)
        entered.set()
        assert cancel.wait(10)
        raise Cancelled("correction")

    monkeypatch.setattr(distortion, "correct_file", correct_file)
    assert model.set_field("reversed_scan", "15") == ""
    model.run_preprocess()
    assert entered.wait(10), model.message2
    model.cancel()
    model.wait()
    assert not model.can_show() and model.session.state("preprocess") == "not done"
    assert model.fields()["reversed_scan"] == [15, 1]
    study.avail[15].get_affine = lambda *args, **kwargs: np.eye(4)
    done(model, model.run_preprocess)
    assert not model.can_show() and "grid" in model.message2.lower(), model.message2


# -- step 2 and 3 from file to file ---------------------------------------------

class OnlyVolumes:
    """A series of the viewer that gives its volumes and refuses to be made as a whole."""

    def __init__(self, data):
        self._data, self.shape, self.ndim, self.dtype = data, data.shape, data.ndim, data.dtype
        self.allowed, self.hook, self.asked = False, None, 0

    def __getitem__(self, at):
        assert isinstance(at, tuple) and len(at) == 2 and at[0] is Ellipsis, at
        self.asked += 1
        if self.hook is not None:
            self.hook()
        return np.array(self._data[at])

    def __array__(self, dtype=None, copy=None):
        assert self.allowed, "the whole series was made"
        return np.array(self._data, dtype=dtype)


def only_volumes(api, monkeypatch):
    """The viewer hands out its series volume by volume only."""
    data, affine = api.turned(api.data)
    lazy = OnlyVolumes(data)
    monkeypatch.setattr(api, "get_series", lambda: (lazy, affine))
    return lazy


def ready_two(model, mode):
    go(model, "scan")
    model.set_mode(mode)
    if mode == "task":  # the scan is not locked without events
        assert set_events_of(model, "1") == ""
    go(model, "preprocess")


def nifti_files(tmp_path):
    """Every series file in the cache, and every file that was being written."""
    return sorted(str(p) for p in (tmp_path / "cache").rglob("*")
                  if p.is_file() and (p.suffix == ".nii" or p.name.startswith("tmp")))


def scan_files(tmp_path):
    return [p for p in nifti_files(tmp_path) if Path(p).name.startswith("scan-")]


def allow_after_the_estimate(monkeypatch, lazy):
    real = steps.realign_held_file

    def estimate(*args, **kwargs):
        made = real(*args, **kwargs)
        lazy.allowed = True  # the report may read the array
        return made

    monkeypatch.setattr(steps, "realign_held_file", estimate)


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_step_two_reads_a_series_by_its_volumes(opened, monkeypatch, tmp_path, mode):
    """T1: nothing makes the whole series of the viewer."""
    model, api, _ = opened
    ready_two(model, mode)
    lazy = only_volumes(api, monkeypatch)
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    assert lazy.asked >= 2 * VOLUMES and len(scan_files(tmp_path)) == 1


def test_the_estimate_of_step_three_reads_a_series_by_its_volumes(opened, monkeypatch):
    """T1 for step 3."""
    model, api, _ = opened
    ready_two(model, "rest")
    lazy = only_volumes(api, monkeypatch)
    allow_after_the_estimate(monkeypatch, lazy)
    model.run_qc()
    model.wait(60)
    assert model.qc_report() is not None, (model.message3, model.status)
    assert lazy.asked >= 2 * VOLUMES and model._loaded.moved is not None


@pytest.mark.parametrize("changed", [0, VOLUMES // 2, VOLUMES - 1])
def test_the_file_of_the_scan_is_used_again_or_written_anew(opened, tmp_path, changed):
    """T2."""
    model, api, _ = opened
    go(model, "preprocess")
    done(model, model.run_preprocess)
    (first,) = scan_files(tmp_path)
    written = Path(first).stat().st_mtime_ns
    done(model, model.run_preprocess)
    assert scan_files(tmp_path) == [first] and Path(first).stat().st_mtime_ns == written
    api.data = api.data.copy()
    api.data[12, 12, 4, changed] += 40.0
    done(model, model.run_preprocess)
    (second,) = scan_files(tmp_path)
    assert second != first
    api.look_at(15)
    assert scan_files(tmp_path) == []
    go(model, "preprocess")
    done(model, model.run_preprocess)
    (third,) = scan_files(tmp_path)
    assert third not in (first, second)


def test_step_two_takes_the_motion_of_step_three_and_keeps_its_file(opened, monkeypatch):
    """T5."""
    model, _api, _ = opened
    ready_two(model, "rest")
    calls, real_file = [], motion.realign_file

    def counted(*args, **kwargs):
        calls.append(1)
        return real_file(*args, **kwargs)

    monkeypatch.setattr(motion, "realign_file", counted)
    model.run_qc()
    model.wait(60)
    prior = model._loaded.moved["realigned"]
    given, real = [], steps.preprocess_files

    def spy(*args, **kwargs):
        given.append(kwargs["prior"])
        return real(*args, **kwargs)

    monkeypatch.setattr(steps, "preprocess_files", spy)
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    assert given == [prior] and len(calls) == 1
    assert Path(prior.series.path).is_file()


@pytest.mark.parametrize("step", ["two", "three"])
@pytest.mark.parametrize("how", ["cancel", "error"])
def test_nothing_is_left_of_a_step_that_did_not_write_the_scan(opened, monkeypatch, tmp_path,
                                                               step, how):
    """T6."""
    model, api, _ = opened
    ready_two(model, "rest")
    lazy = only_volumes(api, monkeypatch)
    running, release = threading.Event(), threading.Event()

    def hook():
        if lazy.asked != VOLUMES + 3:  # in the second pass: the file is being written
            return
        running.set()
        if how == "error":
            lazy.allowed = True
            raise OSError("disk")
        assert release.wait(10)

    lazy.hook = hook
    model.run_preprocess() if step == "two" else model.run_qc()
    assert running.wait(20)
    if how == "cancel":
        model.cancel()
    release.set()
    model.wait(60)
    for thread in model._threads:
        thread.join(10)
    assert nifti_files(tmp_path) == []


def test_close_leaves_no_file_of_the_scan_or_of_a_result(opened, tmp_path):
    """T7."""
    model, _api, _ = opened
    ready_two(model, "rest")
    model.run_qc()
    model.wait(60)
    done(model, model.run_preprocess)
    assert scan_files(tmp_path) and len(nifti_files(tmp_path)) > 2
    model.close()
    assert nifti_files(tmp_path) == []


def test_a_removal_that_fails_is_made_up_for(opened, monkeypatch, tmp_path):
    """T7."""
    model, api, _ = opened
    go(model, "preprocess")
    done(model, model.run_preprocess)
    (scan,) = scan_files(tmp_path)
    real, failed = os.unlink, []

    def once(path, *args, **kwargs):
        if str(path) == scan and not failed:
            failed.append(path)
            raise PermissionError(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", once)
    api.look_at(15)
    model.wait()
    assert failed
    model._cache.remove(str(tmp_path / "nothing"))  # the next removal
    assert not Path(scan).exists()


def test_another_scan_during_a_run_removes_the_file_after_it(opened, monkeypatch, tmp_path):
    """T7."""
    model, api, _ = opened
    go(model, "preprocess")
    running, release = threading.Event(), threading.Event()
    real = steps.preprocess_files

    def slow(*args, **kwargs):
        running.set()
        assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(steps, "preprocess_files", slow)
    first = model.session
    model.run_preprocess()
    assert running.wait(20)
    (scan,) = scan_files(tmp_path)
    api.look_at(15)
    assert Path(scan).is_file()
    release.set()
    model.wait(60)
    assert first.state("preprocess") != "not done" and not Path(scan).exists()


def test_the_log_tells_what_step_two_keeps(opened, monkeypatch):
    """T8."""
    model, api, _ = opened
    go(model, "preprocess")
    done(model, model.run_preprocess)
    files = model.session.step("preprocess")["files"]
    assert sum("files of step 2 kept in the cache" in text for text in api.logged) == 1
    real = os.path.getsize
    with monkeypatch.context() as patch:
        patch.setattr(os.path, "getsize", lambda path: real(path) * 10 ** 5)
        size = sum(os.path.getsize(path) for path in files)
        total = size + os.path.getsize(model._scan_file.path)
        model._log_kept(model._loaded, model.key, files)
    assert api.logged[-1] == (
        "fMRI, %s: %d files of step 2 kept in the cache, %.1f GB (%.1f GB with the scan)"
        % (model._loaded.labels[model.key], len(files), size / 1e9, total / 1e9))


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_the_kept_files_are_read_without_a_copy(opened, monkeypatch, mode):
    """T3."""
    model, api, _ = opened
    ready_two(model, mode)
    assert model.set_field("normalize", "percent") == ""
    done(model, model.run_preprocess)
    assert model.can_show(), model.message2
    files = model.session.step("preprocess")["files"]
    shown = Path(files[0])
    meta = json.loads(shown.with_suffix(".json").read_text())
    assert meta["form"] == "float32" and str(shown.with_suffix(".json")) in files
    assert shown.name == meta["files"]["cleaned" if mode == "rest" else "series"]
    assert {str(shown.with_name(name)) for name in meta["files"].values()} < set(files)
    assert all(Path(name).is_file() for name in files)
    assert ("more" in meta) == (mode == "rest")

    def mapped(array, role):
        whole = np.asarray(Held.open(shown.with_name(meta["files"][role])))
        assert isinstance(array, np.memmap) and not array.flags.writeable, role
        assert np.array_equal(array, whole, equal_nan=True), role

    kept = window_model_rest.kept_result(files[0])
    assert set(kept.names) == set(meta["files"])
    for role in kept.names:
        mapped(kept.series(role), role)
    mapped(kept.shown(), "cleaned" if mode == "rest" else "series")
    mapped(window_model_rest.shown_series(files[0]), "cleaned" if mode == "rest" else "normalized")
    if mode == "task":
        mapped(window_model_analysis.read_preprocessed(files[0])[0].series, "series")
    else:
        made, _affine = window_model_rest.read_rest(files[0])
        mapped(made.series, "series")
        mapped(made.cleaned, "cleaned")
        mapped(made.unsmoothed, "unsmoothed" if "unsmoothed" in meta["files"] else "series")
    seen, real = [], api.show_derived

    def show(data, affine, **more):
        seen.append(data)
        real(data, affine, **more)

    monkeypatch.setattr(api, "show_derived", show)
    model.show_result()
    mapped(seen[-1], "cleaned" if mode == "rest" else "normalized")


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_a_result_of_the_earlier_form_is_still_read(tmp_path, mode):
    """T4."""
    from test_window_rest import write_series

    from brkraw_fmri.viewer import FmriController

    data = series()
    made = steps.preprocess(data, AFFINE, steps.PreprocessSettings(mode, 2.0, normalize="percent"),
                            keep_unsmoothed=mode == "rest")
    meta = {"record": made.record}
    shown = made.series if mode == "task" else made.cleaned
    if mode == "rest":
        meta["more"] = ["cleaned", "series", "unsmoothed"]
        for name in meta["more"]:
            write_series(str(tmp_path / ("rest_" + name)), getattr(made, name))
    else:
        write_series(str(tmp_path / "task_normalized"), made.normalized)
    FmriController._cache_write(tmp_path, "series", "preprocessed", shown, AFFINE, 2.0, meta)
    file = str(FmriController._cache_paths(tmp_path, "series", "preprocessed")[0])
    limit = 1e-3 * float(np.abs(data).max())
    if mode == "task":
        found, affine = window_model_analysis.read_preprocessed(file)
        np.testing.assert_allclose(found.series, made.series, atol=limit)
        normalized = made.normalized
    else:
        found, affine = window_model_rest.read_rest(file)
        for name in ("series", "cleaned", "unsmoothed"):
            np.testing.assert_allclose(getattr(found, name), getattr(made, name), atol=limit)
        normalized = made.cleaned
    assert np.allclose(affine, AFFINE)
    np.testing.assert_allclose(window_model_rest.shown_series(file), normalized, atol=limit)
    assert window_model_rest.kept_result(file).shown().shape == shown.shape
    assert window_model_output._series_files("sub-a", {"file": file, "facts": {}})
    known = window_model_quality._step_two_motion(
        file, made.record["shape"], AFFINE, 0, made.record["settings"]["motion_reference"])
    np.testing.assert_allclose(known, made.motion)
    path = Path(file).with_suffix(".json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), form="other")))
    with pytest.raises(ValueError, match="this version cannot read"):
        window_model_rest.kept_result(file)


def test_the_window_shows_a_result_of_the_earlier_form(opened, monkeypatch, tmp_path):
    """T4: the result and the motion corrected series."""
    from brkraw_fmri.viewer import FmriController

    model, api, _ = opened
    go(model, "preprocess")
    done(model, model.run_preprocess)
    kept = window_model_rest.kept_result(model.session.step("preprocess")["files"][0])
    folder = tmp_path / "earlier"
    FmriController._cache_write(
        folder, "series", "preprocessed", np.asarray(kept.shown()), np.asarray(kept.meta["affine"]),
        kept.meta["tr"], {"record": kept.meta["record"]})
    old = str(FmriController._cache_paths(folder, "series", "preprocessed")[0])
    real = model.session.step

    def step(name):
        found = real(name)
        return dict(found, files=[old]) if name == "preprocess" else found

    monkeypatch.setattr(model.session, "step", step)
    model.show_result()
    assert api.derived_name == "Preprocessed" and model.message2 == ""
    model.close_result()
    model.show_motion()
    model.wait(60)
    assert api.derived_name == window_model._MOVED, model.message2
