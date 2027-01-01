"""The fMRI window with real Tk and a fake viewer API (skipped without a display)."""
import gc
import re
import sys
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")
tkfont = pytest.importorskip("tkinter.font")
from tkinter import ttk  # noqa: E402

from brkraw_fmri import (  # noqa: E402
    motion,
    paradigm,
    timing,
    window,
    window_model,
    window_model_analysis,
    window_steps,
)
from test_window_model import STUDY, FakeAPI, FakeApp, install_study, visu  # noqa: E402
from test_window_steps import (AFFINE, CSF, SHAPE, SPACES, TEMPLATE, TRUE, VEIN,  # noqa: E402
                               VOLUMES, PositionAPI, StepsAPI, drawn, go, install,
                               install_position, labels_in_view, series, set_events_of, stand_ins,
                               with_mask)


class Screen:
    width = 3000


@pytest.fixture
def make(monkeypatch, tmp_path):
    """``make(scaling=..., scan_id=..., scans=..., wait=...)`` -> (root, view, api)."""
    roots, errors = [], []
    monkeypatch.setattr(window.FmriWindow, "screen_width", lambda self: Screen.width)
    Screen.width = 3000
    monkeypatch.setattr(window_model, "_cache_root", lambda: str(tmp_path / "cache"))

    def build(scaling=96.0 / 72.0, scan_id=12, scans=STUDY, wait=True):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            pytest.skip("no display: %s" % exc)
        roots.append(root)
        root.report_callback_exception = lambda *args: errors.append(args)
        root.tk.call("tk", "scaling", scaling)
        root.maxsize(4000, 4000)
        path = str(tmp_path / "study")
        install_study(monkeypatch, {path: scans})
        api = FakeAPI(path, scan_id)
        tab = window.FmriWindowHook().build_tab(root, FakeApp(api))
        tab.pack(fill="both", expand=True)
        view = tab.fmri_window
        if wait:
            view.model.wait()
        settle(root)
        return root, view, api

    yield build
    for root in roots:
        try:
            root.destroy()
        except tk.TclError:
            pass
    root = None
    roots.clear()
    gc.collect()  # Tk variables are freed in this thread, not in a loader thread of a later test
    assert errors == []


def settle(root):
    for _ in range(3):
        root.update()


def click(root, widget):
    widget.event_generate("<Button-1>", x=2, y=2)
    settle(root)


def walk(widget):
    for child in widget.winfo_children():
        yield child
        yield from walk(child)


def title(view, key):
    return view.parts[key]["title"].cget("text")


def word(view, key):
    return view.parts[key]["word"].cget("text")


def opened_parts(view):
    return [key for key, p in view.parts.items() if p["body"].winfo_ismapped()]


def type_in(root, field, text):
    field.var.set(text)
    field.commit()
    settle(root)


def test_hook_contract():
    assert window.FmriWindowHook.name == "fMRI"
    assert callable(window.FmriWindowHook().build_tab)


def test_top_rows(make):
    root, view, _ = make()
    assert [b.cget("text") for b in view.mode_buttons] == ["Task", "Resting state"]
    assert view.run_all.instate(["disabled"])
    assert view.run_all.tooltip_text == "Running all steps is not built yet"
    assert view.scan_box.get() == "12  EPI task"
    assert view.scans_button.cget("text") == "Scans (1)..."
    assert view.results_button.cget("text") == "Results \u25b8"
    texts = [str(w.cget("text")) for w in walk(view.root) if isinstance(w, ttk.Label)]
    assert not any("Extensions" in t for t in texts)
    assert all(str(b.cget("style")) in ("", "TRadiobutton") for b in view.mode_buttons)
    view.mode_buttons[0].invoke()
    assert view.model.session.mode == "task"
    view.mode_buttons[1].invoke()
    assert view.model.session.mode == "rest"


def test_scan_box_and_viewer(make):
    root, view, api = make()
    view.scan_box.current(1)
    view._on_scan_chosen()
    assert api.scan == 15 and view.scan_box.get() == "15  EPI rest"
    api.view.refuse = True
    view.scan_box.current(0)
    view._on_scan_chosen()
    assert view.scan_box.get() == "15  EPI rest"
    api.look_at(5)
    settle(root)
    assert view.note.cget("text") == "Scan 5 in the viewer has no series"
    assert view.note.winfo_ismapped()


def test_six_parts_one_open(make):
    root, view, _ = make()
    assert list(view.parts) == ["scan", "mask_atlas", "preprocess", "qc", "four", "output"]
    ys = [p["box"].winfo_y() for p in view.parts.values()]
    assert ys == sorted(ys)
    assert title(view, "scan") == "\u25be Scan" and title(view, "four") == "\u25b8 4  Connectivity"
    assert word(view, "scan") == "ready" and word(view, "output") == "not saved"
    scan = view.parts["scan"]
    assert scan["dot"].itemcget(scan["item"], "fill") == window.DOTS["green"]
    assert opened_parts(view) == ["scan"]
    click(root, view.parts["qc"]["word"])
    assert opened_parts(view) == ["qc"]
    assert view.qc_run.instate(["!disabled"])  # the scan is ready
    click(root, view.parts["qc"]["title"])
    assert opened_parts(view) == []


def test_scan_part(make):
    root, view, api = make()
    assert view.tr_field.var.get() == "2.00 s"
    assert view.tr_source.cget("text") == "from the scan"
    assert view.left_field.var.get() == "0"
    assert not view.events_row.winfo_ismapped()  # rest
    view.mode_buttons[0].invoke()
    settle(root)
    assert view.events_row.winfo_ismapped() and view.events_var.get() == "none"
    assert word(view, "scan") == "no events"
    type_in(root, view.tr_field, "1.5")
    assert view.tr_field.var.get() == "1.50 s" and view.tr_source.cget("text") == "typed"
    type_in(root, view.left_field, "500")
    assert view.left_field.var.get() == "500"
    assert str(view.left_field.frame.cget("highlightbackground")) == window._WRONG
    assert "Leave out" in str(view.error.cget("text")) and view.error.winfo_ismapped()
    assert view.model.session.value("left_out") == 0
    view.model.toggle("scan")  # a refresh keeps what was typed
    view.model.toggle("scan")
    assert view.left_field.var.get() == "500"
    type_in(root, view.left_field, "4")
    assert view.model.session.value("left_out") == 4
    assert not view.error.winfo_ismapped()
    assert str(view.left_field.frame.cget("highlightbackground")) == str(view.background)
    type_in(root, view.tr_field, "abc")
    assert view.tr_field.error
    api.look_at(15)  # another scan: the wrong text goes
    settle(root)
    assert view.tr_field.var.get() == "2.00 s" and not view.tr_field.error


def test_events_dialog(make, monkeypatch, tmp_path):
    root, view, _ = make()
    view.mode_buttons[0].invoke()
    view.edit_button.invoke()
    editor = view.editor
    settle(root)
    texts = " ".join(str(w.cget("text")) for w in walk(editor.window)
                     if isinstance(w, ttk.Label))
    assert "from the first stored volume" in texts
    editor.open_blocks()
    for var, value in zip(editor.block_vars, ("stim", "20", "20", "20", "5")):
        var.set(value)
    editor.add_blocks()
    assert len(editor.tree.get_children()) == 5
    for name, value in (("condition", "cue"), ("onset", "500"), ("duration", "1")):
        editor.vars[name].set(value)
    editor.add()
    editor.ok()
    assert editor.window.winfo_exists()
    assert str(editor.message.cget("text")) == "1 event begins after the end of the run (240 s)"
    editor.tree.selection_set("5")
    editor.delete()
    target = tmp_path / "events.tsv"
    monkeypatch.setattr(window.filedialog, "asksaveasfilename", lambda **kw: str(target))
    monkeypatch.setattr(window.filedialog, "askopenfilename", lambda **kw: str(target))
    editor.save_file()
    assert len(paradigm.read_events(target)) == 5
    editor.tree.selection_set("0")
    editor.delete()
    editor.open_file()
    assert len(editor.tree.get_children()) == 5
    editor.ok()
    settle(root)
    assert not editor.window.winfo_exists()
    assert view.events_var.get() == "stim: 5 x 20 s" and word(view, "scan") == "ready"
    view.edit_button.invoke()  # Cancel takes nothing
    view.editor.tree.selection_set("0")
    view.editor.delete()
    view.editor.window.destroy()
    assert len(view.model.events()) == 5


def test_scans_table(make):
    root, view, api = make()
    view.scans_button.invoke()
    settle(root)
    first, second = (key for key, _ in view.model.scans())
    rows = view._table_rows
    assert [str(rows[k]["name"].cget("text")) for k in (first, second)] == ["12  EPI task",
                                                                          "15  EPI rest"]
    assert rows[first]["tick"].get() and not rows[second]["tick"].get()
    assert len(rows[first]["dots"]) == 5
    assert str(rows[first]["next"].cget("text")) == "mask and atlas"
    rows[second]["check"].invoke()
    assert view.scans_button.cget("text") == "Scans (2)..."
    assert api.scan == 12
    rows[second]["mode"].set("Task")
    rows[second]["mode"].event_generate("<<ComboboxSelected>>")
    settle(root)
    assert view.model.rows()[1]["mode"] == "task"
    click(root, rows[second]["name"])
    assert api.scan == 15 and view.scan_box.get() == "15  EPI rest"


def test_results_panel(make):
    root, view, _ = make()
    width = root.winfo_width()
    assert not view.panel.winfo_ismapped()
    view.results_button.invoke()
    settle(root)
    assert view.panel.winfo_ismapped() and view.panel.winfo_width() == view.px(508)
    assert root.winfo_width() == width + view.px(508)
    assert str(view.results_title.cget("text")) == "Results: scan 12, Connectivity"
    assert str(view.results_text.cget("text")) == "No results yet"
    click(root, view.parts["qc"]["title"])  # kept while the window is open
    assert view.panel.winfo_ismapped()
    view.bar.invoke()
    settle(root)
    assert not view.panel.winfo_ismapped() and root.winfo_width() == width
    Screen.width = width + view.px(400)
    view.bar.invoke()
    settle(root)
    assert view.panel.winfo_width() == view.px(400)
    view.bar.invoke()
    settle(root)
    Screen.width = width + view.px(300)
    view.bar.invoke()
    settle(root)
    assert not view.panel.winfo_ismapped() and root.winfo_width() == width
    assert str(view.status.cget("text")) == "Window too narrow for the results"


def inside(root, widget):
    y = widget.winfo_rooty() - root.winfo_rooty()
    return widget.winfo_ismapped() and y >= 0 and y + widget.winfo_height() <= root.winfo_height()


def test_height_560_and_scrolling(make):
    root, view, _ = make()
    view.mode_buttons[0].invoke()
    settle(root)
    width = root.winfo_width()
    for height in (560, 300):
        root.geometry("%dx%d" % (width, height))
        settle(root)
        assert inside(root, view.status) and inside(root, view.scan_box)
    assert view.scrollbar.winfo_ismapped()
    low, high = view.canvas.yview()
    assert high - low < 1.0


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_no_text_is_cut(make, scaling):
    root, view, api = make(scaling=scaling)
    view.mode_buttons[0].invoke()
    settle(root)
    type_in(root, view.left_field, "999")
    api.look_at(5)
    view.results_button.invoke()
    view.model.status = "A long status line " * 8
    view.model.toggle("qc")
    view.model.toggle("scan")
    settle(root)
    assert view.middle.winfo_width() >= 300
    labels = [w for w in walk(view.root)
              if isinstance(w, (ttk.Label, ttk.Button, ttk.Radiobutton)) and w.winfo_ismapped()]
    assert len(labels) > 20
    cut = [str(w.cget("text")) for w in labels
           if w.winfo_reqwidth() > w.winfo_width() or w.winfo_reqheight() > w.winfo_height()]
    assert cut == []


def test_progress_and_cancel(make, monkeypatch):
    release = threading.Event()

    def slow(path, cancelled):
        release.wait(20)
        return []

    monkeypatch.setattr(window_model, "find_scans", slow)
    root, view, _ = make(wait=False)
    assert view.progress_row.winfo_ismapped()
    assert str(view.status.cget("text")) == "Looking for scans..."
    view.cancel_button.invoke()
    settle(root)
    assert not view.progress_row.winfo_ismapped()
    assert str(view.status.cget("text")) == "Canceled"
    release.set()


def test_the_queue_is_polled(make):
    root, view, _ = make(wait=False)
    end = time.time() + 10
    while not view.model.scans() and time.time() < end:
        root.update()
        time.sleep(0.02)
    settle(root)
    assert view.scan_box.get() == "12  EPI task"
    assert not view.progress_row.winfo_ismapped()


def test_closing(make):
    root, view, api = make()
    view.scans_button.invoke()
    view.edit_button.invoke()
    view.editor.open_blocks()
    variables = [view.mode_var, view.events_var, view.tr_field.var, view.left_field.var,
                 view.editor.vars["onset"], view.editor.block_vars[0]]
    variables += [row["tick"] for row in view._table_rows.values()]
    refs = [weakref.ref(v) for v in variables]
    del variables
    gc.disable()  # they go without the collector
    try:
        view.root.destroy()
        assert [r() for r in refs] == [None] * len(refs)
    finally:
        gc.enable()
    assert view.closed and api.events.subs == {}
    api.look_at(15)
    end = time.time() + 0.3
    while time.time() < end:
        root.update()
        time.sleep(0.02)


def test_opens_fast_without_matplotlib(make, monkeypatch):
    make()  # the imports and the first Tk
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # an import of it raises
    scans = {i: visu(cycles=100, protocol="EPI %d" % i, uid="u%d" % i) for i in range(1, 21)}
    started = time.time()
    _, view, _ = make(scan_id=1, scans=scans, wait=False)
    assert time.time() - started < 0.5
    view.model.wait()
    assert len(view.model.scans()) == 20


def test_names_of_the_viewer_api():
    """What the window uses is in viewer_api of the installed brkraw-viewer."""
    api = pytest.importorskip("brkraw_viewer.app.controller.viewer_api")
    assert set(window_model.EVENTS) <= set(api.EVENT_NAMES)
    assert {"registration_finished", "crosshair_changed"} <= set(api.EVENT_NAMES)
    for name in ("scan_identity", "repetition_time", "derived_name", "get_series",
                 "show_derived", "close_derived"):
        assert hasattr(api.ViewerAPI, name)
    assert hasattr(api.ViewAPI, "show")


# -- steps 1 and 2 ------------------------------------------------------------

@pytest.fixture
def steps_window(monkeypatch, tmp_path):
    """``steps_window(scaling)`` -> (root, view, api) with image data, niseg and a library."""
    roots, errors = [], []
    monkeypatch.setattr(window.FmriWindow, "screen_width", lambda self: 3000)

    def build(scaling=96.0 / 72.0, folder="study", kind=StepsAPI):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            pytest.skip("no display: %s" % exc)
        roots.append(root)
        root.report_callback_exception = lambda *args: errors.append(args)
        root.tk.call("tk", "scaling", scaling)
        root.maxsize(4000, 4000)
        path = str(tmp_path / folder)
        install(monkeypatch, path, tmp_path)
        stand_ins(monkeypatch, tmp_path)
        if kind is PositionAPI:
            install_position(monkeypatch, path, tmp_path)
        api = kind(path)
        tab = window.FmriWindowHook().build_tab(root, FakeApp(api))
        tab.pack(fill="both", expand=True)
        view = tab.fmri_window
        view.model.wait()
        settle(root)
        return root, view, api

    yield build
    for root in roots:
        try:
            root.destroy()
        except tk.TclError:
            pass
    root = None
    roots.clear()
    gc.collect()
    assert errors == []


def finish(root, view):
    view.model.wait()
    settle(root)


def pick(choice, text):
    """Choose an entry of a drop-down list as a click does."""
    choice.box.current(list(choice.box.cget("values")).index(text))
    choice.box.event_generate("<<ComboboxSelected>>")


def open_part(root, view, key):
    view.model.toggle(key)
    finish(root, view)


def press(root, view, part, name="go on"):
    """"Continue" ("go on") or "Reset..." ("reset") of a part."""
    assert view.parts[part][name].winfo_ismapped(), (part, name)
    view.parts[part][name].invoke()
    finish(root, view)


def step_one(root, view):
    if view.model.open_part == "scan":
        press(root, view, "scan")
    assert view.model.open_part == "mask_atlas"
    view._on_mask("niseg:unet/r1")
    finish(root, view)
    view._on_atlas(TEMPLATE)
    finish(root, view)
    view.alignments["atlas"]["auto"].invoke()
    finish(root, view)


def test_step_one_in_the_window(steps_window):
    root, view, api = steps_window()
    view.mode_buttons[0].invoke()
    open_part(root, view, "mask_atlas")
    part = view.parts["mask_atlas"]
    assert part["closed"].winfo_ismapped() and part["closed"].cget("text") == "Requires: events"
    assert not part["body"].winfo_ismapped() and not part["go on"].winfo_ismapped()
    open_part(root, view, "scan")
    view.mode_buttons[1].invoke()
    settle(root)
    assert not view.parts["scan"]["reset"].winfo_ismapped()
    press(root, view, "scan")
    assert view.parts["scan"]["reset"].winfo_ismapped()
    assert part["body"].winfo_ismapped() and not part["closed"].winfo_ismapped()
    assert view.anatomy_choice.box.get() == "mean of this scan"
    assert view.anatomy_choice.texts[0].startswith("5  RARE")
    assert view.anatomy_choice.box.cget("values")[0].endswith("...")
    assert str(view.atlas_menu.entrycget(1, "state")) == "disabled"
    assert "no mask" in view.atlas_menu.entrycget(1, "label")
    assert view.alignments["scan"]["auto"].instate(["disabled"])  # the same image
    step_one(root, view)
    assert view.alignments["atlas"]["number"].cget("text").startswith("overlap")
    assert word(view, "mask_atlas") == "look at it"  # a region of the table has no voxel
    assert "nowhere" in view.message1.cget("text")
    assert len(api.layers.items) == 2
    assert view.mask_volume.winfo_ismapped() and "mm3" in view.mask_volume.cget("text")
    view.alignments["atlas"]["hand"].invoke()
    finish(root, view)
    assert "Apply or Cancel" in view.message1.cget("text")
    api.registration.cancel()
    settle(root)
    assert view.model.hand is None and len(api.layers.items) == 2
    assert part["go on"].cget("text") == "Confirm"
    press(root, view, "mask_atlas")
    assert view.model.open_part == "preprocess"
    assert view.parts["preprocess"]["body"].winfo_ismapped()


def test_reset_asks_and_names_what_goes(steps_window, monkeypatch):
    root, view, api = steps_window()
    step_one(root, view)
    asked, answer = [], [False]
    monkeypatch.setattr(window.messagebox, "askokcancel",
                        lambda title, text, **k: asked.append(text) or answer[0])
    press(root, view, "scan", "reset")  # one step in this part: the question at once
    assert len(asked) == 1 and view.model.resets("scan")
    menus = []
    monkeypatch.setattr(tk.Menu, "post", lambda self, x, y: menus.append(self))
    press(root, view, "mask_atlas", "reset")
    (menu,) = menus
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1)]
    assert labels == [text for text, _, _ in view.model.resets("mask_atlas")] and len(labels) == 2
    answer[0] = True
    menu.invoke(0)
    finish(root, view)
    assert labels[0] in asked[-1] and "This goes away" in asked[-1], asked
    assert view.model._loaded.master is None and api.layers.items == {}
    assert view.mask_choice.box.get() != ""  # the choice stays filled in


def test_no_mask_no_atlas_in_the_window(steps_window):
    root, view, api = steps_window()
    press(root, view, "scan")
    view._on_mask("none")
    finish(root, view)
    assert view.model.open_part == "preprocess" and word(view, "mask_atlas") == "without a mask"
    view.run_button.invoke()
    finish(root, view)
    assert view.model.can_show(), view.message2.cget("text")
    assert view.mask_choice.box.get() == "No mask, no atlas"


def test_niseg_button_below_source_lines(steps_window, monkeypatch):
    from brkraw_fmri import niseg

    root, view, _ = steps_window()
    models = niseg.models
    monkeypatch.setattr(niseg, "models", lambda: [])
    press(root, view, "scan")
    button = view.niseg_button
    assert button.winfo_ismapped() and button.cget("text") == "Add model..."
    assert button.winfo_y() >= view.source_lines.winfo_y() + view.source_lines.winfo_height()
    asked = []
    monkeypatch.setattr(window_steps.filedialog, "askopenfilename", lambda **kw: asked.append(kw))
    button.invoke()
    assert asked[0]["parent"] is view.root and not view.model.busy
    monkeypatch.setattr(niseg, "models", models)
    view.model.sources = None
    view.refresh()
    finish(root, view)
    assert not button.winfo_ismapped()


def test_step_two_in_the_window(steps_window):
    root, view, api = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    assert view.filter_choice.box.get() == "Band-pass" and view.keep_row.winfo_ismapped()
    assert view.keep_label.cget("text") == "Keep"
    assert view.step2_fields["low"].var.get() == "0.01"
    assert "to" in view.seconds.cget("text")
    assert view.left_line.cget("text").endswith(" degrees of freedom left")
    assert not view.task_line.winfo_ismapped() and not view.more.winfo_ismapped()
    took = []  # the shortest of five changes: the test machines are shared
    for change in range(5):
        before = view.left_line.cget("text")
        started = time.monotonic()
        pick(view.filter_choice, "None" if change % 2 == 0 else "Band-pass")
        view.root.update_idletasks()
        assert view.left_line.cget("text") != before
        took.append(time.monotonic() - started)
        settle(root)
    assert min(took) < 0.2, took
    assert not view.keep_row.winfo_ismapped() and view.left_line.cget("text") != before
    pick(view.filter_choice, "High-pass")
    settle(root)
    assert view.step2_fields["low"].frame.winfo_ismapped()
    assert not view.step2_fields["high"].frame.winfo_ismapped()
    assert view.keep_label.cget("text") == "Keep above"
    view.more_button.invoke()
    settle(root)
    assert view.more.winfo_ismapped()
    go(view.model, "scan")
    view.mode_buttons[0].invoke()
    assert set_events_of(view.model, "1") == ""
    go(view.model, "preprocess")
    settle(root)
    assert "applied in 4 GLM" in view.task_line.cget("text") and view.task_line.winfo_ismapped()
    view.mode_buttons[1].invoke()
    settle(root)
    assert view.mode_var.get() == "task"  # locked: it goes back
    go(view.model, "scan")
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    assert view.run_all.instate(["disabled"])
    view.preview_button.invoke()
    finish(root, view)
    assert view.panel.winfo_ismapped() and view.preview_canvas is not None
    assert len(view.preview_canvas.figure.axes) == 2
    check = view.step2_checks["global_signal"][0]  # it needs a mask, and says so
    assert check.instate(["disabled"]) and check.tooltip_text == "Requires: brain mask (step 1)"
    view.model.set_field("global_signal", True)
    settle(root)
    assert check.instate(["!disabled"])  # it can be taken out
    view.preview_button.invoke()  # no preview, and no earlier plot
    finish(root, view)
    assert view.preview_canvas is None
    assert "Requires: brain mask (step 1)" in view.preview_text.cget("text")
    check.invoke()
    view.preview_button.invoke()
    finish(root, view)
    assert view.preview_canvas is not None
    view.run_button.invoke()
    finish(root, view)
    assert word(view, "preprocess") in ("done", "look at it"), view.message2.cget("text")
    view.show_button.invoke()
    settle(root)
    assert api.derived_name == "Preprocessed"
    assert view.show_button.cget("text") == "Close result"
    view.show_button.invoke()
    settle(root)
    assert api.derived_name is None


def test_label_signal_in_the_window(steps_window, monkeypatch):
    """L1, L2: off without a layer; one layer at once, several by a list; the viewer's checklist."""
    checklist = pytest.importorskip("brkraw_viewer.ui.components.label_checklist")
    root, view, api = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    check, button = view.step2_checks["label_signal"][0], view.labels_button
    above, under = view.step2_checks["global_signal"][0], view.more_button
    assert above.winfo_rooty() < check.winfo_rooty() < under.winfo_rooty()
    assert check.instate(["disabled"]) and button.instate(["disabled"])
    assert button.cget("text") == "Choose..."
    lid = api.layers.put(*labels_in_view(api), "segment", {CSF: "CSF", VEIN: "vein"})
    view._layers_time = 0.0
    view.label_tick()
    assert check.instate(["!disabled"]) and button.instate(["!disabled"])
    check.invoke()  # nothing is chosen yet: it asks
    settle(root)
    listed = view.labels_list
    assert isinstance(listed, checklist.LabelChecklist) and listed.checked == []
    assert not view.step2_checks["label_signal"][1].get()
    before = view.left_line.cget("text")
    listed.toggle(CSF)
    settle(root)
    assert button.cget("text") == "CSF" and view.step2_checks["label_signal"][1].get()
    assert view.left_line.cget("text") != before and "label_CSF" in view.left_line.tooltip_text
    listed.select_all()
    settle(root)
    assert button.cget("text") == "2 labels" and "vein" in button.tooltip_text
    check_layout(view, view.parts["preprocess"]["body"])
    listed.destroy()
    settle(root)
    assert view.labels_list is None
    check.invoke()
    assert not view.model.fields()["label_signal"] and button.cget("text") == "2 labels"
    check.invoke()
    assert view.model.fields()["label_signal"] and view.labels_list is None

    api.layers.put(*labels_in_view(api), "other", {CSF: "CSF"})
    view._layers_time = 0.0
    view.label_tick()
    posted = []
    monkeypatch.setattr(view.labels_menu, "post", lambda *at: posted.append(at))
    button.invoke()
    assert posted and [view.labels_menu.entrycget(i, "label") for i in (0, 1)] == ["segment", "other"]
    view.labels_menu.invoke(0)
    settle(root)
    assert view.labels_list.checked == [CSF, VEIN]
    view.run_button.invoke()
    finish(root, view)
    assert view.labels_list is None or view.model.can_change("preprocess")
    assert word(view, "preprocess") in ("done", "look at it"), view.message2.cget("text")
    api.look_at(15)
    finish(root, view)
    assert view.labels_list is None and lid in api.layers.items


def test_the_preview_of_the_whole_brain_in_the_window(steps_window):
    root, view, _ = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    box, tip = view.place_choice.box, view.place_choice.tip
    assert view.preview_button.cget("text") == "Preview"
    assert view.place_choice.texts == ["the crosshair"] and box.get() == "the crosshair"
    assert "brain mask (step 1)" in tip.text and "atlas aligned with the scan" in tip.text
    with_mask(view.model)
    go(view.model, "preprocess")
    finish(root, view)
    assert view.place_choice.texts == ["the crosshair", "whole brain"]
    pick(view.place_choice, "whole brain")
    view.preview_button.invoke()
    finish(root, view)
    assert view.preview_canvas is not None
    assert view.preview_text.cget("text").startswith("Preview of whole brain, ")
    title = view.preview_canvas.figure.axes[1].get_title().replace("\n", " ")
    assert title.startswith("Curve of whole brain, ")
    plot_stands_whole(view)
    assert "whole brain" in view.results_title.cget("text")
    check_layout(view, view.parts["preprocess"]["body"])


def plot_stands_whole(view):
    """Every drawn number, title, label and legend of the preview lies inside the figure.
    Returns the drawn numbers."""
    canvas = view.preview_canvas
    canvas.draw()
    figure, renderer = canvas.figure, canvas.get_renderer()
    numbers, texts = [], []
    for axes in figure.axes:
        for axis in (axes.xaxis, axes.yaxis):
            low, high = sorted(axis.get_view_interval())
            slack = (high - low) * 1e-9
            drawn = [label for at, label in zip(axis.get_majorticklocs(), axis.get_majorticklabels())
                     if low - slack <= at <= high + slack and label.get_text()]
            numbers += drawn
            texts += drawn + [axis.get_offset_text(), axis.label]
        texts += [axes.title, axes.get_legend()]
    for item in texts:
        if hasattr(item, "get_text") and not item.get_text():
            continue
        box = item.get_window_extent(renderer)
        what = item.get_text() if hasattr(item, "get_text") else "legend"
        assert box.x0 >= -0.5 and box.y0 >= -0.5, (what, box, figure.bbox)
        assert box.x1 <= figure.bbox.width + 0.5, (what, box, figure.bbox)
        assert box.y1 <= figure.bbox.height + 0.5, (what, box, figure.bbox)
    return [label.get_text() for label in numbers]


def drag_divider(root, view, by):
    view._on_divider_press(SimpleNamespace(x_root=0))
    view._on_divider_drag(SimpleNamespace(x_root=by))
    finish(root, view)


def test_the_numbers_of_the_preview_stand_whole(steps_window):
    """A1 to A5: small values and a long name of a region, at every width of the panel.

    Before the change the numbers began left of the figure (-12.6 px).
    """
    root, view, _ = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    left = view.steps.winfo_width()
    view.preview_button.invoke()
    finish(root, view)
    assert view.steps.winfo_width() == left
    data = dict(view.model.preview_data)
    for key in ("power_before", "power_after"):
        power = np.asarray(data[key], dtype=float)
        data[key] = power / power[1:].max() * 0.00014
    name = "primary somatosensory area, barrel field, layer 4, 35 voxels"
    for at, shown_name in ((data["at"], data["name"]), (None, name)):
        data.update(at=at, name=shown_name)
        view._draw_preview(data, view.preview_canvas.get_tk_widget().winfo_width())
        finish(root, view)
        spectrum = view.preview_canvas.figure.axes[0]
        spectrum.set_yticks([0.0, 0.000125])  # this number at every height of the plot
        sizes = []
        for by in (0, -4000, 4000):  # as first shown, widest, smallest
            if by < 0:  # a wider window, and all of it but the steps for the panel
                root.geometry("%dx%d" % (1600, root.winfo_height()))
                settle(root)
            if by:
                drag_divider(root, view, by)
            numbers = plot_stands_whole(view)
            assert "0.000125" in numbers, numbers
            sizes.append(view.preview_canvas.figure.bbox.width)
        assert sizes[2] < sizes[1], sizes
        title = view.preview_canvas.figure.axes[0].get_title()
        assert title.replace("\n", " ").startswith("Spectrum ")
    assert "\n" in view.preview_canvas.figure.axes[1].get_title()


def test_a_preview_that_fails_to_draw(steps_window, monkeypatch):
    from matplotlib.figure import Figure

    root, view, _ = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    view.preview_button.invoke()
    finish(root, view)
    assert view.preview_canvas is not None
    real, failures = Figure.subplots, []

    def fail_once(figure, *args, **kwargs):
        if not failures:
            failures.append(1)
            raise RuntimeError("no room")
        return real(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "subplots", fail_once)
    view.preview_button.invoke()
    finish(root, view)
    for _ in range(2):  # the message stays, and nothing is drawn again
        assert view.preview_canvas is None and "no room" in view.preview_text.cget("text")
        view.refresh()
        settle(root)
    view.preview_button.invoke()
    finish(root, view)
    assert view.preview_canvas is not None and "no room" not in view.preview_text.cget("text")


def test_automatic_scan_button_without_a_niseg_mask(steps_window, tmp_path):
    root, view, _ = steps_window()
    go(view.model, "mask")
    view.model.set_anatomy("scan:5:1")
    with_mask(view.model, "file", str(tmp_path / "mask.nii.gz"))
    go(view.model, "align")
    finish(root, view)
    scan = view.alignments["scan"]
    assert scan["auto"].instate(["disabled"]) and scan["hand"].instate(["!disabled"])
    assert "scanner position" in scan["number"].cget("text")
    check_layout(view, view.parts["mask_atlas"]["body"])


def shown(view):
    return [w for w in walk(view.root)
            if isinstance(w, (ttk.Label, ttk.Button, ttk.Radiobutton, ttk.Checkbutton,
                              ttk.Menubutton)) and w.winfo_ismapped()]


def check_layout(view, body):
    cut = [str(w) for w in shown(view)
           if w.winfo_reqwidth() > w.winfo_width() or w.winfo_reqheight() > w.winfo_height()]
    assert cut == []
    right = body.winfo_rootx() + body.winfo_width()
    widgets = [w for w in walk(body) if w.winfo_ismapped() and w.winfo_class() != "Menu"]
    assert not [str(w) for w in widgets if w.winfo_rootx() + w.winfo_width() > right]
    for parent in [body] + [w for w in widgets if isinstance(w, (ttk.Frame, tk.Frame))]:
        boxes = [(w.winfo_x(), w.winfo_y(), w.winfo_width(), w.winfo_height(), str(w))
                 for w in parent.winfo_children() if w.winfo_class() != "Menu"
                 and w.winfo_manager() == "grid" and w.winfo_ismapped()]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                assert not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                            and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]), (a[4], b[4])
    check_wraps(view)


def check_wraps(view):
    """A wrapped line ends within its frame, whatever the font: a line as wide as its wraplength
    is cut otherwise, which only shows when the words happen to fill it."""
    wide = [(str(w), w.winfo_x(), int(str(w.cget("wraplength"))), w.master.winfo_width())
            for w, _ in view._wrapped if w.winfo_ismapped()
            and w.winfo_x() + int(str(w.cget("wraplength"))) > w.master.winfo_width()]
    assert not wide, "(widget, x, wraplength, width of the frame): %s" % (wide,)


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_a_line_is_wrapped_at_its_real_place(steps_window, scaling):
    """A column of names wider than the margins count with, as a wider font of a system makes it:
    a named font here, so that it does not depend on the fonts of the session."""
    root, view, _ = steps_window(scaling)
    view.mode_buttons[0].invoke()
    settle(root)
    assert view.hint.winfo_ismapped()
    before = view.hint.winfo_x()
    font = tkfont.Font(root=root, name="FmriWideNames", exists=False, size=-14)
    text = view.events_label.cget("text")
    wide = text
    for _ in range(100):  # longer too: not every session has fonts of every size
        view.events_label.configure(font=font, text=wide)
        root.update_idletasks()
        if view.events_label.winfo_reqwidth() >= view.names_width + view.px(24):
            break
        wide += "m"
    settle(root)
    assert view.hint.winfo_x() > before
    check_wraps(view)
    view.events_label.configure(font="TkDefaultFont", text=text)  # back: wider again
    settle(root)
    assert view.hint.winfo_x() == before
    check_wraps(view)


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_the_lines_about_the_tr_fit(steps_window, scaling):
    """Where the TR of a SORDINO scan is from, and the line that it must be typed."""
    root, view, _ = steps_window(scaling)
    model, body = view.model, view.parts["scan"]["body"]
    width = root.winfo_reqwidth()
    loaded, key = model._loaded, model.key
    loaded.methods[key] = "User:sordino_v1_2"
    loaded.tr_rule[key] = timing.volume_tr(method="User:sordino_v1_2", n_pro=3200,
                                           bruker_tr_ms=0.625)
    view.refresh()
    settle(root)
    assert view.tr_source.cget("text") == "3200 spokes x 0.625 ms"
    assert view.tr_source.winfo_ismapped() and not view.error.winfo_ismapped()
    check_layout(view, body)
    assert root.winfo_reqwidth() <= width + view.px(4)
    loaded.tr_rule[key] = timing.volume_tr(method="User:sordino_v1_2", bruker_tr_ms=0.625)
    del loaded.scan_tr[key]
    model.session.change("tr", None)
    view.refresh()
    settle(root)
    assert view.error.winfo_ismapped() and view.error.cget("text") == window_model.Say.TYPE_TR
    check_layout(view, body)
    assert root.winfo_reqwidth() <= width + view.px(4)


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_nothing_overlaps_or_is_cut_in_the_steps(steps_window, scaling):
    root, view, _ = steps_window(scaling)
    step_one(root, view)
    root.geometry("%dx%d" % (root.winfo_width(), 400))
    settle(root)
    body = view.parts["mask_atlas"]["body"]
    check_layout(view, body)
    boxes = [view.anatomy_choice.box, view.mask_choice.box, view.species_box, view.atlas_button]
    assert len({w.winfo_rootx() for w in boxes}) == 1  # one straight column
    assert len({w.winfo_width() for w in boxes}) == 1
    press(root, view, "mask_atlas")
    view.more_button.invoke()
    settle(root)
    body = view.parts["preprocess"]["body"]
    check_layout(view, body)
    root.geometry("%dx%d" % (root.winfo_reqwidth(), 400))  # the smallest width
    settle(root)
    check_layout(view, body)
    open_part(root, view, "mask_atlas")
    check_layout(view, view.parts["mask_atlas"]["body"])
    open_part(root, view, "preprocess")
    body = view.parts["preprocess"]["body"]
    names = ("fd_limit", "radius_mm", "dvars_z", "before", "after")
    assert len({view.step2_fields[n].frame.winfo_rootx() for n in names}) == 1
    checks = ("motion", "slice_on", "smooth_on", "notch_on", "motion_on", "global_signal")
    assert len({view.step2_checks[n][0].winfo_rootx() for n in checks}) == 1


def test_task_or_rest_is_seen_while_it_is_locked(steps_window):
    """N1: the chosen one is selected also when both are gray, and says why they are."""
    root, view, _ = steps_window()
    for number, mode in ((1, "rest"), (0, "task")):
        go(view.model, "scan")
        settle(root)
        view.mode_buttons[number].invoke()
        if mode == "task":
            assert set_events_of(view.model, "1") == ""
        go(view.model, "preprocess")
        settle(root)
        chosen, other = view.mode_buttons[number], view.mode_buttons[1 - number]
        assert chosen.instate(["selected", "disabled"]) and other.instate(["!selected", "disabled"])
        assert chosen.tooltip_text == 'Requires: "Reset..." of Scan'


def test_no_control_looks_like_plain_text(steps_window):
    """N6: no Toolbutton anywhere, and every action is a button of the theme."""
    _, view, _ = steps_window()
    for widget in walk(view.root):
        try:
            style = str(widget.cget("style"))
        except tk.TclError:
            continue
        assert "Toolbutton" not in style, widget


@pytest.mark.parametrize("scaling", [1.0, 2.0])
def test_a_long_path_is_cut_in_the_middle(steps_window, scaling):
    """The message of Output: the path on one line, the whole one in the tooltip."""
    root, view, _ = steps_window(scaling, folder="s" * 200)
    width = root.winfo_reqwidth()
    open_part(root, view, "output")
    label, whole = view.output_text, view.model.output_line()
    path = whole.split(": ")[-1]
    assert whole.startswith("Choose a folder: ") and "s" * 200 in path
    said = label.cget("text")
    assert path not in said and label.tooltip_text == whole
    assert said.split(" ")[-1] in [path[:n] + "..." + path[-m:]
                                   for n in range(5, 200) for m in (n, n + 1)]
    check_layout(view, view.parts["output"]["body"])
    assert root.winfo_reqwidth() <= width + view.px(4)
    # two lines or three: the path takes one, not as many as it needs
    assert label.winfo_reqheight() <= 4 * view._output_font.metrics("linespace")
    view._output_said = "Saved"
    view._show_output_said()
    assert label.cget("text") == "Saved" and label.tooltip_text == ""


def left_edge(widget):
    """Where a control is seen to begin: an entry stands in a frame of two pixels."""
    inside = isinstance(widget, (ttk.Combobox, ttk.Menubutton, ttk.Button, ttk.Radiobutton))
    return widget.winfo_rootx() - (2 if inside else 0)


@pytest.mark.parametrize("scaling", [1.0, 2.0])
def test_the_motion_rows_in_the_window(steps_window, monkeypatch, tmp_path, scaling):
    """A5 to A7: the note of a .par file, the two buttons of the motion, nothing cut."""
    pytest.importorskip("matplotlib")
    root, view, api = steps_window(scaling)
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    view.more_button.invoke()
    body = view.parts["preprocess"]["body"]
    view.run_button.invoke()
    finish(root, view)
    assert view.motion_button.instate(["!disabled"]), view.message2.cget("text")
    check_layout(view, body)
    view.motion_button.invoke()
    finish(root, view)
    assert view.model.shown_motion()
    assert view.motion_button.cget("text") == "Close motion corrected"
    check_layout(view, body)
    view.motion_button.invoke()
    settle(root)
    assert api.derived_name is None
    press(root, view, "preprocess")  # the preprocessed series is judged after "Continue"
    open_part(root, view, "qc")
    view.qc_run.invoke()
    finish(root, view)
    assert view.qc_plot.winfo_ismapped() and "Rotation (deg)" in view.qc_text.cget("text")
    assert len(view.curves_canvas.figure.axes) == 6  # with carpet and histogram
    check_layout(view, view.parts["qc"]["body"])
    open_part(root, view, "preprocess")
    monkeypatch.setattr(window.messagebox, "askokcancel", lambda *_args, **_more: True)
    press(root, view, "preprocess", "reset")
    par = tmp_path / "motion.par"
    par.write_text("0 0 0 0 0 0\n" * view.model._loaded.volumes[view.model.key])
    view.model.set_motion_file(str(par))
    view.refresh()
    settle(root)
    assert motion.PAR_NOTE in view.motion_name.cget("text")
    check_layout(view, body)


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
@pytest.mark.parametrize("mode", ["task", "rest"])
def test_one_grid_for_every_step(steps_window, scaling, mode):
    """N6: names at one left edge and fields at a second one, the same in all steps."""
    root, view, _ = steps_window(scaling)
    view.mode_buttons[0 if mode == "task" else 1].invoke()
    if mode == "task":
        assert set_events_of(view.model, "1") == ""
    settle(root)
    width, edges = root.winfo_reqwidth(), {}

    def look(part, names, fields):
        settle(root)
        body = view.parts[part]["body"]
        check_layout(view, body)
        assert len({w.winfo_rootx() for w in names}) == 1, part
        assert len({left_edge(w) for w in fields}) == 1, part
        edges[part] = left_edge(fields[0]) - body.winfo_rootx()
        assert root.winfo_reqwidth() <= width + view.px(4), part

    def names_of(parent):
        return [w for w in parent.winfo_children() if w.winfo_ismapped() and w.winfo_manager()
                == "grid" and int(w.grid_info()["column"]) == 0
                and int(w.grid_info()["columnspan"]) == 1
                and isinstance(w, (ttk.Label, ttk.Checkbutton))]

    look("scan", names_of(view.parts["scan"]["body"]),
         [view.tr_field.frame, view.left_field.frame])
    open_part(root, view, "mask_atlas")
    look("mask_atlas", names_of(view.parts["mask_atlas"]["body"]),
         [view.anatomy_choice.box, view.mask_choice.box, view.species_box, view.atlas_button])
    view.more1_button.invoke()
    settle(root)
    look("mask_atlas", names_of(view.more1), [view.label_mask.box, view.device_choice.box])
    view.more1_button.invoke()
    open_part(root, view, "preprocess")
    for kind, _text in window_steps._FILTERS:
        assert view.model.set_field("filter_kind", kind) == ""
        settle(root)
        assert view.keep_row.winfo_ismapped() == (kind != "none")
        two = [view.order_choice.box, view.filter_choice.box, view.peaks_button,
               view.motion_model.box, view.labels_button,
               view.step2_fields["smooth_mm"].frame, view.step2_fields["notch_center"].frame]
        if kind != "none":
            two.append(view.step2_fields["high" if kind == "low" else "low"].frame)
        look("preprocess", names_of(view.parts["preprocess"]["body"]), two)
    assert len({w.box.winfo_width() for w in (view.order_choice, view.filter_choice,
                                              view.motion_model)}) == 1
    shown_fields = [f.frame for f in view.step2_fields.values() if f.frame.winfo_ismapped()]
    assert len({f.winfo_width() for f in shown_fields}) == 1
    view.more_button.invoke()
    settle(root)
    look("preprocess", names_of(view.more), [view.step2_fields[n].frame for n in (
        "fd_limit", "radius_mm", "dvars_z", "before", "after")] + [view.reference_box,
                                                                  view.normalize_choice.box])
    view.more_button.invoke()
    open_part(root, view, "qc")
    look("qc", names_of(view.qc_form), list(view.qc_stages.values()))
    open_part(root, view, "output")
    look("output", names_of(view.parts["output"]["body"]),
         [f.frame for f in view.output_fields.values()])
    open_part(root, view, "preprocess")
    assert view.model.set_field("filter_kind", "high") == ""
    view.run_button.invoke()  # step 1 was never opened for a mask
    finish(root, view)
    assert view.model.can_show(), view.message2.cget("text")
    if view.parts["preprocess"]["go on"].winfo_ismapped():
        press(root, view, "preprocess")
    if view.model.open_part != "four":
        open_part(root, view, "four")
    if mode == "task":
        boxes = [c.box for c in view.glm_choices.values()] + [view.glm_p.frame]
        look("four", names_of(view.glm_form), boxes)
        view.glm_more_button.invoke()
        settle(root)
        look("four", names_of(view.glm_form) + names_of(view.glm_more),
             boxes + [view.glm_connectivity.box, view.glm_n_sim.frame])
    else:
        look("four", names_of(view.rest_form),  # without an atlas the three regions are away
             [c.box for c in view.rest_choices.values() if c.box.winfo_ismapped()]
             + [view.rest_radius.frame])
    assert max(edges.values()) - min(edges.values()) <= 1, edges


def test_run_says_what_it_requires(steps_window):
    """N7: the line stands at the gray Run and is gone with what was missing."""
    root, view, _ = steps_window()
    view.mode_buttons[0].invoke()
    settle(root)
    go_on = view.parts["scan"]["go on"]
    assert go_on.instate(["disabled"]) and go_on.tooltip_text == "Requires: events"
    assert set_events_of(view.model, "1") == ""
    settle(root)
    assert go_on.instate(["!disabled"]) and go_on.tooltip_text == ""
    open_part(root, view, "preprocess")
    view.step2_checks["notch_on"][0].invoke()
    settle(root)
    assert view.run_button.instate(["disabled"]) and view.run_need.winfo_ismapped()
    assert view.run_need.cget("text") == view.run_button.tooltip_text == "Requires: notch frequency"
    type_in(root, view.step2_fields["notch_center"], "0.1")
    assert view.run_button.instate(["!disabled"]) and not view.run_need.winfo_ismapped()
    check = view.step2_checks["label_signal"][0]
    assert check.tooltip_text == view.labels_need.cget("text") == "Requires: a label layer"
    open_part(root, view, "output")
    assert view.output_save.instate(["disabled"])
    assert "result of a step" in view.output_need.cget("text")


def test_the_atlas_button_works_before_the_mask(steps_window):
    """N5: with a fresh window; the line under "Brain mask" says that it is being made."""
    root, view, _ = steps_window()
    open_part(root, view, "mask_atlas")
    assert view.atlas_button.instate(["!disabled"])
    view._on_atlas(TEMPLATE)
    finish(root, view)
    name = view.atlas_button.cget("text")
    assert name != "Choose..." and view.model.atlas() is not None
    assert view.alignments["atlas"]["number"].cget("text") == "Requires: brain mask"
    assert view.alignments["atlas"]["auto"].tooltip_text == "Requires: brain mask"
    view._on_mask("niseg:unet/r1")
    view.refresh()
    assert view.mask_volume.cget("text") == "being made..."
    assert view.atlas_button.instate(["!disabled"])
    finish(root, view)
    assert "mm3" in view.mask_volume.cget("text") and view.atlas_button.cget("text") == name
    assert view.alignments["atlas"]["auto"].instate(["!disabled"])


def layers_in_menus(root, view):
    """The layers that the menus of mask and atlas name when a click opens them."""
    box, menu = view.mask_choice.box, view.atlas_menu
    root.tk.call("ttk::combobox::Post", box)
    listed = root.tk.splitlist(root.tk.call("%s.popdown.f.l" % box, "get", 0, "end"))
    root.tk.call("ttk::combobox::Unpost", box)
    menu.post(0, 0)
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1)]
    menu.unpost()
    settle(root)
    return tuple([t[7:] for t in texts if t.startswith("layer: ")] for texts in (listed, labels))


def test_the_menus_of_step_one_name_the_layers_of_now(steps_window, monkeypatch):
    """M1, M3: added, renamed or removed while step 1 is open; the choice stays, nothing is read."""
    root, view, api = steps_window()
    press(root, view, "scan")
    model, layers = view.model, api.layers
    assert model.open_part == "mask_atlas"
    assert layers_in_menus(root, view) == ([], [])
    lid = layers.put(*labels_in_view(api), "segment", {CSF: "CSF", VEIN: "vein"})
    assert layers_in_menus(root, view) == (["segment"], ["segment"])
    pick(view.mask_choice, "layer: segment")  # the entry that came is the one that is taken
    finish(root, view)
    assert model._loaded.master is not None, model.message1
    assert model.reset("mask") == ""  # a made mask is locked; the choice stays filled in
    menu = view.atlas_menu
    menu.invoke([menu.entrycget(i, "label") for i in range(menu.index("end") + 1)].index(
        "layer: segment"))
    finish(root, view)
    atlas = model.atlas()
    assert atlas is not None, model.message1

    def no(*_args, **_more):
        raise AssertionError("read or computed for a menu")

    def chosen():
        return (view.mask_choice.box.get(), view.mask_choice.box.tooltip_text,
                view.atlas_button.cget("text"))

    before = chosen()
    assert before == ("layer: segment",) * 3
    with monkeypatch.context() as patch:
        for owner, name in ((layers, "get_overlay_array"), (layers, "label_table"),
                            (model, "load_sources"), (model, "make_mask"),
                            (model, "choose_atlas"), (model, "changed")):
            patch.setattr(owner, name, no)
        other = layers.put(*labels_in_view(api), "segment")  # a second one of the same name
        assert layers_in_menus(root, view) == (["segment (1)", "segment (2)"],) * 2
        layers.items[other]["name"] = "vessels"
        assert layers_in_menus(root, view) == (["segment", "vessels"],) * 2
        layers.items[lid]["name"] = "old"
        assert layers_in_menus(root, view) == (["old", "vessels"],) * 2
        del layers.items[lid]  # the viewer removes its own layer
        assert layers_in_menus(root, view) == (["vessels"],) * 2
        assert chosen() == before
        assert model.atlas() is atlas and model.open_part == "mask_atlas"


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_no_short_text_is_cut_in_the_steps(steps_window, scaling):
    """T4: every text of the table at the usual width, under step 1, step 2 and in the status."""
    root, view, _ = steps_window(scaling)
    texts = [value for name, value in vars(window_model_analysis.Say).items() if name.isupper()]
    texts = [re.sub(r"%\.3g|%d", "1000", text).replace("%s", "Head Supine") for text in texts]
    for key, name in (("mask_atlas", "message1"), ("preprocess", "message2")):
        view.model.open_part = key
        view.refresh()  # step 1 looks for models and templates; the status line shows that work
        finish(root, view)
        assert not view.model.busy
        setattr(view.model, name, "\n".join(texts))
        view.refresh()
        settle(root)
        shows = [w for w in walk(view.parts[key]["body"]) if isinstance(w, ttk.Label)
                 and w.winfo_ismapped() and texts[0] in str(w.cget("text"))]
        assert shows, (key, name)
        for one in shows:
            assert all(text in one.cget("text") for text in texts)
            assert "(see Log)" not in one.cget("text")
        check_layout(view, view.parts[key]["body"])
    for text in texts:
        view.model.status = text
        view.refresh()
        settle(root)
        assert view.status.cget("text") == text
        assert view.status.winfo_reqwidth() <= view.status.winfo_width(), text
        assert view.status.winfo_reqheight() <= view.status.winfo_height(), text


def test_a_long_line_goes_to_the_log_of_the_viewer(steps_window):
    root, view, api = steps_window()
    line = "a reason that is long " * 12
    view.model.status = line
    view.refresh()
    view.refresh()
    assert view.status.cget("text").endswith("... (see Log)") and api.logged.count(line) == 1


def test_the_position_is_shown_and_a_change_asks_once(steps_window, monkeypatch):
    asked, answer = [], [False]

    def ask(title, text, **_more):
        asked.append(text)
        return answer[0]

    monkeypatch.setattr(window.messagebox, "askokcancel", ask)
    root, view, api = steps_window(kind=PositionAPI)
    model = view.model

    def look():
        view.position_tick()
        view.refresh()
        settle(root)
        return view.position.cget("text")

    model.open_part = "scan"
    assert look() == "Position: Head Supine (header)" and view.position.winfo_ismapped()
    assert "Change: Orientation panel of the viewer" in view.position.tooltip_text
    for part in ("mask_atlas", ""):  # below the list of scans, whatever part is open
        model.open_part = part
        assert look() == "Position: Head Supine (header)" and view.position.winfo_ismapped()
    api.view.space = "scanner"  # the viewer tells nothing of a change there
    api.events.emit("viewer_ready")
    with_mask(model)
    assert model._loaded.master is not None and not asked, model.message1
    api.position(TRUE)
    model.open_part = "scan"
    assert look() == "Position: Head Supine (header); viewer: Head Prone"
    look()
    assert len(asked) == 1 and "Head Prone" in asked[0] and "mask of the study: removed" in asked[0]
    assert model._loaded.master is not None  # not agreed: nothing is lost, nothing works
    assert view.tr_field.entry.instate(["disabled"])
    check_layout(view, view.parts["scan"]["body"])
    answer[0] = True
    view.parts["scan"]["reset"].invoke()
    settle(root)
    assert len(asked) == 2 and model._loaded.master is None and not model.position_waits()
    model.open_part = "scan"
    assert look() == "Position: Head Prone (header: Head Supine)" and len(asked) == 2


def test_confirm_is_gone_while_the_position_is_another(steps_window, monkeypatch):
    monkeypatch.setattr(window.messagebox, "askokcancel", lambda *_args, **_more: False)  # put off
    root, view, api = steps_window(kind=PositionAPI)
    monkeypatch.setitem(window_model.BRAIN_MM3, "mouse", (1.0, 2.0, "made"))  # not locked by itself
    model, part = view.model, view.parts["mask_atlas"]
    api.view.space = "scanner"  # the viewer tells nothing of a change there
    api.events.emit("viewer_ready")
    model.set_species("mouse")
    with_mask(model)
    model.open_part = "mask_atlas"

    def look():
        view.position_tick()
        view.refresh()
        settle(root)
        return part["go on"].winfo_ismapped(), part["body"].winfo_ismapped()

    assert look() == (True, True) and part["go on"].cget("text") == "Confirm"
    api.position(TRUE)
    part["go on"].invoke()  # pressed before the window looked at the viewer again
    refusal = model.position_refusal()
    assert refusal and model.status == refusal
    assert model._loaded.steps.open_step(model.key) == "mask"
    assert look() == (False, False) and part["closed"].cget("text") == refusal
    api.header()
    assert look() == (True, True) and not part["closed"].winfo_ismapped()
    part["go on"].invoke()
    settle(root)
    assert model._loaded.steps.open_step(model.key) != "mask", model.status


# -- against the real viewer API ----------------------------------------------

@pytest.fixture
def viewer(monkeypatch, tmp_path):
    """The model on the viewer_api of the installed brkraw-viewer with a loaded scan."""
    pytest.importorskip("brkraw_viewer")
    from brkraw_viewer.app.controller import viewer as viewer_module
    from brkraw_viewer.app.controller.viewer import ViewerController
    from brkraw_viewer.app.services import memory_limit, viewer_config
    from brkraw_viewer.app.workers import convert_worker
    from brkraw_viewer.app.workers.protocol import LoadVolumeRequest
    from brkraw_viewer.ui.main import MainWindow
    from brkraw_viewer.ui.tabs.extensions import window as extensions

    path = tmp_path / "study"
    install(monkeypatch, str(path), tmp_path)
    stand_ins(monkeypatch, tmp_path)
    data = series()

    def dataobj(reco_id, axis=None, frames=None, **kwargs):
        if frames is None:
            return data.copy()
        start, stop = frames.split(":")
        return data[..., int(start):int(stop or VOLUMES)].copy()

    scan = SimpleNamespace(image_info={1: {"num_cycles": VOLUMES, "dataobj": None}},
                           avail={1: SimpleNamespace(file_visu_pars={})}, get_dataobj=dataobj)
    cfg = viewer_config.default_viewer_config()
    monkeypatch.setattr(viewer_module, "load_viewer_config", lambda root=None: cfg)
    monkeypatch.setattr(memory_limit, "installed_memory", lambda: (64 * 1024**3, False))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(viewer_module.brkapi.hook, "resolve_hook", lambda name: {})
    monkeypatch.setattr(extensions, "load_viewer_hooks", lambda: [])
    monkeypatch.setattr(convert_worker, "_get_loader", lambda p: object())
    monkeypatch.setattr(convert_worker, "_ensure_hook_state",
                        lambda loader, sid, enable_hook: scan)
    monkeypatch.setattr(convert_worker, "_frame_axis_number", lambda s, r: 3)
    monkeypatch.setattr(convert_worker, "_resolve_affine_for_space",
                        lambda s, **kw: SPACES.get(kw.get("space"), SPACES["scanner"]) @ AFFINE)
    for store in (convert_worker._meta_cache, convert_worker._held_recos,
                  convert_worker._held_scans, convert_worker._held_hook_keys,
                  convert_worker._held_hook_data):
        store.clear()
    root = tk.Tk()
    model = None
    try:
        root.geometry("1280x900+0+0")
        ctrl = ViewerController()

        def submit(request):
            if isinstance(request, LoadVolumeRequest):
                out = []
                convert_worker._process_load_volume(request, SimpleNamespace(put=out.append))
                ctrl._on_volume_result(out[0])

        ctrl._worker = SimpleNamespace(submit=submit, log_queue=None, check_results=lambda: None)
        main = MainWindow(root, ctrl)
        root.update()
        ctrl.state.dataset.path = path
        ctrl.state.dataset.is_open = True
        ctrl.state.dataset.selected_scan_id = 12
        ctrl.state.dataset.selected_reco_id = 1
        ctrl._resolve_cycle_frames = lambda: VOLUMES
        main.tabs.select_tab("Viewer")
        root.update()
        ctrl._request_viewer_volume()
        end = time.monotonic() + 30
        while ctrl._viewer_volume is None:
            assert time.monotonic() < end, "the scan was not loaded"
            root.update()
            time.sleep(0.01)
        api = ctrl.viewer_api
        model = window_model.FmriModel(SimpleNamespace(viewer_api=api))
        model.attach()
        model.wait()
        model.load_sources()
        model.wait()
        assert model.set_tr("2", model.key) == ""  # "Continue" needs one
        yield root, model, api
    finally:
        if model is not None:
            model.close()
        for job in root.tk.splitlist(root.tk.call("after", "info")):
            root.tk.call("after", "cancel", job)
        root.destroy()
        if getattr(tk, "_default_root", None) is root:
            tk._default_root = None
        gc.collect()


def layers_named(api, name):
    return [layer for layer in api.layers.list_layers() if layer.name == name]


def real_step_one(model):
    with_mask(model)
    assert model._loaded.master is not None, model.message1
    go(model, "atlas")
    model.choose_atlas(TEMPLATE)
    model.wait()
    model.auto_atlas()
    model.wait()


def test_real_viewer_mask_and_atlas_layers(viewer):
    _root, model, api = viewer
    real_step_one(model)
    assert len(layers_named(api, "Brain mask")) == 1, model.message1
    real_step_one(model)
    assert len(layers_named(api, "Brain mask")) == 1
    (atlas,) = layers_named(api, "Atlas")
    table = api.layers.label_table(atlas.id)
    assert table[1]["name"] == "cortex" and table[2]["name"] == "thalamus"
    assert tuple(table[1]["rgb"]) == (255, 0, 0) and tuple(table[2]["rgb"]) == (0, 255, 0)


def known_move():
    """A shift and a turn of 10 degrees about z."""
    angle = np.deg2rad(10.0)
    out = np.eye(4)
    out[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    out[:3, 3] = (1.0, -0.5, 0.25)
    return out


def test_real_viewer_by_hand_there_and_back(viewer):
    root, model, api = viewer
    real_step_one(model)
    start = model._loaded.t2a["matrix"]
    move = known_move()
    turn = model._orient(model.key)[0]
    assert np.allclose(turn, SPACES[model._space()], atol=1e-6)
    moved = np.linalg.inv(turn) @ move @ turn @ start  # the viewer's matrix in subject_ras
    for step, expected, end in ((move, moved, "cancel"), (move, moved, "apply"),
                                (np.linalg.inv(move), start, "apply")):
        before = model._loaded.t2a["matrix"]
        model.by_hand("atlas")
        model.wait()
        assert model.hand is not None, model.message1
        layer = model.hand["layer"]
        assert api.registration.active == layer and api.derived_name == "Anatomy"
        api.registration.set_transform(layer, step)
        getattr(api.registration, end)()
        root.update()
        assert model.hand is None and api.registration.active is None
        assert api.derived_name is None and not layers_named(api, "Atlas (to move)")
        found = model._loaded.t2a["matrix"]
        if end == "cancel":
            assert found is before
        else:
            assert np.allclose(found, expected, atol=1e-6)


def test_real_viewer_shows_and_closes_the_result(viewer):
    _root, model, api = viewer
    model.set_mode("rest")
    assert model.set_tr("2", model.key) == ""
    go(model, "preprocess")
    model.run_preprocess()
    model.wait()
    assert model.can_show(), model.message2
    model.show_result()
    assert api.derived_name == "Preprocessed" and api.repetition_time == 2.0, model.message2
    model.close_result()
    assert api.derived_name is None


def test_real_viewer_keeps_the_map_on_top_after_a_derived_image(viewer):
    root, model, api = viewer
    real_step_one(model)
    model.set_mode("rest")
    go(model, "preprocess")
    model.run_preprocess()
    model.wait(60)
    model.run_qc()
    model.wait(60)
    model.open_part = "qc"
    model.changed()
    before = [layer.name for layer in api.layers.list_layers()]
    assert [name.split()[0] for name in before[-3:]] == ["Brain", "Atlas", "tSNR"], before
    api.show_derived(*api.layers.get_image(), name="Another program")
    root.update()
    api.close_derived()
    root.update()
    assert [layer.name for layer in api.layers.list_layers()] == before


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_real_viewer_label_signal(viewer, space):
    """A segment drawn in the real viewer, then moved by its transform: the voxels it covers."""
    root, model, api = viewer
    model.set_mode("rest")
    go(model, "preprocess")
    if api.view.space != space:
        api.view.space = space
        end = time.monotonic() + 30
        while model._not_yet(model.key) and time.monotonic() < end:
            root.update()
            time.sleep(0.01)
    shape, own, shown = model._grid(model.key)
    data = window_model._regrid(drawn(), AFFINE, shape, own).astype(np.int32)
    lid = api.layers.add_overlay(data, shown, name="segment", kind="label", editable=True)
    api.layers.set_label_name(lid, CSF, "CSF")
    assert (lid, "segment") in model.signal_layers()
    items, chosen = model.look_at_labels(lid)
    assert (CSF, "CSF") in items and chosen == [], model.message2
    model.choose_labels([CSF])
    kept = model._vals()["labels"]
    assert np.array_equal(window_model._regrid(kept["data"], kept["affine"], SHAPE, AFFINE),
                          np.where(drawn() == CSF, CSF, 0))
    way = np.eye(4)
    way[:3, 3] = shown[:3, 0]  # one voxel along the first shown axis
    api.registration.set_transform(lid, way)
    model.look_at_labels(lid)
    moved = model._vals()["labels"]["data"]
    assert np.array_equal(moved[1:], kept["data"][:-1]) and not np.array_equal(moved, kept["data"])
    model.run_preprocess()
    model.wait()
    assert model.can_show(), model.message2


def test_real_viewer_lists_the_rois_of_the_shown_image_only(viewer):
    """What the curves of a ROI rest on: an entry of the list does not name its image."""
    root, model, api = viewer
    shape, _own, shown = model._grid(model.key)
    where = {"axis": 2, "index": shape[2] // 2, "thickness": 3}
    data = np.random.default_rng(0).normal(100.0, 5.0, shape).astype(np.float32)
    ctrl = api._ctl
    ctrl.open_external(data, shown, name="other", keep_dataset=True)  # a file of its tab
    root.update()
    api.rois.add("rect", (2, 5, 3, 7), **where)
    (other,) = api.rois.list()
    # on this scan it would have as many voxels, so their number cannot tell
    assert window_model_analysis.roi_voxels(other, shape).sum() == other["n"] > 0
    api.close_external()
    dataset = ctrl.state.dataset
    dataset.selected_scan_id, dataset.selected_reco_id = 12, 1
    ctrl._request_viewer_volume()
    end = time.monotonic() + 30
    while ctrl._viewer_volume is None and time.monotonic() < end:
        root.update()
        time.sleep(0.01)
    assert model._shown_is(model.key) and api.rois.list() == [] and model._roi() is None
    added = api.rois.add("ellipse", (4.0, 5.0, 2.5, 3.0), **where)
    assert model._roi()["id"] == added
    assert window_model_analysis.roi_voxels(model._roi(), shape).sum() == model._roi()["n"] > 0


def test_real_viewer_tells_the_position(viewer):
    _root, model, api = viewer
    api._ctl.on_viewer_subject_change("Quadruped", "Head", "Prone")
    model.position_tick()
    assert window_model.viewer_position(model.app)[0] == ("Quadruped", "Head_Prone")
    assert model._loaded.position == ("Quadruped", "Head_Prone") and not model._position_unread
    assert "Head Prone (header: " in model.position_line()[0]


# -- the brain mask corrected in the viewer (mask-edit-reqs.md) ----------------------------

def test_edit_mask_replaces_make_after_using_the_preset(steps_window, monkeypatch):
    monkeypatch.setattr(window_model, "_niseg_settings",
                        lambda: {"model": "rat_v1", "device": "cpu"})
    root, view, _ = steps_window()
    press(root, view, "scan")
    assert view.mask_edit.cget("text") == "Make" and view.mask_edit.instate(["!disabled"])
    view.mask_edit.invoke()
    finish(root, view)
    assert view.model._loaded.master is not None and view.mask_edit.cget("text") == "Edit mask"


@pytest.mark.parametrize("scaling", [1.0, 96.0 / 72.0, 2.0])
def test_edit_of_the_mask_in_the_window(steps_window, monkeypatch, scaling):
    root, view, api = steps_window(scaling)
    root.event_generate("<Motion>", warp=True, x=0, y=0)  # no tooltip over the layout
    press(root, view, "scan")
    body = view.parts["mask_atlas"]["body"]
    assert view.mask_edit.winfo_ismapped() and view.mask_edit.instate(["disabled"])
    assert view.mask_edit.cget("text") == "Edit mask"
    assert view.mask_edit.why_tip.text == "Requires: brain mask"
    step_one(root, view)
    assert view.mask_edit.instate(["!disabled"]) and not view.mask_answer.winfo_ismapped()
    assert view.mask_edit.tooltip_text == "Paint the mask in the viewer with the Segment tool"
    check_layout(view, body)
    first = view.model._loaded.master
    view.mask_edit.invoke()
    settle(root)
    assert not view.mask_edit.winfo_ismapped() and view.mask_answer.winfo_ismapped()
    assert 'select "Brain mask (edit)"' in view.message1.cget("text")  # this viewer cannot
    assert "Use or Cancel" in view.message1.cget("text")
    for widget in (view.mask_choice.box, view.atlas_button, view.alignments["atlas"]["hand"]):
        assert widget.instate(["disabled"])
    check_layout(view, body)
    view.open_table()
    settle(root)
    other = view._table_rows[view.model._loaded.order[1]]["mode"]
    assert other.instate(["disabled"])
    assert other.why_tip.text == "Requires: end of the running work"
    view.mask_cancel.invoke()
    settle(root)
    assert other.instate(["!disabled"]) and other.why_tip.text == ""
    view.table.destroy()
    settle(root)
    assert view.mask_edit.winfo_ismapped() and view.model._loaded.master is first
    assert not view.mask_answer.winfo_ismapped()
    press(root, view, "mask_atlas")
    view.run_button.invoke()
    finish(root, view)
    assert view.model.can_show()
    open_part(root, view, "mask_atlas")
    assert view.mask_edit.instate(["!disabled"]) and view.mask_edit.cget("text") == "Edit mask"
    assert view.mask_edit.tooltip_text == "Paint the mask in the viewer with the Segment tool"
    view.mask_edit.invoke()
    (layer,) = api.layers.named("Brain mask (edit)")
    layer["data"][:4, :4, :2] = 1
    painted, asked, answer = layer["data"] > 0, [], [False]
    monkeypatch.setattr(window.messagebox, "askokcancel",
                        lambda title, text, **k: asked.append(text) or answer[0])
    view.mask_use.invoke()
    assert "Atlas to anatomy" in asked[0] and view.model.mask_edit
    assert "2  Preprocess" in asked[0] and view.model.can_show()
    assert view.model._loaded.master is first and np.array_equal(layer["data"] > 0, painted)
    assert asked[0].splitlines()[3:] == ["- " + line for line in view.model.edit_lost()]
    answer[0] = True
    view.mask_use.invoke()
    settle(root)
    assert np.array_equal(view.model._loaded.master.mask, painted) and view.model.hand is None
    assert not view.model.can_show()
    # a mask in force locks its choice, edited or not: the second line says why it is gray
    assert view.mask_choice.box.instate(["disabled"])
    assert view.mask_choice.tip.text == 'niseg: rat_v1, edited\nRequires: "Reset..." of step 1'


def test_the_question_about_painted_voxels(steps_window):
    """Case 11 with the real question: each button, Escape and the close button."""
    root, view, api = steps_window()
    step_one(root, view)
    first, other = view.model._loaded.master, view.model._loaded.order[1]
    view.mask_edit.invoke()
    (layer,) = api.layers.named("Brain mask (edit)")
    layer["data"][:4, :4, :2] = 1
    painted, seen = layer["data"] > 0, []

    def answered(answer):
        def look():
            box = view.edit_box
            if box is None or not box.winfo_viewable():
                root.after(20, look)
                return
            seen.append(sorted(box.buttons))
            assert not view.settle_edit() and view.edit_box is box  # asked once
            answer(box)

        view.scan_box.current(1)
        root.after(20, look)
        view._on_scan_chosen()
        view.edit_tick()
        settle(root)

    def escape(box):
        box.focus_force()
        box.update()
        box.event_generate("<Escape>")

    for stay in (lambda box: box.buttons["stay"].invoke(), escape,
                 lambda box: box.tk.eval(box.protocol("WM_DELETE_WINDOW"))):
        answered(stay)
        assert view.model.mask_edit and view.model.key != other
        assert view.model._loaded.master is first
        assert view.scan_box.get().startswith("12")
        (layer,) = api.layers.named("Brain mask (edit)")
        assert np.array_equal(layer["data"] > 0, painted)
    answered(lambda box: box.buttons["use"].invoke())
    assert view.model.key == other and np.array_equal(view.model._loaded.master.mask, painted)
    assert seen == [["discard", "stay", "use"]] * 4


def stroke(ctrl, lid, data, at=1):
    """One stroke of the Segment tool near a corner of the image, where no brain is."""
    editor = ctrl._paint_editor(lid, data)
    editor.begin_stroke()
    editor.stamp(2, at, 1, 1)
    ctrl._paint_stroke = {"layer": lid}
    ctrl.on_viewer_paint_release()


@pytest.mark.parametrize("space", ["subject_ras", "scanner", "raw"])
def test_real_viewer_paints_the_mask(viewer, space):
    """The layer is what the Segment tool paints, and a painted one goes away."""
    root, model, api = viewer
    ctrl = api._ctl
    api.view.space = space
    root.update()
    with_mask(model)
    first = model._loaded.master
    assert first is not None, model.message1

    def paint(at=1):
        model.edit_mask()
        assert model.mask_edit and model.hand["selected"], model.message1
        (layer,) = layers_named(api, "Brain mask (edit)")
        assert api.derived_name is not None
        target, data = ctrl._paint_target()
        assert target.id == layer.id == model.hand["layer"] and ctrl.viewer_paint_state()["target"]
        stroke(ctrl, layer.id, data, at)
        assert model.edit_painted()
        if "layers.add_overlay.keep" not in getattr(api, "features", ()):
            assert layer.id in ctrl._layer_dirty
        return layer.id, model.hand["voxels"].copy()

    lid, painted = paint()
    model.cancel_edit()
    root.update()
    assert model._loaded.master is first and not layers_named(api, "Brain mask (edit)")
    assert lid not in ctrl._layer_dirty and api.derived_name is None
    lid, painted = paint()
    assert painted.any() and model.use_mask()
    root.update()
    assert np.array_equal(model._loaded.master.mask, painted) and not ctrl._layer_dirty
    assert not layers_named(api, "Brain mask (edit)") and len(layers_named(api, "Brain mask")) == 1
    paint(3)
    ctrl._drop_layer_data(model.hand["layer"])
    ctrl._layers.remove(model.hand["layer"])
    model.edit_tick()
    assert model.hand is None and "the layer was removed" in model.status


def test_real_viewer_edit_with_a_file_underlay(viewer, tmp_path):
    """Segment must actually have a paint target on the anatomy grid."""
    import nibabel as nib

    root, model, api = viewer
    ctrl = api._ctl
    with_mask(model)
    path = tmp_path / "underlay.nii.gz"
    image, affine = api.layers.get_image(copy=False)
    fine = np.repeat(image, 2, axis=2)
    nib.save(nib.Nifti1Image(fine, affine @ np.diag([1, 1, 0.5, 1])), path)
    ctrl.set_underlay_file(path)
    root.update()
    assert ctrl._ul_file and ctrl._ul_visible
    saved = ctrl._ul_file, ctrl._ul_visible
    api.view.crosshair = (5, 7, 2)
    model.edit_mask()
    root.update()
    assert model.mask_edit and (ctrl._ul_file, ctrl._ul_visible) == saved
    target, data = ctrl._paint_target()
    assert target.id == model.hand["layer"] and data.shape == image.shape[:3]
    assert tuple(api.view.crosshair) == (5, 7, 2)
    stroke(ctrl, target.id, data)
    assert model.edit_painted()
    api.view.crosshair = (8, 10, 3)
    assert model.use_mask()
    root.update()
    assert (ctrl._ul_file, ctrl._ul_visible) == saved
    assert tuple(api.view.crosshair) == (8, 10, 3)


def test_real_viewer_space_changed_during_the_edit(viewer, monkeypatch):
    """Changing Space closes the anatomy. The model must ask about the painted voxels."""
    root, model, api = viewer
    ctrl = api._ctl
    with_mask(model)
    model.edit_mask()
    _layer, data = ctrl._paint_target()
    stroke(ctrl, model.hand["layer"], data)
    assert model.edit_painted()
    painted = model.hand["voxels"].copy()
    space, other = api.view.space, "raw" if api.view.space != "raw" else "scanner"
    answers = []
    if "layers.add_overlay.keep" not in getattr(api, "features", ()):
        answers = ["cancel", "discard"]  # legacy viewers also ask about unsaved layers
        monkeypatch.setattr(ctrl, "_ask_unsaved_labels", lambda names: answers.pop(0))
        try:
            api.view.space = other
        except Exception:  # noqa: BLE001 - the viewer may say so
            pass
        root.update()
        model.edit_tick()
        assert api.view.space == space and not model.edit_question() and model.mask_edit
    api.view.space = other
    root.update()
    model.edit_tick()
    assert answers == [] and model.edit_question() and not model.answer_edit("stay")
    end = time.monotonic() + 20
    while model.hand["layer"] is None or model.hand["back"]:
        assert time.monotonic() < end, (model.status, model.message1)
        root.update()
        model.edit_tick()
        time.sleep(0.01)
    assert len(layers_named(api, "Brain mask (edit)")) == 1 and model.edit_painted()
    assert np.array_equal(model.hand["voxels"], painted)
    assert model.use_mask() and np.array_equal(model._loaded.master.mask, painted)


def test_rename_a_condition_in_the_events_dialog(make, monkeypatch):
    """B2: all events of the condition at once; a name in use asks first."""
    root, view, _ = make()
    view.mode_buttons[0].invoke()
    view.edit_button.invoke()
    editor = view.editor
    editor.rows = [{"onset": float(t), "duration": 10.0, "trial_type": name}
                   for t, name in ((20, "a"), (40, "b"), (60, "a"))]
    editor.fill()
    asked, answer = [], [False]
    monkeypatch.setattr(window.messagebox, "askokcancel",
                        lambda *a, **kw: asked.append(a) or answer[0])

    def rename(to):
        editor.tree.selection_set("0")
        settle(root)
        editor.vars["condition"].set(to)
        editor.rename()
        return [row["trial_type"] for row in editor.rows]

    assert rename("light") == ["light", "b", "light"] and not asked
    assert rename("b") == ["light", "b", "light"] and len(asked) == 1
    answer[0] = True
    assert rename("b") == ["b", "b", "b"] and len(asked) == 2
    editor.ok()
    settle(root)
    assert [row["trial_type"] for row in view.model.events()] == ["b", "b", "b"]


# -- the widths of the steps and of the results panel: only the person changes them ------

SCALES = [1.0, 96.0 / 72.0, 2.0]
LONG = "A long message without an end, about a long/path/of/a/file " * 6


def widths(root, view):
    """(window, steps, panel) px."""
    return (root.winfo_width(), view.steps.winfo_width(),
            view.panel.winfo_width() if view.panel.winfo_ismapped() else 0)


def resize(root, width):
    root.geometry("%dx%d" % (width, 700))
    settle(root)


def drag(root, view, by):
    divider = view.divider
    divider.event_generate("<ButtonPress-1>", x=2, y=20, rootx=500)
    divider.event_generate("<B1-Motion>", x=2, y=20, rootx=500 + by, state=256)
    settle(root)


def fold_or_open(root, view):
    view.bar.invoke()
    settle(root)


def every_step(root, view, check):
    """Open every step, with its rare choices, and call ``check(key)``."""
    for key in view.parts:
        open_part(root, view, key)
        check(key)
        if key == "preprocess" and view.more_button.winfo_ismapped():
            view.more_button.invoke()
            settle(root)
            check(key + " more")
        if key == "output" and view.output_more_button.winfo_ismapped():
            view.output_more_button.invoke()
            settle(root)
            check(key + " more")


@pytest.mark.parametrize("scaling", SCALES)
@pytest.mark.parametrize("opened", [False, True])
def test_no_button_step_or_text_changes_a_width(steps_window, scaling, opened):  # noqa: F811
    root, view, _ = steps_window(scaling)
    if opened:
        fold_or_open(root, view)
    before = widths(root, view)

    def same(what):
        assert widths(root, view) == before, what

    for button in view.mode_buttons:
        button.invoke()
        finish(root, view)
        same(button.cget("text"))
    view.mode_buttons[0].invoke()
    finish(root, view)
    every_step(root, view, same)
    view.mode_buttons[1].invoke()
    finish(root, view)
    open_part(root, view, "mask_atlas")
    step_one(root, view)  # runs: a mask, an atlas, an alignment, and their pictures
    same("step 1")
    view.model.status = LONG
    view.model.note = LONG
    view.refresh()
    settle(root)
    same("long text")
    view.scan_box.current(1)
    view._on_scan_chosen()
    finish(root, view)
    same("another scan")
    if not opened:
        fold_or_open(root, view)
        assert view.steps.winfo_width() == before[1], "Results open"
        fold_or_open(root, view)
        same("Results close")


@pytest.mark.parametrize("scaling", SCALES)
def test_results_opened_in_a_wide_window(steps_window, scaling):  # noqa: F811
    """The fault of the trial: the steps were held wide and the panel was cut."""
    root, view, _ = steps_window(scaling)
    start = view.steps.winfo_width()
    bar = view.bar.winfo_width()
    resize(root, root.winfo_width() + view.px(300))
    wide = view.steps.winfo_width()
    assert wide == start + view.px(300)
    fold_or_open(root, view)
    assert widths(root, view) == (wide + bar + view.px(508), wide, view.px(508))
    drag(root, view, start - wide)  # they can be made narrow again
    assert widths(root, view)[1:] == (start, view.px(508) + wide - start)


@pytest.mark.parametrize("scaling", SCALES)
def test_the_divider(steps_window, scaling):  # noqa: F811
    root, view, _ = steps_window(scaling)
    fold_or_open(root, view)
    width, steps, panel = widths(root, view)
    drag(root, view, 40)
    assert widths(root, view) == (width, steps + 40, panel - 40)
    drag(root, view, 100000)
    assert widths(root, view)[2] == view.px(320)
    drag(root, view, -100000)
    assert widths(root, view)[1] == view._least_steps()
    assert view.bar.winfo_ismapped()


@pytest.mark.parametrize("scaling", SCALES)
def test_a_narrow_window_takes_from_the_panel_first(steps_window, scaling):  # noqa: F811
    root, view, _ = steps_window(scaling)
    fold_or_open(root, view)
    width, steps, panel = widths(root, view)
    bar = view.bar.winfo_width()
    resize(root, width - (panel - view.px(320)))
    assert widths(root, view)[1:] == (steps, view.px(320))
    least = view._least_steps()
    resize(root, least + bar + view.px(320))
    assert widths(root, view)[1:] == (least, view.px(320))
    assert view.panel.winfo_rootx() + view.panel.winfo_width() == (
        view.area.winfo_rootx() + view.area.winfo_width())  # nothing is cut at the right
    resize(root, width)
    assert widths(root, view) == (width, steps, panel)


@pytest.mark.parametrize("scaling", SCALES)
def test_nothing_is_cut_at_the_smallest_width_of_the_steps(steps_window, scaling):  # noqa: F811
    root, view, _ = steps_window(scaling)
    view.mode_buttons[1].invoke()
    step_one(root, view)
    resize(root, view._least_steps() + view.bar.winfo_width())
    every_step(root, view,
               lambda key: check_layout(view, view.parts[key.split()[0]]["body"]))


@pytest.mark.parametrize("scaling", SCALES)
def test_the_smallest_width_holds_the_rows_in_the_font(steps_window, scaling):  # noqa: F811
    """Not one number for every font: the title of a step, its mark, its word and "Reset..." are
    in it, though "Reset..." is hidden when the window opens, and lines that wrap are not."""
    root, view, _ = steps_window(scaling)
    least = view._least_steps()
    assert view.px(330) <= least <= view._start
    head = view.parts["mask_atlas"]
    row = sum(head[name].winfo_reqwidth() for name in ("title", "dot", "reset"))
    assert least > row + view.bold.measure("look at it") + view.scrollbar_width
    assert not head["reset"].winfo_ismapped()  # what was hidden is hidden again
    assert not view.mask_answer.winfo_manager()
    before = view._measure_rows()
    view.model.status = view.model.note = LONG
    view.refresh()
    settle(root)
    assert view._measure_rows() == before
    settle(root)
    assert all(int(str(w.cget("wraplength"))) > view.px(100) for w, _ in view._wrapped)
    font = tkfont.Font(root=root, name="TkDefaultFont", exists=True)
    font.configure(size=font.cget("size") * 2)
    view.bold.configure(size=font.cget("size"))
    settle(root)
    assert view._measure_rows() > before


@pytest.mark.parametrize("scaling", SCALES)
def test_the_set_width_stays(steps_window, scaling):  # noqa: F811
    root, view, _ = steps_window(scaling)
    fold_or_open(root, view)
    drag(root, view, 60)
    resize(root, root.winfo_width() + 90)
    kept = widths(root, view)

    fold_or_open(root, view)
    assert view.steps.winfo_width() == kept[1]
    fold_or_open(root, view)
    assert widths(root, view) == kept
    view.mode_buttons[1].invoke()
    finish(root, view)
    step_one(root, view)
    view.model.status = LONG
    view.refresh()
    view.scan_box.current(1)
    view._on_scan_chosen()
    finish(root, view)
    assert widths(root, view) == kept
    fold_or_open(root, view)
    for by in (80, -50):  # closed: the edge of the window changes the steps
        width, steps, _ = widths(root, view)
        resize(root, width + by)
        assert widths(root, view) == (width + by, steps + by, 0)


def test_the_window_starts_with_the_width_of_the_steps(make, monkeypatch):  # noqa: F811
    """The viewer asks for 24 px more than the view does, at least 360; and it gives a window
    that is opened again the size it had."""
    root, view, _ = make()
    start = view._start
    bar = view.bar.winfo_width()
    assert view.steps.winfo_width() == start
    app = view._app
    for former_panel in (False, True):
        former = app.fmri_window_width  # read here: a new window writes its own
        top = tk.Toplevel(root)
        top.columnconfigure(0, weight=1)
        top.rowconfigure(0, weight=1)
        tab = window.FmriWindowHook().build_tab(top, app)
        tab.grid(row=0, column=0, sticky="nsew")
        top.update_idletasks()
        asked = max(tab.winfo_reqwidth() + 24, 360)
        other = former if former_panel else asked
        assert other > start + bar
        top.geometry("%dx600" % other)
        tab.fmri_window.model.wait()
        settle(root)
        settle(root)
        assert (top.winfo_width(), tab.fmri_window.steps.winfo_width()) == (start + bar, start)
        top.geometry("%dx600" % other)  # corrected once: the same width again is the person's
        settle(root)
        assert top.winfo_width() == other
        top.geometry("%dx600" % (start + bar))
        settle(root)
        if not former_panel:
            tab.fmri_window.bar.invoke()
            settle(root)
            assert app.fmri_window_width > start + bar  # closed with the panel open
        top.destroy()
        settle(root)


@pytest.mark.parametrize("old_event", [False, True])
@pytest.mark.parametrize("ender", ["made", "mouse", "key", "time", "other width"])
def test_after_the_opening_every_width_is_the_persons(  # noqa: F811
        make, monkeypatch, ender, old_event):
    """A width equal to the viewer's default or to the width of the last time stays.

    ``old_event``: two sizes are set one after the other before the events are read, and an event
    with the first one comes when the window has the second. It neither corrects nor ends."""
    root, view, _ = make()
    app, start, bar = view._app, view._start, view.bar.winfo_width()
    monkeypatch.setattr(window, "_OPENING_MS", 500 if ender == "time" else 600000)
    for former_width in (False, True):
        app.fmri_steps_width, app.fmri_window_width = start, start + bar + 100
        top = tk.Toplevel(root)
        top.columnconfigure(0, weight=1)
        top.rowconfigure(0, weight=1)
        tab = window.FmriWindowHook().build_tab(top, app)
        tab.grid(row=0, column=0, sticky="nsew")
        top.update_idletasks()
        default = max(tab.winfo_reqwidth() + 24, 360)  # the viewer's, for a new window
        former = start + bar + 100
        # what the window has while it opens: corrected once, not the viewer's own, or as asked
        opened = {"made": former if former_width else default,
                  "other width": start + bar + 57}.get(ender, start + bar)
        assert ender != "other width" or opened not in (default, former, start + bar)
        if old_event:
            top.geometry("%dx600" % (default if opened == former else former))
            for old in (default, former, start + bar + 31):
                tab.fmri_window.area.event_generate("<Configure>", width=old, height=600)
            assert tab.fmri_window._new_window
        top.geometry("%dx600" % opened)
        tab.fmri_window.model.wait()
        settle(root)
        settle(root)
        shown = tab.fmri_window
        kept = opened if ender == "other width" else start + bar
        assert (top.winfo_width(), shown.steps.winfo_width()) == (kept, kept - bar)
        if ender == "time":
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                root.update()
                time.sleep(0.02)
        elif ender in ("mouse", "key"):
            if old_event:
                shown.area.event_generate("<Configure>", width=default, height=600)
            assert shown._new_window
            shown.steps.focus_force()
            root.update()
            if ender == "mouse":
                shown.steps.event_generate("<ButtonPress-1>", x=1, y=1)
            else:
                shown.steps.event_generate("<KeyPress>", keysym="a")
            root.update()
        assert start + bar not in (default, former)
        for other in ((former, default) if former_width else (default, former)):
            top.geometry("%dx600" % other)
            settle(root)
            assert (top.winfo_width(), shown.steps.winfo_width()) == (other, other - bar)
        if old_event:
            for other in (start + bar + 57, default, former):  # the last one stays
                top.geometry("%dx600" % other)
            settle(root)
            assert (top.winfo_width(), shown.steps.winfo_width()) == (former, former - bar)
        top.destroy()
        settle(root)


def test_a_long_scan_name_is_whole_on_hover(make):  # noqa: F811
    _root, view, _ = make()
    assert view.scan_box.tooltip_text == view.scan_box.get() != ""


def test_the_low_line_of_the_spectrum_has_its_own_scale(steps_window):
    """S6: after a large drift "after" is read on a scale of its own, and the plot says so."""
    root, view, _ = steps_window()
    view.mode_buttons[1].invoke()
    go(view.model, "preprocess")
    settle(root)
    view.preview_button.invoke()
    finish(root, view)
    data = dict(view.model.preview_data)
    width = view.preview_canvas.get_tk_widget().winfo_width()
    freqs = np.asarray(data["freqs"])
    after = np.full(freqs.size, 2.0)
    for drift, names in ((1000.0, ["before (left scale)", "after (right scale)"]),
                         (1.0, ["before", "after"])):
        before = np.full(freqs.size, 2.0)
        before[1] *= drift
        view._draw_preview(dict(data, power_before=before, power_after=after), width)
        finish(root, view)
        axes = view.preview_canvas.figure.axes
        assert len(axes) == (3 if drift > 1 else 2)
        assert [t.get_text() for t in axes[0].get_legend().get_texts()] == names
        low = axes[-1] if drift > 1 else axes[0]
        np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), before[1:])
        np.testing.assert_array_equal(low.lines[-1].get_ydata(), after[1:])
        if drift > 1:
            assert low.get_ylim()[1] < 10.0
