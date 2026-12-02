"""fMRI tab layout: pinned tab row, shared bottom bar (progress, status, Run, Cancel, hint, Log), log routing."""
import pytest

from test_viewer_hook import TR, FakeApp, LabelAPI, make_data
from brkraw_fmri import viewer


def _build(tmp_path, api_cls=LabelAPI):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    app = FakeApp(tmp_path)
    app.viewer_api = api_cls(make_data(), tmp_path)
    tab = viewer.hook.build_tab(root, app)
    tab.pack(fill="both", expand=True)
    root.geometry("560x640")
    root.update()
    return root, tab, app


class LogAPI(LabelAPI):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.lines, self.opened = [], 0

    def log(self, text, level="info"):
        self.lines.append((text, level))

    def open_log(self):
        self.opened += 1


def _select(root, v, title):
    nb = v["notebook"]
    for t in nb.tabs():
        if nb.tab(t, "text") == title:
            nb.select(t)
            root.update()
            return
    raise KeyError(title)


def test_bottom_bar_and_tab_row_are_fixed(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        nb = v["notebook"]
        bar_y, row_y = set(), set()
        for t in nb.tabs():
            _select(root, v, nb.tab(t, "text"))
            bar_y.add(v["bottom_bar"].winfo_rooty())
            row_y.add((nb.winfo_rooty(), nb.winfo_y()))
        assert len(bar_y) == 1 and len(row_y) == 1
        before = v["bottom_bar"].winfo_rooty() - root.winfo_rooty()
        gap0 = root.winfo_height() - (v["bottom_bar"].winfo_rooty() - root.winfo_rooty())
        root.geometry("560x800")
        root.update()
        gap1 = root.winfo_height() - (v["bottom_bar"].winfo_rooty() - root.winfo_rooty())
        assert before > 0 and abs(gap0 - gap1) <= 2  # stays on the bottom edge
        assert v["bottom_bar"].winfo_rooty() + v["bottom_bar"].winfo_height() <= root.winfo_rooty() + root.winfo_height()
    finally:
        root.destroy()


def test_tall_content_scrolls_in_middle_area(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        root.geometry("560x420")
        _select(root, v, "Preprocess")
        canvas, bar = v["tab_scroll"]("Preprocess")
        root.update()
        x0, x1 = bar.get()
        assert x1 - x0 < 1.0
        assert int(canvas.cget("height")) < canvas.bbox("all")[3]
    finally:
        root.destroy()


def test_run_in_two_subtabs_reports_to_one_progress_bar(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        v["tr_var"].set(str(TR))
        _select(root, v, "Preprocess")
        assert v["shared_run"].cget("text") == "Run"
        _select(root, v, "QC")
        assert v["shared_run"].cget("text") == "Run QC"
        v["shared_run"].invoke()
        assert ctl.running == "QC"
        bars = [w for w in _walk(tab) if w.winfo_class() == "TProgressbar"]
        assert bars == [v["shared_bar"]]
        ctl.wait()
        root.update()
        _select(root, v, "Preprocess")
        v["pp"]["order"].set("1")
        v["shared_run"].invoke()
        assert ctl.running == "Preprocess"
        ctl.wait()
        root.update()
        assert [w for w in _walk(tab) if w.winfo_class() == "TProgressbar"] == [v["shared_bar"]]
    finally:
        root.destroy()


def _walk(w):
    yield w
    for c in w.winfo_children():
        yield from _walk(c)


def test_mask_tooltip_and_log_lines(tmp_path):
    root, tab, app = _build(tmp_path, LogAPI)
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        tip = v["mask_tooltip"].tooltip_text
        assert "run only inside the mask" in tip
        for key, word, text in (("save_button", "output folder", "Save all results..."),
                                ("mask_tooltip", "inside", "Mask"),
                                ("mask_value_label", "non-zero", "Mask value"),
                                ("atlas_label", "region", "Atlas (ROIs)"),
                                ("marker_label", "bands", "Plot markers")):
            assert str(v[key].cget("text")) == text
            assert word in v[key].tooltip_text
        assert v["log_button"].winfo_manager() == "grid"
        v["log_button"].invoke()
        assert app.viewer_api.opened == 1
        ctl.tr = TR
        ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
        ctl.run_qc({})
        ctl.wait()
        root.update()
        texts = [t for t, _l in app.viewer_api.lines]
        assert any(t.startswith("QC done") for t in texts)
    finally:
        root.destroy()


def test_log_falls_back_without_viewer_log(tmp_path, caplog):
    root, tab, _app = _build(tmp_path)  # LabelAPI has no log / open_log
    try:
        v, ctl = tab.fmri_vars, tab.fmri_controller
        assert v["log_button"].winfo_manager() == ""
        with caplog.at_level("INFO", logger="brkraw_fmri"):
            ctl.log("hello")
        assert "hello" in caplog.text
    finally:
        root.destroy()
