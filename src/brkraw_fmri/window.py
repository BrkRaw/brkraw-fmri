"""The fMRI window of brkraw-viewer (Tk only). :mod:`brkraw_fmri.window_model` knows and does.

The body of a part is a method of :class:`FmriWindow` named in :data:`BODIES` under the
``body`` of the part; a part without one says "Not built yet".
"""
from __future__ import annotations

import logging
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import paradigm
from .window_analysis import AnalysisBodies
from .window_model import PARTS, FmriModel, events_text, renamed_events
from .window_model_analysis import Say, short
from .window_model_output import NOT_FINISHED
from .window_output import OutputBody
from .window_quality import QualityBodies
from .window_rest import RestBodies
from .window_steps import BORDER, EDGE, ENTRY, GROUP, ROW, UNIT, StepBodies

logger = logging.getLogger(__name__)

__all__ = ["FmriWindowHook", "hook", "FmriWindow", "BODIES", "DOTS"]

#: The only fixed colors: the dots, and red for the border of a wrong entry.
DOTS = {"white": "#ffffff", "blue": "#2a78d6", "green": "#14a514", "orange": "#e09a00"}
_DOT_EDGE, _WRONG = "#444444", "#c62828"
#: body name of a part -> the method that fills its frame.
BODIES = {"scan": "_scan_body", "mask_atlas": "_mask_atlas_body",
          "preprocess": "_preprocess_body", "qc": "_qc_body", "four": "_four_body",
          "output": "_output_body"}

# sizes in px at 96 dpi
_FRAMES = 6  # but these are screen pixels: the frames around a wrapped line
# and what is left and right of the body of a part, screen pixels too: the padding of the list
# (8 + 2), the border and padding of the box of the part (6 + 6), the left padding of the body
_AROUND = 26
_RIGHT = 8  # of those, what is right of the body: the list (2) and the box of the part (6)
_STEPS, _STEPS_MIN, _PANEL, _PANEL_MIN, _LIST_HEIGHT = 384, 330, 508, 320, 430
_POLL_MS = 100
_OPENING_MS = 1000  # once shown this long, every width of the window is the person's
_NAMED = 12  # scans the question before closing names; more of them would not fit a screen
_MODES = {"task": "Task", "rest": "Rest"}


class _Tooltip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget, self.text, self.window = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)
        widget.bind("<Destroy>", self.hide)
        widget.tooltip_text = text  # type: ignore[attr-defined]

    def say(self, text: str) -> None:
        self.text = self.widget.tooltip_text = text  # type: ignore[attr-defined]

    def show(self, event: Any) -> None:
        self.hide()
        if not self.text:
            return
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry("+%d+%d" % (event.x_root + 12, event.y_root + 12))
        ttk.Label(self.window, text=self.text, relief="solid", padding=4,
                  wraplength=self.widget.winfo_screenwidth() // 3).pack()

    def hide(self, _event: Any = None) -> None:
        if self.window is not None:
            try:
                self.window.destroy()
            except tk.TclError:
                pass
            self.window = None


class _Field:
    """An entry that is taken on Return or when it loses the focus.

    A wrong text stays, with a red border, until it is corrected or another scan is shown.
    """

    def __init__(self, parent: tk.Misc, apply: Callable[[str, Optional[str]], str],
                 report: Callable[[], None], background: str) -> None:
        self.apply, self.report, self.background = apply, report, background
        self.key: Optional[str] = None
        self.shown = ""
        self.error = ""
        self.var = tk.StringVar(parent)
        self.frame = tk.Frame(parent, highlightthickness=2, background=background)
        self.entry = ttk.Entry(self.frame, textvariable=self.var, width=ENTRY)
        self.entry.pack()
        self.tip = _Tooltip(self.entry, "")
        self._border(background)
        for sequence in ("<Return>", "<KP_Enter>", "<FocusOut>"):
            self.entry.bind(sequence, self.commit)

    def _border(self, color: str) -> None:
        self.frame.configure(highlightbackground=color, highlightcolor=color)

    def show(self, text: str, key: Optional[str], free: bool = True, why: str = "") -> None:
        """``free`` False: the step is locked, the entry is gray and shows what was used; the
        tooltip says ``why``."""
        self.tip.say("" if key and free else why)
        if free and key == self.key and (self.error or self.var.get() != self.shown):
            return  # what the person typed stays
        self.key, self.shown, self.error = key, text, ""
        self.var.set(text)
        self._border(self.background)
        self.entry.state(["!disabled"] if key and free else ["disabled"])

    def commit(self, _event: Any = None) -> None:
        if not self.entry.winfo_exists():
            return
        text = self.var.get()
        self.error = ""
        if text != self.shown:
            before, self.shown = self.shown, text  # so that the refresh writes the taken value
            self.error = self.apply(text, self.key)
            if self.error:
                self.shown = before
        self._border(_WRONG if self.error else self.background)
        self.report()


class _BeforeClosing:
    """Asks before the viewer closes the window while results are not saved.

    The viewer knows nothing of it: what it registered or has for closing is wrapped here, runs
    unchanged when nothing is unsaved or the user agrees, and is given back by :meth:`release`.
    """

    _QUIT = "::tk::mac::Quit"  # Cmd+Q on a Mac

    def __init__(self, view: "FmriWindow", app: Any) -> None:
        self.view, self.question = view, None
        self._ask_id: Optional[str] = None
        self._study_closes = False
        self.main = main = view.root._root()
        self._former = str(main.tk.call("wm", "protocol", main, "WM_DELETE_WINDOW"))
        main.protocol("WM_DELETE_WINDOW", self._on_main)
        self._ours = str(main.tk.call("wm", "protocol", main, "WM_DELETE_WINDOW"))
        self._quit, self._quit_wrapped = "", False
        if main.tk.call("info", "commands", self._QUIT):
            self._quit = "::brkraw_fmri_former_quit"
            main.tk.call("rename", self._QUIT, self._quit)
        if self._quit or main.tk.call("tk", "windowingsystem") == "aqua":
            main.tk.createcommand(self._QUIT, self._on_quit)
            self._quit_wrapped = True
        # the viewer's manager of extension windows: it closes this one alone, or with the study
        self.windows = getattr(getattr(app, "_view", None), "extensions", None)
        self._wrapped: Dict[str, Tuple[Any, Any]] = {}
        for name, wrapper in (("close", self._on_window), ("set_data_open", self._on_data)):
            if callable(getattr(self.windows, name, None)):
                self._wrapped[name] = getattr(self.windows, name), wrapper
                setattr(self.windows, name, wrapper)

    # -- the program ----------------------------------------------------------

    def _on_main(self) -> None:
        self._close_main(self._former)

    def _on_quit(self) -> None:
        self._close_main(self._quit)

    def _close_main(self, former: str) -> None:
        if not self.view.closed and not self.agreed():
            return
        if former:
            self.main.tk.eval(former)
        else:
            self.main.destroy()

    # -- this window, by itself or with the study -------------------------------

    def _is_ours(self, name: str) -> bool:
        return not self.view.closed and (
            self.windows.get_window(name) is self.view.root.winfo_toplevel())

    def _on_window(self, name: str) -> None:
        if self._is_ours(name) and (self._study_closes or not self.agreed()):
            return
        self._wrapped["close"][0](name)

    def _on_data(self, is_open: bool) -> None:
        """No study is open any more: the viewer closes this window. With unsaved work it stays,
        and the question comes once the viewer has done its part, if no other study is open then."""
        was_open = getattr(self.windows, "_data_open", True)
        model = self.view.model
        self._study_closes = not is_open and not self.view.closed and bool(
            model.edit_painted() or model.unsaved())
        try:
            self._wrapped["set_data_open"][0](is_open)
        finally:
            stays, self._study_closes = self._study_closes, False
        if stays and was_open and self._ask_id is None:
            self._ask_id = self.view.root.after(10, self._study_closed)

    def _study_closed(self) -> None:
        self._ask_id = None
        if not getattr(self.windows, "_data_open", False):
            for name in self.windows.open_names():
                if self._is_ours(name):
                    self.windows.close(name)

    # -- the question -----------------------------------------------------------

    def agreed(self) -> bool:
        """Whether the window can close: nothing is unsaved, or the user says so."""
        if self.question is not None:  # asked already: closing again is no answer
            self.question.lift()
            return False
        if self.view.edit_box is not None or self.view.model.edit_painted():
            if not self.view.settle_edit():
                return False
        names = self.view.model.unsaved()
        return not names or self._ask(names)

    def _ask(self, names: List[str]) -> bool:
        view, answer = self.view, []
        box = self.question = tk.Toplevel(view.root)
        box.title("Unsaved fMRI results")
        box.resizable(False, False)
        names = sorted(names, key=lambda name: NOT_FINISHED not in name)  # those first
        lines = ["The results of these scans were not saved. They are lost if the fMRI window "
                 "closes now:", ""] + ["- " + name for name in names[:_NAMED]]
        rest = names[_NAMED:]
        if rest:
            waiting = sum(NOT_FINISHED in name for name in rest)
            lines.append("and %d more, %s" % (len(rest), (
                "%d of them not finished and cannot be saved yet" % waiting) if waiting
                else "all of them finished"))
        if view.model.saving:
            lines += ["", "A Save is still running: what it writes may be incomplete if you "
                          "close now."]
        box.text = ttk.Label(box, text="\n".join(lines), justify="left",  # type: ignore[attr-defined]
                             wraplength=view.px(400), padding=12)
        box.text.grid(row=0, column=0, columnspan=2, sticky="w")

        def close() -> None:
            answer.append(True)
            box.destroy()

        box.close = ttk.Button(box, text="Close without saving",  # type: ignore[attr-defined]
                               command=close)
        box.close.grid(row=1, column=0, sticky="e", padx=4, pady=(0, 12))
        box.back = ttk.Button(box, text="Go back", command=box.destroy)  # type: ignore[attr-defined]
        box.back.grid(row=1, column=1, padx=(4, 12), pady=(0, 12))
        box.columnconfigure(0, weight=1)
        box.back.bind("<Return>", lambda e: box.destroy())
        box.close.bind("<Return>", lambda e: close())
        box.bind("<Escape>", lambda e: box.destroy())
        box.protocol("WM_DELETE_WINDOW", box.destroy)
        try:
            over = view.root.winfo_toplevel()
            if over.winfo_viewable():  # over a minimized window it would not be seen
                box.transient(over)
                box.geometry("+%d+%d" % (over.winfo_rootx() + view.px(30),
                                         over.winfo_rooty() + view.px(60)))
            box.lift()
            box.back.focus_set()
            box.wait_visibility()
            box.grab_set()
        except tk.TclError:  # without a grab it is still a question
            logger.debug("the question has no grab", exc_info=True)
        try:
            if box.winfo_exists():
                view.root.wait_window(box)
        except tk.TclError:
            logger.debug("the question is gone", exc_info=True)
        finally:
            self.question = None
        return bool(answer)

    # -- giving back --------------------------------------------------------------

    def release(self) -> None:
        """What was wrapped is as before; a wrapper that somebody wrapped again only passes on."""
        main = self.main
        if self._ask_id is not None:
            self.view.root.after_cancel(self._ask_id)
            self._ask_id = None
        for name, (former, wrapper) in self._wrapped.items():
            if vars(self.windows).get(name) == wrapper:
                setattr(self.windows, name, former)
        try:
            if str(main.tk.call("wm", "protocol", main, "WM_DELETE_WINDOW")) == self._ours:
                main.tk.call("wm", "protocol", main, "WM_DELETE_WINDOW", self._former)
                main.deletecommand(self._ours)
            if self._quit_wrapped:
                self._quit_wrapped = False
                main.tk.deletecommand(self._QUIT)
                if self._quit:
                    main.tk.call("rename", self._quit, self._QUIT)
        except tk.TclError:
            logger.debug("the main window is gone", exc_info=True)


class FmriWindow(StepBodies, QualityBodies, AnalysisBodies, RestBodies, OutputBody):
    """One window: :attr:`root` is the frame the viewer shows, :attr:`model` what it knows."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        self.root = ttk.Frame(parent)
        self.root.fmri_window = self  # type: ignore[attr-defined]
        self.model = FmriModel(app)
        self.scale = float(self.root.tk.call("tk", "scaling")) / (96.0 / 72.0)
        style = ttk.Style(self.root)
        self.background = (style.lookup("TFrame", "background")
                           or self.root.winfo_toplevel().cget("background"))
        style.configure("FmriThin.Horizontal.TProgressbar", thickness=self.px(6))
        self.bold = tkfont.Font(root=self.root, name="TkDefaultFont", exists=True).copy()
        self.bold.configure(weight="bold")
        self.parts: Dict[str, Dict[str, Any]] = {}
        self.table: Optional[tk.Toplevel] = None
        self.editor: Optional[_EventsEditor] = None
        self._table_rows: Dict[str, Dict[str, Any]] = {}
        self._keys: List[str] = []
        self._wrapped: List[Tuple[ttk.Label, int]] = []
        self._column = self.px(_STEPS)
        self._set_steps = self._column  # the steps as the person set them, panel open
        self._set_panel = self.px(_PANEL)  # the panel as the person set it
        self._opened_at = 0  # the width the panel got when it was opened
        self._rows_need = 0  # the width below which a row that does not wrap is cut
        self._drag: Optional[Tuple[int, int]] = None
        self._granted = 0
        self._moved_from: Optional[int] = None
        self._poll_id: Optional[str] = None
        self._fit_id: Optional[str] = None
        self._panel_id: Optional[str] = None
        self._opening_id: Optional[str] = None
        self._spinning = False
        self.closed = False
        self._init_step_state()
        self._init_glm_state()
        self._build_top()
        self._build_parts()
        self._build_bottom()
        self._build_results()
        self._wrap_lines(self._column)  # before any text can widen the window
        for label, _ in self._wrapped:  # again where the layout puts a line, or moves it
            if str(label).startswith(str(self.inner) + "."):
                for event in ("<Configure>", "<Map>"):
                    label.bind(event, lambda _: self._fit_later(), add="+")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.root.bind("<Destroy>", self._on_destroy)
        self._bind_wheel()
        self.model.on_change = self.refresh
        self.model.attach()
        self.refresh()
        self._measure_steps(app)
        self.before_closing = _BeforeClosing(self, app)
        self._poll()

    def px(self, value: float) -> int:
        """``value`` px at 96 dpi on this screen."""
        return int(round(value * self.scale))

    def screen_width(self) -> int:
        return self.root.winfo_screenwidth()

    # -- building -------------------------------------------------------------

    def _build_top(self) -> None:
        unit = self.px(UNIT)
        # The steps, the bar and the panel are placed with widths of our own: no text, field or
        # picture in one of them changes the width of another, or of the window.
        self.area = ttk.Frame(self.root)
        self.area.grid(row=0, column=0, sticky="nsew")
        self.steps = ttk.Frame(self.area)
        self.steps.columnconfigure(0, weight=1)
        self.steps.rowconfigure(1, weight=1)
        top = self.top = ttk.Frame(self.steps, padding=(8, 6, 8, 4))
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        self.results_button = ttk.Button(top, text="Results \u25b8", command=self.toggle_results)
        self.results_button.grid(row=0, column=0, sticky="e")
        row = ttk.Frame(top)
        row.grid(row=1, column=0, sticky="ew", pady=4)
        row.columnconfigure(2, weight=1)
        self.mode_var = tk.StringVar(row, value="rest")
        self.mode_buttons = []
        for column, (value, text) in enumerate((("task", "Task"), ("rest", "Resting state"))):
            button = ttk.Radiobutton(row, text=text, value=value, variable=self.mode_var,
                                     command=lambda: self.model.set_mode(self.mode_var.get()))
            button.grid(row=0, column=column, padx=(0, 2 * self.px(EDGE)))
            self.mode_buttons.append(button)
        self.run_all = ttk.Button(row, text="Run all")
        self.run_all.state(["disabled"])
        self.run_all.grid(row=0, column=2, sticky="e")
        _Tooltip(self.run_all, "Running all steps is not built yet")
        scan = ttk.Frame(top)
        scan.grid(row=2, column=0, sticky="ew")
        scan.columnconfigure(1, weight=1)
        ttk.Label(scan, text="Scan").grid(row=0, column=0, padx=(0, unit))
        self.scan_box = ttk.Combobox(scan, state="readonly", width=16)
        self.scan_box.grid(row=0, column=1, sticky="ew")
        self.scan_box.bind("<<ComboboxSelected>>", self._on_scan_chosen)
        self.scan_tip = _Tooltip(self.scan_box, "")
        self.scans_button = ttk.Button(scan, text="Scans (0)...", command=self.open_table)
        self.scans_button.grid(row=0, column=2, padx=(unit, 0))
        self.note = ttk.Label(top, justify="left")
        self.note.grid(row=3, column=0, sticky="w")
        self._wrapped.append((self.note, self.px(20)))

    def _build_parts(self) -> None:
        middle = self.middle = ttk.Frame(self.steps)
        middle.grid(row=1, column=0, sticky="nsew")
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(middle, highlightthickness=0, borderwidth=0,
                                background=self.background,
                                height=min(self.px(_LIST_HEIGHT),
                                           self.root.winfo_screenheight() // 2))
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar = ttk.Scrollbar(middle, orient="vertical", command=self.canvas.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.scrollbar_width = self.scrollbar.winfo_reqwidth()
        middle.columnconfigure(1, minsize=self.scrollbar_width)  # kept while it is hidden
        self.scrollbar.grid_remove()
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.inner = ttk.Frame(self.canvas, padding=(8, 0, 2, 4))
        self.inner.columnconfigure(0, weight=1)
        window = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda _: (
            self.canvas.itemconfigure(window, width=self.canvas.winfo_width()),
            self._fit_later()))
        self.inner.bind("<Configure>", lambda e: self._fit_later())
        for row, part in enumerate(PARTS):
            self._build_part(row, part)

    def _build_part(self, row: int, part: Any) -> None:
        box = ttk.Frame(self.inner, relief="groove", borderwidth=2, padding=(4, 2))
        box.grid(row=row, column=0, sticky="ew", pady=2)
        box.columnconfigure(0, weight=1)
        head = ttk.Frame(box)
        head.grid(row=0, column=0, sticky="ew", pady=2)
        head.columnconfigure(0, weight=1)
        head.columnconfigure(2, minsize=self.bold.measure("look at it") + self.px(8))
        title = ttk.Label(head, font=self.bold, justify="left")
        title.grid(row=0, column=0, sticky="w")
        dot, item = self._dot(head)
        dot.grid(row=0, column=1, padx=4)
        word = ttk.Label(head, wraplength=self.bold.measure("not saved") + self.px(8))
        word.grid(row=0, column=2, sticky="w")
        for widget in (head, title, dot, word):
            widget.bind("<Button-1>", lambda e, key=part.key: self.model.toggle(key))
        reset = ttk.Button(head, text="Reset...", width=8,
                           command=lambda key=part.key: self._on_reset(key))
        reset.grid(row=0, column=3, padx=(self.px(UNIT), 0))
        reset.grid_remove()
        closed = ttk.Label(box, justify="left")  # instead of the body: what comes first
        closed.grid(row=2, column=0, sticky="w")
        closed.grid_remove()
        self._wrapped.append((closed, self.px(40)))
        go_on = ttk.Button(box, command=lambda key=part.key: self.model.continue_step(
            self.model.continues(key)[0]))
        go_on.grid(row=3, column=0, sticky="ew", pady=(self.px(ROW), 0))
        go_on.grid_remove()
        body = ttk.Frame(box, padding=(4, self.px(ROW), 0, self.px(UNIT)))
        body.grid(row=1, column=0, sticky="ew")
        self.parts[part.key] = {"box": box, "head": head, "title": title, "dot": dot,
                                "item": item, "word": word, "body": body, "reset": reset,
                                "closed": closed, "go on": go_on}
        builder = BODIES.get(part.body or "")
        if builder:
            getattr(self, builder)(body)
        else:
            gray = ttk.Label(body, text="Not built yet")
            gray.state(["disabled"])
            gray.grid(row=0, column=0, sticky="w")
        body.grid_remove()

    def _dot(self, parent: tk.Misc) -> Tuple[tk.Canvas, int]:
        size = self.px(14)
        dot = tk.Canvas(parent, width=size, height=size, highlightthickness=0, borderwidth=0,
                        background=self.background)
        item = dot.create_oval(2, 2, size - 2, size - 2, fill=DOTS["white"], outline=_DOT_EDGE)
        return dot, item

    def _scan_body(self, body: ttk.Frame) -> None:
        unit = self.px(UNIT)
        self._rows(body, 0, 1, 3)
        self._name(body, 0, "Volume TR")
        row = ttk.Frame(body)
        self._place(row, 0, fill=True)  # the line beside the field wraps within this row
        self.tr_field = _Field(row, self.model.set_tr, self._report, self.background)
        self.tr_field.frame.grid(row=0, column=0)
        self.tr_source = ttk.Label(row, justify="left")
        self.tr_source.grid(row=0, column=1, padx=(unit, 0))
        self._name(body, 1, "Leave out")
        row = ttk.Frame(body)
        self._place(row, 1)
        self.left_field = _Field(row, self.model.set_left_out, self._report, self.background)
        self.left_field.frame.grid(row=0, column=0)
        ttk.Label(row, text="first volumes").grid(row=0, column=1, padx=(unit, 0))
        self.error = ttk.Label(body, justify="left")
        self.error.grid(row=2, column=0, columnspan=2, sticky="w")
        self.events_label = self._name(body, 3, "Events")
        row = self.events_row = ttk.Frame(body)
        self._place(row, 3, fill=True)
        row.columnconfigure(0, weight=1)
        self.events_var = tk.StringVar(row, value="none")
        entry = ttk.Entry(row, textvariable=self.events_var, state="readonly", width=12)
        entry.grid(row=0, column=0, sticky="ew", padx=(BORDER, 0))
        self.events_tip = _Tooltip(entry, "")
        self.edit_button = ttk.Button(row, text="Edit...", width=7, command=self.edit_events)
        self.edit_button.grid(row=0, column=1, padx=(unit, 0))
        self.hint = ttk.Label(body, text="Used in 2, 3, 4", justify="left")
        self.hint.state(["disabled"])  # the gray of a note
        self.hint.grid(row=4, column=1, sticky="w", padx=(BORDER, 0))
        beside = self.names_width + self.px(44)  # in the fields column
        entry = self.tr_field.entry.winfo_reqwidth() + 2 * BORDER + unit  # left of the TR's line
        self._wrapped += [(self.error, self.px(40)), (self.tr_source, beside + entry),
                          (self.hint, beside)]
        self._position_row(self.parts["scan"]["head"], 1)  # shown when the part is closed too

    def _build_bottom(self) -> None:
        bottom = self.bottom = ttk.Frame(self.root, padding=(8, 2, 8, 4))
        bottom.grid(row=1, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        self.progress_row = ttk.Frame(bottom)
        self.progress_row.grid(row=0, column=0, sticky="ew")
        self.progress_row.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(self.progress_row, mode="indeterminate",
                                        style="FmriThin.Horizontal.TProgressbar")
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.cancel_button = ttk.Button(self.progress_row, text="Cancel",
                                        command=self.model.cancel)
        self.cancel_button.grid(row=0, column=1)
        self.progress_row.grid_remove()
        self.status = ttk.Label(bottom, justify="left")
        self.status.grid(row=1, column=0, sticky="w")
        self._wrapped.append((self.status, self.px(20)))

    def _build_results(self) -> None:
        self.bar = ttk.Button(self.area, text="\u25b8", width=2, command=self.toggle_results)
        edge = max(6, self.px(6))
        panel = self.panel = ttk.Frame(self.area, padding=edge)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)
        self.results_title = ttk.Label(panel, font=self.bold, justify="left")
        self.results_title.grid(row=0, column=0, sticky="w")
        self.tabs_row = ttk.Frame(panel, height=self.px(25))
        self.tabs_row.grid(row=1, column=0, sticky="ew", pady=4)
        content = ttk.Frame(panel, relief="sunken", borderwidth=1, padding=8)
        content.grid(row=2, column=0, sticky="nsew")
        self.results_text = ttk.Label(content, text="No results yet")
        self.results_text.pack(anchor="nw")
        # the divider, in the left padding of the panel: dragged, it moves what is left and right
        divider = self.divider = ttk.Frame(panel, cursor="sb_h_double_arrow")
        divider.place(x=0, y=0, width=edge, relheight=1, bordermode="outside")
        ttk.Separator(divider, orient="vertical").place(relx=0.5, x=-1, relheight=1)
        for widget in (divider, *divider.winfo_children()):
            widget.configure(cursor="sb_h_double_arrow")
            widget.bind("<ButtonPress-1>", self._on_divider_press)
            widget.bind("<B1-Motion>", self._on_divider_drag)

    # -- showing what the model knows -----------------------------------------

    def refresh(self) -> None:
        if self.closed:
            return
        model = self.model
        session = model.session
        scans = model.scans()
        self._keys = [key for key, _ in scans]
        self.scan_box.configure(values=[label for _, label in scans])
        if model.key in self._keys:
            self.scan_box.current(self._keys.index(model.key))
        else:
            self.scan_box.set("")
        self.scan_tip.say(self.scan_box.get())
        self.mode_var.set(model.mode if session is not None else "")
        self._state(model.can_change("scan"), model.why_off("scan"), *self.mode_buttons)
        self.scans_button.configure(text="Scans (%d)..." % model.ticked_count())
        self._set_line(self.note, model.note)
        for part, title, color, word in model.parts():
            widgets = self.parts[part.key]
            is_open = model.open_part == part.key
            title = ("\u25be " if is_open else "\u25b8 ") + title
            widgets["title"].configure(text=title)
            widgets["dot"].itemconfigure(widgets["item"], fill=DOTS[color])
            widgets["word"].configure(text=word)
            widgets["box"].configure(relief="solid" if is_open else "groove")
            line = model.step_line(part.key) if is_open else ""
            need = model.requires(part.key) if is_open and part.key == "scan" else ""
            self._set_line(widgets["closed"], line or need)
            if is_open and not line:
                widgets["body"].grid()
            else:
                widgets["body"].grid_remove()
            self._set_line(widgets["go on"], model.continues(part.key)[1] if is_open else "")
            self._state(not need, need, widgets["go on"])
            if model.resets(part.key):
                widgets["reset"].grid()
            else:
                widgets["reset"].grid_remove()
        self._refresh_scan_body()
        self._refresh_mask_atlas()
        self._refresh_preprocess()
        self._refresh_qc()
        self._refresh_four()
        self._refresh_output()
        self._refresh_preview()
        self._refresh_curves()
        self.results_button.configure(
            text="Results \u25c2" if model.results_open else "Results \u25b8")
        self.bar.configure(text="\u25c2" if model.results_open else "\u25b8")
        self.results_title.configure(text=model.results_title())
        self.status.configure(text=self._brief(model.status))
        self._refresh_progress()
        self._refresh_table()
        self._fit_later()

    def _on_reset(self, part: str) -> None:
        """"Reset..." of a part: the step to open again, when it has several, then the question."""
        choices = self.model.resets(part)
        if len(choices) == 1:
            self._ask_reset(*choices[0])
            return
        menu = self.reset_menu = tk.Menu(self.root, tearoff=False)
        for text, step, shared in choices:
            menu.add_command(label=text, command=lambda c=(text, step, shared):
                             self._ask_reset(*c))
        button = self.parts[part]["reset"]
        menu.post(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())

    def _ask_reset(self, text: str, step: str, shared: bool) -> None:
        first = Say.OPEN_AGAIN % text
        if step == "position":
            first = ("%s? It was chosen in the viewer. Everything made in the former one lies in "
                     "other axes." % text)
        lines = [first, "", "This goes away:"] + ["- " + line for line in self.model.lost(step, shared)]
        if messagebox.askokcancel("Reset", "\n".join(lines), parent=self.root, icon="warning",
                                  default="cancel"):
            self.model.reset(step, shared)

    @staticmethod
    def _set_line(label: Any, text: str) -> None:
        label.configure(text=text)
        if text:
            label.grid()
        else:
            label.grid_remove()

    def _refresh_scan_body(self) -> None:
        model = self.model
        text, source = model.tr_field()
        free, why = model.can_change("scan"), model.why_off("scan")
        self.tr_field.show(text, model.key, free, why)
        self.tr_source.configure(text=source)
        self.left_field.show(model.left_out_text(), model.key, free, why)
        self.events_var.set(events_text(model.events()))
        self.events_tip.say(self.events_var.get())
        self._state(free, why, self.edit_button)
        self.events_row.master.rowconfigure(
            3, minsize=self.row_height if model.mode == "task" else 0)
        for widget in (self.events_label, self.events_row, self.hint):
            if model.mode == "task":
                widget.grid()
            else:
                widget.grid_remove()
        self._refresh_position()
        self._report()

    def _report(self) -> None:
        """The line under the fields: why an entry is not taken, and what is said of the TR."""
        errors = [f.error for f in (self.tr_field, self.left_field) if f.error]
        note = self.model.tr_note()
        self._set_line(self.error, "\n".join(errors + ([note] if note else [])))
        self._fit_later()

    def _refresh_progress(self) -> None:
        busy = self.model.busy
        fraction = self.model.progress_fraction if busy else None
        if busy and not self._spinning:
            self.progress_row.grid()
            self.progress.start(20)
        elif not busy and self._spinning:
            self.progress.stop()
            self.progress_row.grid_remove()
        self._spinning = bool(busy)
        if fraction is not None:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=100 * fraction)
        elif str(self.progress.cget("mode")) == "determinate":
            self.progress.configure(mode="indeterminate", value=0)
            if busy:
                self.progress.start(20)
        self.status.configure(text=busy or self._brief(self.model.status))

    # -- size and scrolling ---------------------------------------------------

    def _fit_later(self) -> None:
        if self._fit_id is None and not self.closed:
            self._fit_id = self.root.after_idle(self._fit)

    def _fit(self) -> None:
        """The height of the steps, the wrapped lines and the scroll bar. The width of the
        steps is not set here: only the person changes it."""
        self._fit_id = None
        if self.closed:
            return
        column = self._column
        self.canvas.configure(width=column - self.scrollbar_width)
        self.area.configure(height=self.top.winfo_reqheight() + self.middle.winfo_reqheight())
        self._wrap_lines(column)
        self._show_output_said()
        if self._granted:
            self.results_title.configure(wraplength=self._granted - self.px(20))
        content = self.inner.winfo_reqheight()
        self.canvas.configure(scrollregion=(0, 0, column - self.scrollbar_width, content))
        visible = self.canvas.winfo_height()
        if visible > 1 and content > visible:
            self.scrollbar.grid()
        else:
            self.scrollbar.grid_remove()
            self.canvas.yview_moveto(0.0)

    def _wrap_lines(self, column: int) -> None:
        """Wrap the lines of the steps at a column of ``column`` px: no line of a part wider
        than what the frame it is in has right of the line's own place."""
        inside = column - self.scrollbar_width - _AROUND
        right = self.inner.winfo_rootx() + column - self.scrollbar_width - _RIGHT
        steps = str(self.inner) + "."
        for label, margin in self._wrapped:
            width = column - margin - _FRAMES
            if str(label).startswith(steps):
                width = min(width, inside)
                room = right - label.winfo_rootx()
                if label.winfo_ismapped() and room > 0:  # its real place; else not known yet
                    width = min(width, room)
            if str(label.cget("wraplength")) != str(width):  # no change, no new layout
                label.configure(wraplength=width)

    def _bind_wheel(self) -> None:
        def scroll(event: Any) -> None:
            if self.closed or not self.scrollbar.winfo_ismapped():
                return
            path = str(event.widget)
            if path != str(self.canvas) and not path.startswith(str(self.canvas) + "."):
                return
            up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
            self.canvas.yview_scroll(-3 if up else 3, "units")

        top = self.root.winfo_toplevel()
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            top.bind(sequence, scroll, add="+")

    # -- the results panel ----------------------------------------------------

    def toggle_results(self) -> None:
        if self.model.results_open:
            self._fold()
        else:
            self._unfold()

    def _size(self) -> Tuple[tk.Misc, int, int]:
        top = self.root.winfo_toplevel()
        top.update_idletasks()
        width, height = top.winfo_width(), top.winfo_height()
        if width <= 1:
            width, height = top.winfo_reqwidth(), top.winfo_reqheight()
        return top, width, height

    def _unfold(self) -> None:
        top, width, height = self._size()
        screen = self.screen_width()
        steps, edge = self._column, self.bar.winfo_reqwidth()
        granted = min(self._set_panel, screen - steps - edge)
        if granted < self.px(_PANEL_MIN):
            self.model.status = short(Say.TOO_NARROW, (
                "No room for the results: the screen has %d px left, they need %d"
                % (max(screen - width, 0), self.px(_PANEL_MIN))))
            self.refresh()
            return
        x, y = top.winfo_x(), top.winfo_y()
        wide = steps + edge + granted
        new_x = min(x, max(0, screen - wide))
        self._set_steps, self._opened_at = steps, granted
        self._moved_from = x if new_x != x else None
        self.model.results_open = True
        self._new_window = False
        self._layout(wide)
        size = "%dx%d" % (wide, height)
        top.geometry(size if self._moved_from is None else "%s+%d+%d" % (size, new_x, y))
        self.refresh()

    def _fold(self) -> None:
        top, _width, height = self._size()
        if self._granted != self._opened_at:  # not only what the screen had left
            self._set_panel = self._granted
        wide = self._column + self.bar.winfo_reqwidth()
        self.model.results_open = False
        self._layout(wide)
        size = "%dx%d" % (wide, height)
        if self._moved_from is not None:
            size += "+%d+%d" % (self._moved_from, top.winfo_y())
        top.geometry(size)
        self._moved_from = None
        self.refresh()

    # -- the widths of the steps and of the panel -------------------------------

    def _least_steps(self) -> int:
        # _STEPS_MIN is also a floor in real pixels: px(330) is 248 at Tk scaling 1.0 and cuts fields.
        return max(_STEPS_MIN, self.px(_STEPS_MIN), self._rows_need)

    def _measure_rows(self) -> int:
        """The width the rows need that do not wrap, in the font of this window: also those
        that are hidden now, as "Reset..." beside the title of a step or its rare choices."""
        hidden, parents = [], [self.inner]
        while parents:
            for widget in parents.pop().winfo_children():
                if isinstance(widget, (tk.Menu, tk.Toplevel)):
                    continue
                parents.append(widget)
                if not widget.winfo_manager():
                    hidden.append(widget)
        self._fit_id = "measuring"  # so that _fit does not wrap the lines again meanwhile
        for widget in hidden:
            widget.grid()
        for label, _ in self._wrapped:
            label.configure(wraplength=1)
        self.root.update_idletasks()
        # the title of an open step has the other mark
        mark = abs(self.bold.measure("\u25be") - self.bold.measure("\u25b8"))
        need = max(self.top.winfo_reqwidth(),
                   self.inner.winfo_reqwidth() + mark + self.scrollbar_width)
        for widget in hidden:
            widget.grid_remove()
        self._fit_id = None
        self._wrap_lines(self._column)
        self.root.update_idletasks()
        return need

    def _measure_steps(self, app: Any) -> None:
        """The width the steps need, which the window starts with; then only the person
        changes it, with the divider or the edge of the window."""
        self.root.update_idletasks()
        parts = [p["body"].winfo_reqwidth() + _AROUND for p in self.parts.values()]
        need = max(self.px(_STEPS), _STEPS_MIN, self.top.winfo_reqwidth(),
                   self.inner.winfo_reqwidth() + self.scrollbar_width,
                   max(parts) + self.scrollbar_width)
        self._rows_need = self._measure_rows()
        # the window's width of the last time, if the viewer opens it again (see _on_area_width);
        # read before _layout writes the width of this window there
        self._former_width: Optional[int] = getattr(app, "fmri_window_width", None)
        # a window that is opened again in the same viewer keeps the width the person set
        self._app = app
        self._column = self._start = max(getattr(app, "fmri_steps_width", need),
                                         self._least_steps())
        self._set_steps = self._column
        edge = self.bar.winfo_reqwidth()
        self.area.configure(width=self._column + edge,
                            height=self.top.winfo_reqheight() + self.middle.winfo_reqheight())
        self._layout(self._column + edge)
        self._new_window = True
        self.area.bind("<Configure>", self._on_area_width)
        top = self.root.winfo_toplevel()
        for sequence in ("<ButtonPress>", "<KeyPress>"):
            top.bind(sequence, self._end_opening, add="+")
        self.area.bind("<Map>", self._on_shown, add="+")
        if self.area.winfo_ismapped():
            self._on_shown()

    def _on_shown(self, _event: Any = None) -> None:
        if self._new_window and self._opening_id is None:
            self._opening_id = self.root.after(_OPENING_MS, self._end_opening)

    def _end_opening(self, _event: Any = None) -> None:
        """The window is open: from now on no width of it is corrected."""
        self._new_window = False

    def _on_area_width(self, _event: Any) -> None:
        """What the viewer makes of a new window, a little wider than asked (``max(asked + 24,
        360)``) or as wide as this view's window was when it was closed with the panel open, is
        not wider steps. It is corrected once. Any other width is the person's and ends this, as do
        the first mouse or key press in the window and the time since it was shown.

        The width of now counts, not that of the event: an old event, read when the window has
        another width already, neither corrects nor ends anything."""
        wide = self._start + self.bar.winfo_reqwidth()
        if (self._new_window and not self.model.results_open
                and 1 < self.area.winfo_width() != wide):
            top, shown, height = self._size()  # sets a width asked for meanwhile: may call this
            if not self._new_window:
                return  # that call has done it
            width = self.area.winfo_width()
            if width == shown != wide:  # a window of this view alone
                self._new_window = False
                asked = self.root.winfo_reqwidth()
                if width in (asked, max(asked + 24, 360), self._former_width):
                    top.geometry("%dx%d" % (wide, height))
                    self._layout(wide)
                    return
        self._layout(self.area.winfo_width())

    def _layout(self, width: int) -> None:
        """Place the steps, the bar and the panel in a window ``width`` px wide."""
        if self.closed or width <= 1:
            return
        edge = self.bar.winfo_reqwidth()
        room = width - edge
        least = self._least_steps()
        panel = 0
        if self.model.results_open:
            small = self.px(_PANEL_MIN)
            steps = max(min(self._set_steps, room - small), least)
            panel = max(room - steps, small)
        else:
            steps = max(room, least)
        self._column = steps
        try:
            self._app.fmri_steps_width = steps
            self._app.fmri_window_width = width
        except AttributeError:
            logger.debug("the width of the steps is not kept", exc_info=True)
        self.steps.place(x=0, y=0, width=steps, relheight=1)
        self.bar.place(x=steps, y=0, width=edge, relheight=1)
        if panel:
            self.panel.place(x=steps + edge, y=0, width=panel, relheight=1)
        else:
            self.panel.place_forget()
        changed, self._granted = panel != self._granted, panel
        if changed and panel:
            self.results_title.configure(wraplength=panel - self.px(20))
            if self._panel_id is None:
                self._panel_id = self.root.after_idle(self._on_panel_width)
        self._fit_later()

    def _on_panel_width(self) -> None:
        """Texts and pictures of the panel at its new width."""
        self._panel_id = None
        if not self.closed:
            self._refresh_preview()
            self._refresh_curves()

    def _on_divider_press(self, event: Any) -> None:
        self._drag = event.x_root, self._column

    def _on_divider_drag(self, event: Any) -> None:
        if self._drag is None or not self.model.results_open:
            return
        at, steps = self._drag
        edge = self.bar.winfo_reqwidth()
        width = self.area.winfo_width()
        most = width - edge - self.px(_PANEL_MIN)
        least = self._least_steps()
        if most < least:
            return
        self._set_steps = max(least, min(steps + event.x_root - at, most))
        self._layout(width)
        self._set_panel = self._opened_at = self._granted

    # -- choosing, the table, the events ----------------------------------------

    def _on_scan_chosen(self, _event: Any = None) -> None:
        index = self.scan_box.current()
        if 0 <= index < len(self._keys):
            self.model.choose(self._keys[index])
        self.refresh()  # the box goes back when the viewer stays

    def open_table(self) -> None:
        if self.table is not None and self.table.winfo_exists():
            self.table.lift()
            return
        table = self.table = tk.Toplevel(self.root)
        table.title("Scans")
        table.transient(self.root.winfo_toplevel())
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        canvas = tk.Canvas(table, highlightthickness=0, borderwidth=0, background=self.background)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(table, orient="vertical", command=canvas.yview)
        bar.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=bar.set)
        grid = ttk.Frame(canvas, padding=8)
        canvas.create_window(0, 0, window=grid, anchor="nw")

        def fit(_event: Any = None) -> None:
            width, height = grid.winfo_reqwidth(), grid.winfo_reqheight()
            canvas.configure(width=width, height=min(height, self.px(_LIST_HEIGHT)),
                             scrollregion=(0, 0, width, height))

        grid.bind("<Configure>", fit)
        self.table_grid = grid
        self._table_rows = {}
        self._refresh_table()

    def _refresh_table(self) -> None:
        if self.table is None or not self.table.winfo_exists():
            return
        rows = self.model.rows()
        if list(self._table_rows) != [row["key"] for row in rows] or not rows:
            self._build_table(rows)
        for row in rows:
            widgets = self._table_rows[row["key"]]
            widgets["tick"].set(row["ticked"])
            widgets["name"].configure(
                font=self.bold if row["key"] == self.model.key else "TkDefaultFont")
            widgets["mode"].set(_MODES[row["mode"]])
            self._state(self.model.can_change("scan", row["key"]),
                        self.model.why_off("scan", row["key"]), widgets["mode"])
            for (dot, item), (color, word) in zip(widgets["dots"], row["dots"]):
                dot.itemconfigure(item, fill=DOTS[color])
                dot.word = word  # type: ignore[attr-defined]
            widgets["next"].configure(text=row["next"])

    def _build_table(self, rows: List[Dict[str, Any]]) -> None:
        grid = self.table_grid
        for child in grid.winfo_children():
            child.destroy()
        self._table_rows = {}
        for column, text in enumerate(("", "Scan", "Mode", "1", "2", "3", "4", "5", "Next")):
            ttk.Label(grid, text=text, font=self.bold).grid(row=0, column=column, sticky="w", padx=3)
        for number, row in enumerate(rows, 1):
            key = row["key"]
            tick = tk.BooleanVar(grid)
            check = ttk.Checkbutton(grid, variable=tick, command=lambda k=key, v=tick:
                                    self.model.tick(k, v.get()))
            check.grid(row=number, column=0, padx=3)
            name = ttk.Label(grid, text=row["label"])
            name.grid(row=number, column=1, sticky="w", padx=3, pady=2)
            mode = ttk.Combobox(grid, values=list(_MODES.values()), state="readonly", width=5)
            mode.grid(row=number, column=2, padx=3)
            mode.bind("<<ComboboxSelected>>", lambda e, k=key: self.model.set_mode(
                "task" if e.widget.get() == _MODES["task"] else "rest", k))
            dots = []
            for column in range(5):
                dot, item = self._dot(grid)
                dot.grid(row=number, column=3 + column, padx=3)
                dots.append((dot, item))
            following = ttk.Label(grid)
            following.grid(row=number, column=8, sticky="w", padx=3)
            for widget in [name, following] + [dot for dot, _ in dots]:
                widget.bind("<Button-1>", lambda e, k=key: self.model.choose(k))
            self._table_rows[key] = {"tick": tick, "check": check, "name": name, "mode": mode,
                                     "dots": dots, "next": following}

    def edit_events(self) -> None:
        if self.model.key is None:
            return
        if self.editor is not None and self.editor.window.winfo_exists():
            if self.editor.key == self.model.key:
                self.editor.window.lift()
                return
            self.editor.window.destroy()
        self.editor = _EventsEditor(self, self.model.key)

    # -- running --------------------------------------------------------------

    def _poll(self) -> None:
        if self.closed:
            return
        self.model.pump()
        self.position_tick()
        if not self.closed:
            self.edit_tick()
        if self.closed:  # while the question was open
            return
        self.model.preview_tick()
        self.model.glm_tick()
        self.model.rest_tick()
        self.label_tick()
        self._refresh_progress()
        self._poll_id = self.root.after(_POLL_MS, self._poll)

    def _on_destroy(self, event: Any) -> None:
        if event.widget is not self.root or self.closed:
            return
        self.closed = True
        self.before_closing.release()
        self.model.close()
        for after in (self._poll_id, self._fit_id, self._panel_id, self._opening_id):
            if after is not None:
                try:
                    self.root.after_cancel(after)
                except tk.TclError:
                    pass
        self._poll_id = self._fit_id = self._panel_id = self._opening_id = None
        # Free the Tk variables here, in the window's thread: freed later by the collector in a
        # worker thread, each one waits for the main loop.
        self.mode_var = self.events_var = None
        self.tr_field.var = self.left_field.var = None
        self._release_steps()
        self._release_glm()
        self._release_rest()
        self._release_qc()
        self._release_output()
        self._table_rows = {}
        self.editor = None
        try:
            self.progress.stop()
        except tk.TclError:
            pass  # already gone


class _EventsEditor:
    """The dialog of the events of one scan: a table, blocks, events.tsv, OK and Cancel."""

    def __init__(self, view: FmriWindow, key: str) -> None:
        self.view, self.key = view, key
        self.rows = view.model.events(key)
        self.blocks: Optional[tk.Toplevel] = None
        window = self.window = tk.Toplevel(view.root)
        window.title("Events")
        window.transient(view.root.winfo_toplevel())
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)
        side, unit = view.px(EDGE), view.px(UNIT)
        ttk.Label(window, justify="left", wraplength=view.px(400), padding=(side, side, side, unit),
                  text=Say.ONSETS).grid(row=0, column=0, sticky="w")
        self.tree = ttk.Treeview(window, columns=("condition", "onset", "duration"),
                                 show="headings", height=10, selectmode="browse")
        for column, text in (("condition", "condition"), ("onset", "onset s"),
                             ("duration", "duration s")):
            self.tree.heading(column, text=text)
            self.tree.column(column, width=view.px(130))
        self.tree.grid(row=1, column=0, sticky="nsew", padx=side)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        entries = ttk.Frame(window, padding=(side, unit))
        entries.grid(row=2, column=0, sticky="w")
        self.vars = {}
        for column, name in enumerate(("condition", "onset", "duration")):
            self.vars[name] = tk.StringVar(window)
            ttk.Entry(entries, textvariable=self.vars[name], width=12).grid(
                row=0, column=column, padx=(0, unit))
        self._buttons(window, 3, (("Add", self.add), ("Change", self.change),
                                  ("Delete", self.delete), ("Rename all", self.rename)))
        self._buttons(window, 4, (("Blocks...", self.open_blocks), ("Open...", self.open_file),
                                  ("Save...", self.save_file)))
        self.message = ttk.Label(window, justify="left", wraplength=view.px(400),
                                 padding=(side, 0))
        self.message.grid(row=5, column=0, sticky="w")
        self._buttons(window, 6, (("OK", self.ok), ("Cancel", window.destroy)), sticky="e")
        self.fill()

    def _buttons(self, parent: tk.Misc, row: int, buttons: Any, sticky: str = "w") -> None:
        unit = self.view.px(UNIT)
        frame = ttk.Frame(parent, padding=(self.view.px(EDGE), self.view.px(ROW),
                                           self.view.px(EDGE), unit))
        frame.grid(row=row, column=0, sticky=sticky)
        for column, (text, command) in enumerate(buttons):
            ttk.Button(frame, text=text, command=command).grid(
                row=0, column=column, padx=(unit if column else 0, 0))

    def fill(self) -> None:
        self.rows.sort(key=lambda r: float(r["onset"]))
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(index), values=(
                str(row.get("trial_type", paradigm.NA)), "%g" % row["onset"],
                "%g" % row["duration"]))

    def _selected(self) -> Optional[int]:
        chosen = self.tree.selection()
        return int(chosen[0]) if chosen else None

    def _on_select(self, _event: Any = None) -> None:
        index = self._selected()
        if index is not None:
            row = self.rows[index]
            self.vars["condition"].set(str(row.get("trial_type", paradigm.NA)))
            self.vars["onset"].set("%.10g" % row["onset"])
            self.vars["duration"].set("%.10g" % row["duration"])

    def _typed(self) -> Optional[Dict[str, Any]]:
        try:
            onset = float(self.vars["onset"].get())
            duration = float(self.vars["duration"].get())
        except ValueError:
            self.message.configure(text=Say.ONSET_WRONG)
            return None
        if not (abs(onset) < float("inf") and 0 <= duration < float("inf")):
            self.message.configure(text=Say.ONSET_WRONG)
            return None
        self.message.configure(text="")
        name = self.vars["condition"].get().strip() or "stim"
        return {"onset": onset, "duration": duration, "trial_type": name}

    def add(self) -> None:
        row = self._typed()
        if row:
            self.rows.append(row)
            self.fill()

    def change(self) -> None:
        index, row = self._selected(), self._typed()
        if index is not None and row:
            self.rows[index] = dict(self.rows[index], **row)
            self.fill()

    def delete(self) -> None:
        index = self._selected()
        if index is not None:
            del self.rows[index]
            self.fill()

    def rename(self) -> None:
        """The condition of the selected event gets the typed name in all events; as every change
        of this dialog it is taken with "OK"."""
        index = self._selected()
        if index is None:
            self.message.configure(text="Select an event of the condition, type its new name, "
                                        "then press \"Rename all\".")
            return
        old = str(self.rows[index].get("trial_type", paradigm.NA))
        new = self.vars["condition"].get().strip()
        try:
            rows = renamed_events(self.rows, old, new)
        except ValueError as exc:
            self.message.configure(text=str(exc))
            return
        if rows is None:
            if not messagebox.askokcancel(
                    "Rename", "There is a condition \"%s\" already. Make \"%s\" and \"%s\" "
                    "one condition?" % (new, old, new), parent=self.window, icon="warning"):
                return
            rows = renamed_events(self.rows, old, new, merge=True)
        self.message.configure(text="")
        self.rows = rows
        self.fill()

    def open_blocks(self) -> None:
        if self.blocks is not None and self.blocks.winfo_exists():
            self.blocks.lift()
            return
        blocks = self.blocks = tk.Toplevel(self.window)
        blocks.title("Blocks")
        blocks.transient(self.window)
        fields = (("condition", "stim"), ("first onset s", "20"), ("on s", "20"),
                  ("off s", "20"), ("repeats", "5"))
        self.block_vars = []
        side = self.view.px(EDGE)
        for row, (text, value) in enumerate(fields):
            blocks.rowconfigure(row, minsize=self.view.row_height)
            ttk.Label(blocks, text=text).grid(row=row, column=0, sticky="w", padx=side)
            var = tk.StringVar(blocks, value=value)
            ttk.Entry(blocks, textvariable=var, width=12).grid(row=row, column=1, padx=(0, side))
            self.block_vars.append(var)
        self.block_message = ttk.Label(blocks, justify="left", wraplength=self.view.px(250))
        self.block_message.grid(row=5, column=0, columnspan=2, padx=side)
        row_frame = ttk.Frame(blocks, padding=side)
        row_frame.grid(row=6, column=0, columnspan=2, sticky="e")
        ttk.Button(row_frame, text="OK", command=self.add_blocks).grid(row=0, column=0)
        ttk.Button(row_frame, text="Cancel", command=blocks.destroy).grid(
            row=0, column=1, padx=(self.view.px(UNIT), 0))

    def add_blocks(self) -> None:
        name, first, on, off, repeats = (v.get().strip() for v in self.block_vars)
        try:
            rows = paradigm.block_design([name or "stim"], float(first), float(on), float(off),
                                         int(repeats))
        except (ValueError, OverflowError) as exc:
            self.block_message.configure(text=str(exc))
            return
        self.rows += rows
        self.fill()
        self.blocks.destroy()

    def open_file(self) -> None:
        path = filedialog.askopenfilename(parent=self.window, title="Open events.tsv",
                                          filetypes=[("events", "*.tsv"), ("all", "*")])
        if not path:
            return
        try:
            self.rows = paradigm.read_events(path)
        except (OSError, ValueError) as exc:
            self.message.configure(text="The file was not read: %s" % exc)
            return
        self.message.configure(text="")
        self.fill()

    def save_file(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.window, title="Save events.tsv",
                                            defaultextension=".tsv",
                                            filetypes=[("events", "*.tsv")])
        if not path:
            return
        try:
            paradigm.write_events(path, self.rows)
        except (OSError, ValueError) as exc:
            self.message.configure(text="The file was not written: %s" % exc)

    def ok(self) -> None:
        error = self.view.model.set_events(self.rows, self.key)
        if error:
            self.message.configure(text=error)
        else:
            self.window.destroy()


class FmriWindowHook:
    """Viewer extension: ``name`` and ``build_tab(parent, app)``."""

    name = "fMRI"

    def build_tab(self, parent: Any, app: Any) -> Any:
        return FmriWindow(parent, app).root


hook = FmriWindowHook()
