"""The body of step 5 of the fMRI window: the folder, the names, Save and Open saved (Tk).

On Linux the folder dialog of Tk shows no way to make a folder, so "Folder..." opens a
:class:`_FolderWindow` of its own there; Windows and macOS keep the dialog of the system.

:mod:`brkraw_fmri.window_model_output` knows and does.
"""
from __future__ import annotations

import logging
import os
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter import font as tkfont
from typing import Any, Callable, Dict

from .window_model_output import ALSO, NAMES, make_folder, sub_folders
from .window_steps import GROUP, ROW, UNIT

logger = logging.getLogger(__name__)

__all__ = ["OutputBody"]

_EDGE = 8  # screen pixels: a line without a space fills the whole wrap length, and its frame is cut


def _cut_words(text: str, width: int, measure: Callable[[str], int]) -> str:
    """``text`` with "..." in the middle of every word (a path) wider than ``width``."""
    def kept(word: str, keep: int) -> str:
        return word[:keep // 2] + "..." + word[len(word) - (keep - keep // 2):]

    def cut(word: str) -> str:
        if measure(word) <= width:
            return word
        low, high = 0, len(word) - 1  # characters that stay
        while low < high:
            keep = (low + high + 1) // 2
            if measure(kept(word, keep)) <= width:
                low = keep
            else:
                high = keep - 1
        return kept(word, low)

    return "\n".join(" ".join(cut(word) for word in line.split(" ")) for line in text.split("\n"))


def _named(button: str, why: str) -> str:
    """A "Requires: ..." with the button that it is about."""
    return why.replace("Requires:", button + " requires:", 1)


class _FolderWindow:
    """A folder is chosen, and a new one can be made where the window is.

    ``take(path)`` is called for "Choose"; "Cancel", Escape and closing call nothing.
    """

    def __init__(self, view: Any, start: str, take: Callable[[str], None]) -> None:
        self.take, self.folder, self.names = take, "", []
        self.measure, self.refused = view._output_font.measure, False
        box = self.box = tk.Toplevel(view.root)
        box.title("Folder of the results")
        pad = view.px(UNIT)
        box.columnconfigure(0, weight=1)
        box.rowconfigure(1, weight=1)

        def returns(widget: Any, command: Callable[[], Any]) -> None:
            widget.bind("<Return>", lambda _event: command())
            widget.bind("<KP_Enter>", lambda _event: command())

        def button(parent: Any, text: str, command: Callable[[], None]) -> ttk.Button:
            made = ttk.Button(parent, text=text, command=command)
            returns(made, made.invoke)
            return made

        top = ttk.Frame(box)
        top.grid(row=0, column=0, sticky="ew", padx=pad, pady=pad)
        top.columnconfigure(1, weight=1)
        self.up = button(top, "Up", self.go_up)
        self.up.grid(row=0, column=0, padx=(0, pad))
        self.path = ttk.Entry(top, width=40)
        self.path.grid(row=0, column=1, sticky="ew")
        returns(self.path, self.go_typed)

        middle = ttk.Frame(box)
        middle.grid(row=1, column=0, sticky="nsew", padx=pad)
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)
        self.list = tk.Listbox(middle, height=8, exportselection=False, activestyle="dotbox")
        self.list.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(middle, orient="vertical", command=self.list.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.list.configure(yscrollcommand=scroll.set)
        self.list.bind("<<ListboxSelect>>", lambda _event: self._say_chosen())
        self.list.bind("<Double-Button-1>", lambda _event: self.open_selected())
        returns(self.list, self.open_selected)

        # shown only while a name is typed
        self.naming = ttk.Frame(box)
        self.naming.grid(row=2, column=0, sticky="ew", padx=pad, pady=(pad, 0))
        self.naming.columnconfigure(0, weight=1)
        self.typed = tk.StringVar(master=box)
        self.typed.trace_add("write", lambda *_args: self._name_changed())
        self.name = ttk.Entry(self.naming, textvariable=self.typed)
        self.name.grid(row=0, column=0, sticky="ew")
        returns(self.name, self.create)

        def leave_name(_event: Any) -> str:
            self.end_naming()
            return "break"  # the window stays

        self.name.bind("<Escape>", leave_name)
        self.create_button = button(self.naming, "Create", self.create)
        self.create_button.grid(row=0, column=1, padx=(pad, 0))
        self.name_cancel = button(self.naming, "Cancel", self.end_naming)
        self.name_cancel.grid(row=0, column=2, padx=(pad, 0))
        self.naming.grid_remove()

        # the lines of text are as wide as the row of the path, so the window keeps its width
        self.width = self.up.winfo_reqwidth() + pad + self.path.winfo_reqwidth()
        self.message = ttk.Label(box, justify="left", wraplength=self.width - _EDGE)
        self.message.grid(row=3, column=0, sticky="w", padx=pad)
        self.message.grid_remove()
        self.chosen_line = ttk.Label(box)
        self.chosen_line.grid(row=4, column=0, sticky="w", padx=pad)
        bottom = ttk.Frame(box)
        bottom.grid(row=5, column=0, sticky="ew", padx=pad, pady=pad)
        bottom.columnconfigure(1, weight=1)
        self.new = button(bottom, "New folder...", self.ask_name)
        self.new.grid(row=0, column=0, sticky="w")
        self.choose_button = button(bottom, "Choose", self.choose)
        self.choose_button.grid(row=0, column=2, padx=(pad, 0))
        self.cancel_button = button(bottom, "Cancel", box.destroy)
        self.cancel_button.grid(row=0, column=3, padx=(pad, 0))
        box.bind("<Escape>", lambda _event: box.destroy())
        box.protocol("WM_DELETE_WINDOW", box.destroy)
        self.go(start)
        try:
            over = view.root.winfo_toplevel()
            if over.winfo_viewable():  # over a minimized window it would not be seen
                box.transient(over)
                box.geometry("+%d+%d" % (over.winfo_rootx() + view.px(30),
                                         over.winfo_rooty() + view.px(60)))
            box.lift()
            self.list.focus_set()
            box.wait_visibility()
            box.grab_set()
        except tk.TclError:  # without a grab it still chooses
            logger.debug("the folder window has no grab", exc_info=True)

    def _fill(self, keep: str = "") -> None:
        self.names, why = sub_folders(self.folder, keep)
        self.list.delete(0, "end")
        if self.names:
            self.list.insert("end", *self.names)
        if keep in self.names:
            at = self.names.index(keep)
            self.list.selection_set(at)
            self.list.activate(at)
            self.list.see(at)
        self._say(why)
        self._say_chosen()

    def _say(self, text: str) -> None:
        """The message line; it takes no height while it is empty."""
        self.refused = False
        self.message.configure(text=_cut_words(text, self.width - _EDGE, self.measure))
        if text:
            self.message.grid()
        else:
            self.message.grid_remove()

    def _name_changed(self) -> None:
        if self.refused:  # why the former name was refused
            self._say("")

    def chosen(self) -> str:
        """The folder "Choose" takes: the selected one, or the one shown."""
        at = self.list.curselection()
        return os.path.join(self.folder, self.names[at[0]]) if at else self.folder

    def _say_chosen(self) -> None:
        start = "Choose takes: "
        room = self.width - _EDGE - self.measure(start)
        path = self.chosen().replace(" ", "\xa0")  # one word: cut in its middle, on one line
        self.chosen_line.configure(
            text=start + _cut_words(path, room, self.measure).replace("\xa0", " "))

    def go(self, folder: str) -> None:
        """Show ``folder``."""
        self.folder = folder
        self.path.delete(0, "end")
        self.path.insert(0, folder)
        self.path.xview_moveto(1.0)
        self._fill()

    def go_typed(self) -> None:
        typed = os.path.expanduser(self.path.get().strip())
        if not typed:
            return
        folder = os.path.abspath(os.path.join(self.folder, typed))
        if os.path.isdir(folder):
            self.go(folder)
        else:
            self._say("There is no folder %s" % folder)

    def go_up(self) -> None:
        self.go(os.path.dirname(self.folder))

    def open_selected(self) -> None:
        if self.list.curselection():
            self.go(self.chosen())

    def ask_name(self) -> None:
        self.new.state(["disabled"])
        self.naming.grid()
        self.name.delete(0, "end")
        self.name.focus_set()
        self._say("")

    def end_naming(self) -> None:
        self.naming.grid_remove()
        self.new.state(["!disabled"])
        self.list.focus_set()
        self._say("")

    def create(self) -> None:
        path, why = make_folder(self.folder, self.name.get())
        if why:  # the typed name stays
            self._say(why)
            self.refused = True
            return
        self.end_naming()
        self._fill(os.path.basename(path))

    def choose(self) -> None:
        folder = self.chosen()
        self.box.destroy()
        self.take(folder)


class OutputBody:
    """A part of :class:`brkraw_fmri.window.FmriWindow`."""

    def _output_body(self, body: ttk.Frame) -> None:
        from .window import _Field, _Tooltip

        self._rows(body, *range(1 + len(NAMES)))
        self.output_fields: Dict[str, Any] = {}
        self.folder_window: Any = None  # the last _FolderWindow
        self.output_more_open = False

        def field(parent: Any, name: str, take: Any) -> Any:
            made = self.output_fields[name] = _Field(
                parent, lambda text, key: take(text) if key == self.model.key else "",
                self._report_output, self.background)
            return made

        self.output_folder = ttk.Button(body, text="Folder...", command=self._on_output_folder)
        self.output_folder.grid(row=0, column=0, sticky="w", pady=self.px(ROW))
        folder = field(body, "folder", self.model.set_output_folder)
        folder.entry.pack(fill="x", expand=True)
        self._place(folder.frame, 0, fill=True)
        for number, (name, text) in enumerate(NAMES, 1):
            self._name(body, number, text)
            self._place(field(body, name, lambda text, n=name: self.model.set_output_name(n, text)
                              ).frame, number)
        self.output_more_button = ttk.Button(body, command=self._on_output_more)
        self.output_more_button.grid(row=5, column=0, columnspan=2, sticky="w",
                                     pady=(self.px(GROUP), 0))
        self.output_more: Any = None  # made when it is first opened
        self.output_checks: Dict[str, Any] = {}
        both = ttk.Frame(body)
        both.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(self.px(GROUP), self.px(ROW)))
        self.output_save = ttk.Button(both, text="Save", command=self._on_output_save)
        self.output_open = ttk.Button(both, text="Open saved", command=self._on_output_open)
        for column, button in enumerate((self.output_save, self.output_open)):
            both.columnconfigure(column, weight=1, uniform="output")
            button.grid(row=0, column=column, sticky="ew", padx=(self.px(UNIT) * column, 0))
        self.output_need = ttk.Label(body, justify="left")
        self.output_need.grid(row=8, column=0, columnspan=2, sticky="w")
        self.output_text = ttk.Label(body, justify="left")
        self.output_text.grid(row=9, column=0, columnspan=2, sticky="w", pady=(self.px(UNIT), 0))
        self.output_tip = _Tooltip(self.output_text, "")
        self._output_said = ""
        self._output_font = tkfont.Font(
            root=self.root, font=ttk.Style(self.root).lookup("TLabel", "font") or "TkDefaultFont")
        self._wrapped.append((self.output_need, self.px(40)))
        self._wrapped.append((self.output_text, self.px(40)))

    def _windowing_system(self) -> str:
        return str(self.root.tk.call("tk", "windowingsystem"))

    def _on_output_folder(self) -> None:
        if self._windowing_system() != "x11":
            chosen = filedialog.askdirectory(parent=self.root, title="Folder of the results")
            if chosen:
                self._take_output_folder(str(chosen))
            return
        if self.folder_window is not None and self.folder_window.box.winfo_exists():
            self.folder_window.box.lift()
            return
        start = self.model.output_start_folder(self.output_fields["folder"].var.get())
        self.folder_window = _FolderWindow(self, start, self._take_output_folder)

    def _take_output_folder(self, folder: str) -> None:
        field = self.output_fields["folder"]
        field.var.set(folder)
        field.commit()

    def _on_output_more(self) -> None:
        self.output_more_open = not self.output_more_open
        if self.output_more_open and self.output_more is None:
            self._make_output_more()
        self.refresh()

    def _make_output_more(self) -> None:
        """The rare choices. Not before they are asked for: a frame that was laid out and hidden
        at once keeps the width of the panel before its texts had their room."""
        from .window import _Tooltip

        more = self.output_more = ttk.Frame(self.output_more_button.master)
        more.grid(row=6, column=0, columnspan=2, sticky="ew")
        self._rows(more, *range(len(ALSO)))
        for at, (name, text, tip) in enumerate(ALSO):
            var = tk.BooleanVar(more)
            check = ttk.Checkbutton(more, text=text, variable=var,
                                    command=lambda n=name: self._on_output_also(n))
            check.grid(row=at, column=0, sticky="w", pady=self.px(ROW))
            check.why_tip = _Tooltip(check, tip)
            self.output_checks[name] = check, var

    def _on_output_also(self, name: str) -> None:
        self.model.set_output_also(name, bool(self.output_checks[name][1].get()))
        self.refresh()

    def _refresh_output_more(self) -> None:
        self.output_more_button.configure(
            text=("\u25be " if self.output_more_open else "\u25b8 ") + "More options")
        chosen = self.model.output_also()
        for name, (_check, var) in self.output_checks.items():
            var.set(chosen[name])
        if self.output_more is None:
            return
        if self.output_more_open:
            self.output_more.grid()
        else:
            self.output_more.grid_remove()

    def _output_taken(self) -> bool:
        """Take what was typed; False when some of it is wrong: never another one is used."""
        for field in self.output_fields.values():
            field.commit()
        return not any(field.error for field in self.output_fields.values())

    def _on_output_save(self) -> None:
        if self._output_taken():
            self.model.save_output()
            self.refresh()

    def _on_output_open(self) -> None:
        if not self._output_taken():
            return
        self.model.open_output()
        if self.model.step_busy and not self.model.results_open:  # what it reads is shown there
            self.toggle_results()
        self.refresh()

    def _refresh_output(self) -> None:
        model = self.model
        if model.open_part != "output":
            return
        self._refresh_output_more()
        texts = dict(model.output_names(), folder=model.output_folder())
        for name, field in self.output_fields.items():
            field.show(texts[name], model.key)
        entry = self.output_fields["folder"].entry
        if not self._has_focus(entry):
            entry.xview_moveto(1.0)  # the end of a long path says more than its start
        need, off = model.requires("output"), model._open_saved_off()
        self._state(not need, need, self.output_save)
        self._state(not off, off, self.output_open)
        if need and need != off:  # the line says which button it is about
            need = "\n".join([_named("Save", need)] + [_named("Open saved", off)] * bool(off))
        self._set_line(self.output_need, need)
        self._report_output()

    def _report_output(self) -> None:
        lines = [field.error for field in self.output_fields.values()] + [
            self.model.output_line(), self.model._opened_line()]
        self._output_said = "\n".join(t for t in lines if t)
        self._show_output_said()
        self._fit_later()

    def _show_output_said(self) -> None:
        """The message, a long path cut to one line; the tooltip holds the whole."""
        width = int(str(self.output_text.cget("wraplength"))) - _EDGE
        text = _cut_words(self._output_said, width, self._output_font.measure)
        self._set_line(self.output_text, text)
        self.output_tip.say(self._output_said if text != self._output_said else "")

    def _release_output(self) -> None:
        """Free the Tk variables of the step in the window's thread."""
        for field in self.output_fields.values():
            field.var = None
        self.output_checks = {}  # their variables go here too
