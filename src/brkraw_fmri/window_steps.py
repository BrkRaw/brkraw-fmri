"""The bodies of steps 1 and 2 of the fMRI window (Tk); :mod:`brkraw_fmri.window_model` does."""
from __future__ import annotations

import importlib
import os
import textwrap
import time
import tkinter as tk
from collections import Counter
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .motion import PAR_NOTE
from .window_model import EDIT_LAYER
from .window_model_analysis import Say

__all__ = ["StepBodies", "ROW", "EDGE", "UNIT", "GROUP", "BORDER", "ENTRY", "LIST"]

# The look of every step of the window, from this one place. Pixels at 96 dpi, for ``view.px``.
ROW = 1  # above and below a row
EDGE = 4  # between the names and the fields, which all steps begin at the same two edges
UNIT = 4  # between a field and its unit, or two buttons
GROUP = 6  # above the heading of a group, and above what follows the last one
BORDER = 2  # the frame of an entry in screen pixels: a drop-down begins as far inside
ENTRY = 8  # characters of an entry
LIST = 16  # characters of a drop-down list that does not fill its row
_LONG = 160  # characters of a line that is shown whole; a longer one goes to the viewer's Log
#: the longest names of all steps: they give the edge of the fields
_WIDEST = ("Displacement limit", "Motion reference", "Threshold p <")

_BOX = 19  # characters of a drop-down list that fills its row
_NAME = 24  # characters of a name before it is cut
_NIFTI = [("NIfTI", "*.nii *.nii.gz *.hdr"), ("all", "*")]
_NISEG_ACTIONS = {"install": "Install niseg...", "add": "Add model..."}
_FILTERS = (("none", "None"), ("high", "High-pass"), ("low", "Low-pass"), ("band", "Band-pass"))
_NORMALIZE = (("none", "None"), ("grand-mean", "Grand mean"), ("percent", "Percent change"),
              ("zscore", "z-score"))
_KEEP = {"high": "Keep above", "low": "Keep below", "band": "Keep"}


def _more_text(is_open: bool) -> str:
    return ("\u25be " if is_open else "\u25b8 ") + "More options"


def cut(text: str, limit: int = _NAME) -> str:
    """``text``, ending in "..." when it is longer than ``limit``."""
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _cut_middle(text: str, limit: int) -> str:
    """``text`` with its middle left out when it is longer than ``limit``."""
    if len(text) <= limit:
        return text
    keep = max(limit - 3, 2)
    return text[:keep - keep // 2] + "..." + text[len(text) - keep // 2:]


def shown_texts(texts: Sequence[str], limit: int = _NAME,
                first: Callable[[str, int], str] = cut) -> List[str]:
    """The entries of a drop-down list, cut to ``limit`` and no two the same.

    Equal cut texts are cut in the middle; what is still equal is numbered. ``first`` makes the
    first cut.
    """
    shown = [first(t, limit) for t in texts]
    count = Counter(shown)
    shown = [_cut_middle(t, limit) if count[s] > 1 else s for t, s in zip(texts, shown)]
    count = Counter(shown)
    used = {s for s in shown if count[s] == 1}
    for i, text in enumerate(texts):
        if count[shown[i]] == 1:
            continue
        number = 1
        while True:
            tail = " (%d)" % number
            made = _cut_middle(text, limit - len(tail)) + tail
            if made not in used:
                break
            number += 1
        shown[i] = made
        used.add(made)
    return shown


def _own_scale(before: Any, after: Any) -> bool:
    """Whether the spectrum "after" is too low to be read on the scale of "before"."""
    high, low = (float(max(values, default=0.0)) for values in (before, after))
    return 0.0 < low < 0.2 * high


class _Choice:
    """A read-only drop-down of (value, text); long texts are cut, the tooltip holds them."""

    def __init__(self, parent: tk.Misc, chosen: Callable[[str], None], width: int = _BOX) -> None:
        from .window import _Tooltip

        self.values: List[str] = []
        self.texts: List[str] = []
        self.box = ttk.Combobox(parent, state="readonly", width=width)
        self.tip = _Tooltip(self.box, "")
        self.limit = width
        self.box.bind("<<ComboboxSelected>>", lambda e: chosen(self.values[self.box.current()]))

    def offer(self, options: Sequence[Tuple[str, str]]) -> List[str]:
        """The entries of the list alone, returned as shown; what is chosen stays as it is."""
        self.values = [v for v, _ in options]
        self.texts = [t for _, t in options]
        shown = shown_texts(self.texts, self.limit)
        self.box.configure(values=shown)
        return shown

    def set(self, options: Sequence[Tuple[str, str]], value: Optional[str],
            text: str = "", free: bool = True, why: str = "") -> None:
        """``text`` is shown when ``value`` is none of the options; not ``free``: gray, and the
        tooltip says ``why``."""
        self.box.state(["!disabled"] if free else ["disabled"])
        shown = self.offer(options)
        if value in self.values:
            self.box.current(self.values.index(value))
            text = self.texts[self.values.index(value)]
        else:
            self.box.set(shown[self.texts.index(text)] if text in self.texts
                         else cut(text, self.limit))
        self.tip.say(text if free or not why else "\n".join(t for t in (text, why) if t))


class StepBodies:
    """A part of :class:`brkraw_fmri.window.FmriWindow`."""

    edit_box: Any = None  # the question about the painted mask while it is open
    _plugin_manager: Any = None

    # -- what all steps share --------------------------------------------------

    def _names_width(self) -> int:
        """The width of the names of all steps: the fields begin at one edge."""
        widest = [ttk.Label(self.root, text=text) for text in _WIDEST]
        widest.append(ttk.Checkbutton(self.root, text="Global signal"))
        widest.append(ttk.Checkbutton(self.root, text="Slice timing"))
        width = max(widget.winfo_reqwidth() for widget in widest)
        for widget in widest:
            widget.destroy()
        return width + self.px(EDGE)

    def _rows(self, parent: tk.Misc, *rows: int) -> None:
        """``parent`` gets the two edges of every step, and these rows one height."""
        parent.columnconfigure(0, minsize=self.names_width)
        parent.columnconfigure(1, weight=1)
        for row in rows:
            parent.rowconfigure(row, minsize=self.row_height)

    def _name(self, parent: tk.Misc, row: int, text: str) -> ttk.Label:
        label = ttk.Label(parent, text=text)
        label.grid(row=row, column=0, sticky="w", pady=self.px(ROW))
        return label

    def _heading(self, parent: tk.Misc, row: int, text: str, first: bool = False) -> ttk.Label:
        label = ttk.Label(parent, text=text, font=self.bold)
        label.grid(row=row, column=0, columnspan=2, sticky="w",
                   pady=(0 if first else self.px(GROUP), self.px(ROW)))
        return label

    def _place(self, widget: tk.Misc, row: int, fill: bool = False) -> None:
        """A field at the edge of the fields; what is not an entry begins inside its frame."""
        inset = 0 if isinstance(widget, (tk.Frame, ttk.Frame)) else BORDER
        widget.grid(row=row, column=1, sticky="ew" if fill else "w", padx=(inset, inset),
                    pady=self.px(ROW))

    def _state(self, on: bool, why: str, *widgets: Any) -> None:
        """Widgets on, or gray with the tooltip ``why``."""
        from .window import _Tooltip

        for widget in widgets:
            widget.state(["!disabled"] if on else ["disabled"])
            if not hasattr(widget, "why_tip"):
                widget.why_tip = _Tooltip(widget, "")
            widget.why_tip.say("" if on else why)

    def _brief(self, text: str) -> str:
        """``text`` with every long line cut; the whole line goes to the viewer's Log, once."""
        out = []
        for line in text.split("\n"):
            if len(line) > _LONG:
                if line not in self._logged:
                    self._logged.add(line)
                    log = getattr(self.model.api, "log", None)
                    if callable(log):
                        log(line, source="brkraw_fmri")
                line = line[:_LONG - 20].rsplit(" ", 1)[0] + " ... (see Log)"
            out.append(line)
        return "\n".join(out)

    def _has_focus(self, widget: tk.Misc) -> bool:
        # by name: focus_get fails while the list of a drop-down has the focus
        return str(self.root.tk.call("focus")) == str(widget)

    # -- the position of the animal --------------------------------------------

    def _position_row(self, head: ttk.Frame, row: int) -> None:
        """The position everything is computed in; it is chosen in the viewer."""
        from .window import _Tooltip

        self.position = ttk.Label(head, justify="left")
        self.position.grid(row=row, column=0, columnspan=4, sticky="w")
        self.position_tip = _Tooltip(self.position, "")
        self._wrapped.append((self.position, self.px(40)))

    def _refresh_position(self) -> None:
        text, tip = self.model.position_line()
        self._set_line(self.position, text)
        self.position_tip.say(tip)

    def position_tick(self) -> None:
        """Follow the viewer; when results are in another position, ask once what to do."""
        self.model.position_tick()
        question = self.model.position_question()
        if question is not None:
            self.refresh()
            self._ask_reset(*question)

    # -- step 1 ----------------------------------------------------------------

    def _mask_atlas_body(self, body: ttk.Frame) -> None:
        from .window import _Tooltip

        self._rows(body, 0, 1, 3, 4)
        for row, text in ((0, "Anatomy"), (1, "Brain mask"), (3, "Species"), (4, "Atlas")):
            self._name(body, row, text)
        self.mask_volume = ttk.Label(body, justify="left")
        self.mask_volume.grid(row=2, column=1, sticky="w", padx=(BORDER, 0))
        self.mask_edit = ttk.Button(body, text="Edit mask", width=-5, command=self._on_edit_mask)
        self.mask_edit.grid(row=2, column=0, sticky="w", pady=self.px(ROW))
        self.mask_answer = ttk.Frame(body)  # instead of the row, while the mask is painted
        self.mask_answer.columnconfigure((0, 1), weight=1, uniform="edit")
        self.mask_use = ttk.Button(self.mask_answer, text="Use", command=self._on_use_mask)
        self.mask_use.grid(row=0, column=0, sticky="ew", padx=(0, self.px(UNIT)))
        self.mask_cancel = ttk.Button(self.mask_answer, text="Cancel",
                                      command=self._on_cancel_edit)
        self.mask_cancel.grid(row=0, column=1, sticky="ew")
        self.mask_answer.grid(row=2, column=0, columnspan=2, sticky="ew", pady=self.px(ROW))
        self.mask_answer.grid_remove()
        self.anatomy_choice = _Choice(body, self.model.set_anatomy)
        self.mask_choice = _Choice(body, self._on_mask)
        # the viewer tells no one of a layer: both menus ask for the layers when they are opened
        self.mask_choice.box.configure(postcommand=lambda: self.mask_choice.offer(
            self.model.mask_options() if self.model.key else []))
        self.species_box = ttk.Combobox(body, width=_BOX)
        for sequence in ("<<ComboboxSelected>>", "<Return>", "<FocusOut>"):
            self.species_box.bind(sequence, self._on_species)
        self.atlas_button = ttk.Menubutton(body, width=LIST)
        self.atlas_menu = tk.Menu(self.atlas_button, tearoff=False,
                                  postcommand=self._offer_atlases)
        self.atlas_button.configure(menu=self.atlas_menu)
        for row, widget in ((0, self.anatomy_choice.box), (1, self.mask_choice.box),
                            (3, self.species_box), (4, self.atlas_button)):
            self._place(widget, row, fill=True)
        self.atlas_tip = _Tooltip(self.atlas_button, "")
        self.source_lines = ttk.Label(body, justify="left")
        self.source_lines.grid(row=5, column=0, columnspan=2, sticky="w")
        self.niseg_button = ttk.Button(body, width=-5, command=self._on_niseg)
        self.niseg_button.grid(row=6, column=0, columnspan=2, sticky="w", pady=self.px(ROW))
        self.alignments: Dict[str, Dict[str, Any]] = {}
        for row, (what, text) in enumerate((("scan", "Scan to anatomy"),
                                            ("atlas", "Atlas to anatomy"))):
            frame = ttk.Frame(body)
            frame.grid(row=7 + row, column=0, columnspan=2, sticky="ew",
                       pady=(self.px(GROUP), 0))
            frame.columnconfigure((0, 1), weight=1, uniform="align")
            head = ttk.Frame(frame)
            head.grid(row=0, column=0, columnspan=2, sticky="w")
            ttk.Label(head, text=text, font=self.bold).grid(row=0, column=0, sticky="w")
            dot, item = self._dot(head)
            dot.grid(row=0, column=1, padx=self.px(UNIT))
            number = ttk.Label(frame, justify="left")
            number.grid(row=1, column=0, columnspan=2, sticky="w")
            self._wrapped.append((number, self.px(40)))
            auto = ttk.Button(frame, text="Automatic", command=getattr(self.model, "auto_" + what))
            auto.grid(row=2, column=0, sticky="ew", padx=(0, self.px(UNIT)), pady=self.px(ROW))
            hand = ttk.Button(frame, text="By hand (viewer)",
                              command=lambda w=what: self.model.by_hand(w))
            hand.grid(row=2, column=1, sticky="ew", pady=self.px(ROW))
            self.alignments[what] = {"dot": dot, "item": item, "number": number, "auto": auto,
                                     "hand": hand}
        self.message1 = ttk.Label(body, justify="left")
        self.message1.grid(row=11, column=0, columnspan=2, sticky="w",
                           pady=(self.px(GROUP), 0))
        self.more1_button = ttk.Button(body, command=self._on_more1)
        self.more1_button.grid(row=9, column=0, columnspan=2, sticky="w",
                               pady=(self.px(GROUP), 0))
        more = self.more1 = ttk.Frame(body)
        more.grid(row=10, column=0, columnspan=2, sticky="ew")
        self._rows(more, 0, 1)
        self._name(more, 0, "Mask label")
        self.label_mask = _Choice(more, self._on_mask, width=LIST)
        self.label_mask.box.configure(postcommand=lambda: self.label_mask.offer(
            self.model.mask_label_options() if self.model.key else []))
        self._place(self.label_mask.box, 0)
        self._name(more, 1, "niseg runs on")
        self.device_choice = _Choice(more, self.model.set_niseg_device, width=LIST)
        self._place(self.device_choice.box, 1)
        self.device_need = ttk.Label(more, justify="left")  # why it cannot be used
        self.device_need.state(["disabled"])
        self.device_need.grid(row=2, column=0, columnspan=2, sticky="w")
        self._wrapped.append((self.device_need, self.px(40)))
        self.more1_open = False
        self._wrapped += [(self.source_lines, self.px(40)), (self.message1, self.px(40)),
                          (self.mask_volume, self.names_width + self.px(44))]

    def _on_species(self, _event: Any = None) -> None:
        if self.species_box is not None and self.species_box.winfo_exists():
            self.model.set_species(self.species_box.get())

    def _on_mask(self, value: str) -> None:
        path = None
        if value == "file":
            path = filedialog.askopenfilename(parent=self.root, title="Brain mask", filetypes=_NIFTI)
        self.model.make_mask(value, path or None)
        self.refresh()

    def _on_niseg(self) -> None:
        sources = self.model.sources or {}
        action = sources.get("niseg_action")
        if action == "add":
            path = filedialog.askopenfilename(parent=self.root, title="Add niseg model",
                                              filetypes=[("niseg model", "*.zip")])
            if path:
                self.model.add_niseg_model(path)
            return
        if action != "install":
            return
        if self._plugin_manager is not None and self._plugin_manager.winfo_exists():
            self._plugin_manager.lift()
            return

        after_install = False

        def reload_sources() -> None:
            if not self.closed:
                importlib.invalidate_caches()
                self.model.sources = None
                self.model.load_sources(after_install=after_install)
                self.refresh()

        def changed(*_args: Any, **_kwargs: Any) -> None:
            nonlocal after_install
            previous = self.model.sources or {}
            if previous.get("ready"):
                after_install = previous.get("niseg_action") == "install"
            reload_sources()

        try:
            from brkraw_viewer.ui.windows.plugin_manager import open_plugin_manager

            manager = open_plugin_manager(self.root, on_changed=changed, kinds=["companion"])
        except (ImportError, TypeError):  # a viewer without the companion manager
            sources["niseg_line"] = 'Install niseg with "pip install niseg"'
            self.refresh()
            return
        window = self._plugin_manager = getattr(manager, "window", manager)

        def gone(event: Any) -> None:
            if event.widget is window:
                self._plugin_manager = None
                reload_sources()

        window.bind("<Destroy>", gone, add="+")

    def _on_more1(self) -> None:
        self.more1_open = not self.more1_open
        self.refresh()

    def _refresh_more1(self) -> None:
        """The rare choices of step 1."""
        model = self.model
        self.more1_button.configure(text=_more_text(self.more1_open))
        if not self.more1_open:
            self.more1.grid_remove()
            return
        self.more1.grid()
        off = model.mask_label_off()
        self.label_mask.set([], None, model.mask_label_text(), not off, off)
        device, problem = model.niseg_device()
        off = model.device_off()
        self.device_choice.set([("cpu", "cpu"), ("gpu", "gpu")], device, device, not off, off)
        self._set_line(self.device_need, "\n".join(
            line for line in (problem, model.device_made()) if line))

    def _on_edit_mask(self) -> None:
        preset, _text = self.model.mask_preset()
        if preset:  # the button is "Make": there is no mask to edit yet
            self._on_mask(preset)
            return
        self.model.edit_mask()
        self.refresh()

    def _on_use_mask(self) -> None:
        lost = self.model.edit_lost()
        if lost and not messagebox.askokcancel(
                "Brain mask", "\n".join(["Use the edited mask?", "", "This goes away:"]
                                        + ["- " + line for line in lost]),
                parent=self.root, icon="warning", default="cancel"):
            return
        self.model.use_mask()
        self.refresh()

    def _on_cancel_edit(self) -> None:
        self.model.cancel_edit()
        self.refresh()

    def edit_tick(self) -> None:
        """Follow the edit of the mask in the viewer; ask when it was left."""
        self.model.edit_tick()
        if self.model.edit_question():
            self.settle_edit()

    def settle_edit(self) -> bool:
        """Painted voxels are never dropped without this question; False when the edit stays."""
        if self.edit_box is not None:  # asked already
            try:
                self.edit_box.lift()
            except tk.TclError:  # answered just now
                pass
            return False
        if not self.model.edit_painted():
            return self.model.answer_edit("discard") if self.model.mask_edit else True
        answer = self._ask_edit(self.model.edit_lost())
        if self.closed:  # while the question was open
            return True
        over = self.model.answer_edit(answer)
        self.refresh()
        return over

    def _ask_edit(self, lost: Sequence[str]) -> str:
        """"use", "discard" or "stay"."""
        answer = ["stay"]
        box = self.edit_box = tk.Toplevel(self.root)
        box.title("Brain mask")
        box.resizable(False, False)
        lines = ["The brain mask was painted. Use it?"]
        if lost:
            lines += ["", "With \"Use\" this goes away:"] + ["- " + line for line in lost]
        ttk.Label(box, text="\n".join(lines), justify="left", wraplength=self.px(400),
                  padding=12).grid(row=0, column=0, columnspan=3, sticky="w")

        def say(value: str) -> None:
            answer[0] = value
            box.destroy()

        box.buttons = {}  # type: ignore[attr-defined]
        for column, (text, value) in enumerate((("Use", "use"), ("Discard", "discard"),
                                                ("Stay", "stay"))):
            button = ttk.Button(box, text=text, command=lambda v=value: say(v))
            button.grid(row=1, column=column, padx=self.px(UNIT), pady=(0, 12))
            button.bind("<Return>", lambda _event, v=value: say(v))
            box.buttons[value] = button  # type: ignore[attr-defined]
        box.bind("<Escape>", lambda _event: say("stay"))
        box.protocol("WM_DELETE_WINDOW", lambda: say("stay"))
        try:
            over = self.root.winfo_toplevel()
            if over.winfo_viewable():  # over a minimized window it would not be seen
                box.transient(over)
                box.geometry("+%d+%d" % (over.winfo_rootx() + self.px(30),
                                         over.winfo_rooty() + self.px(60)))
            box.lift()
            box.buttons["stay"].focus_set()  # type: ignore[attr-defined]
            box.wait_visibility()
            box.grab_set()
        except tk.TclError:  # without a grab it is still a question
            pass
        try:
            if box.winfo_exists():
                self.root.wait_window(box)
        except tk.TclError:  # the window went with it
            pass
        finally:
            self.edit_box = None
        return answer[0]

    def _on_atlas(self, value: str) -> None:
        path = table = None
        if value == "file":
            path = filedialog.askopenfilename(parent=self.root, title="Atlas label image",
                                              filetypes=_NIFTI) or None
            if path:
                table = filedialog.askopenfilename(
                    parent=self.root, title="Label table of the atlas (Cancel: numbers only)",
                    filetypes=[("label table", "*.tsv *.csv *.json *.txt"), ("all", "*")]) or None
        self.model.choose_atlas(value, path, table)
        self.refresh()

    def _offer_atlases(self) -> None:
        """The entries of the menu of the atlas."""
        options = self.model.atlas_options() if self.model.key else []
        if options != self._atlas_shown:
            self._atlas_shown = options
            self.atlas_menu.delete(0, "end")
            texts = [text for _, text, _ in options]
            # a menu cuts nothing: the limit only leaves room to number equal texts
            labels = shown_texts(texts, max(map(len, texts), default=0) + 8)
            for (value, _, usable), label in zip(options, labels):
                self.atlas_menu.add_command(label=label, state="normal" if usable else "disabled",
                                            command=lambda v=value: self._on_atlas(v))

    def _refresh_mask_atlas(self) -> None:
        model = self.model
        if model.open_part == "mask_atlas" and model.sources is None:
            model.load_sources()
        free, why = model.can_change("mask"), model.why_off("mask")
        self.anatomy_choice.set(model.anatomy_options(), model.anatomy() if model.key else None,
                                free=free, why=why)
        preset, model_name = model.mask_preset()  # the preferred model, before a first mask
        self.mask_choice.set(model.mask_options() if model.key else [], None,
                             model.mask_text() or model_name or "Choose...", free, why)
        self.mask_edit.configure(text="Make" if preset else "Edit mask")
        self._set_line(self.mask_volume,
                       "" if model.mask_edit else self._brief(model.mask_line()))
        for widget, there in ((self.mask_edit, not model.mask_edit),
                              (self.mask_answer, model.mask_edit)):
            if there:
                widget.grid()
            else:
                widget.grid_remove()
        self._refresh_more1()
        self._state((bool(preset) or model.can_change("edit")) and not model.step_busy
                    and model.hand is None,
                    model.why_off("edit") or "Requires: end of the running work", self.mask_edit)
        if not preset and self.mask_edit.instate(["!disabled"]):
            self.mask_edit.why_tip.say("Paint the mask in the viewer with the Segment tool")
        self.species_box.configure(values=model.species_options())
        self._state(model.key is None or free or model.can_change("atlas"), why, self.species_box)
        if not self._has_focus(self.species_box):
            self.species_box.set(model.species)
        atlas = model.atlas_text()
        self.atlas_button.configure(text=cut(atlas))
        self._offer_atlases()
        free = model.can_change("atlas")
        self.atlas_button.state(["!disabled"] if free else ["disabled"])
        self.atlas_tip.say("\n".join(t for t in ("" if atlas == "Choose..." else atlas,
                                                 "" if free else model.why_off("atlas")) if t))
        self._refresh_sources()
        from .window import DOTS

        for what, (color, number, usable) in (("scan", model.scan_alignment()),
                                              ("atlas", model.atlas_alignment())):
            widgets = self.alignments[what]
            widgets["dot"].itemconfigure(widgets["item"], fill=DOTS[color])
            note = model.scan_auto_note() if what == "scan" else ""
            need = model.alignment_requires(what)
            widgets["number"].configure(text=need or "\n".join(l for l in (number, note) if l) or "no mask")
            free = usable and not model.step_busy and model.hand is None
            why = need or model.why_off("align" if what == "scan" else "t2a")
            for name in ("auto", "hand"):
                on = free and not (name == "auto" and note)
                self._state(on, note if name == "auto" and note else why or (
                    "Requires: end of the running work" if usable else number), widgets[name])
        note = model.step_one_text
        if model.mask_note:  # it stands under "Brain mask"
            note = note.replace(model.mask_note, "", 1).strip()
        if model.mask_edit:
            first = "" if model.hand["selected"] else 'select "%s", ' % EDIT_LAYER
            note = "\n".join(t for t in (
                model.message1, "In the viewer: %sSegment, then Use or Cancel" % first) if t)
        elif model.hand is not None:
            note = "In the viewer: move it, then Apply or Cancel"
        self._set_line(self.message1, self._brief(note))

    def _refresh_sources(self) -> None:
        model = self.model
        sources = model.sources or {}
        lines = [model.underlay_line(), sources.get("niseg_line", ""), model.atlas_line()]
        if not self.more1_open:  # open, it stands below "niseg runs on"
            lines[1:1] = [model.niseg_device()[1], model.device_made()]
        self._set_line(self.source_lines, "\n".join(l for l in lines if l))
        self._set_line(self.niseg_button, _NISEG_ACTIONS.get(sources.get("niseg_action"), ""))

    # -- step 2 ----------------------------------------------------------------

    def _preprocess_body(self, body: ttk.Frame) -> None:
        from .window import _Field, _Tooltip

        self._rows(body, 1, 2, 4, 6, 7, 9, 10, 12, 13, 14)
        self.step2_fields: Dict[str, Any] = {}
        self.step2_checks: Dict[str, Tuple[ttk.Checkbutton, tk.BooleanVar]] = {}
        gap, unit = self.px(GROUP), self.px(UNIT)

        def check(parent: tk.Misc, name: str, text: str, row: int,
                  span: int = 1) -> ttk.Checkbutton:
            var = tk.BooleanVar(parent)
            button = ttk.Checkbutton(parent, text=text, variable=var, command=lambda:
                                     self._set_field(name, self.step2_checks[name][1].get()))
            button.grid(row=row, column=0, columnspan=span, sticky="w", pady=self.px(ROW))
            self.step2_checks[name] = (button, var)
            return button

        def entries(parent: tk.Misc, row: int, *parts: str) -> Tuple[ttk.Frame, List[ttk.Label]]:
            """Entries (names of fields) and units (texts after "=") in a row at the edge."""
            line, words = ttk.Frame(parent), []
            self._place(line, row)
            for column, part in enumerate(parts):
                if part.startswith("="):
                    label = ttk.Label(line, text=part[1:])
                    label.grid(row=0, column=column,
                               padx=(unit, 0 if column == len(parts) - 1 else unit))
                    words.append(label)
                    continue
                field = _Field(line, lambda text, key, n=part: self.model.set_field(n, text)
                               if key == self.model.key else "", self._report_fields,
                               self.background)
                field.frame.grid(row=0, column=column)
                self.step2_fields[part] = field
            return line, words

        self._heading(body, 0, "Motion and timing", first=True)
        corrections = ttk.Frame(body)
        corrections.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._rows(corrections, 1)
        self.distortion_name = self._name(corrections, 0, "Distortion correction")
        self.distortion_choice = _Choice(corrections, lambda v: self._set_field("reversed_scan", v),
                                         width=LIST)
        self._place(self.distortion_choice.box, 0, fill=True)
        self.distortion_name.grid_remove()
        self.distortion_choice.box.grid_remove()
        check(corrections, "motion", "Motion correction", 1, span=2)
        check(body, "slice_on", "Slice timing", 2)
        self.order_choice = _Choice(body, self._on_order, width=LIST)
        self._place(self.order_choice.box, 2)

        self._heading(body, 3, "Smoothing")
        check(body, "smooth_on", "Smooth", 4)
        entries(body, 4, "smooth_mm", "=mm")

        self._heading(body, 5, "Temporal filter")
        self._name(body, 6, "Filter")
        self.filter_choice = _Choice(body, lambda v: self._set_field("filter_kind", v), width=LIST)
        self._place(self.filter_choice.box, 6)
        self.keep_label = self._name(body, 7, "Keep")
        self.keep_row, (self.to_label, _hz) = entries(body, 7, "low", "=to", "high", "=Hz")
        # the one row whose width changes: the panel is fitted once more when it has its new width
        self.keep_row.bind("<Configure>", lambda _event: self._fit_later())
        self.seconds = ttk.Label(body)
        self.seconds.state(["disabled"])  # the gray of a note
        self.seconds.grid(row=8, column=1, sticky="w", padx=(BORDER, 0))
        check(body, "notch_on", "Notch", 9)
        entries(body, 9, "notch_center", "=Hz \u00b1", "notch_half")
        self.peaks_button = ttk.Button(body, text="Find peaks", command=self._on_peaks)
        self._place(self.peaks_button, 10)
        self.peaks_menu = tk.Menu(body, tearoff=False)

        self._heading(body, 11, "Take out")
        check(body, "motion_on", "Motion", 12)
        self.motion_model = _Choice(body, lambda v: self._set_field("motion_model", int(v)),
                                    width=LIST)
        self._place(self.motion_model.box, 12)
        check(body, "global_signal", "Global signal", 13)
        self.global_need = ttk.Label(body)  # what it requires
        self.global_need.state(["disabled"])
        self.global_need.grid(row=13, column=1, sticky="w", padx=(BORDER, 0))
        check(body, "label_signal", "Label signal", 14).configure(command=self._on_label_signal)
        self.labels_button = ttk.Button(body, text="Choose...", command=self._on_labels)
        self._place(self.labels_button, 14)
        self.labels_tip = _Tooltip(self.labels_button, "")
        self.labels_need = ttk.Label(body)  # what it requires
        self.labels_need.state(["disabled"])
        self.labels_need.grid(row=15, column=1, sticky="w", padx=(BORDER, 0))
        self.labels_menu = tk.Menu(body, tearoff=False)
        self.labels_list: Any = None  # the checklist of the viewer while it is open
        self._layers_seen: Any = None
        self._layers_time = 0.0

        self.more_button = ttk.Button(body, command=self._on_more)
        self.more_button.grid(row=20, column=0, columnspan=2, sticky="w", pady=(gap, 0))
        more = self.more = ttk.Frame(body)
        more.grid(row=21, column=0, columnspan=2, sticky="ew")
        self._rows(more, *range(8), 9)
        check(more, "spikes", "Spikes (censored volumes)", 0, span=2)
        for number, (name, text, word) in enumerate((
                ("fd_limit", "Displacement limit", "mm"),
                ("radius_mm", "Head radius", "mm (empty: auto)"),
                ("dvars_z", "DVARS limit", "z"), ("before", "Volumes before", ""),
                ("after", "Volumes after", "")), 1):
            self._name(more, number, text)
            entries(more, number, name, *(["=" + word] if word else []))
        self._name(more, 6, "Motion reference")
        self.reference_box = ttk.Combobox(more, values=["mean", "first"], width=LIST)
        self._place(self.reference_box, 6)
        for sequence in ("<<ComboboxSelected>>", "<Return>", "<FocusOut>"):
            self.reference_box.bind(sequence, self._on_reference)
        self._name(more, 7, "Motion file")
        row = ttk.Frame(more)
        self._place(row, 7)
        self.motion_choose = ttk.Button(row, text="Choose...", width=9, command=self._on_motion_file)
        self.motion_choose.grid(row=0, column=0, padx=(BORDER, 0))
        self.motion_clear = ttk.Button(row, text="Clear", width=6,
                                       command=lambda: self.model.set_motion_file(None))
        self.motion_clear.grid(row=0, column=1, padx=(unit, 0))
        _Tooltip(self.motion_choose, "%s\n%s" % (Say.MOTION_FORM, PAR_NOTE))
        self.motion_name = ttk.Label(more)
        self.motion_name.grid(row=8, column=0, columnspan=2, sticky="w")
        self.motion_tip = _Tooltip(self.motion_name, "")
        self._name(more, 9, "Normalize")
        self.normalize_choice = _Choice(more, lambda v: self._set_field("normalize", v), width=LIST)
        self._place(self.normalize_choice.box, 9)
        self.more_open = False

        self.task_line = ttk.Label(body, justify="left", text="Motion, filter, signals: applied in 4 GLM")
        self.task_line.grid(row=22, column=0, columnspan=2, sticky="w", pady=(gap, 0))
        self.left_line = ttk.Label(body)
        self.left_line.grid(row=23, column=0, columnspan=2, sticky="w", pady=(self.px(ROW), 0))
        self.left_tip = _Tooltip(self.left_line, "")
        self.warnings2 = ttk.Label(body, justify="left")
        self.warnings2.grid(row=24, column=0, columnspan=2, sticky="w")
        row = ttk.Frame(body)
        row.grid(row=25, column=0, columnspan=2, sticky="ew", pady=(gap, 0))
        row.columnconfigure(0, weight=1)
        preview = ttk.Frame(row)
        preview.grid(row=0, column=0, sticky="ew")
        preview.columnconfigure(2, weight=1)
        self.preview_button = ttk.Button(preview, text="Preview", width=8, command=self._on_preview)
        self.preview_button.grid(row=0, column=0)
        ttk.Label(preview, text="of").grid(row=0, column=1, padx=unit)
        self.place_choice = _Choice(preview, self._on_preview_place, width=13)
        self.place_choice.limit = 40  # the names of regions are longer than the box
        self.place_choice.box.grid(row=0, column=2, sticky="ew")
        self._places_shown: Any = None
        self.run_button = ttk.Button(row, text="Run", width=6, command=self._on_run)
        self.run_button.grid(row=0, column=1, padx=(unit, 0))
        self.run_need = ttk.Label(row, justify="left")
        self.run_need.grid(row=3, column=0, columnspan=2, sticky="w")
        self.show_button = ttk.Button(row, text="Show result", command=self._on_show)
        self.show_button.grid(row=1, column=0, sticky="ew", pady=(self.px(ROW), 0))
        self.motion_button = ttk.Button(row, text="Show motion corrected",
                                        command=self._on_show_motion)
        self.motion_button.grid(row=2, column=0, sticky="ew", pady=(self.px(ROW), 0))
        self.message2 = ttk.Label(body, justify="left")
        self.message2.grid(row=26, column=0, columnspan=2, sticky="w")
        self._wrapped += [(self.task_line, self.px(40)), (self.warnings2, self.px(40)),
                          (self.message2, self.px(40)), (self.motion_name, self.px(40)),
                          (self.run_need, self.px(40))]
        beside = self.names_width + self.px(44)  # what stands at the edge of the fields
        self._wrapped += [(self.global_need, beside), (self.labels_need, beside)]

    def _set_field(self, name: str, value: Any) -> None:
        error = self.model.set_field(name, value)
        self.model.message2 = error
        self.refresh()

    def _report_fields(self) -> None:
        errors = [f.error for f in self.step2_fields.values() if f.error]
        said = self.model.message2
        if said == self.model.requires("preprocess"):
            said = ""  # it stands at Run
        self._set_line(self.message2, self._brief("\n".join(errors) or said))
        self._fit_later()

    def _on_order(self, value: str) -> None:
        self.model.set_order(value)
        self.refresh()

    def _on_reference(self, _event: Any = None) -> None:
        if self.reference_box is None or not self.reference_box.winfo_exists():
            return
        text = self.reference_box.get().strip()
        if self.model.key and text != self._reference_shown:
            self._set_field("motion_reference", text)

    def _on_more(self) -> None:
        self.more_open = not self.more_open
        self.refresh()

    def _on_motion_file(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Motion parameters",
                                          filetypes=[("text table", "*.txt *.tsv *.csv *.par *.1D"),
                                                     ("all", "*")])
        if path:
            self.model.set_motion_file(path)

    # -- the labels whose signal goes out: the layers and the checklist are the viewer's ----------

    def _on_label_signal(self) -> None:
        on = self.step2_checks["label_signal"][1].get()
        if on and not self.model.label_choice()[0]:
            self._on_labels()  # there is nothing to turn on yet
        else:
            self._set_field("label_signal", on)

    def _on_labels(self) -> None:
        layers = self.model.signal_layers()
        if len(layers) == 1:
            self._open_labels(layers[0][0])
        elif layers:
            self.labels_menu.delete(0, "end")
            for (lid, _name), text in zip(layers, shown_texts([n for _i, n in layers], 60)):
                self.labels_menu.add_command(label=text, command=lambda i=lid: self._open_labels(i))
            button = self.labels_button
            self.labels_menu.post(button.winfo_rootx(),
                                  button.winfo_rooty() + button.winfo_height())
        self.refresh()

    def _open_labels(self, lid: str) -> None:
        self._close_labels()
        try:
            from brkraw_viewer.ui.components.label_checklist import LabelChecklist
        except ImportError:
            self.model.message2 = "Requires: brkraw-viewer 0.6.0 or later"
            self.refresh()
            return
        name = dict(self.model.signal_layers()).get(lid, "")
        found = self.model.look_at_labels(lid)
        if found is not None:
            listed = self.labels_list = LabelChecklist(
                self.root, found[0], found[1], self.model.choose_labels,
                title="Label signal: %s" % name)

            def gone(event: Any) -> None:
                if event.widget is listed:
                    # freed here, in the window's thread (see _on_destroy of the window)
                    listed.search_var = None
                    if self.labels_list is listed:
                        self.labels_list = None

            listed.bind("<Destroy>", gone, add="+")
        self.refresh()

    def _close_labels(self) -> None:
        listed, self.labels_list = self.labels_list, None
        if listed is not None:
            try:
                listed.destroy()
            except tk.TclError:
                pass

    def _follow_labels(self) -> None:
        """Close the checklist when its scan or step cannot be changed any more."""
        model = self.model
        if self.labels_list is not None and (
                model.open_part != "preprocess" or not model.label_look_fits()
                or not model.can_change("preprocess")):
            self._close_labels()

    def _show_label_signal(self, ready: bool, why: str) -> None:
        layers, (text, names) = self.model.signal_layers(), self.model.label_choice()
        self._layers_seen = layers
        self.labels_button.configure(text=cut(text) or "Choose...")
        need = "Requires: a label layer" if ready and not layers else ""
        self.labels_button.state(["!disabled"] if ready and layers else ["disabled"])
        self.labels_tip.say("\n".join(t for t in (names, need or why) if t))
        self._state(ready and bool(layers or text), need or why, self.step2_checks["label_signal"][0])
        self._set_line(self.labels_need, need)

    def label_tick(self) -> None:
        """The viewer tells no one of a new layer: look at its list twice per second."""
        now = time.monotonic()
        if self.model.open_part != "preprocess" or now - self._layers_time < 0.5:
            return
        self._layers_time = now
        if self.model.signal_layers() != self._layers_seen:
            self._refresh_preprocess()

    def _on_peaks(self) -> None:
        def offer(peaks: List[Tuple[float, float]]) -> None:
            self.peaks_menu.delete(0, "end")
            for freq, ratio in peaks[:8]:
                text = "%.4g Hz" % freq
                if ratio == ratio:  # not NaN
                    text += "  (%.1f x the level around it)" % ratio
                self.peaks_menu.add_command(label=text, command=lambda f=freq: self._take_peak(f))
            if peaks:
                button = self.peaks_button
                self.peaks_menu.post(button.winfo_rootx(),
                                     button.winfo_rooty() + button.winfo_height())

        self.model.find_peaks(offer)
        self.refresh()

    def _take_peak(self, freq: float) -> None:
        error = self.model.set_field("notch_center", "%.6g" % freq)
        if not error:
            error = self.model.set_field("notch_on", True)
        self.model.message2 = error
        self.refresh()

    def _on_preview(self) -> None:
        if not self.model.results_open:
            self.toggle_results()
        if self.model.results_open:
            self.model.preview()
        self.refresh()

    def _on_preview_place(self, value: str) -> None:
        self.model.set_preview_place(value)
        self.refresh()

    def _show_places(self, free: bool) -> None:
        """The places of the preview; the hover text says what the missing ones require."""
        options, missing = self.model.preview_places()
        shown = (self.place_choice.box, options, self.model.preview_place(), missing, free)
        if shown == self._places_shown:
            return
        self._places_shown = shown
        value = shown[2]
        self.place_choice.set(options, value, free=free)
        self.place_choice.tip.say("\n".join(t for t in (dict(options)[value], missing) if t))

    def _on_run(self) -> None:
        self.model.run_preprocess()
        self.refresh()

    def _on_show(self) -> None:
        if self.model.shown_result():
            self.model.close_result()
        else:
            self.model.show_result()
        self.refresh()

    def _on_show_motion(self) -> None:
        if self.model.shown_motion():
            self.model.close_motion()
        else:
            self.model.show_motion()
        self.refresh()

    def _refresh_preprocess(self) -> None:
        model = self.model
        self._follow_labels()
        if model.open_part != "preprocess":
            return
        try:
            fields = model.fields()
            problem = ""
        except ValueError as exc:
            fields, problem = None, str(exc)
        if model.key is None:
            problem = ""
        need, why = model.requires("preprocess"), model.why_off("preprocess")
        self._set_line(self.run_need, need)
        free = model.can_change("preprocess")  # a locked step is gray
        ready = fields is not None and free
        pairs = model._reversed_choices()
        if fields is not None and pairs:
            choice = fields["reversed_scan"]
            options = [("", "Off")] + [(str(sid), "%d  %s" % (sid, name or "scan"))
                                       for sid, name in pairs]
            self.distortion_choice.set(options, str(choice[0]) if choice else "", free=ready, why=why)
            self.distortion_name.grid()
            self.distortion_choice.box.grid()
        else:
            self.distortion_name.grid_remove()
            self.distortion_choice.box.grid_remove()
        self._state(ready, why, *[button for button, _var in self.step2_checks.values()])
        self._show_label_signal(ready, why)
        idle = not model.step_busy and model.hand is None
        self._state(ready and idle, why or need, self.peaks_button)
        self._state(ready and not need, need, self.run_button)
        # a locked step still has its preview; an open one can be turned off
        self._state(fields is not None and idle and (not free or not need or model.preview_on),
                    need, self.preview_button)
        self._show_places(model.key is not None and idle)
        self._state(ready, why, self.reference_box, self.motion_clear)
        self.motion_choose.state(["!disabled"] if ready else ["disabled"])
        self.more_button.configure(text=_more_text(self.more_open))
        if self.more_open:
            self.more.grid()
        else:
            self.more.grid_remove()
        if model.mode == "task":
            self.task_line.grid()
        else:
            self.task_line.grid_remove()
        show = model.shown_result()
        self.show_button.configure(text="Close result" if show else "Show result")
        self._state(show or model.can_show(), "Requires: 2 Preprocess", self.show_button)
        show, off = model.shown_motion(), model.motion_requires()
        self.motion_button.configure(text="Close motion corrected" if show
                                     else "Show motion corrected")
        self._state(show or (not off and idle), off or Say.WAIT, self.motion_button)
        done = model.motion_done()
        self.step2_checks["motion"][0].configure(
            text="Motion correction (%s)" % done if done else "Motion correction")
        if fields is None:
            self.left_line.configure(text="")
            self.filter_choice.set([], None, free=False, why=need)
            self.motion_model.set([], None, free=False, why=need)
            self.order_choice.set([], None, free=False, why=need)
            self.normalize_choice.set([], None, free=False, why=need)
            self._set_line(self.warnings2, "")
            self._set_line(self.message2, problem)
            for field in self.step2_fields.values():
                field.show("", None)
            return
        for name, (button, var) in self.step2_checks.items():
            var.set(bool(fields[name]))
        orders = model.slice_orders()
        self.order_choice.set([(o, o) for o in orders], model.slice_order(), "choose order", free,
                              why)
        if ready and not model.slice_order():
            self._state(False, "Requires: slice order", self.step2_checks["slice_on"][0])
        lacks = "Requires: brain mask (step 1)" if model.no_mask() else ""
        if ready and lacks and not fields["global_signal"]:
            self._state(False, lacks, self.step2_checks["global_signal"][0])
        self._set_line(self.global_need, lacks if ready else "")
        for name, field in self.step2_fields.items():
            value = fields[name]
            field.show("" if value is None else "%.6g" % value, model.key, free, why)
        kind = fields["filter_kind"]
        self.filter_choice.set(_FILTERS, kind, free=free, why=why)
        self.keep_label.configure(text=_KEEP.get(kind, ""))
        low, high = kind in ("high", "band"), kind in ("low", "band")
        self.keep_row.master.rowconfigure(7, minsize=self.row_height if low or high else 0)
        for widget, wanted in ((self.step2_fields["low"].frame, low),
                               (self.step2_fields["high"].frame, high),
                               (self.to_label, low and high), (self.keep_row, low or high),
                               (self.keep_label, low or high), (self.seconds, low or high)):
            if wanted:
                widget.grid()
            else:
                widget.grid_remove()
        edges = ["%.3g" % (1.0 / fields[n]) for n, used in (("low", low), ("high", high))
                 if used and fields[n]]
        words = {"high": "cycles up to %s s", "low": "cycles from %s s on",
                 "band": "cycles of %s s"}
        self.seconds.configure(text=words.get(kind, "%s") % " to ".join(edges))
        self.motion_model.set([("6", "6"), ("12", "12"), ("24", "24")], str(fields["motion_model"]),
                              free=free, why=why)
        self.normalize_choice.set(_NORMALIZE, fields["normalize"], free=free, why=why)
        self._reference_shown = str(fields["motion_reference"])
        if not free or not self._has_focus(self.reference_box):
            self.reference_box.set(self._reference_shown)
        path = model.motion_file()
        self._set_line(self.motion_name, "\n".join(t for t in (
            cut(os.path.basename(path), 36), model.motion_file_note()) if t) if path else "")
        self.motion_tip.say(path)
        left, warnings = model.estimate()
        self.left_line.configure(text="Degrees of freedom left: not known" if left == "not known"
                                 else left + " degrees of freedom left")
        self.left_tip.say(model.left_note)
        self._set_line(self.warnings2, self._brief("\n".join(
            w for w in (fields["note"],) + warnings if w and w != need)))
        self._report_fields()

    # -- the preview in the results panel --------------------------------------

    def _refresh_preview(self) -> None:
        model = self.model
        data, line = model.preview_data, model.preview_line
        if not model.preview_on or (data is None and not line) or model.four_panel() \
                or model.qc_panel():
            if self.preview_frame is not None:
                self.preview_frame.destroy()
                self.preview_frame = self.preview_canvas = self.preview_text = None
                self._preview_drawn = self._preview_failed = None
            self.results_text.pack(anchor="nw")
            return
        self.results_text.pack_forget()
        if self.preview_frame is None:
            frame = self.preview_frame = ttk.Frame(self.results_text.master)
            frame.pack(fill="both", expand=True)
            self.preview_text = ttk.Label(frame, justify="left")
            self.preview_text.pack(side="top", anchor="w")
        width = max(self._granted - self.px(30), self.px(250))
        self.preview_text.configure(wraplength=width)
        head = ""
        if data is not None:
            where = "of" if data["at"] is None else "at"
            head = "Preview %s %s (no result). " % (where, data["name"])
        self.preview_text.configure(text=head + line)
        if data is None:  # no plot of an earlier preview
            self._drop_preview_plot()
            return
        if self._preview_failed is not None and self._preview_failed[0] is data:
            self.preview_text.configure(text=self._preview_failed[1])
            return
        if data is self._preview_drawn:
            return
        try:
            self._draw_preview(data, width)
        except Exception as exc:  # noqa: BLE001 - matplotlib is optional
            self._drop_preview_plot()
            self._preview_failed = (data, "The preview cannot be drawn: %s" % exc)
            self.preview_text.configure(text=self._preview_failed[1])
        else:
            self._preview_drawn = data

    def _drop_preview_plot(self) -> None:
        if self.preview_canvas is not None:
            self.preview_canvas.get_tk_widget().destroy()
            self.preview_canvas = None
        self._preview_drawn = None

    def _draw_preview(self, data: Dict[str, Any], width: int) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        if self.preview_canvas is None:
            # "tight": the margins are worked out at every draw, so they follow every size
            figure = Figure(dpi=96 * self.scale, layout="tight")
            self.preview_canvas = FigureCanvasTkAgg(figure, master=self.preview_frame)
            self.preview_canvas.mpl_connect("resize_event", lambda _: self._fit_preview_titles())
            widget = self.preview_canvas.get_tk_widget()
            widget.configure(width=width, height=self.px(420))
            widget.pack(side="top", fill="both", expand=True)
        figure = self.preview_canvas.figure
        figure.clear()
        spectrum, curve = figure.subplots(2, 1)
        settings = data["settings"]
        freqs = data["freqs"]
        # without 0 Hz: the mean is never removed
        spectrum.plot(freqs[1:], data["power_before"][1:], color="#999999", label="before")
        # a slow drift of "before" can leave "after" flat on its scale: then it has its own
        after, apart = spectrum, _own_scale(data["power_before"][1:], data["power_after"][1:])
        if apart:
            after = spectrum.twinx()
            after.tick_params(labelsize=7, colors="#2a78d6")
        after.plot(freqs[1:], data["power_after"][1:], color="#2a78d6",
                   label="after (right scale)" if apart else "after")
        if apart:
            after.set_ylim(bottom=0.0)
            spectrum.set_ylim(bottom=0.0)
            spectrum.lines[0].set_label("before (left scale)")
        if settings["filter_kind"] != "none":
            spectrum.axvspan(settings["low"] or 0.0, settings["high"] or float(freqs[-1]),
                             color="#2a78d6", alpha=0.08)
        for center, wide in settings["notch"]:
            spectrum.axvspan(center - wide / 2, center + wide / 2, color="#e09a00", alpha=0.2)
        place = "at the crosshair" if data["at"] is not None else "of " + data["name"]
        titles = [(spectrum.set_title("", fontsize=9), "Spectrum " + place)]
        spectrum.set_xlabel("Hz", fontsize=8)
        curve.plot(data["time"], data["before"], color="#999999", linewidth=0.8, label="before")
        curve.plot(data["time"], data["after"], color="#2a78d6", label="after")
        titles.append((curve.set_title("", fontsize=9), "Curve " + place))
        curve.set_xlabel("s", fontsize=8)
        for axes in (spectrum, curve):
            axes.tick_params(labelsize=7)
        lines = spectrum.get_lines() + ([] if after is spectrum else after.get_lines())
        spectrum.legend(handles=lines, fontsize=7)
        curve.legend(fontsize=7)
        self._preview_titles = titles
        self._fit_preview_titles()
        self.preview_canvas.draw()

    def _fit_preview_titles(self) -> None:
        """Break the titles of the preview into lines that the picture holds at its width.

        The layout of the figure makes room for the height of a title, not for its width.
        """
        if self.preview_canvas is None:
            return
        figure = self.preview_canvas.figure
        renderer = self.preview_canvas.get_renderer()
        # an inch stays for the numbers at the left, which move the middle of the title
        room = figure.bbox.width - figure.dpi
        for title, text in self._preview_titles:
            for length in range(len(text), 0, -1):
                title.set_text(textwrap.fill(text, length))
                if title.get_window_extent(renderer).width <= room:
                    break

    def _init_step_state(self) -> None:
        self.names_width = self._names_width()
        entry = ttk.Entry(self.root, width=ENTRY)
        self.row_height = entry.winfo_reqheight() + 2 * BORDER + 2 * self.px(ROW)
        entry.destroy()
        self._logged: set = set()  # the lines that went to the viewer's Log
        self._atlas_shown: Any = None
        self._reference_shown = ""
        self._preview_drawn: Any = None
        self._preview_failed: Optional[tuple] = None  # (data, message)
        self.preview_frame: Optional[ttk.Frame] = None
        self.preview_text: Optional[ttk.Label] = None
        self.preview_canvas: Any = None
        self._preview_titles: list = []  # (title of the plot, its whole text)

    def _release_steps(self) -> None:
        """Free the Tk variables of the steps in the window's thread."""
        self._close_labels()
        self.step2_checks = {}
        for field in self.step2_fields.values():
            field.var = None
        self.species_box = self.reference_box = None
        self.preview_canvas = None
