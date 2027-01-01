"""The body of step 4 of the fMRI window for the resting state, and its matrix (Tk).

:mod:`brkraw_fmri.window_model_rest` knows and does.
"""
from __future__ import annotations

import logging
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict

from .window_picture import stack
from .window_steps import BORDER, EDGE, GROUP, ROW, UNIT, _cut_middle, shown_texts

__all__ = ["RestBodies"]

logger = logging.getLogger(__name__)

_NAMED = 30  # regions that can be named beside the matrix; a click names the others
_SHORTEST = 9  # characters of a name beside the matrix; with less room no name is drawn
_TICK = 8.0  # points between the right end of a name and the matrix
_PITCH = 8.5  # points of one row with its name, whose letters are 6 points
_RESTRICT_TIP = "Off: the voxels with signal, as when there is no brain mask."
_ATLAS = "Requires: atlas (step 1)"
_PAIR = ("pair_a", "pair_b", "against")
_SPECIFICITY = ("Checks that two regions known to be connected correlate more strongly with each "
                "other than with a third region that is not connected.")


class RestBodies:
    """A part of :class:`brkraw_fmri.window.FmriWindow`."""

    def _rest_body(self, body: ttk.Frame, row: int) -> None:
        from .window import _Field
        from .window_steps import _Choice

        self._matrix_axes: Any = ()
        self.pair_table: Any = None  # the specificity in the results panel
        self._pair_shown: Any = None
        form = self.rest_form = ttk.Frame(body)
        form.grid(row=row, column=0, sticky="ew")
        self._rows(form)
        self.rest_more_open = False
        self.rest_choices: Dict[str, Any] = {}
        self.rest_checks: Dict[str, Any] = {}
        self.rest_vars: Dict[str, tk.BooleanVar] = {}

        def check(parent: Any, name: str, text: str) -> Any:
            var = self.rest_vars[name] = tk.BooleanVar(self.root)
            button = self.rest_checks[name] = ttk.Checkbutton(
                parent, text=text, variable=var,
                command=lambda: self._on_rest_field(name, self.rest_vars[name].get()))
            return button

        def options(line: int) -> ttk.Frame:
            """What stands under a ticked line, indented; its fields keep the edge of all."""
            frame = ttk.Frame(form, padding=(self.px(GROUP), 0, 0, 0))
            frame.grid(row=line, column=0, columnspan=2, sticky="ew")
            frame.columnconfigure(0, minsize=self.names_width - self.px(GROUP))
            frame.columnconfigure(1, weight=1)
            return frame

        def choice(parent: Any, line: int, name: str) -> None:
            made = _Choice(parent, lambda value: self._on_rest_field(name, value))
            self._place(made.box, line, fill=True)
            self.rest_choices[name] = made

        def note(parent: Any, line: int, column: int = 0, text: str = "") -> ttk.Label:
            label = ttk.Label(parent, justify="left", text=text)
            label.grid(row=line, column=column, columnspan=2 - column, sticky="w")
            self._wrapped.append((label, self.px(40)))
            return label

        def ticked(line: int, name: str, text: str) -> ttk.Label:
            """A tick that needs an atlas, with the line that says so beside it."""
            holder = ttk.Frame(form)
            holder.grid(row=line, column=0, columnspan=2, sticky="w")
            check(holder, name, text).grid(row=0, column=0, sticky="w", pady=self.px(ROW))
            label = ttk.Label(holder)
            label.grid(row=0, column=1, sticky="w", padx=(self.px(UNIT), 0))
            return label

        self._heading(form, 0, "Compute", first=True)
        check(form, "seed_map", "Seed map").grid(row=1, column=0, columnspan=2, sticky="w",
                                                 pady=self.px(ROW))
        seed = self.rest_seed_options = options(2)
        self._name(seed, 0, "Seed at")
        choice(seed, 0, "seed")
        self.seed_need = note(seed, 1)
        self._name(seed, 2, "Radius")
        radius = ttk.Frame(seed)
        self._place(radius, 2)
        ttk.Label(radius, text="mm").grid(row=0, column=1, padx=(self.px(UNIT), 0))
        self.rest_radius = _Field(radius, lambda text, key: self.model.set_rest_field("radius", text)
                                  if key == self.model.key else "", self.refresh, self.background)
        self.rest_radius.frame.grid(row=0, column=0)
        self.seed_follows = note(seed, 3, text="After Run, the map follows the crosshair.")
        for line, name, text in ((3, "alff", "ALFF"), (4, "falff", "fALFF"), (5, "reho", "ReHo")):
            check(form, name, text).grid(row=line, column=0, columnspan=2, sticky="w",
                                         pady=self.px(ROW))
        reho = self.rest_reho_options = options(6)
        self._name(reho, 0, "Neighbors")
        self.rest_neighbors = _Choice(reho, lambda value:
                                      self._on_rest_field("reho_neighbors", value), width=4)
        self._place(self.rest_neighbors.box, 0)
        self.matrix_need = ticked(7, "region_matrix", "Region matrix")
        self.specificity_need = ticked(8, "specificity", "Specificity")
        pair = self.rest_pair_options = options(9)
        note(pair, 0, text=_SPECIFICITY)
        self._name(pair, 1, "Connected pair")
        choice(pair, 1, "pair_a")
        choice(pair, 2, "pair_b")
        note(pair, 3, text="Not connected to them")
        choice(pair, 4, "against")
        self.pair_need = note(pair, 5)
        self._name(form, 10, "Global signal")
        choice(form, 10, "signal")
        self.signal_note = note(form, 11)
        self.map_name = ttk.Label(form, text="Map on the scan")
        self.map_name.grid(row=12, column=0, columnspan=2, sticky="w",
                           pady=(self.px(GROUP), 0))
        choice(form, 13, "map")
        self._rest_more_rows(form, 14)
        self.rest_run = ttk.Button(form, text="Run", width=6, command=self._on_rest_run)
        self.rest_run.grid(row=16, column=1, sticky="e", padx=BORDER,
                           pady=(self.px(GROUP), self.px(ROW)))
        self.rest_need = ttk.Label(form, justify="left")
        self.rest_need.grid(row=17, column=0, columnspan=2, sticky="w")
        self.rest_text = ttk.Label(form, justify="left")
        self.rest_text.grid(row=18, column=0, columnspan=2, sticky="w", pady=(self.px(UNIT), 0))
        self._wrapped += [(self.rest_text, self.px(40)), (self.rest_need, self.px(40))]

    def _rest_more_rows(self, form: ttk.Frame, row: int) -> None:
        """"More options" of the resting state."""
        from .window import _Tooltip

        self.rest_more_button = ttk.Button(form, command=self._on_rest_more)
        self.rest_more_button.grid(row=row, column=0, columnspan=2, sticky="w",
                                   pady=(self.px(GROUP), 0))
        more = self.rest_more = ttk.Frame(form)
        more.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        self._rows(more, 0)
        var = self.rest_restrict_var = tk.BooleanVar(more)
        self.rest_restrict = ttk.Checkbutton(
            more, text="Restrict to mask", variable=var, command=lambda:
            self._on_rest_field("restrict_to_mask", self.rest_restrict_var.get()))
        self.rest_restrict.grid(row=0, column=0, columnspan=2, sticky="w", pady=self.px(ROW))
        self.rest_restrict.why_tip = _Tooltip(self.rest_restrict, _RESTRICT_TIP)

    def _on_rest_more(self) -> None:
        self.rest_more_open = not self.rest_more_open
        self.refresh()

    def _refresh_rest_more(self, fields: Dict[str, Any], free: bool, why: str) -> None:
        self.rest_more_button.configure(
            text=("\u25be " if self.rest_more_open else "\u25b8 ") + "More options")
        self.rest_restrict_var.set(fields["restrict_to_mask"])
        self._state(free, why, self.rest_restrict)
        self.rest_restrict.why_tip.say(
            _RESTRICT_TIP if free else "\n".join(t for t in (_RESTRICT_TIP, why) if t))
        self._shown(self.rest_more, self.rest_more_open)

    @staticmethod
    def _shown(widget: Any, on: bool) -> None:
        if on:
            widget.grid()
        else:
            widget.grid_remove()

    def _on_rest_field(self, name: str, value: Any) -> None:
        if name == "map":  # it only looks: free while the step is locked
            self.model.set_rest_view(value)
        else:
            self.model.message4 = self.model.set_rest_field(name, value)
        self.refresh()

    def _on_rest_run(self) -> None:
        fields = self.model._rest_ticked()
        if fields["seed_map"] and fields["seed"] == "crosshair":
            self.rest_radius.commit()
            if self.rest_radius.error:  # never with another radius than the one that is seen
                return
        if not self.model.results_open and (fields["region_matrix"] or fields["specificity"]):
            self.toggle_results()  # they are shown there
        self.model.run_rest()
        self.refresh()

    def _refresh_rest(self) -> None:
        model = self.model
        fields, options = model._rest_ticked(), model.rest_options()
        free, why = model.can_change("rest"), model.why_off("rest")
        need = model.requires("four") or model.rest_nothing()
        lacks = model.specificity_needs()
        atlas = lacks if lacks == _ATLAS else ""  # it says what needs an atlas, beside each
        for name, choice in self.rest_choices.items():
            off = why or (atlas if name in _PAIR else "")
            if name == "signal" and not fields["seed_map"]:
                off = why or "For seed maps only"
            choice.set(options[name], fields[name], free=(free and not off) or name == "map",
                       why=off)
        for name, var in self.rest_vars.items():
            var.set(fields[name])
            off = why or (atlas if name in ("region_matrix", "specificity") else "")
            self._state(free and not off, off, self.rest_checks[name])
        for label in (self.matrix_need, self.specificity_need):
            self._set_line(label, atlas)
        seed = fields["seed_map"]
        self._shown(self.rest_seed_options, seed)
        self._set_line(self.seed_need, "In a region: " + atlas if atlas else "")
        crosshair = fields["seed"] == "crosshair"
        self._shown(self.seed_follows, crosshair)
        self._shown(self.rest_reho_options, fields["reho"])
        self.rest_neighbors.set(options["reho_neighbors"], fields["reho_neighbors"],
                                free=free, why=why)
        self._shown(self.rest_pair_options, fields["specificity"])
        self._set_line(self.pair_need, "" if atlas else lacks)
        self._set_line(self.signal_note, self._signal_note(fields))
        for widget in (self.map_name, self.rest_choices["map"].box):
            self._shown(widget, bool(options["map"]))
        self._refresh_rest_more(fields, free, why)
        radius = fields["radius"]
        self.rest_radius.show("" if radius is None else "%.6g" % radius, model.key,
                              free and crosshair, why or "Requires: seed at the crosshair")
        self._state(not need, need, self.rest_run)
        self._set_line(self.rest_need, need)
        error = self.rest_radius.error if seed and crosshair else ""
        self._set_line(self.rest_text, self._brief("\n".join(
            t for t in (error, model.rest_lines()) if t)))
        self._fit_later()

    @staticmethod
    def _signal_note(fields: Dict[str, Any]) -> str:
        """Where the choice of the global signal does not apply, of what is ticked."""
        if not fields["seed_map"]:
            return "For seed maps only"
        out = []
        for names, how in (((("alff", "ALFF"), ("falff", "fALFF"), ("reho", "ReHo")),
                            "as in step 2"),
                           ((("region_matrix", "Region matrix"), ("specificity", "Specificity")),
                            "both ways")):
            ticked = [text for name, text in names if fields[name]]
            if ticked:
                out.append("%s (%s)" % (", ".join(ticked), how))
        return "Not for %s." % "; ".join(out) if out else ""

    # -- the specificity and the matrix in the results panel -----------------------

    def _refresh_pair(self, width: int) -> None:
        """The specificity in four rows under the first line of the panel, above the matrix, which
        gets the rest of the height."""
        model = self.model
        found = model.rest_specificity() if model.mode == "rest" and not model.qc_panel() else None
        gone = self.pair_table is None or not self.pair_table.winfo_exists()
        if gone:
            self.pair_table = None
        if (found, width) == self._pair_shown and gone == (found is None):
            return
        self._pair_shown = found, width
        if not gone:
            self.pair_table.destroy()
            self.pair_table = None
        if found is None:
            return
        table = self.pair_table = ttk.Frame(self.curves_frame)
        table.pack(side="top", anchor="w", after=self.curves_text, pady=(self.px(ROW), 0))
        lines = [("Specificity", "global signal kept", "taken out")] + found["rows"]
        for row, texts in enumerate(lines if found["rows"] else []):
            for column, text in enumerate(texts):
                label = ttk.Label(table, text=text, justify="left",
                                  wraplength=int(width * (0.42 if column == 0 else 0.27)))
                label.grid(row=row, column=column, sticky="nw", padx=(0, self.px(UNIT)))
        for row, text in enumerate(found["lines"], len(lines)):
            ttk.Label(table, text=text, justify="left", wraplength=width).grid(
                row=row, column=0, columnspan=3, sticky="w")

    def _draw_matrix(self, figure: Any, data: Dict[str, Any]) -> None:
        names, limit = data["names"], data["limit"]
        few = len(names) <= _NAMED
        self._matrix_axes = tuple(figure.subplots(2, 1))
        image = None
        for axes, which, title in zip(self._matrix_axes, ("keep", "out"),
                                      ("Global signal kept", "Global signal taken out")):
            axes.set_facecolor("#bbbbbb")  # a pair without a value
            image = axes.imshow(data[which], cmap="RdBu_r", vmin=-limit, vmax=limit,
                                interpolation="nearest")
            axes.set_title(title, fontsize=9)
            axes.set_xticks([])
            axes.set_yticks(range(len(names)) if few else [])
        rows = len(names) * _PITCH if few else 0.0
        matrices = self._matrix_axes

        def fitting(room: float) -> Any:
            """The names, no two the same, none wider than ``room`` points; [] if none fit."""
            probe = figure.text(0.0, 0.0, "", fontsize=6)  # measures a name: visible, or no width

            def wide(text: str) -> bool:
                probe.set_text(text)
                return probe.get_window_extent().width * 72.0 / figure.dpi > room

            limit = max(min(max(map(len, names), default=0), int(room / 2.0)), _SHORTEST)
            try:
                while limit >= _SHORTEST:
                    texts = shown_texts(names, limit, _cut_middle)
                    if not any(wide(t) for t in texts):
                        return texts
                    limit -= 1
            finally:
                probe.remove()
            logger.info("no room for the names beside the matrix")
            return []

        def shape(box: float) -> None:
            # square cells while the names have room across, else as high as the names need
            square = min(box, figure.get_figwidth() * 72.0 * (0.76 - 0.22))
            for axes in matrices:
                axes.set_aspect("equal" if square >= rows else "auto")
            if few:
                matrices[0].apply_aspect()  # where its left side is
                room = matrices[0].get_position().x0 * figure.get_figwidth() * 72.0 - _TICK
                texts = fitting(room)
                for axes in matrices:
                    axes.set_yticklabels(texts or [""] * len(names), fontsize=6)

        stack(figure, 2, rows, gap=22, top=18, bottom=5, left=0.22, right=0.76,
              least=rows or 40.0, fill=True, after=shape)
        bar = figure.colorbar(image, cax=figure.add_axes([0.8, 0.2, 0.025, 0.6]))
        bar.ax.tick_params(labelsize=7)
        bar.set_label("correlation r (the diagonal is 1)", fontsize=8)

    def _on_figure(self, event: Any) -> None:
        """A click on the picture of step 4 (``button_press_event`` of matplotlib)."""
        data = self.model.rest_matrix() if self.model.mode == "rest" else None
        if data is None or event.inaxes is None or event.inaxes not in self._matrix_axes:
            return
        row, column = int(round(event.ydata)), int(round(event.xdata))
        if 0 <= row < len(data["names"]) and 0 <= column < len(data["names"]):
            self.model.pick_pair(row, column)

    def _release_rest(self) -> None:
        """Free the Tk variables of the step in the window's thread."""
        self.rest_vars = {}
        self.rest_restrict_var = None
        self.rest_radius.var = None
        self._matrix_axes = ()
        self.pair_table = None
