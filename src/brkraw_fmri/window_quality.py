"""The body of step 3 of the fMRI window, data quality, and its curves (Tk).

:mod:`brkraw_fmri.window_model_quality` knows and does.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict

from .window_model_analysis import Say
from .window_model_quality import AFTER, BEFORE, MOTION_COLORS
from .window_picture import stack
from .quality_pdf import BLUE, INK
from .window_steps import BORDER, GROUP, ROW, UNIT, _Choice

__all__ = ["QualityBodies"]

_WRAP = (84, 122)  # px at 96 dpi of the columns item and value; the level is one line
_GRAPH = 86  # points of the axes box of one graph: 114 px at 96 dpi
_CARPET = "Signal of %d voxels, drift removed\nblack to white: -%.2g to +%.2g %%"


class QualityBodies:
    """A part of :class:`brkraw_fmri.window.FmriWindow`."""

    def _qc_body(self, body: ttk.Frame) -> None:
        self._qc_shown: Any = None  # the rows of the table that is built
        body.columnconfigure(0, weight=1)
        self.qc_missing = ttk.Label(body, justify="left")
        self.qc_missing.grid(row=0, column=0, sticky="w")
        form = self.qc_form = ttk.Frame(body)
        form.grid(row=1, column=0, sticky="ew")
        self._rows(form, 0, 1)
        self._name(form, 0, "Check")
        self.qc_var = tk.StringVar(form)
        self.qc_stages: Dict[str, ttk.Radiobutton] = {}
        for row, (stage, text) in enumerate(((BEFORE, "original scan"), (AFTER, "preprocessed"))):
            self.qc_stages[stage] = ttk.Radiobutton(
                form, text=text, value=stage, variable=self.qc_var,
                command=lambda: self._on_qc_stage(self.qc_var.get()))
            self._place(self.qc_stages[stage], row)
        self.qc_after = ttk.Label(form)  # what the preprocessed series requires
        self.qc_after.state(["disabled"])
        self.qc_after.grid(row=2, column=1, sticky="w", padx=(BORDER, 0))
        line = ttk.Frame(form)
        line.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(self.px(GROUP), self.px(ROW)))
        line.columnconfigure(0, weight=1)
        self.qc_head = ttk.Label(line, justify="left")
        self.qc_head.grid(row=0, column=0, sticky="w")
        self.qc_run = ttk.Button(line, text="Run", width=6, command=self._on_qc_run)
        self.qc_run.grid(row=0, column=1, sticky="e", padx=BORDER)
        self.qc_need = ttk.Label(line, justify="left")
        self.qc_need.grid(row=1, column=0, columnspan=2, sticky="w")
        self.qc_table = ttk.Frame(form)
        self.qc_table.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(self.px(UNIT), 0))
        self.qc_table.columnconfigure(1, weight=1)
        self.qc_text = ttk.Label(form, justify="left")
        self.qc_text.grid(row=5, column=0, columnspan=2, sticky="w", pady=(self.px(UNIT), 0))
        self.qc_map_name = self._name(form, 6, "Map on the scan")
        self.qc_map_choice = _Choice(form, self._on_qc_map, width=8)
        self._place(self.qc_map_choice.box, 6)
        self.qc_plot = ttk.Button(form, text="Plot in viewer", command=self._on_plot_motion)
        self.qc_plot.grid(row=7, column=0, columnspan=2, sticky="w", pady=(self.px(UNIT), 0))
        self.qc_plot.grid_remove()
        self._wrapped += [(self.qc_missing, self.px(40)), (self.qc_head, self.px(120)),
                          (self.qc_text, self.px(40)), (self.qc_need, self.px(40))]

    def _on_qc_stage(self, stage: str) -> None:
        self.model.set_qc_stage(stage)
        self.refresh()

    def _on_qc_map(self, choice: str) -> None:
        self.model.set_qc_map(choice)
        self.refresh()

    def _on_qc_run(self) -> None:
        if not self.model.results_open:
            self.toggle_results()
        self.model.run_qc()
        self.refresh()

    def _on_plot_motion(self) -> None:
        self.model.plot_motion()
        self.refresh()

    def _refresh_qc(self) -> None:
        model = self.model
        if model.open_part != "qc":
            return
        missing = model.qc_missing()
        # the line of a closed part is that of the window, as for every step
        self._set_line(self.qc_missing, "" if model.step_line("qc") else missing)
        if missing:
            self.qc_form.grid_remove()
            return
        self.qc_form.grid()
        self.qc_head.configure(text=model.qc_head())
        need, after = model.requires("qc"), model.qc_after_requires()
        self._state(not need, need, self.qc_run)
        self._set_line(self.qc_need, need)
        self.qc_var.set(model.qc_stage())
        self._state(not need, need, self.qc_stages[BEFORE])
        self._state(not need and not after, after or need, self.qc_stages[AFTER])
        self._set_line(self.qc_after, after)
        report, rows = model.qc_report(), model.qc_rows()
        if rows != self._qc_shown:  # step 4 changes a row of a report that stays
            self._qc_shown = rows
            for child in self.qc_table.winfo_children():
                child.destroy()
            for row, texts in enumerate(rows):
                for column, text in enumerate(texts):
                    label = ttk.Label(self.qc_table, text=text, justify="left")
                    if column < len(_WRAP):
                        label.configure(wraplength=self.px(_WRAP[column]))
                    label.grid(row=row, column=column, sticky="nw", padx=(0, 4), pady=1)
        if report is None:
            self.qc_table.grid_remove()  # an empty frame keeps the height it had
        else:
            self.qc_table.grid()
        self._set_line(self.qc_text, self._brief(model.qc_lines()))
        if model.qc_shown() is None:
            self.qc_map_name.grid_remove()
            self.qc_map_choice.box.grid_remove()
        else:
            self.qc_map_name.grid()
            self.qc_map_choice.box.grid()
            self.qc_map_choice.set(model.qc_map_options(), model.qc_map_choice())
        if model.can_plot_motion():
            self.qc_plot.grid()
        else:
            self.qc_plot.grid_remove()
        self._fit_later()

    def _release_qc(self) -> None:
        """Free the Tk variable of the step in the window's thread."""
        self.qc_var = None

    # -- the curves in the results panel ------------------------------------------

    def _refresh_qc_curves(self, width: int) -> None:
        saved = self.model.qc_saved()
        data = self.model.qc_shown().curves
        some = any(data[name] is not None for name in ("motion", "parameters", "dvars"))
        any_picture = some or data["carpet"] is not None or data["histogram"] is not None
        failed = self._show_figure(data, self._draw_qc if any_picture else None, width)
        if saved is not None:
            text = ("%s. " % Say.MARKED if some else "") + saved.left_out()
        else:
            text = Say.MARKED if some else "There is no curve: the table says why."
        self.curves_text.configure(text=failed or text)

    def _draw_qc(self, figure: Any, data: Dict[str, Any]) -> None:
        moved = data["parameters"]
        shown = [("motion", Say.MOTION, "mm")] if data["motion"] is not None else []
        if moved is not None:
            shown += [("translations", "Translation", "mm"), ("rotations", "Rotation", "deg")]
        if data["dvars"] is not None:  # the last one
            shown.append(("dvars", "DVARS over its median", ""))
        times = len(shown)  # the rows whose x is the volume of the scan
        if data.get("carpet") is not None:
            shown.append(("carpet", "", ""))
            times += 1
        if data.get("histogram") is not None:
            shown.append(("histogram", "tSNR of %d voxels" % data["histogram"]["count"],
                          "% of voxels"))
        ends = (data["volume"][0] - 0.5, data["volume"][-1] + 0.5)
        for row, (axes, (name, title, unit)) in enumerate(zip(
                figure.subplots(len(shown), 1, squeeze=False)[:, 0], shown)):
            axes.set_ylabel(unit, fontsize=8)
            axes.tick_params(labelsize=7)
            if name == "histogram":
                _draw_histogram(axes, data["histogram"])
                axes.set_title(title, fontsize=9)
                continue
            axes.set_xlim(*ends)
            if row == times - 1:
                axes.set_xlabel("volume of the scan", fontsize=8)
            if name == "carpet":
                y, most = data["carpet"]
                axes.imshow(y, aspect="auto", cmap="gray", vmin=-most, vmax=most,
                            interpolation="nearest", extent=(*ends, 0, 1))
                axes.set_yticks([])
                axes.set_title(_CARPET % (len(y), most, most), fontsize=8)
                continue
            if name in ("translations", "rotations"):
                first = 0 if name == "translations" else 3
                labels = moved[name[:-1] + "_labels"]
                for i, label in enumerate(labels):
                    axes.plot(data["volume"], moved[name][:, i], linewidth=0.9, label=label[:2],
                              color="#%02x%02x%02x" % MOTION_COLORS[first + i])
                # the names stand beside the title, not on the curves
                axes.set_title(title, fontsize=9, loc="left")
                axes.legend(fontsize=6, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                            frameon=False, borderaxespad=0.1)
                continue
            for volume in data[name + "_marked"]:
                axes.axvline(data["volume"][volume], color="#e09a00", alpha=0.5)
            axes.plot(data["volume"], data[name], color="#2a78d6", linewidth=0.9)
            if name == "motion" and data["motion_limit"] is not None:
                axes.axhline(data["motion_limit"], color="#c62828", linewidth=0.8,
                             linestyle="--", label="limit %g mm" % data["motion_limit"])
                axes.legend(fontsize=7)
            axes.set_title(title, fontsize=9)
        more = any(name in ("carpet", "histogram") for name, _title, _unit in shown)
        stack(figure, len(shown), _GRAPH, gap=46 if more else 34,
              top=32 if shown[0][0] == "carpet" else 20, bottom=34, left=0.15, right=0.97,
              least=20.0, fill=False)


def _draw_histogram(axes: Any, bars: Dict[str, Any]) -> None:
    """The bars of the PDF, with a line at the median and its number."""
    low, top, median = bars["low"], bars["top"], bars["median"]
    edges = bars["edges"]
    axes.bar(edges[:-1], bars["share"], width=edges[1:] - edges[:-1], align="edge", color=BLUE,
             edgecolor="white", linewidth=0.5)
    axes.set_xlim(low, top)
    # the tallest bar ends below the number of the median
    axes.set_ylim(0, 1.35 * bars["share"].max())
    axes.axvline(median, color=INK, linewidth=1.2)
    late = median - low > 0.6 * (top - low)  # then the text stands before the line
    axes.annotate("median %.3g" % median, (median, 0.84), xycoords=axes.get_xaxis_transform(),
                  xytext=(-3 if late else 3, 0), textcoords="offset points",
                  ha="right" if late else "left", fontsize=8)
    axes.set_xlabel("tSNR", fontsize=8)
