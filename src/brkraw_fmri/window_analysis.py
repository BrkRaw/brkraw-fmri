"""The body of step 4 of the fMRI window and its curves (Tk).

:mod:`brkraw_fmri.window_model_analysis` knows and does.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from typing import Any, Dict, List, Optional, Tuple

from .window_model_analysis import (
    AVERAGE_HELP,
    EVENT_MARKS,
    Say,
    average_condition,
    cluster_texts,
    curve_colors,
    curve_looks,
    curve_parts,
    draw_curves,
    event_marks,
    run_title,
)
from .window_picture import Picture, SavePicture, plain
from .window_steps import BORDER, EDGE, GROUP, ROW, UNIT, _cut_middle

__all__ = ["AnalysisBodies", "curve_colors"]

_ROWS = 5  # clusters seen at once
_VIEW = ("compare", "map")  # what is shown of the result: free while the step is locked
_REGIONS = 4  # regions of a cluster seen at once
_TABLE = (("size", "voxels", 46), ("volume", "mm3", 54), ("peak", "peak z", 44),
          ("at", "place x, y, z", 82), ("p_fwe", "p (FWE)", 54))
#: The table of clusters by atlas region: wider than the panel, so it scrolls sideways.
_REGION_TABLE = (("name", "region", 110),) + _TABLE[:-1] + (("p_fwe", "p (FWE), largest part", 130),)
_RESPONSES = [("responses", "*.json"), ("all", "*")]
_SHOWN = 26  # characters of the name of a map in the list of those on the scan
#: The rare choices of the GLM: (setting, text, tooltip).
_RARE = (("two_sided", "Two-sided",
          "On: clusters above and below 0, p of both sides.\n"
          "Off: only above 0, p, correction and clusters of that side."),
         ("averaged", "GLM on the averaged block",
          "The GLM is fitted to the average around the events, not to the whole run.\n"
          "Its p values rest on the average and are no test over the whole run."))


class _ResponseEditor:
    """The dialog of "Save as...": a name, and the parameters of the response with their limits."""

    def __init__(self, view: Any, base: Any) -> None:
        from .hrf import fields_of

        self.view, self.base, self.key = view, base, view.model.key
        side, unit = view.px(2 * EDGE), view.px(UNIT)
        window = self.window = tk.Toplevel(view.root)
        window.title("Save response as")
        window.transient(view.root.winfo_toplevel())
        window.resizable(False, False)
        form = ttk.Frame(window, padding=side)
        form.grid(row=0, column=0, sticky="nsew")
        ttk.Label(form, text="Name").grid(row=0, column=0, sticky="w", padx=(0, side))
        self.name = ttk.Entry(form, width=24)
        self.name.grid(row=0, column=1, columnspan=2, sticky="ew", pady=view.px(ROW))
        self.entries: Dict[str, Any] = {}  # parameter -> (its entry, the text it began with)
        for row, one in enumerate(fields_of(base.spec), 1):
            ttk.Label(form, text=one.name).grid(row=row, column=0, sticky="w", padx=(0, side))
            entry, text = ttk.Entry(form, width=10), "%.6g" % base.spec.params[one.name]
            entry.insert(0, text)
            entry.grid(row=row, column=1, sticky="w", pady=view.px(ROW))
            self.entries[one.name] = entry, text
            ttk.Label(form, text=("%s  %g to %g" % (one.unit, one.low, one.high)).strip()).grid(
                row=row, column=2, sticky="w", padx=(unit, 0))
        self.message = ttk.Label(form, justify="left", wraplength=view.px(300))
        self.message.grid(row=20, column=0, columnspan=3, sticky="w")
        buttons = ttk.Frame(form)
        buttons.grid(row=21, column=0, columnspan=3, sticky="e", pady=(unit, 0))
        for column, (text, command) in enumerate((("Save", self.save), ("Cancel", window.destroy))):
            ttk.Button(buttons, text=text, command=command).grid(row=0, column=column,
                                                                 padx=(unit, 0))
        for entry in [self.name] + [entry for entry, _text in self.entries.values()]:
            entry.bind("<Return>", lambda e: self.save())
        window.bind("<Escape>", lambda e: window.destroy())
        self.name.focus_set()

    def save(self) -> None:
        # a text that was not touched has fewer digits than its value: only the others are taken
        values = {name: entry.get().strip() for name, (entry, text) in self.entries.items()
                  if entry.get().strip() != text}
        why = self.view.model.save_response(self.base, self.name.get(), values, self.key)
        if why:
            self.message.configure(text=why)
        else:
            self.window.destroy()


class _RegionChooser:
    """The dialog of the atlas regions that clusters are made of."""

    def __init__(self, view: Any) -> None:
        self.view, self.key = view, view.model.key
        self.regions = view.model.cluster_region_options()
        chosen = view.model.glm_fields()["cluster_regions"]
        side, unit = view.px(2 * EDGE), view.px(UNIT)
        window = self.window = tk.Toplevel(view.root)
        window.title("Atlas regions of the clusters")
        window.transient(view.root.winfo_toplevel())
        form = ttk.Frame(window, padding=side)
        form.grid(row=0, column=0, sticky="nsew")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        form.columnconfigure(0, weight=1)
        form.rowconfigure(0, weight=1)
        names = self.list = tk.Listbox(form, selectmode="multiple", exportselection=False,
                                       width=36, height=min(max(len(self.regions), 4), 16))
        names.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(form, orient="vertical", command=names.yview)
        bar.grid(row=0, column=1, sticky="ns")
        names.configure(yscrollcommand=bar.set)
        for at, (label, name) in enumerate(self.regions):
            names.insert("end", name)
            if chosen is None or label in chosen:
                names.selection_set(at)
        buttons = ttk.Frame(form)
        buttons.grid(row=1, column=0, columnspan=2, sticky="e", pady=(unit, 0))
        for column, (text, command) in enumerate((
                ("All", lambda: names.selection_set(0, "end")),
                ("None", lambda: names.selection_clear(0, "end")),
                ("OK", self.take), ("Cancel", window.destroy))):
            ttk.Button(buttons, text=text, width=7, command=command).grid(row=0, column=column,
                                                                          padx=(unit, 0))
        window.bind("<Escape>", lambda e: window.destroy())

    def take(self) -> None:
        chosen = [self.regions[at][0] for at in self.list.curselection()]
        if not chosen:  # no region makes no cluster
            self.window.bell()
            return
        if self.key == self.view.model.key:  # not for another scan than the list was of
            self.view._on_glm_choice("cluster_regions",
                                     None if len(chosen) == len(self.regions) else chosen)
        self.window.destroy()


class AnalysisBodies:
    """A part of :class:`brkraw_fmri.window.FmriWindow`."""

    def _init_glm_state(self) -> None:
        self.response_editor: Optional[_ResponseEditor] = None
        self.curves_frame: Optional[ttk.Frame] = None
        self.curves_text: Optional[ttk.Label] = None
        self.curves_tip: Any = None
        self.curves_canvas: Any = None
        self.curves_picture: Any = None
        self.picture_window: Any = None
        self._curves_shown: Any = None  # (draw, data) of the picture that is seen
        self._curves_drawn: Any = None
        self._curves_failed = ""
        self._clusters_shown: Any = None
        self.region_chooser: Optional[_RegionChooser] = None
        self._regions_shown: Any = None
        self._response_drawn: Any = None
        self._maps_shown: Any = None
        self.glm_more_open = False
        self._release_curves_bar()

    def _release_curves_bar(self) -> None:
        """Forget the choices above the curves, and free their Tk variable in this thread."""
        self.curves_bar: Optional[ttk.Frame] = None
        self.curves_button: Any = None
        self.curves_menu: Any = None
        self.curves_region: Any = None
        self.curves_keep: Any = None
        self.curves_keep_var: Optional[tk.BooleanVar] = None
        self.curves_events: Any = None
        self.curves_marks: Dict[str, Any] = {}
        self._curves_options: Any = None

    # -- step 4 ----------------------------------------------------------------

    def _four_body(self, body: ttk.Frame) -> None:
        from .window import _Field
        from .window_steps import _Choice

        body.columnconfigure(0, weight=1)
        self.glm_missing = ttk.Label(body, justify="left")
        self.glm_missing.grid(row=0, column=0, sticky="w")
        form = self.glm_form = ttk.Frame(body)
        form.grid(row=1, column=0, sticky="ew")
        self._rows(form, 0, *range(4, 10), 11)
        self.glm_choices: Dict[str, Any] = {}
        self._name(form, 0, "Response")
        self._response_rows(form)
        for row, (name, text) in enumerate((("compare", "Compare"),
                                            ("p", "Threshold p <"), ("correction", "Correction"),
                                            ("smallest", "Smallest cluster"), ("map", "Map")), 4):
            self._name(form, row, text)
            if name == "p":
                self.glm_p = _Field(form, lambda text, key: self.model.set_glm_field("p", text)
                                    if key == self.model.key else "", self._report_glm,
                                    self.background)
                self._place(self.glm_p.frame, row)
                continue
            if name == "smallest":
                line = ttk.Frame(form)
                self._place(line, row)
                self.glm_smallest = _Field(line, lambda text, key: self.model.set_glm_view(
                    "smallest", text) if key == self.model.key else "", self._report_glm,
                    self.background)
                self.glm_smallest.frame.grid(row=0, column=0)
                ttk.Label(line, text="voxels").grid(row=0, column=1, padx=(self.px(UNIT), 0))
                continue
            choice = _Choice(form, lambda value, n=name: self._on_glm_choice(n, value))
            self._place(choice.box, row, fill=True)
            self.glm_choices[name] = choice
        gap = self.px(GROUP)
        self._clusters_by_rows(form, 9)
        self._maps_rows(form, 11)
        self._more_rows(form, 13)
        self.glm_run = ttk.Button(form, text="Run", width=6, command=self._on_glm_run)
        self.glm_run.grid(row=15, column=1, sticky="e", padx=BORDER, pady=(gap, self.px(ROW)))
        self.glm_need = ttk.Label(form, justify="left")
        self.glm_need.grid(row=16, column=0, columnspan=2, sticky="w")
        self.glm_text = ttk.Label(form, justify="left")
        self.glm_text.grid(row=17, column=0, columnspan=2, sticky="w", pady=(self.px(UNIT), 0))
        self._cluster_table(form, 18)
        frame = self.glm_parts = ttk.Frame(form)
        frame.grid(row=19, column=0, columnspan=2, sticky="ew", pady=(gap, 0))
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text="Regions of the cluster (click: its curves)").grid(
            row=0, column=0, columnspan=2, sticky="w")
        parts = self.glm_regions = ttk.Treeview(
            frame, columns=("region", "voxels"), show="headings", height=_REGIONS,
            selectmode="browse", style="FmriClusters.Treeview")
        for name, width, anchor in (("region", 200, "w"), ("voxels", 60, "e")):
            parts.heading(name, text=name, anchor=anchor)
            parts.column(name, width=self.px(width), minwidth=self.px(40), anchor=anchor,
                         stretch=name == "region")
        parts.grid(row=1, column=0, sticky="ew")
        bar = ttk.Scrollbar(frame, orient="vertical", command=parts.yview)
        bar.grid(row=1, column=1, sticky="ns")
        parts.configure(yscrollcommand=bar.set)
        parts.bind("<ButtonRelease-1>", self._on_region)
        self._wrapped += [(self.glm_missing, self.px(40)), (self.glm_text, self.px(40)),
                          (self.glm_need, self.px(40))]
        self._rest_body(body, 2)

    # -- clusters by atlas region, and the table of the clusters ----------------

    def _clusters_by_rows(self, form: ttk.Frame, row: int) -> None:
        """"Clusters": of connected voxels or by atlas region, with the regions and the drop of
        small parts for the second."""
        from .window import _Tooltip
        from .window_model_analysis import CLUSTERS_BY

        self._name(form, row, "Clusters")
        line = ttk.Frame(form)
        self._place(line, row)
        self.glm_by_var = tk.StringVar(form)
        self.glm_by: Dict[str, ttk.Radiobutton] = {}
        for at, (value, text) in enumerate(CLUSTERS_BY):
            button = ttk.Radiobutton(line, text=text, value=value, variable=self.glm_by_var,
                                     command=lambda v=value: self._on_glm_choice("clusters_by", v))
            button.grid(row=at, column=0, sticky="w", padx=BORDER)
            self.glm_by[value] = button
        frame = self.glm_by_region = ttk.Frame(form)
        frame.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        self.glm_regions_button = ttk.Button(frame, text="All regions", width=20,
                                             command=self._on_glm_region_list)
        self.glm_regions_button.grid(row=0, column=0, sticky="w", pady=self.px(ROW))
        self.glm_drop_var = tk.BooleanVar(frame)
        drop = self.glm_drop = ttk.Checkbutton(
            frame, text="Drop parts below the estimated size", variable=self.glm_drop_var,
            command=lambda: self._on_glm_choice("drop_small_parts", self.glm_drop_var.get()))
        drop.grid(row=1, column=0, sticky="w", pady=self.px(ROW))
        drop.why_tip = _Tooltip(drop, "")

    def _cluster_table(self, form: ttk.Frame, row: int) -> None:
        """The table of the clusters, where a click goes, and the label layer."""
        from .window_model_analysis import GOTO

        frame = self.glm_clusters = ttk.Frame(form)
        frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(self.px(GROUP), 0))
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text="Clusters (click: row to go, head to sort)").grid(
            row=0, column=0, columnspan=2, sticky="w")
        line = tkfont.Font(root=self.root, name="TkDefaultFont", exists=True).metrics("linespace")
        ttk.Style(self.root).configure("FmriClusters.Treeview", rowheight=line + self.px(4))
        # the table is placed, so that the columns of the atlas regions do not widen the panel
        holder = self.glm_holder = ttk.Frame(frame)
        holder.grid(row=1, column=0, sticky="ew")
        tree = self.glm_tree = ttk.Treeview(holder, show="headings", height=_ROWS,
                                            selectmode="browse", style="FmriClusters.Treeview")
        self._table_columns: Optional[bool] = None
        self._set_table(False)
        holder.configure(width=tree.winfo_reqwidth(), height=tree.winfo_reqheight())
        tree.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        bar.grid(row=1, column=1, sticky="ns")
        sideways = self.glm_sideways = ttk.Scrollbar(frame, orient="horizontal",
                                                     command=tree.xview)
        sideways.grid(row=2, column=0, sticky="ew")
        sideways.grid_remove()
        tree.configure(yscrollcommand=bar.set, xscrollcommand=sideways.set)
        # the release too: a click on the row that is selected already moves the crosshair again
        tree.bind("<<TreeviewSelect>>", self._on_cluster)
        tree.bind("<ButtonRelease-1>", self._on_cluster)
        line_ = ttk.Frame(frame)
        line_.grid(row=3, column=0, columnspan=2, sticky="w", pady=self.px(ROW))
        ttk.Label(line_, text="Go to").grid(row=0, column=0, padx=(0, self.px(UNIT)))
        self.glm_goto_var = tk.StringVar(frame)
        self.glm_goto: Dict[str, ttk.Radiobutton] = {}
        for at, (value, text) in enumerate(GOTO, 1):
            button = ttk.Radiobutton(line_, text=text, value=value, variable=self.glm_goto_var,
                                     command=lambda v=value: self._on_glm_goto(v))
            button.grid(row=0, column=at, padx=(0, self.px(UNIT)))
            self.glm_goto[value] = button
        self.glm_layer_button = ttk.Button(frame, text="Make label layer", width=18,
                                           command=self._on_glm_layer)
        self.glm_layer_button.grid(row=4, column=0, columnspan=2, sticky="w", pady=self.px(ROW))

    def _set_table(self, by_region: bool) -> None:
        """The columns of the table of the clusters of one of the two ways."""
        if self._table_columns == by_region:
            return
        self._table_columns = by_region
        tree, table = self.glm_tree, _REGION_TABLE if by_region else _TABLE
        tree.configure(columns=[name for name, _text, _width in table])
        for name, text, width in table:
            tree.heading(name, text=text, command=lambda n=name: self._on_glm_sort(n))
            tree.column(name, width=self.px(width), minwidth=self.px(40),
                        anchor="w" if name == "name" else "e", stretch=not by_region)

    def _on_glm_sort(self, column: str) -> None:
        """Numbers begin with the largest, the rest with the first; a second click turns it."""
        now = self.model.glm_fields()["sort"]
        down = column in ("size", "volume", "peak")
        self.model.set_glm_view("sort", [column, not now[1] if now and now[0] == column else down])
        self.refresh()

    def _on_glm_goto(self, value: str) -> None:
        self.model.set_glm_view("goto", value)
        self.refresh()

    def _on_glm_layer(self) -> None:
        self.model.make_cluster_layer()
        self.refresh()

    def _on_glm_region_list(self) -> None:
        if not self.model.cluster_region_options():
            return
        if self.region_chooser is not None and self.region_chooser.window.winfo_exists():
            self.region_chooser.window.destroy()
        self.region_chooser = _RegionChooser(self)

    def _refresh_clusters_by(self, free: bool, why: str) -> None:
        fields, regions = self.model.glm_fields(), self.model.cluster_region_options()
        by_region = fields["clusters_by"] == "region"
        self.glm_by_var.set(fields["clusters_by"])
        self._state(free, why, self.glm_by["voxels"])
        self._state(free and bool(regions), "Requires: atlas" if not regions else why,
                    self.glm_by["region"])
        if not by_region:
            self.glm_by_region.grid_remove()
            return
        self.glm_by_region.grid()
        chosen = fields["cluster_regions"]
        self.glm_regions_button.configure(
            text="All regions" if chosen is None
            else Say.REGIONS % (len(chosen), max(len(regions), len(chosen))))
        self._state(free and bool(regions), why or "Requires: atlas", self.glm_regions_button)
        self.glm_drop_var.set(bool(fields["drop_small_parts"]))
        self._state(free, why, self.glm_drop)
        self.glm_drop.why_tip.say("\n".join(t for t in (
            "Only the connected parts of a region with at least the smallest size stay.\n"
            "Parts are not added up to reach it.", "" if free else why) if t))

    def _refresh_clusters(self) -> None:
        model = self.model
        kept = model.glm_result()
        by_region = kept is not None and kept.result.settings.clusters_by == "region"
        rows: List[Dict[str, Any]] = model.glm_table()
        self.glm_goto_var.set(model.glm_fields()["goto"])
        if (by_region, rows) != self._clusters_shown:
            self._clusters_shown = by_region, rows
            tree = self.glm_tree
            tree.delete(*tree.get_children())
            self._set_table(by_region)
            for index, row in enumerate(rows):
                texts = cluster_texts(row)
                if by_region:
                    texts = (row["name"] + (" (below 0)" if row["sign"] < 0 else ""),) + texts
                tree.insert("", "end", iid=str(index), values=texts)
        if by_region:
            self.glm_sideways.grid()
        else:
            self.glm_sideways.grid_remove()
        if rows:
            self.glm_clusters.grid()
        else:
            self.glm_clusters.grid_remove()

    def _response_rows(self, form: ttk.Frame) -> None:
        """The list of the responses with "Save as...", the line of the kernel and its picture, the
        own ones."""
        from .window import _Tooltip
        from .window_steps import _Choice

        unit = self.px(UNIT)
        line = ttk.Frame(form)
        line.columnconfigure(0, weight=1)
        self._place(line, 0, fill=True)
        choice = self.glm_choices["response"] = _Choice(
            line, lambda value: self._on_glm_choice("response", value), width=10)
        choice.limit = 19  # the list is wider than it asks for: it fills its row
        choice.box.grid(row=0, column=0, sticky="ew", padx=(BORDER, 0))
        self.response_save = ttk.Button(line, text="Save as...", width=9,
                                        command=self._on_response_save)
        self.response_save.grid(row=0, column=1, padx=(unit, BORDER))
        self.response_line = ttk.Label(form)
        self.response_line.grid(row=1, column=1, sticky="w", padx=(BORDER, 0))
        self.response_picture = tk.Canvas(form, width=self.px(130), height=self.px(48),
                                          highlightthickness=0, borderwidth=0,
                                          background=self.background)
        self.response_picture.grid(row=2, column=1, sticky="w", padx=(BORDER, 0))
        self.response_tip = _Tooltip(self.response_picture, "")
        own = ttk.Frame(form)
        own.grid(row=3, column=0, columnspan=2, sticky="e", padx=(0, BORDER), pady=self.px(ROW))
        self.response_buttons = {}
        for column, (text, command) in enumerate((("Remove", self._on_response_remove),
                                                  ("Import...", self._on_response_import),
                                                  ("Export...", self._on_response_export))):
            button = self.response_buttons[text] = ttk.Button(own, text=text, width=9,
                                                              command=command)
            button.grid(row=0, column=column, padx=(unit, 0))

    def _maps_rows(self, form: ttk.Frame, row: int) -> None:
        """The maps on the scan: "Keep" for the chosen one, and a line for each with "Remove"."""
        self._name(form, row, "Maps on the scan")
        self.glm_keep = ttk.Button(form, text="Keep map", width=10, command=self._on_glm_keep)
        self._place(self.glm_keep, row)
        self.glm_maps = ttk.Frame(form)
        self.glm_maps.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        self.glm_maps.columnconfigure(0, weight=1)
        self.glm_map_rows: List[Tuple[ttk.Label, ttk.Label, ttk.Button]] = []

    def _more_rows(self, form: ttk.Frame, row: int) -> None:
        """"More options" of the GLM."""
        from .window import _Tooltip

        self.glm_more_button = ttk.Button(form, command=self._on_glm_more)
        self.glm_more_button.grid(row=row, column=0, columnspan=2, sticky="w",
                                  pady=(self.px(GROUP), 0))
        more = self.glm_more = ttk.Frame(form)
        more.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        self._rows(more, *range(len(_RARE) + 5))
        self.glm_checks: Dict[str, Tuple[ttk.Checkbutton, tk.BooleanVar]] = {}
        for at, (name, text, tip) in enumerate(_RARE):
            var = tk.BooleanVar(more)
            button = ttk.Checkbutton(more, text=text, variable=var, command=lambda n=name:
                                     self._on_glm_choice(n, self.glm_checks[n][1].get()))
            button.grid(row=at, column=0, columnspan=2, sticky="w", pady=self.px(ROW))
            button.why_tip = _Tooltip(button, tip)
            self.glm_checks[name] = button, var
        self._cluster_rows(more, len(_RARE))
        self._average_rows(more, len(_RARE) + 2)

    def _average_rows(self, more: ttk.Frame, row: int) -> None:
        """The event average and its SEM as 4D images in the viewer, under "More options"."""
        from .window import _Tooltip
        from .window_steps import _Choice

        _Tooltip(self._name(more, row, "Average of"),
                 "Choose the condition for the 4D event average and SEM images.\n" + AVERAGE_HELP)
        choice = self.average_choice = _Choice(more, self._on_average_condition)
        self._place(choice.box, row, fill=True)
        self.average_buttons: Dict[str, ttk.Button] = {}
        for at, kind in enumerate(("mean", "sem"), 1):
            button = self.average_buttons[kind] = ttk.Button(
                more, command=lambda k=kind: self._on_average(k))
            button.grid(row=row + at, column=0, columnspan=2, sticky="w", pady=self.px(ROW))

    def _on_average_condition(self, value: str) -> None:
        self.model.set_glm_view("average_condition", value)
        self.refresh()

    def _on_average(self, kind: str) -> None:
        if self.model.shown_average() == kind:
            self.model.close_average()
        else:
            self.model.show_average(self.model.glm_fields()["average_condition"], kind)
        self.refresh()

    def _refresh_average(self, condition: str) -> None:
        model = self.model
        options = model.average_options()
        self.average_choice.set(options, average_condition(condition, options))
        shown, need = model.shown_average(), model.average_missing()
        for kind, text in (("mean", "average image"), ("sem", "SEM image")):
            button, on = self.average_buttons[kind], shown == kind
            button.configure(text=("Close " if on else "Show ") + text)
            self._state(on or (not need and not model.step_busy), need or Say.WAIT, button)

    def _cluster_rows(self, more: ttk.Frame, row: int) -> None:
        """The connectivity and the number of simulations, under "More options"."""
        from .window import _Field, _Tooltip
        from .window_steps import _Choice

        _Tooltip(self._name(more, row, "Connectivity"),
                 "Which voxels belong to one cluster: 6 shares a face,\n"
                 "18 also an edge, 26 also a corner.")
        # not one of ``glm_choices``: those are seen whether "More options" is open or not
        choice = self.glm_connectivity = _Choice(
            more, lambda value: self._on_glm_choice("connectivity", value))
        self._place(choice.box, row, fill=True)
        _Tooltip(self._name(more, row + 1, "Simulations"),
                 "Noise images that give the smallest cluster of the correction\n"
                 "and the p (FWE) of each cluster.")
        self.glm_n_sim = _Field(more, lambda text, key: self.model.set_glm_field("n_sim", text)
                                if key == self.model.key else "", self._report_glm,
                                self.background)
        self._place(self.glm_n_sim.frame, row + 1)

    def _on_glm_more(self) -> None:
        self.glm_more_open = not self.glm_more_open
        self.refresh()

    def _on_glm_keep(self) -> None:
        fields = self.model.glm_fields()
        if fields["off"]:  # it was taken from the scan: it is chosen again
            self.model.set_glm_view("map", fields["map"])
        else:
            self.model.set_glm_view("keep", "")
        self.refresh()

    def _refresh_maps(self) -> None:
        """The maps on the scan, one line and its colors for each."""
        from .window import _Tooltip

        shown, off = self.model.glm_shown(), self.model.glm_fields()["off"]
        kept = [one for one in shown if one["chosen"] and one["beside"]]
        self.glm_keep.configure(text="Show map" if off and not kept else "Keep map")
        self._state(bool(self.model.glm_result()) and not kept,
                    "This map is kept: choose another one to show both" if kept
                    else "Requires: result", self.glm_keep)
        if self.glm_keep.instate(["!disabled"]):
            self.glm_keep.why_tip.say(
                "Puts the chosen map on the scan again" if off
                else "The chosen map stays on the scan when you choose another one")
        if shown == self._maps_shown:
            return
        self._maps_shown = shown
        for widgets in self.glm_map_rows:
            for widget in widgets:
                widget.destroy()
        self.glm_map_rows = []
        for row, one in enumerate(shown):
            place = one["compare"], one["map"]
            name = ttk.Label(self.glm_maps, text=_cut_middle(one["text"], _SHOWN))
            name.grid(row=2 * row, column=0, sticky="w")
            _Tooltip(name, one["text"])
            about = ttk.Label(self.glm_maps, text=one["about"])
            about.grid(row=2 * row + 1, column=0, columnspan=2, sticky="w",
                       padx=(self.px(GROUP), 0))
            button = ttk.Button(self.glm_maps, text="Remove", width=8,
                                command=lambda p=place: self._on_glm_away(p))
            button.grid(row=2 * row, column=1, sticky="e", padx=(self.px(UNIT), BORDER),
                        pady=self.px(ROW))
            self.glm_map_rows.append((name, about, button))
        if shown:
            self.glm_maps.grid()
        else:
            self.glm_maps.grid_remove()

    def _on_glm_away(self, place: Tuple[str, str]) -> None:
        self.model.set_glm_view("away", place)
        self.refresh()

    def _refresh_picture(self) -> None:
        """The response as the model takes it, against the time from the event."""
        curve = self.model.response_curve()
        canvas = self.response_picture
        if curve is None:
            canvas.grid_remove()
            self._response_drawn = None
            return
        canvas.grid()
        time, values = curve
        made = time.tobytes(), values.tobytes()
        if made == self._response_drawn:
            return
        self._response_drawn = made
        width, height = int(canvas.cget("width")), int(canvas.cget("height"))
        edge, below = self.px(3), tkfont.Font(
            root=self.root, name="TkSmallCaptionFont", exists=True).metrics("linespace")
        low, high = min(float(values.min()), 0.0), max(float(values.max()), 0.0)
        across = (width - 2 * edge) / (float(time[-1]) or 1.0)
        up = (height - below - 2 * edge) / ((high - low) or 1.0)
        zero = edge + up * high
        canvas.delete("all")
        canvas.create_line(edge, zero, width - edge, zero, fill="#a0a0a0", tags="zero")
        canvas.create_line(*[v for t, h in zip(time, values)
                             for v in (edge + across * float(t), zero - up * float(h))],
                           fill="#1f77b4", width=max(self.px(2) - 1, 1), tags="response")
        for x, anchor, text in ((edge, "sw", "0"), (width - edge, "se", "%.3g s" % time[-1])):
            canvas.create_text(x, height, anchor=anchor, text=text, font="TkSmallCaptionFont",
                               tags="axis")
        self.response_tip.say("The response to a short event as the model takes it, %.3g s from the "
                              "event on; its peak is at %.3g s" % (time[-1], time[values.argmax()]))

    def _on_response_save(self) -> None:
        base = self.model.response_shown()
        if base is None or self.model.key is None:
            return
        if self.response_editor is not None and self.response_editor.window.winfo_exists():
            self.response_editor.window.destroy()
        self.response_editor = _ResponseEditor(self, base)

    def _on_response_remove(self) -> None:
        name = self.model.glm_fields()["response"]
        if messagebox.askokcancel("Remove", "Remove the response \"%s\"?" % name,
                                  parent=self.root):
            self.model.remove_response()

    def _on_response_import(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Import responses",
                                          filetypes=_RESPONSES)
        if path:
            self.model.import_responses(str(path))

    def _on_response_export(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.root, title="Export own responses",
                                            defaultextension=".json", filetypes=_RESPONSES)
        if path:
            self.model.export_responses(str(path))

    def _refresh_response(self, free: bool, why: str) -> None:
        """The line of the kernel, where the response comes from, and what can be done with it."""
        from .hrf import shape_text

        shown, own = self.model.response_shown(), self.model.own_responses()
        self._set_line(self.response_line, "" if shown is None else shape_text(shown.spec))
        self._refresh_picture()
        if shown is not None:
            # a FIR has no line of a kernel: its step is told here
            step = shown.parameters_text(self.model.response_tr()) if shown.spec.name == "fir" else ""
            self.glm_choices["response"].tip.say("\n".join(t for t in (
                shown.name, step, shown.source_text(), shown.study_text(), shown.difference(),
                "" if free else why) if t))
        self._state(shown is not None, "Requires: response", self.response_save)
        need = "Requires: own response"
        self._state(self.model.glm_fields()["response"] in own, need,
                    self.response_buttons["Remove"])
        self._state(bool(own), need, self.response_buttons["Export..."])

    def _on_glm_choice(self, name: str, value: Any) -> None:
        if name in _VIEW:
            self.model.set_glm_view(name, value)
        else:
            self.model.message4 = self.model.set_glm_field(name, value)
        self.refresh()

    def _on_glm_run(self) -> None:
        self.glm_p.commit()
        self.glm_smallest.commit()
        self.glm_n_sim.commit()
        # never with another value than is seen
        if self.glm_p.error or self.glm_smallest.error or self.glm_n_sim.error:
            return
        if not self.model.results_open:
            self.toggle_results()
        self.model.run_glm()
        self.refresh()

    def _on_cluster(self, event: tk.Event) -> None:
        chosen = self.glm_tree.selection()
        if event.type == tk.EventType.ButtonRelease and not self.glm_tree.identify_row(event.y):
            return  # on the heading or below the rows
        if chosen:
            self.model.show_cluster(int(chosen[0]))

    def _on_region(self, event: tk.Event) -> None:
        """The curves of the part of the cluster in the region that was clicked."""
        row = self.glm_regions.identify_row(event.y)
        if row and int(row):  # 0: the voxels in no region
            self.model.set_glm_view("region", row)
            self.model.set_glm_view("curves", "part")
            if not self.model.results_open:
                self.toggle_results()

    def _report_glm(self) -> None:
        self._set_line(self.glm_text, self._brief("\n".join(
            t for t in (self.glm_p.error, self.glm_smallest.error,
                        self.glm_n_sim.error, self.model.glm_lines()) if t)))
        self._fit_later()

    def _refresh_four(self) -> None:
        model = self.model
        if model.open_part != "four":
            return
        task = model.mode == "task"
        missing = model.glm_missing() if task else model.rest_missing()
        # the line of a closed part is that of the window, as for every step
        self._set_line(self.glm_missing, "" if model.step_line("four") else missing)
        for form, shown in ((self.glm_form, task), (self.rest_form, not task)):
            if shown and not missing:
                form.grid()
            else:
                form.grid_remove()
        if missing:
            return
        if not task:
            self._refresh_rest()
            return
        fields, free = model.glm_fields(), model.can_change("glm")
        why, need = model.why_off("glm"), model.requires("four")
        options = dict(model.glm_options(), compare=[(n, n) for n in model.glm_comparisons()])
        for name, choice in self.glm_choices.items():
            choice.set(options[name], fields[name], free=free or name in _VIEW, why=why)
        self.glm_connectivity.set(options["connectivity"], fields["connectivity"], free=free,
                                  why=why)
        self._refresh_response(free, why)
        self.glm_p.show("%.6g" % fields["p"], model.key, free, why)
        self.glm_n_sim.show("%d" % fields["n_sim"], model.key, free, why)
        least = fields["smallest"]  # it only chooses what is shown: free while the step is locked
        self.glm_smallest.show("" if least is None else "%d" % least, model.key)
        self._refresh_clusters_by(free, why)
        self._refresh_maps()
        self.glm_more_button.configure(
            text=("\u25be " if self.glm_more_open else "\u25b8 ") + "More options")
        for name, _text, tip in _RARE:
            button, var = self.glm_checks[name]
            var.set(bool(fields[name]))
            self._state(free, why, button)
            button.why_tip.say(tip if free else "\n".join(t for t in (tip, why) if t))
        self._refresh_average(fields["average_condition"])
        if self.glm_more_open:
            self.glm_more.grid()
        else:
            self.glm_more.grid_remove()
        self._state(not need, need, self.glm_run)
        self._set_line(self.glm_need, need)
        self._refresh_clusters()
        parts = model.glm_regions()
        if parts != self._regions_shown:
            self._regions_shown = parts
            self.glm_regions.delete(*self.glm_regions.get_children())
            for part in parts:
                self.glm_regions.insert("", "end", iid=str(part["label"]),
                                        values=(part["name"], "%d" % part["voxels"]))
        if parts:
            self.glm_parts.grid()
        else:
            self.glm_parts.grid_remove()
        self._report_glm()

    # -- the curves, or the matrix of the resting state, in the results panel ------

    def _refresh_curves(self) -> None:
        model = self.model
        if not model.four_panel() and not model.qc_panel():
            if self.curves_frame is not None:
                self.curves_frame.destroy()
                self.curves_frame = self.curves_canvas = self.curves_text = None
                self.curves_picture = self._curves_shown = None
                self.pair_table = self._pair_shown = None  # it was in this frame
                self.curves_tip = None
                self._curves_drawn = None
                self._release_curves_bar()
            return
        self.results_text.pack_forget()
        if self.curves_frame is None:
            from .window import _Tooltip

            frame = self.curves_frame = ttk.Frame(self.results_text.master)
            frame.pack(fill="both", expand=True)
            self.curves_text = ttk.Label(frame, justify="left")
            self.curves_text.pack(side="top", anchor="w")
            self.curves_tip = _Tooltip(self.curves_text, "")
        width = max(self._granted - self.px(30), self.px(250))
        self.curves_text.configure(wraplength=width)
        self._refresh_pair(width)
        self.curves_tip.say("")
        self._refresh_curves_bar(model.glm_panel())
        if model.qc_panel():
            self._refresh_qc_curves(width)
            return
        if model.mode == "rest":
            matrix = model.rest_matrix()
            data, draw = matrix, None if matrix is None else self._draw_matrix
            if matrix is None:  # without regions: the curve of the seed
                data = model.rest_seed_curve()
                draw = None if data is None else self._draw_seed
            failed = self._show_figure(data, draw, width)
            self.curves_text.configure(text=failed or model.rest_panel_text())
            return
        data = model.glm_curves()
        if data is None:
            self._show_figure(None, None, width)
            self.curves_text.configure(text="Making the curves..." if model.busy
                                       else "The curves follow the crosshair.")
            return
        failed = self._show_figure(data, None if data["fit"] is None else self._draw_curves, width,
                                   self._update_curves)
        said = failed or data["line"].rstrip(".")
        self.curves_text.configure(text=said or self._one_line(
            data["title"], width - self.px(10)))
        self.curves_tip.say("" if said else data["title"]
                            + ("\n" + Say.NOT_A_TEST if data["note"] else ""))

    def _one_line(self, text: str, width: int) -> str:
        """``text``, its middle left out when it is wider than ``width``: its end are the voxels."""
        font = tkfont.Font(root=self.root, name="TkDefaultFont", exists=True)
        shown, limit = text, len(text)
        if self.curves_frame.winfo_ismapped():  # its borders do not grow with the scale
            width = min(width, self.curves_frame.winfo_width())

        def too_wide() -> bool:  # the label can ask for more than the font measures
            self.curves_text.configure(text=shown)
            return font.measure(shown) > width or self.curves_text.winfo_reqwidth() > width

        while limit > 10 and too_wide():
            limit -= 1
            shown = _cut_middle(text, limit)
        return shown

    # -- what the curves are of ------------------------------------------------------

    def _build_curves_bar(self) -> None:
        from .window_steps import _Choice

        bar = self.curves_bar = ttk.Frame(self.curves_frame)
        bar.columnconfigure(2, weight=1)  # the list of the regions gives way, "Keep" is never cut
        ttk.Label(bar, text="Curves of").grid(row=0, column=0, padx=(0, self.px(UNIT)))
        self.curves_button = ttk.Menubutton(bar, width=15)
        self.curves_menu = tk.Menu(self.curves_button, tearoff=False)
        self.curves_button.configure(menu=self.curves_menu)
        self.curves_button.grid(row=0, column=1, padx=(0, self.px(UNIT)))
        self.curves_region = _Choice(bar, lambda value: self.model.set_glm_view("region", value),
                                     width=16)
        self.curves_region.box.grid(row=0, column=2, sticky="ew", padx=(0, self.px(UNIT)))
        self.curves_keep_var = tk.BooleanVar(bar)
        self.curves_keep = ttk.Checkbutton(
            bar, text="Keep", variable=self.curves_keep_var,
            command=lambda: self.model.keep_curves(self.curves_keep_var.get()))
        self.curves_keep.grid(row=0, column=3)
        row = self.curves_events = ttk.Frame(bar)
        row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(self.px(ROW), 0))
        self.curves_marks = {}
        for column, (plot, text) in enumerate((("average", "Events: average"),
                                               ("run", "run"))):
            ttk.Label(row, text=text).grid(row=0, column=2 * column, padx=(0, self.px(UNIT)))
            choice = self.curves_marks[plot] = _Choice(
                row, lambda value, p=plot: self.model.set_event_marks(p, value), width=6)
            choice.box.grid(row=0, column=2 * column + 1, padx=(0, self.px(UNIT)))
        self._curves_options = None

    def _refresh_curves_bar(self, shown: bool) -> None:
        if not shown:
            if self.curves_bar is not None:
                self.curves_bar.pack_forget()
            return
        if self.curves_bar is None:
            self._build_curves_bar()
        if not self.curves_bar.winfo_manager():
            self.curves_bar.pack(side="top", fill="x", pady=(0, self.px(UNIT)),
                                 before=self.curves_text)
        model = self.model
        options, fields = model.curve_options(), model.glm_fields()
        if options["curves"] != self._curves_options:
            self._curves_options = options["curves"]
            self.curves_menu.delete(0, "end")
            for value, text, need in options["curves"]:
                self.curves_menu.add_command(
                    label="%s (%s)" % (text, need) if need else text,
                    state="disabled" if need else "normal",
                    command=lambda v=value: self.model.set_glm_view("curves", v))
        self.curves_button.configure(text={value: text for value, text, _need in options["curves"]}
                                     .get(fields["curves"], ""))
        self.curves_region.set(options["region"], fields["region"])
        if fields["curves"] in ("region", "part") and len(options["region"]) > 1:
            self.curves_region.box.grid()
        else:
            self.curves_region.box.grid_remove()
        data = model.glm_curves()
        self._state(data is not None and data["fit"] is not None, "Requires: curves",
                    self.curves_keep)
        self.curves_keep_var.set(model.curves_kept())
        if data is not None and data["fit"] is not None:
            self.curves_events.grid()
            for plot, way in model.event_marks().items():
                self.curves_marks[plot].set(EVENT_MARKS, way)
        else:
            self.curves_events.grid_remove()

    def _show_figure(self, data: Optional[Dict[str, Any]], draw: Any, width: int,
                     update: Any = None) -> str:
        """Draw ``data`` once with ``draw(figure, data)``, None: no picture; returns why it failed.
        ``update(figure, data)`` is tried first on the figure that is there; False: draw it anew."""
        source = None if data is None else data.get("source", data)
        if source is not self._curves_drawn or draw is None:
            self._curves_drawn, self._curves_failed = source, ""
            if draw is None:
                self._drop_curves()
                return ""
            try:
                if (update is None or self.curves_canvas is None
                        or not update(self.curves_canvas.figure, data)):
                    draw(self._figure(width), data)
                    self.curves_picture.fit(top=True)
                self._curves_shown = draw, data
                self.curves_canvas.draw()
            except Exception as exc:  # noqa: BLE001 - matplotlib is optional
                self._drop_curves()
                self._curves_failed = "The picture cannot be drawn: %s." % exc
        return self._curves_failed

    def _drop_curves(self) -> None:
        if self.curves_picture is not None:
            self.curves_picture.destroy()
        self.curves_picture = self.curves_canvas = self._curves_shown = None

    def _figure(self, width: int) -> Any:
        """The empty figure of step 4 in the results panel."""
        if self.curves_canvas is None:
            holder = self.curves_picture = Picture(self, self.curves_frame, width)
            holder.pack(side="top", fill="both", expand=True)
            self.curves_canvas = holder.plot
            self.curves_canvas.mpl_connect("button_press_event", self._on_figure)
        figure = self.curves_canvas.figure
        figure.clear()
        plain(figure)
        return figure

    def _on_save_picture(self) -> None:
        if self.picture_window is not None and self.picture_window.winfo_exists():
            self.picture_window.lift()
        else:
            self.picture_window = SavePicture(self)

    def _draw_curves(self, figure: Any, data: Dict[str, Any]) -> None:
        """The average around the events and the whole run, or the averaged blocks that were fitted,
        each measured (thin) and fitted (thick)."""
        average, run = figure.subplots(2, 1)
        drawn, areas, looks = draw_curves(average, run, data)
        for axes in (average, run):
            axes.legend(fontsize=7)
        figure.subplots_adjust(left=0.15, right=0.97, top=0.94, bottom=0.09, hspace=0.5)
        figure.fmri_curves = {"axes": (average, run), "lines": drawn, "areas": areas,
                              "looks": looks}

    def _draw_seed(self, figure: Any, data: Dict[str, Any]) -> None:
        """The series of the seed over the volumes of the scan."""
        axes = figure.subplots()
        axes.plot(data["volume"], data["signal"], color="#2a78d6", linewidth=0.9)
        axes.set_title("Seed series", fontsize=9)
        axes.set_xlabel("volume of the scan", fontsize=8)
        axes.tick_params(labelsize=7)
        figure.subplots_adjust(left=0.15, right=0.97, top=0.9, bottom=0.18)

    def _update_curves(self, figure: Any, data: Dict[str, Any]) -> bool:
        """Give the plots that are there the values of ``data``, which is much faster than new ones;
        False, with nothing changed, when the figure shows other lines than ``data`` has."""
        there = getattr(figure, "fmri_curves", None)
        durations, lines, bands = curve_parts(data)
        if (there is None or list(there["axes"]) != figure.axes
                or there["looks"] != curve_looks(durations, lines, bands, event_marks(data))):
            return False
        for area in there["areas"]:
            area.remove()
        for line, (_plot, x, y, _look) in zip(there["lines"], lines):
            line.set_data(x, y)
        average = there["axes"][0]
        there["axes"][1].set_title(run_title(data), fontsize=9)
        for axes in there["axes"]:
            axes.relim()
        there["areas"] = [average.fill_between(*band, **look) for *band, look in bands]
        for axes in there["axes"]:
            axes.autoscale_view()
        return True

    def _release_glm(self) -> None:
        """Free the Tk variables of step 4 in the window's thread."""
        self.glm_p.var = self.glm_smallest.var = self.glm_n_sim.var = None
        self.glm_checks = {}
        self.glm_by_var = self.glm_drop_var = self.glm_goto_var = None
        self.region_chooser = None
        self._release_curves_bar()
        self.curves_canvas = self.curves_picture = self._curves_shown = None
        self.picture_window = None
