"""The picture in the results panel of the fMRI window: its height, its scroll bar, and saving it.

A draw function ``draw(figure, data)`` says with :func:`stack` how high its picture has to be.
"""
from __future__ import annotations

import io
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Optional, Tuple

from .window_steps import EDGE, ROW, UNIT

__all__ = ["Picture", "SavePicture", "plain", "render", "stack", "wanted"]

_CM = 2.54
_LEAST_CM, _DPI, _MOST_PX = 2.0, (50.0, 1200.0), 20000
_NAMES = {"_draw_matrix": "matrix.png", "_draw_qc": "quality.png", "_draw_curves": "curves.png"}


def plain(figure: Any) -> None:
    """A picture that takes the height it is given."""
    figure.fmri_need = figure.fmri_least = 0.0  # points
    figure.fmri_fill, figure.fmri_layout = True, None


def stack(figure: Any, rows: int, row: float, gap: float, top: float, bottom: float,
          left: float, right: float, least: float, fill: bool,
          after: Optional[Callable[[float], None]] = None) -> None:
    """``rows`` plots below each other, their boxes at least ``row`` points high, with margins in
    points whatever the height of the figure; ``left`` and ``right`` are parts of its width.

    ``fill``: a higher place is taken whole. ``least``: the lowest box of a saved picture, points.
    ``after(box)`` follows each layout with the height of one box.
    """
    fixed = top + bottom + (rows - 1) * gap

    def layout() -> None:
        height = max(figure.get_figheight() * 72.0, fixed + rows)
        box = (height - fixed) / rows
        figure.subplots_adjust(left=left, right=right, top=1.0 - top / height,
                               bottom=bottom / height, hspace=gap / box)
        if after is not None:
            after(box)

    figure.fmri_need, figure.fmri_least = fixed + rows * row, fixed + rows * least
    figure.fmri_fill, figure.fmri_layout = fill, layout
    layout()


def _resized(event: Any) -> None:
    layout = getattr(event.canvas.figure, "fmri_layout", None)
    if layout is not None:
        layout()


def wanted(width: str, height: str, dpi: str) -> Tuple[Optional[Tuple[int, int, float]], str]:
    """((width px, height px, dpi), "") of the typed cm and dpi, or (None, what is needed)."""
    def number(text: str) -> float:
        try:
            value = float(text.strip())
        except ValueError:
            return float("nan")
        return value

    low, high = _DPI
    fine = number(dpi)
    if not low <= fine <= high:
        return None, "dpi: a number from %g to %g" % (low, high)
    most = math.floor(_MOST_PX / fine * _CM * 10) / 10
    pixels = []
    for name, text in (("Width", width), ("Height", height)):
        cm = number(text)
        if not _LEAST_CM <= cm <= most:
            return None, "%s: %g to %g cm at %g dpi" % (name, _LEAST_CM, most, fine)
        pixels.append(int(round(cm / _CM * fine)))
    return (pixels[0], pixels[1], fine), ""


def render(draw: Callable[[Any, Any], None], data: Any, width: int, height: int,
           dpi: float) -> Tuple[Optional[bytes], str]:
    """(the PNG of exactly ``width`` x ``height`` px, ""), or (None, what is needed)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # a tenth of a pixel more: matplotlib cuts the product of inches and dpi down
    figure = Figure(figsize=((width + 0.1) / dpi, (height + 0.1) / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(figure)
    plain(figure)
    draw(figure, data)
    least = figure.fmri_least / 72.0 * _CM
    if height < int(round(least / _CM * dpi)):
        return None, "Height: %.1f cm or more for what the picture shows" % (
            math.ceil(least * 10) / 10)
    out = io.BytesIO()
    canvas.print_png(out)
    return out.getvalue(), ""


class Picture(ttk.Frame):
    """A figure of matplotlib that is as high as it has to be, with a scroll bar when that is more
    than there is room for, and "Save picture..." under it."""

    def __init__(self, view: Any, master: Any, width: int) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        super().__init__(master)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.port = tk.Canvas(self, width=width, height=view.px(420), highlightthickness=0,
                              borderwidth=0, background=view.background)
        self.port.grid(row=0, column=0, sticky="nsew")
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.port.yview)
        self.bar.grid(row=0, column=1, sticky="ns")
        self.bar.grid_remove()
        self.port.configure(yscrollcommand=self.bar.set, yscrollincrement=view.px(20))
        self.button = ttk.Button(self, text="Save picture...", command=view._on_save_picture)
        self.button.grid(row=1, column=0, columnspan=2, sticky="e", pady=(view.px(ROW), 0))
        self.plot = FigureCanvasTkAgg(Figure(dpi=96 * view.scale), master=self.port)
        plain(self.plot.figure)
        self.plot.mpl_connect("resize_event", _resized)
        widget = self.plot.get_tk_widget()
        self.item = self.port.create_window(0, 0, window=widget, anchor="nw", width=width,
                                            height=view.px(420))
        self.port.bind("<Configure>", lambda e: self.fit())
        for target in (self.port, widget):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                target.bind(sequence, self._wheel, add="+")

    def fit(self, top: bool = False) -> None:
        """Give the figure its height in the place there is; ``top``: scroll back to the top."""
        width, place = self.port.winfo_width(), self.port.winfo_height()
        if width <= 1 or place <= 1:  # not shown yet: <Configure> follows
            return
        figure = self.plot.figure
        need = int(math.ceil(figure.fmri_need * figure.dpi / 72.0))
        height = max(need, place) if figure.fmri_fill else need
        self.port.itemconfigure(self.item, width=width, height=height)
        self.port.configure(scrollregion=(0, 0, width, max(height, place)))
        if height > place:
            self.bar.grid()
        else:
            self.bar.grid_remove()
        if top or height <= place:
            self.port.yview_moveto(0.0)

    def _wheel(self, event: Any) -> None:
        if not self.bar.winfo_manager():
            return
        up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
        self.port.yview_scroll(-3 if up else 3, "units")


class SavePicture(tk.Toplevel):
    """The window of "Save picture...": width and height in cm, and dpi, of a PNG file."""

    def __init__(self, view: Any) -> None:
        super().__init__(view.root)
        self.view = view
        self.title("Save picture")
        self.transient(view.root.winfo_toplevel())
        self.resizable(False, False)
        figure = view.curves_canvas.figure
        height = figure.get_figheight()
        if figure.fmri_fill:
            height = max(height, figure.fmri_need / 72.0)
        height = max(height, figure.fmri_least / 72.0)
        side, unit = view.px(2 * EDGE), view.px(UNIT)
        form = ttk.Frame(self, padding=side)
        form.grid(row=0, column=0, sticky="nsew")
        self.entries = {}
        for row, (name, value, unit_name) in enumerate((
                ("Width", "%g" % max(round(figure.get_figwidth() * _CM, 1), _LEAST_CM), "cm"),
                ("Height", "%g" % max(math.ceil(height * _CM * 10) / 10, _LEAST_CM), "cm"),
                ("dpi", "300", ""))):
            ttk.Label(form, text=name).grid(row=row, column=0, sticky="w", padx=(0, side))
            entry = self.entries[name] = ttk.Entry(form, width=8)
            entry.insert(0, value)
            entry.grid(row=row, column=1, sticky="w", pady=view.px(ROW))
            entry.bind("<Return>", lambda e: self.save())
            ttk.Label(form, text=unit_name).grid(row=row, column=2, sticky="w", padx=(unit, 0))
        self.message = ttk.Label(form, justify="left", wraplength=view.px(300))
        self.message.grid(row=3, column=0, columnspan=3, sticky="w")
        buttons = ttk.Frame(form)
        buttons.grid(row=4, column=0, columnspan=3, sticky="e", pady=(unit, 0))
        for column, (text, command) in enumerate((("Save", self.save), ("Cancel", self.destroy))):
            ttk.Button(buttons, text=text, command=command).grid(row=0, column=column,
                                                                 padx=(unit, 0))
        self.bind("<Escape>", lambda e: self.destroy())

    def _say(self, text: str) -> None:
        self.message.configure(text=text)

    def save(self) -> None:
        size, why = wanted(*(self.entries[n].get() for n in ("Width", "Height", "dpi")))
        if size is None:
            self._say(why)
            return
        shown = self.view._curves_shown
        if shown is None or self.view.curves_canvas is None:
            self._say("Requires: a picture in the results panel")
            return
        draw, data = shown
        axes = self.view._matrix_axes  # those of the screen, which take the clicks
        try:
            png, why = render(draw, data, *size)
        except Exception as exc:  # noqa: BLE001 - also no memory for a large picture
            png, why = None, "The picture cannot be drawn: %s." % exc
        finally:
            self.view._matrix_axes = axes
        if png is None:
            self._say(why)
            return
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".png", filetypes=[("PNG", "*.png")],
            initialfile=_NAMES.get(draw.__name__, "picture.png"))
        if not path:
            return
        path = str(path)
        if not path.lower().endswith(".png"):
            path += ".png"  # the dialog asked about the name without it
            if os.path.exists(path) and not messagebox.askyesno(
                    "Save picture", "%s exists. Replace it?" % os.path.basename(path),
                    parent=self):
                return
        try:
            with open(path, "wb") as handle:
                handle.write(png)
        except OSError as exc:
            self._say("The file was not written: %s" % exc)
            return
        self.destroy()
