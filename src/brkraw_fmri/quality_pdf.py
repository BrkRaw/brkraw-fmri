"""The PDFs of the fMRI window: the report of the data quality and the result of the GLM.

:func:`write` takes a :class:`brkraw_fmri.window_model_quality.QualityReport` and gives the bytes of
the file: the table with its rules and notes, the specificity of a resting-state scan once step 4 has
made it, the curves, the distribution of tSNR, then the mean image and the tSNR map as large as a page
allows. Its numbers are those of the report. :func:`write_glm` does the same for one comparison of the
GLM (a :class:`brkraw_fmri.window_model_output.GlmReport`): its numbers and clusters, the activation
over the mean image, and the curves of the places that were kept. How the maps of both are laid out
is chosen in the brkraw config file (:func:`settings`)::

    fmri:
      quality_report:
        view: both              # mosaic, orthogonal or both
        orientation: coronal    # of the mosaic: coronal, sagittal, axial, or a list of them
        distance: auto          # between the slices of the mosaic: mm, or auto

matplotlib is loaded when a report is written, and only its figures are used, never pyplot: this
runs in a thread beside the window.
"""
from __future__ import annotations

import importlib
import io
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .quality import common, levels

__all__ = ["DEFAULTS", "glm_pages", "matrix_png", "missing", "pages", "png", "settings", "write",
           "write_glm"]

DEFAULTS: Dict[str, Any] = {"view": "both", "orientation": ("coronal",), "distance": "auto"}
VIEWS = ("mosaic", "orthogonal", "both")
AXES = {"coronal": (1, 0, 2), "sagittal": (0, 1, 2), "axial": (2, 0, 1)}  # through, across, up
ENDS = (("L", "R"), ("P", "A"), ("I", "S"))

PAGE = (11.69, 8.27)  # inches, A4
LEFT, RIGHT = 0.47, PAGE[0] - 0.47
TOP, BOTTOM = 0.8, PAGE[1] - 0.35  # of what stands under the heading, from the upper edge
MAP_RIGHT = 10.55  # the maps end here, the color bar follows
WIDE = 6.0 / 2.54  # "auto": no slice is narrower
NARROW = 3.0 / 2.54  # a chosen distance: more pages before a slice gets narrower
GAP = 0.05
STRIP = 0.17  # above every slice: its position and its ends, so that no text covers the image
CARPET = 1500  # voxels

INK, SOFT, LINE, BLUE = "#1a1a19", "#6b6a64", "#e4e3de", "#2a78d6"
MARK, LIMIT, CROSS = "#e09a00", "#c62828", "#5fd35f"
OUTLINE = {"gray": "#eb6834", "hot": "#7fd4ff"}  # by the colors of the map it lies on
OVER_OUTLINE = "#d457ff"  # with an activation, which has the colors of the others
_LEVEL = {levels.PASS: "#0ca30c", levels.LOOK: "#b35c00", levels.FAIL: "#d03b3b"}


# -- the settings ------------------------------------------------------------------

def settings(cfg: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    """(``fmri.quality_report`` of a brkraw config dict, one line per entry that is wrong).

    A missing entry and a wrong one, an empty one too, take the default.
    """
    out, wrong = dict(DEFAULTS), []
    where = "fmri.quality_report"
    section = (cfg or {}).get("fmri") if isinstance(cfg, Mapping) else None
    if not isinstance(section, Mapping) or "quality_report" not in section:
        return out, wrong
    section = section["quality_report"]

    def shown(value: Any) -> str:
        return "an empty entry" if value is None else repr(value)

    if not isinstance(section, Mapping):
        return out, ["%s: %s is not taken; it holds view, orientation and distance"
                     % (where, shown(section))]

    def refuse(name: str, value: Any, allowed: str) -> None:
        usual = DEFAULTS[name]
        wrong.append("%s.%s: %s is not taken, allowed: %s; used: %s" % (
            where, name, shown(value), allowed,
            usual if isinstance(usual, str) else ", ".join(usual)))

    if "view" in section:
        view = section["view"]
        found = str(view).strip().lower()
        if found in VIEWS:
            out["view"] = found
        else:
            refuse("view", view, ", ".join(VIEWS))
    if "orientation" in section:
        given = section["orientation"]
        names = given if isinstance(given, (list, tuple)) else re.split(r"[,\s]+", str(given).strip())
        names = [str(name).strip().lower() for name in names]
        if names and all(name in AXES for name in names):
            out["orientation"] = tuple(dict.fromkeys(names))
        else:
            refuse("orientation", given, ", ".join(AXES))
    distance = section.get("distance", DEFAULTS["distance"])
    if str(distance).strip().lower() != "auto":
        try:
            mm = math.nan if isinstance(distance, bool) else float(distance)
        except (TypeError, ValueError):
            mm = math.nan
        if math.isfinite(mm) and mm > 0:
            out["distance"] = mm
        else:
            refuse("distance", distance, "auto or a number of mm above 0")
    return out, wrong


def missing() -> str:
    """Why no PDF can be written here, "" when it can."""
    try:
        importlib.invalidate_caches()  # it may have been installed since the last look
        import matplotlib.backends.backend_pdf  # noqa: F401
        import matplotlib.figure  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - a broken installation raises anything
        why = "matplotlib cannot be loaded: %s" % (str(exc) or type(exc).__name__)
        if isinstance(exc, ModuleNotFoundError) and exc.name == "matplotlib":
            why += '; to install it: pip install "brkraw-fmri[report]"'
        return why
    return ""


# -- text ----------------------------------------------------------------------------

def _width(text: str, size: float, bold: bool = False) -> float:
    """Inches."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    font = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
    return text_to_path.get_text_width_height_descent(text, font, False)[0] / 72.0


def _cut(text: str, width: float, size: float, bold: bool = False) -> str:
    """``text`` on one line, "..." in its middle when it is too wide."""
    text = " ".join(text.split())
    if _width(text, size, bold) <= width:
        return text
    keep = len(text) - 1
    while keep > 0:
        cut = text[:(keep + 1) // 2] + "..." + text[len(text) - keep // 2:]
        if _width(cut, size, bold) <= width:
            return cut
        keep -= 1
    return "..."


def _wrap(text: str, width: float, size: float) -> List[str]:
    """The lines of ``text``; a word that is wider than a line is broken."""
    lines, line = [], ""
    for word in text.split():
        joined = word if not line else "%s %s" % (line, word)
        if _width(joined, size) <= width:
            line = joined
            continue
        if line:
            lines.append(line)
        while len(word) > 1 and _width(word, size) > width:
            end = len(word) - 1
            while end > 1 and _width(word[:end], size) > width:
                end -= 1
            lines.append(word[:end])
            word = word[end:]
        line = word
    return lines + [line] if line or not lines else lines


def _put(figure: Any, x: float, y: float, text: str, size: float, color: str = INK,
         bold: bool = False, ha: str = "left") -> None:
    """One line, its baseline ``y`` inches under the upper edge of the page."""
    figure.text(x / PAGE[0], 1 - y / PAGE[1], text.replace("$", r"\$"), fontsize=size, color=color,
                family="DejaVu Sans", weight="bold" if bold else "normal", ha=ha, va="baseline")


def _rule_line(figure: Any, y: float, left: float = LEFT) -> None:
    from matplotlib.lines import Line2D

    figure.add_artist(Line2D([left / PAGE[0], RIGHT / PAGE[0]], [1 - y / PAGE[1]] * 2, color=LINE,
                             linewidth=0.8))


class _Book:
    """The pages; their numbers are written once all of them are known."""

    def __init__(self, report: Any, scan: str) -> None:
        self.report, self.scan = report, scan
        self.figures: List[Any] = []

    def page(self, title: str, beside: str = "") -> Any:
        from matplotlib.figure import Figure

        figure = Figure(figsize=PAGE, facecolor="white")
        self.figures.append(figure)
        _put(figure, LEFT, 0.42, title, 14, bold=True)
        if beside:
            x = LEFT + _width(title, 14, True) + 0.12
            _put(figure, x, 0.42, _cut(beside, 7.6 - x, 9.5), 9.5, _LEVEL[levels.LOOK])
        _rule_line(figure, 0.55)
        return figure

    def finish(self) -> List[Any]:
        for number, figure in enumerate(self.figures, 1):
            end = "%s, page %d of %d" % (_cut(self.report.stage, 1.6, 9), number,
                                         len(self.figures))
            room = RIGHT - 7.8 - _width(", " + end, 9)
            _put(figure, RIGHT, 0.42, "%s, %s" % (_cut(self.scan, room, 9), end), 9, SOFT,
                 ha="right")
        return self.figures


# -- the table -----------------------------------------------------------------------

def _limit(item: common.Item) -> str:
    """The limit of an item with its rule, "" when it has none."""
    if item.limit is None:
        return "Rule: " + item.limit_origin if item.limit_origin else ""
    if isinstance(item.limit, str):
        text = item.limit
    elif item.key == "dvars":
        text = "z %g" % item.limit
    elif item.key == "motion_share_left":
        text = "%.3g of the volumes" % item.limit
    else:
        text = "%g %s" % (item.limit, item.unit)
    return "Limit: %s; %s" % (text, item.limit_origin) if item.limit_origin else "Limit: " + text


def _unit(item: common.Item) -> str:
    """The unit of an item, with the numbers in it that the short value gives in another form."""
    if not item.unit:
        return ""
    more = ""
    if item.value is not None and item.key == "motion_share_left":
        more = " (%.3g)" % item.value
    elif item.value and item.key == "stimulus_timing":
        more = " (kept %d, dropped %d)" % (item.value["kept"], item.value["dropped"])
    elif item.value and item.key == "volumes_lost":
        more = " (%s)" % "; ".join("%s: %s" % (
            row["condition"], "%.3g" % row["percent"] if math.isfinite(row["percent"])
            else "no value") for row in item.value)
    return "Unit: %s%s" % (item.unit, more)


def _table(book: _Book, stem: str) -> None:
    report = book.report
    title = "Data quality " + report.stage
    figure, y = book.page(title), TOP
    columns = (LEFT, 2.45, 3.85)

    def room(height: float) -> None:
        nonlocal figure, y
        if y + height > BOTTOM:
            figure, y = book.page(title + ", continued"), TOP + 0.1

    facts = "%s, report of %s" % (stem, report.made.replace("T", " ")[:16])
    _put(figure, LEFT, y, _cut(facts, RIGHT - LEFT, 10), 10)
    y += 0.22
    _put(figure, LEFT, y, "%d volumes, TR %g s, %d first volumes left out; %s: %d voxels" % (
        report.volumes, report.tr, report.leave_out,
        "brain mask" if report.masked else "no brain mask, voxels with signal", report.voxels),
        10, SOFT)
    y += 0.34
    for x, text in zip(columns, ("Item", "Level", "Value")):
        _put(figure, x, y, text, 9, SOFT)
    y += 0.1
    used: List[str] = []
    for key, (name, value, level) in report.shown():
        item = report.items[key]
        names = _wrap(name, columns[1] - columns[0] - 0.1, 10.5)
        values = _wrap(value or "-", RIGHT - columns[2], 10)
        small = [_limit(item), _unit(item), *item.notes]
        small = _wrap("; ".join(t for t in small if t), RIGHT - columns[2], 8)
        lines = [(0.19, text) for text in values] + [(0.15, text) for text in small if text]

        def height(count: int) -> float:
            """Of the row with the first ``count`` of its lines."""
            return 0.23 + max(sum(step for step, _text in lines[:count]) - lines[0][0],
                              0.19 * (len(names) - 1))

        # a row stays on one page; one that is longer than a page starts here and goes on
        whole = height(len(lines)) + 0.08 <= BOTTOM - TOP - 0.1
        room(height(len(lines) if whole else 4) + 0.08)
        while lines:
            count = len(lines)
            while count > 1 and y + height(count) + 0.08 > BOTTOM:
                count -= 1
            _rule_line(figure, y)
            base = y + 0.2
            for number, text in enumerate(names):
                _put(figure, columns[0], base + 0.19 * number, text, 10.5)
            _put(figure, columns[1], base, "\u25cf", 10, _LEVEL.get(level, SOFT))
            _put(figure, columns[1] + 0.17, base, level, 10)
            at = base - lines[0][0]
            for step, text in lines[:count]:
                at += step
                if step == 0.19:
                    _put(figure, columns[2], at, text, 10)
                else:
                    _put(figure, columns[2], at + 0.01, text, 8, SOFT)
            y += height(count) + 0.03
            lines = lines[count:]
            if lines:
                names = _wrap(name + ", continued", columns[1] - columns[0] - 0.1, 10.5)
                figure, y = book.page(title + ", continued"), TOP + 0.1
        used += item.sources
    texts = [report.rule(), *report.notes,
             "Sources: " + "; ".join("%s: %s" % (name, common.SOURCES[name])
                                     for name in dict.fromkeys(used))]
    y += 0.2
    room(0.4)
    _put(figure, LEFT, y, "Rules and notes", 10.5, bold=True)
    y += 0.21
    for text in texts:
        lines = _wrap(text, RIGHT - LEFT, 8)
        room(0.15 * min(len(lines), 10))  # a text stays together
        for line in lines:
            room(0.15)
            _put(figure, LEFT, y, line, 8, SOFT)
            y += 0.15
        y += 0.04


# -- the specificity -----------------------------------------------------------------

_SIDES = (("keep", "global signal kept"), ("out", "global signal taken out"))
_NAMED = 40  # regions that can be named beside the matrix
_STEP = 0.23  # inches, a row of the pictures


def _specificity(book: _Book) -> None:
    """Two pages: the pictures, then every number with the rules and the limits of the claim."""
    from .window_model_rest import specificity_claim, specificity_lines, specificity_rows

    found = book.report.items["specificity"].value
    figure, y = book.page("Specificity"), TOP
    claim = _wrap("Claim: %s" % specificity_claim(found), RIGHT - LEFT, 10.5)
    about = _wrap("Connected: %s and %s. Not connected: %s." % (
        *found["connected"], ", ".join(found["unconnected"])), RIGHT - LEFT, 9)
    for text in claim:
        _put(figure, LEFT, y, text, 10.5)
        y += 0.19
    for text in about:
        _put(figure, LEFT, y + 0.02, text, 9, SOFT)
        y += 0.17
    top = y + 0.35
    sides = [(found[side], text) for side, text in _SIDES if found[side] is not None]
    rows = [("%s, %s" % (what, text), one["r_" + key], None, None, color) for one, text in sides
            for key, what, color in (("connected", "connected", BLUE),
                                     ("unconnected", "not connected", "#eb6834"))]
    y = _lines(figure, top, "Correlation r", rows, "", (-1.0, 1.0), 0.0)
    rows = [row for one, text in sides for row in (
        ("S, " + text, one["s"], one["s_interval"],
         one["s_chance"] if one["s_chance_judged"] else None, BLUE),
        ("S matched, " + text, one["matched"], one["matched_interval"], None, BLUE))]
    y = _lines(figure, y, "Difference S (Fisher z)", rows,
               "above 0: the connected pair is the stronger one", None, 0.0)
    rows = [(_cut(", ".join(beside["names"]), 1.75, 9) + ", " + short, beside[side], None, None,
             BLUE) for beside in found["left_right"]
            for side, short in (("keep", "kept"), ("out", "taken out")) if found[side] is not None]
    title = "Left against right, correlation r"
    if y + 0.1 + _STEP * len(rows) + 0.35 < BOTTOM - 0.3:
        _lines(figure, y, title, rows, "", (-1.0, 1.0), 0.0)
    else:
        _put(figure, LEFT, y, title + ": next page", 10.5, bold=True)
    _put(figure, LEFT, BOTTOM, "Line: 95 percent interval. Gray: range by chance. Rules of the "
         "claim: %s." % found["rule"], 8, SOFT)
    _put(figure, LEFT, BOTTOM - 0.17, "S matched: against the regions that carry the global signal at least "
         "as strongly as the weaker one of the pair.", 8, SOFT)
    if found.get("matrix") is not None:
        _regions(figure, top, found)

    title = "Specificity, numbers and limits"
    figure, y = book.page(title), TOP
    columns, wide = (LEFT, 4.4, 7.9), (3.8, 3.3, RIGHT - 7.9)
    for x, text in zip(columns, ("Quantity",) + tuple(text for _side, text in _SIDES)):
        _put(figure, x, y, text, 9, SOFT)
    y += 0.1

    def room(height: float) -> None:
        nonlocal figure, y
        if y + height > BOTTOM:
            figure, y = book.page(title + ", continued"), TOP + 0.1

    for row in specificity_rows(found):
        cells = [_wrap(text, width, 10) for text, width in zip(row, wide)]
        height = 0.19 * max(len(cell) for cell in cells) + 0.09
        room(height)
        _rule_line(figure, y)
        for x, cell in zip(columns, cells):
            for number, text in enumerate(cell):
                _put(figure, x, y + 0.2 + 0.19 * number, text, 10)
        y += height
    y += 0.3
    for size, color, text in [(10, INK, line) for line in specificity_lines(found)] + [
            (8, SOFT, "Rules (%s): %s." % (found["rule"], found["rules"])),
            (8, SOFT, "Limits: %s." % found["caution"])]:
        for line in _wrap(text, RIGHT - LEFT, size):
            room(0.18)
            _put(figure, LEFT, y, line, size, color)
            y += 0.18
        y += 0.08


def _lines(figure: Any, top: float, title: str, rows: Sequence[Tuple[Any, ...]], under: str,
           limits: Optional[Tuple[float, float]], zero: float) -> float:
    """One row for each (name, value, interval, range by chance, color); returns where it ends."""
    left, width, step = 3.0, 1.9, _STEP
    _put(figure, LEFT, top, title, 10.5, bold=True)
    axes = _axes(figure, left, top + 0.1, width, step * len(rows))
    if limits is None:
        ends = [zero] + [v for _n, value, one, two, _c in rows
                         for v in [value, *(one or ()), *(two or ())] if v is not None]
        margin = 0.08 * (max(ends) - min(ends)) or 1.0
        limits = min(ends) - margin, max(ends) + margin
    axes.set_xlim(*limits)
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.set_yticks([])
    axes.axvline(zero, color=INK, linewidth=0.8)
    axes.grid(axis="x", color=LINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(labelsize=8, colors=SOFT)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    for at, (name, value, interval, chance, color) in enumerate(rows):
        base = top + 0.1 + step * (at + 0.5) + 0.045
        _put(figure, left - 0.12, base, name, 9, ha="right")
        text = "-" if value is None else "%.2f" % value
        if chance:
            axes.barh(at, chance[1] - chance[0], left=chance[0], height=0.7, color="#dcdbd5")
        if interval:
            axes.plot(interval, [at, at], color=color, linewidth=2.0)
            text += "  [%.2f, %.2f]" % tuple(interval)
        if value is not None:
            axes.plot([value], [at], "o", color=color, markersize=5.5, markeredgecolor="white",
                      markeredgewidth=0.8)
        _put(figure, left + width + 0.12, base, text, 9)
    end = top + 0.1 + step * len(rows)
    if under:
        _put(figure, left + width / 2, end + 0.36, under, 8, SOFT, ha="center")
    return end + (0.78 if under else 0.62)


def _regions(figure: Any, top: float, found: Mapping[str, Any]) -> None:
    """The correlations of all regions with a value; the cells of the pair have a frame."""
    from matplotlib.patches import Rectangle

    names, r = found["matrix"]
    r = np.array(r, dtype=float)
    have = np.flatnonzero(np.isfinite(np.diag(r)))
    if have.size < 2:
        return
    names, r = [names[at] for at in have], r[np.ix_(have, have)]
    np.fill_diagonal(r, np.nan)
    shown = np.abs(r[np.isfinite(r)])
    most = float(shown.max()) if shown.size and shown.max() > 0 else 1.0
    left, size = 7.75, 2.8
    _put(figure, 6.5, top, "All regions, global signal taken out", 10.5, bold=True)
    axes = _axes(figure, left, top + 0.2, size, size)
    axes.set_facecolor("#bbbbbb")  # the diagonal, and a pair without a value
    image = axes.imshow(r, cmap="RdBu_r", vmin=-most, vmax=most, interpolation="nearest")
    _plain(axes)
    if len(names) <= _NAMED:
        text = min(8.0, 60.0 * size / len(names))
        for at, name in enumerate(names):
            _put(figure, left - 0.06, top + 0.2 + size * (at + 0.5) / len(names) + text / 200.0,
                 _cut(name, left - 6.56, text), text, ha="right")
    if set(found["connected"]) <= set(names):
        i, j = (names.index(name) for name in found["connected"])
        for x, y in ((i, j), (j, i)):
            axes.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor=INK,
                                     linewidth=1.4))
    place = _axes(figure, left, top + size + 0.3, size, 0.1)
    bar = figure.colorbar(image, cax=place, orientation="horizontal")
    bar.outline.set_visible(False)
    place.tick_params(labelsize=8, length=0, colors=SOFT)
    _put(figure, left + size / 2, top + size + 0.75, "correlation r", 8, SOFT, ha="center")


# -- the curves ----------------------------------------------------------------------

def _axes(figure: Any, left: float, top: float, width: float, height: float) -> Any:
    """Axes placed in inches from the upper left corner."""
    return figure.add_axes((left / PAGE[0], 1 - (top + height) / PAGE[1], width / PAGE[0],
                            height / PAGE[1]))


def _plain(axes: Any) -> None:
    axes.set_xticks([])
    axes.set_yticks([])
    for side in axes.spines.values():
        side.set_visible(False)


def _curves(book: _Book) -> None:
    report, data = book.report, book.report.curves
    figure = book.page("FD, DVARS and signal over time",
                       "DVARS and signal: of the smoothed series" if report.smoothed else "")
    volume = np.asarray(data["volume"])
    left, width = 0.95, RIGHT - 0.95
    ends = (volume[0] - 0.5, volume[-1] + 0.5)
    for name, top, title in (
            ("motion", 1.05, "FD (mean voxel displacement, mm)"),
            ("dvars", 3.3, "DVARS over its median")):
        axes, item = _axes(figure, left, top, width, 1.6), report.items[
            "motion_fd" if name == "motion" else name]
        _put(figure, left, top - 0.1, title, 10)
        axes.set_xlim(*ends)
        values = None if data[name] is None else np.asarray(data[name], dtype=float)
        if values is None or not np.isfinite(values).any():
            _plain(axes)
            for number, line in enumerate(_wrap(item.reason or "no value", width - 1, 10)):
                _put(figure, left + width / 2, top + 0.7 + 0.19 * number, line, 10, SOFT,
                     ha="center")
            continue
        marked = np.asarray(data[name + "_marked"], dtype=int)
        for at in marked:
            axes.axvline(volume[at], color=MARK, alpha=0.45, linewidth=1.0)
        axes.plot(volume, values, color=BLUE, linewidth=1.0)
        axes.plot(volume[marked], values[marked], "v", color=LIMIT, markersize=4.5,
                  markeredgecolor="white", markeredgewidth=0.5)
        text = "%d of %d volumes marked (orange)" % (len(marked), len(volume))
        if name == "motion":
            top_value, limit = float(np.nanmax(values)), float(data["motion_limit"])
            shown = limit < 3 * top_value
            axes.set_ylim(0, 1.12 * max(top_value, limit if shown else 0.0, 1e-9))
            if shown:
                axes.axhline(limit, color=LIMIT, linewidth=0.9, linestyle="--")
            text = "%s %g mm%s; %s" % ("dashed: limit" if shown else "limit", limit,
                                       "" if shown else ", above this range", text)
        else:
            text = "limit: z %g and %g %% of the variance; %s" % (
                item.limit, common.DVARS_EXCESS, text)
        _put(figure, left + width, top - 0.1, text, 8.5, SOFT, ha="right")
        axes.grid(axis="y", color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(labelsize=8, colors=SOFT)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    _carpet(figure, report, left, width, ends)


def carpet_numbers(carpet: Optional[np.ndarray]) -> Optional[Tuple[np.ndarray, float]]:
    """(rows, gray range in percent) of the carpet, of (voxels, volumes) signal: every voxel in
    percent of its mean and without its line over time, those that vary most first; None without
    a finite voxel. The window and the PDF draw these numbers."""
    y = np.zeros((0, 0)) if carpet is None else np.asarray(carpet, dtype=float)
    y = y[np.isfinite(y).all(axis=1)] if y.size else y
    if not y.size:
        return None
    mean = y.mean(axis=1, keepdims=True)
    y = 100.0 * (y - mean) / np.maximum(np.abs(mean), 1e-6)
    x = np.linspace(-1.0, 1.0, y.shape[1])
    y -= np.outer(y @ x / max(float(x @ x), 1e-12), x)
    y = y[np.argsort(-y.std(axis=1), kind="stable")]
    most = max(float(np.percentile(np.abs(y), 95)), 1e-9)
    return y.astype(np.float32), most


def _carpet(figure: Any, report: Any, left: float, width: float, ends: Tuple[float, float]) -> None:
    """The signal of some voxels, each without its line over time, those that vary most on top."""
    top, height = 5.55, 1.95
    found = report.carpet_picture()
    if found is None:
        return
    y, most = found
    axes = _axes(figure, left, top, width, height)
    axes.imshow(y, aspect="auto", cmap="gray", vmin=-most, vmax=most, interpolation="nearest",
                extent=(*ends, 0, 1))
    axes.set_yticks([])
    axes.tick_params(labelsize=8, colors=SOFT)
    _put(figure, left, top - 0.1, "Signal of %d voxels, drift removed (black to white: -%.2g to "
         "+%.2g %%)" % (len(y), most, most), 10)
    _put(figure, left + width / 2, top + height + 0.36, "volume of the scan (the first is 0)", 9,
         SOFT, ha="center")


# -- the distribution of tSNR --------------------------------------------------------

def histogram_numbers(values: np.ndarray) -> Optional[Dict[str, Any]]:
    """The bars of the histogram of tSNR over the voxels that have one: "edges", "share" of the
    voxels in percent, "low", "top" (the last bar holds everything above it), "median" and
    "count"; None without a value. The window and the PDF draw these numbers."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, top = min(0.0, float(values.min())), float(np.percentile(values, 99.5))
    top = top if top > low else low + 1.0
    share = np.histogram(np.minimum(values, top), bins=60, range=(low, top))[0] * 100 / len(values)
    return {"edges": np.linspace(low, top, 61), "share": share, "low": low, "top": top,
            "median": float(np.median(values)), "count": len(values)}


def _distribution(book: _Book) -> None:
    """The histogram of tSNR over the voxels used, with its percentiles beside it."""
    report, bars = book.report, book.report.histogram()
    found = report.tsnr_percentiles()
    figure = book.page("tSNR distribution" + (" (smoothed series)" if report.smoothed else ""))
    low, top = bars["low"], bars["top"]
    what = "brain mask" if report.masked else "voxels with signal, no brain mask"
    _put(figure, LEFT, 0.8, "%d voxels (%s); the last bar holds everything above %s" % (
        bars["count"], what, _number(top)), 9, SOFT)
    left, width = 0.95, 7.1
    axes = _axes(figure, left, 1.2, width, 6.1)
    share, edges = bars["share"], bars["edges"]
    axes.bar(edges[:-1], share, width=np.diff(edges), align="edge", color=BLUE, edgecolor="white",
             linewidth=0.5)
    axes.set_xlim(low, top)
    axes.set_ylim(0, 1.1 * share.max())
    axes.axvline(found[50], color=INK, linewidth=1.2)
    late = found[50] - low > 0.7 * (top - low)  # then the text stands before the line
    _put(figure, left + width * (found[50] - low) / (top - low) + (-0.08 if late else 0.08), 1.4,
         "median %.3g" % found[50], 10, ha="right" if late else "left")
    axes.grid(axis="y", color=LINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(labelsize=8, colors=SOFT)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    _put(figure, left, 1.1, "share of the voxels (%)", 9, SOFT)
    _put(figure, left + width / 2, 7.7, "tSNR", 9, SOFT, ha="center")
    x, y = 8.75, 1.5
    _put(figure, x, y, "Percentile", 9, SOFT)
    _put(figure, RIGHT, y, "tSNR", 9, SOFT, ha="right")
    for q, value in found.items():
        y += 0.32
        _rule_line(figure, y - 0.21, x)
        _put(figure, x, y, "50th (median)" if q == 50 else "%dth" % q, 10.5)
        _put(figure, RIGHT, y, "%.3g" % value, 10.5, ha="right")


# -- the maps ------------------------------------------------------------------------

class _Brain:
    """Maps in R, A, S voxel order, cut to the mask with a small margin."""

    def __init__(self, mask: np.ndarray, affine: np.ndarray) -> None:
        from nibabel import orientations

        self.way = orientations.io_orientation(affine)
        self.affine = affine @ orientations.inv_ornt_aff(self.way, mask.shape)
        self.size = np.sqrt((self.affine[:3, :3] ** 2).sum(axis=0))
        whole = self._turned(mask.astype(np.uint8)) > 0
        at = np.argwhere(whole)
        first, last = at.min(axis=0), at.max(axis=0)
        margin = 0.05 * ((last + 1 - first) * self.size).max()
        more = np.maximum(np.rint(margin / self.size).astype(int), 1)
        self.low = np.maximum(first - more, 0)
        high = np.minimum(last + 1 + more, whole.shape)
        self.cut = tuple(slice(int(a), int(b)) for a, b in zip(self.low, high))
        self.mask = whole[self.cut]
        self.first, self.last = first - self.low, last - self.low
        self.middle = (self.first + self.last) // 2

    def _turned(self, data: np.ndarray) -> np.ndarray:
        from nibabel import orientations

        return orientations.apply_orientation(data, self.way)

    def take(self, data: np.ndarray) -> np.ndarray:
        return self._turned(np.asarray(data, dtype=float))[self.cut]

    def edges(self, name: str) -> Tuple[float, float]:
        """Width and height of a slice in mm."""
        _through, across, up = AXES[name]
        return (float(self.mask.shape[across] * self.size[across]),
                float(self.mask.shape[up] * self.size[up]))

    def mm(self, axis: int, index: int) -> float:
        """The position of a slice, where it passes the middle of the brain."""
        voxel = (self.first + self.last) / 2.0
        voxel[axis] = index
        return float((self.affine @ np.append(self.low + voxel, 1.0))[axis])

    def label(self, name: str, index: int) -> str:
        through = AXES[name][0]
        return "%s %+.1f mm" % ("RAS"[through], self.mm(through, index))


def _outline(axes: Any, mask: np.ndarray, wide: float, high: float, color: str) -> None:
    """The edge of a mask (up, across) along the sides of its voxels of wide x high mm."""
    from matplotlib.collections import LineCollection

    mask = np.pad(mask, 1)  # it closes at the edge of the image too
    sides = [[(x * wide, (y - 1) * high), (x * wide, y * high)]
             for y, x in np.argwhere(mask[:, 1:] != mask[:, :-1])]
    sides += [[((x - 1) * wide, y * high), (x * wide, y * high)]
              for y, x in np.argwhere(mask[1:] != mask[:-1])]
    if sides:
        axes.add_collection(LineCollection(sides, colors=color, linewidths=0.7,
                                           capstyle="projecting"), autolim=False)


class _Over:
    """The activation of a :class:`brkraw_fmri.window_model_output.GlmReport` over its mean image, in
    the colors of the window."""

    def __init__(self, report: Any, brain: _Brain) -> None:
        from .window_model_analysis import _moved

        self.colors, self.window, self.negative = report.colors, report.window, report.negative
        self.data, self.unit, self.limit = brain.take(report.data), report.unit, report.limit
        if report.peak is None:  # a map of the whole model needs no cluster
            self.at, self.through = brain.middle, "middle of the brain"
        else:
            self.at = np.subtract(_moved(report.peak, report.affine, brain.affine), brain.low)
            self.through = "peak of the largest cluster"
        self.words = "%s; %s of the whole model in all voxels used" % (
            _outlined(report), report.unit) if report.whole else (
            "%s; %d voxels above the threshold (z %.3g)" % (
                _outlined(report), report.voxels, report.threshold))

    def draw(self, axes: Any, name: str, index: int, look: Mapping[str, Any]) -> None:
        shown = np.take(self.data, index, axis=AXES[name][0]).T
        for colors, values in zip(self.colors, (shown, -shown)):
            axes.imshow(np.where(values > 0, values, np.nan), cmap=colors, vmin=self.window[0],
                        vmax=self.window[1], **look)

    def bar(self, figure: Any) -> None:
        """The colors above the limit and below its negative, gray between them."""
        high = self.window[1]
        low = -high if self.negative else 0.0
        axes = _axes(figure, MAP_RIGHT + 0.12, 2.9, 0.15, 2.5)
        axes.set_facecolor("#dcdbd5")
        values = np.linspace(low, high, 512)[:, None]
        for colors, own in zip(self.colors, (values, -values)):
            axes.imshow(np.where(own >= self.limit, own, np.nan), origin="lower", aspect="auto",
                        cmap=colors, vmin=self.window[0], vmax=high, extent=(0, 1, low, high),
                        interpolation="nearest")
        axes.set_ylim(low, high)
        ticks: List[float] = []
        for value in (self.limit, high, 0.0):  # the limit first: a text covers no other
            for one in dict.fromkeys((value, -value)):
                if low <= one and all(abs(one - t) > 0.07 * (high - low) for t in ticks):
                    ticks.append(one)
        for value in (self.limit, -self.limit):
            if value >= low:
                axes.axhline(value, color=INK, linewidth=1.0)
        axes.set_xticks([])
        axes.yaxis.tick_right()
        axes.set_yticks(ticks, ["%.3g" % value for value in ticks])
        axes.tick_params(labelsize=8, length=0, colors=SOFT)
        for side in axes.spines.values():
            side.set_visible(False)
        _put(figure, MAP_RIGHT + 0.12, 2.8, self.unit, 9, SOFT)


def _slice(axes: Any, brain: _Brain, data: np.ndarray, name: str, index: int, colors: str,
           limits: Tuple[float, float], over: Optional[_Over] = None) -> None:
    through, across, up = AXES[name]
    wide, high = brain.edges(name)
    look = {"origin": "lower", "extent": (0, wide, 0, high), "interpolation": "nearest"}
    axes.imshow(np.take(data, index, axis=through).T, cmap=colors, vmin=limits[0], vmax=limits[1],
                **look)
    if over is not None:
        over.draw(axes, name, index, look)
    _outline(axes, np.take(brain.mask, index, axis=through).T, brain.size[across], brain.size[up],
             OUTLINE[colors] if over is None else OVER_OUTLINE)
    axes.set_facecolor("black")  # where a map has no value
    axes.set_xlim(0, wide)
    axes.set_ylim(0, high)
    _plain(axes)


def _name(figure: Any, x: float, y: float, wide: float, text: str, ends: Tuple[str, str],
          size: float) -> None:
    """The strip above a slice whose upper left corner is at (x, y)."""
    _put(figure, x + 0.12, y - 0.04, ends[0], size, bold=True)
    _put(figure, x + wide / 2, y - 0.04, text, size, ha="center")
    _put(figure, x + wide - 0.12, y - 0.04, ends[1], size, bold=True, ha="right")


def _number(value: float) -> str:
    """Three digits, a large number without an exponent."""
    return "%.0f" % value if 1000 <= abs(value) < 1e7 else "%.3g" % value


def _bar(figure: Any, colors: str, limits: Tuple[float, float], text: str,
         over: Optional[_Over] = None) -> None:
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if over is not None:
        over.bar(figure)
        return
    axes = _axes(figure, MAP_RIGHT + 0.12, 2.9, 0.15, 2.5)
    axes.imshow(np.linspace(0, 1, 256)[:, None], origin="lower", aspect="auto", cmap=colors,
                extent=(0, 1, *limits))
    axes.set_xticks([])
    axes.yaxis.tick_right()
    axes.yaxis.set_major_locator(MaxNLocator(5))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _at: _number(value)))
    axes.tick_params(labelsize=8, length=0, colors=SOFT)
    for side in axes.spines.values():
        side.set_visible(False)
    _put(figure, MAP_RIGHT + 0.12, 2.8, text, 9, SOFT)


def _limits(brain: _Brain, data: np.ndarray) -> Tuple[float, float]:
    shown = data[brain.mask & np.isfinite(data)]
    top = float(np.percentile(shown, 99)) if shown.size else 1.0
    return 0.0, top if top > 0 else 1.0


def _outlined(report: Any) -> str:
    return "outline: " + ("brain mask" if report.masked else "voxels used")


def _words(report: Any, limits: Tuple[float, float], over: Optional[_Over] = None) -> str:
    if over is not None:
        return over.words
    return "%s; colors 0 to %s (99th percentile)" % (_outlined(report), _number(limits[1]))


def _orthogonal(book: _Book, brain: _Brain, title: str, beside: str, data: np.ndarray, colors: str,
                unit: str, over: Optional[_Over] = None) -> None:
    """Coronal over sagittal at the left, axial at the right, at one scale, through the middle or
    the peak of an activation."""
    figure, limits = book.page(title + ", orthogonal", beside), _limits(brain, data)
    at = brain.middle if over is None else over.at
    _put(figure, LEFT, 0.74, "slices through the %s (green lines); %s" % (
        "middle of the brain" if over is None else over.through,
        _words(book.report, limits, over)), 9, SOFT)
    (cw, ch), (sw, sh), (aw, ah) = (brain.edges(n) for n in ("coronal", "sagittal", "axial"))
    top, gap, column = 0.84 + STRIP, 0.1, max(cw, sw)
    wide, high = MAP_RIGHT - LEFT, BOTTOM + 0.1 - top
    scale = min((wide - gap) / (column + aw), (high - gap - STRIP) / (ch + sh), high / ah)
    middle = LEFT + (wide - (column + aw) * scale - gap) / 2
    for name, x, y in (
            ("coronal", middle + (column - cw) * scale / 2, top),
            ("sagittal", middle + (column - sw) * scale / 2, top + ch * scale + gap + STRIP),
            ("axial", middle + column * scale + gap, top)):
        through, across, up = AXES[name]
        edges = brain.edges(name)
        axes = _axes(figure, x, y, edges[0] * scale, edges[1] * scale)
        _slice(axes, brain, data, name, at[through], colors, limits, over)
        axes.axvline((at[across] + 0.5) * brain.size[across], color=CROSS, linewidth=0.6)
        axes.axhline((at[up] + 0.5) * brain.size[up], color=CROSS, linewidth=0.6)
        _name(figure, x, y, edges[0] * scale, "%s, %s" % (
            name, brain.label(name, at[through])), ENDS[across], 9)
    _bar(figure, colors, limits, unit, over)


def _picked(brain: _Brain, axis: int, step: int) -> List[int]:
    """The slices of the brain ``step`` apart, one of them in its middle, the largest mm first."""
    first, last, middle = int(brain.first[axis]), int(brain.last[axis]), int(brain.middle[axis])
    return sorted(set(range(middle, last + 1, step)) | set(range(middle, first - 1, -step)),
                  reverse=True)


def _fit(count: int, wide: float, high: float, room: Tuple[float, float]) -> Tuple[float, int]:
    """(inches per mm, columns) that show ``count`` slices of wide x high mm the largest."""
    def scale(columns: int) -> float:
        rows = math.ceil(count / columns)
        return min((room[0] - GAP * (columns - 1)) / columns / wide,
                   ((room[1] - GAP * (rows - 1)) / rows - STRIP) / high)

    best = max(range(1, count + 1), key=scale)
    return scale(best), best


def _step(brain: _Brain, name: str, distance: Any, room: Tuple[float, float]) -> int:
    """How many voxels the slices of a mosaic are apart."""
    axis, edges = AXES[name][0], brain.edges(name)
    if distance != "auto":
        return max(1, int(round(float(distance) / brain.size[axis])))
    most = int(brain.last[axis] - brain.first[axis]) + 1
    for step in range(1, most):
        if _fit(len(_picked(brain, axis, step)), *edges, room)[0] * edges[0] >= WIDE:
            return step
    return most


def _mosaic(book: _Book, brain: _Brain, title: str, beside: str, data: np.ndarray, colors: str,
            unit: str, name: str, distance: Any, over: Optional[_Over] = None) -> None:
    through, across, _up = AXES[name]
    edges, thick = brain.edges(name), float(brain.size[through])
    top = 0.84
    room = (MAP_RIGHT - LEFT, BOTTOM + 0.1 - top)
    step, limits = _step(brain, name, distance, room), _limits(brain, data)
    slices = _picked(brain, through, step)
    per_page = len(slices)
    while per_page > 1 and _fit(per_page, *edges, room)[0] * edges[0] < NARROW:
        per_page -= 1
    scale, columns = _fit(per_page, *edges, room)
    apart = "%d slice%s" % (len(slices), "" if len(slices) == 1 else "s, %.3g mm apart"
                            % (step * thick))
    if distance != "auto" and abs(step * thick - distance) > 0.01 * distance:
        apart += " (%g mm chosen)" % distance
    for start in range(0, len(slices), per_page):
        figure = book.page("%s, %s%s" % (title, name, ", continued" if start else ""), beside)
        _put(figure, LEFT, 0.74, "%s, each %.3g mm thick; left: %s, right: %s; %s" % (
            apart, thick, *ENDS[across], _words(book.report, limits, over)), 9, SOFT)
        for number, index in enumerate(slices[start:start + per_page]):
            row, column = divmod(number, columns)
            wide, high = edges[0] * scale, edges[1] * scale
            x, y = LEFT + column * (wide + GAP), top + STRIP + row * (high + STRIP + GAP)
            _slice(_axes(figure, x, y, wide, high), brain, data, name, index, colors, limits,
                   over)
            _name(figure, x, y, wide, brain.label(name, index), ENDS[across], 7.5)
        _bar(figure, colors, limits, unit, over)


def _maps(book: _Book, brain: _Brain, maps: Sequence[Tuple[Any, ...]], chosen: Mapping[str, Any],
          over: Optional[_Over] = None) -> None:
    """The pages of ``maps`` (title, text beside it, data, colors, unit) in the chosen views."""
    if chosen["view"] in ("orthogonal", "both"):
        for one in maps:
            _orthogonal(book, brain, *one, over=over)
    if chosen["view"] in ("mosaic", "both"):
        for name in chosen["orientation"]:
            for one in maps:
                _mosaic(book, brain, *one, name, chosen["distance"], over)


# -- the result of the GLM -----------------------------------------------------------

_REGIONS_AT, _REGION_LINES = 5.35, 2  # inches; the most lines of regions in the row of a cluster


def _region_lines(rows: Sequence[Mapping[str, Any]], size: int) -> List[str]:
    """The regions of a cluster of ``size`` voxels, the largest shares first and what lies in
    no region, always told, last; the regions without room are counted."""
    named = [row for row in rows if row["label"]]
    outside = [row for row in rows if not row["label"]]

    def told(row: Mapping[str, Any]) -> str:
        share = 100.0 * row["voxels"] / size
        return "%s %s" % (row["name"], "<1 %" if share < 1 else "%.0f %%" % share)

    def lines(count: int) -> List[str]:
        left = len(named) - count
        texts = [told(row) for row in named[:count] + outside] + ["+ %d more" % left] * (left > 0)
        return _wrap("; ".join(texts), RIGHT - _REGIONS_AT, 9)

    out = lines(1)  # one region is told however long its name is
    for count in range(2, len(rows) + 1):
        more = lines(count)
        if len(more) > _REGION_LINES:
            break
        out = more
    return out


def _glm_table(book: _Book, stem: str) -> None:
    """The numbers of the model and the table of the clusters."""
    report, title = book.report, "GLM result"
    figure, y = book.page(title), TOP

    def room(height: float) -> bool:
        """Whether a new page was begun for it."""
        nonlocal figure, y
        if y + height <= BOTTOM:
            return False
        figure, y = book.page(title + ", continued"), TOP + 0.1
        return True

    _put(figure, LEFT, y, _cut(stem, RIGHT - LEFT, 10), 10)
    y += 0.27
    for name, text in report.facts:
        for number, line in enumerate(_wrap(text, RIGHT - 2.6, 10)):
            room(0.2)
            if not number:
                _put(figure, LEFT, y, name, 10, SOFT)
            _put(figure, 2.6, y, line, 10)
            y += 0.2
    y += 0.2
    room(1.0)
    _put(figure, LEFT, y, "Clusters", 10.5, bold=True)
    if not report.clusters:
        _put(figure, 2.6, y, "No cluster above the threshold", 10)
        return
    y += 0.24
    ends = (1.6, 2.4, 3.2, 3.9)  # of the numbers, which end below each other

    def head() -> None:
        nonlocal y
        _put(figure, LEFT, y, "No.", 9, SOFT)
        for x, text in zip(ends, ("voxels", "mm3", "peak z", "p (FWE)")):
            _put(figure, x, y, text, 9, SOFT, ha="right")
        _put(figure, 4.1, y, "peak x, y, z (voxel)", 9, SOFT)
        _put(figure, _REGIONS_AT, y, "regions of the atlas", 9, SOFT)
        if report.by_region:  # the p of a region is that of its largest connected part
            y += 0.15
            _put(figure, ends[3], y, "largest part", 9, SOFT, ha="right")
        y += 0.09

    head()
    for number, texts, regions in report.clusters:
        lines = [report.no_regions] if regions is None else _region_lines(regions, int(texts[0]))
        height = 0.17 * len(lines) + 0.09
        if room(height):
            head()
        _rule_line(figure, y)
        base = y + 0.17
        _put(figure, LEFT, base, "%d" % number, 9)
        for x, text in zip(ends, texts[:3] + texts[4:]):  # the last is p, "" without one
            if text:
                _put(figure, x, base, text, 9, ha="right")
        _put(figure, 4.1, base, texts[3] or "-", 9)
        for at, line in enumerate(lines):
            _put(figure, _REGIONS_AT, base + 0.17 * at, line, 9,
                 INK if regions is not None else SOFT)
        y += height


def _sample(figure: Any, x: float, y: float, color: str, look: Mapping[str, Any]) -> None:
    """A short line of the legend."""
    from matplotlib.lines import Line2D

    figure.add_artist(Line2D([x / PAGE[0], (x + 0.25) / PAGE[0]], [1 - y / PAGE[1]] * 2,
                             color=color, **look))


def _glm_curves(book: _Book, place: Any) -> None:
    """The curves of one place as in the window: the average around the events and the whole run."""
    from .window_model_analysis import (
        FITTED,
        MEASURED,
        curve_colors,
        draw_curves,
        whole_colors,
    )

    figure, y = book.page("Curves", place.why), TOP
    for line in _wrap(place.name, RIGHT - LEFT, 11):
        _put(figure, LEFT, y, line, 11)
        y += 0.2
    count = "%d voxel%s" % (place.voxels, "" if place.voxels == 1 else "s")
    for line in _wrap(". ".join(t for t in (count, place.note) if t), RIGHT - LEFT, 9):
        _put(figure, LEFT, y, line, 9, SOFT)
        y += 0.17
    if place.curves is None:
        for line in _wrap(place.line, RIGHT - LEFT, 10):
            _put(figure, LEFT, y + 0.2, line, 10)
            y += 0.19
        return
    top, left, width = y + 0.25, 0.95, 7.2
    high = (7.45 - top - 0.75) / 2
    draw_curves(_axes(figure, left, top, width, high),
                _axes(figure, left, top + high + 0.75, width, high), place.curves)
    for axes in figure.axes:
        axes.grid(axis="y", color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    found = place.curves["around"].conditions
    colors = curve_colors(sorted(found))
    x, y, several = 8.5, top + 0.05, len(colors) > 1
    for text, color, look in zip(("measured", "fitted"), whole_colors(colors), (MEASURED, FITTED)):
        _sample(figure, x, y - 0.04, color, look)
        _put(figure, x + 0.35, y, text, 9)
        y += 0.2
    _put(figure, x, y, "area: SEM", 9, SOFT)
    y += 0.3
    step = min(0.2, (7.45 - y) / len(colors))  # all conditions stand on the page
    size = min(9.0, 50.0 * step)
    for name, (_measured, fitted) in colors.items():
        if several:
            _sample(figure, x, y - 0.35 * size / 72, fitted, FITTED)
        events = ", %d event%s" % (found[name]["used"], "" if found[name]["used"] == 1 else "s")
        _put(figure, x + 0.35, y, _cut(name, RIGHT - x - 0.35 - _width(events, size), size)
             + events, size)
        y += step


# -- the file ------------------------------------------------------------------------

def pages(report: Any, scan: str, stem: str,
          chosen: Optional[Mapping[str, Any]] = None) -> List[Any]:
    """The pages of a report as matplotlib figures.

    ``scan`` is the name of the scan in the study and ``stem`` that of its files; ``chosen`` is the
    first value of :func:`settings`.
    """
    chosen = dict(DEFAULTS, **(chosen or {}))
    book = _Book(report, scan)
    _table(book, stem)
    if "specificity" in report.items and report.items["specificity"].value is not None:
        _specificity(book)
    _curves(book)
    if report.tsnr_values().size:
        _distribution(book)
    beside = "of the smoothed series" if report.smoothed else ""
    found: List[Sequence[Any]] = []
    if report.mean is not None:
        found.append(("Mean image", beside, report.mean, "gray", "signal"))
    if report.items["tsnr_map"].value is not None:
        found.append(("tSNR", beside, report.items["tsnr_map"].value, "hot", "tSNR"))
    if found:
        brain = _Brain(np.asarray(report.mask, dtype=bool), np.asarray(report.affine, dtype=float))
        maps = [(title, note, brain.take(data), colors, unit)
                for title, note, data, colors, unit in found]
        _maps(book, brain, maps, chosen)
    return book.finish()


def glm_pages(report: Any, scan: str, stem: str,
              chosen: Optional[Mapping[str, Any]] = None) -> List[Any]:
    """The pages of a :class:`brkraw_fmri.window_model_output.GlmReport`; the arguments are those of
    :func:`pages`."""
    book = _Book(report, scan)
    _glm_table(book, stem)
    brain = _Brain(np.asarray(report.mask, dtype=bool), np.asarray(report.affine, dtype=float))
    over = None if report.window is None else _Over(report, brain)
    note = "" if over is not None else (
        "%s is not in the saved result" % report.unit if report.whole
        else "No cluster above the threshold")
    _maps(book, brain, [("Whole model" if report.whole else "Activation", note,
                         brain.take(report.mean), "gray", "signal")],
          dict(DEFAULTS, **(chosen or {})), over)
    for place in report.places:
        _glm_curves(book, place)
    return book.finish()


def _written(title: str, make: Any, *args: Any) -> bytes:
    """The PDF of the pages that ``make(*args)`` gives. It holds no time: the same pages are the
    same file."""
    from matplotlib.backends.backend_pdf import PdfPages

    out = io.BytesIO()
    with PdfPages(out) as pdf:
        pdf.infodict()["Title"] = title
        pdf.infodict().pop("CreationDate", None)
        for figure in make(*args):
            pdf.savefig(figure, dpi=200)
    return out.getvalue()


def _picture(figure: Any, **how: Any) -> bytes:
    out = io.BytesIO()
    figure.savefig(out, format="png", dpi=150, **how)
    return out.getvalue()


def png(figures: Sequence[Any]) -> List[bytes]:
    """Each page of :func:`pages` or :func:`glm_pages` as PNG."""
    return [_picture(figure) for figure in figures]


def matrix_png(matrix: np.ndarray, names: Sequence[str], title: str) -> bytes:
    """The correlations of the regions as a picture with the name of every row and column; the
    picture grows with the number of regions. Gray: no value."""
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    count = len(names)
    side = min(60.0, max(5.0, 0.13 * count + 2.0))  # inches
    size = min(8.0, 0.8 * 72.0 * (side - 2.0) / max(count, 1))  # points, so that rows stay apart
    figure = Figure(figsize=(side, side), facecolor="white")
    axes = figure.add_subplot(1, 1, 1)
    colors = colormaps["RdBu_r"].with_extremes(bad="#b4b4b4")
    image = axes.imshow(np.ma.masked_invalid(np.asarray(matrix, dtype=float)), cmap=colors,
                        vmin=-1.0, vmax=1.0, interpolation="nearest")
    labels = [" ".join(str(name).split()).replace("$", r"\$") for name in names]
    axes.set_xticks(range(count))
    axes.set_yticks(range(count))
    axes.set_xticklabels(labels, rotation=90, fontsize=size)
    axes.set_yticklabels(labels, fontsize=size)
    axes.set_title(title, fontsize=10)
    figure.colorbar(image, ax=axes, label="r", shrink=0.6)
    return _picture(figure, bbox_inches="tight")


def write(report: Any, scan: str, stem: str, chosen: Optional[Mapping[str, Any]] = None) -> bytes:
    """The PDF of a report; the arguments are those of :func:`pages`."""
    return _written("Data quality %s: %s" % (report.stage, stem), pages, report, scan, stem, chosen)


def write_glm(report: Any, scan: str, stem: str,
              chosen: Optional[Mapping[str, Any]] = None) -> bytes:
    """The PDF of one comparison of the GLM; the arguments are those of :func:`glm_pages`."""
    return _written("GLM %s: %s" % (report.stage, stem), glm_pages, report, scan, stem, chosen)
