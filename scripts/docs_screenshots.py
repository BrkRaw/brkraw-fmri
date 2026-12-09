#!/usr/bin/env python3
"""Render docs screenshots of the brkraw-fmri viewer tab from synthetic data.

Usage (headless):  xvfb-run -a uv run --frozen python scripts/docs_screenshots.py --out DIR

Builds a synthetic 4D BOLD scan (block paradigm, one active region; no real data), builds the fMRI tab
through the viewer hook, runs a GLM, clusters and QC, and saves one PNG per sub-tab plus the whole window.
The test suite's fake viewer API (tests/test_viewer_hook.py) stands in for the viewer image panes.
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_viewer_hook import FakeApp, LabelAPI  # noqa: E402  (test-suite fixtures)

from brkraw_fmri import viewer  # noqa: E402

TR = 2.0
SHAPE = (16, 16, 8, 120)


def synthetic_bold(seed=0):
    """Baseline plus noise, with one active blob following a 20 s on / 20 s off block paradigm."""
    rng = np.random.default_rng(seed)
    data = 1000.0 + rng.normal(0, 8.0, SHAPE)
    t = np.arange(SHAPE[3]) * TR
    box = np.zeros(SHAPE[3])
    for onset in np.arange(20.0, 220.0, 40.0):
        box[(t >= onset) & (t < onset + 20.0)] = 1.0
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in SHAPE[:3]], indexing="ij")
    blob = ((ii - 8) ** 2 + (jj - 8) ** 2 + (kk - 4) ** 2) <= 9
    data[blob] += 40.0 * box
    return data


def hide_popups(root):
    """Withdraw every other toplevel (cluster table, plot windows) so a shot shows only the tab window."""
    stack = list(root.winfo_children())
    while stack:
        w = stack.pop()
        if w.winfo_class() == "Toplevel":
            w.withdraw()
        else:
            stack.extend(w.winfo_children())
    root.update()


def trim_bands(img, top, bottom, limit=24):
    """Collapse empty uniform-colour row bands taller than ``limit`` px to ``limit`` px.

    Rows above ``top`` (top bar, tab row) and from ``bottom`` down (status row) are kept as they are.
    A row counts as empty when its middle 80% is one colour, so scrollbars and frame borders at the
    edges do not keep a band alive and are cut with it.
    """
    from PIL import Image
    src = img.convert("RGB")
    w, h = src.size
    x0, x1 = int(w * 0.1), int(w * 0.9)
    px = src.load()

    def empty(y):
        c = px[x0, y]
        return all(px[x, y] == c for x in range(x0, x1))

    keep, y = [], 0
    while y < h:
        if y < top or y >= bottom or not empty(y):
            keep.append(y)
            y += 1
            continue
        end = y
        while end < bottom and empty(end):
            end += 1
        keep.extend(range(y, y + min(end - y, limit)))
        y = end
    out = Image.new("RGB", (w, len(keep)))
    start = 0
    while start < len(keep):  # copy contiguous runs
        stop = start
        while stop + 1 < len(keep) and keep[stop + 1] == keep[stop] + 1:
            stop += 1
        out.paste(src.crop((0, keep[start], w, keep[stop] + 1)), (0, start))
        start = stop + 1
    return out


def grab(root, path, top=None, status=28):
    from PIL import ImageGrab
    hide_popups(root)
    root.update_idletasks()
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    img = ImageGrab.grab(bbox=(x, y, x + root.winfo_width(), y + root.winfo_height()))
    if top is not None:
        img = trim_bands(img, top, img.size[1] - status)
    img.save(str(path))
    return path


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output folder for the PNG files")
    ap.add_argument("--size", default="900x1000", help="window size WxH; keep it within the X screen (use xvfb-run -s \"-screen 0 1600x1100x24\")")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import tkinter as tk
    from tkinter import ttk

    work = Path(tempfile.mkdtemp(prefix="brkraw-fmri-shots-"))
    app = FakeApp(work)
    app.viewer_api = LabelAPI(synthetic_bold(), work)
    app.viewer_api.view.crosshair = (8, 8, 4)
    root = tk.Tk()
    root.title("BrkRaw viewer")
    root.geometry(args.size)
    tab = viewer.hook.build_tab(root, app)
    tab.pack(fill="both", expand=True)
    root.update()
    ctl, v = tab.fmri_controller, tab.fmri_vars
    ctl.tr = TR
    v["tr_var"].set(str(TR))
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}], "threshold": 2.0})
    ctl.wait()
    if not ctl.glm_maps:
        raise SystemExit("GLM produced no maps: %s" % ctl.status)
    ctl.make_clusters({"contrast": "stim", "map": "z", "threshold": 3.0, "min_size": 3})
    ctl.wait()
    ctl.run_qc({})
    ctl.wait()
    ctl.run_average({"pre": 2.0, "post": 20.0, "condition": "all", "percent": False, "tr": TR})
    ctl.wait()
    for _ in range(5):
        root.update()

    nb = v["notebook"]
    root.update()
    body_top = nb.winfo_rooty() - root.winfo_rooty() + 30  # top bar and the tab row stay untouched
    saved = []
    for t in nb.tabs():
        title = nb.tab(t, "text")
        nb.select(t)
        root.update()
        saved.append(grab(root, out / ("fmri-%s.png" % slug(title)), top=body_top))
        if title.lower().startswith("glm results"):  # Display, Layers, Clusters sub-tabs
            inner = [w for w in v["results_tab"].winfo_children() if isinstance(w, ttk.Notebook)]
            for w in inner[:1]:
                for it in w.tabs():
                    w.select(it)
                    root.update()
                    saved.append(grab(root, out / ("fmri-glm-results-%s.png" % slug(w.tab(it, "text"))), top=body_top))
    nb.select(nb.tabs()[0])
    saved.append(grab(root, out / "fmri-window.png", top=body_top))
    root.destroy()
    for p in saved:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
