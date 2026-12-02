"""fMRI tabs: no top gap when scrolling, wheel only when content overflows; aligned Preprocess grid."""
from test_fmri_tab_layout import _build, _select


def _walk(w):
    for c in w.winfo_children():
        yield c
        yield from _walk(c)


def _page(root, v, title):
    _select(root, v, title)
    nb = v["notebook"]
    outer = root.nametowidget(nb.select())
    canvas = [c for c in outer.winfo_children() if c.winfo_class() == "Canvas"][0]
    return outer, canvas


def _wheel(canvas, delta):
    canvas.event_generate("<Enter>")
    canvas.update()
    canvas.event_generate("<MouseWheel>", delta=delta, x=5, y=5)
    canvas.update()


def test_short_content_does_not_scroll(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        root.geometry("560x1400")
        root.update()
        _outer, canvas = _page(root, v, "Preprocess")
        inner = canvas.winfo_children()[0]
        first = inner.winfo_children()[0]
        y0 = first.winfo_rooty()
        if canvas.bbox("all")[3] > canvas.winfo_height():
            return  # content does not fit in this environment
        _wheel(canvas, 120)
        _wheel(canvas, -120)
        assert canvas.yview()[0] == 0.0
        assert first.winfo_rooty() == y0
        assert tuple(int(x) for x in str(canvas.cget("scrollregion")).split())[1] == 0
    finally:
        root.destroy()


def test_long_content_scrolls_and_is_clamped(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        root.geometry("560x300")
        root.update()
        _outer, canvas = _page(root, v, "Preprocess")
        assert canvas.bbox("all")[3] > canvas.winfo_height()
        _wheel(canvas, 120)  # up at the top: stays at 0
        assert canvas.yview()[0] == 0.0
        for _ in range(3):
            _wheel(canvas, -120)
        assert canvas.yview()[0] > 0.0
        for _ in range(60):
            _wheel(canvas, 120)
        assert canvas.yview()[0] == 0.0
        for _ in range(200):
            _wheel(canvas, -120)
        assert canvas.yview()[1] <= 1.0 + 1e-9
        root.geometry("560x1400")
        root.update()
        assert canvas.yview()[0] == 0.0
    finally:
        root.destroy()


def test_preprocess_option_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        _outer, canvas = _page(root, v, "Preprocess")
        steps = [w for w in _walk(canvas) if w.winfo_class() == "TLabelframe"][0]
        rows = {}
        for w in steps.grid_slaves():
            info = w.grid_info()
            rows.setdefault(int(info["row"]), {})[int(info["column"])] = w
        names = {}
        for r, cols in rows.items():
            w = cols.get(0)
            if w is not None:
                names[str(w.cget("text"))] = r
        xs = set()
        for name in ("Motion correction", "Detrend", "Nuisance regression", "Spatial smoothing"):
            field = rows[names[name]][2]
            assert field.winfo_class() in ("TEntry", "TCombobox")
            assert rows[names[name]][1].grid_info()["sticky"] == "e"
            xs.add(field.winfo_x())
        assert len(xs) == 1
    finally:
        root.destroy()
