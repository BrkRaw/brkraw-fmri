"""fMRI tabs: labels and fields that share a frame sit on one column grid (label col 0, fields from col 1)."""
from test_fmri_tab_layout import _build, _select
from test_fmri_scroll_align import _walk


def _field(root, label, field_class=None):
    """The widget in the row of the label with this text, in the column right of it."""
    for w in _walk(root):
        if w.winfo_class() == "TLabel" and str(w.cget("text")) == label:
            info = w.grid_info()
            if not info:
                continue
            for s in w.master.grid_slaves(row=info["row"], column=int(info["column"]) + 1):
                if field_class is None or s.winfo_class() in field_class:
                    return s
    raise AssertionError("no field for label %r" % label)


def _same_column(*widgets):
    cols = {int(w.grid_info()["column"]) for w in widgets}
    assert len(cols) == 1, cols
    assert cols == {1}, cols
    return {w.master for w in widgets}


def _page(root, v, title):
    _select(root, v, title)
    return root.nametowidget(v["notebook"].select())


def test_brain_mask_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        page = _page(root, v, "Brain mask")
        inp = _field(page, "input")
        parents = _same_column(v["niseg_model_box"], v["niseg_device_box"], inp)
        assert len(parents) == 1
    finally:
        root.destroy()


def test_paradigm_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        page = _page(root, tab.fmri_vars, "Paradigm")
        ws = [_field(page, t) for t in ("onset", "duration", "type")]
        assert len(_same_column(*ws)) == 1
        ws = [_field(page, t) for t in ("condition", "rename to")]
        assert len(_same_column(*ws)) == 1
    finally:
        root.destroy()


def test_average_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        page = _page(root, tab.fmri_vars, "Average")
        ws = [_field(page, t) for t in ("pre (s)", "post (s)", "condition")]
        assert len(_same_column(*ws)) == 1
        assert len({w.winfo_x() for w in ws}) == 1
    finally:
        root.destroy()


def test_glm_model_hrf_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        page = _page(root, v, "GLM model")
        ws = [_field(page, "HRF model")] + list(v["hrf_fields"]) + [v["derivatives_box"],
                                                                    _field(page, "drift cutoff (s)")]
        assert len(_same_column(*ws)) == 1
        assert len({w.winfo_x() for w in ws}) == 1
    finally:
        root.destroy()


def test_glm_results_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        _page(root, v, "GLM results")
        a = _field(v["results_body"], "contrast")
        b = _field(v["results_body"], "min voxels")
        c = _field(v["results_body"], "at")
        assert len(_same_column(a, b, c)) == 3  # first field of each strip starts in column 1
        assert int(v["threshold_entry"].grid_info()["column"]) == int(v["tp_box"].grid_info()["column"]) == 3
    finally:
        root.destroy()


def test_resting_state_fields_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        v = tab.fmri_vars
        rest = v["rest"]
        _page(root, v, "Resting state")
        for group in (("band_low", "reho_box"), ("seed_combo", "seed_layer_box", "seed_label_box"),
                      ("fc_layer_box",)):
            ws = [rest[k] for k in group]
            _same_column(*ws)
        assert len(_same_column(rest["seed_combo"], rest["seed_layer_box"], rest["seed_label_box"])) == 1
    finally:
        root.destroy()


def test_qc_options_share_a_column(tmp_path):
    root, tab, _app = _build(tmp_path)
    try:
        page = _page(root, tab.fmri_vars, "QC")
        radius = _field(page, "FD radius (mm)")
        mc = [w for w in _walk(page) if w.winfo_class() == "TCheckbutton"
              and str(w.cget("text")) == "Motion correction"][0]
        load = [w for w in _walk(page) if w.winfo_class() == "TButton" and str(w.cget("text")) == "Load motion"][0]
        assert len(_same_column(radius, mc, load)) == 1
    finally:
        root.destroy()
