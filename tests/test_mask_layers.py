import numpy as np
import pytest

from test_viewer_hook import AFFINE, SHAPE, derived_ctl, label_ctl
from brkraw_fmri import viewer


def _ctl(tmp_path):
    ctl = label_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    return ctl


def _seg(ctl, name="seg", fill=None):
    seg = np.zeros(SHAPE[:3], dtype=int)
    seg[2:7, 2:7, 1:3] = 1
    seg[4, 4, 2] = 2
    if fill is not None:
        seg = fill(seg)
    return ctl.layers.add_overlay(seg, AFFINE, name=name, kind="label")


def _glm(ctl):
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()


def test_lists_follow_layers(tmp_path):
    ctl = _ctl(tmp_path)
    assert ctl.mask_choices() == [viewer.MASK_AUTO, viewer.MASK_FILE]
    assert ctl.labels_choices() == [viewer.LABELS_NONE, viewer.MASK_FILE]
    _seg(ctl, "seg")
    ctl.layers.add_overlay(np.zeros(SHAPE[:3]), AFFINE, name="img", kind="image")
    assert ctl.mask_choices() == [viewer.MASK_AUTO, "seg", viewer.MASK_FILE]
    assert ctl.labels_choices() == [viewer.LABELS_NONE, "seg", viewer.MASK_FILE]


def test_layer_mask_restricts_glm(tmp_path):
    ctl = _ctl(tmp_path)
    _seg(ctl)
    ctl.set_mask("seg")
    _glm(ctl)
    m = np.asarray(ctl.glm_mask, dtype=bool)
    assert m.sum() == 5 * 5 * 2
    assert not m[0, 0, 0] and m[3, 3, 1]


def test_single_label_mask(tmp_path):
    ctl = _ctl(tmp_path)
    _seg(ctl)
    ctl.set_mask("seg", 2)
    _glm(ctl)
    assert int(np.asarray(ctl.glm_mask).sum()) == 1


def test_layer_content_read_at_run(tmp_path):
    ctl = _ctl(tmp_path)
    lid = _seg(ctl)
    ctl.set_mask("seg")
    ctl.layers.overlays[lid][1][...] = 0
    ctl.layers.overlays[lid][1][1, 1, 1] = 1
    _glm(ctl)
    assert int(np.asarray(ctl.glm_mask).sum()) == 1


def test_removed_layer_refuses(tmp_path):
    ctl = _ctl(tmp_path)
    lid = _seg(ctl)
    ctl.set_mask("seg")
    ctl.layers.remove_overlay(lid)
    assert ctl.mask_text() == viewer.MISSING
    with pytest.raises(ValueError, match="mask layer seg no longer exists"):
        ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})


def test_grid_mismatch_refuses(tmp_path):
    ctl = _ctl(tmp_path)
    ctl.layers.overlays["Lbad"] = ("bad", np.ones((3, 3, 3), dtype=int), {"kind": "label"})
    ctl.set_mask("bad")
    with pytest.raises(ValueError, match="grid"):
        ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})


def test_file_option_still_works(tmp_path):
    import nibabel as nib

    ctl = _ctl(tmp_path)
    p = tmp_path / "m.nii.gz"
    m = np.zeros(SHAPE[:3], dtype=np.uint8)
    m[1:5, 1:5, :] = 1
    nib.save(nib.Nifti1Image(m, AFFINE), str(p))
    ctl.load_mask(p)
    assert "file: m.nii.gz" in ctl.mask_choices() and ctl.mask_text() == "file: m.nii.gz"
    ctl.set_mask(viewer.MASK_AUTO)
    assert ctl.user_mask(SHAPE) is None
    ctl.set_mask("file: m.nii.gz")
    assert ctl.user_mask(SHAPE).sum() == m.sum()


def test_rest_seed_from_layer_label(tmp_path):
    ctl = derived_ctl(tmp_path)
    lid = _seg(ctl)
    ctl.run_preprocess({"discard": 2, "detrend": 1})
    ctl.wait()
    ctl.run_rest({"metrics": ["seed_fc"], "seed": "label", "seed_layer": lid, "seed_label_index": 2})
    ctl.wait()
    assert "seed_fc" in ctl.rest_results
    assert ctl.rest_results["seed_fc"][1] == "label2"


def test_qc_and_average_use_mask(tmp_path):
    ctl = _ctl(tmp_path)
    _seg(ctl)
    ctl.set_mask("seg", 2)
    ctl.run_qc({})
    ctl.wait()
    lid = ctl.layer_ids[0]
    arr = ctl.layers.overlays[lid][1]
    assert np.isfinite(arr).sum() == 1
