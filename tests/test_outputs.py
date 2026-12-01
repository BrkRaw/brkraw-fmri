"""Tests for brkraw_fmri.outputs (paths, writers) with a fake config and layout."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import outputs


@pytest.fixture
def fake(monkeypatch):
    state = {"fmri": {}, "calls": []}

    def resolve_config(root=None):
        return {"fmri": dict(state["fmri"])}

    def render_layout(loader, scan_id, **kw):
        state["calls"].append(kw)
        tpl = kw.get("layout_template")
        return (tpl or "sub-01/func/scan{}".format(scan_id)).replace("{ScanID}", str(scan_id))

    monkeypatch.setattr(outputs.config_core, "resolve_config", resolve_config)
    monkeypatch.setattr(outputs.config_core, "layout_entries", lambda root=None, default=None: [])
    monkeypatch.setattr(outputs.config_core, "layout_template", lambda root=None: None)
    monkeypatch.setattr(outputs.layout_core, "render_layout", render_layout)
    return state


def test_default_cwd_unset_output_dir(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = outputs.planned_output(object(), 3, 1)
    assert p == tmp_path / "sub-01" / "func" / "scan3"


def test_output_folder_joined_with_relative_output_dir(fake, tmp_path):
    fake["fmri"]["output_dir"] = "derivatives/fmri"
    out = tmp_path / "out"
    out.mkdir()
    p = outputs.planned_output(object(), 3, 1, output=out)
    assert p == out / "derivatives" / "fmri" / "sub-01" / "func" / "scan3"


def test_absolute_output_dir_used_as_is(fake, tmp_path):
    fake["fmri"]["output_dir"] = str(tmp_path / "abs")
    out = tmp_path / "out"
    out.mkdir()
    p = outputs.planned_output(object(), 3, 1, output=out)
    assert p == tmp_path / "abs" / "sub-01" / "func" / "scan3"


def test_output_file_gives_stem_and_folder(fake, tmp_path):
    fake["fmri"]["output_dir"] = "fmri"
    p = outputs.planned_output(object(), 3, 1, output=tmp_path / "x" / "mine.nii.gz")
    assert p == tmp_path / "x" / "fmri" / "mine"


def test_prefix_and_file_conflict(fake, tmp_path):
    with pytest.raises(ValueError):
        outputs.planned_output(object(), 3, 1, output=tmp_path / "a.nii.gz", prefix="p")


def test_prefix_uses_layout_template_and_scan_suffix(fake, tmp_path):
    p = outputs.planned_output(object(), 7, 1, output=str(tmp_path) + "/", prefix="run{ScanID}",
                               several=True)
    assert p == tmp_path / "run7_scan-7"
    assert fake["calls"][-1]["layout_entries"] is None


def test_sanitize_name(fake, tmp_path):
    p = outputs.planned_output(object(), 3, 1, output=str(tmp_path) + "/", prefix="a b:c")
    assert p.name == "a_b_c"


def test_planned_output_for_file(fake, tmp_path):
    p = outputs.planned_output_for_file("/data/bold.nii.gz", output=str(tmp_path) + "/")
    assert p == tmp_path / "bold"
    p = outputs.planned_output_for_file("/data/bold.nii.gz", output=str(tmp_path) + "/", prefix="r1")
    assert p == tmp_path / "r1"


def test_result_path_label():
    assert outputs.result_path("/o/b", "stat-t").name == "b_stat-t.nii.gz"
    assert outputs.result_path("/o/b", "stat-t", label="m1").name == "b_desc-m1_stat-t.nii.gz"


def test_write_map_roundtrip_sidecar_and_refuse(tmp_path):
    base = tmp_path / "deep" / "b"
    vol = np.arange(24, dtype=float).reshape(2, 3, 4)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    p = outputs.write_map(vol, aff, base, "desc-alff", sidecar={"Sources": ["x"]})
    assert p.name == "b_desc-alff.nii.gz"
    img = nib.load(str(p))
    assert np.allclose(np.asarray(img.dataobj), vol)
    assert np.allclose(img.affine, aff)
    side = json.loads((tmp_path / "deep" / "b_desc-alff.json").read_text())
    assert side == {"Sources": ["x"]}
    with pytest.raises(FileExistsError):
        outputs.write_map(vol, aff, base, "desc-alff", sidecar={})
    p2 = outputs.write_map(vol + 1, aff, base, "desc-alff", overwrite=True)
    assert np.allclose(np.asarray(nib.load(str(p2)).dataobj), vol + 1)


def test_write_map_uncompressed_and_label(tmp_path):
    p = outputs.write_map(np.zeros((2, 2, 2)), np.eye(4), tmp_path / "b", "r", compress=False, label="m")
    assert p.name == "b_desc-m_r.nii"


def test_write_table_tsv_and_json(tmp_path):
    p = outputs.write_table([{"a": 1, "b": 2.5}, {"a": 3, "b": None}], tmp_path / "b", "motion.tsv")
    assert p.name == "b_motion.tsv"
    assert p.read_text().splitlines() == ["a\tb", "1\t2.5", "3\tn/a"]
    j = outputs.write_table({"x": np.float64(1.5), "y": np.arange(2)}, tmp_path / "b", "qc.json")
    assert json.loads(j.read_text()) == {"x": 1.5, "y": [0, 1]}
    with pytest.raises(FileExistsError):
        outputs.write_table([], tmp_path / "b", "qc.json")
