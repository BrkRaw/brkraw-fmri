"""The joints between the modules: what a caller can hand on as it is."""
from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import (clusters, glm, metrics, motion, output, preprocess, resample, rest,
                         space, timing)
from brkraw_fmri.quality import common, task


def oblique_flipped():
    a, b = np.radians(25.0), np.radians(15.0)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    out = np.eye(4)
    out[:3, :3] = rz @ rx @ np.diag([-0.3, 0.3, 0.5])
    out[:3, 3] = [4.0, -3.0, 1.5]
    return out


def world_of(affine, shape):
    ijk = np.indices(shape).reshape(3, -1)
    return affine[:3, :3] @ ijk + affine[:3, 3:4]


# -- space ---------------------------------------------------------------------

def test_voxel_size_and_region_centers():
    A = oblique_flipped()
    np.testing.assert_allclose(space.voxel_size(A), [0.3, 0.3, 0.5])
    labels = np.zeros((8, 8, 8), int)
    labels[1:3, 2:4, 3:5] = 2
    expected = A[:3, :3] @ [1.5, 2.5, 3.5] + A[:3, 3]
    np.testing.assert_allclose(space.region_centers(labels, A)[2], expected)
    named = space.region_centers(labels, A, {2: "S1", 3: "absent"})
    assert list(named) == ["S1"]


def test_motion_matrices_find_a_known_world_transform():
    A, shape = oblique_flipped(), (32, 34, 20)
    points = world_of(A, shape)
    center = A[:3, :3] @ ((np.array(shape) - 1) / 2.0) + A[:3, 3]
    world = resample.compose((0.15, -0.1, 0.08), (2.0, -1.5, 2.5), center=center + [0.5, 0.3, -0.2])

    def image(at):
        out = np.zeros(at.shape[1])
        for offset, width, height in (((0, 0, 0), 2.2, 500.0), ((1.6, 0.5, 0.3), 0.8, 700.0),
                                      ((-0.8, -1.5, -0.6), 0.9, 400.0), ((-0.3, 1.2, 1.2), 0.7, 600.0)):
            d = at - (center + offset)[:, None]
            out += height * np.exp(-0.5 * (d ** 2).sum(axis=0) / width ** 2)
        return out.reshape(shape)

    back = np.linalg.inv(world)
    series = np.stack([image(points), image(back[:3, :3] @ points + back[:3, 3:4])], axis=3)
    _, params = motion.realign(series, voxel_size=space.voxel_size(A), reference=0)
    found = space.motion_matrices(params, A, shape)
    assert found.shape == (2, 4, 4)
    np.testing.assert_allclose(found[0], np.eye(4), atol=1e-3)
    near = center[:, None] + np.array([[1.5, 0, 0, -1.5], [0, 1.5, 0, 0], [0, 0, 1.5, -1.0]])
    error = (found[1] - world)[:3, :3] @ near + (found[1] - world)[:3, 3:4]
    assert np.abs(error).max() < 0.03


# -- volumes left out ----------------------------------------------------------

def test_quality_motion_gives_the_left_out_volumes():
    n = 20
    transforms = np.tile(np.eye(4), (n, 1, 1))
    transforms[8:, 0, 3] = 1.0
    items = common.motion(np.zeros((n, 6)), transforms=transforms, affine=np.eye(4),
                          mask=np.ones((3, 3, 3), bool), dvars_marked=[15])
    value = {item.key: item for item in items}["motion_fd"].value
    assert np.flatnonzero(value["left_out"]).tolist() == [7, 8, 9, 10, 15]
    np.testing.assert_array_equal(value["keep"], ~value["left_out"])
    columns = preprocess.spike_columns(value["keep"])
    assert columns.shape == (n, 5)
    np.testing.assert_array_equal(columns[value["left_out"]], np.eye(5))
    X, names = glm.design_matrix(np.arange(n), [(2.0, 3.0, "a")], confounds=columns)
    assert X.shape[0] == n and len(names) == X.shape[1]


def test_alff_with_keep_fills_as_spectra_does():
    rng = np.random.default_rng(0)
    data = rng.normal(100, 2, (3, 3, 2, 64))
    keep = np.ones(64, bool)
    keep[[5, 6, 30]] = False
    spoiled = data.copy()
    spoiled[..., ~keep] = 1e6
    filled, ok = preprocess.fill_left_out(data.reshape(-1, 64).T, keep)
    filled = filled.T.reshape(data.shape)
    assert ok.all()
    for function in (metrics.alff, metrics.falff):
        info = {}
        np.testing.assert_allclose(function(spoiled, 1.0, keep=keep, info=info),
                                   function(filled, 1.0))
        assert info["interpolated_share"] == pytest.approx(3 / 64)
        np.testing.assert_array_equal(function(data, 1.0, keep=None), function(data, 1.0))
    power = rest.spectra(data.reshape(-1, 64).T, 1.0, keep).power
    np.testing.assert_allclose(power, rest.spectra(filled.reshape(-1, 64).T, 1.0).power)


# -- GLM, timing ----------------------------------------------------------------

def test_percent_effect_and_reference_time():
    x = np.r_[np.zeros(10), np.ones(10)]
    X = np.column_stack([x, np.ones(20)])
    Y = np.column_stack([100 + 2 * x, -100 + 2 * x, np.zeros(20)])
    for ar1 in (False, True):
        out = glm.percent_effect(glm.fit_glm(Y, X, ar1=ar1), [1, 0])
        assert out["effect"][0] == pytest.approx(200 / 101)
        assert np.isnan(out["effect"][1:]).all() and "percent" in out["unit"]
    np.testing.assert_allclose(timing.time_axis(5, 2.0, 2, reference=1.0), [1, 3, 5])
    np.testing.assert_allclose(timing.time_axis(5, 2.0, 2), [0, 2, 4])


def test_together_columns_are_fitted_and_not_removed():
    rng = np.random.default_rng(0)
    model = np.r_[np.zeros(20), np.ones(20)]
    nuisance = model + rng.normal(0, 0.5, 40)
    data = (100 + 3 * model + 2 * nuisance).reshape(1, 1, 1, 40)
    out = preprocess.regress_nuisance(data, nuisance, together=model)[0, 0, 0]
    np.testing.assert_allclose(out - out.mean(), 3 * (model - model.mean()), atol=1e-8)
    assert out.mean() == pytest.approx(data.mean())
    alone = preprocess.regress_nuisance(data, nuisance)
    np.testing.assert_array_equal(alone, preprocess.regress_nuisance(data, nuisance, together=None))
    assert not np.allclose(alone[0, 0, 0], out)


def test_activation_map_keeps_its_threshold():
    item = task.activation_map(np.zeros((2, 2, 2)), 3.29, p=0.001, correction="cluster",
                               min_cluster=5)
    value = json.loads(json.dumps(item.record()))["value"]
    assert (value["threshold"], value["p"], value["min_cluster_voxels"]) == (3.29, 0.001, 5)


# -- signal explained by motion -------------------------------------------------

def test_motion_explained():
    rng = np.random.default_rng(0)
    n = 400
    params = rng.normal(0, 1, (n, 6)) * [0.002, 0.002, 0.002, 1e-4, 1e-4, 1e-4]
    series = np.column_stack([params[:, 0], rng.normal(0, 1, n)]) + np.linspace(0, 1, n)[:, None] * [0, 5]
    keep = np.ones(n, bool)
    keep[10:14] = False
    series[~keep] = np.nan
    item = common.motion_explained(series, params, keep, names=["moving", "noise"])
    moving, noise = item.value["regions"]
    assert moving["share"] > 0.99 and noise["share"] < 0.06
    assert noise["chance"] == pytest.approx(6 / (keep.sum() - 2), rel=0.5)
    np.testing.assert_allclose(item.value["translation_sd_um"],
                               1000 * params[keep, :3].std(axis=0))
    np.testing.assert_allclose(item.value["rotation_sd_mdeg"],
                               1000 * np.degrees(params[keep, 3:].std(axis=0)))
    assert item.level is None or item.level == "none"
    assert "not graded until measured" in item.reason
    assert item.value["whole_brain"] is None
    json.dumps(item.record(), allow_nan=False)
    whole = common.motion_explained(series, params, keep, names=["moving", "noise"],
                                    whole_brain=series[:, 0]).value
    assert whole["whole_brain"] == {key: moving[key] for key in ("share", "chance")}
    assert whole["regions"] == item.value["regions"]
    with pytest.raises(ValueError, match="one value per volume"):
        common.motion_explained(series, params, keep, whole_brain=series[1:, 0])


# -- ReHo ------------------------------------------------------------------------

def test_reho_map_is_smoothed_after_reho():
    data = np.random.default_rng(0).normal(size=(8, 8, 6, 40))
    mask = np.zeros((8, 8, 6), bool)
    mask[1:7, 1:7, 1:5] = True
    plain, record = metrics.reho_map(data, mask, source="unsmoothed")
    np.testing.assert_array_equal(plain, metrics.reho(data, mask))
    assert record["series"] == "unsmoothed" and record["smoothed"] == "none"
    assert record["neighbors"] == 27
    soft, record = metrics.reho_map(data, mask, source="unsmoothed", fwhm_mm=1.0,
                                    voxel_size=(0.5, 0.5, 0.5))
    assert record["smoothing_fwhm_mm"] == 1.0 and record["smoothed"] == "map"
    assert soft[mask].std() < plain[mask].std() and not soft[~mask].any()
    assert soft[mask].mean() == pytest.approx(plain[mask].mean(), rel=0.05)


# -- scan to anatomy, clusters ----------------------------------------------------

def test_labels_reach_a_moved_scan():
    atlas = np.zeros((30, 30, 16), np.int16)
    atlas[8:14, 8:14, 5:11] = 1
    atlas[16:23, 15:22, 5:11] = 2
    atlas_affine = np.diag([0.25, 0.25, 0.5, 1.0])
    scan_affine = atlas_affine.copy()
    moved = resample.compose((0.9, -0.6, 0.5), (0, 0, 12.0), center=(3.75, 3.75, 4.0))
    # what each scan voxel shows: the anatomy at the place the known motion says
    at = moved @ scan_affine
    ijk = np.indices(atlas.shape).reshape(3, -1)
    anatomy = np.linalg.inv(atlas_affine) @ at
    index = np.floor(anatomy[:3, :3] @ ijk + anatomy[:3, 3:4] + 0.5).astype(int)
    inside = ((index >= 0) & (index < np.array(atlas.shape)[:, None])).all(axis=0)
    truth = np.zeros(atlas.size, np.int16)
    truth[inside] = atlas[tuple(index[:, inside])]
    truth = truth.reshape(atlas.shape)
    found = resample.labels_on_scan(atlas, atlas_affine, atlas.shape, scan_affine,
                                    scan_to_anatomy=moved)
    assert (found.labels == truth).mean() > 0.999
    without = resample.labels_on_scan(atlas, atlas_affine, atlas.shape, scan_affine)
    np.testing.assert_array_equal(without.labels, atlas)
    assert ((without.labels != truth) & (truth > 0)).sum() > 0.3 * (truth > 0).sum()
    shift = resample.compose((0.5, 0, 0))
    np.testing.assert_allclose(resample.chain(shift, scan_to_anatomy=moved),
                               np.linalg.inv(moved) @ shift)


def test_cluster_regions():
    labels = np.zeros((5, 5, 5), int)
    labels[0, 0, :4] = 1
    labels[3, 3, 3] = 2
    stat = np.zeros(labels.shape)
    stat[0, 0, :4] = [3, 4, -9, 5]
    atlas = np.zeros(labels.shape, int)
    atlas[0, 0, :2] = 7
    atlas[0, 0, 2] = 8
    first, second = clusters.cluster_regions(labels, stat, atlas, {7: "S1", 8: "M1"})
    assert (first["peak_region_name"], first["peak"], first["peak_ijk"]) == ("M1", -9, (0, 0, 2))
    assert [(s["name"], s["share"]) for s in first["shares"]] == [
        ("S1", 0.5), ("no region", 0.25), ("M1", 0.25)]
    assert second["peak_region_name"] == "no region" and second["shares"][0]["share"] == 1.0


# -- output -----------------------------------------------------------------------

def test_session_file_with_names(tmp_path):
    old = {"version": 1, "scans": [{"scan_id": 3, "reco_id": 1, "mode": "rest", "ticked": True,
                                    "extra": 1}]}
    (tmp_path / "session.json").write_text(json.dumps(old))
    assert output.read_session(tmp_path) == old
    nifti = {"name": "sub.nii.gz", "mode": "task", "ticked": False}
    output.write_session(tmp_path, {"version": 1, "scans": [dict(old["scans"][0]), nifti]})
    assert output.read_session(tmp_path)["scans"] == [old["scans"][0], nifti]
    for scans in ([dict(nifti, scan_id=1, reco_id=1)], [dict(nifti, name="3")],
                  [nifti, dict(nifti, name="sub")], [old["scans"][0], old["scans"][0]]):
        with pytest.raises(output.SessionError):
            output.write_session(tmp_path, {"version": 1, "scans": scans})


def test_session_file_read_with_one_scan_twice(tmp_path):
    path = tmp_path / "session.json"
    numbered = {"scan_id": 3, "reco_id": 1, "mode": "rest", "ticked": True}
    named = {"name": "sub.nii.gz", "mode": "task", "ticked": False}
    for scans in ([numbered, dict(numbered, ticked=False)], [named, dict(named, name="sub")]):
        path.write_text(json.dumps({"version": 1, "scans": scans}))
        with pytest.raises(output.SessionError, match="two entries of one scan"):
            output.read_session(tmp_path)


def save_maps(root, steps, run=1):
    """One save of a rest scan; ``steps`` maps step names to (names and contents, settings)."""
    who, entities = output.labels("01"), output.Entities("rest", run)
    base = output.stem(who, entities)
    given = {step: {"files": {f"{base}_{name}": value for name, value in files.items()},
                    "settings": settings}
             for step, (files, settings) in steps.items()}
    path = output.save_scan(root, who, entities, given,
                            {"scan_id": run, "reco_id": 1, "mode": "rest"}, ["ran"])
    return path, base


def test_one_analysis_is_saved_without_the_others_changing(tmp_path):
    image = lambda value: (np.full((2, 2, 2), value, float), np.eye(4), {})
    root = tmp_path / "out"

    def steps(reho):
        return {"2_preprocess": ({"alff.nii.gz": image(1)}, {"of": "alff"}),
                "4_maps": ({"reho.nii.gz": image(reho)}, {"of": "reho %d" % reho})}

    path, base = save_maps(root, steps(2))
    func = path.parent
    before = {p.name: p.read_bytes() for p in func.iterdir()}
    with pytest.raises(output.RefusedError, match="choose another folder"):
        save_maps(root, steps(3))
    other, _ = save_maps(tmp_path / "reho3", steps(3))
    assert {p.name: p.read_bytes() for p in func.iterdir()} == before
    assert nib.load(str(func / f"{base}_reho.nii.gz")).get_fdata().max() == 2
    assert nib.load(str(other.parent / f"{base}_reho.nii.gz")).get_fdata().max() == 3
    assert nib.load(str(other.parent / f"{base}_alff.nii.gz")).get_fdata().max() == 1
    record = json.loads(other.read_text())
    assert record["steps"]["2_preprocess"]["settings"] == {"of": "alff"}
    assert record["steps"]["4_maps"]["settings"] == {"of": "reho 3"}
    assert f"{base}_alff.nii.gz" in record["files"]
    # one step cannot write over the file of another
    with pytest.raises(output.OutputError, match="two steps"):
        save_maps(tmp_path / "twice", {"2_preprocess": ({"alff.nii.gz": image(4)}, {}),
                                      "4_maps": ({"alff.nii.gz": image(5)}, {})})


def test_a_fourth_axis_that_is_not_time_has_no_tr(tmp_path):
    array = np.zeros((2, 2, 2, 3))
    files = {"c.nii.gz": (array, np.eye(4), {"fourth_axis": "component"})}
    path, base = save_maps(tmp_path, {"4_maps": (files, {"tr_s": 2.0})})
    header = nib.load(str(path.parent / f"{base}_c.nii.gz")).header
    assert header.get_xyzt_units() == ("mm", "unknown")
    side = json.loads((path.parent / f"{base}_c.json").read_text())
    assert "RepetitionTime" not in side and side["fourth_axis"] == "component"
    with pytest.raises(output.OutputError):
        save_maps(tmp_path, {"4_maps": ({"c.nii.gz": (array, np.eye(4), {})}, {})}, run=2)
