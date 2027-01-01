"""Atlas registration on synthetic volumes.

The workflow is tested with an in-process centroid engine that recovers a known shift exactly, so
Dice, label warping and the grid handling are checked without any external tool. A real ANTs truth
test runs only when ``antsRegistration`` is found.
"""
import argparse
import json

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import atlas, cli, outputs, registration as reg
from brkraw_fmri.registration import Engine, EngineInfo, EngineUnavailable, RegistrationResult

SHAPE = (32, 30, 24)
SHIFT = (3, -2, 1)  # template index = subject index + SHIFT
AFF = np.array([[1.0, 0, 0, -16.0], [0, 1.0, 0, -15.0], [0, 0, 1.0, -12.0], [0, 0, 0, 1.0]])


def _ellipsoid(shape, centre, radii):
    ax = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return sum(((a - c) / r) ** 2 for a, c, r in zip(ax, centre, radii)) <= 1.0


def _img(arr, aff=AFF, dtype=np.float32):
    return nib.Nifti1Image(np.asarray(arr).astype(dtype), aff)


@pytest.fixture
def vols():
    mask = _ellipsoid(SHAPE, (15, 14, 11), (9, 7, 5))
    mask |= _ellipsoid(SHAPE, (24, 14, 11), (3, 3, 3))  # lopsided so the centroid is informative
    rng = np.random.default_rng(1)
    anat = mask * (100 + 20 * rng.random(SHAPE))
    tmask = np.roll(mask, SHIFT, axis=(0, 1, 2))
    timg = np.roll(anat, SHIFT, axis=(0, 1, 2))
    lab = np.zeros(SHAPE, dtype=np.int32)
    ii = np.arange(SHAPE[0])[:, None, None] + 0 * tmask
    lab[tmask & (ii < 18 + SHIFT[0])] = 1
    lab[tmask & (ii >= 18 + SHIFT[0])] = 2
    return {"anat": _img(anat), "mask": _img(mask, dtype=np.uint8), "tmpl": _img(timg),
            "tmask": _img(tmask, dtype=np.uint8), "labels": _img(lab, dtype=np.int32), "lab": lab,
            "maskarr": mask, "tmaskarr": tmask}


class CentroidEngine(Engine):
    """Test engine: translation from mask centroids (exact for a shifted copy); nearest/linear resampling."""

    def __init__(self, caps=("rigid", "affine", "syn")):
        super().__init__(EngineInfo("fake", "/fake", "1.0", tuple(caps)), {"requested": "fake", "reason": "test"})
        self.calls = []

    @staticmethod
    def _centroid(img):
        arr = np.asarray(img.dataobj) > 0
        idx = np.argwhere(arr).mean(axis=0)
        return img.affine @ np.append(idx, 1.0)

    def register(self, fixed, moving, *, kind="rigid", fixed_mask=None, moving_mask=None, init=None,
                 params=None, outdir=None, prefix="reg_"):
        self._check_kind(kind)
        self.calls.append({"kind": kind, "prefix": prefix, "init": init, "masks": fixed_mask is not None,
                           "params": dict(params or {})})
        t = self._centroid(moving) - self._centroid(fixed)
        W = np.eye(4)
        W[:3, 3] = t[:3]
        path = reg.write_itk_transform(str(outdir) + "/%s0GenericAffine.txt" % prefix, W)
        out = [path]
        if kind == "syn":
            warp = str(outdir) + "/%s1Warp.nii.gz" % prefix
            open(warp, "wb").close()
            out = [warp] + out
        cmd = ["fake", kind, prefix]
        self.commands.append(cmd)
        return RegistrationResult(out, self.info, [cmd])

    def apply(self, image, reference, transforms, *, interp="linear", invert=False):
        img, ref = atlas._load(image), atlas._load(reference)
        W = reg.read_itk_transform([t for t in transforms if not str(t).endswith(".nii.gz")][-1])
        ijk = np.argwhere(np.ones(ref.shape[:3], dtype=bool))
        world = (ref.affine @ np.vstack([ijk.T, np.ones(len(ijk))]))
        src = np.linalg.inv(img.affine) @ (W @ world)
        idx = np.rint(src[:3]).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(img.shape[:3])[:, None]), axis=0)
        arr = np.asarray(img.dataobj)
        out = np.zeros(ref.shape[:3], dtype=arr.dtype)
        out[tuple(ijk[ok].T)] = arr[tuple(idx[:, ok])]
        return nib.Nifti1Image(out, ref.affine)


def _run(vols, tmp_path, engine, **kw):
    return atlas.register_to_atlas(vols["anat"], vols["mask"], vols["tmpl"], vols["tmask"],
                                   labels=vols["labels"], engine=engine, outdir=tmp_path / "reg", **kw)


# ------------------------------------------------------------------ pure numpy pieces

def test_dice_values():
    a = np.zeros((4, 4, 4), bool)
    a[:2] = True
    assert atlas.dice(a, a) == 1.0
    assert atlas.dice(a, ~a) == 0.0
    b = a.copy()
    b[1] = False
    assert atlas.dice(a, b) == pytest.approx(2 * 16 / (32 + 16))
    assert np.isnan(atlas.dice(~a & a, ~a & a))
    with pytest.raises(atlas.AtlasError):
        atlas.dice(a, a[:3])


# ------------------------------------------------------------------ workflow with the in-process engine

def test_two_stage_recovers_known_shift_and_warps_labels(vols, tmp_path):
    eng = CentroidEngine()
    rec = _run(vols, tmp_path, eng)
    out = tmp_path / "reg"
    assert rec["partial"] is False and rec["warnings"] == []
    assert rec["qc"]["dice_mask"] == pytest.approx(1.0)
    assert rec["qc"]["missed_components"] in ([], None)
    assert [s["name"] for s in rec["stages"]] == ["A", "B"]
    # stage B starts from the stage A transform and uses the mask term
    assert [c["kind"] for c in eng.calls] == ["affine", "syn"]
    assert eng.calls[1]["init"] == str(out / "A_0GenericAffine.txt") and eng.calls[1]["masks"]
    assert eng.calls[0]["prefix"] == "A_" and eng.calls[1]["prefix"] == "B_"
    # the stored transform is the known shift (mm == voxels here), in ITK files
    W = reg.read_itk_transform(out / "A_0GenericAffine.txt")
    assert np.allclose(W[:3, 3], SHIFT, atol=1e-6)
    # labels returned to the subject grid equal the template labels moved back by the shift
    lab = np.asarray(nib.load(str(out / "labels_anat.nii.gz")).dataobj)
    expect = np.roll(vols["lab"], tuple(-s for s in SHIFT), axis=(0, 1, 2))
    assert np.array_equal(lab, expect)
    assert set(np.unique(lab)) == {0, 1, 2}
    wm = np.asarray(nib.load(str(out / "warped_mask_anat.nii.gz")).dataobj) > 0
    assert np.array_equal(wm, vols["maskarr"])
    # records
    qcj = json.loads((out / "qc.json").read_text())
    assert qcj["qc"]["dice_mask"] == pytest.approx(1.0)
    assert qcj["engine"]["name"] == "fake" and qcj["commands"] == [["fake", "affine", "A_"], ["fake", "syn", "B_"]]
    side = json.loads((out / "labels_anat.json").read_text())
    assert side["Registration"]["Partial"] is False


def test_labels_on_functional_grid(vols, tmp_path):
    faff = np.diag([2.0, 2.0, 2.0, 1.0])
    faff[:3, 3] = AFF[:3, 3]
    func = nib.Nifti1Image(np.zeros((16, 15, 12, 5), dtype=np.float32), faff)
    rec = _run(vols, tmp_path, CentroidEngine(), functional=func)
    lf = nib.load(str(tmp_path / "reg" / "labels_func.nii.gz"))
    assert lf.shape == (16, 15, 12) and np.allclose(lf.affine, faff)
    arr = np.asarray(lf.dataobj)
    assert set(np.unique(arr)) == {0, 1, 2} and rec["outputs"]["labels_func"] == "labels_func.nii.gz"
    # coarse labels agree with the anatomical labels at the voxel centres they cover
    anat = np.asarray(nib.load(str(tmp_path / "reg" / "labels_anat.nii.gz")).dataobj)
    assert np.array_equal(arr, anat[::2, ::2, ::2])


def test_no_syn_engine_gives_partial_with_message(vols, tmp_path):
    eng = CentroidEngine(caps=("rigid", "affine"))
    rec = _run(vols, tmp_path, eng)
    assert rec["partial"] is True
    assert any("stage B skipped" in w and "affine only" in w for w in rec["warnings"])
    assert [s["name"] for s in rec["stages"]] == ["A"]
    assert rec["qc"]["dice_mask"] == pytest.approx(1.0)
    assert (tmp_path / "reg" / "labels_anat.nii.gz").exists()


def test_stages_a_only_is_partial(vols, tmp_path):
    rec = _run(vols, tmp_path, CentroidEngine(), stages=("A",))
    assert rec["partial"] is True and [s["name"] for s in rec["stages"]] == ["A"]


def test_apply_to_atlas_labels_nearest_integer(vols, tmp_path):
    _run(vols, tmp_path, CentroidEngine())
    out = tmp_path / "reg"
    rec = json.loads((out / "qc.json").read_text())
    res = atlas.apply_to_atlas(vols["labels"], vols["anat"], [str(out / t) for t in rec["transforms"]],
                               labels=True, engine=CentroidEngine())
    assert np.asarray(res.dataobj).dtype == np.int32
    assert np.array_equal(np.asarray(res.dataobj), np.asarray(nib.load(str(out / "labels_anat.nii.gz")).dataobj))


def test_qc_recompute(vols, tmp_path):
    out = tmp_path / "reg"
    atlas.register_to_atlas(vols["anat"], vols["mask"], vols["tmpl"], vols["tmask"], engine=CentroidEngine(),
                            outdir=out)
    # qc needs the subject mask path: written with real files
    nib.save(vols["mask"], str(tmp_path / "m.nii.gz"))
    rec = json.loads((out / "qc.json").read_text())
    rec["inputs"]["mask"] = str(tmp_path / "m.nii.gz")
    (out / "qc.json").write_text(json.dumps(rec))
    wm = np.asarray(nib.load(str(out / "warped_mask_anat.nii.gz")).dataobj).copy()
    wm[wm > 0] = 0  # destroy the overlap
    nib.save(_img(wm, dtype=np.uint8), str(out / "warped_mask_anat.nii.gz"))
    assert atlas.qc(out)["qc"]["dice_mask"] == 0.0


# ------------------------------------------------------------------ refusals

def test_numpy_engine_is_refused_for_stage_a(vols, tmp_path):
    with pytest.raises(EngineUnavailable) as e:
        _run(vols, tmp_path, "numpy")
    assert "affine" in str(e.value) and "numpy" in str(e.value)


def test_no_engine_stops_with_message(vols, tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    reg.clear_detection_cache()
    try:
        with pytest.raises(EngineUnavailable) as e:
            _run(vols, tmp_path, "auto")
        assert "no engine available" in str(e.value)
    finally:
        reg.clear_detection_cache()


def test_labels_must_be_in_template_space(vols, tmp_path):
    bad = nib.Nifti1Image(np.zeros((10, 10, 10), dtype=np.int32), AFF)
    with pytest.raises(atlas.AtlasError, match="template space"):
        atlas.register_to_atlas(vols["anat"], vols["mask"], vols["tmpl"], vols["tmask"], labels=bad,
                                engine=CentroidEngine(), outdir=tmp_path / "o")


def test_empty_mask_and_grid_mismatch(vols, tmp_path):
    empty = _img(np.zeros(SHAPE), dtype=np.uint8)
    with pytest.raises(atlas.AtlasError, match="empty"):
        atlas.register_to_atlas(vols["anat"], empty, vols["tmpl"], vols["tmask"], engine=CentroidEngine(),
                                outdir=tmp_path / "o")
    other = _img(vols["maskarr"], aff=np.diag([2.0, 2.0, 2.0, 1.0]), dtype=np.uint8)
    with pytest.raises(atlas.AtlasError, match="different grids"):
        atlas.register_to_atlas(vols["anat"], other, vols["tmpl"], vols["tmask"], engine=CentroidEngine(),
                                outdir=tmp_path / "o")


# ------------------------------------------------------------------ CLI

def _cli(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    cli.register(sub)
    args = parser.parse_args(argv)
    return args.func(args)


@pytest.fixture
def files(vols, tmp_path, monkeypatch):
    fake = CentroidEngine()

    def select(name="auto", need="rigid", config=None):
        if need not in fake.info.capabilities:
            raise EngineUnavailable("no engine for %s" % need)
        return fake

    monkeypatch.setattr(reg, "select_engine", select)
    paths = {}
    for k in ("anat", "mask", "tmpl", "tmask", "labels"):
        paths[k] = str(tmp_path / (k + ".nii.gz"))
        nib.save(vols[k], paths[k])
    return paths


def _atlas_args(p, out, *extra):
    return ["fmri", "atlas", "register", "--anat", p["anat"], "--mask", p["mask"], "--template", p["tmpl"],
            "--template-mask", p["tmask"], "--labels", p["labels"], "--out", str(out)] + list(extra)


def test_cli_register_apply_qc(files, vols, tmp_path, capsys):
    out = tmp_path / "cli"
    assert _cli(_atlas_args(files, out)) == 0
    assert "Dice 1.0000 (complete)" in capsys.readouterr().out
    dst = tmp_path / "again.nii.gz"
    assert _cli(["fmri", "atlas", "apply", "--in", files["labels"], "--ref", files["anat"],
                 "--transforms", str(out), "--labels", "--engine", "auto", "--out", str(dst)]) == 0
    assert np.array_equal(np.asarray(nib.load(str(dst)).dataobj),
                          np.asarray(nib.load(str(out / "labels_anat.nii.gz")).dataobj))
    # qc recompute needs the recorded mask path: the CLI records it
    assert _cli(["fmri", "atlas", "qc", "--out", str(out)]) == 0
    assert "Dice 1.0000" in capsys.readouterr().out


def test_cli_affine_only_exits_2_and_warns(files, tmp_path, capsys):
    rc = _cli(_atlas_args(files, tmp_path / "cli", "--affine-only"))
    cap = capsys.readouterr()
    assert rc == 2 and "partial" in cap.out and "warning:" in cap.err


def test_cli_errors_exit_1(files, tmp_path, capsys):
    assert _cli(["fmri", "atlas", "qc", "--out", str(tmp_path / "none")]) == 1
    assert "error:" in capsys.readouterr().err


# ------------------------------------------------------------------ labels feed the ROI analyses

def test_average_with_labels_writes_per_label_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})
    nt, tr = 40, 2.0
    rng = np.random.default_rng(0)
    data = 100.0 + rng.normal(0, 0.1, size=(6, 6, 4, nt))
    lab = np.zeros((6, 6, 4), dtype=np.int32)
    lab[:3, :, :2] = 1
    lab[3:, :, 2:] = 2
    onsets = [10.0, 30.0, 50.0]
    for o in onsets:
        f = int(o / tr)
        data[:3, :, :2, f:f + 3] += 10.0  # only label 1 responds
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    img = nib.Nifti1Image(data.astype(np.float32), aff)
    img.header.set_zooms((0.5, 0.5, 0.5, tr))
    nib.save(img, str(tmp_path / "bold.nii.gz"))
    nib.save(nib.Nifti1Image(lab, aff), str(tmp_path / "lab.nii.gz"))
    (tmp_path / "ev.tsv").write_text("onset\tduration\ttrial_type\n" + "".join("%g\t4\ttask\n" % o for o in onsets))
    out = tmp_path / "out"
    rc = _cli(["fmri", "average", "--nifti", str(tmp_path / "bold.nii.gz"), "--events", str(tmp_path / "ev.tsv"),
               "--labels", str(tmp_path / "lab.nii.gz"), "--pre", "4", "--post", "10", "-o", str(out) + "/"])
    assert rc == 0
    tsv = next(out.glob("*average*.tsv")).read_text().splitlines()
    cols = tsv[0].split("\t")
    assert cols[:2] == ["condition", "label"]
    rows = [dict(zip(cols, r.split("\t"))) for r in tsv[1:]]
    assert {r["label"] for r in rows} == {"1", "2"}
    peak = {lb: max(float(r["mean"]) for r in rows if r["label"] == lb) for lb in ("1", "2")}
    assert peak["1"] - peak["2"] > 8.0


# ------------------------------------------------------------------ real ANTs (skips when absent)

def test_real_ants_stage_a_recovers_shifted_mask(vols, tmp_path):
    reg.clear_detection_cache()
    info = reg.detect_engines()["ants"]
    if not info.available:
        pytest.skip("ants not available: %s" % info.reason)
    rec = atlas.register_to_atlas(vols["anat"], vols["mask"], vols["tmpl"], vols["tmask"], labels=vols["labels"],
                                  engine="ants", stages=("A",), outdir=tmp_path / "ants")
    assert rec["engine"]["name"] == "ants" and rec["partial"] is True
    assert rec["qc"]["dice_mask"] > 0.9
    assert rec["commands"] and rec["commands"][0][0].endswith("antsRegistration")


def _smooth(arr, passes=3):
    out = np.asarray(arr, dtype=float)
    for _ in range(passes):
        for ax in range(3):
            out = (np.roll(out, 1, ax) + 2 * out + np.roll(out, -1, ax)) / 4.0
    return out


def _trilinear(arr, coords):
    """Sample ``arr`` at index ``coords`` (3, ...) with trilinear interpolation; outside is 0."""
    arr = np.asarray(arr, dtype=float)
    lo = np.floor(coords).astype(int)
    frac = coords - lo
    out = np.zeros(coords.shape[1:])
    for corner in np.ndindex(2, 2, 2):
        idx, w = [], np.ones_like(out)
        for ax, c in enumerate(corner):
            w = w * (frac[ax] if c else 1 - frac[ax])
            idx.append(lo[ax] + c)
        ok = np.ones(out.shape, dtype=bool)
        for ax in range(3):
            ok &= (idx[ax] >= 0) & (idx[ax] < arr.shape[ax])
        vals = np.zeros_like(out)
        vals[ok] = arr[tuple(i[ok] for i in idx)]
        out += w * vals
    return out


def _ants_or_skip():
    reg.clear_detection_cache()
    info = reg.detect_engines()["ants"]
    if not info.available:
        pytest.skip("ants not available: %s" % info.reason)


def test_real_ants_two_stage_full_path(tmp_path):
    """Full A+B path with real ANTs on a toy pair (a 32^3 toy cannot show SyN's gain; none is asserted)."""
    _ants_or_skip()
    shape = (32, 32, 32)
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = -16.0
    rng = np.random.default_rng(3)
    tmask = _ellipsoid(shape, (16, 16, 16), (10, 8, 7)) | _ellipsoid(shape, (16, 16, 24), (4, 4, 4))
    texture = _smooth(rng.random(shape))
    timg = tmask * (100 + 200 * texture)
    lab = np.zeros(shape, dtype=np.int32)
    xx = np.arange(shape[0])[:, None, None] + 0 * lab
    lab[tmask & (xx < 16)] = 1
    lab[tmask & (xx >= 16)] = 2

    # subject voxel s samples the template at t = A s + b + d(s): known affine + smooth bump deformation
    grid = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    A = np.array([[1.05, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 1.0]])
    b = np.array([2.0, -1.5, 1.0])
    bc = (16.0, 18.0, 26.0)  # on the boundary of the small second ellipsoid: changes its SHAPE locally
    bump = np.exp(-(((grid[0] - bc[0]) ** 2 + (grid[1] - bc[1]) ** 2 + (grid[2] - bc[2]) ** 2) / (2 * 3.0 ** 2)))
    disp = [0.0 * bump, -5.0 * bump, 3.0 * bump]
    coords = np.stack([sum(A[i, j] * grid[j] for j in range(3)) + b[i] + disp[i] for i in range(3)])
    smask = _trilinear(tmask, coords) > 0.5
    simg = _trilinear(timg, coords)
    assert smask.sum() > 500

    args = (_img(simg, aff), _img(smask, aff, np.uint8), _img(timg, aff), _img(tmask, aff, np.uint8))
    faff = np.diag([2.0, 2.0, 2.0, 1.0])
    faff[:3, 3] = -16.0
    func = nib.Nifti1Image(np.zeros((16, 16, 16, 3), dtype=np.float32), faff)
    rec_a = atlas.register_to_atlas(*args, labels=_img(lab, aff, np.int32), engine="ants",
                                    stages=("A",), outdir=tmp_path / "a")
    rec_b = atlas.register_to_atlas(*args, labels=_img(lab, aff, np.int32), engine="ants", functional=func,
                                    stages=("A", "B"), outdir=tmp_path / "b")
    assert rec_a["partial"] is True
    assert rec_b["partial"] is False
    assert (tmp_path / "b" / "B_1Warp.nii.gz").exists() and (tmp_path / "b" / "B_0GenericAffine.mat").exists()
    da, db = rec_a["qc"]["dice_mask"], rec_b["qc"]["dice_mask"]
    region = sum((g - c) ** 2 for g, c in zip(grid, bc)) <= 7.0 ** 2

    def local_dice(d):
        w = np.asarray(nib.load(str(tmp_path / d / "warped_mask_anat.nii.gz")).dataobj) > 0
        s_, w_ = smask & region, w & region
        return 2.0 * (s_ & w_).sum() / max(s_.sum() + w_.sum(), 1)

    la, lb = local_dice("a"), local_dice("b")
    msg = "whole Dice A=%.4f B=%.4f; local Dice A=%.4f B=%.4f" % (da, db, la, lb)
    assert db > 0.95 and db >= da - 0.01, msg

    out = nib.load(str(tmp_path / "b" / "labels_anat.nii.gz"))
    assert out.shape == shape and np.allclose(out.affine, aff)
    vals = set(np.unique(np.asarray(out.dataobj)).tolist())
    assert vals <= {0, 1, 2} and {1, 2} <= vals  # NearestNeighbor keeps label values
    wf = nib.load(str(tmp_path / "b" / "warped_mask_func.nii.gz"))
    assert wf.shape == (16, 16, 16)
    saved = json.loads((tmp_path / "b" / "qc.json").read_text())
    assert saved["partial"] is False and saved["qc"]["dice_mask"] == pytest.approx(db)
    assert "A" in saved["schedule"] and "B" in saved["schedule"]
