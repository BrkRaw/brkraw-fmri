import dataclasses

import numpy as np
import pytest

from brkraw_fmri import data as fdata

AFFINE = np.diag([0.2, 0.2, 0.5, 1.0])


def make(n=6, **kw):
    values = np.arange(2 * 2 * 1 * n, dtype=float).reshape(2, 2, 1, n) + 1
    kw.setdefault("tr", 1.0)
    return fdata.from_arrays(values, AFFINE, **kw)


def test_from_arrays_copies_and_cannot_be_written():
    values = np.ones((2, 2, 1, 3))
    events = [{"onset": 1.0, "trial_type": "a"}]
    w = fdata.from_arrays(values, AFFINE, [0.0, 1.0, 2.0], events=events, settings={"a": [1]})
    values[:] = 0
    events[0]["onset"] = 9
    assert w.data.min() == 1 and w.events[0]["onset"] == 1.0
    for arr in (w.data, w.affine, w.time, w.kept):
        with pytest.raises(ValueError):
            arr.flat[0] = 0
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.unit = "z"
    with pytest.raises(TypeError):
        w.settings["a"] = 2
    with pytest.raises(TypeError):
        w.events[0]["onset"] = 3


@pytest.mark.parametrize("change, words", [
    (dict(data=np.ones((2, 2, 2))), "4D"),
    (dict(affine=np.zeros((4, 4))), "inverted"),
    (dict(affine=np.full((4, 4), np.nan)), "finite"),
    (dict(time=[0.0, 1.0]), "each of the 3"),
    (dict(time=[0.0, 2.0, 1.0]), "increasing"),
    (dict(time=None), "TR"),
    (dict(kept=[True, False]), "kept"),
    (dict(source="cooked"), "unknown source"),
    (dict(source="averaged"), "source series"),
])
def test_from_arrays_says_what_does_not_fit(change, words):
    args = dict(data=np.ones((2, 2, 1, 3)), affine=AFFINE, time=[0.0, 1.0, 2.0])
    args.update(change)
    with pytest.raises(ValueError, match=words):
        fdata.from_arrays(**args)


def test_curve_leaves_out_nan_voxels_and_left_out_volumes():
    values = np.ones((2, 2, 1, 4))
    values[0, 0] = 5
    values[1, 1] = np.nan
    w = fdata.from_arrays(values, AFFINE, tr=1.0, kept=[True, True, False, True])
    mask = np.zeros((2, 2, 1), bool)
    mask[0, 0] = mask[1, 1] = True
    np.testing.assert_array_equal(w.curve(mask), [5, 5, np.nan, 5])
    labels = mask.astype(int) * 7
    np.testing.assert_array_equal(w.curve(labels, label=7), [5, 5, np.nan, 5])
    with pytest.raises(ValueError, match="which label"):
        w.curve(labels)
    with pytest.raises(ValueError, match="NaN"):
        w.curve(np.isnan(values[..., 0]))
    with pytest.raises(ValueError, match="another grid"):
        w.curve(np.ones((3, 2, 1), bool))
    with pytest.raises(ValueError, match="affine"):
        w.curve(mask, affine=np.eye(4))


def test_average_keeps_source_settings_and_is_not_averaged_again():
    events = [{"onset": 2.0, "duration": 1.0}, {"onset": 6.0, "duration": 1.0}]
    w = make(n=10, events=events, settings={"smooth": 0.5})
    a = w.average(1.0, 2.0)
    assert a.source == "averaged" and a.unit == "% change"
    assert a.source_settings["smooth"] == 0.5
    np.testing.assert_allclose(a.time, [-1, 0, 1, 2])
    assert a.events[0]["onset"] == 0 and a.data.shape == (2, 2, 1, 4)
    with pytest.raises(ValueError, match="average"):
        a.average(1.0, 1.0)


def test_identity_of_nifti_is_its_content(tmp_path):
    one, two, other = tmp_path / "a.nii", tmp_path / "b.nii", tmp_path / "x" / "a.nii"
    other.parent.mkdir()
    one.write_bytes(b"0" * (3 << 20))
    two.write_bytes(one.read_bytes())
    other.write_bytes(b"1" * (3 << 20))
    assert fdata.identity(one) == fdata.identity(two)
    assert fdata.identity(one).key != fdata.identity(other).key


def test_identity_of_bruker_scan():
    scan = {"dataset_path": "/d/s", "scan_id": 3, "reco_id": 1, "visu_uid": "1.2"}
    assert fdata.identity(scan) == fdata.identity(dict(scan))
    assert fdata.identity(scan).key != fdata.identity(dict(scan, reco_id=2)).key
    with pytest.raises(ValueError, match="scan_id"):
        fdata.identity({"dataset_path": "/d/s", "reco_id": 1, "visu_uid": "1.2"})


@pytest.mark.parametrize("uid", [{}, {"visu_uid": ""}, {"visu_uid": None}])
def test_identity_without_visu_uid_is_refused(uid):
    with pytest.raises(ValueError, match="visu_uid is missing"):
        fdata.identity(dict({"dataset_path": "/d/s", "scan_id": 3, "reco_id": 1}, **uid))
    with pytest.raises(ValueError, match="visu_uid is missing"):
        fdata.Identity("bruker", dataset_path="/d/s", scan_id=3, reco_id=1)


def test_identity_by_visu_hash():
    base = {"dataset_path": "/d/s", "scan_id": 3, "reco_id": 1}
    found = fdata.identity(dict(base, visu_hash="AB" * 32))
    assert found.record()["visu_hash"] == "ab" * 32 and "visu_uid" not in found.record()
    assert found.visu_uid == ""
    assert found.key != fdata.identity(dict(base, visu_uid="ab" * 32)).key
    with pytest.raises(ValueError, match="not both"):
        fdata.identity(dict(base, visu_uid="1.2", visu_hash="ab" * 32))
    with pytest.raises(ValueError, match="64 hex"):
        fdata.identity(dict(base, visu_hash="1.2"))


@pytest.mark.parametrize("hdr, img", [(".hdr", ".img"), (".hdr.gz", ".img.gz"), (".HDR", ".IMG")])
def test_identity_of_nifti_pair(tmp_path, hdr, img):
    head, image = tmp_path / ("a" + hdr), tmp_path / ("a" + img)
    head.write_bytes(b"header")
    image.write_bytes(b"0" * (3 << 20))
    first = fdata.identity(head)
    assert first == fdata.identity(image)
    (tmp_path / ("b" + hdr)).write_bytes(head.read_bytes())
    (tmp_path / ("b" + img)).write_bytes(image.read_bytes())
    assert fdata.identity(tmp_path / ("b" + img)) == first

    image.write_bytes(b"1" * (3 << 20))
    changed_image = fdata.identity(head)
    assert changed_image != first and fdata.identity(image) == changed_image
    head.write_bytes(b"other header")
    changed_header = fdata.identity(image)
    assert changed_header != changed_image and fdata.identity(head) == changed_header

    for gone in (image, head):
        content = gone.read_bytes()
        gone.unlink()
        for named in (head, image):
            with pytest.raises(ValueError, match="missing: .*" + gone.name.replace(".", "[.]")):
                fdata.identity(named)
        gone.write_bytes(content)


def test_identity_refuses_other_files(tmp_path):
    other = tmp_path / "a.mgz"
    other.write_bytes(b"0")
    with pytest.raises(ValueError, match="not a NIfTI"):
        fdata.identity(other)
