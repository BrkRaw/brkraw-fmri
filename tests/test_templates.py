"""Templates from the brkraw-tmpl library; every library here is made by the test from small images."""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from test_atlas import CentroidEngine

import brkraw_fmri
from brkraw_fmri import atlas, templates

SIZE = 16
SHIFT = (2, -1, 1)


def _write(path, data, voxel=1.0):
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = [-(n - 1) * voxel / 2 for n in data.shape[:3]]
    image = nib.Nifti1Image(data, affine)
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    nib.save(image, str(path))
    return path


def _volumes(n=SIZE):
    """Template image, mask and atlas on an n^3 grid; the field of view does not depend on n."""
    k = n / SIZE
    mask = np.zeros((n, n, n), np.uint8)
    mask[int(3 * k):int(13 * k), int(4 * k):int(12 * k), int(5 * k):int(11 * k)] = 1
    labels = mask.astype(np.int16)
    labels[int(8 * k):][mask[int(8 * k):] > 0] = 2
    image = (mask * (100 + np.arange(n ** 3).reshape(n, n, n) % 7)).astype(np.float32)
    return image, mask, labels


@pytest.fixture
def originals(tmp_path):
    folder = tmp_path / "originals"
    folder.mkdir()
    image, mask, labels = _volumes()
    table = folder / "labels.json"
    table.write_text('{"1": "cortex", "2": "thalamus"}', encoding="utf-8")
    fine = _volumes(2 * SIZE)
    return {"image": _write(folder / "image.nii.gz", image), "mask": _write(folder / "mask.nii.gz", mask),
            "labels": _write(folder / "labels.nii.gz", labels), "table": table,
            "fine_image": _write(folder / "fine.nii.gz", fine[0], 0.5),
            "fine_mask": _write(folder / "fine_mask.nii.gz", fine[1], 0.5),
            "fine_labels": _write(folder / "fine_labels.nii.gz", fine[2], 0.5)}


@pytest.fixture
def tmpl():
    return pytest.importorskip("brkraw_tmpl")


@pytest.fixture
def library(tmp_path):
    return tmp_path / "library"


def _register(tmpl, originals, library, name="WHS", species="rat", image=None, mask="mask",
              atlases=(("regions", "labels"),), **kw):
    return tmpl.register(
        name, species, image if image is not None else originals["image"],
        mask=None if mask is None else originals[mask],
        atlases=[(a, originals[key], originals["table"]) for a, key in atlases],
        root=library, **kw)


def _snapshot(folder):
    return {str(p): (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns)
            for p in sorted(Path(folder).rglob("*"))}


# ------------------------------------------------------------------ L1: without brkraw-tmpl

def test_without_brkraw_tmpl(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "brkraw_tmpl", None)  # makes the import raise ImportError
    assert templates.available() is False
    choice = templates.Choice("rat", "WHS", "1", None, Path("i"), Path("m"), None, (), {}, None, (), ())
    for call in (lambda: templates.choices(root=tmp_path), lambda: templates.chosen("WHS", root=tmp_path),
                 lambda: templates.record(choice), lambda: templates.from_record({}, root=tmp_path),
                 lambda: templates.sources(choice)):
        with pytest.raises(templates.TemplatesUnavailable, match="brkraw-tmpl has to be installed"):
            call()


def test_import_without_brkraw_tmpl():
    code = ("import sys; sys.modules['brkraw_tmpl'] = None\n"
            "import brkraw_fmri, brkraw_fmri.templates as t\n"
            "assert t.available() is False\n")
    env = dict(os.environ, PYTHONPATH=str(Path(brkraw_fmri.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


# ------------------------------------------------------------------ L2: the list

def test_choices_sorted_with_atlases_mask_and_text(tmpl, originals, library):
    assert templates.available() is True
    assert templates.choices(root=library) == []
    _register(tmpl, originals, library, version="3.0")
    _register(tmpl, originals, library, version="4.0")
    _register(tmpl, originals, library, name="ABA", species="mouse", mask=None, atlases=())
    listed = templates.choices(root=library)
    assert [(e.species, e.name, e.version, e.atlases, e.has_mask) for e in listed] == [
        ("mouse", "ABA", "1", (), False), ("rat", "WHS", "4.0", ("regions",), True)]
    assert listed[1].text == "rat  WHS  4.0" and listed[1].choosable
    assert not listed[0].choosable and not listed[0].has_mask
    assert "no brain mask" in listed[0].problem and "starts from the masks" in listed[0].problem
    assert [e.name for e in templates.choices("Rat", root=library)] == ["WHS"]


def test_unreadable_entry_does_not_hide_the_others(tmpl, originals, library):
    _register(tmpl, originals, library)
    _register(tmpl, originals, library, name="Bad")
    _register(tmpl, originals, library, name="Gone")
    (library / "rat" / "Bad" / "1" / "template.yaml").write_bytes(b"\xff\xfe: [")
    (library / "rat" / "Gone" / "1" / "tpl-Gone_desc-brain_mask.nii.gz").unlink()
    listed = {e.name: e for e in templates.choices(root=library)}
    assert sorted(listed) == ["Bad", "Gone", "WHS"]
    assert listed["WHS"].choosable
    assert not listed["Bad"].choosable and listed["Bad"].problem
    assert not listed["Gone"].choosable and "desc-brain_mask" in listed["Gone"].problem
    for name in ("Bad", "Gone"):
        with pytest.raises(templates.TemplatesError):
            templates.chosen(name, root=library)


@pytest.mark.parametrize("ending", ["_T2w.nii.gz", "_desc-brain_mask.nii.gz", "_dseg.nii.gz", "_dseg.tsv"])
def test_damaged_file_is_listed_with_its_name(tmpl, originals, library, ending):
    _register(tmpl, originals, library)
    _register(tmpl, originals, library, name="Bad")
    (path,) = (library / "rat" / "Bad" / "1").glob("*" + ending)
    path.write_bytes(b"\xff\xfe this is no NIfTI file and no table")
    listed = {e.name: e for e in templates.choices(root=library)}
    assert listed["WHS"].choosable
    assert not listed["Bad"].choosable and path.name in listed["Bad"].problem
    assert listed["Bad"].version == "1" and listed["Bad"].atlases == ("regions",)
    with pytest.raises(templates.TemplatesError):
        templates.chosen("Bad", root=library)


def test_list_and_choice_agree_on_grids_and_atlases(tmpl, originals, library):
    fine = {"mask": "fine_mask", "atlases": (("regions", "fine_labels"),)}
    images = [originals["image"], originals["fine_image"]]
    _register(tmpl, originals, library)
    _register(tmpl, originals, library, name="Two", image=images, **fine)
    _register(tmpl, originals, library, name="Plain", atlases=())
    _register(tmpl, originals, library, name="NoImage", **fine)
    _register(tmpl, originals, library, name="Mixed", image=images, atlases=(("regions", "fine_labels"),))
    _register(tmpl, originals, library, name="OneGood", atlases=(("good", "labels"), ("other", "fine_labels")))
    listed = {e.name: e for e in templates.choices(root=library)}
    assert sorted(n for n, e in listed.items() if e.choosable) == ["OneGood", "Plain", "Two", "WHS"]
    assert "none of its template images" in listed["NoImage"].problem
    assert "different grids" in listed["Mixed"].problem
    for name, entry in listed.items():
        if entry.choosable:
            atlas_name = "good" if name == "OneGood" else None
            assert templates.chosen(name, atlas=atlas_name, root=library).name == name
    with pytest.raises(templates.TemplatesError, match="atlas other"):
        templates.chosen("OneGood", atlas="other", root=library)


# ------------------------------------------------------------------ L3: what register_to_atlas needs

def test_one_atlas_is_taken_and_the_table_is_given(tmpl, originals, library):
    _register(tmpl, originals, library)
    choice = templates.chosen("WHS", root=library)
    assert (choice.species, choice.name, choice.version, choice.atlas) == ("rat", "WHS", "1", "regions")
    assert all(p.is_file() and library in p.parents
               for p in (choice.image_path, choice.mask_path, choice.label_path))
    assert [(r.number, r.name, r.hemisphere) for r in choice.labels] == [(1, "cortex", None), (2, "thalamus", None)]
    assert all(r.color.startswith("#") for r in choice.labels)


def test_two_atlases_need_a_name(tmpl, originals, library):
    _register(tmpl, originals, library, atlases=(("first", "labels"), ("second", "labels")))
    with pytest.raises(templates.TemplatesError, match="first, second"):
        templates.chosen("WHS", root=library)
    assert templates.chosen("WHS", atlas="second", root=library).atlas == "second"
    with pytest.raises(templates.TemplatesError, match="no atlas 'third'"):
        templates.chosen("WHS", atlas="third", root=library)


def test_no_atlas_and_no_mask(tmpl, originals, library):
    _register(tmpl, originals, library, atlases=())
    _register(tmpl, originals, library, name="NoMask", mask=None)
    choice = templates.chosen("WHS", root=library)
    assert choice.atlas is None and choice.label_path is None and choice.labels == ()
    assert "labels" not in templates.sources(choice)
    with pytest.raises(templates.TemplatesError, match="no brain mask"):
        templates.chosen("NoMask", root=library)


def test_two_resolutions(tmpl, originals, library):
    images = [originals["image"], originals["fine_image"]]
    _register(tmpl, originals, library, image=images, mask="fine_mask", atlases=(("regions", "fine_labels"),))
    choice = templates.chosen("WHS", root=library)
    assert nib.load(str(choice.image_path)).shape == (32, 32, 32)
    # no registered image on the grid of mask and atlas
    _register(tmpl, originals, library, name="NoImage", mask="fine_mask", atlases=(("regions", "fine_labels"),))
    with pytest.raises(templates.TemplatesError, match="none of its template images"):
        templates.chosen("NoImage", root=library)
    # mask and atlas on different grids
    _register(tmpl, originals, library, name="Mixed", image=images, atlases=(("regions", "fine_labels"),))
    with pytest.raises(templates.TemplatesError, match="different grids"):
        templates.chosen("Mixed", root=library)


# ------------------------------------------------------------------ a template is used only whole

# Two resolutions: mask and atlases are on the fine grid, so res-2 is used and res-1 is the alternate.
RECORDED = {"image": "tpl-WHS_res-2_T2w.nii.gz", "alternate": "tpl-WHS_res-1_T2w.nii.gz",
            "mask": "*desc-brain_mask.nii.gz", "atlas": "*atlas-regions_*dseg.nii.gz",
            "other_atlas": "*atlas-spare_*dseg.nii.gz"}


def _register_two_resolutions(tmpl, originals, library):
    _register(tmpl, originals, library, image=[originals["image"], originals["fine_image"]], mask="fine_mask",
              atlases=(("regions", "fine_labels"), ("spare", "fine_labels")))


@pytest.mark.parametrize("damage", ["cut", "changed"])
@pytest.mark.parametrize("part", sorted(RECORDED))
def test_damage_behind_an_intact_header_is_refused(tmpl, originals, library, part, damage):
    _register_two_resolutions(tmpl, originals, library)
    assert templates.chosen("WHS", atlas="regions", root=library).image_path.name == RECORDED["image"]
    (path,) = (library / "rat" / "WHS" / "1").glob(RECORDED[part])
    shape = nib.load(str(path)).shape
    content = bytearray(path.read_bytes())
    if damage == "cut":
        del content[-12:]
    else:
        content[-6] ^= 0xFF  # in the checksum at the end of the gzip stream
    path.write_bytes(bytes(content))
    assert nib.load(str(path)).shape == shape  # the header is intact
    (entry,) = templates.choices(root=library)
    assert entry.choosable  # the list reads no checksums
    with pytest.raises(templates.TemplatesError) as refused:
        templates.chosen("WHS", atlas="regions", root=library)
    assert path.name in str(refused.value)


def test_missing_alternate_resolution(tmpl, originals, library):
    _register_two_resolutions(tmpl, originals, library)
    (library / "rat" / "WHS" / "1" / RECORDED["alternate"]).unlink()
    (entry,) = templates.choices(root=library)
    assert not entry.choosable and RECORDED["alternate"] in entry.problem
    with pytest.raises(templates.TemplatesError) as refused:
        templates.chosen("WHS", atlas="regions", root=library)
    assert RECORDED["alternate"] in str(refused.value)


def test_record_of_a_template_registered_anew(tmpl, originals, library):
    _register(tmpl, originals, library)
    kept = templates.record(templates.chosen("WHS", root=library))
    tmpl.remove("WHS", root=library)
    originals["table"].write_text('{"1": "cortex", "2": "pallidum"}', encoding="utf-8")
    _register(tmpl, originals, library)
    again = templates.from_record(kept, root=library)
    assert not again.ok and "differ from the record" in again.reason and "dseg.tsv" in again.reason


# ------------------------------------------------------------------ L4: the record

def test_record_finds_the_same_template_again(tmpl, originals, library):
    _register(tmpl, originals, library, license="CC0", authors=["A"], references=["ref"])
    choice = templates.chosen("WHS", root=library)
    kept = json.loads(json.dumps(templates.record(choice)))
    assert (kept["species"], kept["name"], kept["version"], kept["atlas"]) == ("rat", "WHS", "1", "regions")
    assert (kept["license"], kept["authors"], kept["references"]) == ("CC0", ["A"], ["ref"])
    assert len(kept["sha256"]) == 4 and all(len(v) == 64 for v in kept["sha256"].values())
    _register(tmpl, originals, library, version="2")  # a newer version is not taken instead
    again = templates.from_record(kept, root=library)
    assert again.ok and again.reason == "" and again.choice == choice


def test_record_of_a_changed_or_missing_template(tmpl, originals, library):
    _register(tmpl, originals, library)
    kept = templates.record(templates.chosen("WHS", root=library))
    table = library / "rat" / "WHS" / "1" / "tpl-WHS_atlas-regions_dseg.tsv"
    table.write_text(table.read_text(encoding="utf-8").replace("cortex", "cortx"), encoding="utf-8")
    changed = templates.from_record(kept, root=library)
    assert not changed.ok and changed.choice is None and table.name in changed.reason
    tmpl.remove("WHS", root=library)
    _register(tmpl, originals, library, version="2")
    gone = templates.from_record(kept, root=library)
    assert not gone.ok and "rat/WHS version 1" in gone.reason
    assert not templates.from_record({"name": "WHS"}, root=library).ok


# ------------------------------------------------------------------ L5, L6, L7: an alignment

def test_register_to_atlas_with_the_choice_reads_only(tmpl, originals, library, tmp_path):
    _register(tmpl, originals, library)
    before = _snapshot(library)
    templates.choices(root=library)
    choice = templates.chosen("WHS", root=library)
    assert templates.from_record(templates.record(choice), root=library).ok
    image, mask, labels = _volumes()
    back = tuple(-s for s in SHIFT)
    anat = _write(tmp_path / "anat.nii.gz", np.roll(image, back, axis=(0, 1, 2)))
    smask = _write(tmp_path / "anat_mask.nii.gz", np.roll(mask, back, axis=(0, 1, 2)))
    mapping = templates.sources(choice)
    rec = atlas.register_to_atlas(anat, smask, choice.image_path, choice.mask_path, labels=choice.label_path,
                                  engine=CentroidEngine(), outdir=tmp_path / "reg", sources=mapping)
    assert rec["partial"] is False and rec["qc"]["dice_mask"] == pytest.approx(1.0)
    warped = np.asarray(nib.load(str(tmp_path / "reg" / "labels_anat.nii.gz")).dataobj)
    assert np.array_equal(warped, np.roll(labels, back, axis=(0, 1, 2)))
    assert rec["inputs"]["template_library"] == "brkraw-tmpl rat/WHS version 1 atlas regions"
    assert rec["inputs"]["mask"] == str(smask)  # the subject's own inputs stay
    assert all(rec["inputs"][key] == mapping[key] for key in mapping)
    assert _snapshot(library) == before
