"""The made scans of scan_like, saved with output and opened again with output_read: every array,
place, setting and time comes back. Images are stored as float32, whole numbers as integers."""
from __future__ import annotations

import gzip
import itertools
import json
import math
from datetime import datetime, timedelta

import nibabel as nib
import numpy as np
import pytest

import scan_like
from brkraw_fmri import output, output_read

TASK_OF = {"task": "stim", "rest": "rest"}
RUNS = {"before": None, "after": "run-1"}


def corners(affine, shape):
    """The places (mm) of the eight corner voxels."""
    index = np.array(list(itertools.product(*((0, n - 1) for n in shape[:3]))), dtype=float)
    return index @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]


def images_of(made, base):
    """{file name: array} of a scan: real numbers, integers, a mask and labels."""
    def name(kind, **parts):
        return output.file_name(base, kind, **parts)

    truth = made.truth
    out = {"1_mask-atlas": {name("mask"): made.mask, name("atlas", atlas="made"): made.labels},
           "2_preprocess": {name("preproc"): made.data(np.float64),
                            base + "_desc-stored_bold.nii.gz": made.stored,
                            base + "_desc-single_bold.nii.gz": made.data(np.float32)}}
    if made.mode == "task":
        out["4_glm"] = {name("statmap", contrast=c, stat="effect"):
                        np.where(made.labels > 0, percent / 3.0, np.nan)
                        for c, percent in truth.percent.items()}
    else:
        out["4_maps"] = {name("restmap", metric="alff"): truth.baseline / 3.0}
    return out


def tables_of(made, base):
    """{step: {file name: (rows, columns)}}"""
    motion = (made.motion.tolist(), ["tx", "ty", "tz", "rx", "ry", "rz"])
    out = {"1_mask-atlas": {output.file_name(base, "atlas", atlas="made", ext="tsv"):
                            ([[k, v] for k, v in made.names.items()], ["index", "name"])},
           "2_preprocess": {output.file_name(base, "motion"): motion}}
    if made.events:
        columns = ["onset", "duration", "trial_type"]
        out["2_preprocess"][output.file_name(base, "events")] = (
            [[e[c] for c in columns] for e in made.events], columns)
    return out


def save_made(root, written, who):
    """Save one written scan with all its images; what :func:`check_made` compares."""
    made = written.scan
    entities = output.Entities(TASK_OF[made.mode], 1)
    base = output.stem(who, entities)
    images, tables = images_of(made, base), tables_of(made, base)
    # as a user of the module has them: numpy numbers, arrays, tuples and mappings
    settings = {"tr_s": np.float64(made.tr), "slice_times": made.slice_times,
                "slice_order": made.slice_order, "left_out": made.left_out, "voxel": made.voxel,
                "names": {str(k): v for k, v in made.names.items()}, "events": made.events,
                "censored": made.truth.censored, "affine": made.affine}
    paths = {"bold": written.image, "mask": written.mask, "labels": written.labels}
    if written.events:
        paths["events"] = written.events
    steps = {step: {"files": {**{n: (a, made.affine, {}) for n, a in entries.items()},
                              **tables.get(step, {})},
                    "settings": settings, "inputs": paths, "decision": "looked at"}
             for step, entries in images.items()}
    # a file made by a function: the image as it was written, integers with a slope (its bytes are
    # packed; nibabel would choose another slope for a new file)
    steps["2_preprocess"]["files"][base + "_desc-asread_bold.nii.gz"] = (
        lambda path: path.write_bytes(gzip.compress(written.image.read_bytes(), 1)))
    steps["3_qc"] = {"files": {output.file_name(base, "qc", stage=stage):
                               json.dumps({"jump": made.truth.jump, "tr": made.tr})
                               for stage in RUNS}, "settings": settings, "inputs": paths}
    output.save_scan(root, who, entities, steps,
                     {"scan_id": written.number, "reco_id": 1, "mode": made.mode, "qc_runs": RUNS},
                     ["done"])
    return made, base, images, tables, paths


def check_made(scan, saved, who):
    made, base, images, tables, paths = saved
    assert (scan.sub, scan.ses, scan.task, scan.run, scan.reco_id, scan.mode) == (
        who.subject, who.session, TASK_OF[made.mode], "1", 1, made.mode)
    assert set(scan.steps) == {*images, "3_qc"} and scan.qc_runs == RUNS and not scan.others
    for name, step in scan.steps.items():
        assert step.whole and not step.changed, step.reason
        got = step.settings
        assert got["tr_s"] == made.tr and got["slice_times"] == made.slice_times.tolist()
        assert got["slice_order"] == list(made.slice_order) and got["voxel"] == list(made.voxel)
        assert {int(k): v for k, v in got["names"].items()} == dict(made.names)
        assert got["events"] == [dict(e) for e in made.events] and got["left_out"] == made.left_out
        assert got["censored"] == made.truth.censored.tolist()
        assert got["affine"] == made.affine.tolist()
        assert set(output_read.check_inputs(step, paths).values()) == {output_read.SAME}
        assert set(step.inputs) == set(paths)
        assert abs(datetime.now().astimezone() - datetime.fromisoformat(step.time)) < timedelta(minutes=5)
        for file, array in images.get(name, {}).items():
            check_image(step, file, array, made)
        for file, (rows, columns) in tables.get(name, {}).items():
            table = output_read.load_table(step, file)
            assert table.columns == columns and len(table.rows) == len(rows)
            for row, due in zip(table.rows, rows):  # every digit of every number
                assert [type(d)(c) for c, d in zip(row, due)] == due
    check_as_read(scan.steps["2_preprocess"], base + "_desc-asread_bold.nii.gz", made)


def check_image(step, file, array, made):
    image = output_read.load_image(step, file)
    if array.dtype.kind == "f":
        assert image.data.dtype == np.float32
        assert np.array_equal(image.data, array.astype(np.float32), equal_nan=True)
    else:
        assert image.data.dtype.kind in "iu" and np.array_equal(image.data, array)
    check_place(image, step, file, made)
    assert image.sidecar["settings"] == step.settings and image.sidecar["inputs"] == step.inputs
    if array.ndim == 4:
        assert image.axis == "time" and abs(image.tr - made.tr) < 1e-6
        assert image.sidecar["RepetitionTime"] == made.tr
        part = output_read.load_image(step, file, slice(made.left_out, made.left_out + 3))
        assert np.array_equal(part.data, image.data[..., made.left_out:made.left_out + 3])
    else:
        assert image.axis is None and image.tr is None and "RepetitionTime" not in image.sidecar


def check_place(image, step, file, made):
    assert np.abs(corners(image.affine, made.stored.shape)
                  - corners(made.affine, made.stored.shape)).max() < 1e-5
    header = nib.load(str(step.path / file)).header
    assert np.allclose(header.get_zooms()[:3], made.voxel, rtol=1e-6)
    assert header.get_xyzt_units()[0] == "mm"
    # a program that takes the other of the two places of a NIfTI sees the same one
    assert np.abs(corners(header.get_qform(), made.stored.shape)
                  - corners(made.affine, made.stored.shape)).max() < 1e-4


def check_as_read(step, file, made):
    """An image with slope and offset gives the values, not the stored integers."""
    image = output_read.load_image(step, file)
    assert np.abs(image.data - made.data(np.float64)).max() < 1e-3
    check_place(image, step, file, made)
    assert image.axis == "time" and abs(image.tr - made.tr) < 1e-6
    assert math.isclose(image.sidecar["RepetitionTime"], made.tr, abs_tol=1e-6)


def check_root(root, saved):
    """Reading changes nothing, and finds the scans of ``saved`` ({(sub, scan number): ...})."""
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    result = output_read.read(root, verify=True)
    assert not result.others and not result.damaged_history
    assert [(s.sub, int(s.scan)) for s in result.scans] == sorted(saved)
    for scan in result.scans:
        who, one = saved[scan.sub, int(scan.scan)]
        check_made(scan, one, who)
    rows = output.read_history(root).rows
    assert sorted((r["sub"], int(r["scan_id"])) for r in rows) == sorted(saved)
    assert {p: p.stat().st_mtime_ns for p in root.rglob("*")} == before


def test_two_studies_with_the_same_scan_numbers_come_back_from_their_own_folders(tmp_path):
    studies = scan_like.two_studies(tmp_path / "raw", small=True)
    raw = {p: p.read_bytes() for p in (tmp_path / "raw").rglob("*") if p.is_file()}
    who = output.Labels("01", "01")
    saved = {species: {("01", n): (who, save_made(tmp_path / species, one, who))
                       for n, one in study.items()} for species, study in studies.items()}
    for species, scans in saved.items():
        check_root(tmp_path / species, scans)
    assert {p: p.read_bytes() for p in (tmp_path / "raw").rglob("*") if p.is_file()} == raw


def test_two_animals_in_one_folder_stay_apart(tmp_path):
    studies = scan_like.two_studies(tmp_path / "raw", small=True)
    saved = {}
    for species, study in studies.items():
        who = output.Labels(species, None)
        for number, one in study.items():
            saved[species, number] = (who, save_made(tmp_path / "out", one, who))
    check_root(tmp_path / "out", saved)
    for table in ("history.tsv", "summary.tsv"):
        (tmp_path / "out" / table).unlink()
    output.summary(tmp_path / "out")
    check_root(tmp_path / "out", saved)
    written = studies["mouse"][5]
    with pytest.raises(output.RefusedError, match="already saved"):
        save_made(tmp_path / "out", written, output.Labels("mouse", None))


def test_a_scan_of_full_size_comes_back(tmp_path):
    written = scan_like.write_study(tmp_path / "raw", "mouse", scans=((5, "task"),))[5]
    who = output.Labels("01", "01")
    check_root(tmp_path / "out", {("01", 5): (who, save_made(tmp_path / "out", written, who))})
