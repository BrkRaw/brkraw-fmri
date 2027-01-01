import ast
import builtins
import fnmatch
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

import brkraw_fmri
from brkraw_fmri import Cancelled, output, output_read, session

posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs file permissions that bind")

AFFINE = np.diag([0.2, 0.3, 0.5, 1.0])
SERIES = np.arange(3 * 4 * 5 * 6, dtype=np.float32).reshape(3, 4, 5, 6)
WHO = output.Labels("01", "01")
REST = output.Entities("rest", 1)


def make_study(base: Path, name: str = "study") -> Path:
    study = base / name
    (study / "12" / "pdata" / "1").mkdir(parents=True)
    (study / "subject").write_text("subject", encoding="utf-8")
    (study / "12" / "method").write_text("method", encoding="utf-8")
    (study / "12" / "pdata" / "1" / "2dseq").write_bytes(bytes(range(256)))
    return study


def snapshot(folder: Path) -> dict:
    """Every file and folder below ``folder``, but not an empty lock file, which always stays."""
    out = {}
    for path in sorted(folder.rglob("*")):
        out[path.relative_to(folder).as_posix()] = (None if path.is_dir() else path.read_bytes())
    return {n: c for n, c in out.items() if (n.rsplit("/", 1)[-1], c) != (output._LOCK, b"")}


def scan_steps(who=WHO, entities=REST, mode="rest", smooth=1, qc=("before", "after"), inputs=None):
    """The steps of a save with every kind of result of a mode."""
    base = output.stem(who, entities)

    def name(kind, **parts):
        return output.file_name(base, kind, **parts)

    def image(array):
        return (array, AFFINE, {})

    reports = {}
    for stage in qc:
        reports[name("qc", stage=stage)] = json.dumps(
            {"fd_mean": 0.1 if stage == "before" else 0.05, "nested": {"n": 3}})
        reports[name("page", stage=stage)] = lambda path: path.write_bytes(b"page")
    four = ({name("statmap", contrast="stim", stat="z"): image(SERIES[..., 0]),
             name("perievent-bold"): image(SERIES)} if mode == "task" else
            {name("restmap", metric="reho"): image(SERIES[..., 0]),
             name("relmat", atlas="made", measure="correlation"): ([["a", 1.0]], ["name", "a"]),
             name("ica-components"): (SERIES, AFFINE, {"fourth_axis": "component"})})
    files = {
        "1_mask-atlas": {name("mask"): image(SERIES[..., 0] > 0),
                         name("atlas", atlas="made"): image((SERIES[..., 0] > 9).astype(np.int64)),
                         name("atlas", atlas="made", ext="tsv"): [{"index": 1, "name": "a"}]},
        "2_preprocess": {name("preproc"): image(SERIES),
                         name("confounds"): ([[0.0, float("nan")]], ["trans_x", "fd"]),
                         name("motion"): ([[0.0]], ["tx"])},
        "3_qc": reports,
        "4_glm" if mode == "task" else "4_maps": four,
    }
    if mode == "task":
        files["2_preprocess"][name("events")] = ([[1.0, 0.5, "stim"]],
                                                 ["onset", "duration", "trial_type"])
    return {step: {"files": entries, "settings": {"tr_s": 1.5, "smooth": smooth},
                   "inputs": dict(inputs or {}), "state": "done"}
            for step, entries in files.items()}


def save(root, scan=12, who=WHO, entities=REST, mode="rest", steps=None,
         provenance=None, **kw):
    given = {"scan_id": scan, "reco_id": 1, "mode": mode,
             "qc_runs": {"before": None, "after": "run-1"}}
    given.update(provenance or {})
    steps = scan_steps(who, entities, mode, **kw) if steps is None else steps
    return output.save_scan(root, who, entities, steps, given, ["started", "done"])


def write_study(root: Path) -> None:
    """The study of the declared check: a task and a rest scan in two sessions."""
    for session in ("01", "02"):
        who = output.labels("01", session)
        save(root, 12, who, output.Entities("stim", 1), "task")
        save(root, 14, who, REST, "rest")


def load(path: Path):
    def refuse(token):
        raise AssertionError(f"{token} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def table(path: Path) -> list:
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    return [dict(zip(rows[0], row)) for row in rows[1:]]


# -- places ---------------------------------------------------------------------

def test_the_folder_beside_the_study_is_proposed(tmp_path):
    study = make_study(tmp_path)
    got = output.study_root(study)
    assert (got.path, got.rule) == (tmp_path / "study_derivatives" / "brkraw-fmri", "beside")
    assert output.output_places(study) == [got.path, study / "derivatives" / "brkraw-fmri"]
    other = output.study_root(study, override=tmp_path / "elsewhere")
    assert (other.path, other.rule) == (tmp_path / "elsewhere", "override")
    assert output.study_root(study, override="res").path == tmp_path / "study_derivatives" / "res"
    assert [p.name for p in tmp_path.iterdir()] == ["study"]
    for bad in (study, study / "12" / "out", "../x"):
        with pytest.raises(output.OutputError):
            output.study_root(study, override=bad)
    with pytest.raises(output.OutputError):
        output.study_root(tmp_path / "missing")
    with pytest.raises(output.OutputError):
        output.study_root(study / "subject")


def test_root_of_zip_and_nifti(tmp_path):
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("subject", "x")
    got = output.study_root(archive)
    assert (got.path, got.rule) == (tmp_path / "study_derivatives" / "brkraw-fmri", "zip")
    image = tmp_path / "bold.nii.gz"
    image.write_bytes(b"")
    got = output.study_root(image)
    assert (got.path, got.rule) == (tmp_path / "derivatives" / "brkraw-fmri", "nifti")


@posix_user
def test_beside_read_only_then_inside(tmp_path):
    study = make_study(tmp_path / "data")
    (tmp_path / "data").chmod(0o555)
    try:
        got = output.study_root(study)
        assert (got.path, got.rule) == (study / "derivatives" / "brkraw-fmri", "study")
        study.chmod(0o555)
        with pytest.raises(output.NotWritableError) as info:
            output.study_root(study)
        assert str(study / "derivatives" / "brkraw-fmri") in str(info.value)
        assert "study_derivatives" in str(info.value)
    finally:
        (tmp_path / "data").chmod(0o755)
        study.chmod(0o755)


@pytest.mark.parametrize("where", ["derivatives", "derivatives/export"])
def test_a_folder_of_another_project_is_refused(tmp_path, where):
    project = tmp_path / "project"
    dataset = project / where
    dataset.mkdir(parents=True)
    (dataset / "dataset_description.json").write_text(
        json.dumps({"GeneratedBy": [{"Name": "camri"}]}), encoding="utf-8")
    study = make_study(tmp_path)
    for chosen in (project / "derivatives" / "brkraw-fmri", dataset / "brkraw-fmri"):
        with pytest.raises(output.RefusedError, match="project"):
            output.study_root(study, override=chosen)


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_link_into_another_project_is_refused(tmp_path):
    """What counts is where the results would be, also below a link to a folder of the project."""
    export = tmp_path / "project" / "derivatives" / "export"
    export.mkdir(parents=True)
    (export / "dataset_description.json").write_text(
        json.dumps({"GeneratedBy": [{"Name": "camri"}]}), encoding="utf-8")
    plain = tmp_path / "plain"
    plain.mkdir()
    study = make_study(tmp_path)
    for name, folder in (("alias", export), ("up", export.parent), ("top", tmp_path / "project"),
                         ("twice", tmp_path / "alias"), ("good", plain)):
        (tmp_path / name).symlink_to(folder, target_is_directory=True)
    before = snapshot(plain)
    for chosen in (export / "results", tmp_path / "alias" / "results", tmp_path / "alias",
                   tmp_path / "alias" / "new" / "results", tmp_path / "up" / "results",
                   tmp_path / "top" / "derivatives" / "results", tmp_path / "twice" / "results"):
        with pytest.raises(output.RefusedError, match="part of a project"):
            output.study_root(study, override=chosen)
    (tmp_path / "study_derivatives").symlink_to(export, target_is_directory=True)
    assert output.study_root(study).rule == "study"  # the folder beside it is in the project
    assert snapshot(plain) == before
    root = output.study_root(study, override=tmp_path / "good" / "results")
    assert root.path == tmp_path / "good" / "results"
    assert save(root).is_file() and (plain / "results" / "sub-01").is_dir()


def test_our_own_dataset_above_is_no_project(tmp_path):
    root = tmp_path / "derivatives" / "brkraw-fmri"
    save(root)
    assert output.study_root(make_study(tmp_path), override=root).path == root


# -- labels and names -------------------------------------------------------------

def test_labels_and_entities():
    assert output.labels("m1", "") == output.Labels("m1")
    assert output.Entities("rest", 2).run == "2" and output.Entities("rest", "02").run == "02"
    assert output.stem(output.Labels("a", "b"), output.Entities("t", 1, "fast")) == (
        "sub-a_ses-b_task-t_acq-fast_run-1")
    assert output.stem(output.Labels("a"), output.Entities("t")) == "sub-a_task-t"
    for bad in ("", "a_b", "a-b", "a b", "\u00e9", None, "a/b"):
        with pytest.raises(output.OutputError):
            output.labels(bad)
        with pytest.raises(output.OutputError):
            output.Entities(bad)
    with pytest.raises(output.OutputError):
        output.labels("a", "s 1")
    for run in ("a", -1, True, 1.5):
        with pytest.raises(output.OutputError):
            output.Entities("rest", run)


def test_propose_names_counts_in_the_order_of_the_scan_ids():
    scans = [{"scan_id": 14, "reco_id": 1, "protocol": "x", "mode": "rest"},
             {"scan_id": 12, "reco_id": 1, "protocol": "T2star_EPI (stim)", "mode": "task"},
             {"scan_id": 9, "reco_id": 1, "protocol": "x", "mode": "rest"},
             {"scan_id": 20, "reco_id": 1, "protocol": "_", "mode": "task"},
             {"scan_id": 3, "reco_id": 1, "task": "rest", "run": 1, "mode": "rest"}]
    got = output.propose_names(scans)
    assert [(k[0], v.task, v.run) for k, v in got.items()] == [
        (3, "rest", "1"), (9, "rest", "2"), (12, "T2starEPIstim", "1"), (14, "rest", "3"),
        (20, "task", "1")]
    assert output.check_names(got) == []
    assert output.scan_label(12, output.Entities("stim", 1)) == "scan 12: task-stim run-1"


def test_check_names_lists_every_clash():
    names = {(12, 1): output.Entities("stim", 1), (14, 1): output.Entities("Stim", "01"),
             (15, 1): output.Entities("stim", 1), (16, 1): output.Entities("stim", 2)}
    got = output.check_names(names)
    assert len(got) == 3
    assert "scan 12" in got[0] and "scan 14" in got[0]


# -- saving -----------------------------------------------------------------------

def test_layout_sidecars_and_provenance(tmp_path):
    source = tmp_path / "series.bin"
    source.write_bytes(b"series")
    root = tmp_path / "out"
    path = save(root, entities=output.Entities("stim", 1), mode="task", inputs={"series": source})
    func = root / "sub-01" / "ses-01" / "func"
    base = "sub-01_ses-01_task-stim_run-1"
    assert path == func / f"{base}_desc-settings_provenance.json"
    assert sorted(p.name for p in root.iterdir()) == [
        ".bidsignore", ".brkraw-fmri-tables.json", ".brkraw-fmri.lock", "dataset_description.json", "history.tsv", "sub-01", "summary.tsv"]
    for name in ("desc-preproc_bold.nii.gz", "desc-preproc_bold.json", "desc-brain_mask.nii.gz",
                 "desc-confounds_timeseries.tsv", "events.tsv", "desc-qcbefore_qc.json",
                 "desc-qcafter_qc.json", "contrast-stim_stat-z_statmap.nii.gz",
                 "desc-settings_log.txt"):
        assert (func / f"{base}_{name}").is_file(), name
    assert (func / "figures" / f"{base}_desc-qcbefore_page.png").is_file()
    side = load(func / f"{base}_desc-preproc_bold.json")
    assert side["RepetitionTime"] == 1.5 and side["Sources"] == ["series.bin"]
    assert side["TaskName"] == "stim" and side["settings"]["smooth"] == 1
    assert (side["ParaVisionScanNumber"], side["ParaVisionRecoNumber"]) == (12, 1)
    mask = load(func / f"{base}_desc-brain_mask.json")
    assert (mask["ParaVisionScanNumber"], mask["ParaVisionRecoNumber"]) == (12, 1)
    named = save(tmp_path / "nifti", provenance={"scan_id": None, "reco_id": None, "name": "a.nii"})
    other = load(named.parent / "sub-01_ses-01_task-rest_run-1_desc-preproc_bold.json")
    assert "ParaVisionScanNumber" not in other
    assert other["SourceName"] == "a"
    assert nib.load(str(func / f"{base}_desc-preproc_bold.nii.gz")).header.get_zooms()[3] == 1.5
    record = load(path)
    assert (record["scan_id"], record["reco_id"], record["sub"], record["run"]) == (12, 1, "01", "1")
    assert record["qc_runs"] == {"before": None, "after": "run-1"}
    assert record["steps"]["2_preprocess"]["inputs"] == {
        "series": "sha256:" + hashlib.sha256(b"series").hexdigest()}
    assert record["brkraw_fmri"] == brkraw_fmri.__version__
    for name, digest in record["files"].items():
        assert digest == "sha256:" + hashlib.sha256((func / name).read_bytes()).hexdigest()
        stat = (func / name).stat()
        assert record["stats"][name] == [stat.st_size, stat.st_mtime_ns]
    assert set(record["stats"]) == set(record["files"])
    description = load(root / "dataset_description.json")
    assert (description["BIDSVersion"], description["DatasetType"]) == ("1.11.2", "derivative")
    (row,) = output.read_history(root).rows
    assert (row["scan_id"], row["sub"], row["task"]) == ("12", "01", "stim")


def test_bidsignore_hides_nothing_that_bids_knows(tmp_path):
    save(tmp_path, 12, entities=output.Entities("stim", 1), mode="task")
    save(tmp_path, 14)
    patterns = (tmp_path / ".bidsignore").read_text(encoding="utf-8").splitlines()

    def hidden(path):
        # a pattern without a slash is for a name at any depth, "**/x" is the same as "x"
        return any(fnmatch.fnmatchcase(part, pattern.replace("**/", ""))
                   for part in path.relative_to(tmp_path).parts for pattern in patterns)

    seen = set()
    for path in (p for p in tmp_path.rglob("*") if p.is_file() and p.name.startswith("sub-")):
        suffix, ext = path.name.rsplit("_", 1)[1].split(".", 1)
        known = suffix in ("bold", "mask", "dseg", "events") and path.parent.name == "func"
        assert hidden(path) != known, path.name
        seen.add((suffix, ext, known))
    assert {(s, "json", True) for s in ("bold", "mask", "dseg")} <= seen
    assert ("events", "tsv", True) in seen and ("statmap", "json", False) in seen
    assert not hidden(tmp_path / "dataset_description.json")


def test_a_study_of_two_sessions(tmp_path):
    """Writes the study that the declared check gives to the BIDS validator."""
    root = Path(os.environ.get("BRKRAW_FMRI_BIDS_OUT") or tmp_path) / "brkraw-fmri"
    write_study(root)
    rows = table(root / "summary.tsv")
    assert list(rows[0])[:7] == ["scan_id", "reco_id", "sub", "ses", "task", "run", "qc_stage"]
    assert [(r["scan_id"], r["ses"], r["qc_stage"]) for r in rows] == [
        (scan, ses, stage) for scan in ("12", "14") for ses in ("01", "02")
        for stage in ("before", "after")]
    assert rows[0]["3_qc.fd_mean"] == "0.1" and rows[1]["3_qc.fd_mean"] == "0.05"
    assert rows[0]["3_qc.nested.n"] == "3"
    assert len(output.read_history(root).rows) == 4


def test_one_folder_holds_one_result_per_scan(tmp_path):
    root = tmp_path / "out"
    save(root)
    before = snapshot(tmp_path)
    with pytest.raises(output.RefusedError, match="already saved: scan 12 with these settings"):
        save(root)
    for entities in (REST, output.Entities("rest", 2)):
        with pytest.raises(output.RefusedError, match="other settings; choose another folder"):
            save(root, smooth=2, entities=entities)
    assert snapshot(tmp_path) == before
    # another folder is another place: what is saved elsewhere is not looked at
    for name, smooth in (("out-A", 1), ("out-B", 2)):
        save(tmp_path / name, smooth=smooth)
    (tmp_path / "out").rename(tmp_path / "renamed")
    save(root)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "out-A", "out-B", "renamed"]


def test_two_scans_of_one_name_are_refused(tmp_path):
    save(tmp_path, scan=12)
    before = snapshot(tmp_path)
    with pytest.raises(output.RefusedError) as info:
        save(tmp_path, scan=14, smooth=2)
    assert "scan 14" in str(info.value) and "scan 12" in str(info.value)
    assert snapshot(tmp_path) == before


def test_bad_requests_write_nothing(tmp_path):
    root = tmp_path / "out"
    base = output.stem(WHO, REST)

    def one(files, settings=None):
        return {"2_preprocess": {"files": files, "settings": settings or {}}}

    bad = [
        {"steps": {}},
        {"steps": one({"../x": "a"})},
        {"steps": one({"other.txt": "a"})},
        {"steps": one({f"deeper/{base}_a.txt": "a"})},
        {"entities": output.Entities("rest"), "steps": one({f"{base}_a.txt": "a"})},
        {"steps": one({f"{base}_a.txt": "a", f"{base}_A.txt": "a"})},
        {"steps": one({f"{base}_desc-settings_log.txt": "a"})},
        {"steps": one({f"{base}_b.nii": (SERIES, AFFINE, {})})},
        {"steps": one({f"{base}_a.txt": 3})},
        {"steps": one({f"{base}_a.txt": lambda path: None})},
        {"steps": {"5_x": {"files": {f"{base}_a.txt": "a"}}}},
        {"steps": {"4_glm": {"files": {f"{base}_a.txt": "a"}}}},
        {"steps": {"2_preprocess": {"files": {f"{base}_a.txt": "a"},
                                    "inputs": {"series": tmp_path / "gone"}}}},
        {"provenance": {"qc_runs": {}}},
        {"provenance": {"qc_runs": {"before": "run-1", "after": "run-1"}}},
        {"provenance": {"qc_runs": {"before": None, "after": None}}},
        {"provenance": {"scan_id": None}},
        {"mode": "both"},
    ]
    for kwargs in bad:
        with pytest.raises(output.OutputError):
            save(root, **kwargs)
    assert not root.exists() or snapshot(root) == {}


def test_a_recorded_input_that_is_not_given_is_refused(tmp_path):
    files = {name: tmp_path / f"{name}.bin" for name in ("series", "mask")}
    for path in files.values():
        path.write_bytes(b"x")
    base = output.stem(WHO, REST)
    record = {"hash": "a", "inputs": output.input_hashes(files)}

    def steps(inputs):
        return {"2_preprocess": {"files": {f"{base}_a.txt": "a"}, "inputs": inputs,
                                 "settings": {"session": {"preprocess": record}}}}

    for inputs in ({"series": files["series"]}, {}):
        with pytest.raises(output.OutputError, match="not given: .*mask"):
            save(tmp_path / "out", steps=steps(inputs))
    assert not (tmp_path / "out").exists()
    assert save(tmp_path / "out", steps=steps(files)).is_file()


def test_an_input_is_read_from_its_file(tmp_path):
    source = tmp_path / "series.bin"
    source.write_bytes(b"x")
    digest = output.input_hashes({"series": source})["series"]
    for wrong, words in ((digest, "'series'.*give the file itself"), (tmp_path / "gone", "'series'"),
                         ("", "'series'"), (None, "'series'"), (5, "'series'"), (b"x", "'series'")):
        with pytest.raises(output.OutputError, match=words):
            save(tmp_path / "out", inputs={"series": wrong})
    assert not (tmp_path / "out").exists()


def test_an_input_that_is_not_the_recorded_file_is_refused(tmp_path):
    source = tmp_path / "series.bin"
    base = output.stem(WHO, REST)
    empty = "sha256:" + hashlib.sha256(b"").hexdigest()  # also the digest of an empty folder
    steps = {"2_preprocess": {
        "files": {f"{base}_a.txt": "a"}, "inputs": {"series": source},
        "settings": {"session": {"preprocess": {"hash": "a", "inputs": {"series": empty}}}}}}

    def refused(words):
        with pytest.raises(output.OutputError, match=words):
            save(tmp_path / "out", steps=steps)
        assert not (tmp_path / "out").exists()

    refused("'series'.*no such file")
    source.mkdir()
    refused("'series'.*no regular file")
    source.rmdir()
    source.write_bytes(b"new")
    refused("input changed since .*series")
    source.write_bytes(b"")
    save(tmp_path / "out", steps=steps)


def test_a_saved_scan_with_files_gone_says_so(tmp_path):
    path = save(tmp_path)
    path.with_name(output.file_name(output.stem(WHO, REST), "mask")).unlink()
    with pytest.raises(output.RefusedError, match="1 of its files are gone"):
        save(tmp_path)


@pytest.mark.parametrize("error", [RuntimeError, Cancelled, KeyboardInterrupt])
def test_a_failed_writer_leaves_the_former_state(tmp_path, error):
    save(tmp_path, scan=12)
    before = snapshot(tmp_path)

    def fail(path):
        path.write_bytes(b"half")
        raise error("stop")

    base = output.stem(WHO, output.Entities("rest", 2))
    steps = {"2_preprocess": {"files": {f"{base}_a.txt": "a", f"{base}_b.bin": fail}}}
    with pytest.raises(error):
        save(tmp_path, scan=14, entities=output.Entities("rest", 2), steps=steps)
    assert snapshot(tmp_path) == before
    with pytest.raises(error):  # of a new folder only the lock file stays
        save(tmp_path / "new" / "root", entities=output.Entities("rest", 2), steps=steps)
    assert snapshot(tmp_path) == {**before, "new": None, "new/root": None}


class Writes:
    """Counts what a save writes and lets the write number ``at`` fail, or all from it on.

    ``error`` makes what is raised from the name of the file: a full disk when it is not given,
    else the process is gone and also removes nothing any more.
    """

    def __init__(self, patch, at=0, lasting=False, error=None):
        self.count, self.failed = 0, []

        def step(real, path_of=lambda args: args[0]):
            def call(*args, **kwargs):
                name = str(path_of(args))
                self.count += 1
                if self.count == at or (lasting and self.count > at):
                    self.failed.append(name)
                    raise error(name) if error else OSError(28, "no space left", name)
                return real(*args, **kwargs)
            return call

        class Half:
            """A file whose second half does not reach the disk."""

            def __init__(self, fh):
                self.fh = fh

            def __getattr__(self, name):
                return getattr(self.fh, name)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.fh.close()

            def write(self, content):
                self.fh.write(content[: len(content) // 2])
                self.rest(self.fh.name, content[len(content) // 2:])
                return len(content)

            def rest(self, _name, content):
                self.fh.write(content)

        Half.rest = step(Half.rest, lambda args: args[1])
        opened = step(builtins.open)

        def open_file(path, mode="r", **kwargs):
            if not set(mode) & set("wax"):
                return open(path, mode, **kwargs)
            return Half(opened(path, mode, **kwargs))

        # the os and tempfile of output.py only: the test itself keeps the real ones
        calls = {name: step(getattr(os, name)) for name in ("open", "rename", "replace", "fsync")}
        patch.setattr(output, "os", SimpleNamespace(**dict(vars(os), **calls)))
        patch.setattr(output, "tempfile", SimpleNamespace(
            mkdtemp=lambda prefix, dir: step(tempfile.mkdtemp, lambda _: f"{dir}/{prefix}")(
                prefix=prefix, dir=dir)))
        patch.setattr(output, "open", open_file, raising=False)
        patch.setattr(output.nib, "save", step(nib.save, lambda args: args[1]))
        for name in ("mkdir", "unlink", "rmdir"):
            patch.setattr(Path, name, step(getattr(Path, name)))


SECOND = output.Entities("rest", 2)


def second_save(root):
    """A second scan with one file of each kind."""
    base = output.stem(WHO, SECOND)
    steps = {"1_mask-atlas": {"files": {f"{base}_desc-brain_mask.nii.gz": (SERIES[..., 0], AFFINE, {})}},
             "3_qc": {"files": {
                 output.file_name(base, "qc", stage="after"): '{"fd_mean": 0.2}',
                 output.file_name(base, "page", stage="after"): lambda p: p.write_bytes(b"page")}}}
    return save(root, scan=14, entities=SECOND, steps=steps)


def small_save(root, run=3):
    """A save of one text file; the warnings that name leavings."""
    entities = output.Entities("rest", run)
    steps = {"2_preprocess": {"files": {output.stem(WHO, entities) + "_a.txt": "a"}}}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        save(root, scan=10 + 2 * run, entities=entities, steps=steps)
    return [str(w.message) for w in said if "not touched" in str(w.message)]


def tmp_folders(root):
    return [p for p in root.iterdir() if output._TMP_FOLDER.fullmatch(p.name)]


@pytest.mark.parametrize("first", [True, False])
def test_a_failure_at_any_write_leaves_the_former_state(tmp_path, monkeypatch, first):
    """Every write of a save fails in turn: scans, history and summary stay as they were."""
    former = tmp_path / "former"
    former.mkdir()
    if not first:
        save(former, scan=12)
        with open(former / "summary.tsv", "ab") as fh:
            fh.write(b"\xff added by hand\r\n")
        with pytest.warns(UserWarning, match="summary-edited-"):
            output.summary(former)
    before = snapshot(former)
    done = tmp_path / "done"
    shutil.copytree(former, done)
    with monkeypatch.context() as patch:
        total = Writes(patch)
        second_save(done)
    after = sorted(snapshot(done))
    refused, listed_later = [], []
    for at in range(1, total.count + 1):
        root = tmp_path / str(at)
        shutil.copytree(former, root)
        try:
            with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                writes = Writes(patch, at)
                second_save(root)
        except OSError:
            assert snapshot(root) == before, writes.failed
            refused.append(Path(writes.failed[0]).name)
        else:  # the scan is saved; a table that could not be written is said, and made later
            name = Path(writes.failed[0]).name
            for folder in tmp_folders(root):
                assert any(str(folder) in str(w.message) for w in said), name
                shutil.rmtree(folder)
            assert any("not yet listed" in str(w.message) or "could not be removed" in str(w.message)
                       for w in said), name
            listed_later.append(name)
            output.summary(root)
            assert sorted(snapshot(root)) == after, name
            assert len(output.read_history(root).rows) == (1 if first else 2)
    assert len(refused) > 20 and len(listed_later) >= 6
    assert {output._LOCK, output._TMP, "figures", "sub-01_ses-01_task-rest_run-2_desc-brain_mask.nii.gz",
            "sub-01_ses-01_task-rest_run-2_desc-settings_provenance.json"} <= set(refused)
    assert {"history.tsv", output._TABLES} <= set(listed_later)


@pytest.mark.parametrize("killed", [False, True])
def test_a_kill_or_a_full_disk_at_any_write(tmp_path, monkeypatch, killed):
    """What is left is named once by the next save and not touched; the scan counts by its record."""
    former = tmp_path / "former"
    save(former, scan=12)
    base, seen = output.stem(WHO, SECOND), set()
    for at in range(1, 1000, 1 if killed else 3):
        root = tmp_path / str(at)
        shutil.copytree(former, root)
        with monkeypatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            writes = Writes(patch, at, lasting=True, error=Killed if killed else None)
            try:
                second_save(root)
            except (OSError, Killed):
                pass
        if not writes.failed:
            break
        func = root / "sub-01" / "ses-01" / "func"
        record = func / f"{base}_desc-settings_provenance.json"
        scans = output_read.read(root).scans
        assert [s.scan for s in scans] == (["12", "14"] if record.exists() else ["12"])
        assert all(step.whole for scan in scans for step in scan.steps.values())
        folders, placed = tmp_folders(root), [p for p in func.rglob(base + "*") if p.is_file()]
        names = [p.name for p in folders]
        if not record.exists():
            names += [p.relative_to(root).as_posix() for p in placed]
        kept = {p: snapshot(p) for p in folders}, {p: p.read_bytes() for p in placed}
        said = small_save(root)
        assert len(said) == bool(names) and all(n in said[0] for n in names), writes.failed
        assert kept == ({p: snapshot(p) for p in tmp_folders(root)},
                        {p: p.read_bytes() for p in placed})
        assert [s.scan for s in output_read.read(root).scans] == (
            ["12", "14", "16"] if record.exists() else ["12", "16"])
        seen.add((bool(folders), bool(placed), record.exists()))
        if record.exists():
            continue
        if placed:
            before = snapshot(root)
            with pytest.raises(output.RefusedError, match="move them away") as caught:
                second_save(root)
            assert all(p.relative_to(func).as_posix() in str(caught.value) for p in placed)
            assert snapshot(root) == before
            for path in placed:
                path.unlink()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert second_save(root) == record
    assert at > 40 and seen >= {(False, False, False), (True, False, False), (True, True, False),
                                (True, True, True)}


@pytest.mark.parametrize("source", [
    {}, {"reco_id": 2}, {"scan_id": None, "reco_id": None, "name": "a b.nii.gz"}])
def test_files_without_a_record_are_found_by_the_scan(tmp_path, monkeypatch, source):
    """A kill between any two renames; then the same scan under another run, task and acq."""
    others = [output.Entities("rest", 5), output.Entities("stim", 1, "fast")]
    seen = 0
    for at in range(1, 100):
        root = tmp_path / str(at)
        count = [0]

        def rename(old, new):
            count[0] += 1
            if count[0] == at:
                raise Killed
            os.rename(old, new)

        with monkeypatch.context() as patch:
            patch.setattr(output, "os", SimpleNamespace(**dict(vars(os), rename=rename)))
            patch.setattr(output._Call, "clear", lambda call: None)
            try:
                save(root, provenance=source)
                break
            except Killed:
                pass
        left = [p for p in root.rglob("sub-01_*") if p.is_file() and output._TMP not in str(p)]
        before = snapshot(root)
        if not left:
            continue
        seen += 1
        for entities in others:
            with pytest.raises(output.RefusedError, match="move them away") as caught:
                save(root, entities=entities, provenance=source, qc=())
            assert all(p.name in str(caught.value) for p in left)
            assert snapshot(root) == before
        # the same name in another session is another scan, and so is another number in this one
        with pytest.warns(UserWarning, match="not touched"):
            save(root, who=output.Labels("01", "02"), entities=others[0], provenance=source, qc=())
        with pytest.warns(UserWarning, match="not touched"):
            save(root, scan=99, entities=others[0], qc=())
    assert seen > 10


def test_what_cannot_be_removed_is_named(tmp_path, monkeypatch):
    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "not permitted", str(path))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rmdir", refuse)
        with pytest.warns(UserWarning, match="could not be removed.*" + output._TMP):
            assert save(tmp_path).is_file()
    (folder,) = tmp_folders(tmp_path)
    assert folder.name in small_save(tmp_path)[0] and folder.is_dir()


FUNC = "sub-01/ses-01/func"


@pytest.mark.parametrize("name", [
    ".brkraw-fmri-abcdefgh/notes.txt", ".brkraw-fmri-abcdefgh/sub-01/journal.json",
    ".brkraw-fmri-save/made-by-brkraw-fmri.txt", "notes.txt", "sub-01/notes.txt",
    f"{FUNC}/notes.txt", f"{FUNC}/figures/a.png", f"{FUNC}/mine/notes.txt",
    f"{FUNC}/sub-01_ses-01_task-rest_run-9_bold.nii.gz"])
def test_a_file_of_the_user_is_left(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("mine", encoding="utf-8")
    said = small_save(tmp_path)
    small_save(tmp_path, 4)
    output.write_session(tmp_path, {"version": 1, "scans": []})
    output.summary(tmp_path)
    assert path.read_text(encoding="utf-8") == "mine"
    assert bool(said) == ("abcdefgh" in name or "run-9" in name)


def test_files_that_appear_during_a_save_are_left(tmp_path):
    """One in the folder of the call is named; one in the place of a result refuses the save."""
    name = f"{output.stem(WHO, REST)}_a.txt"
    late = tmp_path / "out" / FUNC / f"{output.stem(WHO, REST)}_desc-settings_log.txt"

    def write(path):
        path.write_text("a", encoding="utf-8")
        path.with_name("notes.txt").write_text("mine", encoding="utf-8")

    def write_late(path):
        path.write_text("a", encoding="utf-8")
        late.parent.mkdir(parents=True)
        late.write_text("mine", encoding="utf-8")

    with pytest.raises(output.RefusedError, match="not overwritten.*settings_log"):
        save(tmp_path / "out", steps={"2_preprocess": {"files": {name: write_late}}})
    assert late.read_text(encoding="utf-8") == "mine"
    assert [p.name for p in late.parent.iterdir()] == [late.name]
    assert not tmp_folders(tmp_path / "out")
    late.unlink()
    with pytest.warns(UserWarning, match="could not be removed"):
        done = save(tmp_path / "out", steps={"2_preprocess": {"files": {name: write}}})
    assert load(done)["steps"]["2_preprocess"]["files"] == [name]
    (folder,) = tmp_folders(tmp_path / "out")
    assert snapshot(folder) == {"notes.txt": b"mine"}


def test_a_failed_save_leaves_what_took_the_place_of_its_file(tmp_path, monkeypatch):
    real = os.rename

    def rename(source, target):
        if str(target).endswith(output._PROVENANCE):  # the last one: the user is faster
            (Path(target).parent / f"{output.stem(WHO, REST)}_motion.tsv").write_bytes(b"mine")
            raise OSError(5, "failed", str(target))
        real(source, target)

    monkeypatch.setattr(output, "os", SimpleNamespace(**dict(vars(os), rename=rename)))
    with pytest.raises(OSError, match="failed"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save(tmp_path)
    left = {n: c for n, c in snapshot(tmp_path).items() if c is not None}
    assert left == {f"{FUNC}/{output.stem(WHO, REST)}_motion.tsv": b"mine"}


def user_at_vacated_name(patch, at, fail=0):
    """After the rename number ``at`` out of the folder of a call the user makes a file of the old name.

    The rename number ``fail`` fails. Returns the list that the path of the file is added to.
    """
    count, made = [0], []

    def step(real):
        def call(source, target):
            if output._TMP not in str(source):  # an edited table that is put aside
                return real(source, target)
            count[0] += 1
            if count[0] == fail:
                raise OSError(5, "failed", str(target))
            real(source, target)
            if count[0] == at:
                made.append(Path(source))
                made[0].write_bytes(b"mine")
        return call

    patch.setattr(output, "os", SimpleNamespace(**dict(
        vars(os), rename=step(os.rename), replace=step(os.replace))))
    return made


@pytest.mark.parametrize("fail", [True, False])
def test_a_user_file_at_a_vacated_name_is_left(tmp_path, monkeypatch, fail):
    """A name in the folder of a call that was renamed away is not the call's any more."""
    seen = set()
    for at in range(1, 100):
        root = tmp_path / str(at)
        with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            made = user_at_vacated_name(patch, at, at + 1 if fail else 0)
            try:
                second_save(root)
                saved = True
            except OSError:
                saved = False
        if not made:
            break
        (folder,) = tmp_folders(root)
        left = {n: c for n, c in snapshot(folder).items() if c is not None}
        assert left == {made[0].relative_to(folder).as_posix(): b"mine"}
        assert any("could not be removed" in str(w.message) and folder.name in str(w.message)
                   for w in said)
        assert bool(output_read.read(root).scans) == saved
        assert saved or not list(root.glob("sub-*"))
        seen.add((made[0].name, saved))
    names = {name for name, _ in seen}
    assert {"dataset_description.json", "history.tsv", output._TABLES} <= names and at > 10
    assert {saved for _, saved in seen} == ({True, False} if fail else {True})


def test_a_user_file_at_the_vacated_name_of_the_session_is_left(tmp_path, monkeypatch):
    with monkeypatch.context() as patch, pytest.warns(UserWarning, match="could not be removed"):
        made = user_at_vacated_name(patch, 1)
        output.write_session(tmp_path, {"version": 1, "scans": []})
    assert made[0].name == "session.json" and made[0].read_bytes() == b"mine"


def test_a_failed_writer_does_not_take_a_changed_file_along(tmp_path):
    """A file of the call that the user wrote anew before the error is the user's."""
    base = output.stem(WHO, REST)

    def fail(path):
        first = path.with_name(f"{base}_a.txt")
        first.unlink()
        first.write_bytes(b"a file of the user")
        path.write_bytes(b"half")
        raise RuntimeError("stop")

    steps = {"2_preprocess": {"files": {f"{base}_a.txt": "a", f"{base}_b.bin": fail}}}
    with pytest.raises(RuntimeError), pytest.warns(UserWarning, match="could not be removed"):
        save(tmp_path, steps=steps)
    (folder,) = tmp_folders(tmp_path)
    assert snapshot(folder) == {f"{base}_a.txt": b"a file of the user"}


def ours(**changes):
    """The content of the file that keeps the sha256 of the tables, with ``changes``."""
    data = {"written_by": "brkraw_fmri.output", "format": 1,
            "history.tsv": ["sha256:" + "0" * 64], "summary.tsv": ["sha256:" + "0" * 64], **changes}
    return json.dumps({key: value for key, value in data.items() if value is not None}).encode()


FOREIGN = [b'{"notes": []}', b"{}", b"[]", b"", b"mine\n", b"\xff", b'{"history.tsv": []}',
           ours(written_by=None), ours(written_by="me"), ours(format=2), ours(format=True),
           ours(format=None), ours(notes=[]), ours(**{"summary.tsv": None}),
           ours(**{"history.tsv": []}), ours(**{"history.tsv": "sha256:" + "0" * 64}),
           ours(**{"history.tsv": [1]}), ours(**{"history.tsv": ["mine"]})]


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("content", FOREIGN)
def test_a_tables_file_of_the_user_is_never_replaced(tmp_path, content, first):
    path = tmp_path / output._TABLES
    if not first:
        save(tmp_path, scan=12)
        (tmp_path / "summary.tsv").write_bytes(b"my own table\n")
    kept = path.read_bytes() if path.exists() else None
    path.write_bytes(content)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.tsv")}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        done = save(tmp_path, scan=14, entities=SECOND)
    assert done.is_file() and len(output_read.read(tmp_path).scans) == (1 if first else 2)
    (text,) = [str(w.message) for w in said if w.category is UserWarning]
    assert "the scan is saved" in text and str(path) in text
    with pytest.raises(output.RefusedError, match="left untouched.*" + output._TABLES):
        output.summary(tmp_path)
    assert path.read_bytes() == content and not tmp_folders(tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.tsv")} == before
    path.unlink()
    if kept is not None:
        path.write_bytes(kept)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the edited table is renamed
        output.summary(tmp_path)
    assert len(output.read_history(tmp_path).rows) == (1 if first else 2)
    assert first or [p.read_bytes() for p in tmp_path.glob("*-edited-*")] == [b"my own table\n"]


def test_our_mark_is_what_is_written(tmp_path):
    save(tmp_path)
    data = load(tmp_path / output._TABLES)
    assert list(data) == ["written_by", "format", "history.tsv", "summary.tsv"]
    assert (data["written_by"], data["format"]) == ("brkraw_fmri.output", 1)
    (tmp_path / output._TABLES).write_bytes(ours())
    assert set(output._known_tables(tmp_path)) == {"history.tsv", "summary.tsv"}


@pytest.mark.parametrize("name", ["history.tsv", output._TABLES, "session.json"])
def test_a_file_that_changes_while_it_is_replaced_is_left(tmp_path, monkeypatch, name):
    """The user writes it after this module looked at it."""
    save(tmp_path)
    output.write_session(tmp_path, {"version": 1, "scans": []})
    real = output._Call.write

    def write(call, given, text):
        if given == name:
            (tmp_path / name).write_bytes(b"mine")
        return real(call, given, text)

    with monkeypatch.context() as patch:
        patch.setattr(output._Call, "write", write)
        with pytest.raises(output.RefusedError, match="left untouched.*" + name):
            if name == "session.json":
                output.write_session(tmp_path, {"version": 1, "scans": []})
            else:
                output.summary(tmp_path)
    assert (tmp_path / name).read_bytes() == b"mine" and not tmp_folders(tmp_path)


def test_foreign_content_is_left(tmp_path):
    base = output.stem(WHO, REST)
    func = tmp_path / "a" / "sub-01" / "ses-01" / "func"
    func.mkdir(parents=True)
    (func / f"{base}_desc-brain_mask.nii.gz").write_text("mine", encoding="utf-8")
    before = snapshot(tmp_path / "a")
    with pytest.raises(output.RefusedError, match="desc-brain_mask"):
        save(tmp_path / "a")
    assert snapshot(tmp_path / "a") == before

    for name, content in (("dataset_description.json", "mine"), ("history.tsv", "mine\n"),
                          ("summary.tsv", "mine\n")):
        root = tmp_path / name.split(".")[0]
        root.mkdir()
        (root / name).write_text(content, encoding="utf-8")
        with pytest.raises(output.RefusedError):
            save(root)
        assert snapshot(root) == {name: content.encode()}


@pytest.mark.parametrize("name", ["history.tsv", "summary.tsv"])
@pytest.mark.parametrize("start", [b"", b"\n", b"\r\n", b"\n\n", b"  \n", b" \t ",
                                   b"\xef\xbb\xbf", b"\xef\xbb\xbf\n"])
@pytest.mark.parametrize("rest", [b"", b"subject\tage\n01\t9\n"])
def test_a_table_of_the_user_with_an_empty_start_is_left(tmp_path, name, start, rest):
    (tmp_path / name).write_bytes(start + rest)
    for write in (save, output.summary):
        with pytest.raises(output.RefusedError, match=f"left untouched.*{name}"):
            write(tmp_path)
        assert snapshot(tmp_path) == {name: start + rest}


@pytest.mark.parametrize("name, columns", [("history.tsv", output._HISTORY_COLUMNS),
                                           ("summary.tsv", output._SUMMARY_FIRST)])
def test_the_columns_of_our_tables_are_compared_whole(tmp_path, name, columns):
    mine = [[*columns[:-1], columns[-1] + "_notes"], [*columns[:-1], columns[-1] + " "],
            columns[:-1], [*columns[1:], columns[0]]]
    for head in mine:
        content = ("\t".join(head) + "\n1\n").encode()
        (tmp_path / name).write_bytes(content)
        for write in (save, output.summary):
            with pytest.raises(output.RefusedError, match=f"left untouched.*{name}"):
                write(tmp_path)
            assert snapshot(tmp_path) == {name: content}
    for more in ([], ["acq"]):  # ours: the file with the sha256 is gone
        root = tmp_path / f"ours{len(more)}"
        root.mkdir()
        (root / name).write_text("\t".join([*columns, *more]) + "\r\n", encoding="utf-8")
        with pytest.warns(UserWarning, match=f"{name} was changed"):
            save(root)


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("name", [
    ".", "sub-01", "sub-01/ses-01", FUNC, f"{FUNC}/figures", "history.tsv", "summary.tsv",
    ".bidsignore", "dataset_description.json", output._TABLES, output._LOCK])
def test_a_link_in_the_place_of_a_target_is_refused_by_name(tmp_path, name, first):
    outside, root = tmp_path / "outside", tmp_path / "out"
    is_file = Path(name).suffix != ""
    if is_file:
        outside.write_bytes(b"")
    else:
        outside.mkdir()
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not first and name != ".":
        (root / output._LOCK).touch()
        if name == output._LOCK:
            path.unlink()
    path.symlink_to(outside, target_is_directory=not is_file)
    before = snapshot(tmp_path)
    with pytest.raises(output.RefusedError) as caught:
        save(root)
    assert "link" in str(caught.value) and str(path) in str(caught.value)
    assert snapshot(tmp_path) == before and path.is_symlink()
    assert outside.stat().st_size == 0 if is_file else not list(outside.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_linked_session_file_is_refused(tmp_path):
    (tmp_path / "mine.json").write_text('{"version": 1, "scans": []}', encoding="utf-8")
    (tmp_path / "session.json").symlink_to(tmp_path / "mine.json")
    with pytest.raises(output.RefusedError, match="link.*session.json"):
        output.write_session(tmp_path, {"version": 1, "scans": []})
    assert (tmp_path / "session.json").is_symlink()


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("link, target", [("sub-02", "sub-01"), ("sub-01/ses-02", "sub-01/ses-01"),
                                          ("sub-01/func", "sub-01/ses-01/func")])
def test_what_is_behind_a_link_is_not_listed(tmp_path, link, target):
    other, root = tmp_path / "other", tmp_path / "out"
    save(other, scan=99, entities=SECOND)
    save(root)
    (root / link).symlink_to(other / target, target_is_directory=True)
    before = snapshot(other)
    save(root, scan=14, entities=output.Entities("rest", 3))
    output.summary(root)
    assert [r["scan_id"] for r in output.read_history(root).rows] == ["12", "14"]
    assert {r["scan_id"] for r in table(root / "summary.tsv")} == {"12", "14"}
    got = output_read.read(root)
    assert [s.scan for s in got.scans] == ["12", "14"] and got.others == []
    assert snapshot(other) == before


def test_saves_from_two_processes(tmp_path):
    code = ("import sys\nfrom brkraw_fmri import output\nsys.stdin.readline()\n"
            "for i in range(int(sys.argv[2]), int(sys.argv[2]) + 15):\n"
            "    who, e = output.labels('01'), output.Entities('rest', i)\n"
            "    name = output.stem(who, e) + '_a.txt'\n"
            "    output.save_scan(sys.argv[1], who, e, {'2_preprocess': {'files': {name: 'a'}}},\n"
            "                     {'scan_id': i, 'reco_id': 1, 'mode': 'rest'}, 'log')\n")
    env = dict(os.environ, PYTHONPATH=str(Path(output.__file__).parents[1]))
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), start],
                              stdin=subprocess.PIPE, env=env) for start in ("100", "200")]
    for proc in procs:
        proc.stdin.write(b"go\n")
        proc.stdin.flush()
    for proc in procs:
        proc.communicate(timeout=300)
        assert proc.returncode == 0
    got = output.read_history(tmp_path)
    assert not got.damaged and len(got.rows) == 30
    assert len(table(tmp_path / "summary.tsv")) == 30


def test_two_processes_in_new_folders(tmp_path, rounds=60):
    """The same scan, two scans, or a scan and session.json at the same moment."""
    code = ("import sys\nfrom brkraw_fmri import output\nroot, me = sys.argv[1], int(sys.argv[2])\n"
            "for line in sys.stdin:\n"
            "    i = int(line)\n"
            "    n, folder = (12 + me if i % 3 else 12), f'{root}/a{i}/b/out'\n"
            "    who, e = output.labels('01'), output.Entities('rest', n)\n"
            "    name, got = output.stem(who, e), 'saved'\n"
            "    files = {name + '_a.txt': 'a', 'figures/' + name + '_b.txt': 'b'}\n"
            "    try:\n"
            "        if me and i % 3 == 2:\n"
            "            output.write_session(folder, {'version': 1, 'scans': []})\n"
            "        else:\n"
            "            output.save_scan(folder, who, e, {'2_preprocess': {'files': files}},\n"
            "                             {'scan_id': n, 'reco_id': 1, 'mode': 'rest'}, 'log')\n"
            "    except output.RefusedError as exc:\n"
            "        got = str(exc)[:13]\n"
            "    print(got, flush=True)\n")
    env = dict(os.environ, PYTHONPATH=str(Path(output.__file__).parents[1]))
    procs = [subprocess.Popen([sys.executable, "-W", "error", "-c", code, str(tmp_path), me],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
             for me in ("0", "1")]
    for i in range(rounds):
        for proc in procs:
            proc.stdin.write(f"{i}\n")
            proc.stdin.flush()
        got = sorted(proc.stdout.readline().strip() for proc in procs)
        assert got == (["saved", "saved"] if i % 3 else ["already saved", "saved"]), i
        root = tmp_path / f"a{i}" / "b" / "out"
        due = {0: ["12"], 1: ["12", "13"], 2: ["12"]}[i % 3]
        result = output_read.read(root)
        assert [s.scan for s in result.scans] == due and not result.others
        assert sorted(r["scan_id"] for r in output.read_history(root).rows) == due
        assert (root / "session.json").exists() == (i % 3 == 2) and not tmp_folders(root)
    for proc in procs:
        proc.communicate(timeout=60)
        assert proc.returncode == 0


def test_the_lock_file_stays_as_it_is(tmp_path):
    """All writers use it, none removes, empties or replaces it."""
    path = tmp_path / output._LOCK
    path.write_bytes(b"")
    first = path.stat()
    for write in (lambda: output.write_dataset_description(tmp_path), lambda: save(tmp_path),
                  lambda: output.summary(tmp_path), lambda: small_save(tmp_path),
                  lambda: output.write_session(tmp_path, {"version": 1, "scans": []})):
        with output._locked(tmp_path):
            thread = threading.Thread(target=write)
            thread.start()
            thread.join(0.1)
            assert thread.is_alive()  # waits
        thread.join()
        now = path.stat()
        assert (now.st_ino, now.st_size, now.st_mtime_ns) == (
            first.st_ino, 0, first.st_mtime_ns)
    path.write_bytes(b"mine")
    small_save(tmp_path, 5)
    assert path.read_bytes() == b"mine"


def test_the_first_look_may_meet_a_save_half_done(tmp_path, monkeypatch):
    """Files in place without a record are the other writer's, who finishes while this one waits."""
    save(tmp_path)
    real, held = output._check_saved, []

    def check(*args):
        held.append(output._THREAD_LOCKS[os.path.realpath(tmp_path)].locked())
        if not held[-1]:
            raise output.RefusedError("without a record")
        real(*args)

    monkeypatch.setattr(output, "_check_saved", check)
    small_save(tmp_path)
    assert held == [False, True]


def test_saves_from_threads(tmp_path):
    errors = []

    def one(i):
        try:
            save(tmp_path, scan=i, entities=output.Entities("rest", i), qc=())
        except Exception as exc:  # reported by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(1, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(output.read_history(tmp_path).rows) == 6


def test_settings_hash():
    text = b'{"inputs":{"series":"sha256:ab"},"settings":{"a":1,"b":[0.5,true,null]}}'
    expected = hashlib.sha256(text).hexdigest()[:12]
    inputs = {"series": "sha256:ab"}
    assert output.settings_hash({"a": 1, "b": [0.5, True, None]}, inputs) == expected
    assert output.settings_hash(
        {"b": (np.float64(0.5), np.bool_(True), None), "a": np.int16(1)}, inputs) == expected
    assert output.settings_hash({"a": 2}, inputs) != expected
    for bad in (float("nan"), np.float32("nan"), float("inf")):
        with pytest.raises(output.OutputError):
            output.settings_hash({"a": bad}, {})


# -- history and session ----------------------------------------------------------

def test_an_edited_table_is_renamed(tmp_path):
    save(tmp_path, scan=12)
    history, summary = tmp_path / "history.tsv", tmp_path / "summary.tsv"
    clean = history.read_bytes(), summary.read_bytes()
    mine = clean[0] + b"broken\tline\n\xff\xfe\r\n\ncut", b"my own\ttable\n"
    history.write_bytes(mine[0])
    assert [n for n, _ in output.read_history(tmp_path).damaged] == [3, 4, 6]
    summary.write_bytes(mine[1])  # also with another first line: it was ours
    with pytest.warns(UserWarning, match="history.tsv was changed .*history-edited-"):
        output.summary(tmp_path)
    assert (history.read_bytes(), summary.read_bytes()) == clean
    for name, content in zip(("history", "summary"), mine):
        (kept,) = tmp_path.glob(f"{name}-edited-*.tsv")
        assert kept.read_bytes() == content
    before = snapshot(tmp_path)
    with warnings.catch_warnings():  # said once
        warnings.simplefilter("error")
        output.summary(tmp_path)
        assert snapshot(tmp_path) == before
        save(tmp_path, scan=14, entities=SECOND)
    for text in (b"one", b"two", b"three"):  # in one second: none replaces another
        history.write_bytes(text)
        with pytest.warns(UserWarning, match="history-edited-"):
            output.summary(tmp_path)
    kept = [p.read_bytes() for p in tmp_path.glob("history-edited-*.tsv")]
    assert sorted(kept) == sorted([mine[0], b"one", b"two", b"three"])


def test_a_table_that_was_not_replaced_yet_is_not_an_edited_one(tmp_path, monkeypatch):
    """The save was killed between keeping the sha256 of the new tables and writing them."""
    save(tmp_path)
    real = output._Call.write

    def write(call, name, text):
        if name == "history.tsv":
            raise Killed
        return real(call, name, text)

    with monkeypatch.context() as patch:
        patch.setattr(output._Call, "write", write)
        with pytest.raises(Killed):
            save(tmp_path, scan=14, entities=SECOND)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        output.summary(tmp_path)
    assert len(output.read_history(tmp_path).rows) == 2
    assert not list(tmp_path.glob("*-edited-*"))


def test_deleted_tables_come_back_the_same(tmp_path):
    save(tmp_path, scan=12)
    save(tmp_path, scan=3, entities=output.Entities("rest", 2))
    before = snapshot(tmp_path)
    for name in ("history.tsv", "summary.tsv"):
        (tmp_path / name).unlink()
    output.summary(tmp_path)
    assert snapshot(tmp_path) == before
    assert [r["scan_id"] for r in output.read_history(tmp_path).rows] == ["12", "3"]
    with pytest.raises(output.OutputError, match="no such folder"):
        output.summary(tmp_path / "none")
    other = tmp_path / "other"
    other.mkdir()
    for name in ("summary.tsv", output._TABLES):
        (other / name).write_text("mine\n", encoding="utf-8")
        with pytest.raises(output.RefusedError, match="left untouched"):
            output.summary(other)
        assert snapshot(other) == {name: b"mine\n"}
        (other / name).unlink()


def test_session(tmp_path):
    assert output.read_session(tmp_path) == {"version": 1, "scans": []}
    entry = {"scan_id": 15, "reco_id": 1, "mode": "rest", "ticked": True}
    output.write_session(tmp_path, {"version": 1, "extra": 3, "scans": [dict(entry, own="k")]})
    output.write_session(tmp_path, {"version": 1, "scans": [dict(entry, ticked=False)]})
    got = output.read_session(tmp_path)
    assert got["extra"] == 3 and got["scans"] == [dict(entry, ticked=False, own="k")]
    with pytest.raises(output.SessionError):
        output.write_session(tmp_path, {"version": 2, "scans": []})
    path = tmp_path / "session.json"
    for text in ('{"version": 2, "scans": []}', "not json", '{"version": 1}'):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(output.SessionError):
            output.read_session(tmp_path)
        with pytest.raises(output.SessionError):
            output.write_session(tmp_path, {"version": 1, "scans": []})
        assert path.read_text(encoding="utf-8") == text
    assert sorted(p.name for p in tmp_path.iterdir()) == [output._LOCK, "session.json"]


# -- names, description, summary --------------------------------------------------

@pytest.mark.parametrize("kind,parts,expected", [
    ("mask", {}, "b_desc-brain_mask.nii.gz"),
    ("atlas", {"atlas": "SIGMA v2"}, "b_atlas-SIGMAv2_dseg.nii.gz"),
    ("atlas", {"atlas": "a", "ext": "tsv"}, "b_atlas-a_dseg.tsv"),
    ("xfm", {"source": "bold", "template": "T_1", "ext": "txt"}, "b_from-bold_to-T1_mode-image_xfm.txt"),
    ("xfm", {"source": "anat", "template": "T", "ext": "nii.gz", "reverse": True},
     "b_from-T_to-anat_mode-image_xfm.nii.gz"),
    ("preproc", {}, "b_desc-preproc_bold.nii.gz"),
    ("clean", {}, "b_desc-clean_bold.nii.gz"),
    ("confounds", {}, "b_desc-confounds_timeseries.tsv"),
    ("events", {}, "b_events.tsv"),
    ("motion", {}, "b_motion.tsv"),
    ("statmap", {"contrast": "a>b", "stat": "z"}, "b_contrast-ab_stat-z_statmap.nii.gz"),
    ("perievent-bold", {}, "b_desc-perievent_bold.nii.gz"),
    ("perievent-timeseries", {}, "b_desc-perievent_timeseries.tsv"),
    ("restmap", {"metric": "reho"}, "b_desc-reho_map.nii.gz"),
    ("restmap", {"metric": "seed", "name": "S1 left", "gsr": True}, "b_desc-seedS1leftGsr_map.nii.gz"),
    ("relmat", {"atlas": "a", "measure": "partial", "gsr": True}, "b_atlas-a_desc-partialGsr_relmat.tsv"),
    ("specificity", {"ext": "json"}, "b_desc-specificity.json"),
    ("ica-components", {}, "b_desc-ica_components.nii.gz"),
    ("ica-timeseries", {}, "b_desc-ica_timeseries.tsv"),
    ("ica-labels", {}, "b_desc-ica_labels.tsv"),
    ("denoised", {}, "b_desc-denoised_bold.nii.gz"),
    ("dynfc", {"atlas": "a"}, "b_atlas-a_desc-dynfc.tsv"),
    ("graph", {"atlas": "a"}, "b_atlas-a_desc-graph.tsv"),
    ("lag-map", {}, "b_desc-lag_map.nii.gz"),
    ("lagpeak-map", {}, "b_desc-lagpeak_map.nii.gz"),
    ("spectra", {}, "b_desc-spectra.tsv"),
    ("report", {"ext": "pdf"}, "b_desc-report.pdf"),
    ("qc", {"stage": "before"}, "b_desc-qcbefore_qc.json"),
    ("qc", {"stage": "after"}, "b_desc-qcafter_qc.json"),
    ("page", {"stage": "after", "name": "t SNR"}, "figures/b_desc-qcafter_tSNR.png"),
])
def test_file_names(kind, parts, expected):
    assert output.file_name("b", kind, **parts) == expected


def test_file_name_refusals():
    for kind, parts in (("nope", {}), ("atlas", {}), ("atlas", {"atlas": "--"}), ("qc", {}),
                        ("qc", {"stage": "during"}), ("mask", {"atlas": "a"}),
                        ("statmap", {"contrast": "a", "stat": "f"})):
        with pytest.raises(output.OutputError):
            output.file_name("b", kind, **parts)
    with pytest.raises(output.OutputError):
        output.file_name("../b", "mask")


def test_existing_description_is_not_changed(tmp_path):
    path = output.write_dataset_description(tmp_path)
    data = load(path)
    data["Name"] = "mine"
    path.write_text(json.dumps(data), encoding="utf-8")
    save(tmp_path)
    assert load(path)["Name"] == "mine"


def test_summary_leaves_out_the_numbers_of_a_changed_report(tmp_path):
    save(tmp_path)
    name = output.file_name(output.stem(WHO, REST), "qc", stage="after")
    (tmp_path / "sub-01" / "ses-01" / "func" / name).write_text('{"fd_mean": 9}', encoding="utf-8")
    rows = table(output.summary(tmp_path))
    assert [(r["qc_stage"], r["3_qc.fd_mean"]) for r in rows] == [("before", "0.1"), ("after", "n/a")]


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_summary_leaves_out_the_numbers_of_a_linked_report(tmp_path):
    root, outside = tmp_path / "out", tmp_path / "outside.json"
    save(root)
    path = root / FUNC / output.file_name(output.stem(WHO, REST), "qc", stage="after")
    path.rename(outside)  # the saved content, thus the right hash
    path.symlink_to(outside)
    rows = table(output.summary(root))
    assert [(r["qc_stage"], r["3_qc.fd_mean"]) for r in rows] == [("before", "0.1"), ("after", "n/a")]


# -- one way to open a file of a results folder ------------------------------------------

#: What opens a file otherwise than by output._open_in, and why it may.
OPENS = {
    ("output", "_open_in", "open"): "the one way",
    ("output", "_open_in", "load"): "the one way, for an image",
    ("output", "_sha256_input", "open"): "reads the inputs of the user, which may be links",
    ("output", "output_places", "is_zipfile"): "looks at the study of the user",
    ("output", "_locked", "open"): "the lock file, never read",
    ("output", "write", "open"): "makes a new file",
}


def test_every_file_of_a_results_folder_is_opened_in_one_way():
    names = {"open", "fdopen", "read_text", "read_bytes", "load", "loadtxt", "genfromtxt",
             "fromfile", "memmap", "is_zipfile", "ZipFile"}
    found = set()

    def walk(node, module, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        name = getattr(node, "attr", None) or getattr(node, "id", None)
        if name in names:  # also when it is handed on without a call
            found.add((module, function, name))
        for child in ast.iter_child_nodes(node):
            walk(child, module, function)

    for module in (output, output_read):
        source = Path(module.__file__).read_text(encoding="utf-8")
        walk(ast.parse(source), module.__name__.rsplit(".", 1)[-1], None)
    assert found == set(OPENS)


# -- the raw data -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["study", "\u00e9tude_\u03b1 " + "n" * 180])
def test_raw_data_are_untouched(tmp_path, name):
    study = make_study(tmp_path, name)
    before = snapshot(study)
    root = output.study_root(study).path
    inputs = {"series": study / "12" / "pdata" / "1" / "2dseq", "method": study / "12" / "method"}
    save(root, inputs=inputs)
    save(root, scan=14, entities=SECOND, inputs=inputs)
    output.write_session(root, {"version": 1, "scans": []})
    output.summary(root)
    assert snapshot(study) == before


def test_long_zip_name_is_reported(tmp_path):
    archive = tmp_path / ("n" * 250 + ".zip")
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("subject", "x")
    with pytest.raises(output.NotWritableError, match="_derivatives"):
        output.study_root(archive)


# -- random orders against a reference model ----------------------------------------

class Fault(AssertionError):
    """The disk, the reader or a table is not what the model says; ``label`` groups faults."""

    def __init__(self, label, detail=""):
        super().__init__(f"{label}: {detail}")
        self.label = label


class Killed(BaseException):
    """The process is gone: nothing after it is written, removed or put back."""


@dataclass
class Saved:
    """What one save must have left."""

    func: str
    base: str
    source: tuple  # an entry of SOURCES
    slot: tuple    # labels and entities
    key: tuple     # mode, setting and content of the inputs
    record: dict   # the session record
    inputs: dict
    numbers: dict  # QC stage -> fd_mean
    names: set     # below func/
    texts: dict    # exact bytes of the files that are given as text
    value: int     # of the voxels of the mask
    disk: dict = field(default_factory=dict)


@dataclass
class Place:
    """One result folder: the saved scans are the truth, everything else follows from them."""

    saves: dict = field(default_factory=dict)  # (func, base) -> Saved
    edited: list = field(default_factory=list)  # content of tables that the user changed
    gone: set = field(default_factory=set)     # tables that were deleted
    behind: bool = False  # the tables may lack the last save
    #: path -> content of files of the user and of killed saves (None: an empty folder): never
    #: changed by anything but the user
    left: dict = field(default_factory=dict)
    killed: set = field(default_factory=set)  # (func, source) of saves with files in ``left``


TABLES = ("history.tsv", "summary.tsv")
TOPS = {".bidsignore", "dataset_description.json", output._TABLES, *TABLES}
SOURCES = [("scan", 12, 1), ("scan", 12, 2), ("scan", 3, 1), ("name", "12.nii.gz"),
           ("name", "0012.nii.gz"), ("name", "a b.v1.nii"), ("name", "scan 3.nii.gz"),
           ("name", "x.nii.nii.gz")]
NAMES = [output.Entities("rest", 1), output.Entities("rest", 2), output.Entities("stim", 1, "fast"),
         output.Entities("rest")]
WHOS = [output.Labels("01"), output.Labels("01", "02")]
ODD = ["12.txt", "a b..c.txt", "desc-x.y_1 2.dat", "3.nii.gz.txt", "desc-qcafter_12.png"]


class World:
    """A study with its result folders, and the model of what must be in them."""

    def __init__(self, folder, seed):
        self.rng = random.Random(seed)
        self.home = Path(folder) / "0"
        self.raw = Path(folder) / "raw"
        self.home.mkdir()
        self.raw.mkdir()
        self.inputs = {"series": self.raw / "in put.v1.bin", "mask": self.raw / "12"}
        for name, path in self.inputs.items():
            path.write_text(f"{name} 0", encoding="utf-8")
        for source in SOURCES:
            if source[0] == "name":
                (self.raw / source[1]).write_text(source[1], encoding="utf-8")
        self.places = {"out": Place(), "out-A": Place(), "my results": Place()}
        self.raw_disk = disk(self.raw)
        self.serial, self.copies, self.writes = 0, 0, 40
        self.log = []

    def root(self, where):
        return self.home / where

    def new_session(self, source, mode):
        if source[0] == "name":
            return session.Session(self.raw / source[1], mode=mode)
        return session.Session({"dataset_path": "/d/s", "scan_id": source[1], "reco_id": source[2],
                                "visu_uid": "1.%d.%d" % source[1:]}, mode=mode)

    # what is asked for

    def request(self, where=None, source=None, smooth=None, slot=None):
        rng = self.rng
        self.serial += 1
        n = self.serial
        source = source or rng.choice(SOURCES)
        who, entities = slot = slot or (rng.choice(WHOS), rng.choice(NAMES))
        smooth = smooth or rng.choice([1, 2, 3])
        mode = "rest" if entities.task == "rest" else "task"
        given = dict(self.inputs)
        ran = self.new_session(source, mode)
        assert ran.finish(ran.start("preprocess", settings={"smooth": smooth}, inputs=given))
        record = ran.record("preprocess")
        base = output.stem(who, entities)
        func = f"sub-{who.subject}/" + (f"ses-{who.session}/" if who.session else "") + "func"

        def name(kind, **parts):
            return output.file_name(base, kind, **parts)

        odd, page = f"{base}_{rng.choice(ODD)}", name("page", stage="after")
        stages = ("before", "after") if smooth == 3 else ("after",)
        reports = {name("qc", stage=s): '{"fd_mean": %d.%d}' % (n, i) for i, s in enumerate(stages)}
        files = {
            "1_mask-atlas": {name("mask"): (np.full((2, 2, 2), n, np.int16), np.eye(4), {})},
            "2_preprocess": {name("confounds"): ([[n]], ["fd"])},
            "3_qc": dict(reports, **{page: lambda path: path.write_bytes(b"page %d" % n)}),
            "4_maps" if mode == "rest" else "4_glm": {odd: f"odd {n}"},
        }
        steps = {step: {"files": some, "settings": {"smooth": smooth}, "inputs": dict(given)}
                 for step, some in files.items()}
        steps["2_preprocess"]["settings"]["session"] = {"preprocess": record}
        steps["2_preprocess"]["state"] = "look at it"
        texts = {**reports, odd: f"odd {n}", page: f"page {n}", name("confounds"): f"fd\n{n}\n",
                 f"{base}_desc-settings_log.txt": f"run {n}\n"}
        saved = Saved(func, base, source, slot,
                      (mode, smooth, *(p.read_text(encoding="utf-8") for p in given.values())),
                      record, output.input_hashes(given),
                      {s: f"{n}.{i}" for i, s in enumerate(stages)},
                      {*texts, name("mask"), f"{base}_desc-brain_mask.json",
                       f"{base}_desc-settings_provenance.json"},
                      {k: v.encode() for k, v in texts.items()}, n)
        facts = ({"scan_id": source[1], "reco_id": source[2]} if source[0] == "scan"
                 else {"name": source[1]})
        facts.update(mode=mode, qc_runs={"before": None, "after": "run"})
        return SimpleNamespace(steps=steps, facts=facts, saved=saved, log=f"run {n}\n",
                               where=where or rng.choice(["out", *self.places]))

    def some_save(self):
        every = [(v, s) for v, p in self.places.items() for s in p.saves.values()]
        return self.rng.choice(every) if every else (None, None)

    def again(self, same, where=None):
        """The request of a saved scan once more, with the same or with any settings."""
        _, old = self.some_save()
        if old is None:
            return self.request()
        return self.request(where, old.source, old.key[1] if same else None, old.slot)

    def call(self, ask):
        return output.save_scan(self.root(ask.where), *ask.saved.slot, ask.steps, ask.facts,
                                ask.log)

    # what must come of it

    def saves(self):
        return {where: list(place.saves.values()) for where, place in self.places.items()}

    def refusal(self, ask, saves=None):
        """None when the save must succeed, else a word of the refusal that is due."""
        new = ask.saved
        here = [s for s in (saves or self.saves())[ask.where] if s.func == new.func]
        for old in here:
            if old.source == new.source:
                return "already saved: " if old.key == new.key else "choose another folder"
        if any(s.base == new.base for s in here):
            return "would both be"
        left = [n for n in self.places[ask.where].left if in_func(n) == new.func]
        if f"{new.func}/{new.base}{output._PROVENANCE}" in left:
            return "left untouched"  # a file of the user in the place of the record
        same = (new.func, new.source) in self.places[ask.where].killed
        return "move them away" if same or new.base in map(output._stem_of, left) else None

    def leavings(self, where):
        """What the next save must name."""
        place, out = self.places[where], set()
        for name in place.left:
            top = name.split("/")[0]
            if output._TMP_FOLDER.fullmatch(top):
                out.add(top)
            elif in_func(name) and output._stem_of(name):
                record = f"{in_func(name)}/{output._stem_of(name)}{output._PROVENANCE}"
                if (in_func(name), output._stem_of(name)) not in place.saves and record not in place.left:
                    out.add(name)
        return out

    def keep_left(self, where, before):
        """What is new and of no save is a leaving from now on, if it may be one."""
        root, place = self.root(where), self.places[where]
        ours = {f"{one.func}/{name}" for one in place.saves.values() for name in one.names}
        for name, raw in disk(root).items():
            if name in ours or name in before or name in TOPS or "-edited-" in name:
                continue
            if raw is not None and not output._TMP_FOLDER.fullmatch(name.split("/")[0]) and not (
                    in_func(name) and output._stem_of(name)):
                raise Fault("a leaving in another place", name)
            place.left[name] = raw

    def take(self, ask):
        """The save is done: into the model, after a look at what it wrote."""
        new, folder = ask.saved, self.root(ask.where) / ask.saved.func
        for name in new.names:
            if not (folder / name).is_file():
                raise Fault("a file of a save is not there", name)
            new.disk[name] = (folder / name).read_bytes()
        for name, content in new.texts.items():
            if new.disk[name] != content:
                raise Fault("a file has other content than it was given", name)
        mask = np.asarray(nib.load(str(folder / f"{new.base}_desc-brain_mask.nii.gz")).dataobj)
        if not (mask == new.value).all():
            raise Fault("an image has other values than it was given", new.base)
        place = self.places[ask.where]
        place.saves[new.func, new.base] = new
        place.gone, place.behind = set(), False

    def save(self, ask, word=None, label=None):
        """One save without a disturbance; ``word`` must be in the refusal when one is due."""
        due = word or self.refusal(ask)
        before, names = {v: disk(self.root(v)) for v in self.places}, self.leavings(ask.where)
        try:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                self.call(ask)
        except output.OutputError as exc:
            if due is None:
                raise Fault("refused without a reason", exc) from None
            if due not in str(exc):
                raise Fault("refused with another reason", f"{exc} (due: {due})") from None
        except Exception as exc:
            raise Fault(f"a raw error for {label or 'a save'}", repr(exc)) from None
        else:
            if due is not None:
                raise Fault(f"not refused: {label or due}")
            self.take(ask)
            del before[ask.where]
            said = [str(w.message) for w in said if "not touched" in str(w.message)]
            if len(said) != bool(names) or not all(n in said[0] for n in names):
                raise Fault("leavings are not named once", (names, said))
        for where, was in before.items():
            if disk(self.root(where)) != was:
                raise Fault("a refusal, or a save elsewhere, changed a folder", where)
        if not {p.name for p in self.home.iterdir()} <= set(self.places):
            raise Fault("a save made another folder", sorted(p.name for p in self.home.iterdir()))

    # the actions

    def do_save(self):
        self.save(self.request())

    def do_same_again(self):
        self.save(self.again(True))

    def do_other_settings(self):
        self.save(self.again(False))

    def do_replace(self):
        """Other settings into the folder that has the scan: never overwritten."""
        where, _ = self.some_save()
        self.save(self.again(False, where))

    def do_user_file(self):
        """The user puts a file anywhere, also where a save writes: it stays as it is."""
        where, slot = self.rng.choice(list(self.places)), (self.rng.choice(WHOS), self.rng.choice(NAMES))
        place, root = self.places[where], self.root(where)
        base = output.stem(*slot)
        func = base.split("_task-")[0].replace("_", "/") + "/func"
        tmp = [n.split("/")[0] for n in place.left if n.startswith(output._TMP)]
        folder = self.rng.choice(["", "sub-01/", f"{func}/", f"{func}/figures/", output._TMP + "a_b_c_d1/",
                                  ".brkraw-fmri-save/", *(f"{n}/" for n in tmp[:1] * 3)])
        name = self.rng.choice(["notes.txt", "mine/notes.txt", "journal.json", f"{base}_motion.tsv",
                                f"{base}_desc-brain_mask.nii.gz"])
        path = root / folder / name
        if (name.startswith("sub-") and folder.startswith("sub-") and in_func(folder + name) == func
                and (func, base) in place.saves) or path.exists():
            return  # an extra file of a saved scan: another test
        self.serial += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"mine {self.serial}", encoding="utf-8")
        self.log[-1] += f" ({where}/{folder}{name})"
        place.left[folder + name] = path.read_bytes()

    def do_clean_up(self):
        """The user removes what was left, and the save that was refused for it goes through."""
        where = self.rng.choice(list(self.places))
        place, root = self.places[where], self.root(where)
        for name, raw in place.left.items():
            if raw is not None:
                (root / name).unlink()
        place.left, place.killed = {}, set()
        for path in sorted(root.rglob("*"), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()

    def do_meanwhile(self):
        """A file of the user appears while a save runs, in its folder or where a result goes."""
        ask = self.request()
        due, root, before = self.refusal(ask), self.root(ask.where), disk(self.root(ask.where))
        if due:
            return
        inside = self.rng.random() < 0.5
        late = root / ask.saved.func / self.rng.choice(sorted(ask.saved.names))
        files = ask.steps["3_qc"]["files"]
        (page,) = [name for name in files if name.startswith("figures/")]
        write = files[page]

        def writer(path):
            write(path)
            target = path.with_name("notes.txt") if inside else late
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("mine", encoding="utf-8")

        files[page] = writer
        self.log[-1] += f" ({'inside' if inside else late.name})"
        try:
            self.call(ask)
        except output.OutputError as exc:
            if inside or "not overwritten" not in str(exc) or late.name not in str(exc):
                raise Fault("refused with another reason", exc) from None
            name = late.relative_to(root).as_posix()
            now = disk(root)
            if now.pop(name, None) != b"mine" or not set(now.items()) <= set(before.items()):
                raise Fault("a file that appeared during a save is lost, or others stay", name)
            self.places[ask.where].left[name] = b"mine"
        else:
            if not inside:
                raise Fault("a file that appeared during a save is overwritten", late.name)
            self.take(ask)
            self.keep_left(ask.where, before)
            if [raw for name, raw in self.places[ask.where].left.items() if name not in before
                    and name.endswith("/figures/notes.txt")] != [b"mine"]:
                raise Fault("a file that appeared in the folder of a save is lost")

    def do_link_target(self):
        """A link in the place of a folder or file that a save writes: refused by its name."""
        ask = self.request()
        root, func = self.root(ask.where), ask.saved.func
        parts = func.split("/")
        names = [".", *("/".join(parts[: i + 1]) for i in range(len(parts))), f"{func}/figures",
                 *TOPS, output._LOCK]
        names = [n for n in names if (root / n).parent.is_dir()]
        if os.name != "posix" or not names:
            return
        name = self.rng.choice(names)
        path, aside, mine = root / name, self.home.parent / "aside", self.home.parent / "linked"
        self.log[-1] += f" ({name})"
        there = path.exists()
        if there:
            path.rename(aside)
        if "." in name[1:]:
            mine.write_bytes(b"mine")
        else:
            mine.mkdir()
            (mine / "notes.txt").write_bytes(b"mine")
        path.symlink_to(mine)
        for call in (lambda: self.call(ask), *([lambda: output.summary(root)] if name in
                                               (".", *TOPS, output._LOCK) else [])):
            try:
                call()
            except output.OutputError as exc:
                if "link" not in str(exc) or str(path) not in str(exc):
                    raise Fault("refused with another reason", exc) from None
            else:
                raise Fault("not refused: a link in the place of a target", name)
        if not path.is_symlink() or (mine if mine.is_file() else mine / "notes.txt").read_bytes() != b"mine":
            raise Fault("a link of the user is changed", name)
        path.unlink()
        shutil.rmtree(mine) if mine.is_dir() else mine.unlink()
        if there:
            aside.rename(path)

    def do_vacated(self):
        """A user file takes a name in the folder of a save that was renamed away; then an error."""
        ask = self.request()
        place, root = self.places[ask.where], self.root(ask.where)
        if self.refusal(ask):
            return
        before, at = disk(root), self.rng.randint(1, 16)
        fail = self.rng.choice([0, at + self.rng.randint(1, 5)])
        with pytest.MonkeyPatch.context() as patch:
            made = user_at_vacated_name(patch, at, fail)
            try:
                self.call(ask)
                saved = True
            except OSError:
                saved = False
        self.log[-1] += f" ({at}, error {fail}, saved {saved})"
        mine = {path.relative_to(root).as_posix(): b"mine" for path in made}
        if any(disk(root).get(name) != raw for name, raw in mine.items()):
            raise Fault("a user file at a vacated name is lost", sorted(mine))
        if saved:
            self.take(ask)
            place.behind = bool(fail)
            self.keep_left(ask.where, before)
        elif disk(root) != {**before, **mine}:
            raise Fault("a failed save leaves another state than before", sorted(mine))
        place.left.update(mine)

    def do_foreign_tables(self):
        """A file of the user has the name of the one that keeps the sha256 of the tables."""
        ask = self.request()
        place, root = self.places[ask.where], self.root(ask.where)
        root.mkdir(exist_ok=True)
        path, content = root / output._TABLES, self.rng.choice(FOREIGN)
        kept = path.read_bytes() if path.exists() else None
        path.write_bytes(content)
        before, due = disk(root), self.refusal(ask)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                self.call(ask)
            except output.OutputError as exc:
                if due is None or due not in str(exc) or disk(root) != before:
                    raise Fault("refused with another reason", exc) from None
            else:
                if due is not None:
                    raise Fault("not refused: " + due)
                self.take(ask)
                place.behind = True
        if due is None and sum(str(path) in str(w.message) for w in said) != 1:
            raise Fault("the tables file of the user is not named once", [str(w.message) for w in said])
        now = disk(root)
        if any(now.get(name) != before.get(name) for name in (output._TABLES, *TABLES)):
            raise Fault("a table is written beside a tables file of the user", content)
        path.unlink()
        if kept is not None:
            path.write_bytes(kept)

    def do_link_above(self):
        """The folder is chosen by way of a link above it: to an ordinary folder or a project."""
        if os.name != "posix":
            return
        source, link = self.raw / "12.nii.gz", self.home.parent / "above"
        project = self.home.parent / "project"
        export = project / "derivatives" / "export"
        export.mkdir(parents=True)
        (export / "dataset_description.json").write_text("{}", encoding="utf-8")
        link.symlink_to(self.rng.choice([export, export.parent]), target_is_directory=True)
        chosen = link / self.rng.choice(["results", "a/results"])
        try:
            output.study_root(source, chosen)
        except output.RefusedError:
            pass
        else:
            raise Fault("not refused: a link into another project", chosen)
        link.unlink()
        shutil.rmtree(project)
        home, ask = self.home, self.request()
        link.symlink_to(home, target_is_directory=True)
        if output.study_root(source, link / ask.where).path != link / ask.where:
            raise Fault("a link to an ordinary folder is not taken", ask.where)
        self.home = link
        try:
            self.save(ask)
            self.check()
        finally:
            self.home = home
            link.unlink()

    def do_two_writers(self):
        """Two saves at the same moment end as if one came after the other."""
        first = self.again(self.rng.random() < 0.3)
        if self.rng.random() < 0.3:
            second = self.request()
        else:  # the same scan and settings, perhaps into another folder
            second = SimpleNamespace(**vars(first))
            second.where = self.rng.choice([first.where, *self.places])
            second.saved = replace(first.saved, disk={})
        asks, got, start = (first, second), [None, None], threading.Barrier(2)

        def run(i):
            start.wait()
            try:
                self.call(asks[i])
            except BaseException as exc:
                got[i] = exc

        threads = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if any(not isinstance(exc, (output.OutputError, type(None))) for exc in got):
            raise Fault("a raw error for one of two writers", got)
        for order in ((0, 1), (1, 0)):
            saves, due = self.saves(), [None, None]
            for i in order:
                due[i] = self.refusal(asks[i], saves)
                if due[i] is None:
                    saves[asks[i].where].append(asks[i].saved)
            if all((d is None) == (g is None) and (d is None or d in str(g))
                   for d, g in zip(due, got)):
                break
        else:
            raise Fault("two writers end as in no order of them", got)
        for ask, exc in zip(asks, got):
            if exc is None:
                self.take(ask)

    def do_link(self):
        """A linked subject, session or func folder with saved scans: as if it were not there."""
        source, old = self.some_save()
        if old is None or os.name != "posix":
            return
        where = self.rng.choice([v for v, p in self.places.items() if p.saves])
        root, func = self.root(where), self.root(source) / old.func
        link, target = self.rng.choice([
            ("sub-77", self.root(source) / old.func.split("/")[0]),
            (f"sub-{old.slot[0].subject}/ses-77", func.parent), ("sub-77/ses-77", func.parent),
            ("sub-77/func", func), ("sub-77/ses-77/func", func)])
        self.log[-1] += f" ({link})"
        path = root / link
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)
        self.save(self.request(where))
        output.summary(root)
        self.places[where].gone, self.places[where].behind = set(), False
        self.check()
        path.unlink()
        for folder in (root / "sub-77" / "ses-77", root / "sub-77"):
            if folder.is_dir():
                folder.rmdir()

    def do_break(self, kind=None):
        """A write that fails, a disk that stays full or a kill, at a random write of a save."""
        kind = kind or self.rng.choice(["error", "full", "kill", "kill"])
        ask = self.request() if self.rng.random() < 0.7 else self.again(False)
        place, root = self.places[ask.where], self.root(ask.where)
        due, before = self.refusal(ask), disk(root)
        caught = None
        with pytest.MonkeyPatch.context() as patch:
            writes = Writes(patch, self.rng.randint(1, self.writes), kind != "error",
                            error=Killed if kind == "kill" else None)
            try:
                self.call(ask)
            except (Killed, OSError, output.OutputError) as exc:
                caught = exc
        self.log[-1] += f" ({kind} at {writes.failed[:1]})"
        if due is not None:
            if not isinstance(caught, output.OutputError) and not writes.failed:
                raise Fault("not refused: " + due, repr(caught))
            if disk(root) != before:
                raise Fault("a refusal changed a folder", ask.where)
            return
        if caught is None:
            self.take(ask)
            place.behind = bool(writes.failed)
            self.keep_left(ask.where, before)
            if not writes.failed:
                self.writes = writes.count + 2
            return
        if not writes.failed:
            raise Fault("refused without a reason", repr(caught))
        scans = output_read.read(root).scans if root.is_dir() else []
        there = any((s.path, stem_of(s)) == (root / ask.saved.func, ask.saved.base) for s in scans)
        if there and kind != "kill":
            raise Fault("a save that failed is there", repr(caught))
        if there:
            self.take(ask)
            place.behind = True
        if kind != "error":
            self.keep_left(ask.where, before)
            new = ask.saved
            if not there and any(f"{new.func}/{n}" in place.left and f"{new.func}/{n}" not in before
                                 for n in new.names):
                place.killed.add((new.func, new.source))
                for name in self.rng.sample(NAMES, 2):  # the same scan, by any name
                    self.save(self.request(ask.where, new.source, slot=(new.slot[0], name)))
        elif disk(root) != before:
            now = disk(root)
            raise Fault("a failed save leaves another state than before",
                        sorted(k for k in {*before, *now} if before.get(k) != now.get(k)))

    def do_wrong_input(self):
        ask = self.request()
        kind = self.rng.choice(["changed", "missing", "left out", "digest", "folder", "no file"])
        some = ask.steps["2_preprocess"]
        name = self.rng.choice(["series", "mask"])
        path = self.inputs[name]
        before = path.read_bytes()
        if self.rng.random() < 0.4 and kind not in ("changed", "left out"):
            del some["settings"]["session"]
        if kind == "changed":
            path.write_bytes(b"changed")
        elif kind == "missing":
            some["inputs"][name] = self.raw / "gone"
        elif kind == "folder":
            some["inputs"][name] = self.raw
        elif kind == "left out":
            del some["inputs"][name]
        elif kind == "digest":
            some["inputs"][name] = ask.saved.inputs[name]
        else:
            some["inputs"][name] = self.rng.choice([None, "", 5, b"x", ["a"], "sha256:12"])
        self.log[-1] += f" ({kind}: {some['inputs'].get(name)!r})"
        try:
            self.save(ask, name, f"an input {kind}")
        finally:
            path.write_bytes(before)

    def do_edit_input(self):
        self.inputs[self.rng.choice(["series", "mask"])].write_text(
            f"version {self.rng.randint(1, 3)}", encoding="utf-8")
        self.raw_disk = disk(self.raw)

    def do_delete_tables(self):
        where = self.rng.choice(list(self.places))
        place, root = self.places[where], self.root(where)
        exact = not (place.edited or place.behind or place.gone)
        before = {name: (root / name).read_bytes() for name in TABLES if (root / name).is_file()}
        for name in self.rng.choice([TABLES, TABLES[:1], TABLES[1:]]):
            # an edited one is not deleted: it would be the user who throws that away
            if name in before and before[name] not in place.edited:
                (root / name).unlink()
                place.gone.add(name)
        if before and self.rng.random() < 0.5:
            output.summary(root)
            place.gone, place.behind = set(), False
            for name in before if exact else ():
                if not (root / name).is_file() or (root / name).read_bytes() != before[name]:
                    raise Fault("a deleted table does not come back the same", name)

    def do_edit_table(self):
        where, _ = self.some_save()
        if where is None:
            return
        path = self.root(where) / self.rng.choice(TABLES)
        if not path.is_file():
            return
        self.serial += 1
        place, old, line = self.places[where], path.read_bytes(), b"by hand %d" % self.serial
        if old in place.edited:  # edited once more
            place.edited.remove(old)
        new = self.rng.choice([old + line + b"\n", old + line, line + b"\n" + old, line,
                               old.replace(b"\n", b"\r\n") + line])
        path.write_bytes(new)
        place.edited.append(new)

    def do_copy(self):
        """The study goes to another computer; the copy does not keep the time stamps."""
        self.copies += 1
        new = self.home.parent / str(self.copies)
        shutil.copytree(self.home, new, copy_function=shutil.copyfile)
        shutil.rmtree(self.home)
        self.home = new

    def do_adopt(self):
        """Reopen a saved scan and go on in a new session."""
        where, old = self.some_save()
        if old is None:
            return
        root = self.root(where)
        if output_read.open_root(root) != root:
            raise Fault("the folder is not opened")
        scan = next(s for s in output_read.read(root).scans
                    if (s.path, stem_of(s)) == (root / old.func, old.base))
        image = output_read.load_image(scan.steps["1_mask-atlas"],
                                       old.base + "_desc-brain_mask.nii.gz")
        if not (image.data == old.value).all():
            raise Fault("an image is read back with other values")
        new = self.new_session(old.source, old.key[0])
        lines = new.adopt(scan.steps.values())
        if [x.step for x in lines if x.taken] != ["preprocess"]:
            raise Fault("a session does not adopt a saved scan", lines)
        if new.record("preprocess") != old.record:
            raise Fault("a session adopts another record than was saved")

    # everything, after every action

    def check(self):
        if disk(self.raw) != self.raw_disk:
            raise Fault("the raw data are changed")
        for where, place in self.places.items():
            root = self.root(where)
            if root.is_dir():
                self.check_disk(place, root, disk(root))
                self.check_tables(place, root)
                self.check_reader(place, root)
            elif place.saves:
                raise Fault("a folder is gone")

    def check_disk(self, place, root, there):
        due = {f"{one.func}/{name}": raw for one in place.saves.values()
               for name, raw in one.disk.items()}
        for name, raw in due.items():
            if there.get(name) != raw:
                raise Fault("a saved file is changed or gone", name)
        for name, raw in place.left.items():
            if there.get(name) != raw if raw is not None else not (root / name).is_dir():
                raise Fault("a file of the user or of a killed save is changed or gone", name)
        tables = {name: raw for name, raw in there.items()
                  if name.startswith(("history", "summary"))}
        for content in place.edited:
            if content not in tables.values():
                raise Fault("an edited table is lost", content)
        aside = {name for name in tables if name not in TABLES}
        if any(tables[name] not in place.edited for name in aside):
            raise Fault("a table was renamed that nobody edited", sorted(aside))
        extra = set(there) - set(due) - TOPS - aside - set(place.left)
        if extra:
            raise Fault("files that belong to no save", sorted(extra))
        if place.saves and not place.behind and not TOPS - place.gone <= set(there):
            raise Fault("a table or the description is missing", sorted(there))

    def check_tables(self, place, root):
        def compare(what, got, due):
            wrong = [row for row in got if row not in due or got.count(row) > 1]
            if wrong:
                raise Fault(f"{what} has a row of no save", wrong)
            if len(got) < len(due) and not place.behind:
                raise Fault(f"{what} lacks a save", [row for row in due if row not in got])

        def name(row):
            return "_".join(f"{key}-{row[key]}" for key in ("sub", "ses", "task", "acq", "run")
                            if row[key] != "n/a")

        by_name = {one.base: one for one in place.saves.values()}
        def ours(name):
            path = root / name
            return path.is_file() and path.read_bytes() not in place.edited

        if ours("history.tsv"):
            compare("the history", [name(row) for row in output.read_history(root).rows],
                    list(by_name))
        if ours("summary.tsv"):
            rows = table(root / "summary.tsv")
            compare("the summary", [(name(r), r["qc_stage"], r["3_qc.fd_mean"]) for r in rows],
                    [(base, stage, number) for base, one in by_name.items()
                     for stage, number in one.numbers.items()])
            for row in rows:
                kind, *ids = by_name[name(row)].source
                due = [str(i) for i in ids] if kind == "scan" else [row["scan_id"], "n/a"]
                if [row["scan_id"], row["reco_id"]] != due:
                    raise Fault("the summary names another scan", (row["scan_id"], ids))

    def check_reader(self, place, root):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(output_read, "_BIG", self.rng.choice([0, output_read._BIG]))
            got = output_read.read(root, verify=self.rng.random() < 0.3)
        due = {(root / func, base): one for (func, base), one in place.saves.items()}
        for scan in got.scans:
            one = due.pop((scan.path, stem_of(scan)), None)
            if one is None:
                raise Fault("the reader shows a scan that was not saved", scan.label)
            kind, *ids = one.source
            if kind == "scan":
                right = [scan.scan, scan.reco_id] == [str(ids[0]), ids[1]]
                right = right and scan.label.startswith(f"scan {ids[0]}")
            else:
                right = scan.reco_id is None and scan.label.startswith(ids[0].split(".nii")[0])
            if not right:
                raise Fault("the reader names another scan", (scan.scan, scan.label, one.source))
            if not all(step.whole for step in scan.steps.values()):
                raise Fault("a saved scan is not whole", one.base)
            step = scan.steps["2_preprocess"]
            if (step.settings["smooth"], step.inputs, step.state) != (
                    one.key[1], one.inputs, "look at it"):
                raise Fault("the reader shows other settings, inputs or states", one.base)
        if due:
            raise Fault("the reader lacks a saved scan",
                        ([one.source for one in due.values()], got.others))
        for path, _ in got.others:
            name = path.relative_to(root).as_posix()
            if not any(f"{left}/".startswith(f"{name}/") for left in place.left):
                raise Fault("the reader lists something that is no scan", got.others)

    def step(self):
        actions = {"save": 5, "same_again": 2, "other_settings": 2, "replace": 1, "two_writers": 2,
                   "break": 6, "wrong_input": 3, "edit_input": 1, "delete_tables": 2,
                   "edit_table": 2, "copy": 1, "adopt": 2, "user_file": 3, "clean_up": 2,
                   "meanwhile": 2, "link": 2, "link_target": 2, "vacated": 3, "foreign_tables": 2,
                   "link_above": 2}
        action = self.rng.choices(list(actions), list(actions.values()))[0]
        self.log.append(action)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(self, "do_" + action)()
        self.check()


def in_func(name):
    """The func folder of a file that is in it or in its figures, else None."""
    parts = name.split("/")[:-1]
    parts = parts[:-1] if parts[-1:] == ["figures"] else parts
    return "/".join(parts) if parts[-1:] == ["func"] and not parts[0].startswith(".") else None


def stem_of(scan):
    return output.stem(output.Labels(scan.sub, scan.ses),
                       output.Entities(scan.task, scan.run, scan.acq))


def disk(root):
    """Every file below ``root`` by content; also folders without a file, not an empty lock file."""
    out = {}
    for path in root.rglob("*") if root.is_dir() else ():
        if path.is_file():
            out[path.relative_to(root).as_posix()] = path.read_bytes()
        elif not any(path.iterdir()):
            out[path.relative_to(root).as_posix() + "/"] = None
    if out.get(output._LOCK) == b"":
        del out[output._LOCK]
    return out


def walk(actions, seed, folder, length=50):
    """``actions`` random actions in worlds of ``length``; yields (seed, log, fault)."""
    while actions > 0:
        home = Path(folder) / f"world{seed}"
        home.mkdir()
        world = World(home, seed)
        for _ in range(min(length, actions)):
            actions -= 1
            try:
                world.step()
            except Exception as exc:
                yield seed, world.log, (exc if isinstance(exc, Fault)
                                        else Fault("a raw error", repr(exc)))
                break
        shutil.rmtree(home)
        seed += 1


def test_random_orders_agree_with_the_model(tmp_path):
    """300 actions; ``python tests/test_output.py 5000 [first seed]`` runs more."""
    for seed, log, fault in walk(300, 1, tmp_path):
        raise AssertionError(f"seed {seed}, after {log[-6:]}") from fault


if __name__ == "__main__":
    import collections
    import time

    count, first = (int(value) for value in (sys.argv[1:] + ["5000", "1"][len(sys.argv) - 1:])[:2])
    found, start = collections.defaultdict(list), time.time()
    with tempfile.TemporaryDirectory() as where:
        for seed, log, fault in walk(count, first, where):
            found[fault.label].append(f"seed {seed}, action {len(log)}: {log[-1]}\n      "
                                      + str(fault)[:300])
    for label, cases in sorted(found.items(), key=lambda item: -len(item[1])):
        print(f"{len(cases):4d}  {label}\n      {cases[0]}")
    print(f"{count} actions, {sum(map(len, found.values()))} faults, {time.time() - start:.0f} s")
    sys.exit(bool(found))
