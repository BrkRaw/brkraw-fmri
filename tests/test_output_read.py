import json
import os
import shutil
import zipfile
from contextlib import contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import output, output_read
from brkraw_fmri import session as fs
from test_output import AFFINE, REST, SERIES, WHO, save

posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs file permissions that bind")

BASE = output.stem(WHO, REST)


def snapshot(folder):
    out = {}
    for path in [folder, *sorted(folder.rglob("*"))]:
        stat = path.lstat()
        content = path.read_bytes() if path.is_file() else None
        out[str(path)] = (stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, content)
    return out


@contextmanager
def read_only(folder):
    paths = [folder, *folder.rglob("*")]
    modes = [p.stat().st_mode for p in paths]
    try:
        for p, mode in zip(paths, modes):
            p.chmod(mode & ~0o222)
        yield
    finally:
        for p, mode in zip(paths, modes):
            p.chmod(mode)


def make(base):
    study = base / "study"
    study.mkdir()
    bold = base / "bold.bin"
    bold.write_bytes(b"first")
    root = output.study_root(study).path
    save(root, 12, entities=output.Entities("stim", 1), mode="task", inputs={"bold": bold})
    save(root, 14, inputs={"bold": bold})
    return study, root, {"bold": bold}


def scans(root):
    return {s.scan: s for s in output_read.read(root).scans}


# -- finding ------------------------------------------------------------------------

def test_find_agrees_with_study_root(tmp_path):
    archive = tmp_path / "zipped.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("subject", "x")
    image = tmp_path / "images" / "bold.nii.gz"
    image.parent.mkdir()
    image.write_bytes(b"")
    study = tmp_path / "study"
    study.mkdir()
    for source in (study, archive, image):
        assert output_read.find(source) is None
        root = output.study_root(source).path
        output.write_dataset_description(root)
        assert output_read.find(source) == root
    shutil.rmtree(tmp_path / "study_derivatives")
    inside = study / "derivatives" / "brkraw-fmri"
    output.write_dataset_description(inside)
    assert output_read.find(study) == inside


@pytest.mark.parametrize("signed", [0, 1])
def test_find_skips_a_folder_without_a_sign(tmp_path, signed):
    study = tmp_path / "study"
    study.mkdir()
    places = output.output_places(study)
    places[1 - signed].mkdir(parents=True)
    assert output_read.find(study) is None
    (places[1 - signed] / "mine.txt").write_text("x", encoding="utf-8")
    assert output_read.find(study) is None
    output.write_dataset_description(places[signed])
    assert output_read.find(study) == places[signed]


def test_find_refuses_a_wrong_source(tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("x", encoding="utf-8")
    with pytest.raises(output.OutputError, match="no such study or file"):
        output_read.find(tmp_path / "none")
    with pytest.raises(output.OutputError, match="not a study folder"):
        output_read.find(other)


def test_open_root(tmp_path):
    study, root, _ = make(tmp_path)
    for chosen in (root, root.parent, study):
        assert output_read.open_root(chosen) == root
    empty = tmp_path / "empty"
    empty.mkdir()
    for chosen in (empty, root / "sub-01", tmp_path / "bold.bin", tmp_path / "none"):
        with pytest.raises(output.OutputError, match="looked for"):
            output_read.open_root(chosen)


# -- reading the saved scans ----------------------------------------------------------

def test_read(tmp_path):
    _, root, inputs = make(tmp_path)
    result = output_read.read(root)
    assert result.others == [] and result.damaged_history == []
    assert [s.label for s in result.scans] == ["scan 12: task-stim run-1", "scan 14: task-rest run-1"]
    task = result.scans[0]
    assert (task.sub, task.ses, task.mode, task.reco_id) == ("01", "01", "task", 1)
    assert task.qc_runs == {"before": None, "after": "run-1"}
    assert sorted(task.steps) == ["1_mask-atlas", "2_preprocess", "3_qc", "4_glm"]
    step = task.steps["2_preprocess"]
    assert step.whole and step.state == "done" and step.version and step.time
    assert step.path == root / "sub-01" / "ses-01" / "func"
    assert step.settings == {"tr_s": 1.5, "smooth": 1}
    assert step.inputs == output.input_hashes(inputs)
    assert output_read.check_inputs(step, inputs) == {"bold": "same"}
    qc = task.steps["3_qc"].files
    assert "sub-01_ses-01_task-stim_run-1_desc-qcbefore_qc.json" in qc
    assert "sub-01_ses-01_task-stim_run-1_desc-qcafter_qc.json" in qc


def test_a_nifti_whose_name_is_a_number_is_no_scan_id(tmp_path):
    named = {"scan_id": None, "reco_id": None}
    save(tmp_path, 12)
    save(tmp_path, entities=output.Entities("rest", 2), provenance=dict(named, name="12.nii.gz"))
    result = output_read.read(tmp_path)
    assert result.others == []
    assert [(s.scan, s.reco_id, s.label) for s in result.scans] == [
        ("12", 1, "scan 12: task-rest run-1"), ("12", None, "12: task-rest run-2")]
    rows = (tmp_path / "summary.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert [row.split("\t")[:2] for row in rows] == [["12", "1"]] * 2 + [["12.nii.gz", "n/a"]] * 2


def test_missing_changed_and_unlisted_files(tmp_path):
    _, root, _ = make(tmp_path)
    func = root / "sub-01" / "ses-01" / "func"
    (func / f"{BASE}_desc-reho_map.nii.gz").unlink()
    (func / f"{BASE}_desc-preproc_bold.nii.gz").write_bytes(b"other")
    (func / "mine.txt").write_text("x", encoding="utf-8")
    result = output_read.read(root)
    rest = result.scans[1]
    maps, preprocess = rest.steps["4_maps"], rest.steps["2_preprocess"]
    assert not maps.whole and maps.missing == [f"{BASE}_desc-reho_map.nii.gz"]
    assert not preprocess.whole and preprocess.changed == [f"{BASE}_desc-preproc_bold.nii.gz"]
    assert "changed since" in preprocess.reason
    assert rest.steps["3_qc"].whole and result.scans[0].steps["2_preprocess"].whole
    assert [p.name for p, _ in result.others] == ["mine.txt"]


def test_a_big_file_is_hashed_only_when_asked(tmp_path, monkeypatch):
    assert output_read._BIG == 50_000_000
    _, root, _ = make(tmp_path)
    func = root / "sub-01" / "ses-01" / "func"
    name = f"{BASE}_desc-preproc_bold.nii.gz"
    small = f"{BASE}_desc-confounds_timeseries.tsv"
    big = func / name
    size, stamp = big.stat().st_size, big.stat().st_mtime_ns
    assert (func / small).stat().st_size < size
    real, hashed = output._sha256_in, []

    def hash_file(root, path):
        hashed.append(Path(path))
        return real(root, path)

    monkeypatch.setattr(output, "_sha256_in", hash_file)

    def step(**kw):
        del hashed[:]
        return {s.scan: s for s in output_read.read(root, **kw).scans}["14"].steps["2_preprocess"]

    def write(path, content, when):
        path.write_bytes(content)
        os.utime(path, ns=(when, when))

    monkeypatch.setattr(output_read, "_BIG", size)  # a file of the limit is not above it
    assert step().whole and big in hashed and func / small in hashed
    monkeypatch.setattr(output_read, "_BIG", size - 1)
    assert step().whole and big not in hashed and func / small in hashed
    assert step(verify=True).whole and big in hashed

    # one byte changed, the same size, 500 ns later: hashed, and found
    original = big.read_bytes()
    content = bytearray(original)
    content[size // 2] ^= 1
    write(big, bytes(content), stamp + 500)
    if big.stat().st_mtime_ns == stamp:  # a file system that keeps microseconds only
        os.utime(big, ns=(stamp, stamp + 1000))
    assert step().changed == [name] and hashed.count(big) == 1
    # the right content with a cut time stamp: hashed, and whole
    write(big, original, stamp // 1_000_000_000 * 1_000_000_000)
    assert step().whole and hashed.count(big) == 1

    # other content with the saved size and time stamp: only hashing finds it
    write(big, bytes(size), stamp)
    assert step().whole and big not in hashed
    assert step(verify=True).changed == [name]
    # a smaller file is hashed whatever its time stamp says
    before = (func / small).stat()
    original = (func / small).read_bytes()
    write(func / small, bytes(before.st_size), before.st_mtime_ns)
    assert step().changed == [small]
    write(func / small, original, before.st_mtime_ns)
    # another time stamp: hashed, and the other content is found
    write(big, bytes(size), stamp + 5_000_000_000)
    got = step()
    assert got.changed == [name] and "changed since" in got.reason and hashed.count(big) == 1
    # another size is a change without hashing
    write(big, bytes(size + 1), stamp)
    got = step()
    assert got.changed == [name] and "changed since" in got.reason and big not in hashed


def test_a_copy_without_time_stamps_is_whole(tmp_path, monkeypatch):
    _, root, _ = make(tmp_path)
    monkeypatch.setattr(output_read, "_BIG", 0)  # every file counts as big
    copy = tmp_path / "copy"
    shutil.copytree(root, copy, copy_function=shutil.copyfile)
    for path in copy.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    checked = output_read.read(copy)
    assert checked.others == []
    assert all(s.whole for scan in checked.scans for s in scan.steps.values())

    name = f"{BASE}_desc-preproc_bold.nii.gz"
    big = copy / "sub-01" / "ses-01" / "func" / name
    content = bytearray(big.read_bytes())
    content[len(content) // 2] ^= 1
    big.write_bytes(bytes(content))  # same size, new time stamp
    steps = {s.scan: s for s in output_read.read(copy).scans}["14"].steps
    assert steps["2_preprocess"].changed == [name] and not steps["2_preprocess"].whole


@pytest.mark.parametrize("change, reason", [
    (lambda d: "{", "damaged"),
    (lambda d: json.dumps(dict(d, written_by="other")), "not a provenance"),
    (lambda d: json.dumps(dict(d, format=9)), "newer"),
    (lambda d: json.dumps(dict(d, task="other")), "another scan"),
    (lambda d: json.dumps(dict(d, files=dict(d["files"], **{"../x": "sha256:" + "0" * 64}))),
     "another scan"),
    (lambda d: json.dumps(dict(d, steps=[])), "damaged"),
])
def test_an_unreadable_provenance_file_is_listed(tmp_path, change, reason):
    _, root, _ = make(tmp_path)
    path = root / "sub-01" / "ses-01" / "func" / f"{BASE}_desc-settings_provenance.json"
    path.write_text(change(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
    result = output_read.read(root)
    assert [s.scan for s in result.scans] == ["12"]
    assert any(p == path and reason in why for p, why in result.others)


def test_load_image_and_table(tmp_path):
    _, root, _ = make(tmp_path)
    steps = scans(root)["14"].steps
    series = output_read.load_image(steps["2_preprocess"], f"{BASE}_desc-preproc_bold.nii.gz")
    np.testing.assert_array_equal(series.data, SERIES)
    np.testing.assert_allclose(series.affine, AFFINE)
    assert (series.tr, series.axis, series.sidecar["RepetitionTime"]) == (1.5, "time", 1.5)
    name = f"{BASE}_desc-ica_components.nii.gz"
    parts = output_read.load_image(steps["4_maps"], name, volumes=slice(1, 3))
    assert (parts.tr, parts.axis) == (None, "component")
    np.testing.assert_array_equal(parts.data, SERIES[..., 1:3])
    flat = output_read.load_image(steps["4_maps"], f"{BASE}_desc-reho_map.nii.gz")
    assert (flat.tr, flat.axis, flat.data.ndim) == (None, None, 3)
    confounds = output_read.load_table(steps["2_preprocess"], f"{BASE}_desc-confounds_timeseries.tsv")
    assert (confounds.columns, confounds.rows) == (["trans_x", "fd"], [["0.0", None]])
    for bad in ("../x", "mine.tsv", f"{BASE}_desc-settings_provenance.json"):
        with pytest.raises(output.OutputError):
            output_read.load_table(steps["2_preprocess"], bad)


def test_float64_is_stored_as_float32(tmp_path):
    values = np.linspace(0.1, 1e5, 24).reshape(2, 3, 4)
    name = f"{BASE}_desc-precise_map.nii.gz"
    save(tmp_path, 1, steps={"4_maps": {"files": {name: (values, AFFINE, {})}}})
    data = output_read.load_image(scans(tmp_path)["1"].steps["4_maps"], name).data
    np.testing.assert_array_equal(data, values.astype(np.float32))


def test_load_image_scales_values(tmp_path):
    values = np.arange(8, dtype=np.float64).reshape(2, 2, 2) * 0.5 + 1

    def write(path):
        image = nib.Nifti1Image(values, np.eye(4))
        image.header.set_data_dtype(np.int16)  # stored as integers with a slope
        image.header.set_xyzt_units("mm", "sec")
        nib.save(image, str(path))

    name = f"{BASE}_desc-scaled_map.nii.gz"
    save(tmp_path, 1, steps={"4_maps": {"files": {name: write}}})
    step = scans(tmp_path)["1"].steps["4_maps"]
    np.testing.assert_allclose(output_read.load_image(step, name).data, values, atol=1e-3)


def test_check_inputs(tmp_path):
    _, root, inputs = make(tmp_path)
    step = scans(root)["14"].steps["2_preprocess"]
    inputs["bold"].write_bytes(b"second")
    assert output_read.check_inputs(step, dict(inputs, other=inputs["bold"])) == {
        "bold": "changed", "other": "not checked"}
    assert output_read.check_inputs(step, {"bold": tmp_path / "gone"}) == {"bold": "not checked"}
    # a recorded hash given in place of a file is not a proof
    assert output_read.check_inputs(step, step.inputs) == {"bold": "not checked"}


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("target", ["there", "gone", "folder"])
def test_a_linked_history_summary_or_session_is_named_and_not_followed(tmp_path, target):
    _, root, _ = make(tmp_path)
    names = ["history.tsv", "summary.tsv", "session.json"]
    outside = tmp_path / "outside"
    if target == "there":  # a line that would be listed as damaged, and no session
        outside.write_text("mine\n", encoding="utf-8")
    elif target == "folder":
        outside.mkdir()
        (outside / "mine.txt").write_text("mine\n", encoding="utf-8")
    for name in names:
        (root / name).unlink(missing_ok=True)
        (root / name).symlink_to(outside)
    result = output_read.read(output_read.open_root(root))
    assert [s.scan for s in result.scans] == ["12", "14"]
    assert all(step.whole for s in result.scans for step in s.steps.values())
    assert result.others == [(root / name, "a link, not followed") for name in sorted(names)]
    assert result.damaged_history == []
    for call in (output.read_history, output.read_session):
        with pytest.raises(output.RefusedError, match="a link, not followed"):
            call(root)
    # a linked table alone does not make a folder one of ours
    empty, table = tmp_path / "empty", tmp_path / "table.tsv"
    empty.mkdir()
    table.write_text("\t".join(output._HISTORY_COLUMNS) + "\n", encoding="utf-8")
    (empty / "history.tsv").symlink_to(table)
    with pytest.raises(output.OutputError, match="looked for"):
        output_read.open_root(empty)


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_table_behind_a_link_is_refused(tmp_path):
    _, root, _ = make(tmp_path)
    step = scans(root)["14"].steps["2_preprocess"]
    name = f"{BASE}_desc-confounds_timeseries.tsv"
    outside = tmp_path / "outside.tsv"
    outside.write_text("a\n1\n", encoding="utf-8")
    (step.path / name).unlink()
    (step.path / name).symlink_to(outside)
    with pytest.raises(output.OutputError, match="link"):
        output_read.load_table(step, name)
    assert scans(root)["14"].steps["2_preprocess"].changed == [name]


@posix_user
def test_reads_only(tmp_path):
    study, root, inputs = make(tmp_path)
    with read_only(tmp_path):
        before = snapshot(tmp_path)

        def unchanged(value):
            assert snapshot(tmp_path) == before
            return value

        assert unchanged(output_read.find(study)) == root
        unchanged(output_read.open_root(study))
        step = unchanged(scans(root))["14"].steps["2_preprocess"]
        unchanged(output_read.check_inputs(step, inputs))
        unchanged(output_read.load_image(step, f"{BASE}_desc-preproc_bold.nii.gz"))


# -- going on from a saved folder -------------------------------------------------------

def identity(scan_id=3):
    return {"dataset_path": "/d/s", "scan_id": scan_id, "reco_id": 1, "visu_uid": "1.%d" % scan_id}


def saved_session(root, mode):
    old = fs.Session(identity(), mode=mode)
    old.change("tr", 2.0)
    wanted = ({"2_preprocess": ["preprocess"], "4_glm": ["glm", "peri_event"]} if mode == "task"
              else {"4_maps": ["dynamic", "alff"]})
    for names in wanted.values():
        for name in names:
            assert old.finish(old.start(name, settings={"of": name}))
    steps = {step: {"files": {f"{BASE}_desc-{names[0]}.txt": "result"},
                    "settings": {"session": {n: old.record(n) for n in names}}}
             for step, names in wanted.items()}
    save(root, 3, mode=mode, steps=steps)
    return old


@pytest.mark.parametrize("mode", ["task", "rest"])
def test_a_new_session_adopts_a_saved_folder(tmp_path, mode):
    old = saved_session(tmp_path, mode)
    (scan,) = output_read.read(tmp_path).scans
    new = fs.Session(identity(), mode=mode)
    lines = new.adopt(scan.steps.values())
    assert all(line.taken for line in lines)
    assert {line.step for line in lines} == (
        {"preprocess", "glm", "peri_event"} if mode == "task" else {"dynamic", "alff"})
    assert new.states() == old.states() and new.value("tr") == 2.0
    for line in lines:
        assert new.record(line.step) == old.record(line.step)
    other = fs.Session(identity(4), mode=mode)
    assert not any(line.taken for line in other.adopt(scan.steps.values()))


def test_a_changed_result_is_not_adopted(tmp_path):
    saved_session(tmp_path, "task")
    (tmp_path / "sub-01" / "ses-01" / "func" / f"{BASE}_desc-glm.txt").write_text(
        "changed", encoding="utf-8")
    (scan,) = output_read.read(tmp_path).scans
    new = fs.Session(identity(), mode="task")
    lines = new.adopt(scan.steps.values())
    assert {line.step for line in lines if line.taken} == {"preprocess"}
    assert any("changed since" in line.reason for line in lines)


# -- the earlier form ---------------------------------------------------------------------

def old_folder(root: Path) -> Path:
    """A step folder as the unreleased scan-<id>_<mode>/<step> form wrote it."""
    folder = root / "scan-12_task" / "3_qc"
    folder.mkdir(parents=True)
    (folder / "qc.json").write_text("{}", encoding="utf-8")
    image = nib.Nifti1Image(np.arange(8, dtype=np.float32).reshape(2, 2, 2), np.eye(4))
    nib.save(image, str(folder / "a.nii.gz"))
    record = {"written_by": "brkraw_fmri.output", "step": "3_qc", "brkraw_fmri": "0.2.0",
              "inputs": {}, "tr_s": 2.0, "written_files": ["a.nii.gz", "qc.json"],
              "time": "2026-12-25T10:00:00+00:00"}
    (folder / "settings.json").write_text(json.dumps(record), encoding="utf-8")
    (root / "history.tsv").write_text(
        "when\tscan\tstep\tstate\tsettings_hash\tversion\tdecision\tnote\n"
        "2026-12-25T10:00:00\t12\t3_qc\tdone\tabc\t0.2.0\tGood\tn/a\n", encoding="utf-8")
    return folder


def test_the_earlier_form_is_still_read(tmp_path):
    folder = old_folder(tmp_path)
    assert output_read.open_root(tmp_path) == tmp_path
    (scan,) = output_read.read(tmp_path).scans
    step = scan.steps["3_qc"]
    assert (scan.scan, scan.mode, scan.sub, scan.label) == ("12", "task", None, "scan 12")
    assert step.whole and step.settings == {"tr_s": 2.0}
    assert (step.state, step.decision) == ("done", "Good")
    assert output_read.load_image(step, "a.nii.gz").data.sum() == 28
    (folder / "qc.json").unlink()
    (folder / "mine.txt").write_text("x", encoding="utf-8")
    step = output_read.read(tmp_path).scans[0].steps["3_qc"]
    assert step.missing == ["qc.json"] and step.extra == ["mine.txt"]


def move_behind_a_link(path, outside):
    path.rename(outside)
    path.symlink_to(outside, target_is_directory=outside.is_dir())


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("name", ["scan-12_task/3_qc", "scan-12_task/3_qc/settings.json"])
def test_an_earlier_step_behind_a_link_is_not_read(tmp_path, name):
    root = tmp_path / "out"
    old_folder(root)
    move_behind_a_link(root / name, tmp_path / "outside")
    (scan,) = output_read.read(root).scans
    step = scan.steps["3_qc"]
    assert step.reason == "a link, not followed" and not step.settings and not step.files


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("name", ["scan-12_task", "scan-12_task/3_qc", "scan-12_task/3_qc/a.nii.gz"])
def test_an_earlier_image_behind_a_link_is_refused(tmp_path, name):
    root = tmp_path / "out"
    old_folder(root)
    step = output_read.read(root).scans[0].steps["3_qc"]
    assert output_read.load_image(step, "a.nii.gz").data.sum() == 28
    move_behind_a_link(root / name, tmp_path / "outside")
    with pytest.raises(output.OutputError, match="link"):
        output_read.load_image(step, "a.nii.gz")


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("name", ["sub-01", "sub-01/ses-01", "sub-01/ses-01/func",
                                  f"sub-01/ses-01/func/{BASE}_desc-preproc_bold.nii.gz",
                                  f"sub-01/ses-01/func/{BASE}_desc-preproc_bold.json"])
def test_an_image_behind_a_link_is_refused(tmp_path, name):
    _, root, _ = make(tmp_path)
    step = scans(root)["14"].steps["2_preprocess"]
    move_behind_a_link(root / name, tmp_path / "outside")
    with pytest.raises(output.OutputError, match="link"):
        output_read.load_image(step, f"{BASE}_desc-preproc_bold.nii.gz")


def test_the_state_of_an_earlier_4_maps_is_the_last_of_any_analysis(tmp_path):
    folder = tmp_path / "scan-14_rest" / "4_maps"
    folder.mkdir(parents=True)
    about = {"brkraw_fmri": "0.2.0", "inputs": {}, "time": "2026-12-25T10:00:00+00:00"}
    for name in ("alff", "reho"):
        (folder / f"{name}.txt").write_text(name, encoding="utf-8")
    (folder / "settings.json").write_text(json.dumps(dict(
        about, written_by="brkraw_fmri.output", step="4_maps",
        written_files=["alff.txt", "reho.txt"],
        analyses={name: dict(about, settings={"of": name}, written_files=[f"{name}.txt"])
                  for name in ("alff", "reho")})), encoding="utf-8")
    lines = ["when\tscan\tstep\tstate\tsettings_hash\tversion\tdecision\tnote"]

    def states(name, state):
        lines.append(f"2026-12-25T10:00:0{len(lines)}\t14\t4_maps\t{state}\tabc\t0.2.0\tn/a\t"
                     f"analysis={name}; a note")
        (tmp_path / "history.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        maps = output_read.read(tmp_path).scans[0].steps["4_maps"]
        assert maps.whole and maps.analyses["reho"].settings == {"of": "reho"}
        return maps.state, maps.analyses["alff"].state, maps.analyses["reho"].state

    assert states("alff", "done") == ("done", "done", None)
    assert states("reho", "failed") == ("failed", "done", "failed")
    assert states("alff", "look at it") == ("look at it", "look at it", "failed")


@pytest.mark.parametrize("content, reason", [
    (None, "no settings.json"),
    ("{", "damaged"),
    ("[]", "not written by"),
    (json.dumps({"written_by": "brkraw_fmri.output", "step": "3_qc"}), "written_files"),
])
def test_an_unreadable_folder_of_the_earlier_form_is_listed(tmp_path, content, reason):
    folder = old_folder(tmp_path)
    (folder / "settings.json").unlink()
    if content is not None:
        (folder / "settings.json").write_text(content, encoding="utf-8")
    step = output_read.read(tmp_path).scans[0].steps["3_qc"]
    assert not step.whole and reason in step.reason


def test_a_new_save_beside_the_earlier_form_is_refused(tmp_path):
    old_folder(tmp_path)
    with pytest.raises(output.RefusedError, match="earlier form"):
        save(tmp_path)
