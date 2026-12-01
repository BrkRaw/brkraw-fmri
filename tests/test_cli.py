"""CLI tests on a small synthetic NIfTI plus an events.tsv."""
import argparse
import json

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import cli, glm, outputs

TR = 2.0
NT = 60


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})
    rng = np.random.default_rng(0)
    data = 100.0 + rng.normal(0, 1.0, size=(6, 6, 4, NT))
    events = [{"onset": float(o), "duration": 10.0, "trial_type": "task"} for o in range(10, 100, 40)]
    X, _ = glm.design_matrix(np.arange(NT) * TR, events)
    data[1:3, 1:3, 1:3, :] += 5.0 * X[:, 0]
    img = nib.Nifti1Image(data.astype(np.float32), np.diag([0.5, 0.5, 0.5, 1.0]))
    img.header.set_zooms((0.5, 0.5, 0.5, TR))
    nii = tmp_path / "bold.nii.gz"
    nib.save(img, str(nii))
    ev = tmp_path / "events.tsv"
    ev.write_text("onset\tduration\ttrial_type\n" + "".join(
        "%g\t10\ttask\n" % e["onset"] for e in events))
    out = tmp_path / "out"
    return nii, ev, out


def run(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    cli.register(sub)
    args = parser.parse_args(argv)
    return args.func(args)


def test_register_subcommands():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    cli.register(sub)
    for cmd in ("glm", "average", "rest", "qc"):
        args = parser.parse_args(["fmri", cmd, "--nifti", "x.nii"] + (["--events", "e.tsv"] if cmd in ("glm", "average") else []))
        assert args.fmri_command == cmd
        assert callable(args.func)


def test_glm_writes_maps_and_sidecar(setup, capsys):
    nii, ev, out = setup
    rc = run(["fmri", "glm", "--nifti", str(nii), "--events", str(ev), "-o", str(out) + "/", "-c",
              "--contrast", "task=task"])
    assert rc == 0
    for stat in ("beta", "t", "z", "p"):
        assert (out / f"bold_contrast-task_stat-{stat}.nii.gz").exists()
    t = np.asarray(nib.load(str(out / "bold_contrast-task_stat-t.nii.gz")).dataobj)
    assert t[1:3, 1:3, 1:3].mean() > 5.0
    assert abs(t[4:, 4:, :]).mean() < 3.0
    side = json.loads((out / "bold_contrast-task_stat-t.json").read_text())
    assert side["Contrast"]["name"] == "task"
    assert side["Model"]["HRF"] == "spm"
    assert side["DegreesOfFreedom"] > 0


def test_glm_refuses_existing_then_overwrite_and_label(setup, capsys):
    nii, ev, out = setup
    argv = ["fmri", "glm", "--nifti", str(nii), "--events", str(ev), "-o", str(out) + "/"]
    assert run(argv) == 0
    assert run(argv) == 2
    assert "exists" in capsys.readouterr().err
    assert run(argv + ["--overwrite"]) == 0
    assert run(argv + ["--label", "m2", "--no-compress"]) == 0
    assert (out / "bold_desc-m2_contrast-task_stat-z.nii").exists()


def test_glm_output_dir_and_prefix(setup, monkeypatch):
    nii, ev, out = setup
    monkeypatch.setattr(outputs.config_core, "resolve_config",
                        lambda root=None: {"fmri": {"output_dir": "derivatives/fmri"}})
    assert run(["fmri", "glm", "--nifti", str(nii), "--events", str(ev), "-o", str(out) + "/",
                "--prefix", "run1"]) == 0
    assert (out / "derivatives" / "fmri" / "run1_contrast-task_stat-t.nii.gz").exists()


def test_glm_contrast_errors(setup):
    nii, ev, out = setup
    assert run(["fmri", "glm", "--nifti", str(nii), "--events", str(ev), "-o", str(out) + "/",
                "--contrast", "bad=nothere"]) == 2


def test_contrast_vector_parser():
    names = ["a", "b", "drift1", "constant"]
    assert cli._contrast_vector("a-b", names).tolist() == [1, -1, 0, 0]
    assert cli._contrast_vector("2*a+b", names).tolist() == [2, 1, 0, 0]
    assert cli._contrast_vector("1,-1", names).tolist() == [1, -1, 0, 0]
    with pytest.raises(ValueError):
        cli._contrast_vector("z", names)


def test_rest_metrics(setup):
    nii, ev, out = setup
    rc = run(["fmri", "rest", "--nifti", str(nii), "-o", str(out) + "/", "--discard", "2",
              "--detrend", "1", "--metrics", "alff,falff,reho,fcs", "--seed", "s1=1,1,1", "-c"])
    assert rc == 0
    for res in ("alff", "falff", "reho", "fcs", "seedfc-s1"):
        assert (out / f"bold_desc-{res}.nii.gz").exists()
    side = json.loads((out / "bold_desc-alff.json").read_text())
    assert [s["name"] for s in side["Preprocessing"]] == ["discard", "detrend"]
    assert run(["fmri", "rest", "--nifti", str(nii), "-o", str(out) + "/", "--metrics", "bogus",
                "--overwrite"]) == 2


def test_qc_outputs(setup):
    nii, ev, out = setup
    mot = out.parent / "motion.txt"
    mot.write_text("\n".join("0 0 0 0 0 %g" % (0.001 * (i % 3)) for i in range(NT)) + "\n")
    rc = run(["fmri", "qc", "--nifti", str(nii), "-o", str(out) + "/", "--motion", str(mot)])
    assert rc == 0
    for name in ("bold_desc-tsnr.nii.gz", "bold_desc-mean.nii.gz", "bold_desc-std.nii.gz",
                 "bold_qc.json", "bold_motion.tsv"):
        assert (out / name).exists(), name
    summary = json.loads((out / "bold_qc.json").read_text())
    assert summary["n_volumes"] == NT
    lines = (out / "bold_motion.tsv").read_text().splitlines()
    assert len(lines) == NT + 1
    assert "framewise_displacement" in lines[0]


def test_average_without_epochs_or_with(setup):
    nii, ev, out = setup
    rc = run(["fmri", "average", "--nifti", str(nii), "--events", str(ev), "-o", str(out) + "/",
              "--pre", "2", "--post", "10"])
    try:
        import brkraw_fmri.epochs  # noqa: F401
    except ImportError:
        assert rc == 2
    else:
        assert rc == 0
        assert (out / "bold_average.tsv").exists()


def test_nifti_with_dataset_arguments_refused(setup):
    nii, ev, out = setup
    assert run(["fmri", "qc", "--nifti", str(nii), "-s", "1", "-o", str(out) + "/"]) == 2
    assert run(["fmri", "qc", "-o", str(out) + "/"]) == 2


# ---------------------------------------------------------------- motion correction

def _shifted_series(tmp_path, nt=4, shift=0.3):
    from brkraw_fmri.motion import rigid_matrix

    vox = (0.5, 0.5, 1.0)
    shape = (24, 24, 24)
    ax = [(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, vox)]
    X = np.stack(np.meshgrid(*ax, indexing="ij")).reshape(3, -1)

    def vol(params):
        M = rigid_matrix(params)
        x, y, z = M[:3, :3] @ X + M[:3, 3:4]
        f = np.exp(-((x - 0.7) ** 2 / 4 + (y + 0.5) ** 2 / 2.2 + (z - 0.4) ** 2 / 9))
        f += 0.6 * np.exp(-((x + 1.5) ** 2 / 2.0 + (y - 1.2) ** 2 / 2.5 + (z + 1.5) ** 2 / 4))
        f += 0.8 * np.exp(-((x - 2.5) ** 2 / 2.4 + (y - 2.0) ** 2 / 1.5 + (z - 2.5) ** 2 / 4.5))
        return (100 * f).reshape(shape)

    frames = [vol([0, 0, 0, 0, 0, 0]) if t % 2 == 0 else vol([-shift, 0, 0, 0, 0, 0]) for t in range(nt)]
    img = nib.Nifti1Image(np.stack(frames, axis=3).astype(np.float32), np.diag([0.5, 0.5, 1.0, 1.0]))
    img.header.set_zooms((0.5, 0.5, 1.0, TR))
    nii = tmp_path / "shift.nii.gz"
    nib.save(img, str(nii))
    return nii


def _read_tsv(path):
    lines = path.read_text().splitlines()
    cols = lines[0].split("\t")
    return cols, np.array([[float(v) for v in ln.split("\t")] for ln in lines[1:]])


def test_qc_motion_correct_recovers_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})
    nii = _shifted_series(tmp_path)
    out = tmp_path / "out"
    assert run(["fmri", "qc", "--nifti", str(nii), "-o", str(out), "--motion-correct"]) == 0
    tsv = list(out.glob("*motion.tsv"))
    assert len(tsv) == 1
    cols, arr = _read_tsv(tsv[0])
    assert cols[:6] == ["tx", "ty", "tz", "rx", "ry", "rz"] and "framewise_displacement" in cols
    tx = arr[:, 0]
    assert abs(np.ptp(tx) - 0.3) < 0.1


def test_rest_motion_correct_writes_motion_tsv(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})
    nii = _shifted_series(tmp_path, nt=8)
    out = tmp_path / "out"
    rc = run(["fmri", "rest", "--nifti", str(nii), "-o", str(out), "--motion-correct",
              "--regress-motion", "6", "--metrics", "alff", "--band", "0.01", "0.2"])
    assert rc == 0
    tsv = list(out.glob("*motion.tsv"))
    assert len(tsv) == 1
    cols, arr = _read_tsv(tsv[0])
    assert cols == ["tx", "ty", "tz", "rx", "ry", "rz"] and arr.shape == (8, 6)
    assert abs(np.ptp(arr[:, 0]) - 0.3) < 0.1


def test_motion_correct_with_motion_file_is_error(setup, tmp_path, capsys):
    nii, ev, out = setup
    mf = tmp_path / "m.txt"
    np.savetxt(mf, np.zeros((NT, 6)))
    for cmd in (["qc"], ["rest"], ["glm", "--events", str(ev)]):
        rc = run(["fmri", *cmd, "--nifti", str(nii), "-o", str(out), "--motion", str(mf),
                  "--motion-correct"])
        assert rc == 2
    assert "cannot be used together" in capsys.readouterr().err
