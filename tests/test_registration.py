import json
import os
import stat
import struct
import subprocess
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import motion, registration as reg

VOX = (0.5, 0.5, 1.0)
SHAPE = (24, 24, 24)


def _f(x, y, z):
    f = np.exp(-((x - 0.7) ** 2 / 4 + (y + 0.5) ** 2 / 2.2 + (z - 0.4) ** 2 / 9))
    f += 0.6 * np.exp(-((x + 1.5) ** 2 / 2.0 + (y - 1.2) ** 2 / 2.5 + (z + 1.5) ** 2 / 4))
    f += 0.8 * np.exp(-((x - 2.5) ** 2 / 2.4 + (y - 2.0) ** 2 / 1.5 + (z - 2.5) ** 2 / 4.5))
    f += 0.5 * np.exp(-((x + 2.0) ** 2 / 1.8 + (y + 2.5) ** 2 / 2.7 + (z - 3.0) ** 2 / 3.6))
    return 100 * f


def blob(params=(0, 0, 0, 0, 0, 0), shape=SHAPE, vox=VOX):
    ax = [(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, vox)]
    X = np.stack(np.meshgrid(*ax, indexing="ij")).reshape(3, -1)
    M = motion.rigid_matrix(params)
    Y = M[:3, :3] @ X + M[:3, 3:4]
    return _f(*Y).reshape(shape)


def residual(est, q):
    """Residual of the estimated motion composed with the generating transform q (should be identity)."""
    D = motion.rigid_matrix(est) @ motion.rigid_matrix(q)
    ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return np.linalg.norm(D[:3, 3]), ang


QS = [
    [0, 0, 0, np.radians(3), 0, 0],
    [0, 0, 0, 0, np.radians(-2.5), np.radians(1.5)],
    [1.0, -1.5, 2.0, np.radians(2), np.radians(-3), np.radians(2.5)],
]


# ------------------------------------------------------------------ matrices and ITK files

def test_params_matrix_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = np.r_[rng.normal(size=3), rng.uniform(-1.2, 1.2, size=3)]
        assert np.allclose(reg.matrix_to_params(reg.params_to_matrix(p)), p, atol=1e-9)


def test_matrix_to_params_rejects_non_rigid():
    M = np.eye(4)
    M[0, 0] = 1.2
    with pytest.raises(ValueError):
        reg.matrix_to_params(M)


def test_itk_text_round_trip_and_lps(tmp_path):
    M = motion.rigid_matrix([1.0, -2.0, 0.5, 0.1, -0.2, 0.3])
    f = reg.write_itk_transform(tmp_path / "t.txt", M)
    assert np.allclose(reg.read_itk_transform(f), M, atol=1e-12)
    lines = dict(ln.split(": ", 1) for ln in open(f).read().splitlines() if ": " in ln)
    par = np.array(lines["Parameters"].split(), dtype=float)
    # the file holds LPS: x and y translation flip sign
    assert np.allclose(par[9:], [-1.0, 2.0, 0.5])


def test_itk_center_is_folded_into_translation(tmp_path):
    R = motion.rigid_matrix([0, 0, 0, 0, 0, np.radians(30)])[:3, :3]
    c = np.array([3.0, -1.0, 2.0])
    t = np.array([0.5, 0.0, 0.0])
    f = tmp_path / "c.txt"
    f.write_text("#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
                 "Parameters: %s\nFixedParameters: %s\n" % (" ".join(map(str, list(R.ravel()) + list(t))),
                                                            " ".join(map(str, c))))
    M = reg.read_itk_transform(f, lps=False)
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(M[:3, :3] @ x + M[:3, 3], R @ (x - c) + c + t)


def _write_mat_v4(path, matrix_lps):
    par = list(matrix_lps[:3, :3].ravel()) + list(matrix_lps[:3, 3])
    out = b""
    for name, vals in (("AffineTransform_double_3_3", par), ("fixed", [0.0, 0.0, 0.0])):
        nb = name.encode() + b"\0"
        out += struct.pack("<5i", 0, len(vals), 1, 0, len(nb)) + nb + struct.pack("<%dd" % len(vals), *vals)
    with open(path, "wb") as fh:
        fh.write(out)


def test_itk_mat_v4_read(tmp_path):
    M = motion.rigid_matrix([0.5, 0.25, -1.0, 0.1, 0.0, -0.1])
    lps = np.diag([-1, -1, 1, 1.0]) @ M @ np.diag([-1, -1, 1, 1.0])
    _write_mat_v4(tmp_path / "a.mat", lps)
    assert np.allclose(reg.read_itk_transform(tmp_path / "a.mat"), M, atol=1e-12)


def test_itk_mat_v4_float32_layout(tmp_path):
    # real ANTs layout: type code 10 (float32), names AffineTransform_float_3_3 / fixed
    M = motion.rigid_matrix([0.5, 0.25, -1.0, 0.1, 0.0, -0.1])
    lps = np.diag([-1, -1, 1, 1.0]) @ M @ np.diag([-1, -1, 1, 1.0])
    par = list(lps[:3, :3].ravel()) + list(lps[:3, 3])
    out = b""
    for name, vals in (("AffineTransform_float_3_3", par), ("fixed", [1.0, 2.0, 3.0])):
        nb = name.encode() + b"\0"
        out += struct.pack("<5i", 10, len(vals), 1, 0, len(nb)) + nb + struct.pack("<%df" % len(vals), *vals)
    f = tmp_path / "f.mat"
    f.write_bytes(out)
    p, fixed = reg._read_mat_v4(f)
    assert p.size == 12 and np.allclose(p, par, atol=1e-6) and np.allclose(fixed, [1, 2, 3])


def test_itk_rejects_other_transforms(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("Transform: Euler3DTransform_double_3_3\nParameters: 0 0 0 1 2 3\nFixedParameters: 0 0 0\n")
    with pytest.raises(ValueError):
        reg.read_itk_transform(f)


# ------------------------------------------------------------------ numpy engine

def test_numpy_motion_correct_equals_motion_module():
    base = blob()
    data = np.stack([base, blob(QS[2])], axis=3)
    out, p, rec = reg.motion_correct(data, voxel_size=VOX, engine="numpy")
    out0, p0 = motion.realign(data, voxel_size=VOX)
    assert np.array_equal(p, p0) and np.array_equal(out, out0)
    assert rec["engine"]["name"] == "numpy" and rec["commands"] == []
    assert rec["selection"]["requested"] == "numpy"


@pytest.mark.parametrize("q", QS)
def test_numpy_engine_recovers_known_motion(tmp_path, q):
    aff = reg._centred_affine(SHAPE, VOX)
    fixed = nib.Nifti1Image(blob().astype(np.float32), aff)
    moving = nib.Nifti1Image(blob(q).astype(np.float32), aff)
    eng = reg.select_engine("numpy", "rigid", config={})
    res = eng.register(fixed, moving, kind="rigid", outdir=tmp_path, params={"max_iter": 60, "tol": 1e-6})
    W = reg.read_itk_transform(res.transforms[0])
    t_err, a_err = residual(reg.matrix_to_params(W), q)
    assert t_err < 0.15 and a_err < 0.3
    assert eng.commands == []


def test_numpy_engine_apply_on_oriented_grid(tmp_path):
    # flipped x axis and an offset origin: world matrices go through the grid frame
    aff = np.array([[-0.5, 0, 0, 5.0], [0, 0.5, 0, -3.0], [0, 0, 1.0, 2.0], [0, 0, 0, 1]])
    q = QS[2]
    fixed = nib.Nifti1Image(blob().astype(np.float32), aff)
    moving = nib.Nifti1Image(blob(q).astype(np.float32), aff)
    eng = reg.select_engine("numpy", "rigid", config={})
    res = eng.register(fixed, moving, outdir=tmp_path, params={"max_iter": 60, "tol": 1e-6})
    out = eng.apply(moving, fixed, res.transforms)
    a, b = np.asarray(out.dataobj), blob()
    sl = (slice(6, 18),) * 3
    assert np.abs(a[sl] - b[sl]).max() < 0.1 * b.max()
    # inverse undoes it
    back = eng.apply(out, fixed, res.transforms, invert=True)
    assert np.abs(np.asarray(back.dataobj)[sl] - blob(q)[sl]).max() < 0.15 * b.max()


def test_numpy_engine_rejects_other_kinds_and_grids(tmp_path):
    eng = reg.select_engine("numpy", "rigid", config={})
    img = nib.Nifti1Image(blob().astype(np.float32), reg._centred_affine(SHAPE, VOX))
    with pytest.raises(reg.EngineUnavailable):
        eng.register(img, img, kind="affine")
    other = nib.Nifti1Image(blob(shape=(20, 20, 20)).astype(np.float32), reg._centred_affine((20,) * 3, VOX))
    with pytest.raises(reg.RegistrationError):
        eng.register(img, other)


# ------------------------------------------------------------------ fake engines

SPREP_FAKE = '''#!{py}
import json, os, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("sprep-allineate {ver}")
    sys.exit(0)
mode = os.environ.get("FAKE_MODE", "ok")
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(a) + "\\n")
if mode == "fail":
    print("boom: bad input", file=sys.stderr)
    sys.exit(3)
out = a[a.index("--matrix") + 1]
if mode != "nooutput":
    json.dump({{"matrix": "x"}}, open(out, "w"))
    open(out[:-5] + ".txt", "w").write(
        "#Insight Transform File V1.0\\n#Transform 0\\nTransform: AffineTransform_double_3_3\\n"
        "Parameters: 1 0 0 0 1 0 0 0 1 -0.5 0 0\\nFixedParameters: 0 0 0\\n")
'''

ANTS_FAKE = '''#!{py}
import json, os, struct, sys
a = sys.argv[1:]
if a == ["--version"]:
    print("ANTs Version: 2.6.0.post1-gabcdef")
    sys.exit(0)
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(a) + "\\n")
prefix = a[a.index("--output") + 1][1:-1].split(",")[0]
par = [1, 0, 0, 0, 1, 0, 0, 0, 1, -0.5, 0, 0]
out = b""
for name, vals in (("AffineTransform_double_3_3", par), ("fixed", [0.0, 0.0, 0.0])):
    nb = name.encode() + b"\\0"
    out += struct.pack("<5i", 0, len(vals), 1, 0, len(nb)) + nb + struct.pack("<%dd" % len(vals), *vals)
open(prefix + "0GenericAffine.mat", "wb").write(out)
'''


def _install(dirpath, name, body, **kw):
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / name
    p.write_text(body.format(py=sys.executable, ver=kw.get("ver", "0.9.1")))
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.log"))
    monkeypatch.delenv("FAKE_MODE", raising=False)
    reg.clear_detection_cache()
    yield tmp_path
    reg.clear_detection_cache()


def _calls(tmp):
    f = tmp / "calls.log"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def _series():
    rng = np.random.default_rng(3)
    return rng.normal(size=(8, 8, 6, 3)) + 5


def test_detect_reports_missing_tools_with_reason(env):
    found = reg.detect_engines({})
    assert found["numpy"].available
    assert not found["sprep"].available and "sprep-allineate" in found["sprep"].reason
    assert not found["ants"].available and "fmri.registration.ants" in found["ants"].reason


def test_detect_config_key_beats_path(env):
    _install(env / "onpath", "sprep-allineate", SPREP_FAKE, ver="1.0.0")
    _install(env / "cfg", "sprep-allineate", SPREP_FAKE, ver="2.0.0")
    os.environ["PATH"] = str(env / "onpath")
    reg.clear_detection_cache()
    assert reg.detect_engines({})["sprep"].version == "1.0.0"
    cfg = {"fmri": {"registration": {"sprep": str(env / "cfg")}}}
    info = reg.detect_engines(cfg)["sprep"]
    assert info.version == "2.0.0" and info.path == str(env / "cfg" / "sprep-allineate")
    assert info.capabilities == ("rigid", "affine")
    # a file path works as well
    cfg = {"fmri": {"registration": {"sprep": str(env / "cfg" / "sprep-allineate")}}}
    assert reg.detect_engines(cfg)["sprep"].version == "2.0.0"


def test_detect_broken_tool_is_unavailable(env):
    p = env / "bin"
    p.mkdir()
    bad = p / "antsRegistration"
    bad.write_text("#!/bin/sh\necho oops >&2\nexit 1\n")
    bad.chmod(0o755)
    info = reg.detect_engines({"fmri": {"registration": {"ants": str(p)}}})["ants"]
    assert not info.available and "oops" in info.reason
    nonexec = {"fmri": {"registration": {"ants": str(env / "nothere")}}}
    assert "not an executable" in reg.detect_engines(nonexec)["ants"].reason


def test_auto_order_and_explicit_errors(env):
    cfg = {}
    assert reg.select_engine("auto", "rigid", cfg).info.name == "numpy"
    with pytest.raises(reg.EngineUnavailable):
        reg.select_engine("auto", "affine", cfg)
    with pytest.raises(reg.EngineUnavailable) as ei:
        reg.select_engine("ants", "rigid", cfg)
    assert "fmri.registration.ants" in str(ei.value) and "PATH" in str(ei.value)
    with pytest.raises(reg.EngineUnavailable):
        reg.select_engine("numpy", "affine", cfg)
    _install(env / "bin", "antsRegistration", ANTS_FAKE)
    c2 = {"fmri": {"registration": {"ants": str(env / "bin")}}}
    e = reg.select_engine("auto", "rigid", c2)
    assert e.info.name == "ants" and e.selection["requested"] == "auto"
    assert reg.select_engine("auto", "syn", c2).info.name == "ants"
    _install(env / "sbin", "sprep-allineate", SPREP_FAKE)
    c3 = {"fmri": {"registration": {"ants": str(env / "bin"), "sprep": str(env / "sbin")}}}
    assert reg.select_engine("auto", "rigid", c3).info.name == "sprep"
    assert reg.select_engine("auto", "affine", c3).info.name == "sprep"
    assert reg.select_engine("auto", "syn", c3).info.name == "ants"
    with pytest.raises(reg.EngineUnavailable):
        reg.select_engine("sprep", "syn", c3)


def test_sprep_wrapper_argv_no_shell_and_motion(env, monkeypatch):
    _install(env / "sbin", "sprep-allineate", SPREP_FAKE)
    cfg = {"fmri": {"registration": {"sprep": str(env / "sbin")}}}
    seen = []
    real = subprocess.run

    def spy(argv, **kw):
        seen.append(kw)
        assert isinstance(argv, list)
        return real(argv, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    out, p, rec = reg.motion_correct(_series(), voxel_size=VOX, engine="sprep", config=cfg)
    assert seen and all(kw.get("shell") is False for kw in seen)
    assert p.shape == (3, 6)
    # the fake writes an LPS translation of -0.5 in x = +0.5 in the RAS motion frame
    assert np.allclose(p, [0.5, 0, 0, 0, 0, 0], atol=1e-12)
    assert out.shape == (8, 8, 6, 3)
    assert rec["engine"]["name"] == "sprep" and rec["engine"]["version"] == "0.9.1"
    assert len(rec["commands"]) == 6  # two passes x 3 volumes
    argv = rec["commands"][0]
    bases = [c[c.index("--base") + 1] for c in rec["commands"]]
    assert bases[0] != bases[3]  # pass 2 uses the pass-1 realigned mean as base
    assert len(set(bases[:3])) == 1 and len(set(bases[3:])) == 1
    assert argv[0] == str(env / "sbin" / "sprep-allineate")
    for flag, val in (("--cost", "ls"), ("--dof", "6"), ("--levels", "3")):
        assert argv[argv.index(flag) + 1] == val
    assert "--base" in argv and "--source" in argv and argv[argv.index("--matrix") + 1].endswith(".json")
    assert len(_calls(env)) == 6
    json.dumps(rec)  # record is serialisable for sidecars


def test_sprep_failure_and_missing_output(env, monkeypatch):
    _install(env / "sbin", "sprep-allineate", SPREP_FAKE)
    cfg = {"fmri": {"registration": {"sprep": str(env / "sbin")}}}
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(reg.RegistrationError) as ei:
        reg.motion_correct(_series(), voxel_size=VOX, engine="sprep", config=cfg)
    assert "status 3" in str(ei.value) and "boom: bad input" in str(ei.value)
    monkeypatch.setenv("FAKE_MODE", "nooutput")
    with pytest.raises(reg.RegistrationError) as ei:
        reg.motion_correct(_series(), voxel_size=VOX, engine="sprep", config=cfg)
    assert "no ITK transform" in str(ei.value)


def test_ants_wrapper_argv_and_mat_output(env):
    _install(env / "bin", "antsRegistration", ANTS_FAKE)
    cfg = {"fmri": {"registration": {"ants": str(env / "bin")}}}
    out, p, rec = reg.motion_correct(_series(), voxel_size=VOX, engine="ants", config=cfg,
                                     save_transforms=env / "itk")
    assert np.allclose(p, [0.5, 0, 0, 0, 0, 0], atol=1e-12)
    argv = rec["commands"][0]
    assert argv[:3] == [str(env / "bin" / "antsRegistration"), "-d", "3"]
    assert "Rigid[0.1]" in argv
    assert any(a.startswith("MeanSquares[") and a.endswith(",1,32]") for a in argv)
    r = argv[argv.index("-r") + 1]
    assert r.startswith("[") and r.endswith(",1]")  # quoted bracket form, passed as one argument
    assert "100x50x25" in argv[argv.index("-c") + 1]
    files = sorted((env / "itk").iterdir())
    assert len(files) == 3
    assert np.allclose(reg.read_itk_transform(files[0]), motion.rigid_matrix([0.5, 0, 0, 0, 0, 0]))


def test_ants_syn_argv_and_missing_warp(env):
    _install(env / "bin", "antsRegistration", ANTS_FAKE)
    cfg = {"fmri": {"registration": {"ants": str(env / "bin")}}}
    eng = reg.select_engine("ants", "syn", cfg)
    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4))
    with pytest.raises(reg.RegistrationError) as ei:
        eng.register(img, img, kind="syn", outdir=env / "o", params={"metric": "mi", "mask_metric": True},
                     fixed_mask=img, moving_mask=img)
    assert "no warp field" in str(ei.value)
    argv = eng.commands[0]
    assert "SyN[0.1,3,0]" in argv and any(a.startswith("MI[") for a in argv)
    assert "-x" in argv and argv.count("-m") == 6  # MI plus mask term in each of the three stages


def test_ants_apply_argv(env):
    _install(env / "bin", "antsRegistration", ANTS_FAKE)
    _install(env / "bin", "antsApplyTransforms", "#!{py}\nimport sys, json, os\n"
             "a = sys.argv[1:]\nopen(os.environ['FAKE_LOG'], 'a').write(json.dumps(a) + '\\n')\n"
             "import nibabel as nib, numpy as np\n"
             "nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), a[a.index('-o') + 1])\n")
    cfg = {"fmri": {"registration": {"ants": str(env / "bin")}}}
    eng = reg.select_engine("ants", "rigid", cfg)
    img = nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4))
    out = eng.apply(img, img, ["w.nii.gz", "a.mat"], interp="nearest")
    assert np.asarray(out.dataobj).shape == (4, 4, 4)
    a = _calls(env)[0]
    assert a[a.index("-n") + 1] == "NearestNeighbor"
    assert [a[i + 1] for i, v in enumerate(a) if v == "-t"] == ["w.nii.gz", "a.mat"]
    eng.apply(img, img, ["a.mat"], invert=True)
    assert "[a.mat,1]" in _calls(env)[1]


# ------------------------------------------------------------------ real tools (skip when absent)

def _real(name, need="rigid"):
    reg.clear_detection_cache()
    info = reg.detect_engines()[name]
    if not info.available:
        pytest.skip("%s not available: %s" % (name, info.reason))
    return info


def _rel_err(p, qs):
    """Per-pair (mm, per-axis deg) error of the estimated relative motion against the known one.

    Volume i is generated as f(Q_i x) and realigned by T_i, so Q_i T_i is common and T_i T_j^-1 = Q_i^-1 Q_j.
    """
    M = motion.rigid_matrix
    out = []
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            D = M(p[i]) @ np.linalg.inv(M(p[j])) @ np.linalg.inv(np.linalg.inv(M(qs[i])) @ M(qs[j]))
            out.append((float(np.linalg.norm(D[:3, 3])), np.degrees(reg.matrix_to_params(D)[3:])))
    return out


def _check_series(engine):
    qs = [[0] * 6, QS[0], QS[2]]
    data = np.stack([blob(q) for q in qs], axis=3)
    _, p, rec = reg.motion_correct(data, voxel_size=VOX, engine=engine)
    assert rec["engine"]["name"] == engine
    for mm, deg in _rel_err(p, qs):
        assert mm < 0.5, "translation error %.3f mm" % mm
        assert np.abs(deg).max() < 1.0, "per-axis rotation error (rx, ry, rz) deg: %s" % np.round(deg, 3)


def _check_register_truth(engine, q):
    aff = reg._centred_affine(SHAPE, VOX)
    fixed = nib.Nifti1Image(blob().astype(np.float32), aff)
    moving = nib.Nifti1Image(blob(q).astype(np.float32), aff)
    est = reg.matrix_to_params(reg.read_itk_transform(
        reg.select_engine(engine, "rigid").register(fixed, moving, kind="rigid").transforms[0]))
    truth = reg.matrix_to_params(np.linalg.inv(motion.rigid_matrix(q)))
    assert np.abs(est[:3] - truth[:3]).max() < 0.5, "translation error mm: %s" % np.round(est[:3] - truth[:3], 3)
    d = np.degrees(est[3:] - truth[3:])
    assert np.abs(d).max() < 1.0, "per-axis rotation error (rx, ry, rz) deg: %s" % np.round(d, 3)


@pytest.mark.parametrize("engine", ["numpy", "ants", "sprep"])
@pytest.mark.parametrize("q", QS)
def test_engine_register_matches_known_truth(engine, q):
    if engine != "numpy":
        _real(engine)
    _check_register_truth(engine, q)


@pytest.mark.parametrize("engine", ["numpy", "ants", "sprep"])
def test_engine_motion_correct_matches_known_truth(engine):
    if engine != "numpy":
        _real(engine)
    _check_series(engine)


def test_itk_text_rotation_signs(tmp_path):
    """A known RAS rotation written as ITK (LPS) text: conjugation by diag(-1, -1, 1) flips the x-z and y-z entries."""
    q = np.array([0.0, 0.0, 0.0, 0.05, 0.03, 0.02])
    path = reg.write_itk_transform(tmp_path / "t.txt", motion.rigid_matrix(q))
    par = [l for l in open(path) if l.startswith("Parameters:")][0].split()[1:]
    A = np.array(par[:9], dtype=float).reshape(3, 3)
    R = motion.rigid_matrix(q)[:3, :3]
    L = np.diag([-1.0, -1.0, 1.0])
    assert np.allclose(A, L @ R @ L)
    assert A[0, 1] == pytest.approx(R[0, 1])  # x-y entries keep their sign (rz unchanged)
    assert A[0, 2] == pytest.approx(-R[0, 2]) and A[1, 2] == pytest.approx(-R[1, 2])  # x-z, y-z flip
    back = reg.matrix_to_params(reg.read_itk_transform(path))
    assert np.allclose(back, q, atol=1e-9)


# ------------------------------------------------------------------ viewer registration

def test_window_hook():
    from brkraw_fmri import window

    assert "hook" in window.__all__
    assert isinstance(window.hook, window.FmriWindowHook)
    assert window.hook.name == "fMRI"
    assert callable(window.hook.build_tab)


def test_window_import_without_display():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    env.pop("DISPLAY", None)
    subprocess.run([sys.executable, "-B", "-c", "import brkraw_fmri.window"], env=env, check=True)


def test_window_entry_point():
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    group = "brkraw.viewer.hook"
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as f:
        target = tomllib.load(f)["project"]["entry-points"][group]["fmri"]
    assert target == "brkraw_fmri.window:hook"

    from brkraw_fmri import window

    assert EntryPoint(name="fmri", value=target, group=group).load() is window.hook
