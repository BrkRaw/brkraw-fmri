"""Brain mask with niseg (subprocess): command, errors, config, step, underlay, cache, cancel, QC, layout."""
import json
import os
import stat
import sys
import time

import numpy as np
import pytest
from brkraw.core import config as bconfig

from brkraw_fmri import Cancelled, niseg, viewer
from test_viewer_hook import AFFINE, SHAPE, TR, FakeApp, LabelAPI, _walk, gui, make_data

FAKE = """#!{py}
import json, sys
args = sys.argv[1:]
if args[:1] == ["-c"]:
    print("9.9.9")
    sys.exit(0)
if {fail}:
    sys.stderr.write("line1\\nCUDA exploded\\n")
    sys.exit(3)
import nibabel as nib
import numpy as np
out = args[args.index("-o") + 1]
img = nib.load(args[-1])
m = np.zeros(img.shape, dtype=np.uint8)
m[: img.shape[0] // 2] = 1
nib.save(nib.Nifti1Image(m, img.affine), out)
json.dump(args, open(out + ".args.json", "w"))
"""

SLEEPER = """#!{py}
import os, sys, time
if sys.argv[1:2] == ["-c"]:
    sys.exit(1)
open({pid!r}, "w").write(str(os.getpid()))
time.sleep(120)
"""


def script(tmp_path, body, name="fake_python"):
    p = tmp_path / name
    p.write_text(body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


@pytest.fixture
def fake(tmp_path):
    return script(tmp_path, FAKE.format(py=sys.executable, fail=False))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "brkraw_cache"
    monkeypatch.setattr(bconfig, "cache_dir", lambda root_=None: root)
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: {})
    return root


class NisegAPI(LabelAPI):
    scan_id = 3
    reco_id = 1
    dataset_path = "/data/study1"
    underlay = None

    def get_underlay(self):
        return self.underlay


def make_ctl(tmp_path):
    app = FakeApp(tmp_path)
    app.viewer_api = NisegAPI(make_data(), tmp_path)
    c = viewer.FmriController(app)
    c.tr = TR
    return c


def opts(fake, **kw):
    return dict({"niseg_python": fake, "niseg_model": "model-a", "niseg_device": "cpu"}, **kw)


# ---- niseg module
def test_build_command_and_device():
    cmd = niseg.build_command("/p/python", "m1", "gpu", "/w/in.nii.gz", "/w/out.nii.gz")
    assert cmd == ["/p/python", "-m", "niseg", "predict", "--model", "m1", "--device", "gpu",
                   "-o", "/w/out.nii.gz", "/w/in.nii.gz"]
    with pytest.raises(ValueError, match="device"):
        niseg.build_command("p", "m", "tpu", "i", "o")


def test_find_python_and_settings():
    cfg = {"fmri": {"niseg": {"python": " ~/venv/bin/python ", "model": "m", "device": ""}}}
    assert niseg.find_python(cfg) == os.path.expanduser("~/venv/bin/python")
    assert niseg.settings(cfg) == {"python": " ~/venv/bin/python ".strip(), "model": "m", "device": "cpu", "home": ""}
    assert niseg.find_python({}) is None
    assert niseg.find_python({"fmri": {"niseg": {"python": ""}}}) is None
    assert niseg.find_python(None) is None


def test_resolve_model(tmp_path):
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    assert niseg.resolve_model(str(run_dir)) == str(run_dir)
    assert niseg.resolve_model("some-model-id") == "some-model-id"
    for bad in ("/no/such/dir", "./nope", "../nope", "~/nope-model-xyz"):
        with pytest.raises(ValueError, match="model path not found: " + bad.replace(".", r"\.")):
            niseg.resolve_model(bad)
    with pytest.raises(ValueError, match="model"):
        niseg.resolve_model("")


def test_run_reads_mask_back_and_records(tmp_path, fake):
    img = make_data().mean(axis=3)
    seen = []
    mask, rec = niseg.run(img, AFFINE, python=fake, model="model-a", device="cpu", workdir=tmp_path / "w",
                          progress=lambda a, b: seen.append(a))
    assert mask.dtype == bool and mask.shape == img.shape
    assert mask[:4].all() and not mask[4:].any()
    assert rec["command"][1:6] == ["-m", "niseg", "predict", "--model", "model-a"]
    assert rec["versions"]["niseg"] == "9.9.9" and rec["seconds"] >= 0
    assert "niseg running" in seen
    args = json.load(open(str(tmp_path / "w" / "niseg_mask.nii.gz") + ".args.json"))
    assert args[:2] == ["-m", "niseg"] and args[-1].endswith("niseg_input.nii.gz")


def test_run_errors(tmp_path, fake):
    img = np.ones((4, 4, 2))
    with pytest.raises(ValueError, match="niseg interpreter not found: /no/python"):
        niseg.run(img, AFFINE, python="/no/python", model="m", workdir=tmp_path)
    with pytest.raises(ValueError, match="model path not found: /no/model"):
        niseg.run(img, AFFINE, python=fake, model="/no/model", workdir=tmp_path)
    bad = script(tmp_path, FAKE.format(py=sys.executable, fail=True), "bad_python")
    with pytest.raises(ValueError, match=r"(?s)exit 3.*CUDA exploded"):
        niseg.run(img, AFFINE, python=bad, model="m", workdir=tmp_path)
    nothing = script(tmp_path, "#!%s\nimport sys\nsys.exit(0)\n" % sys.executable, "none_python")
    with pytest.raises(ValueError, match="wrote no mask"):
        niseg.run(img, AFFINE, python=nothing, model="m", workdir=tmp_path)
    with pytest.raises(ValueError, match="3D"):
        niseg.run(np.ones((2, 2, 2, 2)), AFFINE, python=fake, model="m", workdir=tmp_path)


def test_run_timeout_and_cancel_kill_the_process(tmp_path):
    import threading

    pid_file = tmp_path / "pid"
    sleeper = script(tmp_path, SLEEPER.format(py=sys.executable, pid=str(pid_file)), "sleeper")
    with pytest.raises(ValueError, match="timed out"):
        niseg.run(np.ones((4, 4, 2)), AFFINE, python=sleeper, model="m", workdir=tmp_path / "a", timeout=1.0)
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    ev = threading.Event()
    threading.Timer(1.5, ev.set).start()
    pid_file.unlink()
    with pytest.raises(Cancelled):
        niseg.run(np.ones((4, 4, 2)), AFFINE, python=sleeper, model="m", workdir=tmp_path / "b", cancel=ev)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_resample_nearest_through_affines():
    src_aff = np.diag([1.0, 1.0, 1.5, 1.0])
    m = np.zeros((16, 16, 8), dtype=bool)
    m[:8] = True
    out = niseg.resample_nearest(m, src_aff, (8, 8, 4), AFFINE)
    assert out.shape == (8, 8, 4) and out[:4].all() and not out[4:].any()
    far = niseg.resample_nearest(m, np.eye(4) + _shift(100), (8, 8, 4), AFFINE)
    assert not far.any()  # a grid that does not overlap is empty


def _shift(v):
    a = np.zeros((4, 4))
    a[:3, 3] = v
    return a


def test_mask_qc_numbers():
    m = np.zeros((10, 10, 10), dtype=bool)
    m[1:4, 1:4, 1:4] = True  # 27 voxels
    m[7, 7, 7] = True  # a second component, 1 voxel
    qc = niseg.mask_qc(m, (2.0, 2.0, 3.0))
    assert qc["n_voxels"] == 28 and qc["n_components"] == 2
    assert qc["volume_mm3"] == pytest.approx(28 * 12.0)
    assert qc["largest_fraction"] == pytest.approx(27 / 28)
    empty = niseg.mask_qc(np.zeros((3, 3, 3), dtype=bool), (1, 1, 1))
    assert empty["n_components"] == 0 and empty["volume_mm3"] == 0.0
    assert "2 components" in niseg.qc_line(qc) and "mm3" in niseg.qc_line(qc)


# ---- controller: config and disabled state
def test_config_fallback_and_field_override(tmp_path, monkeypatch):
    ctl = make_ctl(tmp_path)
    assert not ctl.niseg_enabled()
    cfg = {"fmri": {"niseg": {"python": "/cfg/python", "model": "cfg-model", "device": "gpu", "home": ""}}}
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: cfg)
    assert ctl.niseg_settings() == {"python": "/cfg/python", "model": "cfg-model", "device": "gpu", "home": ""}
    assert ctl.niseg_enabled()
    over = ctl.niseg_settings({"niseg_model": "other", "niseg_python": "  ", "niseg_device": "cpu"})
    assert over == {"python": "/cfg/python", "model": "other", "device": "cpu", "home": ""}
    # device defaults to cpu
    monkeypatch.setattr(bconfig, "resolve_config", lambda root=None: {"fmri": {"niseg": {"python": "p", "model": "m"}}})
    assert ctl.niseg_settings()["device"] == "cpu"


def test_disabled_without_config_refuses(tmp_path):
    ctl = make_ctl(tmp_path)
    with pytest.raises(ValueError, match="set fmri.niseg.python and fmri.niseg.model in the brkraw config"):
        ctl.run_niseg({})
    assert ctl.status == niseg.DISABLED_MSG
    with pytest.raises(ValueError, match="fmri.niseg.python"):
        ctl.run_preprocess({"niseg": True, "detrend": 1})
    assert not ctl.running


# ---- controller: the step
def test_step_adds_layer_selects_mask_and_feeds_glm(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    ctl.generate_blocks(20.0, 20.0, 20.0, 5, "stim")
    ctl.run_niseg(opts(fake))
    assert ctl.running == "Brain mask"
    ctl.wait()
    api = ctl.app.viewer_api
    lab = [(k, v) for k, v in api.layers.overlays.items() if v[0] == "brain (niseg)"]
    assert len(lab) == 1 and lab[0][1][2]["kind"] == "label"
    arr = lab[0][1][1]
    assert arr.shape == SHAPE[:3] and set(np.unique(arr)) == {0, 1} and arr[:4].all() and not arr[4:].any()
    assert api.names[(lab[0][0], 1)] == "brain"
    assert ctl.mask_text() == "brain (niseg)" and ctl.mask_sel[0] == "layer"
    assert "brain (niseg)" in ctl.mask_choices()
    assert "mask QC: volume" in ctl.status and "components" in ctl.status
    assert ctl.niseg_record["input"] == "mean" and ctl.niseg_record["qc"]["n_components"] == 1
    ctl.run_glm({"contrasts": [{"name": "stim", "vector": "1"}]})
    ctl.wait()
    assert int(np.asarray(ctl.glm_mask).sum()) == 4 * 8 * 4  # the GLM runs inside the brain mask
    # a second run replaces the layer
    ctl.run_niseg(opts(fake))
    ctl.wait()
    assert len([1 for v in api.layers.overlays.values() if v[0] == "brain (niseg)"]) == 1


def test_step_failure_reports_in_status(tmp_path):
    ctl = make_ctl(tmp_path)
    ctl.run_niseg({"niseg_python": "/no/python", "niseg_model": "m"})
    ctl.wait()
    assert ctl.status == "error: niseg interpreter not found: /no/python"
    assert ctl.mask_sel is None and not ctl.running


def test_preprocess_runs_mask_first_then_the_other_steps(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    steps = ctl.preprocess_steps(dict(opts(fake), niseg=True, detrend=1))
    assert [s["name"] for s in steps] == ["niseg", "detrend"]
    ctl.run_preprocess(dict(opts(fake), niseg=True, detrend=1))
    ctl.wait()  # the mask
    assert ctl.mask_text() == "brain (niseg)" and ctl.preprocessed is None
    ctl.wait()  # then the pipeline
    assert ctl.data_kind == "Preprocessed" and ctl.preprocessed is not None
    assert [s["name"] for s in ctl.pipeline_record] == ["detrend"]


def test_mask_alone_is_a_valid_step(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    ctl.run_preprocess(dict(opts(fake), niseg=True))
    ctl.wait()
    ctl.wait()
    assert ctl.mask_text() == "brain (niseg)" and ctl.preprocessed is None


# ---- controller: underlay, cache, cancel
def test_underlay_input_is_resampled_to_the_functional_grid(tmp_path, fake):
    ctl = make_ctl(tmp_path)
    with pytest.raises(ValueError, match="underlay: got none"):
        ctl.run_niseg(opts(fake, niseg_input="underlay"))
    ctl.app.viewer_api.underlay = (np.random.default_rng(0).random((16, 16, 8)), np.diag([1.0, 1.0, 1.5, 1.0]))
    ctl.run_niseg(opts(fake, niseg_input="underlay"))
    ctl.wait()
    arr = next(v[1] for v in ctl.app.viewer_api.layers.overlays.values() if v[0] == "brain (niseg)")
    assert arr.shape == SHAPE[:3] and arr[:4].all() and not arr[4:].any()
    assert ctl.niseg_record["input"] == "underlay"
    # the niseg input was the underlay grid, not the functional one
    args = ctl.niseg_record["command"]
    assert args[-1].endswith("niseg_input.nii.gz")


def test_mask_is_cached_and_reused(tmp_path, fake, isolated):
    ctl = make_ctl(tmp_path)
    ctl.run_niseg(opts(fake))
    ctl.wait()
    files = sorted((isolated / "fmri").glob("*_mask-*"))
    assert [f.suffix for f in files] == [".json", ".npy"]
    rec = json.loads(files[0].read_text())
    assert rec["kind"] == "mask" and rec["record"]["qc"]["n_components"] == 1
    assert len(files[0].stem.split("_mask-")[1]) == 8
    assert "cached" in ctl.status
    # a new run with an interpreter that would fail still succeeds: the mask comes from the cache
    broken = script(tmp_path, "#!%s\nimport sys\nsys.exit(9)\n" % sys.executable, "broken")
    ctl.run_niseg(opts(broken))
    ctl.wait()
    assert "from the cache" in ctl.status and ctl.mask_text() == "brain (niseg)"
    # another model is another key
    ctl.run_niseg(opts(fake, niseg_model="model-b"))
    ctl.wait()
    assert len(list((isolated / "fmri").glob("*_mask-*.npy"))) == 2


def test_cancel_kills_the_subprocess(tmp_path):
    pid_file = tmp_path / "pid"
    sleeper = script(tmp_path, SLEEPER.format(py=sys.executable, pid=str(pid_file)), "sleeper")
    ctl = make_ctl(tmp_path)
    ctl.run_niseg({"niseg_python": sleeper, "niseg_model": "m"})
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.1)
    pid = int(pid_file.read_text())
    os.kill(pid, 0)  # alive
    ctl.cancel()
    ctl.wait()
    assert ctl.status == "Brain mask cancelled" and not ctl.running
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert ctl.mask_sel is None


# ---- layout (needs the GUI smoke switch)
@gui
def test_layout_average_data_on_top_and_one_mask_row(tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip("no display: %s" % exc)
    try:
        app = FakeApp(tmp_path)
        app.viewer_api = LabelAPI(make_data(), tmp_path)
        tab = viewer.hook.build_tab(root, app)
        tab.pack()
        v = tab.fmri_vars
        root.update()
        # Mask, label, Labels and Plot markers share one row
        assert v["marker_box"].master is v["mask_box"].master
        top = v["mask_box"].master.master
        assert top.grid_slaves(row=4) == []
        # the Average data drop-down is the first row of the Average tab, above the epoch window
        data_frame = v["input_boxes"]["average"][1].master
        rows = {w.winfo_class() + str(w.grid_info()["row"]): w for w in data_frame.master.grid_slaves()}
        assert data_frame.grid_info()["row"] == 0
        others = [int(w.grid_info()["row"]) for w in data_frame.master.grid_slaves() if w is not data_frame]
        assert others and min(others) > 0 and rows
        # the Preprocess tab has the three fields, prefilled and editable, and the step is disabled without config
        assert set(v["niseg"]) == {"python", "model", "device", "home", "input"}
        assert v["niseg"]["device"].get() == "cpu"
        assert v["niseg_note"].get() == niseg.DISABLED_MSG
        assert "disabled" in v["niseg_check"].state()
        v["niseg"]["python"].set("/x/python")
        v["niseg"]["model"].set("m")
        root.update()
        assert v["niseg_note"].get() == "" and "disabled" not in v["niseg_check"].state()
        v["niseg_on"].set(True)
        o = v["pp_opts"]()
        assert o["niseg"] is True and o["niseg_python"] == "/x/python" and o["niseg_input"] == "mean"
    finally:
        root.destroy()


def test_run_passes_niseg_home_env(tmp_path, monkeypatch):
    body = FAKE.format(py=sys.executable, fail=False) + (
        "import os\nopen(out + '.home', 'w').write(os.environ.get('NISEG_HOME', '-'))\n")
    envfake = script(tmp_path, body, "env_python")
    img = np.ones((4, 4, 2))
    monkeypatch.delenv("NISEG_HOME", raising=False)
    niseg.run(img, AFFINE, python=envfake, model="m", home=str(tmp_path / "h"), workdir=tmp_path / "w1")
    assert open(str(tmp_path / "w1" / "niseg_mask.nii.gz") + ".home").read() == str(tmp_path / "h")
    niseg.run(img, AFFINE, python=envfake, model="m", home="", workdir=tmp_path / "w2")
    assert open(str(tmp_path / "w2" / "niseg_mask.nii.gz") + ".home").read() == "-"
