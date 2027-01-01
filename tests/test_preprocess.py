import importlib
import json
import re
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import brkraw_fmri
from brkraw_fmri import preprocess as pp


def _data(t=100, shape=(4, 4, 3), seed=0):
    rng = np.random.default_rng(seed)
    return 100 + rng.normal(size=shape + (t,))


def test_discard():
    d = _data()
    out = pp.discard_volumes(d, 5)
    assert out.shape[-1] == 95 and np.array_equal(out, d[..., 5:])
    with pytest.raises(ValueError):
        pp.discard_volumes(d, 100)


def test_detrend_removes_linear_keeps_mean():
    t = np.arange(100)
    d = _data() + 0.5 * t
    out = pp.detrend(d, 1)
    x = np.linspace(-1, 1, 100)
    assert abs(np.corrcoef(out[0, 0, 0], x)[0, 1]) < 1e-9
    assert abs(out.mean() - d.mean()) < 1e-6


def test_detrend_mask_leaves_outside():
    d = _data() + np.arange(100)
    m = np.zeros(d.shape[:3], bool)
    m[1, 1, 1] = True
    out = pp.detrend(d, 1, m)
    assert np.array_equal(out[0, 0, 0], d[0, 0, 0])
    assert not np.allclose(out[1, 1, 1], d[1, 1, 1])


def test_regress_nuisance():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(100, 2))
    d = _data() + 3 * c[:, 0]
    out = pp.regress_nuisance(d, c)
    flat = out.reshape(-1, 100)
    assert np.abs(flat @ (c - c.mean(0))).max() < 1e-6
    with pytest.raises(ValueError):
        pp.regress_nuisance(d, c[:50])


def test_motion_confounds():
    p = np.random.default_rng(2).normal(size=(20, 6))
    assert pp.motion_confounds(p, 6).shape == (20, 6)
    c12 = pp.motion_confounds(p, 12)
    assert c12.shape == (20, 12) and np.all(c12[0, 6:] == 0)
    assert np.allclose(c12[1, 6:], p[1] - p[0])
    c24 = pp.motion_confounds(p, 24)
    assert c24.shape == (20, 24) and np.allclose(c24[:, 12:], c12 ** 2)
    with pytest.raises(ValueError):
        pp.motion_confounds(p, 7)


def test_bandpass_keeps_inband_removes_outband():
    tr = 1.0
    t = np.arange(200) * tr
    d = np.zeros((2, 2, 2, 200)) + 10
    d += np.sin(2 * np.pi * 0.05 * t) + np.sin(2 * np.pi * 0.3 * t)
    out = pp.bandpass(d, tr, 0.01, 0.1)
    expect = 10 + np.sin(2 * np.pi * 0.05 * t)
    assert np.allclose(out[0, 0, 0], expect, atol=1e-8)


def test_smooth_preserves_mean_and_widens():
    d = np.zeros((15, 15, 15, 2))
    d[7, 7, 7, :] = 1.0
    out = pp.smooth(d, 4.0, (1.0, 1.0, 1.0))
    assert abs(out[..., 0].sum() - 1.0) < 1e-9
    assert out[7, 7, 7, 0] < 1.0 and out[8, 7, 7, 0] > 0
    # FWHM check: half max at ~ 2 voxels along x
    prof = out[:, 7, 7, 0]
    assert prof[9] < prof[7] * 0.7 and prof[5] == pytest.approx(prof[9])
    assert np.array_equal(pp.smooth(d, 0, (1, 1, 1)), d)


def test_smooth_voxel_size_anisotropic():
    d = np.zeros((15, 15, 15))
    d[7, 7, 7] = 1.0
    out = pp.smooth(d, 4.0, (1.0, 4.0, 1.0))
    # large voxel along y -> sigma < 1 voxel there: less spread than x
    assert out[7, 8, 7] < out[8, 7, 7]


def test_intensity_mask_and_mask_mean():
    d = np.zeros((6, 6, 2, 10))
    d[1:5, 1:5, :, :] = 100.0
    m = pp.intensity_mask(d)
    assert m.sum() == 4 * 4 * 2 and m.dtype == bool
    assert pp.intensity_mask(d, 50.0).sum() == m.sum()
    assert np.allclose(pp.mask_mean(d, m), 100.0)
    assert pp.mask_mean(d, None).shape == (10,)


def test_run_pipeline_order_and_record():
    d = _data(t=60) + np.arange(60) * 0.3
    mot = np.random.default_rng(3).normal(size=(60, 6)) * 0.01
    mask = np.ones(d.shape[:3], bool)
    steps = [{"name": "discard", "n": 4}, {"name": "detrend", "order": 1},
             {"name": "regress", "motion": 6, "global": True},
             {"name": "bandpass"}, {"name": "smooth", "fwhm_mm": 1.0}]
    out, rec = pp.run_pipeline(d, 2.0, steps, voxel_size=(1, 1, 1), mask=mask, motion=mot)
    assert out.shape[-1] == 56
    assert [r["name"] for r in rec] == ["discard", "detrend", "regress", "bandpass", "smooth"]
    with pytest.raises(ValueError):
        pp.run_pipeline(d, 2.0, [{"name": "bogus"}], voxel_size=(1, 1, 1))
    with pytest.raises(ValueError):
        pp.run_pipeline(d, 2.0, [{"name": "regress", "motion": 6}], voxel_size=(1, 1, 1))


def _prog_run(steps, split=None):
    got = []
    mot = np.zeros((20, 6))

    def sink(label, frac):
        got.append((label, frac))

    d = _data(t=20)
    kw = dict(voxel_size=(1, 1, 1), motion=mot)
    if split is None:
        pp.run_pipeline(d, 2.0, steps, progress=sink, **kw)
    else:
        cur, _ = pp.run_pipeline(d, 2.0, steps[:split], progress=sink, full_steps=steps, **kw)
        pp.run_pipeline(cur, 2.0, steps[split:], progress=sink, full_steps=steps, start=split, **kw)
    return got


def test_progress_weighted_and_split(monkeypatch):
    import brkraw_fmri.motion as motion_mod

    def fake_realign(cur, *, voxel_size, reference, mask, progress, cancel):
        n = cur.shape[3]
        for k in range(n + 1):
            progress("realign", k / n)
        return cur, np.zeros((n, 6))

    monkeypatch.setattr(motion_mod, "realign", fake_realign)
    steps = [{"name": "discard", "n": 2}, {"name": "motion"}, {"name": "detrend", "order": 1},
             {"name": "smooth", "fwhm_mm": 1.0}]
    full = _prog_run(steps)
    fr = [f for _, f in full]
    assert fr == sorted(fr) and fr[-1] == 1.0
    total = 20.0 + 3.0
    start = 1.0 / total
    n = 18
    k = [i for i, (lab, _) in enumerate(full) if lab == "motion"]
    assert abs(full[k[1 + n // 2]][1] - (start + 20.0 / total * (n // 2) / n)) < 0.01
    assert _prog_run(steps, split=2) == full


# -- smoothing in Rust and in numpy ------------------------------------------------------------

ACCEL = Path(__file__).resolve().parents[1] / "src" / "accel"


@pytest.fixture
def choose(monkeypatch):
    """``choose(module)`` puts ``module`` in the place of the Rust module; None: absent."""
    def put(module):
        # an imported module is also an attribute of the package, and that one comes first
        monkeypatch.delattr(brkraw_fmri, "_accel", raising=False)
        monkeypatch.setitem(sys.modules, "brkraw_fmri._accel", module)
        pp._accelerator.cache_clear()

    yield put
    pp._accelerator.cache_clear()


@pytest.fixture
def rust():
    # only an absent module skips; one that is broken fails here
    try:
        return importlib.import_module("brkraw_fmri._accel")
    except ModuleNotFoundError as exc:
        if exc.name != "brkraw_fmri._accel":
            raise
        pytest.skip("brkraw_fmri._accel is not in the package")


def _noise(shape, dtype=np.float64):
    return np.random.default_rng(3).normal(100, 30, shape).astype(dtype)


def _broken(shape):
    d = _noise(shape)
    d[1, 1, 1, 0], d[3, 2, 1, 1], d[0, 0, 0, 2] = np.nan, np.inf, -np.inf
    return d


SMOOTH_CASES = {
    "f32": lambda: _noise((6, 5, 4, 20), np.float32),
    "f64": lambda: _noise((6, 5, 4, 20)),
    "i16": lambda: _noise((6, 5, 4, 20), np.int16),
    "bool": lambda: _noise((6, 5, 4, 20)) > 100,
    "list": lambda: _noise((4, 3, 3, 2)).tolist(),
    "big-endian f32": lambda: _noise((6, 5, 4, 20)).astype(">f4"),
    "Fortran f32": lambda: np.asfortranarray(_noise((6, 5, 4, 20), np.float32)),
    "Fortran f64": lambda: np.asfortranarray(_noise((6, 5, 4, 20))),
    "strides f32": lambda: _noise((12, 5, 8, 20), np.float32)[::2, ::-1, 1::2, ::3],
    "strides f64": lambda: _noise((12, 5, 8, 20))[::2, ::-1, 1::2, ::3],
    "3D f32": lambda: _noise((6, 5, 4), np.float32),
    "3D f64": lambda: _noise((6, 5, 4)),
    "3D Fortran": lambda: np.asfortranarray(_noise((6, 5, 4))),
    "1 volume": lambda: _noise((6, 5, 4, 1)),
    "15 volumes": lambda: _noise((6, 5, 4, 15)),
    "16 volumes": lambda: _noise((6, 5, 4, 16)),
    "17 volumes": lambda: _noise((6, 5, 4, 17)),
    "40 volumes": lambda: _noise((6, 5, 4, 40)),
    "kernel wider than an axis": lambda: _noise((2, 3, 30, 3)),
    "axis of length 1": lambda: _noise((6, 1, 4, 3)),
    "NaN and infinity": lambda: _broken((6, 5, 4, 3)),
}


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("case", list(SMOOTH_CASES))
def test_smooth_rust_equals_numpy(case, threads, rust, choose, monkeypatch):
    monkeypatch.setattr("brkraw_fmri.motion._default_jobs", lambda: threads)
    calls = []

    def spy(data, kernels, n):
        calls.append((data.dtype, n))
        return rust.smooth(data, kernels, n)

    data = SMOOTH_CASES[case]()
    before = np.array(data)
    single = isinstance(data, np.ndarray) and data.dtype.kind == "f" and data.dtype.itemsize == 4
    with np.errstate(invalid="ignore"):
        choose(None)
        expected = pp.smooth(data, 1.5, (0.5, 0.7, 1.1))
        assert not calls
        choose(SimpleNamespace(smooth=spy, __version__="1"))
        got = pp.smooth(data, 1.5, (0.5, 0.7, 1.1))
    assert calls == [(np.dtype(np.float32 if single else np.float64), threads)]
    assert got.dtype == expected.dtype == np.float64 and got.shape == expected.shape
    assert np.array_equal(got, expected, equal_nan=True)
    assert got.flags.writeable and not np.may_share_memory(got, data)
    assert np.array_equal(np.array(data), before, equal_nan=before.dtype.kind == "f")


@pytest.mark.parametrize("code", ["numpy", "rust"])
def test_smooth_checks_are_the_same(code, choose, request):
    choose(request.getfixturevalue("rust") if code == "rust" else None)
    for dtype in (np.float32, np.float64):
        d = _noise((4, 4, 3, 2), dtype)
        with pytest.raises(ValueError, match="3D or 4D"):
            pp.smooth(d[0, 0], 1.0, (1, 1, 1))
        with pytest.raises(ValueError, match="3 values"):
            pp.smooth(d, 1.0, (1, 1))
        with pytest.raises(ValueError, match="empty axis"):
            pp.smooth(d[:0], 1.0, (1, 1, 1))
        none = pp.smooth(d[..., :0], 1.0, (1, 1, 1))
        assert none.shape == (4, 4, 3, 0) and none.dtype == np.float64
        for width in (0, -1.0):
            for given in (d, np.asfortranarray(d), d[::2, ::-1]):
                same = pp.smooth(given, width, (1, 1, 1))
                assert same.dtype == np.float64 and np.array_equal(same, given)
                assert same.flags.c_contiguous and same.flags.writeable
                assert not np.may_share_memory(same, given)
    fixed = _noise((4, 4, 3, 2))
    fixed.flags.writeable = False
    assert pp.smooth(fixed, 1.0, (1, 1, 1)).flags.writeable


K3 = np.array([0.25, 0.5, 0.25])


def _skewed(dtype=np.float64):
    """Noise in a C-contiguous array that starts one byte off its alignment."""
    d = _noise((4, 4, 3, 2), dtype)
    out = np.zeros(d.nbytes + 1, np.uint8)[1:].view(dtype).reshape(d.shape)
    out[...] = d
    return out


# One table of wrong values for each argument of the Rust function: all are a ValueError.
WRONG_DATA = {
    "None": lambda: None,
    "number": lambda: 1.0,
    "text": lambda: "data",
    "list": lambda: _noise((4, 4, 3, 2)).tolist(),
    "0D": lambda: np.array(1.0),
    "3D": lambda: _noise((4, 4, 3)),
    "5D": lambda: _noise((1, 4, 4, 3, 2)),
    "Fortran order": lambda: np.asfortranarray(_noise((4, 4, 3, 2))),
    "strides": lambda: _noise((4, 4, 3, 2))[::2],
    "empty axis": lambda: np.zeros((0, 4, 3, 2)),
    "i16": lambda: _noise((4, 4, 3, 2), np.int16),
    "complex": lambda: _noise((4, 4, 3, 2), np.complex128),
    "objects": lambda: _noise((4, 4, 3, 2), object),
    "other byte order": lambda: _noise((4, 4, 3, 2)).astype(np.dtype(np.float64).newbyteorder()),
    "not aligned": _skewed,
}
WRONG_KERNELS = {
    "None": None,
    "number": 1.0,
    "text": "abc",
    "set": {1.0, 2.0, 3.0},
    "dict": {0: K3, 1: K3, 2: K3},
    "iterator": iter([K3, K3, K3]),
    "0D": np.array(1.0),
    "one kernel": K3,
    "none": [],
    "two": [K3, K3],
    "four": [K3] * 4,
    "endless": range(2 ** 62),
}
WRONG_KERNEL = {  # in the place of one of the three
    "None": None,
    "number": 1.0,
    "0D": np.array(1.0),
    "text": "abc",
    "texts": ["1", "2", "1"],
    "bytes": b"abc",
    "set": {1.0, 2.0, 3.0},
    "dict": {0: 1.0, 1: 2.0, 2: 1.0},
    "empty": K3[:0],
    "empty list": [],
    "even": K3[:2],
    "2D list": [[1.0, 2.0, 1.0]],
    "2D row": K3[None],
    "2D column": K3[:, None],
    "2D of one value": np.ones((1, 1)),
    "uneven rows": [[1.0], [1.0, 2.0], [1.0]],
    "None inside": [1.0, None, 1.0],
    "complex": K3.astype(np.complex128),
    "too large": [1, 10 ** 400, 1],
}
WRONG_THREADS = {
    "None": None,
    "text": "2",
    "fraction": 1.5,
    "float": 2.0,
    "NaN": float("nan"),
    "list": [1],
    "array": np.array([1, 2]),
    "zero": 0,
    "negative": -1,
    "too large": 2 ** 70,
    "too small": -2 ** 70,
}


@pytest.mark.parametrize("case", list(WRONG_DATA))
def test_rust_smooth_refuses_data(case, rust):
    with pytest.raises(ValueError, match="data"):
        rust.smooth(WRONG_DATA[case](), [K3, K3, K3], 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("code", ["numpy", "rust"])
def test_smooth_of_an_array_that_is_not_aligned(code, dtype, choose, request):
    skewed = _skewed(dtype)
    aligned = np.require(skewed, requirements=["C", "A"])
    assert skewed.flags.c_contiguous and not skewed.flags.aligned and aligned.flags.aligned
    if code == "rust":
        module = request.getfixturevalue("rust")
        with pytest.raises(ValueError, match="data"):
            module.smooth(skewed, [K3, K3, K3], 1)
        choose(module)
    else:
        choose(None)
    got = pp.smooth(skewed, 1.5, (0.5, 0.7, 1.1))
    assert np.array_equal(got, pp.smooth(aligned, 1.5, (0.5, 0.7, 1.1)))
    choose(None)
    assert np.array_equal(got, pp.smooth(aligned, 1.5, (0.5, 0.7, 1.1)))
    assert np.array_equal(skewed, aligned)


@pytest.mark.parametrize("case", list(WRONG_KERNELS))
def test_rust_smooth_refuses_kernels(case, rust):
    with pytest.raises(ValueError, match="kernels"):
        rust.smooth(_noise((4, 4, 3, 2)), WRONG_KERNELS[case], 1)


@pytest.mark.parametrize("place", [0, 1, 2])
@pytest.mark.parametrize("case", list(WRONG_KERNEL))
def test_rust_smooth_refuses_one_kernel(case, place, rust):
    kernels = [K3, K3, K3]
    kernels[place] = WRONG_KERNEL[case]
    with pytest.raises(ValueError, match="kernels"):
        rust.smooth(_noise((4, 4, 3, 2)), kernels, 1)


@pytest.mark.parametrize("case", list(WRONG_THREADS))
def test_rust_smooth_refuses_threads(case, rust):
    with pytest.raises(ValueError, match="threads"):
        rust.smooth(_noise((4, 4, 3, 2)), [K3, K3, K3], WRONG_THREADS[case])


def test_rust_smooth_takes_kernels_as_lists_and_arrays(rust):
    d = _noise((4, 4, 3, 2))
    expected = rust.smooth(d, [K3, K3, K3], 1)
    padded = np.array([0.25, 9.0, 0.5, 9.0, 0.25])
    for kernels in ([K3.tolist()] * 3, (tuple(K3),) * 3, np.stack([K3] * 3), [K3.astype(">f4")] * 3,
                    [padded[::2], padded[::-2], K3]):
        assert np.array_equal(rust.smooth(d, kernels, np.int64(2)), expected)
    assert rust.smooth(d[..., :0].copy(), [K3, K3, K3], 1).shape == (4, 4, 3, 0)


def test_rust_module_has_the_version_of_the_package(rust):
    assert rust.__version__ == brkraw_fmri.__version__


@pytest.mark.skipif(not ACCEL.is_dir(), reason="no src/accel here: not a source tree")
def test_rust_package_names_versions_and_crates():
    def text(name):
        return (ACCEL / name).read_text(encoding="utf-8")

    def field(name, key):
        return re.search(r'^%s = "(.+)"' % key, text(name), re.M).group(1)

    assert field("pyproject.toml", "name") == field("Cargo.toml", "name") == "brkraw-fmri-accel"
    assert field("pyproject.toml", "module-name") == "_accel"
    assert '[lib]\nname = "_accel"\n' in text("Cargo.toml")
    assert "#[pymodule]\nfn _accel(" in text("src/lib.rs")
    assert field("pyproject.toml", "version") == brkraw_fmri.__version__
    release, _, pre = field("Cargo.toml", "version").partition("-")
    assert release + pre.replace(".", "") == brkraw_fmri.__version__
    needs = text("Cargo.toml").partition("[dependencies]\n")[2].partition("\n[")[0]
    assert re.findall(r"^([\w-]+) =", needs, re.M) == ["pyo3", "numpy"] and "abi3-py39" in needs
    assert 'name = "brkraw-fmri-accel"' in text("Cargo.lock")


@pytest.mark.parametrize("content", [None, b"not a compiled module"], ids=["no file", "broken file"])
def test_numpy_smooths_without_a_file_that_loads(content, choose, monkeypatch, tmp_path):
    choose(None)
    monkeypatch.delitem(sys.modules, "brkraw_fmri._accel")
    monkeypatch.setattr(brkraw_fmri, "__path__", [str(tmp_path)])
    if content is not None:
        (tmp_path / ("_accel" + EXTENSION_SUFFIXES[0])).write_bytes(content)
    with pytest.raises(ImportError) as caught:
        importlib.import_module("brkraw_fmri._accel")
    assert isinstance(caught.value, ModuleNotFoundError) == (content is None)
    assert pp.smoothing_code() == "numpy"


class _Unloadable:
    __version__ = "1"

    @property
    def smooth(self):
        raise RuntimeError("does not load")


@pytest.mark.parametrize("module, code", [
    (None, "numpy"),
    (SimpleNamespace(__version__="1"), "numpy"),
    (SimpleNamespace(__version__="1", smooth=None), "numpy"),
    (_Unloadable(), "numpy"),
    (SimpleNamespace(__version__="0.2.0rc1", smooth=lambda data, kernels, threads: data + 1.0),
     "rust 0.2.0rc1"),
], ids=["absent", "no smooth", "smooth is no function", "does not load", "rust"])
def test_which_code_smooths_is_used_logged_and_saved(module, code, choose, monkeypatch, tmp_path):
    from brkraw_fmri import output
    from brkraw_fmri.window_model import FmriModel

    d = _noise((4, 4, 3, 2))
    choose(None)
    plain = pp.smooth(d, 1.0, (1, 1, 1))
    choose(module)
    assert pp.smoothing_code() == code
    assert np.array_equal(pp.smooth(d, 1.0, (1, 1, 1)), plain if code == "numpy" else d + 1.0)

    logged = []
    events = SimpleNamespace(subscribe=lambda name, callback: 1)
    monkeypatch.setattr(FmriModel, "sync", lambda self: None)
    model = FmriModel(SimpleNamespace(viewer_api=SimpleNamespace(events=events, log=logged.append)))
    model.attach()
    assert logged == ["fMRI: smoothing: " + code]

    who, entities = output.Labels("01", "01"), output.Entities("rest", 1)
    name = output.file_name(output.stem(who, entities), "preproc")
    steps = {"2_preprocess": {"files": {name: (d.astype(np.float32), np.eye(4), {})},
                              "settings": {"tr_s": 1.5}, "inputs": {}, "state": "done"}}
    output.save_scan(tmp_path, who, entities, steps,
                     {"scan_id": 12, "reco_id": 1, "mode": "rest",
                      "qc_runs": {"before": None, "after": None}}, ["done"])
    (record,) = tmp_path.rglob("*_provenance.json")
    (side,) = tmp_path.rglob("*_bold.json")
    for path in (record, side):
        assert json.loads(path.read_text(encoding="utf-8"))["versions"]["smoothing"] == code
