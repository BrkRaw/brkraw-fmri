"""Response models: built-ins, formula, curve, FIR and the sidecar record."""
import argparse
import copy
import json
import math
import warnings

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import analysis, cli, glm, hrf

FT = np.arange(150) * 2.0
EVENTS = [(20.0, 10.0, "a"), (80.0, 10.0, "a"), (150.0, 10.0, "a"), (220.0, 10.0, "a")]
DG = "t**5*exp(-t)/gamma(6) - (1/6)*t**15*exp(-t)/gamma(16)"


def _old_double_gamma(t):
    def pdf(x, shape):
        out = np.zeros_like(x)
        p = x > 0
        out[p] = np.exp((shape - 1.0) * np.log(x[p]) - x[p] - math.lgamma(shape))
        return out

    return pdf(t, 6.0) - (1.0 / 6.0) * pdf(t, 16.0)


@pytest.mark.parametrize("tr", [0.5, 1.5, 10.0])
def test_double_gamma_unchanged_to_the_bit(tr):
    t = np.arange(0.0, 32.0, tr / 16)
    h = _old_double_gamma(t)
    assert np.array_equal(glm.hrf(tr)[1], h / h.sum())
    assert np.array_equal(hrf.make("spm").kernel(tr)[1], h / h.sum())
    time_d, _ = glm.hrf_derivatives(tr)
    assert np.array_equal(time_d, (h - _old_double_gamma(t - 0.1)) / 0.1 / h.sum())


def test_formula_equals_double_gamma():
    a = glm.design_matrix(FT, EVENTS)[0]
    b = glm.design_matrix(FT, EVENTS, hrf_model="formula", hrf_params={"formula": DG})[0]
    assert np.allclose(a, b, atol=1e-6, rtol=0)


def test_formula_parameters_and_where():
    f = hrf.compile_formula("where(t < a, t, maximum(0, 2*a - t))", {"a": 2})
    assert np.allclose(f(np.array([0.0, 1.0, 3.0, 9.0])), [0, 1, 1, 0])


@pytest.mark.parametrize("text", [
    "__import__('os')", "t.real", "t[0]", "open('x')", "eval('1')", "exec('1')", "'a'", "lambda: t",
    "a_b*t", "_t", "np.exp(t)", "exp(t).sum()", "exp(x=t)", "exp(t, t)", "9**9**9", "t**1000",
    "1e400*t", "10**(10**10)", "[t]", "t if t else 1", "t and 1", "t^2", "t//2", "True*t",
    "2j*t", "foo(t)", "exp", "0 < t < 1", "t; t", "(" * 600, "-" * 400 + "t",
])
def test_formula_refused(text):
    with pytest.raises(ValueError) as err:
        hrf.compile_formula(text)
    assert str(err.value).startswith("formula")


def test_formula_error_names_the_place_and_bad_results():
    with pytest.raises(ValueError, match="column 5.*allowed"):
        hrf.compile_formula("t + foo")
    for text in ("log(t - 100)", "1/(t - 2)", "0*t"):
        with pytest.raises(ValueError, match="NaN|zero"):
            hrf.make("formula", formula=text).kernel(1.0)
    with pytest.raises(ValueError, match="scaling"):
        hrf.make("formula", formula="-exp(-t)").kernel(1.0)


def test_curve():
    t, v = hrf.parse_curve("time,value\n0,0\n4\t1\n8 0\n")
    assert t == (0.0, 4.0, 8.0) and v == (0.0, 1.0, 0.0)
    tt, h = hrf.make("curve", curve="0,0; 4,1; 8,0", scaling="peak").kernel(1.0)
    assert abs(h[32] - 0.5) < 1e-12 and abs(h.max() - 1) < 1e-12 and tt[-1] == 8.0
    for bad in ("0,0", "-1,0; 2,1", "0,0; 0,1", "0,0; 1,x", "0,0,0; 1,1,1"):
        with pytest.raises(ValueError):
            hrf.parse_curve(bad)


@pytest.mark.parametrize("text, row", [
    ("0,x\n1,1\n2,0", 1), ("time 1\n0 0\n1 1", 1), ("0 0 0\n1 1\n2 0", 1), ("0\n1 1\n2 0", 1),
    ("0,,1\n1,1\n2,0", 1), ("0\t\t1\n1\t1\n2\t0", 1), ("time,value\n0,0\n1,\n2,0", 3),
    ("a b\na b\n0 0\n1 1", 2), ("0 0\n1 1 1\n2 0", 2), ("0 0; 1 1; end", 3),
    ("0\t1\t\n1\t0", 1), ("0,1,\n1,0", 1), ("0\t1\n1\t0\t", 2), ("0\t1\n1\t0 \t \r\n", 2),
    ("\t0\t1\n1\t0", 1), ("0\t1\n1\t\n2\t0", 2), ("0\t1\n\t\n2\t0", 2), ("0 1\t; 1 0", 1),
])
def test_a_curve_row_without_exactly_two_numbers_is_refused(text, row):
    for read in (hrf.parse_curve, lambda text: hrf.make("curve", curve=text)):
        with pytest.raises(ValueError, match="^curve row %d: got .*allowed: exactly two" % row):
            read(text)


@pytest.mark.parametrize("head", ["", "time value\n", "Time (s),BOLD\n", "t\n", "a b c\n", "\ufeffs,v\n"])
def test_a_first_row_without_a_number_is_a_header(head):
    for rows in ("0 0\n1 1\n2 0", "0,0\r\n1 , 1\r\n2,0\r\n", "0\t0\n1\t1\n\n2\t0\n", "0,0;1,1;2,0",
                 " 0\t0 \n  \n 1 \t 1\r\n\r\n2\t0\n \n"):
        assert hrf.parse_curve(head + rows) == ((0.0, 1.0, 2.0), (0.0, 1.0, 0.0))


@pytest.mark.parametrize("text, said", [
    ("0 0", "1 time"), ("0 0\n1 nan", "nan"), ("-1 0\n1 1", "-1 s"), ("0 0\n2 1\n1 0", "1 s after 2 s"),
    ("0 0\n700 1", "700 s"),
])
def test_a_curve_is_refused_with_its_value(text, said):
    with pytest.raises(ValueError, match="^curve: got .*%s.*allowed: " % said):
        hrf.parse_curve(text)


def test_kernel_is_returned_as_scaled():
    none = hrf.make("gamma", scaling="none").kernel(1.0)[1]
    peak = hrf.make("gamma", scaling="peak").kernel(1.0)[1]
    assert np.isclose(none[80], math.exp(-5.0) * 5.0**5 / 120.0)  # the density itself at 5 s
    assert peak.max() == 1.0 and np.allclose(peak, none / none.max())
    assert np.isclose(hrf.make("gamma").kernel(1.0)[1].sum(), 1.0)


@pytest.mark.parametrize("scaling", ["peak", "none"])
def test_regressors_are_independent_of_tr(scaling):
    spec = hrf.make("gamma", scaling=scaling)
    one, two = (glm.design_matrix(np.arange(n) * tr, EVENTS, hrf_model=spec, drift_cutoff=0,
                                  derivatives=("time",))[0] for tr, n in ((1.0, 300), (2.0, 150)))
    for col in (0, 1):
        assert np.abs(one[::2, col] - two[:, col]).max() < 0.03 * np.abs(two[:, col]).max()
    # the integral over time of the kernel, not a sum of samples
    low, high = (4.0, 6.0) if scaling == "peak" else (0.8, 1.0)
    assert low < one[:, 0].max() < high
    text = "\n".join(glm.describe_model(["a", "constant"], hrf_model=spec))
    assert "multiplied by the sample step" in text


@pytest.mark.parametrize("spec", [
    hrf.make("spm"), hrf.make("gamma"), hrf.make("gaussian"),
    hrf.make("formula", formula="t*exp(-t)"), hrf.make("curve", curve="0,0; 4,1; 8,0"),
], ids=lambda s: s.name)
def test_time_derivative_of_every_continuous_kernel(spec):
    d = spec.derivative("time", 1.0)
    assert d.shape == spec.kernel(1.0)[1].shape and np.any(d)


@pytest.mark.parametrize("name, width", [("double-gamma", "dispersion"), ("gamma", "dispersion"),
                                         ("gaussian", "fwhm")])
def test_dispersion_derivative_sign(name, width):
    spec = hrf.make(name, scaling="none")
    wider = hrf.make(name, {width: spec.params[width] * 1.01}, scaling="none")
    want = (spec.kernel(1.0)[1] - wider.kernel(1.0)[1]) / 0.01
    assert np.allclose(spec.derivative("dispersion", 1.0), want)


def test_no_derivatives_for_boxcar_and_no_dispersion_without_one():
    with pytest.raises(ValueError, match="boxcar has no derivatives"):
        glm.design_matrix(FT, EVENTS, hrf_model="none", derivatives=("time",))
    with pytest.raises(ValueError, match="no dispersion"):
        hrf.make("formula", formula="t*exp(-t)").derivative("dispersion", 1.0)


def test_derivatives_by_model():
    for name in ("gamma", "gaussian"):
        names = glm.design_matrix(FT, EVENTS, hrf_model=name, derivatives=("time", "dispersion"))[1]
        assert names[:3] == ["a", "a_derivative", "a_dispersion"]
    spec = hrf.make("curve", curve="0,0; 4,1; 8,0")
    assert glm.design_matrix(FT, EVENTS, hrf_model=spec, derivatives=("time",))[1][1] == "a_derivative"
    with pytest.raises(ValueError, match="no dispersion"):
        glm.design_matrix(FT, EVENTS, hrf_model=spec, derivatives=("dispersion",))
    with pytest.raises(ValueError, match="FIR has no"):
        glm.design_matrix(FT, EVENTS, hrf_model="fir", derivatives=("time",))


def test_fir_recovers_a_known_response():
    shape = np.array([0.0, 1.0, 3.0, 2.0, 0.5])
    y = np.full(FT.size, 10.0)
    for onset, _, _ in EVENTS:
        y[int(onset / 2) : int(onset / 2) + 5] += shape
    X, names = glm.design_matrix(FT, EVENTS, hrf_model="fir", hrf_params={"length": 10}, drift_cutoff=0)
    assert names == ["a_fir01", "a_fir02", "a_fir03", "a_fir04", "a_fir05", "constant"]
    res = glm.fit_glm(y, X, names=names)
    assert np.allclose(res.beta[:5, 0], shape)
    assert np.allclose(glm.condition_fit(res, "a", voxel=0), y - 10.0)
    t, F = glm.fir_contrasts(names, "a", bins=[2, 3])
    assert np.allclose(t @ res.beta, 2.0) and F.shape == (5, 6)
    assert "a_fir02: FIR bin 2 of a" in glm.describe_model(names, hrf_model="fir")


def test_fir_bins_meet_by_the_first_volume():
    frames = np.array([0.0, 9.997, 9.999, 10.003, 11.497, 11.5, 13.0])
    bins = hrf.fir_bins(frames, 10.0, 3.0, 1.5, 2.0)
    assert bins.tolist() == [[0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0]]
    assert len(hrf.fir_bins(frames, 0.0, 20.0, 1.0 / 3.0, 2.0)) == 60


def test_fir_bins_of_one_tr_hold_one_volume_each():
    tr = 1.0 / 3.0
    for onset in (0.667, 0.67, 0.997):  # on volume 2, 3 ms after it, 3 ms before volume 3
        bins = hrf.fir_bins(np.arange(12) * tr, onset, 5 * tr, tr, tr)
        first = 2 if onset == 0.667 else 3
        assert [np.flatnonzero(b).tolist() for b in bins] == [[first + j] for j in range(5)]
    # an event long before the first frame
    assert not hrf.fir_bins(np.arange(12) * tr, -9.0, 5 * tr, tr, tr).any()


def test_model_per_condition():
    events = EVENTS + [(50.0, 5.0, "b")]
    models = {"b": hrf.make("boxcar")}
    X, names = glm.design_matrix(FT, events, hrf_model=models)
    assert np.array_equal(X[:, 0], glm.design_matrix(FT, EVENTS)[0][:, 0])
    assert set(np.unique(X[:, names.index("b")])) == {0.0, 1.0}
    lines = glm.describe_model(names, hrf_model=models)
    assert "b: condition (boxcar)" in lines and lines[0].startswith("HRF of a: double-gamma")
    with pytest.raises(ValueError, match="unknown condition"):
        glm.design_matrix(FT, EVENTS, hrf_model={"z": "gamma"})


def test_warnings():
    with pytest.warns(UserWarning, match="not back near zero"):
        glm.design_matrix(FT, EVENTS, hrf_params={"length": 6})
    with pytest.warns(UserWarning, match="between events"):
        glm.design_matrix(FT, [(10, 1, "a"), (14, 1, "a")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        glm.design_matrix(FT, EVENTS)


@pytest.mark.parametrize("spec", [
    hrf.make("spm"), hrf.make("gamma", "delay=5, scaling=peak"), hrf.make("gaussian", "fwhm=3"),
    hrf.make("fir", "length=12"), hrf.make("boxcar"), hrf.make("formula", "a=2", formula="t*exp(-t/a)"),
    hrf.make("curve", curve="0,0; 4,1; 8,0"),
], ids=lambda s: s.name)
def test_record_round_trip(spec):
    again = hrf.from_record(json.loads(json.dumps(spec.record(2.0))))
    a, names = glm.design_matrix(FT, EVENTS, hrf_model=spec)
    b, other = glm.design_matrix(FT, EVENTS, hrf_model=again)
    assert names == other and np.array_equal(a, b)


@pytest.mark.parametrize("extra, stems", [
    (["--hrf-formula", "t*exp(-t/a)", "--hrf-param", "a=2"], ["contrast-a_stat-t"]),
    (["--hrf", "fir", "--hrf-param", "length=10"], ["contrast-a_stat-t", "contrast-aF_stat-F"]),
])
def test_cli(tmp_path, extra, stems):
    data = np.random.default_rng(0).normal(100, 1, (4, 4, 2, 150))
    img = nib.Nifti1Image(data, np.eye(4))
    img.header.set_zooms((1, 1, 1, 2.0))
    nib.save(img, str(tmp_path / "bold.nii.gz"))
    (tmp_path / "events.tsv").write_text(
        "onset\tduration\ttrial_type\n" + "".join("%g\t%g\t%s\n" % e for e in EVENTS))
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    args = parser.parse_args(["fmri", "glm", "--nifti", str(tmp_path / "bold.nii.gz"), "--events",
                              str(tmp_path / "events.tsv"), "-o", str(tmp_path / "out"), "-c"] + extra)
    assert args.func(args) == 0
    for stem in stems:
        side = json.loads(next((tmp_path / "out").glob("*%s.json" % stem)).read_text())
        assert hrf.from_record(side["Model"]["ResponseModel"]).name in ("formula", "fir")


# -- presets ---------------------------------------------------------------------

#: peak, undershoot, dispersion (of both), ratio; time to the peak, width; what the paper prints
TABLE = {
    "human (SPM)": ((6.0, 16.0, 1.0, 1 / 6), (5.0, 5.3)),
    "mouse": ((4.95, 8.69, 1.1, 1 / 1.8), (3.5, 3.8)),
    "rat": ((3.7, 4.45, 0.5, 1 / 1.5), (2.7, 2.2)),
    "rat, 1 s stimulus": ((4.0, 4.68, 0.4, 1 / 1.5), (3.1, 2.1)),
}


def spm_formula(t, peak, undershoot, dispersion, ratio):
    """spm_hrf written out: the density of a gamma of shape p / d and scale d, minus the other."""
    def density(x, shape):
        return x ** (shape - 1.0) * np.exp(-x) / math.gamma(shape)

    x = t / dispersion
    return (density(x, peak / dispersion) - ratio * density(x, undershoot / dispersion)) / dispersion


@pytest.mark.parametrize("name", list(TABLE))
@pytest.mark.parametrize("tr", [0.5, 2.0])
def test_a_preset_is_the_formula_with_the_published_parameters(name, tr):
    """Case 1."""
    values, (peak, width) = TABLE[name]
    preset = hrf.chosen(name)
    t, h = preset.spec.kernel(tr)
    assert np.array_equal(t, np.arange(0.0, 32.0, tr / 16))
    by_hand = spm_formula(t, *values)
    np.testing.assert_allclose(h, by_hand / by_hand.sum(), rtol=0, atol=1e-13)
    assert ["%.1f" % v for v in hrf.shape(preset.spec)] == ["%.1f" % peak, "%.1f" % width]
    assert hrf.shape_text(preset.spec) == "Peak %.1f s, width %.1f s" % (peak, width)


def test_the_list_has_every_preset_with_its_source():
    """P1; what is not known of a study is empty."""
    assert [p.name for p in hrf.PRESETS] == list(TABLE)
    assert [p.name for p in hrf.COMMON] == ["gamma", "gaussian", "FIR", "boxcar"]
    human, mouse, rat, short = hrf.PRESETS
    assert human.spec == hrf.make("spm") and "spm_hrf" in human.source_text()
    assert mouse.doi == "10.3389/fnins.2023.1187328"
    assert rat.doi == short.doi == "10.1016/j.neuroimage.2019.116446"
    assert [p.species for p in hrf.PRESETS] == ["human", "mouse", "rat", "rat"]
    assert "isoflurane" in mouse.state and mouse.field == "9.4 T" and "hind paw" in mouse.stimulus
    assert (rat.stimulus, short.stimulus) == ("5 s or longer", "1 s")
    assert "state: not recorded" in rat.study_text()


def test_a_width_beside_the_paper_is_told():
    """P4: only above 10 percent, with both numbers and no reason."""
    assert [p.name for p in hrf.PRESETS + hrf.COMMON if p.difference()] == ["mouse"]
    text = hrf.chosen("mouse").difference()
    assert text == "applied kernel: peak 3.5 s, width 3.8 s; paper prints 3.35 and 3.25 s"
    assert hrf.chosen("mouse").record()["Note"] == text
    assert hrf.chosen("rat").record()["Note"] == ""


#: every model with its default values -> its parameters without a TR and at TR 2 s
TEXTS = {
    "double-gamma": ("double-gamma, peak 6 s, undershoot 16 s, ratio 0.1667, dispersion 1 s, "
                     "u_dispersion 1 s",) * 2,
    "gamma": ("single gamma, delay 6 s, dispersion 1 s",) * 2,
    "gaussian": ("Gaussian, peak 6 s, fwhm 5 s",) * 2,
    "fir": ("FIR, step one TR", "FIR, step 2 s (one TR)"),
    "boxcar": ("boxcar",) * 2,
    "formula": ("own formula, t * exp(-t)",) * 2,
    "curve": ("own curve",) * 2,
}


@pytest.mark.parametrize("name", list(hrf.MODELS))
def test_no_text_has_a_number_that_is_not_applied(name):
    """P4: each number in the text of a default response is that of the applied parameters."""
    more = {"formula": {"formula": "t * exp(-t)"}, "curve": {"curve": ([0, 2, 4], [0, 1, 0])}}
    spec = hrf.make(name, **more.get(name, {}))
    one = hrf.Preset(name, name, spec)
    assert (one.parameters_text(), one.parameters_text(2.0)) == TEXTS[name]
    applied = spec.record(2.0)["Parameters"]  # the numbers of the fit
    for key, value in applied.items():
        assert "%s %.4g" % (key, value) in one.parameters_text(2.0)
    assert hrf.from_record(one.record()["Response"]) == spec  # what is kept stays as it was


def test_the_step_of_a_fir_in_words():
    """P4: 0 is one TR only for the step of a FIR, and stays 0 in what is kept."""
    fir = hrf.chosen("fir")
    assert fir.record()["Response"]["Parameters"] == {"step": 0.0}
    assert fir.parameters_text(0.75) == "FIR, step 0.75 s (one TR)"
    given = hrf.own_preset(fir, "ours", {"step": "3"})
    assert given.parameters_text() == given.parameters_text(2.0) == "FIR, step 3 s"
    formula = hrf.Preset("f", "f", hrf.make("formula", {"step": 0}, formula="exp(-t) + step"))
    assert formula.parameters_text(2.0) == "own formula, step 0, exp(-t) + step"
    zero = hrf.Preset("g", "g", hrf.make("gaussian", {"peak": 0.0}))
    assert zero.parameters_text(2.0) == "Gaussian, peak 0 s, fwhm 5 s"


def test_a_name_gives_its_response():
    """P2"""
    own = hrf.own_preset(hrf.chosen("rat"), "ours", {"peak": "3.9"})
    for name, model in (("spm", "double-gamma"), ("double-gamma", "double-gamma"), ("gamma", "gamma"),
                        ("gaussian", "gaussian"), ("fir", "fir"), ("none", "boxcar")):
        assert hrf.chosen(name).spec == hrf.make(model)
    assert hrf.chosen("ours", [own]).spec.params["peak"] == 3.9
    for name in ("ours", "curve", "formula", ""):
        with pytest.raises(ValueError, match="unknown response"):
            hrf.chosen(name)


def test_shape_at_its_bounds():
    assert hrf.shape(hrf.make("fir")) is None and hrf.shape_text(hrf.make("boxcar")) == ""
    peak, width = hrf.shape(hrf.make("gaussian", {"peak": 0.0, "fwhm": 4.0}))  # begins at the event
    assert peak == 0.0 and width == pytest.approx(2.0, abs=1e-3)
    assert hrf.shape(hrf.make("gaussian", {"peak": 7.0, "fwhm": 3.0})) == pytest.approx((7.0, 3.0),
                                                                                     abs=1e-3)
    late = hrf.make("gaussian", {"peak": 31.0, "fwhm": 5.0})
    assert hrf.shape(late)[1] is None and hrf.shape_text(late) == "Peak 31.0 s, width not reached"
    down = hrf.make("curve", curve="0,0; 4,-1; 8,0", scaling="peak")
    assert hrf.shape(down) == pytest.approx((4.0, 4.0), abs=1e-2)
    with pytest.raises(ValueError, match="zero at every"):
        hrf.shape(hrf.make("gamma", {"delay": 100.0, "dispersion": 0.05}))


def test_an_own_response_keeps_the_source_only_with_its_parameters():
    """P5"""
    mouse = hrf.chosen("mouse")
    same = hrf.own_preset(mouse, "  our   mouse ")
    assert (same.name, same.spec, same.doi, same.own) == ("our mouse", mouse.spec, mouse.doi, True)
    other = hrf.own_preset(mouse, "other", {"peak": "5"})
    assert other.spec == hrf.make("double-gamma", dict(mouse.spec.params, peak=5.0))
    assert (other.doi, other.state, other.printed) == ("", "", None)
    assert other.source == "own parameters, begun from mouse" and other.difference() == ""
    for name in ("", " ", "Mouse", "human  (spm)", "SPM", "double-gamma", "fir", "curve", "none",
                 "x" * 61, "a\x00b", None):
        with pytest.raises(ValueError):
            hrf.own_preset(mouse, name)
    for values in ({"peak": "0"}, {"peak": "x"}, {"peak": "nan"}, {"delay": 1.0}):
        with pytest.raises(ValueError):
            hrf.own_preset(mouse, "wrong", values)
    with pytest.raises(ValueError, match="zero at every"):
        hrf.own_preset(hrf.chosen("gamma"), "empty", {"delay": 100, "dispersion": 0.05})


OWN = [("double-gamma", None), ("gamma", {"delay": 4.1}), ("fir", {"step": 3}), ("boxcar", None)]


def test_own_responses_go_through_a_file(tmp_path):
    """P6: every kind, a formula and a curve too."""
    own = [hrf.own_preset(hrf.chosen(name), "own %s" % name, values) for name, values in OWN]
    for spec in (hrf.make("formula", {"a": 2.5}, formula="t*exp(-t/a)", scaling="peak"),
                 hrf.make("curve", {"length": 9, "oversampling": 20}, curve="0,0; 3.3,1; 8,0.1")):
        own.append(hrf.own_preset(hrf.Preset(spec.name, spec.name, spec), "own " + spec.name))
    file = tmp_path / "new" / "own.json"
    hrf.write_own(file, [p.record() for p in own])
    good, bad, entries = hrf.read_own(file)
    assert good == own and bad == [] and len(entries) == len(own)
    assert [p.name for p in file.parent.iterdir()] == ["own.json"]
    assert [p.name for p in hrf.fields_of(own[4].spec)] == ["a"]
    left = hrf.without(entries, "own gamma")
    assert [e["Name"] for e in left] == [p.name for p in own if p.name != "own gamma"]


def test_a_broken_entry_leaves_the_others(tmp_path):
    """Case 6; the entry is not lost when the file is written again."""
    good = [hrf.own_preset(hrf.chosen("mouse"), name).record() for name in ("one", "two")]
    wrong = [None, 5, {}, {"Name": "x"}, dict(good[0], Name="mouse"), dict(good[0]),
             dict(good[0], Name="y", Response=dict(good[0]["Response"], Name="z")),
             dict(good[0], Name="y", Response=dict(good[0]["Response"], Length="long")),
             dict(good[0], Name="y", PaperPrints=[1]), dict(good[0], Name="y", State=3),
             dict(good[0], Name="y", Response=dict(good[0]["Response"], Parameters={"peak": -1}))]
    file = tmp_path / "own.json"
    hrf.write_own(file, [good[0]] + wrong + [good[1]])
    found, bad, entries = hrf.read_own(file)
    assert [p.name for p in found] == ["one", "two"] and len(bad) == len(wrong)
    assert entries == [good[0]] + wrong + [good[1]]
    for text in ("", "{", "[]", "{}", '{"brkraw-fmri responses": 2, "responses": []}',
                 '{"brkraw-fmri responses": 1, "responses": 4}'):
        file.write_text(text)
        with pytest.raises(ValueError, match="^not a "):
            hrf.read_own(file)
    file.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="^not a "):
        hrf.read_own(file)


GONE = object()
#: What can be wrong with the parameters of a response from outside: (field, what is there).
BROKEN = [("Parameters", there) for there in (GONE, None, [6.0], {})] + [
    ("Parameters." + p.name, there) for p in hrf.MODELS["double-gamma"].params
    for there in (GONE, None, "5", True, math.nan, math.inf, -50.0, 1e3)]


def broken(response, field, there, name="Parameters"):
    """A copy of a response with ``there`` at ``field``; ``name`` is its key of the parameters."""
    out = copy.deepcopy(response)
    _all, _dot, key = field.partition(".")
    holder, key = (out[name], key) if key else (out, name)
    if there is GONE:
        del holder[key]
    else:
        holder[key] = there
    return out


def test_a_response_from_a_file_needs_all_its_parameters(tmp_path):
    """Case 6: nothing is filled in, for any form; the line names the entry and the field."""
    good = hrf.own_preset(hrf.chosen("mouse"), "good").record()
    bad = [(field, dict(good, Name="bad %d" % n, Response=broken(good["Response"], field, there)))
           for n, (field, there) in enumerate(BROKEN)]
    for form in ("gamma", "gaussian", "fir"):
        one = hrf.own_preset(hrf.chosen(form), "own " + form).record()
        for param in hrf.MODELS[form].params:
            field = "Parameters." + param.name
            bad += [(field, dict(one, Response=broken(one["Response"], field, there)))
                    for there in (GONE, None, "5", math.nan, -1.0)]
    for form in ("boxcar", "formula", "curve"):  # no parameter of their own: still a mapping
        spec = hrf.make(form, formula="t*exp(-t)" if form == "formula" else None,
                        curve="0,0; 3,1; 8,0" if form == "curve" else None)
        one = hrf.own_preset(hrf.Preset(form, form, spec), "own " + form).record()
        assert hrf.from_preset_record(one).spec == spec
        bad += [("Parameters", dict(one, Response=broken(one["Response"], "Parameters", there)))
                for there in (GONE, None, [])]
    for field, values in (("Length", (GONE, None, "32", math.nan, 601)),
                          ("Oversampling", (GONE, "16", 2.5, 0, math.nan)),
                          ("Scaling", (GONE, None, "", "area", 1))):
        bad += [(field, dict(good, Name="other", Response=broken(good["Response"], field, there,
                                                                 name=field))) for there in values]
    bad.append(("Parameters.delay", dict(good, Name="other", Response=dict(
        good["Response"], Parameters=dict(good["Response"]["Parameters"], delay=6.0)))))
    file = tmp_path / "own.json"
    hrf.write_own(file, [good] + [entry for _field, entry in bad])
    found, why, entries = hrf.read_own(file)
    assert [p.name for p in found] == ["good"] and found[0].spec == hrf.chosen("mouse").spec
    assert len(why) == len(bad) and len(entries) == len(bad) + 1
    for number, ((field, _entry), text) in enumerate(zip(bad, why), 2):
        assert text.startswith("entry %d: %s" % (number, field)) and "\n" not in text, text


def test_a_formula_and_a_curve_from_a_file_are_whole():
    formula = hrf.make("formula", {"a": 2.5}, formula="t*exp(-t/a)").record()
    curve = hrf.make("curve", curve="0,0; 3,1; 8,0").record()
    for wrong in (dict(formula, Parameters={}), dict(formula, Parameters={"a": "2"}),
                  dict(formula, Parameters={"a": 2.5, "length": 3.0}), dict(formula, Formula=None),
                  dict(curve, Curve=None), dict(curve, Curve={"time": [0, 3]}),
                  dict(curve, Curve={"time": [0, 3], "value": [0, "1"]}),
                  dict(curve, Curve={"time": [0, 3], "value": [0, None]})):
        with pytest.raises(ValueError):
            hrf.from_record(wrong)


@pytest.mark.parametrize("given", [
    "spm", "gamma", "fir", "none", {"name": "gamma", "params": {"delay": 4, "oversampling": 20}},
    {"name": "formula", "params": {"a": 2.5}, "formula": "t*exp(-t/a)", "scaling": "peak"},
    {"name": "curve", "curve": [[0, 3, 8], [0, 1, 0]]}], ids=str)
def test_the_settings_of_a_saved_analysis_give_their_model(given):
    kept = json.loads(json.dumps(analysis.TaskSettings(response=given).as_dict()["response"]))
    assert hrf.from_settings(kept) == analysis._spec_of(kept)


def test_a_write_that_fails_leaves_the_file(tmp_path, monkeypatch):
    file = tmp_path / "own.json"
    hrf.write_own(file, [hrf.own_preset(hrf.chosen("rat"), "one").record()])
    before = file.read_bytes()

    def fails(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(hrf.os, "replace", fails)
    with pytest.raises(OSError, match="disk full"):
        hrf.write_own(file, [])
    assert file.read_bytes() == before and list(tmp_path.iterdir()) == [file]


def test_the_record_calls_only_the_defaults_canonical():
    assert hrf.make("spm").record()["Source"] == "defaults of the SPM canonical HRF (spm_hrf)"
    assert "other parameters" in hrf.chosen("mouse").spec.record()["Source"]
