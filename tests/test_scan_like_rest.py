"""Rest from the stored scan to the maps and the quality report, on the made scan of scan_like.

The scan has what a real one has: startup volumes, a jump, slices taken one after the other, a
rotated affine, a brain that reaches the edge of the field of view, voxels without signal. What
is expected is made here, from the truth of the scan or with numpy, not with the package.
"""
from __future__ import annotations

import dataclasses
import re
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

import scan_like
from brkraw_fmri import analysis, clean, steps
from brkraw_fmri.quality import common
from scan_like import LEFT, RIGHT, THIRD
from test_analysis import (CENSORED_MAY, START_MAY, assert_only, differing, items, leaves,
                           made_wild)

SPECIES = ("mouse", "rat")
NAMES = [LEFT, RIGHT, THIRD]
VARIANTS = ("without_gsr", "with_gsr")
# species, small, slice timing, motion correction
FORMS = [(s, True, t, m) for s in SPECIES for t in (False, True) for m in (False, True)]
LARGE = ("mouse", False, True, True)
MOVING = [f for f in FORMS if f[3]] + [LARGE]


def calls(s, data, timing, motion, given=None, early=True, large=False, **more):
    """Every public call of a rest scan, by name."""
    settings = dataclasses.replace(
        steps.defaults("rest", s.tr, s.volumes - s.left_out), leave_out=s.left_out, motion=motion,
        slice_times=tuple(s.slice_times) if timing else None, **more)
    result = steps.preprocess(data, s.affine, settings, mask=s.mask, motion_params=given,
                              keep_unsmoothed=True)
    shared = dict(labels=s.labels, table=s.names)
    out = {"preprocess": result}
    out["rest"] = analysis.run_rest(result, s.affine, s.mask, analysis.RestSettings(
        seeds=[LEFT], fisher=False, reho_smooth_mm=0.0, surrogates=20, connected=(LEFT, RIGHT),
        unconnected=None if large else THIRD), **shared)
    if not large:
        out["seed_map"] = analysis.seed_map(result, s.affine, s.mask, RIGHT, global_signal=False,
                                            **shared)
    header = {"tr": s.tr, "volumes": s.volumes, "matrix": s.mask.shape[:2],
              "slices": s.mask.shape[2], "voxel_size": s.voxel, "scan_time": s.tr * s.volumes}
    shared.update(template_mask=s.mask, header=header, protocol=header)
    if early:
        out["early"] = analysis.run_quality("rest", data, None, s.affine, s.mask, tr=s.tr,
                                            leave_out=s.left_out, motion_params=s.motion, **shared)
    out["late"] = analysis.run_quality("rest", data, result, s.affine, s.mask, **shared)
    return out


@lru_cache(maxsize=None)
def work(species, small, timing, motion):
    """The scan and the result of every call on it, made once."""
    s = scan_like.scan(species, "rest", small=small)
    return SimpleNamespace(s=s, **calls(s, s.data(), timing, motion, early=small, large=not small))


def signal_of(s, name, at):
    """What a region (None: the rest of the brain) does at the times ``at`` (s), in percent of
    the baseline: the curves of all slices together are one curve, sampled once per slice."""
    times = np.arange(s.volumes) * s.tr + s.slice_times[:, None]
    order = np.argsort(times.ravel())
    curve = s.truth.global_signal + (0 if name is None else s.truth.series[name])
    return np.interp(at, times.ravel()[order], curve.ravel()[order])


def whole_brain(s, at):
    """The planted mean curve of the mask."""
    share = {n: (s.labels[s.mask] == k).mean() for k, n in s.names.items()}
    return (sum(v * signal_of(s, n, at) for n, v in share.items())
            + (1 - sum(share.values())) * signal_of(s, None, at))


def times_of(w):
    """The time of every volume of a result, s from the first stored volume; without slice
    timing the mean time of the slices."""
    volumes = np.arange(w.s.left_out, w.s.volumes)
    reference = w.rest.record["slice_reference_s"]
    assert reference in (0.0, pytest.approx(w.s.slice_times.mean()))
    return volumes * w.s.tr + (reference or w.s.slice_times.mean())


def in_band(s, curves):
    """The part of ``curves`` (..., volumes) from 0.01 to 0.1 Hz, in the cosines of the run. The
    fastest planted wave of the small rat scan lies on the edge, where a cosine filter halves it."""
    n = curves.shape[-1]
    m = np.arange(1, n)
    m = m[(m / (2 * n * s.tr) >= 0.01) & (m / (2 * n * s.tr) <= 0.1 + 1e-9)]
    waves = np.cos(np.pi * np.outer(m, 2 * np.arange(n) + 1) / (2 * n))
    return (curves @ waves.T) @ waves * 2.0 / n


def corr(x, y):
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    return (x * y).sum(axis=-1) / np.sqrt((x ** 2).sum(axis=-1) * (y ** 2).sum(axis=-1))


# -- connectivity -----------------------------------------------------------------------------

@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_the_planted_correlations_come_back(form):
    w = work(*form)
    s, keep = w.s, w.preprocess.censor
    close, far = (0.06, 0.08) if form == LARGE else (0.08, 0.15)
    found = w.rest.matrices["without_gsr"]
    assert found.names == NAMES
    for (a, b), r in s.truth.r_with_global.items():
        got = found.r[NAMES.index(a), NAMES.index(b)]
        assert got == pytest.approx(r, abs=close if (a, b) == (LEFT, RIGHT) else far), (a, b)
    # with global signal regression: the planted curves without the planted mean of the brain
    at = times_of(w)[keep]
    curves = np.stack([signal_of(s, n, at) for n in NAMES])
    curves -= curves.mean(axis=1, keepdims=True)
    whole = whole_brain(s, at)
    whole -= whole.mean()
    curves -= np.outer(curves @ whole / (whole @ whole), whole)
    got = w.rest.matrices["with_gsr"].r
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert got[i, j] == pytest.approx(corr(curves[i], curves[j]),
                                          abs=close if j == 1 else far), (i, j)
    for variant in VARIANTS:
        pair, = w.rest.homotopic[variant].pairs
        assert (pair["left"], pair["right"]) == (LEFT, RIGHT)
        assert pair["r"] == w.rest.matrices[variant].r[0, 1]


@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_left_is_left(form):
    """The curve under each name is the one planted there, on its side of the animal."""
    w = work(*form)
    s, keep = w.s, w.preprocess.censor
    planted = in_band(s, np.stack([signal_of(s, n, times_of(w)) for n in NAMES]))[:, keep]
    got = w.rest.regions["without_gsr"].series[keep].T
    r = corr(got[:, None], planted[None])
    assert np.diag(r).min() > 0.93
    assert (np.argmax(r, axis=1) == np.arange(3)).all() and max(r[0, 1], r[1, 0]) < 0.9
    x = {n: (np.argwhere(s.labels == k) @ s.affine[:3, :3].T + s.affine[:3, 3]).mean(axis=0)[0]
         for k, n in s.names.items()}
    assert x[LEFT] < x[THIRD] < x[RIGHT]
    # the voxels that follow the left seed best lie on the left
    seed = w.rest.seed_maps["without_gsr"].r[0]
    best = np.argsort(np.where(np.isfinite(seed), seed, -9.0).ravel())[-8:]
    assert (s.labels.ravel()[best] == 11).all()


@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_seed_maps(form):
    w = work(*form)
    s, keep = w.s, w.preprocess.censor
    y = w.preprocess.cleaned[..., keep].astype(float)
    inside = s.mask & np.isfinite(y).all(axis=3)
    found = w.rest.seed_maps["without_gsr"].r[0]
    seed = y[inside & (s.labels == 11)].mean(axis=0)
    np.testing.assert_allclose(found[inside], corr(y[inside], seed), atol=1e-6)
    assert np.isnan(found[~inside]).all()
    np.testing.assert_array_equal(w.rest.seed_values["without_gsr"][LEFT], found)
    middle = [np.nanmedian(found[s.truth.core == k]) for k in s.names]
    assert middle[0] > 0.9 and 0.68 < middle[1] < 0.88 and abs(middle[2]) < 0.25
    if form != LARGE:
        middle = [np.nanmedian(w.seed_map.r[s.truth.core == k]) for k in s.names]
        assert middle[1] > 0.9 and 0.68 < middle[0] < 0.88 and abs(middle[2]) < 0.25


@pytest.mark.parametrize("species", SPECIES)
def test_slice_timing_brings_every_slice_to_one_time(species):
    """Slices 2 and 3 are taken half a TR apart; after slice timing both have the curve of the
    reference time, and without it each has that of its own time."""
    for timing in (False, True):
        w = work(species, True, timing, True)
        s, keep = w.s, w.preprocess.censor
        volumes = np.arange(s.left_out, s.volumes) * s.tr
        for z in (2, 3):
            y = w.preprocess.cleaned[..., z, :][s.truth.core[..., z] == 11][:, keep].mean(axis=0)
            shifts = np.linspace(-s.tr, 2 * s.tr, 61)
            r = [corr(y, in_band(s, signal_of(s, LEFT, volumes + at))[keep]) for at in shifts]
            due = s.slice_times.mean() if timing else s.slice_times[z]
            assert shifts[np.argmax(r)] == pytest.approx(due, abs=0.2 * s.tr), (timing, z)


# -- maps -------------------------------------------------------------------------------------

@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_amplitude_and_homogeneity_maps(form):
    w = work(*form)
    s, keep, n = w.s, w.preprocess.censor, w.preprocess.censor.size
    freqs = np.fft.rfftfreq(n, s.tr)
    band = (freqs >= 0.01) & (freqs <= 0.1)
    other = s.mask & (s.labels == 0) & ~s.truth.no_signal
    # motion correction and smoothing mix a voxel with those beside it, in the small form over
    # the border of its region
    loss = 0.22 if form in MOVING and form != LARGE else 0.15
    for k, name in s.names.items():
        core = (s.truth.core == k) & ~s.truth.no_signal
        curve = signal_of(s, name, times_of(w))
        curve = np.interp(np.arange(n), np.flatnonzero(keep), curve[keep])
        planted = np.abs(np.fft.rfft(curve))[band].mean() / n
        got = np.median(w.rest.alff[core] / s.truth.baseline[core] * 100.0)
        assert got == pytest.approx(planted, rel=loss), name
        assert np.median(w.rest.falff[core]) > np.nanmedian(w.rest.falff[other]) + 0.05
    # one voxel by hand: the series is a line over a gap, fALFF the share of the band
    at = tuple(np.argwhere(s.truth.core == 11)[0])
    model = clean.build_model(n, s.tr, drift=1, leave_out=~keep)
    y = clean.clean(w.preprocess.series, model, mask=s.mask).data[at].astype(float)
    y = np.interp(np.arange(n), np.flatnonzero(keep), y[keep])
    amplitude = np.abs(np.fft.rfft(y - y.mean())) / n
    assert w.rest.alff[at] == pytest.approx(amplitude[band].mean(), rel=1e-5)
    assert w.rest.falff[at] == pytest.approx(amplitude[band].sum() / amplitude[1:].sum(), rel=1e-5)
    # ReHo: Kendall's W of the voxel and those around it
    y = clean.clean(w.preprocess.unsmoothed, w.preprocess.model, mask=s.mask).data[..., keep]
    box = tuple(slice(i - 1, i + 2) for i in at)
    rows = y[box][s.mask[box] & np.isfinite(y[box]).all(axis=3)]
    ranks = np.argsort(np.argsort(rows, axis=1, kind="stable"), axis=1, kind="stable") + 1.0
    m, k = rows.shape
    total = ranks.sum(axis=0)
    expected = 12.0 * ((total - total.mean()) ** 2).sum() / (m ** 2 * (k ** 3 - k))
    assert w.rest.reho[at] == pytest.approx(expected, abs=1e-9)


# -- motion -----------------------------------------------------------------------------------

def moved_by(s, rows):
    """The mean displacement (mm) of the voxels of the mask from volume to volume, from the
    motion parameters alone."""
    half = (np.array(s.mask.shape) - 1) / 2.0
    points = np.c_[(np.argwhere(s.mask) - half) * s.voxel, np.ones(s.mask.sum())]
    places = [(points @ scan_like.rigid(row).T)[:, :3] for row in rows]
    return np.r_[0.0, [np.linalg.norm(b - a, axis=1).mean() for a, b in zip(places, places[1:])]]


@pytest.mark.parametrize("form", MOVING)
def test_motion_and_displacement(form):
    w = work(*form)
    s = w.s
    planted = moved_by(s, s.motion[s.left_out:])
    if form != LARGE:
        early = items(w.early)["motion_fd"].value["fd"]
        np.testing.assert_allclose(early, planted, atol=1e-9)
    late = items(w.late)["motion_fd"].value
    np.testing.assert_allclose(late["fd"], moved_by(s, w.preprocess.motion), atol=1e-9)
    np.testing.assert_array_equal(late["fd"], w.preprocess.fd)
    jump, near = s.truth.jump - s.left_out, s.truth.censored[s.left_out:]
    assert np.abs(late["fd"] - planted)[~near].max() < 0.04
    assert late["fd"][jump] == pytest.approx(planted[jump], rel=0.12)
    assert late["marked"] == [jump]


@pytest.mark.parametrize("form", MOVING)
def test_the_jump_and_little_else_is_censored(form):
    """Slow motion of a few hundredths of a voxel censors nothing, also where the brain reaches
    the edge of the field of view, and noise alone nothing either. In the large form the error
    of the estimated motion from volume to volume, about 0.001 mm and 0.0004 rad, makes a few
    volumes change more than the others by just over 5 percent of the variance."""
    w = work(*form)
    keep, near = w.preprocess.censor, w.s.truth.censored[w.s.left_out:]
    assert not keep[near].any()
    assert (~keep & ~near).mean() <= (0.02 if form == LARGE else 0.0), np.flatnonzero(~keep)


@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_dvars_marks_the_jump_alone(form):
    """In the stored scan the first volume after the jump; slice timing spreads the jump over
    the volumes beside it, which are all in the window that is planted as censored. What the
    large form has beyond that comes from motion correction (see the test above)."""
    w = work(*form)
    s = w.s
    jump, near = s.truth.jump - s.left_out, np.flatnonzero(s.truth.censored[s.left_out:])
    raw = common.dvars(s.data()[..., s.left_out:], s.mask).value["marked"]
    marked = w.preprocess.record["modules"]["dvars"]["value"]["marked"]
    assert raw == [jump] and jump in marked, (raw, marked)
    assert len(set(marked) - set(near)) <= (4 if form == LARGE else 0), marked
    if not form[2]:
        assert marked == [jump]


@pytest.mark.parametrize("small", (True, False))
@pytest.mark.parametrize("species", SPECIES)
def test_dvars_marks_no_response_to_a_stimulus(species, small):
    s = scan_like.scan(species, "task", small=small)
    marked = common.dvars(s.data()[..., s.left_out:], s.mask).value["marked"]
    assert marked == [s.truth.jump - s.left_out]


@pytest.mark.parametrize("form", MOVING)
def test_no_voxel_of_the_brain_falls_to_zero(form):
    w = work(*form)
    s = w.s
    real = s.mask & ~s.truth.no_signal
    for shift in np.ndindex(3, 3, 3):  # those beside a voxel without signal mix with it
        real &= ~np.roll(s.truth.no_signal, np.subtract(shift, 1), axis=(0, 1, 2))
    y = w.preprocess.unsmoothed[real]
    low = (y < 0.7 * np.median(y, axis=1, keepdims=True)).any(axis=1)
    assert not low.any(), "%d voxels in slices %s" % (
        low.sum(), np.unique(np.argwhere(real)[low][:, 2]))


# -- quality report ---------------------------------------------------------------------------

@pytest.mark.parametrize("form", FORMS + [LARGE])
def test_quality_numbers(form):
    w = work(*form)
    s, keep = w.s, w.preprocess.censor
    raw = s.data()[..., s.left_out:]
    stages = [("early", raw, np.ones(keep.size, dtype=bool))] if form != LARGE else []
    for stage, series, used in stages + [("late", w.preprocess.unsmoothed, keep)]:
        got = items(getattr(w, stage))
        assert got["protocol"].level == "none" and got["alignment"].value["dice"] == 1.0
        for name in ("mean", "min", "max"):
            np.testing.assert_allclose(got["temporal_" + name].value,
                                       getattr(raw.astype(float), name)(axis=3), rtol=1e-6)
        y = series[s.mask].astype(float)
        change = np.r_[np.nan, np.sqrt((np.diff(y, axis=1) ** 2).mean(axis=0))]
        np.testing.assert_allclose(got["dvars"].value["raw"], change, rtol=1e-9)
        assert s.truth.jump - s.left_out in got["dvars"].value["marked"]
        # mean over the sd around a line in time; a volume left out keeps its place in time
        at = np.flatnonzero(used)
        y = y[:, used]
        line = np.polynomial.polynomial.polyfit(at, y.T, 1)
        rest = y - np.polynomial.polynomial.polyval(at, line)
        sd = np.sqrt((rest ** 2).sum(axis=1) / (at.size - 1))
        flat = np.ptp(y, axis=1) == 0
        expected = np.where(flat, np.nan, y.mean(axis=1) / np.where(flat, 1.0, sd))
        np.testing.assert_allclose(got["tsnr_map"].value[s.mask], expected, rtol=1e-6)
        rows = {r["name"]: r["median"] for r in got["tsnr_regions"].value}
        for k, name in s.names.items():
            assert rows[name] == pytest.approx(np.nanmedian(expected[s.labels[s.mask] == k]))
        assert got["steady_start"].value > 0.95  # the first volume is half again as bright
    assert got["degrees_of_freedom"].value["dof"] == w.preprocess.dof_left
    # the global signal: drift out, no band filter
    model = clean.build_model(keep.size, s.tr, drift=1, leave_out=~keep)
    done = clean.clean(w.preprocess.series, model, mask=s.mask).data[s.mask][:, keep].astype(float)
    done = done[np.isfinite(done).all(axis=1)]
    unit = done - done.mean(axis=1, keepdims=True)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    assert got["gcor"].value == pytest.approx((unit.mean(axis=0) ** 2).sum(), abs=1e-6)
    found = got["global_map"].value[s.mask]
    np.testing.assert_allclose(found[np.isfinite(found)], corr(done, done.mean(axis=0)), atol=1e-6)


@pytest.mark.parametrize("form", MOVING)
def test_the_mean_of_the_brain_is_the_planted_one(form):
    """After motion correction the mean series of the mask is the planted curve and its drift,
    not that of voxels that come and go at the edge of the field of view."""
    w = work(*form)
    s, keep = w.s, w.preprocess.censor
    at = times_of(w)[keep]
    y = w.preprocess.series[s.mask & ~s.truth.no_signal][:, keep].mean(axis=0)
    t = np.linspace(-1.0, 1.0, at.size)
    slow = np.c_[np.ones(at.size), t, t ** 2]
    y, planted = (v - slow @ np.linalg.lstsq(slow, v, rcond=None)[0]
                  for v in (y, whole_brain(s, at)))
    assert corr(y, planted) > 0.9


# -- number types, and volumes that count in nothing ------------------------------------------

def test_the_number_type_of_the_data_does_not_matter():
    """The stored integers as int16, float32 and float64, and the same scan in its own unit."""
    s = scan_like.scan("mouse", "rest", small=True)
    first, *others = [calls(s, s.stored.astype(kind), True, True)
                      for kind in (np.int16, np.float32, np.float64)]

    def flat(results):
        return {p: v for name, one in results.items() for p, v in leaves(one, name, {}).items()}

    path, checked = flat(first), 0
    for other in map(flat, others):
        assert set(k for k in path if ".saturation" not in k) <= set(other)
        for p, a in path.items():
            if ".saturation." in p or ".record.raw." in p:  # of the stored type
                continue
            b = other[p]
            if a is None or isinstance(a, (str, bool)):
                assert a == b or p.endswith("dtype"), (p, a, b)
                continue
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            size = np.abs(a[np.isfinite(a)]).max(initial=1.0)
            # a rank changes when two values of a series are equal but for the rounding
            np.testing.assert_allclose(b, a, rtol=0, atol=(1e-2 if ".reho" in p else 1e-4) * size,
                                       err_msg=p)
            checked += 1
    assert checked > 1000
    w = work("mouse", True, True, True)
    np.testing.assert_array_equal(w.preprocess.censor, first["preprocess"].censor)
    for variant in VARIANTS:
        np.testing.assert_allclose(w.rest.matrices[variant].r, first["rest"].matrices[variant].r,
                                   atol=1e-4)
    np.testing.assert_allclose(w.rest.alff, first["rest"].alff * s.slope, atol=2e-3)


@pytest.mark.parametrize("species", SPECIES)
def test_startup_volumes_are_in_no_number(species):
    w = work(species, True, True, True)
    s = w.s
    plain = {name: one for name, one in vars(w).items() if name != "s"}
    wild = calls(s, made_wild(s.data(), np.arange(s.left_out)), True, True)
    # the steady start may change, but in this scan every voxel is an outlier either way
    found = [p for p in differing(plain, wild) if not re.fullmatch(START_MAY[0], p)]
    assert_only(found, START_MAY[1:])


@pytest.mark.parametrize("species", SPECIES)
def test_censored_volumes_are_in_no_number(species):
    """With motion parameters given and no slice timing: the volumes around the jump, and
    nothing else, are censored by the displacement, whatever they hold."""
    s = scan_like.scan(species, "rest", small=True)
    at = np.flatnonzero(s.truth.censored)
    plain, wild = (calls(s, data, False, False, given=s.motion, early=False, dvars_z=1e6)
                   for data in (s.data(), made_wild(s.data(), at)))
    keep = plain["preprocess"].censor
    np.testing.assert_array_equal(keep, ~s.truth.censored[s.left_out:])
    for one in (plain, wild):
        one["preprocess"] = dataclasses.replace(
            one["preprocess"], **{name: getattr(one["preprocess"], name)[..., keep]
                                  for name in ("series", "unsmoothed")})
    assert_only(differing(plain, wild), CENSORED_MAY)
