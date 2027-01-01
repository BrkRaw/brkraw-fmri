"""Sliding-window connectivity of one subject's region series over time (numpy only).

The input is an already cleaned series: nothing is filtered or regressed here. In every window
the Pearson r of each pair of regions is taken over the kept volumes of the window and turned
into z = atanh(r) (r clipped to 1 - 1e-7). A stationary series also varies from window to window,
so :func:`chance` gives the range of that variation on phase-randomized series. No value here is
graded or called significant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _tick
from .metrics import _fisher
from .rest import _CONSTANT, _UNCHECKED, _plain, _prepare, _series_input

__all__ = ["Sliding", "Chance", "sliding", "chance"]

_MIN_VOLUMES = 10  # volumes a window needs
_BLOCK = 500_000  # numbers per block of windows
_SHAPES = ("rectangular", "hamming")
_PERCENTS = (2.5, 50.0, 97.5)
_PRICHARD_1994 = "Prichard and Theiler 1994, doi:10.1103/PhysRevLett.73.951"
_LITERATURE = {"sliding_window": _UNCHECKED, "window_length": _UNCHECKED}
_MEANING = (
    "low, median and high are the 2.5, 50 and 97.5 percent points, over the runs, of the sd of "
    "z of each pair in phase-randomized series. All regions get the same random phases, which "
    "keeps the static correlation; left-out volumes are filled linearly before and left out "
    "again after. A stationary series also varies from window to window; the range shows how "
    "much. A measured sd inside or outside the range is not a grade."
)


@dataclass
class Sliding:
    """z per window and pair, and its mean and sd over the windows.

    ``z`` is (windows, pairs), ``pairs`` (pairs, 2) holds the region indices of each column;
    ``mean`` and ``sd`` (ddof 0) are (regions, regions) with a NaN diagonal. ``times`` is the
    center of each window in s (volume i is at i * TR) and ``n_kept`` its kept volumes. A value
    that does not exist is NaN; the sd needs two windows with a value.
    """

    names: list
    pairs: np.ndarray
    z: np.ndarray
    times: np.ndarray
    n_kept: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    info: dict

    def course(self, a: str, b: str) -> np.ndarray:
        """z of the pair of regions ``a`` and ``b`` in every window."""
        for name in (a, b):
            if name not in self.names:
                raise ValueError("no region named %r" % (name,))
        i, j = sorted((self.names.index(a), self.names.index(b)))
        if i == j:
            raise ValueError("a pair needs two different regions")
        column = np.flatnonzero((self.pairs[:, 0] == i) & (self.pairs[:, 1] == j))[0]
        return self.z[:, column].copy()

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="sliding_window_connectivity", names=self.names, window_center=self.times,
            volumes_kept_per_window=self.n_kept,
            pairs=[[self.names[i], self.names[j]] for i, j in self.pairs],
            z=self.z.T, mean_z=self.mean, sd_z=self.sd, literature=_LITERATURE)
        return _plain(out)


@dataclass
class Chance:
    """Range of the sd of z in phase-randomized series beside the measured sd.

    ``low``, ``median`` and ``high`` are (regions, regions) like ``measured.sd``.
    ``static_difference`` is the largest absolute difference, over runs and pairs, between the
    static correlation of a surrogate and the real one.
    """

    names: list
    measured: Sliding
    low: np.ndarray
    median: np.ndarray
    high: np.ndarray
    runs: int
    seed: int
    static_difference: float
    info: dict

    @property
    def sd(self) -> np.ndarray:
        """The measured sd of z."""
        return self.measured.sd

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="sliding_window_chance", names=self.names, meaning=_MEANING,
            percents=_PERCENTS, low=self.low, median=self.median, high=self.high,
            measured_sd_z=self.sd, runs=self.runs, seed=self.seed,
            static_correlation_largest_difference=self.static_difference,
            literature=dict(_LITERATURE, phase_randomization=_PRICHARD_1994))
        return _plain(out)


@dataclass
class _Setup:
    names: list
    y: np.ndarray  # (volumes, regions); 0 at left-out volumes and in regions without a value
    keep: np.ndarray
    valid: np.ndarray
    starts: np.ndarray
    length: int
    weights: np.ndarray
    n_kept: np.ndarray
    usable: np.ndarray  # windows with enough kept volumes
    times: np.ndarray
    pairs: np.ndarray
    info: dict


def _setup(series, tr, window, step, shape, keep, band) -> _Setup:
    values, names, keep = _series_input(series, keep)
    n, regions = values.shape
    if regions < 2:
        raise ValueError("at least 2 regions are needed")
    tr = float(tr)
    if not (tr > 0 and math.isfinite(tr)):
        raise ValueError("tr must be positive")
    low = None
    if band is not None:
        low, high = (float(v) for v in band)
        if not (0 <= low < high and math.isfinite(high)):
            raise ValueError("band must be (low, high) in Hz with 0 <= low < high")
        band = [low, high]
    if shape not in _SHAPES:
        raise ValueError("shape must be one of %s" % ", ".join(_SHAPES))
    if int(step) != step or step < 1:
        raise ValueError("step must be a whole number of volumes, 1 or more")
    step = int(step)
    if window is None:
        if not low:
            raise ValueError("without a lower band edge, window (s) must be given")
        length = int(math.ceil(1.0 / low / tr - 1e-9))
        origin = "1 / lower band edge"
    else:
        window = float(window)
        if not (window > 0 and math.isfinite(window)):
            raise ValueError("window must be positive")
        length = int(math.floor(window / tr + 0.5))
        origin = "typed"
    kept = int(keep.sum())
    if length < _MIN_VOLUMES:
        raise ValueError("the window holds %d volumes; at least %d are needed"
                         % (length, _MIN_VOLUMES))
    if 2 * length > kept:
        raise ValueError("the window (%g s) is above half of the kept duration (%g s)"
                         % (length * tr, kept * tr))
    if step > length:
        raise ValueError("step must not exceed the window (%d volumes)" % length)
    warnings = []
    if low and length * tr < (1.0 / low) * (1 - 1e-9):
        warnings.append("the window (%g s) is below 1 / lower band edge (%g s)"
                        % (length * tr, 1.0 / low))

    _y, _finite, valid = _prepare(values.T, keep)
    y = values.copy()
    y[~keep] = 0.0
    y[:, ~valid] = 0.0
    starts = np.arange(0, n - length + 1, step)
    total = np.concatenate([[0], np.cumsum(keep)])
    n_kept = total[starts + length] - total[starts]
    usable = (2 * n_kept >= length) & (n_kept >= _MIN_VOLUMES)
    info = {
        "method": "Pearson r of the kept volumes of each window, z = atanh(r)",
        "tr": tr, "window": length * tr, "window_asked": window, "window_origin": origin,
        "window_volumes": length, "step_volumes": step, "shape": shape, "band": band,
        "volumes": n, "volumes_kept": kept, "windows": int(starts.size),
        "windows_without_value": int((~usable).sum()), "min_volumes_per_window": _MIN_VOLUMES,
        "sd_ddof": 0, "warnings": warnings,
        "regions_without_values": [name for name, v in zip(names, valid) if not v],
    }
    return _Setup(
        names=names, y=y, keep=keep, valid=valid, starts=starts, length=length,
        weights=np.hamming(length) if shape == "hamming" else np.ones(length),
        n_kept=n_kept, usable=usable, times=(starts + (length - 1) / 2.0) * tr,
        pairs=np.column_stack(np.triu_indices(regions, 1)), info=info)


def _z_windows(s: _Setup, y: np.ndarray, progress=None, cancel=None) -> np.ndarray:
    """(windows, pairs) z of the series ``y``; NaN without a value."""
    regions = y.shape[1]
    first, second = s.pairs[:, 0], s.pairs[:, 1]
    diagonal = np.arange(regions)
    out = np.full((s.starts.size, first.size), np.nan)
    use = np.flatnonzero(s.usable)
    block = max(1, _BLOCK // (regions * max(regions, s.length)))
    for a in range(0, use.size, block):
        _tick(progress, cancel, "sliding windows", a / use.size)
        rows = use[a : a + block]
        index = s.starts[rows][:, None] + np.arange(s.length)
        weight = s.weights * s.keep[index]
        x = y[index]  # (windows, length, regions)
        total = weight.sum(axis=1)[:, None]
        mean = np.matmul(weight[:, None, :], x)[:, 0, :] / total
        x -= mean[:, None, :]
        x *= np.sqrt(weight)[:, :, None]
        cov = np.matmul(x.transpose(0, 2, 1), x)
        power = cov[:, diagonal, diagonal]
        varying = np.sqrt(power / total) > _CONSTANT * np.maximum(np.abs(mean), 1.0)
        scale = np.where(varying, 1.0 / np.sqrt(np.where(varying, power, 1.0)), np.nan)
        out[rows] = _fisher(cov[:, first, second] * scale[:, first] * scale[:, second])
    return out


def _mean_sd(z: np.ndarray):
    """``(mean, sd)`` per column over the rows with a value; NaN without one (sd: without two)."""
    has = np.isfinite(z)
    count = has.sum(axis=0)
    filled = np.where(has, z, 0.0)
    mean = filled.sum(axis=0) / np.maximum(count, 1)
    filled -= mean
    filled[~has] = 0.0
    sd = np.sqrt(np.einsum("ij,ij->j", filled, filled) / np.maximum(count, 1))
    return np.where(count > 0, mean, np.nan), np.where(count > 1, sd, np.nan)


def _square(values: np.ndarray, pairs: np.ndarray, regions: int) -> np.ndarray:
    out = np.full((regions, regions), np.nan)
    out[pairs[:, 0], pairs[:, 1]] = out[pairs[:, 1], pairs[:, 0]] = values
    return out


def _measure(s: _Setup, progress, cancel) -> Sliding:
    z = _z_windows(s, s.y, progress, cancel)
    mean, sd = _mean_sd(z)
    regions = len(s.names)
    _tick(progress, cancel, "sliding windows", 1.0)
    return Sliding(names=list(s.names), pairs=s.pairs, z=z, times=s.times, n_kept=s.n_kept,
                   mean=_square(mean, s.pairs, regions), sd=_square(sd, s.pairs, regions),
                   info=s.info)


def sliding(series, tr, window: Optional[float] = None, step: int = 1,
            shape: str = "rectangular", keep=None, band=None, progress=None,
            cancel=None) -> Sliding:
    """Connectivity of every pair of regions in sliding windows.

    ``series`` is (n, regions) or a :class:`~brkraw_fmri.rest.RegionSeries` (whose names and
    ``keep`` are used). ``window`` is in seconds, rounded to whole volumes; its default is
    1 / lower edge of ``band`` (low, high in Hz), rounded up, and without a lower edge it must be
    given. ``band`` only sets this default and the warning for a shorter window: nothing is
    filtered. ``step`` is in volumes (at most the window). ``shape`` "hamming" uses weighted
    means, variances and covariances. Only full windows are used.

    Refused: a window below 10 volumes or above half of the kept duration. A window with fewer
    than half of its volumes or fewer than 10 kept is NaN and counted. ``progress``
    (label, fraction) is called per block of windows; ``cancel`` (threading.Event) raises
    :class:`brkraw_fmri.Cancelled`.
    """
    return _measure(_setup(series, tr, window, step, shape, keep, band), progress, cancel)


def _static(y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(regions, regions) r over the kept volumes of the (n, regions) columns that vary."""
    x = y[keep]
    x = x - x.mean(axis=0)
    norm = np.sqrt(np.einsum("ij,ij->j", x, x))
    x /= np.where(norm > 0, norm, 1.0)
    return x.T @ x


def _filled(y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``y`` with left-out volumes filled linearly (the ends take the nearest kept value)."""
    if keep.all():
        return y
    out = y.copy()
    at, kept = np.flatnonzero(~keep), np.flatnonzero(keep)
    for col in range(y.shape[1]):
        out[at, col] = np.interp(at, kept, y[kept, col])
    return out


def _percentiles(values: np.ndarray) -> np.ndarray:
    """(3, pairs) percent points over the runs with a value; NaN for a pair without any."""
    out = np.full((len(_PERCENTS), values.shape[1]), np.nan)
    has = np.isfinite(values)
    full = has.all(axis=0)
    if full.any():
        out[:, full] = np.percentile(values[:, full], _PERCENTS, axis=0)
    for col in np.flatnonzero(~full & has.any(axis=0)):
        out[:, col] = np.percentile(values[has[:, col], col], _PERCENTS)
    return out


def chance(series, tr, window: Optional[float] = None, step: int = 1,
           shape: str = "rectangular", keep=None, band=None, runs: int = 200, seed: int = 0,
           progress=None, cancel=None) -> Chance:
    """The sd of z of :func:`sliding` in ``runs`` phase-randomized series.

    In each run every region gets the same random phases, which keeps the static correlation.
    Left-out volumes are filled linearly before and left out again after. The arguments are
    those of :func:`sliding`; the same ``seed`` gives the same answer. ``progress`` is called per
    run; ``cancel`` raises :class:`brkraw_fmri.Cancelled`.
    """
    if int(runs) != runs or runs < 1:
        raise ValueError("runs must be a whole number of 1 or more")
    if seed is None or int(seed) != seed or seed < 0:
        raise ValueError("seed must be a whole number of 0 or more")
    runs, seed = int(runs), int(seed)
    s = _setup(series, tr, window, step, shape, keep, band)
    measured = _measure(s, None, cancel)
    n, regions = s.y.shape
    spectrum = np.fft.rfft(_filled(s.y, s.keep), axis=0)
    free = slice(1, (n + 1) // 2)  # neither the mean nor the Nyquist term
    real = _static(s.y, s.keep)
    of_valid = np.ix_(s.valid, s.valid)
    rng = np.random.default_rng(seed)
    sd = np.empty((runs, s.pairs.shape[0]))
    largest = 0.0 if s.valid.sum() > 1 else math.nan
    for run in range(runs):
        _tick(progress, cancel, "chance", run / runs)
        turned = spectrum.copy()
        turned[free] *= np.exp(2j * np.pi * rng.random(turned[free].shape[0]))[:, None]
        y = np.fft.irfft(turned, n=n, axis=0)
        y[~s.keep] = 0.0
        y[:, ~s.valid] = 0.0
        if s.valid.sum() > 1:
            difference = np.abs(_static(y, s.keep) - real)[of_valid]
            largest = max(largest, float(difference.max()))
        sd[run] = _mean_sd(_z_windows(s, y, cancel=cancel))[1]
    _tick(progress, cancel, "chance", 1.0)
    low, median, high = (_square(v, s.pairs, regions) for v in _percentiles(sd))
    return Chance(names=list(s.names), measured=measured, low=low, median=median, high=high,
                  runs=runs, seed=seed, static_difference=largest, info=dict(s.info))
