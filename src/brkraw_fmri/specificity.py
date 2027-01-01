"""Specificity of connectivity for one subject, from that subject alone (numpy only).

The input is cleaned region series; nothing is filtered or regressed here and no limit comes from
a group. Two indices:

* pair specificity S = z(a, b) - mean(z(a, c), z(b, c)), with a and b the connected pair and c an
  unconnected region (or the mean series of several regions);
* S_matched = z(a, b) - mean over the matched regions m of (z(a, m) + z(b, m)) / 2, where the
  matched regions carry the global signal at least as strongly as the weaker of a and b (own
  proposal, no source found; decided by the project);
* homotopic index: for every left-right pair the share of unlike pairs at a similar distance with
  a lower z (ties half), averaged over the pairs (own proposal, no source found).

Each comes with an interval from the frequencies of the scan itself, a chance band from
phase-randomized surrogates, its values on the two halves of the kept volumes and, for several
scans, a weighted mean with fixed weights (S_matched has value and interval only). The claim
"specific" is made only by :func:`with_and_without_gsr`: without and with global signal
regression the intervals of S and of S_matched lie above 0, and with it S also lies above the
97.5th percentile of chance. Without global signal regression the chance band is shown and not
judged: the surrogates are independent series, and their band does not stand for series that a
shared signal correlates. One series set alone only passes or does not pass all three rules.

Band-limited series depend strongly on time but hardly between the frequencies k / (n TR). The
interval of S is therefore a jackknife over the frequencies inside the kept band (Student t). The
index of the homotopic pairs is a rank measure, for which a jackknife does not hold: there the
frequencies are drawn with replacement, the same for all regions (percentile interval). Both,
the jackknife over frequencies and the draws of frequencies, are own proposal, no source found. That
interval failed its coverage limit in the simulations (where some pairs lie below the unlike
pairs), so the index is shown without one and the record says why.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import rest
from .metrics import _fisher

__all__ = [
    "Scan", "PairSpecificity", "HomotopicIndex", "Specificity", "SideBySide",
    "pair_specificity", "homotopic_index", "specificity", "with_and_without_gsr",
]

CLAIM = "specific"
NOT_COMPUTED = "not computed"
TOO_SHORT = "too short for an interval"
OWN_PROPOSAL = "own proposal, no source found"
CANNOT_JUDGE = ("cannot be judged: fewer than 2 regions carry the global signal as strongly")
NEEDS_BOTH = "needs both"
PASSES = "passes its own rules"
DOES_NOT_PASS = "does not pass its own rules"
GLOBAL_SIGNAL_CAUTION = (
    "a global signal stronger in the connected pair than in the third region looks like "
    "specificity. Two rules against it (own proposal, no source found; decided by the project): "
    "(1) without and with global signal regression the lower ends of the intervals of S and of "
    "S_matched are above 0, and with it S is also above the 97.5th percentile of chance (the "
    "chance band without it is not judged: its surrogates are independent series, and a shared "
    "signal is not what it can judge); (2) S_matched "
    "compares the pair with at least 2 matched regions, those whose correlation with the global "
    "signal is at least that of the weaker of the pair minus 0.05, chosen on the series without "
    "global signal regression. Known limit: a signal that S1 carries more than any other region "
    "cannot be told from a connection (simulation, S1 highest of all, no true difference: "
    "claimed in 26.8 percent of 400 made runs of 10 minutes)")
INDEX_NO_INTERVAL = (
    "no interval: in simulations (400 runs per condition; 5, 10 and 30 min) the percentile "
    "interval of drawn frequencies held the index truth in 94.8, 95.2 and 95.8 percent (all "
    "pairs equal), 94.5, 95.5 and 94.2 percent (half above, half equal), 9.2, 1.0 and 53.8 "
    "percent (half above, half below) and 76.8, 42.0 and 86.0 percent (three quarters above, "
    "one quarter below) of the runs; at least 90 percent are needed")
NO_BETWEEN_SCANS = ("weighted mean over scans with fixed weights: its uncertainty holds no "
                    "variation between scans")

_REPLICATES = 2000
_SURROGATES = 2000
_LEAST_SECONDS = 200.0  # kept data needed for an interval
_LEAST_INTERVAL_DOF = 10
_LEAST_DOF = 4
_LEAST_MATCHED = 2
_MATCH_MARGIN = 0.05
_GIVEN = "the series given"
_WITHOUT = "the series without global signal regression"
_LEVELS = (2.5, 97.5)
_SHOW_INDEX_INTERVAL = False  # coverage below 90 percent; the simulations measure it with True
_TIE = 1e-9
_CHUNK_REPLICATES = 250
_CHUNK_VALUES = 4_000_000  # surrogate samples held at once

# author, year and DOI as recorded in the findings of the project
_LITERATURE = {
    "jackknife": OWN_PROPOSAL,  # delete-one over Fourier frequencies
    "frequency_draws": OWN_PROPOSAL,
    "surrogates": "Theiler et al. 1992, doi:10.1016/0167-2789(92)90102-S; Prichard and Theiler "
                  "1994, doi:10.1103/PhysRevLett.73.951",
    "n_eff": "Bartlett 1946, doi:10.2307/2983611",
}
_HOMOTOPY = "Zuo et al. 2010, doi:10.1523/JNEUROSCI.2612-10.2010 (homotopy, not this index)"


# --- input ------------------------------------------------------------------------------------

@dataclass
class Scan:
    """One cleaned scan: ``series`` is (n, regions) or a :class:`rest.RegionSeries`.

    ``tsnr`` (mapping region -> value), ``mean_fd`` and ``global_signal`` (n,) are companions of
    this scan; they are carried in the result and change no index.
    """

    series: object
    tr: float
    names: Optional[list] = None
    keep: object = None
    dof_used: float = 0
    tsnr: Optional[Mapping] = None
    mean_fd: Optional[float] = None
    global_signal: object = None


@dataclass
class _Data:
    name: str
    values: np.ndarray
    names: list
    keep: np.ndarray
    tr: float
    dof_used: float
    tsnr: Optional[Mapping]
    mean_fd: Optional[float]
    global_signal: Optional[np.ndarray]

    @property
    def kept(self) -> int:
        return int(self.keep.sum())

    @property
    def minutes(self) -> float:
        return self.kept * self.tr / 60.0


def _one_scan(name, item, options) -> _Data:
    if not isinstance(item, Scan):
        item = Scan(series=item, **options)
    elif any(v is not None and not (k == "dof_used" and v == 0) for k, v in options.items()):
        raise ValueError("give the values of a Scan in the Scan, not as arguments")
    series, names, keep = item.series, item.names, item.keep
    if isinstance(series, rest.RegionSeries):
        names = series.names if names is None else names
        keep = series.keep if keep is None else keep
        series = series.series
    values = np.asarray(series, dtype=float)
    if values.ndim != 2:
        raise ValueError("series must be (n, regions)")
    if names is None:
        raise ValueError("region names are needed (names=)")
    names = list(names)
    if len(names) != values.shape[1] or len(set(names)) != len(names):
        raise ValueError("one distinct name per region is needed")
    if item.tr is None or not item.tr > 0:
        raise ValueError("tr (s) must be above 0")
    keep = rest._keep(keep, values.shape[0])
    signal = item.global_signal
    if signal is not None:
        signal = np.asarray(signal, dtype=float)
        if signal.shape != keep.shape:
            raise ValueError("the global signal needs one value per volume")
    return _Data(name, values, names, keep, float(item.tr), float(item.dof_used), item.tsnr,
                 item.mean_fd, signal)


def _scans(series, options):
    """``(list of _Data, several)``; several scans are a mapping or a sequence of scans."""
    if isinstance(series, Mapping):
        items = list(series.items())
    elif isinstance(series, (list, tuple)) and series and all(
            isinstance(s, (Scan, rest.RegionSeries)) for s in series):
        items = [("scan %d" % (i + 1), s) for i, s in enumerate(series)]
    else:
        return [_one_scan("scan 1", series, options)], False
    if not items:
        raise ValueError("no scan given")
    return [_one_scan(str(n), s, options) for n, s in items], True


def _seed(seed) -> int:
    if seed is None:
        seed = np.random.SeedSequence().generate_state(1)[0]
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be 0 or more")
    return seed


# --- resampling -------------------------------------------------------------------------------

def _z(cov, var_i, var_j):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(np.where((var_i > 0) & (var_j > 0), var_i * var_j, np.nan))
        return _fisher(np.clip(r, -1.0, 1.0))


def _spectra(values, keep, tr, band) -> np.ndarray:
    """(m, regions) Fourier coefficients at the frequencies inside the kept band.

    The series are centered on the kept volumes and left-out volumes are filled linearly. The
    band has half a frequency step of margin; without a band every frequency above 0 counts.
    """
    n = values.shape[0]
    t = np.arange(n)
    filled = np.stack([np.interp(t, t[keep], values[keep, c]) for c in range(values.shape[1])],
                      axis=1) - values[keep].mean(axis=0)
    freqs = np.fft.rfftfreq(n, d=tr)
    inside = freqs > 0
    if band is not None:
        low, high = band
        margin = 0.5 / (n * tr)
        if low is not None:
            inside &= freqs >= low - margin
        if high is not None:
            inside &= freqs <= high + margin
    return np.fft.rfft(filled, axis=0)[inside]


def _cross(spectra, left, right):
    """``(cross products (m, pairs), power (m, regions))`` of every frequency."""
    cross = (spectra[:, left] * spectra[:, right].conj()).real
    return cross, np.abs(spectra) ** 2


def _jackknife(spectra, share, left, right, weights):
    """``(standard error, degrees of freedom)`` of ``weights`` times the z of the pairs of
    columns ``left``, ``right``; every frequency is left out once.

    ``share`` is the share of volumes kept: it scales the number of independent frequencies.
    """
    m = len(spectra)
    dof = m * share - 1.0
    if m < 2:
        return math.nan, max(dof, 0.0)
    cross, power = _cross(spectra, left, right)
    cross, power = cross.sum(axis=0) - cross, power.sum(axis=0) - power
    left_out = _z(cross, power[:, left], power[:, right]) @ weights
    spread = float(((left_out - left_out.mean()) ** 2).sum())
    return math.sqrt((m - 1) / m * spread / share), dof


def _drawn_z(spectra, left, right, replicates, rng) -> np.ndarray:
    """(replicates, pairs) Fisher z from frequencies drawn with replacement.

    One draw holds as many frequencies as the band has and serves every region.
    """
    m = len(spectra)
    cross, power = _cross(spectra, left, right)
    result = np.empty((replicates, left.size))
    for a in range(0, replicates, _CHUNK_REPLICATES):
        rows = min(_CHUNK_REPLICATES, replicates - a)
        counts = rng.multinomial(m, np.full(m, 1.0 / m), size=rows).astype(float)
        var = counts @ power
        result[a : a + rows] = _z(counts @ cross, var[:, left], var[:, right])
    return result


def _too_short(data, dof) -> Optional[str]:
    seconds = data.kept * data.tr
    if seconds >= _LEAST_SECONDS - 1e-6 and dof >= _LEAST_INTERVAL_DOF:
        return None
    return ("%s (%.0f s kept, %.0f needed; %.1f degrees of freedom, %d needed)"
            % (TOO_SHORT, seconds, _LEAST_SECONDS, dof, _LEAST_INTERVAL_DOF))


def _t975(dof: float) -> float:
    """97.5th percentile of Student t (Cornish-Fisher series; for 10 degrees of freedom or more)."""
    z = 1.959963984540054
    terms = ((z**3 + z) / 4, (5 * z**5 + 16 * z**3 + 3 * z) / 96,
             (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384,
             (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160)
    return z + sum(g / dof ** (k + 1) for k, g in enumerate(terms))


def _surrogates(values, keep, tr, band, count, rng):
    """Yield (rows, n, regions) phase-randomized series, ``count`` rows in all.

    Left-out volumes are interpolated to build them (the caller removes them again); every region
    gets its own phases, only for the frequencies of the kept band, so its spectrum stays.
    """
    n, p = values.shape
    t = np.arange(n)
    filled = np.stack([np.interp(t, t[keep], values[keep, c]) for c in range(p)], axis=1)
    spectrum = np.fft.rfft(filled - filled.mean(axis=0), axis=0)
    freqs = np.fft.rfftfreq(n, d=tr)
    inside = freqs > 0
    if n % 2 == 0:
        inside[-1] = False  # the Nyquist bin must stay real
    if band is not None:
        low, high = band
        if low is not None:
            inside &= freqs >= low
        if high is not None:
            inside &= freqs <= high
    at = np.flatnonzero(inside)
    size = max(1, _CHUNK_VALUES // (n * p))
    for a in range(0, count, size):
        rows = min(size, count - a)
        turned = np.repeat(spectrum[None], rows, axis=0)
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(rows, at.size, p))
        rotation = np.empty(phase.shape, dtype=complex)
        rotation.real, rotation.imag = np.cos(phase), np.sin(phase)
        turned[:, at] *= rotation
        yield np.fft.irfft(turned, n=n, axis=1)


def _surrogate_z(values, keep, tr, band, left, right, count, rng) -> np.ndarray:
    """(count, pairs) Fisher z of the surrogates over the kept volumes."""
    result, a = np.empty((count, left.size)), 0
    for series in _surrogates(values, keep, tr, band, count, rng):
        series = series[:, keep]
        series -= series.mean(axis=1, keepdims=True)
        rows, p = series.shape[0], series.shape[2]
        if p <= 8:
            cov = np.einsum("sti,sti->si", series[:, :, left], series[:, :, right])
            var = np.einsum("sti,sti->si", series, series)
        else:
            gram = series.transpose(0, 2, 1) @ series
            cov = gram[:, left, right]
            var = np.einsum("sii->si", gram)
        result[a : a + rows] = _z(cov, var[:, left], var[:, right])
        a += rows
    return result


def _band(values: np.ndarray) -> list:
    return [float(v) for v in np.nanpercentile(values, _LEVELS)]


# --- combining scans --------------------------------------------------------------------------

@dataclass
class _ScanValue:
    value: float = math.nan
    weight: float = 0.0
    left_out: Optional[str] = None  # why the scan is left out of a weighted mean
    no_interval: Optional[str] = None
    standard_error: Optional[float] = None  # S: jackknife over the frequencies
    dof: Optional[float] = None
    replicates: Optional[np.ndarray] = None  # index: drawn frequencies
    surrogates: Optional[np.ndarray] = None
    entry: dict = field(default_factory=dict)


def _combine(found: list, several: bool, names: list, interval_from: str) -> dict:
    """Value, interval and chance band of one scan or of the weighted mean over scans.

    ``interval_from`` is "standard_error" (S) or "replicates" (index). Standard errors of
    several scans add with the fixed weights; degrees of freedom after Welch and Satterthwaite.
    """
    used = [(n, f) for n, f in zip(names, found)
            if math.isfinite(f.value) and not (several and f.left_out)]
    left_out = [{"scan": n, "reason": f.left_out} for n, f in zip(names, found)
                if not any(f is g for _n, g in used)]
    out = {"value": math.nan, "status": NOT_COMPUTED, "reason": None, "interval": None,
           "interval_reason": None, "chance": None, "chance_reason": None,
           "standard_error": None, "degrees_of_freedom": None,
           "left_out_scans": left_out, "scans_used": [n for n, _f in used]}
    if not used:
        out["reason"] = "; ".join("%s: %s" % (e["scan"], e["reason"]) for e in left_out)
        out["interval_reason"] = out["chance_reason"] = out["reason"]
        return out
    out["status"] = "ok"
    weights = np.array([f.weight if several else 1.0 for _n, f in used])
    weights = weights / weights.sum()
    out["value"] = float(sum(w * f.value for w, (_n, f) in zip(weights, used)))
    for key, source in (("interval", interval_from), ("chance", "surrogates")):
        reasons = []
        for name, f in used:
            reason = f.no_interval if key == "interval" else None
            if reason is None and getattr(f, source) is None:
                reason = "not requested"
            if reason:
                reasons.append("%s: %s" % (name, reason) if several else reason)
        if reasons:
            out[key + "_reason"] = "; ".join(reasons)
        elif source == "standard_error":
            parts = np.array([w * f.standard_error for w, (_n, f) in zip(weights, used)]) ** 2
            dofs = np.array([f.dof for _n, f in used])
            variance = float(parts.sum())
            dof = variance**2 / float((parts**2 / dofs).sum()) if variance > 0 \
                else float(dofs.min())
            half = _t975(dof) * math.sqrt(variance)
            out.update(standard_error=math.sqrt(variance), degrees_of_freedom=dof,
                       interval=[out["value"] - half, out["value"] + half])
        else:
            out[key] = _band(sum(w * getattr(f, source) for w, (_n, f) in zip(weights, used)))
    for (_name, f), w in zip(used, weights):
        f.entry["weight_share"] = float(w)
    return out


def _halves(keep: np.ndarray):
    at = np.flatnonzero(keep)
    for part in (at[: at.size // 2], at[at.size // 2 :]):
        half = np.zeros_like(keep)
        half[part] = True
        yield half


def _common(data: _Data) -> dict:
    """The companions that hold for the whole scan."""
    return {"volumes": data.keep.size, "volumes_kept": data.kept, "minutes_kept": data.minutes,
            "share_left_out": 1.0 - data.kept / data.keep.size, "mean_fd": data.mean_fd,
            "tr": data.tr, "dof_used": data.dof_used}


def _correlation(x, y, keep) -> float:
    return float(rest.matrix(np.stack([x, y], axis=1), keep=keep).r[0, 1])


# --- pair specificity -------------------------------------------------------------------------

_LEFT = np.array([0, 0, 1])  # (a, b), (a, c), (b, c)
_RIGHT = np.array([1, 2, 2])
_S = np.array([1.0, -0.5, -0.5])


def _pair_columns(data: _Data, a: str, b: str, third: tuple):
    """``((n, 3) series of a, b, c; None)`` or ``(None, reason)``."""
    columns = []
    for group in ((a,), (b,), third):
        parts = []
        for name in group:
            if name not in data.names:
                return None, "region %r is not in the series" % name
            part = data.values[:, data.names.index(name)]
            held = part[data.keep]
            if not np.isfinite(held).all() or \
                    held.std() <= rest._CONSTANT * max(abs(held.mean()), 1.0):
                return None, "region %r has no value (constant or not finite)" % name
            parts.append(part)
        mean = np.where(data.keep, np.mean(parts, axis=0), 0.0)
        if mean[data.keep].std() <= rest._CONSTANT * max(abs(mean[data.keep].mean()), 1.0):
            return None, "the mean series of %s is constant" % (group,)
        columns.append(mean)
    return np.stack(columns, axis=1), None


def _terms(matrix: rest.Connectivity) -> dict:
    """The three terms and the two correlations of S from a matrix of a, b, c."""
    def term(i, j):
        return {"r": float(matrix.r[i, j]), "z": float(matrix.z[i, j]),
                "n_eff": float(matrix.n_eff[i, j])}

    connected, ac, bc = (term(i, j) for i, j in zip(_LEFT, _RIGHT))
    mean_z = (ac["z"] + bc["z"]) / 2.0
    return {"connected": connected,
            "unconnected": {"r": math.tanh(mean_z), "z": mean_z, "first": ac, "second": bc},
            "s": connected["z"] - mean_z}


def _n_eff_reason(n_eff) -> Optional[str]:
    low = [v for v in n_eff if not v >= _LEAST_DOF]
    return "n_eff below 4 in %d of the %d terms of S" % (len(low), len(n_eff)) if low else None


def _pair_scan(data, a, b, third, seed, index, surrogates, band) -> tuple:
    found = _ScanValue(entry={"scan": data.name, **_common(data)})
    columns, reason = _pair_columns(data, a, b, third)
    if columns is None:
        found.left_out = found.no_interval = reason
        found.entry.update(status=NOT_COMPUTED, reason=reason)
        return found, None
    keep = data.keep
    matrix = rest.matrix(columns, keep=keep, dof_used=data.dof_used, tr=data.tr)
    terms = _terms(matrix)
    found.value = terms["s"]
    n_eff = matrix.n_eff[_LEFT, _RIGHT]
    low = _n_eff_reason(n_eff)
    if low:
        found.left_out = found.no_interval = low
    else:
        found.weight = float(1.0 / np.sum(1.0 / (n_eff - 3.0)))
    spectra = _spectra(columns, keep, data.tr, band)
    error, dof = _jackknife(spectra, data.kept / keep.size, _LEFT, _RIGHT, _S)
    if not found.no_interval:
        found.no_interval = _too_short(data, dof)
    if not found.no_interval and not math.isfinite(error):
        found.no_interval = "a region has no power inside the band"
    if not found.no_interval:
        found.standard_error, found.dof = error, dof
    jackknife = {"frequencies": len(spectra), "degrees_of_freedom": dof,
                 "standard_error": error}
    if surrogates:
        z = _surrogate_z(columns, keep, data.tr, band, _LEFT, _RIGHT, surrogates,
                         np.random.default_rng([seed, index, 1]))
        found.surrogates = z @ _S
    halves = []
    for half in _halves(keep):
        if half.sum() < 4:
            halves.append({"s": None, "reason": "fewer than 4 volumes"})
            continue
        part = _terms(rest.matrix(columns, keep=half, dof_used=data.dof_used))
        low_half = _n_eff_reason([part["connected"]["n_eff"],
                                  part["unconnected"]["first"]["n_eff"],
                                  part["unconnected"]["second"]["n_eff"]])
        halves.append({**part, "volumes_kept": int(half.sum()), "reason": low_half})
    companions = {
        "tsnr": None if data.tsnr is None
        else {n: data.tsnr.get(n) for n in (a, b) + third},
        "global_signal_correlation_of_unconnected": None if data.global_signal is None
        else _correlation(columns[:, 2], data.global_signal, keep),
    }
    found.entry.update(terms, status="ok", reason=None, n_eff_reason=low, halves=halves,
                       jackknife=jackknife, companions=companions)
    return found, matrix


# --- matched regions --------------------------------------------------------------------------

def _has_value(held) -> bool:
    return bool(np.isfinite(held).all()
                and held.std() > rest._CONSTANT * max(abs(held.mean()), 1.0))


def _mirrors(names, pair) -> list:
    """The regions of the same name as a region of the pair on the other side."""
    sides = [s for s in map(rest._side, pair) if s]
    found = []
    for name in names:
        side = rest._side(name)
        if name not in pair and side and any(
                side[1] == key and side[0] != hand for hand, key in sides):
            found.append(name)
    return found


def _no_selection(reason, chosen_on=_WITHOUT) -> dict:
    return {"regions": [], "global_signal": None, "pair_correlations": None,
            "least_correlation": None, "mirror_regions_not_counted": [], "chosen_on": chosen_on,
            "reason": reason}


def _choose(data: _Data, a: str, b: str, signal, chosen_on: str) -> dict:
    """The matched regions of one scan.

    ``signal`` (n,) is the global signal before regression; None takes the mean of all region
    series that have a value.
    """
    held = data.values[data.keep]
    usable = {n: held[:, i] for i, n in enumerate(data.names) if _has_value(held[:, i])}
    for name in (a, b):
        if name not in usable:
            return _no_selection("region %r has no value or is not in the series" % name,
                                 chosen_on)
    if signal is None:
        source = "mean of all region series"
        signal = np.mean(list(usable.values()), axis=0)
    else:
        source = "passed in (mean over the mask, before regression)"
        signal = signal[data.keep]
    if not _has_value(signal):
        return _no_selection("the global signal has no value (constant or not finite)",
                             chosen_on)
    names = list(usable)
    corr = np.corrcoef(np.stack([signal] + [usable[n] for n in names]))[0, 1:]
    corr = dict(zip(names, (float(v) for v in corr)))
    least = min(corr[a], corr[b]) - _MATCH_MARGIN
    mirrors = _mirrors(data.names, (a, b))
    regions = [{"name": n, "correlation_with_global_signal": corr[n]} for n in names
               if n not in (a, b) and n not in mirrors and corr[n] >= least - _TIE]
    return {"regions": regions, "global_signal": source,
            "pair_correlations": {a: corr[a], b: corr[b]}, "least_correlation": least,
            "mirror_regions_not_counted": mirrors, "chosen_on": chosen_on, "reason": None}


def _matched_scan(data, a, b, selection, pair: _ScanValue, band) -> _ScanValue:
    """S_matched of one scan; its weight is that of S."""
    found = _ScanValue(weight=pair.weight, entry={
        "value": None, "status": NOT_COMPUTED, "reason": None, "terms": None,
        "standard_error": None, "degrees_of_freedom": None, "n_eff_reason": None})

    def stop(reason):
        found.left_out = found.no_interval = found.entry["reason"] = reason
        return found

    if pair.entry["status"] != "ok":
        return stop(pair.entry["reason"])
    if selection["reason"]:
        return stop(selection["reason"])
    regions = [r["name"] for r in selection["regions"]]
    if len(regions) < _LEAST_MATCHED:
        return stop(CANNOT_JUDGE)
    columns = []
    for name in [a, b] + regions:
        if name not in data.names or \
                not _has_value(data.values[data.keep, data.names.index(name)]):
            return stop("region %r has no value or is not in the series" % name)
        columns.append(np.where(data.keep, data.values[:, data.names.index(name)], 0.0))
    columns = np.stack(columns, axis=1)
    count = len(regions)
    others = np.arange(2, count + 2)
    left = np.concatenate(([0], np.zeros(count, dtype=int), np.ones(count, dtype=int)))
    right = np.concatenate(([1], others, others))
    weights = np.concatenate(([1.0], np.full(2 * count, -0.5 / count)))
    keep = data.keep
    matrix = rest.matrix(columns, keep=keep, dof_used=data.dof_used, tr=data.tr)
    found.value = float(matrix.z[left, right] @ weights)

    def term(i, j):
        return {"r": float(matrix.r[i, j]), "z": float(matrix.z[i, j]),
                "n_eff": float(matrix.n_eff[i, j])}

    terms = [{"name": name, "first": term(0, k), "second": term(1, k)}
             for k, name in enumerate(regions, 2)]
    n_eff = matrix.n_eff[left, right]
    few = int((~(n_eff >= _LEAST_DOF)).sum())
    low = "n_eff below 4 in %d of the %d terms of S_matched" % (few, n_eff.size) if few else None
    if pair.left_out or low:
        found.left_out = found.no_interval = pair.left_out or low
    error, dof = _jackknife(_spectra(columns, keep, data.tr, band), data.kept / keep.size,
                            left, right, weights)
    if not found.no_interval:
        found.no_interval = _too_short(data, dof)
    if not found.no_interval and not math.isfinite(error):
        found.no_interval = "a region has no power inside the band"
    if not found.no_interval:
        found.standard_error, found.dof = error, dof
    found.entry.update(value=found.value, status="ok", terms=terms, standard_error=error,
                       degrees_of_freedom=dof, n_eff_reason=low)
    return found


# --- the rules of the claim -------------------------------------------------------------------

def _checks(pair) -> list:
    """``(passed, reason of the failure)`` of every rule of one series set, in fixed order."""
    def above_0(interval, reason, what):
        if not interval:
            return False, "no interval of %s: %s" % (what, reason)
        return interval[0] > 0, "the lower end of the interval of %s is not above 0" % what

    enough = any(len(m["regions"]) >= _LEAST_MATCHED for m in pair.matched_regions)
    unchosen = [m["reason"] for m in pair.matched_regions if m["reason"]]
    if not pair.chance_judged:
        chance = (True, None)
    elif pair.chance:
        chance = (pair.s > pair.chance[1], "S is not above the 97.5th percentile of chance")
    else:
        chance = (False, "no chance band of S: %s" % pair.chance_reason)
    return [
        (pair.status == "ok", "S not computed: %s" % pair.reason),
        (enough, unchosen[0] if len(unchosen) == len(pair.matched_regions) else CANNOT_JUDGE),
        above_0(pair.interval, pair.interval_reason, "S"),
        above_0(pair.matched_interval, pair.matched_interval_reason, "S_matched"),
        chance,
    ]


def _first_failure(sides) -> Optional[str]:
    """The first rule that fails, over ``(label, PairSpecificity)``; rule by rule."""
    checks = [(label, _checks(pair)) for label, pair in sides]
    for rule in range(len(checks[0][1])):
        for label, found in checks:
            passed, reason = found[rule]
            if not passed:
                if reason == CANNOT_JUDGE or not label:
                    return reason
                return "%s: %s" % (label, reason)
    return None


@dataclass
class PairSpecificity:
    """S with interval and chance band, S_matched with interval, and whether this series set
    passes its own rules (the claim belongs to :class:`SideBySide`); ``r``, ``z``, ``n_eff``
    under ``connected`` and ``unconnected``; one entry per scan in ``scans``. Values that do not
    exist are None or NaN."""

    s: float
    status: str  # "ok" or "not computed"
    reason: Optional[str]
    interval: Optional[list]
    interval_reason: Optional[str]
    chance: Optional[list]
    chance_reason: Optional[str]
    chance_judged: bool  # False for the side without global signal regression
    standard_error: Optional[float]
    degrees_of_freedom: Optional[float]
    s_matched: float
    matched_status: str
    matched_reason: Optional[str]
    matched_interval: Optional[list]
    matched_interval_reason: Optional[str]
    matched_standard_error: Optional[float]
    matched_degrees_of_freedom: Optional[float]
    matched_regions: list  # one dict per scan: regions and their correlations
    matched_left_out_scans: list
    own_rules: str  # PASSES or DOES_NOT_PASS
    own_rules_reason: Optional[str]  # the first rule that fails
    connected: Optional[dict]
    unconnected: Optional[dict]
    halves: Optional[list]  # one scan only; several scans keep them per scan
    scans: list
    left_out_scans: list
    parameters: dict
    note: Optional[str]

    def record(self) -> dict:
        return rest._plain({
            "kind": "pair_specificity",
            "method": "S = z(a, b) - mean of z(a, c) and z(b, c)",
            "parameters": self.parameters, "seed": self.parameters["seed"],
            "s": self.s, "status": self.status, "reason": self.reason,
            "interval_95": self.interval, "interval_reason": self.interval_reason,
            "interval_method": "jackknife over the frequencies of the scan, Student t",
            "standard_error": self.standard_error,
            "degrees_of_freedom": self.degrees_of_freedom,
            "chance_2.5_97.5": self.chance, "chance_reason": self.chance_reason,
            "chance_rule": "judged" if self.chance_judged else
                           "not judged without global signal regression",
            "caution": GLOBAL_SIGNAL_CAUTION,
            "s_matched": {
                "method": "z(a, b) - mean over the matched regions m of (z(a, m) + z(b, m)) / 2",
                "status_of_method": OWN_PROPOSAL + "; decided by the project",
                "value": self.s_matched, "status": self.matched_status,
                "reason": self.matched_reason, "interval_95": self.matched_interval,
                "interval_reason": self.matched_interval_reason,
                "standard_error": self.matched_standard_error,
                "degrees_of_freedom": self.matched_degrees_of_freedom,
                "regions": self.matched_regions,
                "left_out_scans": self.matched_left_out_scans},
            "own_rules": self.own_rules, "own_rules_reason": self.own_rules_reason,
            "connected": self.connected, "unconnected": self.unconnected,
            "halves": self.halves, "scans": self.scans, "left_out_scans": self.left_out_scans,
            "note": self.note,
            "literature": dict(_LITERATURE, index="source to be checked"),
        })


def _parameters(seed, surrogates, band, **extra) -> dict:
    return dict(extra, seed=seed, surrogates=surrogates,
                band_hz=None if band is None else list(band), interval_percent=list(_LEVELS),
                least_seconds_kept=_LEAST_SECONDS,
                least_degrees_of_freedom=_LEAST_INTERVAL_DOF, least_n_eff=_LEAST_DOF)


def pair_specificity(series, connected, unconnected, *, names=None, tr=None, keep=None,
                     dof_used=0, tsnr=None, mean_fd=None, global_signal=None, band=None,
                     seed=None, surrogates=_SURROGATES) -> PairSpecificity:
    """Specificity of the connected pair against an unconnected region.

    ``series`` is (n, regions), a :class:`rest.RegionSeries`, a :class:`Scan`, or for several
    scans a mapping name -> one of these (a sequence of scans works too). ``connected`` is
    (a, b). ``unconnected`` is (a, c): its first name is a or b, and c is a region name or a
    sequence of names whose mean series is used; S takes c against both a and b. ``band``
    (low, high) Hz is the band the cleaning kept (None: every frequency above 0). ``seed`` None
    draws one; it is recorded. 0 ``surrogates`` skips the chance band.

    The matched regions of S_matched are chosen per scan on the series given here, which should
    be those without global signal regression (:func:`with_and_without_gsr` sees to that), by
    the correlation with ``global_signal`` or, without it, with the mean of all region series.
    No claim is made here: see :func:`with_and_without_gsr`.
    """
    return _pair_specificity(series, connected, unconnected, None, names=names, tr=tr, keep=keep,
                             dof_used=dof_used, tsnr=tsnr, mean_fd=mean_fd,
                             global_signal=global_signal, band=band, seed=seed,
                             surrogates=surrogates)


def _pair_specificity(series, connected, unconnected, chosen, *, names=None, tr=None, keep=None,
                      dof_used=0, tsnr=None, mean_fd=None, global_signal=None, band=None,
                      seed=None, surrogates=_SURROGATES,
                      judge_chance=True) -> PairSpecificity:
    """``chosen`` maps scan name -> matched regions; None chooses them on ``series``.
    ``judge_chance`` False leaves the chance band out of the rules (without global signal
    regression)."""
    a, b = connected
    first, third = unconnected
    third = (third,) if isinstance(third, str) else tuple(third)
    if a == b or first not in (a, b) or a in third or b in third or not third:
        raise ValueError("unconnected is (a or b, c) with c apart from the connected pair")
    scans, several = _scans(series, {
        "names": names, "tr": tr, "keep": keep, "dof_used": dof_used, "tsnr": tsnr,
        "mean_fd": mean_fd, "global_signal": global_signal})
    seed = _seed(seed)
    found, matrices, matched, selections = [], {}, [], []
    for index, data in enumerate(scans):
        value, matrix = _pair_scan(data, a, b, third, seed, index, surrogates, band)
        found.append(value)
        if matrix is not None:
            matrices[data.name] = matrix
        selection = chosen[data.name] if chosen is not None \
            else _choose(data, a, b, data.global_signal, _GIVEN)
        selections.append({"scan": data.name, **selection})
        part = _matched_scan(data, a, b, selection, value, band)
        matched.append(part)
        value.entry.update(matched=selection, s_matched=part.entry)
    combined = _combine(found, several, [d.name for d in scans], "standard_error")
    like = _combine(matched, several, [d.name for d in scans], "standard_error")
    both = {"connected": None, "unconnected": None}
    if several and matrices:
        joined = rest.join_scans(matrices)
        terms = _terms(joined)
        both = {k: terms[k] for k in both}
    elif not several and matrices:
        both = {k: found[0].entry[k] for k in both}
    result = PairSpecificity(
        s=combined["value"], status=combined["status"], reason=combined["reason"],
        interval=combined["interval"], interval_reason=combined["interval_reason"],
        chance=combined["chance"], chance_reason=combined["chance_reason"],
        chance_judged=judge_chance, standard_error=combined["standard_error"],
        degrees_of_freedom=combined["degrees_of_freedom"], s_matched=like["value"],
        matched_status=like["status"], matched_reason=like["reason"],
        matched_interval=like["interval"], matched_interval_reason=like["interval_reason"],
        matched_standard_error=like["standard_error"],
        matched_degrees_of_freedom=like["degrees_of_freedom"], matched_regions=selections,
        matched_left_out_scans=like["left_out_scans"], own_rules=DOES_NOT_PASS,
        own_rules_reason=None,
        connected=both["connected"], unconnected=both["unconnected"],
        halves=None if several else found[0].entry.get("halves"),
        scans=[f.entry for f in found], left_out_scans=combined["left_out_scans"],
        parameters=_parameters(seed, surrogates, band, connected=[a, b],
                               unconnected=[first, list(third)],
                               least_matched_regions=_LEAST_MATCHED,
                               matched_margin=_MATCH_MARGIN),
        note=NO_BETWEEN_SCANS if several else None)
    result.own_rules_reason = _first_failure([(None, result)])
    if result.own_rules_reason is None:
        result.own_rules = PASSES
    return result


# --- homotopic index --------------------------------------------------------------------------

def _positions(centroids, names) -> dict:
    if isinstance(centroids, Mapping):
        items = centroids.items()
    else:
        array = np.asarray(centroids, dtype=float)
        if array.shape != (len(names), 3):
            raise ValueError("centroids must be a mapping or (regions, 3) in mm")
        items = zip(names, array)
    return {n: np.asarray(v, dtype=float) for n, v in items}


def _partners(data: _Data, matrix, positions, tolerance, least_mm, least_partners):
    """``(used pairs, dropped pairs)``; a used pair has its partners as pairs of columns."""
    paired = rest.homotopic(matrix).pairs
    column = {n: i for i, n in enumerate(matrix.names)}
    regions, dropped = [], []  # regions: (column, pair number)
    valid = []
    for pair in paired:
        both = (pair["left"], pair["right"])
        i, j = column[both[0]], column[both[1]]
        if not math.isfinite(pair["z"]):
            dropped.append({"name": pair["name"], "reason": "no value"})
        elif any(n not in positions or not np.isfinite(positions[n]).all() for n in both):
            dropped.append({"name": pair["name"], "reason": "no centroid"})
        else:
            regions += [(i, len(valid)), (j, len(valid))]
            valid.append((pair["name"], i, j))
    used = []
    if valid:
        at = np.array([c for c, _k in regions])
        key = np.array([k for _c, k in regions])
        xyz = np.stack([positions[matrix.names[c]] for c in at])
        distance = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(axis=2))
        upper = np.triu(key[:, None] != key[None], 1)
        for name, i, j in valid:
            d = float(np.linalg.norm(positions[matrix.names[i]] - positions[matrix.names[j]]))
            near = np.abs(distance - d) <= max(tolerance * d, least_mm) + 1e-9
            rows, cols = np.nonzero(upper & near)
            if rows.size < least_partners:
                dropped.append({"name": name, "partners": int(rows.size),
                                "reason": "fewer than %d partners" % least_partners})
            else:
                used.append({"name": name, "columns": (i, j), "partners": (at[rows], at[cols])})
    return used, dropped


def _index_of(z: np.ndarray, pairs: list) -> np.ndarray:
    """The index of every row of z; ``pairs`` holds (own column, partner columns) of z."""
    total = np.zeros(z.shape[0])
    for own, others in pairs:
        difference = z[:, others] - z[:, own, None]
        score = (difference < -_TIE) + 0.5 * (np.abs(difference) <= _TIE)
        total += np.where(np.isnan(difference).any(axis=1), np.nan, score.mean(axis=1))
    return total / len(pairs)


def _index_setup(used: list, size: int):
    """The pairs of regions that are needed and where each used pair finds them."""
    code = [(min(u["columns"]) * size + max(u["columns"]),
             np.minimum(*u["partners"]) * size + np.maximum(*u["partners"])) for u in used]
    codes = np.unique(np.concatenate([np.append(others, own) for own, others in code]))
    left, right = codes // size, codes % size
    pairs = [(int(np.searchsorted(codes, own)), np.searchsorted(codes, others))
             for own, others in code]
    return left, right, pairs


def _index_value(matrix, used) -> float:
    left, right, pairs = _index_setup(used, len(matrix.names))
    return float(_index_of(matrix.z[left, right][None], pairs)[0])


def _index_scan(data, positions, rules, seed, index, replicates, surrogates, band) -> _ScanValue:
    found = _ScanValue(entry={"scan": data.name, **_common(data)})
    matrix = rest.matrix(data.values, keep=data.keep, dof_used=data.dof_used, tr=data.tr)
    matrix.names = list(data.names)
    used, dropped = _partners(data, matrix, positions, *rules)
    found.entry.update(pairs_used=[u["name"] for u in used], pairs_dropped=dropped,
                       partners={u["name"]: int(u["partners"][0].size) for u in used})
    if not used:
        found.left_out = found.no_interval = "no left-right pair with enough partners"
        found.entry.update(status=NOT_COMPUTED, reason=found.left_out, index=None)
        return found
    keep = data.keep
    found.value = _index_value(matrix, used)
    found.weight = data.minutes
    n_eff = np.array([matrix.n_eff[u["columns"]] for u in used])
    low_pairs = int((~(n_eff >= _LEAST_DOF)).sum())
    low = None
    if 2 * low_pairs > len(used):
        low = "n_eff below 4 in %d of %d homotopic pairs" % (low_pairs, len(used))
        found.left_out = found.no_interval = low
    columns = np.unique(np.concatenate(
        [np.concatenate((u["columns"],) + u["partners"]) for u in used]))
    values = np.where(keep[:, None], data.values[:, columns], 0.0)
    moved = [dict(u, columns=tuple(np.searchsorted(columns, u["columns"])),
                  partners=tuple(np.searchsorted(columns, p) for p in u["partners"]))
             for u in used]
    left, right, pairs = _index_setup(moved, columns.size)
    spectra = _spectra(values, keep, data.tr, band)
    dof = len(spectra) * data.kept / keep.size - 1.0
    if not found.no_interval:
        found.no_interval = _too_short(data, dof)
    if not found.no_interval and not _SHOW_INDEX_INTERVAL:
        found.no_interval = INDEX_NO_INTERVAL
    if replicates and not found.no_interval:
        found.replicates = _index_of(_drawn_z(
            spectra, left, right, replicates, np.random.default_rng([seed, index, 0])), pairs)
        if not np.isfinite(found.replicates).all():
            found.replicates = None
            found.no_interval = "a region has no power inside the band"
    if surrogates:
        found.surrogates = _index_of(_surrogate_z(
            values, keep, data.tr, band, left, right, surrogates,
            np.random.default_rng([seed, index, 1])), pairs)
    halves = []
    for half in _halves(keep):
        if half.sum() < 4:
            halves.append({"index": None, "reason": "fewer than 4 volumes"})
            continue
        part = rest.matrix(data.values, keep=half, dof_used=data.dof_used)
        value = _index_value(part, used)
        few = int(sum(not part.n_eff[u["columns"]] >= _LEAST_DOF for u in used))
        halves.append({"index": value, "volumes_kept": int(half.sum()),
                       "pairs_below_n_eff_4": few, "reason": None})
    found.entry.update(
        status="ok", reason=None, index=found.value, pairs_below_n_eff_4=low_pairs,
        n_eff={u["name"]: float(v) for u, v in zip(used, n_eff)}, n_eff_reason=low,
        halves=halves,
        frequency_draws={"frequencies": len(spectra), "degrees_of_freedom": dof},
        companions={"tsnr": None if data.tsnr is None
                                                else dict(data.tsnr)})
    return found


@dataclass
class HomotopicIndex:
    """The index (0.5: no specificity, 1: complete) with chance band; no interval, see
    ``interval_reason``."""

    index: float
    status: str
    reason: Optional[str]
    interval: Optional[list]
    interval_reason: Optional[str]
    chance: Optional[list]
    chance_reason: Optional[str]
    pairs_used: list
    pairs_dropped: list  # dicts with name, reason and, for several scans, scan
    halves: Optional[list]
    scans: list
    left_out_scans: list
    parameters: dict
    note: Optional[str]

    def record(self) -> dict:
        return rest._plain({
            "kind": "homotopic_index", "status_of_method": OWN_PROPOSAL,
            "method": "share of unlike pairs at a similar distance with a lower z (ties half), "
                      "mean over the left-right pairs",
            "parameters": self.parameters, "seed": self.parameters["seed"],
            "index": self.index, "status": self.status, "reason": self.reason,
            "interval_95": self.interval, "interval_reason": self.interval_reason,
            "interval_method": "frequencies drawn with replacement, percentile (not shown)",
            "chance_2.5_97.5": self.chance, "chance_reason": self.chance_reason,
            "caution": GLOBAL_SIGNAL_CAUTION,
            "pairs_used": self.pairs_used, "pairs_dropped": self.pairs_dropped,
            "halves": self.halves, "scans": self.scans, "left_out_scans": self.left_out_scans,
            "note": self.note,
            "literature": dict(_LITERATURE, index=OWN_PROPOSAL, homotopy=_HOMOTOPY),
        })


def homotopic_index(series, centroids, tolerance=0.2, least_mm=0.5, least_partners=5, *,
                    names=None, tr=None, keep=None, dof_used=0, tsnr=None, mean_fd=None,
                    global_signal=None, band=None, seed=None, replicates=_REPLICATES,
                    surrogates=_SURROGATES) -> HomotopicIndex:
    """Homotopic pairs against unlike pairs at a similar distance (own proposal, no source).

    ``centroids`` maps region name -> (x, y, z) in mm (or is (regions, 3) in the order of the
    names). Left and right are read from the names as :func:`rest.homotopic` reads them, since
    0.2.0 also -L/-R and its other new forms, so the index of such names counts pairs that it did
    not see before. An unlike pair joins two regions of different names among the paired ones, at
    a distance within ``tolerance`` of the pair's own distance, at least ``least_mm`` either way.
    A pair with fewer than ``least_partners`` such pairs is dropped. The other arguments are those
    of :func:`pair_specificity`.
    """
    scans, several = _scans(series, {
        "names": names, "tr": tr, "keep": keep, "dof_used": dof_used, "tsnr": tsnr,
        "mean_fd": mean_fd, "global_signal": global_signal})
    seed = _seed(seed)
    rules = (float(tolerance), float(least_mm), int(least_partners))
    if rules[2] < 1:
        raise ValueError("least_partners must be 1 or more")
    found = [_index_scan(d, _positions(centroids, d.names), rules, seed, i, replicates,
                         surrogates, band) for i, d in enumerate(scans)]
    combined = _combine(found, several, [d.name for d in scans], "replicates")
    used, dropped = [], []
    for f in found:
        used += [n for n in f.entry["pairs_used"] if n not in used]
        dropped += [dict(d, scan=f.entry["scan"]) if several else d
                    for d in f.entry["pairs_dropped"]]
    return HomotopicIndex(
        index=combined["value"], status=combined["status"], reason=combined["reason"],
        interval=combined["interval"], interval_reason=combined["interval_reason"],
        chance=combined["chance"], chance_reason=combined["chance_reason"], pairs_used=used,
        pairs_dropped=dropped, halves=None if several else found[0].entry.get("halves"),
        scans=[f.entry for f in found], left_out_scans=combined["left_out_scans"],
        parameters=_parameters(seed, surrogates, band, replicates=replicates, tolerance=rules[0],
                               least_mm=rules[1], least_partners=rules[2]),
        note=NO_BETWEEN_SCANS if several else None)


# --- the whole result -------------------------------------------------------------------------

@dataclass
class Specificity:
    pair: PairSpecificity
    index: Optional[HomotopicIndex]  # None without centroids

    def record(self) -> dict:
        return {"kind": "specificity", "caution": GLOBAL_SIGNAL_CAUTION, "pair": self.pair.record(),
                "homotopic_index": None if self.index is None else self.index.record()}


def specificity(series, connected, unconnected, centroids=None, *, tolerance=0.2, least_mm=0.5,
                least_partners=5, seed=None, replicates=_REPLICATES,
                **options) -> Specificity:
    """:func:`pair_specificity` and, with ``centroids``, :func:`homotopic_index`, one seed."""
    return _specificity(series, connected, unconnected, centroids, None, tolerance=tolerance,
                        least_mm=least_mm, least_partners=least_partners, seed=seed,
                        replicates=replicates, **options)


def _specificity(series, connected, unconnected, centroids, chosen, *, tolerance=0.2,
                 least_mm=0.5, least_partners=5, seed=None, replicates=_REPLICATES,
                 judge_chance=True, **options) -> Specificity:
    """``judge_chance`` is for the pair alone; the index has its own rules."""
    seed = _seed(seed)
    pair = _pair_specificity(series, connected, unconnected, chosen, seed=seed,
                             judge_chance=judge_chance, **options)
    index = None
    if centroids is not None:
        index = homotopic_index(series, centroids, tolerance, least_mm, least_partners,
                                seed=seed, replicates=replicates, **options)
    return Specificity(pair=pair, index=index)


@dataclass
class SideBySide:
    """The same analysis with and without global signal regression, and the claim.

    ``claim`` is "specific" or None; ``reason`` names the first rule that failed. A side that was
    not given is None.
    """

    with_gsr: Optional[Specificity]
    without_gsr: Optional[Specificity]
    claim: Optional[str]
    status: str  # "judged", "not judged" or CANNOT_JUDGE
    reason: Optional[str]

    def record(self) -> dict:
        chosen = self.without_gsr.pair.matched_regions if self.without_gsr else []
        return rest._plain({
            "kind": "specificity_with_and_without_global_signal_regression",
            "claim": self.claim, "status": self.status, "reason": self.reason,
            "rules": "without and with global signal regression: lower ends of the intervals of "
                     "S and of S_matched above 0; with it also S above the 97.5th percentile "
                     "of chance (not judged without it)",
            "status_of_method": OWN_PROPOSAL + "; decided by the project",
            "matched_regions": chosen,
            "caution": GLOBAL_SIGNAL_CAUTION,
            "with_global_signal_regression":
                None if self.with_gsr is None else self.with_gsr.record(),
            "without_global_signal_regression":
                None if self.without_gsr is None else self.without_gsr.record()})


def with_and_without_gsr(with_gsr, without_gsr, connected, unconnected, centroids=None, *,
                         seed=None, **options) -> SideBySide:
    """:func:`specificity` of two series sets of the same data, with the same seed, and the claim.

    A ``global_signal`` companion (argument or in a :class:`Scan`) is the signal before the
    regression, so that both sides can be judged against it. The matched regions are chosen per
    scan on ``without_gsr`` and used for both sides. The chance rule counts only on ``with_gsr``;
    on ``without_gsr`` only the intervals of S and S_matched count. One of the two sets may be
    None: no claim.
    """
    if with_gsr is None and without_gsr is None:
        raise ValueError("no series given")
    seed = _seed(seed)
    given = {key: options.get(key) for key in (
        "names", "tr", "keep", "dof_used", "tsnr", "mean_fd", "global_signal")}
    given["dof_used"] = given["dof_used"] or 0
    a, b = connected
    with_scans = {} if with_gsr is None else {d.name: d for d in _scans(with_gsr, given)[0]}
    chosen = {name: _no_selection("needs the series without global signal regression")
              for name in with_scans}
    if without_gsr is not None:
        scans = _scans(without_gsr, given)[0]
        if with_gsr is not None and {d.name for d in scans} != set(with_scans):
            raise ValueError("the two series sets need the same scans")
        chosen = {}
        for data in scans:
            signal = data.global_signal
            if signal is None and data.name in with_scans:
                signal = with_scans[data.name].global_signal
                if signal is not None and signal.shape != data.keep.shape:
                    raise ValueError("the two series sets need the same volumes")
            chosen[data.name] = _choose(data, a, b, signal, _WITHOUT)
    sides = [None if s is None else
             _specificity(s, connected, unconnected, centroids, chosen, seed=seed,
                          judge_chance=judge, **options)
             for s, judge in ((with_gsr, True), (without_gsr, False))]
    if sides[0] is None or sides[1] is None:
        return SideBySide(sides[0], sides[1], None, "not judged", NEEDS_BOTH)
    reason = _first_failure([("without global signal regression", sides[1].pair),
                             ("with global signal regression", sides[0].pair)])
    status = CANNOT_JUDGE if reason == CANNOT_JUDGE else "judged"
    return SideBySide(sides[0], sides[1], CLAIM if reason is None else None, status, reason)
