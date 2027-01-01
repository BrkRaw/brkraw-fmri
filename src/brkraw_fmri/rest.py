"""Resting-state connectivity of regions and seeds for one subject (numpy only).

The input is an already cleaned series: nothing is filtered or regressed here. 4D data are
(x, y, z, n), region series are (n, regions). ``keep`` is a boolean array of the volumes that
count; a left-out volume never enters a result, whatever it holds.

What differs from :mod:`brkraw_fmri.metrics`, whose functions and callers are unchanged:

* a region, voxel or map without a value is NaN here, never 0 (``metrics.seed_correlation`` and
  ``metrics.connectivity_matrix`` give 0);
* left-out volumes (``keep``) are supported and NaN or constant voxels are left out and counted
  (``metrics.roi_timeseries`` averages every voxel);
* regions follow the label table and stay in the list without a voxel (``metrics.fc_matrix``
  drops them);
* the diagonal of z is 0 (``metrics.fc_matrix`` uses NaN);
* every correlation comes with effective degrees of freedom.

The Fisher z (r clipped to 1 - 1e-7) and the mask check are those of ``metrics``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .metrics import _fisher, _mask3
from .preprocess import fill_left_out

__all__ = [
    "RegionSeries", "Connectivity", "EffectiveDof", "SeedMaps", "Homotopic", "Spectra",
    "region_series", "matrix", "partial_matrix", "effective_dof", "seed_maps", "homotopic",
    "join_scans", "spectra",
]

_CHUNK = 4096  # voxels handled at once
_SEED_CHUNK = 1024  # voxels of the seed maps handled at once: small enough to stay in the cache
_DIRECT_LAGS = 48  # lags of the seed maps computed one by one before the FFT takes over
_NEAR_ZERO = 1e-4  # a float32 autocorrelation below this is computed again in float64
_CONSTANT = 1e-9  # sd relative to max(|mean|, 1), as in metrics.label_timeseries
_UNCHECKED = "source to be checked"
_FISHER_1915 = "Fisher 1915, doi:10.2307/2331838"
_BARTLETT_1946 = ("Bartlett 1946, doi:10.2307/2983611 (autocorrelation and degrees of freedom; "
                  "the cut of the sum used here is not taken from it)")
_BISWAL_1995 = "Biswal et al. 1995, doi:10.1002/mrm.1910340409"
_LEDOIT_WOLF_2004 = "Ledoit and Wolf 2004, doi:10.1016/S0047-259X(03)00096-4"
_MARRELEC_2006 = "Marrelec et al. 2006, doi:10.1016/j.neuroimage.2005.12.057"
_ZUO_2010 = "Zuo et al. 2010, doi:10.1523/JNEUROSCI.2612-10.2010"
_SCHUSTER_1898 = "Schuster 1898, doi:10.1029/TM003i001p00013 (periodogram)"
TOO_FEW = "n_eff below 4: no standard error, no p-value"
NO_VALUE = "no value"

_erfc = np.vectorize(math.erfc, otypes=[float])


def _plain(value):
    """``value`` as plain JSON types; NaN and infinity become None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


# --- shared pieces ----------------------------------------------------------------------------

def _keep(keep, n: int) -> np.ndarray:
    if keep is None:
        return np.ones(n, dtype=bool)
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (n,):
        raise ValueError("keep must be a boolean array with one entry per volume (%d)" % n)
    if not keep.any():
        raise ValueError("keep leaves no volume")
    return keep


def _dof_used(dof_used) -> float:
    if not dof_used >= 0:
        raise ValueError("dof_used must be 0 or more")
    return float(dof_used)


def _prepare(block: np.ndarray, keep: np.ndarray):
    """Center the rows of (rows, n) over the kept volumes.

    Returns ``(y, finite, varying)``: ``y`` is 0 at left-out volumes and in rows without a value;
    ``finite`` marks rows without NaN or infinity in the kept volumes, ``varying`` the finite rows
    that are not constant.
    """
    # one C-ordered copy, worked on in place (a boolean column index would give Fortran order)
    y = np.array(block, dtype=float, order="C")
    k = int(keep.sum())
    out = None if k == keep.size else np.flatnonzero(~keep)
    if out is not None:
        y[:, out] = 0.0
    finite = np.isfinite(y).all(axis=1)
    y[~finite] = 0.0
    mean = y.sum(axis=1, keepdims=True) / k
    y -= mean
    if out is not None:
        y[:, out] = 0.0
    sd = np.sqrt(np.einsum("ij,ij->i", y, y) / k)
    varying = finite & (sd > _CONSTANT * np.maximum(np.abs(mean[:, 0]), 1.0))
    y[~varying] = 0.0
    return y, finite, varying


def _fft_length(n: int) -> int:
    """Smallest 2^a 3^b 5^c of at least ``n``."""
    best = 1 << max(n - 1, 0).bit_length()
    five = 1
    while five < best:
        three = five
        while three < best:
            length = three
            while length < n:
                length *= 2
            best = min(best, length)
            three *= 3
        five *= 5
    return best


class _Lags:
    """Autocorrelation at lags 1 .. k//5, taken only over pairs of volumes that are both kept."""

    def __init__(self, keep: np.ndarray):
        self.k = int(keep.sum())
        self.lmax = min(self.k // 5, keep.size - 1)
        self.nfft = _fft_length(keep.size + self.lmax)
        self.pairs = np.rint(self._products(keep[None].astype(float))[0])
        self.valid = self.pairs > 0

    def _products(self, y):
        spec = np.fft.rfft(y, n=self.nfft, axis=1)
        power = spec.real**2 + spec.imag**2
        return np.fft.irfft(power, n=self.nfft, axis=1)[:, 1 : self.lmax + 1]

    def rho(self, y: np.ndarray) -> np.ndarray:
        """(rows, lmax) for rows prepared by :func:`_prepare`; 0 where no pair is kept."""
        var = (y**2).sum(axis=1) / self.k
        var = np.where(var > 0, var, 1.0)
        rho = self._products(y) / np.maximum(self.pairs, 1.0) / var[:, None]
        return np.where(self.valid, np.clip(rho, -1.0, 1.0), 0.0)

    def n_eff_rows(self, rho_seed: np.ndarray, y: np.ndarray, dof_used: float) -> np.ndarray:
        """(rows, seeds) n_eff of every row of ``y`` against every row of ``rho_seed``.

        The same sum as :meth:`n_eff`, but the autocorrelation of a row is computed only as far
        as the sum still runs for at least one seed: the first lags one by one, the rest by FFT
        for the rows that are left.
        """
        rows, seeds = y.shape[0], rho_seed.shape[0]
        total = np.zeros((rows, seeds))
        alive = np.ones((rows, seeds), dtype=bool)
        var = np.einsum("ij,ij->i", y, y) / self.k
        var = np.where(var > 0, var, 1.0)
        at = np.arange(rows)  # the rows of the input that ``tail`` holds
        # float32 is twice as fast here; its error (far below _NEAR_ZERO) matters only where
        # it could change the sign that ends the sum, and there float64 is used
        tail = y.astype(np.float32)
        direct = min(_DIRECT_LAGS, self.lmax)
        for lag in range(1, direct + 1):
            if not at.size:
                break
            if not self.valid[lag - 1]:  # adds nothing and does not end the sum
                continue
            norm = self.pairs[lag - 1] * var[at]
            rho = np.einsum("ij,ij->i", tail[:, lag:], tail[:, :-lag]).astype(float) / norm
            near = np.flatnonzero(np.abs(rho) < _NEAR_ZERO)
            if near.size:
                exact = y[at[near]]
                rho[near] = np.einsum("ij,ij->i", exact[:, lag:], exact[:, :-lag]) / norm[near]
            rho = np.clip(rho, -1.0, 1.0)
            terms = rho[:, None] * rho_seed[None, :, lag - 1]
            running = alive[at] & (terms > 0)
            alive[at] = running
            total[at] += np.where(running, terms, 0.0)
            left = running.any(axis=1)
            # copying the remaining rows pays only when most have ended
            if 2 * np.count_nonzero(left) <= at.size:
                at, tail = at[left], tail[left]
        at = at[alive[at].any(axis=1)]
        if at.size and direct < self.lmax:
            rho = self.rho(y[at])[:, direct:]
            valid = self.valid[direct:]
            for s in range(seeds):
                use = np.nonzero(alive[at, s])[0]
                if not use.size:
                    continue
                terms = rho[use] * rho_seed[s, direct:]
                running = np.logical_and.accumulate((terms > 0) | ~valid, axis=1)
                total[at[use], s] += np.where(running & valid, terms, 0.0).sum(axis=1)
        return self._from_sum(total, dof_used)

    def _from_sum(self, total: np.ndarray, dof_used: float) -> np.ndarray:
        return np.maximum(np.minimum(self.k / (1.0 + 2.0 * total), self.k - dof_used), 0.0)

    def n_eff(self, rho_x: np.ndarray, rho_y: np.ndarray, dof_used: float) -> np.ndarray:
        """Effective degrees of freedom of one series against each row of ``rho_y``."""
        terms = rho_x * rho_y
        # A lag without a kept pair adds nothing and does not end the sum.
        alive = np.logical_and.accumulate((terms > 0) | ~self.valid, axis=1)
        total = np.where(alive & self.valid, terms, 0.0).sum(axis=1)
        return self._from_sum(total, dof_used)


def _uncertainty(z: np.ndarray, n_eff: np.ndarray):
    """``(se, p)`` of Fisher z; NaN where n_eff is below 4 or there is no value."""
    z = np.asarray(z, dtype=float)
    n_eff = np.asarray(n_eff, dtype=float)
    with np.errstate(invalid="ignore"):
        ok = (n_eff >= 4) & np.isfinite(z)
    root = np.sqrt(np.where(ok, n_eff, 4.0) - 3.0)
    se = np.where(ok, 1.0 / root, np.nan)
    p = np.where(ok, _erfc(np.abs(np.where(ok, z, 0.0)) * root / math.sqrt(2.0)), np.nan)
    return se, p


# --- region series ----------------------------------------------------------------------------

@dataclass
class RegionSeries:
    """Mean series per region: ``series`` is (n, regions), NaN for a region without a voxel
    and at left-out volumes."""

    names: list
    labels: list
    series: np.ndarray
    voxels: np.ndarray  # number of voxels used per region
    status: list  # "ok" or "no voxel"
    left_nan: np.ndarray  # voxels left out per region: NaN or infinity
    left_constant: np.ndarray  # voxels left out per region: constant
    keep: np.ndarray
    unlisted: list  # label values in the volume that the label table does not name

    def record(self) -> dict:
        return _plain({
            "kind": "region_series",
            "method": "mean over the voxels of each region",
            "regions": [
                {"name": n, "label": v, "voxels": c, "status": s, "left_out_nan": a,
                 "left_out_constant": b}
                for n, v, c, s, a, b in zip(self.names, self.labels, self.voxels, self.status,
                                            self.left_nan, self.left_constant)
            ],
            "unlisted_labels": self.unlisted,
            "volumes": self.keep.size,
            "volumes_kept": int(self.keep.sum()),
        })


def _label_table(names, present):
    if names is None:
        return [(v, "label %d" % v) for v in present]
    if hasattr(names, "items"):
        table = [(int(v), str(n)) for v, n in names.items()]
    else:
        items = list(names)
        if all(isinstance(n, str) for n in items):
            table = [(i + 1, n) for i, n in enumerate(items)]
        else:
            table = [(int(v), str(n)) for v, n in items]
    table = [(v, n) for v, n in table if v != 0]
    if len({v for v, _ in table}) != len(table) or len({n for _, n in table}) != len(table):
        raise ValueError("the label table repeats a label or a name")
    return table


def region_series(data, labels, names=None, mask=None, keep=None) -> RegionSeries:
    """Mean series per region of the 3D label volume ``labels`` (0 is background).

    ``names`` is the label table: a mapping label -> name, a sequence of (label, name) pairs, or
    a sequence of names for the labels 1, 2, ... . Regions follow its order. Labels of the volume
    that it does not name follow as "label <value>" and are listed in ``unlisted``.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    labels = np.rint(np.asarray(labels)).astype(int)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    n = data.shape[3]
    keep = _keep(keep, n)
    present = [int(v) for v in np.unique(labels) if v != 0]
    table = _label_table(names, present)
    listed = {v for v, _ in table}
    unlisted = [v for v in present if v not in listed]
    table += [(v, "label %d" % v) for v in unlisted]
    series = np.full((n, len(table)), np.nan)
    voxels, left_nan, left_constant = (np.zeros(len(table), dtype=int) for _ in range(3))
    for col, (value, _name) in enumerate(table):
        where = np.nonzero((labels == value) & m)
        total = np.zeros(n)
        for a in range(0, where[0].size, _CHUNK):
            block = np.array(data[tuple(w[a : a + _CHUNK] for w in where)], dtype=float)
            _y, finite, varying = _prepare(block, keep)
            left_nan[col] += int((~finite).sum())
            left_constant[col] += int((finite & ~varying).sum())
            voxels[col] += int(varying.sum())
            with np.errstate(invalid="ignore"):
                total += block[varying].sum(axis=0)
        if voxels[col]:
            series[keep, col] = total[keep] / voxels[col]
    return RegionSeries(
        names=[name for _, name in table], labels=[v for v, _ in table], series=series,
        voxels=voxels, status=["ok" if c else "no voxel" for c in voxels], left_nan=left_nan,
        left_constant=left_constant, keep=keep, unlisted=unlisted)


def _series_input(series, keep):
    """``(values (n, m), names, keep)`` of an array or a :class:`RegionSeries`."""
    names = None
    if isinstance(series, RegionSeries):
        names = list(series.names)
        keep = series.keep if keep is None else keep
        series = series.series
    values = np.asarray(series, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError("series must be (n,) or (n, regions)")
    if names is None:
        names = ["region %d" % (i + 1) for i in range(values.shape[1])]
    return values, names, _keep(keep, values.shape[0])


# --- matrices ---------------------------------------------------------------------------------

@dataclass
class Connectivity:
    """Connectivity between regions; every array is (regions, regions)."""

    names: list
    r: np.ndarray
    z: np.ndarray
    n_eff: np.ndarray
    se: np.ndarray
    p: np.ndarray
    info: dict  # method, volumes, literature and the like

    @property
    def too_few(self) -> np.ndarray:
        """Pairs that have a value but no standard error (n_eff below 4)."""
        off = ~np.eye(len(self.names), dtype=bool)
        return off & np.isfinite(self.z) & ~np.isfinite(self.se)

    def record(self) -> dict:
        marked = [[self.names[i], self.names[j]]
                  for i, j in zip(*np.nonzero(np.triu(self.too_few)))]
        out = dict(self.info)
        out.update(names=self.names, r=self.r, z=self.z, n_eff=self.n_eff, se=self.se, p=self.p,
                   pairs_without_se=marked, mark=TOO_FEW if marked else None)
        return _plain(out)


def _pair_n_eff(y: np.ndarray, keep: np.ndarray, dof_used: float) -> np.ndarray:
    """(m, m) n_eff of the prepared rows ``y`` (m, n); the diagonal is NaN."""
    lags = _Lags(keep)
    rho = lags.rho(y)
    m = y.shape[0]
    out = np.full((m, m), np.nan)
    for i in range(m - 1):
        out[i, i + 1 :] = out[i + 1 :, i] = lags.n_eff(rho[i], rho[i + 1 :], dof_used)
    return out


def _result(names, r, n_eff, valid, info) -> Connectivity:
    """Fill z and the uncertainty; rows and columns of regions that are not ``valid`` are NaN."""
    z = _fisher(r)
    np.fill_diagonal(r, 1.0)
    np.fill_diagonal(z, 0.0)
    np.fill_diagonal(n_eff, np.nan)
    for a in (r, z, n_eff):
        a[~valid, :] = np.nan
        a[:, ~valid] = np.nan
    se, p = _uncertainty(z, n_eff)
    np.fill_diagonal(se, np.nan)
    np.fill_diagonal(p, np.nan)
    info["regions_without_values"] = [n for n, v in zip(names, valid) if not v]
    return Connectivity(names=list(names), r=r, z=z, n_eff=n_eff, se=se, p=p, info=info)


def _matrix_input(series, keep, dof_used, tr):
    values, names, keep = _series_input(series, keep)
    y, _finite, valid = _prepare(values.T, keep)
    info = {"volumes": keep.size, "volumes_kept": int(keep.sum()),
            "dof_used": _dof_used(dof_used), "tr": None if tr is None else float(tr)}
    return names, keep, y, valid, info


def matrix(series, keep=None, dof_used=0, tr: Optional[float] = None) -> Connectivity:
    """Pearson r between region series, z = atanh(r) (r clipped to 1 - 1e-7, diagonal 0).

    ``series`` is (n, regions) or a :class:`RegionSeries` (whose names and ``keep`` are used).
    ``dof_used`` counts the degrees of freedom the cleaning took. ``tr`` (s) is only stored, for
    the minutes of :func:`join_scans`. A region that is constant or not finite in a kept volume
    gives NaN rows.
    """
    names, keep, y, valid, info = _matrix_input(series, keep, dof_used, tr)
    norm = np.sqrt((y**2).sum(axis=1))
    unit = y / np.where(norm > 0, norm, 1.0)[:, None]
    r = np.clip(unit @ unit.T, -1.0, 1.0)
    n_eff = _pair_n_eff(y, keep, info["dof_used"])
    info.update(kind="matrix", method="Pearson correlation, Fisher z",
                literature={"z": _FISHER_1915, "n_eff": _BARTLETT_1946})
    return _result(names, r, n_eff, valid, info)


def _ledoit_wolf(x: np.ndarray):
    """``(covariance, weight)`` of (k, p) centered ``x``, shrunk toward a scaled identity."""
    k, p = x.shape
    cov = x.T @ x / k
    mu = np.trace(cov) / p
    target = mu * np.eye(p)
    d2 = ((cov - target) ** 2).sum()
    b2 = (((x**2).sum(axis=1) ** 2).sum() - k * (cov**2).sum()) / k**2
    weight = float(min(max(b2, 0.0), d2) / d2) if d2 > 0 else 0.0
    return (1.0 - weight) * cov + weight * target, weight


def partial_matrix(series, keep=None, dof_used=0, tr: Optional[float] = None,
                   shrink: Optional[bool] = None) -> Connectivity:
    """Partial correlation -P_ij / sqrt(P_ii P_jj), P the inverse covariance of the regions.

    ``shrink``: None shrinks when the regions exceed a third of the kept volumes, True always,
    False never. Shrinkage is toward a scaled identity, on the covariance of the series as given
    (not standardized). Regions without values are left out and named. A singular covariance
    without shrinkage raises ValueError.

    n_eff is that of the pair of series (as in :func:`matrix`) minus the other regions that are
    partialled out. After shrinkage the estimate is biased toward 0: se is then approximate and
    no p-value is given.
    """
    names, keep, y, valid, info = _matrix_input(series, keep, dof_used, tr)
    used = np.nonzero(valid)[0]
    p, k = used.size, int(keep.sum())
    if p < 2:
        raise ValueError("partial correlation needs at least 2 regions with values")
    x = y[used][:, keep].T
    do_shrink = 3 * p > k if shrink is None else bool(shrink)
    weight = 0.0
    if do_shrink:
        cov, weight = _ledoit_wolf(x)
    else:
        cov = x.T @ x / k
    # rank of the correlation form, so that the units of the regions do not matter
    scale = np.sqrt(np.diag(cov))
    if np.linalg.matrix_rank(cov / np.outer(scale, scale), hermitian=True) < p:
        raise ValueError(
            "covariance of %d regions over %d volumes is singular %s"
            % (p, k, "even with shrinkage" if do_shrink else "without shrinkage (use shrink=True)"))
    precision = np.linalg.inv(cov)
    d = np.sqrt(np.diag(precision))
    r = np.full((len(names),) * 2, np.nan)
    r[np.ix_(used, used)] = np.clip(-precision / np.outer(d, d), -1.0, 1.0)
    n_eff = np.maximum(_pair_n_eff(y, keep, info["dof_used"]) - (p - 2), 0.0)
    info.update(
        kind="partial_matrix",
        method="partial correlation from the inverse covariance"
        + (", Ledoit-Wolf shrinkage toward a scaled identity" if do_shrink else ""),
        shrinkage="ledoit-wolf" if do_shrink else "none", shrinkage_weight=weight,
        regions_partialled=p - 2,
        literature={"shrinkage": _LEDOIT_WOLF_2004, "partial": _MARRELEC_2006, "z": _FISHER_1915,
                    "n_eff": _BARTLETT_1946})
    out = _result(names, r, n_eff, valid, info)
    if do_shrink:
        out.p[:] = np.nan
        out.info["note"] = "shrunk estimate: se is approximate and no p-value is given"
    return out


# --- one pair ---------------------------------------------------------------------------------

@dataclass
class EffectiveDof:
    """Correlation of two series with its effective degrees of freedom."""

    r: float
    z: float
    n_eff: float
    se: float
    p: float
    k: int  # kept volumes
    mark: Optional[str]  # None, TOO_FEW or NO_VALUE

    def record(self) -> dict:
        return _plain({
            "kind": "effective_dof", "r": self.r, "z": self.z, "n_eff": self.n_eff,
            "se": self.se, "p": self.p, "volumes_kept": self.k, "mark": self.mark,
            "method": "k / (1 + 2 sum rho_x(L) rho_y(L)), cut at the first non-positive term or "
                      "at lag k/5, at most k - dof_used",
            "literature": {"z": _FISHER_1915, "n_eff": _BARTLETT_1946},
        })


def effective_dof(x, y, keep=None, dof_used=0) -> EffectiveDof:
    """n_eff of the correlation of two series (n,), with standard error and two-sided p of z."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1D with the same length")
    res = matrix(np.stack([x, y], axis=1), keep=keep, dof_used=dof_used)
    n_eff, se = float(res.n_eff[0, 1]), float(res.se[0, 1])
    mark = NO_VALUE if math.isnan(n_eff) else TOO_FEW if n_eff < 4 else None
    return EffectiveDof(r=float(res.r[0, 1]), z=float(res.z[0, 1]), n_eff=n_eff, se=se,
                        p=float(res.p[0, 1]), k=res.info["volumes_kept"], mark=mark)


# --- seed maps --------------------------------------------------------------------------------

@dataclass
class SeedMaps:
    """``r``, ``z`` and ``n_eff`` are (seeds, x, y, z); NaN where a voxel has no value."""

    names: list
    r: np.ndarray
    z: np.ndarray
    n_eff: np.ndarray
    info: dict

    def record(self) -> dict:
        out = dict(self.info)
        with np.errstate(invalid="ignore"):
            few = [int((v < 4).sum()) for v in self.n_eff]
        out.update(seeds=[{"name": n, "voxels_below_n_eff_4": f}
                          for n, f in zip(self.names, few)])
        for seed, used in zip(out["seeds"], self.info["seed_voxels"]):
            seed["seed_voxels"] = used
        del out["seed_voxels"]
        return _plain(out)


def _seed_series(data, name, seed, m, keep):
    """``(series (n,), number of voxels or None)`` of one seed."""
    seed = np.asarray(seed)
    used = None
    if seed.ndim == 3:
        if seed.shape != m.shape:
            raise ValueError("seed %r: mask shape does not match data" % name)
        where = np.nonzero(seed.astype(bool) & m)
        if where[0].size == 0:
            raise ValueError("seed %r is outside the mask" % name)
        total, used = np.zeros(keep.size), 0
        for a in range(0, where[0].size, _CHUNK):
            block = np.array(data[tuple(w[a : a + _CHUNK] for w in where)], dtype=float)
            varying = _prepare(block, keep)[2]
            used += int(varying.sum())
            with np.errstate(invalid="ignore"):
                total += block[varying].sum(axis=0)
        if not used:
            raise ValueError("seed %r has no value: no voxel with a varying series" % name)
        seed = total / used
    elif seed.shape != keep.shape:
        raise ValueError("seed %r: a series must have one value per volume" % name)
    return np.asarray(seed, dtype=float), used


def seed_maps(data, seeds, mask=None, keep=None, dof_used=0) -> SeedMaps:
    """Maps of r, Fisher z and n_eff for several seeds at once.

    ``seeds`` is a mapping name -> seed, or a sequence ("seed 1", ...). A seed is a series (n,)
    or a 3D voxel mask, of which the voxels inside ``mask`` with a varying series are averaged. A
    seed series has no position, so only a voxel mask can be outside ``mask``.
    """
    data = np.asarray(data)
    m = _mask3(data, mask)
    keep = _keep(keep, data.shape[3])
    dof_used = _dof_used(dof_used)
    if not hasattr(seeds, "items"):
        seeds = {"seed %d" % (i + 1): s for i, s in enumerate(seeds)}
    if not seeds:
        raise ValueError("no seed given")
    names = list(seeds)
    series, seed_voxels = zip(*(_seed_series(data, n, seeds[n], m, keep) for n in names))
    y, _finite, valid = _prepare(np.stack(series), keep)
    for name, ok in zip(names, valid):
        if not ok:
            raise ValueError("seed %r has no value: constant or not finite" % name)
    lags = _Lags(keep)
    rho_seed = lags.rho(y)
    unit = y / np.sqrt((y**2).sum(axis=1))[:, None]
    shape = (len(names),) + m.shape
    r, z, n_eff = (np.full(shape, np.nan) for _ in range(3))
    where = np.nonzero(m)
    for a in range(0, where[0].size, _SEED_CHUNK):
        index = tuple(w[a : a + _SEED_CHUNK] for w in where)
        voxels, _finite, varying = _prepare(data[index], keep)
        if not varying.any():
            continue
        voxels = voxels[varying]
        index = tuple(w[varying] for w in index)
        dof = lags.n_eff_rows(rho_seed, voxels, dof_used)
        voxels /= np.sqrt(np.einsum("ij,ij->i", voxels, voxels))[:, None]
        corr = np.clip(voxels @ unit.T, -1.0, 1.0)
        for s in range(len(names)):
            at = (s,) + index
            r[at] = corr[:, s]
            z[at] = _fisher(corr[:, s])
            n_eff[at] = dof[:, s]
    info = {"kind": "seed_maps", "method": "Pearson correlation with the seed series, Fisher z",
            "volumes": keep.size, "volumes_kept": int(keep.sum()), "dof_used": dof_used,
            "seed_voxels": list(seed_voxels), "mask_voxels": int(where[0].size),
            "literature": {"seed": _BISWAL_1995, "z": _FISHER_1915, "n_eff": _BARTLETT_1946}}
    return SeedMaps(names=names, r=r, z=z, n_eff=n_eff, info=info)


# --- left and right ---------------------------------------------------------------------------

_SIDES = (
    re.compile(r"_(l|r)$", re.IGNORECASE),
    re.compile(r"^(l|r)_", re.IGNORECASE),
    re.compile(r"(?<![a-z])(left|right)(?![a-z])", re.IGNORECASE),
    # after the forms above, so that a name they read keeps its reading
    re.compile(r"[-. ](l|r)$", re.IGNORECASE),
    re.compile(r"^(l|r)-", re.IGNORECASE),
)


def _side(name: str):
    """``("l" | "r", key without the side)``, or None."""
    for pattern in _SIDES:
        match = pattern.search(name)
        if match:
            rest = name[: match.start()] + " " + name[match.end() :]
            return match.group(1)[0].lower(), " ".join(re.split(r"[\s_.\-]+", rest.lower())).strip()
    return None


@dataclass
class Homotopic:
    pairs: list  # dicts with name, left, right, r, z, n_eff
    unpaired: list  # names without a partner

    def record(self) -> dict:
        return _plain({"kind": "homotopic", "method": "connectivity of left and right region of "
                       "the same name", "literature": _ZUO_2010, "pairs": self.pairs,
                       "unpaired": self.unpaired})


def homotopic(result: Connectivity, pairs=None) -> Homotopic:
    """r, z and n_eff of left and right region of the same name.

    The side is read from a suffix _L/_R (also with "-", "." or a space), a prefix L_/R_ or
    L-/R-, or the word left/right, in any case.
    ``pairs`` (sequence of (left name, right name)) replaces that reading.
    """
    index = {n: i for i, n in enumerate(result.names)}
    found = []
    if pairs is None:
        sides: dict = {}
        for name in result.names:
            side = _side(name)
            if side:
                sides.setdefault(side[1], {"l": [], "r": []})[side[0]].append(name)
        for key, both in sides.items():
            if len(both["l"]) == 1 and len(both["r"]) == 1:  # more than one is ambiguous
                found.append((key, both["l"][0], both["r"][0]))
    else:
        for left, right in pairs:
            missing = [n for n in (left, right) if n not in index]
            if missing or left == right:
                raise ValueError("pair (%r, %r) does not name two regions" % (left, right))
            side = _side(left)
            found.append((side[1] if side else "%s / %s" % (left, right), left, right))
    out, paired = [], set()
    for key, left, right in found:
        i, j = index[left], index[right]
        paired.update((left, right))
        out.append({"name": key, "left": left, "right": right, "r": float(result.r[i, j]),
                    "z": float(result.z[i, j]), "n_eff": float(result.n_eff[i, j])})
    return Homotopic(pairs=out, unpaired=[n for n in result.names if n not in paired])


# --- several scans ----------------------------------------------------------------------------

def join_scans(results) -> Connectivity:
    """Average the Fisher z of several scans with weights n_eff - 3, per pair.

    ``results`` is a mapping scan name -> :class:`Connectivity`, or a sequence ("scan 1", ...).
    A scan counts for a pair when its n_eff is 4 or more. Regions are matched by name; a region a
    scan does not list counts as NaN for that scan. ``se`` is 1 / sqrt(sum of weights), which
    holds no variation between scans; ``n_eff`` is that sum plus 3.
    """
    if not hasattr(results, "items"):
        results = {"scan %d" % (i + 1): res for i, res in enumerate(results)}
    if not results:
        raise ValueError("no scan given")
    if len({res.info["kind"] for res in results.values()}) > 1:
        raise ValueError("scans mix different kinds of connectivity")
    names: list = []
    for scan, res in results.items():
        if len(set(res.names)) != len(res.names):
            raise ValueError("%s repeats a region name" % scan)
        names += [n for n in res.names if n not in names]
    size = len(names)
    off = ~np.eye(size, dtype=bool)
    total, weights = np.zeros((size, size)), np.zeros((size, size))
    count = np.zeros((size, size), dtype=int)
    present = np.zeros(size, dtype=bool)
    used, left_out, minutes = [], [], []
    for scan, res in results.items():
        at = [names.index(n) for n in res.names]
        z, n_eff = (np.full((size, size), np.nan) for _ in range(2))
        z[np.ix_(at, at)] = res.z
        n_eff[np.ix_(at, at)] = res.n_eff
        present |= np.isfinite(np.diag(z))
        with np.errstate(invalid="ignore"):
            ok = off & np.isfinite(z) & (n_eff >= 4)
        tr = res.info.get("tr")
        entry = {"scan": scan, "volumes_kept": res.info["volumes_kept"],
                 "minutes": None if tr is None else res.info["volumes_kept"] * tr / 60.0}
        if not ok.any():
            values = (off & np.isfinite(z)).any()
            entry["reason"] = "n_eff below 4 in every pair" if values else "no pair with a value"
            left_out.append(entry)
            continue
        weight = np.where(ok, n_eff - 3.0, 0.0)
        total += weight * np.where(ok, z, 0.0)
        weights += weight
        count += ok
        entry["pairs_left_out_n_eff_below_4"] = int(np.triu(off & np.isfinite(z) & ~ok).sum())
        entry["pairs_left_out_no_value"] = int(np.triu(off & ~np.isfinite(z)).sum())
        entry["regions_not_listed"] = [n for n in names if n not in res.names]
        used.append(entry)
        minutes.append(entry["minutes"])
    have = count > 0
    z = np.where(have, total / np.where(have, weights, 1.0), np.nan)
    r = np.tanh(z)
    n_eff = np.where(have, weights + 3.0, np.nan)
    diag = np.nonzero(present)[0]
    z[diag, diag] = 0.0
    r[diag, diag] = 1.0
    se, p = _uncertainty(z, n_eff)
    np.fill_diagonal(se, np.nan)
    shrunk = any(res.info.get("shrinkage", "none") != "none" for res in results.values())
    np.fill_diagonal(p, np.nan)
    if shrunk:
        p[:] = np.nan
    info = {"kind": "join_scans", "of": next(iter(results.values())).info["kind"],
            "method": "Fisher z averaged with weights n_eff - 3 over scans with n_eff of 4 or "
                      "more, per pair",
            "literature": {"z": _FISHER_1915, "weights": _UNCHECKED},
            "shrinkage": "ledoit-wolf" if shrunk else "none",
            "scans": used, "left_out_scans": left_out, "scans_used": len(used),
            "scans_per_pair": count, "volumes_kept": sum(e["volumes_kept"] for e in used),
            "minutes": None if not minutes or None in minutes else sum(minutes),
            "tr": None,
            "regions_without_values": [n for n, v in zip(names, present) if not v]}
    return Connectivity(names=names, r=r, z=z, n_eff=n_eff, se=se, p=p, info=info)


# --- spectra ----------------------------------------------------------------------------------

@dataclass
class Spectra:
    """``power`` is (frequencies, regions) in (unit of the series)^2 / Hz."""

    names: list
    freqs: np.ndarray
    power: np.ndarray
    tr: float
    interpolated_share: float
    unit = "(unit of the series)^2 / Hz"

    def record(self) -> dict:
        return _plain({
            "kind": "spectra", "method": "one-sided periodogram of the series without its mean; "
            "left-out volumes linearly interpolated (nearest kept value at the ends)",
            "literature": _SCHUSTER_1898, "names": self.names, "unit": self.unit, "tr": self.tr,
            "interpolated_share": self.interpolated_share, "freqs": self.freqs,
            "power": self.power,
        })


def spectra(series, tr: float, keep=None) -> Spectra:
    """One-sided periodogram per region; the sum of power times the bin width is the variance.

    ``series`` is (n,), (n, regions) or a :class:`RegionSeries`. The variance is that (ddof 0) of
    the series after interpolation. A series that is not finite in a kept volume is NaN.
    """
    values, names, keep = _series_input(series, keep)
    if not tr > 0:
        raise ValueError("tr must be above 0")
    n = values.shape[0]
    filled, ok = fill_left_out(values, keep)
    power = np.abs(np.fft.rfft(filled - filled.mean(axis=0), axis=0)) ** 2 * (tr / n)
    power[1 : (n + 1) // 2] *= 2.0  # both signs; 0 Hz and the Nyquist bin occur once
    power[:, ~ok] = np.nan
    return Spectra(names=names, freqs=np.fft.rfftfreq(n, d=tr), power=power, tr=float(tr),
                   interpolated_share=float((~keep).sum()) / n)
