"""Graph measures and modules of one subject's region connectivity (numpy only).

The input is the correlation between regions (:class:`brkraw_fmri.rest.Connectivity` or a square
array of r). Pairs become binary, undirected edges; negative r and pairs without a value are left
out and counted. A region without a value is left out and named; it is NaN (label 0) in every
result. All quantities are dimensionless (path length in edges) and are comparable only for the
same regions and the same cut rule. No value here is graded or called significant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _tick
from .rest import _UNCHECKED, _plain

__all__ = [
    "Edges", "Measures", "Modules", "DensityTable",
    "binarize", "measures", "modules", "over_densities",
]

NOT_COMPUTED = "not computed"
NO_EDGE = "no edge"
_TIE = 1e-12  # r this close to the cut counts as tied with it
_LITERATURE = {"measures": _UNCHECKED, "modules": _UNCHECKED}


@dataclass
class Edges:
    """Binary undirected edges: ``adjacency`` is (regions, regions) bool."""

    names: list
    adjacency: np.ndarray
    valid: np.ndarray  # regions that have a value
    info: dict  # cut rule, density reached, counts

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="edges", names=self.names,
            edges=[[self.names[i], self.names[j]]
                   for i, j in zip(*np.nonzero(np.triu(self.adjacency, 1)))])
        return _plain(out)


@dataclass
class Measures:
    """Degree and clustering per region (NaN without a value) and the mean path length."""

    names: list
    degree: np.ndarray
    clustering: np.ndarray  # NaN for a degree below 2
    path_length: float  # mean over connected pairs, in edges
    unconnected_share: float  # pairs without a path, of all pairs of regions with a value
    status: str  # "ok" or "not computed"
    reason: Optional[str]
    info: dict

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="graph_measures", status=self.status, reason=self.reason, names=self.names,
            degree=self.degree, clustering=self.clustering, path_length=self.path_length,
            unconnected_share=self.unconnected_share, literature=_LITERATURE["measures"])
        return _plain(out)


@dataclass
class Modules:
    """Best Louvain partition of the runs."""

    names: list
    labels: np.ndarray  # 1 is the largest module; 0 for a region without a value
    q: float
    together: np.ndarray  # (regions, regions) share of the runs with both in one module
    n_modules: int
    seed: int
    runs: int
    status: str
    reason: Optional[str]
    info: dict

    def record(self) -> dict:
        out = dict(self.info)
        out.update(
            kind="modules", status=self.status, reason=self.reason,
            method="Louvain maximization of modularity Q, best of the runs",
            names=self.names, labels=self.labels, q=self.q, together=self.together,
            modules=self.n_modules, seed=self.seed, runs=self.runs,
            literature=_LITERATURE["modules"])
        return _plain(out)


@dataclass
class DensityTable:
    """One row per density; ``degree`` and ``clustering`` are (densities, regions)."""

    names: list
    rows: list  # one dict per density
    degree: np.ndarray
    clustering: np.ndarray
    seed: int
    runs: int

    def record(self) -> dict:
        return _plain({
            "kind": "graph_over_densities", "names": self.names, "rows": self.rows,
            "degree": self.degree, "clustering": self.clustering, "seed": self.seed,
            "runs": self.runs, "literature": _LITERATURE,
        })


def _correlations(result):
    """``(r, names)`` of a :class:`~brkraw_fmri.rest.Connectivity` or a square array."""
    names = getattr(result, "names", None)
    r = np.asarray(getattr(result, "r", result), dtype=float)
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError("r must be (regions, regions)")
    if not np.allclose(r, r.T, rtol=0.0, atol=1e-8, equal_nan=True):
        raise ValueError("r must be symmetric")
    if names is None:
        names = ["region %d" % (i + 1) for i in range(r.shape[0])]
    return r, list(names)


def binarize(result, density: Optional[float] = None,
             threshold: Optional[float] = None) -> Edges:
    """Edges from the region correlations; give exactly one of ``density`` or ``threshold``.

    ``density`` is the share (0 to 1) of all valid pairs (pairs with a value, negative ones
    included) that is kept, the strongest first; negative r is never kept. ``threshold`` keeps
    the pairs with r at or above it (0 to 1). Pairs tied at the cut are kept together, so the
    density reached (in ``info``) can differ from the one asked for.
    """
    if (density is None) == (threshold is None):
        raise ValueError("give exactly one of density or threshold")
    value = density if threshold is None else threshold
    if not 0.0 <= value <= 1.0:
        raise ValueError("density and threshold must be from 0 to 1")
    r, names = _correlations(result)
    n = r.shape[0]
    off = np.isfinite(r) & ~np.eye(n, dtype=bool)
    valid = off.any(axis=1)
    rows, cols = np.triu_indices(n, 1)
    values = r[rows, cols]
    has = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        eligible = has & (values >= 0)
    n_valid = int(has.sum())
    cut = None
    if threshold is not None:
        cut = float(threshold)
    else:
        target = min(int(math.floor(density * n_valid + 0.5)), int(eligible.sum()))
        if target:
            cut = float(np.sort(values[eligible])[-target])
    keep = np.zeros(values.size, dtype=bool)
    if cut is not None:
        keep[eligible] = values[eligible] >= cut - _TIE
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[rows[keep], cols[keep]] = True
    adjacency |= adjacency.T
    n_edges = int(keep.sum())
    info = {
        "rule": "density" if threshold is None else "threshold",
        "density_asked": None if density is None else float(density),
        "threshold_asked": None if threshold is None else float(threshold),
        "cut_r": cut,
        "density_reached": n_edges / n_valid if n_valid else None,
        "edges": n_edges,
        "valid_pairs": n_valid,
        "negative_pairs_left_out": int((has & ~eligible).sum()),
        "pairs_without_value": int((~has).sum()),
        "regions_without_values": [name for name, v in zip(names, valid) if not v],
    }
    return Edges(names=names, adjacency=adjacency, valid=valid, info=info)


def _distances(a: np.ndarray) -> np.ndarray:
    """Shortest number of edges between all nodes (breadth first); 0 where there is no path."""
    a = a.astype(np.float32)
    n = a.shape[0]
    reached = np.eye(n, dtype=bool)
    front = reached.astype(np.float32)
    out = np.zeros((n, n), dtype=int)
    step = 0
    while True:
        step += 1
        new = (front @ a > 0) & ~reached
        if not new.any():
            return out
        out[new] = step
        reached |= new
        front = new.astype(np.float32)


def measures(edges: Edges) -> Measures:
    """Degree, clustering 2 e / (k (k - 1)) and mean shortest path length of ``edges``."""
    n = len(edges.names)
    used = np.flatnonzero(edges.valid)
    degree, clustering = np.full(n, np.nan), np.full(n, np.nan)
    a = edges.adjacency[np.ix_(used, used)].astype(float)
    if not a.any():
        return Measures(edges.names, degree, clustering, math.nan, math.nan, NOT_COMPUTED,
                        NO_EDGE, dict(edges.info))
    k = a.sum(axis=1)
    closed = np.einsum("ij,ij->i", a @ a, a)  # 2 e: every edge among the neighbors, twice
    degree[used] = k
    with np.errstate(invalid="ignore", divide="ignore"):
        clustering[used] = np.where(k >= 2, closed / (k * (k - 1)), np.nan)
    d = _distances(a)[np.triu_indices(used.size, 1)]
    connected = d > 0
    return Measures(edges.names, degree, clustering, float(d[connected].mean()),
                    float(1.0 - connected.mean()), "ok", None, dict(edges.info))


def _local_moves(w: np.ndarray, rng) -> np.ndarray:
    """Move nodes of the weighted graph ``w`` one by one while modularity rises."""
    n = w.shape[0]
    k = w.sum(axis=1)
    total = k.sum()
    community = np.arange(n)
    weight = k.copy()  # summed degree of each community
    moved = True
    while moved:
        moved = False
        for i in rng.permutation(n):
            old = community[i]
            links = np.bincount(community, weights=w[i], minlength=n)
            links[old] -= w[i, i]
            weight[old] -= k[i]
            gain = links - k[i] * weight / total
            candidates = np.where(links > 0, gain, -np.inf)
            best = int(candidates.argmax())
            if candidates[best] > gain[old] + 1e-9 / total:
                community[i] = best
                moved = True
            weight[community[i]] += k[i]
    return community


def _louvain(a: np.ndarray, rng) -> np.ndarray:
    """One Louvain run: a module number per node of the adjacency ``a``."""
    labels = np.arange(a.shape[0])
    w = a
    while True:
        community = _local_moves(w, rng)
        found, compact = np.unique(community, return_inverse=True)
        if found.size == w.shape[0]:
            return labels
        labels = compact[labels]
        member = np.zeros((w.shape[0], found.size))
        member[np.arange(w.shape[0]), compact] = 1.0
        w = member.T @ w @ member


def _modularity(a: np.ndarray, labels: np.ndarray) -> float:
    member = np.zeros((a.shape[0], int(labels.max()) + 1))
    member[np.arange(a.shape[0]), labels] = 1.0
    between = member.T @ a @ member
    total = a.sum()
    return float(np.trace(between) / total - ((between.sum(axis=1) / total) ** 2).sum())


def _by_size(labels: np.ndarray) -> np.ndarray:
    """Labels 1, 2, ... by falling module size; equal sizes by their first node."""
    found, first, compact, size = np.unique(
        labels, return_index=True, return_inverse=True, return_counts=True)
    rank = np.empty(found.size, dtype=int)
    rank[np.lexsort((first, -size))] = np.arange(1, found.size + 1)
    return rank[compact]


def modules(edges: Edges, seed: int = 0, runs: int = 20, progress=None,
            cancel=None) -> Modules:
    """Louvain maximization of modularity Q; the best of ``runs`` runs (the first of equals).

    The same ``edges``, ``seed`` and ``runs`` give the same answer. A region without an edge is a
    module of its own.
    """
    if int(runs) != runs or runs < 1:
        raise ValueError("runs must be a whole number of 1 or more")
    if seed is None or int(seed) != seed or seed < 0:
        raise ValueError("seed must be a whole number of 0 or more")
    seed, runs = int(seed), int(runs)
    n = len(edges.names)
    used = np.flatnonzero(edges.valid)
    labels = np.zeros(n, dtype=int)
    together = np.full((n, n), np.nan)
    a = edges.adjacency[np.ix_(used, used)].astype(float)
    if not a.any():
        return Modules(edges.names, labels, math.nan, together, 0, seed, runs, NOT_COMPUTED,
                       NO_EDGE, dict(edges.info))
    rng = np.random.default_rng(seed)
    count = np.zeros((used.size, used.size))
    best_q, best = -math.inf, None
    for run in range(runs):
        _tick(progress, cancel, "modules", run / runs)
        found = _louvain(a, rng)
        count += found[:, None] == found[None, :]
        q = _modularity(a, found)
        if q > best_q + 1e-12:
            best_q, best = q, found
    _tick(progress, cancel, "modules", 1.0)
    labels[used] = _by_size(best)
    together[np.ix_(used, used)] = count / runs
    return Modules(edges.names, labels, best_q, together, int(labels.max()), seed, runs, "ok",
                   None, dict(edges.info))


def _mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else math.nan


def over_densities(result, densities, seed: int = 0, runs: int = 20, progress=None,
                   cancel=None) -> DensityTable:
    """The measures of :func:`measures` and Q for each density, since one cut is arbitrary."""
    densities = [float(d) for d in densities]
    if not densities:
        raise ValueError("give at least one density")
    _r, names = _correlations(result)
    degree = np.full((len(densities), len(names)), np.nan)
    clustering = degree.copy()
    rows = []
    for i, density in enumerate(densities):
        _tick(progress, cancel, "graph measures", i / len(densities))
        edges = binarize(result, density=density)
        found = measures(edges)
        part = modules(edges, seed=seed, runs=runs, cancel=cancel)
        degree[i], clustering[i] = found.degree, found.clustering
        row = dict(edges.info)
        del row["rule"], row["threshold_asked"], row["regions_without_values"]
        row.update(
            status=found.status, reason=found.reason, mean_degree=_mean(found.degree),
            mean_clustering=_mean(found.clustering),
            regions_with_clustering=int(np.isfinite(found.clustering).sum()),
            path_length=found.path_length, unconnected_share=found.unconnected_share,
            q=part.q, modules=part.n_modules)
        rows.append(row)
    _tick(progress, cancel, "graph measures", 1.0)
    return DensityTable(names, rows, degree, clustering, int(seed), int(runs))
