"""Items of the quality check for resting state (design 5.9)."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from . import levels
from .common import Item, _curve, _kept, _pearson


def link_to_motion(series, fd, keep=None, limit: float = 0.25) -> Item:
    """Pearson r of the mean cleaned series of the connected-pair regions with FD.

    ``series`` is (volumes, regions) for the regions of the connected pair, or None when the
    atlas does not have them. The kept volumes from volume 1 are used.
    """
    item = Item("link_to_motion", "Link to motion", unit="Pearson r", limit=limit,
                limit_origin="RAB (mouse): abs(r) below it; the step to a level is own choice",
                sources=["RAB", "own"],
                notes=["FD only: the single motion parameters are not compared with this series"])
    if series is None:
        item.reason = "not computed: the regions of the connected pair are missing"
        return item
    y = np.asarray(series, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        raise ValueError("series must be (volumes, regions)")
    if fd is None:
        item.reason = "not computed: there are no motion parameters"
        return item
    n = y.shape[0]
    fd = _curve(fd, "fd", n)
    use = _kept(keep, n).copy()
    use[:1] = False
    if not y.shape[1] or not np.isfinite(y[use]).all():
        item.reason = "not computed: a region of the connected pair is missing or has no series"
        return item
    r = _pearson(y[use].mean(axis=1), fd[use])
    if not np.isfinite(r):
        item.reason = "not computed: FD or the region series is constant"
        return item
    item.value = r
    item.level = levels.NONE if abs(r) < limit else levels.MEDIUM  # level: source own
    return item


def with_without_gsr(without: Mapping[str, Any], with_gsr: Mapping[str, Any]) -> Item:
    """Two given results side by side: name -> number, without and with global signal
    regression. Shown only."""
    names = list(without) + [name for name in with_gsr if name not in without]
    rows = []
    for name in names:
        a, b = without.get(name), with_gsr.get(name)
        a = float("nan") if a is None else float(a)
        b = float("nan") if b is None else float(b)
        rows.append({"name": str(name), "without_gsr": a, "with_gsr": b, "difference": b - a})
    item = Item("global_signal_regression", "With and without global signal regression",
                rows or None, "as in the given results", notes=["shown only"], sources=["own"])
    if not rows:
        item.reason = "not computed: no results were given"
    return item
