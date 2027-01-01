"""Items of the quality check that both modes have (design 5.9).

4D data are (x, y, z, n) and are never changed. Masks are 3D; M is the set of voxels of the
brain mask. Motion parameters are (n, 6): tx, ty, tz (mm), rx, ry, rz (rad). Motion transforms
are (n, 4, 4) rigid matrices in mm (see :func:`voxel_displacement`). Voxel series are
read in blocks of :data:`CHUNK` voxels. ``progress`` (label, fraction) and ``cancel`` (an
event) mean what they mean in the other modules of brkraw_fmri, but a set ``cancel`` raises
:class:`Cancelled` of this package, which the caller catches.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import levels

#: Voxels read at once.
CHUNK = 4096
MIN_KEPT = 10
#: Percent of the variance by which DVARS marks a volume at the least (AN18).
DVARS_EXCESS = 5.0
_TINY = 1e-12  # a spread this small, relative to the values, is rounding and counts as 0

#: Author, year and DOI come from the findings of the site; the rest is "to be checked".
SOURCES = {
    "T24": "Taylor et al. 2024, doi:10.1162/imag_a_00246",
    "R23": "Reynolds, Taylor, Glen 2023, doi:10.3389/fnins.2022.1073800",
    "ED": "Taylor et al. 2023, doi:10.3389/fnins.2023.1205928",
    "TV": "Teves et al. 2023, doi:10.3389/fnins.2023.1100544",
    "HL": "Taylor et al. 2023, doi:10.1016/j.neuroimage.2023.120138",
    "GF": "Taylor et al. 2026, doi:10.1038/s41592-026-03206-7",
    "RAB": "Desrosiers-Gregoire et al. 2024, doi:10.1038/s41467-024-50826-8",
    "AN18": "Afyouni and Nichols 2018, doi:10.1016/j.neuroimage.2017.12.098",
    "Birn2023": "Birn 2023, doi:10.3389/fnimg.2023.1072927",
    "Di2023": "Di and Biswal 2023, doi:10.3389/fnimg.2022.1070151",
    "FD_Power2012": "Power et al. 2012, doi:10.1016/j.neuroimage.2011.10.018",
    "tSNR_Murphy2007": "Murphy, Bodurka, Bandettini 2007, doi:10.1016/j.neuroimage.2006.09.032",
    "GCOR_Saad2013": "Saad et al. 2013, doi:10.1089/brain.2013.0156",
    "AFNI_3dToutcount": "AFNI 3dToutcount, from memory of its documentation: to be checked",
    "own": "own choice",
}


class Cancelled(RuntimeError):
    """Raised by the calculations of the quality check when their ``cancel`` event is set."""


def _tick(progress, cancel, label, fraction):
    """Raise Cancelled when ``cancel`` is set, then report progress."""
    if cancel is not None and cancel.is_set():
        raise Cancelled(label)
    if progress is not None:
        progress(label, float(min(max(fraction, 0.0), 1.0)))


def _plain(value: Any) -> Any:
    """``value`` as plain JSON types: NaN and infinity become None, a map (3 or more axes)
    becomes its shape and a summary."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.ndim < 3:
            return _plain(value.tolist())
        finite = value[np.isfinite(value)]
        summary = {"shape": list(value.shape), "dtype": str(value.dtype), "finite": int(finite.size)}
        for name, func in (("min", np.min), ("median", np.median), ("mean", np.mean),
                           ("max", np.max)):
            summary[name] = _plain(func(finite)) if finite.size else None
        return summary
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


@dataclass
class Item:
    """One number, table, curve or map of the quality check.

    ``level`` is one of :data:`levels.LEVELS` or None (not graded). ``reason`` says why a value
    (or a part of it) was not computed or why a level was given.
    """

    key: str
    title: str
    value: Any = None
    unit: str = ""
    level: Optional[str] = None
    limit: Any = None
    limit_origin: str = ""
    reason: str = ""
    notes: list = field(default_factory=list)
    sources: list = field(default_factory=list)

    def record(self) -> dict:
        return _plain({
            "key": self.key, "title": self.title, "value": self.value, "unit": self.unit,
            "level": self.level, "shown": levels.shown(self.level), "limit": self.limit,
            "limit_origin": self.limit_origin, "reason": self.reason, "notes": self.notes,
            "sources": self.sources,
        })


# --- shared pieces ----------------------------------------------------------------------------

def _series_and_mask(data, mask):
    """4D array and boolean brain mask; a mask that is empty or of another grid is refused."""
    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, volumes)")
    return data, _brain(data.shape, mask)


def _brain(shape, mask):
    """Boolean brain mask for data of ``shape``."""
    mask = np.asarray(mask).astype(bool)
    if mask.shape != shape[:3]:
        raise ValueError("the mask and the data are on different grids")
    if not mask.any():
        raise ValueError("the brain mask is empty: there is no voxel to check")
    return mask


def _blocks(data, where, label, progress, cancel, start=0.0, stop=1.0):
    """Yield (voxel indices, series as float64 (voxels, n)) block by block."""
    total = where[0].size
    for a in range(0, total, CHUNK):
        _tick(progress, cancel, label, start + (stop - start) * a / total)
        at = tuple(w[a:a + CHUNK] for w in where)
        yield at, np.array(data[at], dtype=np.float64)
    _tick(progress, cancel, label, stop)


def _detrend(y, t=None):
    """Residual of a line fitted to each row of ``y`` at the times ``t`` (None: 0, 1, ...)."""
    t = np.arange(y.shape[1], dtype=float) if t is None else np.array(t, dtype=float)
    t -= t.mean()
    r = y - y.mean(axis=1, keepdims=True)
    r -= np.outer(r @ t / (t @ t), t)
    return r


def _pearson(x, y) -> float:
    """Pearson r; NaN when a series is constant, shorter than 2 or not finite."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    for v in (x, y):
        if np.ptp(v) <= _TINY * np.abs(v).max():
            return float("nan")
    a, b = x - x.mean(), y - y.mean()
    return float(np.clip(a @ b / math.sqrt((a @ a) * (b @ b)), -1.0, 1.0))


def _kept(keep, n: int) -> np.ndarray:
    """Boolean array of the kept frames (all when ``keep`` is None)."""
    if keep is None:
        return np.ones(n, dtype=bool)
    keep = np.asarray(keep)
    if keep.dtype != bool or keep.shape != (n,):
        raise ValueError("keep must be a boolean array with one entry per volume (%d)" % n)
    return keep


def _curve(x, name: str, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.shape != (n,):
        raise ValueError("%s must have one value per volume (%d)" % (name, n))
    return x


# --- protocol against header and data ---------------------------------------------------------

_FIELDS = ("tr", "volumes", "matrix", "voxel_size", "slices")


def _differs(name, expected, found, tr_limit) -> bool:
    e = np.atleast_1d(np.asarray(expected, dtype=float))
    f = np.atleast_1d(np.asarray(found, dtype=float))
    if e.shape != f.shape or not np.isfinite(f).all():
        return True
    if name == "tr":
        return bool(np.any(np.abs(f - e) > tr_limit * np.abs(e) * (1 + 1e-9)))
    if name == "voxel_size":  # "any difference", beyond what a float32 affine can hold
        return bool(np.any(np.abs(f - e) > 1e-6 * np.abs(e)))
    return bool(np.any(f != e))


def protocol_check(header: Mapping[str, Any], protocol: Mapping[str, Any], shape: Sequence[int],
                   affine, tr_limit: float = 0.01) -> Item:
    """Header and data against the protocol, TR first.

    ``header`` and ``protocol`` may hold ``tr`` (s), ``volumes``, ``matrix`` (two in-plane
    sizes), ``voxel_size`` (three, mm) and ``slices``; ``header`` also ``scan_time`` (s).
    ``shape`` is the shape of the data array, ``affine`` its affine. Each value is optional.
    ``tr_limit`` is the relative TR difference that is still accepted.
    """
    if len(shape) != 4:
        raise ValueError("shape must be the 4D shape of the data")
    affine = np.asarray(affine, dtype=float)
    data = {"matrix": [int(shape[0]), int(shape[1])], "slices": int(shape[2]),
            "volumes": int(shape[3]),
            "voxel_size": np.linalg.norm(affine[:3, :3], axis=0).tolist()}
    rows, notes, given = [], [], 0

    def compare(name, source, expected, found):
        rows.append({"field": name, "from": source, "expected": expected, "found": found,
                     "flagged": _differs(name, expected, found, tr_limit)})

    for name in _FIELDS:
        expected = protocol.get(name)
        if expected is None:
            notes.append("%s: no protocol value, cannot check" % name)
            continue
        given += 1
        if header.get(name) is not None:
            compare(name, "header", expected, header[name])
        else:
            notes.append("%s: not in the header, header cannot be checked" % name)
        if name in data:
            compare(name, "data", expected, data[name])
    scan_time, tr = header.get("scan_time"), header.get("tr")
    if scan_time is not None and tr is not None and scan_time > 0:
        found = data["volumes"] * float(tr)
        rows.append({"field": "scan_time", "from": "volumes x TR", "expected": float(scan_time),
                     "found": found,
                     "flagged": abs(found - scan_time) > 0.01 * scan_time * (1 + 1e-9)})
    else:
        notes.append("scan time or TR missing: volumes x TR cannot be checked")
    flagged = [r for r in rows if r["flagged"]]
    reason = ""
    if flagged:
        level = levels.MEDIUM
        reason = "differs from the protocol or the scan time: " + ", ".join(
            "%s (%s)" % (r["field"], r["from"]) for r in flagged)
    elif any(r["field"] != "scan_time" for r in rows):
        level = levels.NONE
    else:
        level = None
    if not any(r["field"] != "scan_time" for r in rows):
        why = ("no protocol value was given" if not given
               else "neither header nor data holds what the protocol gives")
        reason = (reason + "; " if reason else "") + "cannot check: " + why
    return Item("protocol", "Data and header against protocol", rows or None, "", level,
                {"tr": "%g percent" % (100 * tr_limit), "others": "any difference"},
                "TV; scan time rule of design 3.2; the level of a difference is own choice",
                reason, notes, ["TV", "own"])  # level: source own


# --- raw views and saturation -----------------------------------------------------------------

def raw_views(data, mask, bits: Optional[int] = None, progress=None, cancel=None) -> list:
    """Temporal mean, min and max of the full field of view, and the saturation share of M.

    Every volume of ``data`` counts: give the series without the volumes left out at the start.
    ``bits=12`` says that the scanner stored 12 bits: the maximum is then 4095, and a voxel of
    M that reaches it is graded severe. Otherwise the maximum is that of the stored type.
    """
    data, mask = _series_and_mask(data, mask)
    if bits not in (None, 12):
        raise ValueError("bits must be 12 or None")
    mean = np.empty(data.shape[:3])
    low = np.empty(data.shape[:3], dtype=data.dtype)
    high = np.empty(data.shape[:3], dtype=data.dtype)
    for k in range(data.shape[2]):
        _tick(progress, cancel, "raw views", k / data.shape[2])
        block = data[:, :, k, :]
        mean[:, :, k] = block.mean(axis=2, dtype=np.float64)
        low[:, :, k] = block.min(axis=2)
        high[:, :, k] = block.max(axis=2)
    _tick(progress, cancel, "raw views", 1.0)
    items = [Item("temporal_%s" % name, "Temporal %s" % name, vol, "stored intensity",
                  sources=["T24"])
             for name, vol in (("mean", mean), ("min", low), ("max", high))]
    sat = Item("saturation", "Voxels at the maximum of the stored type", unit="percent of M",
               sources=["T24", "own"])  # level: source own
    if not np.issubdtype(data.dtype, np.integer):
        sat.reason = "not computed: the data are floating point numbers, which have no stored maximum"
    else:
        top = 4095 if bits == 12 else np.iinfo(data.dtype).max
        count = int(np.count_nonzero(high[mask] >= top))
        sat.value = 100.0 * count / int(mask.sum())
        sat.notes.append("%d voxels reach %d in at least one volume" % (count, top))
        if bits == 12:
            sat.limit, sat.limit_origin = 4095, (
                "T24: 12-bit data can saturate at 4095; the level for any such voxel is own "
                "choice")
            sat.level = levels.SEVERE if count else levels.NONE
    items.append(sat)
    return items


# --- alignment --------------------------------------------------------------------------------

def alignment(subject_mask, template_mask) -> Item:
    """Dice of the two masks and the share of the template mask covered (same grid)."""
    a = np.asarray(subject_mask).astype(bool)
    b = np.asarray(template_mask).astype(bool)
    if a.shape != b.shape:
        raise ValueError("the subject mask and the template mask are on different grids")
    if not a.any() or not b.any():
        raise ValueError("the %s mask is empty: alignment cannot be measured"
                         % ("subject" if not a.any() else "template"))
    both = int(np.count_nonzero(a & b))
    value = {"dice": 2.0 * both / (int(a.sum()) + int(b.sum())), "coverage": both / int(b.sum())}
    return Item("alignment", "Alignment: mask overlap", value, "0 to 1",
                notes=["judged by eye on the borders of one image on the other"],
                sources=["T24", "RAB"])


# --- motion -----------------------------------------------------------------------------------

_PARAMS = ("tx", "ty", "tz", "rx", "ry", "rz")


def voxel_displacement(transforms, affine, mask, progress=None, cancel=None) -> np.ndarray:
    """Mean displacement (mm) of the mask voxels from volume i - 1 to volume i; volume 0 is 0.

    ``transforms`` is (n, 4, 4), one rigid matrix in mm per volume. Matrix i maps a position of
    the reference space to the position of the same object point in volume i (the direction of
    ``brkraw_fmri.motion.rigid_matrix``). ``affine`` (4, 4) maps the voxel indices of ``mask``
    to the mm coordinates in which the matrices act. The value of volume i is the mean over all
    mask voxels of the Euclidean distance between the voxel's position under matrix i - 1 and
    under matrix i. Every mask voxel is used.
    """
    t = np.asarray(transforms, dtype=float)
    affine = np.asarray(affine, dtype=float)
    mask = np.asarray(mask).astype(bool)
    if t.ndim != 3 or t.shape[1:] != (4, 4) or not t.shape[0]:
        raise ValueError("transforms must be (volumes, 4, 4)")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("affine must be a finite 4 x 4 matrix")
    if mask.ndim != 3 or not mask.any():
        raise ValueError("the brain mask must be 3D and not empty")
    if not np.isfinite(t).all():
        raise ValueError("the transforms hold missing or infinite values")
    if not np.allclose(t[:, 3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("the last row of every transform must be 0 0 0 1")
    xyz = np.argwhere(mask) @ affine[:3, :3].T + affine[:3, 3]
    out = np.zeros(t.shape[0])
    for i in range(1, t.shape[0]):
        _tick(progress, cancel, "displacement", i / t.shape[0])
        step = t[i, :3] - t[i - 1, :3]
        d = xyz @ step[:, :3].T + step[:, 3]
        out[i] = np.sqrt(np.einsum("ij,ij->i", d, d)).mean()
    _tick(progress, cancel, "displacement", 1.0)
    return out


def _framewise_displacement(params, radius_mm: float = 5.0) -> np.ndarray:
    """Sum of Power (mm), after FD_Power2012; NaN for volume 0, which has no value."""
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("motion parameters must have 6 columns, one row per volume")
    if not radius_mm > 0:
        raise ValueError("the head radius must be above 0 mm")
    d = np.abs(np.diff(p, axis=0))
    d[:, 3:] *= radius_mm
    return np.concatenate([[np.nan], d.sum(axis=1)])


#: head radius (mm) of the sum of Power by species: the sphere with the volume of a brain
SPECIES_RADIUS_MM = {"mouse": 4.9,  # Allen CCF brain mask, 478 mm3
                     "rat": 8.3}  # brain mask of WHS, 2424 mm3
NO_RADIUS = "the head radius is not known: no brain mask and no species"


def head_radius(radius_mm=None, mask=None, affine=None, species=""):
    """(radius in mm, where it is from) of the head of the sum of Power; (None, "") when it is
    not known.

    In this order: ``radius_mm`` ("typed"), the sphere with the volume of the brain ``mask`` on
    the grid of ``affine`` ("brain mask"), the ``species`` ("species"). Give no mask of voxels
    that only have signal.
    """
    if radius_mm is not None:
        if not radius_mm > 0:
            raise ValueError("the head radius must be above 0 mm")
        return float(radius_mm), "typed"
    if mask is not None and affine is not None:
        voxel = abs(np.linalg.det(np.asarray(affine, dtype=float)[:3, :3]))
        volume = float(np.count_nonzero(mask) * voxel)
        if volume > 0:
            return float((3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)), "brain mask"
    known = SPECIES_RADIUS_MM.get(str(species).strip().lower())
    return (None, "") if known is None else (known, "species")


def motion(params, radius_mm=None, fd_limit: float = 0.05, dvars_marked=None,
           before: int = 1, after: int = 2, share_needed: float = 2.0 / 3.0,
           transforms=None, affine=None, mask=None, progress=None, cancel=None,
           brain_mask: bool = True, species: str = "", radius_from: str = "") -> list:
    """Six motion curves, two displacement curves and the share of volumes left (four items).

    ``motion_fd`` is :func:`voxel_displacement` of ``transforms`` (with ``affine`` and ``mask``)
    and ``motion_fd_power`` the sum of Power of ``params`` with the radius of
    :func:`head_radius` (``radius_mm``; ``mask`` only when ``brain_mask``; ``species``), shown
    without a limit; without a radius it has no value. ``radius_from`` names where a given
    ``radius_mm`` is from when it was not typed. A volume whose mean voxel displacement is at or
    above ``fd_limit`` is removed with
    ``before`` volumes before and ``after`` volumes after it. ``dvars_marked`` holds the volumes
    marked by :func:`dvars`; they are removed without neighbors. The value of ``motion_fd`` also
    holds ``left_out`` (boolean, one per volume: the removed volumes) and ``keep`` (its
    opposite, as the calculations take it). Without transforms the limit is
    not applied and no share is given. Removal is counted whether or not spikes are later taken
    out of the data.
    """
    curves = Item("motion_curves", "Motion parameters", unit="mm (t), rad (r)",
                  sources=["RAB"])
    fd_item = Item("motion_fd", "Framewise displacement: mean voxel displacement", unit="mm",
                   limit=fd_limit,
                   limit_origin="RAB (mouse data): marks volumes at or above it; this censoring "
                                "is off by default in the source",
                   sources=["RAB"])
    radius, source = head_radius(radius_mm, mask if brain_mask else None, affine, species)
    source = radius_from or source
    told = []
    if radius is not None:
        named = "species %s" % species.strip().lower() if source == "species" and species \
            else source
        told = ["head radius %.3g mm (%s)" % (radius, named)]
    power = Item("motion_fd_power", "Framewise displacement: sum of Power", unit="mm",
                 sources=["FD_Power2012", "own"],
                 notes=told + ["no limit: the limit of RAB belongs to the mean voxel displacement"])
    share = Item("motion_share_left", "Share of volumes left", unit="0 to 1", limit=share_needed,
                 limit_origin="RAB (mouse)", sources=["RAB"])

    n = None
    if params is None:
        curves.reason = power.reason = "not computed: there are no motion parameters"
    else:
        p = np.asarray(params, dtype=float)
        if p.ndim != 2 or p.shape[1] != 6:
            raise ValueError("motion parameters must have 6 columns, one row per volume")
        n = p.shape[0]
        if not np.isfinite(p).all():
            curves.reason = power.reason = (
                "not computed: the motion parameters hold missing or infinite values")
        else:
            curves.value = {name: p[:, i].copy() for i, name in enumerate(_PARAMS)}
            if n < 2:
                power.reason = "not computed: FD needs at least 2 volumes"
            elif radius is None:
                power.reason = "not computed: " + NO_RADIUS
            else:
                power.value = {"fd": _framewise_displacement(p, radius)}

    items = [curves, fd_item, power, share]
    reason = ""
    if transforms is None:
        reason = "not computed: there are no motion transforms"
    else:
        t = np.asarray(transforms, dtype=float)
        if affine is None or mask is None:
            raise ValueError("transforms need the affine and the brain mask")
        if n is not None and t.shape[:1] != (n,):
            raise ValueError("transforms and motion parameters must have the same length")
        if not np.isfinite(t).all():
            reason = "not computed: the motion transforms hold missing or infinite values"
        elif t.ndim == 3 and t.shape[0] < 2:
            reason = "not computed: FD needs at least 2 volumes"
    if reason:
        fd_item.reason = reason
        share.reason = reason + "; the limit of %g mm is not applied" % fd_limit
        return items
    fd = voxel_displacement(t, affine, mask, progress=progress, cancel=cancel)
    n = fd.size
    over = fd >= fd_limit * (1 - 1e-9)  # "at or above", whatever the rounding of the mean
    over[0] = False
    fd_item.value = {"fd": fd, "marked": np.flatnonzero(over).tolist()}
    removed = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(over):
        removed[max(i - before, 0):i + after + 1] = True
    if dvars_marked is None:
        share.notes.append("no DVARS marks given: only the displacement limit was counted")
    else:
        marked = np.asarray(dvars_marked, dtype=int)
        if marked.ndim != 1 or (marked.size and (marked.min() < 0 or marked.max() >= n)):
            raise ValueError("dvars_marked must hold volume numbers from 0 to %d" % (n - 1))
        removed[marked] = True
        share.notes.append("%d volumes marked by DVARS removed, without neighbors" % marked.size)
    left = int(n - removed.sum())
    fd_item.value.update(left_out=removed, keep=~removed)
    share.value = left / n
    share.notes.append("%d of %d volumes left; %d before and %d after a volume marked by "
                       "displacement removed" % (left, n, before, after))
    if share.value < share_needed - 1e-12:
        share.level = levels.SEVERE
        share.reason = "suggested: leave out (RABIES, mouse); the person confirms"
    else:
        share.level = levels.NONE
    return items


# --- DVARS ------------------------------------------------------------------------------------

def _flat(x) -> bool:
    """True when the values of ``x`` (all 0 or above) have no spread beyond rounding."""
    return bool(x.std() <= _TINY * x.max())


def dvars(data, mask, z_limit: float = 2.5, progress=None, cancel=None) -> Item:
    """DVARS and the volumes it marks; volume 0 has no value. No grade of its own.

    ``data`` is an array or a ``held.Held``, which is read volume by volume.

    ``raw`` is the root mean square over M of the difference to the volume before. A volume is
    marked when it changes more than the others in two ways: its z is ``z_limit`` or more
    (one-sided; mean and sd, ddof 0, of the kept volumes), and its excess over the median is more
    than :data:`DVARS_EXCESS` percent of the variance, ``100 * (D - median(D)) / (4 * A)`` with
    ``D = raw ** 2`` and ``A`` the mean over M of the variance over time of the kept volumes
    (AN18). Marked volumes are removed and this is repeated on the kept ones until nothing
    changes. ``z`` is that of the last pass, ``marked`` are the removed volumes; no neighbor is
    marked. ``dvars`` is ``raw`` over its median, for display. Voxels of M with a missing or
    infinite value are left out and counted.
    """
    # a Held exists only when its module is loaded: this package imports no other part of the program
    files = sys.modules.get("brkraw_fmri.held")
    held = files is not None and isinstance(data, files.Held)
    if held:
        mask = _brain(data.shape, mask)
    else:
        data, mask = _series_and_mask(data, mask)
    if not z_limit > 1:
        raise ValueError("z_limit must be above 1")

    def part(start, stop):
        """The progress of one pass over the file; a set ``cancel`` stops it."""
        return lambda _label, f: _tick(progress, cancel, "DVARS", start + (stop - start) * f)

    n = data.shape[3]
    item = Item("dvars", "DVARS over its median", unit="dimensionless", limit=z_limit,
                limit_origin="RAB (mouse data), which uses it two-sided and has this censoring off "
                             "by default; here it is one-sided",
                sources=["RAB", "AN18"],
                notes=["not the standardized DVARS; marks come from the z of the raw values",
                       "a volume is marked when its z is at or above the limit and its excess over "
                       "the median is more than %g percent of the variance (AN18); this differs "
                       "from RAB because a slow change of the noise gives a large z, mostly to "
                       "volumes that change less than the others" % DVARS_EXCESS])
    if n < 2:
        item.reason = "not computed: DVARS needs at least 2 volumes"
        return item
    total, voxels, where = np.zeros(n - 1), 0, np.nonzero(mask)
    if held:
        usable = mask & files.time_stats(data, progress=part(0.0, 0.35)).finite
        voxels = int(usable.sum())
        if voxels:
            change = files.signals(data, usable.astype(np.int32), progress=part(0.35, 0.7))[1]
            total = change[0, 1:] * voxels
    else:
        for _at, y in _blocks(data, where, "DVARS", progress, cancel, 0.0, 0.7):
            y = y[np.isfinite(y).all(axis=1)]
            total += (np.diff(y, axis=1) ** 2).sum(axis=0)
            voxels += y.shape[0]
    left_out = int(mask.sum()) - voxels
    if left_out:
        item.notes.append("%d voxels with missing or infinite values left out" % left_out)
    if not voxels:
        item.reason = "not computed: every voxel of the mask holds missing or infinite values"
        return item
    d = np.sqrt(total / voxels)
    if _flat(d):
        item.reason = ("not computed: the change between volumes is constant, so there is no "
                       "spread to compare with")
        return item

    def variance(use):
        """Mean over the voxels of the variance over the volumes ``use``."""
        if held:
            return files.time_stats(data, use, progress=part(0.7, 0.7)).var[usable].sum() / voxels
        out = 0.0
        for _at, y in _blocks(data, where, "DVARS", progress, cancel, 0.7, 0.7):
            out += y[np.isfinite(y).all(axis=1)][:, use].var(axis=1).sum()
        return out / voxels

    excess = d ** 2 - np.median(d ** 2)
    kept = np.ones(n - 1, dtype=bool)
    while True:
        mean, sd, flat = d[kept].mean(), d[kept].std(), _flat(d[kept])
        if flat:  # the kept values are all equal: nothing more can stand out
            break
        high = kept & ((d - mean) / sd >= z_limit)
        if high.any():  # volume 0 has no change of its own and is always in the variance
            high &= 100.0 * excess > DVARS_EXCESS * 4.0 * variance(np.append(True, kept))
        if not high.any():
            break
        kept &= ~high
    _tick(progress, cancel, "DVARS", 1.0)
    if flat:
        off = d - mean
        z = np.where(np.abs(off) <= _TINY * d.max(), 0.0, np.copysign(np.inf, off))
    else:
        z = (d - mean) / sd
    middle = np.median(d)
    if middle > 0:
        shown = d / middle
    else:
        shown = np.full(n - 1, np.nan)
        item.notes.append("no curve over the median: the median change between volumes is 0")
    item.value = {"dvars": np.concatenate([[np.nan], shown]),
                  "raw": np.concatenate([[np.nan], d]),
                  "z": np.concatenate([[np.nan], z]),
                  "marked": (np.flatnonzero(~kept) + 1).tolist()}
    return item


# --- steady start -----------------------------------------------------------------------------

def steady_start(data, mask, progress=None, cancel=None, left_out: int = 0, keep=None) -> Item:
    """Share of M that is an outlier in volume 0.

    The value is taken before volumes are left out: give the whole series. ``left_out`` states
    how many volumes were already removed from the start of ``data``; when it is above 0 the
    value is not computed. ``keep`` (boolean, one per volume; None: all) says which volumes the
    trend and the spread are taken from; volume 0, which is judged, is always one of them, also
    when it is censored: whether it is brighter than the rest is a fact of the scan.
    """
    data, mask = _series_and_mask(data, mask)
    use = _kept(keep, data.shape[3]).copy()
    use[:1] = True
    times = np.flatnonzero(use)
    n = times.size
    item = Item("steady_start", "Steady start: outlier voxels in the first volume",
                unit="share of M", sources=["T24", "AFNI_3dToutcount", "own"],
                notes=["outlier rule after AFNI 3dToutcount, from memory of its documentation: "
                       "to be checked", "comparison (human, T24 code): 0.4",
                       "computed before any volume is left out: data already shortened give no value"])
    if left_out < 0:
        raise ValueError("left_out must be 0 or more")
    if left_out:
        item.reason = ("not computed: %d volumes were already left out, so the first volume of "
                       "these data is not the first of the scan" % left_out)
        return item
    if n < 3:
        item.reason = "not computed: a trend and a spread need at least 3 volumes"
        return item
    factor = NormalDist().inv_cdf(1.0 - 0.001 / n) * math.sqrt(math.pi / 2.0)
    outliers = counted = 0
    for _at, y in _blocks(data, np.nonzero(mask), "steady start", progress, cancel):
        y = y[:, use]
        y = y[np.isfinite(y).all(axis=1)]
        r = _detrend(y, times)
        r -= np.median(r, axis=1, keepdims=True)
        mad = np.median(np.abs(r), axis=1)
        ok = mad > _TINY * np.abs(y).max(axis=1)
        outliers += int(np.count_nonzero(np.abs(r[ok, 0]) > factor * mad[ok]))
        counted += int(ok.sum())
    left_out = int(mask.sum()) - counted
    if left_out:
        item.notes.append("%d voxels not counted: no spread (MAD 0) or missing values" % left_out)
    if not counted:
        item.reason = "not computed: no voxel of the mask changes over time (MAD 0 everywhere)"
        return item
    item.value = outliers / counted
    return item


# --- tSNR -------------------------------------------------------------------------------------

def tsnr(data, mask, labels=None, names: Optional[Mapping[int, str]] = None, progress=None,
         cancel=None, times=None, keep=None) -> list:
    """tSNR map (mean over sd of the linearly detrended series) and its median by region.

    The map is NaN outside M, where the sd is 0 and where a value is missing. ``labels`` is a
    3D label volume (0 is background), ``names`` maps label to region name. ``times`` are the times
    of the volumes in any unit (None: evenly spaced); give them when ``data`` holds the kept
    volumes of a censored run only, so that the trend is a line in time over the gaps too.
    ``keep`` (boolean, one per volume; None: all) takes these volumes of ``data`` block by block,
    so that the caller makes no copy of the series; ``times`` are then those of the kept ones.
    """
    data, mask = _series_and_mask(data, mask)
    use = _kept(keep, data.shape[3])
    n = int(use.sum())
    if times is not None:
        times = _curve(times, "times", n)
        if not (np.isfinite(times).all() and (np.diff(times) > 0).all()):
            raise ValueError("times must be finite and rise from volume to volume")
    note = "shown relative to this scan; limit to be measured"
    map_item = Item("tsnr_map", "tSNR map", unit="dimensionless", notes=[note],
                    sources=["tSNR_Murphy2007", "TV"])
    table = Item("tsnr_regions", "tSNR by region", unit="dimensionless (median)", notes=[note],
                 sources=["tSNR_Murphy2007", "TV"])
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != mask.shape:
            raise ValueError("the labels and the data are on different grids")
    if n < 3:
        map_item.reason = table.reason = (
            "not computed: a trend and a standard deviation need at least 3 volumes")
        return [map_item, table]
    out = np.full(mask.shape, np.nan)
    for at, y in _blocks(data, np.nonzero(mask), "tSNR", progress, cancel):
        # in C order whatever the layout of ``data``, so that the sums round alike
        y = np.ascontiguousarray(y if n == use.size else y[:, use])
        finite = np.isfinite(y).all(axis=1)
        y = np.where(finite[:, None], y, 0.0)
        sd = np.sqrt((_detrend(y, times) ** 2).sum(axis=1) / (n - 1))
        ok = finite & (sd > _TINY * np.abs(y).max(axis=1))
        values = np.full(sd.size, np.nan)
        values[ok] = y[ok].mean(axis=1) / sd[ok]
        out[at] = values
    computed = np.isfinite(out[mask])
    if not computed.all():
        map_item.notes.append("%d voxels of M without a value: constant (sd 0) or missing data"
                              % int((~computed).sum()))
    if computed.any():
        map_item.value = out
    else:
        map_item.reason = "not computed: no voxel of the mask changes over time (sd 0)"
    if labels is None:
        table.reason = "not computed: there is no atlas or label image"
        return [map_item, table]
    rows = []
    for label in np.unique(labels[mask]):
        if label == 0:
            continue
        inside = out[mask & (labels == label)]
        good = inside[np.isfinite(inside)]
        name = (names or {}).get(int(label), "label %d" % int(label))
        rows.append({"label": int(label), "name": name, "voxels": int(inside.size),
                     "counted": int(good.size),
                     "median": float(np.median(good)) if good.size else float("nan")})
    if rows:
        table.value = rows
    else:
        table.reason = "not computed: no labeled region lies inside the brain mask"
    return [map_item, table]


# --- degrees of freedom -----------------------------------------------------------------------

def degrees_of_freedom(design) -> Item:
    """Frames minus the rank of the model ``design`` (frames, columns)."""
    item = Item("degrees_of_freedom", "Degrees of freedom left", unit="frames", limit=0,
                limit_origin="logical: 0 or less leaves nothing to estimate from",
                sources=["Birn2023", "R23"],
                notes=["comparison (human, Birn2023): 15 degrees of freedom",
                       "comparison (human, R23): share left 0.7 warn, 0.6 exclude"])
    x = np.asarray(design, dtype=float)
    if x.ndim != 2 or not x.shape[0]:
        raise ValueError("design must be 2D (frames, columns)")
    if not np.isfinite(x).all():
        item.level = levels.SEVERE
        item.reason = "not computed: the model holds missing or infinite values"
        return item
    n = x.shape[0]
    rank = int(np.linalg.matrix_rank(x)) if x.shape[1] else 0
    item.value = {"dof": n - rank, "frames": n, "rank": rank, "share_left": (n - rank) / n}
    if n - rank <= 0:
        item.level = levels.SEVERE
        item.reason = "the model uses up every frame"
    return item


# --- signal explained by motion ---------------------------------------------------------------

def _autocorrelation(y, keep, lags: int):
    """Autocorrelation at lags 1 .. ``lags`` of centered columns (n, m), over kept pairs only."""
    var = (y[keep] ** 2).mean(axis=0)
    var = np.where(var > 0, var, 1.0)
    rho = np.zeros((lags, y.shape[1]))
    valid = np.zeros(lags, dtype=bool)
    for lag in range(1, lags + 1):
        both = keep[lag:] & keep[:-lag]
        if both.any():
            valid[lag - 1] = True
            rho[lag - 1] = (y[lag:][both] * y[:-lag][both]).mean(axis=0) / var
    return np.clip(rho, -1.0, 1.0), valid


def motion_explained(series, params, keep=None, columns=None, names=None, dof_used: float = 0.0,
                     whole_brain=None) -> Item:
    """Share of each region's signal that the motion columns explain (R squared, kept volumes).

    ``series`` is (n, regions), before motion regression. ``params`` are the motion parameters
    (n, 6) and ``columns`` (n, k) the motion regressors (default: ``params``). A linear drift is
    taken out of both first. ``value`` holds the share per region, the share expected by chance
    for these columns and the effective degrees of freedom of the two series (lags up to the
    first product of autocorrelations at or below 0), and the sd of the motion in um and in
    thousandths of a degree. ``dof_used`` counts degrees of freedom that earlier cleaning took.

    ``whole_brain`` (n,) is the mean series of the whole brain mask, before motion regression;
    ``value["whole_brain"]`` then holds its share and chance share, so that it is seen how much
    of it a motion regression takes (None when the series is not given).
    """
    item = Item("motion_explained", "Signal explained by the motion columns", unit="share (R squared)",
                sources=["own"], notes=["not graded until measured",
                                        "linear drift taken out of the series and the columns first"])
    y = np.array(series, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        raise ValueError("series must be (volumes, regions)")
    n = y.shape[0]
    p = np.asarray(params, dtype=float)
    if p.shape != (n, 6):
        raise ValueError("motion parameters must be (%d, 6)" % n)
    x = p if columns is None else np.asarray(columns, dtype=float)
    if x.ndim != 2 or x.shape[0] != n:
        raise ValueError("motion columns must have one row per volume (%d)" % n)
    use = _kept(keep, n)
    names = ["region %d" % (i + 1) for i in range(y.shape[1])] if names is None else list(names)
    if len(names) != y.shape[1]:
        raise ValueError("there must be one name per region")
    if whole_brain is not None:
        mean = np.asarray(whole_brain, dtype=float)
        if mean.shape != (n,):
            raise ValueError("the whole brain series must have one value per volume (%d)" % n)
        y = np.column_stack([y, mean])
    if not (np.isfinite(x[use]).all() and np.isfinite(p[use]).all()):
        item.reason = "not computed: the motion holds missing or infinite values"
        return item
    if use.sum() < MIN_KEPT:
        item.reason = "not computed: fewer than %d volumes are kept" % MIN_KEPT
        return item

    base = np.column_stack([np.ones(n), np.arange(n, dtype=float) / n])[use]

    def residual(values):
        out = np.zeros_like(values)
        beta = np.linalg.lstsq(base, values[use], rcond=None)[0]
        out[use] = values[use] - base @ beta
        return out

    ok = np.isfinite(y[use]).all(axis=0)
    y[:, ~ok] = 0.0
    y_r, x_r = residual(y), residual(x)
    scale = np.linalg.norm(x_r, axis=0)
    moving = scale > _TINY * np.maximum(np.abs(x[use]).max(axis=0), _TINY) * math.sqrt(use.sum())
    basis = np.zeros((n, 0))
    if moving.any():
        u, s, _ = np.linalg.svd(x_r[use][:, moving] / scale[moving], full_matrices=False)
        u = u[:, s > 1e-8 * s[0]]
        basis = np.zeros((n, u.shape[1]))
        basis[use] = u
    total = (y_r[use] ** 2).sum(axis=0)
    varying = ok & (total > _TINY * np.maximum((y[use] ** 2).sum(axis=0), _TINY))
    fitted = ((basis[use].T @ y_r[use]) ** 2).sum(axis=0)
    share = np.where(varying, np.minimum(fitted / np.where(varying, total, 1.0), 1.0), np.nan)

    kept = int(use.sum())
    lags = max(min(kept // 5, n - 1), 0)
    rho_y, valid = _autocorrelation(y_r, use, lags)
    chance = np.zeros(y.shape[1])
    n_eff = np.full((basis.shape[1], y.shape[1]), np.nan)
    if basis.shape[1]:
        rho_x, _ = _autocorrelation(basis, use, lags)
        for j in range(basis.shape[1]):
            terms = rho_y * rho_x[:, j:j + 1]
            alive = np.logical_and.accumulate((terms > 0) | ~valid[:, None], axis=0)
            summed = np.where(alive & valid[:, None], terms, 0.0).sum(axis=0)
            # 2 degrees of freedom are gone with the mean and the drift (the mean is in n - 1)
            n_eff[j] = np.minimum(kept / (1.0 + 2.0 * summed), kept - 1.0 - dof_used)
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = np.where((n_eff > 1).all(axis=0),
                              np.minimum((1.0 / (n_eff - 1.0)).sum(axis=0), 1.0), np.nan)
    chance = np.where(varying, chance, np.nan)

    sd = p[use].std(axis=0)
    item.value = {
        "regions": [{"name": str(name), "share": float(a), "chance": float(b)}
                    for name, a, b in zip(names, share, chance)],
        "whole_brain": None if whole_brain is None else
                       {"share": float(share[-1]), "chance": float(chance[-1])},
        "columns": int(x.shape[1]), "rank": int(basis.shape[1]), "volumes_kept": kept,
        "translation_sd_um": [float(v) for v in 1000.0 * sd[:3]],
        "rotation_sd_mdeg": [float(v) for v in 1000.0 * np.degrees(sd[3:])],
    }
    item.level = levels.NONE
    item.reason = "not graded until measured"
    return item


# --- global signal ----------------------------------------------------------------------------

def global_signal(data, mask, keep=None, progress=None, cancel=None) -> list:
    """GCOR and the global correlation map (two items), on the kept frames.

    ``data`` is the motion corrected, slice-timed, smoothed series with drift regressed
    out, and motion when that regression is on (never the global signal, no band filter).
    """
    data, mask = _series_and_mask(data, mask)
    frames = np.flatnonzero(_kept(keep, data.shape[3]))
    k = frames.size
    note = "limit to be measured"
    gcor = Item("gcor", "GCOR: mean correlation of all voxel pairs", unit="dimensionless, 0 to 1",
                notes=[note], sources=["GCOR_Saad2013"])
    gmap = Item("global_map", "Correlation of each voxel with the mean series", unit="Pearson r",
                notes=[note], sources=["GCOR_Saad2013"])
    if k < MIN_KEPT:
        gcor.reason = gmap.reason = (
            "not computed: only %d volumes are kept, at least %d are needed" % (k, MIN_KEPT))
        return [gcor, gmap]

    def valid(y):
        y = y[:, frames]
        ok = np.isfinite(y).all(axis=1)
        y = np.where(ok[:, None], y, 0.0)
        ok &= np.ptp(y, axis=1) > _TINY * np.abs(y).max(axis=1)
        u = y[ok] - y[ok].mean(axis=1, keepdims=True)
        return ok, y[ok], u / np.linalg.norm(u, axis=1, keepdims=True)

    where = np.nonzero(mask)
    unit_sum, raw_sum, voxels = np.zeros(k), np.zeros(k), 0
    for _at, y in _blocks(data, where, "global signal", progress, cancel, 0.0, 0.5):
        _ok, raw, u = valid(y)
        unit_sum += u.sum(axis=0)
        raw_sum += raw.sum(axis=0)
        voxels += raw.shape[0]
    left_out = int(mask.sum()) - voxels
    if left_out:
        for item in (gcor, gmap):
            item.notes.append("%d voxels left out: constant or missing values" % left_out)
    if not voxels:
        gcor.reason = gmap.reason = (
            "not computed: every voxel of the mask is constant or holds missing values")
        return [gcor, gmap]
    g = unit_sum / voxels
    gcor.value = min(float(g @ g), 1.0)
    mean = raw_sum / voxels
    if np.ptp(mean) <= _TINY * np.abs(mean).max():
        gmap.reason = "not computed: the mean series of the mask does not change over time"
        return [gcor, gmap]
    mean = mean - mean.mean()
    mean /= np.linalg.norm(mean)
    out = np.full(mask.shape, np.nan)
    for at, y in _blocks(data, where, "global map", progress, cancel, 0.5, 1.0):
        ok, _raw, u = valid(y)
        out[tuple(w[ok] for w in at)] = np.clip(u @ mean, -1.0, 1.0)
    gmap.value = out
    return [gcor, gmap]
