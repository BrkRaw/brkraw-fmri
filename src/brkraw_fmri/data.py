"""The working data of one scan and the identity of its source (design 4.1 and 4.2).

A :class:`WorkingData` is taken once from the chosen image; every curve and every
average is computed from it, never from an image shown. It cannot be changed: its
arrays are views of read-only memory, its settings and events are read-only
mappings and tuples.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import __version__, epochs

__all__ = ["SOURCES", "WorkingData", "from_arrays", "Identity", "identity"]

SOURCES = ("raw", "motion corrected", "preprocessed", "averaged")
_AFFINE_TOL = 1e-3  # mm: two affines closer than this are one grid
_CHUNK_BYTES = 1 << 20
_UNITS = {"percent": "% change", "zscore": "z"}
# the suffixes of a single-file NIfTI and the (header, image) suffixes of a pair
_SINGLE = (".nii", ".nii.gz")
_PAIRS = ((".hdr", ".img"), (".hdr.gz", ".img.gz"))


def _freeze(value: Any) -> Any:
    """``value`` with every mapping, list, tuple and array made read-only."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _read_only(value: Any, dtype: Any) -> np.ndarray:
    """A copy of ``value`` that cannot be written, not even by setting its flags."""
    arr = np.array(value, dtype=dtype, order="C", copy=True)
    return np.frombuffer(memoryview(arr).toreadonly(), dtype=arr.dtype).reshape(arr.shape)


def _events(events: Optional[Iterable[Mapping[str, Any]]]) -> Tuple[Mapping[str, Any], ...]:
    out = []
    for row in events or ():
        if not isinstance(row, Mapping) or "onset" not in row:
            raise ValueError("every event needs an 'onset' in seconds, got %r" % (row,))
        try:
            onset = float(row["onset"])
        except (TypeError, ValueError):
            raise ValueError("an event onset is not a number: %r" % (row["onset"],)) from None
        if not math.isfinite(onset):
            raise ValueError("every event onset must be finite, got %r" % (row["onset"],))
        out.append(_freeze(dict(row)))
    return tuple(out)


@dataclass(frozen=True, eq=False)
class WorkingData:
    """4D data with everything that says what it is (the table of design 4.1).

    ``time`` is in s on the axis of this data, ``events`` are in that time and
    ``kept`` is False for a censored frame. ``source_settings`` is set for
    peri-event data only: the settings of the series they were averaged from.
    """

    data: np.ndarray
    affine: np.ndarray
    time: np.ndarray
    events: Tuple[Mapping[str, Any], ...]
    unit: str
    source: str
    kept: np.ndarray
    settings: Mapping[str, Any]
    source_settings: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        data = np.asanyarray(self.data)
        if data.ndim != 4 or 0 in data.shape:
            raise ValueError("the data must be 4D (x, y, z, t) and not empty, got shape %r" % (data.shape,))
        if data.dtype.kind not in "biuf":
            raise ValueError("the data must hold real numbers, not %s" % data.dtype)
        n = data.shape[3]

        affine = np.asarray(self.affine, dtype=float)
        if affine.shape != (4, 4):
            raise ValueError("the affine must be 4x4, got shape %r" % (affine.shape,))
        if not np.isfinite(affine).all():
            raise ValueError("the affine must be finite")
        if np.linalg.matrix_rank(affine[:3, :3]) < 3 or not np.array_equal(affine[3], [0, 0, 0, 1]):
            raise ValueError("the affine cannot be inverted or its last row is not 0 0 0 1")

        if self.time is None:
            raise ValueError("the frame times are unknown: give the times or the TR")
        time = np.asarray(self.time, dtype=float)
        if time.shape != (n,):
            raise ValueError("time must hold one value for each of the %d frames, got shape %r"
                             % (n, time.shape))
        if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("time must be finite and increasing")

        kept = np.ones(n, dtype=bool) if self.kept is None else np.asarray(self.kept)
        if kept.dtype != bool or kept.shape != (n,):
            raise ValueError("kept must be one True or False for each of the %d frames" % n)

        if self.source not in SOURCES:
            raise ValueError("unknown source %r: it must be one of %s" % (self.source, ", ".join(SOURCES)))
        if self.source == "averaged" and self.source_settings is None:
            raise ValueError("averaged data need the settings of their source series")
        if self.source != "averaged" and self.source_settings is not None:
            raise ValueError("only averaged data have the settings of a source series")

        dtype = data.dtype if data.dtype in (np.float32, np.float64) else np.float64
        put = object.__setattr__
        put(self, "data", _read_only(data, dtype))
        put(self, "affine", _read_only(affine, float))
        put(self, "time", _read_only(time, float))
        put(self, "kept", _read_only(kept, bool))
        put(self, "events", _events(self.events))
        put(self, "unit", str(self.unit))
        put(self, "settings", _freeze(dict(self.settings or {})))
        if self.source_settings is not None:
            put(self, "source_settings", _freeze(self.source_settings))

    def _mask(self, region: Any, label: Optional[int], affine: Any) -> np.ndarray:
        if hasattr(region, "dataobj") and hasattr(region, "affine"):
            affine, region = region.affine, region.dataobj
        values = np.asarray(region)
        if values.shape != self.data.shape[:3]:
            raise ValueError("the region is on another grid: %r, the data %r"
                             % (values.shape, self.data.shape[:3]))
        if affine is not None and not np.allclose(np.asarray(affine, dtype=float), self.affine,
                                                  rtol=0.0, atol=_AFFINE_TOL):
            raise ValueError("the region is on another grid: its affine differs from that of the data")
        if label is not None:
            return values == label
        if values.dtype != bool and not np.isin(values, (0, 1)).all():
            raise ValueError("the region is a label image: say which label")
        return values.astype(bool)

    def curve(self, region: Any, label: Optional[int] = None, affine: Any = None) -> np.ndarray:
        """Mean per frame of ``region``: a mask, or ``label`` of a label image.

        ``region`` is an array or a nibabel image; its affine (that of the image, or
        ``affine``) must be that of the data. NaN and infinite voxels are left out.
        A frame that is left out, or has no voxel with a value, is NaN.
        """
        mask = self._mask(region, label, affine)
        if not mask.any():
            raise ValueError("the region has no voxels")
        values = np.asarray(self.data[mask], dtype=float)  # (voxels, frames)
        finite = np.isfinite(values) & self.kept
        if not finite.any():
            raise ValueError("no voxel of the region has a value: every one is NaN or left out")
        count = finite.sum(axis=0)
        total = np.where(finite, values, 0.0).sum(axis=0)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def average(self, pre: float, post: float, condition: Optional[str] = None,
                step: Optional[float] = None, baseline: str = "percent",
                max_censored: float = 0.2) -> "WorkingData":
        """Peri-event average of one condition as new working data (:func:`epochs.peri_event`).

        The frames must be evenly spaced. Frames that are not kept are not used. The
        result's time starts at ``-pre``, with one event at 0.
        """
        if self.source == "averaged":
            raise ValueError("the data are already an average: an average is not averaged again")
        spacing = np.diff(self.time)
        if not spacing.size or not np.allclose(spacing, spacing[0], rtol=1e-6, atol=0.0):
            raise ValueError("a peri-event average needs two or more evenly spaced frames")
        rows = [{"onset": float(e["onset"]) - float(self.time[0]),
                 "trial_type": str(e.get("trial_type", "n/a"))} for e in self.events]
        if not rows:
            raise ValueError("the data have no events")
        names = list(dict.fromkeys(row["trial_type"] for row in rows))
        if condition is None:
            if len(names) > 1:
                raise ValueError("say which condition to average: %s" % ", ".join(map(repr, names)))
            condition = names[0]
        result = epochs.peri_event(self.data, float(spacing[0]), rows, pre, post, step=step,
                                   baseline=baseline, censored=~self.kept,
                                   max_censored=max_censored, conditions=[condition])
        found = result.conditions[condition]
        durations = [float(e["duration"]) for e in self.events
                     if str(e.get("trial_type", "n/a")) == condition
                     and isinstance(e.get("duration"), (int, float))]
        event = {"onset": 0.0, "trial_type": condition,
                 "duration": float(np.median(durations)) if durations else 0.0}
        record = result.record()
        return WorkingData(
            data=np.asarray(found.mean), affine=self.affine, time=result.time, events=(event,),
            unit=_UNITS.get(baseline, self.unit), source="averaged",
            kept=np.asarray(found.n).reshape(-1, result.time.size).max(axis=0) > 0,
            settings={"average": record["settings"], "counts": record["counts"],
                      "brkraw_fmri": __version__},
            source_settings=self.settings,
        )


def from_arrays(data: Any, affine: Any, time: Any = None, *, tr: Optional[float] = None,
                events: Optional[Iterable[Mapping[str, Any]]] = None, unit: str = "a.u.",
                source: str = "raw", kept: Optional[Sequence[bool]] = None,
                settings: Optional[Mapping[str, Any]] = None,
                source_settings: Optional[Mapping[str, Any]] = None) -> WorkingData:
    """A checked copy of the arrays as :class:`WorkingData`.

    Give the frame times ``time`` or the volume ``tr`` (then frame ``i`` is at ``i * tr``).
    ValueError says what does not fit.
    """
    if time is not None and tr is not None:
        raise ValueError("give the frame times or the TR, not both")
    if tr is not None:
        if not (math.isfinite(float(tr)) and float(tr) > 0):
            raise ValueError("the TR must be a positive number of seconds, not %r" % (tr,))
        shape = np.shape(data)
        time = np.arange(shape[3] if len(shape) == 4 else 0) * float(tr)
    return WorkingData(data=data, affine=affine, time=time, events=events or (), unit=unit,
                       source=source, kept=kept, settings=settings or {},
                       source_settings=source_settings)


# -- identity -----------------------------------------------------------------

@dataclass(frozen=True)
class Identity:
    """What a session belongs to: a Bruker scan, or the content of a NIfTI image.

    A Bruker scan has its VisuUid (``visu_uid``) or, for a dataset without one, the
    sha256 of its visu_pars file (``visu_hash``): exactly one of the two.
    """

    kind: str  # "bruker" or "nifti"
    dataset_path: str = ""
    scan_id: Optional[int] = None
    reco_id: Optional[int] = None
    visu_uid: str = ""
    sha256: str = ""
    visu_hash: str = ""

    def __post_init__(self) -> None:
        if self.kind != "bruker":
            return
        if not self.visu_uid and not self.visu_hash:
            raise ValueError("a Bruker scan has no identity without its VisuUid: visu_uid is missing "
                             "or empty; for a dataset without one give visu_hash, the sha256 of the "
                             "scan's visu_pars file")
        if self.visu_uid and self.visu_hash:
            raise ValueError("give visu_uid or visu_hash, not both")
        if self.visu_hash and not re.fullmatch("[0-9a-f]{64}", self.visu_hash):
            raise ValueError("visu_hash must be the sha256 of the visu_pars file as 64 hex digits, "
                             "not %r" % (self.visu_hash,))

    def record(self) -> dict:
        if self.kind == "nifti":
            return {"kind": self.kind, "sha256": self.sha256}
        record = {"kind": self.kind, "dataset_path": self.dataset_path, "scan_id": self.scan_id,
                  "reco_id": self.reco_id}
        if self.visu_uid:
            record["visu_uid"] = self.visu_uid
        else:
            record["visu_hash"] = self.visu_hash
        return record

    @property
    def key(self) -> str:
        """24 hex digits that name this identity in file names."""
        text = json.dumps(self.record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("ascii")).hexdigest()[:24]


def _file_digest(path: Path) -> Any:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            digest.update(block)
    return digest


def _pair(path: Path) -> Optional[Tuple[Path, Path]]:
    """(header, image) of the pair that ``path`` names one file of, or None."""
    name = path.name
    for suffixes in _PAIRS:
        for mine, suffix in enumerate(suffixes):
            if not name.lower().endswith(suffix):
                continue
            stem, end = name[:-len(suffix)], name[-len(suffix):]
            other = suffixes[1 - mine]
            partner = path.with_name(stem + (other.upper() if end.isupper() else other))
            for needed in (path, partner):
                if not needed.is_file():
                    raise ValueError("a NIfTI pair needs its header and its image file; "
                                     "missing: %s" % needed)
            return (path, partner) if mine == 0 else (partner, path)
    return None


def identity(source: Union[Identity, Mapping[str, Any], str, "os.PathLike[str]"]) -> Identity:
    """Identity of ``source``.

    A Bruker scan is a mapping with ``dataset_path``, ``scan_id``, ``reco_id`` and
    one of ``visu_uid`` and ``visu_hash`` (the sha256 of the scan's visu_pars file,
    for a dataset without a VisuUid). A NIfTI is a path, identified by content so
    that its name does not count: the sha256 of the bytes of a ``.nii`` or
    ``.nii.gz`` file. Of a pair (``.hdr``/``.img``, or ``.hdr.gz``/``.img.gz``)
    either file may be named: the sha256 is that of the sha256 of the header file
    followed by that of the image file. Files are read in chunks.
    """
    if isinstance(source, Identity):
        return source
    if isinstance(source, Mapping):
        missing = [k for k in ("dataset_path", "scan_id", "reco_id") if k not in source]
        if missing or not source["dataset_path"]:
            raise ValueError("a Bruker scan needs dataset_path, scan_id, reco_id and visu_uid; "
                             "missing: %s" % ", ".join(missing or ["dataset_path"]))
        dataset = os.path.abspath(os.path.expanduser(os.fspath(source["dataset_path"])))
        return Identity("bruker", dataset_path=dataset, scan_id=int(source["scan_id"]),
                        reco_id=int(source["reco_id"]),
                        visu_uid=str(source.get("visu_uid") or ""),
                        visu_hash=str(source.get("visu_hash") or "").lower())
    path = Path(os.fspath(source))
    if path.name.lower().endswith(_SINGLE):
        return Identity("nifti", sha256=_file_digest(path).hexdigest())
    pair = _pair(path)
    if pair is None:
        raise ValueError("not a NIfTI (.nii or .nii.gz file, or a .hdr/.img pair, also .gz): %s" % path)
    both = b"".join(_file_digest(part).digest() for part in pair)
    return Identity("nifti", sha256=hashlib.sha256(both).hexdigest())
