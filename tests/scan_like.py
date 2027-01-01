"""One made scan that has what a real scan has, with a known truth (numpy and nibabel only).

``scan("mouse", "task")`` gives a frozen :class:`Scan`. It is made once per process and its arrays
cannot be written. Nothing of brkraw_fmri is imported, so every branch can use this file.

How a value is made, for voxel (x, y, z) in volume i, taken at ``i * tr + slice_times[z]``::

    baseline moved by motion[i]
      * startup[i]                                      (1 after the startup volumes)
      * (1 + (drift + global_signal + region part) / 100)
      + noise, then the magnitude, then rounded to the stored integers

The region part is, in a task, ``percent[c] * curves[c]`` in the region of condition c and, in
rest, ``series[name]``. All curves have the shape (slices, volumes). Times count from the first
stored volume, startup volumes included; so do the onsets of the events.

Motion has the convention of brkraw_fmri.motion: ``tx ty tz rx ry rz`` in mm and rad, axes of the
array, origin at the center of the volume; ``rigid(row)`` takes a point of the reference to the
place of the same point in that volume. Mask, labels and baseline are in the reference position.

The small form has the same field of view and brain in voxels three times as wide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

__all__ = ["Scan", "Truth", "WrittenScan", "scan", "write_study", "two_studies", "hrf",
           "response", "rigid"]

LEFT, RIGHT, THIRD = "cortex_left", "cortex_right", "thalamus"
NAMES = {11: LEFT, 12: RIGHT, 37: THIRD}  # numbers with gaps, as in an atlas
LEFT_OUT = 4
STARTUP = (1.5, 1.35, 1.2, 1.1)  # brightness of the startup volumes
BAND = (0.01, 0.1)  # Hz, of the rest signals and the global signal
PERCENT = 2.0  # response to a condition, percent of the baseline
REST_SD = 1.5  # sd of the signal of a region in rest, percent
R = 0.8
GLOBAL_SD = 0.4  # percent
IMPULSE_S = 0.1  # an event of duration 0 acts like one of this length
CENSOR_BEFORE, CENSOR_AFTER = 1, 2  # volumes left out around the jump
_SMOOTH = 0.25  # weight of each direct neighbor in the noise, the voxel itself has 1
_SLOPE = float(np.float32(0.1037))
_ZERO = 2048  # stored integer of the value 0; a power of 2, so that 0 is met exactly
_ANGLES = (12.0, 7.0)  # degrees, about the third and the first axis

_SPECIES = {
    "mouse": dict(shape=(48, 40, 16), voxel=(0.234375, 0.234375, 0.46875), tr=1.5910009069463404,
                  brain=480.0, center=(1.7, -2.3, 0.9), move=1.0),
    "rat": dict(shape=(46, 42, 18), voxel=(0.4, 0.4, 0.8), tr=2.0,
                brain=2200.0, center=(-2.6, 3.1, 1.4), move=1.7),
}
_SMALL_SHAPE = (16, 14, 6)
_MODES = ("task", "rest")
# center and radius of the regions, as parts of half the field of view
_REGIONS = {LEFT: (-0.45, 0.15, 0.10), RIGHT: (0.47, 0.12, 0.05), THIRD: (0.02, -0.40, -0.15)}
_RADIUS = (0.25, 0.27, 0.38)
_VOID = (0.10, 0.70, -0.40)
_JUMP = np.array([0.15, -0.10, 0.06, 0.010, -0.006, 0.012])  # mm and rad


@dataclass(frozen=True, eq=False)
class Truth:
    """What was put into the data. Percent is percent of ``baseline``."""

    baseline: np.ndarray  # (x, y, z) without noise, drift and startup
    startup: np.ndarray  # (volumes,) factor of the brightness
    drift: np.ndarray  # (slices, volumes) percent
    global_signal: np.ndarray  # (slices, volumes) percent, in the whole brain
    percent: Mapping[str, float]  # condition -> response in percent; empty in rest
    region: Mapping[str, str]  # condition -> name of the region that answers
    curves: Mapping[str, np.ndarray]  # condition -> (slices, volumes), for an HRF of area 1
    impulse_s: float  # length given to an event of duration 0
    series: Mapping[str, np.ndarray]  # region -> (slices, volumes) percent; empty in task
    band: Tuple[float, float]  # Hz, holds every frequency of series and global_signal
    r: Mapping[Tuple[str, str], float]  # of two regions, without the global signal
    r_with_global: Mapping[Tuple[str, str], float]  # the same with the global signal left in
    noise_sd: float  # in units of the data, equal in every voxel
    noise_neighbor_r: float  # correlation of the noise of two voxels that touch by a face
    jump: int  # the first volume after the jump
    jump_motion: np.ndarray  # (6,) what the jump adds to the motion parameters
    censored: np.ndarray  # (volumes,) True around the jump: 1 before it, 2 after it
    core: np.ndarray  # labels of the voxels that lie in their region before and after the jump
    no_signal: np.ndarray  # (x, y, z) True for the voxels of the mask that are 0 all the time


@dataclass(frozen=True, eq=False)
class Scan:
    species: str
    mode: str
    seed: int
    small: bool
    stored: np.ndarray  # int16 (x, y, z, volumes); value = stored * slope + inter
    slope: float
    inter: float
    affine: np.ndarray  # voxel indices to mm in subject_ras (x to the right, y to the front, z up)
    voxel: Tuple[float, float, float]  # mm
    tr: float  # s
    volumes: int  # all stored volumes, with the startup volumes
    left_out: int  # startup volumes at the start of the data
    slice_order: Tuple[int, ...]  # slices (third axis) in the order they are taken
    slice_times: np.ndarray  # s from the start of the volume, one per slice
    mask: np.ndarray  # bool
    labels: np.ndarray  # int16
    names: Mapping[int, str]
    motion: np.ndarray  # (volumes, 6)
    events: Tuple[Mapping[str, Any], ...]  # onset, duration, trial_type; empty in rest
    truth: Truth
    _made: dict = field(default_factory=dict, repr=False)

    def data(self, dtype: Any = np.float32) -> np.ndarray:
        """The values as float32 or float64; made once and not writable."""
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64, not %s" % dtype)
        if dtype not in self._made:
            values = self.stored.astype(dtype)
            values *= dtype.type(self.slope)
            values += dtype.type(self.inter)
            self._made[dtype] = _lock(values)
        return self._made[dtype]


def _lock(values: Any) -> np.ndarray:
    """``values`` as an array that cannot be made writable again."""
    a = np.ascontiguousarray(values)
    return np.frombuffer(memoryview(a).toreadonly(), dtype=a.dtype).reshape(a.shape)


# -- the known curves -------------------------------------------------------------------------

def _gamma_share(shape: int, t: np.ndarray) -> np.ndarray:
    """Integral from 0 to ``t`` of the gamma density of a whole ``shape`` and scale 1 s."""
    t = np.maximum(t, 0.0)
    term, total = np.ones_like(t), np.ones_like(t)
    for k in range(1, shape):
        term = term * t / k
        total = total + term
    return 1.0 - np.exp(-t) * total


def hrf(t: Any) -> np.ndarray:
    """Response to an impulse at 0: gamma densities of shape 6 and, 1/6 as large, 16; area 1."""
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    return (t ** 5 / math.factorial(5) - t ** 15 / math.factorial(15) / 6.0) * np.exp(-t) * 6.0 / 5.0


def response(rows: Sequence[Tuple[float, float]], t: Any) -> np.ndarray:
    """:func:`hrf` convolved with the boxes (onset, duration) at the times ``t``.

    Exact: the convolution with a box is the difference of the integral of the HRF at its ends.
    """
    def area(x):
        return (_gamma_share(6, x) - _gamma_share(16, x) / 6.0) * 6.0 / 5.0

    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    for onset, duration in rows:
        out += area(t - onset) - area(t - onset - (duration or IMPULSE_S))
    return out


def _events(tr: float, n: int, jump: int, small: bool) -> Tuple[Mapping[str, Any], ...]:
    """Onsets here in volumes, durations in s; the events are in s, rounded to the millisecond."""
    a, b = (6.173, 4.938) if small else (12.345, 9.876)
    last = n - (a + 2.5) / tr  # over 2.5 s before the end of the scan, its answer is not
    if small:
        rows = [(1.52, a, "a"), (10, b, "b"), (19.37, a, "a"), (28.61, 0.0, "b"), (31.24, a, "a"),
                (jump + 0.25, 1.5 * tr, "b"), (47.33, b, "b"), (last, a, "a")]
    else:
        rows = [(1.52, a, "a"), (20, b, "b"), (38.37, a, "a"), (57.61, b, "b"), (75.18, a, "a"),
                (91.43, 0.0, "b"), (jump + 0.25, 1.5 * tr, "b"), (112.73, a, "a"),
                (131.44, b, "b"), (last, a, "a")]
    return tuple(MappingProxyType({"onset": round(at * tr, 3), "duration": round(length, 3),
                                   "trial_type": name}) for at, length, name in rows)


def _band_signals(rng, count: int, times: np.ndarray, length: float) -> np.ndarray:
    """``count`` signals (count, slices, volumes) of mean 0, sd 1 and r 0 with each other.

    They are sums of the whole harmonics of ``length`` (s, the run without the startup volumes)
    inside BAND, so that mean, sd and r hold exactly over that run in every slice. One cycle in
    the run is left out: it could not be told from a drift.
    """
    k = np.arange(max(2, math.ceil(BAND[0] * length)), math.floor(BAND[1] * length) + 1)
    weights = np.linalg.qr(rng.standard_normal((2 * k.size, count)))[0] * math.sqrt(2.0)
    phase = 2.0 * np.pi * k[:, None, None] * times / length
    return np.tensordot(weights.T, np.concatenate([np.cos(phase), np.sin(phase)]), axes=1)


# -- the body ---------------------------------------------------------------------------------

def rigid(row: Any) -> np.ndarray:
    """4x4 matrix of one row of motion parameters: rotation Rz Ry Rx, then the translation."""
    tx, ty, tz, rx, ry, rz = (float(v) for v in row)
    cx, sx, cy, sy, cz, sz = (f(v) for v in (rx, ry, rz) for f in (math.cos, math.sin))
    out = np.eye(4)
    out[:3, :3] = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
                   @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                   @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    out[:3, 3] = tx, ty, tz
    return out


def _back(row: Any, points: np.ndarray) -> np.ndarray:
    """The places in the reference of the ``points`` (3, k) of a volume moved by ``row``."""
    m = rigid(row)
    return m[:3, :3].T @ (points - m[:3, 3:])


def _distance(u: np.ndarray) -> np.ndarray:
    """How far out a point is: the brain is where this is below a limit. Left and right differ,
    top and bottom differ, and the front is narrower than the back."""
    x, y, z = u
    x = x / (np.where(x < 0, 0.93, 0.86) * (1.0 - 0.10 * y))
    z = z / np.where(z < 0, 0.84, 0.93)
    return (x ** 4 + (y / 0.88) ** 4 + z ** 4) ** 0.25


def _body(u: np.ndarray, limit: float, width: float) -> np.ndarray:
    """Brightness at ``u``; ``width`` is that of the edge of the brain."""
    edge = 1.0 / (1.0 + np.exp(np.minimum((_distance(u) / limit - 1.0) / width, 50.0)))
    x, y, z = u
    return 1000.0 * edge * (1.0 + 0.15 * np.sin(5.0 * x + 1.0) * np.cos(4.0 * y)
                            + 0.1 * np.sin(3.5 * z + 0.5))


def _region_labels(u: np.ndarray) -> np.ndarray:
    out = np.zeros(u.shape[1], dtype=np.int16)
    for number, name in NAMES.items():
        away = (u - np.array(_REGIONS[name])[:, None]) / np.array(_RADIUS)[:, None]
        out[(away ** 2).sum(axis=0) < 1.0] = number
    return out


def _affine(shape, voxel, center) -> np.ndarray:
    """Two rotations; the middle of the volume lies at ``center``, not at 0."""
    a, b = np.radians(_ANGLES)
    turn = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))
    out = np.eye(4)
    out[:3, :3] = turn * np.array(voxel)
    out[:3, 3] = np.array(center) - out[:3, :3] @ ((np.array(shape) - 1) / 2.0)
    return out


def _noise(rng, shape, sd: float) -> np.ndarray:
    """Noise of one ``sd``, smooth in space. The volume is closed to a ring for the smoothing, so
    that the voxels at its faces have the same sd as the others."""
    out = rng.standard_normal(shape, dtype=np.float32)
    for axis in range(3):
        around = np.roll(out, 1, axis)
        around += np.roll(out, -1, axis)
        around *= _SMOOTH
        out += around
    out *= np.float32(sd / (1.0 + 2.0 * _SMOOTH ** 2) ** 1.5)
    return out


# -- the scan ---------------------------------------------------------------------------------

def scan(species: str = "mouse", mode: str = "task", seed: int = 0, small: bool = False) -> Scan:
    """The made scan; the same arguments give the same object."""
    if species not in _SPECIES:
        raise ValueError("species must be one of %s, not %r" % (", ".join(_SPECIES), species))
    if mode not in _MODES:
        raise ValueError("mode must be one of %s, not %r" % (", ".join(_MODES), mode))
    return _make(species, mode, int(seed), bool(small))


@lru_cache(maxsize=None)
def _make(species: str, mode: str, seed: int, small: bool) -> Scan:
    facts = _SPECIES[species]
    rng = np.random.default_rng([seed, list(_SPECIES).index(species), _MODES.index(mode), int(small)])
    shape, voxel, tr = facts["shape"], facts["voxel"], facts["tr"]
    if small:
        shape, voxel = _SMALL_SHAPE, tuple(3.0 * v for v in voxel)
    n = LEFT_OUT + (60 if small else {"task": 160, "rest": 200}[mode])
    jump = int(round(0.61 * n))

    # time
    nz = shape[2]
    order = tuple(range(0, nz, 2)) + tuple(range(1, nz, 2))
    slice_times = np.empty(nz)
    slice_times[list(order)] = np.arange(nz) * (tr / nz)
    times = np.arange(n) * tr + slice_times[:, None]
    part = times / (n * tr) - 0.5
    drift = 2.4 * part - 2.0 * (part ** 2 - 1.0 / 12.0)
    startup = np.ones(n)
    startup[:LEFT_OUT] = STARTUP
    signals = _band_signals(rng, 4, times, (n - LEFT_OUT) * tr)
    global_signal = GLOBAL_SD * signals[3]

    # motion
    wave = 2.0 * np.pi * (np.arange(n)[:, None] / n * np.array([1.0, 1.5, 0.7, 1.2, 0.8, 1.7])
                          + rng.random(6))
    motion = 0.006 * np.sin(wave) + 0.0015 * rng.standard_normal((n, 6))
    motion[:, 3:] *= 0.05  # rad
    motion[:, :3] *= facts["move"]
    step = _JUMP * np.array([facts["move"]] * 3 + [1.0] * 3)
    motion[jump:] += step
    censored = np.zeros(n, dtype=bool)
    censored[jump - CENSOR_BEFORE:jump + CENSOR_AFTER + 1] = True

    # place
    half = np.array(shape) * np.array(voxel) / 2.0
    points = np.indices(shape).reshape(3, -1) - (np.array(shape)[:, None] - 1) / 2.0
    points = points * np.array(voxel)[:, None]
    u = points / half[:, None]
    count = int(round(facts["brain"] / np.prod(voxel)))
    out = _distance(u)
    limit = float(np.partition(out, count)[count])
    mask = out < limit
    width = 0.06 if small else 0.03
    labels = _region_labels(u)
    void = np.zeros(mask.size, dtype=bool)
    away = np.where(mask, ((points - (np.array(_VOID) * half)[:, None]) ** 2).sum(axis=0), np.inf)
    void[np.argsort(away, kind="stable")[:2 if small else 7]] = True

    # events and what the regions do
    events: Tuple[Mapping[str, Any], ...] = ()
    percent, region, curves, series = {}, {}, {}, {}
    if mode == "task":
        events = _events(tr, n, jump, small)
        region = {"a": LEFT, "b": RIGHT}
        for name in region:
            percent[name] = PERCENT
            curves[name] = _lock(response([(e["onset"], e["duration"]) for e in events
                                           if e["trial_type"] == name], times))
        active = {region[c]: percent[c] * curves[c] for c in region}
    else:
        series = {LEFT: _lock(REST_SD * signals[0]),
                  RIGHT: _lock(REST_SD * (R * signals[0] + math.sqrt(1.0 - R * R) * signals[1])),
                  THIRD: _lock(REST_SD * signals[2])}
        active = series
    pairs = {(LEFT, RIGHT): R, (LEFT, THIRD): 0.0, (RIGHT, THIRD): 0.0} if mode == "rest" else {}
    own, common = REST_SD ** 2, GLOBAL_SD ** 2

    # the image: exact before and after the jump, the small motion around that to first order
    data = np.empty((mask.size, n), dtype=np.float32)
    core = labels.copy()
    parts = []
    eps = np.array([2e-3] * 3 + [5e-4] * 3)
    for at, stay in ((np.zeros(6), slice(0, jump)), (step, slice(jump, n))):
        body = _body(_back(at, points) / half[:, None], limit, width)
        change = np.stack([(_body(_back(at + d, points) / half[:, None], limit, width)
                            - _body(_back(at - d, points) / half[:, None], limit, width))
                           / (2.0 * d.sum())
                           for d in np.diag(eps)], axis=1)
        data[:, stay] = body[:, None].astype(np.float32) + (
            change.astype(np.float32) @ (motion[stay] - at).T.astype(np.float32))
        there = _region_labels(_back(at, points) / half[:, None])
        core[there != labels] = 0
        parts.append((stay, there.reshape(shape)))
    data = data.reshape(shape + (n,))
    slow = drift + global_signal
    data *= (startup * (1.0 + slow / 100.0)).astype(np.float32)
    for stay, there in parts:
        for number, name in NAMES.items():
            if name in active:
                x, y, z = np.nonzero(there == number)
                gain = 1.0 + active[name][:, stay] / (100.0 + slow[:, stay])
                data[x, y, z, stay] *= gain[z].astype(np.float32)

    # the scanner; the wide voxels of the small form have less noise
    noise_sd = 2.5 if small else 10.0
    data += _noise(rng, data.shape, noise_sd)
    np.abs(data, out=data)
    data[void.reshape(shape)] = 0.0
    data /= np.float32(_SLOPE)
    data += np.float32(_ZERO)
    np.rint(data, out=data)
    if data.max() > 32767:
        raise AssertionError("the values do not fit into int16")

    truth = Truth(
        baseline=_lock(np.where(void, 0.0, _body(u, limit, width)).reshape(shape)), startup=_lock(startup),
        drift=_lock(drift), global_signal=_lock(global_signal), percent=MappingProxyType(percent),
        region=MappingProxyType(region), curves=MappingProxyType(curves), impulse_s=IMPULSE_S,
        series=MappingProxyType(series), band=BAND, r=MappingProxyType(pairs),
        r_with_global=MappingProxyType({p: (v * own + common) / (own + common)
                                        for p, v in pairs.items()}),
        noise_sd=noise_sd, noise_neighbor_r=2.0 * _SMOOTH / (1.0 + 2.0 * _SMOOTH ** 2),
        jump=jump, jump_motion=_lock(step), censored=_lock(censored),
        core=_lock(core.reshape(shape)), no_signal=_lock(void.reshape(shape)))
    return Scan(
        species=species, mode=mode, seed=seed, small=small, stored=_lock(data.astype(np.int16)),
        slope=_SLOPE, inter=-_ZERO * _SLOPE, affine=_lock(_affine(shape, voxel, facts["center"])),
        voxel=voxel, tr=tr, volumes=n, left_out=LEFT_OUT, slice_order=order,
        slice_times=_lock(slice_times), mask=_lock(mask.reshape(shape)),
        labels=_lock(labels.reshape(shape)), names=MappingProxyType(dict(NAMES)),
        motion=_lock(motion), events=events, truth=truth)


# -- files ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class WrittenScan:
    number: int
    scan: Scan
    image: Path
    events: Optional[Path]  # None in rest
    mask: Path
    labels: Path


def _write_image(path: Path, values: np.ndarray, made: Scan) -> Path:
    image = nib.Nifti1Image(values, made.affine)
    image.header.set_xyzt_units("mm", "sec")
    image.set_sform(made.affine, code=1)
    image.set_qform(made.affine, code=1)
    if values.ndim == 4:
        image.header.set_zooms(tuple(made.voxel) + (made.tr,))
        image.header.set_slope_inter(made.slope, made.inter)  # the integers are written as they are
    nib.save(image, str(path))
    return path


def write_study(folder: Any, species: str = "mouse", seed: int = 0, small: bool = False,
                scans: Sequence[Tuple[int, str]] = ((5, "task"), (8, "rest"))
                ) -> Mapping[int, WrittenScan]:
    """Write one study; ``scans`` holds (scan number, mode). Returns scan number -> what was
    written: the image with the stored integers, mask, labels and, for a task, events.tsv."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for number, mode in scans:
        made = scan(species, mode, seed, small)
        stem = "scan-%d_%s" % (number, mode)
        events = None
        if made.events:
            events = folder / (stem + "_events.tsv")
            lines = ["onset\tduration\ttrial_type"]
            lines += ["%.3f\t%.3f\t%s" % (e["onset"], e["duration"], e["trial_type"])
                      for e in made.events]
            events.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        out[number] = WrittenScan(
            number, made, _write_image(folder / (stem + "_bold.nii"), made.stored, made), events,
            _write_image(folder / (stem + "_mask.nii"), made.mask.astype(np.uint8), made),
            _write_image(folder / (stem + "_labels.nii"), made.labels, made))
    return MappingProxyType(out)


def two_studies(folder: Any, seed: int = 0, small: bool = False
                ) -> Mapping[str, Mapping[int, WrittenScan]]:
    """A mouse and a rat study in ``folder``/mouse and ``folder``/rat; both have scans 5 and 8."""
    return MappingProxyType({species: write_study(Path(folder) / species, species, seed, small)
                             for species in _SPECIES})
