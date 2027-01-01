"""The volume-major, uncompressed NIfTI cache shared by file steps."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import NamedTuple
import copy
import errno
import os
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np

from . import _tick

_MARK = b"brkraw-fmri held 1"
_MISSING = -32768


@contextmanager
def _cache_files():
    try:
        with ExitStack() as stack:
            yield stack
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise OSError("The cache disk is full.") from None
        raise


def _series_range(read, shape, mask=None, progress=None, cancel=None):
    """``(low, high, brain mean)`` that fix the number form, by the rule of ``Job::scan`` in held.rs.

    ``read(t)`` gives volume ``t``. This is the first of two passes, so progress runs from 0 to 0.5.
    """
    nt = shape[3]
    low, high = np.inf, -np.inf
    total = np.zeros(shape[:3], dtype=float)
    count = np.zeros(shape[:3], dtype=np.int64)
    for t in range(nt):
        _tick(progress, cancel, "write", t / (2 * nt))
        v = np.asarray(read(t), dtype=float)
        if v.shape != shape[:3]:
            raise ValueError("Expected matching 3D volumes")
        finite = np.isfinite(v)
        low = min(low, v.min(where=finite, initial=np.inf))
        high = max(high, v.max(where=finite, initial=-np.inf))
        np.add(total, v, out=total, where=finite)
        count += finite
    if low > high:
        low = high = 0.0
    from .preprocess import intensity_mask
    np.divide(total, count, out=total, where=count > 0)
    brain = intensity_mask(total) if mask is None else mask
    valid = brain & (count > 0)
    # A lone peak cannot estimate the mean brain signal.
    if mask is None and valid.sum() == 1 and np.count_nonzero(count) > 1:
        valid = (count > 0) & ~brain
    mean = float(total[valid].mean()) if valid.any() else 0.0
    return low, high, mean


class Held:
    """A cached series. Only explicit array conversion reads the entire series."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.suffix != ".nii":
            raise ValueError("Expected an uncompressed .nii file")
        image = nib.load(os.fspath(self.path), mmap="r")
        self._proxy = image.dataobj
        self.shape = image.shape
        if len(self.shape) == 3:
            self.shape += (1,)
        if len(self.shape) != 4 or min(self.shape) < 1:
            raise ValueError("Expected a nonempty 4D series")
        self.affine = image.affine
        self.tr = float(image.header.get_zooms()[3]) if len(image.shape) == 4 else 1.0
        self.dtype = self._proxy.dtype
        self._first = 0  # volumes of the file before the first one of this series
        self.slope, self.inter = self._proxy.slope, self._proxy.inter
        # An ordinary int16 source can use every code.
        self._missing = (self.dtype.kind == "i" and self.dtype.itemsize == 2
                         and bytes(image.header["descrip"]).rstrip(b"\0") == _MARK)

    @classmethod
    def open(cls, path):
        return cls(path)

    def after(self, first):
        """This series from volume ``first`` on; the same file, nothing is read or written."""
        first = int(first)
        if not 0 <= first < self.shape[3]:
            raise ValueError("first: got %d, allowed: 0 to %d" % (first, self.shape[3] - 1))
        if not first:
            return self
        out = copy.copy(self)
        out._first = self._first + first
        out.shape = self.shape[:3] + (self.shape[3] - first,)
        return out

    def _mapped(self):
        """A float32 file of the cache as a read-only mapped array (x, y, z, t)."""
        return np.memmap(self.path, dtype="<f4", mode="r", offset=self._proxy.offset,
                         shape=self.shape, order="F")

    def _slab(self, t, start, stop):
        """The slices ``start`` to ``stop`` (third axis) of volume ``t``."""
        where = (slice(None), slice(None), slice(start, stop), self._first + range(self.shape[3])[t])
        if self._missing:
            raw = self._proxy._get_unscaled(where)
            values = raw.astype(float) * self.slope + self.inter
            values[raw == _MISSING] = np.nan
            return values
        return np.asarray(self._proxy[where], dtype=float)

    def _volume(self, t):
        if len(self._proxy.shape) == 3:
            if t not in (0, -1):
                raise IndexError("Volume index out of range")
            return np.asarray(self._proxy, dtype=float)
        t = self._first + range(self.shape[3])[t]
        if self._missing:
            raw = self._proxy._get_unscaled((slice(None),) * 3 + (t,))
            values = raw.astype(float) * self.slope + self.inter
            values[raw == _MISSING] = np.nan
            return values
        return np.asarray(self._proxy[..., t], dtype=float)

    def volume(self, t):
        return self._volume(t).astype(np.float32)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Decoding the series needs a copy")
        out = np.empty(self.shape, dtype=np.float32 if dtype is None else dtype, order="F")
        for t in range(self.shape[3]):
            out[..., t] = self._volume(t)
        return out

    @staticmethod
    def _header(shape, affine, tr, low, high, mean, floating=False):
        # Keep the range decision identical in both NIfTI versions.
        if max(abs(low), abs(high)) > np.finfo(np.float32).max:
            raise ValueError("The signal exceeds the float32 cache range")
        large = max(shape) > 32767 or 352 + 4 * int(np.prod(shape, dtype=object)) >= 2**31
        header = (nib.Nifti2Header if large else nib.Nifti1Header)(endianness="<")
        header.set_data_shape(shape)
        header.set_sform(affine, code=1)
        header.set_zooms((*nib.affines.voxel_sizes(affine), tr))
        header.set_xyzt_units("mm", "sec")
        header["descrip"] = _MARK
        header.set_data_offset(544 if large else 352)
        inter = float(np.float32(low / 2 + high / 2))
        step = max(high - inter, inter - low) / 32767
        slope = float(np.nextafter(np.float32(step), np.float32(np.inf))) if step else 1.0
        if floating or step and (not np.isfinite(slope) or slope / 2 > 1e-4 * abs(mean)):
            header.set_data_dtype(np.float32)
            slope, inter = 1.0, 0.0
        else:
            header.set_data_dtype(np.int16)
        header.set_slope_inter(slope, inter)
        return header.binaryblock + bytes(4), header.get_data_dtype().kind, slope, inter

    @classmethod
    def write(cls, path, data, affine=None, tr=1.0, *, shape=None, mask=None,
              progress=None, cancel=None, scale=None, floating=False):
        """Write an array, sequence, iterator, or callable data(t) with a 4D shape.

        Spool one-shot iterators locally to determine a single scale before packing.
        A file step passes ``scale``, the :func:`_series_range` of its source; data is then read once.
        """
        path = Path(path)
        if path.suffix != ".nii":
            raise ValueError("Expected an uncompressed .nii file")
        affine = np.eye(4) if affine is None else np.asarray(affine, dtype=float)
        with _cache_files() as stack:
            spool = None
            if hasattr(data, "shape"):
                shape = tuple(data.shape)
                if len(shape) == 3:
                    shape += (1,)
                    data = data[..., None]

                def read(t):
                    return data[..., t]
            elif callable(data):
                read = data
            elif hasattr(data, "__getitem__") and len(data):
                shape = np.shape(data[0]) + (len(data),)
                read = data.__getitem__
            else:
                spool = stack.enter_context(tempfile.TemporaryFile(dir=path.parent))
                spatial, count = None, 0
                for volume in data:
                    _tick(progress, cancel, "write", 0)
                    v = np.asarray(volume, dtype=float)
                    if spatial is None:
                        spatial = v.shape
                    if v.shape != spatial or v.ndim != 3:
                        raise ValueError("Expected matching 3D volumes")
                    spool.write(v.tobytes())
                    count += 1
                if not count:
                    raise ValueError("Expected at least one volume")
                shape = spatial + (count,)
                spool.seek(0)

                def read(t):
                    return np.fromfile(spool, dtype=float, count=int(np.prod(spatial))).reshape(spatial)

            if shape is None or len(shape) != 4 or min(shape) < 1:
                raise ValueError("Expected a nonempty 4D series")
            shape = tuple(shape)
            nt = shape[3]
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
                if mask.shape != shape[:3]:
                    raise ValueError("mask shape must match one volume")
            if scale is None:
                scale = _series_range(read, shape, mask, progress, cancel)
            header, kind, slope, inter = cls._header(shape, affine, tr, *scale, floating=floating)
            if spool is not None:
                spool.seek(0)
            tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
            try:
                with tmp:
                    tmp.write(header)
                    for t in range(nt):
                        _tick(progress, cancel, "write", 0.5 + t / (2 * nt))
                        v = np.asarray(read(t), dtype=float)
                        if v.shape != shape[:3]:
                            raise ValueError("Expected matching 3D volumes")
                        if kind == "i":
                            codes = np.rint((v - inter) / slope)
                            codes[~np.isfinite(v)] = _MISSING
                            if np.any(np.isfinite(v) & (np.abs(codes) > 32767)):
                                raise ValueError("The volume changed between reads")
                            packed = codes.astype("<i2")
                        else:
                            packed = v.astype("<f4")
                        tmp.write(packed.tobytes(order="F"))
                _tick(progress, cancel, "write", 1.0)
                _tick(None, cancel, "write", 1.0)
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return cls.open(path)


@contextmanager
def _float_file(path, shape, affine, tr, cancel=None):
    """A new float32 file of the cache, written piece by piece.

    Yields ``put(t, values, start=0)``: ``values`` (x, y, k) are the slices ``start`` to
    ``start + k`` of volume ``t``. The file gets its name when the block ends without an error.
    """
    path = Path(path)
    header = Held._header(shape, affine, tr, 0.0, 0.0, 0.0, floating=True)[0]
    plane = shape[0] * shape[1]
    with _cache_files():
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(header)
                tmp.truncate(len(header) + 4 * plane * shape[2] * shape[3])

                def put(t, values, start=0):
                    tmp.seek(len(header) + 4 * plane * (t * shape[2] + start))
                    tmp.write(np.asarray(values).astype("<f4").tobytes(order="F"))

                yield put
            _tick(None, cancel, "write", 1.0)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _write_float(path, data, affine, tr, progress=None, cancel=None):
    """Write the 4D ``data`` in the float32 form, for a result whose range is not known before."""
    with _float_file(path, data.shape, affine, tr, cancel) as put:
        for t in range(data.shape[3]):
            _tick(progress, cancel, "write", t / data.shape[3])
            put(t, data[..., t])
        _tick(progress, cancel, "write", 1.0)
    return Held.open(path)


def _copy(source, path, label, progress=None, cancel=None):
    """The series of the Held ``source`` as a float32 file of its own, volume by volume."""
    with _float_file(path, source.shape, source.affine, source.tr, cancel) as put:
        for t in range(source.shape[3]):
            _tick(progress, cancel, label, t / source.shape[3])
            put(t, source._volume(t))
        _tick(progress, cancel, label, 1.0)
    return Held.open(path)


class TimeStats(NamedTuple):
    """3D arrays over the volumes used; see :func:`time_stats`."""

    mean: np.ndarray  # of the finite values, NaN without one
    var: np.ndarray  # ddof 0, of the finite values
    finite: np.ndarray  # bool: every value is finite
    equal: np.ndarray  # bool: every value is finite and the same
    count: np.ndarray  # number of finite values


def time_stats(source, use=None, *, progress=None, cancel=None) -> TimeStats:
    """For each voxel of a Held (or what ``Held.open`` takes), the statistics over the volumes
    ``use`` (boolean, one per volume; None: all), read once, volume by volume.
    """
    image = source if isinstance(source, Held) else Held.open(source)
    nt, space = image.shape[3], image.shape[:3]
    used = np.ones(nt, dtype=bool) if use is None else np.ascontiguousarray(use, dtype=bool)
    if used.shape != (nt,):
        raise ValueError("use: got shape %r, allowed: (%d,)" % (used.shape, nt))
    func = _backend("time_stats")
    if func is not None:
        out = func(image.path, used, _report(progress, cancel, "statistics"), image._first)
        return TimeStats(*(a.reshape(space, order="F") for a in out))
    total, running, squares = np.zeros(space), np.zeros(space), np.zeros(space)
    count = np.zeros(space, dtype=np.int64)
    finite, equal = np.ones(space, dtype=bool), np.ones(space, dtype=bool)
    first = None
    for t in range(nt):
        _tick(progress, cancel, "statistics", t / nt)
        if not used[t]:
            continue
        v = image._volume(t)
        if first is None:
            first = v
        ok = np.isfinite(v)
        finite &= ok
        equal &= ok & (v == first)
        count += ok
        x = np.where(ok, v, 0.0)
        total += x
        delta = np.where(ok, x - running, 0.0)
        running += delta / np.maximum(count, 1)
        squares += delta * np.where(ok, x - running, 0.0)
    _tick(progress, cancel, "statistics", 1.0)
    _tick(None, cancel, "statistics", 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return TimeStats(total / count, squares / count, finite, equal, count)


def signals(source, regions, *, progress=None, cancel=None) -> tuple:
    """``(mean, change)``, each (R, t), of the regions 1 to R of the integer image ``regions``.

    0 is no region. ``mean`` is the mean of the region in each volume, ``change`` the mean squared
    difference to the volume before (NaN for volume 0). Row r - 1 is region r; a number without
    voxels gives NaN. A value that is not finite goes into its region as it is.
    """
    image = source if isinstance(source, Held) else Held.open(source)
    nt, space = image.shape[3], image.shape[:3]
    labels = np.asarray(regions)
    if (labels.shape != space or labels.dtype.kind not in "iub"
            or (labels.size and (labels.min() < 0 or labels.max() >= 2**31))):
        raise ValueError("regions: expected an image of integers, 0 or above, of shape %r" % (space,))
    flat = np.ascontiguousarray(labels.ravel(order="F"), dtype=np.int32)
    count = int(flat.max())
    func = _backend("signals")
    if func is not None:
        out = func(image.path, flat, count, _report(progress, cancel, "signals"), image._first)
        return tuple(a.reshape(count, nt) for a in out)
    inside = np.flatnonzero(flat)
    label = flat[inside] - 1
    members = np.bincount(label, minlength=count)
    mean, change = np.zeros((count, nt)), np.full((count, nt), np.nan)
    before = None
    for t in range(nt):
        _tick(progress, cancel, "signals", t / nt)
        values = image._volume(t).ravel(order="F")[inside]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[:, t] = np.bincount(label, values, minlength=count) / members
            if t:
                change[:, t] = np.bincount(label, (values - before) ** 2, minlength=count) / members
        before = values
    _tick(progress, cancel, "signals", 1.0)
    _tick(None, cancel, "signals", 1.0)
    return mean, change


def _layout(source):
    """Only header metadata crosses the extension boundary."""
    image = Held.open(source)
    return (image.shape, image.dtype.str, image._proxy.offset, image.slope, image.inter,
            image._missing, nib.affines.voxel_sizes(image.affine).tolist())


def _output_header(source, low, high, mean, first=0, floating=False):
    image = Held.open(source).after(first)
    return Held._header(image.shape, image.affine, image.tr, low, high, mean, floating=floating)


def _backend(name):
    try:
        from . import _accel
        func = getattr(_accel, name)
    except Exception:  # noqa: BLE001 - allow plain installs and older wheels
        return None
    return func if callable(func) else None


def _jobs(n_jobs):
    from .motion import _default_jobs
    limit = _default_jobs()
    if n_jobs is None:
        return limit
    if int(n_jobs) < 1:
        raise ValueError("n_jobs must be at least 1")
    return min(int(n_jobs), limit)


def _report(progress, cancel, label):
    def tick(fraction):
        _tick(progress, cancel, label, fraction)
        _tick(None, cancel, label, fraction)
    return tick if progress is not None or cancel is not None else None
