"""Round trips of the cache, independent of the optional extension."""
import threading

import nibabel as nib
import numpy as np
import pytest

from brkraw_fmri import Cancelled
from brkraw_fmri.held import Held


@pytest.mark.parametrize("form", ["array", "sequence", "stream", "reader"])
@pytest.mark.parametrize("extreme", [False, True])
def test_cache(tmp_path, form, extreme):
    path = tmp_path / "run 4 \u03b1.nii"
    data = np.arange(120.0).reshape(4, 5, 2, 3) + 900
    data[0, 1, 0, 2] = np.nan
    if extreme:
        data[1, 0, 0, 1] = 1e8
    affine = np.diag([-0.5, 0.25, 2, 1])
    affine[:3, 3] = [7, -2, 3]
    volumes = list(np.moveaxis(data, -1, 0))
    source = dict(array=data, sequence=volumes, stream=iter(volumes), reader=volumes.__getitem__)[form]
    image = Held.write(path, source, affine, 1.5, shape=data.shape)
    assert image.shape == data.shape
    assert image.tr == 1.5
    np.testing.assert_array_equal(image.affine, affine)
    mapped = nib.load(str(path), mmap="r")
    assert nib.is_proxy(mapped.dataobj)
    assert mapped.get_data_dtype() == (np.float32 if extreme else np.int16)
    if not extreme:
        raw = mapped.dataobj.get_unscaled()
        np.testing.assert_array_equal(raw == -32768, np.isnan(data))
        assert raw.flags.f_contiguous
        assert image.slope / 2 <= 1e-4 * np.nanmean(data)
    decoded = np.asarray(Held.open(path))
    assert decoded.dtype == np.float32
    assert image.volume(2).dtype == np.float32
    np.testing.assert_allclose(decoded, data, rtol=0, atol=0.002, equal_nan=True)
    np.testing.assert_array_equal(image.volume(2), decoded[..., 2])
    np.testing.assert_allclose(mapped.dataobj[..., 0], data[..., 0], rtol=0, atol=0.002)


def test_large_header_without_allocating_series():
    block, *_ = Held._header((128, 128, 128, 430), np.eye(4), 2, 0, 1000, 500)
    assert len(block) == 544
    header = nib.Nifti2Header(block[:540])
    assert header.get_data_shape() == (128, 128, 128, 430)
    assert header.get_data_offset() == 544


@pytest.mark.parametrize("value", [np.nan, 0.0, 12.5])
def test_one_constant_slice(tmp_path, value):
    v = np.full((5, 3, 1, 1), value)
    cached = Held.write(tmp_path / "v.nii", v)
    np.testing.assert_array_equal(cached.volume(0), v[..., 0])


def test_cancel_and_bad_iterator_preserve_destination(tmp_path):
    target = tmp_path / "previous.nii"
    original = Held.write(target, np.ones((2, 3, 4, 2)))
    event = threading.Event()

    def stop(label, fraction):
        if fraction > 0.5:
            event.set()

    with pytest.raises(Cancelled):
        Held.write(target, np.zeros(original.shape), cancel=event, progress=stop)
    with pytest.raises(ValueError):
        Held.write(target, iter([np.ones((1, 2, 3)), np.ones((2, 2, 3))]))
    assert list(tmp_path.iterdir()) == [target]
    np.testing.assert_array_equal(np.asarray(original), np.ones(original.shape))
