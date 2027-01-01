import json
import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, slicetiming
from brkraw_fmri.timing import slice_times

TR = 2.0
ORDERS = {
    "ascending": slice_times("ascending", TR, n_slices=8),
    "descending": slice_times("descending", TR, n_slices=8),
    "interleaved": slice_times("interleaved", TR, n_slices=8),
    "listed": slice_times([3, 0, 6, 1, 7, 2, 5, 4], TR),
}
INSIDE = slice(8, -8)


def _wave(times, at, freq, n=200):
    """(2, 3, slices, n) sinusoids of amplitude 1, sampled at t * TR + at[slice]."""
    t = np.arange(n) * TR + np.asarray(at)[:, None]  # (slices, n)
    phase = np.linspace(0.0, 5.0, 6).reshape(2, 3, 1, 1)
    return np.sin(2 * np.pi * freq * t[None, None] + phase)


def _errors(order, freq, reference="middle"):
    """Largest error away from the ends, corrected and uncorrected."""
    times = ORDERS[order]
    data = _wave(times, times, freq).astype(np.float32)
    res = slicetiming.correct(data, times, TR, reference=reference)
    truth = _wave(times, np.full(times.size, res.reference), freq)
    after = np.abs(res.data - truth)[..., INSIDE].max()
    before = np.abs(data - truth)[..., INSIDE].max()
    return float(after), float(before)


@pytest.mark.parametrize("order", sorted(ORDERS))
@pytest.mark.parametrize("freq", [0.01, 0.05, 0.1, 0.15])
def test_sinusoids_are_recovered(order, freq):
    after, before = _errors(order, freq)
    assert after < 0.01
    assert before > 0.01 and before > 3 * after


@pytest.mark.parametrize("reference", ["first", "middle", 1.3])
def test_reference_times(reference):
    times = ORDERS["interleaved"]
    expected = {"first": 0.0, "middle": float(times.mean())}.get(reference, reference)
    res = slicetiming.correct(_wave(times, times, 0.1), times, TR, reference=reference)
    assert res.reference == pytest.approx(expected)
    np.testing.assert_allclose(res.shift, expected - times)
    assert _errors("interleaved", 0.1, reference)[0] < 0.01


@pytest.mark.parametrize("order", sorted(ORDERS))
def test_errors_per_order_are_reported(order, request):
    """Corrected and uncorrected error per frequency; 0.2 Hz is measured only."""
    parts = ["%g Hz %.4f/%.4f" % ((freq,) + _errors(order, freq)) for freq in (0.01, 0.05, 0.1, 0.15, 0.2)]
    line = "slicetiming %s, max error with/without correction: %s" % (order, ", ".join(parts))
    request.config.add_cleanup(lambda: print(line, flush=True))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_each_slice_axis(axis):
    times = ORDERS["interleaved"]
    data = _wave(times, times, 0.1).astype(np.float32)
    plain = slicetiming.correct(data, times, TR)
    moved = slicetiming.correct(np.moveaxis(data, 2, axis), times, TR, axis=axis)
    np.testing.assert_array_equal(moved.data, np.moveaxis(plain.data, 2, axis))
    assert moved.record["axis"] == axis


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_flipped_data_and_times_give_the_flipped_result(axis):
    rng = np.random.default_rng(1)
    data = rng.standard_normal((5, 6, 7, 40)).astype(np.float32)
    times = rng.permutation(data.shape[axis]) * (TR / data.shape[axis])
    plain = slicetiming.correct(data, times, TR, axis=axis)
    flipped = slicetiming.correct(np.flip(data, axis), times[::-1], TR, axis=axis)
    np.testing.assert_array_equal(flipped.data, np.flip(plain.data, axis))


def test_zero_shift_is_bit_for_bit_and_input_is_kept():
    data = np.random.default_rng(2).standard_normal((4, 3, 4, 30)).astype(np.float32)
    data[0, 0, 1, 5] = np.nan
    kept = data.copy()
    res = slicetiming.correct(data, [0.0, 0.5, 1.0, 1.5], TR, reference=0.5)
    assert res.data.dtype == np.float32 and res.data.shape == data.shape
    assert res.data[:, :, 1].tobytes() == data[:, :, 1].tobytes()
    assert data.tobytes() == kept.tobytes()


@pytest.mark.parametrize("half_width", [2, 3, 8])
@pytest.mark.parametrize("n", [4, 5, 15, 16, 17, 60])
def test_linear_trend_and_constant(n, half_width):
    times = ORDERS["listed"]
    t = np.arange(n) * TR + times[:, None]
    data = np.stack([100.0 + 3.0 * t, np.full(t.shape, 1234.567)])[:, None].astype(np.float32)
    res = slicetiming.correct(data, times, TR, half_width=half_width)
    truth = 100.0 + 3.0 * (np.arange(n) * TR + res.reference)
    # one volume at an end can lie outside the run; all others follow the line
    inner = res.data[0, 0, :, 1:-1]
    np.testing.assert_allclose(inner, np.broadcast_to(truth[1:-1], inner.shape), rtol=1e-5)
    np.testing.assert_array_equal(res.data[1], data[1])


def test_end_volumes_methods_and_edge_count():
    data = np.random.default_rng(3).standard_normal((1, 1, 2, 40))
    res = slicetiming.correct(data, [0.5, 1.5], TR, reference=1.0)
    x = data.astype(np.float32)[0, 0]
    early, late = res.data[0, 0]
    # slice 0 samples at t + 0.25, slice 1 at t - 0.25
    assert early[-1] == x[0, -1] and late[0] == x[1, 0]

    def cubic(f):
        return [-0.5 * f**3 + f**2 - 0.5 * f, 1.5 * f**3 - 2.5 * f**2 + 1,
                -1.5 * f**3 + 2 * f**2 + 0.5 * f, 0.5 * f**3 - 0.5 * f**2]

    # first interval: cubic, with the straight continuation before the first volume
    for value, series, f in ((early[0], x[0], 0.25), (late[1], x[1], 0.75)):
        samples = [2 * series[0] - series[1], series[0], series[1], series[2]]
        assert value == pytest.approx(float(np.dot(cubic(f), samples)), abs=1e-6)
    # last interval: linear
    assert early[-2] == pytest.approx(0.75 * x[0, -2] + 0.25 * x[0, -1], abs=1e-6)
    assert late[-1] == pytest.approx(0.25 * x[1, -2] + 0.75 * x[1, -1], abs=1e-6)
    f = 0.25
    assert early[3] == pytest.approx(float(np.dot(cubic(f), x[0, 2:6])), abs=1e-6)
    k = np.arange(-7, 9) - f
    weights = np.sinc(k) * (0.5 + 0.5 * np.cos(np.pi * k / 8))
    assert early[20] == pytest.approx(float(np.dot(weights / weights.sum(), x[0, 13:29])), abs=1e-6)
    assert res.record["edge_volumes"] == {"per_slice": [1, 1], "total": 2}
    one = slicetiming.correct(data, [1.0, 1.5], TR, reference=1.0)
    assert one.record["edge_volumes"] == {"per_slice": [0, 1], "total": 1}


def test_nan_stays_in_its_voxel_and_window():
    data = np.random.default_rng(4).standard_normal((3, 3, 2, 60)).astype(np.float32)
    clean = slicetiming.correct(data, [0.0, 1.0], TR, reference="first")
    data[1, 1, 1, 30] = np.nan
    res = slicetiming.correct(data, [0.0, 1.0], TR, reference="first")
    # slice 1 samples at t - 0.5: the window of volume t is t - 8 .. t + 7
    expected = np.zeros(data.shape, bool)
    expected[1, 1, 1, 23:39] = True
    np.testing.assert_array_equal(np.isnan(res.data), expected)
    np.testing.assert_array_equal(res.data[~expected], clean.data[~expected])


def test_mask_copies_the_voxels_outside():
    data = np.random.default_rng(5).standard_normal((3, 4, 2, 20)).astype(np.float32)
    mask = np.zeros((3, 4, 2), bool)
    mask[1] = True
    res = slicetiming.correct(data, [0.0, 1.0], TR, mask=mask)
    full = slicetiming.correct(data, [0.0, 1.0], TR)
    np.testing.assert_array_equal(res.data[mask], full.data[mask])
    np.testing.assert_array_equal(res.data[~mask], data[~mask])
    assert res.record["masked"] is True


def test_record_is_plain_json():
    res = slicetiming.correct(np.zeros((2, 2, 4, 10)), [0.0, 0.25, 0.5, 0.75], TR, reference=0.7)
    record = json.loads(json.dumps(res.record))
    assert record == res.record
    assert "before motion correction" in record["order_in_pipeline"]
    assert "acquisition grid" in record["order_in_pipeline"]
    assert record["times_s"] == [0.0, 0.25, 0.5, 0.75]
    assert (record["tr_s"], record["reference_s"], record["axis"], record["half_width"]) == (TR, 0.7, 2, 8)
    assert record["edge_volumes"]["total"] == 4


@pytest.mark.parametrize(
    "change, message",
    [
        ({"times": [0.0, 1.0]}, "one acquisition time per slice"),
        ({"times": [0.0, 1.0, 2.0]}, "below tr"),
        ({"times": [-0.1, 1.0, 1.5]}, "below tr"),
        ({"times": [0.0, np.nan, 1.5]}, "below tr"),
        ({"tr": 0.0}, "above 0"),
        ({"tr": np.nan}, "above 0"),
        ({"data": np.zeros((2, 2, 3, 3))}, "at least 4 volumes"),
        ({"data": np.zeros((2, 3, 10))}, "4D"),
        ({"reference": 2.0}, "inside the TR"),
        ({"reference": -0.1}, "inside the TR"),
        ({"reference": "last"}, "reference must be"),
        ({"half_width": 1}, "2 or more .*straight line"),
    ],
)
def test_refusals(change, message):
    args = {"data": np.zeros((2, 2, 3, 10)), "times": [0.0, 0.5, 1.0], "tr": TR}
    args.update(change)
    with pytest.raises(ValueError, match=message):
        slicetiming.correct(**args)


def test_progress_and_cancel():
    data = np.zeros((2, 2, 3, 10))
    seen = []
    slicetiming.correct(data, [0.0, 0.5, 1.0], TR, progress=lambda label, f: seen.append(f))
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        slicetiming.correct(data, [0.0, 0.5, 1.0], TR, cancel=cancel)


def test_speed_and_memory(request):
    """96 x 96 x 24 x 900 float32: under 30 s of CPU, under 300 MB beside input and output."""
    data = np.random.default_rng(6).random((96, 96, 24, 900), dtype=np.float32)
    times = slice_times("interleaved", TR, n_slices=24)
    clock = time.process_time()
    res = slicetiming.correct(data, times, TR)
    seconds = time.process_time() - clock
    del res
    tracemalloc.start()  # a second run: tracing must not slow the timed one
    try:
        res = slicetiming.correct(data, times, TR)
        beside = (tracemalloc.get_traced_memory()[1] - res.data.nbytes) / 1e6
    finally:
        tracemalloc.stop()
    line = "slicetiming 96x96x24x900: %.1f s CPU, %.1f MB beside input and output" % (seconds, beside)
    request.config.add_cleanup(lambda: print(line, flush=True))
    assert seconds < 30
    assert beside < 300
