import json
import threading
import time
import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import Cancelled, ica

TR = 1.0
SHAPE = (10, 10, 4)
SOURCES = 4
NOISE_SD = 0.1


def _last_line(request, line):
    """Print ``line`` after the test summary, so that measured numbers end the test log."""
    request.config.add_cleanup(lambda: print(line, flush=True))


def _maps():
    """(sources, x, y, z) amplitudes of spatial sources that do not overlap."""
    maps = np.zeros((SOURCES, 400))
    for i in range(SOURCES):
        maps[i, 40 * i : 40 * i + 30] = np.linspace(2.0, 3.0, 30)
    return maps.reshape((SOURCES,) + SHAPE)


def _courses(n, first=0.02):
    """(n, sources) sinusoids of different frequencies inside 0.01 to 0.1 Hz."""
    t = np.arange(n) * TR
    freqs = first + 0.017 * np.arange(SOURCES)
    return np.sin(2 * np.pi * freqs * t[:, None] + np.arange(SOURCES))


def _phantom(n, seed, first=0.02):
    """``(data (x, y, z, n), maps, courses)``: baseline 100, sources and small noise."""
    rng = np.random.default_rng(seed)
    maps, courses = _maps(), _courses(n, first)
    data = 100.0 + np.einsum("sxyz,ts->xyzt", maps, courses)
    data += NOISE_SD * rng.standard_normal(data.shape)
    return data, maps, courses


def _r(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def _match(result, maps):
    """Component of each planted source, by the highest absolute map correlation."""
    used = result.voxels
    found = [int(np.argmax([abs(_r(result.maps[c][used], m[used]))
                            for c in range(result.maps.shape[0])])) for m in maps]
    assert len(set(found)) == len(found)
    return found


def test_planted_sources_recovered():
    data, maps, courses = _phantom(300, 1)
    before = data.copy()
    res = ica.decompose(data, TR, np.ones(SHAPE, bool), components=SOURCES)
    np.testing.assert_array_equal(data, before)
    for source, c in enumerate(_match(res, maps)):
        assert abs(_r(res.maps[c], maps[source])) > 0.95
        assert abs(_r(res.time_courses[0][:, c], courses[:, source])) > 0.95
        values = res.maps[c][res.voxels]
        assert values.std() == pytest.approx(1.0, abs=1e-5)
        assert ((values - values.mean()) ** 3).sum() > 0  # the longer tail is positive
        assert _r(res.maps[c], maps[source]) > 0 and _r(res.time_courses[0][:, c],
                                                        courses[:, source]) > 0
    assert (np.diff(res.explained) <= 0).all() and 0 < res.explained.sum() <= 100
    assert res.info["voxels_used"] == 400 and res.info["volumes_kept"] == 300
    record = res.record()
    json.dumps(record, allow_nan=False)
    assert "other components" in record["note"]
    assert "orthogonal" in record["explained_variance_definition"]
    assert record["literature"] == "source to be checked"


def test_explained_variance_is_the_parts_own_sum_of_squares():
    data, _maps_, _ = _phantom(200, 2)
    res = ica.decompose(data, TR, None, components=SOURCES)
    y = data.reshape(400, 200)
    y = (y - y.mean(axis=1, keepdims=True)) / y.std(axis=1, keepdims=True)
    for c in range(SOURCES):
        part = np.outer(res.maps[c].ravel(), res.time_courses[0][:, c])
        assert res.explained[c] == pytest.approx(100 * (part**2).sum() / (y**2).sum(), rel=1e-4)


def test_two_joined_scans_with_left_out_volumes():
    one, maps, courses_one = _phantom(260, 3)
    two, _, courses_two = _phantom(170, 4, first=0.028)
    keep_one = np.ones(260, bool)
    keep_one[[0, 1, 2, 50, 51, 200]] = False
    keep_two = np.ones(170, bool)
    keep_two[40:55] = False
    one[..., ~keep_one] = np.nan
    two[..., ~keep_two] = 1e9
    res = ica.decompose({"a": one, "b": two}, TR, None, components=SOURCES,
                        keep={"a": keep_one, "b": keep_two})
    same = ica.decompose([one, two], TR, None, components=SOURCES, keep=[keep_one, keep_two])
    np.testing.assert_array_equal(res.maps, same.maps)
    assert res.info["volumes_kept"] == 254 + 155
    assert res.info["voxels_used"] == 400 and res.info["left_out_nan"] == 0
    for source, c in enumerate(_match(res, maps)):
        assert abs(_r(res.maps[c], maps[source])) > 0.95
        for times, keep, planted in zip(res.time_courses, res.keep,
                                        (courses_one, courses_two)):
            assert np.isnan(times[~keep]).all() and np.isfinite(times[keep]).all()
            assert abs(_r(times[keep, c], planted[keep, source])) > 0.95
    record = res.record()
    assert record["scans"][0]["left_out_volumes"] == [0, 1, 2, 50, 51, 200]
    json.dumps(record, allow_nan=False)
    out = ica.remove(two, res, [0], scan="b")
    np.testing.assert_array_equal(out.data[..., ~keep_two], two[..., ~keep_two])
    assert out.record()["left_out_volumes_unchanged"] == list(range(40, 55))
    assert out.record()["scan"] == "b"


def test_removing_a_planted_noise_source(request):
    data, maps, courses = _phantom(300, 5)
    keep = np.ones(300, bool)
    keep[100:120] = False
    res = ica.decompose(data, TR, None, components=SOURCES, keep=keep)
    noise = 2
    component = _match(res, maps)[noise]
    before = data.copy()
    out = ica.remove(data, res, [component, component])
    np.testing.assert_array_equal(data, before)
    assert out.data is not data and out.data.dtype == data.dtype
    np.testing.assert_array_equal(out.data[..., ~keep], data[..., ~keep])
    np.testing.assert_allclose(out.data[..., keep].mean(axis=-1), data[..., keep].mean(axis=-1))
    planted = maps[noise][..., None] * (courses[:, noise] - courses[keep, noise].mean())
    want, got = (data - planted)[..., keep], out.data[..., keep]
    r = _r(got - got.mean(axis=-1, keepdims=True), want - want.mean(axis=-1, keepdims=True))
    rms = float(np.sqrt(((got - want) ** 2).mean()))
    planted_rms = float(np.sqrt((planted[maps[noise] > 0] ** 2).mean()))
    line = ("I5 noise removal: r %.5f with the series without the source, rms difference %.4f "
            "(noise sd %.2f, planted rms in its voxels %.3f)" % (r, rms, NOISE_SD, planted_rms))
    _last_line(request, line)
    assert r > 0.99, line
    assert rms < 0.1 * planted_rms, line
    record = out.record()
    assert record["number_removed"] == 1 and record["removed"] == [component]
    json.dumps(record, allow_nan=False)
    whole = ica.remove(data.astype(np.float32), res, range(SOURCES))
    assert whole.data.dtype == np.float32 and whole.record()["number_removed"] == SOURCES


def test_same_seed_identical_other_seed_same_components():
    data, maps, _ = _phantom(300, 6)
    a = ica.decompose(data, TR, None, components=SOURCES, seed=3)
    b = ica.decompose(data, TR, None, components=SOURCES, seed=3)
    np.testing.assert_array_equal(a.maps, b.maps)
    np.testing.assert_array_equal(a.time_courses[0], b.time_courses[0])
    np.testing.assert_array_equal(a.explained, b.explained)
    assert a.record() == b.record()
    other = ica.decompose(data, TR, None, components=SOURCES, seed=11)
    for c, d in zip(_match(a, maps), _match(other, maps)):
        assert _r(a.maps[c], other.maps[d]) > 0.99
        assert _r(a.time_courses[0][:, c], other.time_courses[0][:, d]) > 0.99


def test_left_out_voxels():
    data, _, _ = _phantom(100, 7)
    data[9, 9, 0] = 5.0
    data[9, 9, 1, 3] = np.nan
    mask = np.ones(SHAPE, bool)
    mask[9, 9, 3] = False
    res = ica.decompose(data, TR, mask, components=SOURCES)
    assert res.info["mask_voxels"] == 399 and res.info["voxels_used"] == 397
    assert res.info["left_out_nan"] == 1 and res.info["left_out_constant"] == 1
    for at in ((9, 9, 0), (9, 9, 1), (9, 9, 3)):
        assert not res.voxels[at] and np.isnan(res.maps[(slice(None),) + at]).all()
    out = ica.remove(data, res, [0])
    for at in ((9, 9, 0), (9, 9, 1), (9, 9, 3)):
        np.testing.assert_array_equal(out.data[at], data[at])


def test_refusals():
    data, _, _ = _phantom(40, 8)
    for components in (1, 40, 2.5):
        with pytest.raises(ValueError, match="from 2 to 39"):
            ica.decompose(data, TR, None, components=components)
    long = np.random.default_rng(0).standard_normal((5, 5, 5, 150))
    with pytest.raises(ValueError, match="from 2 to 100"):
        ica.decompose(long, TR, None, components=101)
    keep = np.zeros(40, bool)
    keep[:2] = True
    with pytest.raises(ValueError, match="from 2 to 1"):
        ica.decompose(data, TR, None, components=2, keep=keep)
    # each scan is centered on its own: k - 1 components exceed the dimensions of two scans
    with pytest.raises(ValueError, match="dimensions"):
        ica.decompose([data[..., :10], data[..., 10:20]], TR, None, components=19)
    few = np.zeros(SHAPE, bool)
    few[0, 0] = True
    with pytest.raises(ValueError, match="voxels"):
        ica.decompose(data, TR, few, components=4)
    for bad in ({"tr": 0}, {"seed": -1}, {"keep": np.ones(39, bool)}, {"mask": few[0]}):
        kwargs = dict(tr=TR, mask=None, components=2)
        kwargs.update(bad)
        with pytest.raises(ValueError):
            ica.decompose(data, **kwargs)
    with pytest.raises(ValueError, match="same grid"):
        ica.decompose([data, data[:5]], TR, None, components=2)
    with pytest.raises(ValueError):
        ica.decompose([], TR, None)

    # 40 volumes do not separate the fourth source from the noise; remove() needs a result
    data, _, _ = _phantom(100, 8)
    res = ica.decompose(data, TR, None, components=SOURCES)
    with pytest.raises(ValueError, match="no noise component"):
        ica.remove(data, res, [])
    for noise in ([SOURCES], [-1], [0.5]):
        with pytest.raises(ValueError, match="component numbers"):
            ica.remove(data, res, noise)
    with pytest.raises(ValueError, match="shape"):
        ica.remove(data[..., 1:], res, [0])
    with pytest.raises(ValueError, match="scan"):
        ica.remove(data, res, [0], scan=1)
    short = ica.decompose([data, data[..., :4]], TR, None, components=SOURCES)
    with pytest.raises(ValueError, match="cannot be fitted"):
        ica.remove(data[..., :4], short, [0], scan=1)


def test_no_convergence_gives_an_error(monkeypatch):
    data, _, _ = _phantom(100, 9)
    monkeypatch.setattr(ica, "_MAX_ITERATIONS", 2)
    monkeypatch.setattr(ica, "_TOLERANCE", -1.0)
    with pytest.raises(ica.NotConverged, match="2 iterations, last change") as error:
        ica.decompose(data, TR, None, components=SOURCES)
    assert error.value.iterations == 2 and np.isfinite(error.value.change)


def test_pure_noise_converges_or_refuses():
    data = np.random.default_rng(10).standard_normal((8, 8, 4, 100))
    try:
        res = ica.decompose(data, TR, None, components=10)
    except ica.NotConverged as error:
        assert error.iterations == 1000 and error.change >= 1e-4
    else:
        assert np.isfinite(res.maps).all() and res.info["last_change"] < 1e-4


def test_progress_and_cancel():
    data, _, _ = _phantom(100, 11)
    seen = []
    res = ica.decompose(data, TR, None, components=SOURCES,
                        progress=lambda label, f: seen.append(f))
    assert seen[-1] == 1.0 and seen == sorted(seen)
    seen.clear()
    ica.remove(data, res, [0], progress=lambda label, f: seen.append(f))
    assert seen[-1] == 1.0
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        ica.decompose(data, TR, None, components=SOURCES, cancel=stop)
    with pytest.raises(Cancelled):
        ica.remove(data, res, [0], cancel=stop)


def test_full_size_time_and_memory(request):
    rng = np.random.default_rng(12)
    data = rng.standard_normal((96, 96, 24, 900), dtype=np.float32)
    mask = np.zeros(data.shape[:3], bool)
    mask[:48, :48] = True
    where = np.nonzero(mask)
    t = np.arange(900) * TR
    for i in range(20):
        course = np.sin(2 * np.pi * (0.012 + 0.004 * i) * t + i).astype(np.float32)
        index = tuple(w[2000 * i : 2000 * i + 1500] for w in where)
        data[index] += 2.0 * course
    start = time.process_time()
    res = ica.decompose(data, TR, mask, components=20)
    seconds = time.process_time() - start
    del res
    tracemalloc.start()
    res = ica.decompose(data, TR, mask, components=20)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    output = res.maps.nbytes + res.time_courses[0].nbytes
    megabytes = (peak - output) / 1e6
    tracemalloc.start()
    out = ica.remove(data, res, [0, 1])
    remove_megabytes = (tracemalloc.get_traced_memory()[1] - out.data.nbytes) / 1e6
    tracemalloc.stop()
    line = ("I6 ica 96x96x24x900, %d voxels, 20 components: %.1f s CPU, %.0f MB besides input "
            "and output, %d iterations (remove: %.0f MB)"
            % (res.info["voxels_used"], seconds, megabytes, res.info["iterations"],
               remove_megabytes))
    _last_line(request, line)
    assert res.info["voxels_used"] == 55296
    assert seconds < 120, line
    assert megabytes < 1000 and remove_megabytes < 1000, line
