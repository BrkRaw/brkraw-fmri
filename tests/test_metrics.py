from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from brkraw_fmri import metrics
from brkraw_fmri.preprocess import fill_left_out, smooth, used_volumes


def test_alff_sine_and_falff():
    tr, nt = 1.0, 200
    t = np.arange(nt) * tr
    data = np.zeros((3, 3, 3, nt))
    data[1, 1, 1] = 2 * np.sin(2 * np.pi * 0.05 * t)  # 10 cycles, in band
    data[0, 0, 0] = np.sin(2 * np.pi * 0.3 * t)  # out of band
    a = metrics.alff(data, tr)
    fa = metrics.falff(data, tr)
    assert a[1, 1, 1] > 10 * a[0, 0, 0]
    assert fa[1, 1, 1] == pytest.approx(1.0, abs=1e-6)
    assert fa[0, 0, 0] < 1e-6
    mask = np.zeros((3, 3, 3), bool)
    mask[1, 1, 1] = True
    assert metrics.alff(data, tr, mask=mask)[0, 0, 0] == 0


def test_reho_identical_vs_independent():
    rng = np.random.default_rng(0)
    nt = 100
    base = rng.standard_normal(nt)
    same = np.broadcast_to(base, (5, 5, 5, nt)).copy()
    same = same * rng.uniform(1, 2, (5, 5, 5, 1)) + 10.0  # monotone: ranks unchanged
    ind = rng.standard_normal((5, 5, 5, nt))
    assert metrics.reho(same, None, 27)[2, 2, 2] == pytest.approx(1.0, abs=1e-9)
    assert metrics.reho(ind, None, 27)[2, 2, 2] < 0.2
    for nb in (7, 19):
        assert metrics.reho(same, None, nb)[2, 2, 2] == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        metrics.reho(same, None, 5)


def test_fc_strength_planted_cluster():
    rng = np.random.default_rng(1)
    nt = 150
    data = rng.standard_normal((4, 4, 2, nt))
    common = rng.standard_normal(nt)
    data[:2, :2, 0] += 3 * common
    mask = np.ones((4, 4, 2), bool)
    s = metrics.fc_strength(data, mask)
    assert s[0, 0, 0] > s[3, 3, 1] + 0.05
    st = metrics.fc_strength(data, mask, threshold=0.5)
    assert st[0, 0, 0] > 1.0
    assert st[3, 3, 1] < 0.5


def test_seed_correlation():
    rng = np.random.default_rng(2)
    nt = 100
    seed = rng.standard_normal(nt)
    data = rng.standard_normal((2, 2, 2, nt))
    data[0, 0, 0] = seed
    data[1, 0, 0] = -seed
    r = metrics.seed_correlation(data, seed, fisher=False)
    assert r[0, 0, 0] == pytest.approx(1.0)
    assert r[1, 0, 0] == pytest.approx(-1.0)
    assert metrics.seed_correlation(data, seed)[0, 0, 0] > 5


def test_roi_and_matrix():
    rng = np.random.default_rng(3)
    nt = 120
    a = rng.standard_normal(nt)
    b = rng.standard_normal(nt)
    data = np.zeros((2, 2, 2, nt))
    labels = np.zeros((2, 2, 2), int)
    labels[0, 0, 0] = 1
    labels[0, 0, 1] = 1
    labels[1, 0, 0] = 2
    labels[1, 1, 1] = 3
    data[0, 0, 0] = a
    data[0, 0, 1] = a
    data[1, 0, 0] = a + 0.01 * b
    data[1, 1, 1] = b
    ts = metrics.roi_timeseries(data, labels)
    assert sorted(ts) == [1, 2, 3]
    assert np.allclose(ts[1], a)
    m, labs = metrics.connectivity_matrix(ts, fisher=False)
    assert labs == [1, 2, 3]
    assert np.allclose(np.diag(m), 1) and np.allclose(m, m.T)
    assert m[0, 1] > 0.99 and abs(m[0, 2]) < 0.4
    mz, _ = metrics.connectivity_matrix(ts)
    assert mz[0, 1] > 3 and np.all(np.diag(mz) == 0)


def _fc_case():
    rng = np.random.default_rng(1)
    nt = 80
    a = rng.standard_normal(nt)
    data = rng.standard_normal((4, 4, 2, nt)) * 0.01 + 5.0
    labels = np.zeros((4, 4, 2), int)
    labels[0, 0, 0], labels[1, 0, 0] = 1, 2
    labels[2, 0, 0], labels[3, 0, 0] = 3, 4
    data[0, 0, 0] = 5.0 + a
    data[1, 0, 0] = 7.0 + 2.0 * a  # same signal as label 1
    data[2, 0, 0] = 5.0 - a  # anti-correlated with label 1
    data[3, 0, 0] = 9.0  # constant
    return data, labels


def test_fc_matrix_same_anti_and_constant_label():
    data, labels = _fc_case()
    r, used = metrics.fc_matrix(data, labels, None, False)
    assert used == [1, 2, 3]  # the constant label 4 is dropped
    assert r.shape == (3, 3)
    assert r[0, 1] == pytest.approx(1.0, abs=1e-9)
    assert r[0, 2] == pytest.approx(-1.0, abs=1e-9)
    assert np.allclose(np.diag(r), 1.0) and np.allclose(r, r.T)
    series, skipped = metrics.label_timeseries(data, labels, None)
    assert skipped == [(4, "constant time course")] and sorted(series) == [1, 2, 3]


def test_fc_matrix_fisher_and_mask():
    data, labels = _fc_case()
    z, used = metrics.fc_matrix(data, labels, None, True)
    assert np.isnan(np.diag(z)).all() and np.isfinite(z[0, 2])
    assert z[0, 1] > 5 and z[0, 2] < -5
    mask = np.ones(labels.shape, bool)
    mask[2, 0, 0] = False  # label 3 has no voxel inside the mask
    _r, used = metrics.fc_matrix(data, labels, mask, False)
    assert used == [1, 2]


# ---- the maps by blocks (M1 to M7): the same values as the earlier code, little memory

_SHAPE, _NT = (7, 6, 5), 40


def _block_case(kind, tmp_path):
    rng = np.random.default_rng(11)
    series = rng.standard_normal(_SHAPE + (_NT,)) * 20.0 + 500.0
    mask = rng.random(_SHAPE) < 0.6
    mask[:, :, 3] = False  # a slice without a voxel of the mask
    mask[1, 1, 1] = mask[2, 2, 2] = True
    series[2, 2, 2] = 50.0  # constant voxel
    labels = rng.integers(0, 4, _SHAPE)
    labels[~mask & (labels == 0)] = 4  # label 4 is outside the mask
    assert (labels == 4).any() and not ((labels == 4) & mask).any()
    if kind == "int16":
        data = np.asfortranarray(series.astype(np.int16))
    else:
        series[1, 1, 1, 7] = np.nan
        if kind == "float64":
            data = series
        else:
            path = tmp_path / "series.dat"
            np.memmap(path, np.float32, "w+", shape=series.shape, order="F")[:] = series
            data = np.memmap(path, np.float32, "r", shape=series.shape, order="F")
    seed = rng.standard_normal(_NT)
    return data, mask, labels, seed


def _keep_case():
    keep = np.ones(_NT, bool)
    keep[[0, 5, 6, 20, _NT - 1]] = False
    return keep


def _same(new, old):
    new, old = np.asarray(new), np.asarray(old)
    assert new.shape == old.shape and new.dtype == old.dtype
    assert np.array_equal(np.isnan(new), np.isnan(old))
    assert np.array_equal(new == 0, old == 0)
    finite = np.isfinite(old)
    assert np.array_equal(new[~finite], old[~finite], equal_nan=True)
    limit = np.maximum(1e-12 * np.abs(old[finite]), 1e-14)
    assert np.all(np.abs(new[finite] - old[finite]) <= limit)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("block", [1, 60_000, None])  # one slice; several slices; as it is
@pytest.mark.parametrize("kind", ["float32-mapped", "float64", "int16"])
@pytest.mark.parametrize("with_keep", [False, True])
def test_blocks_give_the_values_of_the_earlier_code(tmp_path, monkeypatch, block, kind, with_keep):
    if block is not None:
        monkeypatch.setattr(metrics, "BLOCK_BYTES", block)
    data, mask, labels, seed = _block_case(kind, tmp_path)
    keep = _keep_case() if with_keep else None
    for m in (mask, None):
        info, old_info = {}, {}
        _same(metrics.alff(data, 2.0, mask=m, keep=keep, info=info),
              old_alff(data, 2.0, mask=m, keep=keep, info=old_info))
        assert info == old_info
        _same(metrics.falff(data, 2.0, mask=m, keep=keep), old_falff(data, 2.0, mask=m, keep=keep))
        for nb in (7, 19, 27):
            _same(metrics.reho(data, m, nb, keep), old_reho(data, m, nb, keep))
        got, record = metrics.reho_map(data, m, source="s", fwhm_mm=1.0, voxel_size=(1, 1, 1), keep=keep)
        want, old_record = old_reho_map(data, m, source="s", fwhm_mm=1.0, voxel_size=(1, 1, 1), keep=keep)
        _same(got, want)
        assert record == old_record
        for threshold in (None, 0.1):
            _same(metrics.fc_strength(data, m, threshold, chunk=16, keep=keep),
                  old_fc_strength(data, m, threshold, chunk=16, keep=keep))
        for fisher in (True, False):
            _same(metrics.seed_correlation(data, seed, m, fisher, keep),
                  old_seed_correlation(data, seed, m, fisher, keep))
        series, skipped = metrics.label_timeseries(data, labels, m, keep)
        old_series, old_skipped = old_label_timeseries(data, labels, m, keep)
        assert skipped == old_skipped and list(series) == list(old_series)
        for lab in series:
            _same(series[lab], old_series[lab])
        for fisher_z in (False, True):
            r, used = metrics.fc_matrix(data, labels, m, fisher_z, keep)
            old_r, old_used = old_fc_matrix(data, labels, m, fisher_z, keep)
            assert used == old_used
            _same(r, old_r)
    got, want = metrics.roi_timeseries(data, labels, keep), old_roi_timeseries(data, labels, keep)
    assert list(got) == list(want)
    for lab in got:
        _same(got[lab], want[lab])


def _peak(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_blocks_keep_the_memory_small(tmp_path, monkeypatch):
    shape = (12, 12, 128, 200)
    whole = int(np.prod(shape)) * 8
    assert whole >= 20_000_000
    rng = np.random.default_rng(12)
    path = tmp_path / "series.dat"
    out = np.memmap(path, np.float32, "w+", shape=shape, order="F")
    for t in range(shape[3]):
        out[..., t] = rng.standard_normal(shape[:3])
    out.flush()
    del out
    data = np.memmap(path, np.float32, "r", shape=shape, order="F")
    mask = rng.random(shape[:3]) < 0.7
    labels = rng.integers(0, 5, shape[:3])
    seed = rng.standard_normal(shape[3])
    keep = np.ones(shape[3], bool)
    keep[::9] = False
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1_000_000)
    for kept in (None, keep):
        calls = {
            "alff": lambda: metrics.alff(data, 2.0, mask=mask, keep=kept),
            "falff": lambda: metrics.falff(data, 2.0, mask=mask, keep=kept),
            "reho": lambda: metrics.reho(data, mask, keep=kept),
            "reho_map": lambda: metrics.reho_map(data, mask, source="s", keep=kept),
            "seed_correlation": lambda: metrics.seed_correlation(data, seed, mask, keep=kept),
            "roi_timeseries": lambda: metrics.roi_timeseries(data, labels, kept),
            "label_timeseries": lambda: metrics.label_timeseries(data, labels, mask, kept),
            "fc_matrix": lambda: metrics.fc_matrix(data, labels, mask, keep=kept),
        }
        for name, call in calls.items():
            assert _peak(call) < whole / 4, name
        tenth = rng.random(shape[:3]) < 0.1
        assert _peak(lambda: metrics.fc_strength(data, tenth, keep=kept)) < whole


@pytest.mark.parametrize("threshold", [None, 0.1])
def test_fc_strength_chunks_stay_within_the_block(monkeypatch, threshold):
    # many voxels and few volumes: the series of the mask is small, 512 rows of r are 12 MB
    data = np.random.default_rng(13).standard_normal((20, 15, 10, 8))
    mask = np.ones(data.shape[:3], bool)
    want = old_fc_strength(data, mask, threshold)
    monkeypatch.setattr(metrics, "BLOCK_BYTES", 1_000_000)
    got = []
    peak = _peak(lambda: got.append(metrics.fc_strength(data, mask, threshold)))
    assert peak < 2_000_000  # the block, and the series of the mask and the maps
    np.testing.assert_allclose(got[0], want, rtol=1e-12, atol=1e-14)


# ---- the earlier code of metrics.py (main 4e6f431), a plain copy without docstrings

_EPS = 1e-12


def old_mask3(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if data.ndim != 4:
        raise ValueError("data must be 4D (x, y, z, t)")
    if mask is None:
        return np.ones(data.shape[:3], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError("mask shape does not match data")
    return mask


def old_masked_series(data, m, keep, measure):
    used = used_volumes(keep, data.shape[3], measure)
    ts = data[m]
    return ts if used is None else ts[:, used]


def old_band_amplitudes(data, tr, low, high, mask, keep, info, measure):
    data = np.asarray(data, dtype=float)
    m = old_mask3(data, mask)
    n_t = data.shape[3]
    used_volumes(keep, n_t, measure)
    ts = data[m]  # (nvox, t)
    share = 0.0
    if keep is not None:
        filled, ok = fill_left_out(ts.T, keep)
        filled[:, ~ok] = np.nan
        ts = filled.T
        share = float((~np.asarray(keep)).sum()) / n_t
    if info is not None:
        info["interpolated_share"] = share
    ts = ts - ts.mean(axis=1, keepdims=True)
    amp = np.abs(np.fft.rfft(ts, axis=1)) / n_t
    freqs = np.fft.rfftfreq(n_t, d=tr)
    band = (freqs >= low) & (freqs <= high) & (freqs > 0)
    return m, amp, freqs, band


def old_alff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None, keep=None,
         info=None) -> np.ndarray:
    m, amp, _, band = old_band_amplitudes(data, tr, low, high, mask, keep, info, "alff")
    out = np.zeros(m.shape, dtype=float)
    if band.any():
        out[m] = amp[:, band].mean(axis=1)
    return out


def old_falff(data, tr: float, low: float = 0.01, high: float = 0.1, mask=None, keep=None,
          info=None) -> np.ndarray:
    m, amp, freqs, band = old_band_amplitudes(data, tr, low, high, mask, keep, info, "falff")
    out = np.zeros(m.shape, dtype=float)
    total = amp[:, freqs > 0].sum(axis=1)
    num = amp[:, band].sum(axis=1)
    out[m] = np.where(total > _EPS, num / np.maximum(total, _EPS), 0.0)
    return out


def old_offsets(neighbours: int):
    if neighbours not in (7, 19, 27):
        raise ValueError("neighbours must be 7, 19 or 27")
    max_d2 = {7: 1, 19: 2, 27: 3}[neighbours]
    return [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if i * i + j * j + k * k <= max_d2
    ]


def old_reho(data, mask=None, neighbours: int = 27, keep=None) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    m = old_mask3(data, mask)
    offsets = old_offsets(neighbours)
    ts = old_masked_series(data, m, keep, "reho")
    n = ts.shape[1]
    ranks = np.zeros(m.shape + (n,), dtype=float)
    r = np.argsort(np.argsort(ts, axis=1, kind="stable"), axis=1, kind="stable") + 1.0
    ranks[m] = r
    pm = np.pad(m.astype(float), 1)
    pr = np.pad(ranks, ((1, 1), (1, 1), (1, 1), (0, 0)))
    sx, sy, sz = m.shape
    rsum = np.zeros(m.shape + (n,), dtype=float)
    count = np.zeros(m.shape, dtype=float)
    for i, j, k in offsets:
        sl = (slice(1 + i, 1 + i + sx), slice(1 + j, 1 + j + sy), slice(1 + k, 1 + k + sz))
        rsum += pr[sl]
        count += pm[sl]
    out = np.zeros(m.shape, dtype=float)
    kk = count[m]
    rs = rsum[m]  # (nvox, t)
    rbar = kk * (n + 1) / 2.0
    s = ((rs - rbar[:, None]) ** 2).sum(axis=1)
    denom = kk**2 * (n**3 - n)
    out[m] = np.where(kk >= 2, 12.0 * s / np.maximum(denom, _EPS), 0.0)
    return out


def old_reho_map(series, mask=None, neighbors: int = 27, *, source: str, fwhm_mm: float = 0.0,
             voxel_size=None, keep=None):
    data = np.asarray(series, dtype=float)
    m = old_mask3(data, mask)
    out = old_reho(data, m, neighbors, keep)
    if fwhm_mm > 0:
        if voxel_size is None:
            raise ValueError("smoothing the map needs the voxel size")
        total = smooth(out * m, fwhm_mm, voxel_size)
        weight = smooth(m.astype(float), fwhm_mm, voxel_size)
        out = np.where(m, total / np.where(weight > _EPS, weight, 1.0), 0.0)
    record = {"series": str(source), "neighbors": int(neighbors),
              "smoothing_fwhm_mm": float(max(fwhm_mm, 0.0)),
              "smoothed": "map" if fwhm_mm > 0 else "none"}
    return out, record


def old_zscore(ts: np.ndarray) -> np.ndarray:
    ts = ts - ts.mean(axis=0, keepdims=True)
    sd = np.sqrt((ts**2).sum(axis=0, keepdims=True))
    return np.where(sd > _EPS, ts / np.maximum(sd, _EPS), 0.0)


def old_fisher(r: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(r, -1 + 1e-7, 1 - 1e-7))


def old_fc_strength(data, mask, threshold: float | None = None, chunk: int = 512,
                keep=None) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    m = old_mask3(data, mask)
    z = old_zscore(old_masked_series(data, m, keep, "fc_strength").T)  # (t, nvox)
    nvox = z.shape[1]
    out = np.zeros(m.shape, dtype=float)
    vals = np.zeros(nvox)
    for a in range(0, nvox, chunk):
        r = z[:, a : a + chunk].T @ z  # (c, nvox)
        idx = np.arange(r.shape[0])
        r[idx, a + idx] = 0.0
        if threshold is None:
            vals[a : a + chunk] = r.sum(axis=1) / max(nvox - 1, 1)
        else:
            vals[a : a + chunk] = np.where(r > threshold, r, 0.0).sum(axis=1)
    out[m] = vals
    return out


def old_seed_correlation(data, seed_ts, mask=None, fisher: bool = True, keep=None) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    m = old_mask3(data, mask)
    seed = np.asarray(seed_ts, dtype=float).reshape(-1, 1)
    if seed.shape[0] != data.shape[3]:
        raise ValueError("seed_ts length does not match data")
    ts = old_masked_series(data, m, keep, "seed_correlation")
    used = used_volumes(keep, data.shape[3], "seed_correlation")
    if used is not None:
        seed = seed[used]
    r = (old_zscore(ts.T) * old_zscore(seed)).sum(axis=0)
    if fisher:
        r = old_fisher(r)
    out = np.zeros(m.shape, dtype=float)
    out[m] = r
    return out


def old_region_mean(data, sel, used):
    if used is None:
        return data[sel].mean(axis=0)
    out = np.full(data.shape[3], np.nan)
    out[used] = data[sel][:, used].mean(axis=0)
    return out


def old_roi_timeseries(data, labels, keep=None) -> dict[int, np.ndarray]:
    data = np.asarray(data, dtype=float)
    labels = np.asarray(labels)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    used = used_volumes(keep, data.shape[3], "roi_timeseries")
    out: dict[int, np.ndarray] = {}
    for lab in np.unique(labels):
        if lab == 0:
            continue
        out[int(lab)] = old_region_mean(data, labels == lab, used)
    return out


def old_label_timeseries(data, labels, mask=None, keep=None):
    data = np.asarray(data, dtype=float)
    m = old_mask3(data, mask)
    labels = np.rint(np.asarray(labels)).astype(int)
    if labels.shape != data.shape[:3]:
        raise ValueError("labels shape does not match data")
    used = used_volumes(keep, data.shape[3], "label_timeseries")
    series: dict[int, np.ndarray] = {}
    skipped: list[tuple[int, str]] = []
    for lab in (int(v) for v in np.unique(labels) if v > 0):
        sel = (labels == lab) & m
        if sel.sum() < 1:
            skipped.append((lab, "no voxel inside the mask"))
            continue
        ts = old_region_mean(data, sel, used)
        held = ts if used is None else ts[used]
        if float(np.std(held)) <= 1e-9 * max(abs(float(np.mean(held))), 1.0):
            skipped.append((lab, "constant time course"))
            continue
        series[lab] = ts
    return series, skipped


def old_fc_matrix(data, labels, mask=None, fisher_z: bool = False, keep=None):
    data = np.asarray(data, dtype=float)
    sel = used_volumes(keep, data.shape[-1], "fc_matrix")
    series, _skipped = old_label_timeseries(data, labels, mask, keep)
    used = sorted(series)
    if not used:
        return np.zeros((0, 0)), []
    ts = np.stack([series[k] for k in used], axis=1)
    z = old_zscore(ts if sel is None else ts[sel])
    r = np.clip(z.T @ z, -1.0, 1.0)
    if fisher_z:
        r = old_fisher(r)
        np.fill_diagonal(r, np.nan)
    return r, used
