import time

import numpy as np

from brkraw_fmri.clusters import (cluster_timecourses, connected_components,
                                  find_clusters)


def _map():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.1, (20, 20, 10))
    s[2:5, 2:5, 2:5] = 5.0          # 27 voxels
    s[3, 3, 3] = 9.0
    s[10:12, 10:12, 5:7] = 4.0      # 8 voxels
    return s


def test_two_blobs():
    labels, table = find_clusters(_map(), 1.0)
    assert len(table) == 2
    assert table[0]["size"] == 27 and table[1]["size"] == 8
    assert table[0]["peak"] == 9.0 and table[0]["peak_ijk"] == (3, 3, 3)
    assert table[0]["name"] == "cluster01" and table[0]["sign"] == 1
    assert (labels == 1).sum() == 27 and (labels == 2).sum() == 8
    assert "volume_mm3" not in table[0]


def test_volume():
    _, table = find_clusters(_map(), 1.0, voxel_size=(2, 2, 2))
    assert table[0]["volume_mm3"] == 27 * 8


def test_negative_blob():
    s = _map()
    s[15:18, 15:18, 1:3] = -6.0
    _, table = find_clusters(s, 1.0)
    neg = [t for t in table if t["sign"] == -1]
    assert len(neg) == 1 and neg[0]["size"] == 18 and neg[0]["peak"] == -6.0
    _, table1 = find_clusters(s, 1.0, two_sided=False)
    assert all(t["sign"] == 1 for t in table1) and len(table1) == 2


def test_min_size():
    labels, table = find_clusters(_map(), 1.0, min_size=10)
    assert len(table) == 1 and labels.max() == 1


def test_connectivity():
    m = np.zeros((4, 4, 4), bool)
    m[1, 1, 1] = m[2, 2, 2] = True
    assert connected_components(m, 26)[1] == 1
    assert connected_components(m, 18)[1] == 2
    assert connected_components(m, 6)[1] == 2
    m2 = np.zeros((4, 4, 4), bool)
    m2[1, 1, 1] = m2[2, 2, 1] = True
    assert connected_components(m2, 18)[1] == 1
    assert connected_components(m2, 6)[1] == 2


def test_empty():
    labels, n = connected_components(np.zeros((3, 3, 3), bool))
    assert n == 0 and not labels.any()


def test_timecourses():
    s = _map()
    labels, _ = find_clusters(s, 1.0)
    data = np.random.default_rng(1).normal(size=s.shape + (7,))
    tc = cluster_timecourses(data, labels)
    assert set(tc) == {1, 2}
    for k in (1, 2):
        np.testing.assert_allclose(tc[k], data[labels == k].mean(axis=0))


def test_speed():
    rng = np.random.default_rng(2)
    mask = rng.random((128, 128, 64)) > 0.5
    t0 = time.time()
    labels, n = connected_components(mask, 26)
    # guards against pathological slowness, not node speed
    assert time.time() - t0 < 60
    assert n >= 1 and (labels > 0).sum() == mask.sum()
