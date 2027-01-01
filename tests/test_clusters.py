import time

import numpy as np
import pytest

from brkraw_fmri import analysis, clusters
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


def made_atlas():
    """Regions 1 (x < 6) and 2 (x >= 6) in a 12 x 8 x 8 grid; 0 in the last plane of z."""
    atlas = np.ones((12, 8, 8), dtype=int)
    atlas[6:] = 2
    atlas[..., 7] = 0
    return atlas


def test_a_cluster_over_two_regions_is_one_cluster_per_region():
    z = np.zeros((12, 8, 8))
    z[3:9, 2:5, 2:4] = 5.0
    z[4, 3, 2], z[8, 3, 2] = 7.0, 6.0
    z[0, 0, 7] = 5.0  # in no region
    labels, table, outside = clusters.region_clusters(
        z, 3.0, made_atlas(), {1: "left", 2: "right"}, voxel_size=(1.0, 1.0, 2.0))
    assert outside == 1
    assert [(row["name"], row["region"], row["size"], row["peak"]) for row in table] == [
        ("left", 1, 18, 7.0), ("right", 2, 18, 6.0)]
    assert table[0]["volume_mm3"] == 36.0 and table[0]["largest_part"] == 18
    assert set(np.unique(labels[:6])) == {0, 1} and set(np.unique(labels[6:])) == {0, 2}
    assert labels[0, 0, 7] == 0


def test_parts_below_the_size_go_and_are_never_added_up():
    z = np.zeros((12, 8, 8))
    z[0, 0, 0:3] = z[3, 0, 0:3] = 5.0  # two parts of 3 voxels: 6 together
    z[8:10, 2:4, 2:4] = 5.0  # 8 voxels
    z[11, 7, 0] = 5.0
    atlas = made_atlas()
    labels, table, _ = clusters.region_clusters(z, 3.0, atlas, min_size=5)
    assert [(row["region"], row["size"], row["largest_part"]) for row in table] == [(2, 8, 8)]
    assert not labels[:6].any() and not labels[11, 7, 0]
    labels, table, _ = clusters.region_clusters(z, 3.0, atlas)
    assert [(row["region"], row["size"], row["largest_part"]) for row in table] == [
        (2, 9, 8), (1, 6, 3)]
    assert labels[11, 7, 0] == 1
    # the same by dropping afterwards, with the numbers kept
    dropped, rows = clusters.drop_parts(labels, table, z, 5)
    assert [(row["label"], row["size"], row["peak_ijk"]) for row in rows] == [(1, 8, (8, 2, 2))]
    assert dropped.sum() == 8 and not dropped[11, 7, 0]


def test_both_signs_chosen_regions_and_no_region_left():
    z = np.zeros((12, 8, 8))
    z[1:3, 1:3, 1:3] = 5.0
    z[3:5, 4:6, 4:6] = -5.0
    z[8:10, 2:4, 2:4] = 5.0
    atlas = made_atlas()
    _, table, _ = clusters.region_clusters(z, 3.0, atlas)
    assert sorted((row["region"], row["sign"]) for row in table) == [(1, -1), (1, 1), (2, 1)]
    _, table, _ = clusters.region_clusters(z, 3.0, atlas, two_sided=False, regions=(1,))
    assert [(row["region"], row["sign"]) for row in table] == [(1, 1)]
    labels, table, _ = clusters.region_clusters(z, 3.0, np.zeros(z.shape))  # no atlas voxel
    assert table == [] and not labels.any()


def test_an_atlas_of_another_grid_is_refused():
    with pytest.raises(ValueError, match="the atlas has another grid than the map: 4 x 4 x 4"):
        clusters.region_clusters(np.zeros((12, 8, 8)), 3.0, np.ones((4, 4, 4)))


def test_clusters_by_region_in_the_analysis():
    """K2, K4, K5, K8: the settings, the p of the largest part, and the first way as before."""
    z = np.zeros((12, 8, 8))
    z[1:4, 1:4, 1:4] = 8.0
    z[5, 1, 1] = 8.0  # one voxel of region 1, which is not part of the 27
    z[8:10, 2:4, 2:4] = 8.0
    mask = np.ones(z.shape, dtype=bool)

    def made_of(labels=None, **settings):
        s = analysis.TaskSettings(n_sim=20, **settings)
        return analysis._clusters_of({"a": {"z": z}}, mask, (1.0, 1.0, 1.0), labels,
                                     {1: "left", 2: "right"}, (0.0, 0.0, 0.0), s, {}, None, None)

    out, threshold, size, record = made_of(min_cluster=2)
    labels, table = clusters.find_clusters(z, threshold, min_size=2, voxel_size=(1.0, 1.0, 1.0),
                                           mask=mask)
    np.testing.assert_array_equal(out["a"]["labels"], labels)
    assert out["a"]["table"] == table and "no_region" not in record
    out, _, size, record = made_of(made_atlas(), clusters_by="region")
    rows = out["a"]["table"]
    assert [(row["name"], row["size"], row["largest_part"]) for row in rows] == [
        ("left", 27, 27), ("right", 8, 8)]
    assert all(row["p_fwe"] == 1 / 21 for row in rows) and record["no_region"] == {"a": 0}
    out = made_of(made_atlas(), clusters_by="region", drop_small_parts=False)[0]
    assert out["a"]["table"][0]["size"] == 28
    with pytest.raises(ValueError, match="need atlas labels"):
        made_of(clusters_by="region")


@pytest.mark.parametrize("name, value", [("clusters_by", "atlas"), ("cluster_regions", []),
                                         ("cluster_regions", [0]), ("cluster_regions", "1"),
                                         ("drop_small_parts", 1)])
def test_a_setting_of_the_clusters_that_is_not_one_is_refused(name, value):
    with pytest.raises(ValueError, match=name):
        analysis.TaskSettings(**{name: value})


def test_the_settings_of_the_clusters_come_back():
    base = analysis.TaskSettings()
    assert (base.clusters_by, base.cluster_regions, base.drop_small_parts) == ("voxels", None, True)
    s = analysis.TaskSettings(clusters_by="region", cluster_regions=[4, 2, 4])
    assert s.cluster_regions == (2, 4) and s.as_dict()["cluster_regions"] == [2, 4]
    assert analysis.TaskSettings.from_mapping(s.as_dict()) == s
