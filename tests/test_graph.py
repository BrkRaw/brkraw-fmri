import json
import math
import time

import numpy as np
import pytest

from brkraw_fmri import graph, rest


def _matrix(n, edges, on=0.8, off=-0.1):
    r = np.full((n, n), off)
    for i, j in edges:
        r[i, j] = r[j, i] = on
    np.fill_diagonal(r, 1.0)
    return r


def _clique(nodes):
    return [(i, j) for i in nodes for j in nodes if i < j]


def _edges(n, pairs):
    return graph.binarize(_matrix(n, pairs), threshold=0.5)


def _last_line(request, line):
    """Print ``line`` after the test summary, so that measured numbers end the test log."""
    request.config.add_cleanup(lambda: print(line, flush=True))


def test_two_cliques_joined_by_one_edge():
    pairs = _clique(range(5)) + _clique(range(5, 10)) + [(4, 5)]
    edges = _edges(10, pairs)
    found = graph.measures(edges)
    np.testing.assert_array_equal(found.degree, [4, 4, 4, 4, 5, 5, 4, 4, 4, 4])
    np.testing.assert_allclose(found.clustering, [1, 1, 1, 1, 0.6, 0.6, 1, 1, 1, 1])
    assert found.path_length == pytest.approx(85 / 45)
    assert found.unconnected_share == 0
    part = graph.modules(edges, seed=4)
    np.testing.assert_array_equal(part.labels, [1] * 5 + [2] * 5)
    assert part.n_modules == 2 and part.seed == 4 and part.runs == 20
    assert part.q == pytest.approx(20 / 21 - 0.5)
    assert part.together[0, 4] == 1 and part.together[0, 9] == 0
    for item in (edges, found, part):
        json.dumps(item.record(), allow_nan=False)


def test_ring_star_complete():
    ring = graph.measures(_edges(6, [(i, (i + 1) % 6) for i in range(6)]))
    np.testing.assert_array_equal(ring.degree, 2)
    np.testing.assert_array_equal(ring.clustering, 0)
    assert ring.path_length == pytest.approx(9 / 5)
    star = graph.measures(_edges(6, [(0, i) for i in range(1, 6)]))
    np.testing.assert_array_equal(star.degree, [5, 1, 1, 1, 1, 1])
    assert star.clustering[0] == 0 and np.isnan(star.clustering[1:]).all()
    assert star.path_length == pytest.approx(5 / 3)
    edges = _edges(5, _clique(range(5)))
    full = graph.measures(edges)
    np.testing.assert_array_equal(full.degree, 4)
    np.testing.assert_array_equal(full.clustering, 1)
    assert full.path_length == 1
    part = graph.modules(edges)
    assert part.n_modules == 1 and part.q == pytest.approx(0)


def test_unconnected_pairs_and_module_order():
    edges = _edges(11, _clique(range(4)) + _clique(range(4, 10)))  # node 10 alone
    found = graph.measures(edges)
    assert found.path_length == 1
    assert found.unconnected_share == pytest.approx(1 - (6 + 15) / 55)
    assert found.degree[10] == 0 and np.isnan(found.clustering[10])
    part = graph.modules(edges)
    np.testing.assert_array_equal(part.labels, [2] * 4 + [1] * 6 + [3])


def test_ties_density_and_left_out_pairs():
    r = np.eye(4)
    for (i, j), v in zip(_clique(range(4)), [0.9, 0.5, 0.5, 0.5, -0.2, np.nan]):
        r[i, j] = r[j, i] = v
    edges = graph.binarize(r, density=0.4)  # 2 of 5 valid pairs; three are tied at the cut
    info = edges.info
    assert info["edges"] == 4 and info["valid_pairs"] == 5
    assert info["cut_r"] == 0.5 and info["density_reached"] == pytest.approx(0.8)
    assert info["negative_pairs_left_out"] == 1 and info["pairs_without_value"] == 1
    every = graph.binarize(r, density=1.0)  # the negative pair is never kept
    assert every.info["edges"] == 4 and every.info["density_reached"] == pytest.approx(0.8)
    assert graph.binarize(r, threshold=0.9).info["edges"] == 1
    assert graph.binarize(r, density=0.0).info["edges"] == 0
    with pytest.raises(ValueError):
        graph.binarize(r)
    with pytest.raises(ValueError):
        graph.binarize(r, density=0.1, threshold=0.1)
    with pytest.raises(ValueError):
        graph.binarize(r, density=15)


def test_region_without_value_is_left_out_and_named():
    x = np.random.default_rng(2).standard_normal((100, 4))
    x[:, 1] += x[:, 0]
    x[:, 2] = 3.0
    res = rest.matrix(x)
    edges = graph.binarize(res, density=1.0)
    assert edges.info["regions_without_values"] == ["region 3"]
    assert edges.info["pairs_without_value"] == 3
    found = graph.measures(edges)
    assert math.isnan(found.degree[2]) and math.isnan(found.clustering[2])
    assert np.isfinite(found.degree[[0, 1, 3]]).all()
    part = graph.modules(edges)
    assert part.labels[2] == 0 and np.isnan(part.together[2]).all()
    json.dumps(found.record(), allow_nan=False)
    json.dumps(part.record(), allow_nan=False)


def test_no_edge_is_not_computed():
    edges = graph.binarize(_matrix(4, []), threshold=0.5)
    found = graph.measures(edges)
    assert found.status == graph.NOT_COMPUTED and found.reason == graph.NO_EDGE
    assert np.isnan(found.degree).all() and math.isnan(found.path_length)
    part = graph.modules(edges)
    assert part.status == graph.NOT_COMPUTED and math.isnan(part.q) and part.n_modules == 0
    json.dumps(found.record(), allow_nan=False)
    json.dumps(part.record(), allow_nan=False)


def test_same_seed_same_answer_and_table():
    x = np.random.default_rng(3).standard_normal((80, 30))
    res = rest.matrix(x)
    edges = graph.binarize(res, density=0.2)
    a, b = graph.modules(edges, seed=7), graph.modules(edges, seed=7)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_array_equal(a.together, b.together)
    assert a.q == b.q
    table = graph.over_densities(res, [0.1, 0.2], seed=7)
    assert [row["density_asked"] for row in table.rows] == [0.1, 0.2]
    assert table.rows[1]["q"] == a.q and table.rows[1]["modules"] == a.n_modules
    np.testing.assert_array_equal(table.degree[1], graph.measures(edges).degree)
    json.dumps(table.record(), allow_nan=False)


def test_200_regions_10_densities_time(request):
    r = np.corrcoef(np.random.default_rng(1).standard_normal((300, 200)), rowvar=False)
    start = time.process_time()
    table = graph.over_densities(r, [0.05 * i for i in range(1, 11)])
    seconds = time.process_time() - start
    line = "G5 graph measures 200 regions x 10 densities: %.1f s CPU" % seconds
    _last_line(request, line)
    assert len(table.rows) == 10
    assert seconds < 30, line
