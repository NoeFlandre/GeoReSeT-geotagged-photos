import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import maps
from recovery.embed import DIM, SCHEMA
from recovery.landscape_embeddings import OUT_PREFIX
from recovery.schema import LANDSCAPE

PARIS = h3_int.latlng_to_cell(48.85, 2.35, 5)
LYON = h3_int.latlng_to_cell(45.76, 4.83, 5)
TOKYO = h3_int.latlng_to_cell(35.68, 139.69, 5)
PNG = b"\x89PNG\r\n\x1a\n"


def test_equal_earth_puts_the_origin_at_the_origin_and_keeps_north_up():
    x, y = maps.equal_earth(np.array([0.0, 90.0, 180.0]), np.array([0.0, 0.0, 0.0]))
    assert x[0] == 0 and y[0] == 0
    assert np.isclose(x[1], x[2] / 2)  # on the equator, x is proportional to longitude
    _, north = maps.equal_earth(np.array([0.0]), np.array([45.0]))
    assert north[0] > 0


def test_cell_rings_draws_one_ring_per_cell():
    rings, owners = maps.cell_rings(np.array([PARIS, TOKYO], dtype=np.uint64))
    assert owners.tolist() == [0, 1]
    assert len(rings) == 2 and rings[0].shape[1] == 2


def test_cell_rings_draws_a_cell_across_the_antimeridian_on_both_sides(monkeypatch):
    boundary = [(0.0, 179.0), (0.0, -179.0), (1.0, -179.0), (1.0, 179.0)]
    monkeypatch.setattr(maps.h3_int, "cell_to_boundary", lambda cell: boundary)
    rings, owners = maps.cell_rings(np.array([PARIS], dtype=np.uint64))
    assert owners.tolist() == [0, 0]
    assert len(rings) == 2


def test_display_means_averages_the_children_of_each_parent():
    parent = h3_int.cell_to_parent(PARIS, 4)
    children = sorted(h3_int.cell_to_children(parent, 5))[:2]
    tokyo_parent = h3_int.cell_to_parent(TOKYO, 4)
    keys, means = maps.display_means(
        np.array([children[0], children[1], TOKYO], dtype=np.uint64), np.array([1.0, 3.0, 10.0])
    )
    assert dict(zip(keys.tolist(), means[:, 0].tolist(), strict=True)) == {parent: 2.0, tokyo_parent: 10.0}


def test_display_means_keeps_every_column_of_the_values():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    keys, means = maps.display_means(np.array([PARIS, PARIS], dtype=np.uint64), values)
    assert keys.tolist() == [h3_int.cell_to_parent(PARIS, 4)]
    assert means.tolist() == [[2.0, 3.0]]


def test_principal_axes_are_orthonormal_and_follow_the_largest_variance():
    matrix = np.random.default_rng(0).normal(size=(2000, 6)) * np.array([10, 5, 1, 1, 1, 1])
    mean, axes = maps.principal_axes(matrix, components=3)
    assert axes.shape == (6, 3)
    assert np.allclose(axes.T @ axes, np.eye(3), atol=1e-8)
    assert abs(axes[0, 0]) > 0.95
    assert np.allclose(mean, matrix.mean(axis=0))


def test_rgb_from_scores_scales_each_column_to_the_unit_interval():
    scores = np.column_stack([np.linspace(-5, 5, 101), np.full(101, 2.0)])
    rgb = maps.rgb_from_scores(scores)
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert rgb[0, 0] == 0 and rgb[-1, 0] == 1
    assert np.all(rgb[:, 1] == 0)  # a constant column has no spread: it stays at 0


def test_counts_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([1, 50, 1000]), tmp_path / "counts.png")
    assert path.read_bytes()[:8] == PNG


def test_counts_map_with_equal_counts_still_draws(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([7.0, 7.0, 7.0]), tmp_path / "counts.png")
    assert path.read_bytes()[:8] == PNG


def test_pca_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    means = np.random.default_rng(1).normal(size=(3, DIM))
    path = maps.pca_map(cells, means, tmp_path / "pca.png")
    assert path.read_bytes()[:8] == PNG


def test_polygons_projects_the_outer_ring_of_each_polygon_and_multipolygon():
    geojson = {
        "features": [
            {
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 0]], [[1, 1], [2, 1], [2, 2], [1, 1]]],
                }
            },
            {
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[20, 0], [30, 0], [30, 10], [20, 0]]],
                        [[[40, 0], [50, 0], [50, 10], [40, 0]]],
                    ],
                }
            },
        ]
    }
    polygons = maps._polygons(geojson)
    assert len(polygons) == 3
    assert all(polygon.shape[1] == 2 for polygon in polygons)


def test_land_and_extent_draw_the_land_over_the_world():
    _, ax = maps._figure()
    maps._land(ax)
    maps._extent(ax)
    assert len(ax.collections) == 1
    left, right = ax.get_xlim()
    assert left < 0 < right


def test_cell_means_averages_the_embeddings_of_each_cell(tmp_path, hub_root):
    def part(name, ids, values):
        vectors = np.array([np.full(DIM, v) for v in values], dtype=np.float32)
        embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
        table = pa.table(
            {"platform": [LANDSCAPE] * len(ids), "photo_id": ids, "embedding": embedding}, schema=SCHEMA
        )
        pq.write_table(table, tmp_path / name)
        return tmp_path / name

    files = {
        f"{OUT_PREFIX}part-00000.parquet": part("a.parquet", ["1", "2", "3"], [1.0, 3.0, 5.0]),
        f"{OUT_PREFIX}part-00001.parquet": part("b.parquet", ["9"], [9.0]),  # not in the ranked photos
    }
    api = FakeHub(hub_root, files)
    ranked = pl.DataFrame({"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO]})
    cells, means = maps.cell_means(api, api, ranked)
    by_cell = dict(zip(cells.tolist(), means, strict=True))
    assert np.allclose(by_cell[PARIS], 2.0)
    assert np.allclose(by_cell[TOKYO], 5.0)
