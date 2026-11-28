from pathlib import Path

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
LABEL = "the test photos"


def _embedding_file(path: Path, platform: str, ids: list[str], values: list[float]) -> Path:
    """A Parquet file of embeddings, one row per photo id; each vector is filled with the photo's value."""
    vectors = np.array([np.full(DIM, v) for v in values], dtype=np.float32)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
    columns = {"platform": [platform] * len(ids), "photo_id": ids, "embedding": embedding}
    table = pa.table(columns, schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_equal_earth_puts_the_origin_at_the_origin_and_keeps_north_up():
    x, y = maps.equal_earth(np.array([0.0, 90.0, 180.0]), np.array([0.0, 0.0, 0.0]))
    assert x[0] == 0 and y[0] == 0
    assert np.isclose(x[1], x[2] / 2)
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


def test_photos_are_placed_in_resolution_5_cells_from_their_coordinates():
    photos = pl.DataFrame({"photo_id": ["1"], "lat": [48.85], "lon": [2.35]})
    placed = maps.with_h3_cells(photos)
    cell = placed["h3_cell"].to_list()[0]
    assert cell == PARIS and h3_int.get_resolution(cell) == 5
    assert placed["photo_id"].to_list() == ["1"]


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
    assert np.all(rgb[:, 1] == 0)


def test_counts_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([1, 50, 1000]), tmp_path / "counts.png", LABEL)
    assert path.read_bytes()[:8] == PNG


def test_counts_map_with_equal_counts_still_draws(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([7.0, 7.0, 7.0]), tmp_path / "counts.png", LABEL)
    assert path.read_bytes()[:8] == PNG


def test_pca_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    means = np.random.default_rng(1).normal(size=(3, DIM))
    path = maps.pca_map(cells, means, tmp_path / "pca.png", LABEL)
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


def test_dense_cells_keeps_only_the_photos_of_cells_with_the_minimum(hub_root):
    photos = pl.DataFrame(
        {
            "photo_id": [str(i) for i in range(maps.MIN_PER_CELL + 1)],
            "h3_cell": [PARIS] * maps.MIN_PER_CELL + [TOKYO],
        }
    ).with_columns(pl.col("h3_cell").cast(pl.UInt64))
    kept = maps.dense_cells(photos)
    assert kept["h3_cell"].unique().to_list() == [PARIS]
    assert kept.height == maps.MIN_PER_CELL


def test_cell_means_averages_the_embeddings_of_each_cell(tmp_path, hub_root):
    files = {
        f"{OUT_PREFIX}part-00000.parquet": _embedding_file(
            tmp_path / "a.parquet", LANDSCAPE, ["1", "2", "3"], [1.0, 3.0, 5.0]
        ),
        f"{OUT_PREFIX}part-00001.parquet": _embedding_file(tmp_path / "b.parquet", LANDSCAPE, ["9"], [9.0]),
    }
    api = FakeHub(hub_root, files)
    ranked = pl.DataFrame({"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO]})
    cells, means = maps.cell_means(api, api, ranked, OUT_PREFIX)
    by_cell = dict(zip(cells.tolist(), means, strict=True))
    assert np.allclose(by_cell[PARIS], 2.0)
    assert np.allclose(by_cell[TOKYO], 5.0)


def test_platform_photos_gives_each_stored_photo_its_cell_and_its_rank_in_the_cell(hub_root, write_table):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {
            "photo_id": ["a", "b", "c", "d"],
            "lat": [48.85, 48.85, 35.68, None],
            "lon": [2.35, 2.35, 139.69, 1.0],
        },
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    photos = maps.platform_photos(api, api, "flickr").sort("photo_id")
    assert photos.select("photo_id", "h3_cell", "cell_rank").rows() == [
        ("a", PARIS, 0),
        ("b", PARIS, 1),
        ("c", TOKYO, 0),
    ]


def test_platform_photos_of_a_source_without_shards_is_empty(hub_root):
    api = FakeHub(hub_root)
    photos = maps.platform_photos(api, api, "kartaview")
    assert photos.height == 0
    assert {"photo_id", "h3_cell", "cell_rank"} <= set(photos.columns)


def test_subset_maps_writes_the_counts_and_the_pca_map_of_one_subset(hub_root, tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(maps, "MIN_PER_CELL", 1)
    files = {
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "e.parquet", "flickr", ["1", "2", "3"], [1.0, 3.0, 5.0]
        )
    }
    api = FakeHub(hub_root, files)
    photos = pl.DataFrame(
        {"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO], "cell_rank": [0, 1, 0]}
    )
    uploads = maps.subset_maps(api, api, "flickr", photos, "embeddings/flickr/", LABEL)
    assert [name for _, name in uploads] == ["assets/flickr_counts.png", "assets/flickr_pca.png"]
    assert all(path.read_bytes()[:8] == PNG for path, _ in uploads)


def test_subset_uploads_maps_the_landscape_subset_then_each_platform(
    hub_root, tmp_path, monkeypatch, write_table
):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(maps, "MIN_PER_CELL", 1)
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet", {"photo_id": ["1"], "lat": [48.85], "lon": [2.35]}
    )
    files = {
        f"{OUT_PREFIX}part-00000.parquet": _embedding_file(tmp_path / "l.parquet", LANDSCAPE, ["1"], [1.0]),
        "data/flickr/shard-00001.parquet": shard,
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "f.parquet", "flickr", ["1"], [2.0]
        ),
    }
    api = FakeHub(hub_root, files)
    subset = pl.DataFrame(
        {
            "photo_id": ["1"],
            "latitude": [48.85],
            "longitude": [2.35],
            "observed_on": ["2024-01-01"],
            "license": ["cc-by"],
            "url_medium": ["https://example.org/1.jpg"],
            "h3_cell": [PARIS],
            "cell_rank": [0],
        }
    )
    uploads = maps.subset_uploads(api, api, subset, platforms=("flickr",))
    assert [name for _, name in uploads] == [
        "assets/inaturalist_counts.png",
        "assets/inaturalist_pca.png",
        "assets/flickr_counts.png",
        "assets/flickr_pca.png",
    ]
    assert all(path.read_bytes()[:8] == PNG for path, _ in uploads)


def test_platform_photos_gives_the_cell_an_unsigned_integer_type(hub_root, write_table):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet", {"photo_id": ["a"], "lat": [48.85], "lon": [2.35]}
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    assert maps.platform_photos(api, api, "flickr").schema["h3_cell"] == pl.UInt64


def test_subset_maps_names_its_subset_in_both_captions(hub_root, tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(maps, "MIN_PER_CELL", 1)
    captions: list[str] = []
    monkeypatch.setattr(maps, "_caption", lambda fig, text: captions.append(text))
    files = {
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "e.parquet", "flickr", ["1", "2", "3"], [1.0, 3.0, 5.0]
        )
    }
    api = FakeHub(hub_root, files)
    photos = pl.DataFrame(
        {"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO], "cell_rank": [0, 1, 0]}
    ).with_columns(pl.col("h3_cell").cast(pl.UInt64))
    maps.subset_maps(api, api, "flickr", photos, "embeddings/flickr/", LABEL)
    assert len(captions) == 2
    assert all(LABEL in text for text in captions)


def test_subset_uploads_passes_each_subset_its_label_and_typed_photos(hub_root, write_table, monkeypatch):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet", {"photo_id": ["1"], "lat": [48.85], "lon": [2.35]}
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    seen: list[tuple] = []

    def record(api_, fs_, name, photos, prefix, label):
        ids = photos["photo_id"].to_list()
        seen.append((name, label, photos.schema["photo_id"], photos.schema["h3_cell"], ids))
        return []

    monkeypatch.setattr(maps, "subset_maps", record)
    subset = pl.DataFrame(
        {
            "photo_id": [1],
            "latitude": [48.85],
            "longitude": [2.35],
            "observed_on": ["2024-01-01"],
            "license": ["cc-by"],
            "url_medium": ["https://example.org/1.jpg"],
            "h3_cell": [PARIS],
            "cell_rank": [0],
        }
    )
    maps.subset_uploads(api, api, subset, platforms=("flickr",))
    assert seen == [
        (LANDSCAPE, maps.LANDSCAPE_LABEL, pl.String, pl.UInt64, ["1"]),
        ("flickr", "the flickr photos", pl.String, pl.UInt64, ["1"]),
    ]


def test_every_platform_of_the_dataset_gets_its_two_maps():
    from recovery.schema import EXTRA_SOURCES, SOURCES

    assert set(maps.PLATFORMS) == {source for source in (*SOURCES, *EXTRA_SOURCES) if source != LANDSCAPE}
    assert {"wikimedia", "wildobs", "wildlife_insights"} <= set(maps.PLATFORMS)


def test_the_maps_command_takes_one_subset_at_a_time():
    assert maps._parser().parse_args(["--source", "wildobs"]).source == "wildobs"
    assert maps._parser().parse_args([]).source is None


def test_counts_caption_says_per_h3_cell_once_for_the_landscape_subset():
    assert maps.counts_caption(maps.LANDSCAPE_LABEL).count("per H3 cell") == 1


def test_photo_pca_caption_describes_the_resolution_5_average_of_all_photos():
    text = maps.photo_pca_caption("the flickr photos")
    assert "resolution 5" in text and "resolution 4" not in text and "first 50" not in text
