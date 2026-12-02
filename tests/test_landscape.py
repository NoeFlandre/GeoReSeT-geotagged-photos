import polars as pl

from georeset_photos import landscape
from georeset_photos.manifest import MANIFEST_COLUMNS

SUBSET = pl.DataFrame(
    {
        "photo_id": [7, 8, 7],
        "latitude": [45.0, -3.5, 45.0],
        "longitude": [6.0, 20.25, 6.1],
        "observed_on": ["2024-05-01", "2023-01-02", "2024-05-01"],
        "license": ["CC0", "CC-BY-NC", "CC0"],
        "url_medium": ["https://x/7/medium.jpg", "https://x/8/medium.jpg", "https://x/7/medium.jpg"],
        "h3_cell": [1, 2, 1],
        "cell_rank": [0, 1, 2],
    }
)


def test_unique_photos_keeps_the_first_row_of_each_photo():
    out = landscape.unique_photos(SUBSET)
    assert out["photo_id"].to_list() == [7, 8]
    assert out["longitude"].to_list() == [6.0, 20.25]


def test_landscape_rows_are_manifest_rows_of_the_landscape_source():
    rows = landscape.landscape_rows(SUBSET)
    assert rows.columns == MANIFEST_COLUMNS
    assert rows["origin"].unique().to_list() == ["inaturalist"]
    assert rows["platform"].unique().to_list() == ["inaturalist"]
    assert rows["photo_id"].to_list() == ["7", "8"]
    assert rows["url"].to_list() == ["https://x/7/medium.jpg", "https://x/8/medium.jpg"]
    assert rows["captured_at"].to_list() == ["2024-05-01", "2023-01-02"]
    assert rows["license"].to_list() == ["CC0", "CC-BY-NC"]
    assert rows["cluster_id"].null_count() == 2
    assert rows["scene_id"].null_count() == 2


def test_replace_landscape_rows_keeps_the_other_rows_and_is_idempotent():
    rows = landscape.landscape_rows(SUBSET)
    other = rows.with_columns(origin=pl.lit("raw"), platform=pl.lit("flickr"))
    manifest = pl.concat([rows, other])
    once = landscape.replace_landscape_rows(manifest, landscape.landscape_rows(SUBSET.head(1)))
    assert once.filter(pl.col("origin") == "inaturalist").height == 1
    assert once.filter(pl.col("origin") == "raw").height == 2
    again = landscape.replace_landscape_rows(once, landscape.landscape_rows(SUBSET.head(1)))
    assert again.equals(once)


def test_write_atomic_replaces_the_file_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "manifest.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(path)
    landscape.write_atomic(pl.DataFrame({"a": [2, 3]}), path)
    assert pl.read_parquet(path)["a"].to_list() == [2, 3]
    assert not (tmp_path / "manifest.parquet.tmp").exists()
