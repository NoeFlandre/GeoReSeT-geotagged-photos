import datetime as dt

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from georeset_photos import inat_index
from georeset_photos.index import INDEX_ROWS_PER_PART

SCHEMA = pa.schema(
    [
        ("origin", pa.large_string()),
        ("platform", pa.large_string()),
        ("photo_id", pa.large_string()),
        ("url", pa.large_string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("captured_at", pa.large_string()),
        ("license", pa.large_string()),
        ("country", pa.large_string()),
        ("continent", pa.large_string()),
        ("url_expires", pa.large_string()),
        ("scene_id", pa.int32()),
        ("cluster_id", pa.int64()),
        ("status", pa.string()),
        ("bytes", pa.int64()),
        ("shard", pa.string()),
        ("embedded", pa.bool_()),
    ]
)


def _batch(photo_ids):
    return pa.RecordBatch.from_pylist(
        [
            {
                "photo_id": str(i),
                "url_medium": f"https://static.inaturalist.org/photos/{i}/medium.jpg",
                "latitude": 1.5,
                "longitude": 2.5,
                "observed_on": dt.date(2020, 1, 2),
                "license": "cc-by",
            }
            for i in photo_ids
        ]
    )


def test_rows_are_listed_for_the_photos_not_in_the_index_with_their_url_and_no_image():
    rows = list(inat_index.new_rows([_batch([1, 2])], known={"2"}))
    assert [row["photo_id"] for row in rows] == ["1"]
    row = rows[0]
    assert row["platform"] == "inaturalist"
    assert row["status"] == "not stored"
    assert row["url"] == "https://static.inaturalist.org/photos/1/medium.jpg"
    assert row["captured_at"] == "2020-01-02"
    assert row["embedded"] is True


def test_known_photo_ids_are_the_inaturalist_rows_of_the_index_under_either_name():
    tables = [
        pa.table({"platform": ["inat_landscape", "inaturalist", "flickr"], "photo_id": ["1", "2", "3"]}),
    ]
    assert inat_index.known_photo_ids(tables) == {"1", "2"}


def test_parts_hold_the_rows_in_the_index_schema_and_are_numbered_from_the_first_number(tmp_path):
    rows = list(inat_index.new_rows([_batch([1, 2, 3, 4, 5])], known=set()))
    written = list(inat_index.write_parts(rows, SCHEMA, tmp_path, first=1000, rows_per_part=2))
    assert [repo for _, repo in written] == [
        "index/part-01000.parquet",
        "index/part-01001.parquet",
        "index/part-01002.parquet",
    ]
    sizes = [pq.read_table(local).num_rows for local, _ in written]
    assert sizes == [2, 2, 1]
    assert pq.read_schema(written[0][0]).names == SCHEMA.names


def test_parts_default_to_the_index_part_size():
    assert inat_index.ROWS_PER_PART == INDEX_ROWS_PER_PART


def test_keep_first_of_each_photo_drops_the_repeats_and_keeps_the_order():
    table = pa.table(
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist"],
            "photo_id": ["1", "2", "1"],
            "url": ["a", "b", "c"],
        }
    )
    out = inat_index.keep_first_of_each_photo(table)
    assert out["photo_id"].to_pylist() == ["1", "2"]
    assert out["url"].to_pylist() == ["a", "b"]


def test_differences_count_the_ids_missing_on_each_side():
    result = inat_index.differences({"1", "2", "3"}, {"2", "3", "4"})
    assert result["in_other_not_index"] == 1
    assert result["in_index_not_other"] == 1
    assert result["sample_in_other_not_index"] == ["4"]
    assert result["sample_in_index_not_other"] == ["1"]


def test_ids_of_keeps_only_the_given_platforms():
    tables = [
        pa.table({"platform": ["inat_landscape", "flickr", "inaturalist"], "photo_id": ["1", "2", "3"]})
    ]
    assert inat_index.ids_of(tables, platforms=("inat_landscape", "inaturalist")) == {"1", "3"}


def test_ids_of_without_platforms_keeps_every_id():
    assert inat_index.ids_of([pa.table({"photo_id": ["7", "8"]})]) == {"7", "8"}


def test_row_counts_count_the_repeated_photo_ids():
    tables = [pa.table({"platform": ["inaturalist", "inaturalist", "flickr"], "photo_id": ["1", "1", "2"]})]
    assert inat_index.row_counts(tables, platforms=("inaturalist",)) == {
        "rows": 2,
        "distinct": 1,
        "repeated": 1,
    }


def test_keep_first_across_parts_drops_a_photo_already_kept_in_an_earlier_part():
    seen: set[tuple[str, str]] = set()
    first = pa.table({"platform": ["inaturalist", "inaturalist"], "photo_id": ["1", "2"]})
    later = pa.table({"platform": ["inaturalist"], "photo_id": ["2"]})
    assert inat_index.keep_first_of_each_photo(first, seen)["photo_id"].to_pylist() == ["1", "2"]
    assert inat_index.keep_first_of_each_photo(later, seen).num_rows == 0


def test_status_split_counts_the_statuses_of_the_stored_photos_and_of_the_others():
    table = pa.table(
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist", "flickr"],
            "photo_id": ["1", "2", "3", "1"],
            "status": ["ok", "not stored", "failed", "ok"],
        }
    )
    assert inat_index.status_split([table], {"1", "3"}) == {
        "stored": {"ok": 1, "failed": 1},
        "not_stored_in_data": {"not stored": 1},
    }


def test_parts_that_fill_exactly_end_without_an_empty_part(tmp_path):
    rows = list(inat_index.new_rows([_batch([1, 2, 3, 4])], known=set()))
    written = list(inat_index.write_parts(rows, SCHEMA, tmp_path, first=1000, rows_per_part=2))
    assert [repo for _, repo in written] == ["index/part-01000.parquet", "index/part-01001.parquet"]


def test_refuse_existing_passes_when_no_part_from_the_first_number_exists():
    inat_index._refuse_existing(["index/part-00000.parquet", "index/part-00062.parquet"])


def test_refuse_existing_stops_when_a_part_from_the_first_number_on_exists():
    first = f"index/part-{inat_index.FIRST_PART:05d}.parquet"
    with pytest.raises(SystemExit, match="already exist"):
        inat_index._refuse_existing(["index/part-00000.parquet", first])

