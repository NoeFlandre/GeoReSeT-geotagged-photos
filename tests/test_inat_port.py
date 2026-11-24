import numpy as np
import pyarrow as pa

from recovery import inat_port
from recovery.embed import DIM


def test_the_embedding_table_is_float16_and_scaled_to_unit_length():
    vectors = np.zeros((2, DIM), dtype=np.float32)
    vectors[0, 0] = 3.0
    vectors[0, 1] = 4.0
    table = inat_port.embedding_table(["a", "b"], vectors)
    assert table.schema.field("embedding").type == pa.list_(pa.float16(), DIM)
    rows = np.asarray(table.column("embedding").to_pylist(), dtype=np.float32)
    assert abs(float(np.linalg.norm(rows[0])) - 1.0) < 1e-3
    assert np.all(rows[1] == 0)
    assert table.schema.metadata[b"normalised"] == b"true"


def test_a_photo_of_the_source_becomes_an_index_row_without_an_image():
    source = {
        "photo_id": 123,
        "latitude": 45.5,
        "longitude": 1.25,
        "observed_on": "2020-05-01",
        "license": "CC-BY 4.0",
        "url_medium": "https://static.inaturalist.org/photos/1/medium.jpg",
    }
    row = inat_port.index_row(source)
    assert row["platform"] == "inat_landscape"
    assert row["photo_id"] == "123"
    assert row["status"] == "not stored"
    assert row["url"] == source["url_medium"]
    assert (row["lat"], row["lon"]) == (45.5, 1.25)
    assert row["captured_at"] == "2020-05-01" and row["license"] == "CC-BY 4.0"
    assert row["embedded"] is True


def test_a_table_is_split_into_parts_of_at_most_the_given_rows_and_keeps_every_row():
    table = inat_port.embedding_table([str(i) for i in range(5)], np.ones((5, DIM), dtype=np.float32))
    parts = inat_port.split(table, 2)
    assert [part.num_rows for part in parts] == [2, 2, 1]
    assert sum(part.num_rows for part in parts) == 5


def test_part_names_continue_the_numbering_of_the_existing_parts():
    assert inat_port.part_name(157) == "part-00157.parquet"


def test_photos_already_in_the_dataset_are_left_out_of_the_new_rows():
    table = pa.table({"photo_id": pa.array([1, 2, 3], pa.int64())})
    assert inat_port.new_photo_ids(table, {"2"}) == ["1", "3"]


def test_a_worker_takes_every_nth_source_file_from_its_offset():
    files = [f"embeddings/x/part-{i:05d}.parquet" for i in range(7)]
    assert inat_port.source_slice(files, 1, 3) == [files[1], files[4]]


def test_staged_parts_are_numbered_by_their_source_file_and_split_part():
    assert inat_port.staged_part_name(0, 0) == "part-01000.parquet"
    assert inat_port.staged_part_name(497, 2) == "part-50702.parquet"
