import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from recovery import landscape_embeddings as le
from recovery.embed import DIM, SCHEMA, normalise
from recovery.hub import CommitBuffer
from recovery.schema import LANDSCAPE


def _source(ids, values) -> pa.Table:
    """A source file as the source dataset stores it: int64 photo ids, float16 embeddings, not normalised."""
    vectors = np.array([np.full(DIM, v) for v in values], dtype=np.float16)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float16()), DIM)
    return pa.table({"photo_id": pa.array(ids, pa.int64()), "embedding": embedding})


def _part(path, ids, values):
    """A part of the landscape embeddings, as this package writes it."""
    vectors = normalise(np.array([np.full(DIM, v) for v in values], dtype=np.float32))
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
    table = pa.table(
        {"platform": [LANDSCAPE] * len(ids), "photo_id": ids, "embedding": embedding}, schema=SCHEMA
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_part_names_round_trip():
    assert le.part_name(3) == "part-00003.parquet"
    assert le.part_number("embeddings/inat_landscape/part-00003.parquet") == 3


def test_float_rows_returns_the_requested_rows_as_float32():
    column = _source([1, 2], [1.0, 2.0])["embedding"]
    rows = le.float_rows(column, [1])
    assert rows.dtype == np.float32 and rows.shape == (1, DIM)
    assert np.allclose(rows, 2.0)


def test_copy_source_file_takes_each_wanted_photo_once_and_normalises_it():
    table = _source([5, 9, 5, 4], [1.0, 2.0, 3.0, 4.0])
    remaining = {5, 9}
    ids, vectors = le.copy_source_file(table, remaining)
    assert ids == ["5", "9"]
    assert remaining == set()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
    assert np.allclose(vectors[0], 1 / np.sqrt(DIM), atol=1e-3)


def test_copy_source_file_with_nothing_wanted_returns_no_rows():
    ids, vectors = le.copy_source_file(_source([1], [1.0]), {2})
    assert ids == [] and vectors.shape == (0, DIM)


def test_parts_write_full_parts_and_the_rest_at_close(tmp_path, monkeypatch, hub_root):
    monkeypatch.setattr(le, "ROWS_PER_SHARD", 2)
    api = FakeHub(hub_root)
    parts = le._Parts(tmp_path / "work", CommitBuffer(api, "test"), first=3)
    parts.add(["1", "2", "3"], normalise(np.ones((3, DIM), dtype=np.float32)))
    parts.close()
    assert parts.count == 3
    assert [path for path, _ in api.uploads] == [
        "embeddings/inat_landscape/part-00003.parquet",
        "embeddings/inat_landscape/part-00004.parquet",
    ]
    assert pq.read_table(hub_root / "embeddings/inat_landscape/part-00003.parquet")[
        "photo_id"
    ].to_pylist() == [
        "1",
        "2",
    ]
    assert pq.read_table(hub_root / "embeddings/inat_landscape/part-00004.parquet")[
        "photo_id"
    ].to_pylist() == ["3"]


def test_parts_close_without_rows_uploads_nothing(tmp_path, hub_root):
    api = FakeHub(hub_root)
    le._Parts(tmp_path / "work", CommitBuffer(api, "test"), first=0).close()
    assert api.uploads == []


def test_copy_files_reads_files_in_order_and_stops_once_all_are_copied(tmp_path, hub_root):
    source = tmp_path / "source"
    source.mkdir()
    for name, table in [
        ("a.parquet", _source([1, 2], [1.0, 2.0])),
        ("b.parquet", _source([3], [3.0])),
        ("c.parquet", _source([4], [4.0])),
    ]:
        pq.write_table(table, source / name)
    opened: list[str] = []

    def open_file(path: str):
        opened.append(path)
        return (source / path).open("rb")

    api = FakeHub(hub_root)
    parts = le._Parts(tmp_path / "work", CommitBuffer(api, "test"), first=0)
    le.copy_files(["a.parquet", "b.parquet", "c.parquet"], open_file, {1, 2, 3}, parts)
    parts.close()
    assert opened == ["a.parquet", "a.parquet", "b.parquet", "b.parquet"]  # ids first, then the copy
    assert parts.count == 3


def test_copy_files_skips_the_embeddings_of_a_file_with_nothing_left(tmp_path, hub_root):
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(_source([1, 2], [1.0, 2.0]), source / "a.parquet")
    pq.write_table(_source([9], [9.0]), source / "b.parquet")
    opened: list[str] = []

    def open_file(path: str):
        opened.append(path)
        return (source / path).open("rb")

    api = FakeHub(hub_root)
    parts = le._Parts(tmp_path / "work", CommitBuffer(api, "test"), first=0)
    le.copy_files(["b.parquet", "a.parquet"], open_file, {1, 2}, parts)
    parts.close()
    assert opened == ["b.parquet", "a.parquet", "a.parquet"]  # b is read for its ids only
    assert parts.count == 2


def test_copied_photos_reads_the_ids_already_in_the_hub(tmp_path, hub_root):
    part = _part(tmp_path / "part.parquet", ["1", "2"], [1.0, 2.0])
    api = FakeHub(hub_root, {"embeddings/inat_landscape/part-00000.parquet": part})
    assert le.copied_photos(api, api) == {1, 2}


def test_run_copies_only_the_missing_photos_and_numbers_new_parts_after_the_old_ones(
    tmp_path, monkeypatch, hub_root
):
    monkeypatch.setattr(le, "ROWS_PER_SHARD", 2)
    source = tmp_path / "source"
    source.mkdir()
    pq.write_table(_source([1, 2, 3, 4, 5], [1.0, 2.0, 3.0, 4.0, 5.0]), source / "s.parquet")
    existing = _part(tmp_path / "old.parquet", ["1"], [1.0])
    api = FakeHub(hub_root, {"embeddings/inat_landscape/part-00000.parquet": existing})

    def open_file(path: str):
        return (source / path).open("rb")

    copied = le.run(api, api, {1, 2, 3, 4, 5}, ["s.parquet"], open_file, tmp_path / "work")
    assert copied == 4
    assert [path for path, _ in api.uploads] == [
        "embeddings/inat_landscape/part-00001.parquet",
        "embeddings/inat_landscape/part-00002.parquet",
    ]
    assert pq.read_table(hub_root / "embeddings/inat_landscape/part-00002.parquet")[
        "photo_id"
    ].to_pylist() == [
        "4",
        "5",
    ]


@pytest.mark.parametrize("name", ["part-00000.parquet", "part-00007.parquet"])
def test_part_number_reads_the_number_from_the_file_name(name):
    assert le.part_number(f"embeddings/inat_landscape/{name}") == int(name[5:10])
