import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from recovery import embed, precision


def _float32_table(vectors):
    flat = np.asarray(vectors, dtype=np.float32).reshape(-1)
    return pa.table(
        {
            "platform": ["flickr"] * len(vectors),
            "photo_id": [str(n) for n in range(len(vectors))],
            "embedding": pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32()), embed.DIM),
        },
        schema=embed.SCHEMA,
    )


def test_to_float16_keeps_the_rows_and_stores_unit_float16_vectors():
    vectors = np.zeros((2, embed.DIM), dtype=np.float32)
    vectors[0, 0] = 3.0
    vectors[0, 1] = 4.0
    vectors[1, 2] = 2.0
    converted = precision.to_float16(_float32_table(vectors))
    assert converted.column("platform").to_pylist() == ["flickr", "flickr"]
    assert converted.column("photo_id").to_pylist() == ["0", "1"]
    assert converted.schema.field("embedding").type == pa.list_(pa.float16(), embed.DIM)
    stored = converted.column("embedding").combine_chunks().flatten().to_numpy().reshape(-1, embed.DIM)
    assert stored.dtype == np.float16
    assert stored[0, :2] == pytest.approx([0.6, 0.8], abs=1e-3)
    assert np.linalg.norm(stored.astype(np.float32), axis=1) == pytest.approx([1.0, 1.0], abs=1e-3)


def test_to_float16_marks_the_file_normalised_and_keeps_the_model_name():
    converted = precision.to_float16(_float32_table(np.eye(embed.DIM)[:1]))
    assert converted.schema.metadata[b"normalised"] == b"true"
    assert converted.schema.metadata[b"model"] == embed.MODEL.encode()


def test_a_file_already_in_float16_needs_no_conversion():
    converted = precision.to_float16(_float32_table(np.eye(embed.DIM)[:1]))
    assert precision.is_float16(converted)
    assert not precision.is_float16(_float32_table(np.eye(embed.DIM)[:1]))


def test_to_float16_of_an_empty_table_is_empty():
    assert precision.to_float16(_float32_table(np.zeros((0, embed.DIM)))).num_rows == 0


def test_convert_paths_rewrites_only_the_float32_files_in_place(tmp_path, hub_root):
    old, new = tmp_path / "old.parquet", tmp_path / "new.parquet"
    pq.write_table(_float32_table(np.eye(embed.DIM)[:1]), old)
    pq.write_table(precision.to_float16(_float32_table(np.eye(embed.DIM)[:1])), new)
    names = ["embeddings/flickr/shard-00001.parquet", "embeddings/flickr/shard-00002.parquet"]
    api = FakeHub(hub_root, {names[0]: old, names[1]: new})
    counts = precision.convert_paths(api, api, names, tmp_path / "work")
    assert counts == {"converted": 1, "unchanged": 1, "missing": 0, "stopped": 0}
    assert precision.is_float16(pq.read_table(hub_root / names[0]))
    assert [path for path, _ in api.uploads] == [names[0]]


def test_convert_paths_counts_a_missing_file_and_stops_at_the_budget(tmp_path, hub_root):
    api = FakeHub(hub_root)
    counts = precision.convert_paths(api, api, ["embeddings/flickr/gone.parquet"], tmp_path / "work")
    assert counts == {"converted": 0, "unchanged": 0, "missing": 1, "stopped": 0}
    counts = precision.convert_paths(
        api, api, ["embeddings/flickr/gone.parquet"], tmp_path / "w", ends_at=0.0
    )
    assert counts["stopped"] == 1
