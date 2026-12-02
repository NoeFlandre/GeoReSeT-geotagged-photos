import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from georeset_photos import drop


def _index(write_table, path, rows):
    return write_table(
        path,
        {
            "platform": [r[0] for r in rows],
            "photo_id": [r[1] for r in rows],
            "status": [r[2] for r in rows],
            "shard": [r[3] for r in rows],
        },
    )


def test_index_without_removes_the_rows_of_one_platform():
    table = pa.table({"platform": ["flickr", "kartaview", "kartaview"], "photo_id": ["1", "2", "3"]})
    kept, removed = drop.index_without(table, "kartaview")
    assert kept.column("photo_id").to_pylist() == ["1"]
    assert removed == 2


def test_drop_removes_the_index_rows_then_the_files_in_batches(tmp_path, hub_root, write_table, monkeypatch):
    index = _index(
        write_table,
        tmp_path / "i.parquet",
        [
            ("flickr", "1", "ok", "flickr/shard-00001.parquet"),
            ("kartaview", "2", "ok", "kartaview/shard-00001.parquet"),
            ("kartaview", "3", "no_public_link_kartaview_key", None),
        ],
    )
    files = {
        "index/part-00000.parquet": index,
        "data/kartaview/shard-00001.parquet": index,
        "captions/gemma-4-E4B-it/kartaview/shard-00001.parquet": index,
        "embeddings/kartaview/shard-00001.parquet": index,
        "assets/kartaview_counts.png": index,
        "assets/landscape_score_kartaview.jpg": index,
        "data/flickr/shard-00001.parquet": index,
        "assets/flickr_counts.png": index,
    }
    fake = FakeHub(hub_root, files)
    monkeypatch.setattr(drop, "DELETE_BATCH", 2)
    assert drop.drop(fake, fake, "kartaview", tmp_path) == (2, 5)
    assert sorted(fake.deletes) == [
        "assets/kartaview_counts.png",
        "assets/landscape_score_kartaview.jpg",
        "captions/gemma-4-E4B-it/kartaview/shard-00001.parquet",
        "data/kartaview/shard-00001.parquet",
        "embeddings/kartaview/shard-00001.parquet",
    ]
    assert pq.read_table(hub_root / "index/part-00000.parquet").column("platform").to_pylist() == ["flickr"]
    assert (hub_root / "data/flickr/shard-00001.parquet").exists()
    assert (hub_root / "assets/flickr_counts.png").exists()


def test_drop_leaves_an_index_part_without_rows_of_the_platform_alone(tmp_path, hub_root, write_table):
    index = _index(write_table, tmp_path / "i.parquet", [("flickr", "1", "ok", "flickr/shard-00001.parquet")])
    fake = FakeHub(hub_root, {"index/part-00000.parquet": index})
    assert drop.drop_index_rows(fake, fake, "kartaview", tmp_path) == 0
    assert fake.uploads == []


def test_the_drop_command_takes_the_platform_to_drop():
    assert drop._parser().parse_args(["--source", "wildobs"]).source == "wildobs"


def test_the_drop_command_accepts_a_platform_removed_from_the_code():
    assert drop._parser().parse_args(["--source", "kartaview"]).source == "kartaview"


def test_drop_removes_the_platform_from_the_360_flags(tmp_path, hub_root, write_table):
    flags = write_table(
        tmp_path / "f.parquet",
        {"platform": ["flickr", "kartaview", "kartaview"], "photo_id": ["1", "2", "3"]},
    )
    fake = FakeHub(hub_root, {"meta/shape360_flags/part-00000.parquet": flags})
    assert drop.drop_flag_rows(fake, fake, "kartaview", tmp_path) == 2
    assert pq.read_table(hub_root / "meta/shape360_flags/part-00000.parquet").column(
        "photo_id"
    ).to_pylist() == ["1"]
    assert fake.uploads == [
        ("meta/shape360_flags/part-00000.parquet", "drop kartaview from the 360 flags: 2 rows")
    ]


def test_drop_files_include_the_caption_embedding_folder(hub_root, write_table):
    write_table(
        hub_root / "caption_embeddings/gemma-4-E4B-it/kartaview/shard-00001.parquet", {"photo_id": ["1"]}
    )
    fake = FakeHub(hub_root)
    assert drop.drop_files(fake, "kartaview") == [
        "caption_embeddings/gemma-4-E4B-it/kartaview/shard-00001.parquet"
    ]


def test_the_drop_command_accepts_a_platform_removed_from_the_code_by_name():
    assert drop._parser().parse_args(["--source", "inaturalist"]).source == "inaturalist"
