import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from georeset_photos import layout, rewrite


def _table(rows, metadata=None):
    table = pa.table({"platform": [p for p, _ in rows], "photo_id": [i for _, i in rows]})
    return table.replace_schema_metadata(metadata) if metadata else table


def test_shard_paths_lists_the_shard_in_every_folder_that_holds_it():
    paths = rewrite.shard_paths("mapillary/shard-00001.parquet")
    assert paths == [
        "data/mapillary/shard-00001.parquet",
        f"captions/{layout.GEMMA}/mapillary/shard-00001.parquet",
        f"captions/{layout.LFM}/mapillary/shard-00001.parquet",
        f"caption_embeddings/{layout.GEMMA}/mapillary/shard-00001.parquet",
        f"caption_embeddings/{layout.LFM}/mapillary/shard-00001.parquet",
        "embeddings/mapillary/shard-00001.parquet",
        "scores/mapillary/shard-00001.parquet",
        "shape360/mapillary/shard-00001.parquet",
    ]


def test_keep_rows_removes_only_the_dropped_photos_and_keeps_the_metadata():
    table = _table([("mapillary", "1"), ("mapillary", "2"), ("wikimedia", "1")], {b"model": b"x"})
    kept = rewrite.keep_rows(table, {("mapillary", "2")})
    assert list(zip(kept["platform"].to_pylist(), kept["photo_id"].to_pylist(), strict=True)) == [
        ("mapillary", "1"),
        ("wikimedia", "1"),
    ]
    assert kept.schema.metadata == {b"model": b"x"}


def test_dropped_shards_lists_each_shard_once():
    dropped = [
        ("mapillary", "1", "mapillary/shard-00001.parquet"),
        ("mapillary", "2", "mapillary/shard-00001.parquet"),
    ]
    assert rewrite.dropped_shards(dropped) == ["mapillary/shard-00001.parquet"]


def test_rewrite_drops_the_rows_of_a_shard_and_deletes_a_shard_left_empty(tmp_path, hub_root):
    partly = tmp_path / "partly.parquet"
    pq.write_table(_table([("mapillary", "1"), ("mapillary", "2"), ("mapillary", "3")]), partly)
    gone = tmp_path / "gone.parquet"
    pq.write_table(_table([("mapillary", "9")]), gone)
    untouched = tmp_path / "untouched.parquet"
    pq.write_table(_table([("mapillary", "5")]), untouched)
    hub = FakeHub(
        hub_root,
        {
            "data/mapillary/shard-00001.parquet": partly,
            "data/mapillary/shard-00002.parquet": gone,
            "data/mapillary/shard-00003.parquet": untouched,
        },
    )
    dropped = {("mapillary", "2"), ("mapillary", "9")}
    report = rewrite.rewrite(
        hub,
        hub,
        [
            "data/mapillary/shard-00001.parquet",
            "data/mapillary/shard-00002.parquet",
            "data/mapillary/shard-00003.parquet",
            "data/mapillary/shard-00004.parquet",
        ],
        dropped,
        tmp_path / "work",
    )
    assert pq.read_table(hub_root / "data/mapillary/shard-00001.parquet")["photo_id"].to_pylist() == [
        "1",
        "3",
    ]
    assert not (hub_root / "data/mapillary/shard-00002.parquet").exists()
    assert pq.read_table(hub_root / "data/mapillary/shard-00003.parquet")["photo_id"].to_pylist() == ["5"]
    assert report == {"rewritten": 1, "deleted": 1, "unchanged": 1, "missing": 1, "rows_dropped": 2}


def test_rewrite_commits_each_file_when_the_commit_limit_is_one(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(rewrite, "COMMIT_FILES", 1)
    first = tmp_path / "a.parquet"
    pq.write_table(_table([("mapillary", "1"), ("mapillary", "2")]), first)
    second = tmp_path / "b.parquet"
    pq.write_table(_table([("mapillary", "3"), ("mapillary", "4")]), second)
    hub = FakeHub(
        hub_root, {"data/mapillary/shard-00001.parquet": first, "data/mapillary/shard-00002.parquet": second}
    )
    rewrite.rewrite(
        hub,
        hub,
        ["data/mapillary/shard-00001.parquet", "data/mapillary/shard-00002.parquet"],
        {("mapillary", "2"), ("mapillary", "4")},
        tmp_path / "work",
    )
    assert len(hub.uploads) == 2


def test_part_shards_keeps_the_dropped_shards_that_belong_to_the_part():
    drops = [
        ("flickr", "1", "data/flickr/shard-00001.parquet"),
        ("flickr", "2", "data/flickr/shard-00002.parquet"),
    ]
    assert rewrite._part_shards(drops, (1, 2)) == ["data/flickr/shard-00001.parquet"]
    assert rewrite._part_shards(drops, (0, 2)) == ["data/flickr/shard-00002.parquet"]

