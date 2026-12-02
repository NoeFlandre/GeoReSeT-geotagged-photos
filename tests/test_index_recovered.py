import polars as pl
import pyarrow as pa
import pytest
from fakes import FakeHub

from georeset_photos import index_recovered
from georeset_photos.index_recovered import NO_LINK


def _index(rows):
    platform, photo_id, status = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "platform": list(platform),
            "photo_id": list(photo_id),
            "status": list(status),
            "bytes": [None] * len(rows),
            "shard": [None] * len(rows),
            "embedded": [False] * len(rows),
        },
        schema_overrides={"bytes": pl.Int64, "shard": pl.String},
    )


STORED = pl.DataFrame(
    {"platform": ["mapillary"], "photo_id": ["2"], "status": ["ok"], "bytes": [123], "shard": ["s-0"]}
)


def test_mark_stored_sets_only_the_unlinked_rows_that_are_stored():
    part = _index([("mapillary", "1", NO_LINK), ("mapillary", "2", NO_LINK), ("flickr", "2", "http_404")])
    updated, changed = index_recovered.mark_stored(part, STORED)
    assert changed == 1
    assert updated.columns == part.columns
    assert updated["status"].to_list() == [NO_LINK, "ok", "http_404"]
    assert updated["bytes"].to_list() == [None, 123, None]
    assert updated["shard"].to_list() == [None, "s-0", None]


def test_mapillary_ok_counts_the_stored_mapillary_rows():
    assert index_recovered.mapillary_ok(_index([("mapillary", "1", "ok"), ("flickr", "2", "ok")])) == 1


def _hub(tmp_path, write_table):
    root = tmp_path / "hub"
    write_table(root / "index/part-00000.parquet", _index([("mapillary", "2", NO_LINK)]).to_arrow())
    write_table(root / "index/part-00001.parquet", _index([("flickr", "9", "ok")]).to_arrow())
    shard = pa.table({"platform": ["mapillary"], "photo_id": ["2"], "status": ["ok"], "bytes": [123]})
    write_table(root / "data/mapillary/shard-00000.parquet", shard)
    write_table(
        root / "embeddings/mapillary/shard-00000.parquet",
        pa.table({"platform": ["mapillary"], "photo_id": ["2"]}),
    )
    return FakeHub(root)


def test_run_commits_only_the_parts_that_changed(tmp_path, write_table):
    hub = _hub(tmp_path, write_table)
    assert index_recovered.run(hub, hub, tmp_path / "work", expected=1) == 1
    assert [path for path, _ in hub.uploads] == ["index/part-00000.parquet"]
    part = pl.read_parquet(tmp_path / "hub/index/part-00000.parquet")
    assert part["status"].to_list() == ["ok"]
    assert part["embedded"].to_list() == [True]


def test_run_commits_nothing_when_the_count_is_not_the_expected_one(tmp_path, write_table):
    hub = _hub(tmp_path, write_table)
    with pytest.raises(SystemExit, match="expected 5"):
        index_recovered.run(hub, hub, tmp_path / "work", expected=5)
    assert hub.uploads == []


def test_main_reads_the_expected_count(tmp_path, write_table, monkeypatch):
    hub = _hub(tmp_path, write_table)
    monkeypatch.setattr("georeset_photos.hub.HfApi", lambda token: hub)
    monkeypatch.setattr("georeset_photos.hub.HfFileSystem", lambda token: hub)
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path / "work"))
    index_recovered.main(["--expected", "1"])
    assert len(hub.uploads) == 1


def test_mark_embedded_sets_the_rows_that_have_an_embedding():
    part = _index([("mapillary", "1", "ok"), ("mapillary", "2", "ok"), ("flickr", "2", "ok")])
    keys = pl.DataFrame({"platform": ["mapillary", "mapillary"], "photo_id": ["2", "3"]})
    updated, changed = index_recovered.mark_embedded(part, keys)
    assert changed == 1
    assert updated.columns == part.columns
    assert updated["embedded"].to_list() == [False, True, False]


def test_run_commits_a_part_whose_only_change_is_an_embedding(tmp_path, write_table):
    root = tmp_path / "hub"
    write_table(root / "index/part-00000.parquet", _index([("mapillary", "2", "ok")]).to_arrow())
    write_table(
        root / "embeddings/mapillary/shard-00000.parquet",
        pa.table({"platform": ["mapillary"], "photo_id": ["2"]}),
    )
    hub = FakeHub(root)
    assert index_recovered.run(hub, hub, tmp_path / "work") == 0
    assert pl.read_parquet(root / "index/part-00000.parquet")["embedded"].to_list() == [True]


def test_run_marks_the_embedded_photos_of_every_source(tmp_path, write_table):
    root = tmp_path / "hub"
    write_table(root / "index/part-00000.parquet", _index([("wikimedia", "7", "ok")]).to_arrow())
    keys = pa.table({"platform": ["wikimedia"], "photo_id": ["7"]})
    write_table(root / "embeddings/wikimedia/shard-00000.parquet", keys)
    hub = FakeHub(root)
    index_recovered.run(hub, hub, tmp_path / "work")
    assert pl.read_parquet(root / "index/part-00000.parquet")["embedded"].to_list() == [True]


def test_run_with_no_embedding_marks_nothing(tmp_path, write_table):
    root = tmp_path / "hub"
    write_table(root / "index/part-00000.parquet", _index([("flickr", "1", "ok")]).to_arrow())
    hub = FakeHub(root)
    assert index_recovered.run(hub, hub, tmp_path / "work") == 0


def test_update_parts_rewrites_only_the_parts_whose_flags_change(tmp_path, hub_root):
    def part(platform, photo_id, status, embedded):
        return pl.DataFrame(
            {
                "platform": [platform],
                "photo_id": [photo_id],
                "status": [status],
                "bytes": [0],
                "shard": [None],
                "embedded": [embedded],
            }
        )

    changed = tmp_path / "changed.parquet"
    part("mapillary", "1", NO_LINK, False).write_parquet(changed)
    unchanged = tmp_path / "unchanged.parquet"
    part("flickr", "2", "not_attempted", False).write_parquet(unchanged)
    fake = FakeHub(
        hub_root,
        {"index/part-00000.parquet": changed, "index/part-00001.parquet": unchanged},
    )
    stored = pl.DataFrame(
        schema={
            "platform": pl.String,
            "photo_id": pl.String,
            "status": pl.String,
            "bytes": pl.Int64,
            "shard": pl.String,
        }
    )
    keys = pl.DataFrame({"platform": ["mapillary"], "photo_id": ["1"]})
    adds, totals = index_recovered._update_parts(fake, fake, stored, keys, tmp_path / "work")
    assert [repo for _, repo in adds] == ["index/part-00000.parquet"]
    assert totals["embedded"] == 1 and totals["stored"] == 0
    assert pl.read_parquet(adds[0][0])["embedded"].to_list() == [True]
