import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from georeset_photos import purge


def _table(columns):
    return pa.table(columns)


def _write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_without_photos_keeps_the_rows_of_other_photos():
    table = _table({"photo_id": ["1", "2", "3"], "caption": ["a", "b", "c"]})
    assert purge.without_photos(table, {"2"}).column("caption").to_pylist() == ["a", "c"]


def test_dropped_index_rows_splits_the_rows_whose_shard_is_missing():
    index = _table(
        {
            "photo_id": ["1", "2", "3"],
            "shard": ["flickr/shard-00001.parquet", "flickr/shard-00009.parquet", None],
        }
    )
    kept, dropped = purge.dropped_index_rows(index, {"flickr/shard-00001.parquet"})
    assert kept.column("photo_id").to_pylist() == ["1", "3"]
    assert dropped == {("flickr", "2")}


def test_purge_source_files_rewrites_the_files_that_hold_a_dropped_photo(tmp_path, hub_root, write_table):
    holds = write_table(tmp_path / "a.parquet", {"photo_id": ["1", "2"], "caption": ["a", "b"]})
    only_dropped = write_table(tmp_path / "b.parquet", {"photo_id": ["2"], "caption": ["c"]})
    untouched = write_table(tmp_path / "c.parquet", {"photo_id": ["5"], "caption": ["d"]})
    fake = FakeHub(
        hub_root,
        {
            "captions/gemma-4-E4B-it/flickr/shard-00001.parquet": holds,
            "captions/gemma-4-E4B-it/flickr/shard-00002.parquet": only_dropped,
            "captions/gemma-4-E4B-it/flickr/shard-00003.parquet": untouched,
        },
    )
    adds, deletes = purge.purge_source_files(fake, fake, "captions", "flickr", {"2"}, tmp_path)
    assert [repo for _, repo in adds] == ["captions/gemma-4-E4B-it/flickr/shard-00001.parquet"]
    assert pq.read_table(adds[0][0]).column("photo_id").to_pylist() == ["1"]
    assert deletes == ["captions/gemma-4-E4B-it/flickr/shard-00002.parquet"]


def test_purge_drops_the_index_rows_and_the_files_of_the_photos_whose_shard_is_missing(
    tmp_path, hub_root, write_table
):
    data = write_table(tmp_path / "d.parquet", {"photo_id": ["1", "2"], "bytes": [1, 1]})
    captions = write_table(tmp_path / "c.parquet", {"photo_id": ["1", "2"], "caption": ["a", "b"]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "ok", "ok"],
            "shard": [
                "flickr/shard-00001.parquet",
                "flickr/shard-00007.parquet",
                "flickr/shard-00007.parquet",
            ],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00001.parquet": data,
            "captions/gemma-4-E4B-it/flickr/shard-00001.parquet": captions,
            "index/part-00000.parquet": index,
        },
    )
    assert purge.purge(fake, fake, tmp_path) == 2
    rows = pq.read_table(hub_root / "index/part-00000.parquet")
    assert rows.column("photo_id").to_pylist() == ["1"]
    captions_left = pq.read_table(hub_root / "captions/gemma-4-E4B-it/flickr/shard-00001.parquet")
    assert captions_left.column("photo_id").to_pylist() == ["1"]


def test_purge_leaves_an_index_part_without_dropped_rows_alone_and_skips_sources_with_no_files(
    tmp_path, hub_root, write_table
):
    flickr_index = write_table(
        tmp_path / "f.parquet",
        {
            "platform": ["flickr"],
            "photo_id": ["3"],
            "status": ["ok"],
            "shard": ["flickr/shard-00007.parquet"],
        },
    )
    kept_index = write_table(
        tmp_path / "k.parquet",
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "shard": ["flickr/shard-00001.parquet"],
        },
    )
    kartaview_index = write_table(
        tmp_path / "v.parquet",
        {
            "platform": ["kartaview"],
            "photo_id": ["4"],
            "status": ["ok"],
            "shard": ["kartaview/shard-00002.parquet"],
        },
    )
    data = write_table(tmp_path / "d.parquet", {"photo_id": ["1"], "bytes": [1]})
    fake = FakeHub(
        hub_root,
        {
            "index/part-00000.parquet": flickr_index,
            "index/part-00001.parquet": kept_index,
            "index/part-00002.parquet": kartaview_index,
            "data/flickr/shard-00001.parquet": data,
        },
    )
    assert purge.purge(fake, fake, tmp_path) == 2
    assert pq.read_table(hub_root / "index/part-00001.parquet").column("photo_id").to_pylist() == ["1"]
    assert pq.read_table(hub_root / "index/part-00000.parquet").num_rows == 0


def test_rewrite_without_drops_the_photos_from_each_file_and_deletes_the_emptied_ones(
    tmp_path, hub_root, write_table
):
    holds = write_table(tmp_path / "h.parquet", {"photo_id": ["1", "2"], "value": [1, 2]})
    only = write_table(tmp_path / "o.parquet", {"photo_id": ["2"], "value": [3]})
    untouched = write_table(tmp_path / "u.parquet", {"photo_id": ["5"], "value": [4]})
    fake = FakeHub(hub_root, {"x/a.parquet": holds, "x/b.parquet": only, "x/c.parquet": untouched})
    items = [("x/a.parquet", {"2"}), ("x/b.parquet", {"2"}), ("x/c.parquet", {"2"})]
    adds, deletes = purge.rewrite_without(fake, items, tmp_path, "purge")
    assert [repo for _, repo in adds] == ["x/a.parquet"]
    assert deletes == ["x/b.parquet"]
    assert pq.read_table(adds[0][0]).column("photo_id").to_pylist() == ["1"]
