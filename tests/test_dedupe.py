import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import dedupe


def test_keep_shard_is_the_lowest_numbered_copy():
    shards = ["inat_landscape/shard-00009.parquet", "inat_landscape/shard-00002.parquet"]
    assert dedupe.keep_shard(shards) == "inat_landscape/shard-00002.parquet"


def test_plan_drops_every_copy_but_the_kept_one():
    copies = {
        "1": ["inat_landscape/shard-00001.parquet", "inat_landscape/shard-00002.parquet"],
        "2": ["inat_landscape/shard-00002.parquet"],
    }
    kept, drop = dedupe.plan_within(copies)
    assert kept == {"1": "inat_landscape/shard-00001.parquet"}
    assert drop == {"inat_landscape/shard-00002.parquet": {"1"}}


def test_run_within_keeps_the_lowest_shard_and_points_the_index_there(tmp_path, hub_root, write_table):
    low = write_table(tmp_path / "a.parquet", {"photo_id": ["1", "2"], "bytes": [1, 1]})
    high = write_table(tmp_path / "b.parquet", {"photo_id": ["1", "3"], "bytes": [1, 1]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inat_landscape", "inat_landscape", "inat_landscape"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "ok", "ok"],
            "shard": [
                "inat_landscape/shard-00002.parquet",
                "inat_landscape/shard-00001.parquet",
                "inat_landscape/shard-00002.parquet",
            ],
            "embedded": [True, True, True],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/inat_landscape/shard-00001.parquet": low,
            "data/inat_landscape/shard-00002.parquet": high,
            "index/part-00000.parquet": index,
        },
    )
    assert dedupe.run(fake, fake, tmp_path) == 1
    high_left = pq.read_table(hub_root / "data/inat_landscape/shard-00002.parquet")
    assert high_left.column("photo_id").to_pylist() == ["3"]
    shards = pq.read_table(hub_root / "index/part-00000.parquet").column("shard").to_pylist()
    assert shards == [
        "inat_landscape/shard-00001.parquet",
        "inat_landscape/shard-00001.parquet",
        "inat_landscape/shard-00002.parquet",
    ]


def test_run_within_covers_every_kind_of_shard_file(tmp_path, hub_root, write_table):
    data1 = write_table(tmp_path / "d1.parquet", {"photo_id": ["1", "2"], "bytes": [1, 1]})
    data2 = write_table(tmp_path / "d2.parquet", {"photo_id": ["1", "3", "4"], "bytes": [1, 1, 1]})
    data3 = write_table(tmp_path / "d3.parquet", {"photo_id": ["4"], "bytes": [1]})
    captions2 = write_table(
        tmp_path / "c2.parquet", {"photo_id": ["1", "3", "4"], "caption": ["a", "b", "c"]}
    )
    embeddings3 = write_table(tmp_path / "e3.parquet", {"photo_id": ["5"], "value": [1.0]})
    index0 = write_table(
        tmp_path / "x0.parquet",
        {
            "platform": ["inat_landscape", "inat_landscape"],
            "photo_id": ["1", "3"],
            "status": ["ok", "ok"],
            "shard": ["inat_landscape/shard-00002.parquet", "inat_landscape/shard-00002.parquet"],
        },
    )
    index1 = write_table(
        tmp_path / "x1.parquet",
        {
            "platform": ["flickr"],
            "photo_id": ["9"],
            "status": ["ok"],
            "shard": ["flickr/shard-00001.parquet"],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/inat_landscape/shard-00001.parquet": data1,
            "data/inat_landscape/shard-00002.parquet": data2,
            "data/inat_landscape/shard-00003.parquet": data3,
            "captions/gemma-4-E4B-it/inat_landscape/shard-00002.parquet": captions2,
            "embeddings/inat_landscape/shard-00003.parquet": embeddings3,
            "index/part-00000.parquet": index0,
            "index/part-00001.parquet": index1,
        },
    )
    assert dedupe.run(fake, fake, tmp_path) == 2
    assert "data/inat_landscape/shard-00003.parquet" in fake.deletes
    kept_captions = pq.read_table(hub_root / "captions/gemma-4-E4B-it/inat_landscape/shard-00002.parquet")
    assert kept_captions.column("photo_id").to_pylist() == ["3", "4"]
    shards = pq.read_table(hub_root / "index/part-00000.parquet").column("shard").to_pylist()
    assert shards == ["inat_landscape/shard-00001.parquet", "inat_landscape/shard-00002.parquet"]
    other = pq.read_table(hub_root / "index/part-00001.parquet")
    assert other.column("platform").to_pylist() == ["flickr"]


def test_run_within_does_nothing_without_copies_in_several_shards(tmp_path, hub_root, write_table):
    data = write_table(tmp_path / "d.parquet", {"photo_id": ["1"], "bytes": [1]})
    fake = FakeHub(hub_root, {"data/inat_landscape/shard-00001.parquet": data})
    assert dedupe.run(fake, fake, tmp_path) == 0
    assert fake.uploads == [] and fake.deletes == []
