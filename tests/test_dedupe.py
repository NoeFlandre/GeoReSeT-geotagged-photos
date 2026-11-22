import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import dedupe


def test_mark_duplicates_changes_only_the_inaturalist_rows_of_the_duplicates(tmp_path, write_table):
    path = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inaturalist", "inaturalist", "inat_landscape", "inaturalist"],
            "photo_id": ["1", "2", "1", "3"],
            "status": ["ok", "ok", "ok", "ok"],
            "shard": ["inaturalist/shard-00001.parquet", "inaturalist/shard-00001.parquet",
                      "inat_landscape/shard-00002.parquet", "inaturalist/shard-00001.parquet"],
            "embedded": [True, True, True, False],
        },
    )
    table = pq.read_table(path)
    marked = dedupe.mark_duplicates(table, {"1"})
    assert marked.column("status").to_pylist() == [dedupe.DUPLICATE, "ok", "ok", "ok"]
    assert marked.column("shard").to_pylist() == [None, "inaturalist/shard-00001.parquet",
                                                  "inat_landscape/shard-00002.parquet",
                                                  "inaturalist/shard-00001.parquet"]
    assert marked.column("embedded").to_pylist() == [False, True, True, False]


def test_duplicate_photos_are_the_ids_stored_in_both_platforms():
    assert dedupe.duplicate_photos({"1", "2"}, {"2", "3"}) == {"2"}


def test_run_keeps_the_inat_landscape_copy_and_removes_the_inaturalist_one(tmp_path, hub_root, write_table):
    landscape = write_table(tmp_path / "l.parquet", {"photo_id": ["1"], "bytes": [1]})
    inat = write_table(tmp_path / "n.parquet", {"photo_id": ["1", "2"], "bytes": [1, 1]})
    captions = write_table(tmp_path / "c.parquet", {"photo_id": ["1", "2"], "caption": ["a", "b"]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inaturalist", "inaturalist", "inat_landscape"],
            "photo_id": ["1", "2", "1"],
            "status": ["ok", "ok", "ok"],
            "shard": ["inaturalist/shard-00001.parquet", "inaturalist/shard-00001.parquet",
                      "inat_landscape/shard-00002.parquet"],
            "embedded": [True, True, True],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/inat_landscape/shard-00002.parquet": landscape,
            "data/inaturalist/shard-00001.parquet": inat,
            "captions/inaturalist/shard-00001.parquet": captions,
            "index/part-00000.parquet": index,
        },
    )
    assert dedupe.run(fake, fake, tmp_path) == 1
    left = pq.read_table(hub_root / "data/inaturalist/shard-00001.parquet")
    assert left.column("photo_id").to_pylist() == ["2"]
    captions_left = pq.read_table(hub_root / "captions/inaturalist/shard-00001.parquet")
    assert captions_left.column("photo_id").to_pylist() == ["2"]
    rows = pq.read_table(hub_root / "index/part-00000.parquet").to_pydict()
    assert rows["status"] == [dedupe.DUPLICATE, "ok", "ok"]
    assert (hub_root / "data/inat_landscape/shard-00002.parquet").exists()


def test_mark_duplicates_works_on_an_index_without_an_embedded_column(write_table, tmp_path):
    path = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inaturalist"],
            "photo_id": ["1"],
            "status": ["ok"],
            "shard": ["inaturalist/shard-00001.parquet"],
        },
    )
    marked = dedupe.mark_duplicates(pq.read_table(path), {"1"})
    assert marked.column("status").to_pylist() == [dedupe.DUPLICATE]
    assert "embedded" not in marked.column_names


def test_run_does_nothing_without_duplicates(tmp_path, hub_root, write_table):
    landscape = write_table(tmp_path / "l.parquet", {"photo_id": ["1"], "bytes": [1]})
    fake = FakeHub(hub_root, {"data/inat_landscape/shard-00002.parquet": landscape})
    assert dedupe.run(fake, fake, tmp_path) == 0
    assert fake.uploads == [] and fake.deletes == []


def test_run_deletes_an_inaturalist_file_left_empty_and_leaves_other_index_parts_alone(
    tmp_path, hub_root, write_table
):
    landscape = write_table(tmp_path / "l.parquet", {"photo_id": ["1"], "bytes": [1]})
    only_duplicate = write_table(tmp_path / "n.parquet", {"photo_id": ["1"], "bytes": [1]})
    other_index = write_table(
        tmp_path / "o.parquet",
        {
            "platform": ["flickr"],
            "photo_id": ["9"],
            "status": ["ok"],
            "shard": ["flickr/shard-00001.parquet"],
        },
    )
    inat_index = write_table(
        tmp_path / "x.parquet",
        {
            "platform": ["inaturalist"],
            "photo_id": ["1"],
            "status": ["ok"],
            "shard": ["inaturalist/shard-00001.parquet"],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/inat_landscape/shard-00002.parquet": landscape,
            "data/inaturalist/shard-00001.parquet": only_duplicate,
            "index/part-00000.parquet": other_index,
            "index/part-00001.parquet": inat_index,
        },
    )
    assert dedupe.run(fake, fake, tmp_path) == 1
    assert fake.deletes == ["data/inaturalist/shard-00001.parquet"]
    assert pq.read_table(hub_root / "index/part-00000.parquet").column("platform").to_pylist() == ["flickr"]


def test_keep_shard_is_the_lowest_numbered_copy():
    shards = ["inaturalist/shard-00009.parquet", "inaturalist/shard-00002.parquet"]
    assert dedupe.keep_shard(shards) == "inaturalist/shard-00002.parquet"


def test_plan_drops_every_copy_but_the_kept_one():
    copies = {
        "1": ["inaturalist/shard-00001.parquet", "inaturalist/shard-00002.parquet"],
        "2": ["inaturalist/shard-00002.parquet"],
    }
    kept, drop = dedupe.plan_within(copies)
    assert kept == {"1": "inaturalist/shard-00001.parquet"}
    assert drop == {"inaturalist/shard-00002.parquet": {"1"}}


def test_run_within_keeps_the_lowest_shard_and_points_the_index_there(tmp_path, hub_root, write_table):
    low = write_table(tmp_path / "a.parquet", {"photo_id": ["1", "2"], "bytes": [1, 1]})
    high = write_table(tmp_path / "b.parquet", {"photo_id": ["1", "3"], "bytes": [1, 1]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "ok", "ok"],
            "shard": [
                "inaturalist/shard-00002.parquet",
                "inaturalist/shard-00001.parquet",
                "inaturalist/shard-00002.parquet",
            ],
            "embedded": [True, True, True],
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/inaturalist/shard-00001.parquet": low,
            "data/inaturalist/shard-00002.parquet": high,
            "index/part-00000.parquet": index,
        },
    )
    assert dedupe.run_within(fake, fake, tmp_path) == 1
    high_left = pq.read_table(hub_root / "data/inaturalist/shard-00002.parquet")
    assert high_left.column("photo_id").to_pylist() == ["3"]
    shards = pq.read_table(hub_root / "index/part-00000.parquet").column("shard").to_pylist()
    assert shards == [
        "inaturalist/shard-00001.parquet",
        "inaturalist/shard-00001.parquet",
        "inaturalist/shard-00002.parquet",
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
            "platform": ["inaturalist", "inaturalist"],
            "photo_id": ["1", "3"],
            "status": ["ok", "ok"],
            "shard": ["inaturalist/shard-00002.parquet", "inaturalist/shard-00002.parquet"],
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
            "data/inaturalist/shard-00001.parquet": data1,
            "data/inaturalist/shard-00002.parquet": data2,
            "data/inaturalist/shard-00003.parquet": data3,
            "captions/inaturalist/shard-00002.parquet": captions2,
            "embeddings/inaturalist/shard-00003.parquet": embeddings3,
            "index/part-00000.parquet": index0,
            "index/part-00001.parquet": index1,
        },
    )
    assert dedupe.run_within(fake, fake, tmp_path) == 2
    assert "data/inaturalist/shard-00003.parquet" in fake.deletes
    kept_captions = pq.read_table(hub_root / "captions/inaturalist/shard-00002.parquet")
    assert kept_captions.column("photo_id").to_pylist() == ["3", "4"]
    shards = pq.read_table(hub_root / "index/part-00000.parquet").column("shard").to_pylist()
    assert shards == ["inaturalist/shard-00001.parquet", "inaturalist/shard-00002.parquet"]
    other = pq.read_table(hub_root / "index/part-00001.parquet")
    assert other.column("platform").to_pylist() == ["flickr"]


def test_run_within_does_nothing_without_copies_in_several_shards(tmp_path, hub_root, write_table):
    data = write_table(tmp_path / "d.parquet", {"photo_id": ["1"], "bytes": [1]})
    fake = FakeHub(hub_root, {"data/inaturalist/shard-00001.parquet": data})
    assert dedupe.run_within(fake, fake, tmp_path) == 0
    assert fake.uploads == [] and fake.deletes == []


def test_run_within_keeps_the_lowest_shard_of_inat_landscape_too(tmp_path, hub_root, write_table):
    low = write_table(tmp_path / "a.parquet", {"photo_id": ["1"], "bytes": [1]})
    high = write_table(tmp_path / "b.parquet", {"photo_id": ["1", "3"], "bytes": [1, 1]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["inat_landscape", "inat_landscape"],
            "photo_id": ["1", "3"],
            "status": ["ok", "ok"],
            "shard": ["inat_landscape/shard-00002.parquet", "inat_landscape/shard-00002.parquet"],
            "embedded": [True, True],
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
    assert dedupe.run_within(fake, fake, tmp_path, "inat_landscape") == 1
    kept_ids = pq.read_table(hub_root / "data/inat_landscape/shard-00002.parquet").column("photo_id")
    assert kept_ids.to_pylist() == ["3"]
    assert pq.read_table(hub_root / "index/part-00000.parquet").column("shard").to_pylist() == [
        "inat_landscape/shard-00001.parquet",
        "inat_landscape/shard-00002.parquet",
    ]
