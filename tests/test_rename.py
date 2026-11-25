import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from recovery import layout, rename


def test_target_moves_each_folder_that_holds_the_inat_landscape_files():
    assert rename.target("data/inat_landscape/shard-00001.parquet") == "data/inaturalist/shard-00001.parquet"
    assert rename.target(f"captions/{layout.LFM}/inat_landscape/shard-00001.parquet") == (
        f"captions/{layout.LFM}/inaturalist/shard-00001.parquet"
    )
    assert (
        rename.target("embeddings/inat_landscape/part-00003.parquet")
        == "embeddings/inaturalist/part-00003.parquet"
    )
    assert rename.target("embeddings_port/inat_landscape/part-01000.parquet") == (
        "embeddings/inaturalist/part-01000.parquet"
    )
    assert (
        rename.target("scores/inat_landscape/part-01000.parquet") == "scores/inaturalist/part-01000.parquet"
    )


def test_target_is_none_for_the_files_of_the_other_platforms():
    assert rename.target("data/mapillary/shard-00001.parquet") is None
    assert rename.target("index/part-00000.parquet") is None


def test_renamed_table_replaces_the_platform_and_origin_of_the_inat_rows_only():
    table = pa.table(
        {
            "platform": ["inat_landscape", "flickr"],
            "origin": ["inat_landscape", "raw"],
            "photo_id": ["1", "2"],
        }
    )
    out = rename.renamed_table(table)
    assert out["platform"].to_pylist() == ["inaturalist", "flickr"]
    assert out["origin"].to_pylist() == ["inaturalist", "raw"]
    assert out["photo_id"].to_pylist() == ["1", "2"]


def test_renamed_table_adds_the_platform_to_a_port_part_that_has_none():
    table = pa.table({"photo_id": ["1", "2"], "embedding": [[1.0], [2.0]]})
    out = rename.renamed_table(table)
    assert out.column_names == ["platform", "photo_id", "embedding"]
    assert out["platform"].to_pylist() == ["inaturalist", "inaturalist"]


def test_renamed_table_moves_the_shard_paths_of_index_rows_to_the_new_folder():
    table = pa.table(
        {
            "platform": ["inat_landscape", "flickr"],
            "shard": ["inat_landscape/shard-00001.parquet", "flickr/shard-00002.parquet"],
        }
    )
    out = rename.renamed_table(table)
    assert out["shard"].to_pylist() == ["inaturalist/shard-00001.parquet", "flickr/shard-00002.parquet"]


def test_copy_paths_writes_each_file_under_its_new_folder_and_skips_the_copies_in_the_repo(
    tmp_path, hub_root
):
    subset, port, port_done = (
        tmp_path / "subset.parquet",
        tmp_path / "port.parquet",
        tmp_path / "done.parquet",
    )
    pq.write_table(pa.table({"platform": ["inat_landscape"], "photo_id": ["1"]}), subset)
    pq.write_table(pa.table({"photo_id": ["2"]}), port)
    pq.write_table(pa.table({"photo_id": ["3"]}), port_done)
    old = {
        "embeddings/inat_landscape/part-00000.parquet": subset,
        "embeddings_port/inat_landscape/part-01000.parquet": port,
        "embeddings_port/inat_landscape/part-01001.parquet": port_done,
    }
    api = FakeHub(hub_root, old)
    existing = {"embeddings/inaturalist/part-01001.parquet"}
    counts = rename.copy_paths(
        api,
        api,
        sorted(old),
        existing,
        tmp_path / "work",
    )
    assert counts == {"copied": 2, "done": 1, "missing": 0, "stopped": 0}
    copied = pq.read_table(hub_root / "embeddings/inaturalist/part-00000.parquet")
    assert copied["platform"].to_pylist() == ["inaturalist"]
    ported = pq.read_table(hub_root / "embeddings/inaturalist/part-01000.parquet")
    assert ported.column_names == ["platform", "photo_id"]
    assert sorted(path for path, _ in api.uploads) == [
        "embeddings/inaturalist/part-00000.parquet",
        "embeddings/inaturalist/part-01000.parquet",
    ]


def test_copy_paths_counts_a_missing_file_and_stops_at_the_budget(tmp_path, hub_root):
    api = FakeHub(hub_root)
    paths = ["data/inat_landscape/shard-00009.parquet"]
    assert rename.copy_paths(api, api, paths, set(), tmp_path / "work") == {
        "copied": 0,
        "done": 0,
        "missing": 1,
        "stopped": 0,
    }
    assert rename.copy_paths(api, api, paths, set(), tmp_path / "work", ends_at=0.0)["stopped"] == 1


def test_delete_paths_removes_only_the_old_files_whose_copy_is_in_the_repo(tmp_path, hub_root):
    kept, gone = tmp_path / "kept.parquet", tmp_path / "gone.parquet"
    pq.write_table(pa.table({"platform": ["inat_landscape"]}), kept)
    pq.write_table(pa.table({"platform": ["inat_landscape"]}), gone)
    api = FakeHub(
        hub_root,
        {
            "data/inat_landscape/shard-00001.parquet": kept,
            "data/inaturalist/shard-00001.parquet": kept,
            "data/inat_landscape/shard-00002.parquet": gone,
        },
    )
    counts = rename.delete_paths(
        api,
        ["data/inat_landscape/shard-00001.parquet", "data/inat_landscape/shard-00002.parquet"],
        {"data/inaturalist/shard-00001.parquet"},
    )
    assert counts == {"deleted": 1, "kept": 1}
    assert api.deletes == ["data/inat_landscape/shard-00001.parquet"]


def test_convert_in_place_renames_the_index_rows_once_and_leaves_the_others(tmp_path, hub_root):
    part = tmp_path / "part-00000.parquet"
    pq.write_table(
        pa.table(
            {
                "platform": ["inat_landscape", "flickr"],
                "origin": ["inat_landscape", "raw"],
                "photo_id": ["1", "2"],
                "shard": ["inat_landscape/shard-00001.parquet", None],
            }
        ),
        part,
    )
    api = FakeHub(hub_root, {"index/part-00000.parquet": part})
    assert rename.convert_in_place(api, api, ["index/part-00000.parquet"], tmp_path / "work") == {
        "rewritten": 1,
        "unchanged": 0,
        "missing": 0,
        "stopped": 0,
    }
    out = pq.read_table(hub_root / "index/part-00000.parquet")
    assert out["platform"].to_pylist() == ["inaturalist", "flickr"]
    assert out["shard"].to_pylist() == ["inaturalist/shard-00001.parquet", None]
    again = rename.convert_in_place(api, api, ["index/part-00000.parquet"], tmp_path / "work")
    assert again["unchanged"] == 1
