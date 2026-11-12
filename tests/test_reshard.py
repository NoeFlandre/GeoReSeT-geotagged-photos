import itertools

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from recovery import reshard

META = {b"huggingface": b'{"info": {"features": {"image": {"_type": "Image"}}}}'}


def _shard(path, sizes):
    table = pa.table({"photo_id": [str(i) for i in range(len(sizes))], "bytes": sizes})
    pq.write_table(table.replace_schema_metadata(META), path)
    return path


@pytest.mark.parametrize(
    ("sizes", "budget", "expected"),
    [
        ([], 10, []),
        ([3, 3], 10, [(0, 2)]),
        ([10, 10, 10], 10, [(0, 1), (1, 1), (2, 1)]),
        ([10, 10, 10], 25, [(0, 3)]),
        ([10, 10, 10, 10, 10], 25, [(0, 3), (3, 2)]),
    ],
)
def test_split_offsets_cuts_at_the_budget(sizes, budget, expected):
    assert reshard.split_offsets(sizes, budget) == expected


def test_stage_file_writes_pieces_that_keep_every_row_and_the_metadata(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 5)
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big})
    entry = reshard.stage_file(
        fake, "data/kartaview/shard-00000.parquet", itertools.count(1), tmp_path, budget=25
    )
    assert entry.original == "data/kartaview/shard-00000.parquet" and entry.rows == 5
    assert [repo for _, repo in entry.pieces] == [
        "data/kartaview/shard-00001.parquet",
        "data/kartaview/shard-00002.parquet",
    ]
    rows = [pq.read_table(local) for local, _ in entry.pieces]
    assert [t.num_rows for t in rows] == [3, 2]
    assert rows[0].schema.metadata == META  # the Image feature survives the split


def test_check_staged_accepts_matching_rows_and_refuses_others(tmp_path):
    local = _shard(tmp_path / "piece.parquet", [1, 2, 3])
    good = reshard.Staged("data/x/a.parquet", 3, ((local, "data/x/b.parquet"),))
    reshard.check_staged([good])
    bad = reshard.Staged("data/x/a.parquet", 4, ((local, "data/x/b.parquet"),))
    with pytest.raises(RuntimeError, match="expected 4"):
        reshard.check_staged([bad])


def test_publish_adds_the_pieces_and_removes_the_originals_in_one_commit(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 3)
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big})
    local = _shard(tmp_path / "piece.parquet", [10] * 3)
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet", 3, ((local, "data/kartaview/shard-00001.parquet"),)
    )
    replaced = reshard.publish(fake, "kartaview", [entry])
    assert replaced == ["data/kartaview/shard-00000.parquet"]
    assert [p for p, _ in fake.uploads] == ["data/kartaview/shard-00001.parquet"]
    assert fake.deletes == ["data/kartaview/shard-00000.parquet"]
    assert not local.exists()


def test_publish_refuses_before_any_commit_when_the_rows_do_not_add_up(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 3)
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big})
    local = _shard(tmp_path / "piece.parquet", [10] * 2)
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet", 3, ((local, "data/kartaview/shard-00001.parquet"),)
    )
    with pytest.raises(RuntimeError):
        reshard.publish(fake, "kartaview", [entry])
    assert fake.uploads == [] and fake.deletes == []
    assert (hub_root / "data/kartaview/shard-00000.parquet").exists()


def test_reshard_source_replaces_only_the_files_over_the_limit(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 5)
    small = _shard(tmp_path / "small.parquet", [1])
    fake = FakeHub(
        hub_root, {"data/inaturalist/shard-00000.parquet": big, "data/inaturalist/shard-00001.parquet": small}
    )
    replaced = reshard.reshard_source(
        fake, fake, "inaturalist", tmp_path, max_bytes=big.stat().st_size - 1, budget=25
    )
    assert replaced == ["data/inaturalist/shard-00000.parquet"]
    assert fake.deletes == ["data/inaturalist/shard-00000.parquet"]
    assert [p for p, _ in fake.uploads] == [
        "data/inaturalist/shard-00002.parquet",
        "data/inaturalist/shard-00003.parquet",
    ]
    assert (hub_root / "data/inaturalist/shard-00001.parquet").exists()


def test_reshard_source_commits_in_groups(tmp_path, hub_root, monkeypatch):
    a = _shard(tmp_path / "a.parquet", [10] * 2)
    b = _shard(tmp_path / "b.parquet", [10] * 2)
    fake = FakeHub(hub_root, {"data/flickr/shard-00000.parquet": a, "data/flickr/shard-00001.parquet": b})
    commits = []
    real_commit = reshard.hub.commit

    def counting_commit(api, adds, deletes, message):
        commits.append(deletes)
        real_commit(api, adds, deletes, message)

    monkeypatch.setattr(reshard.hub, "commit", counting_commit)
    replaced = reshard.reshard_source(fake, fake, "flickr", tmp_path, max_bytes=1, budget=10, commit_bytes=1)
    assert replaced == ["data/flickr/shard-00000.parquet", "data/flickr/shard-00001.parquet"]
    assert commits == [["data/flickr/shard-00000.parquet"], ["data/flickr/shard-00001.parquet"]]


def test_reshard_source_without_big_files_does_nothing(tmp_path, hub_root):
    small = _shard(tmp_path / "small.parquet", [1])
    fake = FakeHub(hub_root, {"data/flickr/shard-00000.parquet": small})
    assert reshard.reshard_source(fake, fake, "flickr", tmp_path) == []
    assert fake.uploads == [] and fake.deletes == []


def test_main_reshards_the_source_with_the_hub_clients(tmp_path, monkeypatch, hub_root, capsys):
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    fake = FakeHub(hub_root)
    monkeypatch.setattr(reshard, "HfApi", lambda token: fake)
    monkeypatch.setattr(reshard, "HfFileSystem", lambda token: fake)
    reshard.main(["--source", "flickr"])
    assert "flickr: 0 files re-sharded" in capsys.readouterr().out


def test_main_rejects_an_unknown_source():
    with pytest.raises(SystemExit):
        reshard.main(["--source", "unknown"])


def test_split_offsets_resets_the_budget_after_each_piece():
    # after the cut at index 2 the next piece must start from zero, so the tail is one piece of three
    assert reshard.split_offsets([10, 10, 10, 12, 12, 1], 25) == [(0, 3), (3, 3)]


def test_stage_file_creates_the_staging_folder_when_the_work_folder_is_new(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 2)
    fake = FakeHub(hub_root, {"data/flickr/shard-00000.parquet": big})
    work = tmp_path / "deep" / "work"
    entry = reshard.stage_file(fake, "data/flickr/shard-00000.parquet", itertools.count(1), work, budget=100)
    assert entry.pieces[0][0] == work / "reshard" / "shard-00001.parquet"
    assert entry.pieces[0][0].exists()


def test_publish_commits_with_a_message_that_names_the_source(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 3)
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big})
    local = _shard(tmp_path / "piece.parquet", [10] * 3)
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet", 3, ((local, "data/kartaview/shard-00001.parquet"),)
    )
    reshard.publish(fake, "kartaview", [entry])
    assert fake.uploads == [
        ("data/kartaview/shard-00001.parquet", "reshard kartaview: replace 1 big files by smaller ones")
    ]


def test_reshard_source_ignores_the_big_files_of_other_sources(tmp_path, hub_root):
    other = _shard(tmp_path / "other.parquet", [10] * 5)
    fake = FakeHub(hub_root, {"data/flickr/shard-00000.parquet": other})
    assert reshard.reshard_source(fake, fake, "kartaview", tmp_path, max_bytes=1, budget=25) == []
    assert fake.deletes == [] and (hub_root / "data/flickr/shard-00000.parquet").exists()


def test_publish_discards_the_staged_pieces_when_the_commit_fails(tmp_path, hub_root, monkeypatch):
    big = _shard(tmp_path / "big.parquet", [10] * 3)
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big})
    local = _shard(tmp_path / "piece.parquet", [10] * 3)
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet", 3, ((local, "data/kartaview/shard-00001.parquet"),)
    )

    def rate_limited(*args, **kwargs):
        raise ConnectionError("429 Too Many Requests")

    monkeypatch.setattr(reshard.hub, "commit", rate_limited)
    with pytest.raises(ConnectionError):
        reshard.publish(fake, "kartaview", [entry])
    assert not local.exists()
    assert (hub_root / "data/kartaview/shard-00000.parquet").exists()
