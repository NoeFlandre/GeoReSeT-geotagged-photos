import itertools

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos import reshard

META = {b"huggingface": b'{"info": {"features": {"image": {"_type": "Image"}}}}'}


def _shard(path, sizes):
    table = pa.table({"photo_id": [str(i) for i in range(len(sizes))], "bytes": sizes})
    pq.write_table(table.replace_schema_metadata(META), path)
    return path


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
        "data/kartaview/shard-00003.parquet",
    ]
    rows = [pq.read_table(local) for local, _ in entry.pieces]
    assert [t.num_rows for t in rows] == [2, 2, 1]
    assert rows[0].schema.metadata == META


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
    replaced = reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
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
        reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
    assert fake.uploads == [] and fake.deletes == []
    assert (hub_root / "data/kartaview/shard-00000.parquet").exists()


def test_reshard_source_replaces_only_the_files_over_the_limit(tmp_path, hub_root):
    big = _shard(tmp_path / "big.parquet", [10] * 5)
    small = _shard(tmp_path / "small.parquet", [1])
    fake = FakeHub(
        hub_root, {"data/flickr/shard-00000.parquet": big, "data/flickr/shard-00001.parquet": small}
    )
    replaced = reshard.reshard_source(
        fake, fake, "flickr", tmp_path, max_bytes=big.stat().st_size - 1, budget=25
    )
    assert replaced == ["data/flickr/shard-00000.parquet"]
    assert fake.deletes == ["data/flickr/shard-00000.parquet"]
    assert [p for p, _ in fake.uploads] == [
        "data/flickr/shard-00002.parquet",
        "data/flickr/shard-00003.parquet",
        "data/flickr/shard-00004.parquet",
    ]
    assert (hub_root / "data/flickr/shard-00001.parquet").exists()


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
    monkeypatch.setattr("georeset_photos.hub.HfApi", lambda token: fake)
    monkeypatch.setattr("georeset_photos.hub.HfFileSystem", lambda token: fake)
    reshard.main(["--source", "flickr"])
    assert "flickr: 0 files re-sharded" in capsys.readouterr().out


def test_main_rejects_an_unknown_source():
    with pytest.raises(SystemExit):
        reshard.main(["--source", "unknown"])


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
    reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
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
        reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
    assert not local.exists()
    assert (hub_root / "data/kartaview/shard-00000.parquet").exists()


def test_stage_file_splits_the_captions_and_embeddings_with_their_photos(tmp_path, hub_root, write_table):
    big = _shard(tmp_path / "big.parquet", [10] * 5)
    captions = write_table(
        tmp_path / "c.parquet", {"photo_id": ["0", "1", "2", "3", "4"], "caption": ["a", "b", "c", "d", "e"]}
    )
    fake = FakeHub(
        hub_root,
        {
            "data/kartaview/shard-00000.parquet": big,
            "captions/gemma-4-E4B-it/kartaview/shard-00000.parquet": captions,
        },
    )
    entry = reshard.stage_file(
        fake,
        "data/kartaview/shard-00000.parquet",
        itertools.count(1),
        tmp_path,
        budget=25,
        companions=frozenset({"captions/gemma-4-E4B-it/kartaview/shard-00000.parquet"}),
    )
    assert entry.homes == (
        ("0", "kartaview/shard-00001.parquet"),
        ("1", "kartaview/shard-00001.parquet"),
        ("2", "kartaview/shard-00002.parquet"),
        ("3", "kartaview/shard-00002.parquet"),
        ("4", "kartaview/shard-00003.parquet"),
    )
    [companion] = entry.companions
    assert (
        companion.original == "captions/gemma-4-E4B-it/kartaview/shard-00000.parquet" and companion.rows == 5
    )
    assert [repo for _, repo in companion.pieces] == [
        "captions/gemma-4-E4B-it/kartaview/shard-00001.parquet",
        "captions/gemma-4-E4B-it/kartaview/shard-00002.parquet",
        "captions/gemma-4-E4B-it/kartaview/shard-00003.parquet",
    ]
    assert [pq.read_table(local)["caption"].to_pylist() for local, _ in companion.pieces] == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]


def test_check_staged_refuses_companion_rows_that_do_not_add_up(tmp_path):
    local = _shard(tmp_path / "piece.parquet", [1, 2, 3])
    companion = reshard.Companion("captions/x/a.parquet", 4, ((local, "captions/x/b.parquet"),))
    entry = reshard.Staged("data/x/a.parquet", 3, ((local, "data/x/b.parquet"),), companions=(companion,))
    with pytest.raises(RuntimeError, match=r"captions/x/a\.parquet"):
        reshard.check_staged([entry])


def test_publish_moves_the_companions_and_the_index_rows_in_one_commit(tmp_path, hub_root, write_table):
    big = _shard(tmp_path / "big.parquet", [10] * 3)
    captions = write_table(tmp_path / "c.parquet", {"photo_id": ["0", "1", "2"], "caption": ["a", "b", "c"]})
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["kartaview"] * 3,
            "photo_id": ["0", "1", "2"],
            "status": ["ok"] * 3,
            "bytes": [10] * 3,
            "shard": ["kartaview/shard-00000.parquet"] * 3,
        },
    )
    fake = FakeHub(
        hub_root,
        {
            "data/kartaview/shard-00000.parquet": big,
            "captions/gemma-4-E4B-it/kartaview/shard-00000.parquet": captions,
            "index/part-00000.parquet": index,
        },
    )
    piece = _shard(tmp_path / "piece.parquet", [10] * 3)
    piece_captions = write_table(
        tmp_path / "pc.parquet", {"photo_id": ["0", "1", "2"], "caption": ["a", "b", "c"]}
    )
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet",
        3,
        ((piece, "data/kartaview/shard-00001.parquet"),),
        companions=(
            reshard.Companion(
                "captions/gemma-4-E4B-it/kartaview/shard-00000.parquet",
                3,
                ((piece_captions, "captions/gemma-4-E4B-it/kartaview/shard-00001.parquet"),),
            ),
        ),
        homes=tuple((photo, "kartaview/shard-00001.parquet") for photo in ["0", "1", "2"]),
    )
    reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
    assert sorted(fake.deletes) == [
        "captions/gemma-4-E4B-it/kartaview/shard-00000.parquet",
        "data/kartaview/shard-00000.parquet",
    ]
    assert sorted(path for path, _ in fake.uploads) == [
        "captions/gemma-4-E4B-it/kartaview/shard-00001.parquet",
        "data/kartaview/shard-00001.parquet",
        "index/part-00000.parquet",
    ]
    assert (
        pq.read_table(hub_root / "index/part-00000.parquet")["shard"].to_pylist()
        == ["kartaview/shard-00001.parquet"] * 3
    )


def test_publish_leaves_the_index_parts_without_moved_photos_alone(tmp_path, hub_root, write_table):
    big = _shard(tmp_path / "big.parquet", [10] * 2)
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["flickr"],
            "photo_id": ["9"],
            "status": ["ok"],
            "bytes": [1],
            "shard": ["flickr/shard-00009.parquet"],
        },
    )
    fake = FakeHub(hub_root, {"data/kartaview/shard-00000.parquet": big, "index/part-00000.parquet": index})
    piece = _shard(tmp_path / "piece.parquet", [10] * 2)
    entry = reshard.Staged(
        "data/kartaview/shard-00000.parquet",
        2,
        ((piece, "data/kartaview/shard-00001.parquet"),),
        homes=(("0", "kartaview/shard-00001.parquet"), ("1", "kartaview/shard-00001.parquet")),
    )
    reshard.publish(fake, fake, "kartaview", [entry], tmp_path)
    assert [path for path, _ in fake.uploads] == ["data/kartaview/shard-00001.parquet"]


def test_shard_numbers_are_handed_out_once_each_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    numbers = reshard._Numbers(10)
    assert iter(numbers) is numbers
    with ThreadPoolExecutor(max_workers=8) as pool:
        drawn = list(pool.map(lambda _: next(numbers), range(400)))
    assert sorted(drawn) == list(range(10, 410))
