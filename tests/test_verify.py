import pytest
from fakes import FakeHub

from georeset_photos import verify


def _shard(write_table, path, rows):
    platform, photo_id, status = zip(*rows, strict=True)
    return write_table(path, {"platform": list(platform), "photo_id": list(photo_id), "status": list(status)})


def test_a_clean_dataset_passes(hub_root, write_table, tmp_path):
    hub = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": _shard(
                write_table, tmp_path / "a.parquet", [("flickr", "1", "ok"), ("flickr", "2", "http_404")]
            ),
            "index/part-00000.parquet": _shard(write_table, tmp_path / "i.parquet", [("flickr", "1", "ok")]),
        },
    )
    report = verify.check_dataset(hub, hub)
    assert report.ok and report.files == 2 and report.stored == 1 and report.duplicates == 0
    assert report.too_big == []


def test_a_file_over_the_limit_fails_the_check(hub_root, write_table, tmp_path):
    hub = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": _shard(
                write_table, tmp_path / "a.parquet", [("flickr", "1", "ok")]
            ),
        },
    )
    report = verify.check_dataset(hub, hub, max_bytes=1)
    assert not report.ok and report.too_big == ["data/flickr/shard-00000.parquet"]


def test_a_photo_stored_twice_fails_the_check(hub_root, write_table, tmp_path):
    hub = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": _shard(
                write_table, tmp_path / "a.parquet", [("flickr", "1", "ok")]
            ),
            "data/flickr/shard-00001.parquet": _shard(
                write_table, tmp_path / "b.parquet", [("flickr", "1", "ok")]
            ),
        },
    )
    report = verify.check_dataset(hub, hub)
    assert not report.ok and report.duplicates == 1 and report.stored == 1


def test_main_exits_zero_on_a_clean_dataset(hub_root, write_table, tmp_path, monkeypatch, capsys):
    hub = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": _shard(
                write_table, tmp_path / "a.parquet", [("flickr", "1", "ok")]
            ),
        },
    )
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("georeset_photos.hub.HfApi", lambda token: hub)
    monkeypatch.setattr("georeset_photos.hub.HfFileSystem", lambda token: hub)
    with pytest.raises(SystemExit) as exit_info:
        verify.main()
    assert exit_info.value.code == 0
    assert "OK" in capsys.readouterr().out


def test_main_exits_one_and_names_the_big_file(hub_root, write_table, tmp_path, monkeypatch, capsys):
    hub = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": _shard(
                write_table, tmp_path / "a.parquet", [("flickr", "1", "ok")]
            ),
        },
    )
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr("georeset_photos.hub.HfApi", lambda token: hub)
    monkeypatch.setattr("georeset_photos.hub.HfFileSystem", lambda token: hub)
    monkeypatch.setattr(verify, "MAX_FILE_BYTES", 1)
    with pytest.raises(SystemExit) as exit_info:
        verify.main()
    assert exit_info.value.code == 1
    assert "TOO BIG: data/flickr/shard-00000.parquet" in capsys.readouterr().out
