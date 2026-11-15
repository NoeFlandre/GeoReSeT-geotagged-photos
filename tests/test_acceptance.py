import polars as pl
import pytest
from fakes import FakeHub

from recovery import cli, fetch, verify


def _download(item, tmp_dir):
    if item["photo_id"] == "bad":
        return {**item, "status": "http_404", "content": None, "ext": None}
    return {**item, "status": "ok", "content": f"IMG-{item['photo_id']}".encode(), "ext": "jpg"}


@pytest.fixture
def dataset(tmp_path, monkeypatch, hub_root):
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "bad"],
            "url": ["https://f/1.jpg", "https://f/2.jpg", "https://f/bad.jpg"],
        }
    ).write_parquet(tmp_path / "manifest.parquet")
    hub = FakeHub(hub_root)
    for module in (fetch, verify):
        monkeypatch.setattr(module, "HfApi", lambda token: hub)
        monkeypatch.setattr(module, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(fetch, "download_one", _download)
    return hub


def _verify(capsys) -> tuple[object, str]:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["verify"])
    return exit_info.value.code, capsys.readouterr().out


def test_fetch_then_verify_passes(dataset, capsys):
    cli.main(["fetch", "--source", "flickr", "--workers", "2"])
    code, out = _verify(capsys)
    assert code == 0
    assert "photos stored: 2, stored more than once: 0" in out
    assert out.endswith("OK\n")


def test_fetching_again_does_not_retry_photos_stored_or_refused_for_good(dataset, monkeypatch):
    attempts: list[str] = []

    def download(item, tmp_dir):
        attempts.append(item["photo_id"])
        return _download(item, tmp_dir)

    monkeypatch.setattr(fetch, "download_one", download)
    cli.main(["fetch", "--source", "flickr", "--workers", "2"])
    assert sorted(attempts) == ["1", "2", "bad"]
    attempts.clear()
    cli.main(["fetch", "--source", "flickr", "--workers", "2"])
    assert attempts == []


def test_verify_fails_when_a_file_is_over_the_limit(dataset, capsys, monkeypatch):
    cli.main(["fetch", "--source", "flickr", "--workers", "2"])
    monkeypatch.setattr(verify, "MAX_FILE_BYTES", 10)
    code, out = _verify(capsys)
    assert code == 1
    assert "TOO BIG: data/flickr/shard-00000.parquet" in out
    assert out.endswith("FAILED\n")


def test_an_unknown_source_is_refused_by_the_command_line(dataset):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "--source", "nope"])
    assert exit_info.value.code == 2
