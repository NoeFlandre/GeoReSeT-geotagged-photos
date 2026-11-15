import polars as pl
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from hypothesis import given
from hypothesis import strategies as st

from recovery import fetch, schema
from recovery.hub import CommitBuffer


def _result(status="ok", content=b"IMG", ext="jpg", **extra) -> dict:
    base = {
        "origin": "raw",
        "platform": "flickr",
        "photo_id": "1",
        "status": status,
        "url": "https://x/1.jpg",
        "fetch_url": "https://x/1.jpg",
        "lat": 1.0,
        "lon": 2.0,
        "captured_at": "2020-01-01",
        "license": "CC BY 2.0",
        "country": "Peru",
        "continent": "south-america",
        "scene_id": 4,
        "cluster_id": None,
        "url_expires": None,
        "content": content,
        "ext": ext,
    }
    return {**base, **extra}


def _row(platform: str, photo_id: str) -> dict:
    return {
        "origin": "raw",
        "platform": platform,
        "photo_id": photo_id,
        "url": f"https://i/{photo_id}.jpg",
        "lat": 0.0,
        "lon": 0.0,
        "captured_at": "",
        "license": "",
        "country": "",
        "continent": "",
        "cluster_id": None,
        "scene_id": None,
        "url_expires": None,
    }


def _fake_download(item, tmp_dir):
    if item["photo_id"] == "bad":
        return {**item, "status": "http_404", "content": None, "ext": None}
    return {**item, "status": "ok", "content": b"DATA" * 10, "ext": "jpg"}


def test_pending_skips_stored_photos():
    rows = [{"platform": "flickr", "photo_id": "1"}, {"platform": "flickr", "photo_id": "2"}]
    assert fetch.pending(rows, {("flickr", "1")}) == [{"platform": "flickr", "photo_id": "2"}]


def test_to_row_stores_bytes_and_path_when_ok():
    row = fetch.to_row(_result())
    assert row["image"] == {"bytes": b"IMG", "path": "flickr__1.jpg"}
    assert row["bytes"] == 3 and row["status"] == "ok" and row["scene_id"] == 4


def test_to_row_for_a_failure_has_no_image_and_zero_bytes():
    row = fetch.to_row(_result(status="http_404", content=None, ext=None))
    assert row["image"] is None and row["bytes"] == 0 and row["status"] == "http_404"


def test_to_row_fills_missing_attributes_with_none():
    row = fetch.to_row(
        {"platform": "kartaview", "photo_id": "9", "content": None, "ext": None, "status": "x"}
    )
    assert row["lat"] is None and row["cluster_id"] is None
    assert set(row) == set(schema.COLUMNS)


def test_write_shard_round_trips_with_the_image_feature(tmp_path):
    path = tmp_path / "shard-00000.parquet"
    fetch.write_shard(
        [fetch.to_row(_result()), fetch.to_row(_result(status="http_404", content=None, ext=None))], path
    )
    table = pq.read_table(path)
    assert table.num_rows == 2
    assert table.column("status").to_pylist() == ["ok", "http_404"]
    assert table.column("image").to_pylist()[0] == {"bytes": b"IMG", "path": "flickr__1.jpg"}
    assert b"huggingface" in table.schema.metadata


def test_cut_shards_closes_at_the_budget_and_keeps_the_rest():
    results = [_result(content=b"x" * n) for n in (30, 30, 30, 10)]
    shards, rest = fetch.cut_shards(results, budget=60)
    assert [len(s) for s in shards] == [2]
    assert [len(r["content"] or b"") for r in rest] == [30, 10]


def test_cut_shards_with_nothing_complete_keeps_everything():
    results = [_result(content=b"x" * 5)]
    assert fetch.cut_shards(results, budget=100) == ([], results)


def test_run_source_stores_all_rows_in_shards_under_the_budget(tmp_path, monkeypatch, hub_root):
    monkeypatch.setattr(fetch, "CHUNK_ROWS", 2)
    monkeypatch.setattr(fetch, "SHARD_IMAGE_BYTES", 40)
    rows = [_row("inaturalist", str(i)) for i in range(5)]

    def download(item, tmp_dir):
        return {**item, "status": "ok", "content": b"x" * 10, "ext": "jpg"}

    hub = FakeHub(hub_root)
    count = fetch.run_source(
        "inaturalist",
        rows,
        first_shard=3,
        workers=2,
        work=tmp_path,
        download=download,
        publish=CommitBuffer(hub, "inaturalist"),
    )
    assert count == 2
    assert [p for p, _ in hub.uploads] == [
        "data/inaturalist/shard-00003.parquet",
        "data/inaturalist/shard-00004.parquet",
    ]
    assert pq.read_table(hub_root / "data/inaturalist/shard-00003.parquet").num_rows == 4
    assert pq.read_table(hub_root / "data/inaturalist/shard-00004.parquet").num_rows == 1
    assert list((tmp_path / "shards" / "inaturalist").iterdir()) == []
    assert not (tmp_path / "tmp" / "inaturalist").exists()


def test_run_source_keeps_failures_in_the_shard_without_image(tmp_path, hub_root):
    rows = [_row("flickr", "1"), _row("flickr", "bad")]
    hub = FakeHub(hub_root)
    fetch.run_source(
        "flickr",
        rows,
        first_shard=0,
        workers=1,
        work=tmp_path,
        download=_fake_download,
        publish=CommitBuffer(hub, "flickr"),
    )
    table = pq.read_table(hub_root / "data/flickr/shard-00000.parquet")
    assert table.column("status").to_pylist() == ["ok", "http_404"]
    assert table.column("image").to_pylist()[1] is None


def test_run_source_uses_the_medium_link_for_inaturalist(tmp_path, hub_root):
    seen = []

    def download(item, tmp_dir):
        seen.append(item["fetch_url"])
        return _fake_download(item, tmp_dir)

    row = {**_row("inaturalist", "1"), "url": "https://s3/photos/1/original.jpg"}
    fetch.run_source(
        "inaturalist",
        [row],
        first_shard=0,
        workers=1,
        work=tmp_path,
        download=download,
        publish=CommitBuffer(FakeHub(hub_root), "inaturalist"),
    )
    assert seen == ["https://s3/photos/1/medium.jpg"]


def test_run_source_without_rows_writes_nothing(tmp_path, hub_root):
    hub = FakeHub(hub_root)
    count = fetch.run_source(
        "flickr",
        [],
        first_shard=0,
        workers=1,
        work=tmp_path,
        download=_fake_download,
        publish=CommitBuffer(hub, "flickr"),
    )
    assert count == 0 and hub.uploads == []


def test_main_fetches_only_what_is_missing(tmp_path, monkeypatch, hub_root):
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "kartaview"],
            "photo_id": ["1", "2", "3"],
            "url": ["https://f/1.jpg", "https://f/2.jpg", "https://k/3.jpg"],
        }
    ).write_parquet(tmp_path / "manifest.parquet")
    hub = FakeHub(hub_root)
    monkeypatch.setattr(fetch, "HfApi", lambda token: hub)
    monkeypatch.setattr(fetch, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(fetch.hub, "stored_photos", lambda api, fs, source: ({("flickr", "1")}, []))
    seen = []

    def download(item, tmp_dir):
        seen.append(item["photo_id"])
        return _fake_download(item, tmp_dir)

    monkeypatch.setattr(fetch, "download_one", download)
    fetch.main(["--source", "flickr", "--workers", "2"])
    assert seen == ["2"]
    assert hub.uploads == [("data/flickr/shard-00000.parquet", "flickr: new shards")]


def test_main_reads_the_manifest_in_slices_and_numbers_the_shards_across_them(
    tmp_path, monkeypatch, hub_root
):
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(fetch, "MANIFEST_SLICE_ROWS", 2)
    pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "url": ["https://f/1.jpg", "https://f/2.jpg", "https://f/3.jpg"],
        }
    ).write_parquet(tmp_path / "manifest.parquet")
    hub = FakeHub(hub_root)
    monkeypatch.setattr(fetch, "HfApi", lambda token: hub)
    monkeypatch.setattr(fetch, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(fetch.hub, "stored_photos", lambda api, fs, source: ({("flickr", "1")}, []))
    seen = []

    def download(item, tmp_dir):
        seen.append(item["photo_id"])
        return _fake_download(item, tmp_dir)

    monkeypatch.setattr(fetch, "download_one", download)
    fetch.main(["--source", "flickr", "--workers", "2"])
    assert seen == ["2", "3"]
    assert [path for path, _ in hub.uploads] == [
        "data/flickr/shard-00000.parquet",
        "data/flickr/shard-00001.parquet",
    ]


def test_main_rejects_an_unknown_source():
    with pytest.raises(SystemExit):
        fetch.main(["--source", "unknown"])


class _RecordingBuffer(CommitBuffer):
    """A CommitBuffer that records when each shard is staged, to order it against the downloads."""

    def __init__(self, hub, events):
        super().__init__(hub, "recording")
        self.events = events

    def add(self, local, repo_path):
        self.events.append(("staged", repo_path))
        super().add(local, repo_path)


def test_run_source_stages_each_shard_as_soon_as_it_is_full(tmp_path, monkeypatch, hub_root):
    monkeypatch.setattr(fetch, "CHUNK_ROWS", 2)
    monkeypatch.setattr(fetch, "SHARD_IMAGE_BYTES", 10)
    events = []

    def download(item, tmp_dir):
        events.append(("downloaded", item["photo_id"]))
        return {**item, "status": "ok", "content": b"x" * 10, "ext": "jpg"}

    rows = [_row("flickr", str(i)) for i in range(4)]
    publish = _RecordingBuffer(FakeHub(hub_root), events)
    assert (
        fetch.run_source(
            "flickr", rows, first_shard=0, workers=1, work=tmp_path, download=download, publish=publish
        )
        == 4
    )
    assert events.index(("staged", "data/flickr/shard-00000.parquet")) < events.index(("downloaded", "3"))


def test_cut_shards_keeps_each_shard_within_the_budget_unless_one_result_is_bigger():
    results = [_result(content=b"x" * n) for n in (50, 30, 30, 20)]
    shards, rest = fetch.cut_shards(results, budget=60)
    assert [[len(r["content"]) for r in shard] for shard in shards] == [[50], [30, 30]]
    assert [len(r["content"]) for r in rest] == [20]


@given(
    st.lists(st.integers(min_value=0, max_value=100), max_size=40), st.integers(min_value=1, max_value=150)
)
def test_cut_shards_keeps_every_result_in_order(sizes, budget):
    results = [_result(content=b"x" * n) for n in sizes]
    shards, rest = fetch.cut_shards(results, budget)
    assert [r for shard in shards for r in shard] + rest == results
