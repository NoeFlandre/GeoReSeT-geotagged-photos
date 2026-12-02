import io
import json
import urllib.error
from email.message import Message

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from georeset_photos import mapillary_fetch as fetch
from georeset_photos.schema import SCHEMA


def _source(rows):
    """A source table with the columns the fetch reads. rows: (platform, Image_URL)."""
    return pa.table(
        {
            "Platform": [p for p, _ in rows],
            "Image_URL": [u for _, u in rows],
            "Latitude": [1.0] * len(rows),
            "Longitude": [2.0] * len(rows),
            "Captured_At": ["2024-01-01"] * len(rows),
            "License": ["CC-BY-SA"] * len(rows),
            "country": ["FR"] * len(rows),
            "continent": ["EU"] * len(rows),
        }
    )


def _http(code):
    return urllib.error.HTTPError("https://graph.mapillary.com", code, "x", Message(), None)


def test_candidates_keep_mapillary_links_once_and_sorted():
    table = _source(
        [
            ("mapillary", "mapillary://200"),
            ("mapillary", "mapillary://100"),
            ("mapillary", "mapillary://100"),
            ("flickr", "mapillary://300"),
            ("mapillary", "https://example.org/x.jpg"),
        ]
    )
    frame = fetch.candidates(table)
    assert frame["photo_id"].to_list() == ["100", "200"]


def test_choose_skips_stored_photos_and_takes_the_limit_at_random_but_fixed():
    frame = pl.DataFrame({"photo_id": [str(i) for i in range(100)]})
    stored = {"5", "6"}
    first = fetch.choose(frame, stored, 10)
    again = fetch.choose(frame, stored, 10)
    assert first.height == 10
    assert set(first["photo_id"].to_list()).isdisjoint(stored)
    assert first["photo_id"].to_list() == again["photo_id"].to_list()


def test_choose_takes_everything_when_fewer_than_the_limit():
    frame = pl.DataFrame({"photo_id": ["1", "2", "3"]})
    assert fetch.choose(frame, {"2"}, 10)["photo_id"].to_list() == ["1", "3"]


def test_throttle_spaces_the_starts(monkeypatch):
    sleeps = []
    monkeypatch.setattr(fetch.time, "sleep", lambda s: sleeps.append(round(s, 2)))
    throttle = fetch.Throttle(0.5)
    for _ in range(3):
        throttle.wait()
    assert sleeps[0] == 0.0
    assert sleeps[1:] == [0.5, 1.0]


def test_fetch_photo_returns_the_bytes_and_the_thumbnail_url(monkeypatch):
    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: "https://cdn/x.jpg")
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    result = fetch.fetch_photo("tok", "1", fetch.Throttle(0))
    assert result == {"status": "ok", "data": b"jpeg", "fetch_url": "https://cdn/x.jpg"}


def test_fetch_photo_records_a_refusal_for_good(monkeypatch):
    def refused(token, pid):
        raise _http(404)

    monkeypatch.setattr(fetch, "graph_thumb_url", refused)
    result = fetch.fetch_photo("tok", "1", fetch.Throttle(0))
    assert result == {"status": "http_404", "data": None, "fetch_url": None}


def test_fetch_photo_retries_a_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr(fetch, "RETRY_WAIT_S", 0)
    calls = []

    def flaky(token, pid):
        calls.append(pid)
        if len(calls) == 1:
            raise _http(429)
        return "https://cdn/x.jpg"

    monkeypatch.setattr(fetch, "graph_thumb_url", flaky)
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    result = fetch.fetch_photo("tok", "1", fetch.Throttle(0))
    assert result is not None
    assert result["status"] == "ok"
    assert len(calls) == 2


def test_fetch_photo_leaves_a_persistent_server_error_for_later(monkeypatch):
    monkeypatch.setattr(fetch, "RETRY_WAIT_S", 0)

    def broken(token, pid):
        raise _http(500)

    monkeypatch.setattr(fetch, "graph_thumb_url", broken)
    assert fetch.fetch_photo("tok", "1", fetch.Throttle(0)) is None


def test_row_of_matches_the_dataset_schema():
    source = {
        "Latitude": 1.0,
        "Longitude": 2.0,
        "Captured_At": "2024",
        "License": "CC-BY-SA",
        "country": "FR",
        "continent": "EU",
    }
    row = fetch.row_of(source, "7", {"status": "ok", "data": b"jpeg", "fetch_url": "https://cdn/x.jpg"})
    table = pa.Table.from_pylist([row], schema=SCHEMA)
    assert table.column("url").to_pylist() == ["mapillary://7"]
    assert table.column("bytes").to_pylist() == [4]
    assert table.column("image").to_pylist()[0]["bytes"] == b"jpeg"


def test_run_stores_the_ok_and_refused_photos_as_one_shard(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(fetch, "PHOTOS_PER_SHARD", 400)
    monkeypatch.setattr(fetch, "MIN_INTERVAL_S", 0)
    monkeypatch.setattr(
        fetch,
        "graph_thumb_url",
        lambda token, pid: (_ for _ in ()).throw(_http(404)) if pid == "2" else "https://cdn/x",
    )
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    table = _source([("mapillary", "mapillary://1"), ("mapillary", "mapillary://2")])
    hub = FakeHub(hub_root)
    counts = fetch.run(hub, hub, "tok", 10, tmp_path / "work", table)
    assert counts == {
        "chosen": 2,
        "stored_ok": 1,
        "refused_for_good": 1,
        "not_stored_retry_later": 0,
        "shards_written": 1,
    }
    stored = pq.read_table(hub_root / "data/mapillary/shard-00000.parquet")
    assert sorted(stored.column("status").to_pylist()) == ["http_404", "ok"]


def test_run_skips_photos_already_stored(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(fetch, "MIN_INTERVAL_S", 0)
    asked = []
    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: asked.append(pid) or "https://cdn/x")
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    monkeypatch.setattr(fetch.hub, "stored_photos", lambda api, fs, source: ({("mapillary", "1")}, []))
    table = _source([("mapillary", "mapillary://1"), ("mapillary", "mapillary://2")])
    hub = FakeHub(hub_root)
    counts = fetch.run(hub, hub, "tok", 10, tmp_path / "work", table)
    assert asked == ["2"]
    assert counts["chosen"] == 1


def test_parser_has_a_limit_of_2000_by_default():
    assert fetch._parser().parse_args([]).limit == 2000


def test_graph_thumb_url_asks_the_graph_api_for_the_thumbnail(monkeypatch):
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(json.dumps({"id": "7", "thumb_1024_url": "https://cdn/x.jpg"}).encode())

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    assert fetch.graph_thumb_url("tok", "7") == "https://cdn/x.jpg"
    assert asked[0].startswith("https://graph.mapillary.com/7?")
    assert "access_token=tok" in asked[0]


def test_image_bytes_reads_the_thumbnail(monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"jpeg"))
    assert fetch.image_bytes("https://cdn/x.jpg") == b"jpeg"


def test_fetch_photo_leaves_a_persistent_network_error_for_later(monkeypatch):
    monkeypatch.setattr(fetch, "RETRY_WAIT_S", 0)
    calls = []

    def offline(token, pid):
        calls.append(pid)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(fetch, "graph_thumb_url", offline)
    assert fetch.fetch_photo("tok", "1", fetch.Throttle(0)) is None
    assert len(calls) == fetch.RETRIES


def test_call_without_any_attempt_is_an_error(monkeypatch):
    monkeypatch.setattr(fetch, "RETRIES", 0)
    with pytest.raises(RuntimeError, match="unreachable"):
        fetch._call(lambda: "never")


def test_read_source_reads_the_columns_of_the_bucket_file(tmp_path):
    local = tmp_path / "source.parquet"
    table = _source([("mapillary", "mapillary://1")]).append_column("extra", pa.array([0]))
    pq.write_table(table, local)

    class Bucket:
        def open(self, path, mode="rb"):
            assert path == fetch.BUCKET_FILE
            return local.open(mode)

        def info(self, path):
            return {"size": local.stat().st_size}

    assert fetch.read_source(Bucket()).column_names == fetch.SOURCE_COLUMNS
