import polars as pl
import pyarrow as pa
import pytest
from fakes import FakeHub

from recovery import index, manifest

NO_EMBEDDINGS = pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, "embedded": pl.Boolean})


def _status(url, status):
    frame = pl.DataFrame(
        {"url": pl.Series([url], dtype=pl.String), "status": pl.Series([status], dtype=pl.String)}
    )
    return frame.select(out=index.status_expr()).item()


@pytest.mark.parametrize(
    ("url", "status", "expected"),
    [
        ("https://a/1.jpg", "ok", "ok"),
        ("https://a/1.jpg", "http_404", "http_404"),
        ("https://a/1.jpg", None, "not_attempted"),
        ("mapillary://9", None, "no_public_link_mapillary_key"),
        ("kartaview://9", None, "no_public_link_kartaview_key"),
        ("/home/author/1.jpg", None, "no_public_link_local_path"),
        (None, None, "no_public_link_local_path"),
    ],
)
def test_status_expr_gives_the_reason_for_each_case(url, status, expected):
    assert _status(url, status) == expected


def test_best_attempts_prefers_the_ok_attempt_then_the_first():
    attempts = pl.DataFrame(
        {
            "platform": ["f", "f", "f", "f"],
            "photo_id": ["1", "1", "2", "2"],
            "status": ["http_404", "ok", "http_429", "http_404"],
            "bytes": [0, 9, 0, 0],
            "shard": ["a", "b", "a", "b"],
        }
    )
    best = index.best_attempts(attempts).sort("photo_id")
    assert best["status"].to_list() == ["ok", "http_429"]
    assert best["shard"].to_list() == ["b", "a"]


def test_read_attempts_tags_each_row_with_its_shard(hub_root, write_table):
    local = write_table(
        hub_root.parent / "s.parquet", {"platform": ["f"], "photo_id": ["1"], "status": ["ok"], "bytes": [5]}
    )
    fake = FakeHub(hub_root, {"data/flickr/shard-00000.parquet": local})
    out = index.read_attempts(fake, ["data/flickr/shard-00000.parquet"])
    assert out.row(0, named=True) == {
        "platform": "f",
        "photo_id": "1",
        "status": "ok",
        "bytes": 5,
        "shard": "flickr/shard-00000.parquet",
    }


def test_read_attempts_without_shards_is_empty(hub_root):
    out = index.read_attempts(FakeHub(hub_root), [])
    assert out.height == 0 and out.columns == ["platform", "photo_id", "status", "bytes", "shard"]


RAW_TABLE = pa.table(
    {
        "Platform": ["flickr", "flickr", "mapillary"],
        "Photo_ID": ["1", "2", "9"],
        "Image_URL": ["https://f/1.jpg", "/home/a/2.jpg", "mapillary://9"],
        "Latitude": [1.0, 2.0, 3.0],
        "Longitude": [4.0, 5.0, 6.0],
        "Captured_At": ["2020", "2021", "2022"],
        "License": ["CC BY 2.0", "CC BY 2.0", "CC BY 4.0"],
        "country": ["Peru", "Peru", "Chile"],
        "continent": ["south-america"] * 3,
    }
)


def _inputs():
    raw = manifest.normalize_raw(pl.DataFrame(RAW_TABLE))
    samples = manifest.parse_cluster_samples(
        'var CLUSTER_DATA = [{"id": 3, "samples": [{"id": "7", "platform": "kartaview", '
        '"url": "https://s/7.jpg", "lat": 5.0, "lon": 6.0, "captured_at": "2019", "license": "CC BY 2.0", '
        '"country": "Peru", "continent": "south-america"}]}];'
    )
    ours = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["1"], "scene_id": pl.Series([42], dtype=pl.Int32)}
    )
    return raw, manifest.build_manifest(raw, samples, ours), ours


def test_build_index_lists_every_photo_once_with_its_status():
    raw, man, ours = _inputs()
    attempts = pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "bytes": [123],
            "shard": ["flickr/shard-00000.parquet"],
        }
    )
    out = index.build_index(raw, man, ours, attempts, NO_EMBEDDINGS)
    assert out.height == 4
    assert out.select("platform", "photo_id").is_unique().all()
    by_key = {(r["platform"], r["photo_id"]): r for r in out.iter_rows(named=True)}
    assert by_key[("flickr", "1")]["status"] == "ok" and by_key[("flickr", "1")]["scene_id"] == 42
    assert by_key[("flickr", "1")]["shard"] == "flickr/shard-00000.parquet"
    assert by_key[("flickr", "2")]["status"] == "no_public_link_local_path"
    assert by_key[("mapillary", "9")]["status"] == "no_public_link_mapillary_key"
    assert by_key[("kartaview", "7")]["origin"] == "cluster_sample"
    assert by_key[("kartaview", "7")]["cluster_id"] == 3
    assert by_key[("kartaview", "7")]["status"] == "not_attempted"
    assert by_key[("flickr", "2")]["bytes"] == 0


def test_write_parts_splits_the_index_into_bounded_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "INDEX_ROWS_PER_PART", 2)
    table = pl.DataFrame({"n": [1, 2, 3, 4, 5]})
    parts = index.write_parts(table, tmp_path)
    assert [p.name for p in parts] == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
    assert [pl.read_parquet(p).height for p in parts] == [2, 2, 1]


def test_run_uploads_the_parts_and_removes_stale_ones(tmp_path, hub_root, write_table):
    audit = tmp_path / "audit"
    write_table(audit / "raw" / "geo_space_cleaned.parquet", RAW_TABLE)
    work = tmp_path / "work"
    work.mkdir()
    _, man, _ = _inputs()
    man.write_parquet(work / "manifest.parquet")
    shard = write_table(
        tmp_path / "s.parquet", {"platform": ["flickr"], "photo_id": ["1"], "status": ["ok"], "bytes": [9]}
    )
    fake = FakeHub(
        hub_root,
        {
            "data/flickr/shard-00000.parquet": shard,
            "index/part-00009.parquet": shard,  # left over from an older, longer index
        },
    )
    out = index.run(fake, fake, audit, work)
    assert out.height == 4
    assert fake.uploads == [("index/part-00000.parquet", "Update the photo index")]
    assert fake.deletes == ["index/part-00009.parquet"]
    assert pl.read_parquet(hub_root / "index" / "part-00000.parquet").height == 4


def test_main_builds_the_index_with_the_hub_clients(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_ROOT", str(tmp_path))
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    calls = []
    monkeypatch.setattr(index, "run", lambda api, fs, audit, work: calls.append((api, fs, audit, work)))
    monkeypatch.setattr(index, "HfApi", lambda token: ("api", token))
    monkeypatch.setattr(index, "HfFileSystem", lambda token: ("fs", token))
    index.main()
    assert calls == [(("api", "hf_test"), ("fs", "hf_test"), tmp_path, tmp_path / "work")]


def test_read_embedded_lists_the_photos_with_an_embedding(hub_root, write_table, tmp_path):
    shard = write_table(
        tmp_path / "e.parquet",
        {
            "platform": ["flickr", "flickr", "mapillary"],
            "photo_id": ["1", "2", "9"],
            "embedding": [[0.0], [0.0], [0.0]],
        },
    )
    fake = FakeHub(hub_root, {"embeddings/flickr/shard-00000.parquet": shard})
    out = index.read_embedded(fake, fake).sort("photo_id")
    assert out.rows() == [("flickr", "1", True), ("flickr", "2", True), ("mapillary", "9", True)]


def test_read_embedded_without_embeddings_is_empty(hub_root):
    fake = FakeHub(hub_root)
    out = index.read_embedded(fake, fake)
    assert out.height == 0 and out.columns == ["platform", "photo_id", "embedded"]


def test_build_index_marks_the_photos_that_have_an_embedding():
    raw, man, ours = _inputs()
    attempts = pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "bytes": [9],
            "shard": ["flickr/shard-00000.parquet"],
        }
    )
    embedded = pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "embedded": [True]})
    out = index.build_index(raw, man, ours, attempts, embedded)
    flags = {(r["platform"], r["photo_id"]): r["embedded"] for r in out.iter_rows(named=True)}
    assert flags[("flickr", "1")] is True and flags[("flickr", "2")] is False
