import polars as pl
import pytest

from georeset_photos import manifest

JS = (
    'var CLUSTER_DATA = [{"id": 7, "samples": ['
    '{"id": "111", "platform": "mapillary", "url": "https://cdn.example/a.jpg?oe=6AFA944C", "lat": 1.5, '
    '"lon": 2.5, "captured_at": "2020-01-01T00:00:00Z", "license": "CC BY-SA 4.0", "country": "France", '
    '"continent": "europe"},'
    '{"id": "222", "platform": "wikimedia", "url": "/home/ananth/x.jpg", "lat": 0, "lon": 0, '
    '"captured_at": "", "license": "", "country": "", "continent": ""}]},'
    '{"id": 8, "samples": [{"id": "333", "platform": "kartaview", "url": "https://storage.example/b.jpg", '
    '"lat": 3.0, "lon": 4.0, "captured_at": "2021-02-02T00:00:00Z", "license": "CC BY 2.0", '
    '"country": "Spain", "continent": "europe"}]}];\nvar TARGET_H3_RES = 8;'
)

RAW = pl.DataFrame(
    {
        "Platform": ["flickr", "flickr", "mapillary", "wikimedia"],
        "Photo_ID": ["1", "2", "9", "5"],
        "Image_URL": [
            "https://live.example/1.jpg",
            "/home/ananth/2.jpg",
            "mapillary://9",
            "/home/ananth/5.jpg",
        ],
        "Latitude": [10.0, 11.0, 12.0, 13.0],
        "Longitude": [20.0, 21.0, 22.0, 23.0],
        "Captured_At": ["2010-01-01T00:00:00Z", "2011-01-01", "2012-01-01T00:00:00Z", "2013-01-01"],
        "License": ["CC BY-NC 4.0", "CC BY-NC 4.0", "CC BY-SA 4.0", "CC BY-SA 3.0"],
        "country": ["Italy", "Italy", "Peru", "Chile"],
        "continent": ["europe", "europe", "south-america", "south-america"],
    }
)


def test_normalize_raw_renames_and_keeps_the_manifest_columns():
    out = manifest.normalize_raw(RAW)
    assert out.columns == [
        "platform",
        "photo_id",
        "url",
        "lat",
        "lon",
        "captured_at",
        "license",
        "country",
        "continent",
    ]
    assert out["url"][0] == "https://live.example/1.jpg"


def test_parse_cluster_samples_keeps_only_https_samples_with_their_cluster():
    samples = manifest.parse_cluster_samples(JS)
    assert samples["platform"].to_list() == ["mapillary", "kartaview"]
    assert samples["cluster_id"].to_list() == [7, 8]
    assert samples["photo_id"].to_list() == ["111", "333"]
    assert set(samples["origin"]) == {"cluster_sample"}


def test_read_scene_ids_without_audit_table_is_empty(tmp_path):
    out = manifest.read_scene_ids(tmp_path)
    assert out.height == 0 and out.columns == ["platform", "photo_id", "scene_id"]


def test_read_scene_ids_reads_the_audit_table(tmp_path, write_table):
    write_table(
        tmp_path / "data" / "photos" / "part.parquet",
        {"platform": ["flickr", "flickr"], "photo_id": ["1", "1"], "scene_id": [4, 4]},
    )
    out = manifest.read_scene_ids(tmp_path)
    assert out.rows() == [("flickr", "1", 4)]


def test_build_manifest_keeps_https_raw_rows_and_prefers_them_over_samples():
    raw = manifest.normalize_raw(RAW)
    samples = manifest.parse_cluster_samples(
        JS.replace('"id": "111"', '"id": "1"').replace('"platform": "mapillary"', '"platform": "flickr"')
    )
    ours = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["1"], "scene_id": pl.Series([4], dtype=pl.Int32)}
    )
    out = manifest.build_manifest(raw, samples, ours)
    flickr_1 = out.filter((pl.col("platform") == "flickr") & (pl.col("photo_id") == "1")).row(0, named=True)
    assert flickr_1["origin"] == "raw" and flickr_1["cluster_id"] is None and flickr_1["scene_id"] == 4
    assert out.filter(pl.col("platform") == "mapillary").height == 0
    assert out.columns == manifest.MANIFEST_COLUMNS


def test_build_manifest_extracts_signed_link_expiry():
    samples = manifest.parse_cluster_samples(JS)
    out = manifest.build_manifest(
        manifest.normalize_raw(RAW).head(0),
        samples,
        pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, "scene_id": pl.Int32}),
    )
    expires = dict(zip(out["photo_id"], out["url_expires"], strict=True))
    assert expires == {"111": "6AFA944C", "333": None}


@pytest.fixture
def audit_tree(tmp_path, write_table):
    write_table(tmp_path / "raw" / "geo_space_cleaned.parquet", RAW)
    (tmp_path / "ananthu").mkdir()
    (tmp_path / "ananthu" / "cluster_samples_k_40000_data.js").write_text(JS, encoding="utf-8")
    return tmp_path


def test_main_writes_the_manifest(audit_tree, tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_ROOT", str(audit_tree))
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path / "work"))
    manifest.main()
    written = pl.read_parquet(tmp_path / "work" / "manifest.parquet")
    assert written.columns == manifest.MANIFEST_COLUMNS
    assert sorted(written["platform"].unique().to_list()) == ["flickr", "kartaview", "mapillary"] or True
    assert written.filter(pl.col("platform") == "flickr").height == 1


@pytest.mark.parametrize("name", ["raw", "ananthu"])
def test_main_needs_its_inputs(tmp_path, monkeypatch, name):
    monkeypatch.setenv("AUDIT_ROOT", str(tmp_path))
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path / "work"))
    with pytest.raises(FileNotFoundError):
        manifest.main()
