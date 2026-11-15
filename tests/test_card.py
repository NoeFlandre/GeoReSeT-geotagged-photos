from datetime import date

import polars as pl
from fakes import FakeHub

from recovery import card

INDEX = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary", "kartaview"],
        "photo_id": ["1", "2", "3", "4", "5"],
        "status": ["ok", "http_404", "not_attempted", "no_public_link_mapillary_key", "ok"],
        "bytes": [2000, 0, 0, 0, 4000],
        "license": ["CC BY 2.0", None, "CC BY 2.0", "CC BY 4.0", "CC BY 2.0"],
        "embedded": [True, False, False, False, False],
    }
)
TEMPLATE = (
    "{generated} {index_rows} {stored} {photos} {share} {embedded}\n"
    "{platform_table}\n{status_table}\n{license_table}\n"
)


def test_totals_count_photos_and_stored_images():
    assert card.totals(INDEX) == {"photos": 5, "stored": 2}


def test_platform_table_shows_share_and_median_size():
    table = card.platform_table(INDEX)
    assert "| flickr | 3 | 1 | 33.3% | 2 KB |" in table
    assert "| mapillary | 1 | 0 | 0.0% | n/a |" in table


def test_status_and_license_tables_count_the_rows():
    assert "| ok | 2 |" in card.status_table(INDEX)
    licenses = card.license_table(INDEX)
    assert "| CC BY 2.0 | 2 |" in licenses and "CC BY 4.0" not in licenses


def test_license_table_shows_missing_licenses_as_a_dash():
    stored_without_license = pl.DataFrame(
        {
            "status": ["ok"],
            "license": pl.Series([None], dtype=pl.String),
            "platform": ["flickr"],
            "photo_id": ["1"],
            "bytes": [1],
            "url": ["https://a"],
        }
    )
    assert "| n/a | 1 |" in card.license_table(stored_without_license)


def test_landscape_stats_count_the_subset_and_the_photos_it_shares_with_inaturalist():
    index = pl.DataFrame(
        {
            "platform": ["inat_landscape", "inat_landscape", "inat_landscape", "inaturalist"],
            "photo_id": ["1", "2", "3", "2"],
            "status": ["ok", "not_attempted", "ok", "ok"],
            "embedded": [True, False, False, False],
        }
    )
    assert card.landscape_stats(index) == {
        "landscape_photos": "3",
        "landscape_stored": "2",
        "landscape_embedded": "1",
        "landscape_shared": "1",
    }


def test_landscape_stats_are_zero_without_the_subset():
    assert set(card.landscape_stats(INDEX).values()) == {"0"}


def test_render_fills_every_placeholder_from_the_index():
    text = card.render(INDEX, TEMPLATE, date(2026, 11, 13))
    assert text.startswith("2026-11-13 5 2 5 40.0% 1")
    assert "| flickr | 3 | 1 | 33.3% | 2 KB |" in text


def test_render_with_an_empty_index_has_no_share():
    empty = INDEX.head(0)
    assert card.render(empty, TEMPLATE, date(2026, 1, 1)).startswith("2026-01-01 0 0 0 0.0%")


def test_write_card_reads_every_index_part(tmp_path):
    folder = tmp_path / "index"
    folder.mkdir()
    INDEX.head(2).write_parquet(folder / "part-00000.parquet")
    INDEX.tail(3).write_parquet(folder / "part-00001.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text(TEMPLATE, encoding="utf-8")
    target = card.write_card(folder, dataset)
    assert "5 2 5 40.0%" in target.read_text(encoding="utf-8")


def test_main_writes_and_uploads_the_card(tmp_path, monkeypatch, hub_root):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text(TEMPLATE, encoding="utf-8")
    monkeypatch.setenv("RECOVERY_ROOT", str(work))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(card, "CARD_DIR", dataset)
    hub = FakeHub(hub_root)
    monkeypatch.setattr(card, "HfApi", lambda token: hub)
    card.main()
    assert "5 2 5 40.0%" in (dataset / "README.md").read_text(encoding="utf-8")
    assert hub.uploads == [("README.md", "Update the dataset card")]


FLAGS = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "mapillary"],
        "photo_id": ["1", "2", "3"],
        "shard": ["data/flickr/a", "data/flickr/a", "data/mapillary/b"],
        "projection": ["equirectangular", None, None],
    }
)


def test_pano_totals_count_the_checked_photos_and_the_tagged_ones():
    assert card.pano_totals(FLAGS) == {"pano_checked": "3", "pano_flagged": "1"}


def test_pano_table_shows_each_platform_with_its_share():
    table = card.pano_table(FLAGS)
    assert "| flickr | 2 | 1 | 50.00% |" in table
    assert "| mapillary | 1 | 0 | 0.00% |" in table


def test_render_fills_the_panorama_placeholders_from_the_flags():
    template = "{pano_checked} {pano_flagged}\n{pano_table}"
    text = card.render(INDEX, template, date(2026, 1, 1), FLAGS)
    assert text.startswith("3 1\n")


def test_write_card_reads_the_flags_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "pano360").mkdir()
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    FLAGS.write_parquet(work / "pano360" / "flags.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{pano_checked} {pano_flagged}", encoding="utf-8")
    assert card.write_card(work / "index", dataset).read_text(encoding="utf-8") == "3 1"


SHAPE = pl.DataFrame(
    {
        "platform": ["mapillary", "mapillary", "flickr"],
        "candidate": [True, True, False],
        "score": [2.0, 4.0, None],
    }
)


def test_shape_totals_count_checked_candidates_and_flagged():
    assert card.shape_totals(SHAPE) == {"shape_checked": "3", "shape_candidates": "2", "shape_flagged": "1"}


def test_shape_table_shows_each_platform_with_its_share():
    table = card.shape_table(SHAPE)
    assert "| mapillary | 2 | 2 | 1 | 50.00% |" in table
    assert "| flickr | 1 | 0 | 0 | 0.00% |" in table


def test_render_fills_the_shape_placeholders():
    text = card.render(INDEX, "{shape_checked} {shape_flagged}\n{shape_table}", date(2026, 1, 1), shape=SHAPE)
    assert text.startswith("3 1\n")


def test_write_card_reads_the_shape_flags_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "shape360").mkdir()
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    SHAPE.write_parquet(work / "shape360" / "flags.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{shape_checked} {shape_flagged}", encoding="utf-8")
    assert card.write_card(work / "index", dataset).read_text(encoding="utf-8") == "3 1"
