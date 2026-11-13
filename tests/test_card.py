from datetime import date

import polars as pl
from fakes import FakeHub

from recovery import card

INDEX = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary", "kartaview"],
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
            "bytes": [1],
            "url": ["https://a"],
        }
    )
    assert "| n/a | 1 |" in card.license_table(stored_without_license)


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
