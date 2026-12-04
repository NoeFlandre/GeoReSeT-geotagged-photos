from datetime import date
from pathlib import Path

import polars as pl
import yaml
from fakes import FakeHub
from tables import card_index

from georeset_photos import card
from georeset_photos import hub as hub_module
from georeset_photos.hub import parse_each

INDEX = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary", "kartaview"],
        "photo_id": ["1", "2", "3", "4", "5"],
        "status": ["ok", "http_404", "not_attempted", "no_public_link_mapillary_key", "ok"],
        "bytes": [2000, 0, 0, 0, 4000],
        "license": ["CC BY 2.0", None, "CC BY 2.0", "CC BY 4.0", "CC BY 2.0"],
        "embedded": [True, False, False, False, False],
        "shard": ["flickr/shard-00000.parquet", None, None, None, "kartaview/shard-00001.parquet"],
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


def test_landscape_stats_count_the_subset_photos_stored_and_embedded():
    index = pl.DataFrame(
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist", "flickr"],
            "photo_id": ["1", "2", "3", "2"],
            "status": ["ok", "not_attempted", "ok", "ok"],
            "embedded": [True, False, False, False],
        }
    )
    assert card.landscape_stats(index) == {
        "landscape_photos": "3",
        "landscape_stored": "2",
        "landscape_refused": "0",
        "landscape_embedded": "1",
    }


def test_landscape_subset_leaves_out_the_photos_not_stored_and_counts_the_refused_ones():
    index = pl.DataFrame(
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist", "inaturalist"],
            "photo_id": ["1", "2", "3", "4"],
            "status": ["ok", "http_404", "not stored", "ok"],
            "embedded": [True, True, True, True],
        }
    )
    assert card.landscape_stats(index) == {
        "landscape_photos": "3",
        "landscape_stored": "2",
        "landscape_refused": "1",
        "landscape_embedded": "2",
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


def test_main_reads_the_hub_and_uploads_the_card(tmp_path, monkeypatch, hub_root):
    part = tmp_path / "part-00000.parquet"
    INDEX.write_parquet(part)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text(TEMPLATE, encoding="utf-8")
    (dataset / "assets").mkdir()
    (dataset / card.HERO).write_bytes(b"png")
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(card, "CARD_DIR", dataset)
    monkeypatch.setattr(hub_module, "HfApi", lambda token: hub)
    monkeypatch.setattr(hub_module, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(hub_module, "fetch_bytes", lambda path, token=None: hub_module.read_bytes(hub, path))
    card.main([])
    assert "5 2 5 40.0%" in (dataset / "README.md").read_text(encoding="utf-8")
    assert hub.uploads == [("README.md", "Update the dataset card"), (card.HERO, "Update the dataset card")]


def test_main_without_upload_writes_the_card_only(tmp_path, monkeypatch, hub_root):
    part = tmp_path / "part-00000.parquet"
    INDEX.write_parquet(part)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text(TEMPLATE, encoding="utf-8")
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    monkeypatch.setattr(card, "CARD_DIR", dataset)
    monkeypatch.setattr(hub_module, "HfApi", lambda token: hub)
    monkeypatch.setattr(hub_module, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(hub_module, "fetch_bytes", lambda path, token=None: hub_module.read_bytes(hub, path))
    card.main(["--no-upload"])
    assert (dataset / "README.md").is_file()
    assert hub.uploads == []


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


def test_flag_table_without_candidates_has_no_candidate_column():
    flags = pl.DataFrame({"platform": ["flickr", "flickr", "mapillary"], "flagged": [True, False, False]})
    table = card._flag_table(flags, pl.col("flagged"), "flagged")
    assert "2:1 candidates" not in table
    assert "| flickr | 2 | 1 | 50.00% |" in table
    assert "| mapillary | 1 | 0 | 0.00% |" in table


def test_caption_stats_count_the_stored_photos_of_the_captioned_shards():
    stats = card.caption_stats(INDEX, {"flickr/shard-00000.parquet"})
    assert stats["captioned_photos"] == "1"
    assert stats["captioned_shards"] == "1"
    assert "| flickr | 1 | 1 | 100.0% |" in stats["caption_table"]
    assert "| kartaview | 1 | 0 | 0.0% |" in stats["caption_table"]


def test_render_fills_the_caption_placeholders():
    template = "{captioned_photos} of {stored}, {captioned_shards} shards\n{caption_table}"
    text = card.render(INDEX, template, date(2026, 11, 17), captioned={"kartaview/shard-00001.parquet"})
    assert text.startswith("1 of 2, 1 shards")


def test_write_card_counts_the_captioned_shards(tmp_path):
    folder = tmp_path / "index"
    folder.mkdir()
    INDEX.write_parquet(folder / "part-00000.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{captioned_photos}", encoding="utf-8")
    target = card.write_card(folder, dataset, captioned={"flickr/shard-00000.parquet"})
    assert target.read_text(encoding="utf-8") == "1"


CAPTIONS = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "kartaview"],
        "caption": ["A red barn. Green fields!", "Snow on a hill, e.g. winter.", "A road"],
        "finish_reason": ["stop", "stop", "length"],
        "n_new_tokens": [10, 20, 30],
    }
)


def test_caption_lengths_count_characters_words_and_sentences():
    lengths = card.caption_lengths(CAPTIONS.lazy()).collect()
    assert lengths["chars"].to_list() == [25, 28, 6]
    assert lengths["words"].to_list() == [5, 6, 2]
    assert lengths["sentences"].to_list() == [2, 1, 0]
    assert lengths["cut"].to_list() == [False, False, True]


def test_caption_text_stats_sum_and_average_the_lengths():
    stats = card.caption_text_stats(card.caption_lengths(CAPTIONS.lazy()).collect())
    assert stats["caption_count"] == "3"
    assert stats["caption_words_total"] == "13"
    assert stats["caption_chars_total"] == "59"
    assert stats["caption_words_mean"] == "4.3"
    assert stats["caption_words_range"] == "2 to 6"
    table = stats["caption_length_table"]
    assert "| flickr | 2 | 5.5 | 6 | 26.5 | 1.5 | 15 | 0 |" in table
    assert "| kartaview | 1 | 2.0 | 2 | 6.0 | 0.0 | 30 | 1 |" in table
    assert "| **all** | 3 | 4.3 | 5 | 19.7 | 1.0 | 20 | 1 |" in table


def test_caption_text_stats_without_captions_are_zero():
    stats = card.caption_text_stats(card.NO_LENGTHS)
    assert stats["caption_count"] == "0"
    assert stats["caption_words_range"] == "n/a"
    assert "| **all** | 0 |" in stats["caption_length_table"]


def test_write_card_reads_the_caption_files_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "captions" / "gemma-4-E4B-it" / "flickr").mkdir(parents=True)
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    CAPTIONS.with_columns(model=pl.lit("m")).write_parquet(
        work / "captions" / "gemma-4-E4B-it" / "flickr" / "shard-00000.parquet"
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{caption_count} {caption_words_total}", encoding="utf-8")
    assert card.write_card(work / "index", dataset).read_text(encoding="utf-8") == "3 13"


def test_the_card_fills_the_lfm_caption_statistics_from_its_own_captions():
    lfm = card.caption_lengths(CAPTIONS.lazy()).collect()
    index = card_index(license=["x"], origin=["raw"], lat=[0.0], lon=[0.0])
    text = card.render(index, "{lfm_caption_count} LFM captions", date(2026, 1, 1), lfm_lengths=lfm)
    assert text.startswith("3 LFM captions")


def test_cached_lengths_measure_only_the_shards_whose_blob_changed(tmp_path, hub_root):
    shard = "captions/gemma-4-E4B-it/flickr/shard-00000.parquet"
    cache = "meta/card_cache/caption_lengths/gemma-4-E4B-it/flickr/part-00000.parquet"
    local = tmp_path / "shard.parquet"
    CAPTIONS.write_parquet(local)
    hub = FakeHub(hub_root, {shard: local})
    work = tmp_path / "work"

    def each(paths, parse):
        return parse_each(hub, paths, parse)

    deletes: list[str] = []

    def lengths(commits):
        shards = hub_module.list_blobs(hub, "captions/gemma-4-E4B-it/")
        return card.cached_lengths(hub, hub, "gemma-4-E4B-it", shards, each, work, commits, deletes)

    commits: list[tuple[Path, str]] = []
    first = lengths(commits)
    assert first.equals(card.caption_lengths(CAPTIONS.lazy()).collect())
    assert [path for _, path in commits] == [cache]
    hub_module.commit(hub, commits, [], "Cache the caption lengths")

    unchanged: list[tuple[Path, str]] = []
    assert lengths(unchanged).equals(first)
    assert unchanged == []

    CAPTIONS.head(1).write_parquet(local)
    hub_module.commit(hub, [(local, shard)], [], "Change the shard")
    changed: list[tuple[Path, str]] = []
    assert lengths(changed).height == 1
    assert [path for _, path in changed] == [cache]


def test_cached_scores_read_only_the_score_shards_whose_blob_changed(tmp_path, hub_root):
    shard = "scores/flickr/shard-00000.parquet"
    cache = "meta/card_cache/scores/flickr/part-00000.parquet"
    local = tmp_path / "shard.parquet"
    frame = pl.DataFrame({"platform": ["flickr", "flickr"], "photo_id": ["1", "2"], card.SCORE: [0.1, 0.2]})
    frame.write_parquet(local)
    hub = FakeHub(hub_root, {shard: local})
    work = tmp_path / "work"

    def each(paths, parse):
        return parse_each(hub, paths, parse)

    deletes: list[str] = []

    def scores(commits):
        shards = hub_module.list_blobs(hub, "scores/")
        return card.cached_scores(hub, hub, shards, each, work, commits, deletes)

    commits: list[tuple[Path, str]] = []
    first = scores(commits)
    assert first.equals(frame.select("platform", card.SCORE))
    assert [path for _, path in commits] == [cache]
    hub_module.commit(hub, commits, [], "Cache the scores")

    unchanged: list[tuple[Path, str]] = []
    assert scores(unchanged).equals(first)
    assert unchanged == []

    frame.head(1).write_parquet(local)
    hub_module.commit(hub, [(local, shard)], [], "Change the score shard")
    changed: list[tuple[Path, str]] = []
    assert scores(changed).height == 1
    assert [path for _, path in changed] == [cache]


def test_the_card_opens_with_the_pipeline_drawing_and_the_explorer_space():
    lines = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8").split("---\n", 2)[2].splitlines()
    top = "\n".join(lines[:8])
    assert "![" in top and f"]({card.HERO})" in top
    assert "(https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer)" in top
    assert (card.CARD_DIR / card.HERO).is_file()


def test_the_card_front_matter_opens_with_every_photo_as_its_default_config():
    front = yaml.safe_load((card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8").split("---\n", 2)[1])
    assert front["size_categories"] == ["1M<n<10M"]
    first = front["configs"][0]
    assert first == {"config_name": "photos", "data_files": "data/*/*.parquet", "default": True}
    names = [config["config_name"] for config in front["configs"]]
    platforms = names[1 : names.index("index")]
    assert platforms == sorted(platforms)


def test_the_card_links_the_assessment_and_ends_with_its_citation():
    text = card.render(INDEX, (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8"), date(2026, 12, 4))
    assert "(https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)" in text
    assert "\n## Citation\n\n```bibtex\n@misc{flandre2026georesetphotos," in text
    assert text.rstrip().endswith("}}\n}\n```")
    assert "No{\\'e}" in text
