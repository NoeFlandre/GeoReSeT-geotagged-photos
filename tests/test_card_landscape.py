from datetime import date

import polars as pl
from fakes import FakeHub

from georeset_photos import card, landscape_score
from georeset_photos.hub import parse_each

SCORES = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary"],
        "photo_id": ["1", "2", "3", "4"],
        "score_landscape": [0.05, 0.2, 0.4, 0.3],
    }
)
THRESHOLDS: dict[str, tuple[float, ...]] = {
    "flickr": (0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    "mapillary": (0.1, 0.2, 0.25, 0.3, 0.35, 0.4),
}


def test_landscape_score_table_counts_the_photos_at_or_above_each_threshold():
    table = card.landscape_score_table(SCORES, THRESHOLDS)
    assert "| flickr | 3 | 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 | 3 | 2 | 2 | 1 | 1 | 0 |" in table
    assert "| mapillary | 1 | 0.1 / 0.2 / 0.25 / 0.3 / 0.35 / 0.4 | 1 | 1 | 1 | 1 | 0 | 0 |" in table


def test_there_is_a_rank_for_each_threshold():
    assert len(card.LANDSCAPE_RANKS) == landscape_score.THRESHOLDS_PER_SOURCE


def test_landscape_score_table_without_thresholds_has_no_rows():
    table = card.landscape_score_table(card.NO_SCORES, {})
    assert "| platform |" in table
    assert table.count("\n") == 1


def test_render_fills_the_landscape_placeholders():
    index = pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "bytes": [1],
            "license": ["CC0"],
            "embedded": [True],
            "shard": ["flickr/shard-00000.parquet"],
        }
    )
    text = card.render(
        index,
        "{landscape_scored} scored\n{landscape_score_table}",
        date(2026, 11, 16),
        scores=SCORES,
        thresholds=THRESHOLDS,
    )
    assert text.startswith("4 scored\n")
    assert "| flickr | 3 |" in text


def test_write_card_reads_the_scores_and_the_thresholds_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "scores" / "flickr").mkdir(parents=True)
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "bytes": [1],
            "license": ["CC0"],
            "embedded": [True],
            "shard": ["flickr/shard-00000.parquet"],
        }
    ).write_parquet(work / "index" / "part-00000.parquet")
    SCORES.filter(pl.col("platform") == "flickr").write_parquet(
        work / "scores" / "flickr" / "shard-00000.parquet"
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{landscape_scored}|{landscape_score_table}", encoding="utf-8")
    (dataset / "landscape_thresholds.json").write_text(
        '{"thresholds": {"flickr": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]}}', encoding="utf-8"
    )
    text = card.write_card(work / "index", dataset).read_text(encoding="utf-8")
    assert text.startswith("3|")
    assert "| flickr | 3 | 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 | 3 | 2 | 2 | 1 | 1 | 0 |" in text


def test_write_card_without_scores_or_thresholds_leaves_the_table_empty(tmp_path):
    folder = tmp_path / "index"
    folder.mkdir()
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "status": ["ok"],
            "bytes": [1],
            "license": ["CC0"],
            "embedded": [True],
            "shard": ["flickr/shard-00000.parquet"],
        }
    ).write_parquet(folder / "part-00000.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{landscape_scored}", encoding="utf-8")
    assert card.write_card(folder, dataset).read_text(encoding="utf-8") == "0"


def test_the_hub_readers_give_the_same_tables_as_the_local_ones(tmp_path, hub_root):
    scores, flags = tmp_path / "shard-00000.parquet", tmp_path / "flags.parquet"
    SCORES.write_parquet(scores)
    SCORES.write_parquet(flags)
    hub = FakeHub(
        hub_root, {"scores/flickr/shard-00000.parquet": scores, "meta/shape360_flags.parquet": flags}
    )

    def each(paths, parse):
        return parse_each(hub, paths, parse)

    hub_scores = card.read_scores(each, ["scores/flickr/shard-00000.parquet"])
    assert hub_scores.equals(card.read_scores(card._local_each, [str(scores)]))
    assert hub_scores.columns == ["platform", landscape_score.SCORE]
    hub_shape = card.read_shape(each, ["meta/shape360_flags.parquet"])
    assert hub_shape.equals(card.read_shape(card._local_each, [str(flags)]))


def test_read_scores_and_shape_without_paths_are_empty():
    assert card.read_scores(card._local_each, []).height == 0
    assert card.read_shape(card._local_each, []).height == 0
