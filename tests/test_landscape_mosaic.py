import io
import math
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from fakes import FakeHub
from PIL import Image

from georeset_photos import landscape_mosaic as mosaic
from georeset_photos.schema import SCHEMA


def _jpeg(color=(10, 20, 30), size=(8, 6)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _tile(color) -> Image.Image:
    return Image.new("RGB", (mosaic.TILE, mosaic.TILE), color)


def _data_shard(rows):
    """A photo shard with the Hub schema. rows: (platform, photo_id, image bytes or None)."""
    return pa.Table.from_pylist(
        [
            {
                "image": None if data is None else {"bytes": data, "path": "x.jpg"},
                "platform": platform,
                "photo_id": photo_id,
                "status": "ok" if data is not None else "http_404",
            }
            for platform, photo_id, data in rows
        ],
        schema=SCHEMA,
    )


def _index_part(rows):
    """An index part: (platform, photo_id, shard or None), each photo with status ok."""
    return pa.table(
        {
            "platform": [p for p, _, _ in rows],
            "photo_id": [i for _, i, _ in rows],
            "shard": [s for _, _, s in rows],
            "status": ["ok" for _ in rows],
        }
    )


def test_score_bands_cover_zero_to_infinity_in_six_bands_with_three_below_the_lowest_threshold():
    bands = mosaic.score_bands((0.3, 0.4, 0.5))
    assert bands == [
        (0.0, pytest.approx(0.1)),
        (pytest.approx(0.1), pytest.approx(0.2)),
        (pytest.approx(0.2), 0.3),
        (0.3, 0.4),
        (0.4, 0.5),
        (0.5, math.inf),
    ]


def test_score_bands_have_no_empty_band_for_a_small_lowest_threshold():
    bands = mosaic.score_bands((0.0006, 0.0012, 0.003))
    assert all(lo < hi for lo, hi in bands)
    assert bands[0][0] == 0.0


def test_score_bands_need_two_thresholds():
    with pytest.raises(ValueError, match="at least two"):
        mosaic.score_bands((0.1,))


def test_band_labels_say_below_between_and_above():
    labels = [mosaic.band_label(b) for b in mosaic.score_bands((0.3, 0.4, 0.5))]
    assert labels == ["0 to 0.1", "0.1 to 0.2", "0.2 to 0.3", "0.3 to 0.4", "0.4 to 0.5", "≥ 0.5"]


def test_band_label_of_a_band_open_below_says_below():
    assert mosaic.band_label((-math.inf, 0.1)) == "< 0.1"


def test_band_members_include_the_lower_edge_and_not_the_upper_one():
    bands = [(0.1, 0.2), (0.2, 0.3)]
    scores = np.array([0.1, 0.19, 0.2, 0.35])
    assert [m.tolist() for m in mosaic.band_members(scores, bands)] == [[0, 1], [2]]


def test_quantile_rows_are_highest_first_and_centred_on_their_quantile():
    scores = np.arange(10_000) / 10_000
    rows = mosaic.quantile_rows(scores)
    assert rows[0][0].split()[0] == "p99.9"
    assert rows[-1][0].split()[0] == "p5"
    for (label, window), q in zip(rows, mosaic.PREVIEW_QUANTILES[::-1], strict=True):
        centre = round(q * 9999)
        assert centre in window
        assert label.endswith(f"{scores[centre]:.3g}")


def test_quantile_rows_of_no_scores_are_empty():
    rows = mosaic.quantile_rows(np.array([]))
    assert len(rows) == len(mosaic.PREVIEW_QUANTILES)
    assert all(len(window) == 0 for _, window in rows)


def test_sample_takes_up_to_six_members_in_increasing_order():
    rng = np.random.default_rng(0)
    chosen = mosaic.sample(np.arange(100, 110), rng)
    assert len(chosen) == mosaic.SAMPLE
    assert list(chosen) == sorted(chosen)
    assert mosaic.sample(np.array([4, 5, 6]), rng).tolist() == [4, 5, 6]
    assert mosaic.sample(np.array([], dtype=np.int64), rng).size == 0


def test_tile_is_a_square_of_the_tile_size_and_none_for_bytes_that_are_no_image():
    tile = mosaic._tile(_jpeg(size=(8, 6)))
    assert tile is not None
    assert tile.size == (mosaic.TILE, mosaic.TILE)
    assert mosaic._tile(b"not an image") is None


def test_draw_puts_one_row_of_tiles_per_band_and_a_grey_gap_for_missing_ones():
    red = (200, 0, 0)
    rows = [("top", [_tile(red)] * mosaic.SAMPLE), ("empty", [])]
    image = mosaic.draw("title", rows)
    assert image.size == (
        mosaic.LABEL_WIDTH + mosaic.SAMPLE * (mosaic.TILE + mosaic.GAP),
        mosaic.TITLE_HEIGHT + 2 * (mosaic.TILE + mosaic.GAP),
    )
    first_tile_x = mosaic.LABEL_WIDTH + 2
    first_row_y = mosaic.TITLE_HEIGHT + 2
    assert image.getpixel((first_tile_x + 10, first_row_y + 10)) == red
    second_row_y = mosaic.TITLE_HEIGHT + mosaic.TILE + mosaic.GAP + 2
    assert image.getpixel((first_tile_x + 10, second_row_y + 10)) == (225, 225, 225)


def test_shard_of_maps_each_photo_to_its_shard_and_leaves_missing_ones_empty(hub_root, write_table, tmp_path):
    part = write_table(
        tmp_path / "part.parquet",
        _index_part([("flickr", "1", "flickr/shard-00007.parquet"), ("flickr", "2", None)]),
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    keys = pl.DataFrame({"platform": ["flickr", "flickr", "mapillary"], "photo_id": ["1", "2", "9"]})
    located = mosaic.shard_of(hub, hub, keys)
    assert located.get_column("shard").to_list() == ["flickr/shard-00007.parquet", None, None]


def test_tiles_of_reads_the_images_of_the_photos_it_is_given(hub_root, write_table, tmp_path):
    shard = write_table(
        tmp_path / "shard.parquet",
        _data_shard([("flickr", "1", _jpeg((1, 2, 3))), ("flickr", "2", _jpeg((4, 5, 6)))]),
    )
    hub = FakeHub(hub_root, {"data/flickr/shard-00007.parquet": shard})
    located = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["2"], "shard": ["flickr/shard-00007.parquet"]}
    )
    tiles = mosaic.tiles_of(hub, located)
    assert list(tiles) == [("flickr", "2")]
    assert tiles[("flickr", "2")].size == (mosaic.TILE, mosaic.TILE)


def test_tiles_of_skips_photos_whose_bytes_are_no_image(hub_root, write_table, tmp_path):
    shard = write_table(tmp_path / "shard.parquet", _data_shard([("flickr", "1", b"not an image")]))
    hub = FakeHub(hub_root, {"data/flickr/shard-00007.parquet": shard})
    located = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["1"], "shard": ["flickr/shard-00007.parquet"]}
    )
    assert mosaic.tiles_of(hub, located) == {}


def test_read_scores_concatenates_the_score_shards_of_a_source(hub_root, write_table, tmp_path):
    first = pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "score_landscape": [0.5]})
    second = pl.DataFrame({"platform": ["flickr"], "photo_id": ["2"], "score_landscape": [0.25]})
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "a.parquet", first.to_arrow()),
        "scores/flickr/shard-00001.parquet": write_table(tmp_path / "b.parquet", second.to_arrow()),
    }
    hub = FakeHub(hub_root, files)
    scores = mosaic.read_scores(hub, hub, "flickr")
    assert sorted(scores.get_column("photo_id").to_list()) == ["1", "2"]


def test_read_scores_of_a_source_without_scores_is_empty(hub_root):
    hub = FakeHub(hub_root)
    assert mosaic.read_scores(hub, hub, "kartaview").height == 0


def test_sampled_rows_show_images_of_the_sampled_photos(hub_root, write_table, tmp_path, monkeypatch):
    monkeypatch.setattr(mosaic, "SAMPLE", 2)
    scored = pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "score_landscape": [0.1, 0.2, 0.3],
        }
    )
    index = write_table(
        tmp_path / "index.parquet",
        _index_part([("flickr", str(i), "flickr/shard-00000.parquet") for i in (1, 2, 3)]),
    )
    shard = write_table(
        tmp_path / "shard.parquet", _data_shard([("flickr", str(i), _jpeg()) for i in (1, 2, 3)])
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": index, "data/flickr/shard-00000.parquet": shard})
    rows = [("high", np.array([2])), ("empty", np.array([], dtype=np.int64))]
    drawn = mosaic.sampled_rows(hub, hub, scored, rows)
    assert [label for label, _ in drawn] == ["high", "empty"]
    assert len(drawn[0][1]) == 1
    assert drawn[1][1] == []


def test_publish_writes_one_mosaic_per_source_with_its_repo_path(
    hub_root, write_table, tmp_path, monkeypatch
):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    scores = pl.DataFrame(
        {"platform": ["flickr"] * 2, "photo_id": ["1", "2"], "score_landscape": [0.05, 0.5]}
    )
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "s.parquet", scores.to_arrow()),
        "index/part-00000.parquet": write_table(
            tmp_path / "i.parquet",
            _index_part(
                [("flickr", "1", "flickr/shard-00000.parquet"), ("flickr", "2", "flickr/shard-00000.parquet")]
            ),
        ),
        "data/flickr/shard-00000.parquet": write_table(
            tmp_path / "d.parquet", _data_shard([("flickr", "1", _jpeg()), ("flickr", "2", _jpeg())])
        ),
    }
    hub = FakeHub(hub_root, files)
    written = mosaic.publish(hub, hub, tmp_path / "out", {"flickr": (0.1, 0.2, 0.3)})
    assert [repo for _, repo in written] == ["assets/scores_landscape_flickr.jpg"]
    local, _ = written[0]
    assert Image.open(local).format == "JPEG"


def test_publish_refuses_a_source_without_thresholds(hub_root, monkeypatch, tmp_path):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    hub = FakeHub(hub_root)
    with pytest.raises(ValueError, match="no thresholds for flickr"):
        mosaic.publish(hub, hub, tmp_path, {})


def test_preview_writes_one_file_per_source(hub_root, write_table, tmp_path, monkeypatch):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    scores = pl.DataFrame(
        {"platform": ["flickr"] * 3, "photo_id": ["1", "2", "3"], "score_landscape": [0.1, 0.2, 0.3]}
    )
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "s.parquet", scores.to_arrow()),
        "index/part-00000.parquet": write_table(
            tmp_path / "i.parquet",
            _index_part([("flickr", str(i), "flickr/shard-00000.parquet") for i in (1, 2, 3)]),
        ),
        "data/flickr/shard-00000.parquet": write_table(
            tmp_path / "d.parquet", _data_shard([("flickr", str(i), _jpeg()) for i in (1, 2, 3)])
        ),
    }
    hub = FakeHub(hub_root, files)
    paths = mosaic.preview(hub, hub, tmp_path / "previews")
    assert [p.name for p in paths] == ["preview_flickr.jpg"]
    assert paths[0].is_file()


def test_parser_takes_preview_with_an_output_folder_or_publish():
    assert mosaic._parser().parse_args(["preview", "--out", "x"]).out == Path("x")
    assert mosaic._parser().parse_args(["publish"]).mode == "publish"
    with pytest.raises(SystemExit):
        mosaic._parser().parse_args([])


def test_shown_photos_are_the_index_rows_of_the_source_with_an_image(hub_root, write_table, tmp_path):
    part = write_table(
        tmp_path / "p.parquet",
        {
            "platform": ["inaturalist", "inaturalist", "flickr"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "not stored", "ok"],
        },
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    assert mosaic.shown_photos(hub, hub, "inaturalist")["photo_id"].to_list() == ["1"]


def test_with_images_keeps_only_the_scored_photos_that_can_be_shown():
    scored = pl.DataFrame(
        {"platform": ["inaturalist"] * 3, "photo_id": ["1", "2", "3"], "score_landscape": [0.1, 0.2, 0.3]}
    )
    shown = pl.DataFrame({"platform": ["inaturalist"], "photo_id": ["2"]})
    assert mosaic.with_images(scored, shown)["photo_id"].to_list() == ["2"]


def test_the_inaturalist_landscape_subset_has_a_mosaic():
    assert "inaturalist" in mosaic.PUBLISHED
