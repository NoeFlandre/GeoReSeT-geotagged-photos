import h3.api.basic_int as h3_int
import numpy as np

from recovery import caption_pca, maps


def _children(parent: int, n: int) -> list[int]:
    return [int(c) for c in list(h3_int.cell_to_children(parent, maps.CELL_RESOLUTION))[:n]]


def test_places_are_the_cells_with_at_least_20_captions():
    place = int(h3_int.latlng_to_cell(48.0, 2.0, caption_pca.PLACE_RESOLUTION))
    small = int(h3_int.latlng_to_cell(-30.0, 150.0, caption_pca.PLACE_RESOLUTION))
    cells = np.array([place, small], dtype=np.uint64)
    means = np.array([[0.5, 0.5], [3.0, 3.0]])
    counts = np.array([30.0, 5.0])
    keys, place_means, totals = caption_pca.places(cells, counts, means)
    assert keys.tolist() == [place]
    assert place_means.tolist() == [[0.5, 0.5]]
    assert totals.tolist() == [30.0]


def test_photos_move_to_their_resolution_4_cell():
    import polars as pl

    fine = int(h3_int.latlng_to_cell(48.0, 2.0, maps.CELL_RESOLUTION))
    photos = pl.DataFrame({"photo_id": ["1"], "h3_cell": pl.Series([fine], dtype=pl.UInt64)})
    moved = maps.to_place_cells(photos)
    assert moved["h3_cell"].to_list() == [int(h3_int.cell_to_parent(fine, caption_pca.PLACE_RESOLUTION))]


def test_variance_shares_are_each_axis_part_of_the_total_spread():
    means = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    mean, axes = maps.principal_axes(means, 2)
    shares = caption_pca.variance_shares(means, mean, axes)
    assert np.isclose(shares.sum(), 1.0)
    assert shares[0] > shares[1]


def test_colours_stretch_each_axis_between_its_2nd_and_98th_percentile():
    scores = np.linspace(0.0, 100.0, 101).reshape(-1, 1)
    rgb = caption_pca.maps.rgb_from_scores(scores, caption_pca.LOW, caption_pca.HIGH)
    assert rgb[2, 0] == 0.0 and rgb[98, 0] == 1.0
    assert rgb.max() == 1.0 and rgb.min() == 0.0


def test_extremes_keep_the_captions_at_each_end_of_each_axis():
    tracker = caption_pca.Extremes(axes=1)
    ids = [str(i) for i in range(12)]
    texts = [f"caption {i}" for i in range(12)]
    scores = np.arange(12, dtype=float).reshape(-1, 1)
    tracker.update(ids, texts, scores)
    assert next(text for _, _, text in tracker.high[0]) == "caption 11"
    assert len(tracker.high[0]) == caption_pca.EXTREMES
    assert next(text for _, _, text in tracker.low[0]) == "caption 0"
    assert len(tracker.low[0]) == caption_pca.EXTREMES


def test_caption_map_is_written_as_a_png(tmp_path):
    cells = np.array([int(h3_int.latlng_to_cell(48.0, 2.0, caption_pca.PLACE_RESOLUTION))], dtype=np.uint64)
    colours = np.array([[0.2, 0.4, 0.6, 1.0]])
    path = caption_pca.caption_map(cells, colours, tmp_path / "map.png", "flickr")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_float_rows_reads_the_rows_of_a_float16_fixed_size_list():
    import pyarrow as pa

    vectors = np.arange(3 * 4, dtype=np.float16).reshape(3, 4)
    column = pa.chunked_array(
        [pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1), pa.float16()), 4)]
    )
    rows = maps.float_rows(column, [2, 0], 4)
    assert rows.dtype == np.float32
    assert rows.tolist() == [[8.0, 9.0, 10.0, 11.0], [0.0, 1.0, 2.0, 3.0]]


def test_float_rows_of_no_rows_is_an_empty_matrix():
    import pyarrow as pa

    column = pa.chunked_array([pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(8), pa.float16()), 4)])
    rows = maps.float_rows(column, [], 4)
    assert rows.shape == (0, 4)
