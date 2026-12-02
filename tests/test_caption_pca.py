import h3.api.basic_int as h3_int
import numpy as np

from georeset_photos import caption_pca, layout, maps


def _children(parent: int, n: int) -> list[int]:
    return [int(c) for c in list(h3_int.cell_to_children(parent, maps.CELL_RESOLUTION))[:n]]


def test_thin_cells_weigh_less_in_the_axes_and_are_drawn_fainter():
    counts = np.array([1.0, 10.0, 20.0, 500.0])
    assert maps.cell_weights(counts).tolist() == [1.0, 10.0, 20.0, float(maps.FULL_COUNT)]
    assert np.allclose(maps.cell_alpha(counts), [0.2, 0.2, 0.2, 1.0])  # 1, 10 and 20 photos are all under 100


def test_weighted_variance_shares_still_sum_to_one_over_all_axes():
    means = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    weights = np.array([1.0, 4.0, 2.0, 8.0])
    mean, axes = maps.principal_axes(means, 2, weights)
    shares = caption_pca.variance_shares(means, mean, axes, weights)
    assert np.isclose(shares.sum(), 1.0)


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
    cells = np.array([int(h3_int.latlng_to_cell(48.0, 2.0, maps.CELL_RESOLUTION))], dtype=np.uint64)
    colours = np.array([[0.2, 0.4, 0.6, 1.0]])
    path = caption_pca.caption_map(cells, colours, tmp_path / "map.png", "flickr", layout.LFM)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_each_caption_model_has_its_own_map_name():
    assert caption_pca.asset_stem("flickr", layout.GEMMA) == "captions_gemma_pca_flickr"
    assert caption_pca.asset_stem("flickr", layout.LFM) == "captions_lfm_pca_flickr"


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


def test_with_metadata_adds_the_source_model_and_grid():
    out = caption_pca.with_metadata({"variance": [0.5]}, "flickr", layout.LFM)
    assert out == {
        "variance": [0.5],
        "source": "flickr",
        "model": layout.LFM,
        "cell_resolution": maps.CELL_RESOLUTION,
        "full_count": maps.FULL_COUNT,
    }


def test_extremes_report_the_captions_at_each_end_of_each_axis():
    tracker = caption_pca.Extremes(axes=1)
    tracker.update(["a", "b", "c"], ["x", "y", "z"], np.array([[0.1], [0.9], [0.5]]))
    report = tracker.report(np.array([0.61234]))
    assert report == {"variance": [0.6123], "high": [["y", "z", "x"]], "low": [["x", "z", "y"]]}


def test_parser_reads_the_source_and_the_caption_model():
    parser = caption_pca._parser()
    args = parser.parse_args(["--source", "flickr", "--model", layout.LFM])
    assert (args.source, args.model) == ("flickr", layout.LFM)
    assert parser.parse_args(["--source", "flickr"]).model == layout.GEMMA
