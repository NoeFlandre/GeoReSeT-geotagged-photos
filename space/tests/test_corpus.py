import h3
import numpy as np
import polars as pl
import pytest
from conftest import write_means

from photos_explorer.corpus import PLATFORMS, Corpus

CELL_A = h3.latlng_to_cell(48.85, 2.35, 4)
CELL_B = h3.latlng_to_cell(-33.86, 151.2, 4)
CELL_C = h3.latlng_to_cell(0.0, 179.9, 4)


@pytest.fixture
def corpus(sample):
    return Corpus(sample)


def test_the_manifest_names_the_two_sizes_and_the_model(corpus):
    assert corpus.resolutions == [2, 3, 4, 5, 6] and corpus.resolution == 4
    assert set(corpus.areas) == {"2", "3", "4", "5", "6"}
    assert corpus.manifest["model"] == "microsoft/harrier-oss-v1-0.6b"
    assert corpus.relevant == 4


def test_each_photo_knows_its_coarse_cell(corpus):
    coarse = corpus.sentences["cell_r2"].to_list()
    assert coarse[0] == coarse[1] == corpus.sentences["cell_r2"][0]
    assert len(set(coarse)) <= 4 and all(len(c) == 15 for c in coarse)


def test_layers_count_the_photos_of_each_cell(corpus):
    rows = {r[0]: r for r in corpus.layers()}
    assert rows[CELL_A][1] == 20 and rows[CELL_B][1] == 10 and rows[CELL_C][1] == 10  # counts scale by 10
    assert rows[CELL_A][2] is not None  # PCA colour with no filter


def _pca(corpus, platforms=(), resolution=None) -> dict:
    return {r[0]: r[2] for r in corpus.layers(platforms, resolution)}


def test_a_platform_filter_has_a_pca_of_its_own_photos(corpus):
    # Paris's Flickr photo and Sydney's iNaturalist one sit at opposite ends of their only axis.
    two = _pca(corpus, ["flickr", "inaturalist"])
    assert set(two) == {CELL_A, CELL_B} and set(two.values()) == {"#ff0000", "#000000"}


def test_the_pca_of_a_filter_follows_the_detail(corpus):
    coarse = _pca(corpus, ["flickr", "inaturalist"], resolution=2)
    assert len(coarse) == 2 and set(coarse.values()) == {"#ff0000", "#000000"}


def test_a_filter_keeping_one_place_has_no_pca(corpus):
    rows = {r[0]: r for r in corpus.layers(platforms=["flickr"])}
    assert set(rows) == {CELL_A}
    assert rows[CELL_A][1] == 10 and rows[CELL_A][2] is None
    assert corpus.layers(platforms=["wildobs"]) == []  # a platform with no photo: no place, no PCA


def test_the_pca_of_a_filter_comes_from_the_full_data_means_of_its_platforms(sample):
    # No photo of the sample is from WildObs, yet the dataset has some in two places: they get a PCA.
    write_means(
        sample,
        [
            (4, CELL_A, "flickr", 10, [1, 0, 0, 0]),
            (4, CELL_B, "wildobs", 10, [0, 1, 0, 0]),
            (4, CELL_C, "wildobs", 10, [0, 0, 1, 0]),
        ],
    )
    assert set(_pca(Corpus(sample), ["wildobs"]).values()) == {"#ff0000", "#000000"}


def test_a_place_pools_its_platforms_weighted_by_their_photos(sample):
    write_means(
        sample,
        [
            (4, CELL_A, "flickr", 10, [1, 0, 0, 0]),
            (4, CELL_A, "mapillary", 30, [0, 1, 0, 0]),
            (4, CELL_B, "flickr", 10, [1, 0, 0, 0]),
        ],
    )
    corpus = Corpus(sample)
    # CELL_A's mean is (1, 3) / 4: its cosine with CELL_B's (1, 0) is 1 / sqrt(10).
    assert corpus.similar(CELL_A)["similarity"].to_list() == pytest.approx([1 / np.sqrt(10)])
    assert corpus.similar(CELL_A, platforms=["flickr"])["similarity"].to_list() == pytest.approx([1.0])


def test_the_map_layers_name_the_platform_of_each_cell(corpus):
    row = next(r for r in corpus.layers() if r[0] == CELL_A)
    assert row[3] in PLATFORMS


def test_search_returns_each_photo_once_with_its_better_caption(corpus):
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # photo 0's Gemma caption
    hits = corpus.search(query, k=10)
    assert hits["row"][0] == 0
    assert hits["row"].n_unique() == hits.height
    assert hits["score"][0] == pytest.approx(1.0)


def test_search_respects_the_filters(corpus):
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert corpus.search(query, k=10, platforms=["mapillary"])["platform"].to_list() == ["mapillary"]


def test_similar_places_are_the_other_cells_that_read_alike(corpus):
    alike = corpus.similar(CELL_A, k=5)
    assert CELL_A not in alike["cell"].to_list()
    assert alike.height == 2
    assert alike["similarity"].is_sorted(descending=True)


def test_a_cell_with_no_photos_has_no_similar_places(corpus):
    assert corpus.similar("8000000ffffffff").height == 0


def test_compare_leans_each_cell_to_the_query_that_matches_it(corpus):
    first = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    lean = corpus.compare(first, second, k=4)
    assert lean["cell"][0] in {CELL_A, CELL_B, CELL_C}
    assert lean["lean"].is_sorted(descending=True)


def test_cell_info_totals_the_photos_the_filters_keep(corpus):
    assert corpus.cell_info(CELL_A)["relevant"] == 2
    assert corpus.cell_info(CELL_A, platforms=["wildobs"]) is None
    assert corpus.cell_info("8000000ffffffff") is None


def test_has_cell_and_in_cell_follow_the_size(corpus):
    assert corpus.has_cell(CELL_A) and not corpus.has_cell("8000000ffffffff")
    assert corpus.in_cell(CELL_A).height == 2
    coarse = corpus.sentences["cell_r2"][0]
    assert corpus.in_cell(coarse, resolution=2).height == 2


def test_surprise_picks_a_cell_the_filters_keep(corpus):
    cell = corpus.surprise(np.random.default_rng(0), platforms=["flickr", "mapillary"])
    assert cell in {CELL_A, CELL_B, CELL_C}
    assert corpus.surprise(np.random.default_rng(0), platforms=["wildobs"]) is None


def test_per_cell_counts_the_matches_of_each_cell(corpus):
    hits = pl.DataFrame({"cell": [CELL_A, CELL_A, CELL_B], "score": [0.9, 0.5, 0.2]})
    counted = corpus.per_cell(hits)
    assert counted.row(0) == (CELL_A, 2, pytest.approx(0.9))


def test_a_query_is_embedded_behind_the_corpus_instruction():
    from photos_explorer.search import INSTRUCTION, instructed

    assert instructed("  rice terraces ") == INSTRUCTION + "rice terraces"


def test_zoom_picks_the_detail_size(corpus):
    from photos_explorer.corpus import resolution_for_zoom

    assert resolution_for_zoom(1.0) == 2 and resolution_for_zoom(3.0) == 3
    assert resolution_for_zoom(4.0) == 4 and resolution_for_zoom(5.0) == 5 and resolution_for_zoom(9.0) == 6


def test_a_cell_lists_at_most_a_random_few_photos(corpus):
    rows = corpus.sample_in_cell(CELL_A, np.random.default_rng(0))
    assert rows.height == 2  # the fixture's cell has two photos: all of them are listed


def test_a_crowded_cell_lists_a_random_few(corpus, monkeypatch):
    monkeypatch.setattr("photos_explorer.corpus.SHOWN_PER_CELL", 1)
    rows = corpus.sample_in_cell(CELL_A, np.random.default_rng(0))
    assert rows.height == 1 and rows["cell"][0] == CELL_A


def test_a_platform_filter_still_filters_the_map_when_the_means_are_per_cell_only(sample):
    # The means of an older sample have no platform column: the filter keeps its cells, without a PCA.
    means = pl.read_parquet(sample / "means.parquet")
    pooled = means.group_by("resolution", "cell").agg(pl.col("photos").sum(), pl.col("vector").first())
    pooled.write_parquet(sample / "means.parquet")
    corpus = Corpus(sample)
    rows = corpus.layers(["inaturalist"])
    assert rows and {r[3] for r in rows} == {"inaturalist"} and all(r[2] is None for r in rows)
    assert any(r[2] is not None for r in corpus.layers())
