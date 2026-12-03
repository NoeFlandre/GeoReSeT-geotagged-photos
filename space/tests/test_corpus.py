import numpy as np
import polars as pl
import pytest

from photos_explorer.corpus import PLATFORMS, Corpus

CELL_A, CELL_B, CELL_C = "831fb4fffffffff", "83be0efffffffff", "835f84fffffffff"


@pytest.fixture
def corpus(sample):
    return Corpus(sample)


def test_the_manifest_names_the_two_sizes_and_the_model(corpus):
    assert corpus.resolutions == [2, 3] and corpus.resolution == 3
    assert set(corpus.areas) == {"2", "3"}
    assert corpus.manifest["model"] == "microsoft/harrier-oss-v1-0.6b"
    assert corpus.relevant == 4


def test_each_photo_knows_its_coarse_cell(corpus):
    coarse = corpus.sentences["cell_r2"].to_list()
    assert coarse[0] == coarse[1] == corpus.sentences["cell_r2"][0]
    assert len(set(coarse)) <= 4 and all(len(c) == 15 for c in coarse)


def test_layers_count_the_photos_of_each_cell(corpus):
    rows = {r[0]: r for r in corpus.layers()}
    assert rows[CELL_A][1] == 2 and rows[CELL_B][1] == 1 and rows[CELL_C][1] == 1
    assert rows[CELL_A][2] is not None  # PCA colour with no filter


def _pca(corpus, platforms=(), licences=(), resolution=None) -> dict:
    return {r[0]: r[2] for r in corpus.layers(platforms, licences, resolution)}


def test_a_filter_has_a_pca_of_its_own_photos(corpus):
    # Paris's Flickr photo and Sydney's iNaturalist one sit at opposite ends of their only axis.
    two = _pca(corpus, ["flickr", "inaturalist"])
    assert set(two) == {CELL_A, CELL_B} and set(two.values()) == {"#ff0000", "#000000"}
    three = _pca(corpus, [], ["CC BY 2.0", "CC BY-NC", "CC BY-SA 3.0"])
    assert set(three) == {CELL_A, CELL_B, CELL_C} and len(set(three.values())) == 3


def test_the_pca_follows_the_zoom(corpus):
    coarse = _pca(corpus, ["flickr", "inaturalist"], resolution=2)
    assert len(coarse) == 2 and set(coarse.values()) == {"#ff0000", "#000000"}


def test_a_filter_keeping_one_place_has_no_pca(corpus):
    rows = {r[0]: r for r in corpus.layers(platforms=["flickr"])}
    assert set(rows) == {CELL_A}
    assert rows[CELL_A][1] == 1 and rows[CELL_A][2] is None


def test_the_map_layers_name_the_licence_and_platform_of_each_cell(corpus):
    row = next(r for r in corpus.layers() if r[0] == CELL_A)
    assert row[3] in corpus.languages and row[4] in PLATFORMS


def test_search_returns_each_photo_once_with_its_better_caption(corpus):
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # photo 0's Gemma caption
    hits = corpus.search(query, k=10)
    assert hits["row"][0] == 0
    assert hits["row"].n_unique() == hits.height
    assert hits["score"][0] == pytest.approx(1.0)


def test_a_licence_filter_keeps_the_photos_of_that_licence(corpus):
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hits = corpus.search(query, k=10, licences=["CC BY 2.0"])
    assert hits["license_name"].unique().to_list() == ["CC BY 2.0"]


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
    counted = corpus.per_cell(hits.rename({"cell": "cell"}), resolution=3)
    assert counted.row(0) == (CELL_A, 2, pytest.approx(0.9))


def test_a_query_is_embedded_behind_the_corpus_instruction():
    from photos_explorer.search import INSTRUCTION, instructed

    assert instructed("  rice terraces ") == INSTRUCTION + "rice terraces"
