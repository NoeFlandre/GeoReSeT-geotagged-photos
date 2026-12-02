import numpy as np
import pytest

from photos_explorer import search
from photos_explorer.catalog import Catalog


def test_queries_carry_the_instruction_of_the_caption_embeddings():
    assert search.instructed("  rice terraces ") == (
        "Instruct: Identify the land use or land cover described\nQuery: rice terraces"
    )


def test_rank_returns_the_best_matches_first():
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    indices, scores = search.rank(vectors, np.array([0.0, 1.0], dtype=np.float32), k=2)
    assert indices.tolist() == [2, 1]
    assert scores.tolist() == pytest.approx([1.0, 0.8])


def test_rank_keeps_every_row_when_k_is_larger():
    vectors = np.eye(3, dtype=np.float32)
    indices, _ = search.rank(vectors, np.array([0.0, 0.0, 1.0], dtype=np.float32), k=10)
    assert sorted(indices.tolist()) == [0, 1, 2]
    assert indices[0] == 2


class FakeEncoder:
    def __init__(self):
        self.texts = []

    def __call__(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)


def test_a_search_embeds_the_query_and_ranks_one_model(sample):
    encoder = FakeEncoder()
    hits = search.Search(Catalog(sample), encoder)("a beach", "gemma", k=2)
    assert hits[0] == (2, pytest.approx(1.0))
    assert len(hits) == 2
    assert encoder.texts == [search.instructed("a beach")]


def test_the_other_model_ranks_with_its_own_vectors(sample):
    hits = search.Search(Catalog(sample), FakeEncoder())("a beach", "lfm", k=1)
    assert hits == [(1, pytest.approx(1.0))]


def test_an_empty_query_finds_nothing(sample):
    encoder = FakeEncoder()
    assert search.Search(Catalog(sample), encoder)("   ", "gemma", k=3) == []
    assert encoder.texts == []
