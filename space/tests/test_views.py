import base64

import polars as pl
import pytest

from photos_explorer import views
from photos_explorer.corpus import Corpus


@pytest.fixture
def corpus(sample):
    return Corpus(sample)


def test_a_card_shows_the_thumbnail_both_captions_and_the_credit(corpus):
    row = corpus.sentences.row(0, named=True)
    html = views.card(row, b"thumb")
    assert "data:image/webp;base64," + base64.b64encode(b"thumb").decode() in html
    assert "Gemma 4 E4B" in html and "LFM3-VL 2B" in html
    assert "A river. Trees." in html and "Water and trees on the banks." in html
    assert "Flickr" in html and "CC BY 2.0" in html and "Author on Flickr" in html


def test_a_card_links_the_licence_and_the_photo_page(corpus):
    html = views.card(corpus.sentences.row(0, named=True), b"x")
    assert 'href="https://creativecommons.org/licenses/by/2.0/"' in html
    assert 'href="https://example.org/0"' in html


def test_a_card_escapes_the_caption_and_the_credit(corpus):
    row = corpus.sentences.row(3, named=True)
    html = views.card(row, b"x")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "A &lt;b&gt;, via X" in html


def test_a_link_that_is_not_web_is_not_kept(corpus):
    row = corpus.sentences.row(0, named=True) | {"page": "javascript:alert(1)"}
    assert "javascript:" not in views.card(row, b"x")


def test_cards_show_the_photos_or_say_there_are_none(corpus):
    rows = corpus.sentences.head(2)
    assert views.cards(corpus, rows).count('class="gx-card gx-photo"') == 2
    assert "No photo matches" in views.cards(corpus, rows.head(0))


def test_the_headers_count_in_the_same_words_as_the_corpus(corpus):
    assert "2 photos in this cell" in views.cell_header({"relevant": 2, "flickr": 1, "mapillary": 1}, 2)
    assert "1 closest photo" in views.results_header("beach", 1, 1)
    assert "beach" in views.results_header("beach", 1, 1)
    assert "1 place that read alike" in views.similar_header({"relevant": 2}, 1)
    assert "vs" in views.compare_header("a", "b", 3)


def test_columns_are_two_blocks(corpus):
    assert views.columns("L", "R") == '<div class="gx-columns"><div>L</div><div>R</div></div>'


def test_cards_of_an_empty_frame_of_search_hits_are_empty_text(corpus):
    assert views.cards(corpus, pl.DataFrame(schema={"row": pl.UInt32})).startswith('<p class="gx-empty">')
