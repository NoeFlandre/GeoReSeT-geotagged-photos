import pytest

from photos_explorer import views
from photos_explorer.catalog import Catalog


@pytest.mark.parametrize(
    ("text", "words", "sentences"),
    [("A river. Trees!", 3, 2), ("", 0, 0), ("No end", 2, 1), ("Is it? Yes. ", 3, 2)],
)
def test_caption_stats_count_words_and_sentences(text, words, sentences):
    assert views.stats(text) == (words, sentences)


def test_a_credit_links_the_source_page_and_the_license(sample):
    html = views.credit(Catalog(sample).photo(0))
    assert '<a href="https://example.org/0"' in html
    assert ">Author on Flickr</a>" in html
    assert '<a href="https://creativecommons.org/licenses/by/2.0/"' in html
    assert ">CC BY 2.0</a>" in html


def test_text_from_the_data_is_escaped(sample):
    photo = Catalog(sample).photo(3)
    assert "A &lt;b&gt;, via X" in views.credit(photo)
    html = views.detail(photo, b"x", agreement=1.0)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_only_web_links_are_kept():
    assert views.link("javascript:alert(1)", "x") == "x"
    assert (
        views.link('https://a.org/"onmouseover', "x")
        == '<a href="https://a.org/&quot;onmouseover" target="_blank" rel="noopener">x</a>'
    )


def test_a_detail_shows_both_captions_side_by_side_with_their_stats(sample):
    html = views.detail(Catalog(sample).photo(0), b"x", agreement=0.82)
    assert html.index("Gemma 4 E4B") < html.index("LFM3-VL 2B")
    assert "A river. Trees." in html
    assert "Water and trees on the banks." in html
    assert "3 words · 2 sentences" in html
    assert "6 words · 1 sentence" in html
    assert "0.82" in html
    assert "landscape score" in html


def test_a_detail_without_a_landscape_score_says_so(sample):
    assert "no landscape score" in views.detail(Catalog(sample).photo(3), b"x", agreement=0.0)


def test_a_detail_can_show_the_match_with_a_query(sample):
    assert "match 0.71" in views.detail(Catalog(sample).photo(0), b"x", agreement=0.5, match=0.71)


def test_gallery_items_pair_each_thumbnail_with_its_credit(sample):
    items = views.gallery(Catalog(sample), [2, 0])
    assert [caption for _, caption in items] == [
        "Author on iNaturalist · CC BY-NC",
        "Author on Flickr · CC BY 2.0",
    ]
    assert items[0][0].size == (8, 6)


def test_the_empty_detail_invites_a_click():
    assert "Click" in views.EMPTY


def test_a_detail_shows_the_thumbnail_inline(sample):
    assert "src='data:image/webp;base64,eA=='" in views.detail(Catalog(sample).photo(0), b"x", agreement=0.0)
