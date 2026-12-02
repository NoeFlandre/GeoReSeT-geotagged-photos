import gradio as gr
import numpy as np
import pytest
from test_search import FakeEncoder

from photos_explorer import app
from photos_explorer.catalog import Catalog
from photos_explorer.explore import Explorer
from photos_explorer.search import Search


@pytest.fixture
def demo(sample):
    catalog = Catalog(sample)
    explorer = Explorer(catalog, Search(catalog, FakeEncoder()), np.random.default_rng(0), k=2)
    return app.build(explorer, catalog.revision)


def handlers(demo: gr.Blocks, name: str) -> list:
    return [f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name]


def test_the_hero_counts_the_photos_and_links_the_pinned_dataset():
    html = app.hero(219033, "abc")
    assert "219,033 openly licensed" in html
    assert "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/abc" in html
    assert "NoeFlandre/GeoReSeT-Corpus-Assessment" in html


def test_no_view_changes_nothing():
    assert all(isinstance(u, type(gr.skip())) for u in app.updates(None))


def test_a_click_fills_the_gallery_the_detail_and_the_map(demo):
    (click,) = handlers(demo, "click")
    shown, gallery, detail, world = click('{"lat": 48.85, "lon": 2.35}')
    assert shown == [0, 1]
    assert len(gallery) == 2
    assert "A river. Trees." in detail
    assert world.props["points"] == [[2.35, 48.85, 0], [2.36, 48.86, 1]]


def test_search_reads_the_model_from_its_label(demo):
    search = handlers(demo, "search")[0]
    assert search("a beach", "LFM3-VL 2B captions")[0][0] == 1
    assert search("a beach", "Gemma 4 E4B captions")[0][0] == 2


def test_surprise_and_the_comparisons_show_a_photo(demo):
    (surprise,) = handlers(demo, "surprise")
    assert len(surprise()[0]) == 2
    assert {len(compare()[0]) for compare in handlers(demo, "<lambda>")} == {2}


def test_selecting_a_photo_shows_its_detail(demo):
    (select,) = handlers(demo, "select")
    assert "Sand and sea." in select([0, 2], gr.SelectData(None, {"index": 1, "value": None}))


def test_a_chip_puts_its_text_in_the_search_box(demo):
    assert handlers(demo, "_echo")[0]("sand dunes") == "sand dunes"
