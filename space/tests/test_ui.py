import json

import gradio as gr
import h3
import numpy as np
import pytest

from photos_explorer import ui
from photos_explorer.corpus import Corpus
from photos_explorer.encoder import with_fallback

CELL_A = h3.latlng_to_cell(48.85, 2.35, 4)


def fake_encode(query: str) -> np.ndarray:
    """Maps each word of the query to a basis vector: photo 0 for 'a', photo 3 for 'd', and so on."""
    vectors = {"a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "c": [0, 0, 1.0, 0], "d": [0, 0, 0, 1.0]}
    return np.array(vectors.get(query.strip(), [0.5, 0.5, 0.5, 0.5]), dtype=np.float32)


@pytest.fixture
def explorer(sample):
    return ui.Explorer(Corpus(sample), fake_encode, np.random.default_rng(0))


def test_a_search_shows_the_matching_photos_as_cards_and_glows_their_cells(explorer):
    world, panel, scores = explorer.search("a", [])
    assert "gx-photo" in panel and "A river. Trees." in panel
    assert "data:image/webp;base64," in panel
    assert scores and max(scores, key=scores.get) == 0
    assert '"matches"' in world


def test_an_empty_search_asks_for_a_description(explorer):
    _, panel, scores = explorer.search("   ", [])
    assert "Type what a place looks like" in panel and scores == {}


def test_a_comparison_shows_both_queries_and_their_closest_photos(explorer):
    world, panel, scores = explorer.run("a", "d", [])
    assert "vs" in panel and panel.count("gx-photo") >= 2
    assert scores == {}
    assert '"compare"' in world


def test_a_click_shows_the_cell_and_its_photos(explorer):
    world, panel = explorer.pick(CELL_A, {}, [])
    assert "2 photos in this cell" in panel
    assert f'"selected": "{CELL_A}"' in world


def test_a_click_on_an_empty_place_says_so(explorer):
    _, panel = explorer.pick("8000000ffffffff", {}, [])
    assert "No photo here matches" in panel


def test_places_like_this_lists_the_alike_places_with_a_photo_each(explorer):
    world, panel = explorer.similar(CELL_A, [])
    assert "that read alike" in panel
    assert '"similar"' in world


def test_places_like_this_is_only_at_the_maps_own_detail(explorer):
    _, panel = explorer.similar(CELL_A, [], resolution=2)
    assert "pick it under Detail, or zoom to it" in panel


def test_surprise_flies_to_a_place_and_selects_it(explorer):
    world, _panel, scores, cell = explorer.surprise([])
    assert cell is not None and f'"focus": "{cell}"' in world
    assert scores == {}


def test_surprise_with_nothing_to_show_says_so(explorer):
    _, panel, _, cell = explorer.surprise(["wildobs"])
    assert cell is None and "nothing to surprise you with" in panel


def test_clear_drops_the_search_selection_and_boxes(explorer):
    _world, panel, scores, selected, query, other = explorer.clear([])
    assert panel == ui.HINT and scores == {} and selected is None and query == "" and other == ""


def test_refresh_reruns_the_last_search_under_the_new_filters(explorer):
    _, panel, _ = explorer.refresh("a", "", None, ["mapillary"])
    assert "gx-photo" in panel and "Mapillary" in panel


def test_refresh_with_nothing_to_redo_keeps_the_panel(explorer):
    _, panel, _ = explorer.refresh("", "", None, [])
    assert panel is not None


def test_the_fallback_encoder_runs_when_the_gpu_fails():
    calls, warned = [], []

    def failing(query):
        raise RuntimeError("no GPU")

    def cpu(query):
        calls.append(query)
        return np.array([1.0], dtype=np.float32)

    encode = with_fallback(failing, lambda: cpu, warn=warned.append)
    assert encode("a").tolist() == [1.0]
    assert encode("b").tolist() == [1.0]
    assert calls == ["a", "b"] and len(warned) == 2


def test_a_pick_with_matches_puts_the_best_photo_first(explorer):
    _, _, scores = explorer.search("a", [])
    _, panel = explorer.pick(CELL_A, scores, [])
    assert "A river. Trees." in panel


def test_refresh_of_a_selected_place_keeps_it(explorer):
    _, panel, scores = explorer.refresh("", "", CELL_A, [])
    assert "2 photos in this cell" in panel and scores == {}


def test_the_about_text_states_the_counts_and_the_model(explorer):
    assert "4 openly licensed photos" in ui._about(explorer.corpus)
    assert "microsoft/harrier-oss-v1-0.6b" in ui._method(explorer.corpus)


def test_the_filter_controls_offer_the_platforms_and_the_detail(explorer):
    sources, detail, k = ui._filters(explorer.corpus)
    assert [value for _, value in sources.choices] == list(ui.views.PLATFORMS)
    assert [value for _, value in detail.choices] == [ui.AUTO, "2", "3", "4", "5", "6"] and k.value == ui.K
    assert detail.value == ui.AUTO and detail.interactive is not False


def test_the_page_opens_at_the_detail_of_the_world_view(explorer):
    assert ui.START_ZOOM < 2.5 and ui.START == 2
    assert f'data-zoom="{ui.START_ZOOM}"' in ui.MAP
    assert json.loads(ui.opening_map(explorer.corpus))["resolution"] == 2


def test_a_search_at_the_coarse_detail_lists_its_cells(explorer):
    _, panel, _ = explorer.search("a", [], resolution=2)
    assert "closest photo" in panel


@pytest.mark.parametrize(
    ("platforms", "label"),
    [
        ([], "all photos"),
        (["flickr"], "Flickr photos"),
        (["flickr", "mapillary", "inaturalist"], "Flickr, Mapillary and iNaturalist photos"),
    ],
)
def test_the_pca_is_named_for_its_platforms(platforms, label):
    assert ui.pca_label(platforms) == label


def test_the_map_state_names_the_pca_of_the_filters(explorer):
    state = json.loads(ui.map_value(explorer.corpus, ["flickr", "inaturalist"]))
    assert state["pca_label"] == "Flickr and iNaturalist photos"
    assert sorted(c[2] for c in state["cells"]) == ["#000000", "#ff0000"]


def test_the_page_offers_only_the_search_as_an_api(explorer):
    api = ui.blocks(explorer).get_api_info()
    assert list(api["named_endpoints"]) == ["/search"]
    assert api["unnamed_endpoints"] == {}


def _event(demo, name):
    return next(d for d in demo.fns.values() if d.name == name)


def _world(demo):
    return next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")


def test_the_zoom_sets_the_detail_when_it_is_automatic(explorer):
    demo = ui.blocks(explorer)
    zoom = _event(demo, "zoom")
    state, resolution, selected = zoom.fn([], {}, True, 2, gr.EventData(_world(demo), {"zoom": 3.0}))
    assert json.loads(state)["resolution"] == 3 and resolution == 3 and selected is None
    pinned = zoom.fn([], {}, False, 2, gr.EventData(_world(demo), {"zoom": 3.0}))
    same = zoom.fn([], {}, True, 3, gr.EventData(_world(demo), {"zoom": 3.2}))
    assert all(isinstance(out, type(gr.skip())) for out in (*pinned, *same))


def test_the_detail_choice_pins_a_size_or_leaves_it_to_the_zoom(explorer):
    set_detail = _event(ui.blocks(explorer), "set_detail")
    assert set_detail.fn("3") == (3, False)
    assert set_detail.fn(ui.AUTO)[1] is True
