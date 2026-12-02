import numpy as np
import pytest
from test_search import FakeEncoder

from photos_explorer.catalog import Catalog
from photos_explorer.explore import Explorer, parse_click
from photos_explorer.search import Search


@pytest.fixture
def explorer(sample):
    catalog = Catalog(sample)
    return Explorer(catalog, Search(catalog, FakeEncoder()), np.random.default_rng(0), k=2)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('{"lat": 48.8, "lon": 2.3}', (48.8, 2.3)),
        ('{"lat": 48.8, "lon": 2.3, "t": 5}', (48.8, 2.3)),
        ("", None),
        ("not json", None),
        ('{"lat": "x", "lon": 2}', None),
        ('{"lat": 91, "lon": 2}', None),
        ("[1, 2]", None),
    ],
)
def test_a_click_on_the_map_is_a_point_or_nothing(value, expected):
    assert parse_click(value) == expected


def test_a_click_shows_the_nearest_photos_and_the_closest_in_detail(explorer):
    view = explorer.at_click('{"lat": 48.85, "lon": 2.35}')
    assert view.indices == [0, 1]
    assert [c for _, c in view.gallery] == [
        "Author on Flickr · CC BY 2.0",
        "© Mapillary contributors · CC BY-SA 4.0",
    ]
    assert "A river. Trees." in view.detail
    assert view.points == [[2.35, 48.85, 0], [2.36, 48.86, 1]]
    assert view.focus is None


def test_a_click_off_the_map_changes_nothing(explorer):
    assert explorer.at_click("") is None


def test_a_search_shows_the_matches_and_flies_to_the_best(explorer):
    view = explorer.search("a beach", "gemma")
    assert view.indices[0] == 2
    assert "match 1.00" in view.detail
    assert view.focus == [151.2, -33.86]


def test_an_empty_search_changes_nothing(explorer):
    assert explorer.search("  ", "gemma") is None


def test_selecting_a_photo_of_the_gallery_shows_it(explorer):
    assert "Sand and sea." in explorer.select([0, 2], 1)
    assert "A beach at dawn." in explorer.select([0, 2], 1)


def test_selecting_from_an_empty_gallery_shows_the_invitation(explorer):
    assert "Click" in explorer.select([], 0)


def test_surprise_shows_a_random_photo_and_its_neighbours(explorer):
    view = explorer.surprise()
    first = view.indices[0]
    assert view.focus == [explorer.catalog.photo(first).lon, explorer.catalog.photo(first).lat]
    assert len(view.indices) == 2


def test_compare_picks_a_photo_by_how_much_its_captions_agree(explorer):
    # Rows 0 and 3 agree fully, rows 1 and 2 not at all.
    assert explorer.compare("different").indices[0] in {1, 2}
    assert explorer.compare("similar").indices[0] in {0, 3}
    assert explorer.compare("random").indices[0] in {0, 1, 2, 3}


def test_the_map_starts_with_the_density_of_every_cell(explorer):
    assert sum(count for _, count in explorer.density()) == 4
