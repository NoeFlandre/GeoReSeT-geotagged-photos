import numpy as np
import pytest
from conftest import write_sample
from PIL import Image

from photos_explorer.catalog import Catalog


def test_a_catalog_holds_the_photos_of_its_folder(sample):
    catalog = Catalog(sample)
    assert len(catalog) == 4
    assert catalog.revision == "abc"


def test_a_photo_carries_its_captions_and_credit(sample):
    photo = Catalog(sample).photo(2)
    assert (photo.platform, photo.photo_id, photo.lat, photo.lon) == ("inaturalist", "2", -33.86, 151.2)
    assert photo.captions == {"gemma": "A beach at dawn.", "lfm": "Sand and sea."}
    assert (photo.license_name, photo.credit, photo.page) == (
        "CC BY-NC",
        "Author on iNaturalist",
        "https://example.org/2",
    )
    assert photo.score == 0.9


def test_a_photo_without_a_score_has_none(sample):
    assert Catalog(sample).photo(3).score is None


def test_a_thumbnail_is_webp_bytes(sample):
    assert Catalog(sample).thumb(0)[8:12] == b"WEBP"


def test_a_thumbnail_opens_as_an_image(sample):
    image = Catalog(sample).image(1)
    assert isinstance(image, Image.Image)
    assert image.size == (8, 6)


def test_near_sorts_photos_by_distance_and_keeps_k(sample):
    catalog = Catalog(sample)
    assert catalog.near(48.85, 2.35, k=2) == [0, 1]
    assert catalog.near(-33.0, 151.0, k=1) == [2]


def test_near_wraps_around_the_date_line(sample):
    assert Catalog(sample).near(0.0, -179.9, k=1) == [3]


def test_density_counts_the_photos_of_each_cell(sample):
    assert sorted(Catalog(sample).density()) == [
        ("831fb4fffffffff", 2),
        ("835f84fffffffff", 1),
        ("83be0efffffffff", 1),
    ]


def test_points_give_lon_lat_and_index(sample):
    assert Catalog(sample).points([2]) == [[151.2, -33.86, 2]]


def test_random_draws_distinct_photos(sample):
    picks = Catalog(sample).random(3, np.random.default_rng(0))
    assert len(set(picks)) == 3
    assert all(0 <= i < 4 for i in picks)


def test_agreement_is_the_cosine_of_the_two_captions(sample):
    # vectors-gemma is the identity, vectors-lfm swaps rows 1 and 2: only rows 0 and 3 agree.
    assert Catalog(sample).agreement.tolist() == [1.0, 0.0, 0.0, 1.0]


def test_vectors_are_float32_for_fast_search(sample):
    assert Catalog(sample).vectors["lfm"].dtype == np.float32


def test_a_folder_whose_files_disagree_is_refused(tmp_path):
    folder = write_sample(tmp_path / "a")
    write_sample(tmp_path / "b", n=3)
    (tmp_path / "b" / "photos.parquet").replace(folder / "photos.parquet")
    with pytest.raises(ValueError, match="3 photos"):
        Catalog(folder)
