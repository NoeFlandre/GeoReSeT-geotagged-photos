import pytest

from georeset_photos import attribution
from georeset_photos.attribution import License


@pytest.mark.parametrize(
    ("raw", "code", "name", "url"),
    [
        ("CC-BY", "by", "CC BY", "https://creativecommons.org/licenses/by/4.0/"),
        ("CC-BY-NC", "by-nc", "CC BY-NC", "https://creativecommons.org/licenses/by-nc/4.0/"),
        ("CC BY-SA 4.0", "by-sa", "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/"),
        ("CC BY SA 3.0", "by-sa", "CC BY-SA 3.0", "https://creativecommons.org/licenses/by-sa/3.0/"),
        ("CC BY 2.0", "by", "CC BY 2.0", "https://creativecommons.org/licenses/by/2.0/"),
        (
            "CC BY-NC-SA 2.0",
            "by-nc-sa",
            "CC BY-NC-SA 2.0",
            "https://creativecommons.org/licenses/by-nc-sa/2.0/",
        ),
        ("cc_by_nc_nd", "by-nc-nd", "CC BY-NC-ND", "https://creativecommons.org/licenses/by-nc-nd/4.0/"),
        ("CC-BY-4.0", "by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
        ("CC0", "cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
        ("Public Domain Mark", "pdm", "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/"),
        ("CDLA-Permissive-1.0", "cdla", "CDLA Permissive 1.0", "https://cdla.dev/permissive-1-0/"),
        ("CC0 1.0", "cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
        (
            "Public Domain Mark 1.0",
            "pdm",
            "Public Domain",
            "https://creativecommons.org/publicdomain/mark/1.0/",
        ),
        ("CC BY SA 3.0 nl", "by-sa", "CC BY-SA 3.0 NL", "https://creativecommons.org/licenses/by-sa/3.0/nl/"),
        ("CC BY 3.0 us", "by", "CC BY 3.0 US", "https://creativecommons.org/licenses/by/3.0/us/"),
        (
            "CC BY SA 4.0 3.0 2.5 2.0 1.0",
            "by-sa",
            "CC BY-SA 4.0",
            "https://creativecommons.org/licenses/by-sa/4.0/",
        ),
        ("CC BY SA 2.5 2.0 1.0", "by-sa", "CC BY-SA 2.5", "https://creativecommons.org/licenses/by-sa/2.5/"),
        (
            "No known copyright restrictions",
            "nkcr",
            "No known copyright restrictions",
            "https://www.flickr.com/commons/usage/",
        ),
    ],
)
def test_open_licenses_are_named_and_linked(raw, code, name, url):
    assert attribution.license_of(raw) == License(code, name, url)


@pytest.mark.parametrize(
    "raw", ["All Rights Reserved", "", None, "unknown", "GFDL", "GPL", "FAL", "Attribution", "CC", "CC SA"]
)
def test_other_licenses_are_not_open(raw):
    assert attribution.license_of(raw) is None


@pytest.mark.parametrize(
    ("platform", "photo_id", "page"),
    [
        ("flickr", "52161655737", "https://www.flickr.com/photo.gne?id=52161655737"),
        ("inaturalist", "542034736", "https://www.inaturalist.org/photos/542034736"),
        ("mapillary", "574776342000784", "https://www.mapillary.com/app/?pKey=574776342000784"),
    ],
)
def test_photos_with_a_public_page_link_to_it(platform, photo_id, page):
    assert attribution.source_page(platform, photo_id) == page


@pytest.mark.parametrize("platform", ["wikimedia", "iwildcam", "snapshotusa", "wildobs", "wildlife_insights"])
def test_photos_without_a_page_of_their_own_link_to_their_collection(platform):
    assert attribution.source_page(platform, "x") == attribution.PLATFORMS[platform].home


def test_every_platform_has_a_name_and_a_home():
    for platform in attribution.PLATFORMS.values():
        assert platform.name
        assert platform.home.startswith("https://")


def test_a_credit_names_the_author_when_known():
    assert attribution.credit("wikimedia", "Jane Doe") == "Jane Doe, via Wikimedia Commons"


def test_a_credit_without_an_author_points_to_the_source_page():
    assert attribution.credit("flickr", None) == "Author on Flickr"
    assert attribution.credit("mapillary", "") == "© Mapillary contributors"


def test_licence_text_in_the_author_field_points_to_the_source_page_instead():
    boilerplate = (
        "© Ra Boe / Wikipedia This file has been released under a license which is incompatible with ..."
    )
    assert attribution.credit("wikimedia", boilerplate) == "Author on Wikimedia Commons"
    name = "Jeffrey Pang from Berkeley, CA, USA"
    assert attribution.credit("wikimedia", name) == f"{name}, via Wikimedia Commons"


def test_an_unknown_platform_has_no_credit():
    with pytest.raises(KeyError):
        attribution.credit("myspace", None)
