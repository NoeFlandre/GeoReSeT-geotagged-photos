import random

from georeset_photos import cap


def _rows(platform, cell, count):
    return [(platform, f"{platform}-{cell}-{n}", cell) for n in range(count)]


def test_keeps_the_cap_photos_of_an_over_full_cell_and_drops_the_rest():
    rows = _rows("mapillary", 7, 4)
    dropped = cap.select_drops(rows, cap=2)
    assert len(dropped) == 2
    assert dropped < {(p, i) for p, i, _ in rows}


def test_a_cell_at_or_under_the_cap_loses_nothing():
    assert cap.select_drops(_rows("wikimedia", 3, 3), cap=3) == set()


def test_other_platforms_are_not_capped():
    assert cap.select_drops(_rows("flickr", 1, 5), cap=2) == set()


def test_the_kept_photos_are_the_cap_photos_with_the_smallest_keys():
    rows = _rows("mapillary", 9, 6)
    dropped = cap.select_drops(rows, cap=2)
    kept = {(p, i) for p, i, _ in rows} - dropped
    ranked = sorted(((p, i) for p, i, _ in rows), key=lambda pair: cap.rank_key(*pair))
    assert kept == set(ranked[:2])


def test_the_selection_does_not_depend_on_the_order_of_the_rows():
    rows = _rows("wikimedia", 4, 9) + _rows("mapillary", 5, 7)
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    assert cap.select_drops(rows, cap=3) == cap.select_drops(shuffled, cap=3)


def test_the_default_cap_is_one_thousand_photos_per_cell():
    assert cap.CAP == 1000
    assert cap.select_drops(_rows("mapillary", 2, 1000)) == set()
    assert len(cap.select_drops(_rows("mapillary", 2, 1001))) == 1


def test_located_keeps_only_stored_photos_with_coordinates():
    assert cap._located({"status": "ok", "lat": 1.0, "lon": 2.0})
    assert not cap._located({"status": "http_404", "lat": 1.0, "lon": 2.0})
    assert not cap._located({"status": "ok", "lat": None, "lon": 2.0})
