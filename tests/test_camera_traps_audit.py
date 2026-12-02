import hashlib

from georeset_photos import camera_traps_audit as audit


def test_a_photo_keeps_its_bytes_digest_and_coordinates_rounded_to_six_decimals():
    found = audit.photo("iwildcam", "1", b"abc", 45.12345678, -1.2000004)
    assert found.digest == hashlib.sha256(b"abc").hexdigest()
    assert (found.lat, found.lon) == (45.123457, -1.2)


def test_photos_in_the_same_h3_cell_share_it_and_far_photos_do_not():
    a = audit.photo("iwildcam", "1", b"a", 45.0, 1.0)
    b = audit.photo("wildobs", "2", b"b", 45.0001, 1.0001)
    far = audit.photo("snapshotusa", "3", b"c", -30.0, 150.0)
    assert a.cell == b.cell and a.cell != far.cell


def test_overlap_counts_shared_cells_and_the_photos_inside_them():
    photos = [
        audit.photo("iwildcam", "1", b"a", 45.0, 1.0),
        audit.photo("iwildcam", "2", b"b", -30.0, 150.0),
        audit.photo("wildobs", "3", b"c", 45.0001, 1.0001),
    ]
    pair = audit.overlap(photos)["iwildcam"]["wildobs"]
    assert pair == {"shared_cells": 1, "photos_in_shared_cells": 1, "jaccard": 1 / 2}


def test_a_duplicate_needs_the_same_bytes_the_same_coordinates_and_the_same_cell():
    same = [
        audit.photo("iwildcam", "1", b"x", 45.0, 1.0),
        audit.photo("wildobs", "2", b"x", 45.0, 1.0),
    ]
    other_place = [
        audit.photo("iwildcam", "1", b"x", 45.0, 1.0),
        audit.photo("wildobs", "2", b"x", 45.0001, 1.0001),
    ]
    other_bytes = [
        audit.photo("iwildcam", "1", b"x", 45.0, 1.0),
        audit.photo("wildobs", "2", b"y", 45.0, 1.0),
    ]
    assert audit.duplicates(same) == {("iwildcam", "wildobs"): 1}
    assert audit.duplicates(other_place) == {}
    assert audit.duplicates(other_bytes) == {}


def test_the_report_lists_each_source_and_each_pair_of_sources():
    photos = [
        audit.photo("iwildcam", "1", b"x", 45.0, 1.0),
        audit.photo("wildobs", "2", b"x", 45.0, 1.0),
    ]
    text = audit.markdown(audit.report(photos))
    assert "| iwildcam | 1 | 1 |" in text
    assert "| iwildcam | wildobs | 1 | 1 | 1.00 | 1 |" in text


def test_a_duplicate_within_one_source_is_not_a_cross_source_pair():
    same_source = [
        audit.photo("iwildcam", "1", b"a", 45.0, 1.0),
        audit.photo("iwildcam", "2", b"a", 45.0, 1.0),
    ]
    assert audit.duplicates(same_source) == {}


def test_markdown_leaves_out_a_pair_with_no_overlap_row():
    data = {
        "sources": {"a": {"photos": 1, "cells": 1}, "b": {"photos": 1, "cells": 1}},
        "overlap": {},
        "duplicates": {},
    }
    assert "| a | b |" not in audit.markdown(data)
