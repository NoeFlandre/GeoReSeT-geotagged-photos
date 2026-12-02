import polars as pl
import pytest

from georeset_photos import inat_duplicates


def test_summarise_counts_the_photos_listed_twice_and_those_with_different_scores():
    scores = pl.DataFrame(
        {"photo_id": ["1", "1", "2", "3", "3"], "score_landscape": [0.5, 0.5, 0.2, 0.1, 0.9]}
    )
    embedded = pl.DataFrame({"photo_id": ["1", "1", "2", "3", "3", "4"]})
    indexed = pl.DataFrame(
        {
            "photo_id": ["1", "2", "3", "4", "5"],
            "status": ["ok", "not stored", "not stored", "not stored", "ok"],
        }
    )
    report = inat_duplicates.summarise(scores, embedded, indexed)
    assert report["score_rows"] == 5 and report["score_photos"] == 3
    assert report["score_photos_listed_twice"] == 2
    assert report["score_photos_with_different_scores"] == 1
    assert report["embedding_rows"] == 6 and report["embedding_photos"] == 4
    assert report["index_photos"] == 5
    assert report["embedded_not_scored"] == 1
    assert report["indexed_not_scored"] == 2
    assert report["scored_not_embedded"] == 0 and report["scored_not_indexed"] == 0


def test_summarise_measures_how_far_the_copies_differ_and_counts_the_stored_ones_listed_twice():
    scores = pl.DataFrame(
        {"photo_id": ["1", "1", "2", "2", "3", "3"], "score_landscape": [0.5, 0.5000004, 0.2, 0.2, 0.1, 0.9]}
    )
    embedded = pl.DataFrame({"photo_id": ["1", "1", "2", "2", "3", "3"]})
    indexed = pl.DataFrame({"photo_id": ["1", "2", "3"], "status": ["ok", "not stored", "not stored"]})
    report = inat_duplicates.summarise(scores, embedded, indexed)
    assert report["score_gap_max"] == pytest.approx(0.8)
    assert report["score_photos_gap_over_1e-6"] == 1
    assert report["listed_twice_stored"] == 1


def test_parts_with_duplicates_counts_the_parts_holding_a_photo_twice():
    assert inat_duplicates.parts_with_duplicates([(3, 3), (4, 3), (2, 2)]) == 1


def test_batches_cut_the_paths_into_groups_of_the_batch_size():
    paths = [str(n) for n in range(inat_duplicates.BATCH + 2)]
    assert [len(batch) for batch in inat_duplicates._batches(paths)] == [inat_duplicates.BATCH, 2]
