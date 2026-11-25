import pyarrow as pa

from recovery import inat_gap


def test_differences_count_the_ids_missing_on_each_side():
    result = inat_gap.differences({"1", "2", "3"}, {"2", "3", "4"})
    assert result["in_other_not_index"] == 1
    assert result["in_index_not_other"] == 1
    assert result["sample_in_other_not_index"] == ["4"]
    assert result["sample_in_index_not_other"] == ["1"]


def test_ids_of_keeps_only_the_given_platforms():
    tables = [
        pa.table({"platform": ["inat_landscape", "flickr", "inaturalist"], "photo_id": ["1", "2", "3"]})
    ]
    assert inat_gap.ids_of(tables, platforms=("inat_landscape", "inaturalist")) == {"1", "3"}


def test_ids_of_without_platforms_keeps_every_id():
    assert inat_gap.ids_of([pa.table({"photo_id": ["7", "8"]})]) == {"7", "8"}


def test_row_counts_count_the_repeated_photo_ids():
    tables = [pa.table({"platform": ["inaturalist", "inaturalist", "flickr"], "photo_id": ["1", "1", "2"]})]
    assert inat_gap.row_counts(tables, platforms=("inaturalist",)) == {
        "rows": 2,
        "distinct": 1,
        "repeated": 1,
    }
