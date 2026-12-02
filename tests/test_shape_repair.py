import polars as pl

from georeset_photos import shape


def test_a_shard_with_flagged_photos_but_no_subset_file_is_listed_for_repair():
    flags = pl.DataFrame(
        {
            "shard": ["data/mapillary/shard-00001.parquet", "data/mapillary/shard-00002.parquet"],
            "candidate": [True, True],
            "score": [2.0, 2.0],
        }
    )
    have = {"mapillary/shard-00002.parquet"}
    assert shape.missing_subsets(flags, have) == ["mapillary/shard-00001.parquet"]


def test_a_shard_without_any_photo_in_the_band_is_not_listed():
    flags = pl.DataFrame(
        {"shard": ["data/mapillary/shard-00003.parquet"], "candidate": [True], "score": [9.0]}
    )
    assert shape.missing_subsets(flags, set()) == []
