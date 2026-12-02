from recovery import meta_move


def test_audits_card_cache_and_the_shape_flags_move_under_meta():
    assert meta_move.target("audits/platform_density/report.md") == "meta/audits/platform_density/report.md"
    assert meta_move.target("card_cache/scores/flickr.parquet") == "meta/card_cache/scores/flickr.parquet"
    assert meta_move.target("flags/shape360.parquet") == "meta/shape360_flags.parquet"


def test_data_and_the_rest_stay_where_they_are():
    assert meta_move.target("data/flickr/shard-00000.parquet") is None
    assert meta_move.target("index/part-00000.parquet") is None
    assert meta_move.target("audits_old/x.json") is None
    assert meta_move.target("flags/other.parquet") is None
