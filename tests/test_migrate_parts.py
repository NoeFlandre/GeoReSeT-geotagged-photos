from georeset_photos import migrate_parts


def test_the_flags_and_the_card_caches_become_folders_of_parts():
    assert migrate_parts.target("meta/shape360_flags.parquet") == "meta/shape360_flags/"
    cache = "meta/card_cache/scores/inaturalist.parquet"
    assert migrate_parts.target(cache) == "meta/card_cache/scores/inaturalist/"
    lengths = "meta/card_cache/caption_lengths/gemma-4-E4B-it/flickr.parquet"
    assert migrate_parts.target(lengths) == "meta/card_cache/caption_lengths/gemma-4-E4B-it/flickr/"
    assert migrate_parts.is_split("meta/card_cache/scores/flickr.parquet")


def test_the_shape360_parts_are_renamed_to_subsets_and_the_rest_stays():
    part = "shape360/flickr/part-00002.parquet"
    assert migrate_parts.target(part) == "shape360/flickr/subset-00002.parquet"
    assert not migrate_parts.is_split(part)
    assert migrate_parts.target("shape360/flickr/shard-00002.parquet") is None
    assert migrate_parts.target("meta/card_cache/scores/inaturalist/part-00000.parquet") is None
    assert migrate_parts.target("data/flickr/shard-00000.parquet") is None
