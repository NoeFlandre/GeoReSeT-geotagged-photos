import pyarrow as pa

from georeset_photos import renumber


def test_each_platform_numbers_its_shards_from_zero_in_their_old_order():
    paths = [
        "data/flickr/shard-00007.parquet",
        "data/flickr/shard-00002.parquet",
        "data/flickr/shard-00004.parquet",
    ]
    assert renumber.plan(paths) == {
        "data/flickr/shard-00002.parquet": "data/flickr/shard-00000.parquet",
        "data/flickr/shard-00004.parquet": "data/flickr/shard-00001.parquet",
        "data/flickr/shard-00007.parquet": "data/flickr/shard-00002.parquet",
    }


def test_the_same_mapping_applies_to_every_folder_of_the_platform():
    paths = [
        "data/flickr/shard-00005.parquet",
        "captions/gemma-4-E4B-it/flickr/shard-00005.parquet",
        "caption_embeddings/LFM3-VL-2B/flickr/shard-00005.parquet",
        "embeddings/flickr/shard-00005.parquet",
        "scores/flickr/shard-00005.parquet",
        "shape360/flickr/shard-00005.parquet",
    ]
    moves = renumber.plan(paths)
    assert set(moves.values()) == {
        "data/flickr/shard-00000.parquet",
        "captions/gemma-4-E4B-it/flickr/shard-00000.parquet",
        "caption_embeddings/LFM3-VL-2B/flickr/shard-00000.parquet",
        "embeddings/flickr/shard-00000.parquet",
        "scores/flickr/shard-00000.parquet",
        "shape360/flickr/shard-00000.parquet",
    }


def test_inaturalist_parts_become_shard_files_in_the_order_of_their_numbers():
    paths = [
        "embeddings/inaturalist/part-01000.parquet",
        "embeddings/inaturalist/part-01100.parquet",
        "scores/inaturalist/part-01000.parquet",
        "scores/inaturalist/part-01100.parquet",
    ]
    moves = renumber.plan(paths)
    assert moves["embeddings/inaturalist/part-01100.parquet"] == "embeddings/inaturalist/shard-00001.parquet"
    assert moves["scores/inaturalist/part-01000.parquet"] == "scores/inaturalist/shard-00000.parquet"


def test_a_part_without_an_embedding_part_and_unrelated_files_stay_where_they_are():
    assert (
        renumber.plan(
            [
                "scores/inaturalist/part-00099.parquet",
                "shape360/flickr/part-00000.parquet",
                "index/part-00000.parquet",
                "meta/card_cache/x.parquet",
            ]
        )
        == {}
    )


def test_a_shard_that_is_already_in_place_does_not_move():
    assert renumber.plan(["data/iwildcam/shard-00000.parquet"]) == {}


def test_free_names_are_copied_directly_and_colliding_ones_go_through_tmp():
    moves = {
        "data/a/shard-00003.parquet": "data/a/shard-00000.parquet",
        "data/a/shard-00000.parquet": "data/a/shard-00001.parquet",
    }
    direct, colliding, overwritten = renumber.sets(moves)
    assert direct == ["data/a/shard-00000.parquet"]
    assert colliding == ["data/a/shard-00003.parquet"]
    assert overwritten == {"data/a/shard-00000.parquet"}


def test_tmp_and_pages_and_the_value_moves():
    assert renumber.tmp_path("data/a/shard-00001.parquet") == "_renumber/data/a/shard-00001.parquet"
    assert list(renumber.pages([1, 2, 3], 2)) == [[1, 2], [3]]
    moves = {"data/a/shard-00003.parquet": "data/a/shard-00000.parquet"}
    assert renumber.moved_relative("a/shard-00003.parquet", moves) == "a/shard-00000.parquet"
    assert renumber.moved_relative("a/shard-00009.parquet", moves) == "a/shard-00009.parquet"
    assert renumber.moved_full("data/a/shard-00003.parquet", moves) == "data/a/shard-00000.parquet"
    assert renumber.moved_full("x", moves) == "x"


def test_changed_shards_rewrites_the_column_only_when_a_value_moves():
    moves = {"data/a/shard-00003.parquet": "data/a/shard-00000.parquet"}
    table = pa.table({"photo_id": ["1", "2"], "shard": ["a/shard-00003.parquet", "a/shard-00009.parquet"]})
    changed = renumber.changed_shards(table, moves, relative=True)
    assert changed is not None
    assert changed["shard"].to_pylist() == ["a/shard-00000.parquet", "a/shard-00009.parquet"]
    assert changed["photo_id"].to_pylist() == ["1", "2"]
    unchanged = pa.table({"shard": ["a/shard-00009.parquet"]})
    assert renumber.changed_shards(unchanged, moves, relative=True) is None


def test_a_shard_with_no_data_shard_of_its_platform_stays_where_it_is():
    paths = ["data/flickr/shard-00001.parquet", "captions/gemma-4-E4B-it/flickr/shard-00099.parquet"]
    moves = renumber.plan(paths)
    assert "captions/gemma-4-E4B-it/flickr/shard-00099.parquet" not in moves
    assert moves == {"data/flickr/shard-00001.parquet": "data/flickr/shard-00000.parquet"}


def test_the_phases_run_in_order_and_all_runs_them_all():
    assert renumber.PHASES == ("copy-tmp", "copy-new", "rewrite", "delete-old", "delete-tmp", "verify", "all")


def test_left_lists_the_old_names_still_present_that_no_new_name_replaces():
    moves = {
        "data/a.parquet": "data/x.parquet",
        "data/b.parquet": "data/a.parquet",
        "data/c.parquet": "data/y.parquet",
    }
    now = {"data/a.parquet", "data/b.parquet", "data/c.parquet", "data/x.parquet"}
    news = set(moves.values())
    # a is replaced by b's move, so only b and c are left behind
    assert renumber._left(moves, now, news) == ["data/b.parquet", "data/c.parquet"]

