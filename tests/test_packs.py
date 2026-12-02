from georeset_photos import layout, packs


def test_parse_reads_single_files_and_packs_and_refuses_the_rest():
    assert packs.parse("shard-00007.parquet") == packs.Covered("shard", 7, 7, packed=False)
    assert packs.parse("parts-00003-00009.parquet") == packs.Covered("part", 3, 9, packed=True)
    for bad in ["subset-00001.parquet", "shards-00001.parquet", "shard-00001-00002.parquet", "x.parquet"]:
        assert packs.parse(bad) is None


def test_names_of_a_pack_are_the_single_files_of_its_range():
    assert packs.pack_name("shard", 3, 5) == "shards-00003-00005.parquet"
    covered = packs.parse("shards-00003-00005.parquet")
    assert covered is not None
    assert covered.names() == [
        "shard-00003.parquet",
        "shard-00004.parquet",
        "shard-00005.parquet",
    ]


def test_is_single_tells_a_one_shard_file_from_a_pack():
    assert packs.is_single("captions/m/flickr/shard-00001.parquet")
    assert not packs.is_single("captions/m/flickr/shards-00001-00004.parquet")
    assert not packs.is_single("shape360/flickr/subset-00000.parquet")


def test_done_names_and_expand_open_the_packs():
    paths = ["e/flickr/shard-00009.parquet", "e/flickr/shards-00001-00002.parquet", "e/flickr/notes.parquet"]
    assert packs.done_names(paths) == {"shard-00009.parquet", "shard-00001.parquet", "shard-00002.parquet"}
    assert packs.expand([*paths, "top.parquet"]) == {
        "e/flickr/shard-00009.parquet",
        "e/flickr/shard-00001.parquet",
        "e/flickr/shard-00002.parquet",
        "e/flickr/notes.parquet",
        "top.parquet",
    }


def test_unit_of_counts_parts_only_in_the_inaturalist_embeddings_and_scores():
    assert packs.unit_of("embeddings/inaturalist") == "part"
    assert packs.unit_of("scores/inaturalist") == "part"
    assert packs.unit_of("captions/m/inaturalist") == "shard"
    assert packs.unit_of("embeddings/flickr") == "shard"


def test_families_pair_captions_with_their_embeddings_and_photos_with_their_scores():
    assert packs.families("flickr") == [
        (f"captions/{layout.GEMMA}/flickr", f"caption_embeddings/{layout.GEMMA}/flickr"),
        (f"captions/{layout.LFM}/flickr", f"caption_embeddings/{layout.LFM}/flickr"),
        ("embeddings/flickr", "scores/flickr"),
    ]


def test_groups_cut_runs_at_gaps_and_at_the_budget_and_leave_single_files():
    sizes = {0: 4, 1: 4, 2: 4, 3: 9, 5: 1, 6: 1, 8: 2}
    assert packs.groups(sizes, budget=10) == [[0, 1], [5, 6]]


def test_family_sizes_keep_the_numbers_of_every_folder_with_their_largest_size():
    captions = {"shard-00001.parquet": 3, "shard-00002.parquet": 5, "shards-00003-00004.parquet": 9}
    embeddings = {"shard-00001.parquet": 7, "shard-00002.parquet": 2, "shard-00009.parquet": 1}
    assert packs.family_sizes([captions, embeddings], "shard") == {1: 7, 2: 5}


def test_family_sizes_of_a_part_folder_read_its_old_shard_names_too():
    assert packs.family_sizes([{"shard-00001.parquet": 3, "part-00002.parquet": 4}], "part") == {1: 3, 2: 4}


def test_renames_give_the_old_shard_names_of_a_part_folder_their_part_names():
    listing = [
        "shard-00001.parquet",
        "shard-00002.parquet",
        "part-00003.parquet",
        "parts-00004-00005.parquet",
    ]
    assert packs.renames(listing, "part", packed={2}) == [("shard-00001.parquet", "part-00001.parquet")]
    assert packs.renames(listing, "shard", packed=set()) == []
