from georeset_photos import layout


def test_a_flat_folder_holds_each_source_directly():
    assert layout.source_folders("data", "flickr") == ["data/flickr/"]
    assert layout.source_folders("embeddings", "mapillary") == ["embeddings/mapillary/"]


def test_the_caption_folders_hold_each_model_then_each_source():
    assert layout.source_folders("captions", "flickr") == [
        "captions/gemma-4-E4B-it/flickr/",
        "captions/LFM3-VL-2B/flickr/",
    ]
    assert layout.source_folders("caption_embeddings", "flickr") == [
        "caption_embeddings/gemma-4-E4B-it/flickr/",
        "caption_embeddings/LFM3-VL-2B/flickr/",
    ]


def test_flat_turns_a_repo_path_into_one_local_name():
    assert (
        layout.flat("captions/gemma-4-E4B-it/flickr/shard-00001.parquet")
        == "captions-gemma-4-E4B-it-flickr-shard-00001.parquet"
    )
