from fakes import FakeHub

from georeset_photos import gaps


def test_missing_captions_are_the_stored_photos_without_a_caption(tmp_path, hub_root, write_table):
    index = write_table(
        tmp_path / "i.parquet",
        {
            "platform": ["flickr", "flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3", "4"],
            "status": ["ok", "ok", "http_404", "ok"],
            "shard": ["flickr/shard-00001.parquet"] * 4,
        },
    )
    captions = write_table(
        tmp_path / "c.parquet", {"platform": ["flickr"], "photo_id": ["1"], "caption": ["x"]}
    )
    fake = FakeHub(
        hub_root,
        {
            "index/part-00000.parquet": index,
            "captions/gemma-4-E4B-it/flickr/shard-00001.parquet": captions,
        },
    )
    missing = gaps.missing_captions(fake, fake)
    assert missing.select(["platform", "photo_id"]).rows() == [("flickr", "2"), ("flickr", "4")]
