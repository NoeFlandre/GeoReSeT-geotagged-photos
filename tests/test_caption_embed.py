import numpy as np
import pyarrow.parquet as pq
from fakes import FakeHub

from georeset_photos import caption_embed

INSTRUCTION = "Instruct: Identify the land use or land cover described\nQuery: "


class FakeEncoder:
    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts += texts
        return np.ones((len(texts), caption_embed.DIM), dtype=np.float32)


def test_instructed_puts_the_corpus_instruction_before_each_caption():
    assert caption_embed.instructed(["a field", "a lake"]) == [
        INSTRUCTION + "a field",
        INSTRUCTION + "a lake",
    ]


def test_normalise_scales_each_row_to_length_one_and_keeps_zero_rows_zero():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]])
    normalised = caption_embed.normalise(vectors)
    assert np.allclose(normalised[0], [0.6, 0.8])
    assert np.allclose(normalised[1], [0.0, 0.0])


def test_embedding_table_stores_float16_vectors_of_1024_values(tmp_path):
    vectors = np.ones((2, caption_embed.DIM), dtype=np.float32) / np.sqrt(caption_embed.DIM)
    table = caption_embed.embedding_table(["flickr", "flickr"], ["1", "2"], vectors)
    path = tmp_path / "e.parquet"
    pq.write_table(table, path)
    read = pq.read_table(path)
    assert read.column("platform").to_pylist() == ["flickr", "flickr"]
    assert read.column("photo_id").to_pylist() == ["1", "2"]
    values = read.column("embedding").combine_chunks().values.to_numpy()
    assert values.dtype == np.float16 and values.size == 2 * caption_embed.DIM


def test_embed_table_encodes_each_caption_with_the_instruction(write_table, tmp_path):
    captions = pq.read_table(
        write_table(
            tmp_path / "c.parquet", {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a field"]}
        )
    )
    encoder = FakeEncoder()
    table = caption_embed.embed_table(captions, encoder)
    assert encoder.texts == [INSTRUCTION + "a field"]
    assert table.column("photo_id").to_pylist() == ["1"]


def test_embed_table_of_no_captions_is_empty_and_calls_no_encoder(write_table, tmp_path):
    captions = pq.read_table(
        write_table(tmp_path / "c.parquet", {"platform": [], "photo_id": [], "caption": []})
    )
    encoder = FakeEncoder()
    assert caption_embed.embed_table(captions, encoder).num_rows == 0
    assert encoder.texts == []


def test_run_embeds_each_caption_shard_once_and_skips_the_done_ones(hub_root, write_table, tmp_path):
    captions = {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a field"]}
    write_table(hub_root / "captions/gemma-4-E4B-it/flickr/shard-00001.parquet", captions)
    write_table(
        hub_root / "captions/gemma-4-E4B-it/flickr/shard-00002.parquet",
        {**captions, "photo_id": ["2"], "caption": ["a lake"]},
    )
    write_table(
        hub_root / "caption_embeddings/gemma-4-E4B-it/flickr/shard-00002.parquet",
        {"platform": ["flickr"], "photo_id": ["2"]},
    )
    fake = FakeHub(hub_root)
    encoder = FakeEncoder()
    assert caption_embed.run(fake, fake, "flickr", encoder, tmp_path / "work") == 1
    assert encoder.texts == [INSTRUCTION + "a field"]
    written = pq.read_table(hub_root / "caption_embeddings/gemma-4-E4B-it/flickr/shard-00001.parquet")
    assert written.column("photo_id").to_pylist() == ["1"]


def test_the_parser_takes_the_landscape_subset_too():
    assert caption_embed._parser().parse_args(["--source", "inaturalist"]).source == "inaturalist"


def test_the_queue_worker_embeds_each_claimed_caption_shard_into_its_outbox(tmp_path, hub_root, write_table):
    from georeset_photos.g5k.worksite import WorkSite

    shard = write_table(
        tmp_path / "c.parquet", {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a cat"]}
    )
    fake = FakeHub(hub_root, {"captions/LFM3-VL-2B/flickr/shard-00000.parquet": shard})
    site = WorkSite(tmp_path / "work")
    site.enqueue(["flickr/shard-00000.parquet"])
    done = caption_embed.work_queue(
        site, "7", FakeEncoder(), fake, model="LFM3-VL-2B", idle_s=0, sleep=lambda s: None
    )
    assert done == 1
    out = pq.read_table(site.outbox_file("flickr/shard-00000.parquet"))
    assert out.column("photo_id").to_pylist() == ["1"]
    assert out.schema.field("embedding").type == caption_embed.SCHEMA.field("embedding").type


def test_work_queue_waits_while_the_queue_is_empty_and_stops_after_idle_s(tmp_path, hub_root):
    from georeset_photos.g5k.worksite import WorkSite

    waits = []
    site = WorkSite(tmp_path / "work")
    done = caption_embed.work_queue(
        site, "7", FakeEncoder(), FakeHub(hub_root), idle_s=2, poll_s=1, sleep=waits.append
    )
    assert done == 0 and waits == [1, 1]


def test_work_queue_stops_at_the_deadline_without_claiming(tmp_path, hub_root):
    from georeset_photos.g5k.worksite import WorkSite

    site = WorkSite(tmp_path / "work")
    site.enqueue(["flickr/shard-00000.parquet"])
    assert caption_embed.work_queue(site, "7", FakeEncoder(), FakeHub(hub_root), deadline=0.0) == 0
    assert site.outbox_file("flickr/shard-00000.parquet").exists() is False
