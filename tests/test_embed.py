import io

import numpy as np
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from PIL import Image
from tables import photo_table, put

from georeset_photos import embed, shards


def _jpeg(color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeEncoder:
    """Returns one vector per image, derived from the image, and records the batch sizes it was given."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        self.batches.append(len(images))
        return np.stack([np.full(embed.DIM, float(np.asarray(img)[0, 0, 0]) + 1.0) for img in images])


def test_decode_returns_an_rgb_image():
    image = embed.decode(_jpeg())
    assert image.mode == "RGB" and image.size == (8, 6)


def test_decode_keeps_what_a_truncated_photo_has():
    buf = io.BytesIO()
    Image.effect_noise((64, 64), 64).convert("RGB").save(buf, format="JPEG")
    whole = buf.getvalue()
    image = embed.decode(whole[: len(whole) - 80])
    assert image.mode == "RGB" and image.size == (64, 64)


def test_normalise_gives_unit_rows_and_keeps_a_zero_row_zero():
    out = embed.normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0])


def test_ok_photos_keeps_only_ok_rows_that_have_an_image():
    jpeg = _jpeg()
    table = photo_table(
        [("flickr", "1", "ok", jpeg), ("flickr", "2", "http_404", None), ("flickr", "3", "ok", None)]
    )
    assert embed.ok_photos(table) == [("flickr", "1", jpeg)]


def test_ok_photos_skips_bytes_that_are_not_an_image():
    table = photo_table([("flickr", "1", "ok", _jpeg()), ("flickr", "2", "ok", b"not an image")])
    assert [(p, i) for p, i, _ in embed.ok_photos(table)] == [("flickr", "1")]


def test_embed_table_has_one_unit_vector_per_stored_image():
    table = photo_table(
        [
            ("flickr", "1", "ok", _jpeg((5, 5, 5))),
            ("flickr", "2", "http_404", None),
            ("kartaview", "9", "ok", _jpeg((90, 0, 0))),
        ]
    )
    out = embed.embed_table(FakeEncoder(), table)
    assert out.schema == embed.SCHEMA
    assert out["photo_id"].to_pylist() == ["1", "9"]
    vectors = np.array(out["embedding"].to_pylist())
    assert vectors.shape == (2, embed.DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embed_table_runs_the_encoder_in_batches(monkeypatch):
    monkeypatch.setattr(embed, "BATCH", 2)
    table = photo_table([("flickr", str(i), "ok", _jpeg()) for i in range(5)])
    encoder = FakeEncoder()
    assert embed.embed_table(encoder, table).num_rows == 5
    assert encoder.batches == [2, 2, 1]


def test_embed_table_without_images_is_empty():
    table = photo_table([("flickr", "1", "http_404", None)])
    out = embed.embed_table(FakeEncoder(), table)
    assert out.num_rows == 0 and out.schema == embed.SCHEMA


def test_run_embeds_only_the_shards_without_an_embedding_file(tmp_path, hub_root, write_table):
    put(hub_root / "data/mapillary/shard-00000.parquet", photo_table([("mapillary", "1", "ok", _jpeg())]))
    put(hub_root / "data/mapillary/shard-00001.parquet", photo_table([("mapillary", "2", "ok", _jpeg())]))
    put(
        hub_root / "embeddings/mapillary/shard-00001.parquet",
        embed.embed_table(FakeEncoder(), photo_table([("mapillary", "2", "ok", _jpeg())])),
    )
    fake = FakeHub(hub_root)
    count = embed.run(fake, fake, "mapillary", FakeEncoder(), tmp_path)
    assert count == 1
    assert fake.uploads == [("embeddings/mapillary/shard-00000.parquet", "embeddings mapillary")]
    stored = pq.read_table(hub_root / "embeddings/mapillary/shard-00000.parquet")
    assert stored["photo_id"].to_pylist() == ["1"]
    assert not (tmp_path / "embeddings" / "mapillary" / "shard-00000.parquet").exists()


def test_run_twice_embeds_nothing_the_second_time(tmp_path, hub_root):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "1", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path) == 1
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path) == 0


def test_main_embeds_with_the_hub_clients(tmp_path, hub_root, monkeypatch, capsys):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "7", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path))
    monkeypatch.setattr("georeset_photos.hub.HfApi", lambda token: fake)
    monkeypatch.setattr("georeset_photos.hub.HfFileSystem", lambda token: fake)
    monkeypatch.setattr(embed, "SiglipEncoder", FakeEncoder)
    embed.main(["--source", "flickr"])
    assert "flickr: 1 shards embedded" in capsys.readouterr().out


def test_main_rejects_an_unknown_source():
    with pytest.raises(SystemExit):
        embed.main(["--source", "unknown"])


def test_parser_refuses_the_landscape_source():
    """The landscape embeddings are copied from the source dataset, never computed here."""
    with pytest.raises(SystemExit):
        embed._parser().parse_args(["--source", "inaturalist"])


def test_in_part_takes_the_shard_number_modulo_the_parts():
    assert [shards.in_part(f"shard-{n:05d}.parquet", (1, 3)) for n in range(4)] == [False, True, False, False]
    assert shards.in_part("shard-00007.parquet", (0, 1))


def test_run_embeds_only_the_shards_of_its_part(tmp_path, hub_root):
    for n in range(4):
        table = photo_table([("flickr", str(n), "ok", _jpeg())])
        put(hub_root / f"data/flickr/shard-{n:05d}.parquet", table)
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, part=(1, 2)) == 2
    names = sorted(name for name, _ in fake.uploads)
    assert names == ["embeddings/flickr/shard-00001.parquet", "embeddings/flickr/shard-00003.parquet"]


def test_run_starts_no_shard_once_the_budget_is_spent(tmp_path, hub_root):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "1", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, budget_s=0) == 0
    assert fake.uploads == []
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, budget_s=3600) == 1


def test_run_reverse_takes_the_last_shard_first(tmp_path, hub_root):
    for n in range(3):
        table = photo_table([("flickr", str(n), "ok", _jpeg())])
        put(hub_root / f"data/flickr/shard-{n:05d}.parquet", table)
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, reverse=True, budget_s=3600) == 3
    assert next(name for name, _ in fake.uploads) == "embeddings/flickr/shard-00002.parquet"


def test_part_option_parses_and_refuses_bad_values():
    assert embed._parser().parse_args(["--source", "flickr", "--part", "2/8"]).part == (2, 8)
    for bad in ["8/8", "x/2", "1/0", "1"]:
        with pytest.raises(SystemExit):
            embed._parser().parse_args(["--source", "flickr", "--part", bad])


def test_parser_accepts_the_sources_that_only_embedding_and_captioning_know():
    assert embed._parser().parse_args(["--source", "wikimedia"]).source == "wikimedia"
    assert embed._parser().parse_args(["--source", "iwildcam"]).source == "iwildcam"
    assert embed._parser().parse_args(["--source", "snapshotusa"]).source == "snapshotusa"
    assert embed._parser().parse_args(["--source", "wildobs"]).source == "wildobs"
    assert embed._parser().parse_args(["--source", "wildlife_insights"]).source == "wildlife_insights"
