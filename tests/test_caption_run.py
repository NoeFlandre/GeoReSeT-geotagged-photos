import io

import pyarrow.parquet as pq
from fakes import FakeHub
from PIL import Image

from recovery import caption, caption_run


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeCaptioner:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, images, seeds, max_new_tokens):
        self.calls += len(images)
        return [caption.Completion("a brown square", 3, "stop") for _ in images]


SETTINGS = caption.Settings(
    prompt_version="caption-v2", prompt="P", code_commit="abc", model="Qwen/Qwen3.5-9B", model_revision="rev"
)


def test_run_captions_each_data_shard_once_into_the_model_folder(hub_root, write_table, tmp_path):
    images = [{"bytes": _png(), "path": None}]
    write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {"platform": ["flickr"], "photo_id": ["1"], "status": ["ok"], "image": images},
    )
    write_table(
        hub_root / "data/flickr/shard-00002.parquet",
        {"platform": ["flickr"], "photo_id": ["2"], "status": ["ok"], "image": images},
    )
    write_table(
        hub_root / "captions/qwen3.5-9B/flickr/shard-00002.parquet",
        {"platform": ["flickr"], "photo_id": ["2"]},
    )
    fake = FakeHub(hub_root)
    captioner = FakeCaptioner()
    done = caption_run.run(
        fake, fake, "flickr", captioner, SETTINGS, "captions/qwen3.5-9B", tmp_path / "work"
    )
    assert done == 1
    assert captioner.calls == 1
    written = pq.read_table(hub_root / "captions/qwen3.5-9B/flickr/shard-00001.parquet")
    assert written.column("caption").to_pylist() == ["a brown square"]
    assert written.column("model").to_pylist() == ["Qwen/Qwen3.5-9B"]


def test_settings_record_the_model_they_were_made_with():
    row = SETTINGS.row("flickr", "1", 7, 512, caption.Completion("x", 1, "stop"))
    assert row["model"] == "Qwen/Qwen3.5-9B" and row["model_revision"] == "rev"
