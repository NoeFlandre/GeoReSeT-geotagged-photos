import argparse
import hashlib
import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from PIL import Image

from recovery import caption
from recovery.caption import Completion, Settings

SETTINGS = Settings(prompt_version="caption-v1", prompt="P", code_commit="abc", max_new_tokens=2, cap=8)
IMAGE_STRUCT = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])


def _jpeg(size=(8, 6), color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeCaptioner:
    """Answers with a text that names the photo, and cuts (finish "length") every try whose budget is below
    the photo's `need` (by seed), `default` for the others. Records each call as (budget, seeds)."""

    def __init__(self, need: dict[int, int] | None = None, default: int = 0) -> None:
        self.need = need or {}
        self.default = default
        self.calls: list[tuple[int, list[int]]] = []

    def __call__(self, images, seeds, max_new_tokens):
        self.calls.append((max_new_tokens, list(seeds)))
        return [
            Completion(
                f"  a photo of {image.size[0]}x{image.size[1]}  ",
                max_new_tokens,
                "length" if max_new_tokens < self.need.get(seed, self.default) else "stop",
            )
            for image, seed in zip(images, seeds, strict=True)
        ]


def _photo_table(rows) -> pa.Table:
    """A photo shard: rows of (platform, photo_id, status, image bytes or None)."""
    platform, photo_id, status, image = zip(*rows, strict=True)
    images = [None if b is None else {"bytes": b, "path": "x.jpg"} for b in image]
    return pa.table(
        {
            "platform": list(platform),
            "photo_id": list(photo_id),
            "status": list(status),
            "image": pa.array(images, type=IMAGE_STRUCT),
        }
    )


def _put(path, table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.mark.parametrize("version", caption.PROMPT_VERSIONS)
def test_each_prompt_version_has_its_file(version):
    text = caption.load_prompt(version)
    assert text.startswith("You are analyzing representative ground-level photography")
    assert "IMPORTANT CONSTRAINTS:" in text


def test_v2_asks_for_one_paragraph_without_labels():
    text = caption.load_prompt("caption-v2")
    assert "one detailed, cohesive paragraph of plain prose" in text
    assert text != caption.load_prompt("caption-v1")


def test_load_prompt_drops_the_newline_at_the_end(tmp_path):
    (tmp_path / "caption-test.md").write_text("  one\ntwo\n", encoding="utf-8")
    assert caption.load_prompt("caption-test", tmp_path) == "one\ntwo"


def test_prompt_sha256_is_the_hash_of_the_text():
    assert caption.prompt_sha256("abc") == hashlib.sha256(b"abc").hexdigest()


def test_seed_depends_on_the_photo_only():
    seed = caption.seed_for("flickr", "1")
    assert seed == caption.seed_for("flickr", "1")
    assert seed != caption.seed_for("flickr", "2")
    assert seed != caption.seed_for("mapillary", "1")
    assert 0 <= seed < 2**31


def test_no_photo_means_no_call():
    captioner = FakeCaptioner()
    assert caption.caption_photos(captioner, [], SETTINGS) == []
    assert captioner.calls == []


def test_a_caption_that_stops_keeps_the_first_budget():
    captioner = FakeCaptioner()
    (row,) = caption.caption_photos(captioner, [("flickr", "1", _jpeg())], SETTINGS)
    assert captioner.calls == [(2, [caption.seed_for("flickr", "1")])]
    assert row["caption"] == "a photo of 8x6"
    assert row["max_new_tokens"] == 2
    assert row["n_new_tokens"] == 2
    assert row["finish_reason"] == "stop"
    assert row["seed"] == caption.seed_for("flickr", "1")
    assert row["prompt_version"] == "caption-v1"
    assert row["prompt_sha256"] == caption.prompt_sha256("P")
    assert row["model"] == caption.MODEL
    assert row["model_revision"] == caption.MODEL_REVISION
    assert row["code_commit"] == "abc"
    assert (row["temperature"], row["top_p"], row["top_k"]) == (1.0, 0.95, 64)
    assert row["image_budget"] == caption.IMAGE_BUDGET
    assert row["generated_at"].endswith("+00:00")


def test_only_the_cut_captions_are_generated_again_with_twice_the_budget():
    cut = caption.seed_for("flickr", "1")
    captioner = FakeCaptioner(need={cut: 4})
    rows = caption.caption_photos(captioner, [("flickr", "1", _jpeg()), ("flickr", "2", _jpeg())], SETTINGS)
    assert captioner.calls[0][0] == 2
    assert captioner.calls[1] == (4, [cut])
    assert [row["max_new_tokens"] for row in rows] == [4, 2]
    assert {row["finish_reason"] for row in rows} == {"stop"}


def test_a_caption_still_cut_at_the_cap_is_kept_with_its_reason():
    captioner = FakeCaptioner(default=100)
    (row,) = caption.caption_photos(captioner, [("flickr", "1", _jpeg())], SETTINGS)
    assert [budget for budget, _ in captioner.calls] == [2, 4, 8]
    assert row["max_new_tokens"] == 8
    assert row["finish_reason"] == "length"


def test_caption_table_has_one_row_per_photo_with_an_image():
    table = _photo_table(
        [("flickr", "1", "ok", _jpeg()), ("flickr", "2", "ok", None), ("flickr", "3", "http_404", None)]
    )
    out = caption.caption_table(FakeCaptioner(), table, SETTINGS)
    assert out.schema == caption.SCHEMA
    assert out.column("photo_id").to_pylist() == ["1"]


def test_spread_takes_evenly_spaced_paths():
    paths = [f"p{i}" for i in range(10)]
    assert caption.spread(paths, 3) == ["p0", "p3", "p6"]
    assert caption.spread(paths[:2], 3) == paths[:2]


def test_thumbnail_is_a_jpeg_at_most_320_pixels_on_its_longer_side():
    image = Image.open(io.BytesIO(caption.thumbnail(_jpeg((800, 600)))))
    assert image.format == "JPEG"
    assert image.size == (320, 240)


def test_summary_counts_the_finish_reasons_and_the_longest_caption():
    rows = [{"finish_reason": "stop", "n_new_tokens": 5}, {"finish_reason": "length", "n_new_tokens": 9}]
    assert caption.summary("flickr", rows) == (
        "flickr: 2 photos, finish reasons {'stop': 1, 'length': 1}, longest 9 tokens"
    )
    assert caption.summary("kartaview", []).endswith("longest 0 tokens")


def test_run_captions_the_shards_of_its_part_that_have_no_caption_file(tmp_path):
    root = tmp_path / "hub"
    for n in range(4):
        _put(
            root / f"data/flickr/shard-{n:05d}.parquet",
            _photo_table([("flickr", f"{n}-a", "ok", _jpeg()), ("flickr", f"{n}-b", "ok", None)]),
        )
    _put(root / "captions/flickr/shard-00002.parquet", _photo_table([("flickr", "x", "ok", _jpeg())]))
    api = FakeHub(root)
    count = caption.run(api, api, "flickr", FakeCaptioner(), tmp_path / "work", SETTINGS, part=(0, 2))
    assert count == 1
    assert api.uploads == [("captions/flickr/shard-00000.parquet", "captions flickr")]
    written = pq.read_table(root / "captions" / "flickr" / "shard-00000.parquet")
    assert written.column("photo_id").to_pylist() == ["0-a"]


def test_run_starts_no_shard_once_the_budget_is_spent(tmp_path):
    root = tmp_path / "hub"
    _put(root / "data/flickr/shard-00000.parquet", _photo_table([("flickr", "1", "ok", _jpeg())]))
    api = FakeHub(root)
    assert caption.run(api, api, "flickr", FakeCaptioner(), tmp_path / "w", SETTINGS, budget_s=-1) == 0
    assert api.uploads == []


def test_run_commits_at_each_flush_interval_and_at_the_end(tmp_path):
    root = tmp_path / "hub"
    for n in range(2):
        _put(root / f"data/flickr/shard-{n:05d}.parquet", _photo_table([("flickr", str(n), "ok", _jpeg())]))
    api = FakeHub(root)
    commits: list[str] = []
    original = api.create_commit

    def counting(*args, **kwargs):
        commits.append(kwargs["commit_message"])
        return original(*args, **kwargs)

    api.create_commit = counting
    caption.run(api, api, "flickr", FakeCaptioner(), tmp_path / "w1", SETTINGS, flush_s=0)
    assert len(commits) == 2
    commits.clear()
    caption.run(api, api, "flickr", FakeCaptioner(), tmp_path / "w2", SETTINGS)
    assert commits == []


def test_run_with_nothing_to_do_commits_nothing(tmp_path):
    api = FakeHub(tmp_path / "hub")
    assert caption.run(api, api, "flickr", FakeCaptioner(), tmp_path / "w", SETTINGS) == 0
    assert api.uploads == []


def test_pilot_writes_local_captions_and_thumbnails_and_uploads_nothing(tmp_path):
    root = tmp_path / "hub"
    _put(
        root / "data/flickr/shard-00000.parquet",
        _photo_table(
            [
                ("flickr", "1", "ok", _jpeg((40, 30))),
                ("flickr", "2", "ok", _jpeg()),
                ("flickr", "3", "ok", None),
            ]
        ),
    )
    api = FakeHub(root)
    out = tmp_path / "pilot"
    caption.pilot(api, api, FakeCaptioner(), out, SETTINGS, per_source=2, sources=("flickr",))
    rows = pq.read_table(out / "captions-flickr.parquet").to_pylist()
    assert [row["photo_id"] for row in rows] == ["1", "2"]
    assert sorted(p.name for p in (out / "thumbs" / "flickr").iterdir()) == ["00000.jpg", "00001.jpg"]
    assert Image.open(out / "thumbs" / "flickr" / "00000.jpg").size == (40, 30)
    assert api.uploads == []


def test_pilot_keeps_the_photos_of_a_source_with_fewer_than_asked(tmp_path):
    root = tmp_path / "hub"
    _put(root / "data/flickr/shard-00000.parquet", _photo_table([("flickr", "1", "ok", _jpeg())]))
    api = FakeHub(root)
    out = tmp_path / "pilot"
    caption.pilot(api, api, FakeCaptioner(), out, SETTINGS, per_source=5, sources=("flickr", "kartaview"))
    assert pq.read_table(out / "captions-flickr.parquet").num_rows == 1
    assert pq.read_table(out / "captions-kartaview.parquet").num_rows == 0


def test_main_captions_one_source_into_the_work_folder(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    _put(tmp_path / "hub/data/flickr/shard-00000.parquet", _photo_table([("flickr", "1", "ok", _jpeg())]))
    monkeypatch.setattr(caption, "HfApi", lambda token: api)
    monkeypatch.setattr(caption, "HfFileSystem", lambda token: api)
    monkeypatch.setattr(caption, "VllmCaptioner", lambda prompt: FakeCaptioner())
    monkeypatch.setenv("RECOVERY_ROOT", str(tmp_path / "work"))
    caption.main(
        [
            "--source",
            "flickr",
            "--part",
            "0/1",
            "--budget-minutes",
            "5",
            "--code-commit",
            "abc",
            "--prompt-version",
            "caption-v2",
        ]
    )
    assert api.uploads == [("captions/flickr/shard-00000.parquet", "captions flickr")]


def test_main_runs_the_pilot_when_asked(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    _put(tmp_path / "hub/data/flickr/shard-00000.parquet", _photo_table([("flickr", "1", "ok", _jpeg())]))
    monkeypatch.setattr(caption, "HfApi", lambda token: api)
    monkeypatch.setattr(caption, "HfFileSystem", lambda token: api)
    monkeypatch.setattr(caption, "VllmCaptioner", lambda prompt: FakeCaptioner())
    caption.main(
        [
            "--pilot",
            str(tmp_path / "pilot"),
            "--per-source",
            "1",
            "--max-new-tokens",
            "4",
            "--prompt-version",
            "caption-v1",
        ]
    )
    assert pq.read_table(tmp_path / "pilot" / "captions-flickr.parquet").num_rows == 1


def test_main_needs_a_source_or_a_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(caption, "HfApi", lambda token: FakeHub(tmp_path))
    monkeypatch.setattr(caption, "HfFileSystem", lambda token: FakeHub(tmp_path))
    monkeypatch.setattr(caption, "VllmCaptioner", lambda prompt: FakeCaptioner())
    with pytest.raises(SystemExit, match="--source is needed, or --pilot"):
        caption.main(["--prompt-version", "caption-v1"])


def test_the_prompt_version_is_required(monkeypatch):
    with pytest.raises(SystemExit):
        caption.main(["--source", "flickr"])


def test_part_is_k_of_n():
    assert caption._part("1/3") == (1, 3)
    with pytest.raises(argparse.ArgumentTypeError, match="expected K/N"):
        caption._part("3/3")
