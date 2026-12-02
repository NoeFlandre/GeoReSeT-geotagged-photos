import hashlib
import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from PIL import Image

from georeset_photos import caption, embed, shards
from georeset_photos.caption import Completion, Settings
from georeset_photos.g5k.worksite import WorkSite

SETTINGS = Settings(prompt_version="caption-v1", prompt="P", code_commit="abc", max_new_tokens=2, cap=8)
IMAGE_STRUCT = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])


def _decoded(photos):
    """The (platform, photo id, image) photos a caption call takes, from (platform, photo id, bytes)."""
    return [(p, i, embed.decode(data)) for p, i, data in photos]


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
    assert caption.caption_images(captioner, [], SETTINGS) == []
    assert captioner.calls == []


def test_a_caption_that_stops_keeps_the_first_budget():
    captioner = FakeCaptioner()
    (row,) = caption.caption_images(captioner, _decoded([("flickr", "1", _jpeg())]), SETTINGS)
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
    rows = caption.caption_images(
        captioner, _decoded([("flickr", "1", _jpeg()), ("flickr", "2", _jpeg())]), SETTINGS
    )
    assert captioner.calls[0][0] == 2
    assert captioner.calls[1] == (4, [cut])
    assert [row["max_new_tokens"] for row in rows] == [4, 2]
    assert {row["finish_reason"] for row in rows} == {"stop"}


def test_a_caption_still_cut_at_the_cap_is_kept_with_its_reason():
    captioner = FakeCaptioner(default=100)
    (row,) = caption.caption_images(captioner, _decoded([("flickr", "1", _jpeg())]), SETTINGS)
    assert [budget for budget, _ in captioner.calls] == [2, 4, 8]
    assert row["max_new_tokens"] == 8
    assert row["finish_reason"] == "length"


def test_caption_batch_has_one_row_per_photo_with_an_image():
    table = _photo_table(
        [("flickr", "1", "ok", _jpeg()), ("flickr", "2", "ok", None), ("flickr", "3", "http_404", None)]
    )
    out = caption.caption_batch(
        FakeCaptioner(), [("flickr/shard-00000.parquet", caption.prepare(table))], SETTINGS
    )[0]
    assert out.schema == caption.SCHEMA
    assert out.column("photo_id").to_pylist() == ["1"]


@pytest.mark.parametrize(
    ("memory_gb", "seqs"),
    [(40, 256), (44, 256), (80, 512), (94, 512), (140, 768)],
)
def test_tuning_grows_with_the_memory_of_the_gpu(memory_gb, seqs):
    tuning = caption.tuning(memory_gb)
    assert tuning.max_num_seqs == seqs
    assert tuning.photos_per_batch == 2 * seqs
    assert tuning.max_num_batched_tokens >= 8192


def test_the_model_comes_from_its_file():
    assert (caption.MODEL, caption.MODEL_REVISION) == ("google/gemma-4-E4B-it", caption.MODEL_REVISION)
    assert len(caption.MODEL_REVISION) == 40


def test_caption_batch_makes_one_call_for_all_its_shards_and_splits_the_rows_back():
    captioner = FakeCaptioner()
    batch = [
        ("flickr/shard-00000.parquet", caption.prepare(_photo_table([("flickr", "1", "ok", _jpeg())]))),
        ("flickr/shard-00001.parquet", caption.prepare(_photo_table([("flickr", "2", "ok", _jpeg())] * 2))),
    ]
    tables = caption.caption_batch(captioner, batch, SETTINGS)
    assert len(captioner.calls) == 1
    assert [t.num_rows for t in tables] == [1, 2]
    assert tables[1].column("photo_id").to_pylist() == ["2", "2"]


def _hub_with_shards(tmp_path, count, photos=1):
    for n in range(count):
        rows = [("flickr", f"{n}-{k}", "ok", _jpeg()) for k in range(photos)]
        _put(tmp_path / "hub" / f"data/flickr/shard-{n:05d}.parquet", _photo_table(rows))
    return FakeHub(tmp_path / "hub")


def _items(count):
    return [f"flickr/shard-{n:05d}.parquet" for n in range(count)]


def test_work_captions_every_queued_shard_into_the_outbox(tmp_path):
    hub = _hub_with_shards(tmp_path, 3, photos=2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    done = caption.work(site, "7", FakeCaptioner(), hub, SETTINGS, idle_s=0, sleep=lambda s: None)
    assert done == 3
    snap = site.snapshot()
    assert snap["outbox"] == _items(3) and snap["queue"] == [] and snap["claimed"] == {}
    assert snap["stats"] == {"7": 3}
    table = pq.read_table(site.outbox_file(_items(3)[1]))
    assert table.schema == caption.SCHEMA
    assert table.column("photo_id").to_pylist() == ["1-0", "1-1"]


def test_work_takes_shards_until_the_batch_has_its_photos(tmp_path):
    hub = _hub_with_shards(tmp_path, 5, photos=2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(5))
    captioner = FakeCaptioner()
    caption.work(site, "7", captioner, hub, SETTINGS, photos_per_batch=3, idle_s=0, sleep=lambda s: None)
    assert [len(seeds) for _, seeds in captioner.calls] == [4, 4, 2]


def test_a_batch_has_at_most_its_number_of_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(caption, "MAX_SHARDS_PER_BATCH", 2)
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    captioner = FakeCaptioner()
    caption.work(site, "7", captioner, hub, SETTINGS, photos_per_batch=100, idle_s=0, sleep=lambda s: None)
    assert [len(seeds) for _, seeds in captioner.calls] == [2, 1]


def test_work_waits_for_more_shards_before_it_stops(tmp_path):
    hub = _hub_with_shards(tmp_path, 2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(1))
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            site.enqueue(_items(2)[1:])

    done = caption.work(site, "7", FakeCaptioner(), hub, SETTINGS, idle_s=30, poll_s=10, sleep=sleep)
    assert done == 2
    assert sleeps == [10, 10, 10, 10]


def test_work_starts_no_batch_once_the_budget_is_spent(tmp_path):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    assert caption.work(site, "7", FakeCaptioner(), hub, SETTINGS, deadline=0.0, sleep=lambda s: None) == 0
    assert site.snapshot()["queue"] == _items(3)


def test_work_gives_a_prefetched_batch_back_when_the_budget_ends(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    ticks = iter([True, True, False])
    monkeypatch.setattr(shards, "budget_left", lambda deadline: next(ticks, False))
    assert caption.work(site, "7", FakeCaptioner(), hub, SETTINGS, deadline=1.0, sleep=lambda s: None) == 1
    snap = site.snapshot()
    assert len(snap["outbox"]) == 1 and len(snap["queue"]) == 2 and snap["claimed"] == {}


def test_a_shard_that_cannot_be_read_goes_back_to_the_queue(tmp_path, monkeypatch):
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(1))
    monkeypatch.setattr(caption, "READ_RETRY_S", 0)
    with pytest.raises(FileNotFoundError):
        caption.work(site, "7", FakeCaptioner(), FakeHub(tmp_path / "empty"), SETTINGS, sleep=lambda s: None)
    assert site.snapshot()["queue"] == _items(1)


def test_a_read_that_fails_once_is_tried_again(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 1)
    real = caption.hub.read_columns
    calls = []

    def flaky(fs, path, columns):
        calls.append(path)
        if len(calls) == 1:
            raise OSError("reset")
        return real(fs, path, columns)

    monkeypatch.setattr(caption.hub, "read_columns", flaky)
    monkeypatch.setattr(caption, "READ_RETRY_S", 0)
    assert caption.read_shard(hub, "flickr/shard-00000.parquet").num_rows == 1
    assert len(calls) == 2


def test_main_runs_a_worker_and_drops_the_model_weights(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 2)
    work = tmp_path / "work"
    WorkSite(work).enqueue(_items(2))
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_text("w")
    (model / "processor_config.json").write_text("{}")
    made = {}

    def fake_captioner(prompt, model_dir, tuning):
        made.update(prompt=prompt, model_dir=model_dir, tuning=tuning)
        return FakeCaptioner()

    monkeypatch.setattr(caption, "VllmCaptioner", fake_captioner)
    monkeypatch.setattr(caption, "HfFileSystem", lambda token: hub)
    monkeypatch.setattr(caption, "IDLE_S", 0)
    caption.main(
        [
            "--model",
            "gemma",
            "--work-dir",
            str(work),
            "--job",
            "9",
            "--model-dir",
            str(model),
            "--gpu-memory-gb",
            "96",
            "--budget-minutes",
            "30",
            "--code-commit",
            "c0ffee",
        ]
    )
    assert made["tuning"] == caption.tuning(96)
    assert made["prompt"] == caption.load_prompt(caption.PROMPT_VERSION)
    assert sorted(p.name for p in model.iterdir()) == ["processor_config.json"]
    out = pq.read_table(WorkSite(work).outbox_file(_items(2)[0]))
    assert out.column("code_commit").to_pylist() == ["c0ffee"]
    assert out.column("prompt_version").to_pylist() == [caption.PROMPT_VERSION]


def test_work_claims_nothing_ahead_once_the_budget_ends_during_a_batch(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    ticks = iter([True, False])
    monkeypatch.setattr(shards, "budget_left", lambda deadline: next(ticks, False))
    assert caption.work(site, "7", FakeCaptioner(), hub, SETTINGS, deadline=1.0, sleep=lambda s: None) == 1
    assert len(site.snapshot()["queue"]) == 2


def test_generate_completions_sends_one_sampling_setting_per_seed_and_reads_each_output(monkeypatch):
    import sys
    import types

    class SamplingParams:
        def __init__(self, **settings):
            self.settings = settings

    class Output:
        def __init__(self, text, token_ids, finish_reason):
            self.text, self.token_ids, self.finish_reason = text, token_ids, finish_reason

    class Result:
        def __init__(self, *outputs):
            self.outputs = list(outputs)

    class Llm:
        def generate(self, inputs, params, use_tqdm):
            self.seen = (inputs, params, use_tqdm)
            return [Result(Output("a", [1, 2, 3], "stop")), Result(Output("b", [1, 2], "length"))]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    llm = Llm()
    completions = caption.generate_completions(llm, ["in1", "in2"], [7, 8], 64)
    assert completions == [Completion("a", 3, "stop"), Completion("b", 2, "length")]
    inputs, params, use_tqdm = llm.seen
    assert inputs == ["in1", "in2"] and use_tqdm is False
    assert [p.settings["seed"] for p in params] == [7, 8]
    assert all(p.settings["max_tokens"] == 64 and p.settings["top_k"] == caption.TOP_K for p in params)


def test_settings_for_gemma_name_the_gemma_model():
    settings = caption.settings_for("gemma", "caption-v2", "abc")
    assert (settings.model, settings.model_revision) == (caption.MODEL, caption.MODEL_REVISION)


def test_fit_to_budget_caps_a_photo_at_the_visual_tokens_of_its_block_size():
    photo = Image.new("RGB", (1024, 576))
    fitted = caption.fit_to_budget(photo, tokens=280, pixels_per_token=32)
    assert (fitted.size[0] // 32) * (fitted.size[1] // 32) <= 280
    assert abs(fitted.size[0] / fitted.size[1] - 1024 / 576) < 0.1


def test_fit_to_budget_leaves_a_photo_within_budget_as_it_is():
    photo = Image.new("RGB", (256, 256))
    assert caption.fit_to_budget(photo, tokens=280, pixels_per_token=32) is photo


def test_settings_for_lfm_name_the_lfm_model():
    settings = caption.settings_for("lfm", "caption-v2", "abc")
    assert (settings.model, settings.model_revision) == (caption.LFM_MODEL, caption.LFM_REVISION)


def test_both_captioners_are_registered_under_their_model_names():
    assert set(caption.captioner_classes()) == {"gemma", "lfm"}


def test_generate_completions_uses_the_sampling_given_by_the_captioner(monkeypatch):
    import sys
    import types

    class SamplingParams:
        def __init__(self, **settings):
            self.settings = settings

    class Output:
        text, token_ids, finish_reason = "a", [1], "stop"

    class Llm:
        def generate(self, inputs, params, use_tqdm):
            self.params = params
            return [types.SimpleNamespace(outputs=[Output])]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    llm = Llm()
    caption.generate_completions(llm, ["in"], [3], 8, sampling=caption.LFM_SAMPLING)
    assert llm.params[0].settings["temperature"] == 0.1
    assert llm.params[0].settings["repetition_penalty"] == 1.1


def _row_of(model: str) -> dict:
    settings = caption.settings_for(model, "caption-v1", "abc")
    return settings.row("flickr", "1", 7, 8, caption.Completion(text="x", n_tokens=1, finish_reason="stop"))


def test_gemma_rows_record_the_gemma_sampling_they_ran_with():
    row = _row_of("gemma")
    assert (row["temperature"], row["top_p"], row["top_k"]) == (1.0, 0.95, 64)


def test_lfm_rows_record_the_lfm_sampling_they_ran_with():
    row = _row_of("lfm")
    assert (row["temperature"], row["top_p"], row["top_k"]) == (0.1, 1.0, 50)
