"""One paragraph per stored photo, written by Gemma 4 E4B served by vLLM, as Parquet on the Hub.

Model: google/gemma-4-E4B-it at MODEL_REVISION, bfloat16, thinking off, IMAGE_BUDGET visual tokens per photo.
Sampling: the model card's standard configuration (temperature 1.0, top_p 0.95, top_k 64), with a seed that
depends on the photo only (its platform and photo_id), so a photo gets the same seed in every run.
The prompt is prompts/<version>.md, the version given by --prompt-version. Every row records the prompt
version and its SHA-256, the model
revision, the code commit, the sampling settings, the seed and the token counts.
A caption cut at its token budget is generated again with twice the budget, up to MAX_NEW_TOKENS_CAP;
`finish_reason` says whether the last try stopped on its own ("stop") or was cut ("length").

Each photo shard data/<source>/shard-NNNNN.parquet gets a caption shard captions/<source>/shard-NNNNN.parquet,
with one row per photo that has an image. A shard that already has its caption file is skipped, so the job
resumes from the Hub. --part K/N and --budget-minutes work as in `embed`: no new shard starts once the budget
is spent.

Run (GPU job, see scripts/g5k/caption_job.sh):
  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery caption --source mapillary --part 0/4 --budget-minutes 40
Pilot (local Parquet and thumbnails, nothing uploaded):
  python -m recovery caption --pilot DIR --per-source 400 --max-new-tokens 1024
"""

from __future__ import annotations

import argparse
import hashlib
import io
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

from recovery import embed, hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs
from recovery.schema import SOURCES

MODEL = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
PROMPT_VERSIONS = ("caption-v1", "caption-v2")
PROMPT_DIR = Path(__file__).parent / "prompts"
TEMPERATURE = 1.0
TOP_P = 0.95
TOP_K = 64
IMAGE_BUDGET = 280
MAX_NEW_TOKENS = 1024
MAX_NEW_TOKENS_CAP = 4096
MAX_MODEL_LEN = 8192
FLUSH_SECONDS = 10 * 60  # captions reach the dataset at least every 10 minutes while a job runs
PILOT_SHARDS = 3
THUMB_SIDE = 320
IMAGE_COLUMNS = ["platform", "photo_id", "status", "image"]
Row = dict[str, Any]

SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("caption", pa.string()),
        pa.field("prompt_version", pa.string()),
        pa.field("prompt_sha256", pa.string()),
        pa.field("model", pa.string()),
        pa.field("model_revision", pa.string()),
        pa.field("code_commit", pa.string()),
        pa.field("temperature", pa.float64()),
        pa.field("top_p", pa.float64()),
        pa.field("top_k", pa.int32()),
        pa.field("image_budget", pa.int32()),
        pa.field("seed", pa.int64()),
        pa.field("max_new_tokens", pa.int32()),
        pa.field("n_new_tokens", pa.int32()),
        pa.field("finish_reason", pa.string()),
        pa.field("generated_at", pa.string()),
    ]
)


@dataclass(frozen=True)
class Completion:
    """One generated caption: its text, its number of tokens, and why it stopped ("stop" or "length")."""

    text: str
    n_tokens: int
    finish_reason: str


class Captioner(Protocol):
    """Maps photos and their seeds to one completion each, with at most `max_new_tokens` new tokens."""

    def __call__(
        self, images: list[Image.Image], seeds: list[int], max_new_tokens: int
    ) -> list[Completion]: ...


@dataclass(frozen=True)
class Settings:
    """What a run uses and records: the prompt version and text, the code commit, and the token budgets."""

    prompt_version: str
    prompt: str
    code_commit: str
    max_new_tokens: int = MAX_NEW_TOKENS
    cap: int = MAX_NEW_TOKENS_CAP

    def row(self, platform: str, photo_id: str, seed: int, budget: int, done: Completion) -> Row:
        return {
            "platform": platform,
            "photo_id": photo_id,
            "caption": done.text.strip(),
            "prompt_version": self.prompt_version,
            "prompt_sha256": prompt_sha256(self.prompt),
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "code_commit": self.code_commit,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "image_budget": IMAGE_BUDGET,
            "seed": seed,
            "max_new_tokens": budget,
            "n_new_tokens": done.n_tokens,
            "finish_reason": done.finish_reason,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def load_prompt(version: str, directory: Path = PROMPT_DIR) -> str:
    """The prompt text of a version: its file, without the newline at its end."""
    return (directory / f"{version}.md").read_text(encoding="utf-8").strip()


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def seed_for(platform: str, photo_id: str) -> int:
    """A 31-bit seed that depends on the photo only."""
    digest = hashlib.sha256(f"{platform}\x1f{photo_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def _take(items: Sequence[Any], indexes: list[int]) -> list[Any]:
    return [items[k] for k in indexes]


def _cut(results: dict[int, tuple[int, Completion]], indexes: list[int]) -> list[int]:
    """The photos of `indexes` whose caption was cut at its token budget."""
    return [k for k in indexes if results[k][1].finish_reason == "length"]


def _generate_with_retries(
    captioner: Captioner, images: list[Image.Image], seeds: list[int], settings: Settings
) -> dict[int, tuple[int, Completion]]:
    """Per photo index: the budget of the try that gave its caption, and the caption.

    Only the captions cut at their budget are generated again, with twice the budget, until they stop
    or the budget reaches `settings.cap`.
    """
    results: dict[int, tuple[int, Completion]] = {}
    budget = settings.max_new_tokens
    pending = list(range(len(images)))
    while True:
        done = captioner(_take(images, pending), _take(seeds, pending), budget)
        results.update((k, (budget, completion)) for k, completion in zip(pending, done, strict=True))
        pending = _cut(results, pending)
        if not pending or budget >= settings.cap:
            return results
        budget = min(settings.cap, 2 * budget)


def caption_photos(
    captioner: Captioner, photos: list[tuple[str, str, bytes]], settings: Settings
) -> list[Row]:
    """The caption rows of (platform, photo_id, image bytes) photos, in the same order."""
    if not photos:
        return []
    images = [embed.decode(data) for _, _, data in photos]
    seeds = [seed_for(platform, photo_id) for platform, photo_id, _ in photos]
    results = _generate_with_retries(captioner, images, seeds, settings)
    return [
        settings.row(platform, photo_id, seeds[k], *results[k])
        for k, (platform, photo_id, _) in enumerate(photos)
    ]


def caption_table(captioner: Captioner, table: pa.Table, settings: Settings) -> pa.Table:
    """The caption table of one photo shard, with one row per photo that has an image."""
    return pa.Table.from_pylist(caption_photos(captioner, embed.ok_photos(table), settings), schema=SCHEMA)


def _deadline(budget_s: float | None) -> float | None:
    return None if budget_s is None else time.monotonic() + budget_s


def _caption_shard(
    captioner: Captioner, fs: HubFs, source: str, path: str, work: Path, settings: Settings
) -> Path:
    """Writes the caption shard of one photo shard into the work folder, and returns its local path."""
    local = work / "captions" / source / Path(path).name
    local.parent.mkdir(parents=True, exist_ok=True)
    table = hub.read_columns(fs, path, IMAGE_COLUMNS)
    pq.write_table(caption_table(captioner, table, settings), local, compression="zstd")
    return local


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    captioner: Captioner,
    work: Path,
    settings: Settings,
    *,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
    flush_s: float = FLUSH_SECONDS,
) -> int:
    """Caption every photo shard of `source` in `part` that has no caption file yet.

    No new shard starts once `budget_s` seconds have passed (None: no limit). Captions are committed to the
    Hub at least every `flush_s` seconds and at the end. Returns the shards captioned.
    """
    deadline = _deadline(budget_s)
    done = {Path(p).name for p in hub.list_files(api, f"captions/{source}/")}
    buffer = CommitBuffer(api, f"captions {source}")
    count, flushed = 0, time.monotonic()
    for path in embed.todo(hub.list_shards(api, source), done, part):
        if not embed.budget_left(deadline):
            break
        buffer.add(
            _caption_shard(captioner, fs, source, path, work, settings),
            f"captions/{source}/{Path(path).name}",
        )
        count += 1
        print(f"{source} {Path(path).name}: captioned ({count} in this job)", flush=True)
        if time.monotonic() - flushed >= flush_s:
            buffer.flush()
            flushed = time.monotonic()
    buffer.flush()
    return count


def spread(paths: list[str], count: int) -> list[str]:
    """`count` of the paths, evenly spread over the list (all of them when there are no more than `count`)."""
    if len(paths) <= count:
        return paths
    step = len(paths) / count
    return [paths[int(i * step)] for i in range(count)]


def thumbnail(data: bytes) -> bytes:
    """A JPEG of the photo, at most THUMB_SIDE pixels on its longer side, for the review sheet."""
    image = embed.decode(data)
    image.thumbnail((THUMB_SIDE, THUMB_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def summary(source: str, rows: list[Row]) -> str:
    stops = Counter(row["finish_reason"] for row in rows)
    longest = max((row["n_new_tokens"] for row in rows), default=0)
    return f"{source}: {len(rows)} photos, finish reasons {dict(stops)}, longest {longest} tokens"


def _pilot_photos(
    api: HubApi, fs: HubFs, captioner: Captioner, source: str, settings: Settings, per_source: int
) -> tuple[list[Row], list[bytes]]:
    """The caption rows and the thumbnails of the first `per_source` photos of evenly spread shards."""
    rows: list[Row] = []
    thumbs: list[bytes] = []
    for path in spread(hub.list_shards(api, source), PILOT_SHARDS):
        table = hub.read_columns(fs, path, IMAGE_COLUMNS)
        photos = embed.ok_photos(table)[: per_source - len(rows)]
        rows += caption_photos(captioner, photos, settings)
        thumbs += [thumbnail(data) for _, _, data in photos]
        if len(rows) >= per_source:
            break
    return rows, thumbs


def _write_thumbs(folder: Path, thumbs: list[bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for k, data in enumerate(thumbs):
        (folder / f"{k:05d}.jpg").write_bytes(data)


def pilot(
    api: HubApi,
    fs: HubFs,
    captioner: Captioner,
    out: Path,
    settings: Settings,
    *,
    per_source: int,
    sources: Sequence[str] = SOURCES,
) -> None:
    """Caption the first `per_source` photos of evenly spread shards of each source, into `out`.

    Uploads nothing. Writes captions-<source>.parquet, and thumbs/<source>/NNNNN.jpg for the rows in order.
    """
    out.mkdir(parents=True, exist_ok=True)
    for source in sources:
        rows, thumbs = _pilot_photos(api, fs, captioner, source, settings, per_source)
        _write_thumbs(out / "thumbs" / source, thumbs)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out / f"captions-{source}.parquet")
        print(summary(source, rows), flush=True)


class VllmCaptioner:  # pragma: no cover
    """Gemma 4 E4B served by vLLM on the GPU of the job: bfloat16, thinking off, the prompt after the photo.

    Needs the caption-env project (vllm, transformers). The model files must be in the Hugging Face cache
    already (scripts/g5k/caption_job.sh prepare), so loading never reaches the network.
    """

    def __init__(self, prompt: str) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor
        from vllm import LLM  # ty: ignore[import-not-found]

        path = snapshot_download(MODEL, revision=MODEL_REVISION, local_files_only=True)
        self._processor = AutoProcessor.from_pretrained(path)
        self._llm = LLM(
            model=path,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            limit_mm_per_prompt={"image": 1},
            gpu_memory_utilization=0.9,
            seed=0,
        )
        text = self._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Encoded once, without a second BOS token; vLLM expands the image placeholder for each photo.
        self._ids = self._processor.tokenizer.encode(text, add_special_tokens=False)

    def __call__(self, images: list[Image.Image], seeds: list[int], max_new_tokens: int) -> list[Completion]:
        from vllm import SamplingParams  # ty: ignore[import-not-found]

        inputs = [
            {
                "prompt_token_ids": self._ids,
                "multi_modal_data": {"image": image},
                "mm_processor_kwargs": {"max_soft_tokens": IMAGE_BUDGET},
            }
            for image in images
        ]
        params = [
            SamplingParams(
                temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=max_new_tokens, seed=seed
            )
            for seed in seeds
        ]
        outputs = self._llm.generate(inputs, params, use_tqdm=False)
        return [
            Completion(
                result.outputs[0].text,
                len(result.outputs[0].token_ids),
                result.outputs[0].finish_reason or "",
            )
            for result in outputs
        ]


def _part(text: str) -> tuple[int, int]:
    """'K/N' as (K, N), with 0 <= K < N."""
    index, _, parts = text.partition("/")
    if not (parts.isdigit() and index.isdigit() and int(index) < int(parts) and int(parts) > 0):
        raise argparse.ArgumentTypeError(f"expected K/N with 0 <= K < N, got {text!r}")
    return int(index), int(parts)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recovery caption",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", choices=SOURCES, help="the source to caption (not needed for a pilot)")
    parser.add_argument(
        "--part", type=_part, default=(0, 1), help="K/N: only the shards whose number is K mod N"
    )
    parser.add_argument(
        "--budget-minutes", type=float, default=None, help="start no shard after this many minutes"
    )
    parser.add_argument("--pilot", type=Path, default=None, help="folder for a pilot: local files only")
    parser.add_argument("--per-source", type=int, default=400, help="pilot: photos per source")
    parser.add_argument(
        "--prompt-version",
        required=True,
        choices=PROMPT_VERSIONS,
        help="the prompt file prompts/<version>.md",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="token budget of the first try"
    )
    parser.add_argument("--code-commit", default="unknown", help="commit of the code, recorded per row")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    settings = Settings(
        args.prompt_version, load_prompt(args.prompt_version), args.code_commit, args.max_new_tokens
    )
    captioner = VllmCaptioner(settings.prompt)
    if args.pilot is not None:
        pilot(api, fs, captioner, args.pilot, settings, per_source=args.per_source)
        return
    if args.source is None:
        raise SystemExit("caption: --source is needed, or --pilot")
    budget_s = None if args.budget_minutes is None else args.budget_minutes * 60
    captioned = run(api, fs, args.source, captioner, work_root(), settings, part=args.part, budget_s=budget_s)
    print(f"{args.source}: {captioned} shards captioned", flush=True)


if __name__ == "__main__":
    main()
