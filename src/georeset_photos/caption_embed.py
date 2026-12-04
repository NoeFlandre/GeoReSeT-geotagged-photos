"""Harrier embeddings of the captions, stored as Parquet next to the caption shards.

Model: microsoft/harrier-oss-v1-0.6b (1,024 dimensions, last-token pooling), in bfloat16 on a
GPU when possible (float32 otherwise). The GeoReSeT corpus instruction goes in front of each caption.
Each embedding is L2-normalised and stored as float16. Each caption shard
captions/<model>/<source>/shard-NNNNN.parquet gets caption_embeddings/<model>/<source>/shard-NNNNN.parquet,
with one row per caption: platform, photo_id, embedding. A shard that already has its embedding
file is skipped, so the job resumes from the Hub.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos caption-embed --source mapillary
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos import caption, hub, layout, shards
from georeset_photos.config import work_root
from georeset_photos.embed import normalise
from georeset_photos.g5k.worksite import WorkSite
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.schema import ALL_SOURCES

MODEL = "microsoft/harrier-oss-v1-0.6b"
INSTRUCTION = "Instruct: Identify the land use or land cover described\nQuery: "
DIM = 1024
BATCH = 32
MAX_TOKENS = 4096  # a caption is at most 4,096 tokens, the caption budget
COMMIT_BYTES = 200_000_000
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float16(), DIM)),
    ],
    metadata={b"model": MODEL.encode(), b"normalised": b"true", b"instruction": INSTRUCTION.encode()},
)


class Encoder(Protocol):
    """Maps a list of texts to one row of DIM features per text."""

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One unit-length embedding per text, as rows of an array."""


class HarrierEncoder:  # pragma: no cover
    """Harrier with transformers: left-padded batches, last-token pooling, bfloat16 on a GPU when possible."""

    def __init__(self, name: str = MODEL) -> None:
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # ty: ignore[import-not-found]

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=dtype).eval()
        self.device = "cuda" if cuda else "cpu"
        self.model.to(self.device)

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One unit-length embedding per text, as rows of an array."""
        out = []
        for start in range(0, len(texts), BATCH):
            batch = self.tokenizer(
                texts[start : start + BATCH],
                max_length=MAX_TOKENS,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            out.append(hidden[:, -1].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), dtype=np.float32)


def instructed(captions: Sequence[str]) -> list[str]:
    """Each caption with the corpus instruction in front of it."""
    return [INSTRUCTION + caption for caption in captions]


def embedding_table(platforms: list[str], photo_ids: list[str], vectors: np.ndarray) -> pa.Table:
    """One row per caption: platform, photo_id and its vector stored as float16."""
    flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())
    return pa.Table.from_arrays(
        [
            pa.array(platforms, pa.string()),
            pa.array(photo_ids, pa.string()),
            pa.FixedSizeListArray.from_arrays(flat, DIM),
        ],
        schema=SCHEMA,
    )


def embed_table(captions: pa.Table, encoder: Encoder) -> pa.Table:
    """The embedding rows of a caption shard (platform, photo_id, caption)."""
    platforms = captions.column("platform").to_pylist()
    photo_ids = captions.column("photo_id").to_pylist()
    if not platforms:
        return embedding_table([], [], np.zeros((0, DIM), dtype=np.float32))
    texts = captions.column("caption").to_pylist()
    vectors = normalise(np.asarray(encoder(instructed(texts)), dtype=np.float32))
    return embedding_table(platforms, photo_ids, vectors)


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    encoder: Encoder,
    work: Path,
    *,
    model: str = layout.GEMMA,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
) -> int:
    """Embed every caption shard of `source` in `part` with no embedding file yet. Returns the shards done.

    No new shard starts once `budget_s` seconds have passed (None: no limit).
    """

    def build(paths: list[str]) -> list[pa.Table]:
        return [
            embed_table(hub.read_columns(fs, p, ["platform", "photo_id", "caption"]), encoder) for p in paths
        ]

    return shards.run_shards(
        api,
        source,
        build=build,
        listing=f"captions/{model}/{source}/",
        out_folder=f"caption_embeddings/{model}",
        work=work,
        label=f"caption embeddings {source}",
        verb="embedded",
        commit_bytes=COMMIT_BYTES,
        part=part,
        budget_s=budget_s,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m georeset_photos caption-embed", description=__doc__)
    parser.add_argument("--source", required=True, choices=ALL_SOURCES)
    parser.add_argument("--model", default=layout.GEMMA, choices=layout.CAPTION_MODELS)
    shards.add_options(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: embed the caption shards that have no embedding yet."""
    args = _parser().parse_args(argv)
    api, fs = hub.connect()
    budget_s = None if args.budget_minutes is None else args.budget_minutes * 60
    done = run(
        api,
        fs,
        args.source,
        HarrierEncoder(),
        work_root(),
        model=args.model,
        part=args.part,
        budget_s=budget_s,
    )
    print(f"{args.source}: {done} caption shards embedded", flush=True)


def work_queue(
    site: WorkSite,
    job: str,
    encoder: Encoder,
    fs: HubFs,
    *,
    model: str = layout.GEMMA,
    deadline: float | None = None,
    idle_s: float = caption.IDLE_S,
    poll_s: float = caption.POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Embed the caption shards claimed from a site's queue, as the caption workers do with photo shards.

    Each shard is read from captions/<model>/ on the Hub and its embeddings are written to the site's outbox;
    the dispatcher publishes them. Stops when the deadline passes or the queue stays empty for idle_s.
    """
    done, idle = 0, 0.0
    while deadline is None or time.monotonic() < deadline:
        item = site.claim(job)
        if item is None:
            if idle >= idle_s:
                break
            sleep(poll_s)
            idle += poll_s
            continue
        idle = 0.0
        table = embed_table(
            hub.read_columns(fs, f"captions/{model}/{item}", ["platform", "photo_id", "caption"]), encoder
        )
        site.complete(job, item, lambda path, table=table: pq.write_table(table, path, compression="zstd"))
        done += 1
    return done


def queue_main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """A caption-embedding worker: embeds the caption shards of its site queue until the budget ends."""
    import sys

    from huggingface_hub import HfFileSystem

    from georeset_photos.config import hf_token

    parser = argparse.ArgumentParser(
        prog="python -m georeset_photos caption-embed-queue", description=__doc__
    )
    parser.add_argument("--work-dir", type=Path, required=True, help="the work folder of the site")
    parser.add_argument("--job", required=True, help="the OAR job id of this worker")
    parser.add_argument("--model", required=True, choices=layout.CAPTION_MODELS, help="the captions to embed")
    parser.add_argument("--model-dir", type=Path, required=True, help="local copy of the embedding model")
    parser.add_argument("--budget-minutes", type=float, required=True, help="claim no shard after this")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    fs = HfFileSystem(token=hf_token())
    deadline = time.monotonic() + args.budget_minutes * 60
    done = work_queue(
        WorkSite(args.work_dir),
        args.job,
        HarrierEncoder(str(args.model_dir)),
        fs,
        model=args.model,
        deadline=deadline,
    )
    print(f"{done} caption shards embedded", flush=True)


if __name__ == "__main__":
    main()
