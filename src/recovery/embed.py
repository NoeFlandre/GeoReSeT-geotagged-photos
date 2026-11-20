"""SigLIP2 image embeddings of the recovered photos, stored as Parquet next to the photo shards.

Model: google/siglip2-base-patch16-224 (768 dimensions), run in bfloat16 on the GPU when there is one
(CPU otherwise), L2-normalised.
Each photo shard data/<source>/shard-NNNNN.parquet gets an embedding shard
embeddings/<source>/shard-NNNNN.parquet, with one row per photo that has an image:
platform, photo_id, embedding. A shard that already has its embedding file is skipped,
so the job resumes from the Hub. Several jobs can share a source: --part K/N takes the shards
whose number is K modulo N, and --budget-minutes stops before starting a shard once the budget is spent,
so a short job flushes its commit before its walltime.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery embed --source mapillary
"""

from __future__ import annotations

import argparse
import io
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image, ImageFile, UnidentifiedImageError

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs
from recovery.schema import EXTRA_SOURCES, LANDSCAPE, SOURCES

MODEL = "google/siglip2-base-patch16-224"
DIM = 768
BATCH = 32
DECODE_WORKERS = 4
EMBED_COMMIT_BYTES = 50_000_000
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), DIM)),
    ],
    metadata={b"model": MODEL.encode(), b"normalised": b"true"},
)


class Encoder(Protocol):
    """Maps a list of RGB images to one row of DIM features per image."""

    def __call__(self, images: list[Image.Image]) -> np.ndarray: ...


class SiglipEncoder:  # pragma: no cover
    """SigLIP2 image encoder in bfloat16, on the first CUDA device when there is one, else on CPU."""

    def __init__(self, name: str = MODEL) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(name)
        self._model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).eval().to(self._device)

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        pixels = self._processor(images=images, return_tensors="pt")["pixel_values"]
        with self._torch.inference_mode():
            features = self._model.get_image_features(
                pixel_values=pixels.to(self._device, self._torch.bfloat16)
            )
        return features.pooler_output.float().cpu().numpy()


def _decode_truncated_photos() -> None:
    """Some photos on the Hub are cut short: decode what there is, instead of failing a whole worker batch."""
    setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)  # noqa: B010 -- PIL reads this flag on each load


_decode_truncated_photos()


def decode(image: bytes) -> Image.Image:
    """The photo as an RGB image."""
    return Image.open(io.BytesIO(image)).convert("RGB")


def normalise(features: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length (a zero row stays zero)."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-12, None)


def is_image(image: bytes) -> bool:
    """Whether PIL identifies the bytes as an image: only the header is read, so a cut-short photo counts."""
    try:
        Image.open(io.BytesIO(image)).close()
    except UnidentifiedImageError:
        return False
    return True


def ok_photos(table: pa.Table) -> list[tuple[str, str, bytes]]:
    """(platform, photo_id, image bytes) of the photos of a shard that have an image and are images."""
    images = table["image"].to_pylist()
    return [
        (p, i, image["bytes"])
        for p, i, s, image in zip(
            table["platform"].to_pylist(),
            table["photo_id"].to_pylist(),
            table["status"].to_pylist(),
            images,
            strict=True,
        )
        if s == "ok" and image is not None and is_image(image["bytes"])
    ]


def encode_photos(encoder: Encoder, photos: list[tuple[str, str, bytes]]) -> np.ndarray:
    """Unit-length features of the photos, computed BATCH images at a time. Shape (len(photos), DIM).

    The images of a batch are decoded in parallel threads; the features are the same as decoding one by one.
    """
    if not photos:
        return np.zeros((0, DIM), dtype=np.float32)
    batches = []
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(photos), BATCH):
            images = list(pool.map(decode, [data for _, _, data in photos[start : start + BATCH]]))
            batches.append(normalise(encoder(images).astype(np.float32)))
    return np.concatenate(batches)


def embed_table(encoder: Encoder, table: pa.Table) -> pa.Table:
    """The embedding table of one photo shard, with one row per photo that has an image."""
    photos = ok_photos(table)
    vectors = encode_photos(encoder, photos)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
    columns = {
        "platform": [p for p, _, _ in photos],
        "photo_id": [i for _, i, _ in photos],
        "embedding": embedding,
    }
    return pa.table(columns, schema=SCHEMA)


def in_part(name: str, part: tuple[int, int]) -> bool:
    """Whether the shard `name` belongs to part K of N: its number modulo N is K."""
    index, parts = part
    return int(Path(name).stem.rsplit("-", 1)[1]) % parts == index


def todo(paths: list[str], done: set[str], part: tuple[int, int]) -> list[str]:
    """The shard paths of `part` that have no embedding file yet, in order."""
    return [p for p in paths if Path(p).name not in done and in_part(Path(p).name, part)]


def done_names(api: HubApi, source: str) -> set[str]:
    """File names of the embedding shards already on the Hub for a source."""
    return {Path(p).name for p in hub.list_files(api, f"embeddings/{source}/")}


def budget_left(deadline: float | None) -> bool:
    """Whether a new shard may start: always when there is no deadline."""
    return deadline is None or time.monotonic() < deadline


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    encoder: Encoder,
    work: Path,
    *,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
    reverse: bool = False,
) -> int:
    """Embed every photo shard of `source` in `part` that has no embedding file yet.

    Shards are taken in order, or from the last one back when `reverse` is set, so two jobs on one part
    meet in the middle. No new shard starts once `budget_s` seconds have passed (None: no limit).
    Returns the shards embedded.
    """
    deadline = None if budget_s is None else time.monotonic() + budget_s
    done = done_names(api, source)
    buffer = CommitBuffer(api, f"embeddings {source}", limit=EMBED_COMMIT_BYTES)
    count = 0
    pending = todo(hub.list_shards(api, source), done, part)
    for path in reversed(pending) if reverse else pending:
        if not budget_left(deadline):
            break
        name = Path(path).name
        table = hub.read_columns(fs, path, ["platform", "photo_id", "status", "image"])
        local = work / "embeddings" / source / name
        local.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(embed_table(encoder, table), local, compression="zstd")
        buffer.add(local, f"embeddings/{source}/{name}")
        count += 1
        print(f"{source} {name}: embedded ({count} in this job)", flush=True)
    buffer.flush()
    return count


def _part(text: str) -> tuple[int, int]:
    """'K/N' as (K, N), with 0 <= K < N."""
    index, _, parts = text.partition("/")
    if not (parts.isdigit() and index.isdigit() and int(index) < int(parts) and int(parts) > 0):
        raise argparse.ArgumentTypeError(f"expected K/N with 0 <= K < N, got {text!r}")
    return int(index), int(parts)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recovery embed",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source", required=True, choices=[s for s in (*SOURCES, *EXTRA_SOURCES) if s != LANDSCAPE]
    )
    parser.add_argument(
        "--part", type=_part, default=(0, 1), help="K/N: only the shards whose number is K mod N"
    )
    parser.add_argument(
        "--budget-minutes", type=float, default=None, help="start no shard after this many minutes"
    )
    parser.add_argument("--reverse", action="store_true", help="take the shards from the last one back")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    token = hf_token()
    budget_s = None if args.budget_minutes is None else args.budget_minutes * 60
    embedded = run(
        HfApi(token=token),
        HfFileSystem(token=token),
        args.source,
        SiglipEncoder(),
        work_root(),
        part=args.part,
        budget_s=budget_s,
        reverse=args.reverse,
    )
    print(f"{args.source}: {embedded} shards embedded", flush=True)


if __name__ == "__main__":
    main()
