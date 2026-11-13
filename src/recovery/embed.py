"""SigLIP2 image embeddings of the recovered photos, stored as Parquet next to the photo shards.

Model: google/siglip2-base-patch16-224 (768 dimensions), run on CPU in bfloat16, L2-normalised.
Each photo shard data/<source>/shard-NNNNN.parquet gets an embedding shard
embeddings/<source>/shard-NNNNN.parquet, with one row per photo that has an image:
platform, photo_id, embedding. A shard that already has its embedding file is skipped,
so the job resumes from the Hub.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.embed --source mapillary
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs
from recovery.schema import LANDSCAPE, SOURCES

MODEL = "google/siglip2-base-patch16-224"
DIM = 768
BATCH = 32
DECODE_WORKERS = 4  # threads that decode the images of a batch
EMBED_COMMIT_BYTES = 50_000_000  # about 30 shards: at most ~30 minutes of work is lost on a crash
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


class SiglipEncoder:  # pragma: no cover - loads the 92M-parameter model; the embedding run exercises it
    """SigLIP2 image encoder on CPU in bfloat16."""

    def __init__(self, name: str = MODEL) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(name)
        self._model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).eval()

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        pixels = self._processor(images=images, return_tensors="pt")["pixel_values"]
        with self._torch.inference_mode():
            features = self._model.get_image_features(pixel_values=pixels.to(self._torch.bfloat16))
        return features.pooler_output.float().numpy()


def decode(image: bytes) -> Image.Image:
    """The photo as an RGB image."""
    return Image.open(io.BytesIO(image)).convert("RGB")


def normalise(features: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length (a zero row stays zero)."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-12, None)


def ok_photos(table: pa.Table) -> list[tuple[str, str, bytes]]:
    """(platform, photo_id, image bytes) of the photos of a shard that have an image."""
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
        if s == "ok" and image is not None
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


def run(api: HubApi, fs: HubFs, source: str, encoder: Encoder, work: Path) -> int:
    """Embed every photo shard of `source` that has no embedding file yet. Returns the shards embedded."""
    done = {Path(p).name for p in hub.list_files(api, f"embeddings/{source}/")}
    buffer = CommitBuffer(api, f"embeddings {source}", limit=EMBED_COMMIT_BYTES)
    count = 0
    for path in hub.list_shards(api, source):
        name = Path(path).name
        if name in done:
            continue
        table = hub.read_columns(fs, path, ["platform", "photo_id", "status", "image"])
        local = work / "embeddings" / source / name
        local.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(embed_table(encoder, table), local, compression="zstd")
        buffer.add(local, f"embeddings/{source}/{name}")
        count += 1
    buffer.flush()
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=[s for s in SOURCES if s != LANDSCAPE])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    source = _parser().parse_args(argv).source
    token = hf_token()
    embedded = run(HfApi(token=token), HfFileSystem(token=token), source, SiglipEncoder(), work_root())
    print(f"{source}: {embedded} shards embedded", flush=True)


if __name__ == "__main__":
    main()
