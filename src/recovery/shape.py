"""Shape check of the 360° search: a 2:1 image whose two edges join up. Check 2.

An equirectangular panorama is twice as wide as it is high, and it wraps around: its left edge and its right
edge show the same place. For each stored image at least MIN_WIDTH wide and within RATIO_TOLERANCE of 2:1, the
score is the difference between the two edge columns, divided by the difference between columns half a turn
apart. A wrapping panorama scores low: its edges match while its far side differs. A plain photo or noise
scores about 1. Photos scoring at most EDGE_MAX are flagged, and their rows go to the viewer config shape360.
EDGE_MAX is a first guess, not yet checked against labelled photos: review the subset before trusting it.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.shape
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

from recovery import scan
from recovery.config import hf_token, work_root
from recovery.schema import FEATURES

FLAGS_PATH = "flags/shape360.parquet"
MIN_WIDTH = 400  # most sources serve 500 px images: a 500 px panorama is still worth flagging
RATIO_TOLERANCE = 0.02  # width / height must be within 2 +- this
EDGE_MAX = 0.5  # highest score flagged: a first guess, see the module doc
SCORE_WIDTH = 1024  # candidates are scored at this width
FLAGS_SCHEMA = pl.Schema(
    {
        "platform": pl.String,
        "photo_id": pl.String,
        "shard": pl.String,
        "width": pl.Int32,
        "height": pl.Int32,
        "candidate": pl.Boolean,
        "score": pl.Float64,
    }
)


def dimensions(image: bytes) -> tuple[int, int] | None:
    """Width and height from the image header, or None when the bytes are not a readable image."""
    try:
        return Image.open(io.BytesIO(image)).size
    except (OSError, ValueError):
        return None


def is_candidate(width: int, height: int) -> bool:
    """Wide enough, and twice as wide as high (within RATIO_TOLERANCE)."""
    return width >= MIN_WIDTH and abs(width / height - 2) <= RATIO_TOLERANCE


def wrap_score(image: bytes) -> float | None:
    """Edge-to-far-side difference of a 2:1 image (see the module doc). Low for a wrapping panorama.

    None when the pixels cannot be decoded: such a photo is not flagged.
    """
    try:
        picture = Image.open(io.BytesIO(image)).convert("RGB")
    except (OSError, ValueError):
        return None
    picture = picture.resize((SCORE_WIDTH, SCORE_WIDTH // 2), Image.Resampling.BILINEAR)
    pixels = np.asarray(picture, dtype=np.float32)
    edge = np.abs(pixels[:, 0] - pixels[:, -1]).mean()
    far = np.abs(pixels - np.roll(pixels, SCORE_WIDTH // 2, axis=1)).mean()
    return float(edge / max(far, 1e-6))


def _subset(
    table: pa.Table, chosen: list[int], widths: list[int], heights: list[int], scores: list[float]
) -> pa.Table:
    """The chosen rows with their width, height and score as columns, for the viewer."""
    subset = table.take(pa.array(chosen))
    subset = subset.append_column("width", pa.array(widths, pa.int32()))
    subset = subset.append_column("height", pa.array(heights, pa.int32()))
    subset = subset.append_column("score", pa.array(scores, pa.float64()))
    features = {
        **FEATURES,
        "width": {"dtype": "int32", "_type": "Value"},
        "height": {"dtype": "int32", "_type": "Value"},
        "score": {"dtype": "float64", "_type": "Value"},
    }
    return subset.replace_schema_metadata(
        {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    )


def _bytes_of(image: dict[str, Any] | None) -> bytes | None:
    return None if image is None else image["bytes"]


def _size_of(data: bytes | None) -> tuple[int, int] | None:
    return None if data is None else dimensions(data)


def _candidate(size: tuple[int, int] | None) -> bool:
    return size is not None and is_candidate(*size)


def _score_of(data: bytes | None, candidate: bool) -> float | None:
    """The wrap score of a candidate photo; None for anything else."""
    return wrap_score(data) if data is not None and candidate else None


def _dims(size: tuple[int, int] | None) -> tuple[int, int]:
    """Width and height of a readable image; (0, 0) when there is none."""
    return (0, 0) if size is None else size


def _flagged(size: tuple[int, int] | None, score: float | None) -> bool:
    return size is not None and score is not None and score <= EDGE_MAX


def _measure(table: pa.Table) -> tuple[list[tuple[int, int] | None], list[bool], list[float | None]]:
    """Size, candidate flag and wrap score of each row's image (None where there is no readable image)."""
    images = [_bytes_of(image) for image in table["image"].to_pylist()]
    sizes = [_size_of(data) for data in images]
    candidates = [_candidate(size) for size in sizes]
    scores = [_score_of(data, candidate) for data, candidate in zip(images, candidates, strict=True)]
    return sizes, candidates, scores


def _flag_rows(
    table: pa.Table,
    shard: str,
    sizes: list[tuple[int, int] | None],
    candidates: list[bool],
    scores: list[float | None],
) -> pl.DataFrame:
    """One row per photo with a readable image."""
    rows = [
        (platform, photo_id, shard, *size, candidate, score)
        for platform, photo_id, size, candidate, score in zip(
            table["platform"].to_pylist(),
            table["photo_id"].to_pylist(),
            sizes,
            candidates,
            scores,
            strict=True,
        )
        if size is not None
    ]
    return pl.DataFrame(rows, schema=FLAGS_SCHEMA, orient="row")


def _flagged_subset(
    table: pa.Table, sizes: list[tuple[int, int] | None], scores: list[float | None]
) -> pa.Table | None:
    """The rows whose photo is flagged, with their size and score; None when no photo is flagged."""
    picks = [
        (i, *_dims(size), score or 0.0)
        for i, (size, score) in enumerate(zip(sizes, scores, strict=True))
        if _flagged(size, score)
    ]
    if not picks:
        return None
    chosen, widths, heights, values = zip(*picks, strict=True)
    return _subset(table, list(chosen), list(widths), list(heights), list(values))


def check(table: pa.Table, shard: str) -> tuple[pl.DataFrame, pa.Table | None]:
    """Shape flags of one shard: every photo with an image, and the flagged rows when there are any."""
    sizes, candidates, scores = _measure(table)
    return _flag_rows(table, shard, sizes, candidates, scores), _flagged_subset(table, sizes, scores)


SCAN = scan.Scan(
    flags_path=FLAGS_PATH,
    schema=FLAGS_SCHEMA,
    subset_prefix="shape360/",
    message="shape360",
    check=check,
)


def read_flags(api: Any, fs: Any) -> pl.DataFrame:
    """The shape flags table on the Hub (empty when there is none yet)."""
    return scan.read_flags(api, fs, SCAN)


def sweep(api: Any, fs: Any, work: Path) -> pl.DataFrame:
    """Check every shard not yet in the shape flags table."""
    return scan.sweep(api, fs, SCAN, work)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads and writes the Hub
    token = hf_token()
    sweep(HfApi(token=token), HfFileSystem(token=token), work_root())
    print("shape360 sweep done", flush=True)


if __name__ == "__main__":
    main()
