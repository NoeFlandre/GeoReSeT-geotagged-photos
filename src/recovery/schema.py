"""Columns of the Parquet files and the Hugging Face features that describe them."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pyarrow as pa

LANDSCAPE = "inaturalist"
SOURCES: tuple[str, ...] = ("mapillary", "flickr", LANDSCAPE)
# Sources of photo shards that only the caption and embedding steps know (the others skip them).
EXTRA_SOURCES: tuple[str, ...] = ("wikimedia", "iwildcam", "snapshotusa", "wildobs", "wildlife_insights")
ALL_SOURCES: tuple[str, ...] = (*SOURCES, *EXTRA_SOURCES)
SHARD_IMAGE_BYTES = 40_000_000
MAX_FILE_BYTES = 50_000_000


def split_offsets(sizes: Sequence[int], budget: int) -> list[tuple[int, int]]:
    """(start, length) of consecutive pieces. An item joins a piece while the piece stays within `budget`.

    A new piece starts when the next item would overflow the budget. An item bigger than the budget is a piece
    of its own. The last piece may be short.
    """
    pieces: list[tuple[int, int]] = []
    start = total = 0
    for i, size in enumerate(sizes):
        if i > start and total + size > budget:
            pieces.append((start, i - start))
            start, total = i, 0
        total += size
    if start < len(sizes):
        pieces.append((start, len(sizes) - start))
    return pieces


_IMAGE = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])

COLUMNS: dict[str, tuple[pa.DataType, str | None]] = {
    "image": (_IMAGE, None),
    "origin": (pa.string(), "string"),
    "platform": (pa.string(), "string"),
    "photo_id": (pa.string(), "string"),
    "status": (pa.string(), "string"),
    "url": (pa.string(), "string"),
    "fetch_url": (pa.string(), "string"),
    "bytes": (pa.int64(), "int64"),
    "lat": (pa.float64(), "float64"),
    "lon": (pa.float64(), "float64"),
    "captured_at": (pa.string(), "string"),
    "license": (pa.string(), "string"),
    "country": (pa.string(), "string"),
    "continent": (pa.string(), "string"),
    "scene_id": (pa.int32(), "int32"),
    "cluster_id": (pa.int64(), "int64"),
    "url_expires": (pa.string(), "string"),
}

FEATURES: dict[str, dict[str, str]] = {
    name: {"_type": "Image"} if dtype is None else {"dtype": dtype, "_type": "Value"}
    for name, (_, dtype) in COLUMNS.items()
}

SCHEMA = pa.schema(
    [pa.field(name, arrow_type) for name, (arrow_type, _) in COLUMNS.items()],
    metadata={b"huggingface": json.dumps({"info": {"features": FEATURES}}).encode()},
)


def shard_name(number: int) -> str:
    """File name of a shard, e.g. 7 -> shard-00007.parquet."""
    return f"shard-{number:05d}.parquet"


SHAPE_FLAGS_DIR = "meta/shape360_flags"  # the flags of the 360 check, in parts


def subset_name(number: int) -> str:
    """File name of a consolidated subset of the 360 check, e.g. 3 -> subset-00003.parquet."""
    return f"subset-{number:05d}.parquet"


def part_name(number: int) -> str:
    """File name of an index or embedding part, e.g. 3 -> part-00003.parquet."""
    return f"part-{number:05d}.parquet"


def shard_number(name: str) -> int:
    """Shard number of a file name, e.g. shard-00007.parquet -> 7."""
    return int(name.removeprefix("shard-").removesuffix(".parquet"))
