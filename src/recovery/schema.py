"""Columns of the Parquet files and the Hugging Face features that describe them."""

from __future__ import annotations

import json

import pyarrow as pa

# iNaturalist photos scored as landscapes: copied from NoeFlandre/inat-landscape-filtering (read only)
LANDSCAPE = "inat_landscape"
SOURCES: tuple[str, ...] = ("mapillary", "inaturalist", "kartaview", "flickr", LANDSCAPE)
# Every Parquet file on the Hub stays under MAX_FILE_BYTES so the Hub can preview it. A shard closes once its
# images reach SHARD_IMAGE_BYTES. 50 MB is conservative: the Hub refused to preview a 384 MB file.
SHARD_IMAGE_BYTES = 40_000_000
MAX_FILE_BYTES = 50_000_000

_IMAGE = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])

# column -> (Arrow type, Hugging Face dtype). `image` has no dtype: it is the Image feature.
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


def shard_number(name: str) -> int:
    """Shard number of a file name, e.g. shard-00007.parquet -> 7."""
    return int(name.removeprefix("shard-").removesuffix(".parquet"))
