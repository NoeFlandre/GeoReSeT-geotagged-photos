"""Small tables shared by the tests: photo shards and index rows."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos.schema import SCHEMA

IMAGE_STRUCT = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])


def put(path: Path, table: pa.Table) -> Path:
    """Write `table` to `path`, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def data_shard(rows) -> pa.Table:
    """A photo shard with the Hub schema. rows: (platform, photo_id, image bytes or None)."""
    return pa.Table.from_pylist(
        [
            {
                "image": None if data is None else {"bytes": data, "path": "x.jpg"},
                "platform": platform,
                "photo_id": photo_id,
                "status": "ok" if data is not None else "http_404",
            }
            for platform, photo_id, data in rows
        ],
        schema=SCHEMA,
    )


def photo_table(rows) -> pa.Table:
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


def card_index(**columns) -> pl.DataFrame:
    """A one-photo index as the card reads it, with `columns` added or replaced."""
    base = {
        "platform": ["flickr"],
        "photo_id": ["1"],
        "status": ["ok"],
        "bytes": [1],
        "license": ["CC0"],
        "embedded": [True],
        "shard": ["flickr/shard-00000.parquet"],
    }
    return pl.DataFrame(base | columns)
