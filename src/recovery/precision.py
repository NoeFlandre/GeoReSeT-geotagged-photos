"""Embeddings stored as float16 and scaled to unit length, for every source.

The embedding files were float32. The conversion keeps each row's platform and photo id, scales each vector to
length one, and stores it as float16, with the same metadata as before plus `normalised`.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from recovery import embed


def is_float16(table: pa.Table) -> bool:
    """Whether the embedding column of a table is already float16."""
    return table.schema.field("embedding").type.value_type == pa.float16()


def _schema(metadata: dict[bytes, bytes] | None) -> pa.Schema:
    fields = [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float16(), embed.DIM)),
    ]
    merged = {b"model": embed.MODEL.encode(), b"normalised": b"true", **(metadata or {})}
    return pa.schema(fields, metadata=merged)


def to_float16(table: pa.Table) -> pa.Table:
    """The same rows with unit-length float16 embeddings."""
    if table.num_rows == 0:
        return pa.table({"platform": [], "photo_id": [], "embedding": []}, schema=_schema(None))
    vectors = table["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, embed.DIM)
    vectors = vectors.astype(np.float64)
    unit = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    flat = pa.array(unit.astype(np.float16).reshape(-1), type=pa.float16())
    return pa.table(
        {
            "platform": table["platform"],
            "photo_id": table["photo_id"],
            "embedding": pa.FixedSizeListArray.from_arrays(flat, embed.DIM),
        },
        schema=_schema(table.schema.metadata),
    )
