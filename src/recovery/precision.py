"""Embeddings stored as float16 and scaled to unit length, for every source.

The embedding files were float32. The conversion keeps each row's platform and photo id, scales each vector to
length one, and stores it as float16, with the same metadata as before plus `normalised`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa

from recovery import embed, hub, shards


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


def convert_paths(
    api: hub.HubApi,
    fs: hub.HubFs,
    paths: Sequence[str],
    work: Path,
    *,
    ends_at: float | None = None,
    commit_bytes: int = hub.COMMIT_BYTES,
) -> dict[str, int]:
    """Rewrite each embedding file that is not float16 in place, as float16 and unit length.

    Files already float16 are left alone, so a run can be repeated. No new file starts once `ends_at`
    (a monotonic time) has passed. Returns how many files were converted, were already done, were missing,
    and how many were left for a later run.
    """
    counts = {"converted": 0, "unchanged": 0, "missing": 0, "stopped": 0}
    buffer = hub.CommitBuffer(api, "Embeddings as float16, unit length", limit=commit_bytes)
    for index, path in enumerate(paths):
        if not shards.budget_left(ends_at):
            counts["stopped"] = len(paths) - index
            break
        try:
            table = hub.read_table(fs, path)
        except FileNotFoundError:
            counts["missing"] += 1
            continue
        if is_float16(table):
            counts["unchanged"] += 1
            continue
        local = hub.stage(to_float16(table), work, "embeddings", Path(path).name)
        buffer.add(local, path)
        counts["converted"] += 1
    buffer.flush()
    return counts


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Convert the embedding files of one source to float16, in place. Repeat runs skip the done files.

    Run as `python -m recovery float16 --source flickr`, once per source, optionally with --part K/N.
    """
    import argparse
    import os

    from huggingface_hub import HfApi, HfFileSystem

    from recovery import shards
    from recovery.config import hf_token, work_root

    parser = argparse.ArgumentParser(prog="python -m recovery float16", description=__doc__)
    parser.add_argument("--source", required=True, help="the source whose embedding files are converted")
    shards.add_options(parser)
    args = parser.parse_args(argv)
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    paths = [
        p
        for p in hub.list_files(api, f"embeddings/{args.source}/")
        if shards.in_part(Path(p).name, args.part)
    ]
    work = work_root() / "float16" / os.environ.get("OAR_JOB_ID", "local")
    ends_at = shards.deadline(args.budget_minutes * 60 if args.budget_minutes else None)
    print(convert_paths(api, fs, paths, work, ends_at=ends_at), flush=True)
