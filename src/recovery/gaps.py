"""Read-only: the stored photos with no caption, counted per platform and per shard.

Run:  HF_TOKEN=... python -m recovery gaps
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub, layout
from recovery.config import hf_token
from recovery.hub import HubApi, HubFs
from recovery.index import INDEX_PREFIX


def _read(fs: HubFs, paths: list[str], columns: list[str]) -> pl.DataFrame:
    """The columns of the Parquet files at `paths`, stacked into one frame."""
    tables = []
    for start in range(0, len(paths), 256):
        tables += hub.read_each(fs, paths[start : start + 256], columns, workers=hub.READ_WORKERS)
    return pl.concat([pl.from_arrow(table) for table in tables])


def missing_captions(api: HubApi, fs: HubFs, model: str = layout.GEMMA) -> pl.DataFrame:
    """The stored photos (status ok) with no caption from `model`, with their platform and shard."""
    index = _read(fs, hub.list_files(api, INDEX_PREFIX), ["platform", "photo_id", "status", "shard"])
    stored = index.filter(pl.col("status") == "ok")
    captioned = _read(fs, hub.list_files(api, f"captions/{model}/"), ["platform", "photo_id"]).unique()
    return stored.join(captioned, on=["platform", "photo_id"], how="anti").sort(
        ["platform", "shard", "photo_id"]
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    token = hf_token()
    missing = missing_captions(HfApi(token=token), HfFileSystem(token=token))
    print(f"stored photos without a caption: {missing.height:,}", flush=True)
    print(missing.group_by("platform").agg(pl.len().alias("photos")).sort("platform"), flush=True)
    print(
        missing.group_by("shard").agg(pl.len().alias("photos")).sort("photos", descending=True).head(15),
        flush=True,
    )


if __name__ == "__main__":
    main()
