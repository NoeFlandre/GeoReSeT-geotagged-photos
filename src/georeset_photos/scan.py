"""Sweeps over every stored shard. Each check flags photos and writes its flagged subset for the viewer.

A sweep reads every shard that its flags table does not cover yet, so new fetches are included and a rerun
resumes where it stopped. The flags table is committed every CHECKPOINT_SHARDS shards, so a crash loses
little.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa

from georeset_photos import hub
from georeset_photos.hub import CommitBuffer, HubApi, HubFs, write_parquet
from georeset_photos.schema import FEATURES

CHECKPOINT_SHARDS = 100

Check = Callable[[pa.Table, str], tuple[pl.DataFrame, pa.Table | None]]


@dataclass(frozen=True)
class Scan:
    """What one sweep writes: its flags table, its viewer subset, and the check that fills both."""

    flags_dir: str
    schema: pl.Schema
    subset_prefix: str
    message: str
    check: Check


def with_features(table: pa.Table, extra: dict[str, dict[str, str]]) -> pa.Table:
    """The table with its Hugging Face feature description, plus the `extra` columns, for the viewer."""
    features = {**FEATURES, **extra}
    return table.replace_schema_metadata(
        {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    )


def read_flags(api: HubApi, fs: HubFs, scan: Scan) -> pl.DataFrame:
    """The flags table on the Hub, read from its parts (empty when there is none yet)."""
    paths = hub.list_files(api, f"{scan.flags_dir}/")
    if not paths:
        return pl.DataFrame(schema=scan.schema)
    return pl.concat([pl.DataFrame(table) for table in hub.read_each(fs, paths)], rechunk=False)


def _pending(api: HubApi, flags: pl.DataFrame) -> list[str]:
    """Shards on the Hub that the flags table does not cover yet."""
    seen = set(flags["shard"].unique().to_list()) if flags.height else set()
    return [shard for shard in hub.list_shards(api) if shard not in seen]


def _stage_subsets(
    fs: HubFs, scan: Scan, shards: list[str], work: Path, publish: CommitBuffer
) -> list[pl.DataFrame]:
    """Check `shards`, stage each viewer subset to publish, and return the flags rows of each shard."""
    frames = []
    for start in range(0, len(shards), hub.READ_BATCH):
        batch = shards[start : start + hub.READ_BATCH]
        for table, shard in zip(hub.read_each(fs, batch), batch, strict=True):
            rows, subset = scan.check(table, shard)
            frames.append(rows)
            if subset is not None:
                source, name = shard.split("/")[1], Path(shard).name
                local = write_parquet(subset, work / Path(scan.flags_dir).name / source / name)
                publish.add(local, f"{scan.subset_prefix}{source}/{name}")
    return frames


def _checkpoint(
    api: HubApi,
    fs: HubFs,
    scan: Scan,
    flags: pl.DataFrame,
    shards: list[str],
    work: Path,
    publish: CommitBuffer,
) -> pl.DataFrame:
    """Check `shards`, stage their subset files, add their flags, and commit the table as parts."""
    merged = pl.concat([flags, *_stage_subsets(fs, scan, shards, work, publish)], how="vertical")
    publish.flush()
    parts = hub.table_parts(merged.to_arrow(), scan.flags_dir, work / "flags")
    kept = {repo for _, repo in parts}
    stale = [path for path in hub.list_files(api, f"{scan.flags_dir}/") if path not in kept]
    hub.commit(api, parts, stale, f"{scan.message}: flags")
    return merged


def sweep(api: HubApi, fs: HubFs, scan: Scan, work: Path) -> pl.DataFrame:
    """Check every shard not yet in the flags table. Returns the full flags table."""
    flags = read_flags(api, fs, scan)
    pending = _pending(api, flags)
    publish = CommitBuffer(api, f"{scan.message}: subset of flagged photos")
    for start in range(0, len(pending), CHECKPOINT_SHARDS):
        chunk = pending[start : start + CHECKPOINT_SHARDS]
        flags = _checkpoint(api, fs, scan, flags, chunk, work, publish)
    return flags
