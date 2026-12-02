"""Mark the recovered Mapillary photos as stored and embedded in the photo index on the Hub.

This avoids a full rebuild.

A full rebuild (`python -m georeset_photos index`) needs the audit folder (scene ids, cluster samples), which
is not on the Hub. So this changes only the index rows of Mapillary photos that now have a stored image
(status no_public_link_mapillary_key -> ok, with bytes and shard as in the shards, after `mapillary-fetch`),
sets `embedded` for the photos with an embedding (after `embed`), and leaves every other row as it is. One
commit, same part names. With --expected N, nothing is committed unless exactly N rows become stored.

  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos index-recovered --expected 2000
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from georeset_photos import hub
from georeset_photos.config import work_root
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.index import INDEX_PREFIX, best_attempts, read_attempts

NO_LINK = "no_public_link_mapillary_key"
WORKERS = 32  # many small Hub reads at once: each one mostly waits for the network
FROM_SHARD = ["status", "bytes", "shard"]


def mapillary_ok(frame: pl.DataFrame) -> int:
    """Mapillary rows with status ok."""
    return frame.filter((pl.col("platform") == "mapillary") & (pl.col("status") == "ok")).height


def mark_stored(part: pl.DataFrame, stored: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """The index part with the stored Mapillary photos set to ok, and how many rows changed."""
    new = stored.rename({name: f"new_{name}" for name in FROM_SHARD})
    joined = part.join(new, on=["platform", "photo_id"], how="left")
    change = pl.col("new_status").is_not_null() & (pl.col("status") == NO_LINK)
    changed = int(joined.select(change.sum()).item())
    picked = [
        pl.when(change).then(pl.col(f"new_{name}")).otherwise(pl.col(name)).alias(name) for name in FROM_SHARD
    ]
    updated = joined.with_columns(*picked).drop([f"new_{name}" for name in FROM_SHARD])
    return updated.select(part.columns), changed


def mark_embedded(part: pl.DataFrame, keys: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """The index part with `embedded` set for the photos in `keys`, and how many rows changed."""
    found = keys.select("platform", "photo_id").unique().with_columns(found=pl.lit(True))
    joined = part.join(found, on=["platform", "photo_id"], how="left")
    change = pl.col("found").fill_null(False) & ~pl.col("embedded")
    changed = int(joined.select(change.sum()).item())
    updated = joined.with_columns(embedded=pl.col("embedded") | change)
    return updated.select(part.columns), changed


def _embedded_keys(api: HubApi, fs: HubFs) -> pl.DataFrame:
    """(platform, photo_id) of every photo with an embedding on the Hub, whatever its source."""
    tables = hub.read_each(fs, hub.list_files(api, "embeddings/"), ["platform", "photo_id"], WORKERS)
    if not tables:
        return pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String})
    return pl.concat([pl.DataFrame(table) for table in tables])


def _update_parts(
    api: HubApi, fs: HubFs, stored: pl.DataFrame, keys: pl.DataFrame, work: Path
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """The index parts that change, written under `work`, and the counts of rows stored, embedded and ok."""
    work.mkdir(parents=True, exist_ok=True)
    paths = hub.list_files(api, INDEX_PREFIX)

    def update(data: bytes) -> tuple[pl.DataFrame | None, dict[str, int]]:
        part = pl.DataFrame(pq.read_table(io.BytesIO(data)))
        stored_part, changed = mark_stored(part, stored)
        updated, embedded = mark_embedded(stored_part, keys)
        counts = {
            "stored": changed,
            "embedded": embedded,
            "ok_before": mapillary_ok(part),
            "ok_after": mapillary_ok(updated),
        }
        return (updated if changed or embedded else None), counts

    adds: list[tuple[Path, str]] = []
    totals = dict.fromkeys(["stored", "embedded", "ok_before", "ok_after"], 0)
    for path, (updated, counts) in zip(paths, hub.parse_each(fs, paths, update, WORKERS), strict=True):
        for name, value in counts.items():
            totals[name] += value
        if updated is not None:
            local = work / Path(path).name
            updated.write_parquet(local, compression="zstd")
            adds.append((local, path))
    return adds, totals


def run(api: HubApi, fs: HubFs, work: Path, *, expected: int | None = None) -> int:
    """Commit the index parts with rows to change; returns the rows newly stored."""
    attempts = read_attempts(fs, hub.list_shards(api, "mapillary"), WORKERS)
    stored = (
        best_attempts(attempts).filter(pl.col("status") == "ok").select("platform", "photo_id", *FROM_SHARD)
    )
    adds, counts = _update_parts(api, fs, stored, _embedded_keys(api, fs), work)
    print(
        f"rows stored: {counts['stored']}, embedded: {counts['embedded']}, in {len(adds)} parts;"
        f" mapillary ok: {counts['ok_before']} -> {counts['ok_after']}"
    )
    if expected is not None and counts["stored"] != expected:
        raise SystemExit(f"expected {expected} rows changed, found {counts['stored']}: nothing committed")
    hub.commit(api, adds, [], "Mark the recovered Mapillary photos as stored and embedded in the index")
    return counts["stored"]


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: mark the recovered photos in the index."""
    parser = argparse.ArgumentParser(prog="python -m georeset_photos index-recovered", description=__doc__)
    parser.add_argument("--expected", type=int, default=None, help="commit only if this many rows change")
    args = parser.parse_args(argv)
    api, fs = hub.connect()
    run(api, fs, work_root() / "index-recovered", expected=args.expected)
