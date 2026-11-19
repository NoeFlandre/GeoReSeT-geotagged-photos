"""Mark the recovered Mapillary photos as stored and embedded in the photo index on the Hub, without a full
rebuild.

A full rebuild (`python -m recovery index`) needs the audit folder (scene ids, cluster samples), which is not
on the Hub. So this changes only the index rows of Mapillary photos that now have a stored image (status
no_public_link_mapillary_key -> ok, with bytes and shard as in the shards, after `mapillary-fetch`), sets
`embedded` for the photos with an embedding (after `embed`), and leaves every other row as it is.
One commit, same part names. With --expected N, nothing is committed unless exactly N rows become stored.

  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery index-recovered --expected 2000
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.index import INDEX_PREFIX, best_attempts, read_attempts

NO_LINK = "no_public_link_mapillary_key"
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
    tables = hub.read_each(fs, hub.list_files(api, "embeddings/"), ["platform", "photo_id"])
    if not tables:
        return pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String})
    return pl.concat([pl.DataFrame(table) for table in tables])


def _update_parts(
    api: HubApi, fs: HubFs, stored: pl.DataFrame, keys: pl.DataFrame, work: Path
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """The index parts that change, written under `work`, and the counts of rows stored, embedded and ok."""
    work.mkdir(parents=True, exist_ok=True)
    adds: list[tuple[Path, str]] = []
    counts = dict.fromkeys(["stored", "embedded", "ok_before", "ok_after"], 0)
    for path in hub.list_files(api, INDEX_PREFIX):
        part = pl.DataFrame(hub.read_table(fs, path))
        stored_part, changed = mark_stored(part, stored)
        updated, embedded = mark_embedded(stored_part, keys)
        counts["stored"] += changed
        counts["embedded"] += embedded
        counts["ok_before"] += mapillary_ok(part)
        counts["ok_after"] += mapillary_ok(updated)
        if changed or embedded:
            local = work / Path(path).name
            updated.write_parquet(local, compression="zstd")
            adds.append((local, path))
    return adds, counts


def run(api: HubApi, fs: HubFs, work: Path, *, expected: int | None = None) -> int:
    """Commit the index parts with rows to change; returns the rows newly stored."""
    attempts = read_attempts(fs, hub.list_shards(api, "mapillary"))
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
    parser = argparse.ArgumentParser(prog="python -m recovery index-recovered", description=__doc__)
    parser.add_argument("--expected", type=int, default=None, help="commit only if this many rows change")
    args = parser.parse_args(argv)
    token = hf_token()
    run(
        HfApi(token=token), HfFileSystem(token=token), work_root() / "index-recovered", expected=args.expected
    )
