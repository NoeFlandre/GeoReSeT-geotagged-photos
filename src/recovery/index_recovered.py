"""Mark the recovered Mapillary photos as stored in the photo index on the Hub, without a full rebuild.

A full rebuild (`python -m recovery index`) needs the audit folder (scene ids, cluster samples), which is not
on the Hub. So this changes only the index rows of Mapillary photos that now have a stored image (status
no_public_link_mapillary_key -> ok, with bytes and shard as in the shards, after `mapillary-fetch`) and leaves
every other row as it is. One commit, same part names. With --expected N, nothing is committed unless exactly
N rows change.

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


def run(api: HubApi, fs: HubFs, work: Path, *, expected: int | None = None) -> int:
    """Commit the index parts with rows to change; returns the rows changed."""
    attempts = read_attempts(fs, hub.list_shards(api, "mapillary"))
    stored = (
        best_attempts(attempts).filter(pl.col("status") == "ok").select("platform", "photo_id", *FROM_SHARD)
    )
    work.mkdir(parents=True, exist_ok=True)
    adds: list[tuple[Path, str]] = []
    changed_total = ok_before = ok_after = 0
    for path in hub.list_files(api, INDEX_PREFIX):
        part = pl.DataFrame(hub.read_table(fs, path))
        updated, changed = mark_stored(part, stored)
        ok_before += mapillary_ok(part)
        ok_after += mapillary_ok(updated)
        if changed:
            local = work / Path(path).name
            updated.write_parquet(local, compression="zstd")
            adds.append((local, path))
            changed_total += changed
    print(f"rows changed: {changed_total} in {len(adds)} parts; mapillary ok: {ok_before} -> {ok_after}")
    if expected is not None and changed_total != expected:
        raise SystemExit(f"expected {expected} rows changed, found {changed_total}: nothing committed")
    hub.commit(api, adds, [], "Mark the recovered Mapillary photos as stored in the index")
    return changed_total


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m recovery index-recovered", description=__doc__)
    parser.add_argument("--expected", type=int, default=None, help="commit only if this many rows change")
    args = parser.parse_args(argv)
    token = hf_token()
    run(
        HfApi(token=token), HfFileSystem(token=token), work_root() / "index-recovered", expected=args.expected
    )
