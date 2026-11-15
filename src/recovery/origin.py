"""Fill the `origin` column of the stored shards where it is empty.

Shards written from a manifest that had no `origin` column hold null origins. The origin of a photo is the
origin of its manifest row, so each affected shard is rewritten with the same rows and the origin filled in.
A rewrite replaces the file at its path, and the rewrites go in batched commits (each commit is atomic).

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.origin
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs

COLUMN = "origin"


def origins(manifest: pl.DataFrame) -> pl.DataFrame:
    """(platform, photo_id, origin) of every manifest row, one row per photo."""
    return manifest.select("platform", "photo_id", COLUMN).unique(["platform", "photo_id"], keep="first")


def fill_origin(table: pa.Table, lookup: pl.DataFrame) -> pa.Table:
    """Each null origin replaced by the origin of its photo in `lookup`; other rows unchanged."""
    keys = pl.DataFrame(
        {
            "platform": table["platform"],
            "photo_id": table["photo_id"],
            "current": table[COLUMN],
        }
    )
    joined = keys.join(lookup, on=["platform", "photo_id"], how="left")
    filled = joined.select(pl.coalesce("current", COLUMN)).to_series().to_arrow()
    return table.set_column(table.schema.get_field_index(COLUMN), COLUMN, filled)


def missing_origin(api: HubApi, fs: HubFs) -> list[str]:
    """Shards on the Hub with at least one null origin."""
    paths = hub.list_shards(api)
    tables = hub.read_each(fs, paths, [COLUMN])
    return [path for path, table in zip(paths, tables, strict=True) if table[COLUMN].null_count]


def repair(api: HubApi, fs: HubFs, lookup: pl.DataFrame, paths: list[str], work: Path) -> int:
    """Rewrite each shard in `paths` with its origins filled in. Returns the number rewritten."""
    publish = CommitBuffer(api, "data: fill the origin column of older shards")
    folder = work / "origin"
    for start in range(0, len(paths), hub.READ_BATCH):
        batch = paths[start : start + hub.READ_BATCH]
        for table, path in zip(hub.read_each(fs, batch), batch, strict=True):
            local = folder / Path(path).name
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(fill_origin(table, lookup), local, compression="zstd")
            publish.add(local, path)
    publish.flush()
    return len(paths)


def main() -> None:  # pragma: no cover - reads and rewrites the Hub; the functions above are tested
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    lookup = origins(pl.read_parquet(work_root() / "manifest.parquet"))
    paths = missing_origin(api, fs)
    print(f"{len(paths)} shards with empty origin", flush=True)
    print(f"{repair(api, fs, lookup, paths, work_root())} shards rewritten", flush=True)


if __name__ == "__main__":
    main()
