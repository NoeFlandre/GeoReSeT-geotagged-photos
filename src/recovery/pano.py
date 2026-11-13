"""Flag the 360° photos that carry a panorama tag (XMP `GPano:ProjectionType`). Check 1 of the 360° search.

Most platforms strip the metadata of the images they serve, so this check flags few photos. The other checks
cover the rest. The sweep reads every shard that is not in the flags table yet, so it also covers new fetches.
For each stored image it records the projection (None: no tag) in FLAGS_PATH, and it writes the flagged photos
with their full rows to pano360/<source>/shard-NNNNN.parquet, the subset that the dataset viewer shows.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.pano
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer
from recovery.schema import FEATURES

FLAGS_PATH = "flags/pano360.parquet"
CHECKPOINT_SHARDS = 100  # the flags table is committed after this many shards
SUBSET_PREFIX = "pano360/"
FLAGS_SCHEMA = pl.Schema(
    {"platform": pl.String, "photo_id": pl.String, "shard": pl.String, "projection": pl.String}
)
# The tag as XMP writes it: an attribute (GPano:ProjectionType="equirectangular") or an element.
_PROJECTION = re.compile(rb'ProjectionType\s*=\s*"([^"]+)"|<GPano:ProjectionType>\s*([^<\s]+)\s*<')


def projection(image: bytes) -> str | None:
    """The panorama projection tagged in an image's metadata, e.g. 'equirectangular'; None when untagged."""
    match = _PROJECTION.search(image)
    if match is None:
        return None
    return (match.group(1) or match.group(2)).decode("ascii", "replace")


def projections(table: pa.Table) -> list[str | None]:
    """The projection of each row's image, aligned with the rows; None for a row without an image."""
    return [None if image is None else projection(image["bytes"]) for image in table["image"].to_pylist()]


def shard_flags(table: pa.Table, shard: str, values: list[str | None]) -> pl.DataFrame:
    """One row per photo of the shard that has an image: where it came from and its projection."""
    has_image = table["image"].is_valid().to_pylist()
    rows = [
        (platform, photo_id, shard, value)
        for platform, photo_id, present, value in zip(
            table["platform"].to_pylist(), table["photo_id"].to_pylist(), has_image, values, strict=True
        )
        if present
    ]
    return pl.DataFrame(rows, schema=FLAGS_SCHEMA, orient="row")


def flagged_subset(table: pa.Table, values: list[str | None]) -> pa.Table:
    """The rows of the shard whose image is tagged, with the projection as a column for the viewer."""
    keep = pa.array([value is not None for value in values])
    subset = table.filter(keep)
    subset = subset.append_column("projection", pa.array([v for v in values if v is not None], pa.string()))
    metadata = {
        b"huggingface": json.dumps(
            {"info": {"features": {**FEATURES, "projection": {"dtype": "string", "_type": "Value"}}}}
        ).encode()
    }
    return subset.replace_schema_metadata(metadata)


def read_flags(api: Any, fs: Any) -> pl.DataFrame:
    """The flags table on the Hub (empty when there is none yet)."""
    if FLAGS_PATH not in api.list_repo_files(hub.REPO, repo_type="dataset"):
        return pl.DataFrame(schema=FLAGS_SCHEMA)
    return pl.DataFrame(hub.read_table(fs, FLAGS_PATH))


def _write(path: Path, table: pa.Table) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def check_shard(table: pa.Table, shard: str, work: Path, publish: CommitBuffer) -> pl.DataFrame:
    """Flags of one shard. A shard with tagged photos also yields its subset file, staged for the viewer."""
    values = projections(table)
    if any(value is not None for value in values):
        source, name = shard.split("/")[1], Path(shard).name
        local = _write(work / "pano360" / source / name, flagged_subset(table, values))
        publish.add(local, f"{SUBSET_PREFIX}{source}/{name}")
    return shard_flags(table, shard, values)


def _commit_flags(api: Any, flags: pl.DataFrame, work: Path) -> None:
    """Replace the flags table on the Hub with `flags`."""
    local = _write(work / "pano" / "flags.parquet", flags.to_arrow())
    hub.commit(api, [(local, FLAGS_PATH)], [], "pano360: flags of every stored photo")


def _pending(api: Any, flags: pl.DataFrame) -> list[str]:
    """Shards on the Hub that the flags table does not cover yet."""
    seen = set(flags["shard"].unique().to_list()) if flags.height else set()
    return [shard for shard in hub.list_shards(api) if shard not in seen]


def _checkpoint(
    api: Any, fs: Any, flags: pl.DataFrame, shards: list[str], work: Path, publish: CommitBuffer
) -> pl.DataFrame:
    """Check `shards`, add them to the flags table, and commit the subset files and the table."""
    frames = []
    for start in range(0, len(shards), hub.READ_BATCH):
        batch = shards[start : start + hub.READ_BATCH]
        frames += [
            check_shard(table, shard, work, publish)
            for table, shard in zip(hub.read_each(fs, batch), batch, strict=True)
        ]
    merged = pl.concat([flags, *frames], how="vertical")
    publish.flush()
    _commit_flags(api, merged, work)
    return merged


def sweep(api: Any, fs: Any, work: Path) -> pl.DataFrame:
    """Check every shard not yet in the flags table. The table is committed every CHECKPOINT_SHARDS shards."""
    flags = read_flags(api, fs)
    pending = _pending(api, flags)
    publish = CommitBuffer(api, "pano360: subset of flagged photos")
    for start in range(0, len(pending), CHECKPOINT_SHARDS):
        flags = _checkpoint(api, fs, flags, pending[start : start + CHECKPOINT_SHARDS], work, publish)
    return flags


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads and writes the Hub
    token = hf_token()
    sweep(HfApi(token=token), HfFileSystem(token=token), work_root())
    print("pano360 sweep done", flush=True)


if __name__ == "__main__":
    main()
