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
from huggingface_hub import HfApi, HfFileSystem

from recovery import scan
from recovery.config import hf_token, work_root
from recovery.schema import FEATURES

FLAGS_PATH = "flags/pano360.parquet"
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


def check(table: pa.Table, shard: str) -> tuple[pl.DataFrame, pa.Table | None]:
    """Panorama tags of one shard: the flags of its photos, and the tagged rows when there are any."""
    values = projections(table)
    subset = flagged_subset(table, values) if any(value is not None for value in values) else None
    return shard_flags(table, shard, values), subset


SCAN = scan.Scan(
    flags_path=FLAGS_PATH,
    schema=FLAGS_SCHEMA,
    subset_prefix="pano360/",
    message="pano360",
    check=check,
)


def read_flags(api: Any, fs: Any) -> pl.DataFrame:
    """The flags table on the Hub (empty when there is none yet)."""
    return scan.read_flags(api, fs, SCAN)


def sweep(api: Any, fs: Any, work: Path) -> pl.DataFrame:
    """Check every shard not yet in the flags table. Returns the full flags table."""
    return scan.sweep(api, fs, SCAN, work)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads and writes the Hub
    token = hf_token()
    sweep(HfApi(token=token), HfFileSystem(token=token), work_root())
    print("pano360 sweep done", flush=True)


if __name__ == "__main__":
    main()
