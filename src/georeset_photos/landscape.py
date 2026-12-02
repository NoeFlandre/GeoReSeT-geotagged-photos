"""The iNaturalist landscape subset: its photos join the manifest as the `inaturalist` source.

The subset is read from NoeFlandre/inat-landscape-filtering, which is only read, never written: config
contrast_ge_0_04, the source's landscape selection with each photo's 500 px image (url_medium). The source
lists a photo twice when it belongs to two observations; the copy keeps the first row of each photo.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos landscape
Downloads the subset to RECOVERY_ROOT/landscape/ and replaces the inaturalist rows of
RECOVERY_ROOT/manifest.parquet. Then run `python -m georeset_photos fetch --source inaturalist`.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

from georeset_photos.config import hf_token, work_root
from georeset_photos.manifest import MANIFEST_COLUMNS
from georeset_photos.schema import LANDSCAPE

SOURCE_REPO = "NoeFlandre/inat-landscape-filtering"
SUBSET_FILE = "data/contrast_ge_0_04/part-00000.parquet"
SUBSET_COLUMNS = [
    "photo_id",
    "latitude",
    "longitude",
    "observed_on",
    "license",
    "url_medium",
    "h3_cell",
    "cell_rank",
]


def unique_photos(subset: pl.DataFrame) -> pl.DataFrame:
    """One row per photo, the first one listed."""
    return subset.unique("photo_id", keep="first", maintain_order=True)


def landscape_rows(subset: pl.DataFrame) -> pl.DataFrame:
    """The subset as manifest rows: one per photo, with the 500 px link and the location."""
    rows = unique_photos(subset).select(
        origin=pl.lit(LANDSCAPE),
        platform=pl.lit(LANDSCAPE),
        photo_id=pl.col("photo_id").cast(pl.String),
        url=pl.col("url_medium"),
        lat=pl.col("latitude"),
        lon=pl.col("longitude"),
        captured_at=pl.col("observed_on"),
        license=pl.col("license"),
        country=pl.lit(None, dtype=pl.String),
        continent=pl.lit(None, dtype=pl.String),
        cluster_id=pl.lit(None, dtype=pl.Int64),
        scene_id=pl.lit(None, dtype=pl.Int32),
        url_expires=pl.lit(None, dtype=pl.String),
    )
    return rows.select(MANIFEST_COLUMNS)


def replace_landscape_rows(manifest: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """The manifest without its old landscape rows, plus `rows`: running it twice gives the same result."""
    kept = manifest.filter(pl.col("origin") != LANDSCAPE)
    return pl.concat([kept, rows.select(kept.columns)], how="vertical_relaxed")


def write_atomic(frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet file in one step: a reader sees the old file or the new one, never half of it."""
    temporary = path.with_suffix(".parquet.tmp")
    frame.write_parquet(temporary, compression="zstd")
    temporary.replace(path)


def main() -> None:  # pragma: no cover
    """Command line: download the landscape subset and write its manifest."""
    work = work_root()
    path = hf_hub_download(
        SOURCE_REPO,
        SUBSET_FILE,
        repo_type="dataset",
        token=hf_token(),
        local_dir=work / "landscape",
    )
    subset = pl.read_parquet(path, columns=SUBSET_COLUMNS)
    manifest_path = work / "manifest.parquet"
    manifest = replace_landscape_rows(pl.read_parquet(manifest_path), landscape_rows(subset))
    write_atomic(manifest, manifest_path)
    print(f"{unique_photos(subset).height:,} photos in the landscape subset", flush=True)


if __name__ == "__main__":
    main()
