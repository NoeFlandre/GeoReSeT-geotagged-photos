"""Manifest: every photo with a public https link, from the source table and the cluster viewer data.

Run:  AUDIT_ROOT=... RECOVERY_ROOT=... python -m georeset_photos manifest
Reads, under AUDIT_ROOT:
    raw/geo_space_cleaned.parquet            source table: one row per photo, Image_URL
    ananthu/cluster_samples_k_40000_data.js  cluster viewer data: sample photos with platform ids
    data/photos/*.parquet                    audit table: scene_id per photo (optional)
Writes RECOVERY_ROOT/manifest.parquet.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

from georeset_photos.config import audit_root, work_root

RAW_RENAME = {
    "Platform": "platform",
    "Photo_ID": "photo_id",
    "Image_URL": "url",
    "Latitude": "lat",
    "Longitude": "lon",
    "Captured_At": "captured_at",
    "License": "license",
}
RAW_COLUMNS = [*RAW_RENAME, "country", "continent"]
PHOTO_COLUMNS = [
    "origin",
    "platform",
    "photo_id",
    "url",
    "lat",
    "lon",
    "captured_at",
    "license",
    "country",
    "continent",
]
ROW_COLUMNS = [*PHOTO_COLUMNS, "cluster_id"]
MANIFEST_COLUMNS = [*ROW_COLUMNS, "scene_id", "url_expires"]
_EXPIRES = re.compile(r"[?&]oe=([0-9A-Fa-f]+)")
_SAMPLE_SCHEMA = {
    "origin": pl.String,
    "platform": pl.String,
    "photo_id": pl.String,
    "url": pl.String,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "captured_at": pl.String,
    "license": pl.String,
    "country": pl.String,
    "continent": pl.String,
    "cluster_id": pl.Int64,
}


def normalize_raw(raw: pl.DataFrame) -> pl.DataFrame:
    """The source table with the manifest's column names."""
    return raw.rename(RAW_RENAME).select(
        "platform", "photo_id", "url", "lat", "lon", "captured_at", "license", "country", "continent"
    )


def parse_cluster_samples(text: str) -> pl.DataFrame:
    """Sample photos with https links, from the `var CLUSTER_DATA = [...]` line of the cluster viewer data."""
    data, _ = json.JSONDecoder().raw_decode(text[text.index("=") + 1 :].strip())
    rows = [
        {
            "origin": "cluster_sample",
            "platform": s["platform"],
            "photo_id": str(s["id"]),
            "url": s["url"],
            "lat": float(s["lat"]),
            "lon": float(s["lon"]),
            "captured_at": s["captured_at"],
            "license": s["license"],
            "country": s["country"],
            "continent": s["continent"],
            "cluster_id": int(c["id"]),
        }
        for c in data
        for s in c["samples"]
        if str(s.get("url", "")).startswith("https://")
    ]
    return pl.DataFrame(rows, schema=_SAMPLE_SCHEMA)


def read_scene_ids(audit: Path) -> pl.DataFrame:
    """scene_id of each audited photo (empty when the audit table is absent)."""
    files = sorted((audit / "data" / "photos").glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, "scene_id": pl.Int32})
    return pl.read_parquet(files, columns=["platform", "photo_id", "scene_id"]).unique(
        ["platform", "photo_id"]
    )


def build_manifest(raw: pl.DataFrame, samples: pl.DataFrame, ours: pl.DataFrame) -> pl.DataFrame:
    """One row per (platform, photo_id) with an https link. Source-table rows win over cluster samples."""
    raw_https = raw.filter(pl.col("url").str.starts_with("https://")).with_columns(
        origin=pl.lit("raw"), cluster_id=pl.lit(None, dtype=pl.Int64)
    )
    rows = pl.concat([raw_https.select(ROW_COLUMNS), samples.select(ROW_COLUMNS)], how="vertical_relaxed")
    rows = rows.unique(subset=["platform", "photo_id"], keep="first", maintain_order=True)
    rows = rows.join(ours, on=["platform", "photo_id"], how="left")
    return rows.with_columns(url_expires=pl.col("url").str.extract(_EXPIRES.pattern, 1)).select(
        MANIFEST_COLUMNS
    )


def main() -> None:
    """Command line: write the manifest of the photos to download."""
    audit = audit_root()
    raw = normalize_raw(pl.read_parquet(audit / "raw" / "geo_space_cleaned.parquet", columns=RAW_COLUMNS))
    text = (audit / "ananthu" / "cluster_samples_k_40000_data.js").read_text(encoding="utf-8")
    manifest = build_manifest(raw, parse_cluster_samples(text), read_scene_ids(audit))
    work = work_root()
    work.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(work / "manifest.parquet", compression="zstd")
    print(manifest.group_by(["platform", "origin"]).len().sort("len", descending=True))
    print("total candidates:", manifest.height)


if __name__ == "__main__":
    main()
