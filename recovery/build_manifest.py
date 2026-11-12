"""Build the manifest of photos that can be fetched from the URLs in Ananthu's work.

Sources
  raw table  NoeFlandre/geo-rag-scenes-raw / geo_space_cleaned.parquet  (Image_URL per photo)
  cluster    NoeFlandre/ananthu-data / .../vis_40000_.../cluster_samples_k_40000_data.js  (sample URLs with platform ids)

Output: $RECOVERY_ROOT/manifest.parquet (one row per candidate photo), default RECOVERY_ROOT = ./recovery_work
Columns: source, platform, photo_id, url, lat, lon, captured_at, license, country, continent,
         scene_id (from the audit table when known), url_expires (for signed links), status ("pending").
"""

import json
import os
from pathlib import Path

import polars as pl

AUDIT_ROOT = Path(os.environ.get("AUDIT_ROOT", "."))
WORK = Path(os.environ.get("RECOVERY_ROOT", "recovery_work"))
RAW = AUDIT_ROOT / "raw" / "geo_space_cleaned.parquet"
CLUSTER_JS = AUDIT_ROOT / "ananthu" / "cluster_samples_k_40000_data.js"
OURS = sorted((AUDIT_ROOT / "data" / "photos").glob("*.parquet"))


def raw_rows() -> pl.DataFrame:
    raw = pl.read_parquet(RAW, columns=["Platform", "Photo_ID", "Image_URL", "Latitude", "Longitude",
                                        "Captured_At", "License", "country", "continent"])
    raw = raw.filter(pl.col("Image_URL").str.starts_with("https://"))
    return raw.select(
        source=pl.lit("raw"),
        platform=pl.col("Platform"),
        photo_id=pl.col("Photo_ID"),
        url=pl.col("Image_URL"),
        lat=pl.col("Latitude"), lon=pl.col("Longitude"),
        captured_at=pl.col("Captured_At"), license=pl.col("License"),
        country=pl.col("country"), continent=pl.col("continent"),
    )


def sample_rows() -> pl.DataFrame:
    text = CLUSTER_JS.read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(text[text.index("=") + 1:].strip())
    rows = []
    for c in data:
        for x in c["samples"]:
            if x.get("url", "").startswith("https://"):
                rows.append({
                    "source": "cluster_sample", "platform": x["platform"], "photo_id": str(x["id"]),
                    "url": x["url"], "lat": x["lat"], "lon": x["lon"], "captured_at": x["captured_at"],
                    "license": x["license"], "country": x["country"], "continent": x["continent"],
                    "cluster_id": c["id"],
                })
    return pl.DataFrame(rows)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    raw = raw_rows()
    samp = sample_rows()
    # the raw table is the complete list; the samples only add URLs the raw table may not carry
    allrows = pl.concat([raw.with_columns(cluster_id=pl.lit(None, dtype=pl.Int64)),
                         samp.select(raw.columns + ["cluster_id"]).with_columns(pl.col("cluster_id").cast(pl.Int64))],
                        how="vertical_relaxed")
    allrows = allrows.unique(subset=["platform", "photo_id"], keep="first", maintain_order=True)
    if OURS:
        ours = pl.read_parquet(OURS, columns=["platform", "photo_id", "scene_id"]).unique(["platform", "photo_id"])
        allrows = allrows.join(ours, on=["platform", "photo_id"], how="left")
    else:
        allrows = allrows.with_columns(scene_id=pl.lit(None, dtype=pl.Int32))
    allrows = allrows.with_columns(
        url_expires=pl.when(pl.col("url").str.contains("oe=")).then(
            pl.col("url").str.extract(r"oe=([0-9A-Fa-f]+)", 1)).otherwise(None),
        status=pl.lit("pending"),
    )
    allrows.write_parquet(WORK / "manifest.parquet")
    print(allrows.group_by(["platform", "source"]).len().sort("len", descending=True))
    print("total candidates:", allrows.height)


if __name__ == "__main__":
    main()
