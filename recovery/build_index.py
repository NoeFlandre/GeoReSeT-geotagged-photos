"""Build the photo index: one row per photo of the source table, with its recovery status. No image bytes.

Output: $RECOVERY_ROOT/index/photos_all.parquet, then uploaded to data dir index/photos_all.parquet in the dataset.

Every photo of geo_space_cleaned.parquet (NoeFlandre/geo-rag-scenes-raw) is listed once. Photos that were not in
the raw table but were fetched from the cluster viewer data are added too (origin = cluster_sample).

status values
  ok                    image stored in data/<source>/ (shard column tells which file)
  http_<code>           a download attempt failed with this code (last attempt kept)
  not_attempted         public https link, not downloaded yet
  no_public_link_mapillary_key   Mapillary key (mapillary://...), needs a Mapillary access token
  no_public_link_kartaview_key   OpenStreetCam key (kartaview://...), needs the OpenStreetCam API
  no_public_link_local_path      path on the author's machine (/home/...), not reachable
Usage:
    AUDIT_ROOT=... RECOVERY_ROOT=... HF_TOKEN=... python recovery/build_index.py [--no-upload]
"""

import argparse
import os
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from common import REPO, SOURCES, FEATURES  # noqa: F401  (FEATURES kept for reference)

AUDIT_ROOT = Path(os.environ.get("AUDIT_ROOT", "."))
ROOT = Path(os.environ.get("RECOVERY_ROOT", "recovery_work"))
RAW = AUDIT_ROOT / "raw" / "geo_space_cleaned.parquet"
OURS = sorted((AUDIT_ROOT / "data" / "photos").glob("*.parquet"))
STATUS_COLS = ["origin", "platform", "photo_id", "status", "bytes", "url", "fetch_url", "url_expires"]


def shard_statuses(token: str | None, from_hub: bool) -> pl.DataFrame:
    """One row per attempted photo: best status (ok beats failures) and the shard holding it."""
    frames = []
    if from_hub:
        api = HfApi(token=token)
        fs = HfFileSystem(token=token)
        files = [f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")]
        for f in files:
            with fs.open(f"datasets/{REPO}/{f}", "rb") as fh:
                t = pq.read_table(fh, columns=["origin", "platform", "photo_id", "status", "bytes", "url", "fetch_url",
                                               "url_expires"])
            frames.append(pl.from_arrow(t).with_columns(shard=pl.lit(f)))
    else:
        for f in sorted((ROOT / "shards").glob("*/*.parquet")):
            t = pq.read_table(f, columns=["origin", "platform", "photo_id", "status", "bytes", "url", "fetch_url",
                                          "url_expires"])
            frames.append(pl.from_arrow(t).with_columns(shard=pl.lit(f"data/{f.parent.name}/{f.name}")))
    if not frames:
        return pl.DataFrame(schema={c: pl.String for c in STATUS_COLS + ["shard"]})
    allrows = pl.concat(frames, how="vertical_relaxed")
    allrows = allrows.with_columns((pl.col("status") == "ok").alias("is_ok"))
    return (allrows.sort("is_ok", descending=True)
            .unique(subset=["platform", "photo_id"], keep="first", maintain_order=True)
            .drop("is_ok"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--from-local", action="store_true", help="read shards from RECOVERY_ROOT/shards instead of the Hub")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    (ROOT / "index").mkdir(parents=True, exist_ok=True)

    raw = pl.read_parquet(RAW, columns=["Platform", "Photo_ID", "Image_URL", "Latitude", "Longitude",
                                        "Captured_At", "License", "country", "continent"])
    raw = raw.rename({"Platform": "platform", "Photo_ID": "photo_id", "Image_URL": "url", "Latitude": "lat",
                      "Longitude": "lon", "Captured_At": "captured_at", "License": "license"})
    raw = raw.with_columns(origin=pl.lit("raw"), fetch_url=pl.col("url"),
                           url_expires=pl.lit(None, dtype=pl.String))
    manifest = pl.read_parquet(ROOT / "manifest.parquet")
    extra = manifest.join(raw.select("platform", "photo_id"), on=["platform", "photo_id"], how="anti")
    extra = extra.select(origin=pl.lit("cluster_sample"), platform=pl.col("platform"), photo_id=pl.col("photo_id"),
                         url=pl.col("url"), lat=pl.col("lat"), lon=pl.col("lon"), captured_at=pl.col("captured_at"),
                         license=pl.col("license"), country=pl.col("country"), continent=pl.col("continent"),
                         fetch_url=pl.col("url"), url_expires=pl.col("url_expires"))
    base = pl.concat([raw.select(extra.columns), extra], how="vertical_relaxed")
    ours = pl.read_parquet(OURS, columns=["platform", "photo_id", "scene_id"]).unique(["platform", "photo_id"]) if OURS else None
    if ours is not None:
        base = base.join(ours, on=["platform", "photo_id"], how="left")
    else:
        base = base.with_columns(scene_id=pl.lit(None, dtype=pl.Int32))
    cl = manifest.select("platform", "photo_id", "cluster_id").unique(["platform", "photo_id"])
    base = base.join(cl, on=["platform", "photo_id"], how="left")

    st = shard_statuses(token, from_hub=not args.from_local)
    base = base.join(st.select("platform", "photo_id", "status", "bytes", "shard"), on=["platform", "photo_id"], how="left")

    def reason(u: str, s: str | None) -> str:
        if s is not None:
            return s
        if u is None:
            return "no_public_link_local_path"
        if u.startswith("https://"):
            return "not_attempted"
        if u.startswith("mapillary://"):
            return "no_public_link_mapillary_key"
        if u.startswith("kartaview://"):
            return "no_public_link_kartaview_key"
        return "no_public_link_local_path"

    out = base.with_columns(
        status=pl.struct(["url", "status"]).map_elements(lambda d: reason(d["url"], d["status"]), return_dtype=pl.String),
        bytes=pl.col("bytes").fill_null(0).cast(pl.Int64),
        origin=pl.col("origin"),
    ).sort(["platform", "photo_id"])
    out_path = ROOT / "index" / "photos_all.parquet"
    out.write_parquet(out_path, compression="zstd")
    print(out.group_by(["platform", "status"]).len().sort(["platform", "len"], descending=[False, True]))
    print("rows:", out.height, "| ok:", out.filter(pl.col("status") == "ok").height)
    if not args.no_upload:
        HfApi(token=token).upload_file(path_or_fileobj=str(out_path), path_in_repo="index/photos_all.parquet",
                                       repo_id=REPO, repo_type="dataset", commit_message="Update photo index")


if __name__ == "__main__":
    main()
