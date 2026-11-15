"""Index: one row per photo of the source table, with the status of its recovery. Holds no image bytes.

Run:  AUDIT_ROOT=... RECOVERY_ROOT=... HF_TOKEN=... python -m recovery.index
Writes RECOVERY_ROOT/index/part-NNNNN.parquet and uploads the parts to index/ in the dataset.

status values
  ok                             stored in the shard named in `shard`
  http_<code> / curl_<code>      the last attempt failed with this code
  not_attempted                  public https link, not downloaded yet
  no_public_link_mapillary_key   Mapillary key: the image needs a Mapillary access token
  no_public_link_kartaview_key   OpenStreetCam key: the image needs the OpenStreetCam API
  no_public_link_local_path      path on the author's machine, or no link at all
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import audit_root, hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.manifest import RAW_COLUMNS, normalize_raw, read_scene_ids

ATTEMPT_COLUMNS = ["platform", "photo_id", "status", "bytes"]
INDEX_PREFIX = "index/part-"
INDEX_ROWS_PER_PART = 150_000
# Columns with few distinct values, held as categories while the index is built (see build_index).
REPEATED = [
    "origin",
    "license",
    "country",
    "continent",
]  # keeps every part under the Hub preview limit (see schema.MAX_FILE_BYTES)


def status_expr() -> pl.Expr:
    """Final status of each photo: its attempt status, or the reason no image can be fetched."""
    url, status = pl.col("url"), pl.col("status")
    return (
        pl.when(status.is_not_null())
        .then(status)
        .when(url.str.starts_with("https://"))
        .then(pl.lit("not_attempted"))
        .when(url.str.starts_with("mapillary://"))
        .then(pl.lit("no_public_link_mapillary_key"))
        .when(url.str.starts_with("kartaview://"))
        .then(pl.lit("no_public_link_kartaview_key"))
        .otherwise(pl.lit("no_public_link_local_path"))
    )


def best_attempts(attempts: pl.DataFrame) -> pl.DataFrame:
    """One attempt per photo: the ok one when there is one, otherwise the first listed."""
    ranked = attempts.with_columns(is_ok=pl.col("status") == "ok").sort(
        "is_ok", descending=True, maintain_order=True
    )
    return ranked.unique(["platform", "photo_id"], keep="first", maintain_order=True).drop("is_ok")


def read_attempts(fs: HubFs, paths: list[str]) -> pl.DataFrame:
    """Attempts of every shard, with the shard that holds each one (`shard` = source/file name)."""
    frames = [
        pl.DataFrame(table).with_columns(shard=pl.lit(path.removeprefix("data/")))
        for table, path in zip(hub.read_each(fs, paths, ATTEMPT_COLUMNS), paths, strict=True)
    ]
    if not frames:
        return pl.DataFrame(
            schema={**dict.fromkeys(ATTEMPT_COLUMNS[:3], pl.String), "bytes": pl.Int64, "shard": pl.String}
        )
    return pl.concat(frames, how="vertical_relaxed")


def read_embedded(api: HubApi, fs: HubFs) -> pl.DataFrame:
    """(platform, photo_id) of every photo that has a SigLIP2 embedding, with embedded=True."""
    frames = [
        pl.DataFrame(table)
        for table in hub.read_each(fs, hub.list_files(api, "embeddings/"), ["platform", "photo_id"])
    ]
    if not frames:
        return pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, "embedded": pl.Boolean})
    keys = pl.concat(frames).unique(["platform", "photo_id"])
    return keys.with_columns(embedded=pl.lit(True))


def build_index(
    raw: pl.DataFrame,
    manifest: pl.DataFrame,
    ours: pl.DataFrame,
    attempts: pl.DataFrame,
    embedded: pl.DataFrame,
) -> pl.DataFrame:
    """Every photo of the source table, plus cluster-sample photos missing from it, with their status."""
    columns = [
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
        "url_expires",
    ]
    from_raw = raw.with_columns(origin=pl.lit("raw"), url_expires=pl.lit(None, dtype=pl.String))
    extra = manifest.join(raw.select("platform", "photo_id"), on=["platform", "photo_id"], how="anti")
    photos = pl.concat([from_raw.select(columns), extra.select(columns)], how="vertical_relaxed")
    photos = photos.with_columns(pl.col(REPEATED).cast(pl.Categorical))  # repeated text: far less memory
    photos = photos.join(ours, on=["platform", "photo_id"], how="left")
    photos = photos.join(
        manifest.select("platform", "photo_id", "cluster_id"), on=["platform", "photo_id"], how="left"
    )
    best = best_attempts(attempts).select("platform", "photo_id", "status", "bytes", "shard")
    photos = photos.join(best, on=["platform", "photo_id"], how="left")
    photos = photos.with_columns(pl.col("shard").cast(pl.Categorical))
    photos = photos.join(embedded, on=["platform", "photo_id"], how="left")
    return photos.with_columns(
        status=status_expr(),
        bytes=pl.col("bytes").fill_null(0),
        embedded=pl.col("embedded").fill_null(False),
    ).sort(["platform", "photo_id"])


def write_parts(index: pl.DataFrame, folder: Path) -> list[Path]:
    """Write the index as Parquet parts of INDEX_ROWS_PER_PART rows each."""
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for number, start in enumerate(range(0, index.height, INDEX_ROWS_PER_PART)):
        part = folder / f"part-{number:05d}.parquet"
        rows = index.slice(start, INDEX_ROWS_PER_PART)
        rows.with_columns(pl.selectors.categorical().cast(pl.String)).write_parquet(part, compression="zstd")
        parts.append(part)
    return parts


def run(api: HubApi, fs: HubFs, audit: Path, work: Path) -> pl.DataFrame:
    """Build the index from the audit inputs, the manifest and the shards on the Hub.

    The new parts and the deletion of the old parts the new index replaces go in ONE commit, so the Hub
    never shows a mix of the two indexes.
    """
    raw = normalize_raw(pl.read_parquet(audit / "raw" / "geo_space_cleaned.parquet", columns=RAW_COLUMNS))
    manifest = pl.read_parquet(work / "manifest.parquet")
    attempts = read_attempts(fs, hub.list_shards(api))
    index = build_index(raw, manifest, read_scene_ids(audit), attempts, read_embedded(api, fs))
    parts = write_parts(index, work / "index")
    names = {f"index/{part.name}" for part in parts}
    stale = [path for path in hub.list_files(api, INDEX_PREFIX) if path not in names]
    hub.commit(api, [(part, f"index/{part.name}") for part in parts], stale, "Update the photo index")
    return index


def main() -> None:
    token = hf_token()
    run(HfApi(token=token), HfFileSystem(token=token), audit_root(), work_root())


if __name__ == "__main__":
    main()
