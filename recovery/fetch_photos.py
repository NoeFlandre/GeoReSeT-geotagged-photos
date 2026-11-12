"""Download photos from the manifest and store them as Parquet shards on the Hub.

Dataset: https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos (private)

Layout in the dataset (all Parquet)
  data/<source>/shard-00000.parquet   1000 attempts per shard: image bytes (Image feature) + metadata + status

Resumable: photos already stored with status "ok" are read from the Hub and skipped. Failed attempts are
retried on the next run, and the index builder keeps the ok row.

Usage (token only in the environment):
    HF_TOKEN=... RECOVERY_ROOT=/path/to/work python recovery/fetch_photos.py --source mapillary --workers 16
    add --no-upload to keep shards local (testing)
"""

import argparse
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from common import REPO, SCHEMA, SOURCES, hub_state

UA = "GeoReSeT-photo-recovery/1.0 (research dataset audit)"
ROOT = Path(os.environ.get("RECOVERY_ROOT", "recovery_work"))
SHARD_SIZE = 1000


_INAT_SIZE = re.compile(r"/(square|small|medium|large|original)\.(jpg|jpeg|png)$")


def fetch_url(source: str, url: str) -> str:
    """iNaturalist: the S3 original is about 1.3 MB, the medium size (about 100 KB) is what we keep."""
    return _INAT_SIZE.sub("/medium.jpg", url) if source == "inaturalist" else url


def download(item: dict, tmp_dir: Path, max_retries: int = 6) -> dict:
    url = item["fetch_url"]
    last = "error"
    for attempt in range(max_retries):
        tmp = tmp_dir / f"{item['platform']}__{item['photo_id']}.part"
        cmd = ["curl", "-sS", "-L", "-m", "90", "-A", UA, "-o", str(tmp), "-w", "%{http_code} %{content_type}", url]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            last = f"curl_{proc.returncode}"
        else:
            code, _, ctype = proc.stdout.partition(" ")
            if code == "200" and tmp.exists() and tmp.stat().st_size > 0:
                data = tmp.read_bytes()
                tmp.unlink()
                ext = {"image/png": "png", "image/webp": "webp"}.get(ctype.strip(), "jpg")
                return {**item, "status": "ok", "content": data, "ext": ext}
            last = f"http_{code}"
            if code in ("404", "403", "410"):
                tmp.unlink(missing_ok=True)
                break
        tmp.unlink(missing_ok=True)
        time.sleep(min(60, 2 ** attempt * 2))  # back off on 429 and transient errors
    return {**item, "status": last, "content": None, "ext": None}


def to_row(r: dict) -> dict:
    name = f"{r['platform']}__{r['photo_id']}.{r['ext'] or 'jpg'}"
    image = {"bytes": r["content"], "path": name} if r["content"] is not None else None
    return {
        "image": image, "origin": r["origin"], "platform": r["platform"], "photo_id": r["photo_id"],
        "status": r["status"], "url": r["url"], "fetch_url": r["fetch_url"],
        "bytes": len(r["content"]) if r["content"] is not None else 0,
        "lat": r["lat"], "lon": r["lon"], "captured_at": r["captured_at"], "license": r["license"],
        "country": r["country"], "continent": r["continent"],
        "scene_id": r.get("scene_id"), "cluster_id": r.get("cluster_id"), "url_expires": r.get("url_expires"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=list(SOURCES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many photos (0 = all)")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")

    manifest = pl.read_parquet(ROOT / "manifest.parquet").filter(pl.col("platform") == SOURCES[args.source])
    if args.source == "mapillary":
        manifest = manifest.filter(pl.col("url").str.contains("fbcdn"))
    if args.no_upload:
        done, next_no = set(), 0
    else:
        done, next_no = hub_state(token, args.source)
    todo = [r for r in manifest.iter_rows(named=True) if (r["platform"], r["photo_id"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.source}: {len(done)} stored, {len(todo)} to fetch, next shard {next_no}", flush=True)

    api = None if args.no_upload else HfApi(token=token)
    shard_dir = ROOT / "shards" / args.source
    shard_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), SHARD_SIZE):
        chunk = todo[start:start + SHARD_SIZE]
        tmp_dir = ROOT / "tmp" / args.source
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        items = [{**r, "fetch_url": fetch_url(args.source, r["url"]),
                  "origin": r["source"]} for r in chunk]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(lambda it: download(it, tmp_dir), items))
        rows = [to_row(r) for r in results]
        name = f"shard-{next_no:05d}.parquet"
        path = shard_dir / name
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")
        ok = sum(r["status"] == "ok" for r in results)
        print(f"{args.source} {name}: {ok}/{len(results)} ok, {path.stat().st_size} bytes", flush=True)
        if api is not None:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=f"data/{args.source}/{name}",
                            repo_id=REPO, repo_type="dataset", commit_message=f"{args.source} {name}")
            path.unlink()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        next_no += 1


if __name__ == "__main__":
    main()
