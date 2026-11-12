"""Download photos from the manifest, pack them in tar shards, upload each shard to the dataset.

Dataset: https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos (private)

Layout in the dataset
  photos/<source>/shard-00000.tar     members: <platform>__<photo_id>.<ext>
  results/<source>.jsonl              one line per attempted photo (status, bytes, shard, member)

Resumable: photos already marked ok in results/<source>.jsonl (local copy) are skipped.

Usage:
    RECOVERY_ROOT=... HF_TOKEN=... python recovery/fetch_photos.py --source mapillary --workers 16
Sources: mapillary (signed fbcdn links, expire 2026-11-16), inaturalist (medium size), kartaview, flickr.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi

REPO = "NoeFlandre/GeoReSeT-geotagged-photos"
UA = "GeoReSeT-photo-recovery/1.0 (research dataset audit)"
ROOT = Path(os.environ.get("RECOVERY_ROOT", "recovery_work"))
SHARD_SIZE = 1000


def fetch_url(source: str, url: str) -> str:
    """inaturalist: the S3 original is 1.3 MB; medium (about 100 KB) is what we keep."""
    if source == "inaturalist":
        return re.sub(r"/(square|small|medium|large|original)\.(jpg|jpeg|png)$", "/medium.jpg", url)
    return url


def download(item: dict, staging: Path, max_retries: int = 6) -> dict:
    url = item["fetch_url"]
    base = f"{item['platform']}__{item['photo_id']}"
    last = None
    for attempt in range(max_retries):
        tmp = staging / f"{base}.part"
        cmd = ["curl", "-sS", "-L", "-m", "90", "-A", UA, "-o", str(tmp),
               "-w", "%{http_code} %{content_type}", url]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            last = f"curl_{proc.returncode}"
        else:
            code, _, ctype = proc.stdout.partition(" ")
            if code == "200" and tmp.exists() and tmp.stat().st_size > 0:
                ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(ctype.strip(), "jpg")
                final = staging / f"{base}.{ext}"
                tmp.rename(final)
                return {**item, "status": "ok", "bytes": final.stat().st_size, "member": final.name}
            last = f"http_{code}"
            if code in ("404", "403", "410"):
                break
        tmp.unlink(missing_ok=True)
        time.sleep(min(60, 2 ** attempt * 2))  # back off on 429 and transient errors
    return {**item, "status": last or "error", "bytes": 0, "member": None}


def pack(staging: Path, out_tar: Path) -> None:
    with tarfile.open(out_tar, "w") as tf:
        for f in sorted(staging.iterdir()):
            tf.add(f, arcname=f.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["mapillary", "inaturalist", "kartaview", "flickr"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many photos (0 = all)")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    src_map = {"mapillary": ("mapillary", None), "inaturalist": ("inaturalist", None),
               "kartaview": ("kartaview", None), "flickr": ("flickr", None)}
    platform = src_map[args.source][0]
    manifest = pl.read_parquet(ROOT / "manifest.parquet").filter(pl.col("platform") == platform)
    if args.source == "mapillary":
        manifest = manifest.filter(pl.col("url").str.contains("fbcdn"))
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_file = res_dir / f"{args.source}.jsonl"
    done = set()
    if res_file.exists():
        for line in res_file.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "ok":
                done.add((r["platform"], r["photo_id"]))
    todo = [r for r in manifest.iter_rows(named=True) if (r["platform"], r["photo_id"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.source}: {len(done)} done, {len(todo)} to fetch", flush=True)

    api = HfApi() if not args.no_upload else None
    shard_no = 0
    for line in (res_file.read_text().splitlines() if res_file.exists() else []):
        sh = json.loads(line).get("shard")
        if sh:
            shard_no = max(shard_no, int(sh.split("-")[1].split(".")[0]) + 1)  # never reuse an uploaded shard name
    for start in range(0, len(todo), SHARD_SIZE):
        chunk = todo[start:start + SHARD_SIZE]
        staging = ROOT / "staging" / args.source
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        items = [{**r, "fetch_url": fetch_url(args.source, r["url"])} for r in chunk]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(lambda it: download(it, staging), items))
        shard_name = f"shard-{shard_no:05d}.tar"
        shard_dir = ROOT / "shards" / args.source
        shard_dir.mkdir(parents=True, exist_ok=True)
        tar_path = shard_dir / shard_name
        pack(staging, tar_path) if any(r["status"] == "ok" for r in results) else None
        with res_file.open("a") as fh:
            for r in results:
                fh.write(json.dumps({"source": args.source, "platform": r["platform"], "photo_id": r["photo_id"],
                                     "url": r["url"], "fetch_url": r["fetch_url"], "status": r["status"],
                                     "bytes": r["bytes"], "shard": shard_name if r["status"] == "ok" else None,
                                     "member": r["member"], "scene_id": r.get("scene_id"),
                                     "lat": r["lat"], "lon": r["lon"], "captured_at": r["captured_at"],
                                     "license": r["license"], "country": r["country"]}) + "\n")
        ok = sum(r["status"] == "ok" for r in results)
        print(f"{args.source} {shard_name}: {ok}/{len(results)} ok, {tar_path.stat().st_size if tar_path.exists() else 0} bytes", flush=True)
        if api and tar_path.exists():
            api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=f"photos/{args.source}/{shard_name}",
                            repo_id=REPO, repo_type="dataset", commit_message=f"{args.source} {shard_name}")
            api.upload_file(path_or_fileobj=str(res_file), path_in_repo=f"results/{args.source}.jsonl",
                            repo_id=REPO, repo_type="dataset", commit_message=f"results {args.source} {shard_name}")
            tar_path.unlink()  # keep local disk small; the tar is on the Hub
        shutil.rmtree(staging, ignore_errors=True)
        shard_no += 1


if __name__ == "__main__":
    main()
