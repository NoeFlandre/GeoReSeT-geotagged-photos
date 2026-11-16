"""Test batch: can the Mapillary Graph API give back the photos of the mapillary:// rows?

Samples N photos whose index status is no_public_link_mapillary_key, looks up each one's Mapillary image
URL in the source table (ananthu-data bucket, read only), asks the Graph API for a thumbnail URL, and
downloads it. Writes nothing to the Hub. Images go to OUT_DIR, and a JSON summary is printed.

Run (on a Grid'5000 CPU node, token file mode 600):
  MLY_TOKEN_FILE=~/georeset-mly-token python scripts/g5k/mapillary_test.py --n 50
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "NoeFlandre/GeoReSeT-geotagged-photos"
BUCKET = (
    "buckets/NoeFlandre/ananthu-data/ananthu-neptune/online/full_pipeline_output/geo_space_cleaned.parquet"
)
STATUS = "no_public_link_mapillary_key"
GRAPH = "https://graph.mapillary.com"
FIELDS = "id,thumb_1024_url,captured_at,creator,is_pano"


def index_sample(token: str, n: int, seed: int) -> pl.DataFrame:
    """n random mapillary photos with the no-public-link status, from the index parts on the Hub."""
    fs = HfFileSystem(token=token)
    paths = sorted(p for p in fs.ls(f"datasets/{REPO}/index", detail=False) if p.endswith(".parquet"))
    rows = []
    for path in paths:
        with fs.open(path, "rb") as handle:
            table = pq.read_table(handle, columns=["platform", "photo_id", "status"])
        part = pl.from_arrow(table).filter((pl.col("platform") == "mapillary") & (pl.col("status") == STATUS))
        rows.append(part)
        if sum(r.height for r in rows) >= 200_000:
            break
    pool = pl.concat(rows)
    return pool.sample(n=min(n, pool.height), seed=seed)


def source_urls(token: str, ids: list[str]) -> dict[str, str]:
    """Image_URL of each photo id in the source table, read from the bucket (three columns only)."""
    fs = HfFileSystem(token=token)
    with fs.open(BUCKET, "rb") as handle:
        table = pq.read_table(handle, columns=["Photo_ID", "Platform", "Image_URL"])
    wanted = set(ids)
    found = {}
    for photo_id, platform, url in zip(
        table["Photo_ID"].to_pylist(),
        table["Platform"].to_pylist(),
        table["Image_URL"].to_pylist(),
        strict=True,
    ):
        if platform == "mapillary" and str(photo_id) in wanted and str(photo_id) not in found:
            found[str(photo_id)] = url
    return found


def graph_thumb(token: str, image_id: str) -> dict:
    """The Graph API record of one image, with its 1024 px thumbnail URL."""
    query = urllib.parse.urlencode({"fields": FIELDS, "access_token": token})
    url = f"{GRAPH}/{image_id}?{query}"
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https host
        return json.loads(response.read())


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - the thumbnail URL from Graph
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("OUT_DIR", "mly-test")))
    args = parser.parse_args()
    token = Path(os.environ["MLY_TOKEN_FILE"]).expanduser().read_text().strip()
    hf_token = Path("~/.hf_token").expanduser().read_text().strip()
    os.environ.setdefault("HF_TOKEN", hf_token)
    args.out.mkdir(parents=True, exist_ok=True)

    sample = index_sample(hf_token, args.n, args.seed)
    ids = sample["photo_id"].to_list()
    urls = source_urls(hf_token, ids)
    print(f"sampled {len(ids)} ids; source URLs found for {len(urls)}", flush=True)
    print("example source URLs:", list(urls.values())[:3], flush=True)

    results = []
    for photo_id in ids:
        record = {"photo_id": photo_id, "source_url": urls.get(photo_id)}
        started = time.monotonic()
        try:
            info = graph_thumb(token, photo_id)
            record.update({k: info.get(k) for k in ("captured_at", "creator", "is_pano")})
            thumb = info.get("thumb_1024_url")
            if not thumb:
                record["error"] = "no thumb_1024_url"
            else:
                data = download(thumb)
                (args.out / f"{photo_id}.jpg").write_bytes(data)
                record["bytes"] = len(data)
        except urllib.error.HTTPError as error:
            record["error"] = f"http {error.code}"
        except Exception as error:  # noqa: BLE001 - the test records every failure
            record["error"] = f"{type(error).__name__}: {error}"
        record["seconds"] = round(time.monotonic() - started, 2)
        results.append(record)
        print(json.dumps(record), flush=True)

    ok = [r for r in results if "bytes" in r]
    summary = {
        "sampled": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r["error"] for r in results if "error" in r}),
        "median_seconds": sorted(r["seconds"] for r in results)[len(results) // 2] if results else None,
        "median_bytes": sorted(r["bytes"] for r in ok)[len(ok) // 2] if ok else None,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
