"""Capped fetch of Mapillary photos that the source table lists only as mapillary://<id>.

Each photo is asked for through the official Graph API with the app's access token: its 1024 px thumbnail
URL first, then the image. At most one request starts every MIN_INTERVAL_S seconds, across all threads.
A 429 or a 5xx waits and tries again. The photos are a fixed random sample (SEED) of those not stored yet.

Photos that come back ok, and photos refused for good (403, 404, 410), are stored in data/mapillary/ as
Parquet shards in the dataset schema. Other failures are not stored, so a later run can try them again.

Run:  MLY_TOKEN_FILE=... HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos mapillary-fetch --limit 2000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from georeset_photos import hub
from georeset_photos.config import hf_token, work_root
from georeset_photos.hub import CommitBuffer, HubApi, HubFs
from georeset_photos.schema import SCHEMA

SOURCE = "mapillary"
MLY_PREFIX = "mapillary://"
GRAPH = "https://graph.mapillary.com"
BUCKET_FILE = (
    "buckets/NoeFlandre/ananthu-data/ananthu-neptune/online/full_pipeline_output/geo_space_cleaned.parquet"
)
SOURCE_COLUMNS = [
    "Platform",
    "Image_URL",
    "Latitude",
    "Longitude",
    "Captured_At",
    "License",
    "country",
    "continent",
]
TOKEN_FILE = Path("~/.config/georeset/mapillary_token")
SEED = 0
LIMIT = 2000
PHOTOS_PER_SHARD = 400
WORKERS = 4
MIN_INTERVAL_S = 0.5  # one request starts at most this often, across all threads
RETRY_WAIT_S = 30
RETRIES = 3
TIMEOUT_S = 60
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
REFUSED = frozenset({403, 404, 410})
_EXPIRES = re.compile(r"[?&]oe=([0-9A-Fa-f]+)")  # the same pattern as manifest.py


class Throttle:
    """Starts requests no faster than one every `interval` seconds, whichever thread asks."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        """Wait for the next request slot."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._interval
        time.sleep(max(0.0, start - now))


def candidates(table: pa.Table) -> pl.DataFrame:
    """The Mapillary rows listed as mapillary://<id>: one per photo id, the id as `photo_id`, sorted."""
    frame = pl.DataFrame(table).filter(
        (pl.col("Platform") == SOURCE) & pl.col("Image_URL").str.starts_with(MLY_PREFIX)
    )
    frame = frame.with_columns(photo_id=pl.col("Image_URL").str.strip_prefix(MLY_PREFIX))
    return frame.unique("photo_id", keep="first", maintain_order=True).sort("photo_id")


def choose(frame: pl.DataFrame, stored: set[str], limit: int) -> pl.DataFrame:
    """Up to `limit` photos not stored yet: a fixed random sample, in id order."""
    fresh = frame.filter(~pl.col("photo_id").is_in(sorted(stored)))
    if fresh.height <= limit:
        return fresh
    picked = sorted(random.Random(SEED).sample(range(fresh.height), limit))  # noqa: S311 - a fixed sample, not security
    return fresh.with_row_index("row").filter(pl.col("row").is_in(picked)).drop("row")


def graph_thumb_url(token: str, photo_id: str) -> str:
    """The 1024 px thumbnail URL of one image, from the Graph API."""
    query = urllib.parse.urlencode({"fields": "id,thumb_1024_url", "access_token": token})
    with urllib.request.urlopen(f"{GRAPH}/{photo_id}?{query}", timeout=TIMEOUT_S) as response:  # noqa: S310
        return str(json.loads(response.read())["thumb_1024_url"])


def image_bytes(url: str) -> bytes:
    """The bytes of a thumbnail URL returned by the Graph API."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310
        return bytes(response.read())


def _retryable(error: urllib.error.URLError | TimeoutError, attempt: int) -> bool:
    """True when a failed attempt may be tried again: a 429 or 5xx, or a network error, before the last."""
    if attempt == RETRIES:
        return False
    if isinstance(error, urllib.error.HTTPError):
        return error.code in RETRY_CODES
    return True


def _call[T](function: Callable[..., T], *args: Any) -> T:
    """Run one request. A 429 or 5xx, or a network error, waits and tries again; other errors are raised."""
    for attempt in range(1, RETRIES + 1):
        try:
            return function(*args)
        except (urllib.error.URLError, TimeoutError) as error:
            if not _retryable(error, attempt):
                raise
        time.sleep(RETRY_WAIT_S)
    raise RuntimeError("unreachable")


def fetch_photo(token: str, photo_id: str, throttle: Throttle) -> dict[str, Any] | None:
    """The result of one photo: status ok with its bytes, or a refusal for good. None: failed for now."""
    try:
        throttle.wait()
        url = _call(graph_thumb_url, token, photo_id)
        throttle.wait()
        return {"status": "ok", "data": _call(image_bytes, url), "fetch_url": url}
    except urllib.error.HTTPError as error:
        if error.code in REFUSED:
            return {"status": f"http_{error.code}", "data": None, "fetch_url": None}
        return None
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
        return None


def _expiry(url: str | None) -> str | None:
    """The expiry of a signed link as hex Unix time (its oe parameter), as the other shards store it."""
    match = _EXPIRES.search(url or "")
    return match.group(1) if match else None


def row_of(source: dict[str, Any], photo_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """One row of a shard in the dataset schema, from the source row and the fetch result."""
    data = result["data"]
    return {
        "image": None if data is None else {"bytes": data, "path": f"{SOURCE}__{photo_id}.jpg"},
        "origin": "raw",
        "platform": SOURCE,
        "photo_id": photo_id,
        "status": result["status"],
        "url": f"{MLY_PREFIX}{photo_id}",
        "fetch_url": result["fetch_url"],
        "bytes": None if data is None else len(data),
        "lat": source["Latitude"],
        "lon": source["Longitude"],
        "captured_at": source["Captured_At"],
        "license": source["License"],
        "country": source["country"],
        "continent": source["continent"],
        "scene_id": None,
        "cluster_id": None,
        "url_expires": _expiry(result["fetch_url"]),
    }


def read_source(fs: HubFs) -> pa.Table:
    """The source-table columns this fetch needs, read from the ananthu-data bucket."""
    with fs.open(BUCKET_FILE, "rb") as handle:
        return pq.read_table(handle, columns=SOURCE_COLUMNS)


def run(api: HubApi, fs: HubFs, token: str, limit: int, work: Path, table: pa.Table) -> dict[str, Any]:
    """Fetch the chosen photos and store them as shards. Returns the counts of the run."""
    stored, _ = hub.stored_photos(api, fs, SOURCE)
    stored_ids = {photo_id for platform, photo_id in stored if platform == SOURCE}
    chosen = choose(candidates(table), stored_ids, limit)
    sources = chosen.select("photo_id", *SOURCE_COLUMNS).to_dicts()
    throttle = Throttle(MIN_INTERVAL_S)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda s: fetch_photo(token, s["photo_id"], throttle), sources))

    rows = [
        row_of(source, source["photo_id"], result)
        for source, result in zip(sources, results, strict=True)
        if result is not None
    ]
    _store(api, work, rows)
    return _counts(sources, rows)


def _store(api: HubApi, work: Path, rows: list[dict[str, Any]]) -> None:
    """Write the rows as new shards of PHOTOS_PER_SHARD photos and commit them."""
    number = hub.next_shard_number(hub.list_shards(api, SOURCE))
    buffer = CommitBuffer(api, f"{SOURCE} photos, capped fetch", limit=hub.COMMIT_BYTES)
    for start in range(0, len(rows), PHOTOS_PER_SHARD):
        local = work / hub.repo_path(SOURCE, number)
        hub.write_parquet(pa.Table.from_pylist(rows[start : start + PHOTOS_PER_SHARD], schema=SCHEMA), local)
        buffer.add(local, hub.repo_path(SOURCE, number))
        number += 1
    buffer.flush()


def _counts(sources: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The counts of a run: photos chosen, stored ok, refused for good, left for later, and shards written."""
    statuses = [r["status"] for r in rows]
    return {
        "chosen": len(sources),
        "stored_ok": statuses.count("ok"),
        "refused_for_good": len(statuses) - statuses.count("ok"),
        "not_stored_retry_later": len(sources) - len(rows),
        "shards_written": -(-len(rows) // PHOTOS_PER_SHARD),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m georeset_photos mapillary-fetch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--limit", type=int, default=LIMIT, help="photos to ask for in this run")
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: download the Mapillary sample through the Graph API."""
    args = _parser().parse_args(argv)
    token_path = Path(os.environ.get("MLY_TOKEN_FILE", TOKEN_FILE)).expanduser()
    token = token_path.read_text(encoding="utf-8").strip()
    hub_token = hf_token()
    api, fs = HfApi(token=hub_token), HfFileSystem(token=hub_token)
    table = read_source(fs)
    print(json.dumps(run(api, fs, token, args.limit, work_root(), table)), flush=True)


if __name__ == "__main__":
    main()
