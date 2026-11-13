"""Fetch the photos of one source and store them as Parquet shards on the Hub.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.fetch --source mapillary --workers 16
Resumes from the Hub: photos already stored with status ok are skipped. Failed attempts are retried,
and the index keeps the ok row when a photo was stored after a failure.
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.download import fetch as download_one
from recovery.download import fetch_url
from recovery.hub import CommitBuffer
from recovery.schema import COLUMNS, SCHEMA, SHARD_IMAGE_BYTES, SOURCES, shard_name

CHUNK_ROWS = 2000  # downloads per barrier: fewer waits for the slowest one (about 250 MB in memory at most)
MANIFEST_SLICE_ROWS = 250_000  # manifest rows held as Python dicts at a time (a source can have 2.5M rows)
Downloader = Callable[[dict[str, Any], Path], dict[str, Any]]
_ATTRIBUTES = [name for name in COLUMNS if name not in ("image", "bytes")]


def pending(rows: list[dict[str, Any]], done: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """Rows of the manifest that are not stored yet."""
    return [r for r in rows if (r["platform"], r["photo_id"]) not in done]


def to_row(result: dict[str, Any]) -> dict[str, Any]:
    """One attempt as one row of a shard: image bytes when it succeeded, metadata always."""
    content = result["content"]
    image = (
        None
        if content is None
        else {"bytes": content, "path": f"{result['platform']}__{result['photo_id']}.{result['ext']}"}
    )
    row: dict[str, Any] = {"image": image, "bytes": 0 if content is None else len(content)}
    row.update({name: result.get(name) for name in _ATTRIBUTES})
    return row


def write_shard(rows: list[dict[str, Any]], path: Path) -> None:
    """Write attempts as one Parquet file with the Hugging Face features in its metadata."""
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")


def _fetch_chunk(
    chunk: list[dict[str, Any]], source: str, tmp_dir: Path, workers: int, download: Downloader
) -> list[dict[str, Any]]:
    items = [{**row, "fetch_url": fetch_url(source, row["url"])} for row in chunk]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda item: download(item, tmp_dir), items))


def _size(result: dict[str, Any]) -> int:
    return len(result["content"] or b"")


def cut_shards(
    results: list[dict[str, Any]], budget: int
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split results into shards of at least `budget` image bytes. Returns them and the unfinished rest."""
    shards: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for result in results:
        current.append(result)
        size += _size(result)
        if size >= budget:
            shards.append(current)
            current, size = [], 0
    return shards, current


def _store(
    results: list[dict[str, Any]], source: str, number: int, shard_dir: Path, publish: CommitBuffer
) -> None:
    """Write one shard to disk and stage it for the next commit."""
    local = shard_dir / shard_name(number)
    write_shard([to_row(r) for r in results], local)
    publish.add(local, hub.repo_path(source, number))


def run_source(
    source: str,
    rows: list[dict[str, Any]],
    *,
    first_shard: int,
    workers: int,
    work: Path,
    download: Downloader,
    publish: CommitBuffer,
) -> int:
    """Fetch `rows` and store them in shards of SHARD_IMAGE_BYTES, as the photos arrive.

    A shard is written and staged as soon as it is full, so memory holds one chunk of downloads at a time.
    Returns the number of shards written. The last batch is committed before returning.
    """
    shard_dir = work / "shards" / source
    tmp_dir = work / "tmp" / source
    shard_dir.mkdir(parents=True, exist_ok=True)
    buffer: list[dict[str, Any]] = []
    written = 0
    for offset in range(0, len(rows), CHUNK_ROWS):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        buffer.extend(_fetch_chunk(rows[offset : offset + CHUNK_ROWS], source, tmp_dir, workers, download))
        full, buffer = cut_shards(buffer, SHARD_IMAGE_BYTES)
        for results in full:
            _store(results, source, first_shard + written, shard_dir, publish)
            written += 1
    if buffer:
        _store(buffer, source, first_shard + written, shard_dir, publish)
        written += 1
    publish.flush()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return written


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    token = hf_token()
    api = HfApi(token=token)
    done, paths = hub.stored_photos(api, HfFileSystem(token=token), args.source)
    rows = (
        pl.scan_parquet(work_root() / "manifest.parquet").filter(pl.col("platform") == args.source).collect()
    )
    print(f"{args.source}: {len(done)} stored, {len(rows) - len(done)} to fetch at most", flush=True)
    publish = CommitBuffer(api, f"{args.source}: new shards")
    first = hub.next_shard_number(paths)
    for start in range(0, rows.height, MANIFEST_SLICE_ROWS):
        todo = pending(rows.slice(start, MANIFEST_SLICE_ROWS).to_dicts(), done)
        first += run_source(
            args.source,
            todo,
            first_shard=first,
            workers=args.workers,
            work=work_root(),
            download=download_one,
            publish=publish,
        )


if __name__ == "__main__":
    main()
