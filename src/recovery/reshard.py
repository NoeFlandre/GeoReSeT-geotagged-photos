"""Split every Parquet file of a source above MAX_FILE_BYTES into smaller files with the same rows.

For each group of big files (about COMMIT_BYTES of pieces):
  1. stage the pieces locally and check that their row counts add up to each original;
  2. commit the pieces and delete the originals in ONE atomic commit: either both happen or neither does.
Nothing is lost: an original is only removed in the same commit that adds all its rows back.

Run it for one source at a time, when no download writes to that source:
    AUDIT_ROOT=... RECOVERY_ROOT=... HF_TOKEN=... python -m recovery.reshard --source kartaview
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import COMMIT_BYTES, HubApi, HubFs
from recovery.schema import MAX_FILE_BYTES, SHARD_IMAGE_BYTES, SOURCES


@dataclass(frozen=True)
class Staged:
    """One original file and the local pieces that replace it."""

    original: str
    rows: int
    pieces: tuple[tuple[Path, str], ...]  # (local file, repo path)


def split_offsets(sizes: list[int], budget: int) -> list[tuple[int, int]]:
    """(start, length) of consecutive pieces. A piece closes once its sizes reach `budget`."""
    pieces: list[tuple[int, int]] = []
    start = total = 0
    for i, size in enumerate(sizes):
        total += size
        if total >= budget:
            pieces.append((start, i + 1 - start))
            start, total = i + 1, 0
    if start < len(sizes):
        pieces.append((start, len(sizes) - start))
    return pieces


def stage_file(fs: HubFs, path: str, numbers: Iterator[int], work: Path, budget: int) -> Staged:
    """Write the pieces of one original to local files. Nothing is sent yet."""
    source = path.split("/")[1]
    table = hub.read_table(fs, path)
    pieces = []
    for start, length in split_offsets(table["bytes"].to_pylist(), budget):
        repo_path = hub.repo_path(source, next(numbers))
        local = work / "reshard" / Path(repo_path).name
        local.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.slice(start, length), local, compression="zstd")
        pieces.append((local, repo_path))
    return Staged(path, table.num_rows, tuple(pieces))


def check_staged(group: list[Staged]) -> None:
    """Refuse to commit unless the local pieces of every original add up to its row count."""
    for entry in group:
        rows = sum(pq.ParquetFile(local).metadata.num_rows for local, _ in entry.pieces)
        if rows != entry.rows:
            raise RuntimeError(f"{entry.original}: staged pieces hold {rows} rows, expected {entry.rows}")


def publish(api: HubApi, source: str, group: list[Staged]) -> list[str]:
    """Check, then commit the pieces and delete the originals in one commit. Returns the originals."""
    check_staged(group)
    adds = [piece for entry in group for piece in entry.pieces]
    originals = [entry.original for entry in group]
    try:
        hub.commit(
            api, adds, originals, f"reshard {source}: replace {len(originals)} big files by smaller ones"
        )
    finally:  # on success the pieces are on the Hub; on failure they are discarded and the originals stay
        for local, _ in adds:
            local.unlink(missing_ok=True)
    return originals


def _staged_bytes(entry: Staged) -> int:
    return sum(local.stat().st_size for local, _ in entry.pieces)


def _groups(
    fs: HubFs, paths: list[str], numbers: Iterator[int], work: Path, budget: int, commit_bytes: int
) -> Iterator[list[Staged]]:
    """Stage the originals in groups of about `commit_bytes` of pieces, one group per commit."""
    group: list[Staged] = []
    staged = 0
    for path in paths:
        entry = stage_file(fs, path, numbers, work, budget)
        group.append(entry)
        staged += _staged_bytes(entry)
        if staged >= commit_bytes:
            yield group
            group, staged = [], 0
    if group:
        yield group


def reshard_source(
    api: HubApi,
    fs: HubFs,
    source: str,
    work: Path,
    *,
    max_bytes: int = MAX_FILE_BYTES,
    budget: int = SHARD_IMAGE_BYTES,
    commit_bytes: int = COMMIT_BYTES,
) -> list[str]:
    """Re-shard every file of `source` above `max_bytes`. Returns the originals replaced."""
    shards = hub.list_shards(api, source)
    oversized = [p for p in shards if hub.file_size(fs, p) > max_bytes]
    numbers = itertools.count(hub.next_shard_number(shards))
    groups = _groups(fs, oversized, numbers, work, budget, commit_bytes)
    return [original for group in groups for original in publish(api, source, group)]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, choices=SOURCES)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    source = _parser().parse_args(argv).source
    token = hf_token()
    replaced = reshard_source(HfApi(token=token), HfFileSystem(token=token), source, work_root())
    print(f"{source}: {len(replaced)} files re-sharded", flush=True)


if __name__ == "__main__":
    main()
