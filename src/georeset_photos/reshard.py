"""Split every Parquet file of a source above MAX_FILE_BYTES into smaller files with the same rows.

The data file of a shard is split by rows. Its captions and embeddings files (same name, in the captions and
embeddings folders) are split by the photos of each piece, so every piece keeps the captions and embeddings of
its own photos. The index rows that name a moved photo get the new shard name.

For each group of big files (about COMMIT_BYTES of pieces):
  1. stage the pieces locally and check that their row counts add up to each original;
  2. commit the pieces, the split captions and embeddings, the rewritten index parts, and the deletion of the
     originals in ONE atomic commit: either all of it happens or none of it does.
Nothing is lost: an original is only removed in the same commit that adds all its rows back.

Run it for one source at a time, when no download writes to that source:
    AUDIT_ROOT=... RECOVERY_ROOT=... HF_TOKEN=... python -m georeset_photos reshard --source flickr
"""

from __future__ import annotations

import argparse
import io
import threading
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos import hub, layout
from georeset_photos.config import work_root
from georeset_photos.hub import COMMIT_BYTES, HubApi, HubFs
from georeset_photos.index import INDEX_PREFIX
from georeset_photos.schema import (
    ALL_SOURCES,
    MAX_FILE_BYTES,
    SHARD_IMAGE_BYTES,
    split_offsets,
)

COMPANION_FOLDERS = ("captions", "embeddings")
STAGE_WORKERS = 8  # originals staged at the same time: downloads and uploads overlap
SOURCE_CHOICES = ALL_SOURCES


@dataclass(frozen=True)
class Companion:
    """The captions or embeddings of one original, split by the photos of each piece."""

    original: str
    rows: int
    pieces: tuple[tuple[Path, str], ...]


@dataclass(frozen=True)
class Staged:
    """One original file and the local pieces that replace it.

    `homes` gives the shard each photo of the original moves to, as (photo_id, "source/shard-NNNNN.parquet").
    """

    original: str
    rows: int
    pieces: tuple[tuple[Path, str], ...]
    companions: tuple[Companion, ...] = ()
    homes: tuple[tuple[str, str], ...] = ()


def _split_companion(fs: HubFs, original: str, pieces: list[tuple[str, set[str]]], work: Path) -> Companion:
    """Write one captions or embeddings file as pieces: each piece keeps the rows of its photos."""
    table = hub.read_table(fs, original)
    split = []
    for repo_path, photos in pieces:
        rows = pl.DataFrame(table).filter(pl.col("photo_id").is_in(sorted(photos))).to_arrow()
        piece = f"{Path(original).parent.as_posix()}/{Path(repo_path).name}"
        split.append((hub.stage(rows, work, "reshard", layout.flat(piece)), piece))
    return Companion(original, table.num_rows, tuple(split))


def _stage_pieces(
    table: pa.Table, source: str, budget: int, numbers: Iterator[int], work: Path
) -> tuple[list[tuple[Path, str]], list[tuple[str, set[str]]], list[tuple[str, str]]]:
    """Write the pieces of one original locally.

    Returns the staged pieces, the photos of each piece and the repo path of each photo's new home.
    """
    photo_ids = table["photo_id"].to_pylist()
    pieces, photos_of_piece, homes = [], [], []
    for start, length in split_offsets(table["bytes"].to_pylist(), budget):
        repo_path = hub.repo_path(source, next(numbers))
        piece = table.slice(start, length)
        pieces.append((hub.stage(piece, work, "reshard", Path(repo_path).name), repo_path))
        ids = photo_ids[start : start + length]
        photos_of_piece.append((repo_path, set(ids)))
        homes.extend((photo, repo_path.removeprefix("data/")) for photo in ids)
    return pieces, photos_of_piece, homes


def _companions(
    fs: HubFs,
    path: str,
    source: str,
    photos_of_piece: list[tuple[str, set[str]]],
    work: Path,
    companions: frozenset[str],
) -> tuple[Companion, ...]:
    """The companion files of one original (the captions and embeddings that are in `companions`), split."""
    name = Path(path).name
    return tuple(
        _split_companion(fs, original, photos_of_piece, work)
        for folder in COMPANION_FOLDERS
        for original in (f"{prefix}{name}" for prefix in layout.source_folders(folder, source))
        if original in companions
    )


def stage_file(
    fs: HubFs,
    path: str,
    numbers: Iterator[int],
    work: Path,
    budget: int,
    companions: frozenset[str] = frozenset(),
) -> Staged:
    """Write the pieces of one original, and of its captions and embeddings, locally. Nothing is sent yet."""
    source = path.split("/")[1]
    table = hub.read_table(fs, path)
    pieces, photos_of_piece, homes = _stage_pieces(table, source, budget, numbers, work)
    split = _companions(fs, path, source, photos_of_piece, work, companions)
    return Staged(path, table.num_rows, tuple(pieces), split, tuple(homes))


def _check_rows(original: str, rows: int, pieces: Iterable[tuple[Path, str]]) -> None:
    staged = sum(pq.ParquetFile(local).metadata.num_rows for local, _ in pieces)
    if staged != rows:
        raise RuntimeError(f"{original}: staged pieces hold {staged} rows, expected {rows}")


def check_staged(group: list[Staged]) -> None:
    """Refuse to commit unless the pieces of every original and of its companions add up to its rows."""
    for entry in group:
        _check_rows(entry.original, entry.rows, entry.pieces)
        for companion in entry.companions:
            _check_rows(companion.original, companion.rows, companion.pieces)


def index_parts(
    api: HubApi, fs: HubFs, moves: dict[tuple[str, str], str], work: Path
) -> list[tuple[Path, str]]:
    """The index parts that name a moved photo, rewritten with its new shard: (local file, repo path)."""
    mapping = pl.DataFrame(
        {
            "shard": pl.Series([shard for shard, _ in moves], dtype=pl.String),
            "photo_id": pl.Series([photo for _, photo in moves], dtype=pl.String),
            "new_shard": pl.Series(list(moves.values()), dtype=pl.String),
        }
    )
    adds = []
    for path in hub.list_files(api, INDEX_PREFIX):
        frame = pl.read_parquet(io.BytesIO(hub.read_bytes(fs, path))).with_columns(
            pl.col("shard").cast(pl.String), pl.col("photo_id").cast(pl.String)
        )
        joined = frame.join(mapping, on=["shard", "photo_id"], how="left")
        if joined["new_shard"].is_null().all():
            continue
        moved = joined.with_columns(shard=pl.coalesce("new_shard", "shard")).drop("new_shard")
        local = work / "reshard" / f"index-{Path(path).name}"
        local.parent.mkdir(parents=True, exist_ok=True)
        moved.write_parquet(local)
        adds.append((local, path))
    return adds


def _moves(group: list[Staged]) -> dict[tuple[str, str], str]:
    """The new shard of every photo of the group, keyed by (old shard, photo_id)."""
    return {
        (entry.original.removeprefix("data/"), photo): shard
        for entry in group
        for photo, shard in entry.homes
    }


def _pieces(group: list[Staged]) -> list[tuple[Path, str]]:
    """Every local piece of the group: data pieces and companion pieces."""
    return [
        piece
        for entry in group
        for piece in (*entry.pieces, *(p for companion in entry.companions for p in companion.pieces))
    ]


def _originals(group: list[Staged]) -> list[str]:
    """Every file of the group that the commit deletes: data originals and companion originals."""
    companions = [companion.original for entry in group for companion in entry.companions]
    return [entry.original for entry in group] + companions


def publish(api: HubApi, fs: HubFs, source: str, group: list[Staged], work: Path) -> list[str]:
    """Check, then commit the pieces, the companions, the index and the deletions in one commit.

    Returns the originals.
    """
    check_staged(group)
    adds = [*_pieces(group), *index_parts(api, fs, _moves(group), work)]
    try:
        hub.commit(
            api, adds, _originals(group), f"reshard {source}: replace {len(group)} big files by smaller ones"
        )
    finally:
        for local, _ in adds:
            local.unlink(missing_ok=True)
    return [entry.original for entry in group]


def _staged_bytes(entry: Staged) -> int:
    pieces = [*entry.pieces, *(piece for companion in entry.companions for piece in companion.pieces)]
    return sum(local.stat().st_size for local, _ in pieces)


class _Numbers:
    """Shard numbers handed out in order, safely from several threads."""

    def __init__(self, start: int) -> None:
        self._next = start
        self._lock = threading.Lock()

    def __iter__(self) -> _Numbers:
        return self

    def __next__(self) -> int:
        with self._lock:
            number = self._next
            self._next += 1
            return number


def _groups(
    fs: HubFs,
    paths: list[str],
    numbers: Iterator[int],
    work: Path,
    budget: int,
    commit_bytes: int,
    companions: frozenset[str],
    workers: int,
) -> Iterator[list[Staged]]:
    """Stage the originals in groups of about `commit_bytes` of pieces, one group per commit.

    `workers` originals are staged at a time, in chunks, so the local disk holds one chunk at most.
    """
    group: list[Staged] = []
    staged = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), workers):
            chunk = paths[start : start + workers]
            for entry in pool.map(lambda p: stage_file(fs, p, numbers, work, budget, companions), chunk):
                group.append(entry)
                staged += _staged_bytes(entry)
                if staged >= commit_bytes:
                    yield group
                    group, staged = [], 0
    if group:
        yield group


def _companion_paths(api: HubApi, source: str) -> frozenset[str]:
    """The captions and embeddings files of a source."""
    return frozenset(
        path
        for folder in COMPANION_FOLDERS
        for prefix in layout.source_folders(folder, source)
        for path in hub.list_files(api, prefix)
    )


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
    companions = _companion_paths(api, source)
    numbers = _Numbers(hub.next_shard_number(shards))
    groups = _groups(fs, oversized, numbers, work, budget, commit_bytes, companions, STAGE_WORKERS)
    return [original for group in groups for original in publish(api, fs, source, group, work)]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m georeset_photos reshard",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", required=True, choices=SOURCE_CHOICES)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: split the Parquet files of a source that are above the size limit."""
    source = _parser().parse_args(argv).source
    api, fs = hub.connect()
    replaced = reshard_source(api, fs, source, work_root())
    print(f"{source}: {len(replaced)} files re-sharded", flush=True)


if __name__ == "__main__":
    main()
