"""Remove photos from the dataset: each file that holds them is rewritten without their rows.

A file left with no rows is deleted, and a file without any dropped row is not touched. The cap drop uses it
for the shards of the photos above the cap, the shape360 flags and the index parts.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos import hub, layout
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.schema import SHAPE_FLAGS_DIR

COMMIT_FILES = 1000
FOLDERS: tuple[str, ...] = (
    "data",
    f"captions/{layout.GEMMA}",
    f"captions/{layout.LFM}",
    f"caption_embeddings/{layout.GEMMA}",
    f"caption_embeddings/{layout.LFM}",
    "embeddings",
    "scores",
    "shape360",
)


def shard_paths(shard: str) -> list[str]:
    """The repo paths of one shard (`<source>/shard-NNNNN.parquet`) in every folder that holds it."""
    return [f"{folder}/{shard}" for folder in FOLDERS]


def dropped_shards(dropped: Iterable[tuple[str, str, str]]) -> list[str]:
    """The shards that hold a dropped photo, from (platform, photo id, shard) rows, each once, in order."""
    return sorted({shard for _, _, shard in dropped})


def keep_rows(table: pa.Table, dropped: set[tuple[str, str]]) -> pa.Table:
    """The rows of a table whose (platform, photo id) is not dropped. The schema and its metadata are kept."""
    pairs = zip(table["platform"].to_pylist(), table["photo_id"].to_pylist(), strict=True)
    keep = [pair not in dropped for pair in pairs]
    return table.filter(pa.array(keep, pa.bool_()))


def _apply(
    path: str,
    table: pa.Table,
    dropped: set[tuple[str, str]],
    work: Path,
    adds: list[tuple[Path, str]],
    deletes: list[str],
    counts: dict[str, int],
) -> None:
    """Queue one file: rewritten without its dropped rows, deleted when none is left, or left alone."""
    kept = keep_rows(table, dropped)
    removed = table.num_rows - kept.num_rows
    if removed == 0:
        counts["unchanged"] += 1
        return
    counts["rows_dropped"] += removed
    if kept.num_rows == 0:
        deletes.append(path)
        counts["deleted"] += 1
        return
    local = work / path
    local.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(kept, local)
    adds.append((local, path))
    counts["rewritten"] += 1


def rewrite(
    api: HubApi,
    fs: HubFs,
    paths: Sequence[str],
    dropped: set[tuple[str, str]],
    work: Path,
    *,
    message: str = "Density cap: remove the photos above the cap",
) -> dict[str, int]:
    """Rewrite each file that holds a dropped photo without its rows, and delete the files left empty.

    Files are committed COMMIT_FILES at a time. Returns how many files were rewritten, deleted, left alone or
    missing, and how many rows were dropped.
    """
    counts = {"rewritten": 0, "deleted": 0, "unchanged": 0, "missing": 0, "rows_dropped": 0}
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []

    def flush() -> None:
        hub.commit(api, adds, deletes, message)
        for local, _ in adds:
            local.unlink()
        adds.clear()
        deletes.clear()

    for path in paths:
        try:
            table = hub.read_table(fs, path)
        except FileNotFoundError:
            counts["missing"] += 1
            continue
        _apply(path, table, dropped, work, adds, deletes, counts)
        if len(adds) + len(deletes) >= COMMIT_FILES:
            flush()
    flush()
    return counts


def _targets(
    api: HubApi, args: argparse.Namespace, drops: Iterable[tuple[str, str, str]]
) -> tuple[list[str], list[str]]:  # pragma: no cover
    """The shards of this part with their repo paths, or with --only-index the index parts and the flags.

    The index is rewritten last, by its own run: until then every part selects the same photos.
    """
    from georeset_photos.index import INDEX_PREFIX

    if args.only_index:
        return [], [*hub.list_files(api, INDEX_PREFIX), *hub.list_files(api, f"{SHAPE_FLAGS_DIR}/")]
    mine = _part_shards(drops, args.part)
    return mine, [path for shard in mine for path in shard_paths(shard)]


def _part_shards(drops: Iterable[tuple[str, str, str]], part: tuple[int, int]) -> list[str]:
    from georeset_photos import shards

    return [s for s in dropped_shards(drops) if shards.in_part(s.rsplit("/", 1)[1], part)]


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Drop the photos above the cap: the shards of one part, or with --only-index the index and flags.

    Run as `python -m georeset_photos rewrite-cap --part K/N` for each part, then `--only-index` last.
    """
    from georeset_photos import cap, shards
    from georeset_photos.config import job_work

    parser = argparse.ArgumentParser(prog="python -m georeset_photos rewrite-cap", description=__doc__)
    parser.add_argument("--part", type=shards.parse_part, default=(0, 1), help="K/N: this part of the shards")
    parser.add_argument(
        "--only-index", action="store_true", help="rewrite the index parts and the flags only"
    )
    args = parser.parse_args(argv)
    api, fs = hub.connect()
    drops = cap.dropped_photos(api, fs)
    dropped = {(p, i) for p, i, _ in drops}
    mine, paths = _targets(api, args, drops)
    work = job_work("rewrite")
    print({"shards": len(mine), "paths": len(paths)}, flush=True)
    print(rewrite(api, fs, paths, dropped, work), flush=True)
