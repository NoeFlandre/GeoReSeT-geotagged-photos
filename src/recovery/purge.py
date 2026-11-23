"""Drop the photos whose index row names a shard no longer on the Hub, and everything else naming them.

A dropped photo loses its index row, and its rows in the data, captions, embeddings, scores and shape360 files
of its source. A file left without rows is deleted. The index and the files change in one commit per source.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery purge
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub, layout
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.index import INDEX_PREFIX
from recovery.progress import Progress
from recovery.schema import EXTRA_SOURCES, SOURCES

PHOTO_FOLDERS = ("data", "captions", "caption_embeddings", "embeddings", "scores", "shape360")
PURGE_WORKERS = 16  # parallel reads of the Hub; rate limits are retried by the hub helpers
SCAN_BATCH = 512
ALL_SOURCES = (*SOURCES, *EXTRA_SOURCES)


def without_photos(table: pa.Table, photo_ids: set[str]) -> pa.Table:
    """The rows of `table` whose photo_id is not in `photo_ids`."""
    keep = [photo not in photo_ids for photo in table.column("photo_id").to_pylist()]
    return table.filter(pa.array(keep, pa.bool_()))


def _missing(shard: str | None, shards: set[str]) -> bool:
    """Whether a row names a shard that is not on the Hub. A row without a shard is not missing."""
    return shard is not None and shard not in shards


def dropped_index_rows(index: pa.Table, shards: set[str]) -> tuple[pa.Table, set[tuple[str, str]]]:
    """(the index rows kept, the (source, photo_id) of the rows whose shard is missing)."""
    named = index.column("shard").to_pylist()
    photos = index.column("photo_id").to_pylist()
    dropped = {
        (shard.split("/")[0], photo)
        for shard, photo in zip(named, photos, strict=True)
        if _missing(shard, shards)
    }
    keep = [not _missing(shard, shards) for shard in named]
    return index.filter(pa.array(keep, pa.bool_())), dropped


def purge_index(
    api: HubApi, fs: HubFs, shards: set[str], work: Path
) -> tuple[list[tuple[Path, str]], set[tuple[str, str]]]:
    """Rewrite the index parts without the dropped rows: (local files, the dropped (source, photo_id))."""
    paths = hub.list_files(api, INDEX_PREFIX)
    progress = Progress("purge: index parts", len(paths))
    adds: list[tuple[Path, str]] = []
    dropped: set[tuple[str, str]] = set()
    for start in range(0, len(paths), SCAN_BATCH):
        batch = paths[start : start + SCAN_BATCH]
        for path, blob in zip(batch, hub.read_bytes_each(fs, batch, PURGE_WORKERS), strict=True):
            kept, gone = dropped_index_rows(pq.read_table(io.BytesIO(blob)), shards)
            if gone:
                dropped |= gone
                adds.append((hub.stage(kept, work, "purge", Path(path).name), path))
        progress.advance(len(batch))
    return adds, dropped


def _mentions(fs: HubFs, paths: list[str], photo_ids: set[str], label: str) -> list[str]:
    """The files among `paths` whose photo_id column holds one of `photo_ids`, read a batch at a time."""
    progress = Progress(f"purge: scan {label}", len(paths))
    hits: list[str] = []
    for start in range(0, len(paths), SCAN_BATCH):
        batch = paths[start : start + SCAN_BATCH]
        tables = hub.read_each(fs, batch, ["photo_id"], workers=PURGE_WORKERS)
        hits += [
            p for p, t in zip(batch, tables, strict=True) if set(t.column("photo_id").to_pylist()) & photo_ids
        ]
        progress.advance(len(batch))
    return hits


def rewrite_without(
    fs: HubFs, items: list[tuple[str, set[str]]], work: Path, stage: str
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Each (repo path, photo ids) rewritten without those photos: (local files to add, repo paths to delete).

    A file that holds none of its photos is left alone; one left empty is deleted.
    """
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for path, photo_ids in items:
        table = hub.read_table(fs, path)
        kept = without_photos(table, photo_ids)
        if kept.num_rows == table.num_rows:
            continue
        if kept.num_rows == 0:
            deletes.append(path)
        else:
            adds.append((hub.stage(kept, work, stage, layout.flat(path)), path))
    return adds, deletes


def purge_source_files(
    api: HubApi, fs: HubFs, folder: str, source: str, photo_ids: set[str], work: Path
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Rewrite the files of one folder and source without the photos, delete those left empty.

    Returns (local files to add, repo paths to delete).
    """
    items = [
        (path, photo_ids)
        for prefix in layout.source_folders(folder, source)
        for path in _mentions(fs, hub.list_files(api, prefix), photo_ids, prefix)
    ]
    return rewrite_without(fs, items, work, "purge")


def _drop_source(api: HubApi, fs: HubFs, source: str, ids: set[str], work: Path) -> tuple[list, list]:
    """The local files to add and the repo paths to delete, for the photos `ids` of one source."""
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for folder in PHOTO_FOLDERS:
        folder_adds, folder_deletes = purge_source_files(api, fs, folder, source, ids, work)
        adds += folder_adds
        deletes += folder_deletes
    return adds, deletes


def _commit_source(
    api: HubApi, fs: HubFs, source: str, ids: set[str], adds: list[tuple[Path, str]], work: Path
) -> list[tuple[Path, str]]:
    """Commit one source's photo files with the pending index rewrites. Returns the rewrites still pending."""
    source_adds, source_deletes = _drop_source(api, fs, source, ids, work)
    if not (adds or source_adds or source_deletes):
        return adds
    hub.commit(api, [*adds, *source_adds], source_deletes, f"purge {len(ids)} photos of {source}")
    print(f"purge: committed {source}: {len(ids):,} photos", flush=True)
    return []


def _photos_by_source(dropped: set[tuple[str, str]]) -> dict[str, set[str]]:
    """The dropped photo ids of each source."""
    by_source: dict[str, set[str]] = {}
    for source, photo in dropped:
        by_source.setdefault(source, set()).add(photo)
    return by_source


def purge(api: HubApi, fs: HubFs, work: Path) -> int:
    """Drop every photo whose index row names a missing shard. Returns the number of photos dropped."""
    shards = {p.removeprefix("data/") for p in hub.list_shards(api)}
    adds, dropped = purge_index(api, fs, shards, work)
    for source, ids in sorted(_photos_by_source(dropped).items()):
        adds = _commit_source(api, fs, source, ids, adds, work)
    return len(dropped)


def main() -> None:  # pragma: no cover
    token = hf_token()
    dropped = purge(HfApi(token=token), HfFileSystem(token=token), work_root())
    print(f"purged {dropped} photos", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
