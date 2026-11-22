"""Keep each photo once: a photo stored as inat_landscape and as inaturalist keeps its inat_landscape copy.

The inaturalist copy loses its rows in the data, captions, embeddings, scores and shape360 files. Its index
row becomes DUPLICATE with no shard. Files change in commits of at most DELETE_BATCH operations.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery dedupe
"""

from __future__ import annotations

import io
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.index import INDEX_PREFIX
from recovery.purge import PHOTO_FOLDERS, purge_source_files, without_photos

KEEP = "inat_landscape"
DROP = "inaturalist"
DUPLICATE = "duplicate_of_inat_landscape"
DELETE_BATCH = 200


def duplicate_photos(keep_ids: set[str], drop_ids: set[str]) -> set[str]:
    """The photo ids stored under both platforms."""
    return keep_ids & drop_ids


def _where(hit: list[bool], changed: list, unchanged: list) -> list:
    """The changed value where `hit`, else the unchanged one."""
    return [new if h else old for h, new, old in zip(hit, changed, unchanged, strict=True)]


def mark_duplicates(index: pa.Table, duplicates: set[str]) -> pa.Table:
    """The index rows with the inaturalist copies of `duplicates` marked DUPLICATE, without shard."""
    platforms = index.column("platform").to_pylist()
    photos = index.column("photo_id").to_pylist()
    hit = [p == DROP and photo in duplicates for p, photo in zip(platforms, photos, strict=True)]
    statuses = index.column("status").to_pylist()
    shards = index.column("shard").to_pylist()
    replaced = {
        "status": pa.array(_where(hit, [DUPLICATE] * len(hit), statuses), pa.string()),
        "shard": pa.array(_where(hit, [None] * len(hit), shards), pa.string()),
    }
    if "embedded" in index.column_names:
        flags = index.column("embedded").to_pylist()
        replaced["embedded"] = pa.array(_where(hit, [False] * len(hit), flags), pa.bool_())
    return pa.table({name: replaced.get(name, index.column(name)) for name in index.column_names})


def _ids(fs: HubFs, paths: list[str]) -> set[str]:
    out: set[str] = set()
    for start in range(0, len(paths), 256):
        for table in hub.read_each(fs, paths[start : start + 256], ["photo_id"], workers=hub.READ_WORKERS):
            out |= set(table.column("photo_id").to_pylist())
    return out


def shared_photos(api: HubApi, fs: HubFs) -> set[str]:
    """The photo ids stored under both inat_landscape and inaturalist."""
    shards = hub.list_shards(api)
    keep = _ids(fs, [p for p in shards if p.startswith(f"data/{KEEP}/")])
    drop = _ids(fs, [p for p in shards if p.startswith(f"data/{DROP}/")])
    return duplicate_photos(keep, drop)


def _mark_index(api: HubApi, fs: HubFs, duplicates: set[str], work: Path) -> None:
    """Rewrite the index parts that name a duplicate, in one commit."""
    adds: list[tuple[Path, str]] = []
    for path in hub.list_files(api, INDEX_PREFIX):
        table = pq.read_table(io.BytesIO(hub.read_bytes(fs, path)))
        marked = mark_duplicates(table, duplicates)
        if marked != table:
            local = work / "dedupe" / Path(path).name
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(marked, local, compression="zstd")
            adds.append((local, path))
    hub.commit(api, adds, [], f"dedupe: mark {len(duplicates):,} {DROP} copies of {KEEP} photos")


def _remove_copies(api: HubApi, fs: HubFs, duplicates: set[str], work: Path) -> None:
    """Rewrite or delete the inaturalist files that hold a duplicate, in commits of DELETE_BATCH."""
    rewrites: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for folder in PHOTO_FOLDERS:
        folder_adds, folder_deletes = purge_source_files(api, fs, folder, DROP, duplicates, work)
        rewrites += folder_adds
        deletes += folder_deletes
    for start in range(0, len(rewrites), DELETE_BATCH):
        hub.commit(api, rewrites[start : start + DELETE_BATCH], [], f"dedupe: rewrite {DROP} files")
    for start in range(0, len(deletes), DELETE_BATCH):
        hub.commit(api, [], deletes[start : start + DELETE_BATCH], f"dedupe: delete {DROP} files")


def run(api: HubApi, fs: HubFs, work: Path) -> int:
    """Mark and remove the inaturalist copies of photos also stored as inat_landscape. Returns the photos."""
    duplicates = shared_photos(api, fs)
    if duplicates:
        _mark_index(api, fs, duplicates, work)
        _remove_copies(api, fs, duplicates, work)
    return len(duplicates)


def keep_shard(shards: list[str]) -> str:
    """The copy to keep among several: the one in the lowest-numbered shard."""
    return min(shards, key=lambda shard: int(Path(shard).stem.removeprefix("shard-")))


def plan_within(copies: dict[str, list[str]]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(the shard kept for each photo stored more than once, the photos to drop from each shard)."""
    kept: dict[str, str] = {}
    drop: dict[str, set[str]] = defaultdict(set)
    for photo, shards in copies.items():
        if len(shards) < 2:
            continue
        keep = keep_shard(shards)
        kept[photo] = keep
        for shard in shards:
            if shard != keep:
                drop[shard].add(photo)
    return kept, dict(drop)


def repoint_index(index: pa.Table, kept: dict[str, str], source: str = DROP) -> pa.Table:
    """The index rows of the photos kept in another shard now name that shard."""
    platforms = index.column("platform").to_pylist()
    photos = index.column("photo_id").to_pylist()
    shards = index.column("shard").to_pylist()
    new = [
        kept[photo] if p == source and photo in kept and shard != kept[photo] else shard
        for p, photo, shard in zip(platforms, photos, shards, strict=True)
    ]
    return index.set_column(index.column_names.index("shard"), "shard", pa.array(new, pa.string()))


def _add_shards(copies: dict[str, list[str]], paths: list[str], tables: list[pa.Table]) -> None:
    """Record, for each photo of the tables, the repo path (without data/) of the shard it is in."""
    for path, table in zip(paths, tables, strict=True):
        for photo in table.column("photo_id").to_pylist():
            copies[photo].append(path.removeprefix("data/"))


def _copies(api: HubApi, fs: HubFs, source: str = DROP) -> dict[str, list[str]]:
    """Each photo of the inaturalist data, with every shard that holds it (repo paths without data/)."""
    copies: dict[str, list[str]] = defaultdict(list)
    paths = [p for p in hub.list_shards(api) if p.startswith(f"data/{source}/")]
    for start in range(0, len(paths), 256):
        batch = paths[start : start + 256]
        _add_shards(copies, batch, hub.read_each(fs, batch, ["photo_id"], workers=hub.READ_WORKERS))
    return copies


def _repoint(api: HubApi, fs: HubFs, kept: dict[str, str], work: Path, source: str = DROP) -> None:
    """Point the index rows of the kept photos at their kept shard, in one commit."""
    adds: list[tuple[Path, str]] = []
    for path in hub.list_files(api, INDEX_PREFIX):
        table = pq.read_table(io.BytesIO(hub.read_bytes(fs, path)))
        moved = repoint_index(table, kept, source)
        if moved != table:
            adds.append((_write_local(moved, work, f"within-{Path(path).name}"), path))
    hub.commit(api, adds, [], f"dedupe: point {len(kept):,} {source} photos at their kept shard")


def _shard_changes(fs: HubFs, path: str, photos: set[str], work: Path) -> tuple[Path | None, str | None]:
    """(a rewritten local file, None) or (None, the path to delete), or (None, None) when nothing changes."""
    table = hub.read_table(fs, path)
    left = without_photos(table, photos)
    if left.num_rows == table.num_rows:
        return None, None
    if left.num_rows == 0:
        return None, path
    return _write_local(left, work, f"{path.split('/')[0]}-{Path(path).name}"), None


def _folder_changes(
    api: HubApi, fs: HubFs, folder: str, drop: dict[str, set[str]], work: Path, source: str = DROP
) -> tuple[list[tuple[Path, str]], list[str]]:
    """The rewritten local files and the paths to delete, for the dropped photos of one folder."""
    listed = set(hub.list_files(api, f"{folder}/{source}/"))
    rewrites: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for shard, photos in drop.items():
        path = f"{folder}/{shard}"
        if path not in listed:
            continue
        local, gone = _shard_changes(fs, path, photos, work)
        if local is not None:
            rewrites.append((local, path))
        if gone is not None:
            deletes.append(gone)
    return rewrites, deletes


def _rewrite_shard_files(
    api: HubApi, fs: HubFs, drop: dict[str, set[str]], work: Path, source: str = DROP
) -> None:
    """Remove the dropped photos from each shard's files, deleting the files left empty, in batches."""
    rewrites: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for folder in PHOTO_FOLDERS:
        folder_rewrites, folder_deletes = _folder_changes(api, fs, folder, drop, work, source)
        rewrites += folder_rewrites
        deletes += folder_deletes
    for start in range(0, len(rewrites), DELETE_BATCH):
        hub.commit(
            api, rewrites[start : start + DELETE_BATCH], [], f"dedupe: drop duplicate rows of {source}"
        )
    for start in range(0, len(deletes), DELETE_BATCH):
        hub.commit(api, [], deletes[start : start + DELETE_BATCH], f"dedupe: delete emptied {source}")


def run_within(api: HubApi, fs: HubFs, work: Path, source: str = DROP) -> int:
    """Keep one copy of each photo of `source` stored in several shards: the lowest-numbered shard's."""
    kept, drop = plan_within(_copies(api, fs, source))
    if drop:
        _repoint(api, fs, kept, work, source)
        _rewrite_shard_files(api, fs, drop, work, source)
    return len(kept)


def _write_local(table: pa.Table, work: Path, name: str) -> Path:
    local = work / "dedupe" / name
    local.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, local, compression="zstd")
    return local


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    shared = run(api, fs, work_root())
    within = run_within(api, fs, work_root())
    landscape = run_within(api, fs, work_root(), KEEP)
    print(
        f"dedupe: {shared:,} shared, {within:,} inaturalist and {landscape:,} inat_landscape kept once",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
