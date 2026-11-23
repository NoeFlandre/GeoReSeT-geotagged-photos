"""Keep each inat_landscape photo once: a photo stored in several shards keeps the lowest-numbered copy.

The other copies lose their rows in the data, captions, embeddings, scores and shape360 files, and the index
rows point at the kept shard. Files change in commits of at most DELETE_BATCH operations.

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

from recovery import hub, layout
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.index import INDEX_PREFIX
from recovery.purge import PHOTO_FOLDERS, without_photos

SOURCE = "inat_landscape"
DELETE_BATCH = 200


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


def repoint_index(index: pa.Table, kept: dict[str, str]) -> pa.Table:
    """The index rows of the photos kept in another shard now name that shard."""
    platforms = index.column("platform").to_pylist()
    photos = index.column("photo_id").to_pylist()
    shards = index.column("shard").to_pylist()
    new = [
        kept[photo] if p == SOURCE and photo in kept and shard != kept[photo] else shard
        for p, photo, shard in zip(platforms, photos, shards, strict=True)
    ]
    return index.set_column(index.column_names.index("shard"), "shard", pa.array(new, pa.string()))


def _add_shards(copies: dict[str, list[str]], paths: list[str], tables: list[pa.Table]) -> None:
    """Record, for each photo of the tables, the repo path (without data/) of the shard it is in."""
    for path, table in zip(paths, tables, strict=True):
        for photo in table.column("photo_id").to_pylist():
            copies[photo].append(path.removeprefix("data/"))


def _copies(api: HubApi, fs: HubFs) -> dict[str, list[str]]:
    """Each photo of the inat_landscape data, with every shard that holds it (repo paths without data/)."""
    copies: dict[str, list[str]] = defaultdict(list)
    paths = [p for p in hub.list_shards(api) if p.startswith(f"data/{SOURCE}/")]
    for start in range(0, len(paths), 256):
        batch = paths[start : start + 256]
        _add_shards(copies, batch, hub.read_each(fs, batch, ["photo_id"], workers=hub.READ_WORKERS))
    return copies


def _repoint(api: HubApi, fs: HubFs, kept: dict[str, str], work: Path) -> None:
    """Point the index rows of the kept photos at their kept shard, in one commit."""
    adds: list[tuple[Path, str]] = []
    for path in hub.list_files(api, INDEX_PREFIX):
        table = pq.read_table(io.BytesIO(hub.read_bytes(fs, path)))
        moved = repoint_index(table, kept)
        if moved != table:
            adds.append((hub.stage(moved, work, "dedupe", f"within-{Path(path).name}"), path))
    hub.commit(api, adds, [], f"dedupe: point {len(kept):,} {SOURCE} photos at their kept shard")


def _shard_changes(fs: HubFs, path: str, photos: set[str], work: Path) -> tuple[Path | None, str | None]:
    """(a rewritten local file, None) or (None, the path to delete), or (None, None) when nothing changes."""
    table = hub.read_table(fs, path)
    left = without_photos(table, photos)
    if left.num_rows == table.num_rows:
        return None, None
    if left.num_rows == 0:
        return None, path
    return hub.stage(left, work, "dedupe", layout.flat(path)), None


def _folder_changes(
    api: HubApi, fs: HubFs, folder: str, drop: dict[str, set[str]], work: Path
) -> tuple[list[tuple[Path, str]], list[str]]:
    """The rewritten local files and the paths to delete, for the dropped photos of one folder."""
    rewrites: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for prefix in layout.source_folders(folder, SOURCE):
        listed = set(hub.list_files(api, prefix))
        for shard, photos in drop.items():
            path = prefix + Path(shard).name
            if path not in listed:
                continue
            local, gone = _shard_changes(fs, path, photos, work)
            if local is not None:
                rewrites.append((local, path))
            if gone is not None:
                deletes.append(gone)
    return rewrites, deletes


def _rewrite_shard_files(api: HubApi, fs: HubFs, drop: dict[str, set[str]], work: Path) -> None:
    """Remove the dropped photos from each shard's files, deleting the files left empty, in batches."""
    rewrites: list[tuple[Path, str]] = []
    deletes: list[str] = []
    for folder in PHOTO_FOLDERS:
        folder_rewrites, folder_deletes = _folder_changes(api, fs, folder, drop, work)
        rewrites += folder_rewrites
        deletes += folder_deletes
    for start in range(0, len(rewrites), DELETE_BATCH):
        hub.commit(
            api, rewrites[start : start + DELETE_BATCH], [], f"dedupe: drop duplicate rows of {SOURCE}"
        )
    for start in range(0, len(deletes), DELETE_BATCH):
        hub.commit(api, [], deletes[start : start + DELETE_BATCH], f"dedupe: delete emptied {SOURCE}")


def run(api: HubApi, fs: HubFs, work: Path) -> int:
    """Keep one copy of each inat_landscape photo stored in several shards. Returns the photos kept once."""
    kept, drop = plan_within(_copies(api, fs))
    if drop:
        _repoint(api, fs, kept, work)
        _rewrite_shard_files(api, fs, drop, work)
    return len(kept)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    token = hf_token()
    kept = run(HfApi(token=token), HfFileSystem(token=token), work_root())
    print(f"dedupe: {kept:,} {SOURCE} photos kept once", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
