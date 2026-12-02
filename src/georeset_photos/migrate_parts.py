"""One-off: move the single-file parts of the dataset to the parts layout.

- meta/shape360_flags.parquet            -> meta/shape360_flags/part-NNNNN.parquet (about 40 MB each)
- meta/card_cache/<kind>/<source>.parquet -> meta/card_cache/<kind>/<source>/part-NNNNN.parquet
- shape360/<platform>/part-NNNNN.parquet  -> shape360/<platform>/subset-NNNNN.parquet (renamed, not split)

Each migrated file is read, written under its new path and deleted, all in one commit, so no reader sees both.
Run once, after the renumber has finished:  python -m georeset_photos migrate-parts
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq

from georeset_photos.schema import SHAPE_FLAGS_DIR, subset_name

SINGLE_FLAGS = "meta/shape360_flags.parquet"  # the flags before the parts layout

CACHE = re.compile(r"^meta/card_cache/((?:caption_lengths/[^/]+)|scores)/([^/]+)\.parquet$")
SHAPE_PART = re.compile(r"^shape360/([^/]+)/part-(\d+)\.parquet$")


def target(path: str) -> str | None:
    """The new path of a file to migrate, or None when it is already in the parts layout."""
    if path == SINGLE_FLAGS:
        return f"{SHAPE_FLAGS_DIR}/"  # a folder: the parts are written under it
    if match := CACHE.match(path):
        return f"meta/card_cache/{match[1]}/{match[2]}/"
    if match := SHAPE_PART.match(path):
        return f"shape360/{match[1]}/{subset_name(int(match[2]))}"
    return None


def is_split(path: str) -> bool:
    """True for the files that are split into parts (the others are renamed)."""
    return path == SINGLE_FLAGS or CACHE.match(path) is not None


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: move the flags and card caches to the parts layout, in one commit."""
    from georeset_photos import hub
    from georeset_photos.config import work_root

    api, fs = hub.connect()
    now = hub.list_paths(api, "")
    work = work_root() / "migrate_parts"
    adds, deletes = [], []
    for path in now:
        new = target(path)
        if new is None:
            continue
        table = pq.read_table(io.BytesIO(hub.read_bytes(fs, path)))
        if is_split(path):
            adds += hub.table_parts(table, new.rstrip("/"), work)
        else:
            adds.append((hub.write_parquet(table, work / new), new))
        deletes.append(path)
    hub.send(
        api,
        [*_operations(adds, deletes)],
        "migrate: the parts layout of the flags, the caches and the subsets",
    )
    print({"migrated": len(deletes), "parts_written": len(adds)}, flush=True)


def _operations(adds: list[tuple[Path, str]], deletes: list[str]) -> list:  # pragma: no cover
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    adding = [CommitOperationAdd(path_in_repo=repo, path_or_fileobj=str(local)) for local, repo in adds]
    return adding + [CommitOperationDelete(path_in_repo=path) for path in deletes]
