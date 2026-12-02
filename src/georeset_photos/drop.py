"""Delete one platform from the dataset: its index rows, its Hub files and its images in maps and mosaics.

The files of the platform are removed in batches of DELETE_BATCH per commit, after the index is rewritten.
Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos drop --source kartaview
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos import hub, layout
from georeset_photos.config import work_root
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.index import INDEX_PREFIX
from georeset_photos.schema import ALL_SOURCES, SHAPE_FLAGS_DIR

FOLDERS = ("data", "captions", "caption_embeddings", "embeddings", "scores", "shape360")
DELETE_BATCH = 500  # files per commit, under the Hub's limit of 1,000 files per commit
# platforms no longer in the dataset code, that a drop can still delete
REMOVED = ("kartaview", "inaturalist")


def index_without(table: pa.Table, source: str) -> tuple[pa.Table, int]:
    """The index rows that are not of `source`, and how many rows were removed."""
    keep = [platform != source for platform in table.column("platform").to_pylist()]
    return table.filter(pa.array(keep, pa.bool_())), keep.count(False)


def _drop_rows(api: HubApi, fs: HubFs, prefix: str, label: str, source: str, work: Path) -> int:
    """Rewrite the parts under `prefix` without the rows of `source`, in one commit. Returns the count."""
    adds: list[tuple[Path, str]] = []
    removed = 0
    for path in hub.list_files(api, prefix):
        kept, gone = index_without(pq.read_table(io.BytesIO(hub.read_bytes(fs, path))), source)
        if gone:
            removed += gone
            adds.append((hub.stage(kept, work, "drop", Path(path).name), path))
    hub.commit(api, adds, [], f"drop {source} from the {label}: {removed:,} rows")
    return removed


def drop_index_rows(api: HubApi, fs: HubFs, source: str, work: Path) -> int:
    """Rewrite the index parts without the rows of `source`, in one commit. Returns the rows removed."""
    return _drop_rows(api, fs, INDEX_PREFIX, "index", source, work)


def drop_flag_rows(api: HubApi, fs: HubFs, source: str, work: Path) -> int:
    """Rewrite the 360 flags without the rows of `source`, in one commit. Returns the rows removed."""
    return _drop_rows(api, fs, f"{SHAPE_FLAGS_DIR}/", "360 flags", source, work)


def _folder_files(api: HubApi, source: str) -> list[str]:
    return [
        path
        for folder in FOLDERS
        for prefix in layout.source_folders(folder, source)
        for path in hub.list_files(api, prefix)
    ]


def drop_files(api: HubApi, source: str) -> list[str]:
    """The repo paths of the platform's files: its data, captions, embeddings, scores, shape360 and images."""
    assets = [path for path in hub.list_paths(api, "assets/") if source in Path(path).name]
    return _folder_files(api, source) + assets


def drop(api: HubApi, fs: HubFs, source: str, work: Path) -> tuple[int, int]:
    """Drop one platform. Returns (index and flag rows removed, files deleted)."""
    rows = drop_index_rows(api, fs, source, work) + drop_flag_rows(api, fs, source, work)
    paths = drop_files(api, source)
    for start in range(0, len(paths), DELETE_BATCH):
        batch = paths[start : start + DELETE_BATCH]
        hub.commit(api, [], batch, f"drop {source}: {len(batch)} files")
    return rows, len(paths)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m georeset_photos drop", description=__doc__)
    parser.add_argument("--source", required=True, choices=(*ALL_SOURCES, *REMOVED))
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: drop a source from the index, the flags and the Hub."""
    source = _parser().parse_args(argv).source
    api, fs = hub.connect()
    rows, files = drop(api, fs, source, work_root())
    print(f"{source}: {rows:,} index and flag rows, {files:,} files deleted", flush=True)


if __name__ == "__main__":
    main()
