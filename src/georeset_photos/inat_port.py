"""The iNaturalist photos of NoeFlandre/inat-landscape-filtering, unified with the inaturalist source.

Every photo becomes an index row without an image (status "not stored", with its medium-size URL) and an
embedding stored as float16 and scaled to unit length, the format of every other embedding of the dataset.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from georeset_photos import hub
from georeset_photos.embed import DIM, normalise
from georeset_photos.hub import HubFs
from georeset_photos.schema import part_name

PLATFORM = "inaturalist"
EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field("photo_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float16(), DIM)),
    ],
    metadata={b"model": b"google/siglip2-base-patch16-224", b"normalised": b"true"},
)


def embedding_table(photo_ids: Sequence[str], vectors: np.ndarray) -> pa.Table:
    """One row per photo: its embedding scaled to unit length, as float16."""
    scaled = normalise(np.asarray(vectors, dtype=np.float32)).astype(np.float16)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(scaled.ravel(), pa.float16()), DIM)
    return pa.table(
        {"photo_id": pa.array(photo_ids, pa.string()), "embedding": embedding}, schema=EMBEDDING_SCHEMA
    )


def index_row(source: dict[str, Any]) -> dict[str, Any]:
    """The index row of one photo of the source table, with no image stored."""
    return {
        "origin": PLATFORM,
        "platform": PLATFORM,
        "photo_id": str(source["photo_id"]),
        "url": source["url_medium"],
        "lat": source["latitude"],
        "lon": source["longitude"],
        "captured_at": source["observed_on"],
        "license": source["license"],
        "country": None,
        "continent": None,
        "url_expires": None,
        "scene_id": None,
        "cluster_id": None,
        "status": "not stored",
        "bytes": 0,
        "shard": None,
        "embedded": True,
    }


def split(table: pa.Table, rows: int) -> list[pa.Table]:
    """The table in consecutive parts of at most `rows` rows."""
    return [table.slice(start, rows) for start in range(0, table.num_rows, rows)]


def first_copies(photo_ids: Sequence[str], known: set[str]) -> list[bool]:
    """For each row, whether it is kept: the first row of a photo that is not in `known`.

    The source lists a photo once per observation, so a photo can have several rows; only the first is kept.
    """
    seen = set(known)
    kept = []
    for photo_id in photo_ids:
        kept.append(photo_id not in seen)
        seen.add(photo_id)
    return kept


def _parse_args(argv: Sequence[str] | None) -> Any:  # pragma: no cover
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m georeset_photos inat-port", description=__doc__)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rows", type=int, default=25_000, help="rows of each part (about 40 MB)")
    parser.add_argument("--folder", default="embeddings/inaturalist", help="repo folder of the parts")
    return parser.parse_args(sys.argv[1:] if argv is None else list(argv))


def _stage_parts(
    table: pa.Table, index: int, ids: list[str], keep: list[bool], rows_per_part: int, work: Path, folder: str
) -> list[tuple[Path, str]]:  # pragma: no cover
    """The parts of the kept rows of one source file, written under `work`."""
    rows = table.filter(pa.array(keep)).column("embedding").combine_chunks().flatten().to_numpy()
    staged = []
    for split_index, part in enumerate(
        split(embedding_table(ids, rows.reshape(len(ids), DIM)), rows_per_part)
    ):
        name = staged_part_name(index, split_index)
        staged.append((hub.write_parquet(part, work / name.replace("/", "_")), f"{folder}/{name}"))
    return staged


def _copy_file(
    fs: HubFs,
    source: str,
    path: str,
    index: int,
    known: set[str],
    rows_per_part: int,
    work: Path,
    folder: str,
) -> list[tuple[Path, str]]:  # pragma: no cover
    """Copy one source file's photos that are not known yet. Returns the staged parts."""
    with fs.open(f"datasets/{source}/{path}", "rb") as handle:
        table = pq.read_table(handle, columns=["photo_id", "embedding"])
    photo_ids = [str(i) for i in table.column("photo_id").to_pylist()]
    keep = first_copies(photo_ids, known)
    ids = [i for i, kept in zip(photo_ids, keep, strict=True) if kept]
    if not ids:
        return []
    known.update(ids)
    return _stage_parts(table, index, ids, keep, rows_per_part, work, folder)


def _known_photo_ids(api: Any, fs: HubFs) -> set[str]:  # pragma: no cover
    """The photo ids already in the iNaturalist embeddings of the dataset."""
    tables = hub.read_each(fs, hub.list_files(api, f"embeddings/{PLATFORM}/"), ["photo_id"])
    return {str(i) for table in tables for i in table["photo_id"].to_pylist()}


def _source_files(api: Any, source: str) -> list[str]:  # pragma: no cover
    """The embedding files of the source repo, in order."""
    entries = api.list_repo_tree(source, path_in_repo="embeddings", repo_type="dataset", recursive=True)
    return sorted(f.path for f in entries if f.path.endswith(".parquet"))


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Copy this worker's source embedding files, as new photos only, float16 scaled to unit length.

    The workers split the source's files between them (--worker K of --workers N). Parts go to --folder, which
    is staged outside the dataset config until the copy is complete.
    """
    args = _parse_args(argv)
    source = "NoeFlandre/inat-landscape-filtering"
    api, fs = hub.connect()
    known = _known_photo_ids(api, fs)
    files = _source_files(api, source)
    work = Path(os.environ.get("RECOVERY_ROOT", ".")) / "inat_port"
    work.mkdir(parents=True, exist_ok=True)
    adds: list[tuple[Path, str]] = []
    for index, path in enumerate(files):
        if index % args.workers == args.worker:
            adds += _copy_file(fs, source, path, index, known, args.rows, work, args.folder)
    hub.commit(
        api, adds, [], f"iNaturalist embeddings, worker {args.worker}/{args.workers}: {len(adds)} parts"
    )
    print(f"worker {args.worker}: {len(adds)} parts", flush=True)


PART_BASE = 1000  # the staged parts are numbered from here, so no two workers pick the same name


def staged_part_name(source_index: int, split: int) -> str:
    """The name of one part of a source file: its index among the source files, then its split."""
    return part_name(PART_BASE + source_index * 100 + split)


if __name__ == "__main__":  # pragma: no cover
    main()
