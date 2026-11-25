"""The index rows of the iNaturalist photos that are not stored in the dataset.

The source table (NoeFlandre/inat-landscape-filtering) has every iNaturalist photo the dataset is built on.
The photos stored in data/inaturalist have index rows already. Each other photo gets one, with its medium-size
URL and the status "not stored", so the index lists every link of the source. Their embeddings are in
embeddings/inaturalist, copied by the port.

The new parts are numbered after the existing index parts. The `index` command of this package rebuilds the
whole index from its inputs and would delete them, so run it only after these parts are in place.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from recovery.inat_port import index_row
from recovery.index import INDEX_ROWS_PER_PART

ROWS_PER_PART = INDEX_ROWS_PER_PART
FIRST_PART = 1000  # the existing index parts are part-00000 to part-00062
OLD_AND_NEW = ("inat_landscape", "inaturalist")
SOURCE = "NoeFlandre/inat-landscape-filtering"
SOURCE_FILE = "data/all/part-00000.parquet"
SOURCE_COLUMNS = ["photo_id", "url_medium", "latitude", "longitude", "observed_on", "license"]


def known_photo_ids(tables: Iterable[pa.Table]) -> set[str]:
    """The photo ids of the iNaturalist rows of the index, under either platform name."""
    known: set[str] = set()
    for table in tables:
        platforms = table["platform"].to_pylist()
        photo_ids = table["photo_id"].to_pylist()
        known.update(str(i) for p, i in zip(platforms, photo_ids, strict=True) if p in OLD_AND_NEW)
    return known


def new_rows(batches: Iterable[pa.RecordBatch], known: set[str]) -> Iterator[dict]:
    """The index rows of the source photos whose id is not in `known`, in the source's order."""
    for batch in batches:
        for source in batch.to_pylist():
            if str(source["photo_id"]) in known:
                continue
            row = index_row(source)
            row["captured_at"] = None if row["captured_at"] is None else str(row["captured_at"])
            yield row


def write_parts(
    rows: Iterable[dict],
    schema: pa.Schema,
    folder: Path,
    *,
    first: int = FIRST_PART,
    rows_per_part: int = ROWS_PER_PART,
) -> Iterator[tuple[Path, str]]:
    """Write the rows as index parts of `rows_per_part` rows, one at a time.

    Yields (local file, repo path) of each part.
    """
    folder.mkdir(parents=True, exist_ok=True)
    chunk: list[dict] = []
    number = first
    for row in rows:
        chunk.append(row)
        if len(chunk) == rows_per_part:
            yield _write(chunk, schema, folder, number)
            chunk, number = [], number + 1
    if chunk:
        yield _write(chunk, schema, folder, number)


def _write(chunk: list[dict], schema: pa.Schema, folder: Path, number: int) -> tuple[Path, str]:
    name = f"part-{number:05d}.parquet"
    local = folder / name
    pq.write_table(pa.Table.from_pylist(chunk, schema=schema), local, compression="zstd")
    return local, f"index/{name}"
