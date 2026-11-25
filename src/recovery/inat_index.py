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


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    """Add the index rows of the iNaturalist photos not stored, as parts FIRST_PART and up, in one run.

    Run as `python -m recovery inat-index`. Refuses to run when parts from FIRST_PART on already exist.
    """
    import os

    from huggingface_hub import HfApi, HfFileSystem

    from recovery import hub
    from recovery.config import hf_token, work_root
    from recovery.index import INDEX_PREFIX

    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    index_paths = hub.list_files(api, INDEX_PREFIX)
    numbers = [int(p.rsplit("-", 1)[1].split(".")[0]) for p in index_paths]
    if any(number >= FIRST_PART for number in numbers):
        raise SystemExit(f"index parts from {FIRST_PART} on already exist: remove them before running again")
    known = known_photo_ids(hub.read_columns(fs, path, ["platform", "photo_id"]) for path in index_paths)
    with fs.open(f"datasets/{SOURCE}/{SOURCE_FILE}", "rb") as handle:
        schema = pq.read_schema(fs.open(f"datasets/{hub.REPO}/{index_paths[0]}", "rb"))
        batches = pq.ParquetFile(handle).iter_batches(batch_size=100_000, columns=SOURCE_COLUMNS)
        folder = work_root() / "inat_index" / os.environ.get("OAR_JOB_ID", "local")
        buffer = hub.CommitBuffer(
            api, "iNaturalist index rows for the photos not stored", limit=hub.COMMIT_BYTES
        )
        written = 0
        for local, repo_path in write_parts(new_rows(batches, known), schema, folder, first=FIRST_PART):
            buffer.add(local, repo_path)
            written += 1
        buffer.flush()
    print({"known": len(known), "parts": written}, flush=True)


def keep_first_of_each_photo(table: pa.Table) -> pa.Table:
    """The rows of an index part with each (platform, photo id) kept once, the first one. Order is kept."""
    seen: set[tuple[str, str]] = set()
    keep: list[bool] = []
    for platform, photo_id in zip(table["platform"].to_pylist(), table["photo_id"].to_pylist(), strict=True):
        key = (platform, str(photo_id))
        keep.append(key not in seen)
        seen.add(key)
    return table.filter(pa.array(keep, pa.bool_()))


def dedupe_main(argv: list[str] | None = None) -> None:  # pragma: no cover
    """Run as `python -m recovery inat-dedupe`.

    Keeps each photo once in the new index parts: rewrites the parts that repeat a photo, deletes the ones left
    empty, and prints how many rows were removed.
    """
    import os

    from huggingface_hub import HfApi, HfFileSystem

    from recovery import hub
    from recovery.config import hf_token, work_root
    from recovery.index import INDEX_PREFIX

    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    paths = [
        p for p in hub.list_files(api, INDEX_PREFIX) if int(p.rsplit("-", 1)[1].split(".")[0]) >= FIRST_PART
    ]
    work = work_root() / "inat_dedupe" / os.environ.get("OAR_JOB_ID", "local")
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []
    removed = 0
    for path in paths:
        table = hub.read_table(fs, path)
        kept = keep_first_of_each_photo(table)
        if kept.num_rows == table.num_rows:
            continue
        removed += table.num_rows - kept.num_rows
        if kept.num_rows == 0:
            deletes.append(path)
        else:
            folder, name = path.rsplit("/", 1)
            adds.append((hub.stage(kept, work, folder, name), path))
        if len(adds) + len(deletes) >= 500:
            hub.commit(api, adds, deletes, "iNaturalist index: keep each photo once")
            adds, deletes = [], []
    hub.commit(api, adds, deletes, "iNaturalist index: keep each photo once")
    print({"parts": len(paths), "rows_removed": removed}, flush=True)
