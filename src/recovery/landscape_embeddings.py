"""Copy the SigLIP2 embeddings of the landscape subset from NoeFlandre/inat-landscape-filtering.

The source embeds each photo with the same model as recovery.embed (google/siglip2-base-patch16-224), stored
as float16 and not scaled to unit length. The copy keeps one row per photo of the subset, as float32 scaled to
unit length, in embeddings/inat_landscape/part-NNNNN.parquet files of ROWS_PER_SHARD rows (under the Hub's
preview size). It resumes: a photo already in the Hub is skipped, and new parts are numbered after the old
ones.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery.landscape_embeddings
Needs the subset from recovery.landscape (RECOVERY_ROOT/landscape/).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.embed import DIM, SCHEMA, normalise
from recovery.hub import CommitBuffer
from recovery.landscape import SOURCE_REPO, SUBSET_FILE
from recovery.schema import LANDSCAPE

SOURCE_PREFIX = "embeddings/siglip2-base-patch16-224/small/"
OUT_PREFIX = f"embeddings/{LANDSCAPE}/"
ROWS_PER_SHARD = 14_000  # 14,000 x 768 float32 is about 43 MB: under the 50 MB preview limit
COPY_COMMIT_BYTES = 500_000_000  # about 12 parts per commit: the Hub allows 128 commits an hour


def part_name(number: int) -> str:
    """File name of a part, e.g. 3 -> part-00003.parquet."""
    return f"part-{number:05d}.parquet"


def part_number(path: str) -> int:
    """Number of a part file, e.g. embeddings/inat_landscape/part-00003.parquet -> 3."""
    return int(Path(path).stem.removeprefix("part-"))


def float_rows(column: pa.ChunkedArray, rows: list[int]) -> np.ndarray:
    """The embeddings at `rows` as float32 (one row of DIM values each), in the order of `rows`."""
    flat = column.take(pa.array(rows)).combine_chunks().values.to_numpy(zero_copy_only=False)
    return flat.reshape(-1, DIM).astype(np.float32)


def copy_source_file(table: pa.Table, remaining: set[int]) -> tuple[list[str], np.ndarray]:
    """(photo ids, normalised float32 rows) of the photos of one source file still `remaining`.

    Each photo is taken once: it is removed from `remaining`, so a second row of the same photo is skipped.
    """
    ids = table["photo_id"].to_pylist()
    rows, copied = [], []
    for row, photo in enumerate(ids):
        if photo in remaining:
            remaining.discard(photo)
            rows.append(row)
            copied.append(str(photo))
    if not rows:
        return [], np.zeros((0, DIM), dtype=np.float32)
    return copied, normalise(float_rows(table["embedding"], rows))


class _Parts:
    """Writes copied rows as parts of ROWS_PER_SHARD rows, staged in the commit buffer."""

    def __init__(self, work: Path, publish: CommitBuffer, first: int) -> None:
        self._folder = work / "embeddings" / LANDSCAPE
        self._publish = publish
        self._number = first
        self._ids: list[str] = []
        self._matrix = np.zeros((0, DIM), dtype=np.float32)
        self.count = 0

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        self._ids.extend(ids)
        self._matrix = np.concatenate([self._matrix, vectors])
        self.count += len(ids)
        while len(self._ids) >= ROWS_PER_SHARD:
            self._write(ROWS_PER_SHARD)

    def close(self) -> None:
        if self._ids:
            self._write(len(self._ids))
        self._publish.flush()

    def _write(self, rows: int) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        local = self._folder / part_name(self._number)
        embedding = pa.FixedSizeListArray.from_arrays(
            pa.array(self._matrix[:rows].ravel(), pa.float32()), DIM
        )
        table = pa.table(
            {"platform": [LANDSCAPE] * rows, "photo_id": self._ids[:rows], "embedding": embedding},
            schema=SCHEMA,
        )
        pq.write_table(table, local, compression="zstd")
        self._publish.add(local, f"{OUT_PREFIX}{part_name(self._number)}")
        self._ids, self._matrix = self._ids[rows:], self._matrix[rows:]
        self._number += 1


def copy_files(
    paths: Iterable[str],
    open_file: Callable[[str], IO[bytes]],
    remaining: set[int],
    parts: _Parts,
) -> None:
    """Copy the wanted photos of each source file, in order, until none are left."""
    for path in paths:
        if not remaining:
            break
        with open_file(path) as handle:
            photo_ids = pq.read_table(handle, columns=["photo_id"])["photo_id"].to_pylist()
        if not remaining.intersection(photo_ids):  # most files hold nothing left: skip their embeddings
            print(f"{Path(path).name}: 0 copied, {len(remaining)} left", flush=True)
            continue
        with open_file(path) as handle:
            table = pq.read_table(handle, columns=["photo_id", "embedding"])
        ids, vectors = copy_source_file(table, remaining)
        parts.add(ids, vectors)
        print(f"{Path(path).name}: {len(ids)} copied, {len(remaining)} left", flush=True)


def copied_photos(api: Any, fs: Any) -> set[int]:
    """Photo ids of the landscape embeddings already in the Hub."""
    done: set[int] = set()
    for path in hub.list_files(api, OUT_PREFIX):
        done.update(int(p) for p in hub.read_columns(fs, path, ["photo_id"])["photo_id"].to_pylist())
    return done


def run(
    api: Any,
    fs: Any,
    subset_ids: set[int],
    source_paths: list[str],
    open_file: Callable[[str], IO[bytes]],
    work: Path,
) -> int:
    """Copy the embeddings of the subset photos not yet in the Hub. Returns the number copied."""
    remaining = subset_ids - copied_photos(api, fs)
    existing = hub.list_files(api, OUT_PREFIX)
    first = max((part_number(p) for p in existing), default=-1) + 1
    parts = _Parts(work, CommitBuffer(api, "embeddings inat_landscape", limit=COPY_COMMIT_BYTES), first)
    copy_files(source_paths, open_file, remaining, parts)
    parts.close()
    return parts.count


def main() -> None:  # pragma: no cover - reads the source repo and the Hub; run() is tested
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    subset = pl.read_parquet(work_root() / "landscape" / SUBSET_FILE, columns=["photo_id"])
    files = sorted(
        f for f in api.list_repo_files(SOURCE_REPO, repo_type="dataset") if f.startswith(SOURCE_PREFIX)
    )

    def open_file(path: str) -> IO[bytes]:
        return fs.open(f"datasets/{SOURCE_REPO}/{path}", "rb")

    subset_ids = set(subset["photo_id"].unique().to_list())
    copied = run(api, fs, subset_ids, files, open_file, work_root())
    print(f"landscape embeddings: {copied} copied", flush=True)


if __name__ == "__main__":
    main()
