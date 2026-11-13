"""Reads and writes on the dataset repo.

Reads ask only for the columns they need. Writes are batched: the Hub allows 128 commits per hour, so every
write goes through `commit`, and `CommitBuffer` groups many files into one commit.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from recovery.schema import shard_name, shard_number

REPO = "NoeFlandre/GeoReSeT-geotagged-photos"
COMMIT_BYTES = 1_000_000_000  # staged bytes that trigger a commit (local disk stays bounded by this)
COMMIT_ATTEMPTS = 24  # 24 x 10 minutes: the Hub's commit limit resets within the hour
COMMIT_RETRY_S = 600
READ_WORKERS = 4  # reads are network-bound, but the Hub rate-limits (429) many at once
READ_ATTEMPTS = 12  # a read rate-limited by the Hub (429) waits and retries this many times
READ_RETRY_S = 30
READ_BATCH = 8  # whole files read at once: each shard is about 40 MB in memory


class HubApi(Protocol):
    """The part of huggingface_hub.HfApi this package uses. Tests pass a fake with the same methods."""

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]: ...

    def create_commit(
        self, repo_id: str, operations: list[Any], *, commit_message: str, repo_type: str | None = None
    ) -> object: ...


class HubFs(Protocol):
    """The part of huggingface_hub.HfFileSystem this package uses."""

    def open(self, path: str, mode: str = "rb") -> Any: ...

    def info(self, path: str) -> dict[str, Any]: ...


def _rate_limited(error: Exception) -> bool:
    """True for the Hub's 429 Too Many Requests (too many commits in the hour)."""
    return getattr(getattr(error, "response", None), "status_code", None) == 429


def _retry_later(error: Exception, attempt: int) -> bool:
    """Retry only a rate-limited commit, and only while attempts remain."""
    return _rate_limited(error) and attempt < COMMIT_ATTEMPTS


def _operations(adds: list[tuple[Path, str]], deletes: list[str]) -> list[Any]:
    """The commit operations for local files to add and repo files to delete."""
    operations: list[Any] = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(f)) for f, p in adds]
    return operations + [CommitOperationDelete(path_in_repo=p) for p in deletes]


def commit(
    api: HubApi,
    adds: list[tuple[Path, str]],
    deletes: list[str],
    message: str,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Add local files and delete repo files in one atomic commit. Nothing is sent if both lists are empty.

    A rate-limited commit (429) is retried every COMMIT_RETRY_S seconds, so a run waits for the
    hourly limit to reset instead of failing. Any other error is raised at once.
    """
    operations = _operations(adds, deletes)
    if not operations:
        return
    attempt = 1
    while True:
        try:
            api.create_commit(REPO, operations, commit_message=message, repo_type="dataset")
            return
        except Exception as error:
            if not _retry_later(error, attempt):
                raise
            attempt += 1
            sleep(COMMIT_RETRY_S)


class CommitBuffer:
    """Stage local files and send them in batches of about `limit` bytes.

    With `keep_local` the files stay on disk after their commit (the card reads the index parts from disk).
    """

    def __init__(
        self, api: HubApi, message: str, *, limit: int = COMMIT_BYTES, keep_local: bool = False
    ) -> None:
        self._api = api
        self._message = message
        self._limit = limit
        self._keep_local = keep_local
        self._staged: list[tuple[Path, str]] = []
        self._size = 0

    def add(self, local: Path, repo_path: str) -> None:
        self._staged.append((local, repo_path))
        self._size += local.stat().st_size
        if self._size >= self._limit:
            self.flush()

    def flush(self) -> None:
        if not self._staged:
            return
        commit(self._api, self._staged, [], self._message)
        if not self._keep_local:
            for local, _ in self._staged:
                local.unlink()
        self._staged, self._size = [], 0


def list_files(api: HubApi, prefix: str) -> list[str]:
    """Parquet files of the dataset repo whose path starts with `prefix`."""
    files = api.list_repo_files(REPO, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def list_shards(api: HubApi, source: str | None = None) -> list[str]:
    """Repo paths of the shards of one source, or of every source when source is None."""
    return list_files(api, "data/" if source is None else f"data/{source}/")


def repo_path(source: str, number: int) -> str:
    """Repo path of the shard `number` of a source."""
    return f"data/{source}/{shard_name(number)}"


def next_shard_number(paths: list[str]) -> int:
    """First shard number not used yet, so a new file never overwrites a shard."""
    return max((shard_number(Path(p).name) for p in paths), default=-1) + 1


def read_columns(fs: HubFs, path: str, columns: list[str]) -> pa.Table:
    """Read some columns of one Parquet file on the Hub."""
    with fs.open(f"datasets/{REPO}/{path}", "rb") as handle:
        return pq.read_table(handle, columns=columns)


def read_each(fs: HubFs, paths: list[str], columns: list[str] | None = None) -> list[pa.Table]:
    """Read many files at once, in the order of `paths`: only `columns` of each, or whole files when None.

    Use it for small reads. For whole files, pass a few paths at a time: each table is held in memory.
    """

    def read(path: str) -> pa.Table:
        return read_table(fs, path) if columns is None else read_columns(fs, path, columns)

    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        return list(pool.map(lambda path: _retry_reads(lambda: read(path)), paths))


def _retry_reads(read_once: Callable[[], pa.Table]) -> pa.Table:
    """Run a read again, after a wait, when the Hub rate-limits it (429). Other errors are raised at once."""
    attempt = 1
    while True:
        try:
            return read_once()
        except Exception as error:
            if not _rate_limited(error) or attempt >= READ_ATTEMPTS:
                raise
            attempt += 1
            time.sleep(READ_RETRY_S)


def read_table(fs: HubFs, path: str) -> pa.Table:
    """Read a whole Parquet file on the Hub, metadata included."""
    with fs.open(f"datasets/{REPO}/{path}", "rb") as handle:
        return pq.read_table(handle)


def row_count(fs: HubFs, path: str) -> int:
    """Number of rows of a Parquet file on the Hub, read from its footer only."""
    with fs.open(f"datasets/{REPO}/{path}", "rb") as handle:
        return pq.ParquetFile(handle).metadata.num_rows


def file_size(fs: HubFs, path: str) -> int:
    """Size in bytes of a file on the Hub."""
    return int(fs.info(f"datasets/{REPO}/{path}")["size"])


def stored_photos(api: HubApi, fs: HubFs, source: str) -> tuple[set[tuple[str, str]], list[str]]:
    """Photos already stored with status ok for one source, and the shard paths found."""
    paths = list_shards(api, source)
    done: set[tuple[str, str]] = set()
    for table in read_each(fs, paths, ["platform", "photo_id", "status"]):
        done.update(
            (p, i)
            for p, i, s in zip(
                table["platform"].to_pylist(),
                table["photo_id"].to_pylist(),
                table["status"].to_pylist(),
                strict=True,
            )
            if s == "ok"
        )
    return done, paths
