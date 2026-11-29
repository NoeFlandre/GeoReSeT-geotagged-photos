"""Reads and writes on the dataset repo.

Reads ask only for the columns they need. Writes are batched: the Hub allows 128 commits per hour, so every
write goes through `commit`, and `CommitBuffer` groups many files into one commit.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    HfFileSystem,
    constants,
    hf_hub_url,
)
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import build_hf_headers, hf_raise_for_status, http_backoff

from recovery.config import hf_token
from recovery.download import FINAL_STATUSES
from recovery.schema import shard_name, shard_number

REPO = "NoeFlandre/GeoReSeT-geotagged-photos"
COMMIT_BYTES = 1_000_000_000
COMMIT_ATTEMPTS = 24
COMMIT_RETRY_S = 600
READ_WORKERS = 8
READ_ATTEMPTS = 12
READ_RETRY_S = 30
READ_BATCH = 8


class HubApi(Protocol):
    """The part of huggingface_hub.HfApi this package uses. Tests pass a fake with the same methods."""

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]: ...

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        recursive: bool = False,
        repo_type: str | None = None,
    ) -> Iterable[Any]: ...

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


def connect() -> tuple[HfApi, HfFileSystem]:
    """The Hub API and file system, both with the write token of the environment."""
    token = hf_token()
    return HfApi(token=token), HfFileSystem(token=token)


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


def _folder_paths(api: HubApi, folder: str | None) -> list[str]:
    """Paths of every entry under `folder` on the Hub (none when the folder is not there yet)."""
    try:
        entries = api.list_repo_tree(REPO, path_in_repo=folder, recursive=True, repo_type="dataset")
        return [entry.path for entry in entries]
    except EntryNotFoundError:
        return []


def list_paths(api: HubApi, prefix: str) -> list[str]:
    """Every file of the dataset repo whose path starts with `prefix`, Parquet or not."""
    folder = prefix.rsplit("/", 1)[0] if "/" in prefix else None
    return sorted(p for p in _folder_paths(api, folder) if p.startswith(prefix))


def list_files(api: HubApi, prefix: str) -> list[str]:
    """Parquet files of the dataset repo whose path starts with `prefix`.

    Only the folder of the prefix is listed: a listing of the whole repo costs one Hub API request per page of
    entries, every time, and many jobs list at once.
    """
    folder = prefix.rsplit("/", 1)[0] if "/" in prefix else None
    return sorted(p for p in _folder_paths(api, folder) if p.startswith(prefix) and p.endswith(".parquet"))


def list_blobs(api: HubApi, prefix: str) -> dict[str, str]:
    """Parquet files of the dataset repo whose path starts with `prefix`, with their blob ids.

    A blob id changes whenever the content of its file does, so a cache can tell whether a file is still the
    one it was built from."""
    folder = prefix.rsplit("/", 1)[0] if "/" in prefix else None
    try:
        entries = api.list_repo_tree(REPO, path_in_repo=folder, recursive=True, repo_type="dataset")
        return {
            e.path: e.blob_id
            for e in entries
            if getattr(e, "blob_id", None) and e.path.startswith(prefix) and e.path.endswith(".parquet")
        }
    except EntryNotFoundError:
        return {}


def list_shards(api: HubApi, source: str | None = None) -> list[str]:
    """Repo paths of the shards of one source, or of every source when source is None."""
    return list_files(api, "data/" if source is None else f"data/{source}/")


def repo_path(source: str, number: int) -> str:
    """Repo path of the shard `number` of a source."""
    return f"data/{source}/{shard_name(number)}"


def next_shard_number(paths: list[str]) -> int:
    """First shard number not used yet, so a new file never overwrites a shard."""
    return max((shard_number(Path(p).name) for p in paths), default=-1) + 1


def stage(table: pa.Table, work: Path, folder: str, name: str) -> Path:
    """Write `table` as a zstd Parquet file under work/folder, ready to commit. Returns the file."""
    local = work / folder / name
    local.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, local, compression="zstd")
    return local


def read_columns(fs: HubFs, path: str, columns: list[str]) -> pa.Table:
    """Read some columns of one Parquet file on the Hub."""
    with fs.open(f"datasets/{REPO}/{path}", "rb") as handle:
        return pq.read_table(handle, columns=columns)


def read_each(
    fs: HubFs, paths: list[str], columns: list[str] | None = None, workers: int = READ_WORKERS
) -> list[pa.Table]:
    """Read many files at once, in the order of `paths`: only `columns` of each, or whole files when None.

    Use it for small reads. For whole files, pass a few paths at a time: each table is held in memory.
    """

    def read(path: str) -> pa.Table:
        return read_table(fs, path) if columns is None else read_columns(fs, path, columns)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda path: _retry_reads(lambda: read(path)), paths))


def _retry_reads[T](read_once: Callable[[], T]) -> T:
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


def read_bytes(fs: HubFs, path: str) -> bytes:
    """A whole file of the Hub as bytes, in one download (no ranged reads, which the Hub may refuse)."""
    with fs.open(f"datasets/{REPO}/{path}", "rb") as handle:
        return handle.read()


def read_bytes_each(fs: HubFs, paths: list[str], workers: int = READ_WORKERS) -> list[bytes]:
    """`read_bytes` of many files at once, in the order of `paths`, rate-limit retries included."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda path: _retry_reads(lambda: read_bytes(fs, path)), paths))


def fetch_bytes(path: str, token: str | None = None) -> bytes:
    """A whole file of the Hub in one GET request: the file system makes a HEAD request before each read too,
    so this makes half the requests, which matters when the Hub rate-limits (429)."""
    response = http_backoff(
        "GET",
        hf_hub_url(REPO, path, repo_type="dataset"),
        headers=build_hf_headers(token=token),
        timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT,
    )
    hf_raise_for_status(response)
    return response.content


def parse_each[T](
    fs: HubFs,
    paths: list[str],
    parse: Callable[[bytes], T],
    workers: int = READ_WORKERS,
    read: Callable[[str], bytes] | None = None,
) -> list[T]:
    """Download and parse many whole files at once, in the order of `paths`, rate-limit retries included.

    `read` gets the bytes of one path (by default through `fs`). Only what `parse` returns is kept: each
    file's bytes are freed once parsed, so many files fit in memory.
    """
    fetch = read if read is not None else (lambda path: read_bytes(fs, path))

    def one(path: str) -> T:
        return parse(fetch(path))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda path: _retry_reads(lambda: one(path)), paths))


def file_size(fs: HubFs, path: str) -> int:
    """Size in bytes of a file on the Hub."""
    return int(fs.info(f"datasets/{REPO}/{path}")["size"])


def stored_photos(api: HubApi, fs: HubFs, source: str) -> tuple[set[tuple[str, str]], list[str]]:
    """Photos not to fetch again for one source: stored with status ok, or refused for good (403, 404, 410).

    Also returns the shard paths found."""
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
            if s == "ok" or s in FINAL_STATUSES
        )
    return done, paths
