"""Fold the small per-shard files of the derived tables into packs (see packs.py), family by family.

    python -m georeset_photos pack --pr N [--source S] [--plan]

Every commit goes to the Hub pull request N (`refs/pr/N`), so main never holds a pack and the single files
it replaces at once: the merge of the pull request is the step that swaps them, after a check. A rerun lists
the pull request and skips what it already holds. The iNaturalist embeddings and scores also get their
`part-` names there (server-side copies, no upload).

Reads of the Hub go through `hub.fetch_bytes`: one paced GET per file (`hub.PACER`), each file fetched once
and packed from local memory. A pack is written under the job's work folder and deleted once its commit is
sent.
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete
from huggingface_hub.utils import EntryNotFoundError

from georeset_photos import hub, packs
from georeset_photos.config import hf_token, job_work
from georeset_photos.schema import ALL_SOURCES

OPS_PER_COMMIT = 900  # under the Hub's 1,000 operations per commit
ADD_BYTES_PER_COMMIT = 1_000_000_000
PAUSE_S = 60.0  # between commits: about 60 an hour, half the Hub's hourly limit
READ_WORKERS = 4

Piece = tuple[list[Any], int]  # the operations that must share a commit, and the bytes they upload
Fetch = Callable[[str], bytes]  # the bytes of one file of the dataset, by its repo path


def hub_fetch(path: str, revision: str = "main") -> bytes:
    """One file of the dataset at a revision (a branch, or refs/pr/N), paced and retried by fetch_bytes."""
    return hub.fetch_bytes(path, hf_token(), revision=revision)


def _read_all(fetch: Fetch, paths: list[str]) -> list[pa.Table]:
    """The tables of some files, in order. Each file is fetched once, READ_WORKERS at a time."""
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        return list(pool.map(lambda path: pq.read_table(io.BytesIO(fetch(path))), paths))


@dataclass
class Batch:
    """The operations of one commit, and the bytes it uploads."""

    operations: list[Any] = field(default_factory=list)
    add_bytes: int = 0

    def full(self, more_ops: int, more_bytes: int) -> bool:
        """Whether adding `more_ops` operations and `more_bytes` bytes would overflow this commit."""
        too_many = len(self.operations) + more_ops > OPS_PER_COMMIT
        return bool(self.operations) and (too_many or self.add_bytes + more_bytes > ADD_BYTES_PER_COMMIT)


def listing(api: hub.HubApi, folder: str, revision: str) -> dict[str, int]:
    """The Parquet files of one folder at `revision` (file name -> size), none if the folder is missing."""
    try:
        entries = api.list_repo_tree(
            hub.REPO, path_in_repo=folder, recursive=True, repo_type="dataset", revision=revision
        )
        return {
            e.path.rsplit("/", 1)[1]: e.size
            for e in entries
            if e.path.endswith(".parquet") and e.path.count("/") == folder.count("/") + 1
        }
    except EntryNotFoundError:
        return {}


def pack_table(tables: Sequence[pa.Table], labels: Sequence[str], column: str) -> pa.Table:
    """The tables of consecutive files as one, each row labelled with its file in `column`.

    A column of that name is replaced. The Hugging Face feature description, when the files have one, gets
    the column too.
    """
    labelled = [
        _without(table, column).append_column(column, pa.array([label] * table.num_rows, pa.string()))
        for table, label in zip(tables, labels, strict=True)
    ]
    return _with_feature(pa.concat_tables(labelled, promote_options="permissive"), column)


def _without(table: pa.Table, column: str) -> pa.Table:
    return table.drop_columns([column]) if column in table.column_names else table


def _with_feature(table: pa.Table, column: str) -> pa.Table:
    metadata = table.schema.metadata or {}
    if b"huggingface" not in metadata:
        return table
    described = json.loads(metadata[b"huggingface"])
    described.setdefault("info", {}).setdefault("features", {})[column] = {
        "dtype": "string",
        "_type": "Value",
    }
    return table.replace_schema_metadata({**metadata, b"huggingface": json.dumps(described).encode()})


@dataclass(frozen=True)
class Family:
    """The folders of one family for one source, and the unit of their files."""

    source: str
    folders: tuple[str, ...]

    @property
    def unit(self) -> str:
        """The unit of the family's file names."""
        return packs.unit_of(self.folders[0])


def plan(api: hub.HubApi, family: Family, revision: str) -> tuple[list[list[int]], list[dict[str, int]]]:
    """The runs of numbers to pack in a family, and the listing of each of its folders."""
    listings = [listing(api, folder, revision) for folder in family.folders]
    return packs.groups(packs.family_sizes(listings, family.unit)), listings


def _single(listing_of: dict[str, int], unit: str, number: int) -> str:
    """The name the single file `number` has in a folder: its unit's name, or `shard-` before a rename."""
    name = packs.single_name(unit, number)
    return name if name in listing_of else packs.single_name("shard", number)


def _run_piece(
    fetch: Fetch, family: Family, run: list[int], listings: list[dict[str, int]], work: Path
) -> Piece:
    """The pack of one run in every folder of the family, and the deletes of its files.

    Packs are written under `work`.
    """
    pieces = [
        _folder_piece(fetch, family, folder, run, lst, work)
        for folder, lst in zip(family.folders, listings, strict=True)
    ]
    return [op for ops, _ in pieces for op in ops], sum(size for _, size in pieces)


def _folder_piece(
    fetch: Fetch, family: Family, folder: str, run: list[int], listing_of: dict[str, int], work: Path
) -> Piece:
    """The pack of one run in one folder, written under `work`, and the deletes of the files it replaces."""
    unit = family.unit
    names = [_single(listing_of, unit, n) for n in run]
    labels = [f"{family.source}/{packs.single_name(unit, n)}" for n in run]
    tables = _read_all(fetch, [f"{folder}/{n}" for n in names])
    name = packs.pack_name(unit, run[0], run[-1])
    local = hub.write_parquet(pack_table(tables, labels, unit), work / folder / name)
    add = CommitOperationAdd(path_in_repo=f"{folder}/{name}", path_or_fileobj=str(local))
    return [add, *(CommitOperationDelete(path_in_repo=f"{folder}/{n}") for n in names)], local.stat().st_size


def _rename_pieces(family: Family, listings: list[dict[str, int]], packed: set[int]) -> Iterator[Piece]:
    """A server-side rename of every single file that stays but still has its old name."""
    for folder, listing_of in zip(family.folders, listings, strict=True):
        for old, new in packs.renames(listing_of, family.unit, packed):
            copy = CommitOperationCopy(src_path_in_repo=f"{folder}/{old}", path_in_repo=f"{folder}/{new}")
            yield [copy, CommitOperationDelete(path_in_repo=f"{folder}/{old}")], 0


def pieces(
    fetch: Fetch, family: Family, runs: list[list[int]], listings: list[dict[str, int]], work: Path
) -> Iterator[Piece]:
    """The pieces of a family, one at a time.

    A pack is written only when its piece is asked for: each run, then the renames of the single files
    that stay.
    """
    for run in runs:
        yield _run_piece(fetch, family, run, listings, work)
    yield from _rename_pieces(family, listings, {n for run in runs for n in run})


class Committer:
    """Sends pieces in as few commits as the limits allow, with a pause between commits.

    A piece is never split.
    """

    def __init__(
        self,
        api: hub.HubApi,
        revision: str,
        message: str,
        *,
        pause_s: float = PAUSE_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api, self._revision, self._message = api, revision, message
        self._pause_s, self._sleep = pause_s, sleep
        self._batch = Batch()
        self.sent = 0

    def add(self, piece: Piece) -> None:
        """Add a piece to the batch, committing the batch first when the piece would not fit."""
        ops, size = piece
        if self._batch.full(len(ops), size):
            self.flush()
        self._batch.operations += ops
        self._batch.add_bytes += size

    def flush(self) -> None:
        """Commit the batch, if any, after a pause when a commit was already sent."""
        operations = self._batch.operations
        if not operations:
            return
        if self.sent:
            self._sleep(self._pause_s)
        hub._retried(
            lambda: self._api.create_commit(
                hub.REPO,
                operations,
                commit_message=self._message,
                repo_type="dataset",
                revision=self._revision,
            ),
            hub.COMMIT_ATTEMPTS,
            hub.COMMIT_RETRY_S,
            self._sleep,
        )
        _clean(operations)
        self._batch = Batch()
        self.sent += 1


def _clean(operations: list[Any]) -> None:
    """Remove the local pack files of a commit once it is sent."""
    for op in operations:
        if isinstance(op, CommitOperationAdd):
            Path(str(op.path_or_fileobj)).unlink(missing_ok=True)


def families(sources: Sequence[str]) -> list[Family]:
    """Every family of the given sources."""
    return [Family(source, folders) for source in sources for folders in packs.families(source)]


def run(
    api: hub.HubApi,
    sources: Sequence[str],
    revision: str,
    work: Path,
    *,
    fetch: Fetch,
    only_plan: bool = False,
    pause_s: float = PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Pack every family of `sources` at `revision`. Returns the packs per family (planned or written)."""
    report: dict[str, int] = {}
    for family in families(sources):
        runs, listings = plan(api, family, revision)
        key = ",".join(family.folders)
        report[key] = len(runs)
        print(f"{key}: {len(runs)} packs of {sum(len(r) for r in runs)} files", flush=True)
        if only_plan:
            continue
        committer = Committer(api, revision, f"pack: {key}", pause_s=pause_s, sleep=sleep)
        for piece in pieces(fetch, family, runs, listings, work):
            committer.add(piece)
        committer.flush()
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m georeset_photos pack", description=__doc__)
    parser.add_argument("--pr", type=int, required=True, help="the Hub pull request that receives the packs")
    parser.add_argument(
        "--source", choices=ALL_SOURCES, action="append", help="only this source (repeatable)"
    )
    parser.add_argument("--plan", action="store_true", help="print the packs to write and stop")
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: pack the small per-shard files of the derived tables."""
    args = _parser().parse_args(argv)
    api, _ = hub.connect()
    revision = f"refs/pr/{args.pr}"
    run(
        api,
        args.source or ALL_SOURCES,
        revision,
        job_work("pack"),
        fetch=functools.partial(hub_fetch, revision=revision),
        only_plan=args.plan,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
