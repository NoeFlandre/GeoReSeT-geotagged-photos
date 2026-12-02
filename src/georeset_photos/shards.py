"""The shards a job works on: its part of a source, the shards with no output yet, and its time budget.

Several jobs share a source by parts: part K/N takes the shards whose number is K modulo N.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa

from georeset_photos import hub, packs
from georeset_photos.hub import CommitBuffer, HubApi


def parse_part(text: str) -> tuple[int, int]:
    """'K/N' as (K, N), with 0 <= K < N."""
    index, _, parts = text.partition("/")
    if not (parts.isdigit() and index.isdigit() and int(index) < int(parts) and int(parts) > 0):
        raise argparse.ArgumentTypeError(f"expected K/N with 0 <= K < N, got {text!r}")
    return int(index), int(parts)


def number(name: str) -> int:
    """The number of a shard or part file name: 42 for data/x/shard-00042.parquet."""
    return int(Path(name).stem.rsplit("-", 1)[1])


def in_part(name: str, part: tuple[int, int]) -> bool:
    """Whether the shard `name` belongs to part K of N: its number modulo N is K."""
    index, parts = part
    return number(name) % parts == index


def todo(paths: list[str], done: set[str], part: tuple[int, int]) -> list[str]:
    """The shard paths of `part` that have no output file yet, in order."""
    return [p for p in paths if Path(p).name not in done and in_part(Path(p).name, part)]


def deadline(budget_s: float | None) -> float | None:
    """The monotonic time at which the budget ends, or None for no budget."""
    return None if budget_s is None else time.monotonic() + budget_s


def budget_left(deadline: float | None) -> bool:
    """Whether a new shard may start: always when there is no deadline."""
    return deadline is None or time.monotonic() < deadline


def add_options(parser: argparse.ArgumentParser) -> None:
    """The --part and --budget-minutes options every shard job takes."""
    parser.add_argument(
        "--part", type=parse_part, default=(0, 1), help="K/N: only the shards whose number is K mod N"
    )
    parser.add_argument(
        "--budget-minutes", type=float, default=None, help="no new shard after this many minutes"
    )


def _done_names(api: HubApi, out_folder: str, source: str) -> set[str]:
    """The single file names that the outputs of a source cover: a pack covers its range."""
    return packs.done_names(hub.list_files(api, f"{out_folder}/{source}/"))


def _singles(api: HubApi, listing: str) -> list[str]:
    """The single-shard files of a Hub folder: packs are never inputs."""
    return [path for path in hub.list_files(api, listing) if packs.is_single(path)]


def run_shards(
    api: HubApi,
    source: str,
    *,
    build: Callable[[list[str]], list[pa.Table]],
    batch: int = 1,
    listing: str,
    out_folder: str,
    work: Path,
    label: str,
    verb: str,
    commit_bytes: int,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
    reverse: bool = False,
) -> int:
    """Build the output of every shard of `listing` in `part` that has none yet.

    `listing` is a Hub folder; a shard has its output when `out_folder/<source>/` holds a file for it (a
    pack there covers its range; packs in `listing` are never inputs). Each output is staged under work
    and committed in batches of `commit_bytes`.

    `build` takes the repo paths of up to `batch` shards and returns their output tables, in order.
    No new batch starts once the budget is spent. Returns the shards built.
    """
    ends_at = deadline(budget_s)
    done = _done_names(api, out_folder, source)
    buffer = CommitBuffer(api, label, limit=commit_bytes)
    pending = todo(_singles(api, listing), done, part)
    count = 0
    ordered = list(reversed(pending)) if reverse else pending
    for start in range(0, len(ordered), batch):
        if not budget_left(ends_at):
            break
        paths = ordered[start : start + batch]
        for path, table in zip(paths, build(paths), strict=True):
            name = Path(path).name
            local = hub.stage(table, work, f"{out_folder}/{source}", name)
            buffer.add(local, f"{out_folder}/{source}/{name}")
            count += 1
            print(f"{source} {name}: {verb} ({count} in this job)", flush=True)
    buffer.flush()
    return count
