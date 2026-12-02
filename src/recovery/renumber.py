"""Renumber the dataset's shard files to contiguous numbers, and the iNaturalist embedding and score parts
to shard
numbers, with server-side copies (no bytes move), in commits paced under the Hub's limit.

Per platform, the shards of data/<platform> are numbered 0..n-1 in their old order. The same mapping applies
to
every folder that holds the platform's shards. The iNaturalist embedding and score parts are numbered 0..n-1
in
their old order, as shard files. Parts that carry no shard number (shape360 consolidations) stay as they are.

The phases run in this order, so every reference points at a file that exists:
  copy-tmp    a file whose new name is another old name goes to _renumber/<old path> first
copy-new    the other files are copied to their new names, then the tmp copies to theirs (overwriting old
  names,
              whose content is safe in the tmp folder)
rewrite     the shard values of the index parts, the shape360 flags and the card caches move to the new
  paths
  delete-old  the old names that no new name replaced
  delete-tmp  the tmp copies
  verify      every new name exists, no old name is left, every index value resolves

Run one phase at a time:  python -m recovery renumber <phase>
"""

from __future__ import annotations

import io
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from recovery.schema import shard_name

SHARD_PATH = re.compile(
    r"^(?P<root>data|captions/[^/]+|caption_embeddings/[^/]+|embeddings|scores|shape360)/"
    r"(?P<platform>[^/]+)/shard-(?P<number>\d+)\.parquet$"
)
PART_PATH = re.compile(r"^(?P<root>embeddings|scores)/inaturalist/part-(?P<number>\d+)\.parquet$")
DATA_SHARD = re.compile(r"^data/(?P<platform>[^/]+)/shard-(?P<number>\d+)\.parquet$")
TMP = "_renumber/"
PAGE = 1000  # operations per commit: the project's rule
SPACING_S = 31  # seconds between commits: about 116 an hour, under the Hub's 128
PHASES = ("copy-tmp", "copy-new", "rewrite", "delete-old", "delete-tmp", "verify", "all")


def _ranks(numbers: Iterable[int]) -> dict[int, int]:
    """Each number mapped to its position among the sorted numbers: the contiguous numbering."""
    return {old: rank for rank, old in enumerate(sorted(set(numbers)))}


def plan(paths: Iterable[str]) -> dict[str, str]:
    """Old repo path -> new repo path, for every file whose number changes."""
    paths = list(paths)
    numbers: dict[str, list[int]] = defaultdict(list)
    part_numbers: list[int] = []
    for path in paths:
        if match := DATA_SHARD.match(path):
            numbers[match["platform"]].append(int(match["number"]))
        if (match := PART_PATH.match(path)) and match["root"] == "embeddings":
            part_numbers.append(int(match["number"]))
    shard_maps = {platform: _ranks(found) for platform, found in numbers.items()}
    part_map = _ranks(part_numbers)
    moves = {}
    for path in paths:
        target = _target(path, shard_maps, part_map)
        if target is not None and target != path:
            moves[path] = target
    return moves


def _target(path: str, shard_maps: dict[str, dict[int, int]], part_map: dict[int, int]) -> str | None:
    """The new path of one file, or None when its number stays."""
    if part := PART_PATH.match(path):
        rank = part_map.get(int(part["number"]))
        return None if rank is None else f"{part['root']}/inaturalist/{shard_name(rank)}"
    match = SHARD_PATH.match(path)
    if match is None:
        return None
    ranks = shard_maps.get(match["platform"], {})
    number = int(match["number"])
    if number not in ranks:
        return None
    return f"{match['root']}/{match['platform']}/{shard_name(ranks[number])}"


def tmp_path(path: str) -> str:
    """Where a file waits while its new name is still an old name."""
    return f"{TMP}{path}"


def saved_plan(make: Callable[[], dict[str, str]]) -> dict[str, str]:  # pragma: no cover
    """The plan of the first run, saved in the work folder. A later phase must not plan again: by then
    some old names are gone."""
    import json

    # the home folder, not the job's work folder: the plan must outlive the job
    path = Path.home() / "georeset-work" / "renumber" / "plan.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    moves = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(moves), encoding="utf-8")
    return moves


def sets(moves: dict[str, str]) -> tuple[list[str], list[str], set[str]]:
    """The old paths copied straight to a free new name, those that collide with an old name (through
    tmp), and the old names that a new name overwrites."""
    colliding = [old for old, new in moves.items() if new in moves]
    direct = [old for old, new in moves.items() if new not in moves]
    return direct, colliding, {new for new in moves.values() if new in moves}


def moved_relative(value: str, moves: dict[str, str]) -> str:
    """A shard value of the index, relative to data/ ('flickr/shard-00007.parquet')."""
    new = moves.get(f"data/{value}")
    return value if new is None else new.removeprefix("data/")


def moved_full(value: str, moves: dict[str, str]) -> str:
    """A full repo path, such as a card cache key or a flags shard ('data/...'), moved or unchanged."""
    return moves.get(value, value)


def pages(items: Sequence[Any], size: int = PAGE) -> Iterator[Sequence[Any]]:
    """The items in pages of `size`, in order."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def rewrite_column(table: pa.Table, values: Iterable[str]) -> pa.Table:
    """The table with its shard column replaced by `values`."""
    index = table.schema.get_field_index("shard")
    return table.set_column(index, "shard", pa.array(list(values), pa.string()))


def changed_shards(table: pa.Table, moves: dict[str, str], relative: bool) -> pa.Table | None:
    """The table with its shard values moved, or None when none of them changes."""
    values = table["shard"].to_pylist()
    move = moved_relative if relative else moved_full
    new = [move(value, moves) for value in values]
    return None if new == values else rewrite_column(table, new)


def run_phase(phase: str) -> None:  # pragma: no cover
    """Run one phase, or all of them in order, from a fresh listing. Commits are paced by SPACING_S.

    Each phase skips what an earlier run already did, so a phase can be run again after a failure.
    """
    from huggingface_hub import CommitOperationCopy, CommitOperationDelete

    from recovery import hub
    from recovery.index import INDEX_PREFIX
    from recovery.schema import SHAPE_FLAGS_DIR

    if phase not in PHASES:
        raise SystemExit(f"unknown phase {phase!r}; the phases are: {', '.join(PHASES)}")
    api, fs = hub.connect()
    moves = saved_plan(lambda: plan(hub.list_paths(api, "")))
    direct, colliding, overwritten = sets(moves)
    every = phase == "all"

    def send(operations: list[Any], message: str) -> None:
        for page in pages(operations):
            hub.send(api, list(page), message)
            time.sleep(SPACING_S)

    if phase == "copy-tmp" or every:
        # a tmp copy that exists was made from a source that is still unchanged: skip it
        now = set(hub.list_paths(api, ""))
        todo = [old for old in colliding if tmp_path(old) not in now]
        send([CommitOperationCopy(old, tmp_path(old)) for old in todo], "renumber: copy to tmp")
    if phase == "copy-new" or every:
        # a direct copy whose destination exists was made before (the source may be overwritten): skip it
        now = set(hub.list_paths(api, ""))
        todo = [old for old in direct if moves[old] not in now]
        send([CommitOperationCopy(old, moves[old]) for old in todo], "renumber: copy to the new names")
        send([CommitOperationCopy(tmp_path(old), moves[old]) for old in colliding], "renumber: copy from tmp")
    if phase == "rewrite" or every:
        targets = [
            *hub.list_files(api, INDEX_PREFIX),
            *hub.list_files(api, f"{SHAPE_FLAGS_DIR}/"),
            *hub.list_paths(api, "meta/card_cache/"),
        ]
        rewrite(api, fs, moves, targets)
    if phase == "delete-old" or every:
        now = set(hub.list_paths(api, ""))
        todo = [old for old in moves if old not in overwritten and old in now]
        send([CommitOperationDelete(old) for old in todo], "renumber: delete old names")
    if phase == "delete-tmp" or every:
        now = set(hub.list_paths(api, ""))
        todo = [old for old in colliding if tmp_path(old) in now]
        send([CommitOperationDelete(tmp_path(old)) for old in todo], "renumber: delete tmp")
    if phase == "verify" or every:
        verify(api, fs, moves, set(hub.list_paths(api, "")))
    print(f"{phase}: {len(moves)} moves, {len(colliding)} through tmp", flush=True)


def rewrite(api, fs, moves: dict[str, str], targets: list[str]) -> None:  # pragma: no cover
    """Point the shard values of the index parts, the shape360 flags and the card caches at their new paths.

    One commit, so the references move together or not at all. Run it once: a rerun moves them again.
    """

    from recovery import hub
    from recovery.config import work_root
    from recovery.index import INDEX_PREFIX

    work = work_root() / "renumber"
    tables = hub.parse_each(fs, targets, lambda data: pq.read_table(io.BytesIO(data)))
    adds = []
    for path, table in zip(targets, tables, strict=True):
        if "shard" not in table.column_names:
            continue
        changed = changed_shards(table, moves, relative=path.startswith(INDEX_PREFIX))
        if changed is not None:
            adds.append((hub.write_parquet(changed, work / path), path))
    hub.commit(api, adds, [], "renumber: the shard values of the index, the flags and the card caches")


def verify(api, fs, moves: dict[str, str], now: set[str]) -> None:  # pragma: no cover
    """Every new name exists, no old name is left, and every index value resolves to a file."""

    from recovery import hub
    from recovery.index import INDEX_PREFIX

    news = set(moves.values())
    missing = [new for new in news if new not in now]
    left = [old for old in moves if old in now and old not in news]
    tables = hub.parse_each(
        fs, hub.list_files(api, INDEX_PREFIX), lambda data: pq.read_table(io.BytesIO(data))
    )
    dangling = sum(f"data/{value}" not in now for table in tables for value in table["shard"].to_pylist())
    print({"missing_new": len(missing), "old_left": len(left), "dangling_index_values": dangling}, flush=True)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Run one phase, or `all`: python -m recovery renumber <phase>."""
    args = list(argv or [])
    if not args:
        raise SystemExit(f"usage: python -m recovery renumber <{'|'.join(PHASES)}>")
    run_phase(args[0])
