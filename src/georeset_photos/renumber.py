"""Renumber the dataset's shard files to contiguous numbers, with server-side copies.

The iNaturalist embedding and score parts get shard numbers too. No bytes move, and the commits are paced
under the Hub's limit.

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

Run one phase at a time:  python -m georeset_photos renumber <phase>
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

from georeset_photos.schema import shard_name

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


def _shard_numbers(paths: list[str]) -> dict[str, list[int]]:
    """The data shard numbers of each platform."""
    numbers: dict[str, list[int]] = defaultdict(list)
    for path in paths:
        if match := DATA_SHARD.match(path):
            numbers[match["platform"]].append(int(match["number"]))
    return numbers


def _embedding_part_numbers(paths: list[str]) -> list[int]:
    """The numbers of the iNaturalist embedding parts."""
    found = (PART_PATH.match(path) for path in paths)
    return [int(match["number"]) for match in found if match is not None and match["root"] == "embeddings"]


def plan(paths: Iterable[str]) -> dict[str, str]:
    """Old repo path -> new repo path, for every file whose number changes."""
    paths = list(paths)
    shard_maps = {platform: _ranks(found) for platform, found in _shard_numbers(paths).items()}
    part_map = _ranks(_embedding_part_numbers(paths))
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
    """The plan of the first run, saved in the work folder.

    A later phase must not plan again: by then some old names are gone.
    """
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
    """The three sets of a renumbering.

    The old paths copied straight to a free new name, those that collide with an old name (through tmp),
    and the old names that a new name overwrites.
    """
    names = set(moves)
    colliding = [old for old, new in moves.items() if new in names]
    return _direct(moves, set(colliding)), colliding, {moves[old] for old in colliding}


def _direct(moves: dict[str, str], colliding: set[str]) -> list[str]:
    return [old for old in moves if old not in colliding]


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


def _send(api, operations: list[Any], message: str) -> None:  # pragma: no cover
    """Send the operations in commits of PAGE, paced by SPACING_S."""
    from georeset_photos import hub

    for page in pages(operations):
        hub.send(api, list(page), message)
        time.sleep(SPACING_S)


def _listing(api) -> set[str]:  # pragma: no cover
    from georeset_photos import hub

    return set(hub.list_paths(api, ""))


def _copy_tmp(api, moves: dict[str, str]) -> None:  # pragma: no cover
    """A tmp copy that exists was made from a source that is still unchanged: skip it."""
    from huggingface_hub import CommitOperationCopy

    _, colliding, _ = sets(moves)
    now = _listing(api)
    todo = [old for old in colliding if tmp_path(old) not in now]
    _send(api, [CommitOperationCopy(old, tmp_path(old)) for old in todo], "renumber: copy to tmp")


def _copy_new(api, moves: dict[str, str]) -> None:  # pragma: no cover
    """Copy the old paths straight to their new names, skipping the copies made before.

    A copy whose destination exists was made before (its source may have been overwritten since). The tmp
    copies go last: they overwrite old names, whose content the direct copies must read first.
    """
    from huggingface_hub import CommitOperationCopy

    direct, colliding, _ = sets(moves)
    now = _listing(api)
    todo = [old for old in direct if moves[old] not in now]
    _send(api, [CommitOperationCopy(old, moves[old]) for old in todo], "renumber: copy to new names")
    _send(
        api, [CommitOperationCopy(tmp_path(old), moves[old]) for old in colliding], "renumber: copy from tmp"
    )


def _rewrite_step(api, fs, moves: dict[str, str]) -> None:  # pragma: no cover
    from georeset_photos import hub
    from georeset_photos.index import INDEX_PREFIX
    from georeset_photos.schema import SHAPE_FLAGS_DIR

    targets = [
        *hub.list_files(api, INDEX_PREFIX),
        *hub.list_files(api, f"{SHAPE_FLAGS_DIR}/"),
        *hub.list_paths(api, "meta/card_cache/"),
    ]
    rewrite(api, fs, moves, targets)


def _delete_old(api, moves: dict[str, str]) -> None:  # pragma: no cover
    from huggingface_hub import CommitOperationDelete

    _, _, overwritten = sets(moves)
    now = _listing(api)
    todo = [old for old in moves if old not in overwritten and old in now]
    _send(api, [CommitOperationDelete(old) for old in todo], "renumber: delete old names")


def _delete_tmp(api, moves: dict[str, str]) -> None:  # pragma: no cover
    from huggingface_hub import CommitOperationDelete

    _, colliding, _ = sets(moves)
    now = _listing(api)
    todo = [old for old in colliding if tmp_path(old) in now]
    _send(api, [CommitOperationDelete(tmp_path(old)) for old in todo], "renumber: delete tmp")


STEPS = {
    "copy-tmp": lambda api, fs, moves: _copy_tmp(api, moves),
    "copy-new": lambda api, fs, moves: _copy_new(api, moves),
    "rewrite": _rewrite_step,
    "delete-old": lambda api, fs, moves: _delete_old(api, moves),
    "delete-tmp": lambda api, fs, moves: _delete_tmp(api, moves),
    "verify": lambda api, fs, moves: verify(api, fs, moves, _listing(api)),
}


def run_phase(phase: str) -> None:  # pragma: no cover
    """Run one phase, or all of them in order.

    A phase skips what an earlier run already did, so it can be run again after a failure. The plan is the
    one saved by the first run.
    """
    from georeset_photos import hub

    if phase not in PHASES:
        raise SystemExit(f"unknown phase {phase!r}; the phases are: {', '.join(PHASES)}")
    api, fs = hub.connect()
    moves = saved_plan(lambda: plan(hub.list_paths(api, "")))
    names = PHASES[:-1] if phase == "all" else (phase,)
    for name in names:
        STEPS[name](api, fs, moves)
    print(f"{phase}: {len(moves)} moves", flush=True)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Run one phase, or `all`: python -m georeset_photos renumber <phase>."""
    args = list(argv or [])
    if not args:
        raise SystemExit(f"usage: python -m georeset_photos renumber <{'|'.join(PHASES)}>")
    run_phase(args[0])


def rewrite(api, fs, moves: dict[str, str], targets: list[str]) -> None:  # pragma: no cover
    """Point the shard values of the index parts, the shape360 flags and the card caches at their new paths.

    One commit, so the references move together or not at all. Run it once: a rerun moves them again.
    """
    from georeset_photos import hub
    from georeset_photos.config import work_root
    from georeset_photos.index import INDEX_PREFIX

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


def _dangling(fs, api, now: set[str]) -> int:  # pragma: no cover
    """The index values that name no file on the Hub."""
    import io

    from georeset_photos import hub
    from georeset_photos.index import INDEX_PREFIX

    tables = hub.parse_each(
        fs, hub.list_files(api, INDEX_PREFIX), lambda data: pq.read_table(io.BytesIO(data))
    )
    return sum(f"data/{value}" not in now for table in tables for value in table["shard"].to_pylist())


def _left(moves: dict[str, str], now: set[str], news: set[str]) -> list[str]:
    return [old for old in moves if old in now and old not in news]


def verify(api, fs, moves: dict[str, str], now: set[str]) -> None:  # pragma: no cover
    """Every new name exists, no old name is left, and every index value names a file."""
    news = set(moves.values())
    missing = [new for new in news if new not in now]
    left = _left(moves, now, news)
    print(
        {
            "missing_new": len(missing),
            "old_left": len(left),
            "dangling_index_values": _dangling(fs, api, now),
        },
        flush=True,
    )
