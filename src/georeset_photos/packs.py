"""Packed files: the rows of consecutive shards in one Parquet file, named after the range it covers.

The steps write one file per photo shard (`shard-NNNNN.parquet`), and the iNaturalist embeddings and scores
one file per part of their own table (`part-NNNNN.parquet`). `pack` folds small files into
`shards-AAAAA-BBBBB.parquet` (or `parts-AAAAA-BBBBB.parquet`), files of at most PACK_BYTES that hold the rows
of files AAAAA to BBBBB, each row with its file in a `shard` (or `part`) column, written as in the index:
`<source>/shard-NNNNN.parquet`. A step treats a shard as done when any file covers it, and only works on
single files, so it never reads a pack.

Files that always go together are a family: the captions of a model and their embeddings, the photo embeddings
and their scores. A family is packed with the same ranges in every folder, so its files keep matching names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeIs

from georeset_photos import layout
from georeset_photos.schema import LANDSCAPE

PACK_BYTES = 40_000_000  # under the 50 MB per Parquet file the card promises
_NAME = re.compile(r"^(shard|part)(s?)-(\d{5})(?:-(\d{5}))?\.parquet$")


@dataclass(frozen=True)
class Covered:
    """What one file name covers: its unit (shard or part), and the first and last numbers."""

    unit: str
    first: int
    last: int
    packed: bool

    def names(self) -> list[str]:
        """The single file names this file covers."""
        return [single_name(self.unit, n) for n in range(self.first, self.last + 1)]


def parse(name: str) -> Covered | None:
    """What the file `name` covers, or None for a name that is neither a single file nor a pack."""
    match = _NAME.match(name)
    if match is None:
        return None
    unit, plural, first, last = match.groups()
    if bool(plural) != (last is not None):
        return None
    start = int(first)
    return Covered(unit, start, int(last) if last else start, packed=bool(plural))


def single_name(unit: str, number: int) -> str:
    """The name of a single file, e.g. ('shard', 7) -> shard-00007.parquet."""
    return f"{unit}-{number:05d}.parquet"


def pack_name(unit: str, first: int, last: int) -> str:
    """The name of a pack, e.g. ('shard', 3, 9) -> shards-00003-00009.parquet."""
    return f"{unit}s-{first:05d}-{last:05d}.parquet"


def is_single(path: str) -> bool:
    """Whether the file at `path` holds one shard (or part), not a pack."""
    covered = parse(Path(path).name)
    return covered is not None and not covered.packed


def done_names(paths: Iterable[str]) -> set[str]:
    """The single file names covered by `paths`: a single file covers itself, a pack its range."""
    names: set[str] = set()
    for path in paths:
        covered = parse(Path(path).name)
        if covered is not None:
            names.update(covered.names())
    return names


def expand(paths: Iterable[str]) -> set[str]:
    """`paths` with every pack replaced by the single files it covers, in the same folder."""
    out: set[str] = set()
    for path in paths:
        folder, _, name = path.rpartition("/")
        covered = parse(name)
        names = covered.names() if covered is not None else [name]
        out.update(f"{folder}/{n}" if folder else n for n in names)
    return out


def unit_of(folder: str) -> str:
    """The unit of a folder: the iNaturalist embeddings and scores count parts of their own table."""
    top, _, rest = folder.partition("/")
    return "part" if top in ("embeddings", "scores") and rest == LANDSCAPE else "shard"


def families(source: str) -> list[tuple[str, ...]]:
    """The folder families of one source: the folders whose files are packed with the same ranges."""
    captions = [
        (f"captions/{model}/{source}", f"caption_embeddings/{model}/{source}")
        for model in layout.CAPTION_MODELS
    ]
    return [*captions, (f"embeddings/{source}", f"scores/{source}")]


def groups(sizes: dict[int, int], budget: int = PACK_BYTES) -> list[list[int]]:
    """Runs of consecutive numbers whose sizes add up to at most `budget`; runs of one number are left out.

    `sizes` maps each number that may be packed to its size (for a family, the largest of its files).
    """
    runs: list[list[int]] = [[]]
    total = 0
    for number in sorted(sizes):
        if _starts_run(runs[-1], number, total + sizes[number], budget):
            runs.append([])
            total = 0
        runs[-1].append(number)
        total += sizes[number]
    return [run for run in runs if len(run) > 1]


def _starts_run(current: list[int], number: int, total: int, budget: int) -> bool:
    """Whether `number` must start a new run: it does not follow the current run, or overflows it."""
    return bool(current) and (number != current[-1] + 1 or total > budget)


def family_sizes(listings: Sequence[dict[str, int]], unit: str) -> dict[int, int]:
    """The numbers of the single files present in every folder of a family, each with its largest size.

    `listings` (one or more) maps the file names of each folder to their sizes. The iNaturalist folders still
    hold their parts under `shard-` names until the first pack renames them, so both names are read there.
    """
    per_folder = [_numbers(listing, unit) for listing in listings]
    common = set.intersection(*(set(numbers) for numbers in per_folder))
    return {n: max(numbers[n] for numbers in per_folder) for n in common}


def _numbers(listing: dict[str, int], unit: str) -> dict[int, int]:
    """The number and size of each single file of a folder named with `unit` or `shard`."""
    parsed = [(parse(name), size) for name, size in listing.items()]
    return {c.first: size for c, size in parsed if _single_of(c, (unit, "shard"))}


def _single_of(covered: Covered | None, units: tuple[str, ...]) -> TypeIs[Covered]:
    """Whether a parsed name is a single file of one of `units`."""
    return covered is not None and not covered.packed and covered.unit in units


def renames(listing: Iterable[str], unit: str, packed: set[int]) -> list[tuple[str, str]]:
    """The (old, new) names of the single files of a `part` folder still named `shard-`, outside `packed`."""
    numbers = _old_numbers(listing) - packed if unit == "part" else set()
    return [(single_name("shard", n), single_name("part", n)) for n in sorted(numbers)]


def _old_numbers(listing: Iterable[str]) -> set[int]:
    """The numbers of the single files named `shard-`."""
    parsed = [parse(name) for name in listing]
    return {c.first for c in parsed if _single_of(c, ("shard",))}
