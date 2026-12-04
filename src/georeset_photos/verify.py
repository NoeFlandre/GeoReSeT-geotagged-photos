"""Verify the dataset on the Hub: file sizes, shard numbers and stored photos.

Every Parquet file is under the size limit, no two files of one folder cover the same shard (or part) number,
and every photo is stored once.

Run:  HF_TOKEN=... python -m georeset_photos verify
Prints a report and exits with status 1 when a check fails.
"""

from __future__ import annotations

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain
from pathlib import PurePosixPath

from georeset_photos import hub, packs
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.schema import MAX_FILE_BYTES

PROGRESS_EVERY = 500


@dataclass(frozen=True)
class Report:
    """What the dataset check found: file sizes, number clashes and stored photos."""

    files: int
    largest_bytes: int
    too_big: list[str] = field(default_factory=list)
    clashes: list[str] = field(default_factory=list)
    stored: int = 0
    duplicates: int = 0

    @property
    def ok(self) -> bool:
        """Whether no file is too big, no two files of a folder share a number, no photo is stored twice."""
        return not self.too_big and not self.clashes and self.duplicates == 0


def _stored_counts(fs: HubFs, shards: list[str]) -> Counter[tuple[str, str]]:
    """How many times each photo has status ok. Shards are read a batch at a time, with progress printed."""
    counts: Counter[tuple[str, str]] = Counter()
    for start in range(0, len(shards), PROGRESS_EVERY):
        batch = shards[start : start + PROGRESS_EVERY]
        for table in hub.read_each(fs, batch, ["platform", "photo_id", "status"]):
            counts.update(key for key, status in hub.keyed_statuses(table) if status == "ok")
        print(f"read {start + len(batch):,} of {len(shards):,} shards", flush=True)
    return counts


def _sizes(fs: HubFs, files: list[str]) -> dict[str, int]:
    """Size of each file on the Hub, several files at a time."""
    with ThreadPoolExecutor(max_workers=hub.READ_WORKERS) as pool:
        return dict(zip(files, pool.map(lambda path: hub.file_size(fs, path), files), strict=True))


def _too_big(sizes: dict[str, int], max_bytes: int) -> list[str]:
    return sorted(path for path, size in sizes.items() if size > max_bytes)


def _numbers(path: str) -> list[tuple[str, str, int]]:
    """The (folder, unit, number) of each shard (or part) the file at `path` covers; none for other files."""
    covered = packs.parse(PurePosixPath(path).name)
    if covered is None:
        return []
    folder = str(PurePosixPath(path).parent)
    return [(folder, covered.unit, number) for number in range(covered.first, covered.last + 1)]


def _clashes(files: list[str]) -> list[str]:
    """The files that cover a shard (or part) number that another file of their folder covers too."""
    numbers = {path: _numbers(path) for path in files}
    covering = Counter(chain.from_iterable(numbers.values()))
    return sorted(path for path, keys in numbers.items() if any(covering[key] > 1 for key in keys))


def _duplicates(counts: Counter[tuple[str, str]]) -> int:
    return sum(1 for n in counts.values() if n > 1)


def check_dataset(api: HubApi, fs: HubFs, *, max_bytes: int = MAX_FILE_BYTES) -> Report:
    """Size of every Parquet file, and how many photos are stored, once or more than once."""
    files = hub.list_files(api, "")
    sizes = _sizes(fs, files)
    counts = _stored_counts(fs, hub.list_shards(api))
    return Report(
        files=len(files),
        largest_bytes=max(sizes.values(), default=0),
        too_big=_too_big(sizes, max_bytes),
        clashes=_clashes(files),
        stored=len(counts),
        duplicates=_duplicates(counts),
    )


def main() -> None:
    """Command line: check the dataset on the Hub; exits 1 on a problem."""
    api, fs = hub.connect()
    report = check_dataset(api, fs, max_bytes=MAX_FILE_BYTES)
    print(f"parquet files: {report.files}, largest {report.largest_bytes / 1e6:.1f} MB")
    print(f"photos stored: {report.stored:,}, stored more than once: {report.duplicates:,}")
    for path in report.too_big:
        print(f"TOO BIG: {path}")
    for path in report.clashes:
        print(f"NUMBER CLASH: {path}")
    print("OK" if report.ok else "FAILED")
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
