"""Verify the dataset on the Hub: every Parquet file is under the size limit, and every photo is stored once.

Run:  HF_TOKEN=... python -m recovery verify
Prints a report and exits with status 1 when a check fails.
"""

from __future__ import annotations

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from huggingface_hub import HfApi, HfFileSystem

from recovery import hub
from recovery.config import hf_token
from recovery.hub import HubApi, HubFs
from recovery.schema import MAX_FILE_BYTES

PROGRESS_EVERY = 500


@dataclass(frozen=True)
class Report:
    files: int
    largest_bytes: int
    too_big: list[str] = field(default_factory=list)
    stored: int = 0
    duplicates: int = 0

    @property
    def ok(self) -> bool:
        return not self.too_big and self.duplicates == 0


def _stored_counts(fs: HubFs, shards: list[str]) -> Counter[tuple[str, str]]:
    """How many times each photo has status ok. Shards are read a batch at a time, with progress printed."""
    counts: Counter[tuple[str, str]] = Counter()
    for start in range(0, len(shards), PROGRESS_EVERY):
        batch = shards[start : start + PROGRESS_EVERY]
        for table in hub.read_each(fs, batch, ["platform", "photo_id", "status"]):
            counts.update(
                (p, i)
                for p, i, s in zip(
                    table["platform"].to_pylist(),
                    table["photo_id"].to_pylist(),
                    table["status"].to_pylist(),
                    strict=True,
                )
                if s == "ok"
            )
        print(f"read {start + len(batch):,} of {len(shards):,} shards", flush=True)
    return counts


def _sizes(fs: HubFs, files: list[str]) -> dict[str, int]:
    """Size of each file on the Hub, several files at a time."""
    with ThreadPoolExecutor(max_workers=hub.READ_WORKERS) as pool:
        return dict(zip(files, pool.map(lambda path: hub.file_size(fs, path), files), strict=True))


def _too_big(sizes: dict[str, int], max_bytes: int) -> list[str]:
    return sorted(path for path, size in sizes.items() if size > max_bytes)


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
        stored=len(counts),
        duplicates=_duplicates(counts),
    )


def main() -> None:
    token = hf_token()
    report = check_dataset(HfApi(token=token), HfFileSystem(token=token), max_bytes=MAX_FILE_BYTES)
    print(f"parquet files: {report.files}, largest {report.largest_bytes / 1e6:.1f} MB")
    print(f"photos stored: {report.stored:,}, stored more than once: {report.duplicates:,}")
    for path in report.too_big:
        print(f"TOO BIG: {path}")
    print("OK" if report.ok else "FAILED")
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
