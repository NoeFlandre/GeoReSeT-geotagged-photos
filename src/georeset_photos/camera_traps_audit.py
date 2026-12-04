"""Location overlap of the camera-trap sources, and their duplicate photos.

Two photos are duplicates when their image bytes (SHA-256), their coordinates rounded to DECIMALS
and their H3 cell at RESOLUTION are all the same. Overlap is the H3 cells two sources share.
Only stored photos (status ok) count.

Run:  HF_TOKEN=... python -m georeset_photos camera-traps-audit   (reads the Hub)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import h3.api.basic_int as h3_int

from georeset_photos import hub
from georeset_photos.cap import located

SOURCES = ("iwildcam", "snapshotusa", "wildlife_insights", "wildobs")
RESOLUTION = 5  # H3 resolution 5, as the maps of the dataset
DECIMALS = 6  # coordinates are compared to this many decimals


@dataclass(frozen=True)
class Photo:
    """One stored camera-trap photo: its source, id, image digest and location."""

    source: str
    photo_id: str
    digest: str
    lat: float
    lon: float
    cell: int


def photo(source: str, photo_id: str, image: bytes, lat: float, lon: float) -> Photo:
    """A stored photo with the fields the audit compares."""
    lat, lon = round(lat, DECIMALS), round(lon, DECIMALS)
    return Photo(
        source,
        photo_id,
        hashlib.sha256(image).hexdigest(),
        lat,
        lon,
        h3_int.latlng_to_cell(lat, lon, RESOLUTION),
    )


def overlap(photos: Iterable[Photo]) -> dict[str, dict[str, dict[str, float]]]:
    """The overlap of each ordered pair of sources.

    The H3 cells they share, the photos of the first one in those cells, and the Jaccard index of their
    cell sets.
    """
    cells: dict[str, set[int]] = defaultdict(set)
    counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for found in photos:
        cells[found.source].add(found.cell)
        counts[found.source][found.cell] += 1
    result: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for first, second in permutations(cells, 2):
        shared = cells[first] & cells[second]
        result[first][second] = {
            "shared_cells": len(shared),
            "photos_in_shared_cells": sum(counts[first][cell] for cell in shared),
            "jaccard": len(shared) / len(cells[first] | cells[second]),
        }
    return dict(result)


def duplicates(photos: Iterable[Photo]) -> dict[tuple[str, str], int]:
    """The number of duplicate photo pairs for each pair of sources."""
    groups: dict[tuple[str, float, float, int], list[Photo]] = defaultdict(list)
    for found in photos:
        groups[(found.digest, found.lat, found.lon, found.cell)].append(found)
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for members in groups.values():
        for pair in _source_pairs(members):
            pairs[pair] += 1
    return dict(pairs)


def _source_pairs(members: list[Photo]) -> Iterator[tuple[str, str]]:
    """The source pair of each two photos of the group that come from different sources."""
    for i, first in enumerate(members):
        for second in members[i + 1 :]:
            if first.source != second.source:
                low, high = sorted((first.source, second.source))
                yield low, high


def _source_summary(photos: list[Photo], source: str) -> dict:
    """The photos and H3 cells of one source."""
    mine = [found for found in photos if found.source == source]
    return {"photos": len(mine), "cells": len({found.cell for found in mine})}


def report(photos: list[Photo]) -> dict:
    """The photos and cells of each source, the overlap of each pair, and their duplicate pairs."""
    sources = {
        source: _source_summary(photos, source) for source in sorted({found.source for found in photos})
    }
    return {
        "sources": sources,
        "overlap": overlap(photos),
        "duplicates": {f"{first}|{second}": count for (first, second), count in duplicates(photos).items()},
    }


def markdown(data: dict) -> str:
    """The report as two Markdown tables: the sources, then each pair of sources (each pair once)."""
    lines = ["| source | photos | H3 cells |", "| --- | --- | --- |"]
    lines += [f"| {source} | {row['photos']} | {row['cells']} |" for source, row in data["sources"].items()]
    lines += [
        "",
        "| first | second | shared cells | photos in shared cells | Jaccard | duplicate pairs |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    names = sorted(data["sources"])
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            row = data["overlap"].get(first, {}).get(second)
            if row is None:
                continue
            dup = data["duplicates"].get(f"{first}|{second}", 0)
            lines.append(
                f"| {first} | {second} | {row['shared_cells']} | {row['photos_in_shared_cells']} | "
                f"{row['jaccard']:.2f} | {dup} |"
            )
    return "\n".join(lines) + "\n"


def read_photos(api: hub.HubApi, fs: hub.HubFs, source: str) -> list[Photo]:  # pragma: no cover
    """The stored photos of one source, read shard by shard: only their hash and coordinates are kept."""
    found: list[Photo] = []
    for path in hub.list_shards(api, source):
        rows = hub.read_columns(fs, path, ["photo_id", "status", "lat", "lon", "image"]).to_pylist()
        found.extend(
            photo(source, row["photo_id"], row["image"]["bytes"], row["lat"], row["lon"])
            for row in rows
            if located(row)
        )
    return found


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: write the camera-trap audit report to a folder (default `camera_traps_audit`)."""
    args = list(sys.argv[1:] if argv is None else argv)
    out = Path(args[0] if args else "camera_traps_audit")
    api, fs = hub.connect()
    photos = [found for source in SOURCES for found in read_photos(api, fs, source)]
    data = report(photos)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(data, indent=2))
    (out / "report.md").write_text(markdown(data))
    api.upload_folder(
        repo_id=hub.REPO,
        repo_type="dataset",
        folder_path=out,
        path_in_repo="meta/audits/camera_traps",
        commit_message="Camera-trap audit: location overlap and duplicate photos",
    )
    print(markdown(data), flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
