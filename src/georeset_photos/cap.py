"""The density cap: in each H3 cell (resolution 5) of a capped platform, keep CAP photos and drop the rest.

Mapillary and wikimedia are capped; the other platforms are not. Within a cell the photos kept are the
CAP whose SHA-256 key (fixed seed, platform and photo id) sorts first, so the choice is deterministic and does
not depend on the order of the rows. The dropped photos are removed from every table of the dataset;
nothing records them.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Iterator

from georeset_photos import hub

CAP = 1000  # photos per H3 cell
SEED = "georeset-cap-v1"
CAPPED_PLATFORMS = ("mapillary", "wikimedia")


def rank_key(platform: str, photo_id: str) -> str:
    """The sort key of a photo within its cell: fixed by the seed, the platform and the photo id."""
    return hashlib.sha256(f"{SEED}:{platform}:{photo_id}".encode()).hexdigest()


def select_drops(
    rows: Iterable[tuple[str, str, int]], *, cap: int = CAP, platforms: tuple[str, ...] = CAPPED_PLATFORMS
) -> set[tuple[str, str]]:
    """The (platform, photo id) of the photos to drop, from (platform, photo id, H3 cell) rows.

    In each cell of a capped platform with more than `cap` photos, all but the `cap` with the smallest keys.
    """
    cells: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    for platform, photo_id, cell in rows:
        if platform in platforms:
            cells[(platform, cell)].append((platform, photo_id))
    dropped: set[tuple[str, str]] = set()
    for members in cells.values():
        if len(members) > cap:
            ranked = sorted(members, key=lambda pair: rank_key(*pair))
            dropped.update(ranked[cap:])
    return dropped


def _index_rows(api: hub.HubApi, fs: hub.HubFs) -> Iterator[dict]:  # pragma: no cover
    """Every row of the index on the Hub, for the columns the cap needs."""
    from georeset_photos.index import INDEX_PREFIX

    columns = ["platform", "photo_id", "lat", "lon", "status", "shard"]
    for path in hub.list_files(api, INDEX_PREFIX):
        yield from hub.read_columns(fs, path, columns).to_pylist()


def located(row: dict) -> bool:
    """True for a stored photo with coordinates."""
    return row["status"] == "ok" and row["lat"] is not None and row["lon"] is not None


def _located_rows(api: hub.HubApi, fs: hub.HubFs) -> list[dict]:  # pragma: no cover
    """The index rows that are stored and have coordinates."""
    return [row for row in _index_rows(api, fs) if located(row)]


def dropped_photos(api: hub.HubApi, fs: hub.HubFs) -> list[tuple[str, str, str]]:  # pragma: no cover
    """(platform, photo id, shard) of every photo above the cap, read from the index on the Hub."""
    import h3.api.basic_int as h3_int

    from georeset_photos.platform_density import RESOLUTION

    rows = _located_rows(api, fs)
    cells = [
        (r["platform"], r["photo_id"], h3_int.latlng_to_cell(r["lat"], r["lon"], RESOLUTION)) for r in rows
    ]
    shard_of = {(r["platform"], r["photo_id"]): r["shard"] for r in rows}
    return [(p, i, shard_of[(p, i)]) for p, i in sorted(select_drops(cells))]


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    """Select the photos above the cap and write them to `dropped.parquet` in the work folder (a check).

    Nothing is changed on the Hub here: the drop itself is `python -m georeset_photos rewrite-cap`.
    """
    import argparse
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from georeset_photos.config import work_root

    parser = argparse.ArgumentParser(prog="python -m georeset_photos cap", description=__doc__)
    parser.add_argument("--out", type=Path, default=work_root() / "cap")
    args = parser.parse_args(argv)
    api, fs = hub.connect()
    drops = dropped_photos(api, fs)
    table = pa.table(
        {
            "platform": [p for p, _, _ in drops],
            "photo_id": [i for _, i, _ in drops],
            "shard": [s for _, _, s in drops],
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out / "dropped.parquet")
    per_platform: dict[str, int] = {}
    for platform, _, _ in drops:
        per_platform[platform] = per_platform.get(platform, 0) + 1
    print({"dropped": len(drops), "per_platform": per_platform}, flush=True)
