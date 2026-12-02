"""Keep one row per iNaturalist photo in the embeddings and in the scores.

The source lists a photo once per observation, so a photo can have several rows in embeddings/inaturalist
and in scores/inaturalist. The first row of each photo (lowest part, then lowest row) is kept. The other rows
leave their part, and the score part of the same name loses the same rows, so both stay aligned. A part left
empty is deleted. The index has one row per photo already.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos inat-dedupe [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

from georeset_photos import hub
from georeset_photos.config import work_root
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.schema import LANDSCAPE

EMBEDDINGS = f"embeddings/{LANDSCAPE}/"
SCORES = f"scores/{LANDSCAPE}/"
BATCH = 256  # parts read at the same time, for their photo ids
PARTS_PER_COMMIT = 20  # rewritten part pairs (embeddings and scores) in one commit


def drops(ids: pl.DataFrame) -> pl.DataFrame:
    """The (part, row) of each row that repeats a photo; `ids` has the columns part, row and photo_id.

    The first row of each photo, in part order and then row order, is kept.
    """
    ordered = ids.sort(["part", "row"])
    repeated = ordered.group_by("photo_id").len().filter(pl.col("len") > 1).select("photo_id")
    rows = ordered.join(repeated, on="photo_id", how="semi")
    first = rows.unique("photo_id", keep="first", maintain_order=True).select(["part", "row"])
    return rows.join(first, on=["part", "row"], how="anti").select(["part", "row"])


def _photo_ids(fs: HubFs, paths: list[str]) -> pl.DataFrame:
    """The photo id of every row of the embedding parts, with its part index and row index."""
    frames: list[pl.DataFrame] = []
    for start in range(0, len(paths), BATCH):
        batch = paths[start : start + BATCH]
        for offset, table in enumerate(hub.read_each(fs, batch, ["photo_id"])):
            frames.append(
                pl.DataFrame(table)
                .select("photo_id")
                .with_columns(part=pl.lit(start + offset), row=pl.int_range(pl.len()))
            )
    return pl.concat(frames)


def find_drops(api: HubApi, fs: HubFs) -> tuple[dict[str, list[int]], dict[str, int]]:
    """The rows to drop from each embedding part (repo path -> sorted row indices), and every part's rows."""
    paths = hub.list_files(api, EMBEDDINGS)
    ids = _photo_ids(fs, paths)
    by_part: dict[str, list[int]] = {}
    for part, row in drops(ids).iter_rows():
        by_part.setdefault(paths[part], []).append(row)
    sizes = {
        path: n
        for path, n in zip(paths, ids.group_by("part").len().sort("part")["len"].to_list(), strict=True)
    }
    return {path: sorted(rows) for path, rows in by_part.items()}, sizes


def _kept(table: pa.Table, rows: list[int]) -> pa.Table:
    """The table without the rows at the given indices."""
    mask = np.ones(table.num_rows, dtype=bool)
    mask[rows] = False
    return table.filter(pa.array(mask))


def _flush(api: HubApi, staged: list[tuple[Path, str]], message: str) -> None:
    hub.commit(api, staged, [], message)
    for local, _ in staged:
        local.unlink()


def _rows_dropped(to_drop: dict[str, list[int]]) -> int:
    """The number of rows to drop, over all parts."""
    return sum(len(rows) for rows in to_drop.values())


def _dry_run_counts(to_drop: dict[str, list[int]], sizes: dict[str, int]) -> dict[str, int]:
    """What a run would do: the parts that would be left empty, and the others that would be rewritten."""
    deleted = sum(1 for path, rows in to_drop.items() if len(rows) == sizes[path])
    return {"parts_deleted": deleted, "parts_rewritten": len(to_drop) - deleted}


def _rewrite_part(fs: HubFs, work: Path, path: str, rows: list[int]) -> list[tuple[Path, str]] | None:
    """The staged embedding and score parts of one part without the rows to drop; None if none is left."""
    name = Path(path).name
    scores_path = SCORES + name
    embeddings = hub.read_table(fs, path)
    scores = hub.read_table(fs, scores_path)
    if scores["photo_id"].to_pylist() != embeddings["photo_id"].to_pylist():
        raise ValueError(f"{scores_path} does not hold the photos of {path} in the same order")
    kept_embeddings, kept_scores = _kept(embeddings, rows), _kept(scores, rows)
    if kept_embeddings.num_rows == 0:
        return None
    return [
        (hub.stage(kept_embeddings, work, "inat-dedupe", f"embeddings-{name}"), path),
        (hub.stage(kept_scores, work, "inat-dedupe", f"scores-{name}"), scores_path),
    ]


def run(api: HubApi, fs: HubFs, work: Path, *, dry_run: bool = False) -> dict[str, int]:
    """Drop the repeated rows from the embedding parts and their score parts. Returns the counts."""
    to_drop, sizes = find_drops(api, fs)
    report = {
        "rows_dropped": _rows_dropped(to_drop),
        "parts_rewritten": 0,
        "parts_deleted": 0,
    }
    if dry_run:
        return {**report, **_dry_run_counts(to_drop, sizes)}
    deletes: list[str] = []
    staged: list[tuple[Path, str]] = []
    for path, rows in sorted(to_drop.items()):
        parts = _rewrite_part(fs, work, path, rows)
        if parts is None:
            deletes += [path, SCORES + Path(path).name]
            report["parts_deleted"] += 1
            continue
        staged += parts
        report["parts_rewritten"] += 1
        if len(staged) >= 2 * PARTS_PER_COMMIT:
            _flush(api, staged, "dedupe: keep one row per iNaturalist photo")
            staged = []
    _flush(api, staged, "dedupe: keep one row per iNaturalist photo")
    hub.commit(api, [], deletes, "dedupe: delete iNaturalist parts left with no photo")
    return report


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: drop the duplicate iNaturalist rows (count them only with `--dry-run`)."""
    parser = argparse.ArgumentParser(prog="python -m georeset_photos inat-dedupe", description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="count the rows to drop, change nothing")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    api, fs = hub.connect()
    print(json.dumps(run(api, fs, work_root(), dry_run=args.dry_run)), flush=True)


if __name__ == "__main__":
    main()
