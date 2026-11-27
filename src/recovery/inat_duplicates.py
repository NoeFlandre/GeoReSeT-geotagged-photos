"""Photos listed more than once in the iNaturalist embeddings and scores, checked against the index.

Each part of embeddings/inaturalist has a score part of the same name in scores/inaturalist. A photo the
source lists twice has two rows in each. This reads the photo ids of every part once, and prints one JSON
report: the rows and photos of the scores, the embeddings and the index (iNaturalist only), the photos listed
twice, and the photos that the three do not share.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery inat-duplicates
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence

import polars as pl

from recovery import hub
from recovery.schema import LANDSCAPE

EMBEDDINGS = f"embeddings/{LANDSCAPE}/"
SCORES = f"scores/{LANDSCAPE}/"
INDEX = "index/"
BATCH = 256


def parts_with_duplicates(parts: Sequence[tuple[int, int]]) -> int:
    """How many parts hold a photo more than once: each part is (rows, distinct photos)."""
    return sum(1 for rows, distinct in parts if rows > distinct)


def summarise(scores: pl.DataFrame, embedded: pl.DataFrame, indexed: pl.DataFrame) -> dict[str, float]:
    """The rows and photos of the scores (photo_id, score_landscape), the embeddings (photo_id) and the index
    (photo_id, one row per index row), and how the three photo sets differ."""
    per_photo = scores.group_by("photo_id").agg(
        pl.len().alias("rows"),
        pl.col("score_landscape").n_unique().alias("values"),
        (pl.col("score_landscape").max() - pl.col("score_landscape").min()).alias("gap"),
    )
    stored = indexed.filter(pl.col("status") == "ok").select("photo_id")
    listed_twice = per_photo.filter(pl.col("rows") > 1).select("photo_id")
    scored = per_photo.select("photo_id")
    embedded_photos = embedded.select("photo_id").unique()
    indexed_photos = indexed.select("photo_id").unique()
    return {
        "score_rows": scores.height,
        "score_photos": per_photo.height,
        "score_photos_listed_twice": int((per_photo["rows"] > 1).sum()),
        "score_photos_with_different_scores": int((per_photo["values"] > 1).sum()),
        "score_gap_max": float(per_photo["gap"].max() or 0.0),
        "score_photos_gap_over_1e-6": int((per_photo["gap"] > 1e-6).sum()),
        "listed_twice_stored": listed_twice.join(stored, on="photo_id", how="semi").height,
        "embedding_rows": embedded.height,
        "embedding_photos": embedded_photos.height,
        "index_rows": indexed.height,
        "index_photos": indexed_photos.height,
        "scored_not_embedded": scored.join(embedded_photos, on="photo_id", how="anti").height,
        "embedded_not_scored": embedded_photos.join(scored, on="photo_id", how="anti").height,
        "scored_not_indexed": scored.join(indexed_photos, on="photo_id", how="anti").height,
        "indexed_not_scored": indexed_photos.join(scored, on="photo_id", how="anti").height,
    }


def _batches(paths: list[str]) -> list[list[str]]:
    return [paths[start : start + BATCH] for start in range(0, len(paths), BATCH)]


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    del argv
    api, fs = hub.connect()
    embedding_paths = hub.list_files(api, EMBEDDINGS)
    score_paths = hub.list_files(api, SCORES)
    embedded: list[pl.DataFrame] = []
    parts: list[tuple[int, int]] = []
    for batch in _batches(embedding_paths):
        for table in hub.read_each(fs, batch, ["photo_id"]):
            ids = pl.DataFrame(table)
            embedded.append(ids)
            parts.append((ids.height, ids["photo_id"].n_unique()))
    scores: list[pl.DataFrame] = []
    for batch in _batches(score_paths):
        scores.extend(pl.DataFrame(t) for t in hub.read_each(fs, batch, ["photo_id", "score_landscape"]))
    indexed: list[pl.DataFrame] = []
    for batch in _batches(hub.list_files(api, INDEX)):
        indexed.extend(
            pl.DataFrame(table).filter(pl.col("platform") == LANDSCAPE).select("photo_id", "status")
            for table in hub.read_each(fs, batch, ["platform", "photo_id", "status"])
        )
    report = summarise(pl.concat(scores), pl.concat(embedded), pl.concat(indexed))
    report["embedding_parts"] = len(embedding_paths)
    report["score_parts"] = len(score_paths)
    report["embedding_parts_with_duplicates"] = parts_with_duplicates(parts)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
