"""Shape check of the 360° search: a 2:1 image whose two edges join up.

An equirectangular panorama is twice as wide as it is high, and it wraps around: its left edge and its right
edge show the same place. For each stored image at least MIN_WIDTH wide and within RATIO_TOLERANCE of 2:1, the
score is the difference between the two edge columns, divided by the typical difference between neighbouring
columns. Photos scoring within [SCORE_LOW, SCORE_HIGH] are flagged, and their rows go to the viewer config
shape360. These limits were fitted to 15 photos labelled by eye (8 panoramas, 7 not) and are not validated
on a larger set: review the subset before trusting it.

The sweep reads every stored shard that the flags table does not cover yet, so new fetches are included and
a rerun resumes where it stopped. The flags table is committed as parts every CHECKPOINT_SHARDS shards, so a
crash loses little.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos shape
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
from PIL import Image

from georeset_photos import hub
from georeset_photos.config import work_root
from georeset_photos.hub import CommitBuffer, HubApi, HubFs
from georeset_photos.schema import FEATURES, SHAPE_FLAGS_DIR, subset_name

CHECKPOINT_SHARDS = 100
MIN_WIDTH = 400
RATIO_TOLERANCE = 0.02
SCORE_LOW = 1.5
SCORE_HIGH = 3.1
SCORE_WIDTH = 1024
FLAGS_SCHEMA = pl.Schema(
    {
        "platform": pl.String,
        "photo_id": pl.String,
        "shard": pl.String,
        "width": pl.Int32,
        "height": pl.Int32,
        "candidate": pl.Boolean,
        "score": pl.Float64,
    }
)


def dimensions(image: bytes) -> tuple[int, int] | None:
    """Width and height from the image header, or None when the bytes are not a readable image."""
    try:
        return Image.open(io.BytesIO(image)).size
    except (OSError, ValueError):
        return None


def is_candidate(width: int, height: int) -> bool:
    """Wide enough, and twice as wide as high (within RATIO_TOLERANCE)."""
    return width >= MIN_WIDTH and abs(width / height - 2) <= RATIO_TOLERANCE


def wrap_score(image: bytes) -> float | None:
    """Edge-column difference over the typical neighbour-column difference (see the module doc).

    None when the pixels cannot be decoded: such a photo is not flagged.
    """
    try:
        picture = Image.open(io.BytesIO(image)).convert("RGB")
    except (OSError, ValueError):
        return None
    picture = picture.resize((SCORE_WIDTH, SCORE_WIDTH // 2), Image.Resampling.BILINEAR)
    pixels = np.asarray(picture, dtype=np.float32)
    edge = np.abs(pixels[:, 0] - pixels[:, -1]).mean()
    neighbours = np.abs(np.diff(pixels, axis=1)).mean()
    return float(edge / max(neighbours, 1e-6))


def _subset(
    table: pa.Table, chosen: list[int], widths: list[int], heights: list[int], scores: list[float]
) -> pa.Table:
    """The chosen rows with their width, height and score as columns, for the viewer."""
    subset = table.take(pa.array(chosen))
    subset = subset.append_column("width", pa.array(widths, pa.int32()))
    subset = subset.append_column("height", pa.array(heights, pa.int32()))
    subset = subset.append_column("score", pa.array(scores, pa.float64()))
    features = {
        **FEATURES,
        "width": {"dtype": "int32", "_type": "Value"},
        "height": {"dtype": "int32", "_type": "Value"},
        "score": {"dtype": "float64", "_type": "Value"},
    }
    return subset.replace_schema_metadata(
        {b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    )


def _bytes_of(image: dict[str, Any] | None) -> bytes | None:
    return None if image is None else image["bytes"]


def _size_of(data: bytes | None) -> tuple[int, int] | None:
    return None if data is None else dimensions(data)


def _candidate(size: tuple[int, int] | None) -> bool:
    return size is not None and is_candidate(*size)


def _score_of(data: bytes | None, candidate: bool) -> float | None:
    """The wrap score of a candidate photo; None for anything else."""
    return wrap_score(data) if data is not None and candidate else None


def _dims(size: tuple[int, int] | None) -> tuple[int, int]:
    """Width and height of a readable image; (0, 0) when there is none."""
    return (0, 0) if size is None else size


def in_band(score: pl.Expr) -> pl.Expr:
    """Photos whose score is in the flagged band (a polars expression; a missing score is not flagged)."""
    return ((score >= SCORE_LOW) & (score <= SCORE_HIGH)).fill_null(False)


def _flagged(size: tuple[int, int] | None, score: float | None) -> bool:
    return size is not None and score is not None and SCORE_LOW <= score <= SCORE_HIGH


def _measure(table: pa.Table) -> tuple[list[tuple[int, int] | None], list[bool], list[float | None]]:
    """Size, candidate flag and wrap score of each row's image (None where there is no readable image)."""
    images = [_bytes_of(image) for image in table["image"].to_pylist()]
    sizes = [_size_of(data) for data in images]
    candidates = [_candidate(size) for size in sizes]
    scores = [_score_of(data, candidate) for data, candidate in zip(images, candidates, strict=True)]
    return sizes, candidates, scores


def _flag_rows(
    table: pa.Table,
    shard: str,
    sizes: list[tuple[int, int] | None],
    candidates: list[bool],
    scores: list[float | None],
) -> pl.DataFrame:
    """One row per photo with a readable image."""
    rows = [
        (platform, photo_id, shard, *size, candidate, score)
        for platform, photo_id, size, candidate, score in zip(
            table["platform"].to_pylist(),
            table["photo_id"].to_pylist(),
            sizes,
            candidates,
            scores,
            strict=True,
        )
        if size is not None
    ]
    return pl.DataFrame(rows, schema=FLAGS_SCHEMA, orient="row")


def _flagged_subset(
    table: pa.Table, sizes: list[tuple[int, int] | None], scores: list[float | None]
) -> pa.Table | None:
    """The rows whose photo is flagged, with their size and score; None when no photo is flagged."""
    picks = [
        (i, *_dims(size), score or 0.0)
        for i, (size, score) in enumerate(zip(sizes, scores, strict=True))
        if _flagged(size, score)
    ]
    if not picks:
        return None
    chosen, widths, heights, values = zip(*picks, strict=True)
    return _subset(table, list(chosen), list(widths), list(heights), list(values))


def check(table: pa.Table, shard: str) -> tuple[pl.DataFrame, pa.Table | None]:
    """Shape flags of one shard: every photo with an image, and the flagged rows when there are any."""
    sizes, candidates, scores = _measure(table)
    return _flag_rows(table, shard, sizes, candidates, scores), _flagged_subset(table, sizes, scores)


def read_flags(api: HubApi, fs: HubFs) -> pl.DataFrame:
    """The shape flags table on the Hub, read from its parts (empty when there is none yet)."""
    paths = hub.list_files(api, f"{SHAPE_FLAGS_DIR}/")
    if not paths:
        return pl.DataFrame(schema=FLAGS_SCHEMA)
    return pl.concat([pl.DataFrame(table) for table in hub.read_each(fs, paths)], rechunk=False)


def _pending(api: HubApi, flags: pl.DataFrame) -> list[str]:
    """Shards on the Hub that the flags table does not cover yet."""
    seen = set(flags["shard"].unique().to_list()) if flags.height else set()
    return [shard for shard in hub.list_shards(api) if shard not in seen]


def _stage_subsets(fs: HubFs, shards: list[str], work: Path, publish: CommitBuffer) -> list[pl.DataFrame]:
    """Check `shards`, stage each viewer subset to publish, and return the flags rows of each shard."""
    frames = []
    for start in range(0, len(shards), hub.READ_BATCH):
        batch = shards[start : start + hub.READ_BATCH]
        for table, shard in zip(hub.read_each(fs, batch), batch, strict=True):
            rows, subset = check(table, shard)
            frames.append(rows)
            if subset is not None:
                source, name = shard.split("/")[1], Path(shard).name
                local = hub.write_parquet(subset, work / Path(SHAPE_FLAGS_DIR).name / source / name)
                publish.add(local, f"shape360/{source}/{name}")
    return frames


def _checkpoint(
    api: HubApi, fs: HubFs, flags: pl.DataFrame, shards: list[str], work: Path, publish: CommitBuffer
) -> pl.DataFrame:
    """Check `shards`, stage their subset files, add their flags, and commit the table as parts."""
    merged = pl.concat([flags, *_stage_subsets(fs, shards, work, publish)], how="vertical")
    publish.flush()
    parts = hub.table_parts(merged.to_arrow(), SHAPE_FLAGS_DIR, work / "flags")
    kept = {repo for _, repo in parts}
    stale = [path for path in hub.list_files(api, f"{SHAPE_FLAGS_DIR}/") if path not in kept]
    hub.commit(api, parts, stale, "shape360: flags")
    return merged


def sweep(api: HubApi, fs: HubFs, work: Path) -> pl.DataFrame:
    """Check every shard not yet in the shape flags table. Returns the full flags table."""
    flags = read_flags(api, fs)
    pending = _pending(api, flags)
    publish = CommitBuffer(api, "shape360: subset of flagged photos")
    for start in range(0, len(pending), CHECKPOINT_SHARDS):
        flags = _checkpoint(api, fs, flags, pending[start : start + CHECKPOINT_SHARDS], work, publish)
    return flags


PART_BYTES = 30_000_000


def _parts(tables: list[pa.Table]) -> list[pa.Table]:
    """Tables grouped into parts of about PART_BYTES each; the last part may be smaller."""
    groups: list[pa.Table] = []
    current: list[pa.Table] = []
    size = 0
    for table in tables:
        current.append(table)
        size += table.nbytes
        if size >= PART_BYTES:
            groups.append(pa.concat_tables(current, promote_options="permissive"))
            current, size = [], 0
    if current:
        groups.append(pa.concat_tables(current, promote_options="permissive"))
    return groups


DELETE_BATCH = 900  # the Hub takes about 1,000 operations a commit


def consolidate(api: HubApi, fs: HubFs, work: Path) -> int:
    """Merge the per-shard viewer files of shape360 into a few parts per source.

    The parts are added first, in one commit. The files they replace are removed afterwards, in batches of
    DELETE_BATCH, so every commit stays under the Hub's operation limit and no row goes missing from the Hub.
    Returns the number of parts written. Run it once the sweep has finished.
    """
    paths = hub.list_files(api, "shape360/")
    adds = _merged_parts(fs, paths, work)
    hub.commit(api, adds, [], "shape360: consolidate the flagged photos into a few parts")
    added = {repo for _, repo in adds}
    _remove_in_batches(api, [path for path in paths if path not in added])
    return len(adds)


def _merged_parts(fs: HubFs, paths: list[str], work: Path) -> list[tuple[Path, str]]:
    """The parts of each source's viewer files, written under work: (local file, Hub path)."""
    by_source: dict[str, list[str]] = {}
    for path in paths:
        by_source.setdefault(path.split("/")[1], []).append(path)
    adds: list[tuple[Path, str]] = []
    for source, files in sorted(by_source.items()):
        for number, table in enumerate(_parts(hub.read_each(fs, files))):
            name = subset_name(number)
            local = hub.write_parquet(table, work / "shape360_parts" / source / name)
            adds.append((local, f"shape360/{source}/{name}"))
    return adds


def _remove_in_batches(api: HubApi, stale: list[str]) -> None:
    """Remove the files in commits of DELETE_BATCH each."""
    for number, start in enumerate(range(0, len(stale), DELETE_BATCH), start=1):
        batch = stale[start : start + DELETE_BATCH]
        hub.commit(api, [], batch, f"shape360: remove the per-shard files merged into the parts ({number})")


def _repair_cli(api: HubApi, fs: HubFs) -> None:  # pragma: no cover
    have = _have_subsets(api)
    missing = missing_subsets(read_flags(api, fs), have)
    print(f"shape360: {len(missing)} shards to repair", flush=True)
    print(f"shape360: {repair(api, fs, work_root(), missing)} subset files written", flush=True)


def _have_subsets(api: HubApi) -> set[str]:  # pragma: no cover
    return {p.removeprefix("shape360/") for p in hub.list_files(api, "shape360/")}


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: flag the 360 photos, or `--consolidate` or `--repair` the flags."""
    api, fs = hub.connect()
    if argv and "--consolidate" in argv:
        print(f"shape360: {consolidate(api, fs, work_root())} parts written", flush=True)
        return
    if argv and "--repair" in argv:
        _repair_cli(api, fs)
        return
    sweep(api, fs, work_root())
    print("shape360 sweep done", flush=True)


def missing_subsets(flags: pl.DataFrame, have: set[str]) -> list[str]:
    """The shards (`<source>/<shard>`) with flagged photos whose subset file is not on the Hub yet."""
    flagged = flags.filter(pl.col("candidate") & in_band(pl.col("score")))
    shards = sorted({shard.removeprefix("data/") for shard in flagged.get_column("shard").to_list()})
    return [shard for shard in shards if shard not in have]


def repair(api: HubApi, fs: HubFs, work: Path, missing: Sequence[str]) -> int:  # pragma: no cover
    """Write the subset file of each shard in `missing`, and commit them. Returns the files written."""
    adds: list[tuple[Path, str]] = []
    for item in missing:
        _, subset = check(hub.read_table(fs, f"data/{item}"), item)
        if subset is not None:
            local = work / "shape360" / item.replace("/", "-")
            hub.write_parquet(subset, local)
            adds.append((local, f"shape360/{item}"))
    hub.commit(api, adds, [], f"shape360: subsets of {len(adds)} shards that had none")
    return len(adds)


if __name__ == "__main__":
    main(sys.argv[1:])
