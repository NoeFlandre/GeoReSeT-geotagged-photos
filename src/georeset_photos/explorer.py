"""The sample of photos behind the GeoReSeT photos explorer Space.

The Space cannot read single photos from the Hub (an image shard is one 40 MB row group), so it ships its own
sample: a few hundred thousand openly licensed photos spread evenly over the Earth, each with a small WebP
thumbnail, both captions, both caption embeddings and its landscape score. Built in steps from one pinned
revision of the dataset, on Grid'5000 CPU jobs:

    plan      the photos of the sample, at most --per-cell per H3 cell     -> <out>/plan.parquet
    thumbs    the thumbnails of the planned photos of a part of the shards  -> <out>/thumbs/part-NNNNN.parquet
    captions  both captions and both caption embeddings of the planned photos
              -> <out>/captions/part-NNNNN.parquet, one part per job
    assemble  the files the Space reads                                     -> <out>/space/
    publish   the code of space/ to the Space, and the sample, with its card, to SAMPLE_REPO

`assemble` writes `photos.parquet` (one row per photo, in H3 cell order, with its captions and credit),
`thumbs.parquet` (the thumbnails, same order), `vectors-<model>.npy` (the caption embeddings, float16, same
order) and `meta.json` (the revision and the counts).

Only the image shards are read by name (`data/<platform>/shard-NNNNN.parquet`, from the `shard` column of
the index): the derived tables are read by folder and joined on platform and photo_id, whatever their files
are called.

`all` runs every step in one job (`--parts` thumbnail processes at once, and the captions beside them). On
Grid'5000:

    bash scripts/g5k/cpu_job.sh explorer all --revision <dataset commit> --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h3
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from georeset_photos import attribution, hub, layout, shards
from georeset_photos.config import work_root
from georeset_photos.hub import HubFs

FINEST = 6  # the finest Detail size: the sample takes one photo in each of its occupied cells
CELL_RESOLUTIONS = (2, 3, 4, 5, 6)  # the Detail sizes of the map: the sample has a cell column for each
CAPTION_DIMS = 1024  # the dimensions of a caption vector (Harrier)
RESOLUTION = 4  # the cells of the sample and of the map's own detail (H3 4, as in the corpus explorer)
SAMPLE = 219_000  # photos in the sample, the cap per (cell, platform) is solved to this total
THUMB_SIDE = 384
THUMB_QUALITY = 70
INDEX_COLUMNS = ["platform", "photo_id", "lat", "lon", "license", "status", "shard"]
MODELS = {"gemma": layout.GEMMA, "lfm": layout.LFM}
KEYS = ["platform", "photo_id"]


def cap(sizes: np.ndarray, target: int) -> int:
    """The largest per-group number keeping the total of ``min(size, cap)`` within ``target`` (1 at least)."""
    low, high = 1, int(sizes.max())
    while low < high:
        mid = (low + high + 1) // 2
        if np.minimum(sizes, mid).sum() <= target:
            low = mid
        else:
            high = mid - 1
    return low


def photo_id(platform: str, photo_id: str) -> str:
    """A photo's hash: the draw takes the smallest of these, an unbiased draw with no random seed."""
    return hashlib.sha256(f"{platform}/{photo_id}".encode()).hexdigest()


def finest(frame: pl.DataFrame, resolution: int = FINEST) -> pl.DataFrame:
    """One photo per occupied cell at ``resolution``, the smallest hash id; coarser cells are covered too."""
    cells = _cells(frame["lat"], frame["lon"], resolution)
    return (
        frame.with_columns(_finest=cells)
        .sort("id")
        .unique("_finest", keep="first", maintain_order=True)
        .drop("_finest")
    )


def solved(frame: pl.DataFrame, target: int) -> pl.DataFrame:
    """At most ``cap`` photos per (cell, platform), the smallest hash ids, the cap solved to ``target``."""
    keep = cap(frame.group_by("cell", "platform").len()["len"].to_numpy(), target)
    ranked = frame.with_columns(rank=pl.col("id").rank("ordinal").over("cell", "platform"))
    return ranked.filter(pl.col("rank") <= keep).drop("rank")


def _cells(lat: pl.Series, lon: pl.Series, resolution: int = RESOLUTION) -> pl.Series:
    return pl.Series([h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat, lon, strict=True)])


def _licensed(rows: pl.DataFrame) -> pl.DataFrame:
    """The rows with an open license, with its name and link (the others are dropped)."""
    licenses = {
        raw: lic for raw in rows["license"].unique().to_list() if (lic := attribution.license_of(raw))
    }
    return rows.filter(pl.col("license").is_in(list(licenses))).with_columns(
        license_name=pl.col("license").replace_strict({raw: lic.name for raw, lic in licenses.items()}),
        license_url=pl.col("license").replace_strict({raw: lic.url for raw, lic in licenses.items()}),
    )


SOURCES_SCHEMA = {"platform": pl.String, "photo_id": pl.String, "author": pl.String, "page": pl.String}
LANDMARKS_ATTRIBUTION = "https://s3.amazonaws.com/google-landmark/metadata/train_attribution.csv"


def wikimedia_sources(csv: Path | str) -> pl.DataFrame:
    """Author and Commons page of each Wikimedia photo, from the attribution file of Google Landmarks v2."""
    rows = pl.read_csv(csv, columns=["id", "url", "author"], schema_overrides={"id": pl.String})
    return rows.select(
        platform=pl.lit("wikimedia"),
        photo_id="id",
        author="author",
        page=pl.col("url").str.replace(r"^http://", "https://"),
    )


def plan(index: pl.DataFrame, target: int = SAMPLE, sources: pl.DataFrame | None = None) -> pl.DataFrame:
    """The photos of the sample, sorted by cell.

    They are stored, openly licensed and located, at most a cap per (H3 4 cell, platform), the cap solved to
    ``target``.

    `sources` gives the author and page of photos the index lacks: platform, photo_id, author, page.
    """
    rows = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    )
    rows = _licensed(rows).unique(KEYS)
    rows = rows.with_columns(cell=_cells(rows["lat"], rows["lon"]))
    rows = rows.with_columns(id=pl.Series([photo_id(p, i) for p, i in rows.select(KEYS).iter_rows()]))
    sample = finest(rows).drop("id")
    sample = sample.with_columns(
        **{f"cell_r{r}": _cells(sample["lat"], sample["lon"], r) for r in CELL_RESOLUTIONS if r != RESOLUTION}
    )
    known = pl.DataFrame(schema=SOURCES_SCHEMA) if sources is None else sources
    return _credited(sample.join(known, on=KEYS, how="left")).sort("cell", "platform", "photo_id")


def _credited(sample: pl.DataFrame) -> pl.DataFrame:
    """``sample`` with each photo's credit line and, where ``page`` is missing, its source page."""
    keys = zip(sample["platform"], sample["photo_id"], sample["author"], strict=True)
    lines, pages = zip(
        *((attribution.credit(p, a), attribution.source_page(p, i)) for p, i, a in keys), strict=True
    )
    return sample.with_columns(
        credit=pl.Series(lines, dtype=pl.String),
        page=pl.col("page").fill_null(pl.Series(pages, dtype=pl.String)),
    ).drop("license", "status", "author")


def thumbnail(data: bytes) -> bytes | None:
    """A WebP copy whose longest side is at most THUMB_SIDE pixels, or None when the image does not open."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            small = image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    small.thumbnail((THUMB_SIDE, THUMB_SIDE))
    out = io.BytesIO()
    small.save(out, "WEBP", quality=THUMB_QUALITY, method=6)
    return out.getvalue()


def vectors(keys: pl.DataFrame, table: pl.DataFrame) -> np.ndarray:
    """The embeddings of `table`, one row per row of `keys`, in that order, as float16."""
    joined = keys.join(table.select(*KEYS, "embedding"), on=KEYS, how="left", maintain_order="left")
    missing = joined["embedding"].null_count()
    if missing:
        raise ValueError(f"{missing} of {keys.height} photos have no embedding")
    return np.asarray(joined["embedding"].to_list(), dtype=np.float16)


# Reading the dataset at one revision. Derived tables (scores, captions, caption embeddings) are read whole
# folders at a time and joined on platform and photo_id, so any file layout of theirs works.


# Each read of a file on the Hub is one GET request. The Hub's quota is shared by every job of the account, so
# each process starts at most REQUESTS_PER_SECOND requests a second.
REQUESTS_PER_SECOND = float(os.environ.get("EXPLORER_REQUESTS_PER_SECOND", "10"))
_PACER = hub.Pacer(REQUESTS_PER_SECOND)


def read(fs: HubFs, path: str, columns: list[str], revision: str) -> pl.DataFrame:
    """Some columns of one Parquet file of the dataset at `revision`, in one paced GET."""
    _PACER.wait()
    data = hub.fetch_bytes(path, revision=revision)
    return pl.DataFrame(pq.read_table(io.BytesIO(data), columns=columns))


def read_matching(
    fs: HubFs,
    paths: list[str],
    columns: list[str],
    keys: pl.DataFrame,
    revision: str,
    workers: int = hub.READ_WORKERS,
) -> pl.DataFrame:
    """The rows of `keys` found in the files: their KEYS and `columns`, whatever the files are named.

    Each file is filtered as soon as it is read, so only the matching rows stay in memory.
    """

    def one(path: str) -> pl.DataFrame:
        return read(fs, path, [*KEYS, *columns], revision).join(keys, on=KEYS, how="semi")

    return pl.concat(hub.each(paths, one, workers), how="vertical_relaxed")


def _under(files: list[str], folder: str) -> list[str]:
    return sorted(p for p in files if p.startswith(folder))


def build_plan(
    fs: HubFs,
    files: list[str],
    revision: str,
    target: int = SAMPLE,
    sources: pl.DataFrame | None = None,
    workers: int = hub.READ_WORKERS,
) -> pl.DataFrame:
    """The plan of the dataset at `revision` (whose files are `files`), with each photo's landscape score."""
    tables = hub.read_each(fs, _under(files, "index/"), INDEX_COLUMNS, workers, revision)
    sample = plan(pl.concat(map(pl.DataFrame, tables), how="vertical_relaxed"), target, sources=sources)
    keys = sample.select(KEYS)
    scores = read_matching(fs, _under(files, "scores/"), ["score_landscape"], keys, revision, workers)
    return sample.join(scores.unique(KEYS), on=KEYS, how="left", maintain_order="left")


COUNT_RESOLUTIONS = (2, 3, 4, 5, 6)  # the Detail sizes of the explorer


def cell_counts(index: pl.DataFrame, resolutions: Sequence[int] = COUNT_RESOLUTIONS) -> pl.DataFrame:
    """Photos per cell and platform, at each resolution, over every openly licensed, located, stored photo.

    Columns: ``resolution``, ``cell``, ``platform``, ``photos``.
    """
    rows = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    )
    rows = _licensed(rows).select("platform", "lat", "lon")
    lat, lon = rows["lat"].to_list(), rows["lon"].to_list()
    frames = []
    for resolution in resolutions:
        cells = pl.Series(
            [h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat, lon, strict=True)], dtype=pl.String
        )
        frames.append(
            rows.select("platform")
            .with_columns(cell=cells, resolution=pl.lit(resolution, pl.UInt8))
            .group_by("resolution", "cell", "platform")
            .agg(photos=pl.len())
        )
    return pl.concat(frames)


def shard_thumbs(fs: HubFs, shard: str, wanted: pl.DataFrame, revision: str) -> pl.DataFrame:
    """The thumbnails of the `wanted` photos of one image shard (platform, photo_id, thumb)."""
    photos = read(fs, f"data/{shard}", [*KEYS, "image"], revision).join(wanted.select(KEYS), on=KEYS)
    thumbs = [thumbnail(image["bytes"]) for image in photos["image"].to_list()]
    return photos.select(KEYS).with_columns(thumb=pl.Series(thumbs, dtype=pl.Binary)).drop_nulls("thumb")


def _every(paths: list[str], part: tuple[int, int]) -> list[str]:
    """The files of one part: every n-th file of the sorted list, so the parts read each file once."""
    number, parts = part
    return [p for k, p in enumerate(sorted(paths)) if k % parts == number]


def merge_captions(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """One row per photo from the parts of the captions: the first value that is not null, of each column."""
    return pl.concat(frames, how="diagonal").group_by(KEYS).agg(pl.all().drop_nulls().first())


def read_captions(
    fs: HubFs,
    files: list[str],
    keys: pl.DataFrame,
    revision: str,
    part: tuple[int, int] = (0, 1),
    workers: int = hub.READ_WORKERS,
) -> pl.DataFrame:
    """The captions and caption embeddings of the `keys` photos held by the files of `part`, one row a photo.

    Each caption folder is split between the parts, so `merge_captions` of all the parts is the whole set.
    """
    found = []
    for short, model in MODELS.items():
        for folder, column in (("captions", "caption"), ("caption_embeddings", "embedding")):
            paths = _every(_under(files, f"{folder}/{model}/"), part)
            if paths:
                table = read_matching(fs, paths, [column], keys, revision, workers)
                found.append(table.rename({column: f"{column}_{short}"}))
    return merge_captions(found) if found else keys.head(0).select(KEYS)


def _write(frame: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression="zstd")
    return path


def run_thumbs(
    fs: HubFs,
    plan_frame: pl.DataFrame,
    part: tuple[int, int],
    revision: str,
    out: Path,
    workers: int = hub.READ_WORKERS,
) -> Path | None:
    """The thumbnails of the planned photos of the image shards in `part`, as one Parquet file.

    `workers` shards are read at once. A part without planned photos writes nothing and returns None.
    A part whose file exists is already done and is not read again, so a rerun resumes where it stopped.
    """
    target = out / "thumbs" / f"part-{part[0]:05d}.parquet"
    if target.exists():
        return target
    todo = [
        s
        for s in sorted(plan_frame["shard"].unique().to_list())
        if shards.in_part(s.rsplit("/", 1)[-1], part)
    ]
    if not todo:
        return None

    def one(shard: str) -> pl.DataFrame:
        wanted = plan_frame.filter(pl.col("shard") == shard)
        return shard_thumbs(fs, shard, wanted, revision)

    return _write(pl.concat(hub.each(todo, one, workers)), target)


def assemble(
    plan_frame: pl.DataFrame,
    thumbs: pl.DataFrame,
    captions: pl.DataFrame,
    counts: pl.DataFrame,
    revision: str,
    out: Path,
) -> dict[str, int]:
    """The files of the Space: photos.parquet, thumbs.parquet, vectors-<model>.npy and meta.json.

    A planned photo without its thumbnail, a caption or a caption embedding is left out.
    """
    extras = thumbs.join(captions, on=KEYS, how="inner")
    photos = plan_frame.join(extras, on=KEYS, how="inner", maintain_order="left")
    complete = pl.all_horizontal(pl.col(c).is_not_null() for c in extras.columns if c not in KEYS)
    photos = photos.filter(complete)
    _write(photos.select(*KEYS, "thumb"), out / "thumbs.parquet")
    _write(counts, out / "counts.parquet")
    for short in MODELS:
        np.save(
            out / f"vectors-{short}.npy",
            vectors(photos.select(KEYS), photos.rename({f"embedding_{short}": "embedding"})),
        )
    embeddings = [f"embedding_{short}" for short in MODELS]
    _write(photos.drop("thumb", "shard", *embeddings), out / "photos.parquet")
    totals = {"planned": plan_frame.height, "photos": photos.height}
    platforms = dict(photos.group_by("platform").len().sort("platform").iter_rows())
    meta = {"dataset": hub.REPO, "revision": revision, **totals, "platforms": platforms}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return totals


SPACE = "NoeFlandre/GeoReSeT-Photos-Explorer"
SAMPLE_REPO = "NoeFlandre/GeoReSeT-Photos-Explorer-data"
SPACE_HARDWARE = "zero-a10g"  # ZeroGPU
SPACE_CODE = Path(__file__).resolve().parents[2] / "space"
# The files of the Space that come from space/ in this repository (its tests and tooling stay here).
SPACE_FILES = ["README.md", "app.py", "requirements.txt", "photos_explorer/**"]
BYTECODE = ["**/__pycache__/**", "*.pyc"]
SAMPLE_CARD = """---
license: other
pretty_name: GeoReSeT Photos Explorer data
tags: [geospatial, image-captioning, landscape, photos]
---

# GeoReSeT Photos Explorer data

What the [GeoReSeT Photos Explorer](https://huggingface.co/spaces/{space}) Space reads: {photos:,} photos
spread evenly over the Earth, sampled from [GeoReSeT geotagged photos](https://huggingface.co/datasets/{dataset})
at revision
`{revision}`:

* `photos.parquet`: one row per photo, in H3 cell order, with its place, captions, landscape score and credit.
* `thumbs.parquet`: a small WebP thumbnail of each photo, in the same order.
* `vectors-lfm.npy` and `vectors-gemma.npy`: the embeddings of each photo's two captions, float16, same order.
* `counts.parquet`: photos per H3 cell and platform, over the whole dataset.
* `means.parquet`: the mean caption embedding per H3 cell and platform, over the whole dataset.
* `meta.json`: the dataset revision and the counts.

Each photo keeps the license and credit of its source; see the dataset card.
"""


def publish(
    api: Any, code: Path, sample: Path | None, space: str, revision: str, sample_repo: str = SAMPLE_REPO
) -> None:
    """Send the Space its code (replacing the old one) and, if given, the sample with its card to SAMPLE_REPO.

    The sample is too big for a Space (1 GB), so it goes to a dataset and the Space downloads it at startup.
    The Space is created on the first run, public, with the Gradio SDK, and asked to run on ZeroGPU.
    """
    api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.request_space_hardware(space, hardware=SPACE_HARDWARE)
    api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=code,
        allow_patterns=SPACE_FILES,
        delete_patterns=SPACE_FILES,
        ignore_patterns=BYTECODE,
        commit_message="Code from GeoReSeT-geotagged-photos/space",
    )
    if sample is not None:
        meta = json.loads((sample / "meta.json").read_text())
        (sample / "README.md").write_text(
            SAMPLE_CARD.format(
                space=space, dataset=hub.REPO, revision=meta["revision"][:7], photos=meta["photos"]
            )
        )
        api.create_repo(sample_repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            repo_id=sample_repo,
            repo_type="dataset",
            folder_path=sample,
            commit_message=f"Sample of {hub.REPO} at {revision}",
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m georeset_photos explorer", description=__doc__)
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--revision", required=True, help="commit of the dataset to read")
    parser.add_argument(
        "--out", type=Path, default=work_root() / "explorer", help="work folder shared by the steps"
    )
    parser.add_argument("--target", type=int, default=SAMPLE, help="plan: photos in the sample")
    parser.add_argument(
        "--part", type=shards.parse_part, default=(0, 1), help="i/n: this job's part of the shards"
    )
    parser.add_argument("--workers", type=int, default=hub.READ_WORKERS, help="files read at once")
    parser.add_argument("--parts", type=int, default=8, help="all: thumbnail processes at once")
    parser.add_argument("--space", default=SPACE, help="publish: the Space to update")
    parser.add_argument("--sample-repo", default=SAMPLE_REPO, help="publish: the dataset repo of the sample")
    parser.add_argument("--code-only", action="store_true", help="publish: send the code, not the sample")
    return parser


def _files(api: Any, args: argparse.Namespace) -> list[str]:  # pragma: no cover
    return api.list_repo_files(hub.REPO, repo_type="dataset", revision=args.revision)


class CellMeans:
    """Per resolution, cell and platform, the sum of its photos' unit caption vectors, added file by file.

    ``photo_cells`` has KEYS and a column per resolution (``cell_column``), one row per photo. Each vector
    adds to its photo's (cell, platform) at every resolution, so the means cover every photo of the dataset.
    """

    def __init__(
        self, photo_cells: pl.DataFrame, dims: int, resolutions: Sequence[int] = CELL_RESOLUTIONS
    ) -> None:
        self.resolutions = list(resolutions)
        self.groups: dict[int, pl.DataFrame] = {}
        photos = photo_cells.select(KEYS)
        for resolution in self.resolutions:
            column = cell_column(resolution)
            groups = photo_cells.select(cell=column, platform="platform").unique().sort("cell", "platform")
            self.groups[resolution] = groups
            index = photo_cells.select(cell=column, platform="platform").join(
                groups.with_row_index(f"i{resolution}"),
                on=["cell", "platform"],
                how="left",
                maintain_order="left",
            )
            photos = photos.with_columns(index[f"i{resolution}"])
        self.photos = photos
        self.sums = {r: np.zeros((g.height, dims)) for r, g in self.groups.items()}
        self.counts = {r: np.zeros(g.height, dtype=np.int64) for r, g in self.groups.items()}

    def add(self, embeddings: pl.DataFrame) -> None:
        """Add a batch of caption vectors (KEYS and ``embedding``), skipping photos not in the photo table."""
        joined = embeddings.join(self.photos, on=KEYS, how="inner")
        vectors = np.asarray(joined["embedding"].to_list(), dtype=np.float64).reshape(joined.height, -1)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        for resolution in self.resolutions:
            index = joined[f"i{resolution}"].to_numpy()
            np.add.at(self.sums[resolution], index, vectors)
            self.counts[resolution] += np.bincount(index, minlength=self.groups[resolution].height)

    def frame(self) -> pl.DataFrame:
        """One row per resolution, cell and platform with photos.

        Columns: ``resolution``, ``cell``, ``platform``, ``photos`` and ``vector``, the mean of their unit
        caption vectors. The mean is not brought back to unit length, so the rows of a cell's platforms pool,
        weighted by ``photos``, into the mean of any set of its platforms.
        """
        frames = []
        for resolution in self.resolutions:
            keep = self.counts[resolution] > 0
            counts = self.counts[resolution][keep]
            means = self.sums[resolution][keep] / counts[:, None]
            frames.append(
                self.groups[resolution]
                .filter(pl.Series(keep))
                .select(
                    resolution=pl.lit(resolution, pl.UInt8),
                    cell="cell",
                    platform="platform",
                    photos=pl.Series(counts, dtype=pl.Int64),
                    vector=pl.Series(means.astype(np.float32).tolist(), dtype=pl.List(pl.Float32)),
                )
            )
        return pl.concat(frames)


def cell_column(resolution: int) -> str:
    """The column of the photo's cell at ``resolution``: ``cell`` for the sample's own size."""
    return "cell" if resolution == RESOLUTION else f"cell_r{resolution}"


def photo_cells(index: pl.DataFrame, resolutions: Sequence[int] = CELL_RESOLUTIONS) -> pl.DataFrame:
    """Every open, located, stored photo: its key and its cell at each resolution (``cell_column``)."""
    rows = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    )
    rows = _licensed(rows).unique(KEYS)
    cells = {cell_column(r): _cells(rows["lat"], rows["lon"], r) for r in resolutions}
    return rows.select(KEYS).with_columns(**cells)


def local_means(
    folder: Path, dims: int = CAPTION_DIMS, resolutions: Sequence[int] = CELL_RESOLUTIONS
) -> pl.DataFrame:
    """The ``CellMeans`` frame of a local copy of the dataset's ``index/`` and ``caption_embeddings/``.

    The caption vectors are read a file at a time, so only one file's vectors are in memory.
    """
    index = pl.concat(
        [pl.read_parquet(p, columns=INDEX_COLUMNS) for p in sorted((folder / "index").glob("*.parquet"))],
        how="vertical_relaxed",
    )
    means = CellMeans(photo_cells(index, resolutions), dims=dims, resolutions=resolutions)
    for path in sorted((folder / "caption_embeddings").rglob("*.parquet")):
        means.add(pl.read_parquet(path, columns=[*KEYS, "embedding"]))
    return means.frame()


def _means(
    _api: Any, _fs: HubFs, args: argparse.Namespace, _part: tuple[int, int]
) -> None:  # pragma: no cover
    # The caption embeddings (about 35 GB) are downloaded once to the node's work folder, then read there.
    local = hub.download_folders(["index", "caption_embeddings"], work_root() / "means-hub", args.revision)
    _write(local_means(local), args.out / "means.parquet")
    shutil.rmtree(local)


def _counts(
    api: Any, fs: HubFs, args: argparse.Namespace, _part: tuple[int, int]
) -> None:  # pragma: no cover
    tables = hub.read_each(
        fs, _under(_files(api, args), "index/"), INDEX_COLUMNS, args.workers, args.revision
    )
    _write(
        cell_counts(pl.concat(map(pl.DataFrame, tables), how="vertical_relaxed")), args.out / "counts.parquet"
    )


def _plan(api: Any, fs: HubFs, args: argparse.Namespace, _part: tuple[int, int]) -> None:  # pragma: no cover
    sample = build_plan(
        fs,
        _files(api, args),
        args.revision,
        args.target,
        wikimedia_sources(LANDMARKS_ATTRIBUTION),
        args.workers,
    )
    _write(sample, args.out / "plan.parquet")


def _thumbs(
    _api: Any, fs: HubFs, args: argparse.Namespace, part: tuple[int, int]
) -> None:  # pragma: no cover
    run_thumbs(fs, pl.read_parquet(args.out / "plan.parquet"), part, args.revision, args.out, args.workers)


def _captions(
    api: Any, fs: HubFs, args: argparse.Namespace, part: tuple[int, int]
) -> None:  # pragma: no cover
    target = args.out / "captions" / f"part-{part[0]:05d}.parquet"
    if target.exists():  # done by an earlier run of the job
        return
    keys = pl.read_parquet(args.out / "plan.parquet").select(KEYS)
    _write(read_captions(fs, _files(api, args), keys, args.revision, part, args.workers), target)


def _assemble(
    _api: Any, _fs: HubFs, args: argparse.Namespace, _part: tuple[int, int]
) -> None:  # pragma: no cover
    plan_frame = pl.read_parquet(args.out / "plan.parquet")
    thumbs = pl.read_parquet(args.out / "thumbs" / "*.parquet")
    parts = sorted((args.out / "captions").glob("part-*.parquet"))
    captions = merge_captions([pl.read_parquet(p) for p in parts])
    counts = pl.read_parquet(args.out / "counts.parquet")
    print(
        json.dumps(assemble(plan_frame, thumbs, captions, counts, args.revision, args.out / "space")),
        flush=True,
    )


def _publish(
    api: Any, _fs: HubFs, args: argparse.Namespace, _part: tuple[int, int]
) -> None:  # pragma: no cover
    publish(
        api,
        SPACE_CODE,
        None if args.code_only else args.out / "space",
        args.space,
        args.revision,
        args.sample_repo,
    )


STEPS = {
    "counts": _counts,
    "means": _means,
    "plan": _plan,
    "thumbs": _thumbs,
    "captions": _captions,
    "assemble": _assemble,
    "publish": _publish,
}


def _step(args: argparse.Namespace, step: str, part: tuple[int, int] = (0, 1)) -> None:  # pragma: no cover
    """Run one step with the options of the command line, `part` for the thumbnails."""
    api, fs = hub.connect()
    STEPS[step](api, fs, args, part)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: run one step of the explorer build, or all of them."""
    args = _parser().parse_args(argv)
    if args.step != "all":
        _step(args, args.step, args.part)
        return
    _step(args, "plan")
    with ProcessPoolExecutor(args.parts + 1) as pool:
        jobs = [pool.submit(_step, args, "thumbs", (i, args.parts)) for i in range(args.parts)]
        jobs.append(pool.submit(_step, args, "captions"))
        for job in jobs:
            job.result()
    _step(args, "assemble")
    _step(args, "publish")
