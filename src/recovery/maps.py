"""Maps of each subset (the landscape subset and each platform), drawn as the maps of the inat card are drawn.

Two maps per subset, written to dataset/assets/ as <subset>_counts.png and <subset>_pca.png:
  counts  photos per H3 cell (resolution 5), each resolution-4 cell the mean of its children
  pca     the mean SigLIP2 embedding of each resolution-4 cell (all its photos), projected on the 3
          first principal components of all cells, as red, green, blue

The landscape subset comes from recovery.landscape and recovery.landscape_embeddings; a platform's photos
come from its data shards (lat, lon) and its embeddings.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery maps   (then uploads the PNG files)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.embed import DIM
from recovery.hub import HubApi, HubFs
from recovery.landscape import SOURCE_REPO, SUBSET_COLUMNS, SUBSET_FILE, unique_photos
from recovery.landscape_embeddings import OUT_PREFIX, float_rows
from recovery.schema import EXTRA_SOURCES, LANDSCAPE, SOURCES

CELL_RESOLUTION = 5
DISPLAY_RESOLUTION = 4
PLATFORMS: tuple[str, ...] = tuple(source for source in (*SOURCES, *EXTRA_SOURCES) if source != LANDSCAPE)
LANDSCAPE_LABEL = "the landscape subset (score_contrast >= 0.04, at most 1,000 per H3 cell)"
LATITUDES = (-60, 85)
LAND = Path(__file__).parent / "assets" / "ne_110m_land.geojson"
ASSETS = Path("dataset") / "assets"
_EMPTY_PHOTOS = pl.DataFrame(schema={"photo_id": pl.String, "lat": pl.Float64, "lon": pl.Float64})
RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d2b5e"]
SURFACE = "#fcfcfb"
EMPTY = "#e3e2de"
TEXT_SECONDARY = "#52514e"
DPI = 200
_A1, _A2, _A3, _A4 = 1.340264, -0.081106, 0.000893, 0.003796
_M = np.sqrt(3) / 2


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth coordinates of each (lon, lat) in degrees, on a unit sphere."""
    theta = np.arcsin(_M * np.sin(np.radians(lat)))
    t2 = theta**2
    t6 = t2**3
    x = np.radians(lon) * np.cos(theta) / (_M * (_A1 + 3 * _A2 * t2 + t6 * (7 * _A3 + 9 * _A4 * t2)))
    return x, theta * (_A1 + _A2 * t2 + t6 * (_A3 + _A4 * t2))


def cell_rings(cells: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Each cell's projected outline, and the index of the cell each ring draws.

    A cell across ±180° gets a second ring on the other side of the map; the axes crop what lies outside.
    """
    rings, owners = [], []
    for i, cell in enumerate(cells):
        lat, lon = np.array(h3_int.cell_to_boundary(int(cell))).T
        if lon.max() - lon.min() > 180:
            lon = np.where(lon < 0, lon + 360, lon)
            rings.append(np.column_stack(equal_earth(lon - 360, lat)))
            owners.append(i)
        rings.append(np.column_stack(equal_earth(lon, lat)))
        owners.append(i)
    return rings, np.array(owners, dtype=np.int64)


def display_means(cells: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(parent cells, mean of the values of their children). `values` has one row per child cell."""
    matrix = values.reshape(len(cells), -1).astype(np.float64)
    parents = np.array([h3_int.cell_to_parent(int(c), DISPLAY_RESOLUTION) for c in cells], dtype=np.uint64)
    keys, inverse = np.unique(parents, return_inverse=True)
    sums = np.zeros((len(keys), matrix.shape[1]))
    np.add.at(sums, inverse, matrix)
    return keys, sums / np.bincount(inverse)[:, None]


def principal_axes(matrix: np.ndarray, components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(mean, axes): the mean row and the first principal axes (as columns) of the rows of `matrix`."""
    mean = matrix.mean(axis=0)
    centred = matrix - mean
    values, vectors = np.linalg.eigh(centred.T @ centred / max(len(matrix) - 1, 1))
    return mean, vectors[:, np.argsort(values)[::-1][:components]]


def rgb_from_scores(scores: np.ndarray, low_pct: float = 1, high_pct: float = 99) -> np.ndarray:
    """Each score column scaled to [0, 1] between its low and high percentiles (clipped at both ends)."""
    low, high = np.percentile(scores, [low_pct, high_pct], axis=0)
    return np.clip((scores - low) / np.where(high > low, high - low, 1.0), 0.0, 1.0)


def _figure() -> tuple[Figure, Any]:
    fig = Figure(figsize=(12, 6.4), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_subplot()
    ax.set_facecolor(SURFACE)
    return fig, ax


def _polygons(geojson: dict[str, Any]) -> list[np.ndarray]:
    """The outer ring of every land polygon, projected."""
    polygons = []
    for feature in geojson["features"]:
        geometry = feature["geometry"]
        groups = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for group in groups:
            lon, lat = np.array(group[0]).T
            polygons.append(np.column_stack(equal_earth(lon, lat)))
    return polygons


def _land(ax) -> None:
    ax.add_collection(
        PolyCollection(_polygons(json.loads(LAND.read_text())), facecolors=EMPTY, edgecolors="none")
    )


def _extent(ax) -> None:
    """Equal Earth over the maps' latitudes, no axes."""
    x = equal_earth(np.array([-180.0, 180.0]), np.zeros(2))[0]
    _, y = equal_earth(np.zeros(2), np.array(LATITUDES, dtype=float))
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(*y)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw(ax, cells: np.ndarray, colours: np.ndarray) -> None:
    rings, owners = cell_rings(cells)
    ax.add_collection(PolyCollection(rings, facecolors=colours[owners], edgecolors="none"))


def _caption(fig, text: str) -> None:
    fig.text(0.5, 0.04, textwrap.fill(text, 150), ha="center", va="top", color=TEXT_SECONDARY, fontsize=9)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    return path


def counts_map(cells: np.ndarray, counts: np.ndarray, path: Path, label: str) -> Path:
    """Photos per H3 cell, each display cell the mean of its children, on a log scale."""
    keys, means = display_means(cells, counts)
    values = means[:, 0]
    low = max(float(values.min()), 1e-9)
    norm = LogNorm(vmin=low, vmax=max(float(values.max()), 2 * low))
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    fig, ax = _figure()
    _land(ax)
    _draw(ax, keys, cmap(norm(np.maximum(values, low))))
    _extent(ax)
    colourbar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", fraction=0.04)
    colourbar.set_label("photos per cell, log scale")
    _caption(
        fig,
        f"Photos of {label} per H3 cell (resolution {CELL_RESOLUTION}), each resolution-{DISPLAY_RESOLUTION} "
        "cell the mean of its children. Light grey: land with no value; white: sea.",
    )
    return _save(fig, path)


def pca_map(cells: np.ndarray, means: np.ndarray, path: Path, label: str) -> Path:
    """Each resolution-4 cell's mean embedding projected on the 3 first principal components of all cells."""
    mean, axes = principal_axes(means)
    keys = cells
    rgb = rgb_from_scores((means - mean) @ axes)
    fig, ax = _figure()
    _land(ax)
    _draw(ax, keys, np.column_stack([rgb, np.ones(len(rgb))]))
    _extent(ax)
    _caption(fig, photo_pca_caption(label))
    return _save(fig, path)


def photo_pca_caption(label: str) -> str:
    """The caption under a photo PCA map."""
    return (
        f"Mean SigLIP2 embedding of all photos of each H3 cell (resolution 4) of {label}, projected on the "
        "3 first "
        "principal components of all cells, as red, green and blue. Places with similar colours have similar "
        "photos; a colour has no fixed meaning."
    )


def _add_part(sums: np.ndarray, counts: np.ndarray, table: Any, slot: dict[str, int], dim: int = DIM) -> None:
    """Add the embeddings of one part to the sum of their cell, for the photos listed in `slot`."""
    ids = table["photo_id"].to_pylist()
    rows = [i for i, photo in enumerate(ids) if photo in slot]
    if rows:
        slots = np.array([slot[ids[i]] for i in rows])
        np.add.at(sums, slots, float_rows(table["embedding"], rows, dim))
        np.add.at(counts, slots, 1)


def cell_means(
    api: HubApi, fs: HubFs, ranked: pl.DataFrame, prefix: str, dim: int = DIM
) -> tuple[np.ndarray, np.ndarray]:
    """(cells, mean embedding of their photos) read from the embedding files under `prefix` in the Hub.

    `ranked` has one row per photo: photo_id (string) and h3_cell. Reads one part at a time.
    """
    cell_of = ranked["h3_cell"].cast(pl.UInt64).to_numpy()
    cells = np.unique(cell_of)
    slot = dict(zip(ranked["photo_id"].to_list(), np.searchsorted(cells, cell_of).tolist(), strict=True))
    sums = np.zeros((len(cells), dim), dtype=np.float64)
    counts = np.zeros(len(cells))
    paths = hub.list_files(api, prefix)
    for start in range(0, len(paths), hub.READ_BATCH):
        for table in hub.read_each(fs, paths[start : start + hub.READ_BATCH], ["photo_id", "embedding"]):
            _add_part(sums, counts, table, slot, dim)
    return cells, sums / np.maximum(counts, 1)[:, None]


def to_place_cells(photos: pl.DataFrame) -> pl.DataFrame:
    """The photos with their H3 cell moved up to the resolution-4 cell that contains it."""
    parents = [h3_int.cell_to_parent(int(c), DISPLAY_RESOLUTION) for c in photos["h3_cell"].to_list()]
    return photos.with_columns(h3_cell=pl.Series(parents, dtype=pl.UInt64))


def platform_photos(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """One row per stored photo of a platform: photo_id, its H3 cell (resolution 5) and its rank in that cell.

    Photos without coordinates are left out.
    """
    tables = hub.read_each(fs, hub.list_shards(api, source), ["photo_id", "lat", "lon"])
    frames = [_EMPTY_PHOTOS, *(pl.DataFrame(table) for table in tables)]
    photos = pl.concat(frames).drop_nulls(["lat", "lon"])
    cells = [
        h3_int.latlng_to_cell(lat, lon, CELL_RESOLUTION)
        for lat, lon in zip(photos["lat"].to_list(), photos["lon"].to_list(), strict=True)
    ]
    return photos.with_columns(h3_cell=pl.Series(cells, dtype=pl.UInt64)).select(
        "photo_id", "h3_cell", cell_rank=pl.int_range(pl.len()).over("h3_cell")
    )


def subset_maps(
    api: HubApi, fs: HubFs, name: str, photos: pl.DataFrame, prefix: str, label: str
) -> list[tuple[Path, str]]:
    """The counts map and the PCA map of one subset: (local file, Hub path) pairs.

    `photos` has photo_id, h3_cell (UInt64) and cell_rank; `prefix` is the folder of the subset's embeddings.
    """
    per_cell = photos.group_by("h3_cell").len().sort("h3_cell")
    counts = counts_map(
        per_cell["h3_cell"].to_numpy(),
        per_cell["len"].to_numpy().astype(float),
        ASSETS / f"{name}_counts.png",
        label,
    )
    cells, means = cell_means(api, fs, to_place_cells(photos), prefix)
    pca = pca_map(cells, means, ASSETS / f"{name}_pca.png", label)
    return [(counts, f"assets/{counts.name}"), (pca, f"assets/{pca.name}")]


def landscape_uploads(api: HubApi, fs: HubFs, subset: pl.DataFrame) -> list[tuple[Path, str]]:
    """The maps of the landscape subset, as (local file, Hub path) pairs."""
    landscape = unique_photos(subset).with_columns(
        photo_id=pl.col("photo_id").cast(pl.String), h3_cell=pl.col("h3_cell").cast(pl.UInt64)
    )
    return subset_maps(api, fs, LANDSCAPE, landscape, OUT_PREFIX, LANDSCAPE_LABEL)


def platform_uploads(api: HubApi, fs: HubFs, source: str) -> list[tuple[Path, str]]:
    """The maps of one platform, as (local file, Hub path) pairs."""
    photos = platform_photos(api, fs, source)
    return subset_maps(api, fs, source, photos, f"embeddings/{source}/", f"the {source} photos")


def subset_uploads(
    api: HubApi, fs: HubFs, subset: pl.DataFrame, platforms: tuple[str, ...] = PLATFORMS
) -> list[tuple[Path, str]]:
    """The maps of the landscape subset, then of each platform, as (local file, Hub path) pairs."""
    uploads = landscape_uploads(api, fs, subset)
    for source in platforms:
        uploads += platform_uploads(api, fs, source)
    return uploads


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m recovery maps", description=__doc__)
    parser.add_argument("--source", choices=(LANDSCAPE, *PLATFORMS), help="one subset only (default: all)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    source = _parser().parse_args(argv).source
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    path = hf_hub_download(
        SOURCE_REPO, SUBSET_FILE, repo_type="dataset", token=token, local_dir=work_root() / "landscape"
    )
    subset = pl.read_parquet(path, columns=SUBSET_COLUMNS)
    if source == LANDSCAPE:
        uploads = landscape_uploads(api, fs, subset)
    elif source:
        uploads = platform_uploads(api, fs, source)
    else:
        uploads = subset_uploads(api, fs, subset)
    hub.commit(api, uploads, [], f"Add the maps of {source or 'each subset'}")


if __name__ == "__main__":
    main()
