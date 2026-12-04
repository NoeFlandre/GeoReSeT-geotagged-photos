"""Maps of each subset (the landscape subset and each platform), drawn as the maps of the inat card are drawn.

Two maps per subset, written to dataset/assets/ as photos_counts_<subset>.png and photos_pca_<subset>.png:
  counts  photos per H3 cell (resolution 4)
  pca     the mean SigLIP2 embedding of each H3 cell (resolution 4), projected on the 3 first principal
          components of all cells, weighted by their photos (up to FULL_COUNT), as red, green, blue; cells
          with fewer photos are drawn fainter

The landscape subset comes from georeset_photos.landscape and georeset_photos.landscape_embeddings; a
platform's photos come from its data shards (lat, lon) and its embeddings.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos maps   (then uploads the PNG files)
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
from huggingface_hub import hf_hub_download
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure

from georeset_photos import hub
from georeset_photos.config import hf_token, work_root
from georeset_photos.embed import DIM
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.landscape import SOURCE_REPO, SUBSET_COLUMNS, SUBSET_FILE, unique_photos
from georeset_photos.landscape_embeddings import OUT_PREFIX, float_rows
from georeset_photos.schema import ALL_SOURCES, LANDSCAPE

CELL_RESOLUTION = 4
FULL_COUNT = 100  # photos (or captions) a cell needs to be drawn at full colour; fewer are faded
FADE_FLOOR = 0.2  # the opacity of a cell with one photo: every cell stays visible
PLATFORMS: tuple[str, ...] = tuple(source for source in ALL_SOURCES if source != LANDSCAPE)
LANDSCAPE_LABEL = "the landscape subset of the source"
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


def normalised(weights: np.ndarray | None, n: int) -> np.ndarray:
    """The weights of n rows scaled to sum to 1 (equal weights when there are none)."""
    if weights is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


def cell_weights(counts: np.ndarray) -> np.ndarray:
    """The weight of each cell in the principal axes: its photos up to FULL_COUNT."""
    return np.minimum(np.asarray(counts, dtype=float), FULL_COUNT)


def cell_alpha(counts: np.ndarray) -> np.ndarray:
    """The opacity of each cell: full from FULL_COUNT photos, FADE_FLOOR for a cell with fewer than one."""
    return np.clip(np.asarray(counts, dtype=float) / FULL_COUNT, FADE_FLOOR, 1.0)


def principal_axes(
    matrix: np.ndarray, components: int = 3, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(mean, axes): the weighted mean and the first principal axes (as columns) of the rows of `matrix`."""
    w = normalised(weights, len(matrix))
    mean = w @ matrix
    centred = matrix - mean
    values, vectors = np.linalg.eigh((centred * w[:, None]).T @ centred)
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


def _land(ax: Axes) -> None:
    ax.add_collection(
        PolyCollection(_polygons(json.loads(LAND.read_text())), facecolors=EMPTY, edgecolors="none")
    )


def _extent(ax: Axes) -> None:
    """Equal Earth over the maps' latitudes, no axes."""
    x = equal_earth(np.array([-180.0, 180.0]), np.zeros(2))[0]
    _, y = equal_earth(np.zeros(2), np.array(LATITUDES, dtype=float))
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(*y)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw(ax: Axes, cells: np.ndarray, colours: np.ndarray) -> None:
    rings, owners = cell_rings(cells)
    ax.add_collection(PolyCollection(rings, facecolors=colours[owners], edgecolors="none"))


def _caption(fig: Figure, text: str) -> None:
    fig.text(0.5, 0.04, textwrap.fill(text, 150), ha="center", va="top", color=TEXT_SECONDARY, fontsize=9)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    return path


def counts_map(cells: np.ndarray, counts: np.ndarray, path: Path, label: str) -> Path:
    """Photos per H3 cell (resolution 4), on a log scale."""
    low = max(float(counts.min()), 1e-9)
    norm = LogNorm(vmin=low, vmax=max(float(counts.max()), 2 * low))
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    fig, ax = _figure()
    _land(ax)
    _draw(ax, cells, cmap(norm(np.maximum(counts, low))))
    _extent(ax)
    colourbar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", fraction=0.04)
    colourbar.set_label("photos per cell, log scale")
    _caption(fig, counts_caption(label))
    return _save(fig, path)


def counts_caption(label: str) -> str:
    """The caption under a counts map."""
    return (
        f"Photos of {label} per H3 cell (resolution {CELL_RESOLUTION}). "
        "Light grey: land with no value; white: sea."
    )


def pca_map(
    cells: np.ndarray, means: np.ndarray, path: Path, label: str, counts: np.ndarray | None = None
) -> Path:
    """Each H3 cell's mean embedding projected on the 3 first principal components of all cells.

    `counts` (photos per cell) weight the axes and fade thin cells; without them all cells count alike.
    """
    counts = np.full(len(cells), float(FULL_COUNT)) if counts is None else counts
    mean, axes = principal_axes(means, weights=cell_weights(counts))
    rgb = rgb_from_scores((means - mean) @ axes)
    fig, ax = _figure()
    _land(ax)
    _draw(ax, cells, np.column_stack([rgb, cell_alpha(counts)]))
    _extent(ax)
    _caption(fig, photo_pca_caption(label))
    return _save(fig, path)


def photo_pca_caption(label: str) -> str:
    """The caption under a photo PCA map."""
    return (
        f"Mean SigLIP2 embedding of the photos of each H3 cell (resolution {CELL_RESOLUTION}) of {label}, "
        "projected on the 3 first principal components of the cells, weighted by their photos (up to "
        f"{FULL_COUNT}), as red, green and blue. Cells with fewer than {FULL_COUNT} photos are drawn "
        "fainter. Places with similar colours have similar photos; a colour has no fixed meaning."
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


def with_h3_cells(photos: pl.DataFrame) -> pl.DataFrame:
    """The photos (photo_id, lat, lon) with their H3 cell at CELL_RESOLUTION; no-coordinate photos go."""
    photos = photos.drop_nulls(["lat", "lon"])
    cells = [
        h3_int.latlng_to_cell(lat, lon, CELL_RESOLUTION)
        for lat, lon in zip(photos["lat"].to_list(), photos["lon"].to_list(), strict=True)
    ]
    return photos.with_columns(h3_cell=pl.Series(cells, dtype=pl.UInt64)).select("photo_id", "h3_cell")


def platform_photos(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """One row per stored photo of a platform: photo_id, its H3 cell (resolution 4), its rank in that cell."""
    tables = hub.read_each(fs, hub.list_shards(api, source), ["photo_id", "lat", "lon"])
    frames = [_EMPTY_PHOTOS, *(pl.DataFrame(table) for table in tables)]
    return with_h3_cells(pl.concat(frames)).select(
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
        ASSETS / f"photos_counts_{name}.png",
        label,
    )
    cells, means = cell_means(api, fs, photos, prefix)
    pca = pca_map(
        cells, means, ASSETS / f"photos_pca_{name}.png", label, per_cell["len"].to_numpy().astype(float)
    )
    return [(counts, f"assets/{counts.name}"), (pca, f"assets/{pca.name}")]


def landscape_uploads(api: HubApi, fs: HubFs, subset: pl.DataFrame) -> list[tuple[Path, str]]:
    """The maps of the landscape subset, as (local file, Hub path) pairs."""
    photos = unique_photos(subset).select(
        photo_id=pl.col("photo_id").cast(pl.String), lat=pl.col("latitude"), lon=pl.col("longitude")
    )
    return subset_maps(api, fs, LANDSCAPE, with_h3_cells(photos), OUT_PREFIX, LANDSCAPE_LABEL)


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
    parser = argparse.ArgumentParser(prog="python -m georeset_photos maps", description=__doc__)
    parser.add_argument("--source", choices=(LANDSCAPE, *PLATFORMS), help="one subset only (default: all)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: draw the maps of one source."""
    source = _parser().parse_args(argv).source
    api, fs = hub.connect()
    token = hf_token()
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
