"""The photos as the explorer asks for them: the questions of the corpus explorer's data, about photos.

A ``Corpus`` answers what is in a cell, which photos match a query vector, where the matches fall on the map,
which places read alike, which of two queries a place leans to, and a random place. A photo counts once in a
search, with the better score of its two captions (Gemma's and LFM's), as a corpus sentence counts once.
Map layers use the same shape as the corpus: the cell's count, a PCA colour and its most frequent platform.
The only filter is the platform.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h3
import numpy as np
import polars as pl

from photos_explorer.catalog import MODELS, Catalog

RESOLUTIONS = (2, 3, 4, 5, 6)  # the Detail sizes: the sample is drawn at H3 4 and has a cell column for each
RESOLUTION = 4  # the sample's own cells, and the map's default
MIN_CELL_PHOTOS = 5  # cells with fewer photos are left off the map: too sparse to read
CANDIDATES = 2_000  # vector scores kept per search, before the best per photo
REDUCED_DIMS = 64  # principal axes each photo's caption vector is kept on, for the PCA of a filter
ZOOM_TO_RESOLUTION = ((2.5, 2), (3.5, 3), (4.5, 4), (5.5, 5))  # map zoom below which each Detail size shows
SHOWN_PER_CELL = 24  # photos listed for a cell, drawn at random when it has more
_SIMILAR = {"cell": pl.String, "similarity": pl.Float32}  # the columns of ``Corpus.similar``
PLATFORMS = (
    "flickr",
    "inaturalist",
    "mapillary",
    "wikimedia",
    "snapshotusa",
    "wildobs",
    "iwildcam",
    "wildlife_insights",
)


def resolution_for_zoom(zoom: float) -> int:
    """The Detail size for a map zoom: coarser when zoomed out, finer when zoomed in."""
    return next((r for limit, r in ZOOM_TO_RESOLUTION if zoom < limit), max(RESOLUTIONS))


def _no_places() -> pl.DataFrame:
    """No similar places: a cell without a mean, or too sparse to have one."""
    return pl.DataFrame(schema=_SIMILAR)


def _filter(frame: pl.DataFrame, platforms: Sequence[str] | None) -> pl.DataFrame:
    """``frame`` restricted to the platforms given; an empty or missing list keeps everything."""
    if platforms:
        frame = frame.filter(pl.col("platform").is_in(list(platforms)))
    return frame


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _reduced(vectors: np.ndarray) -> np.ndarray:
    """``vectors``, centred and projected on their first ``REDUCED_DIMS`` principal axes.

    The scatter matrix is taken around the mean without a centred copy of every vector.
    """
    mean = vectors.mean(axis=0)
    scatter = vectors.T @ vectors - len(vectors) * np.outer(mean, mean)
    _, axes = np.linalg.eigh(scatter)  # ascending: the main axes are the last ones
    kept = axes[:, ::-1][:, :REDUCED_DIMS]
    return vectors @ kept - mean @ kept


def _pca_colours(means: np.ndarray) -> list[str]:
    """Each row's first three principal components as a hex colour.

    Each channel is stretched between its 2nd and 98th percentile. An axis points to where its largest loading
    is positive, so that close filters get close colours; a flat axis stays at 0.
    """
    centred = means - means.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    axes = axes[:3] * (spread[:3, None] > 1e-6 * spread[0])
    axes *= np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
    scores = np.pad(centred @ axes.T, ((0, 0), (0, 3 - len(axes))))
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = np.clip((scores - low) / np.where(high > low, high - low, 1), 0, 1) * 255
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels.round().astype(int)]


def _colour_places(cells: list[str], means: np.ndarray) -> dict[str, str]:
    """The PCA colour of each of ``cells`` from its row of ``means``; none without two places."""
    return dict(zip(cells, _pca_colours(means), strict=True)) if len(cells) >= 2 else {}


def _read_places(means: pl.DataFrame) -> dict[int, dict[str, np.ndarray]]:
    """Per resolution, the full-data mean caption vector of each cell with at least ``MIN_CELL_PHOTOS``."""
    places: dict[int, dict[str, np.ndarray]] = {r: {} for r in RESOLUTIONS}
    kept = means.filter(pl.col("photos") >= MIN_CELL_PHOTOS)
    for r, c, v in kept.select("resolution", "cell", "vector").iter_rows():
        places[r][c] = np.asarray(v, dtype=np.float32)
    return places


def _place_pca(places: dict[str, np.ndarray]) -> dict[str, str]:
    """The PCA colour of each place, from its full-data mean caption vector."""
    cells = sorted(places)
    return _colour_places(cells, np.array([places[c] for c in cells]))


class Corpus:
    """The sample of one revision, in memory: photos, both caption vectors, thumbnails and the cells."""

    def __init__(self, folder: Path, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or Catalog(folder)
        self.resolution = RESOLUTION
        self.resolutions: list[int] = list(RESOLUTIONS)
        self.sentences = self.catalog.photos.with_row_index("row")
        self.relevant = self.sentences.height
        self.counts = pl.read_parquet(folder / "counts.parquet")  # every open photo, per cell and platform
        means = pl.read_parquet(folder / "means.parquet")  # the full-data mean caption vector per cell
        self.areas = {str(r): f"{h3.average_hexagon_area(r, unit='km^2'):,.0f}" for r in self.resolutions}
        self.manifest: dict[str, Any] = {
            "model": "microsoft/harrier-oss-v1-0.6b",
            "resolution": self.resolution,
            "resolutions": self.resolutions,
            "areas": self.areas,
            "revision": self.catalog.revision,
            "photos": self.relevant,
        }
        # Caption vectors: row 2*i is photo i's Gemma caption, row 2*i+1 its LFM caption.
        stacked = np.stack([self.catalog.vectors[m] for m in MODELS], axis=1).reshape(
            -1, self.catalog.vectors["gemma"].shape[1]
        )
        self.index = _unit(stacked).astype(np.float32)
        self._places = _read_places(means)
        self._full_pca = {r: _place_pca(places) for r, places in self._places.items()}
        both = (self.catalog.vectors["gemma"].astype(np.float32) + self.catalog.vectors["lfm"]) / 2
        self.reduced = _reduced(both).astype(np.float32)  # each photo's mean caption vector on the main axes
        self.pca = functools.lru_cache(maxsize=64)(self._pca)

    def column(self, resolution: int | None = None) -> str:
        """The cell column of the sample at ``resolution``."""
        resolution = self.resolution if resolution is None else resolution
        return "cell" if resolution == self.resolution else f"cell_r{resolution}"

    def _pca(self, platforms: tuple[str, ...], resolution: int) -> dict[str, str]:
        """The PCA colour of each cell at ``resolution`` for the photos of ``platforms``.

        With no filter, it is the PCA of each place's full-data mean caption vector. With one, it is the PCA
        of the mean reduced vector of the sample's photos of those platforms. No colour without two places.
        """
        if not platforms:
            return self._full_pca[resolution]
        kept = (
            _filter(self.sentences, platforms).select("row", cell=self.column(resolution)).sort("cell", "row")
        )
        if kept.is_empty():
            return {}
        groups = kept.group_by("cell", maintain_order=True).agg(n=pl.len())
        counts = groups["n"].to_numpy()
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        means = np.add.reduceat(self.reduced[kept["row"].to_numpy()], starts, axis=0) / counts[:, None]
        return _colour_places(groups["cell"].to_list(), means)

    def layers(self, platforms: Sequence[str] = (), resolution: int | None = None) -> list[tuple]:
        """The map's layers for the photos the platforms keep, at ``resolution``.

        One row per cell: ``(cell, photos, PCA colour or None, most frequent platform)``, most photos first.
        Counts are over every open photo; cells with fewer than ``MIN_CELL_PHOTOS`` are left off.
        """
        resolution = self.resolution if resolution is None else resolution
        rows = self.counts.filter(pl.col("resolution") == resolution)
        if platforms:
            rows = rows.filter(pl.col("platform").is_in(list(platforms)))
        totals = rows.group_by("cell").agg(relevant=pl.col("photos").sum())
        totals = totals.filter(pl.col("relevant") >= MIN_CELL_PHOTOS)
        top = (
            rows.group_by("cell", "platform")
            .agg(n=pl.col("photos").sum())
            .sort(["n", "platform"], descending=[True, False])
            .unique("cell", keep="first", maintain_order=True)
            .select("cell", "platform")
        )
        pca = self.pca(tuple(sorted(platforms)), resolution)
        out = totals.join(top, on="cell").with_columns(
            pca=pl.col("cell").replace_strict(pca, default=None, return_dtype=pl.String)
        )
        return out.sort("relevant", descending=True).select("cell", "relevant", "pca", "platform").rows()

    def similar(
        self, cell: str, platforms: Sequence[str] = (), k: int = 40, resolution: int | None = None
    ) -> pl.DataFrame:
        """The ``k`` places at ``resolution`` the platforms keep whose photos read most like ``cell``'s.

        Returns ``cell`` and ``similarity``, closest first.
        """
        resolution = self.resolution if resolution is None else resolution
        places = self._places[resolution]
        if cell not in places:
            return _no_places()
        cells = self._kept_places(cell, resolution, platforms)
        scores = np.array([places[c] @ places[cell] for c in cells], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return pl.DataFrame({"cell": [cells[i] for i in order], "similarity": scores[order]}, schema=_SIMILAR)

    def _kept_places(self, cell: str, resolution: int, platforms: Sequence[str]) -> list[str]:
        """The places at ``resolution`` the platforms keep, other than ``cell``, in sorted order."""
        kept = {row[0] for row in self.layers(platforms, resolution)}
        return sorted((kept & self._places[resolution].keys()) - {cell})

    def search(
        self,
        vector: np.ndarray,
        k: int = 50,
        platforms: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """The ``k`` photos closest to ``vector`` (unit length), best first, each photo once.

        A photo scores with its better caption.
        """
        scores = self.index @ np.asarray(vector, np.float32)
        top = np.argpartition(-scores, min(CANDIDATES, scores.size - 1))[:CANDIDATES]
        found = pl.DataFrame({"row": top // 2, "score": scores[top]})
        best = found.group_by("row").agg(pl.col("score").max())
        hits = self.sentences.join(best, on="row").sort(["score", "row"], descending=[True, False])
        return _filter(hits, platforms).head(k)

    def compare(
        self,
        first: np.ndarray,
        second: np.ndarray,
        k: int = 500,
        platforms: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Per cell among the ``k`` best matches of either query.

        Each cell has its best score there, and ``lean``, the first's minus the second's; first-leaning first.
        """

        def best(vector: np.ndarray, name: str) -> tuple[pl.DataFrame, float]:
            hits = self.search(vector, k, platforms)
            floor = float(hits["score"].to_numpy().min()) if hits.height else 0.0
            return self.per_cell(hits).select("cell", pl.col("best").alias(name)), floor

        (left, floor_first), (right, floor_second) = best(first, "first"), best(second, "second")
        both = left.join(right, on="cell", how="full", coalesce=True).with_columns(
            pl.col("first").fill_null(floor_first), pl.col("second").fill_null(floor_second)
        )
        lean = both.with_columns(lean=pl.col("first") - pl.col("second"))
        return lean.sort(["lean", "cell"], descending=[True, False])

    def has_cell(self, cell: str, resolution: int | None = None) -> bool:
        """Whether ``cell`` holds any photo at ``resolution``."""
        column = self.column(resolution)
        return self.sentences.filter(pl.col(column) == cell).height > 0

    def cell_info(
        self,
        cell: str,
        platforms: Sequence[str] = (),
        resolution: int | None = None,
    ) -> dict | None:
        """A cell's photos the filters keep, in total (``relevant``) and per platform; ``None`` when none."""
        rows = _filter(self.sentences.filter(pl.col(self.column(resolution)) == cell), platforms)
        if rows.height == 0:
            return None
        info = {"relevant": rows.height}
        info.update({p: rows.filter(pl.col("platform") == p).height for p in PLATFORMS})
        return info

    def sample_in_cell(
        self,
        cell: str,
        rng: np.random.Generator,
        platforms: Sequence[str] = (),
        resolution: int | None = None,
    ) -> pl.DataFrame:
        """Up to ``SHOWN_PER_CELL`` photos of ``cell``, drawn at random: a coarse cell has many."""
        rows = self.in_cell(cell, platforms, resolution)
        if rows.height <= SHOWN_PER_CELL:
            return rows
        return rows[np.sort(rng.choice(rows.height, size=SHOWN_PER_CELL, replace=False)).tolist()]

    def in_cell(
        self,
        cell: str,
        platforms: Sequence[str] | None = None,
        resolution: int | None = None,
    ) -> pl.DataFrame:
        """The photos inside ``cell`` at ``resolution``, in sample order."""
        return _filter(self.sentences.filter(pl.col(self.column(resolution)) == cell), platforms)

    def per_cell(self, hits: pl.DataFrame, resolution: int | None = None) -> pl.DataFrame:
        """``cell``, matches ``n`` and ``best`` score per cell of ``hits``, most matches first.

        ``resolution`` picks the cell size of the hits.
        """
        column = self.column(resolution)
        cells = hits.group_by(column).agg(n=pl.len().cast(pl.Int64), best=pl.col("score").max())
        return cells.rename({column: "cell"}).sort(["n", "best"], descending=True)

    def surprise(
        self,
        rng: np.random.Generator,
        platforms: Sequence[str] = (),
        resolution: int | None = None,
    ) -> str | None:
        """A random cell with a photo the filters keep, every such cell as likely.

        ``None`` when there is none.
        """
        column = self.column(resolution)
        cells = _filter(self.sentences, platforms)[column].unique().sort()
        if cells.len() == 0:
            return None
        return str(cells[int(rng.integers(cells.len()))])

    def thumb(self, row: int) -> bytes:
        """The WebP thumbnail of the photo at ``row``."""
        return self.catalog.thumb(row)
