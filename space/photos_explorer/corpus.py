"""The photos as the explorer asks for them: the questions of the corpus explorer's data, about photos.

A ``Corpus`` answers what is in a cell, which photos match a query vector, where the matches fall on the map,
which places read alike, which of two queries a place leans to, and a random place. A photo counts once in a
search, with the better score of its two captions (Gemma's and LFM's), as a corpus sentence counts once.
Map layers and filters use the same shape as the corpus: the cell's count, a PCA colour, its most frequent
licence and its most frequent platform.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h3
import numpy as np
import polars as pl

from photos_explorer.catalog import MODELS, Catalog

RESOLUTIONS = (2, 3)  # the sample is drawn at H3 resolution 3; resolution 2 cells are its parents
CANDIDATES = 2_000  # vector scores kept per search, before the best per photo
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


def _filter(
    frame: pl.DataFrame, platforms: Sequence[str] | None, licences: Sequence[str] | None
) -> pl.DataFrame:
    """``frame`` restricted to the platforms and licences given; an empty or missing list keeps everything."""
    if platforms:
        frame = frame.filter(pl.col("platform").is_in(list(platforms)))
    if licences:
        frame = frame.filter(pl.col("license_name").is_in(list(licences)))
    return frame


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _pca_colours(means: np.ndarray) -> list[str]:
    """Each row's three principal components, stretched over the 0-255 channels, as hex colours."""
    centred = means - means.mean(axis=0)
    _, _, parts = np.linalg.svd(centred, full_matrices=False)
    coords = centred @ parts[:3].T
    low, high = np.percentile(coords, 1, axis=0), np.percentile(coords, 99, axis=0)
    channels = np.clip((coords - low) / np.maximum(high - low, 1e-12), 0, 1) * 255
    return [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in channels.round().astype(int)]


def _cell_means(vectors: dict[str, np.ndarray], cells: list[str]) -> dict[str, np.ndarray]:
    """The unit mean of both captions' vectors of the photos in each cell."""
    mean = (vectors["gemma"] + vectors["lfm"]) / 2
    groups: dict[str, list[int]] = {}
    for row, cell in enumerate(cells):
        groups.setdefault(cell, []).append(row)
    return {cell: _unit(mean[rows].mean(axis=0, keepdims=True))[0] for cell, rows in groups.items()}


_SIMILAR = {"cell": pl.String, "similarity": pl.Float32}


def _no_places() -> pl.DataFrame:
    """No place is alike: an empty table of the similar places' columns."""
    return pl.DataFrame(schema=_SIMILAR)


def _place_pca(places: dict[str, np.ndarray], cells: list[str]) -> dict[str, str]:
    """The PCA colour of each place, from its mean caption vector."""
    matrix = np.stack([places[c] for c in cells])
    return dict(zip(cells, _pca_colours(matrix), strict=True))


class Corpus:
    """The sample of one revision, in memory: photos, both caption vectors, thumbnails and the cells."""

    def __init__(self, folder: Path, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or Catalog(folder)
        self.resolution = max(RESOLUTIONS)
        self.resolutions: list[int] = list(RESOLUTIONS)
        photos = self.catalog.photos.with_row_index("row")
        cells = photos["cell"].to_list()
        coarse = [h3.cell_to_parent(cell, min(RESOLUTIONS)) for cell in cells]
        self.sentences = photos.with_columns(cell_r2=pl.Series(coarse, dtype=pl.String))
        self.relevant = self.sentences.height
        self.areas = {str(r): f"{h3.average_hexagon_area(r, unit='km^2'):,.0f}" for r in self.resolutions}
        self.manifest: dict[str, Any] = {
            "model": "microsoft/harrier-oss-v1-0.6b",
            "resolution": self.resolution,
            "resolutions": self.resolutions,
            "areas": self.areas,
            "revision": self.catalog.revision,
            "photos": self.relevant,
        }
        self.languages: list[str] = (
            self.sentences.group_by("license_name")
            .len()
            .sort(["len", "license_name"], descending=[True, False])
        )["license_name"].to_list()
        # Caption vectors: row 2*i is photo i's Gemma caption, row 2*i+1 its LFM caption.
        stacked = np.stack([self.catalog.vectors[m] for m in MODELS], axis=1).reshape(
            -1, self.catalog.vectors["gemma"].shape[1]
        )
        self.index = _unit(stacked).astype(np.float32)
        self._places = _cell_means(self.catalog.vectors, self.sentences["cell"].to_list())
        self._places_cells = sorted(self._places)
        self._pca = _place_pca(self._places, self._places_cells)

    def column(self, resolution: int | None = None) -> str:
        """The cell column of the sample at ``resolution``."""
        resolution = self.resolution if resolution is None else resolution
        return "cell" if resolution == self.resolution else f"cell_r{resolution}"

    def pca_scope(self, platforms: Sequence[str], licences: Sequence[str]) -> str | None:
        """'all' when no filter narrows the photos (the PCA then covers them all); ``None`` otherwise."""
        return None if platforms or licences else "all"

    def layers(
        self, platforms: Sequence[str] = (), licences: Sequence[str] = (), resolution: int | None = None
    ) -> list[tuple]:
        """The map's layers for the photos the filters keep.

        One row per cell: ``(cell, photos, PCA colour or None, most frequent licence, most frequent
        platform)``, most photos first.
        """
        resolution = self.resolution if resolution is None else resolution
        rows = _filter(self.sentences, platforms, licences)
        column = self.column(resolution)
        totals = rows.group_by(column).agg(relevant=pl.len()).rename({column: "cell"})
        top = {
            name: rows.group_by(column, name)
            .agg(n=pl.len())
            .sort(["n", name], descending=[True, False])
            .unique(column, keep="first", maintain_order=True)
            .select(pl.col(column).alias("cell"), name)
            for name in ("license_name", "platform")
        }
        pca = self._pca if resolution == self.resolution and self.pca_scope(platforms, licences) else {}
        out = totals.join(top["license_name"], on="cell").join(top["platform"], on="cell")
        out = out.with_columns(pca=pl.col("cell").replace_strict(pca, default=None, return_dtype=pl.String))
        return (
            out.sort("relevant", descending=True)
            .select("cell", "relevant", "pca", "license_name", "platform")
            .rows()
        )

    def similar(
        self, cell: str, platforms: Sequence[str] = (), licences: Sequence[str] = (), k: int = 40
    ) -> pl.DataFrame:
        """The ``k`` places the filters keep whose photos read most like ``cell``'s.

        Returns ``cell`` and ``similarity``, closest first.
        """
        if cell not in self._places:
            return _no_places()
        cells = self._kept_places(cell, platforms, licences)
        scores = np.array([self._places[c] @ self._places[cell] for c in cells], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return pl.DataFrame({"cell": [cells[i] for i in order], "similarity": scores[order]}, schema=_SIMILAR)

    def _kept_places(self, cell: str, platforms: Sequence[str], licences: Sequence[str]) -> list[str]:
        """The places the filters keep, other than ``cell``, in sorted order."""
        kept = {row[0] for row in self.layers(platforms, licences)}
        return [c for c in self._places_cells if c in kept and c != cell]

    def search(
        self,
        vector: np.ndarray,
        k: int = 50,
        platforms: Sequence[str] | None = None,
        licences: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """The ``k`` photos closest to ``vector`` (unit length), best first, each photo once.

        A photo scores with its better caption.
        """
        scores = self.index @ np.asarray(vector, np.float32)
        top = np.argpartition(-scores, min(CANDIDATES, scores.size - 1))[:CANDIDATES]
        found = pl.DataFrame({"row": top // 2, "score": scores[top]})
        best = found.group_by("row").agg(pl.col("score").max())
        hits = self.sentences.join(best, on="row").sort(["score", "row"], descending=[True, False])
        return _filter(hits, platforms, licences).head(k)

    def compare(
        self,
        first: np.ndarray,
        second: np.ndarray,
        k: int = 500,
        platforms: Sequence[str] | None = None,
        licences: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Per cell among the ``k`` best matches of either query.

        Each cell has its best score there, and ``lean``, the first's minus the second's; first-leaning first.
        """

        def best(vector: np.ndarray, name: str) -> tuple[pl.DataFrame, float]:
            hits = self.search(vector, k, platforms, licences)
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
        licences: Sequence[str] = (),
        resolution: int | None = None,
    ) -> dict | None:
        """A cell's photos the filters keep, in total (``relevant``) and per platform; ``None`` when none."""
        rows = _filter(self.sentences.filter(pl.col(self.column(resolution)) == cell), platforms, licences)
        if rows.height == 0:
            return None
        info = {"relevant": rows.height}
        info.update({p: rows.filter(pl.col("platform") == p).height for p in PLATFORMS})
        return info

    def in_cell(
        self,
        cell: str,
        platforms: Sequence[str] | None = None,
        licences: Sequence[str] | None = None,
        resolution: int | None = None,
    ) -> pl.DataFrame:
        """The photos inside ``cell`` at ``resolution``, in sample order."""
        return _filter(self.sentences.filter(pl.col(self.column(resolution)) == cell), platforms, licences)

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
        licences: Sequence[str] = (),
        resolution: int | None = None,
    ) -> str | None:
        """A random cell with a photo the filters keep, every such cell as likely.

        ``None`` when there is none.
        """
        column = self.column(resolution)
        cells = _filter(self.sentences, platforms, licences)[column].unique().sort()
        if cells.len() == 0:
            return None
        return str(cells[int(rng.integers(cells.len()))])

    def thumb(self, row: int) -> bytes:
        """The WebP thumbnail of the photo at ``row``."""
        return self.catalog.thumb(row)
