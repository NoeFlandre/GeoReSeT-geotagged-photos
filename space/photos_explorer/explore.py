"""What each action of the Space shows: plain data, so the Gradio layer only wires it to components."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from photos_explorer import views
from photos_explorer.catalog import Catalog
from photos_explorer.search import Search

EXTREMES = 0.01  # "most different" and "most similar" draw from this share of photos at each end


@dataclass(frozen=True)
class View:
    """What the page shows after an action: the gallery, the detail of its first photo and the map points."""

    indices: list[int]  # the photos in the gallery, the one in detail first
    gallery: list  # (thumbnail, caption) pairs
    detail: str  # HTML of the first photo
    points: list[list[float]]  # [lon, lat, index] of the photos, for the map
    focus: list[float] | None  # [lon, lat] the map flies to, or None to stay


def parse_click(value: str) -> tuple[float, float] | None:
    """(lat, lon) of a click on the map, sent as JSON by the map component; None for anything else."""
    try:
        click = json.loads(value)
        lat, lon = float(click["lat"]), float(click["lon"])
    except (ValueError, TypeError, KeyError):
        return None
    return (lat, lon) if -90 <= lat <= 90 else None


class Explorer:
    """The actions of the Space on one catalog: click, search, select, surprise, compare."""

    def __init__(self, catalog: Catalog, search: Search, rng: np.random.Generator, k: int = 24) -> None:
        self.catalog = catalog
        self._search = search
        self.rng = rng
        self.k = k

    def _detail(self, index: int, match: float | None = None) -> str:
        agreement = float(self.catalog.agreement[index])
        return views.detail(self.catalog.photo(index), self.catalog.thumb(index), agreement, match)

    def _view(self, indices: list[int], focus: bool, match: float | None = None) -> View:
        first = self.catalog.photo(indices[0])
        return View(
            indices=indices,
            gallery=views.gallery(self.catalog, indices),
            detail=self._detail(indices[0], match),
            points=self.catalog.points(indices),
            focus=[first.lon, first.lat] if focus else None,
        )

    def density(self) -> list[tuple[str, int]]:
        """How many photos each H3 cell holds, for the map."""
        return self.catalog.density()

    def at_click(self, value: str) -> View | None:
        """The photos nearest a click on the map."""
        point = parse_click(value)
        return None if point is None else self._view(self.catalog.near(*point, k=self.k), focus=False)

    def search(self, text: str, model: str) -> View | None:
        """The photos whose captions by `model` best match `text`."""
        hits = self._search(text, model, self.k)
        if not hits:
            return None
        return self._view([i for i, _ in hits], focus=True, match=hits[0][1])

    def select(self, indices: list[int], position: int) -> str:
        """The detail of the photo at `position` in the gallery."""
        return self._detail(indices[position]) if indices else views.EMPTY

    def _around(self, index: int) -> View:
        photo = self.catalog.photo(index)
        neighbours = [i for i in self.catalog.near(photo.lat, photo.lon, self.k) if i != index]
        return self._view([index, *neighbours][: self.k], focus=True)

    def surprise(self) -> View:
        """A photo drawn at random, with the photos around it."""
        return self._around(self.catalog.random(1, self.rng)[0])

    def compare(self, kind: str) -> View:
        """A photo whose two captions agree least ("different"), most ("similar"), or any ("random")."""
        if kind == "random":
            return self.surprise()
        order = np.argsort(self.catalog.agreement, kind="stable")
        pool = max(1, int(len(order) * EXTREMES))
        ends = order[:pool] if kind == "different" else order[-pool:]
        return self._around(int(self.rng.choice(ends)))
