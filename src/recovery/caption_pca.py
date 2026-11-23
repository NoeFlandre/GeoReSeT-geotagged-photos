"""PCA maps of the caption embeddings, one per platform, as in the GeoReSeT corpus.

Each caption's embedding is averaged per H3 cell (resolution 5). Each place (resolution 4) averages
its child cells, each child once, and places with fewer than MIN_CAPTIONS captions are left out.
One PCA per platform gives three axes; each place is coloured by its scores on them (red, green,
blue), each axis stretched between its 2nd and 98th percentile. The captions at both ends of each
axis are kept for naming it.

Writes assets/caption_pca_<source>.png (the map) and assets/caption_pca_<source>.json (the
variance per axis and the captions at each end) on the Hub.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery caption-pca --source mapillary
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import h3.api.basic_int as h3_int
import numpy as np
from huggingface_hub import HfApi, HfFileSystem

from recovery import hub, maps
from recovery.caption_embed import DIM
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.schema import EXTRA_SOURCES, SOURCES

MIN_CAPTIONS = 20
PLACE_RESOLUTION = maps.DISPLAY_RESOLUTION
LOW, HIGH = 2, 98
EXTREMES = 5
AXES = 3


def places(
    cells: np.ndarray, counts: np.ndarray, means: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(place cells, place means, captions per place) of the cells (resolution 5) and their means.

    A place's mean averages its child cells, each child once. Places with fewer than MIN_CAPTIONS captions are
    left out.
    """
    parents = np.array([h3_int.cell_to_parent(int(c), PLACE_RESOLUTION) for c in cells], dtype=np.uint64)
    keys, inverse = np.unique(parents, return_inverse=True)
    children = np.bincount(inverse).astype(float)
    sums = np.zeros((len(keys), means.shape[1]))
    np.add.at(sums, inverse, means)
    total = np.bincount(inverse, weights=counts)
    keep = total >= MIN_CAPTIONS
    return keys[keep], (sums / children[:, None])[keep], total[keep]


def variance_shares(means: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The share of the spread of the place means that each axis captures."""
    return np.var((means - mean) @ axes, axis=0) / np.sum(np.var(means, axis=0))


def caption_map(cells: np.ndarray, colours: np.ndarray, path: Path, label: str) -> Path:
    """The places coloured by their RGB, on the Equal Earth map."""
    fig, ax = maps._figure()
    maps._land(ax)
    maps._draw(ax, cells, colours)
    maps._extent(ax)
    maps._caption(
        fig,
        f"Mean caption embedding of each H3 cell (resolution 5) of {label}, each resolution-4 place the mean "
        "of its children, projected on the 3 first principal components of its places, as red, green and "
        "blue. "
        "Places with similar colours have similar captions; a colour has no fixed meaning.",
    )
    return maps._save(fig, path)


class Extremes:
    """The EXTREMES captions with the highest and lowest score on each axis: (score, photo_id, caption)."""

    def __init__(self, axes: int = AXES) -> None:
        self.axes = axes
        self.high: list[list[tuple[float, str, str]]] = [[] for _ in range(axes)]
        self.low: list[list[tuple[float, str, str]]] = [[] for _ in range(axes)]

    def update(self, photo_ids: list[str], captions: list[str], scores: np.ndarray) -> None:
        for k in range(self.axes):
            column = scores[:, k]
            order = np.argsort(column)
            top = [(float(column[i]), photo_ids[i], captions[i]) for i in order[-EXTREMES:]]
            bottom = [(float(column[i]), photo_ids[i], captions[i]) for i in order[:EXTREMES]]
            self.high[k] = heapq.nlargest(EXTREMES, self.high[k] + top)
            self.low[k] = heapq.nsmallest(EXTREMES, self.low[k] + bottom)

    def report(self, shares: np.ndarray) -> dict:
        return {
            "variance": [round(float(v), 4) for v in shares],
            "high": [[caption for _, _, caption in axis] for axis in self.high],
            "low": [[caption for _, _, caption in axis] for axis in self.low],
        }


def run(api: HubApi, fs: HubFs, source: str, work: Path) -> Path:  # pragma: no cover
    """Map, variance and axis ends of one platform, written to the Hub. Returns the local map file."""
    photos = maps.platform_photos(api, fs, source)
    cells, means = maps.cell_means(api, fs, photos, f"caption_embeddings/{source}/", DIM)
    counts = photos.group_by("h3_cell").len().sort("h3_cell")["len"].to_numpy().astype(float)
    keys, place_means, _ = places(cells, counts, means)
    mean, axes = maps.principal_axes(place_means, AXES)
    scores = (place_means - mean) @ axes
    shares = variance_shares(place_means, mean, axes)
    rgb = maps.rgb_from_scores(scores, LOW, HIGH)
    png = caption_map(
        keys, np.column_stack([rgb, np.ones(len(rgb))]), work / f"caption_pca_{source}.png", source
    )
    tracker = Extremes()
    names = hub.list_files(api, f"caption_embeddings/{source}/")
    for start in range(0, len(names), hub.READ_BATCH):
        batch = names[start : start + hub.READ_BATCH]
        for embedded, captioned in zip(
            hub.read_each(fs, batch, ["photo_id", "embedding"]),
            hub.read_each(
                fs, [n.replace("caption_embeddings/", "captions/") for n in batch], ["photo_id", "caption"]
            ),
            strict=True,
        ):
            text = dict(zip(captioned["photo_id"].to_pylist(), captioned["caption"].to_pylist(), strict=True))
            ids = embedded["photo_id"].to_pylist()
            vectors = maps.float_rows(embedded["embedding"], list(range(len(ids))), DIM)
            tracker.update(ids, [text[i] for i in ids], (vectors - mean) @ axes)
    report = work / f"caption_pca_{source}.json"
    report.write_text(json.dumps(tracker.report(shares), indent=2) + "\n", encoding="utf-8")
    hub.commit(
        api, [(png, f"assets/{png.name}"), (report, f"assets/{report.name}")], [], f"Caption PCA of {source}"
    )
    return png


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m recovery caption-pca", description=__doc__)
    parser.add_argument("--source", required=True, choices=(*SOURCES, *EXTRA_SOURCES))
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    source = _parser().parse_args(argv).source
    token = hf_token()
    png = run(HfApi(token=token), HfFileSystem(token=token), source, work_root())
    print(f"{source}: {png}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
