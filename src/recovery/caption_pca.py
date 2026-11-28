"""PCA maps of the caption embeddings, one per platform, as in the GeoReSeT corpus.

Each caption's embedding is averaged per H3 cell (resolution 5), and cells with fewer than
maps.MIN_PER_CELL captions are left out: the same cells as the photo maps.
One PCA per platform gives three axes; each place is coloured by its scores on them (red, green,
blue), each axis stretched between its 2nd and 98th percentile. The captions at both ends of each
axis are kept for naming it.

Writes the map and its report (the variance per axis and the captions at each end) on the Hub, as
assets/caption_pca_<source>.png and .json for the Gemma captions, and assets/caption_pca_lfm_<source>.png and
.json for the LFM captions.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery caption-pca --source mapillary [--model LFM3-VL-2B]
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from recovery import hub, layout, maps
from recovery.caption_embed import DIM
from recovery.config import work_root
from recovery.hub import HubApi, HubFs
from recovery.schema import EXTRA_SOURCES, SOURCES

LOW, HIGH = 2, 98
EXTREMES = 5
AXES = 3
MODEL_NAMES = {layout.GEMMA: "Gemma 4 E4B", layout.LFM: "LFM3-VL-2B"}
ASSET_STEMS = {layout.GEMMA: "caption_pca_{source}", layout.LFM: "caption_pca_lfm_{source}"}


def asset_stem(source: str, model: str) -> str:
    """The file name, without extension, of the map of one platform's captions from one model."""
    return ASSET_STEMS[model].format(source=source)


def places(
    cells: np.ndarray, counts: np.ndarray, means: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(place cells, place means, captions per place): the places with at least maps.MIN_PER_CELL captions."""
    keep = counts >= maps.MIN_PER_CELL
    return cells[keep], means[keep], counts[keep]


def variance_shares(means: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The share of the spread of the place means that each axis captures."""
    return np.var((means - mean) @ axes, axis=0) / np.sum(np.var(means, axis=0))


def caption_map(
    cells: np.ndarray, colours: np.ndarray, path: Path, label: str, model: str = layout.GEMMA
) -> Path:
    """The places coloured by their RGB, on the Equal Earth map."""
    fig, ax = maps._figure()
    maps._land(ax)
    maps._draw(ax, cells, colours)
    maps._extent(ax)
    maps._caption(
        fig,
        f"Mean embedding of the {MODEL_NAMES[model]} captions of each H3 cell with at least "
        f"{maps.MIN_PER_CELL} captions (resolution {maps.CELL_RESOLUTION}) of {label}, projected on the 3 "
        "first principal components of those cells, as red, green and blue. Places with similar colours have "
        "similar captions; a colour has no fixed meaning.",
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


def run(
    api: HubApi, fs: HubFs, source: str, work: Path, model: str = layout.GEMMA
) -> Path:  # pragma: no cover
    """Map, variance and axis ends of one platform, written to the Hub. Returns the local map file."""
    photos = maps.platform_photos(api, fs, source)
    cells, means = maps.cell_means(api, fs, photos, f"caption_embeddings/{model}/{source}/", DIM)
    counts = photos.group_by("h3_cell").len().sort("h3_cell")["len"].to_numpy().astype(float)
    keys, place_means, _ = places(cells, counts, means)
    mean, axes = maps.principal_axes(place_means, AXES)
    scores = (place_means - mean) @ axes
    shares = variance_shares(place_means, mean, axes)
    rgb = maps.rgb_from_scores(scores, LOW, HIGH)
    stem = asset_stem(source, model)
    png = caption_map(keys, np.column_stack([rgb, np.ones(len(rgb))]), work / f"{stem}.png", source, model)
    tracker = Extremes()
    names = hub.list_files(api, f"caption_embeddings/{model}/{source}/")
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
    report = work / f"{stem}.json"
    report.write_text(json.dumps(tracker.report(shares), indent=2) + "\n", encoding="utf-8")
    hub.commit(
        api,
        [(png, f"assets/{png.name}"), (report, f"assets/{report.name}")],
        [],
        f"Caption PCA of {source}, {MODEL_NAMES[model]} captions",
    )
    return png


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m recovery caption-pca", description=__doc__)
    parser.add_argument("--source", required=True, choices=(*SOURCES, *EXTRA_SOURCES))
    parser.add_argument(
        "--model", default=layout.GEMMA, choices=layout.CAPTION_MODELS, help="the captions to map"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    args = _parser().parse_args(argv)
    api, fs = hub.connect()
    png = run(api, fs, args.source, work_root(), args.model)
    print(f"{args.source}: {png}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
