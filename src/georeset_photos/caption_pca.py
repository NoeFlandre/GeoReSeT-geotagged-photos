"""PCA maps of the caption embeddings, one per platform, as in the GeoReSeT corpus.

Each caption's embedding is averaged per H3 cell (resolution 4). One PCA per platform gives three axes,
weighted by each cell's captions (up to 100), so thin cells count less; each cell is coloured by its
scores on the axes (red, green, blue), each axis stretched between its 2nd and 98th percentile, and
cells with fewer than 100 captions are drawn fainter. The photo maps use the same rule.
The captions at both ends of each axis are kept for naming it.

Writes the map and its report (the variance per axis and the captions at each end) on the Hub, as
assets/captions_gemma_pca_<source>.png and .json for the Gemma captions,
and assets/captions_lfm_pca_<source>.png and .json for the LFM captions.

Run:  HF_TOKEN=... RECOVERY_ROOT=... python -m georeset_photos caption-pca --source mapillary
      [--model LFM3-VL-2B]
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from georeset_photos import hub, layout, maps
from georeset_photos.caption_embed import DIM
from georeset_photos.config import work_root
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.schema import ALL_SOURCES

LOW, HIGH = 2, 98
EXTREMES = 5
AXES = 3
MODEL_NAMES = {layout.GEMMA: "Gemma 4 E4B", layout.LFM: "LFM3-VL-2B"}
ASSET_STEMS = {layout.GEMMA: "captions_gemma_pca_{source}", layout.LFM: "captions_lfm_pca_{source}"}


def with_metadata(report: dict, source: str, model: str) -> dict:
    """The caption report with its source, model, cell resolution and full count."""
    return {
        **report,
        "source": source,
        "model": model,
        "cell_resolution": maps.CELL_RESOLUTION,
        "full_count": maps.FULL_COUNT,
    }


def asset_stem(source: str, model: str) -> str:
    """The file name, without extension, of the map of one platform's captions from one model."""
    return ASSET_STEMS[model].format(source=source)


def variance_shares(
    means: np.ndarray, mean: np.ndarray, axes: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """The share of the weighted spread of the cell means that each axis captures."""
    w = maps.normalised(weights, len(means))
    return (w[:, None] * ((means - mean) @ axes) ** 2).sum(axis=0) / (w @ ((means - mean) ** 2).sum(axis=1))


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
        f"Mean embedding of the {MODEL_NAMES[model]} captions of each H3 cell (resolution "
        f"{maps.CELL_RESOLUTION}) of {label}, projected on the 3 first principal components of the cells, "
        f"weighted by their captions (up to {maps.FULL_COUNT}), as red, green and blue. Cells with "
        f"fewer than {maps.FULL_COUNT} captions are drawn fainter. Places with similar colours have similar "
        "captions; a colour has no fixed meaning.",
    )
    return maps._save(fig, path)


class Extremes:
    """The EXTREMES captions with the highest and lowest score on each axis: (score, photo_id, caption)."""

    def __init__(self, axes: int = AXES) -> None:
        self.axes = axes
        self.high: list[list[tuple[float, str, str]]] = [[] for _ in range(axes)]
        self.low: list[list[tuple[float, str, str]]] = [[] for _ in range(axes)]

    def update(self, photo_ids: list[str], captions: list[str], scores: np.ndarray) -> None:
        """Keep the captions at both ends of each axis, from one batch of scores."""
        for k in range(self.axes):
            column = scores[:, k]
            order = np.argsort(column)
            top = [(float(column[i]), photo_ids[i], captions[i]) for i in order[-EXTREMES:]]
            bottom = [(float(column[i]), photo_ids[i], captions[i]) for i in order[:EXTREMES]]
            self.high[k] = heapq.nlargest(EXTREMES, self.high[k] + top)
            self.low[k] = heapq.nsmallest(EXTREMES, self.low[k] + bottom)

    def report(self, shares: np.ndarray) -> dict:
        """The variance share of each axis and the captions at both of its ends."""
        return {
            "variance": [round(float(v), 4) for v in shares],
            "high": _captions(self.high),
            "low": _captions(self.low),
        }


def _captions(axes: list[list[tuple[float, str, str]]]) -> list[list[str]]:
    return [[caption for _, _, caption in axis] for axis in axes]


def run(
    api: HubApi, fs: HubFs, source: str, work: Path, model: str = layout.GEMMA
) -> Path:  # pragma: no cover
    """Map, variance and axis ends of one platform, written to the Hub. Returns the local map file."""
    photos = maps.platform_photos(api, fs, source)
    cells, means = maps.cell_means(api, fs, photos, f"caption_embeddings/{model}/{source}/", DIM)
    counts = photos.group_by("h3_cell").len().sort("h3_cell")["len"].to_numpy().astype(float)
    weights = maps.cell_weights(counts)
    mean, axes = maps.principal_axes(means, AXES, weights)
    scores = (means - mean) @ axes
    shares = variance_shares(means, mean, axes, weights)
    rgb = maps.rgb_from_scores(scores, LOW, HIGH)
    stem = asset_stem(source, model)
    png = caption_map(
        cells, np.column_stack([rgb, maps.cell_alpha(counts)]), work / f"{stem}.png", source, model
    )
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
    report.write_text(
        json.dumps(with_metadata(tracker.report(shares), source, model), indent=2) + "\n", encoding="utf-8"
    )
    hub.commit(
        api,
        [(png, f"assets/{png.name}"), (report, f"assets/{report.name}")],
        [],
        f"Caption PCA of {source}, {MODEL_NAMES[model]} captions",
    )
    return png


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m georeset_photos caption-pca", description=__doc__)
    parser.add_argument("--source", required=True, choices=ALL_SOURCES)
    parser.add_argument(
        "--model", default=layout.GEMMA, choices=layout.CAPTION_MODELS, help="the captions to map"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: draw the caption PCA map of one source."""
    args = _parser().parse_args(argv)
    api, fs = hub.connect()
    png = run(api, fs, args.source, work_root(), args.model)
    print(f"{args.source}: {png}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
