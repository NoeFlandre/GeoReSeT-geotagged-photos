"""A small sample folder, written as `python -m recovery explorer assemble` writes it."""

from __future__ import annotations

import io
import json
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pytest
from PIL import Image

# Paris, Paris, Sydney, and a photo near the date line.
LATS = [48.85, 48.86, -33.86, 0.0]
LONS = [2.35, 2.36, 151.2, 179.9]
RESOLUTIONS = (2, 3, 4, 5, 6)
# The fixture's counts stand for the whole dataset: each photo counts this many times.
SCALE = 10


def webp(colour: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 6), colour).save(out, "WEBP")
    return out.getvalue()


def cell_of(lat: float, lon: float, resolution: int) -> str:
    return h3.latlng_to_cell(lat, lon, resolution)


def write_sample(folder: Path, n: int = 4) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    photos = pl.DataFrame(
        {
            "platform": ["flickr", "mapillary", "inaturalist", "wikimedia"][:n],
            "photo_id": [str(i) for i in range(n)],
            "lat": LATS[:n],
            "lon": LONS[:n],
            "license_name": ["CC BY 2.0", "CC BY-SA 4.0", "CC BY-NC", "CC BY-SA 3.0"][:n],
            "license_url": ["https://creativecommons.org/licenses/by/2.0/"] * n,
            "cell": [cell_of(a, b, 4) for a, b in zip(LATS[:n], LONS[:n], strict=True)],
            **{
                f"cell_r{r}": [cell_of(a, b, r) for a, b in zip(LATS[:n], LONS[:n], strict=True)]
                for r in RESOLUTIONS
                if r != 4
            },
            "page": [f"https://example.org/{i}" for i in range(n)],
            "credit": [
                "Author on Flickr",
                "© Mapillary contributors",
                "Author on iNaturalist",
                "A <b>, via X",
            ][:n],
            "caption_gemma": ["A river. Trees.", "A street.", "A beach at dawn.", "A castle <script>."][:n],
            "caption_lfm": ["Water and trees on the banks.", "A road.", "Sand and sea.", "Stone walls."][:n],
            "score_landscape": [0.5, 0.01, 0.9, None][:n],
        }
    )
    photos.write_parquet(folder / "photos.parquet")
    thumbs = [webp((i * 60, 100, 200)) for i in range(n)]
    photos.select("platform", "photo_id").with_columns(thumb=pl.Series(thumbs)).write_parquet(
        folder / "thumbs.parquet"
    )
    eye = np.eye(n, 4, dtype=np.float16)
    np.save(folder / "vectors-gemma.npy", eye)
    np.save(folder / "vectors-lfm.npy", eye[[0, 2, 1, 3][:n]])
    meta = {"dataset": "NoeFlandre/GeoReSeT-geotagged-photos", "revision": "abc", "planned": n, "photos": n}
    (folder / "meta.json").write_text(json.dumps(meta | {"platforms": {"flickr": 1}}))
    write_counts_and_means(folder, photos, eye + eye[[0, 2, 1, 3][:n]])
    return folder


def write_counts_and_means(folder: Path, photos: pl.DataFrame, vectors: np.ndarray) -> None:
    """The fixture's counts and full-data means, per resolution and cell, scaled to stand for the dataset."""
    rows = []
    for r in RESOLUTIONS:
        column = "cell" if r == 4 else f"cell_r{r}"
        for cell, platform, n in photos.group_by(column, "platform").len().iter_rows():
            rows.append((r, cell, platform, n * SCALE))
    pl.DataFrame(rows, schema=["resolution", "cell", "platform", "photos"], orient="row").write_parquet(
        folder / "counts.parquet"
    )
    means = []
    for r in RESOLUTIONS:
        column = "cell" if r == 4 else f"cell_r{r}"
        for cell, group in photos.with_row_index("row").group_by(column, maintain_order=True):
            rows_of = group["row"].to_list()
            mean = vectors[rows_of].mean(axis=0)
            means.append(
                (r, cell[0], len(rows_of) * SCALE, (mean / np.linalg.norm(mean)).astype(np.float32).tolist())
            )
    pl.DataFrame(
        means,
        schema={"resolution": pl.UInt8, "cell": pl.String, "photos": pl.Int64, "vector": pl.List(pl.Float32)},
        orient="row",
    ).write_parquet(folder / "means.parquet")


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    return write_sample(tmp_path / "data")
