"""Photos per H3 cell of each platform, against the cap of 1,000 photos per cell.

The cells are H3 resolution 5 (about 250 km²), as in the dataset's maps and in the iNaturalist subset.
Only stored photos (status ok) count. Run on Grid'5000, where the index is read.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import h3.api.basic_int as h3_int

CAP = 1000  # photos per H3 cell, as in the iNaturalist subset
RESOLUTION = 5


def _percentile(sorted_values: list[int], fraction: float) -> int:
    """The value at `fraction` of the sorted values (nearest rank)."""
    return sorted_values[round(fraction * (len(sorted_values) - 1))]


def summarise(cells: Iterable[tuple[str, int]], cap: int = CAP) -> dict[str, dict[str, int]]:
    """For each platform: its photos, its H3 cells, the photos per cell (max, median, 90th percentile), the
    cells above the cap and the photos above it."""
    per_cell: dict[str, Counter] = defaultdict(Counter)
    for platform, cell in cells:
        per_cell[platform][cell] += 1
    summary = {}
    for platform, counts in per_cell.items():
        values = sorted(counts.values())
        summary[platform] = {
            "photos": sum(values),
            "cells": len(values),
            "max_per_cell": values[-1],
            "median_per_cell": _percentile(values, 0.5),
            "p90_per_cell": _percentile(values, 0.9),
            "cells_over_cap": sum(value > cap for value in values),
            "photos_over_cap": sum(max(0, value - cap) for value in values),
        }
    return summary


def markdown(summary: dict[str, dict[str, int]], cap: int = CAP) -> str:
    """The summary as a Markdown table, one row per platform."""
    lines = [
        f"Cap: {cap} photos per H3 cell (resolution {RESOLUTION}).",
        "",
        "| platform | photos | cells | max per cell | cells over cap | photos over cap | median | p90 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for platform in sorted(summary):
        row = summary[platform]
        lines.append(
            f"| {platform} | {row['photos']} | {row['cells']} | {row['max_per_cell']} | "
            f"{row['cells_over_cap']} | {row['photos_over_cap']} | {row['median_per_cell']} | "
            f"{row['p90_per_cell']} |"
        )
    return "\n".join(lines) + "\n"


def read_cells(api, fs) -> list[tuple[str, int]]:  # pragma: no cover
    """(platform, H3 cell) of every stored photo of the index, read part by part."""
    from georeset_photos import hub
    from georeset_photos.index import INDEX_PREFIX

    cells: list[tuple[str, int]] = []
    for path in hub.list_files(api, INDEX_PREFIX):
        rows = hub.read_columns(fs, path, ["platform", "lat", "lon", "status"]).to_pylist()
        cells.extend(
            (row["platform"], h3_int.latlng_to_cell(row["lat"], row["lon"], RESOLUTION))
            for row in rows
            if _located(row)
        )
    return cells


def _located(row: dict) -> bool:
    return row["status"] == "ok" and row["lat"] is not None and row["lon"] is not None


FIGURES_NOTE = """# Platform density: figures

Photos per H3 cell (resolution 5) of each platform, against the cap of 1,000 photos per cell.
Data: `../report.json`. Method: `../report.md`.

- `photos_above_cap.png`: photos above the cap, per platform.
- `max_per_cell.png`: the largest cell of each platform, against the cap.
"""


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Summarise the photos per H3 cell of each platform, then write the report and its charts to the Hub.

    With --figures-only, the charts are drawn again from the report already on the Hub.
    """
    import argparse

    from huggingface_hub import HfApi, HfFileSystem

    from georeset_photos import hub
    from georeset_photos.config import hf_token

    parser = argparse.ArgumentParser(prog="python -m georeset_photos platform-density", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("platform_density"))
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        from huggingface_hub import hf_hub_download

        summary = json.loads(
            Path(
                hf_hub_download(
                    hub.REPO, "meta/audits/platform_density/report.json", repo_type="dataset", token=token
                )
            ).read_text()
        )
        (out / "report.json").write_text(json.dumps(summary, indent=2))
        (out / "report.md").write_text(markdown(summary))
    else:
        summary = summarise(read_cells(api, fs))
        (out / "report.json").write_text(json.dumps(summary, indent=2))
        (out / "report.md").write_text(markdown(summary))
    write_charts(summary, out / "figures")
    (out / "figures" / "README.md").write_text(FIGURES_NOTE)
    api.upload_folder(
        repo_id=hub.REPO,
        repo_type="dataset",
        folder_path=out,
        path_in_repo="meta/audits/platform_density",
        commit_message="Platform density audit: report and figures",
    )
    print(markdown(summary), flush=True)


def write_charts(summary: dict[str, dict[str, int]], folder: Path, cap: int = CAP) -> list[str]:
    """Two charts as PNG files in `folder`: the photos above the cap per platform, and the largest cell of
    each platform against the cap. Returns the file names."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    platforms = sorted(summary)
    folder.mkdir(parents=True, exist_ok=True)
    names = ["photos_above_cap.png", "max_per_cell.png"]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    above = [summary[name]["photos_over_cap"] for name in platforms]
    ax.barh(platforms, above, color="#c0504d")
    for index, value in enumerate(above):
        ax.text(value, index, f" {value:,}", va="center", fontsize=8)
    ax.set_xlabel(f"photos above the cap of {cap:,} per H3 cell")
    ax.set_title("Photos above the cap, per platform (H3 resolution 5)")
    fig.tight_layout()
    fig.savefig(folder / names[0], dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    largest = [summary[name]["max_per_cell"] for name in platforms]
    ax.barh(platforms, largest, color="#4f81bd")
    ax.axvline(cap, color="black", linestyle="--", linewidth=1)
    ax.text(cap, len(platforms) - 0.5, f" cap {cap:,}", fontsize=8)
    ax.set_xlabel("photos in the largest H3 cell")
    ax.set_title("Largest H3 cell of each platform, against the cap")
    fig.tight_layout()
    fig.savefig(folder / names[1], dpi=120)
    plt.close(fig)
    return names


if __name__ == "__main__":  # pragma: no cover
    main()
