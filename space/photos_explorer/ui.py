"""The app: a search bar with example queries and filters, then a world map beside a reading panel.

Ported from the GeoReSeT Corpus Explorer (its ``space/explorer/ui.py``), with photos in place of sentences:
the platforms replace the sources, and each photo is a card with its
thumbnail and both captions. ``Explorer`` holds what the events do, as plain methods that take and return
values, so they are tested without a browser; ``blocks`` lays them out, and ``launch`` serves them.
"""

import json
from collections.abc import Callable, Sequence
from importlib.resources import files

import gradio as gr
import numpy as np
import polars as pl

from photos_explorer import views
from photos_explorer.corpus import Corpus, resolution_for_zoom

DATASET = "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos"
SAMPLE = "https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Photos-Explorer-data"
CODE = "https://github.com/NoeFlandre/GeoReSeT-geotagged-photos"
EXAMPLES = (
    "rice terraces on a hillside",
    "snow-covered mountain peaks",
    "a flooded street after heavy rain",
    "sand dunes in the desert",
    "vineyards on rolling hills",
    "mangroves along a muddy coast",
    "a dense tropical rainforest",
    "an open-pit mine",
)
K = 200  # matches shown by default
START_ZOOM = 1.4  # the map's opening zoom: the whole world
START = resolution_for_zoom(START_ZOOM)  # the Detail size the page opens at, the one of that zoom
AUTO = "auto"  # the Detail choice that follows the zoom
HINT = '<p class="gx-empty">Click a cell, search, or press “Surprise me”.</p>'
NOTHING_HERE = '<p class="gx-empty">No photo here matches these filters.</p>'
NOT_SIMILAR = (
    '<p class="gx-empty">Places like this are found at the map\'s own detail: '
    "pick it under Detail, or zoom to it.</p>"
)
NO_SURPRISE = (
    '<p class="gx-empty">No photo matches these filters, so there is nothing to surprise you with.</p>'
)
SHOWN = 8  # closest photos listed per query in a comparison
ASSETS = files("photos_explorer").joinpath("assets")
LIBRARIES = (
    '<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">'
    '<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>'
    '<script src="https://unpkg.com/h3-js@4.1.0/dist/h3-js.umd.js"></script>'
    '<script src="https://unpkg.com/deck.gl@9.0.38/dist.min.js"></script>'
)
CITATION = """```bibtex
@misc{flandre2026georeset,
  title  = {GeoReSeT Geotagged Photos},
  author = {Flandre, No{\\'e}},
  year   = {2026},
  url    = {https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos}
}
```"""

Encode = Callable[[str], np.ndarray]
Scores = dict[int, float]  # the last search: photo row → score


def _matches(corpus: Corpus, scores: Scores | None, resolution: int) -> list:
    """The cells of the search's matches at ``resolution``, most matches first."""
    return corpus.per_cell(_hits(corpus, scores or {}), resolution).rows() if scores else []


def map_value(
    corpus: Corpus,
    platforms: Sequence[str] = (),
    scores: Scores | None = None,
    selected: str | None = None,
    focus: bool = False,
    similar: list | None = None,
    compare: list | None = None,
    resolution: int | None = None,
) -> str:
    """The map's state.

    The cells at ``resolution`` the filters keep, with their PCA; the matching cells of matches; the selected
    cell and whether to fly to it; the places that read like it; and a comparison.
    """
    resolution = corpus.resolution if resolution is None else resolution
    state = _state(corpus, platforms, scores, selected, focus, similar, resolution)
    return json.dumps({**state, "compare": compare or []})


def opening_map(corpus: Corpus) -> str:
    """The map's state when the page opens: every cell at the Detail size of the opening zoom."""
    return map_value(corpus, resolution=START)


def _state(
    corpus: Corpus,
    platforms: Sequence[str],
    scores: Scores | None,
    selected: str | None,
    focus: bool,
    similar: list | None,
    resolution: int,
) -> dict:
    """The map's state without the comparison."""
    return {
        "resolution": resolution,
        "cells": corpus.layers(platforms, resolution),
        "pca_label": pca_label(platforms),
        "matches": _matches(corpus, scores, resolution),
        "selected": selected,
        "focus": selected if focus else None,
        "similar": similar or [],
    }


def pca_label(platforms: Sequence[str]) -> str:
    """What the PCA shown is of: "a, b and c photos" for the platforms a filter keeps, or all photos."""
    named = [label for key, label in views.PLATFORMS.items() if key in platforms]
    if not named:
        return "all photos"
    return (named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]) + " photos"


def _hits(corpus: Corpus, scores: Scores) -> pl.DataFrame:
    frame = pl.DataFrame(
        {"row": list(scores), "score": list(scores.values())}, schema={"row": pl.UInt32, "score": pl.Float32}
    )
    return corpus.sentences.join(frame, on="row")


class Explorer:
    """What happens on a search, a click on the map, a surprise, and a clear, at a chosen resolution."""

    def __init__(self, corpus: Corpus, encode: Encode, rng: np.random.Generator | None = None) -> None:
        self.corpus = corpus
        self.encode = encode
        self.rng = rng or np.random.default_rng()

    def _cards(self, rows: pl.DataFrame, empty: str = "No photo matches these filters.") -> str:
        return views.cards(self.corpus, rows, empty)

    def search(
        self,
        query: str,
        platforms: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """The map with the matches of ``query``, the matches as cards, and their scores for later clicks."""
        query = query.strip()
        if not query:
            return (
                map_value(self.corpus, platforms, resolution=resolution),
                '<p class="gx-empty">Type what a place looks like.</p>',
                {},
            )
        hits = self.corpus.search(self.encode(query), int(k), platforms)
        scores = dict(zip(hits["row"].to_list(), hits["score"].to_list(), strict=True))
        head = views.results_header(query, hits.height, self.corpus.per_cell(hits, resolution).height)
        world = map_value(self.corpus, platforms, scores, resolution=resolution)
        return world, head + self._cards(hits), scores

    def run(
        self,
        query: str,
        other: str,
        platforms: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """A search, or a comparison when both ``query`` and ``other`` are given."""
        if query.strip() and other.strip():
            return self.compare(query, other, platforms, resolution, k)
        return self.search(query or other, platforms, resolution, k)

    def compare(
        self,
        first: str,
        second: str,
        platforms: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """The map coloured by which query each place leans to, and the closest photos to each.

        It works on the map's own cells: the comparison has no coarser or finer version yet.
        """
        a, b = self.encode(first.strip()), self.encode(second.strip())
        lean = self.corpus.compare(a, b, int(k), platforms)
        best = [self._cards(self.corpus.search(v, SHOWN, platforms)) for v in (a, b)]
        panel = views.compare_header(first.strip(), second.strip(), lean.height) + views.columns(*best)
        compare = lean.select("cell", "lean").rows()
        return map_value(self.corpus, platforms, compare=compare), panel, {}

    def similar(self, cell: str, platforms: Sequence[str], resolution: int | None = None) -> tuple[str, str]:
        """The map with the places that read like ``cell`` glowing, and one photo of each.

        Only at the map's own cells: the places are described on them.
        """
        resolution = self.corpus.resolution if resolution is None else resolution
        if resolution != self.corpus.resolution:
            return map_value(self.corpus, platforms, resolution=resolution), NOT_SIMILAR
        alike = self.corpus.similar(cell, platforms)
        one = (
            self.corpus.sentences.filter(pl.col("cell").is_in(alike["cell"].implode()))
            .group_by("cell", maintain_order=True)
            .first()
        )
        rows = alike.join(one, on="cell").sort("similarity", descending=True).rename({"similarity": "score"})
        info = self.corpus.cell_info(cell, platforms) or {"relevant": 0}
        world = map_value(self.corpus, platforms, selected=cell, similar=alike.rows())
        return world, views.similar_header(info, rows.height) + self._cards(rows, NO_SIMILAR_PLACES)

    def pick(
        self,
        cell: str,
        scores: Scores,
        platforms: Sequence[str],
        resolution: int | None = None,
        focus: bool = False,
    ) -> tuple[str, str]:
        """The map with ``cell`` selected, and its photos: the last search's matches first."""
        info = self.corpus.cell_info(cell, platforms, resolution)
        if info is None:
            # A real place that the filters leave with nothing stays selected.
            selected = cell if self.corpus.has_cell(cell, resolution) else None
            world = map_value(self.corpus, platforms, scores, selected, resolution=resolution)
            return world, NOTHING_HERE
        if not scores:
            rows = self.corpus.sample_in_cell(cell, self.rng, platforms, resolution)
        else:
            rows = self.corpus.in_cell(cell, platforms, resolution).join(
                _hits(self.corpus, scores).select("row", "score"), on="row", how="left"
            )
            rows = rows.sort("score", descending=True, nulls_last=True, maintain_order=True)
        panel = views.cell_header(info, rows.height) + self._cards(rows)
        world = map_value(self.corpus, platforms, scores, cell, focus, resolution=resolution)
        return world, panel

    def surprise(
        self, platforms: Sequence[str], resolution: int | None = None
    ) -> tuple[str, str, Scores, str | None]:
        """A random place the filters keep, flown to, with no search; and the place, now selected."""
        cell = self.corpus.surprise(self.rng, platforms, resolution)
        if cell is None:
            return map_value(self.corpus, platforms, resolution=resolution), NO_SURPRISE, {}, None
        return (*self.pick(cell, {}, platforms, resolution, focus=True), {}, cell)

    def refresh(
        self,
        query: str,
        other: str,
        cell: str | None,
        platforms: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple:
        """After a filter or the detail changes: the search again, else the selected cell, else the map."""
        if query.strip() or other.strip():
            return self.run(query, other, platforms, resolution, k)
        if cell:
            return (*self.pick(cell, {}, platforms, resolution), {})
        return map_value(self.corpus, platforms, resolution=resolution), gr.skip(), gr.skip()

    def clear(
        self, platforms: Sequence[str], resolution: int | None = None
    ) -> tuple[str, str, Scores, None, str, str]:
        """The plain map under the filters: no search, no selection, empty search boxes."""
        return map_value(self.corpus, platforms, resolution=resolution), HINT, {}, None, "", ""


NO_SIMILAR_PLACES = '<p class="gx-empty">This cell has too few photos to compare.</p>'


def _about(corpus: Corpus) -> str:
    """What the page shows, where it comes from, and how to download and cite it."""
    m = corpus.manifest
    return f"""**{corpus.relevant:,} openly licensed photos** from {len(views.PLATFORMS)} platforms,
each with a
thumbnail, a licence, a credit and two descriptions by vision-language models. The map counts every one
of them; search and reading use the sample of {m["photos"]:,}, spread over the Earth.

{_method(corpus)}

* **Data:** [GeoReSeT Geotagged Photos]({DATASET}) · the sample [GeoReSeT Photos Explorer data]({SAMPLE})
  at revision `{m["revision"][:7]}` · [code]({CODE})
* **Licences:** each photo keeps its licence, linked on its card, with a link to the page naming its author.
  Photos marked "All Rights Reserved" are not shown.

{CITATION}"""


def _method(corpus: Corpus) -> str:
    """How a search works."""
    model, resolution = corpus.manifest["model"], corpus.manifest["resolution"]
    return f"""Queries are embedded with [`{model}`](https://huggingface.co/{model}) and the corpus' own
instruction, then matched against each photo's two captions (Gemma 4 E4B and LFM3-VL 2B); a photo counts once,
with its better score. Each hexagon is an [H3](https://h3geo.org) cell of resolution {resolution}."""


def _filters(corpus: Corpus) -> tuple[gr.CheckboxGroup, gr.Dropdown, gr.Slider]:
    """Platforms as pills, the size of the cells, and how many matches a search keeps."""
    detail = gr.Dropdown(
        [("Auto, by zoom", AUTO)]
        + [(f"{corpus.areas[str(r)]} km² per cell", str(r)) for r in corpus.resolutions],
        value=AUTO,
        label="Detail",
        info="Size of the hexagons: by zoom, or pinned.",
        scale=2,
    )
    sources = gr.CheckboxGroup(
        [(label, key) for key, label in views.PLATFORMS.items()],
        label="Platforms",
        info="None ticked: all.",
        elem_id="gx-sources",
        scale=3,
    )
    k = gr.Slider(10, 1000, value=K, step=10, label="Matches", info="Closest photos kept.", scale=1)
    return sources, detail, k


MAP = f"""<div class="gx-wrap"><div class="gx-map" data-zoom="{START_ZOOM}"></div>
<div class="gx-layers" role="group" aria-label="Map colours">
<button data-layer="density" class="on">Density</button><button data-layer="pca">PCA</button>
<button data-layer="source">Platform</button></div>
<button class="gx-alike" hidden>Places like this</button>
<div class="gx-legend"></div></div>"""


PRIVATE = "private"  # an event the page uses that is not part of its API


def blocks(explorer: Explorer) -> gr.Blocks:  # pragma: no cover - page wiring; checked in a browser
    """The whole page."""
    corpus = explorer.corpus

    with gr.Blocks(title="GeoReSeT Photos Explorer", fill_width=True) as demo:
        scores = gr.State({})
        selected = gr.State(None)
        current = gr.State(START)  # the detail the map shows
        auto = gr.State(True)  # whether zoom sets the detail
        with gr.Row(elem_id="gx-hero"):
            gr.Markdown(
                "# GeoReSeT Photos Explorer\nWhat the land looks like, photo by photo, everywhere on Earth."
            )
            surprise = gr.Button("🎲 Surprise me", elem_id="gx-surprise", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-search"):
            query = gr.Textbox(
                placeholder="Describe a landscape: “rice terraces on a hillside”",
                show_label=False,
                submit_btn="Search",
                scale=3,
            )
            other = gr.Textbox(
                placeholder="Compare with… (optional): “open-pit mine”",
                show_label=False,
                submit_btn="Compare",
                elem_id="gx-other",
                scale=2,
            )
            clear = gr.Button("Clear", elem_id="gx-clear", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-chips"):
            gr.HTML('<span class="gx-try">Try</span>', elem_classes="gx-try-box")
            chips = [gr.Button(text, size="sm", elem_classes="gx-chip") for text in EXAMPLES]
        with gr.Row(elem_id="gx-filters", equal_height=True):
            sources, detail, k = _filters(corpus)
        with gr.Row(equal_height=True):
            world = gr.HTML(
                opening_map(corpus),
                html_template=MAP,
                js_on_load=ASSETS.joinpath("map.js").read_text(),
                head=LIBRARIES,
                elem_id="gx-world",
                scale=3,
            )
            panel = gr.HTML(HINT, elem_id="gx-panel", scale=2, max_height=640)
        with gr.Accordion("About, method, download and cite", open=False, elem_id="gx-about"):
            gr.Markdown(_about(corpus))

        filters = [sources, current]
        search = (explorer.run, [query, other, *filters, k], [world, panel, scores])
        query.submit(*search, api_name="search")  # the one API endpoint; the page's other events stay private
        other.submit(*search, api_visibility=PRIVATE)
        for chip in chips:
            chip.click(lambda text=chip.value: text, outputs=query, api_visibility=PRIVATE).then(
                *search, api_visibility=PRIVATE
            )
        redraw = (explorer.refresh, [query, other, selected, *filters, k], [world, panel, scores])
        for control in (sources, k):
            control.change(*redraw, api_visibility=PRIVATE)

        def set_detail(choice: str) -> tuple:
            """The Detail choice: auto leaves the detail to the zoom; a size pins it."""
            if choice == AUTO:
                return gr.skip(), True
            return int(choice), False

        detail.change(set_detail, [detail], [current, auto], api_visibility=PRIVATE).then(
            *redraw, api_visibility=PRIVATE
        )

        def pick(
            scores: Scores, sources: list[str], resolution: int, evt: gr.EventData
        ) -> tuple[str, str, str]:
            return (*explorer.pick(evt.cell, scores, sources, resolution), evt.cell)

        world.pick(pick, [scores, *filters], [world, panel, selected], api_visibility=PRIVATE)

        def similar(sources: list[str], resolution: int, evt: gr.EventData) -> tuple[str, str]:
            return explorer.similar(evt.cell, sources, resolution)

        world.similar(similar, filters, [world, panel], api_visibility=PRIVATE)

        def zoom(sources: list[str], scores: Scores, is_auto: bool, shown: int, evt: gr.EventData) -> tuple:
            """The map at the detail of the new zoom, when the Detail is automatic and that detail is new.

            The old selection is for the old cells, so it goes.
            """
            resolution = resolution_for_zoom(evt.zoom)
            if not is_auto or resolution == shown:
                return gr.skip(), gr.skip(), gr.skip()
            return map_value(corpus, sources, scores, resolution=resolution), resolution, None

        world.zoom(zoom, [sources, scores, auto, current], [world, current, selected], api_visibility=PRIVATE)
        surprise.click(explorer.surprise, filters, [world, panel, scores, selected], api_visibility=PRIVATE)
        clear.click(
            explorer.clear, filters, [world, panel, scores, selected, query, other], api_visibility=PRIVATE
        )
    return demo


THEME = gr.themes.Base(
    primary_hue="amber",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark="#0b0e14",
    block_background_fill_dark="#131821",
    background_fill_secondary_dark="#131821",
    border_color_primary_dark="#232a36",
    body_text_color_dark="#e6e8ee",
    body_text_color_subdued_dark="#8b93a4",
    button_primary_background_fill_dark="#ffb000",
    button_primary_text_color_dark="#0b0e14",
)


DARK = "() => document.body.classList.add('dark')"  # the explorers are dark whatever the system theme


def launch(demo: gr.Blocks) -> None:  # pragma: no cover - serves the page; the Space runs it
    """Serve ``demo`` with the explorers' dark theme and style."""
    demo.launch(theme=THEME, css=ASSETS.joinpath("style.css").read_text(), js=DARK)
