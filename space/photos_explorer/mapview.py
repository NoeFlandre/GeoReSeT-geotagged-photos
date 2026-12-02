"""The dark world map: a MapLibre basemap with deck.gl layers, as a custom Gradio HTML component.

The map draws the density of the sample as H3 hexagons and the photos on show as points. A click sends its
position to Python as the component's value (JSON: lat, lon); Python moves the points and the view through
the `points` and `focus` props, which the map watches, so it is never redrawn from scratch.
The script and styles are in assets/map.js and assets/map.css.
"""

from __future__ import annotations

from pathlib import Path

from photos_explorer import theme

ASSETS = Path(__file__).parent / "assets"
HEAD = """
<link href="https://unpkg.com/maplibre-gl@5.6.0/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://unpkg.com/maplibre-gl@5.6.0/dist/maplibre-gl.js"></script>
<script src="https://unpkg.com/h3-js@4.2.1/dist/h3-js.umd.js"></script>
<script src="https://unpkg.com/deck.gl@9.1.14/dist.min.js"></script>
"""


def component_props(cells: list[tuple[str, int]]) -> dict:
    """The arguments of the gr.HTML that holds the map: its template, script, styles and first props."""
    return {
        "value": "",
        "html_template": "<div class='gp-map'></div>",
        "css_template": (ASSETS / "map.css").read_text(),
        "js_on_load": (ASSETS / "map.js").read_text(),
        "head": HEAD,
        "ramp": theme.RAMP,
        "match": theme.rgb(theme.MATCH),
        "cells": [list(c) for c in cells],
        "points": [],
        "focus": None,
    }
