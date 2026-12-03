"""What the app shows as HTML: photo cards and the headers above them, as the corpus explorer shows sentences.

Every text from the data is escaped, and only ``http(s)`` links are kept. Thumbnails are inlined, so a card
needs no other request.
"""

import base64
from html import escape

import polars as pl

from photos_explorer.corpus import Corpus

PLATFORMS = {
    "flickr": "Flickr",
    "mapillary": "Mapillary",
    "inaturalist": "iNaturalist",
    "wikimedia": "Wikimedia",
    "snapshotusa": "Snapshot USA",
    "wildobs": "WildObs",
    "iwildcam": "iWildCam",
    "wildlife_insights": "Wildlife Insights",
}
CAPTIONERS = {"caption_gemma": "Gemma 4 E4B", "caption_lfm": "LFM3-VL 2B"}


def _link(url: str | None, text: str) -> str:
    if url and url.startswith(("https://", "http://")):
        return f'<a href="{escape(url)}" target="_blank" rel="noopener nofollow">{escape(text)}</a>'
    return escape(text)


def count(n: int, unit: str) -> str:
    """``1 photo``, ``1,204 photos``."""
    return f"{n:,} {unit}{'' if n == 1 else 's'}"


def card(row: dict, thumb: bytes) -> str:
    """One photo: its thumbnail, both captions, its platform, licence and credit, with a link to its page."""
    image = base64.b64encode(thumb).decode()
    score = f'<span class="gx-score">{row["score"]:.2f}</span>' if row.get("score") is not None else ""
    captions = "".join(
        f'<p class="gx-text"><b class="gx-model">{name}</b> {escape(row[key] or "")}</p>'
        for key, name in CAPTIONERS.items()
    )
    platform = PLATFORMS.get(row["platform"], row["platform"])
    return (
        f'<article class="gx-card gx-photo">{score}'
        f'<img class="gx-thumb" alt="{escape(platform)} photo" src="data:image/webp;base64,{image}">'
        f"<div>{captions}"
        f'<footer><span class="gx-badge gx-{escape(row["platform"])}">{escape(platform)}</span> '
        f"{_link(row['license_url'], row['license_name'])} · {_link(row['page'], row['credit'])}"
        f"</footer></div></article>"
    )


def cards(corpus: Corpus, rows: pl.DataFrame, empty: str = "No photo matches these filters.") -> str:
    """Every row of ``rows`` as a card (with its thumbnail from ``corpus``), or ``empty``."""
    if rows.height == 0:
        return f'<p class="gx-empty">{escape(empty)}</p>'
    return (
        '<div class="gx-cards">'
        + "".join(card(row, corpus.thumb(row["row"])) for row in rows.iter_rows(named=True))
        + "</div>"
    )


def cell_header(info: dict, shown: int) -> str:
    """Above a cell's photos: how many it has, per platform, and how many are shown."""
    parts = [f"{PLATFORMS[p]} {info[p]:,}" for p in PLATFORMS if info.get(p)]
    return (
        f'<div class="gx-head"><h3>{count(info["relevant"], "photo")} in this cell</h3>'
        f'<p>{" · ".join(parts)}</p><p class="gx-muted">Showing {count(shown, "photo")}.</p></div>'
    )


def results_header(query: str, hits: int, cells: int) -> str:
    """Above the search results."""
    return (
        f'<div class="gx-head"><h3>“{escape(query)}”</h3>'
        f'<p class="gx-muted">{count(hits, "closest photo")} in {count(cells, "place")}, best first. '
        "Click a glowing cell to see its photos.</p></div>"
    )


def compare_header(first: str, second: str, places: int) -> str:
    """Above a comparison: the two queries in their map colours."""
    return (
        f'<div class="gx-head"><h3><span class="gx-first">“{escape(first)}”</span> vs '
        f'<span class="gx-second">“{escape(second)}”</span></h3>'
        f'<p class="gx-muted">{count(places, "place")} matched either. Each is coloured by the one it leans '
        "to, brighter the stronger. Below, the closest photos to each.</p></div>"
    )


def columns(left: str, right: str) -> str:
    """Two blocks side by side."""
    return f'<div class="gx-columns"><div>{left}</div><div>{right}</div></div>'


def similar_header(info: dict, places: int) -> str:
    """Above the places that read like the selected one."""
    return (
        f'<div class="gx-head"><h3>{count(places, "place")} that read alike</h3>'
        f'<p class="gx-muted">Closest to this cell ({count(info["relevant"], "photo")}) by the mean of their '
        "captions' vectors. They glow cyan on the map; click one to see its photos.</p></div>"
    )
