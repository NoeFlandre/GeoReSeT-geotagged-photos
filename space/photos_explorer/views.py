"""The HTML of the photo panels. Every text from the data is escaped, and only web links are kept."""

from __future__ import annotations

import base64
import re
from html import escape

from PIL import Image

from photos_explorer.catalog import Catalog, Photo

CAPTIONERS = {"gemma": "Gemma 4 E4B", "lfm": "LFM3-VL 2B"}
EMPTY = "<div class='gp-empty'>Click the map, search, or press <b>Surprise me</b> to see a photo here.</div>"


def link(url: str, text: str) -> str:
    """`text` (already HTML) linked to `url` in a new tab, or `text` alone when `url` is not a web link."""
    if not re.match(r"https?://", url):
        return text
    return f'<a href="{escape(url)}" target="_blank" rel="noopener">{text}</a>'


def stats(text: str) -> tuple[int, int]:
    """Words (between spaces) and sentences (ending with . ! or ?, or the last one) of a caption."""
    words = len(text.split())
    ends = len(re.findall(r"[.!?](?=\s|$)", text.strip()))
    tail = 1 if text.strip() and not re.search(r"[.!?]$", text.strip()) else 0
    return words, ends + tail


def _count(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def credit(photo: Photo) -> str:
    """Who took the photo (linked to its page) and its license (linked to the license)."""
    return f"{link(photo.page, escape(photo.credit))} · {link(photo.license_url, escape(photo.license_name))}"


def _caption(model: str, text: str) -> str:
    words, sentences = stats(text)
    return (
        f"<div class='gp-caption'><h4>{CAPTIONERS[model]}</h4>"
        f"<p class='gp-stats'>{_count(words, 'word')} · {_count(sentences, 'sentence')}</p>"
        f"<p>{escape(text)}</p></div>"
    )


def detail(photo: Photo, thumb: bytes, agreement: float, match: float | None = None) -> str:
    """One photo: its thumbnail, credit and scores, then its two captions side by side."""
    score = "no landscape score" if photo.score is None else f"landscape score {photo.score:.2g}"
    chips = [score, f"captions agree {agreement:.2f}"] + ([f"match {match:.2f}"] if match is not None else [])
    where = f"{escape(photo.platform)} · {photo.lat:.4f}, {photo.lon:.4f}"
    image = f"data:image/webp;base64,{base64.b64encode(thumb).decode()}"
    alt = f"A photo from {escape(photo.platform)}"
    return (
        f"<div class='gp-detail'><div class='gp-photo'><img src='{image}' alt='{alt}'>"
        f"<div><p class='gp-credit'>{credit(photo)}</p><p class='gp-where'>{where}</p>"
        f"<p class='gp-chips'>{''.join(f'<span>{c}</span>' for c in chips)}</p></div></div>"
        f"<div class='gp-captions'>{''.join(_caption(m, t) for m, t in photo.captions.items())}</div></div>"
    )


def gallery(catalog: Catalog, indices: list[int]) -> list[tuple[Image.Image, str]]:
    """Each photo's thumbnail with its credit and license, for a gallery."""
    photos = [catalog.photo(i) for i in indices]
    return [(catalog.image(p.index), f"{p.credit} · {p.license_name}") for p in photos]
