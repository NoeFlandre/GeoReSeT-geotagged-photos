"""The look shared with the GeoReSeT corpus explorer: dark, amber accent, pink for matches."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

BACKGROUND = "#0b0e14"
PANEL = "#131821"
BORDER = "#232a36"
TEXT = "#e6e8ee"
MUTED = "#8b93a4"
ACCENT = "#ffb000"
MATCH = "#ff3d8b"
DENSITY = ("#2a0a4a", "#6a1b9a", "#c2185b", "#ff5a36", "#ffb000", "#fff3b0")


def rgb(colour: str) -> list[int]:
    """[r, g, b] of a #rrggbb colour."""
    return [int(colour[i : i + 2], 16) for i in (1, 3, 5)]


RAMP = [rgb(c) for c in DENSITY]

THEME = gr.themes.Base(
    primary_hue="amber",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark=BACKGROUND,
    block_background_fill_dark=PANEL,
    block_border_color_dark=BORDER,
    border_color_primary_dark=BORDER,
    body_text_color_dark=TEXT,
    body_text_color_subdued_dark=MUTED,
    button_primary_background_fill_dark=ACCENT,
    button_primary_text_color_dark=BACKGROUND,
    color_accent_soft_dark=PANEL,
    link_text_color_dark=ACCENT,
)

# Always dark, whatever the visitor's system says.
FORCE_DARK = """
() => {
  if (!document.body.classList.contains('dark')) document.body.classList.add('dark');
}
"""

_VARIABLES = {
    "background": BACKGROUND,
    "panel": PANEL,
    "border": BORDER,
    "text": TEXT,
    "muted": MUTED,
    "accent": ACCENT,
    "match": MATCH,
}
CSS = (
    ":root { "
    + " ".join(f"--gp-{name}: {value};" for name, value in _VARIABLES.items())
    + " }\n"
    + (Path(__file__).parent / "assets" / "style.css").read_text()
)
