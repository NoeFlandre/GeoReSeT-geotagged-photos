"""Licenses and credits of the photos, for showing them in public.

Only openly licensed photos are shown: Creative Commons licenses, CC0, the Public Domain Mark and CDLA
Permissive. `license_of` names and links the license of a row, or returns None for "All Rights Reserved" and
anything it does not know. Each platform has a public home and, when its photos have pages of their own, a
link to each photo's page, which names the author.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class License:
    code: str  # e.g. by-nc-sa, cc0, pdm, cdla
    name: str  # e.g. CC BY-NC-SA 2.0
    url: str  # the license deed


@dataclass(frozen=True)
class Platform:
    name: str
    home: str
    page: str | None  # a photo's page, with {id} for its photo_id; None when photos have no page
    anonymous: str  # the credit when the author is not known


PLATFORMS: dict[str, Platform] = {
    "flickr": Platform(
        "Flickr", "https://www.flickr.com", "https://www.flickr.com/photo.gne?id={id}", "Author on Flickr"
    ),
    "inaturalist": Platform(
        "iNaturalist",
        "https://www.inaturalist.org",
        "https://www.inaturalist.org/photos/{id}",
        "Author on iNaturalist",
    ),
    "mapillary": Platform(
        "Mapillary",
        "https://www.mapillary.com",
        "https://www.mapillary.com/app/?pKey={id}",
        "© Mapillary contributors",
    ),
    "wikimedia": Platform(
        "Wikimedia Commons", "https://commons.wikimedia.org", None, "Author on Wikimedia Commons"
    ),
    "iwildcam": Platform(
        "iWildCam",
        "https://github.com/visipedia/iwildcam_comp",
        None,
        "Wildlife Conservation Society, iWildCam",
    ),
    "snapshotusa": Platform(
        "Snapshot USA", "https://www.snapshot-usa.org", None, "Snapshot USA contributors"
    ),
    "wildobs": Platform("WildObs", "https://wildobs.org.au", None, "WildObs contributors"),
    "wildlife_insights": Platform(
        "Wildlife Insights", "https://www.wildlifeinsights.org", None, "Wildlife Insights contributors"
    ),
}

_CC_PARTS = ("by", "nc", "sa", "nd")
_CURRENT_CC = "4.0"


def license_of(raw: str | None) -> License | None:
    """The open license that `raw` names, or None ("All Rights Reserved", empty, or unknown)."""
    words = re.split(r"[\s_-]+", (raw or "").strip().lower())
    version = words.pop() if words and re.fullmatch(r"\d\.\d", words[-1]) else None
    if words == ["cc0"]:
        return License("cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/")
    if words == ["public", "domain", "mark"]:
        return License("pdm", "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/")
    if words == ["cdla", "permissive"]:
        return License("cdla", "CDLA Permissive 1.0", "https://cdla.dev/permissive-1-0/")
    parts = words[1:]
    if words[:1] != ["cc"] or not parts or parts[0] != "by" or not set(parts) <= set(_CC_PARTS):
        return None
    code = "-".join(parts)
    name = f"CC {code.upper()}" + (f" {version}" if version else "")
    return License(code, name, f"https://creativecommons.org/licenses/{code}/{version or _CURRENT_CC}/")


def source_page(platform: str, photo_id: str) -> str:
    """The photo's own page when it has one (it names the author), or the home of its collection."""
    entry = PLATFORMS[platform]
    return entry.page.format(id=photo_id) if entry.page else entry.home


def credit(platform: str, author: str | None) -> str:
    """The credit line of a photo: its author when known, else what the platform asks for."""
    entry = PLATFORMS[platform]
    return f"{author}, via {entry.name}" if author else entry.anonymous
