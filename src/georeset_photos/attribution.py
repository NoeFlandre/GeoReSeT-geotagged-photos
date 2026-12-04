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
    """A license: its short code, its name and the URL of its deed."""

    code: str  # e.g. by-nc-sa, cc0, pdm, cdla
    name: str  # e.g. CC BY-NC-SA 2.0
    url: str  # the license deed


@dataclass(frozen=True)
class Platform:
    """A photo platform: its name, home page, photo page pattern and anonymous credit."""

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

_FIXED: dict[str, License] = {
    "cc0": License("cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "public domain mark": License(
        "pdm", "Public Domain", "https://creativecommons.org/publicdomain/mark/1.0/"
    ),
    "cdla permissive": License("cdla", "CDLA Permissive 1.0", "https://cdla.dev/permissive-1-0/"),
    "no known copyright restrictions": License(
        "nkcr", "No known copyright restrictions", "https://www.flickr.com/commons/usage/"
    ),
}
_CURRENT_CC = "4.0"  # the deed a Creative Commons license without a version links to
# "cc by nc sa", then versions (the first one counts), then a national port: "cc by sa 3.0 2.5 nl"
_CC = re.compile(
    r"cc (?P<parts>by(?: (?:nc|sa|nd))*)(?: (?P<version>\d\.\d))?(?: \d\.\d)*(?: (?P<port>[a-z]{2}))?"
)


def license_of(raw: str | None) -> License | None:
    """The open license that `raw` names, or None ("All Rights Reserved", empty, or unknown).

    Creative Commons names come in many spellings: "CC-BY-NC", "CC BY SA 3.0 nl" (a national port), "CC BY SA
    4.0 3.0 2.5 2.0 1.0" (any of these versions, so the first one).
    """
    words = " ".join(re.split(r"[\s_-]+", (raw or "").strip().lower()))
    match = _CC.fullmatch(words)
    return _FIXED.get(re.sub(r" \d\.\d$", "", words)) or (_creative_commons(match) if match else None)


def _creative_commons(match: re.Match[str]) -> License:
    code = match["parts"].replace(" ", "-")
    version, port = match["version"], match["port"]
    name = " ".join(filter(None, ["CC", code.upper(), version, port and port.upper()]))
    deed = f"{version or _CURRENT_CC}/" + (f"{port}/" if port else "")
    return License(code, name, f"https://creativecommons.org/licenses/{code}/{deed}")


def source_page(platform: str, photo_id: str) -> str:
    """The photo's own page when it has one (it names the author), or the home of its collection."""
    entry = PLATFORMS[platform]
    return entry.page.format(id=photo_id) if entry.page else entry.home


MAX_AUTHOR = 80  # longer author fields hold licence text, not a name (Wikimedia Commons)


def credit(platform: str, author: str | None) -> str:
    """The credit line of a photo: its author when known, else what the platform asks for.

    An author field longer than ``MAX_AUTHOR`` is licence text: the credit then points to the source page.
    """
    entry = PLATFORMS[platform]
    return f"{author}, via {entry.name}" if author and len(author) <= MAX_AUTHOR else entry.anonymous
