"""Rename the asset files to one pattern, <kind>_<source>.<ext>, and add metadata to caption reports.

  <source>_counts.png              -> photos_counts_<source>.png
  <source>_pca.png                 -> photos_pca_<source>.png
  caption_pca_<source>.png/.json   -> captions_gemma_pca_<source>.png/.json
  caption_pca_lfm_<source>.png/.json -> captions_lfm_pca_<source>.png/.json
  landscape_score_<source>.jpg     -> scores_landscape_<source>.jpg

Each caption report gains its source, model, cell resolution and full count.

Run (a dry run unless a step is asked):  python -m recovery rename-assets [--copy] [--delete]
  --copy    upload every asset under its new name; the old names stay
  --delete  remove the old names, once the README links only to the new names
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from recovery import caption_pca, hub, layout
from recovery.config import work_root
from recovery.hub import HubApi, HubFs

RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^caption_pca_lfm_(?P<source>.+)\.(?P<ext>png|json)$"), "captions_lfm_pca_{source}.{ext}"),
    (re.compile(r"^caption_pca_(?P<source>.+)\.(?P<ext>png|json)$"), "captions_gemma_pca_{source}.{ext}"),
    (re.compile(r"^(?P<source>.+)_counts\.png$"), "photos_counts_{source}.png"),
    (re.compile(r"^(?P<source>.+)_pca\.png$"), "photos_pca_{source}.png"),
    (re.compile(r"^landscape_score_(?P<source>.+)\.jpg$"), "scores_landscape_{source}.jpg"),
)
CAPTION_REPORT = re.compile(r"^caption_pca_(?P<lfm>lfm_)?(?P<source>.+)\.json$")


def new_name(name: str) -> str | None:
    """The new file name of an asset, or None when the name is not one of the old patterns."""
    for pattern, template in RULES:
        match = pattern.match(name)
        if match:
            return template.format(**match.groupdict())
    return None


def plan(names: Sequence[str]) -> list[tuple[str, str]]:
    """Each asset name that changes, with its new name, in order."""
    return [(name, new) for name in sorted(names) if (new := new_name(name)) is not None]


def rewrite_report(data: bytes, name: str) -> bytes:
    """A caption report with its metadata, or the bytes unchanged when `name` is not a caption report."""
    match = CAPTION_REPORT.match(name)
    if match is None:
        return data
    model = layout.LFM if match["lfm"] else layout.GEMMA
    report = caption_pca.with_metadata(json.loads(data), match["source"], model)
    return (json.dumps(report, indent=2) + "\n").encode("utf-8")


def copy(api: HubApi, fs: HubFs, names: Sequence[str], work: Path) -> int:
    """Upload every asset under its new name, in one commit. Returns how many were uploaded."""
    pairs = plan(names)
    work.mkdir(parents=True, exist_ok=True)
    data = hub.parse_each(fs, [f"assets/{old}" for old, _ in pairs], lambda content: content)
    adds = []
    for (old, new), content in zip(pairs, data, strict=True):
        local = work / new
        local.write_bytes(rewrite_report(content, old))
        adds.append((local, f"assets/{new}"))
    hub.commit(api, adds, [], "Copy the assets under the new names: photos, captions, scores")
    return len(adds)


def delete(api: HubApi, fs: HubFs, names: Sequence[str]) -> int:
    """Remove the old names, once nothing links to them and every new name exists. Returns the count."""
    pairs = plan(names)
    readme = hub.read_bytes(fs, "README.md").decode("utf-8")
    linked = [old for old, _ in pairs if f"assets/{old}" in readme]
    if linked:
        raise SystemExit(f"the README still links to old names: {linked}")
    present = set(hub.list_paths(api, "assets/"))
    missing = [new for _, new in pairs if f"assets/{new}" not in present]
    if missing:
        raise SystemExit(f"new names missing on the Hub, nothing removed: {missing}")
    hub.commit(api, [], [f"assets/{old}" for old, _ in pairs], "Remove the assets under their old names")
    return len(pairs)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Print the plan; with --copy or --delete, run that step on the Hub."""
    args = list(argv or [])
    api, fs = hub.connect()
    names = [Path(p).name for p in hub.list_paths(api, "assets/")]
    for old, new in plan(names):
        print(f"{old} -> {new}")
    if "--copy" in args:
        print("uploaded", copy(api, fs, names, work_root() / "assets_rename"))
    if "--delete" in args:
        print("removed", delete(api, fs, names))


if __name__ == "__main__":
    main()
