"""The command line of the recovery pipeline: `python -m georeset_photos <command> [options]`.

`python -m georeset_photos` lists the commands. `python -m georeset_photos <command> --help` shows the options
of one.
The commands run in the order of the pipeline in README.md.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass

HELP_FLAGS = ("-h", "--help")


@dataclass(frozen=True)
class Command:
    """A command: the module and function that run it, and whether it takes options."""

    module: str
    summary: str
    takes_options: bool
    attr: str = "main"  # the function of the module that runs the command


COMMANDS: dict[str, Command] = {
    "manifest": Command(
        "georeset_photos.manifest", "every photo with a public https link", takes_options=False
    ),
    "landscape": Command(
        "georeset_photos.landscape", "the iNaturalist landscape subset", takes_options=False
    ),
    "fetch": Command(
        "georeset_photos.fetch", "download the photos of one source as Parquet shards", takes_options=True
    ),
    "caption-pca": Command(
        "georeset_photos.caption_pca", "PCA maps of the caption embeddings, per platform", takes_options=True
    ),
    "caption-embed": Command(
        "georeset_photos.caption_embed", "Harrier embeddings of the captions (GPU if any)", takes_options=True
    ),
    "embed": Command(
        "georeset_photos.embed", "SigLIP2 embeddings of the stored photos (GPU if any)", takes_options=True
    ),
    "cap": Command(
        "georeset_photos.cap",
        "photos above the cap of 1,000 per H3 cell, selected with a fixed seed (no change on the Hub)",
        takes_options=True,
    ),
    "rewrite-cap": Command(
        "georeset_photos.rewrite",
        "remove the photos above the cap from the shards, the index and the flags",
        takes_options=True,
    ),
    "camera-traps-audit": Command(
        "georeset_photos.camera_traps_audit",
        "H3 overlap and duplicate photos between the camera-trap sources (reads the Hub; writes the report)",
        takes_options=True,
    ),
    "renumber": Command(
        "georeset_photos.renumber",
        "renumber the shard files to 0..n-1 per platform, iNat parts as shards (server-side copies)",
        takes_options=True,
    ),
    "migrate-parts": Command(
        "georeset_photos.migrate_parts",
        "move the flags and the card caches to folders of parts, and rename the shape360 parts (one-off)",
        takes_options=False,
    ),
    "pack": Command(
        "georeset_photos.pack",
        "fold the small per-shard files of the derived tables into packs, on a Hub pull request (CPU)",
        takes_options=True,
    ),
    "platform-density": Command(
        "georeset_photos.platform_density",
        "photos per H3 cell of each platform against the cap of 1,000 (CPU)",
        takes_options=True,
    ),
    "caption-embed-queue": Command(
        "georeset_photos.caption_embed",
        "Harrier embeddings of the caption shards of a site queue (GPU)",
        takes_options=True,
        attr="queue_main",
    ),
    "inat-port": Command(
        "georeset_photos.inat_port",
        "copy one embedding file of the iNaturalist source, float16 scaled to unit length (CPU)",
        takes_options=True,
    ),
    "caption": Command(
        "georeset_photos.caption",
        "Gemma 4 E4B caption worker: shards of the site queue (GPU, vLLM)",
        takes_options=True,
    ),
    "dispatch": Command(
        "georeset_photos.g5k.dispatch",
        "keep caption workers running on Grid'5000 until done",
        takes_options=True,
    ),
    "landscape-embeddings": Command(
        "georeset_photos.landscape_embeddings",
        "copy the embeddings of the landscape subset",
        takes_options=False,
    ),
    "reshard": Command(
        "georeset_photos.reshard", "split the Parquet files above the size limit", takes_options=True
    ),
    "inat-index": Command(
        "georeset_photos.inat_index", "index rows of the iNaturalist photos not stored", takes_options=False
    ),
    "inat-gap": Command(
        "georeset_photos.inat_index",
        "the iNaturalist photo ids of the index, the images and the embeddings",
        takes_options=False,
        attr="gap_main",
    ),
    "index": Command(
        "georeset_photos.index", "status of every photo of the source table", takes_options=False
    ),
    "shape": Command("georeset_photos.shape", "2:1 shape check of the stored images", takes_options=True),
    "mapillary-fetch": Command(
        "georeset_photos.mapillary_fetch",
        "capped fetch of the mapillary:// photos (Graph API)",
        takes_options=True,
    ),
    "index-recovered": Command(
        "georeset_photos.index_recovered",
        "mark the recovered Mapillary photos as stored in the index",
        takes_options=True,
    ),
    "landscape-score": Command(
        "georeset_photos.landscape_score",
        "landscape score of the embedded photos (one prompt)",
        takes_options=True,
    ),
    "landscape-mosaic": Command(
        "georeset_photos.landscape_mosaic",
        "mosaics of the landscape score bands, for the card",
        takes_options=True,
    ),
    "maps": Command(
        "georeset_photos.maps", "the maps of each subset (or of one with --source)", takes_options=True
    ),
    "card": Command(
        "georeset_photos.card", "the dataset card, with statistics from the index", takes_options=True
    ),
    "verify": Command(
        "georeset_photos.verify", "file sizes and duplicate photos on the Hub", takes_options=False
    ),
    "explorer": Command(
        "georeset_photos.explorer",
        "the sample of the explorer Space: plan, thumbs, assemble",
        takes_options=True,
    ),
    "inat-dedupe": Command(
        "georeset_photos.inat_dedupe",
        "keep one row per iNaturalist photo in the embeddings and scores (rewrites the parts)",
        takes_options=True,
    ),
    "inat-duplicates": Command(
        "georeset_photos.inat_duplicates",
        "photos listed twice in the iNaturalist embeddings and scores, against the index",
        takes_options=False,
    ),
    "gaps": Command(
        "georeset_photos.gaps", "stored photos with no caption, per platform and shard", takes_options=False
    ),
    "dedupe": Command(
        "georeset_photos.dedupe",
        "keep one copy of each inaturalist photo stored in several shards",
        takes_options=False,
    ),
    "drop": Command(
        "georeset_photos.drop", "delete one platform: index rows, files and images", takes_options=True
    ),
    "purge": Command(
        "georeset_photos.purge", "drop the photos whose index row names a missing shard", takes_options=False
    ),
}


def usage() -> str:
    """The list of commands, with a line on each."""
    rows = "\n".join(f"  {name:<22}{command.summary}" for name, command in COMMANDS.items())
    return (
        "usage: python -m georeset_photos <command> [options]\n\n"
        f"commands:\n{rows}\n\n"
        "Run `python -m georeset_photos <command> --help` for the options of a command."
    )


def run(name: str, options: list[str]) -> None:
    """Run command `name` with its options."""
    command = COMMANDS[name]
    step = getattr(importlib.import_module(command.module), command.attr)
    if command.takes_options:
        step(options)
    elif not options:
        step()
    elif options[0] in HELP_FLAGS:
        print(f"python -m georeset_photos {name}: {command.summary}")
    else:
        raise SystemExit(f"this command takes no options: {' '.join(options)}")


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: `python -m georeset_photos <command> [options]`."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in HELP_FLAGS:
        print(usage())
    elif args[0] not in COMMANDS:
        raise SystemExit(f"unknown command {args[0]!r}\n\n{usage()}")
    else:
        run(args[0], args[1:])
