"""The command line of the recovery pipeline: `python -m recovery <command> [options]`.

`python -m recovery` lists the commands. `python -m recovery <command> --help` shows the options of one.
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
    module: str
    summary: str
    takes_options: bool
    attr: str = "main"  # the function of the module that runs the command


COMMANDS: dict[str, Command] = {
    "manifest": Command("recovery.manifest", "every photo with a public https link", takes_options=False),
    "landscape": Command("recovery.landscape", "the iNaturalist landscape subset", takes_options=False),
    "fetch": Command(
        "recovery.fetch", "download the photos of one source as Parquet shards", takes_options=True
    ),
    "caption-pca": Command(
        "recovery.caption_pca", "PCA maps of the caption embeddings, per platform", takes_options=True
    ),
    "caption-embed": Command(
        "recovery.caption_embed", "Harrier embeddings of the captions (GPU if any)", takes_options=True
    ),
    "embed": Command(
        "recovery.embed", "SigLIP2 embeddings of the stored photos (GPU if any)", takes_options=True
    ),
    "cap": Command(
        "recovery.cap",
        "photos above the cap of 1,000 per H3 cell, selected with a fixed seed (no change on the Hub)",
        takes_options=True,
    ),
    "rewrite-cap": Command(
        "recovery.rewrite",
        "remove the photos above the cap from the shards, the index and the flags",
        takes_options=True,
    ),
    "camera-traps-audit": Command(
        "recovery.camera_traps_audit",
        "H3 overlap and duplicate photos between the camera-trap sources (reads the Hub; writes the report)",
        takes_options=True,
    ),
    "renumber": Command(
        "recovery.renumber",
        "renumber the shard files to 0..n-1 per platform, iNat parts as shards (server-side copies)",
        takes_options=True,
    ),
    "migrate-parts": Command(
        "recovery.migrate_parts",
        "move the flags and the card caches to folders of parts, and rename the shape360 parts (one-off)",
        takes_options=False,
    ),
    "platform-density": Command(
        "recovery.platform_density",
        "photos per H3 cell of each platform against the cap of 1,000 (CPU)",
        takes_options=True,
    ),
    "caption-embed-queue": Command(
        "recovery.caption_embed",
        "Harrier embeddings of the caption shards of a site queue (GPU)",
        takes_options=True,
        attr="queue_main",
    ),
    "inat-port": Command(
        "recovery.inat_port",
        "copy one embedding file of the iNaturalist source, float16 scaled to unit length (CPU)",
        takes_options=True,
    ),
    "caption": Command(
        "recovery.caption",
        "Gemma 4 E4B caption worker: shards of the site queue (GPU, vLLM)",
        takes_options=True,
    ),
    "dispatch": Command(
        "recovery.g5k.dispatch", "keep caption workers running on Grid'5000 until done", takes_options=True
    ),
    "landscape-embeddings": Command(
        "recovery.landscape_embeddings", "copy the embeddings of the landscape subset", takes_options=False
    ),
    "reshard": Command(
        "recovery.reshard", "split the Parquet files above the size limit", takes_options=True
    ),
    "inat-index": Command(
        "recovery.inat_index", "index rows of the iNaturalist photos not stored", takes_options=False
    ),
    "inat-gap": Command(
        "recovery.inat_index",
        "the iNaturalist photo ids of the index, the images and the embeddings",
        takes_options=False,
        attr="gap_main",
    ),
    "index": Command("recovery.index", "status of every photo of the source table", takes_options=False),
    "shape": Command("recovery.shape", "2:1 shape check of the stored images", takes_options=True),
    "mapillary-fetch": Command(
        "recovery.mapillary_fetch", "capped fetch of the mapillary:// photos (Graph API)", takes_options=True
    ),
    "index-recovered": Command(
        "recovery.index_recovered",
        "mark the recovered Mapillary photos as stored in the index",
        takes_options=True,
    ),
    "landscape-score": Command(
        "recovery.landscape_score", "landscape score of the embedded photos (one prompt)", takes_options=True
    ),
    "landscape-mosaic": Command(
        "recovery.landscape_mosaic", "mosaics of the landscape score bands, for the card", takes_options=True
    ),
    "maps": Command("recovery.maps", "the maps of each subset (or of one with --source)", takes_options=True),
    "card": Command("recovery.card", "the dataset card, with statistics from the index", takes_options=True),
    "explorer": Command(
        "recovery.explorer", "the sample of the explorer Space: plan, thumbs, assemble", takes_options=True
    ),
    "verify": Command("recovery.verify", "file sizes and duplicate photos on the Hub", takes_options=False),
    "inat-dedupe": Command(
        "recovery.inat_dedupe",
        "keep one row per iNaturalist photo in the embeddings and scores (rewrites the parts)",
        takes_options=True,
    ),
    "inat-duplicates": Command(
        "recovery.inat_duplicates",
        "photos listed twice in the iNaturalist embeddings and scores, against the index",
        takes_options=False,
    ),
    "gaps": Command(
        "recovery.gaps", "stored photos with no caption, per platform and shard", takes_options=False
    ),
    "dedupe": Command(
        "recovery.dedupe",
        "keep one copy of each inaturalist photo stored in several shards",
        takes_options=False,
    ),
    "drop": Command("recovery.drop", "delete one platform: index rows, files and images", takes_options=True),
    "purge": Command(
        "recovery.purge", "drop the photos whose index row names a missing shard", takes_options=False
    ),
}


def usage() -> str:
    rows = "\n".join(f"  {name:<22}{command.summary}" for name, command in COMMANDS.items())
    return (
        "usage: python -m recovery <command> [options]\n\n"
        f"commands:\n{rows}\n\n"
        "Run `python -m recovery <command> --help` for the options of a command."
    )


def run(name: str, options: list[str]) -> None:
    command = COMMANDS[name]
    step = getattr(importlib.import_module(command.module), command.attr)
    if command.takes_options:
        step(options)
    elif not options:
        step()
    elif options[0] in HELP_FLAGS:
        print(f"python -m recovery {name}: {command.summary}")
    else:
        raise SystemExit(f"this command takes no options: {' '.join(options)}")


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in HELP_FLAGS:
        print(usage())
    elif args[0] not in COMMANDS:
        raise SystemExit(f"unknown command {args[0]!r}\n\n{usage()}")
    else:
        run(args[0], args[1:])
