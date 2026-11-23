"""Caption one part of a source with a model, shard by shard, into the model's folder on the Hub.

Each data shard data/<source>/shard-NNNNN.parquet of the part gets
captions/<slug>/<source>/shard-NNNNN.parquet, with the rows of the caption table. A shard that already
has its file is skipped, so the job resumes.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from recovery import caption, hub, shards
from recovery.hub import HubApi, HubFs

COMMIT_BYTES = 200_000_000
CAPTION_BATCH = 8  # shards per GPU call: a few hundred photos fill the GPU batch
QWEN = "qwen3.5-9B"  # the folder of its captions on the Hub: captions/qwen3.5-9B/<source>/


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    captioner: caption.Captioner,
    settings: caption.Settings,
    out_prefix: str,
    work: Path,
    *,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
) -> int:
    """Caption every data shard of `source` in `part` that has no caption file under `out_prefix`.

    No new shard starts once `budget_s` seconds have passed (None: no limit). Returns the shards captioned.
    """

    def build(paths: list[str]) -> list[pa.Table]:
        batch = [(p, caption.prepare(hub.read_columns(fs, p, caption.IMAGE_COLUMNS))) for p in paths]
        return caption.caption_batch(captioner, batch, settings)

    return shards.run_shards(
        api,
        source,
        build=build,
        batch=CAPTION_BATCH,
        listing=f"data/{source}/",
        out_folder=out_prefix,
        work=work,
        label=f"captions {settings.model} {source}",
        verb="captioned",
        commit_bytes=COMMIT_BYTES,
        part=part,
        budget_s=budget_s,
    )


def _parser():  # pragma: no cover
    import argparse

    from recovery.schema import EXTRA_SOURCES, SOURCES

    parser = argparse.ArgumentParser(prog="python -m recovery caption-qwen", description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        choices=(*SOURCES, *EXTRA_SOURCES),
    )
    shards.add_options(parser)
    parser.add_argument("--model-dir", type=Path, required=True, help="local copy of the Qwen3.5-9B snapshot")
    parser.add_argument("--gpu-memory-gb", type=float, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(argv=None) -> None:  # pragma: no cover
    import sys

    from huggingface_hub import HfApi, HfFileSystem

    from recovery.config import hf_token
    from recovery.config import work_root as _root

    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    token = hf_token()
    budget_s = None if args.budget_minutes is None else args.budget_minutes * 60
    settings = caption.Settings(
        "caption-v2",
        caption.load_prompt("caption-v2"),
        args.code_commit,
        caption.MAX_NEW_TOKENS,
        model=caption.QWEN_MODEL,
        model_revision=caption.QWEN_REVISION,
    )
    captioner = caption.QwenCaptioner(settings.prompt, args.model_dir, caption.tuning(args.gpu_memory_gb))
    done = run(
        HfApi(token=token),
        HfFileSystem(token=token),
        args.source,
        captioner,
        settings,
        f"captions/{QWEN}",
        args.work_dir or _root(),
        part=args.part,
        budget_s=budget_s,
    )
    print(f"{args.source}: {done} shards captioned", flush=True)
