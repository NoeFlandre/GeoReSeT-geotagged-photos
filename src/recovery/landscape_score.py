"""Landscape score of the embedded photos: sigmoid of the cosine with "a photo of a landscape".

The score is the `score_landscape` of NoeFlandre/inat-landscape-filtering:
sigmoid(scale * cosine + bias) between the photo's SigLIP2 embedding and the text embedding of the prompt,
with the scale (exp of logit_scale) and the bias (logit_bias) of the model. There is no negative prompt.
It is written per embedding shard, one row per embedded photo, to scores/<source>/shard-NNNNN.parquet:
platform, photo_id, score_landscape. A shard that already has its scores file is skipped, so the job resumes.
The inat_landscape subset is not scored: it comes with its scores from that dataset.

Run (Grid'5000 CPU node):
  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery landscape-score [--source S] [--part K/N]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import embed, hub
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs
from recovery.schema import EXTRA_SOURCES, LANDSCAPE, SOURCES

PROMPT = "a photo of a landscape"
SCORE = "score_landscape"
SCORED_SOURCES: tuple[str, ...] = tuple(s for s in (*SOURCES, *EXTRA_SOURCES) if s != LANDSCAPE)
QUANTILES = (0.5, 0.9, 0.99)  # the thresholds of a source that has none: its 50th, 90th and 99th percentiles
SCORES_DIR = "scores"
THRESHOLDS_PATH = Path("dataset") / "landscape_thresholds.json"
THRESHOLDS_PER_SOURCE = 3
SCORE_COMMIT_BYTES = 50_000_000
READ_BATCH = 8
TEXT_LENGTH = 64  # tokens, as the SigLIP2 processor pads the prompts
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field(SCORE, pa.float64()),
    ],
    metadata={b"prompt": PROMPT.encode(), b"model": embed.MODEL.encode()},
)


@dataclass(frozen=True)
class Prompt:
    """The text side of the score: the unit text embedding, and the model's scale and bias."""

    vector: np.ndarray  # unit length, embed.DIM values
    scale: float
    bias: float


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)), computed without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * logits))


def landscape_scores(embeddings: np.ndarray, prompt: Prompt) -> np.ndarray:
    """sigmoid(scale * cosine + bias) of each embedding row, as float64. Rows need not be unit length."""
    rows = np.asarray(embeddings, dtype=np.float64)
    unit_rows = rows / np.clip(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12, None)
    return sigmoid(prompt.scale * (unit_rows @ prompt.vector) + prompt.bias)


def score_table(table: pa.Table, prompt: Prompt) -> pa.Table:
    """Platform, photo id and landscape score of each row of an embedding shard."""
    embeddings = table["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, embed.DIM)
    columns = {
        "platform": table["platform"],
        "photo_id": table["photo_id"],
        SCORE: landscape_scores(embeddings, prompt),
    }
    return pa.table(columns, schema=SCHEMA)


def load_prompt(name: str = embed.MODEL) -> Prompt:  # pragma: no cover
    """The text embedding of PROMPT and the scale and bias of the model, as SigLIP computes its logits."""
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    inputs = processor(text=[PROMPT], padding="max_length", max_length=TEXT_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        outputs = model.get_text_features(**inputs)
        features = outputs.pooler_output.float().cpu().numpy()[0].astype(np.float64)
    return Prompt(
        vector=features / np.linalg.norm(features),
        scale=float(model.logit_scale.detach().exp()),
        bias=float(model.logit_bias.detach()),
    )


def scored_names(api: HubApi, source: str) -> set[str]:
    """File names of the score shards already on the Hub for a source."""
    return {Path(p).name for p in hub.list_files(api, f"{SCORES_DIR}/{source}/")}


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    prompt: Prompt,
    work: Path,
    *,
    part: tuple[int, int] = (0, 1),
) -> int:
    """Score every embedding shard of `source` in `part` with no score file yet. Returns the shards scored."""
    pending = embed.todo(hub.list_files(api, f"embeddings/{source}/"), scored_names(api, source), part)
    buffer = CommitBuffer(api, f"scores {source}", limit=SCORE_COMMIT_BYTES)
    count = 0
    for start in range(0, len(pending), READ_BATCH):
        batch = pending[start : start + READ_BATCH]
        tables = hub.read_each(fs, batch, ["platform", "photo_id", "embedding"])
        for path, table in zip(batch, tables, strict=True):
            name = Path(path).name
            local = work / SCORES_DIR / source / name
            local.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(score_table(table, prompt), local, compression="zstd")
            buffer.add(local, f"{SCORES_DIR}/{source}/{name}")
            count += 1
            print(f"{source} {name}: scored ({count} in this job)", flush=True)
    buffer.flush()
    return count


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, tuple[float, ...]]:
    """The thresholds of each source, lowest first: {"flickr": (t1, t2, t3), ...}."""
    data = json.loads(path.read_text(encoding="utf-8"))
    thresholds = {}
    for source, values in data["thresholds"].items():
        if len(values) != THRESHOLDS_PER_SOURCE:
            raise ValueError(f"{source}: expected {THRESHOLDS_PER_SOURCE} thresholds, got {len(values)}")
        thresholds[source] = tuple(sorted(float(v) for v in values))
    return thresholds


def quantile_thresholds(scores: np.ndarray) -> tuple[float, ...]:
    """The three landscape-score thresholds of a source: its 50th, 90th and 99th percentiles."""
    return tuple(float(q) for q in np.quantile(scores, QUANTILES))


def add_thresholds(path: Path, scores_by_source: dict[str, np.ndarray]) -> dict[str, tuple[float, ...]]:
    """Give the sources that have no thresholds their quantile thresholds, and write the file.

    Returns the thresholds added. The sources and values already in the file are kept.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    added = {s: quantile_thresholds(v) for s, v in scores_by_source.items() if s not in data["thresholds"]}
    data["thresholds"].update({s: list(t) for s, t in added.items()})
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return added


def score_values(api: HubApi, fs: HubFs, source: str) -> np.ndarray:
    """Every landscape score of a source, from its scores files on the Hub."""
    paths = hub.list_files(api, f"{SCORES_DIR}/{source}/")
    tables = hub.read_each(fs, paths, [SCORE], workers=hub.READ_WORKERS)
    return np.concatenate([t.column(SCORE).to_numpy() for t in tables]) if tables else np.array([])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recovery landscape-score",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", choices=SCORED_SOURCES, help="one source only")
    parser.add_argument(
        "--thresholds", action="store_true", help="give the sources without thresholds their quantiles"
    )
    parser.add_argument(
        "--part", type=embed._part, default=(0, 1), help="K/N: only the shards whose number is K mod N"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    args = _parser().parse_args(argv)
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    if args.thresholds:
        scores = {source: score_values(api, fs, source) for source in SCORED_SOURCES}
        print(add_thresholds(THRESHOLDS_PATH, scores), flush=True)
        return
    prompt = load_prompt()
    sources = [args.source] if args.source else list(SCORED_SOURCES)
    for source in sources:
        scored = run(api, fs, source, prompt, work_root(), part=args.part)
        print(f"{source}: {scored} shards scored", flush=True)


if __name__ == "__main__":
    main()
