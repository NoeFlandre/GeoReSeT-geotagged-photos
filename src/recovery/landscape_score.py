"""Landscape score of the embedded photos (version landscape-v3): a landscape, and no non-landscape kind.

Each photo's SigLIP2 embedding is compared with one positive prompt and with the negative prompts, each
turned into a probability with the scale and the bias of the model: p = sigmoid(scale * cosine + bias).
The score is

    score = p_positive * (1 - max over the negatives of p_negative)

so a photo is a landscape when the positive prompt fires and no negative does. One strong non-landscape cue
lowers the score whatever the others say, and a weak negative changes nothing. The prompts are in the Parquet
metadata of each score shard and in dataset/landscape_thresholds.json.

Each embedding shard gives a score shard, scores/<source>/shard-NNNNN.parquet (platform, photo_id,
score_landscape), overwritten by this version. The iNaturalist photos are read from their staged copy,
embeddings_port/inat_landscape, until it moves into embeddings/.

Run (Grid'5000 CPU node):
  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery landscape-score [--source S] [--part K/N]
  HF_TOKEN=... RECOVERY_ROOT=... python -m recovery landscape-score --thresholds
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from recovery import embed, hub, shards
from recovery.config import hf_token, work_root
from recovery.hub import CommitBuffer, HubApi, HubFs
from recovery.schema import EXTRA_SOURCES, LANDSCAPE, SOURCES

POSITIVE = "a photo of a landscape"
NEGATIVES: tuple[str, ...] = (
    "An aerial photo taken from a drone or an airplane, looking down at the ground.",
    "A satellite image of the Earth.",
    "A map.",
    "A diagram or a chart.",
    "A page of printed text or a document.",
    "A sign or a plaque.",
    "A billboard or a poster.",
    "Text overlaid on the image.",
    "A car, a bus or a truck, seen close up.",
    "The view through a car windshield or from a dashboard.",
    "A portrait of one person.",
    "A group of people.",
    "People playing sports.",
    "A parade or a crowd at an event.",
    "A close-up of an animal.",
    "A close-up of a bird.",
    "A close-up of a plant.",
    "A blurred or out-of-focus photo.",
    "A photo with the lens occluded by a finger, a smear or glare.",
    "A dark or night photo with no visible scene.",
    "An indoor scene.",
    "A swimming pool.",
    "A fence, a wall or a gate, seen close up.",
)
PROMPTS: tuple[str, ...] = (POSITIVE, *NEGATIVES)
VERSION = "landscape-v3"
COMBINATION = "positive x (1 - max negative)"
SCORE = "score_landscape"
SCORED_SOURCES: tuple[str, ...] = (*SOURCES, *EXTRA_SOURCES)
INAT_STAGED = "embeddings_port/inat_landscape"  # until the staged copy moves into embeddings/
# the thresholds of every source: its percentiles at these levels
QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
SCORES_DIR = "scores"
THRESHOLDS_PATH = Path("dataset") / "landscape_thresholds.json"
CALIBRATION_PATH = Path("dataset") / "landscape_calibration.json"
CALIBRATION_PER_SOURCE = 2  # shards per source in the calibration sample
CALIBRATION_SEED = 0
THRESHOLDS_PER_SOURCE = len(QUANTILES)
SCORE_COMMIT_BYTES = 50_000_000
READ_BATCH = 8
TEXT_LENGTH = 64  # tokens, as the SigLIP2 processor pads the prompts
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field(SCORE, pa.float64()),
    ],
    metadata={
        b"version": VERSION.encode(),
        b"prompts": json.dumps(list(PROMPTS)).encode(),
        b"combination": COMBINATION.encode(),
        b"model": embed.MODEL.encode(),
    },
)


@dataclass(frozen=True)
class Prompts:
    """The text side of the score: one unit text embedding per prompt (positive first), and the model's scale
    and bias."""

    vectors: np.ndarray  # shape (1 + len(NEGATIVES), embed.DIM), each row unit length
    scale: float
    bias: float


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)), computed without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * logits))


@dataclass(frozen=True)
class Calibration:
    """The logits of each prompt over a sample of photos: their mean and spread (positive prompt first)."""

    mean: np.ndarray
    std: np.ndarray


def logits(embeddings: np.ndarray, prompts: Prompts) -> np.ndarray:
    """scale * cosine + bias of each embedding row against each prompt: shape (rows, prompts), float64."""
    rows = np.asarray(embeddings, dtype=np.float64)
    unit_rows = rows / np.clip(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12, None)
    return prompts.scale * (unit_rows @ prompts.vectors.T) + prompts.bias


def probabilities(
    embeddings: np.ndarray, prompts: Prompts, calibration: Calibration | None = None
) -> np.ndarray:
    """Probability of each embedding row against each prompt, shape (rows, prompts).

    The positive prompt is sigmoid(logit). With a calibration, each negative is sigmoid of its logit,
    standardised over the calibration sample, so a prompt that is high for most photos does not dominate.
    """
    raw = logits(embeddings, prompts)
    probs = sigmoid(raw)
    if calibration is not None:
        probs[:, 1:] = sigmoid((raw[:, 1:] - calibration.mean[1:]) / calibration.std[1:])
    return probs


def fit_calibration(raw: np.ndarray) -> Calibration:
    """The mean and spread of each prompt's logit over a sample: raw has shape (photos, prompts)."""
    return Calibration(mean=raw.mean(axis=0), std=np.maximum(raw.std(axis=0), 1e-6))


def combined(probs: np.ndarray) -> np.ndarray:
    """positive x (1 - max negative) of each row of probabilities; column 0 is the positive prompt."""
    return probs[:, 0] * (1.0 - probs[:, 1:].max(axis=1))


def negative_maxima(probs: np.ndarray) -> np.ndarray:
    """The index (into NEGATIVES) of the strongest negative of each row: what the penalty comes from."""
    return probs[:, 1:].argmax(axis=1)


def landscape_scores(
    embeddings: np.ndarray, prompts: Prompts, calibration: Calibration | None = None
) -> np.ndarray:
    """The landscape score of each embedding row, as float64. Rows need not be unit length."""
    return combined(probabilities(embeddings, prompts, calibration))


def score_shard(
    table: pa.Table, prompts: Prompts, calibration: Calibration | None = None
) -> tuple[pa.Table, np.ndarray]:
    """Platform, photo id and landscape score of each row of an embedding shard, and the strongest negative
    of each row (its index into NEGATIVES)."""
    embeddings = table["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, embed.DIM)
    probs = probabilities(embeddings, prompts, calibration)
    columns = {
        "platform": table["platform"],
        "photo_id": table["photo_id"],
        SCORE: combined(probs),
    }
    return pa.table(columns, schema=SCHEMA), negative_maxima(probs)


def score_table(table: pa.Table, prompts: Prompts) -> pa.Table:
    """Platform, photo id and landscape score of each row of an embedding shard."""
    return score_shard(table, prompts)[0]


def load_prompts(name: str = embed.MODEL) -> Prompts:  # pragma: no cover
    """The text embeddings of PROMPTS and the scale and bias of the model, as SigLIP computes its logits."""
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    inputs = processor(text=list(PROMPTS), padding="max_length", max_length=TEXT_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        outputs = model.get_text_features(**inputs)
        features = outputs.pooler_output.float().cpu().numpy().astype(np.float64)
    return Prompts(
        vectors=features / np.linalg.norm(features, axis=1, keepdims=True),
        scale=float(model.logit_scale.detach().exp()),
        bias=float(model.logit_bias.detach()),
    )


def embedding_folder(source: str) -> str:
    """The Hub folder of the embedding shards of a source."""
    return INAT_STAGED if source == LANDSCAPE else f"embeddings/{source}"


def _columns(source: str) -> list[str]:
    """The columns of an embedding shard to read: the staged iNaturalist parts have no platform column."""
    return ["photo_id", "embedding"] if source == LANDSCAPE else ["platform", "photo_id", "embedding"]


def _with_platform(table: pa.Table, source: str) -> pa.Table:
    """The table with a platform column: the source's name where the shard has none."""
    if "platform" in table.column_names:
        return table
    return table.append_column("platform", pa.array([source] * table.num_rows, pa.string()))


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    prompts: Prompts,
    work: Path,
    *,
    part: tuple[int, int] = (0, 1),
    calibration: Calibration | None = None,
) -> int:
    """Score every embedding shard of `source` in `part`, overwriting its score file.

    Returns the number of shards scored.

    A job that stops is rerun on the same part: its shards are scored again, which overwrites the same files.
    """
    pending = shards.todo(hub.list_files(api, f"{embedding_folder(source)}/"), set(), part)
    buffer = CommitBuffer(api, f"scores {source} {VERSION}", limit=SCORE_COMMIT_BYTES)
    count = 0
    strongest = np.zeros(len(NEGATIVES), dtype=np.int64)
    for start in range(0, len(pending), READ_BATCH):
        batch = pending[start : start + READ_BATCH]
        tables = hub.read_each(fs, batch, _columns(source))
        for path, table in zip(batch, tables, strict=True):
            name = Path(path).name
            local = work / SCORES_DIR / source / name
            local.parent.mkdir(parents=True, exist_ok=True)
            scored, maxima = score_shard(_with_platform(table, source), prompts, calibration)
            pq.write_table(scored, local, compression="zstd")
            strongest += np.bincount(maxima, minlength=len(NEGATIVES))
            buffer.add(local, f"{SCORES_DIR}/{source}/{name}")
            count += 1
            print(f"{source} {name}: scored ({count} in this job)", flush=True)
    buffer.flush()
    print(
        json.dumps({"source": source, "part": list(part), "strongest_negative": strongest.tolist()}),
        flush=True,
    )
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
    """The landscape-score thresholds of a source: its percentiles at QUANTILES."""
    return tuple(float(q) for q in np.quantile(scores, QUANTILES))


def write_calibration(path: Path, calibration: Calibration, *, shards: list[str], photos: int) -> None:
    """Write the calibration with the prompts it was fitted on, the sample it came from and its size."""
    data = {
        "version": VERSION,
        "prompts": list(PROMPTS),
        "mean": calibration.mean.tolist(),
        "std": calibration.std.tolist(),
        "photos": photos,
        "shards": shards,
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_calibration(path: Path = CALIBRATION_PATH) -> Calibration:
    """The calibration in the file. It must have been fitted on the prompts of this module."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["prompts"] != list(PROMPTS):
        raise ValueError("the calibration was fitted on other prompts; calibrate again")
    return Calibration(mean=np.array(data["mean"]), std=np.array(data["std"]))


def calibration_sample(paths: list[str], *, per_source: int, seed: int) -> list[str]:
    """The shards of one source to calibrate on: all of them when there are few, else `per_source` drawn with
    the seed, so the same seed gives the same shards."""
    ordered = sorted(paths)
    if len(ordered) <= per_source:
        return ordered
    return sorted(random.Random(seed).sample(ordered, per_source))  # noqa: S311 (sampling, not security)


def calibrate(api: HubApi, fs: HubFs, prompts: Prompts) -> tuple[Calibration, list[str], int, np.ndarray]:
    """Fit the calibration on a sample of embedding shards of every source, and count how often each negative
    is then the strongest. Returns the calibration, the shards read, the photos read and those counts."""
    sample: list[str] = []
    for source in SCORED_SOURCES:
        paths = hub.list_files(api, f"{embedding_folder(source)}/")
        sample += calibration_sample(paths, per_source=CALIBRATION_PER_SOURCE, seed=CALIBRATION_SEED)
    tables = hub.read_each(fs, sample, ["embedding"], workers=hub.READ_WORKERS)
    embeddings = np.concatenate(
        [t["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, embed.DIM) for t in tables]
    )
    calibration = fit_calibration(logits(embeddings, prompts))
    strongest = negative_maxima(probabilities(embeddings, prompts, calibration))
    counts = np.bincount(strongest, minlength=len(NEGATIVES))
    return calibration, sample, len(embeddings), counts


def write_thresholds(path: Path, scores_by_source: dict[str, np.ndarray]) -> dict[str, tuple[float, ...]]:
    """Give every source its quantile thresholds and record the version and prompts, and write the file.

    Returns the thresholds written. The file's other keys are kept.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    written = {s: quantile_thresholds(v) for s, v in scores_by_source.items()}
    data.pop("prompt", None)  # the single-prompt score of version 1, replaced by this version
    data.update(version=VERSION, combination=COMBINATION, prompts=list(PROMPTS))
    data["thresholds"] = {s: list(t) for s, t in written.items()}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return written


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
        "--thresholds", action="store_true", help="give every source its quantile thresholds, in the file"
    )
    parser.add_argument(
        "--calibrate", action="store_true", help="fit the calibration of the negatives, in the file"
    )
    parser.add_argument(
        "--part", type=shards.parse_part, default=(0, 1), help="K/N: only the shards whose number is K mod N"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    args = _parser().parse_args(argv)
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    if args.thresholds:
        scores = {source: score_values(api, fs, source) for source in SCORED_SOURCES}
        print(write_thresholds(THRESHOLDS_PATH, scores), flush=True)
        return
    prompts = load_prompts()
    if args.calibrate:
        calibration, sample, photos, counts = calibrate(api, fs, prompts)
        write_calibration(CALIBRATION_PATH, calibration, shards=sample, photos=photos)
        print(json.dumps({"photos": photos, "strongest_negative": counts.tolist()}), flush=True)
        return
    calibration = load_calibration()
    sources = [args.source] if args.source else list(SCORED_SOURCES)
    for source in sources:
        scored = run(api, fs, source, prompts, work_root(), part=args.part, calibration=calibration)
        print(f"{source}: {scored} shards scored", flush=True)


if __name__ == "__main__":
    main()
