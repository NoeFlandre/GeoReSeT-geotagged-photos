"""Dataset card: prose from TEMPLATE.md, statistics computed from the photo index.

Run:  RECOVERY_ROOT=... HF_TOKEN=... python -m recovery card   (writes and uploads dataset/README.md)
"""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from huggingface_hub import HfApi, HfFileSystem, snapshot_download

from recovery import hub, layout
from recovery.config import hf_token, work_root
from recovery.hub import HubApi, HubFs
from recovery.landscape_score import SCORE, load_thresholds
from recovery.schema import LANDSCAPE
from recovery.shape import in_band

CARD_DIR = Path("dataset")
TOP_LICENSES = 8
NO_SHAPE = pl.DataFrame(schema={"platform": pl.String, "candidate": pl.Boolean, "score": pl.Float64})
NO_SCORES = pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, SCORE: pl.Float64})
LANDSCAPE_RANKS = ("1st", "2nd", "3rd", "4th", "5th", "6th")
CAPTION_COLUMNS = ["platform", "caption", "finish_reason", "n_new_tokens"]
NO_LENGTHS = pl.DataFrame(
    schema={
        "platform": pl.String,
        "chars": pl.UInt32,
        "words": pl.UInt32,
        "sentences": pl.UInt32,
        "tokens": pl.Int64,
        "cut": pl.Boolean,
    }
)
# A sentence ends with . ! or ? before a capital letter, a quote, or the end of the text ("e.g. snow" is one).
SENTENCE_END = r"""[.!?]+(?:\s+["'A-Z]|\s*$)"""


def _markdown(headers: list[str], rows: list[list[str]]) -> str:
    """A GitHub-flavoured Markdown table."""
    head = "| " + " | ".join(headers) + " |"
    rule = "|" + "|".join("---:" if i else "---" for i in range(len(headers))) + "|"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def totals(index: pl.DataFrame) -> dict[str, int]:
    """Photos in the index and how many have a stored image."""
    stored = int((index["status"] == "ok").sum())
    return {"photos": index.height, "stored": stored}


def platform_table(index: pl.DataFrame) -> str:
    """Per platform: photos, stored, share stored and median size of the stored images."""
    per = (
        index.group_by("platform")
        .agg(
            photos=pl.len(),
            stored=(pl.col("status") == "ok").sum(),
            median_kb=pl.col("bytes").filter(pl.col("status") == "ok").median() / 1000,
        )
        .sort("photos", descending=True)
    )
    rows = [
        [
            r["platform"],
            f"{r['photos']:,}",
            f"{r['stored']:,}",
            f"{r['stored'] / r['photos']:.1%}",
            "n/a" if r["median_kb"] is None else f"{r['median_kb']:.0f} KB",
        ]
        for r in per.iter_rows(named=True)
    ]
    return _markdown(["platform", "photos", "stored", "share", "median size"], rows)


def status_table(index: pl.DataFrame) -> str:
    """Every status and the number of photos with it."""
    counts = index.group_by("status").len().sort("len", descending=True)
    rows = [[r["status"], f"{r['len']:,}"] for r in counts.iter_rows(named=True)]
    return _markdown(["status", "photos"], rows)


def license_table(index: pl.DataFrame) -> str:
    """Licenses of the stored photos, most common first."""
    stored = index.filter(pl.col("status") == "ok")
    counts = stored.group_by("license").len().sort("len", descending=True).head(TOP_LICENSES)
    rows = [[r["license"] or "n/a", f"{r['len']:,}"] for r in counts.iter_rows(named=True)]
    return _markdown(["license", "stored photos"], rows)


def landscape_stats(index: pl.DataFrame) -> dict[str, str]:
    """The landscape subset: its photos (the rows with an attempt, not the photos left out), stored, refused
    by the host (404), and embedded."""
    landscape = index.filter((pl.col("platform") == LANDSCAPE) & (pl.col("status") != "not stored"))
    stored = landscape["status"] == "ok"
    refused = landscape["status"] == "http_404"
    return {
        "landscape_photos": f"{landscape.height:,}",
        "landscape_stored": f"{int(stored.sum()):,}",
        "landscape_refused": f"{int(refused.sum()):,}",
        "landscape_embedded": f"{int((stored & landscape['embedded']).sum()):,}",
    }


def _flag_totals(prefix: str, flags: pl.DataFrame, flagged: pl.Expr) -> dict[str, str]:
    """Photos checked and flagged, as the placeholders `<prefix>_checked` and `<prefix>_flagged`."""
    return {
        f"{prefix}_checked": f"{flags.height:,}",
        f"{prefix}_flagged": f"{int(flags.select(flagged.sum()).item()):,}",
    }


def _flag_table(flags: pl.DataFrame, flagged: pl.Expr, label: str, candidates: bool = False) -> str:
    """Per platform: photos checked, optionally 2:1 candidates, flagged photos, and their share."""
    aggs: dict[str, pl.Expr] = {"checked": pl.len(), "flagged": flagged.sum()}
    if candidates:
        aggs["candidates"] = pl.col("candidate").sum()
    per = flags.group_by("platform").agg(**aggs).sort("checked", descending=True)
    headers = [
        "platform",
        "stored photos checked",
        *(["2:1 candidates"] if candidates else []),
        label,
        "share",
    ]
    rows = []
    for r in per.iter_rows(named=True):
        row = [r["platform"], f"{r['checked']:,}"]
        if candidates:
            row.append(f"{r['candidates']:,}")
        rows.append([*row, f"{r['flagged']:,}", f"{r['flagged'] / r['checked']:.2%}"])
    return _markdown(headers, rows)


def shape_totals(shape: pl.DataFrame) -> dict[str, str]:
    """Photos checked for the shape check, the 2:1 candidates among them, and those flagged."""
    return {
        **_flag_totals("shape", shape, in_band(pl.col("score"))),
        "shape_candidates": f"{int(shape['candidate'].sum()):,}",
    }


def shape_table(shape: pl.DataFrame) -> str:
    """Per platform: photos checked, 2:1 candidates, and flagged photos with their share."""
    return _flag_table(shape, in_band(pl.col("score")), "flagged", candidates=True)


def landscape_score_table(scores: pl.DataFrame, thresholds: dict[str, tuple[float, ...]]) -> str:
    """Per platform: scored photos, its thresholds, and the photos at or above each one."""
    headers = ["platform", "scored photos", "thresholds", *(f"at or above the {r}" for r in LANDSCAPE_RANKS)]
    rows = []
    for source, values in thresholds.items():
        mine = scores.filter(pl.col("platform") == source)[SCORE]
        kept = [f"{int((mine >= t).sum()):,}" for t in values]
        rows.append([source, f"{len(mine):,}", " / ".join(f"{t:.3g}" for t in values), *kept])
    return _markdown(headers, rows)


def caption_stats(index: pl.DataFrame, captioned: set[str]) -> dict[str, str]:
    """The stored photos whose shard has its caption file (`captions/<shard>`), in all and per platform."""
    stored = index.filter(pl.col("status") == "ok").with_columns(
        captioned=pl.col("shard").is_in(sorted(captioned))
    )
    per = (
        stored.group_by("platform")
        .agg(stored=pl.len(), captioned=pl.col("captioned").sum())
        .sort("stored", descending=True)
    )
    rows = [
        [r["platform"], f"{r['stored']:,}", f"{r['captioned']:,}", f"{r['captioned'] / r['stored']:.1%}"]
        for r in per.iter_rows(named=True)
    ]
    return {
        "captioned_photos": f"{int(stored['captioned'].sum()):,}",
        "captioned_shards": f"{len(captioned):,}",
        "caption_table": _markdown(["platform", "stored photos", "captioned", "share"], rows),
    }


def caption_lengths(captions: pl.LazyFrame) -> pl.LazyFrame:
    """Per caption: characters, words (separated by spaces), sentences, tokens, and whether it was cut."""
    text = pl.col("caption")
    return captions.select(
        "platform",
        chars=text.str.len_chars(),
        words=text.str.count_matches(r"\S+"),
        sentences=text.str.count_matches(SENTENCE_END),
        tokens=pl.col("n_new_tokens"),
        cut=pl.col("finish_reason") == "length",
    )


def _number(value: Any, digits: int) -> str:
    """`value` with `digits` decimals and thousands separators, or n/a when there is none."""
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _length_row(name: str, lengths: pl.DataFrame) -> list[str]:
    """One row of the caption length table."""
    return [
        name,
        f"{lengths.height:,}",
        _number(lengths["words"].mean(), 1),
        _number(lengths["words"].median(), 0),
        _number(lengths["chars"].mean(), 1),
        _number(lengths["sentences"].mean(), 1),
        _number(lengths["tokens"].mean(), 0),
        f"{int(lengths['cut'].sum()):,}",
    ]


def caption_text_stats(lengths: pl.DataFrame) -> dict[str, str]:
    """Totals and averages of the caption lengths, with a table per platform and a row for all."""
    words = lengths["words"]
    rows = [
        _length_row(source, lengths.filter(pl.col("platform") == source))
        for source in sorted(set(lengths["platform"]))
    ]
    rows.append(_length_row("**all**", lengths))
    headers = [
        "platform",
        "captions",
        "words, mean",
        "words, median",
        "characters, mean",
        "sentences, mean",
        "tokens, mean",
        "cut at the budget",
    ]
    return {
        "caption_count": f"{lengths.height:,}",
        "caption_words_total": f"{int(words.sum()):,}",
        "caption_chars_total": f"{int(lengths['chars'].sum()):,}",
        "caption_words_mean": _number(words.mean(), 1),
        "caption_sentences_mean": _number(lengths["sentences"].mean(), 1),
        "caption_words_range": "n/a" if words.is_empty() else f"{words.min():,} to {words.max():,}",
        "caption_length_table": _markdown(headers, rows),
    }


def render(
    index: pl.DataFrame,
    template: str,
    generated: date,
    shape: pl.DataFrame = NO_SHAPE,
    scores: pl.DataFrame = NO_SCORES,
    thresholds: dict[str, tuple[float, ...]] | None = None,
    captioned: set[str] | frozenset[str] = frozenset(),
    lengths: pl.DataFrame = NO_LENGTHS,
    lfm_lengths: pl.DataFrame = NO_LENGTHS,
) -> str:
    """The card: template text with every statistic filled from the index, the shape flags, the scores, the
    captioned shards and the caption lengths."""
    counts = totals(index)
    share = counts["stored"] / counts["photos"] if counts["photos"] else 0.0
    embedded = int((index["embedded"] & (index["status"] == "ok")).sum())
    return template.format(
        generated=generated.isoformat(),
        index_rows=f"{index.height:,}",
        stored=f"{counts['stored']:,}",
        photos=f"{counts['photos']:,}",
        share=f"{share:.1%}",
        embedded=f"{embedded:,}",
        platform_table=platform_table(index),
        status_table=status_table(index),
        license_table=license_table(index),
        **landscape_stats(index),
        **shape_totals(shape),
        shape_table=shape_table(shape),
        landscape_scored=f"{scores.height:,}",
        landscape_score_table=landscape_score_table(scores, thresholds or {}),
        **caption_stats(index, set(captioned)),
        **caption_text_stats(lengths),
        **{f"lfm_{key}": value for key, value in caption_text_stats(lfm_lengths).items()},
    )


def _read_or(path: Path, empty: pl.DataFrame) -> pl.DataFrame:
    """The Parquet file at `path`, or `empty` when the file is not there yet."""
    return pl.read_parquet(path) if path.exists() else empty


def _read_scores(folder: Path) -> pl.DataFrame:
    """The landscape scores of every source under `folder` (scores/<source>/*.parquet), or none."""
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        return NO_SCORES
    return pl.read_parquet(files, columns=["platform", "photo_id", SCORE])


def _read_lengths(folder: Path) -> pl.DataFrame:
    """The lengths of every caption under `folder` (captions/<model>/<source>/*.parquet), or none."""
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        return NO_LENGTHS
    return caption_lengths(pl.scan_parquet(files).select(CAPTION_COLUMNS)).collect(engine="streaming")


def write_card(
    index_folder: Path, card_dir: Path, captioned: set[str] | frozenset[str] = frozenset()
) -> Path:
    """Write dataset/README.md from the index parts in `index_folder`, the shape flags and scores beside it,
    and the captioned shards (`<source>/<shard>`)."""
    parts = sorted(index_folder.glob("part-*.parquet"))
    columns = ["platform", "photo_id", "status", "bytes", "license", "embedded", "shard"]
    index = pl.read_parquet(parts, columns=columns)
    shape = _read_or(index_folder.parent / "shape360" / "flags.parquet", NO_SHAPE)
    scores = _read_scores(index_folder.parent / "scores")
    thresholds_file = card_dir / "landscape_thresholds.json"
    thresholds = load_thresholds(thresholds_file) if thresholds_file.exists() else {}
    template = (card_dir / "TEMPLATE.md").read_text(encoding="utf-8")
    target = card_dir / "README.md"
    lengths = _read_lengths(index_folder.parent / "captions" / layout.GEMMA)
    lfm_lengths = _read_lengths(index_folder.parent / "captions" / layout.LFM)
    text = render(index, template, date.today(), shape, scores, thresholds, captioned, lengths, lfm_lengths)
    target.write_text(text, encoding="utf-8")
    return target


def pull_inputs(api: HubApi, fs: HubFs, work: Path) -> None:  # pragma: no cover
    """Copy the flags of the Hub into `work`, where write_card reads them (few files, one at a time)."""
    copies = {path: work / Path(path).stem / "flags.parquet" for path in hub.list_files(api, "flags/")}
    for repo_path, local in copies.items():
        local.parent.mkdir(parents=True, exist_ok=True)
        with fs.open(f"datasets/{hub.REPO}/{repo_path}", "rb") as source, local.open("wb") as target:
            shutil.copyfileobj(source, target)


def pull_parquet(work: Path, token: str | None) -> None:  # pragma: no cover
    """Copy the index, the scores and the captions of the Hub into `work`, many files at a time."""
    snapshot_download(
        hub.REPO,
        repo_type="dataset",
        allow_patterns=[
            "index/*.parquet",
            "scores/*/*.parquet",
            f"captions/{layout.GEMMA}/*/*.parquet",
            f"captions/{layout.LFM}/*/*.parquet",
        ],
        local_dir=work,
        token=token,
        max_workers=16,
    )


def main() -> None:  # pragma: no cover
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    pull_inputs(api, fs, work_root())
    pull_parquet(work_root(), token)
    prefix = f"captions/{layout.GEMMA}/"
    captioned = {path.removeprefix(prefix) for path in hub.list_files(api, prefix)}
    card = write_card(work_root() / "index", CARD_DIR, captioned)
    hub.commit(api, [(card, "README.md")], [], "Update the dataset card")


if __name__ == "__main__":
    main()
