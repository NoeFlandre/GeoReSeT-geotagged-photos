"""Dataset card: prose from TEMPLATE.md, statistics computed from the photo index.

Run:  HF_TOKEN=... python -m georeset_photos card [--no-upload]   (writes dataset/README.md, then uploads it)

The inputs are read straight from the Hub, many files at once and only the columns the card uses, with no
copy of the dataset kept on disk. The same readers work on local files (write_card), which the tests use.
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from georeset_photos import hub, layout, packs
from georeset_photos.config import hf_token, work_root
from georeset_photos.hub import HubApi, HubFs
from georeset_photos.landscape_score import SCORE, load_thresholds
from georeset_photos.schema import LANDSCAPE, SHAPE_FLAGS_DIR
from georeset_photos.shape import in_band

CARD_DIR = Path("dataset")
HERO = "assets/pipeline.png"  # drawn by tools/hero, uploaded with the card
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
INDEX_COLUMNS = ["platform", "status", "bytes", "license", "embedded", "shard"]
SCORE_COLUMNS = ["platform", SCORE]
CARD_WORKERS = 32  # each Hub read mostly waits for the network, so many run at once
# parse(bytes) of each file, in the order of the paths: the Hub's (hub.parse_each) or the local files'.
Each = Callable[[list[str], Callable[[bytes], Any]], list[Any]]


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
    """The landscape subset: its photos, stored, refused by the host (404), and embedded.

    Its photos are the rows with an attempt, not the photos left out.
    """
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
    """The card: the template with every statistic filled in.

    The statistics come from the index, the shape flags, the scores, the captioned shards and the caption
    lengths.
    """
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


def _local_each(paths: list[str], parse: Callable[[bytes], Any]) -> list[Any]:
    """`parse` of each local file, in the order of `paths`."""
    return [parse(Path(path).read_bytes()) for path in paths]


def read_index(each: Each, paths: list[str]) -> pl.DataFrame:
    """The index parts, with the columns of INDEX_COLUMNS."""
    frames = each(paths, lambda data: pl.read_parquet(io.BytesIO(data), columns=INDEX_COLUMNS))
    return pl.concat(frames, rechunk=False)


def read_shape(each: Each, paths: list[str]) -> pl.DataFrame:
    """The shape flags of the paths, or none when there is no path."""
    if not paths:
        return NO_SHAPE
    return pl.concat(each(paths, lambda data: pl.read_parquet(io.BytesIO(data))), rechunk=False)


def read_scores(each: Each, paths: list[str]) -> pl.DataFrame:
    """The landscape scores of the paths (scores/<source>/*.parquet), with SCORE_COLUMNS, or none."""
    if not paths:
        return NO_SCORES
    frames = each(paths, lambda data: pl.read_parquet(io.BytesIO(data), columns=SCORE_COLUMNS))
    return pl.concat(frames, rechunk=False)


def read_lengths(each: Each, paths: list[str]) -> pl.DataFrame:
    """The lengths of the captions of the paths, measured file by file.

    The paths are captions/<model>/<source>/*.parquet; none when there is no path.
    """
    if not paths:
        return NO_LENGTHS
    return pl.concat(each(paths, _measure_bytes), rechunk=False)


def _measure_bytes(data: bytes) -> pl.DataFrame:
    """The lengths of the captions in the bytes of one caption file."""
    captions = pl.read_parquet(io.BytesIO(data), columns=CAPTION_COLUMNS)
    return caption_lengths(captions.lazy()).collect()


CACHE_FOLDER = "meta/card_cache"  # caption lengths and scores, one folder each
SCORE_ROWS = pl.DataFrame(schema={"platform": pl.String, SCORE: pl.Float64})


def _score_bytes(data: bytes) -> pl.DataFrame:
    """The platform and the landscape score of the photos in the bytes of one score file."""
    return pl.read_parquet(io.BytesIO(data), columns=SCORE_COLUMNS)


def _source(shard: str) -> str:
    """The source of a shard: captions/<model>/<source>/<shard>.parquet, scores/<source>/<shard>.parquet."""
    return shard.split("/")[-2]


def _keyed(rows: pl.DataFrame) -> pl.DataFrame:
    """No rows, with the columns of `rows` and the two keys of a cached row: its shard path and blob id."""
    return pl.DataFrame(schema={**rows.schema, "shard": pl.String, "blob": pl.String})


def _measure_shards(
    each: Each, parse: Callable[[bytes], Any], paths: list[str], blobs: dict[str, str], keyed: pl.DataFrame
) -> pl.DataFrame:
    """The rows of `parse` for each shard in `paths`, with the shard path and its blob id."""
    if not paths:
        return keyed
    frames = each(paths, parse)
    return pl.concat(
        [
            frame.with_columns(shard=pl.lit(path), blob=pl.lit(blobs[path]))
            for path, frame in zip(paths, frames, strict=True)
        ],
        rechunk=False,
    )


def _with_measured(kept: pl.DataFrame, measured: pl.DataFrame, keyed: pl.DataFrame) -> pl.DataFrame:
    """The cached rows that still match, with the rows measured for the others (empty when both are)."""
    parts = [frame for frame in (kept, measured) if frame.height]
    return pl.concat(parts, rechunk=False) if parts else keyed


def _refresh_source(
    fs: HubFs,
    target_dir: str,
    cached_files: set[str],
    keyed: pl.DataFrame,
    mine: dict[str, str],
    each: Each,
    parse: Callable[[bytes], Any],
) -> tuple[pl.DataFrame, bool]:
    """The cache of one source made current for its shards (path -> blob id).

    Returns the table and whether it changed: a shard is measured again only when its blob id is not in
    the cache.
    """
    cached = _read_cache(fs, target_dir, cached_files, keyed)
    current = pl.DataFrame(
        {"shard": list(mine), "blob": list(mine.values())}, schema=keyed.select("shard", "blob").schema
    )
    kept = cached.join(current, on=["shard", "blob"], how="semi")
    kept_shards = set(kept["shard"].to_list())
    measured_paths = [path for path in sorted(mine) if path not in kept_shards]
    measured = _measure_shards(each, parse, measured_paths, mine, keyed)
    changed = bool(measured_paths) or kept.height != cached.height
    return _with_measured(kept, measured, keyed), changed


def _read_cache(fs: HubFs, target_dir: str, cached_files: set[str], keyed: pl.DataFrame) -> pl.DataFrame:
    """The rows of one source's cache folder: its parts read and joined, or no rows when there are none."""
    parts = sorted(path for path in cached_files if path.startswith(f"{target_dir}/"))
    if not parts:
        return keyed
    return pl.concat([pl.DataFrame(table) for table in hub.read_each(fs, parts)], rechunk=False)


def _by_source(shards: dict[str, str]) -> dict[str, dict[str, str]]:
    """The shards (path -> blob id) grouped by source, sources in order."""
    grouped: dict[str, dict[str, str]] = {}
    for path in sorted(shards):
        grouped.setdefault(_source(path), {})[path] = shards[path]
    return grouped


def _stage_cache(
    work: Path,
    target_dir: str,
    table: pl.DataFrame,
    commits: list[tuple[Path, str]],
    deletes: list[str],
    cached_files: set[str],
) -> None:
    """Write a changed cache as parts under `target_dir` and queue them.

    Parts left over from a longer cache are queued for deletion.
    """
    parts = hub.table_parts(table.to_arrow(), target_dir, work)
    kept = {repo for _, repo in parts}
    deletes += [path for path in cached_files if path.startswith(f"{target_dir}/") and path not in kept]
    commits.extend(parts)


def cached_shards(
    api: HubApi,
    fs: HubFs,
    root: str,
    shards: dict[str, str],
    each: Each,
    parse: Callable[[bytes], Any],
    rows: pl.DataFrame,
    work: Path,
    commits: list[tuple[Path, str]],
    deletes: list[str],
) -> pl.DataFrame:
    """The rows of `parse` for the shards (path -> blob id), with a cache on the Hub.

    The cache has one folder per source, `root`/<source>/, of parts holding a row per cached row with its
    shard and blob id.

    A shard is parsed only when the cache holds no rows for its blob id: a blob id changes with the content of
    its file, so a cached row is never stale. Each cache that changes is written under `work` and appended to
    `commits` as (local file, Hub path). Returns the rows of every shard, without the keys.
    """
    keyed = _keyed(rows)
    cached_files = set(hub.list_files(api, f"{root}/"))
    frames = []
    for source, mine in _by_source(shards).items():
        target_dir = f"{root}/{source}"
        table, changed = _refresh_source(fs, target_dir, cached_files, keyed, mine, each, parse)
        if changed:
            _stage_cache(work, target_dir, table, commits, deletes, cached_files)
        frames.append(table.drop("shard", "blob"))
    return pl.concat(frames, rechunk=False) if frames else rows


def cached_lengths(
    api: HubApi,
    fs: HubFs,
    model: str,
    shards: dict[str, str],
    each: Each,
    work: Path,
    commits: list[tuple[Path, str]],
    deletes: list[str],
) -> pl.DataFrame:
    """The caption lengths of the shards of one caption model (path -> blob id), cached; see cached_shards."""
    root = f"{CACHE_FOLDER}/caption_lengths/{model}"
    return cached_shards(api, fs, root, shards, each, _measure_bytes, NO_LENGTHS, work, commits, deletes)


def cached_scores(
    api: HubApi,
    fs: HubFs,
    shards: dict[str, str],
    each: Each,
    work: Path,
    commits: list[tuple[Path, str]],
    deletes: list[str],
) -> pl.DataFrame:
    """The landscape scores of the score shards (path -> blob id), cached; see cached_shards."""
    return cached_shards(
        api, fs, f"{CACHE_FOLDER}/scores", shards, each, _score_bytes, SCORE_ROWS, work, commits, deletes
    )


def _write(
    card_dir: Path,
    index: pl.DataFrame,
    shape: pl.DataFrame,
    scores: pl.DataFrame,
    captioned: set[str] | frozenset[str],
    lengths: pl.DataFrame,
    lfm_lengths: pl.DataFrame,
) -> Path:
    """Write dataset/README.md in `card_dir`: the template filled from the inputs read above."""
    thresholds_file = card_dir / "landscape_thresholds.json"
    thresholds = load_thresholds(thresholds_file) if thresholds_file.exists() else {}
    template = (card_dir / "TEMPLATE.md").read_text(encoding="utf-8")
    text = render(index, template, date.today(), shape, scores, thresholds, captioned, lengths, lfm_lengths)
    target = card_dir / "README.md"
    target.write_text(text, encoding="utf-8")
    return target


def _paths(folder: Path, pattern: str) -> list[str]:
    """The local files of `folder` that match `pattern`, sorted, as strings."""
    return [str(path) for path in sorted(folder.glob(pattern))]


def write_card(
    index_folder: Path, card_dir: Path, captioned: set[str] | frozenset[str] = frozenset()
) -> Path:
    """Write dataset/README.md from local files laid out as on the Hub.

    The index parts are in `index_folder`, and the shape flags, scores and captions beside it (in the
    parent folder). `captioned` lists the captioned shards (`<source>/<shard>`).
    """
    work = index_folder.parent
    return _write(
        card_dir,
        read_index(_local_each, _paths(index_folder, "part-*.parquet")),
        read_shape(_local_each, _paths(work / "shape360", "flags.parquet")),
        read_scores(_local_each, _paths(work / "scores", "*/*.parquet")),
        captioned,
        read_lengths(_local_each, _paths(work / "captions" / layout.GEMMA, "*/*.parquet")),
        read_lengths(_local_each, _paths(work / "captions" / layout.LFM, "*/*.parquet")),
    )


def _at_depth_blobs(blobs: dict[str, str], slashes: int) -> dict[str, str]:
    """The entries of `blobs` whose path has `slashes` slashes."""
    return {path: blob for path, blob in blobs.items() if path.count("/") == slashes}


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Command line: write the dataset card and upload it, unless `--no-upload`."""
    parser = argparse.ArgumentParser(prog="python -m georeset_photos card", description=__doc__)
    parser.add_argument("--no-upload", action="store_true", help="write dataset/README.md only")
    args = parser.parse_args(argv)
    api, fs = hub.connect()
    token = hf_token()

    def each(paths: list[str], parse: Callable[[bytes], Any]) -> list[Any]:
        return hub.parse_each(fs, paths, parse, CARD_WORKERS, read=lambda path: hub.fetch_bytes(path, token))

    gemma = f"captions/{layout.GEMMA}/"
    gemma_blobs = hub.list_blobs(api, gemma)
    lfm_blobs = hub.list_blobs(api, f"captions/{layout.LFM}/")
    caches: list[tuple[Path, str]] = []
    deletes: list[str] = []
    work = work_root() / "card"
    gemma_lengths = cached_lengths(
        api, fs, layout.GEMMA, _at_depth_blobs(gemma_blobs, 3), each, work, caches, deletes
    )
    lfm_lengths = cached_lengths(
        api, fs, layout.LFM, _at_depth_blobs(lfm_blobs, 3), each, work, caches, deletes
    )
    scores = cached_scores(
        api, fs, _at_depth_blobs(hub.list_blobs(api, "scores/"), 2), each, work, caches, deletes
    )
    shape_files = hub.list_files(api, f"{SHAPE_FLAGS_DIR}/")
    card = _write(
        CARD_DIR,
        read_index(each, hub.list_files(api, "index/")),
        read_shape(each, shape_files),
        scores,
        {path.removeprefix(gemma) for path in packs.expand(gemma_blobs)},
        gemma_lengths,
        lfm_lengths,
    )
    if not args.no_upload:
        buffer = hub.CommitBuffer(api, "Cache the caption lengths of the card")
        for local, repo_path in caches:
            buffer.add(local, repo_path)
        buffer.flush()
        hub.commit(api, [], deletes, "Remove the stale parts of the card caches")
        hub.commit(api, [(card, "README.md"), (CARD_DIR / HERO, HERO)], [], "Update the dataset card")


if __name__ == "__main__":
    main()
