"""Dataset card: prose from TEMPLATE.md, statistics computed from the photo index.

Run:  RECOVERY_ROOT=... HF_TOKEN=... python -m recovery card   (writes and uploads dataset/README.md)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi

from recovery import hub
from recovery.config import hf_token, work_root
from recovery.schema import LANDSCAPE
from recovery.shape import in_band

CARD_DIR = Path("dataset")
TOP_LICENSES = 8
NO_FLAGS = pl.DataFrame(schema={"platform": pl.String, "projection": pl.String})
NO_SHAPE = pl.DataFrame(schema={"platform": pl.String, "candidate": pl.Boolean, "score": pl.Float64})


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
    """The landscape subset: photos, stored, embedded, and how many are also in the iNaturalist source."""
    landscape = index.filter(pl.col("platform") == LANDSCAPE)
    inat = index.filter(pl.col("platform") == "inaturalist").select("photo_id")
    stored = landscape["status"] == "ok"
    return {
        "landscape_photos": f"{landscape.height:,}",
        "landscape_stored": f"{int(stored.sum()):,}",
        "landscape_embedded": f"{int((stored & landscape['embedded']).sum()):,}",
        "landscape_shared": f"{landscape.join(inat, on='photo_id', how='semi').height:,}",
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


def pano_totals(flags: pl.DataFrame) -> dict[str, str]:
    """Stored photos checked for a panorama tag, and how many carry one."""
    return _flag_totals("pano", flags, pl.col("projection").is_not_null())


def pano_table(flags: pl.DataFrame) -> str:
    """Per platform: stored photos checked, photos with a panorama tag, and their share."""
    return _flag_table(flags, pl.col("projection").is_not_null(), "panorama tag")


def shape_totals(shape: pl.DataFrame) -> dict[str, str]:
    """Photos checked for the shape check, the 2:1 candidates among them, and those flagged."""
    return {
        **_flag_totals("shape", shape, in_band(pl.col("score"))),
        "shape_candidates": f"{int(shape['candidate'].sum()):,}",
    }


def shape_table(shape: pl.DataFrame) -> str:
    """Per platform: photos checked, 2:1 candidates, and flagged photos with their share."""
    return _flag_table(shape, in_band(pl.col("score")), "flagged", candidates=True)


def render(
    index: pl.DataFrame,
    template: str,
    generated: date,
    flags: pl.DataFrame = NO_FLAGS,
    shape: pl.DataFrame = NO_SHAPE,
) -> str:
    """The card: template text with every statistic filled from the index and the flags."""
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
        **pano_totals(flags),
        pano_table=pano_table(flags),
        **shape_totals(shape),
        shape_table=shape_table(shape),
    )


def _read_or(path: Path, empty: pl.DataFrame) -> pl.DataFrame:
    """The Parquet file at `path`, or `empty` when the file is not there yet."""
    return pl.read_parquet(path) if path.exists() else empty


def write_card(index_folder: Path, card_dir: Path) -> Path:
    """Write dataset/README.md from the index parts in `index_folder` and the flags beside it (if any)."""
    parts = sorted(index_folder.glob("part-*.parquet"))
    index = pl.read_parquet(parts, columns=["platform", "photo_id", "status", "bytes", "license", "embedded"])
    flags = _read_or(index_folder.parent / "pano360" / "flags.parquet", NO_FLAGS)
    shape = _read_or(index_folder.parent / "shape360" / "flags.parquet", NO_SHAPE)
    template = (card_dir / "TEMPLATE.md").read_text(encoding="utf-8")
    target = card_dir / "README.md"
    target.write_text(render(index, template, date.today(), flags, shape), encoding="utf-8")
    return target


def main() -> None:
    token = hf_token()
    card = write_card(work_root() / "index", CARD_DIR)
    hub.commit(HfApi(token=token), [(card, "README.md")], [], "Update the dataset card")


if __name__ == "__main__":
    main()
