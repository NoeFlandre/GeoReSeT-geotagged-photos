"""Rename the iNaturalist platform from inat_landscape to inaturalist, in every file that names it.

The name is a value of the `platform` column (and of `origin`, and the folder of the `shard` paths of the
index), so a folder rename alone would leave the old name inside the files. Each file is read, its names are
replaced and it is written under its new folder; the old file is deleted once its copy is in the repo. The
embedding parts of the port (embeddings_port/inat_landscape) have no platform column: it is added.

The phases run as separate jobs, each over its own part of the files: `copy`, then `delete`, then `index`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from recovery import hub, layout, shards
from recovery.hub import HubApi, HubFs

OLD = "inat_landscape"
NEW = "inaturalist"
COMMIT_FILES = 1000
# The folders that hold iNaturalist files, each with its new folder.
MOVES: dict[str, str] = {
    f"data/{OLD}": f"data/{NEW}",
    f"captions/{layout.GEMMA}/{OLD}": f"captions/{layout.GEMMA}/{NEW}",
    f"captions/{layout.LFM}/{OLD}": f"captions/{layout.LFM}/{NEW}",
    f"caption_embeddings/{layout.GEMMA}/{OLD}": f"caption_embeddings/{layout.GEMMA}/{NEW}",
    f"caption_embeddings/{layout.LFM}/{OLD}": f"caption_embeddings/{layout.LFM}/{NEW}",
    f"embeddings/{OLD}": f"embeddings/{NEW}",
    f"embeddings_port/{OLD}": f"embeddings/{NEW}",
    f"scores/{OLD}": f"scores/{NEW}",
    f"shape360/{OLD}": f"shape360/{NEW}",
}


def target(path: str) -> str | None:
    """The new repo path of an iNaturalist file, or None when the file is not in one of the folders."""
    for old, new in MOVES.items():
        if path.startswith(f"{old}/"):
            return new + path[len(old) :]
    return None


def _renamed_values(values: pa.ChunkedArray) -> pa.ChunkedArray:
    """The column with each exact old name replaced by the new one."""
    if pa.types.is_dictionary(values.type):
        values = values.cast(values.type.value_type)
    return pc.if_else(pc.equal(values, OLD), pa.scalar(NEW, values.type), values)


def renamed_table(table: pa.Table) -> pa.Table:
    """The table with the iNaturalist name replaced in `platform`, `origin` and the folder of `shard`.

    A table without a platform column is an embedding part of the port: the column is added first.
    """
    if "platform" not in table.column_names:
        table = table.add_column(0, "platform", pa.array([NEW] * table.num_rows, pa.string()))
    for name in ("platform", "origin"):
        if name in table.column_names:
            position = table.column_names.index(name)
            table = table.set_column(position, name, _renamed_values(table[name]))
    if "shard" in table.column_names:
        position = table.column_names.index("shard")
        table = table.set_column(
            position, "shard", pc.replace_substring(table["shard"], f"{OLD}/", f"{NEW}/")
        )
    return table


def copy_paths(
    api: HubApi,
    fs: HubFs,
    paths: Sequence[str],
    existing: set[str],
    work: Path,
    *,
    ends_at: float | None = None,
    commit_bytes: int = hub.COMMIT_BYTES,
) -> dict[str, int]:
    """Write the renamed copy of each file under its new path, unless that path is already in the repo.

    `existing` holds the repo paths already there. No new file starts once `ends_at` (a monotonic time) has
    passed. Returns how many files were copied, were already done, were missing, and how many were left.
    """
    counts = {"copied": 0, "done": 0, "missing": 0, "stopped": 0}
    buffer = hub.CommitBuffer(api, f"iNaturalist platform renamed to {NEW}: copy", limit=commit_bytes)
    for index, path in enumerate(paths):
        if not shards.budget_left(ends_at):
            counts["stopped"] = len(paths) - index
            break
        new = target(path)
        if new is None:
            raise ValueError(f"not an iNaturalist file: {path}")
        if new in existing:
            counts["done"] += 1
            continue
        try:
            table = hub.read_table(fs, path)
        except FileNotFoundError:
            counts["missing"] += 1
            continue
        folder, name = new.rsplit("/", 1)
        buffer.add(hub.stage(renamed_table(table), work, folder, name), new)
        counts["copied"] += 1
    buffer.flush()
    return counts


def delete_paths(api: HubApi, paths: Sequence[str], existing: set[str]) -> dict[str, int]:
    """Delete each old file whose renamed copy is in the repo. The others are kept."""
    deletes = [path for path in paths if target(path) in existing]
    kept = len(paths) - len(deletes)
    for start in range(0, len(deletes), COMMIT_FILES):
        hub.commit(
            api, [], deletes[start : start + COMMIT_FILES], f"iNaturalist platform renamed: delete {NEW}"
        )
    return {"deleted": len(deletes), "kept": kept}


def convert_in_place(
    api: HubApi,
    fs: HubFs,
    paths: Sequence[str],
    work: Path,
    *,
    ends_at: float | None = None,
    commit_bytes: int = hub.COMMIT_BYTES,
) -> dict[str, int]:
    """Rename the iNaturalist names inside files that stay where they are: the index parts and the flags.

    A file is rewritten only when it changes, so a run can be repeated. Returns the counts of rewritten,
    unchanged and missing files, and how many were left for a later run.
    """
    counts = {"rewritten": 0, "unchanged": 0, "missing": 0, "stopped": 0}
    buffer = hub.CommitBuffer(api, f"iNaturalist platform renamed to {NEW}: index", limit=commit_bytes)
    for index, path in enumerate(paths):
        if not shards.budget_left(ends_at):
            counts["stopped"] = len(paths) - index
            break
        try:
            table = hub.read_table(fs, path)
        except FileNotFoundError:
            counts["missing"] += 1
            continue
        renamed = renamed_table(table)
        if renamed.equals(table):
            counts["unchanged"] += 1
            continue
        folder, name = path.rsplit("/", 1)
        buffer.add(hub.stage(renamed, work, folder, name), path)
        counts["rewritten"] += 1
    buffer.flush()
    return counts


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    """Rename the iNaturalist platform in the dataset: `copy`, then `delete`, then `index`.

    Run as `python -m recovery rename-inat --phase copy --part K/N --budget-minutes M` for each part, then the
    `delete` and `index` phases once every copy is in the repo.
    """
    import argparse
    import os

    from huggingface_hub import HfApi, HfFileSystem

    from recovery.config import hf_token, work_root

    parser = argparse.ArgumentParser(prog="python -m recovery rename-inat", description=__doc__)
    parser.add_argument("--phase", required=True, choices=["copy", "delete", "index"])
    shards.add_options(parser)
    args = parser.parse_args(argv)
    token = hf_token()
    api, fs = HfApi(token=token), HfFileSystem(token=token)
    work = work_root() / "rename" / os.environ.get("OAR_JOB_ID", "local")
    ends_at = shards.deadline(args.budget_minutes * 60 if args.budget_minutes else None)
    if args.phase == "index":
        from recovery.index import INDEX_PREFIX

        paths = [*hub.list_files(api, INDEX_PREFIX), "flags/shape360.parquet"]
        print(convert_in_place(api, fs, paths, work, ends_at=ends_at), flush=True)
        return
    for old, new in MOVES.items():
        olds = [p for p in hub.list_files(api, f"{old}/") if shards.in_part(Path(p).name, args.part)]
        if args.phase == "copy":
            existing = set(hub.list_files(api, f"{new}/"))
            print(old, copy_paths(api, fs, olds, existing, work, ends_at=ends_at), flush=True)
        else:
            existing = set(hub.list_files(api, f"{new}/"))
            print(old, delete_paths(api, olds, existing), flush=True)
