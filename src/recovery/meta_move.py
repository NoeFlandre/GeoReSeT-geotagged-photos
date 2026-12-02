"""Move the folders that are not data under meta/: audits/, card_cache/ and the shape360 flags.

Each file is downloaded, uploaded under its new path and its old path deleted, in one commit,
so no reader sees a file twice. card_cache/ moves with its content, so the card keeps its cache.

Run once:  python -m recovery meta-move            (a dry run; prints the plan)
           python -m recovery meta-move --commit   (uploads and deletes on the Hub)
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence

from recovery import hub
from recovery.config import work_root

MOVES: tuple[tuple[str, str], ...] = (
    ("audits/", "meta/audits/"),
    ("card_cache/", "meta/card_cache/"),
    ("flags/shape360.parquet", "meta/shape360_flags.parquet"),
)


def target(path: str) -> str | None:
    """The new path of a file that moves, or None when the file stays where it is."""
    for old, new in MOVES:
        if old.endswith("/") and path.startswith(old):
            return new + path[len(old) :]
        if path == old:
            return new
    return None


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    args = list(argv or [])
    api, fs = hub.connect()
    moves = []
    for old, _ in MOVES:
        moves += [(p, target(p)) for p in hub.list_paths(api, old) if target(p)]
    for old, new in moves:
        print(f"{old} -> {new}")
    print(f"{len(moves)} files move")
    if "--commit" not in args:
        return
    work = work_root() / "meta_move"
    if work.exists():
        shutil.rmtree(work)
    adds, deletes = [], []
    for old, new in moves:
        local = work / new
        local.parent.mkdir(parents=True, exist_ok=True)
        with fs.open(f"datasets/{hub.REPO}/{old}", "rb") as source, local.open("wb") as target_file:
            shutil.copyfileobj(source, target_file)
        adds.append((local, new))
        deletes.append(old)
    hub.commit(api, adds, deletes, "Move the folders that are not data under meta/")
    shutil.rmtree(work)
    print("committed", len(moves), "files")


if __name__ == "__main__":
    main()
