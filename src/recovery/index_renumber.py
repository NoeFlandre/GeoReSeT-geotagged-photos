"""Renumber the index parts so index/ holds part-00000 to part-00535, with no gap.

The platform parts (below 1000) keep their numbers. The iNaturalist parts, numbered from 1000 until now,
move to the number after the last platform part, in their order. The whole change is one commit: the old
names go and the new ones come together, so no reader sees both.

Run once:  python -m recovery index-renumber            (a dry run; prints the plan)
           python -m recovery index-renumber --commit   (uploads and deletes on the Hub)
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

from recovery import hub, shards
from recovery.config import work_root
from recovery.index import INDEX_PREFIX
from recovery.schema import part_name

OLD_FIRST = 1000  # where the iNaturalist parts were numbered from


def plan(numbers: Sequence[int]) -> list[tuple[int, int]]:
    """(old number, new number) of every part whose number changes, in order."""
    platform = sorted(n for n in numbers if n < OLD_FIRST)
    inat = sorted(n for n in numbers if n >= OLD_FIRST)
    return [(old, len(platform) + position) for position, old in enumerate(inat)]


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    args = list(argv or [])
    api, fs = hub.connect()
    paths = hub.list_files(api, INDEX_PREFIX)
    numbers = [shards.number(Path(p).name) for p in paths]
    moves = plan(numbers)
    for old, new in moves[:3] + moves[-3:]:
        print(f"part-{old:05d} -> part-{new:05d}")
    print(f"{len(moves)} parts change; {len(paths)} parts in all")
    if "--commit" not in args:
        return
    work = work_root() / "index_renumber"
    if work.exists():
        shutil.rmtree(work)
    adds, deletes = [], []
    for old, new in moves:
        old_path = f"{INDEX_PREFIX.rsplit('/', 1)[0]}/{part_name(old)}"
        new_path = f"{INDEX_PREFIX.rsplit('/', 1)[0]}/{part_name(new)}"
        local = work / part_name(new)
        local.parent.mkdir(parents=True, exist_ok=True)
        with fs.open(f"datasets/{hub.REPO}/{old_path}", "rb") as source, local.open("wb") as target:
            shutil.copyfileobj(source, target)
        adds.append((local, new_path))
        deletes.append(old_path)
    hub.commit(
        api, adds, deletes, f"Renumber the iNaturalist index parts: part-00000 to part-{len(numbers) - 1:05d}"
    )
    shutil.rmtree(work)
    print("committed", len(moves), "parts")


if __name__ == "__main__":
    main()
