"""The caption work of one Grid'5000 site, kept as files in the site's home.

Standard library only, so the frontends run it with their own python3: `python3 worksite.py ROOT COMMAND`,
JSON on stdin and stdout.

An item is `<source>/<shard name>`, a photo shard of the dataset. Under ROOT:

  queue/<item>               waiting for a worker of this site
  claimed/<job>/<item>       taken by the worker of OAR job <job> (one atomic rename from the queue)
  outbox/<item>              its caption file, ready for the Hub (written aside, then renamed)
  stats/<job>                how many shards the worker of <job> finished
  READY                      fingerprint of the prepared caption environment of the site

The dispatcher fills the queue, gives the shards of ended jobs back to it, and empties the outbox once the
captions are on the Hub. A shard is claimed by one worker at a time: a rename succeeds once.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

CLAIM_WINDOW = 32  # a worker picks at random among this many queued shards, so workers rarely collide


def check(item: str) -> str:
    """The item itself, if it is `<source>/<name>` with plain names; ValueError otherwise."""
    parts = item.split("/")
    if len(parts) != 2 or any(not p or p.startswith(".") for p in parts):
        raise ValueError(f"bad item {item!r}")
    return item


def _dirs(folder: Path) -> list[Path]:
    """The sub-folders of `folder`, sorted; none when it does not exist."""
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


def _items(folder: Path) -> list[str]:
    """The items under `folder` (`<source>/<name>` files), sorted, without hidden files."""
    return sorted(
        f"{source.name}/{f.name}"
        for source in _dirs(folder)
        for f in source.iterdir()
        if not f.name.startswith(".")
    )


def _count(path: Path) -> int:
    text = path.read_text().strip()
    return int(text) if text.isdigit() else 0


class WorkSite:
    """The work queue of one site: queued, claimed and finished items, in folders under `root`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _queued(self, item: str) -> Path:
        return self.root / "queue" / check(item)

    def _claim_path(self, job: str, item: str) -> Path:
        return self.root / "claimed" / job / check(item)

    def outbox_file(self, item: str) -> Path:
        """The outbox path of an item."""
        return self.root / "outbox" / check(item)

    def enqueue(self, items: Iterable[str]) -> None:
        """Add items to the queue."""
        for item in items:
            path = self._queued(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def dequeue(self, items: Iterable[str]) -> list[str]:
        """Take shards out of the queue; returns those that were in it."""
        removed = []
        for item in items:
            try:
                self._queued(item).unlink()
            except FileNotFoundError:
                continue
            removed.append(item)
        return removed

    def _oldest(self) -> list[str]:
        """The CLAIM_WINDOW shards queued first (the dispatcher queues them in the order they should run)."""
        queue = self.root / "queue"
        dated = sorted((self._queued(item).stat().st_mtime_ns, item) for item in _items(queue))
        return [item for _, item in dated[:CLAIM_WINDOW]]

    def claim(self, job: str, rng: random.Random | None = None) -> str | None:
        """One queued shard for the worker of `job`, or None when the queue is empty."""
        candidates = self._oldest()
        (rng or random.Random()).shuffle(candidates)  # noqa: S311 (spreads workers, no secret)
        for item in candidates:
            target = self._claim_path(job, item)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(self._queued(item), target)
            except FileNotFoundError:
                continue
            return item
        return None

    def release(self, job: str, item: str) -> None:
        """Give a claimed shard back to the queue."""
        self._queued(item).parent.mkdir(parents=True, exist_ok=True)
        os.rename(self._claim_path(job, item), self._queued(item))

    def complete(self, job: str, item: str, write: Callable[[Path], None]) -> None:
        """Write the caption file of a claimed shard with `write(path)`, then drop the claim.

        The file appears in the outbox whole or not at all: it is written under a hidden name, then renamed.
        """
        final = self.outbox_file(item)
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(f".{final.name}.{job}.part")
        try:
            write(part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        os.replace(part, final)
        self._claim_path(job, item).unlink(missing_ok=True)
        stats = self.root / "stats" / job
        stats.parent.mkdir(parents=True, exist_ok=True)
        done = _count(stats) if stats.exists() else 0
        stats.write_text(str(done + 1))

    def _give_back(self, job: str) -> list[str]:
        """Queue again the shards claimed by `job`, except those whose caption is in the outbox."""
        requeued = []
        for item in _items(self.root / "claimed" / job):
            if self.outbox_file(item).exists():
                self._claim_path(job, item).unlink()
            else:
                self.release(job, item)
                requeued.append(item)
        _remove_tree(self.root / "claimed" / job)
        return requeued

    def reclaim(self, live: set[str]) -> list[str]:
        """Give the shards claimed by jobs not in `live` back to the queue; returns them."""
        requeued = []
        for job in _dirs(self.root / "claimed"):
            if job.name not in live:
                requeued += self._give_back(job.name)
        return requeued

    def remove_outbox(self, items: Iterable[str]) -> None:
        """Remove items from the outbox."""
        for item in items:
            self.outbox_file(item).unlink(missing_ok=True)

    def _claims(self) -> dict[str, list[str]]:
        return {job.name: items for job in _dirs(self.root / "claimed") if (items := _items(job))}

    def _stats(self) -> dict[str, int]:
        stats = self.root / "stats"
        return {f.name: _count(f) for f in sorted(stats.iterdir())} if stats.is_dir() else {}

    def _ready(self) -> str | None:
        ready = self.root / "READY"
        return ready.read_text().strip() if ready.exists() else None

    def snapshot(self) -> dict[str, Any]:
        """The queue, the claims, the outbox and the worker statistics, as JSON-ready data."""
        return {
            "queue": _items(self.root / "queue"),
            "claimed": self._claims(),
            "outbox": _items(self.root / "outbox"),
            "stats": self._stats(),
            "ready": self._ready(),
        }


def _remove_tree(folder: Path) -> None:
    """Remove a folder of empty folders (a job's claim folder once its shards are gone)."""
    for sub in sorted(folder.rglob("*"), reverse=True):
        sub.rmdir()
    folder.rmdir()


def main(argv: Sequence[str] | None = None) -> None:
    """Command line on a site: `worksite.py <root> <command>`, with a JSON payload on stdin."""
    args = list(sys.argv[1:] if argv is None else argv)
    site, command = WorkSite(Path(args[0])), args[1]
    commands: dict[str, Callable[[], object]] = {
        "snapshot": site.snapshot,
        "enqueue": lambda: site.enqueue(json.load(sys.stdin)),
        "dequeue": lambda: site.dequeue(json.load(sys.stdin)),
        "reclaim": lambda: site.reclaim(set(json.load(sys.stdin))),
        "remove-outbox": lambda: site.remove_outbox(json.load(sys.stdin)),
    }
    if command not in commands:
        raise SystemExit(f"unknown command {command!r}: {', '.join(commands)}")
    result = commands[command]()
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
