"""Progress of the captions, for a person watching: the dispatcher writes ~/georeset-work/status.json every
cycle, and `python3 status.py FILE` prints it as a short report. Standard library only, so the Nancy frontend
runs it with its own python3 (see "Following progress" in README.md).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from recovery.g5k.plan import SiteView

PARIS = ZoneInfo("Europe/Paris")
WINDOW = timedelta(hours=1)
BAR = 30


def record(history: list[tuple[datetime, int]], now: datetime, done: int) -> list[tuple[datetime, int]]:
    """The samples of (time, shards done) of the last WINDOW, with this one."""
    return [(t, n) for t, n in history if now - t <= WINDOW] + [(now, done)]


def _rate(history: Sequence[tuple[datetime, int]], now: datetime, done: int) -> float | None:
    if not history:
        return None
    since, before = history[0]
    hours = (now - since).total_seconds() / 3600
    return (done - before) / hours if hours > 0 else None


def summary(
    items: Sequence[str],
    finished: set[str],
    views: Mapping[str, SiteView],
    now: datetime,
    *,
    history: Sequence[tuple[datetime, int]],
) -> dict[str, Any]:
    """What the report shows: shards done (on the Hub or in an outbox) per source, workers per cluster as
    [running, waiting], sites that did not answer, the rate over the last hour and the time it would end."""
    done_items = set(finished) | {item for view in views.values() for item in view.outbox()}
    total, done = Counter(), Counter()
    for item in items:
        source = item.split("/")[0]
        total[source] += 1
        done[source] += item in done_items
    workers: dict[str, list[int]] = {}
    for site, view in sorted(views.items()):
        for job in view.workers():
            counts = workers.setdefault(f"{site}/{job.cluster}", [0, 0])
            counts[job.waiting] += 1
    count = sum(done.values())
    rate = _rate(history, now, count)
    left = len(items) - count
    eta = now + timedelta(hours=left / rate) if rate else None
    return {
        "updated": _minute(now),
        "done": count,
        "total": len(items),
        "sources": {source: [done[source], total[source]] for source in sorted(total)},
        "workers": workers,
        "unreachable": sorted(site for site, view in views.items() if view.snapshot is None),
        "rate_per_hour": rate,
        "eta": _minute(eta) if eta else None,
    }


def _minute(moment: datetime) -> str:
    """Paris time to the minute, as 2026-11-17T12:30."""
    return moment.astimezone(PARIS).strftime("%Y-%m-%dT%H:%M")


def _bar(done: int, total: int) -> str:
    share = done / total if total else 0.0
    filled = round(share * BAR)
    return f"[{'#' * filled}{'.' * (BAR - filled)}] {100 * share:5.1f}%"


def render(data: Mapping[str, Any], *, now: datetime) -> str:
    updated = datetime.fromisoformat(data["updated"]).replace(tzinfo=PARIS)
    minutes = int((now - updated).total_seconds() // 60)
    share = 100 * data["done"] / data["total"] if data["total"] else 0.0
    lines = [
        f"GeoReSeT captions   (updated {minutes} min ago, {data['updated'].replace('T', ' ')} Paris)",
        "",
        f"{data['done']} / {data['total']} shards ({share:.1f}%)",
    ]
    lines += [
        f"  {source:<15}{_bar(*counts)}  {counts[0]}/{counts[1]}"
        for source, counts in data["sources"].items()
    ]
    running = sum(counts[0] for counts in data["workers"].values())
    waiting = sum(counts[1] for counts in data["workers"].values())
    lines += ["", f"GPUs running {running}, waiting {waiting}"]
    lines += [
        f"  {cluster:<22}{counts[0]:>3} running {counts[1]:>3} waiting"
        for cluster, counts in data["workers"].items()
    ]
    rate = data["rate_per_hour"]
    if rate is None:
        lines += ["", "speed: measuring..."]
    else:
        eta = (data["eta"] or "-").replace("T", " ")
        lines += ["", f"speed: {rate:.0f} shards/hour   done around {eta} (Paris)"]
    if data["unreachable"]:
        lines.append(f"unreachable: {', '.join(data['unreachable'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]).expanduser()
    if not path.exists():
        print(f"no status yet: {path} (the dispatcher writes it after its first cycle)")
        return
    print(render(json.loads(path.read_text()), now=datetime.now(PARIS)))


if __name__ == "__main__":
    main()
