"""Progress of the captions, for a person watching.

The dispatcher writes ~/georeset-work/status.json every cycle, and `python3 status.py FILE` prints it as a
short report. Standard library only, so the Nancy frontend runs it with its own python3 (see "Following
progress" in README.md).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from georeset_photos.g5k.plan import SiteView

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


def _per_source(items: Sequence[str], done: set[str]) -> dict[str, list[int]]:
    """Per source: [shards done, shards in all]."""
    counts: dict[str, list[int]] = {}
    for item in items:
        pair = counts.setdefault(item.split("/")[0], [0, 0])
        pair[0] += item in done
        pair[1] += 1
    return dict(sorted(counts.items()))


def _per_cluster(views: Mapping[str, SiteView]) -> dict[str, list[int]]:
    """Per site/cluster: [workers running, workers waiting]."""
    counts: dict[str, list[int]] = {}
    for site, view in sorted(views.items()):
        for job in view.workers():
            counts.setdefault(f"{site}/{job.cluster}", [0, 0])[job.waiting] += 1
    return counts


def _unreachable(views: Mapping[str, SiteView]) -> list[str]:
    return sorted(site for site, view in views.items() if view.snapshot is None)


def _eta(now: datetime, left: int, rate: float | None) -> str | None:
    return _minute(now + timedelta(hours=left / rate)) if rate else None


def summary(
    items: Sequence[str],
    finished: set[str],
    views: Mapping[str, SiteView],
    now: datetime,
    *,
    history: Sequence[tuple[datetime, int]],
) -> dict[str, Any]:
    """What the report shows.

    Shards done (on the Hub or in an outbox) per source, workers per cluster as [running, waiting], sites
    that did not answer, the rate over the last hour and the time it would end.
    """
    sources = _per_source(items, set(finished) | {item for view in views.values() for item in view.outbox()})
    count = sum(pair[0] for pair in sources.values())
    rate = _rate(history, now, count)
    return {
        "updated": _minute(now),
        "done": count,
        "total": len(items),
        "sources": sources,
        "workers": _per_cluster(views),
        "unreachable": _unreachable(views),
        "rate_per_hour": rate,
        "eta": _eta(now, len(items) - count, rate),
    }


def _minute(moment: datetime) -> str:
    """Paris time to the minute, as 2026-11-17T12:30."""
    return moment.astimezone(PARIS).strftime("%Y-%m-%dT%H:%M")


def _bar(done: int, total: int) -> str:
    share = done / total if total else 0.0
    filled = round(share * BAR)
    return f"[{'#' * filled}{'.' * (BAR - filled)}] {100 * share:5.1f}%"


def _header(data: Mapping[str, Any], now: datetime) -> list[str]:
    updated = datetime.fromisoformat(data["updated"]).replace(tzinfo=PARIS)
    minutes = int((now - updated).total_seconds() // 60)
    share = 100 * data["done"] / data["total"] if data["total"] else 0.0
    return [
        f"GeoReSeT captions   (updated {minutes} min ago, {data['updated'].replace('T', ' ')} Paris)",
        "",
        f"{data['done']} / {data['total']} shards ({share:.1f}%)",
    ]


def _source_lines(sources: Mapping[str, list[int]]) -> list[str]:
    return [f"  {source:<15}{_bar(*counts)}  {counts[0]}/{counts[1]}" for source, counts in sources.items()]


def _worker_lines(workers: Mapping[str, list[int]]) -> list[str]:
    running = sum(counts[0] for counts in workers.values())
    waiting = sum(counts[1] for counts in workers.values())
    return ["", f"GPUs running {running}, waiting {waiting}"] + [
        f"  {cluster:<22}{counts[0]:>3} running {counts[1]:>3} waiting" for cluster, counts in workers.items()
    ]


def _speed_lines(data: Mapping[str, Any]) -> list[str]:
    rate = data["rate_per_hour"]
    if rate is None:
        return ["", "speed: measuring..."]
    eta = (data["eta"] or "-").replace("T", " ")
    return ["", f"speed: {rate:.0f} shards/hour   done around {eta} (Paris)"]


def render(data: Mapping[str, Any], *, now: datetime) -> str:
    """The status file as text, for a terminal."""
    lines = _header(data, now) + _source_lines(data["sources"]) + _worker_lines(data["workers"])
    lines += _speed_lines(data)
    if data["unreachable"]:
        lines.append(f"unreachable: {', '.join(data['unreachable'])}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: print the dispatcher's status file."""
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]).expanduser()
    if not path.exists():
        print(f"no status yet: {path} (the dispatcher writes it after its first cycle)")
        return
    print(render(json.loads(path.read_text()), now=datetime.now(PARIS)))


if __name__ == "__main__":
    main()
