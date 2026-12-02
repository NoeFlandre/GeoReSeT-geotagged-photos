"""One step of the dispatcher, without side effects: from what the sites and the Hub show now, what to do.

The work is the photo shards without a caption file. A shard is finished once its caption is on the Hub or
in an outbox, in flight while queued on a site or claimed by a worker, and unassigned otherwise. Each step:

* gives the shards of ended workers back to their site's queue (reclaim),
* takes back the queued shards that are finished, and those beyond `queue_depth` per running worker of the
  site, so idle sites never hold work that busy sites could do (dequeue),
* tops up the queue of every site with running workers, unassigned shards in order (enqueue),
* cancels waiting workers the work left no longer needs, and default-queue workers that could cross 09:00,
* submits workers while the work left gives each `shards_per_worker` shards: on every pool of a prepared
  site, up to `waiting_per_cluster` waiting jobs per cluster and the cap of each queue,
* submits a job that prepares the caption environment of a site that lacks it (on a default-queue site,
  besteffort in restricted time).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import islice
from typing import Any

from georeset_photos.g5k.oar import Job
from georeset_photos.g5k.policy import POOLS, Limits, Pool, default_walltime, must_cancel, queue_for

JOB_ROLES = ("worker", "prepare")


@dataclass(frozen=True)
class SiteView:
    """This user's jobs on a site, and the snapshot of its work folder (None when the site did not answer)."""

    jobs: list[Job]
    snapshot: dict[str, Any] | None

    def workers(self) -> list[Job]:
        """The site's worker jobs."""
        return [job for job in self.jobs if job.role == "worker"]

    def running(self) -> int:
        """How many of the site's workers are running."""
        return sum(not job.waiting for job in self.workers())

    def _part(self, name: str) -> Any:
        return (self.snapshot or {}).get(name) or ({} if name == "claimed" else [])

    def queue(self) -> list[str]:
        """The items in the site's queue."""
        return self._part("queue")

    def outbox(self) -> list[str]:
        """The items in the site's outbox."""
        return self._part("outbox")

    def claims(self) -> dict[str, list[str]]:
        """The items each job has claimed."""
        return self._part("claimed")

    def claimed(self) -> set[str]:
        """Every claimed item."""
        return {item for items in self.claims().values() for item in items}


@dataclass
class Plan:
    """What one dispatcher cycle does on each site: claims to take back, queue changes and jobs to cancel."""

    done: bool
    reclaim: dict[str, set[str]] = field(default_factory=dict)
    dequeue: dict[str, list[str]] = field(default_factory=dict)
    enqueue: dict[str, list[str]] = field(default_factory=dict)
    cancel: dict[str, list[str]] = field(default_factory=dict)
    submit: list[tuple[Pool, str, timedelta]] = field(default_factory=list)
    prepare: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Work:
    """Shards finished (on the Hub or in an outbox), shards given to no site, and how many are left."""

    done: set[str]
    unassigned: list[str]
    left: int


def _reachable(sites: dict[str, SiteView]) -> dict[str, SiteView]:
    return {name: view for name, view in sites.items() if view.snapshot is not None}


def _union(sets: Iterable[Iterable[str]]) -> set[str]:
    return {item for items in sets for item in items}


def _without(items: Iterable[str], excluded: set[str]) -> list[str]:
    return [item for item in items if item not in excluded]


def _work(items: Sequence[str], finished: set[str], live: dict[str, SiteView]) -> Work:
    done = finished | _union(view.outbox() for view in live.values())
    queued = _union(view.queue() for view in live.values())
    claimed = _union(view.claimed() for view in live.values())
    unassigned = _without(items, done | queued | claimed)
    return Work(done, unassigned, len(unassigned) + len((queued | claimed) - done))


def _reclaim(sites: dict[str, SiteView]) -> dict[str, set[str]]:
    """Per site with claims of ended workers: the workers whose claims stay."""
    result = {}
    for name, view in sites.items():
        live = {job.id for job in view.workers()}
        if set(view.claims()) - live:
            result[name] = live
    return result


def _stale(queued: list[str], finished: set[str], keep: int) -> list[str]:
    """The queued shards to take back: the finished ones, and those beyond the first `keep` others."""
    return [item for item in queued if item in finished] + _without(queued, finished)[keep:]


def _dequeue(sites: dict[str, SiteView], finished: set[str], depth: int) -> dict[str, list[str]]:
    result = {}
    for name, view in sites.items():
        if stale := _stale(view.queue(), finished, depth * view.running()):
            result[name] = stale
    return result


def _enqueue(
    sites: dict[str, SiteView], unassigned: list[str], finished: set[str], depth: int
) -> dict[str, list[str]]:
    result = {}
    left = iter(unassigned)
    for name in sorted(sites):
        view = sites[name]
        wanted = depth * view.running() - len(_without(view.queue(), finished))
        if items := list(islice(left, max(0, wanted))):
            result[name] = items
    return result


def _workers(sites: dict[str, SiteView]) -> list[tuple[str, Job]]:
    return [(name, job) for name, view in sites.items() for job in view.workers()]


def _crossing(workers: list[tuple[str, Job]], now: datetime) -> set[tuple[str, str]]:
    """Waiting default-queue workers that could cross 09:00."""
    return {
        (name, job.id)
        for name, job in workers
        if job.waiting and must_cancel(job.queue, timedelta(seconds=job.walltime_s), now)
    }


def _newest_waiting(workers: list[tuple[str, Job]], skip: set[tuple[str, str]]) -> list[tuple[str, str]]:
    waiting = [(name, job.id) for name, job in workers if job.waiting and (name, job.id) not in skip]
    return sorted(waiting, key=lambda pair: int(pair[1]), reverse=True)


def _by_site(pairs: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for name, job_id in pairs:
        result.setdefault(name, []).append(job_id)
    return result


def _cancel(sites: dict[str, SiteView], useful: int, now: datetime) -> dict[str, list[str]]:
    """Waiting workers to cancel: those that could cross 09:00, then the newest beyond `useful` workers."""
    workers = _workers(sites)
    crossing = _crossing(workers, now)
    extra = _newest_waiting(workers, crossing)[: max(0, len(workers) - len(crossing) - useful)]
    return _by_site([*sorted(crossing), *extra])


def _ready(view: SiteView, fingerprint: str) -> bool:
    return view.snapshot is not None and view.snapshot.get("ready") == fingerprint


def _per_queue(sites: dict[str, SiteView]) -> Counter[str]:
    """This project's jobs per queue, the preparations included (they count against the besteffort cap)."""
    return Counter(job.queue for view in sites.values() for job in view.jobs if job.role in JOB_ROLES)


def _waiting(sites: dict[str, SiteView]) -> Counter[tuple[str, str | None]]:
    return Counter((name, job.cluster) for name, job in _workers(sites) if job.waiting)


def _usable(target: Pool, sites: dict[str, SiteView], fingerprint: str, blocked: set[str]) -> bool:
    view = sites.get(target.site)
    return view is not None and _ready(view, fingerprint) and f"{target.site}/{target.cluster}" not in blocked


def _submit(
    sites: dict[str, SiteView],
    budget: int,
    now: datetime,
    fingerprint: str,
    blocked: set[str],
    limits: Limits,
    pools: Sequence[Pool],
) -> list[tuple[Pool, str, timedelta]]:
    per_queue, waiting = _per_queue(sites), _waiting(sites)
    result: list[tuple[Pool, str, timedelta]] = []
    for target in pools:
        if not _usable(target, sites, fingerprint, blocked):
            continue
        kind, walltime = queue_for(target, now)
        room = limits.waiting_per_cluster - waiting[(target.site, target.cluster)]
        count = max(0, min(room, budget - len(result), limits.cap(kind) - per_queue[kind]))
        per_queue[kind] += count
        result += [(target, kind, walltime)] * count
    return result


def _site_queues(name: str, pools: Sequence[Pool]) -> set[str]:
    return {p.queue for p in pools if p.site == name}


def _prepare_queue(name: str, pools: Sequence[Pool], now: datetime) -> str | None:
    """The queue of a preparation job on a site, or None for a site without pools.

    Abaca when the site has Abaca pools, else default at night and besteffort in restricted time.
    """
    kinds = _site_queues(name, pools)
    if not kinds:
        return None
    if "abaca" in kinds:
        return "abaca"
    return "besteffort" if default_walltime(now) is None else "default"


def _needs_prepare(name: str, view: SiteView, fingerprint: str, blocked: set[str]) -> bool:
    busy = any(job.role == "prepare" for job in view.jobs)
    return not (busy or _ready(view, fingerprint) or f"{name}/prepare" in blocked)


def _prepare(
    sites: dict[str, SiteView], now: datetime, fingerprint: str, blocked: set[str], pools: Sequence[Pool]
) -> list[tuple[str, str]]:
    result = []
    for name, view in sorted(sites.items()):
        kind = _prepare_queue(name, pools, now)
        if kind and _needs_prepare(name, view, fingerprint, blocked):
            result.append((name, kind))
    return result


def plan(
    items: Sequence[str],
    finished: set[str],
    sites: dict[str, SiteView],
    *,
    now: datetime,
    fingerprint: str,
    blocked: set[str],
    limits: Limits,
    pools: Sequence[Pool] = POOLS,
) -> Plan:
    """The actions of one step.

    `items` are all photo shards, in the order they should be captioned; `finished` those with a caption
    on the Hub; `blocked` holds "site/cluster" and "site/prepare" keys.
    """
    live = _reachable(sites)
    work = _work(items, finished, live)
    if not work.left:
        return Plan(done=set(items) <= finished, cancel=_cancel(live, 0, now))
    useful = math.ceil(work.left / limits.shards_per_worker)
    current = len(_workers(sites))
    return Plan(
        done=False,
        reclaim=_reclaim(live),
        dequeue=_dequeue(live, work.done, limits.queue_depth),
        enqueue=_enqueue(live, work.unassigned, work.done, limits.queue_depth),
        cancel=_cancel(live, useful, now),
        submit=_submit(live, useful - current, now, fingerprint, blocked, limits, pools),
        prepare=_prepare(live, now, fingerprint, blocked, pools),
    )
