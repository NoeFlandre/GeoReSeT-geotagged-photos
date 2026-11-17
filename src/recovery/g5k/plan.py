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
from typing import Any

from recovery.g5k.oar import Job
from recovery.g5k.policy import POOLS, Limits, Pool, default_walltime, must_cancel, queue_for


@dataclass(frozen=True)
class SiteView:
    """This user's jobs on a site, and the snapshot of its work folder (None when the site did not answer)."""

    jobs: list[Job]
    snapshot: dict[str, Any] | None

    def workers(self) -> list[Job]:
        return [job for job in self.jobs if job.role == "worker"]

    def running(self) -> int:
        return sum(not job.waiting for job in self.workers())

    def _part(self, name: str) -> Any:
        return (self.snapshot or {}).get(name) or ({} if name == "claimed" else [])

    def queue(self) -> list[str]:
        return self._part("queue")

    def outbox(self) -> list[str]:
        return self._part("outbox")

    def claims(self) -> dict[str, list[str]]:
        return self._part("claimed")

    def claimed(self) -> set[str]:
        return {item for items in self.claims().values() for item in items}


@dataclass
class Plan:
    done: bool
    reclaim: dict[str, set[str]] = field(default_factory=dict)
    dequeue: dict[str, list[str]] = field(default_factory=dict)
    enqueue: dict[str, list[str]] = field(default_factory=dict)
    cancel: dict[str, list[str]] = field(default_factory=dict)
    submit: list[tuple[Pool, str, timedelta]] = field(default_factory=list)
    prepare: list[tuple[str, str]] = field(default_factory=list)


def _reachable(sites: dict[str, SiteView]) -> dict[str, SiteView]:
    return {name: view for name, view in sites.items() if view.snapshot is not None}


def _union(sets: Iterable[Iterable[str]]) -> set[str]:
    return {item for items in sets for item in items}


def _reclaim(sites: dict[str, SiteView]) -> dict[str, set[str]]:
    """Per site with claims of ended workers: the workers whose claims stay."""
    result = {}
    for name, view in sites.items():
        live = {job.id for job in view.workers()}
        if set(view.claims()) - live:
            result[name] = live
    return result


def _dequeue(sites: dict[str, SiteView], finished: set[str], depth: int) -> dict[str, list[str]]:
    result = {}
    for name, view in sites.items():
        queued = view.queue()
        valid = [item for item in queued if item not in finished]
        extra = valid[depth * view.running() :]
        if stale := [item for item in queued if item in finished] + extra:
            result[name] = stale
    return result


def _enqueue(
    sites: dict[str, SiteView], unassigned: list[str], finished: set[str], depth: int
) -> dict[str, list[str]]:
    result = {}
    left = iter(unassigned)
    for name in sorted(sites):
        view = sites[name]
        queued = [item for item in view.queue() if item not in finished]
        wanted = depth * view.running() - len(queued)
        if items := [item for _, item in zip(range(max(0, wanted)), left, strict=False)]:
            result[name] = items
    return result


def _cancel(sites: dict[str, SiteView], useful: int, now: datetime) -> dict[str, list[str]]:
    """Waiting workers to cancel: those that could cross 09:00, then the newest beyond `useful` workers."""
    workers = [(name, job) for name, view in sites.items() for job in view.workers()]
    crossing = {
        (name, job.id)
        for name, job in workers
        if job.waiting and must_cancel(job.queue, timedelta(seconds=job.walltime_s), now)
    }
    waiting = sorted(
        ((name, job.id) for name, job in workers if job.waiting and (name, job.id) not in crossing),
        key=lambda pair: int(pair[1]),
        reverse=True,
    )
    extra = waiting[: max(0, len(workers) - len(crossing) - useful)]
    result: dict[str, list[str]] = {}
    for name, job_id in sorted(crossing) + extra:
        result.setdefault(name, []).append(job_id)
    return result


def _ready(view: SiteView, fingerprint: str) -> bool:
    return view.snapshot is not None and view.snapshot.get("ready") == fingerprint


def _submit(
    sites: dict[str, SiteView],
    budget: int,
    now: datetime,
    fingerprint: str,
    blocked: set[str],
    limits: Limits,
    pools: Sequence[Pool],
) -> list[tuple[Pool, str, timedelta]]:
    per_queue = Counter(
        job.queue for view in sites.values() for job in view.jobs if job.role in ("worker", "prepare")
    )
    waiting = Counter(
        (name, job.cluster) for name, view in sites.items() for job in view.workers() if job.waiting
    )
    caps = {"abaca": limits.abaca, "besteffort": limits.besteffort, "default": limits.default}
    result = []
    for target in pools:
        view = sites.get(target.site)
        if view is None or not _ready(view, fingerprint) or f"{target.site}/{target.cluster}" in blocked:
            continue
        kind, walltime = queue_for(target, now)
        room = limits.waiting_per_cluster - waiting[(target.site, target.cluster)]
        count = max(0, min(room, budget - len(result), caps[kind] - per_queue[kind]))
        per_queue[kind] += count
        result += [(target, kind, walltime)] * count
    return result


def _prepare(
    sites: dict[str, SiteView], now: datetime, fingerprint: str, blocked: set[str], pools: Sequence[Pool]
) -> list[tuple[str, str]]:
    result = []
    for name, view in sorted(sites.items()):
        kinds = {p.queue for p in pools if p.site == name}
        busy = any(job.role == "prepare" for job in view.jobs)
        if not kinds or busy or _ready(view, fingerprint) or f"{name}/prepare" in blocked:
            continue
        if "abaca" in kinds:
            result.append((name, "abaca"))
        else:
            result.append((name, "besteffort" if default_walltime(now) is None else "default"))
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
    """The actions of one step. `items` are all photo shards, in the order they should be captioned;
    `finished` those with a caption on the Hub; `blocked` holds "site/cluster" and "site/prepare" keys."""
    live = _reachable(sites)
    done = finished | _union(view.outbox() for view in live.values())
    queued = _union(view.queue() for view in live.values())
    claimed = _union(view.claimed() for view in live.values())
    unassigned = [item for item in items if item not in done | queued | claimed]
    work_left = len(unassigned) + len((queued | claimed) - done)
    if not work_left:
        result = Plan(done=set(items) <= finished)
        result.cancel = _cancel(live, 0, now)
        return result
    useful = math.ceil(work_left / limits.shards_per_worker)
    current = sum(len(view.workers()) for view in sites.values())
    return Plan(
        done=False,
        reclaim=_reclaim(live),
        dequeue=_dequeue(live, done, limits.queue_depth),
        enqueue=_enqueue(live, unassigned, done, limits.queue_depth),
        cancel=_cancel(live, useful, now),
        submit=_submit(live, useful - current, now, fingerprint, blocked, limits, pools),
        prepare=_prepare(live, now, fingerprint, blocked, pools),
    )
