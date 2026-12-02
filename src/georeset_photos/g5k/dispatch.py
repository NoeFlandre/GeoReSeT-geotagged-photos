"""The dispatcher: keeps caption workers running on Grid'5000 GPUs until every photo shard has its caption.

It runs in an Abaca CPU job (scripts/g5k/dispatch.sh), never on a frontend, and reaches the sites through
their frontends over ssh. Every POLL_S seconds it reads each site's jobs and work folder, takes the finished
captions out of the outboxes, and applies one step of `plan`. It is the only process that writes to the Hub:
it commits the collected captions at most every PUBLISH_S seconds, COMMIT_FILES files per commit, far within
the Hub's 128 commits per hour.

A cluster whose workers end MAX_FAILURES times in a row without a finished shard is left alone for BLOCK; a
site whose preparation fails is not prepared again for PREPARE_BLOCK.

Exit status: 0 when every caption is on the Hub, 3 when the time budget is spent (the next dispatcher job
takes over), 4 when an older dispatcher is running (this one steps aside).

  python -m georeset_photos dispatch --site nancy --job-id $OAR_JOB_ID --budget-minutes 700
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from huggingface_hub import HfApi

from georeset_photos import hub, packs
from georeset_photos.config import hf_token
from georeset_photos.g5k import models, oar, status
from georeset_photos.g5k.models import Profile
from georeset_photos.g5k.oar import Job
from georeset_photos.g5k.plan import Plan, SiteView, plan
from georeset_photos.g5k.policy import ABACA_LIMITS, ABACA_POOLS, PARIS, POOLS, Limits, Pool
from georeset_photos.hub import HubApi

POLL_S = 60
PUBLISH_S = 600
COMMIT_FILES = 1000
MAX_FAILURES = 2
BLOCK = timedelta(hours=2)
PREPARE_BLOCK = timedelta(minutes=30)
REFUSED_BLOCK = timedelta(hours=1)
WORKER_MARGIN_MIN = 20  # a worker starts no shard in the last minutes of its walltime
ROOT = "georeset-work"
WORKSITE = "georeset/src/georeset_photos/g5k/worksite.py"
WORKER_SCRIPT = "georeset/scripts/g5k/caption_worker.sh"
SEPARATOR = "@@"
LIMITS = Limits()
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]


class GridError(Exception):
    """A site did not answer, or a command failed there."""


class Grid(Protocol):
    """What the dispatcher needs from Grid'5000: job state, the work queue, submission and file transfer."""

    def snapshot(self, site: str) -> tuple[dict[str, Any], list[Job]]:
        """The site's queue snapshot and its jobs."""

    def worksite(self, site: str, command: str, payload: list[str]) -> Any:
        """Run a work-site command on the site with a JSON payload; its JSON answer, if any."""

    def submit(self, site: str, argv: list[str]) -> str | None:
        """Submit a job; its id, or None when OAR refused it."""

    def cancel(self, site: str, ids: list[str]) -> None:
        """Cancel jobs."""

    def pull_outbox(self, site: str, dest: Path) -> None:
        """Copy the site's outbox to `dest`."""

    def push_code(self, site: str, source: Path) -> None:
        """Copy the code at `source` to the site."""


Runner = Callable[[list[str], str], str]


def _subprocess(argv: list[str], stdin: str) -> str:  # pragma: no cover
    return subprocess.run(argv, input=stdin, capture_output=True, text=True, check=True, timeout=300).stdout  # noqa: S603


class SshGrid:
    """Every operation through the frontend of the site, with ssh or rsync."""

    def __init__(self, runner: Runner = _subprocess) -> None:
        self._runner = runner

    def _run(self, argv: list[str], stdin: str = "") -> str:
        try:
            return self._runner(argv, stdin)
        except subprocess.SubprocessError as error:
            raise GridError(getattr(error, "stderr", None) or str(error)) from error

    def _ssh(self, site: str, argv: list[str], stdin: str = "") -> str:
        return self._run([*SSH, f"{site}.grid5000.fr", shlex.join(argv)], stdin)

    def snapshot(self, site: str) -> tuple[dict[str, Any], list[Job]]:
        """The site's queue snapshot and its jobs."""
        script = f"python3 {WORKSITE} {ROOT} snapshot && echo {SEPARATOR} && oarstat -u -J"
        text = self._ssh(site, ["sh", "-c", script])
        snapshot, _, jobs = text.partition(f"\n{SEPARATOR}\n")
        try:
            return json.loads(snapshot), oar.parse_jobs(jobs)
        except ValueError as error:
            raise GridError(f"{site}: unreadable snapshot") from error

    def worksite(self, site: str, command: str, payload: list[str]) -> Any:
        """Run a work-site command on the site with a JSON payload; its JSON answer, if any."""
        out = self._ssh(site, ["python3", WORKSITE, ROOT, command], json.dumps(payload))
        return json.loads(out) if out.strip() else None

    def submit(self, site: str, argv: list[str]) -> str | None:
        """Submit a job; its id, or None when OAR refused it."""
        return oar.submitted_id(self._ssh(site, argv))

    def cancel(self, site: str, ids: list[str]) -> None:
        """Cancel jobs."""
        self._ssh(site, ["oardel", *ids])

    def _rsync(self, *args: str) -> None:
        self._run(["rsync", "-a", "-e", shlex.join(SSH), *args])

    def pull_outbox(self, site: str, dest: Path) -> None:
        """Copy the site's outbox to `dest`."""
        self._rsync("--exclude=.*", f"{site}.grid5000.fr:{ROOT}/outbox/", f"{dest}/")

    def push_code(self, site: str, source: Path) -> None:
        """Copy the code at `source` to the site."""
        excludes = [f"--exclude={name}" for name in (".git", ".venv", "__pycache__", "*.pyc")]
        self._rsync("--delete", *excludes, f"{source}/", f"{site}.grid5000.fr:georeset/")
        self._ssh(site, ["mkdir", "-p", f"{ROOT}/logs"])


@dataclass
class Tracked:
    """A job the dispatcher submitted: where it runs, its role, and whether it has started."""

    key: str  # "site/cluster" of a worker, "site/prepare" of a preparation
    role: str
    started: bool = False


class Dispatcher:
    """Keeps workers running on Grid'5000 until every item is done."""

    def __init__(
        self,
        grid: Grid,
        api: HubApi,
        items: Sequence[str],
        finished: set[str],
        *,
        stage: Path,
        fingerprint: str,
        code_commit: str,
        profile: Profile,
        limits: Limits = LIMITS,
        pools: Sequence[Pool] = POOLS,
        status_path: Path | None = None,
    ) -> None:
        self.grid, self.api, self.items, self.finished = grid, api, list(items), finished
        self.stage, self.fingerprint, self.code_commit = stage, fingerprint, code_commit
        self.profile = profile
        self.limits, self.pools = limits, pools
        self.sites = sorted({p.site for p in pools})
        self.tracked: dict[tuple[str, str], Tracked] = {}
        self.failures: Counter[str] = Counter()
        self.blocked: dict[str, datetime] = {}
        self.staged: dict[str, set[str]] = {}
        self._published_at: datetime | None = None
        self.status_path = status_path
        self._history: list[tuple[datetime, int]] = []

    def _try(self, action: Callable[[], object]) -> Any:
        try:
            return action()
        except GridError as error:
            print(f"grid: {error}", flush=True)
            return None

    def _observe(self) -> dict[str, SiteView]:
        views = {}
        for site in self.sites:
            seen = self._try(lambda site=site: self.grid.snapshot(site))
            views[site] = SiteView([], None) if seen is None else SiteView(seen[1], seen[0])
        return views

    def _prepare_ended(self, job: Tracked, snapshot: dict[str, Any], now: datetime) -> None:
        if snapshot["ready"] != self.fingerprint:
            self.blocked[job.key] = now + PREPARE_BLOCK

    def _worker_ended(self, job: Tracked, shards: int, now: datetime) -> None:
        """A worker with no finished shard is a failure of its cluster; MAX_FAILURES in a row block it."""
        if shards:
            self.failures[job.key] = 0
            return
        self.failures[job.key] += 1
        if self.failures[job.key] >= MAX_FAILURES:
            self.blocked[job.key] = now + BLOCK
            self.failures[job.key] = 0

    def _ended(self, job_id: str, job: Tracked, snapshot: dict[str, Any], now: datetime) -> None:
        if job.role == "prepare":
            self._prepare_ended(job, snapshot, now)
        elif job.started:
            self._worker_ended(job, snapshot["stats"].get(job_id, 0), now)

    def _track_site(self, site: str, jobs: list[Job], snapshot: dict[str, Any], now: datetime) -> None:
        present = {job.id: job for job in jobs}
        for (where, job_id), job in list(self.tracked.items()):
            if where != site:
                continue
            if job_id in present:
                job.started |= not present[job_id].waiting
            else:
                del self.tracked[(where, job_id)]
                self._ended(job_id, job, snapshot, now)

    def _track(self, views: dict[str, SiteView], now: datetime) -> None:
        for site, view in views.items():
            if view.snapshot is not None:
                self._track_site(site, view.jobs, view.snapshot, now)

    def _clear_published(self, site: str, outbox: list[str]) -> None:
        """Remove from an outbox the captions already on the Hub (a removal that failed before)."""
        if old := [item for item in outbox if item in self.finished]:
            self._try(lambda: self.grid.worksite(site, "remove-outbox", old))

    def _pull(self, site: str, new: list[str]) -> None:
        if not new:
            return
        try:
            self.grid.pull_outbox(site, self.stage)
        except GridError as error:
            print(f"grid: {error}", flush=True)
            return
        for item in new:
            self.staged.setdefault(item, set()).add(site)

    def _collect(self, views: dict[str, SiteView]) -> None:
        for site, view in views.items():
            self._clear_published(site, view.outbox())
            self._pull(site, [item for item in view.outbox() if item not in self.finished])

    def _clear_outboxes(self, chunk: list[str]) -> None:
        by_site: dict[str, list[str]] = {}
        for item in chunk:
            for site in self.staged[item]:
                by_site.setdefault(site, []).append(item)
        for site, mine in sorted(by_site.items()):
            self._try(lambda site=site, mine=mine: self.grid.worksite(site, "remove-outbox", mine))

    def _publish(self, chunk: list[str]) -> None:
        adds = [(self.stage / item, f"{self.profile.folder}/{item}") for item in chunk]
        hub.commit(self.api, adds, [], f"Captions: {len(chunk)} shards")
        self._clear_outboxes(chunk)
        for item in chunk:
            (self.stage / item).unlink()
            del self.staged[item]
        self.finished |= set(chunk)
        print(f"published {len(chunk)} caption shards", flush=True)

    def publish(self) -> None:
        """Commit the collected captions, COMMIT_FILES per commit, then clear them from their outboxes."""
        items = [item for item in sorted(self.staged) if (self.stage / item).exists()]
        for start in range(0, len(items), COMMIT_FILES):
            self._publish(items[start : start + COMMIT_FILES])

    def _submit(self, site: str, argv: list[str], key: str, role: str, now: datetime) -> None:
        """Submit one job. A cluster or a site preparation that refuses it waits REFUSED_BLOCK."""
        try:
            job_id = self.grid.submit(site, argv)
        except GridError as error:
            print(f"{key}: refused: {str(error).strip()[-300:]}", flush=True)
            job_id = None
        if job_id:
            self.tracked[(site, job_id)] = Tracked(key, role)
        else:
            self.blocked[key] = now + REFUSED_BLOCK

    def _apply_queues(self, step: Plan) -> None:
        for site, live in step.reclaim.items():
            self._try(lambda site=site, live=live: self.grid.worksite(site, "reclaim", sorted(live)))
        for command, per_site in (("dequeue", step.dequeue), ("enqueue", step.enqueue)):
            for site, items in per_site.items():
                self._try(lambda c=command, s=site, i=items: self.grid.worksite(s, c, i))
        for site, ids in step.cancel.items():
            self._try(lambda site=site, ids=ids: self.grid.cancel(site, ids))

    def _apply_jobs(self, step: Plan, now: datetime) -> None:
        for target, kind, walltime in step.submit:
            budget = int(walltime.total_seconds() // 60) - WORKER_MARGIN_MIN
            command = f"bash {WORKER_SCRIPT} {budget} {self.code_commit} {self.profile.name}"
            argv = oar.worker_command(target, kind, walltime, command)
            self._submit(target.site, argv, f"{target.site}/{target.cluster}", "worker", now)
        for site, kind in step.prepare:
            command = f"bash {self.profile.prepare} {self.fingerprint} {self.profile.name}"
            self._submit(
                site,
                oar.prepare_command(kind, oar.PREPARE_WALLTIME, command),
                f"{site}/prepare",
                "prepare",
                now,
            )

    def _publish_if_due(self, now: datetime) -> None:
        """Publish at most every PUBLISH_S seconds; the first cycle starts the clock."""
        if self._published_at is None:
            self._published_at = now
        if (now - self._published_at).total_seconds() >= PUBLISH_S:
            self.publish()
            self._published_at = now

    def cycle(self, now: datetime) -> bool:
        """One step; True once every caption is on the Hub."""
        views = self._observe()
        self._track(views, now)
        self._collect(views)
        self._publish_if_due(now)
        step = plan(
            self.items,
            self.finished,
            views,
            now=now,
            fingerprint=self.fingerprint,
            blocked={key for key, until in self.blocked.items() if until > now},
            limits=self.limits,
            pools=self.pools,
        )
        self._apply_queues(step)
        self._apply_jobs(step, now)
        self._write_status(views, now)
        return step.done

    def _write_status(self, views: dict[str, SiteView], now: datetime) -> None:
        """The progress report of this cycle, for `python3 status.py` (written whole, then renamed)."""
        if self.status_path is None:
            return
        every = sorted(set(self.items) | self.finished)
        report = status.summary(every, self.finished, views, now, history=self._history)
        self._history = status.record(self._history, now, report["done"])
        part = self.status_path.with_suffix(".part")
        part.write_text(json.dumps(report, indent=1))
        part.replace(self.status_path)

    def duplicate(self, site: str, own: str) -> bool:
        """Whether an older dispatcher runs on `site`."""
        _, jobs = self.grid.snapshot(site)
        return any(j.role == "dispatcher" and not j.waiting and int(j.id) < int(own) for j in jobs)

    def push_code(self, source: Path, own: str) -> None:
        """Copy the code at `source` to every site but `own`."""
        for site in self.sites:
            if site != own:
                self._try(lambda site=site: self.grid.push_code(site, source))


def run(
    dispatcher: Dispatcher,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None],
    *,
    budget_s: float,
    poll_s: float = POLL_S,
) -> int:
    """Cycle until done (0) or until `budget_s` seconds have passed (3). Publishes before returning."""
    start = clock()
    while True:
        now = clock()
        done = dispatcher.cycle(now)
        if done or (now - start).total_seconds() >= budget_s:
            dispatcher.publish()
            return 0 if done else 3
        sleep(poll_s)


def work_items(api: HubApi, profile: Profile) -> list[str]:
    """The Hub paths of the work items of a profile: photo shards, or the caption shards it embeds."""
    if profile.items == "data":
        return hub.list_shards(api)
    return [path for path in hub.list_files(api, f"{profile.items}/") if packs.is_single(path)]


def order(paths: Sequence[str], finished: set[str], prefix: str = "data/") -> list[str]:
    """The items (`<source>/<shard>`) under `prefix` not finished yet.

    The sources with the fewest left come first.
    """
    items = [path.removeprefix(prefix) for path in paths]
    left = [item for item in items if item not in finished]
    count = Counter(item.split("/")[0] for item in left)
    return sorted(left, key=lambda item: (count[item.split("/")[0]], item.split("/")[0]))


def fingerprint(code_dir: Path, profile: Profile) -> str:
    """The version of the caption environment: a hash of the files it is built from."""
    digest = hashlib.sha256()
    for name in profile.env_files:
        digest.update((code_dir / name).read_bytes())
    return digest.hexdigest()[:16]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m georeset_photos dispatch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--site", required=True, help="the site this dispatcher runs on")
    parser.add_argument("--model", choices=tuple(models.PROFILES), default="lfm", help="the captioner")
    parser.add_argument("--job-id", required=True, help="the OAR job of this dispatcher")
    parser.add_argument("--budget-minutes", type=float, required=True, help="stop after this many minutes")
    parser.add_argument("--poll-seconds", type=float, default=POLL_S)
    parser.add_argument("--code-dir", type=Path, default=Path.home() / "georeset")
    parser.add_argument("--stage", type=Path, required=True, help="local folder for the collected captions")
    parser.add_argument(
        "--status", type=Path, default=Path.home() / ROOT / "status.json", help="progress report"
    )
    parser.add_argument("--code-commit", default=os.environ.get("CODE_COMMIT", "unknown"))
    parser.add_argument("--abaca-only", action="store_true", help="workers on the Abaca queue only")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: dispatch the caption or embedding workers until done."""
    args = _parser().parse_args(argv)
    pools, limits = (ABACA_POOLS, ABACA_LIMITS) if args.abaca_only else (POOLS, LIMITS)
    api = HfApi(token=hf_token())
    profile = models.PROFILES[args.model]
    finished = {
        path.removeprefix(f"{profile.folder}/")
        for path in packs.expand(hub.list_files(api, f"{profile.folder}/"))
    }
    dispatcher = Dispatcher(
        SshGrid(),
        api,
        order(work_items(api, profile), finished, prefix=f"{profile.items}/"),
        finished,
        stage=args.stage,
        fingerprint=fingerprint(args.code_dir, profile),
        code_commit=args.code_commit,
        profile=profile,
        limits=limits,
        pools=pools,
        status_path=args.status,
    )
    if dispatcher.duplicate(args.site, args.job_id):
        raise SystemExit(4)
    dispatcher.push_code(args.code_dir, own=args.site)
    clock = lambda: datetime.now(PARIS)  # noqa: E731
    raise SystemExit(
        run(dispatcher, clock, time.sleep, budget_s=args.budget_minutes * 60, poll_s=args.poll_seconds)
    )
