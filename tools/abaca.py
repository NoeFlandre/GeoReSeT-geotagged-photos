"""Grid'5000 abaca helpers: pick free GPUs, stage files, resume shards, pace the Hub.

Stdlib only. Run it on a frontend or inside a job, never on a laptop.
Identical copies live in GeoReSeT-Corpus, GeoReSeT-Corpus-Assessment and
GeoReSeT-geotagged-photos as ``tools/abaca.py``: edit one, copy it to the others.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
    from pathlib import Path

QUEUE = "abaca"
# Nodesets the abaca admission rule accepts for this account: the
# ``nodeset in (...)`` property of a live abaca job (2026-12-03). Refresh
# them with ``oarstat -f -j JOB`` when the rule changes.
_NODESET_NAMES = """
    abacus1 abacus11 abacus14 abacus16 abacus2 abacus25 abacus28
    abacus30-B abacus4 abacus8 abacus9 chartreuse2 chartreuse3
    chartreuse4 chartreuse7 esterel10 esterel19 esterel20 esterel27
    esterel28 esterel29 esterel41 graffiti granite grappe grat
    gratouille grdix grele gres grosminet grostiti grue gruss grvingt
    mercantour1 mercantour2 mercantour3 mercantour4 mercantour5 musa
    roazhon1 roazhon10 roazhon11 roazhon12 roazhon13 roazhon14 roazhon2
    roazhon3 roazhon4 roazhon5 roazhon6 roazhon7 roazhon8 roazhon9
    vercors16 vercors17
"""
NODESETS = frozenset(_NODESET_NAMES.split())
RATE_LIMITED = 429
DIGEST_CHUNK = 1 << 20
OAR_JOB_ID = re.compile(r"OAR_JOB_ID=(\d+)")
PROPERTY = re.compile(r"(\w+)=([^,]*)")
PoolKey = tuple[str, str, int]


class StagingError(RuntimeError):
    """A staged file does not match its published SHA-256."""


@dataclass(frozen=True)
class Pool:
    """The free GPUs of one cluster and GPU model on one site."""

    site: str
    cluster: str
    gpu_model: str
    gpu_mem_mb: int
    free: int


@dataclass(frozen=True)
class Placement:
    """Where one job runs: a site, a cluster and the GPU model it gets."""

    site: str
    cluster: str
    gpu_model: str


@dataclass(frozen=True)
class Job:
    """A command to run on one GPU, with the environment it needs."""

    name: str
    walltime: str
    command: str
    env: Mapping[str, str] = field(default_factory=dict)


def _ssh(site: str, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", site, command],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _fields(block: str) -> dict[str, str]:
    pairs = (line.partition(": ") for line in block.splitlines())
    return {key.strip(): value.strip() for key, sep, value in pairs if sep}


def _is_free(fields: dict[str, str], props: dict[str, str]) -> bool:
    return (
        fields.get("state") == "Alive"
        and "jobs" not in fields
        and props.get("drain") == "NO"
        and props.get("maintenance") == "NO"
    )


def _pool_entry(block: str, allowed: frozenset[str]) -> tuple[PoolKey, bool] | None:
    """Return the pool key and freeness of one allowed GPU record, else None."""
    fields = _fields(block)
    props = dict(PROPERTY.findall(fields.get("properties", "")))
    if props.get("nodeset", "") not in allowed or not props.get("gpu_model"):
        return None
    key: PoolKey = (
        props.get("cluster", ""),
        props["gpu_model"],
        int(props.get("gpu_mem") or 0),
    )
    return key, _is_free(fields, props)


def parse_pools(text: str, site: str, nodesets: Iterable[str] = NODESETS) -> list[Pool]:
    """Count the free GPUs per cluster and GPU model in ``oarnodes`` output.

    Only GPUs of ``nodesets`` count. A GPU is free when it is Alive, has no
    job, and is neither drained nor in maintenance. A pool with no free GPU
    is still listed.
    """
    allowed = frozenset(nodesets)
    free_by_pool: dict[PoolKey, int] = {}
    for block in text.split("\n\n"):
        entry = _pool_entry(block, allowed)
        if entry is not None:
            key, is_free = entry
            free_by_pool[key] = free_by_pool.get(key, 0) + int(is_free)
    pools = free_by_pool.items()
    return [Pool(site, c, m, g, f) for (c, m, g), f in pools]


def read_pools(sites: Sequence[str], nodesets: Iterable[str] = NODESETS) -> list[Pool]:
    """Read the free GPUs of each site over ssh, from its frontend."""
    allowed = list(nodesets)
    pools: list[Pool] = []
    for site in sites:
        pools += parse_pools(_ssh(site, "oarnodes 2>/dev/null").stdout, site, allowed)
    return pools


def _has_room(pool: Pool, free: int, min_mem_mb: int) -> bool:
    return pool.gpu_mem_mb >= min_mem_mb and free > 0


def _best_open(
    pools: Sequence[Pool],
    free: Sequence[int],
    min_mem_mb: int,
) -> int | None:
    """Return the index of the open pool with most free GPUs, or None if all full."""
    open_pools = [i for i, p in enumerate(pools) if _has_room(p, free[i], min_mem_mb)]
    if not open_pools:
        return None
    return max(open_pools, key=lambda index: free[index])


def place(pools: Sequence[Pool], jobs: int, min_mem_mb: int = 0) -> list[Placement]:
    """Choose up to ``jobs`` placements, one GPU each, freest pools first.

    Free GPUs stand in for speed: a job waits less where more GPUs are idle.
    Ties go to the earlier pool, so the jobs spread over the sites with room.
    """
    free = [pool.free for pool in pools]
    placements: list[Placement] = []
    for _ in range(jobs):
        best = _best_open(pools, free, min_mem_mb)
        if best is None:
            break
        free[best] -= 1
        pool = pools[best]
        placements.append(Placement(pool.site, pool.cluster, pool.gpu_model))
    return placements


def oarsub_line(placement: Placement, job: Job, logdir: str = "$HOME/jobs") -> str:
    """Build the shell line that submits one single-GPU job from a frontend."""
    pairs = sorted(job.env.items())
    assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in pairs)
    command = shlex.quote(f"{assignments} {job.command}".strip())
    return (
        f"mkdir -p {logdir} && oarsub -q {QUEUE} -n {job.name} "
        f"-p \"cluster='{placement.cluster}'\" "
        f"-l gpu=1,walltime={job.walltime} "
        f'-O "{logdir}/{job.name}.%jobid%.out" '
        f'-E "{logdir}/{job.name}.%jobid%.err" {command}'
    )


def gather_line(site: str, source_dir: str, dest_dir: str) -> str:
    """Build the line that rsyncs ``site``'s ``source_dir`` into ``dest_dir``.

    Both directories are relative to the home directory.
    """
    rsync = f"rsync -a --partial --checksum {site}:{source_dir}/ {dest_dir}/"
    return f"mkdir -p {dest_dir} && {rsync}"


def _remove_source(site: str, source_dir: str) -> None:
    """Delete ``source_dir`` on ``site``; refuse anything but a relative path."""
    parts = source_dir.split("/")
    if source_dir in ("", ".") or source_dir.startswith("/") or ".." in parts:
        message = f"refusing to remove unsafe path {source_dir!r} on {site}"
        raise ValueError(message)
    _ssh(site, f"rm -rf {source_dir}")


def gather(
    sites: Sequence[str],
    dest_site: str,
    source_dir: str,
    dest_dir: str,
    *,
    remove_source: bool = False,
) -> None:
    """Pull ``source_dir`` from each site into ``dest_dir`` on ``dest_site``.

    The copy runs on the destination frontend, so that frontend must reach the
    other sites over ssh. A failed pull raises, so no partial gather goes unseen.
    With ``remove_source``, each site's copy is deleted after its verified pull.
    """
    for site in sites:
        result = _ssh(dest_site, gather_line(site, source_dir, dest_dir))
        if result.returncode != 0:
            message = f"{site}: gather of {source_dir} failed: {result.stderr}"
            raise RuntimeError(message)
        if remove_source:
            _remove_source(site, source_dir)


def submit(site: str, line: str) -> int:
    """Run a submission line on the site's frontend and return the OAR job id."""
    result = _ssh(site, line)
    match = OAR_JOB_ID.search(result.stdout)
    if match is None:
        message = f"{site}: no job id: {result.stdout} {result.stderr}".strip()
        raise RuntimeError(message)
    return int(match.group(1))


def launch(sites: Sequence[str], jobs: int, job: Job, min_mem_mb: int = 0) -> list[int]:
    """Submit up to ``jobs`` shards of ``job`` on the freest GPUs of ``sites``.

    Each shard gets its ``SHARD_INDEX`` and the ``SHARD_COUNT`` of the batch.
    """
    placements = place(read_pools(sites), jobs, min_mem_mb)
    ids: list[int] = []
    for index, placement in enumerate(placements):
        env = {
            **job.env,
            "SHARD_INDEX": str(index),
            "SHARD_COUNT": str(len(placements)),
        }
        shard = replace(job, name=f"{job.name}-{index}", env=env)
        ids.append(submit(placement.site, oarsub_line(placement, shard)))
    return ids


def _is_stale(
    entry: Mapping[str, Any],
    prefix: str,
    now: float,
    max_wait_s: float,
) -> bool:
    waiting = entry["state"] == "Waiting"
    own = str(entry["name"]).startswith(prefix)
    return waiting and own and now - float(entry["submission_time"]) > max_wait_s


def stale_job_ids(
    entries: Iterable[Mapping[str, Any]],
    prefix: str,
    now: float,
    max_wait_s: float,
) -> list[int]:
    """Return the ids of ``prefix`` jobs still waiting ``max_wait_s`` after submission.

    ``entries`` are the job records of ``oarstat -u -J``. Only jobs whose name
    starts with ``prefix`` count, so the jobs of other threads are never touched.
    """
    return [int(e["id"]) for e in entries if _is_stale(e, prefix, now, max_wait_s)]


def cancel_stale(
    site: str,
    prefix: str,
    max_wait_s: float,
    now: float | None = None,
) -> list[int]:
    """Cancel this user's ``prefix`` jobs that waited over ``max_wait_s`` on ``site``.

    Returns the cancelled job ids. The wait counts from submission.
    """
    listing = _ssh(site, "oarstat -u -J 2>/dev/null").stdout
    entries = json.loads(listing or "{}").values()
    clock = time.time() if now is None else now
    stale = stale_job_ids(entries, prefix, clock, max_wait_s)
    for job_id in stale:
        _ssh(site, f"oardel {job_id}")
    return stale


SIZE_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0**2}


@dataclass(frozen=True)
class Quota:
    """A user's home quota on one site, in MB."""

    used_mb: float
    soft_mb: float
    over_soft: bool


class QuotaError(RuntimeError):
    """A write would take this user over the soft quota of a site."""


def _mb(value: str) -> float:
    """Convert a ``quota -s`` size such as ``24415M`` or ``1G`` to MB."""
    size = value.rstrip("*")
    return float(size[:-1]) * SIZE_MB[size[-1]]


def parse_quota(text: str) -> Quota:
    """Read the used, soft and hard columns of the ``quota -s`` line."""
    used, soft = text.strip().splitlines()[-1].split()[:2]
    return Quota(_mb(used), _mb(soft), used.endswith("*"))


def read_quota(site: str) -> Quota:
    """Read this user's home quota on ``site`` over ssh."""
    return parse_quota(_ssh(site, "quota -s 2>/dev/null").stdout)


def assert_room(quota: Quota, need_mb: float) -> None:
    """Raise ``QuotaError`` unless ``need_mb`` more fits under the soft quota.

    A user already over the soft quota, in its grace period, gets no more room.
    """
    if quota.over_soft or quota.used_mb + need_mb > quota.soft_mb:
        message = f"{need_mb} MB would exceed the soft quota of {quota.soft_mb} MB"
        raise QuotaError(message)


@contextmanager
def scratch_dir(path: Path) -> Generator[Path]:
    """Create ``path`` for one job and delete it when the block ends, even on error."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(DIGEST_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_file(source: Path, dest: Path, sha256: str) -> Path:
    """Copy ``source`` to ``dest`` (node-local ``/tmp``) unless it already matches.

    The copy is checked before it replaces ``dest``, so a corrupt archive
    never reaches a job.
    """
    if dest.exists() and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    shutil.copyfile(source, partial)
    if sha256_file(partial) != sha256:
        partial.unlink()
        message = f"{source} does not match its SHA-256 {sha256}"
        raise StagingError(message)
    partial.replace(dest)
    return dest


def shard_ranges(total: int, shards: int) -> list[range]:
    """Split ``total`` items into contiguous ranges, one per shard.

    There are never more shards than items.
    """
    count = min(shards, total)
    if count == 0:
        return []
    base, extra = divmod(total, count)
    ranges: list[range] = []
    start = 0
    for shard in range(count):
        size = base + (shard < extra)
        ranges.append(range(start, start + size))
        start += size
    return ranges


def _done_marker(state_dir: Path, shard: int) -> Path:
    return state_dir / f"shard-{shard:05d}.done"


def pending_shards(state_dir: Path, shards: int) -> list[int]:
    """List the shards that have no done marker in ``state_dir``."""
    markers = [_done_marker(state_dir, shard) for shard in range(shards)]
    return [shard for shard, marker in enumerate(markers) if not marker.exists()]


def run_shards(state_dir: Path, shards: int, work: Callable[[int], None]) -> list[int]:
    """Run ``work`` on each pending shard and mark it done once it returns.

    A restart resumes from the first shard without a marker. Returns the shards
    that ran.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    ran = pending_shards(state_dir, shards)
    for shard in ran:
        work(shard)
        _done_marker(state_dir, shard).write_text("done\n")
    return ran


@dataclass
class Pacer:
    """Keep the calls made in any ``window_s`` seconds below ``calls_per_window``."""

    calls_per_window: int
    window_s: float = 300.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _stamps: deque[float] = field(default_factory=deque)

    def wait(self) -> None:
        """Block until one more call fits in the window, then record it."""
        now = self.clock()
        self._stamps = deque(t for t in self._stamps if t > now - self.window_s)
        if len(self._stamps) < self.calls_per_window:
            self._stamps.append(now)
        else:
            self.sleep(self._stamps[0] + self.window_s - now)
            self.wait()


def backoff_s(
    attempt: int,
    retry_after: float | None = None,
    base: float = 1.0,
    cap: float = 300.0,
) -> float:
    """Return the seconds to wait before retry ``attempt`` (0 first).

    The server's ``Retry-After`` wins. Otherwise the wait doubles from ``base``
    up to ``cap``.
    """
    if retry_after is not None:
        return retry_after
    return min(cap, base * 2**attempt)


def _retry_after(error: Exception) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", {})
    value = headers.get("Retry-After")
    return float(value) if value else None


def _attempt[T](
    call: Callable[[], T],
    attempt: int,
    attempts: int,
    sleep: Callable[[float], None],
) -> T:
    try:
        return call()
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status != RATE_LIMITED or attempt + 1 >= attempts:
            raise
        sleep(backoff_s(attempt, retry_after=_retry_after(error)))
        return _attempt(call, attempt + 1, attempts, sleep)


def with_backoff[T](
    call: Callable[[], T],
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``call``, retrying HTTP 429 with back-off, at most ``attempts`` times.

    Other errors, and the last rate-limited error, are raised at once.
    """
    return _attempt(call, 0, attempts, sleep)
