"""Where and when caption workers may run, within the Grid'5000 usage policy.

https://www.grid5000.fr/w/Grid5000:UsagePolicy and https://www.grid5000.fr/w/Production, as of 2026-11:

* Abaca (production) queue: no daily quota, jobs up to 24 h at the lowest priority, no advance
  reservations. Workers there run at any time.
* Default queue: on working days from 09:00 to 19:00 (Paris time) usage is capped per cluster and jobs
  must not cross 09:00 or 19:00. Workers use the default queue only outside that time, with a walltime that
  ends at least SUBMIT_MARGIN before the next 09:00 of a working day. A waiting job that could still cross it
  is cancelled. Public holidays are treated as working days, which is the stricter reading.
* Besteffort queue: jobs run on idle resources and are killed when others need them. Staff approved up to
  12 besteffort jobs at once for this project (Limits.besteffort). Used on the default-queue clusters in
  restricted time.

POOLS lists the GPUs a worker can use: NVIDIA, x86-64, bfloat16 (Ampere or newer), 24 GB or more,
from the Grid'5000 reference API. The LFM3-VL-2B weights are about 5 GB; the worker sizes its batches
to the GPU memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")
DAY_START = time(9)
DAY_END = time(19)
WORKER_WALLTIME = timedelta(hours=4)
MIN_WALLTIME = timedelta(hours=1)
SUBMIT_MARGIN = timedelta(minutes=30)  # a default-queue job is submitted to end this long before 09:00
CANCEL_MARGIN = timedelta(
    minutes=10
)  # a waiting default-queue job is cancelled this long before it could cross


@dataclass(frozen=True)
class Pool:
    """The GPUs of one cluster: `queue` is "abaca" (production clusters) or "default" (the others)."""

    site: str
    cluster: str
    gpu: str
    memory_gb: int
    queue: str
    exotic: bool = False


@dataclass(frozen=True)
class Limits:
    """Caps on this project's jobs (running and waiting), and on how far ahead the queues are filled."""

    abaca: int = 128
    besteffort: int = 12
    default: int = 48
    waiting_per_cluster: int = 2  # jobs waiting at once on one cluster, so the queues are not flooded
    shards_per_worker: int = 10  # no new worker unless the work left gives each worker this many shards
    queue_depth: int = 12  # shards queued on a site per running worker: a full batch and the next one

    def cap(self, kind: str) -> int:
        """The cap of queue `kind`: "abaca", "besteffort" or "default"."""
        return getattr(self, kind)


POOLS: tuple[Pool, ...] = (
    Pool("nancy", "granite", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("grenoble", "vercors18", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("sophia", "esterel45", "RTX PRO 6000 Blackwell", 96, "abaca"),
    Pool("rennes", "abacus27", "H100 NVL", 94, "abaca"),
    Pool("sophia", "musa", "H100 NVL", 94, "abaca"),
    Pool("sophia", "esterel42", "H100 NVL", 94, "abaca"),
    Pool("sophia", "esterel37", "A100 80GB PCIe", 80, "abaca"),
    Pool("sophia", "esterel38", "A100 80GB PCIe", 80, "abaca"),
    Pool("grenoble", "vercors14", "RTX 6000 Ada", 48, "abaca"),
    Pool("grenoble", "vercors13", "RTX A6000", 48, "abaca"),
    Pool("sophia", "esterel17", "RTX A6000", 48, "abaca"),
    Pool("grenoble", "kinovis", "L40S", 45, "abaca"),
    Pool("grenoble", "vercors17", "L40S", 45, "abaca"),
    Pool("grenoble", "vercors9", "RTX A5000", 24, "abaca"),
    Pool("grenoble", "vercors10", "RTX A5000", 24, "abaca"),
    Pool("grenoble", "vercors16", "L4", 24, "abaca"),
    Pool("rennes", "abacus3", "RTX A5000", 24, "abaca"),
    Pool("rennes", "abacus10", "RTX A5000", 24, "abaca"),
    Pool("rennes", "abacus11", "RTX A5000", 24, "abaca"),
    Pool("nancy", "gres", "L40S", 45, "abaca"),
    Pool("rennes", "abacus26", "L40S", 45, "abaca"),
    Pool("rennes", "abacus29", "L40S", 45, "abaca"),
    Pool("sophia", "esterel43", "L40S", 45, "abaca"),
    Pool("sophia", "esterel44", "L40S", 45, "abaca"),
    Pool("sophia", "esterel41", "L40", 45, "abaca"),
    Pool("nancy", "gruss", "A40", 45, "abaca"),
    Pool("rennes", "abacus4", "A40", 45, "abaca"),
    Pool("rennes", "abacus22", "A40", 45, "abaca"),
    Pool("rennes", "abacus25", "A40", 45, "abaca"),
    Pool("sophia", "esterel33", "A40", 45, "abaca"),
    Pool("sophia", "esterel34", "A40", 45, "abaca"),
    Pool("sophia", "esterel35", "A40", 45, "abaca"),
    Pool("sophia", "esterel39", "A40", 45, "abaca"),
    Pool("sophia", "esterel40", "A40", 45, "abaca"),
    Pool("nancy", "grat", "A100-SXM4-40GB", 40, "abaca"),
    Pool("rennes", "abacus21", "A100-PCIE-40GB", 40, "abaca"),
    Pool("sophia", "esterel36", "A100-PCIE-40GB", 40, "abaca"),
    Pool("lille", "chicoree", "H200 NVL", 140, "default", exotic=True),
    Pool("nantes", "ecotaxe", "A100 80GB PCIe", 80, "default", exotic=True),
    Pool("lille", "chuc", "A100-SXM4-40GB", 40, "default"),
    Pool("lyon", "sirius", "A100-SXM4-40GB", 40, "default", exotic=True),
    Pool("nancy", "grouille", "A100-PCIE-40GB", 40, "default", exotic=True),
)


# The production queue only, no default queue and no besteffort: the safest use of Grid'5000 here. Up to 100
# caption workers, so the embedding jobs and the rest stay within the 128 Abaca jobs of the policy.
ABACA_POOLS: tuple[Pool, ...] = tuple(p for p in POOLS if p.queue == "abaca")
ABACA_LIMITS = Limits(abaca=100, default=0, besteffort=0)


def pool(site: str, cluster: str) -> Pool | None:
    """The pool of a cluster, or None when it has none."""
    return next((p for p in POOLS if (p.site, p.cluster) == (site, cluster)), None)


def restricted(now: datetime) -> bool:
    """Whether `now` is in the default queue's restricted time: working days, 09:00 to 19:00, Paris."""
    local = now.astimezone(PARIS)
    return local.weekday() < 5 and DAY_START <= local.time() < DAY_END


def next_restricted_start(now: datetime) -> datetime:
    """The first 09:00 of a working day after `now`, in Paris time."""
    local = now.astimezone(PARIS)
    day = local.date() if local.time() < DAY_START else local.date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, DAY_START, tzinfo=PARIS)


def default_walltime(now: datetime) -> timedelta | None:
    """The walltime of a default-queue worker submitted now, or None when none may be submitted."""
    if restricted(now):
        return None
    left = next_restricted_start(now) - now.astimezone(PARIS) - SUBMIT_MARGIN
    walltime = min(WORKER_WALLTIME, timedelta(minutes=int(left.total_seconds() // 60)))
    return walltime if walltime >= MIN_WALLTIME else None


def queue_for(target: Pool, now: datetime) -> tuple[str, timedelta]:
    """The queue and walltime of a worker submitted now on `target`."""
    if target.queue == "abaca":
        return "abaca", WORKER_WALLTIME
    walltime = default_walltime(now)
    return ("besteffort", WORKER_WALLTIME) if walltime is None else ("default", walltime)


def must_cancel(kind: str, walltime: timedelta, now: datetime) -> bool:
    """Whether a waiting job of queue `kind` must be cancelled: a default-queue job that could cross 09:00."""
    if kind != "default":
        return False
    return restricted(now) or now + walltime > next_restricted_start(now) - CANCEL_MARGIN


def queue_kind(oar_queue: str) -> str:
    """The queue kind: "default", "besteffort" or "abaca" (abaca, production and p1 to p4)."""
    return oar_queue if oar_queue in ("default", "besteffort") else "abaca"
