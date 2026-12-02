"""OAR, the batch scheduler of Grid'5000: the jobs of this user, and the submissions of this project.

Job names carry the role of a job: gcap-<cluster> (a caption worker on <cluster>), gprep (prepares the caption
environment of a site), gdisp (the dispatcher). Logs go to ~/georeset-work/logs/<job id>.{out,err}.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from dataclasses import dataclass
from datetime import timedelta

from georeset_photos.g5k.policy import Pool, queue_kind

WORKER = "gcap"
PREPARE = "gprep"
DISPATCHER = "gdisp"
LOGS = "georeset-work/logs"
WAITING_STATES = frozenset({"Waiting", "toLaunch", "Hold", "toAckReservation"})
ROLES = {PREPARE: "prepare", DISPATCHER: "dispatcher"}
PREPARE_WALLTIME = timedelta(hours=1)
DISPATCHER_WALLTIME = timedelta(hours=12)
DISPATCH_SCRIPT = "bash georeset/scripts/g5k/dispatch.sh"


@dataclass(frozen=True)
class Job:
    """One OAR job, as `oarstat -u -J` shows it."""

    id: str
    name: str
    state: str
    queue: str  # "abaca", "default" or "besteffort"
    walltime_s: int

    @property
    def role(self) -> str | None:
        """The role: "worker", "prepare", "dispatcher", or None for a job of another project."""
        if self.name.startswith(f"{WORKER}-"):
            return "worker"
        return ROLES.get(self.name)

    @property
    def cluster(self) -> str | None:
        """The cluster of a worker, from its name."""
        return self.name.removeprefix(f"{WORKER}-") if self.role == "worker" else None

    @property
    def waiting(self) -> bool:
        """Whether the job has not started yet."""
        return self.state in WAITING_STATES


def parse_jobs(text: str) -> list[Job]:
    """The jobs in the output of `oarstat -u -J`."""
    raw = json.loads(text) if text.strip() else {}
    return [
        Job(
            job_id,
            job.get("name") or "",
            job["state"],
            queue_kind(job["queue"]),
            int(job.get("walltime") or 0),
        )
        for job_id, job in raw.items()
    ]


def _walltime(walltime: timedelta) -> str:
    minutes = int(walltime.total_seconds() // 60)
    return f"{minutes // 60}:{minutes % 60:02d}"


def _queue(kind: str) -> list[str]:
    """The queue option; besteffort is a queue too (some clusters refuse `-t besteffort`)."""
    return ["-q", kind]


def _logs() -> list[str]:
    return ["-O", f"{LOGS}/%jobid%.out", "-E", f"{LOGS}/%jobid%.err"]


def worker_command(target: Pool, kind: str, walltime: timedelta, command: str) -> list[str]:
    """Oarsub arguments for one caption worker: one GPU of `target`, in queue `kind`."""
    exotic = ["-t", "exotic"] if target.exotic else []
    return [
        "oarsub",
        *_queue(kind),
        *exotic,
        "-n",
        f"{WORKER}-{target.cluster}",
        "-p",
        f"cluster='{target.cluster}'",
        "-l",
        f"gpu=1,walltime={_walltime(walltime)}",
        *_logs(),
        command,
    ]


def prepare_command(kind: str, walltime: timedelta, command: str) -> list[str]:
    """Oarsub arguments for the job that prepares a site: one CPU node, in queue `kind`."""
    return [
        "oarsub",
        *_queue(kind),
        "-n",
        PREPARE,
        "-p",
        "gpu_count=0",
        "-l",
        f"host=1,walltime={_walltime(walltime)}",
        *_logs(),
        command,
    ]


def dispatcher_command(after: str | None = None) -> list[str]:
    """Oarsub arguments for a dispatcher: a few cores of an Abaca CPU node, once job `after` (if any) ends."""
    return [
        "oarsub",
        "-q",
        "abaca",
        *(["-a", after] if after else []),
        "-n",
        DISPATCHER,
        "-p",
        "gpu_count=0",
        "-l",
        f"core=4,walltime={_walltime(DISPATCHER_WALLTIME)}",
        *_logs(),
        DISPATCH_SCRIPT,
    ]


def submitted_id(output: str) -> str | None:
    """The id of the job that `oarsub` printed, or None when it refused the job."""
    match = re.search(r"OAR_JOB_ID=(\d+)", output)
    return match.group(1) if match else None


def main() -> None:
    """Print the oarsub command of a dispatcher, after job $1 if given (scripts/g5k/start.sh, dispatch.sh)."""
    print(shlex.join(dispatcher_command(sys.argv[1] if len(sys.argv) > 1 else None)))


if __name__ == "__main__":
    main()
