import hashlib
import json
import shlex
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import abaca
from tools.abaca import Gpu, Job, Pacer, StagingError

BASE_GPU = Gpu("nancy", "granite", 97887, "n1", False, True, 8, 0)


def core(
    node: str,
    gpu: str,
    cluster: str = "granite",
    *,
    busy: bool = False,
    state: str = "Alive",
    max_walltime: int = 0,
) -> str:
    """Return one ``oarnodes`` record: a CPU core of a GPU node."""
    lines = [f"network_address: {node}", f"state: {state}"]
    if busy:
        lines.append("jobs: 7116602")
    props = {
        "cluster": cluster,
        "gpu_model": "RTX PRO 6000",
        "gpu": gpu,
        "gpu_mem": "97887",
        "nodeset": cluster,
        "drain": "NO",
        "maintenance": "NO",
        "max_walltime": str(max_walltime),
    }
    lines.append("properties: " + ", ".join(f"{k}={v}" for k, v in props.items()))
    return "\n".join(lines) + "\n"


def gpu_cores(
    node: str,
    gpu: str,
    count: int = 8,
    *,
    busy: bool = False,
    cluster: str = "granite",
    state: str = "Alive",
) -> list[str]:
    """Return ``count`` core records of one GPU."""
    return [core(node, gpu, cluster, busy=busy, state=state) for _ in range(count)]


def gpu(**changes: object) -> Gpu:
    """Return a usable Nancy GPU, with ``changes`` applied."""
    return replace(BASE_GPU, **changes)


def completed(stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], 0, stdout=stdout, stderr=stderr)


def test_parse_gpus_counts_gpus_not_core_records() -> None:
    records = gpu_cores("n1", "1", busy=True) + gpu_cores("n1", "2")
    gpus = abaca.parse_gpus("\n".join(records), "nancy", nodesets={"granite"})
    assert gpus == [
        Gpu("nancy", "granite", 97887, "n1", True, True, 8, 0),
        Gpu("nancy", "granite", 97887, "n1", False, True, 8, 0),
    ]


def test_parse_gpus_skips_other_nodesets_and_marks_dead_gpus() -> None:
    dead = gpu_cores("n1", "1", state="Dead")
    other = gpu_cores("n2", "2", cluster="graphique")
    gpus = abaca.parse_gpus("\n".join(dead + other), "nancy", nodesets={"granite"})
    assert gpus == [
        Gpu("nancy", "granite", 97887, "n1", False, False, 0, 0),
    ]


def test_usable_needs_a_free_gpu_with_room_and_walltime() -> None:
    assert abaca.usable(gpu(), min_mem_mb=0, walltime_s=3600)
    assert not abaca.usable(gpu(busy=True), min_mem_mb=0, walltime_s=3600)
    assert not abaca.usable(gpu(alive=False), min_mem_mb=0, walltime_s=3600)
    assert not abaca.usable(gpu(cluster="grele"), min_mem_mb=0, walltime_s=3600)
    assert not abaca.usable(gpu(gpu_mem_mb=8000), min_mem_mb=16000, walltime_s=3600)
    assert not abaca.usable(gpu(free_cores=7), min_mem_mb=0, walltime_s=3600)
    assert not abaca.usable(gpu(max_walltime_s=3600), min_mem_mb=0, walltime_s=7200)
    assert abaca.usable(gpu(max_walltime_s=0), min_mem_mb=0, walltime_s=7200)


def test_compatible_clusters_lists_every_usable_cluster_of_the_site() -> None:
    gpus = [
        gpu(cluster="gruss"),
        gpu(cluster="granite"),
        gpu(cluster="grele"),
        gpu(cluster="gres", busy=True),
        gpu(site="rennes", cluster="abacus30"),
    ]
    assert abaca.compatible_clusters(gpus, "nancy", 0, 3600) == ["granite", "gruss"]


def test_plan_spreads_jobs_over_sites_by_usable_gpus() -> None:
    gpus = [gpu(), gpu(), gpu(site="rennes", cluster="abacus30")]
    assert abaca.plan(gpus, 5) == {"nancy": 2, "rennes": 1}
    assert abaca.plan(gpus, 0) == {}


def test_oarsub_line_names_every_compatible_cluster_never_a_single_pin() -> None:
    job = Job("embed", "1:00", "bash run.sh", {"SHARD_INDEX": "3", "NOTE": "a b"})
    line = abaca.oarsub_line(["granite", "gruss"], job)
    assert line.startswith("mkdir -p $HOME/jobs && oarsub -q abaca -n embed ")
    assert "-p \"cluster IN ('granite', 'gruss')\"" in line
    assert "-l gpu=1,walltime=1:00" in line
    assert shlex.split(line)[-1] == "NOTE='a b' SHARD_INDEX=3 bash run.sh"
    assert "cluster='" not in line


def test_walltime_seconds_reads_hours_minutes_and_seconds() -> None:
    assert abaca.walltime_seconds("1:00") == 3600
    assert abaca.walltime_seconds("0:30:15") == 1815


def test_launch_submits_each_shard_on_the_compatible_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []
    records = gpu_cores("n1", "1") + gpu_cores("n1", "2") + gpu_cores("n2", "3")
    text = "\n".join(records)

    def fake_ssh(_site: str, command: str) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command.startswith("oarnodes"):
            return completed(stdout=text)
        return completed(stdout=f"OAR_JOB_ID={7120000 + len(commands)}\n")

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    job_spec = Job("embed", "1:00", "bash run.sh")
    assert abaca.launch(["nancy"], jobs=2, job=job_spec) == [7120002, 7120003]
    assert "-n embed-0" in commands[1]
    assert "SHARD_COUNT=2 SHARD_INDEX=0" in commands[1]
    assert "SHARD_COUNT=2 SHARD_INDEX=1" in commands[2]
    assert "cluster IN ('granite')" in commands[1]


def job(job_id: int, name: str, state: str, submitted: int) -> dict[str, object]:
    return {"id": job_id, "name": name, "state": state, "submission_time": submitted}


def test_relaunch_stale_cancels_old_waiting_jobs_and_resubmits_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = json.dumps({"1": job(1, "embed-0", "Waiting", 1)})
    text = "\n".join(gpu_cores("n1", "1") + gpu_cores("n1", "2"))
    commands: list[str] = []

    def fake_ssh(_site: str, command: str) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command.startswith("oarstat"):
            return completed(stdout=listing)
        if command.startswith("oarnodes"):
            return completed(stdout=text)
        return completed(stdout="OAR_JOB_ID=7120009\n")

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    job_spec = Job("embed", "1:00", "bash run.sh")
    assert abaca.relaunch_stale(["nancy"], "embed", job_spec, 540.0) == [7120009]
    assert "oardel 1" in commands


def test_relaunch_stale_does_nothing_when_no_job_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []

    def fake_ssh(_site: str, command: str) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return completed(stdout="{}")

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    job_spec = Job("embed", "1:00", "bash run.sh")
    assert abaca.relaunch_stale(["nancy"], "embed", job_spec, 540.0) == []
    assert all(not command.startswith("oarsub") for command in commands)


def test_cancel_stale_cancels_only_old_waiting_jobs_with_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = json.dumps(
        {
            "1": job(1, "embed-0", "Waiting", 100),
            "2": job(2, "embed-1", "Running", 100),
            "3": job(3, "embed-2", "Waiting", 990),
            "4": job(4, "other-team", "Waiting", 100),
        }
    )
    commands: list[str] = []

    def fake_ssh(_site: str, command: str) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return completed(stdout=listing)

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    assert abaca.cancel_stale("nancy", "embed", max_wait_s=540.0, now=1000.0) == [1]
    assert commands[1:] == ["oardel 1"]


QUOTA_OVER = """\
Disk quotas for user nflandre (uid 22441):
     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace
        nfs:/export/home
                 83346M* 24415M  97657M   6days    354k       0  10000k
"""
QUOTA_UNDER = """\
Disk quotas for user nflandre (uid 22441):
     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace
        nfs:/export/home
                 23530M  24415M  97657M            9696       0  10000k
"""


def test_parse_quota_reads_used_and_soft_limit_in_mb() -> None:
    over = abaca.parse_quota(QUOTA_OVER)
    assert over == abaca.Quota(83346, 24415, over_soft=True)
    under = abaca.parse_quota(QUOTA_UNDER)
    assert under == abaca.Quota(23530, 24415, over_soft=False)


def test_assert_room_refuses_to_go_over_the_soft_limit() -> None:
    quota = abaca.Quota(23530, 24415, over_soft=False)
    abaca.assert_room(quota, need_mb=800)
    with pytest.raises(abaca.QuotaError, match="soft"):
        abaca.assert_room(quota, need_mb=900)
    in_grace = abaca.Quota(100, 24415, over_soft=True)
    with pytest.raises(abaca.QuotaError, match="soft"):
        abaca.assert_room(in_grace, need_mb=1)


def test_read_quota_queries_the_frontend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(abaca, "_ssh", lambda _s, _c: completed(stdout=QUOTA_UNDER))
    assert abaca.read_quota("sophia").used_mb == 23530


def test_scratch_dir_is_removed_even_when_the_job_fails(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    with abaca.scratch_dir(scratch) as path:
        (path / "shard.bin").write_bytes(b"x")
        assert path.is_dir()
    assert not scratch.exists()

    def boom() -> None:
        message = "boom"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="boom"), abaca.scratch_dir(scratch):
        boom()
    assert not scratch.exists()


def test_gather_pulls_each_site_into_the_destination_frontend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_ssh(site: str, command: str) -> subprocess.CompletedProcess[str]:
        calls.append((site, command))
        return completed()

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    abaca.gather(["nancy", "rennes"], "sophia", "out/run", "out/all")
    assert calls == [
        ("sophia", abaca.gather_line("nancy", "out/run", "out/all")),
        ("sophia", abaca.gather_line("rennes", "out/run", "out/all")),
    ]


def test_gather_removes_each_source_only_after_a_verified_pull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_ssh(site: str, command: str) -> subprocess.CompletedProcess[str]:
        calls.append((site, command))
        return completed()

    monkeypatch.setattr(abaca, "_ssh", fake_ssh)
    abaca.gather(["nancy"], "sophia", "out/run", "out/all", remove_source=True)
    assert calls == [
        ("sophia", abaca.gather_line("nancy", "out/run", "out/all")),
        ("nancy", "rm -rf out/run"),
    ]


def test_gather_keeps_the_source_when_a_pull_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def failing(site: str, command: str) -> subprocess.CompletedProcess[str]:
        calls.append((site, command))
        return subprocess.CompletedProcess([], 23, stdout="", stderr="link down")

    monkeypatch.setattr(abaca, "_ssh", failing)
    with pytest.raises(RuntimeError, match="link down"):
        abaca.gather(["nancy"], "sophia", "out/run", "out/all", remove_source=True)
    assert all(not command.startswith("rm") for _site, command in calls)


def test_gather_refuses_to_remove_an_unsafe_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(abaca, "_ssh", lambda _s, _c: completed())
    with pytest.raises(ValueError, match="unsafe"):
        abaca.gather(["nancy"], "sophia", "../etc", "out/all", remove_source=True)


def test_submit_returns_the_job_id_and_fails_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def accepted(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return completed(stdout="OAR_JOB_ID=7120001\n")

    monkeypatch.setattr(abaca.subprocess, "run", accepted)
    assert abaca.submit("nancy", "oarsub ...") == 7120001

    def refused(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return completed(stderr="refused")

    monkeypatch.setattr(abaca.subprocess, "run", refused)
    with pytest.raises(RuntimeError, match="refused"):
        abaca.submit("nancy", "oarsub ...")


def test_stage_file_copies_once_and_keeps_a_matching_copy(tmp_path: Path) -> None:
    source = tmp_path / "env.tar"
    source.write_bytes(b"archive")
    digest = hashlib.sha256(b"archive").hexdigest()
    dest = tmp_path / "tmp" / "env.tar"
    assert abaca.stage_file(source, dest, digest) == dest
    # The matching copy is kept: the source is not read again.
    source.write_bytes(b"changed")
    assert abaca.stage_file(source, dest, digest) == dest
    assert dest.read_bytes() == b"archive"


def test_stage_file_rejects_a_corrupt_copy_and_leaves_no_partial_file(
    tmp_path: Path,
) -> None:
    source = tmp_path / "env.tar"
    source.write_bytes(b"corrupt")
    dest = tmp_path / "env.tar.copy"
    with pytest.raises(StagingError, match="SHA-256"):
        abaca.stage_file(source, dest, hashlib.sha256(b"archive").hexdigest())
    assert not dest.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_stage_file_replaces_a_stale_copy(tmp_path: Path) -> None:
    source = tmp_path / "env.tar"
    source.write_bytes(b"archive")
    dest = tmp_path / "env.tar.copy"
    dest.write_bytes(b"stale")
    digest = hashlib.sha256(b"archive").hexdigest()
    assert abaca.stage_file(source, dest, digest) == dest
    assert dest.read_bytes() == b"archive"


def test_shard_ranges_cover_every_item_once_and_never_leave_a_shard_empty() -> None:
    assert [list(r) for r in abaca.shard_ranges(10, 3)] == [
        [0, 1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ]
    assert abaca.shard_ranges(2, 5) == [range(1), range(1, 2)]
    assert abaca.shard_ranges(0, 3) == []


def test_run_shards_skips_finished_shards_after_a_restart(tmp_path: Path) -> None:
    state = tmp_path / "state"
    ran: list[int] = []

    def fail_on_two(shard: int) -> None:
        if shard == 2:
            message = "killed"
            raise RuntimeError(message)
        ran.append(shard)

    with pytest.raises(RuntimeError, match="killed"):
        abaca.run_shards(state, shards=4, work=fail_on_two)
    assert ran == [0, 1]
    assert abaca.pending_shards(state, shards=4) == [2, 3]

    ran.clear()
    assert abaca.run_shards(state, shards=4, work=ran.append) == [2, 3]
    assert ran == [2, 3]
    assert abaca.pending_shards(state, shards=4) == []


def test_pacer_allows_at_most_the_budget_per_window() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    pacer = Pacer(calls_per_window=2, window_s=10.0, clock=lambda: now[0], sleep=sleep)
    pacer.wait()
    pacer.wait()
    assert slept == []
    pacer.wait()
    assert slept == [10.0]
    assert now[0] == 10.0


def test_backoff_doubles_then_caps_and_honours_retry_after() -> None:
    doubling = [abaca.backoff_s(n, base=1.0, cap=8.0) for n in range(5)]
    assert doubling == [1.0, 2.0, 4.0, 8.0, 8.0]
    assert abaca.backoff_s(0, retry_after=30.0, base=1.0, cap=8.0) == 30.0


class HubError(Exception):
    """An error carrying an HTTP response, as huggingface_hub raises them."""

    def __init__(self, status: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        headers = {"Retry-After": retry_after} if retry_after else {}
        self.response = SimpleNamespace(status_code=status, headers=headers)


def test_with_backoff_retries_rate_limits_and_reraises_other_errors() -> None:
    slept: list[float] = []
    responses: list[Exception | str] = [
        HubError(429),
        HubError(429, retry_after="30"),
        "ok",
    ]

    def call() -> str:
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    assert abaca.with_backoff(call, attempts=5, sleep=slept.append) == "ok"
    assert slept == [1.0, 30.0]

    def broken() -> str:
        message = "not a rate limit"
        raise ValueError(message)

    with pytest.raises(ValueError, match="not a rate limit"):
        abaca.with_backoff(broken, attempts=5, sleep=slept.append)

    def always_limited() -> str:
        raise HubError(429)

    with pytest.raises(HubError, match="429"):
        abaca.with_backoff(always_limited, attempts=2, sleep=slept.append)
