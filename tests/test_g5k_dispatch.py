import itertools
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fakes import FakeHub

from georeset_photos.g5k import dispatch, models, policy
from georeset_photos.g5k.dispatch import Dispatcher, GridError
from georeset_photos.g5k.oar import Job
from georeset_photos.g5k.policy import PARIS, Limits, Pool
from georeset_photos.g5k.worksite import WorkSite

NOW = datetime(2026, 11, 17, 22, 0, tzinfo=PARIS)
GRES = Pool("nancy", "gres", "L40S", 45, "abaca")
MUSA = Pool("sophia", "musa", "H100", 94, "abaca")
LIMITS = Limits(abaca=4, besteffort=0, default=0, waiting_per_cluster=1, shards_per_worker=1, queue_depth=1)
ITEMS = ["flickr/shard-00000.parquet", "flickr/shard-00001.parquet", "mapillary/shard-00000.parquet"]


class FakeGrid:
    """Sites as local work folders, and an OAR that records jobs. `down` sites raise GridError."""

    def __init__(self, root: Path, sites=("nancy", "sophia")) -> None:
        self.root = root
        self.jobs: dict[str, dict[str, Job]] = {site: {} for site in sites}
        self.ids = itertools.count(100)
        self.submitted: list[tuple[str, list[str]]] = []
        self.cancelled: list[tuple[str, list[str]]] = []
        self.pushed: list[str] = []
        self.down: set[str] = set()
        self.refuse = False

    def site(self, name: str) -> WorkSite:
        return WorkSite(self.root / name / "georeset-work")

    def _up(self, name: str) -> None:
        if name in self.down:
            raise GridError(f"{name} is down")

    def snapshot(self, name):
        self._up(name)
        return self.site(name).snapshot(), list(self.jobs[name].values())

    def worksite(self, name, command, payload):
        self._up(name)
        site = self.site(name)
        return {
            "enqueue": site.enqueue,
            "dequeue": site.dequeue,
            "remove-outbox": site.remove_outbox,
            "reclaim": lambda live: site.reclaim(set(live)),
        }[command](payload)

    def submit(self, name, argv):
        self._up(name)
        self.submitted.append((name, argv))
        if self.refuse:
            return None
        job_id = str(next(self.ids))
        role = argv[argv.index("-n") + 1]
        self.jobs[name][job_id] = Job(job_id, role, "Waiting", "abaca", 3600)
        return job_id

    def cancel(self, name, ids):
        self._up(name)
        self.cancelled.append((name, ids))
        for job_id in ids:
            self.jobs[name].pop(job_id)

    def pull_outbox(self, name, dest):
        self._up(name)
        for item in self.site(name).snapshot()["outbox"]:
            target = dest / item
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.site(name).outbox_file(item).read_bytes())

    def push_code(self, name, source):
        self.pushed.append(name)

    def start(self, name, job_id, state="Running"):
        job = self.jobs[name][job_id]
        self.jobs[name][job_id] = Job(job.id, job.name, state, job.queue, job.walltime_s)

    def end(self, name, job_id):
        self.jobs[name].pop(job_id)

    def ready(self, name, fingerprint="fp"):
        root = self.site(name).root
        root.mkdir(parents=True, exist_ok=True)
        (root / "READY").write_text(fingerprint)


@pytest.fixture
def grid(tmp_path):
    grid = FakeGrid(tmp_path / "sites")
    grid.ready("nancy")
    grid.ready("sophia")
    return grid


def make(grid, tmp_path, hub=None, *, finished=(), pools=(GRES, MUSA)):
    return Dispatcher(
        grid,
        hub or FakeHub(tmp_path / "hub"),
        ITEMS,
        set(finished),
        stage=tmp_path / "stage",
        fingerprint="fp",
        code_commit="abc",
        limits=LIMITS,
        pools=pools,
        profile=models.PROFILES["gemma"],
    )


def workers(grid, site):
    return [job_id for job_id, job in grid.jobs[site].items() if job.role == "worker"]


def test_a_cycle_submits_one_worker_per_cluster_with_its_budget(grid, tmp_path):
    make(grid, tmp_path).cycle(NOW)
    assert [(site, argv[argv.index("-n") + 1]) for site, argv in grid.submitted] == [
        ("nancy", "gcap-gres"),
        ("sophia", "gcap-musa"),
    ]
    assert grid.submitted[0][1][-1] == "bash georeset/scripts/g5k/caption_worker.sh 220 abc gemma"


def test_running_workers_get_shards_in_their_site_queue(grid, tmp_path):
    dispatcher = make(grid, tmp_path)
    dispatcher.cycle(NOW)
    grid.start("nancy", workers(grid, "nancy")[0])
    dispatcher.cycle(NOW)
    assert grid.site("nancy").snapshot()["queue"] == ITEMS[:1]


def test_outbox_captions_reach_the_hub_in_one_commit_and_leave_the_site(grid, tmp_path):
    hub = FakeHub(tmp_path / "hub")
    dispatcher = make(grid, tmp_path, hub)
    site = grid.site("nancy")
    site.enqueue(ITEMS[:2])
    for _ in range(2):
        site.complete("1", site.claim("1"), lambda p: p.write_text("rows"))
    dispatcher.cycle(NOW)
    dispatcher.publish()
    assert {path for path, _ in hub.uploads} == {
        "captions/gemma-4-E4B-it/flickr/shard-00000.parquet",
        "captions/gemma-4-E4B-it/flickr/shard-00001.parquet",
    }
    assert len({message for _, message in hub.uploads}) == 1
    assert site.snapshot()["outbox"] == []
    assert dispatcher.finished == set(ITEMS[:2])
    assert not any((tmp_path / "stage").rglob("*.parquet"))


def test_publish_waits_for_the_interval(grid, tmp_path):
    hub = FakeHub(tmp_path / "hub")
    dispatcher = make(grid, tmp_path, hub)
    site = grid.site("nancy")
    site.enqueue(ITEMS[:1])
    site.complete("1", site.claim("1"), lambda p: p.write_text("rows"))
    dispatcher.cycle(NOW)
    assert hub.uploads == []
    dispatcher.cycle(NOW + timedelta(seconds=dispatch.PUBLISH_S))
    assert len(hub.uploads) == 1


def test_publish_with_nothing_staged_commits_nothing(grid, tmp_path):
    hub = FakeHub(tmp_path / "hub")
    make(grid, tmp_path, hub).publish()
    assert hub.uploads == []


def test_large_publishes_are_split_into_several_commits(grid, tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, "COMMIT_FILES", 2)
    hub = FakeHub(tmp_path / "hub")
    dispatcher = make(grid, tmp_path, hub)
    site = grid.site("nancy")
    site.enqueue(ITEMS)
    for _ in range(3):
        site.complete("1", site.claim("1"), lambda p: p.write_text("rows"))
    dispatcher.cycle(NOW)
    dispatcher.publish()
    assert len({message for _, message in hub.uploads}) == 2


def test_the_cycle_reports_done_once_every_caption_is_on_the_hub(grid, tmp_path):
    assert make(grid, tmp_path, finished=ITEMS).cycle(NOW)
    assert grid.submitted == []


def test_a_site_that_does_not_answer_is_left_out(grid, tmp_path):
    grid.down.add("sophia")
    make(grid, tmp_path).cycle(NOW)
    assert [site for site, _ in grid.submitted] == ["nancy"]


def test_a_failed_submission_does_not_stop_the_cycle(grid, tmp_path, monkeypatch):
    dispatcher = make(grid, tmp_path)

    def fail(name, argv):
        raise GridError("no resources")

    monkeypatch.setattr(grid, "submit", fail)
    dispatcher.cycle(NOW)
    assert "nancy/gres" in dispatcher.blocked


def test_a_refused_submission_is_not_tracked_and_blocks_its_cluster_for_a_while(grid, tmp_path):
    grid.refuse = True
    dispatcher = make(grid, tmp_path)
    dispatcher.cycle(NOW)
    assert dispatcher.tracked == {}
    assert dispatcher.blocked == {
        "nancy/gres": NOW + dispatch.REFUSED_BLOCK,
        "sophia/musa": NOW + dispatch.REFUSED_BLOCK,
    }
    grid.submitted.clear()
    dispatcher.cycle(NOW + timedelta(minutes=1))
    assert grid.submitted == []


def test_a_cluster_whose_workers_end_twice_without_a_shard_is_blocked(grid, tmp_path):
    dispatcher = make(grid, tmp_path, pools=(GRES,))
    for _ in range(dispatch.MAX_FAILURES):
        dispatcher.cycle(NOW)
        job_id = workers(grid, "nancy")[0]
        grid.start("nancy", job_id)
        dispatcher.cycle(NOW)
        grid.end("nancy", job_id)
    for waiting in workers(grid, "nancy"):  # never started: no failure
        grid.end("nancy", waiting)
    grid.submitted.clear()
    dispatcher.cycle(NOW)
    assert grid.submitted == []
    dispatcher.cycle(NOW + dispatch.BLOCK + timedelta(seconds=1))
    assert len(grid.submitted) == 1


def test_a_worker_that_finished_shards_clears_the_failures(grid, tmp_path):
    dispatcher = make(grid, tmp_path, pools=(GRES,))
    dispatcher.cycle(NOW)
    job_id = workers(grid, "nancy")[0]
    grid.start("nancy", job_id)
    dispatcher.cycle(NOW)
    dispatcher.failures["nancy/gres"] = 1
    site = grid.site("nancy")
    site.complete(job_id, site.claim(job_id), lambda p: p.write_text("rows"))
    grid.end("nancy", job_id)
    dispatcher.cycle(NOW)
    assert dispatcher.failures["nancy/gres"] == 0


def test_a_worker_cancelled_before_it_started_is_no_failure(grid, tmp_path):
    dispatcher = make(grid, tmp_path, pools=(GRES,))
    dispatcher.cycle(NOW)
    grid.end("nancy", workers(grid, "nancy")[0])
    dispatcher.cycle(NOW)
    assert dispatcher.failures["nancy/gres"] == 0


def test_a_site_without_its_environment_is_prepared_and_blocked_after_a_failure(grid, tmp_path):
    (grid.site("sophia").root / "READY").unlink()
    dispatcher = make(grid, tmp_path, pools=(MUSA,))
    dispatcher.cycle(NOW)
    assert grid.submitted[0][1][-1] == "bash georeset/scripts/g5k/prepare.sh fp gemma"
    prepare_id = next(iter(grid.jobs["sophia"]))
    grid.end("sophia", prepare_id)
    grid.submitted.clear()
    dispatcher.cycle(NOW)
    assert grid.submitted == []
    dispatcher.cycle(NOW + dispatch.PREPARE_BLOCK + timedelta(seconds=1))
    assert len(grid.submitted) == 1


def test_waiting_workers_are_cancelled_once_the_work_is_done(grid, tmp_path):
    dispatcher = make(grid, tmp_path)
    dispatcher.cycle(NOW)
    dispatcher.finished |= set(ITEMS)
    assert dispatcher.cycle(NOW)
    assert sorted(site for site, _ in grid.cancelled) == ["nancy", "sophia"]


def test_reclaim_and_dequeue_are_sent_to_the_sites(grid, tmp_path):
    site = grid.site("sophia")
    site.enqueue(ITEMS[:2])
    taken = site.claim("55")
    make(grid, tmp_path).cycle(NOW)
    assert site.snapshot()["claimed"] == {}
    assert site.snapshot()["queue"] == [taken]  # given back now, taken back by the next cycle


def test_captions_already_on_the_hub_are_cleared_from_an_outbox(grid, tmp_path):
    site = grid.site("nancy")
    site.enqueue(ITEMS[:1])
    site.complete("1", site.claim("1"), lambda p: p.write_text("rows"))
    make(grid, tmp_path, finished=ITEMS[:1]).cycle(NOW)
    assert site.snapshot()["outbox"] == []


def test_push_code_reaches_every_site_but_the_own_one(grid, tmp_path):
    make(grid, tmp_path).push_code(Path("code"), own="nancy")
    assert grid.pushed == ["sophia"]


def test_run_cycles_until_done_and_publishes(grid, tmp_path):
    dispatcher = make(grid, tmp_path, finished=ITEMS)
    sleeps = []
    assert dispatch.run(dispatcher, lambda: NOW, sleeps.append, budget_s=60, poll_s=5) == 0
    assert sleeps == []


def test_run_stops_at_its_budget_with_the_handover_code(grid, tmp_path):
    dispatcher = make(grid, tmp_path)
    clock = iter([NOW, NOW, NOW + timedelta(seconds=30), NOW + timedelta(seconds=61)])
    sleeps = []
    assert dispatch.run(dispatcher, lambda: next(clock), sleeps.append, budget_s=60, poll_s=5) == 3
    assert sleeps == [5, 5]


def test_another_running_dispatcher_means_this_one_steps_aside(grid, tmp_path):
    grid.jobs["nancy"]["7"] = Job("7", "gdisp", "Running", "abaca", 3600)
    grid.jobs["nancy"]["8"] = Job("8", "gdisp", "Running", "abaca", 3600)
    dispatcher = make(grid, tmp_path)
    assert dispatcher.duplicate("nancy", "8")
    assert not dispatcher.duplicate("nancy", "7")
    assert not dispatcher.duplicate("sophia", "8")


def test_order_puts_the_sources_with_the_fewest_shards_left_first():
    shards = ["data/a/s1.parquet", "data/a/s2.parquet", "data/b/s1.parquet"]
    assert dispatch.order(shards, set()) == ["b/s1.parquet", "a/s1.parquet", "a/s2.parquet"]
    assert dispatch.order(shards, {"a/s1.parquet"}) == ["a/s2.parquet", "b/s1.parquet"]


def test_fingerprint_changes_with_the_environment_files(tmp_path):
    env = tmp_path / "scripts/g5k/caption-env"
    env.mkdir(parents=True)
    for name in models.PROFILES["gemma"].env_files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("a")
    first = dispatch.fingerprint(tmp_path, models.PROFILES["gemma"])
    (tmp_path / models.PROFILES["gemma"].env_files[0]).write_text("b")
    assert first != dispatch.fingerprint(tmp_path, models.PROFILES["gemma"])
    assert len(first) == 16


def test_ssh_grid_runs_each_operation_on_the_site_frontend(tmp_path):
    calls = []

    def runner(argv, stdin):
        calls.append((argv, stdin))
        if argv[-1].startswith("sh -c"):
            return '{"queue": [], "claimed": {}, "outbox": [], "stats": {}, "ready": null}\n@@\n{}'
        return "OAR_JOB_ID=12\n" if "oarsub" in argv[-1] else "[]"

    ssh = dispatch.SshGrid(runner)
    assert ssh.snapshot("rennes") == (
        {"queue": [], "claimed": {}, "outbox": [], "stats": {}, "ready": None},
        [],
    )
    assert calls[-1][0][0] == "ssh" and calls[-1][0][-2] == "rennes.grid5000.fr"
    assert ssh.worksite("rennes", "dequeue", ["a/b"]) == []
    assert calls[-1][1] == '["a/b"]'
    assert ssh.submit("rennes", ["oarsub", "-n", "x y"]) == "12"
    assert calls[-1][0][-1] == "oarsub -n 'x y'"
    ssh.cancel("rennes", ["1", "2"])
    assert calls[-1][0][-1] == "oardel 1 2"
    ssh.pull_outbox("rennes", tmp_path / "stage")
    assert calls[-1][0][0] == "rsync"
    ssh.push_code("rennes", tmp_path)
    assert calls[-2][0][-1] == "rennes.grid5000.fr:georeset/"
    assert calls[-1][0][-1] == "mkdir -p georeset-work/logs"


def test_ssh_grid_turns_a_failed_command_into_a_grid_error():
    def runner(argv, stdin):
        raise dispatch.subprocess.CalledProcessError(255, argv, "", "no route")

    with pytest.raises(GridError, match="no route"):
        dispatch.SshGrid(runner).cancel("rennes", ["1"])


def test_ssh_grid_reads_a_bad_snapshot_as_a_grid_error():
    with pytest.raises(GridError):
        dispatch.SshGrid(lambda argv, stdin: "garbage").snapshot("rennes")


def test_a_site_whose_outbox_cannot_be_pulled_keeps_its_captions(grid, tmp_path, monkeypatch):
    site = grid.site("nancy")
    site.enqueue(ITEMS[:1])
    site.complete("1", site.claim("1"), lambda p: p.write_text("rows"))
    dispatcher = make(grid, tmp_path)

    def fail(name, dest):
        raise GridError("rsync failed")

    monkeypatch.setattr(grid, "pull_outbox", fail)
    dispatcher.cycle(NOW)
    assert dispatcher.staged == {}
    assert site.snapshot()["outbox"] == ITEMS[:1]


def test_main_steps_aside_for_an_older_dispatcher(grid, tmp_path, monkeypatch):
    grid.jobs["nancy"]["7"] = Job("7", "gdisp", "Running", "abaca", 3600)
    _main_setup(grid, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        dispatch.main(_main_args(tmp_path, "8"))
    assert stop.value.code == 4
    assert grid.pushed == []


def test_main_pushes_the_code_and_runs_until_done(grid, tmp_path, monkeypatch):
    hub = _main_setup(grid, tmp_path, monkeypatch)
    (hub.root / "data/flickr").mkdir(parents=True)
    (hub.root / "data/flickr/shard-00000.parquet").write_text("x")
    (hub.root / "captions/gemma-4-E4B-it/flickr").mkdir(parents=True)
    (hub.root / "captions/gemma-4-E4B-it/flickr/shard-00000.parquet").write_text("x")
    with pytest.raises(SystemExit) as stop:
        dispatch.main(_main_args(tmp_path, "8"))
    assert stop.value.code == 0
    assert grid.pushed == ["sophia"]


def _main_setup(grid, tmp_path, monkeypatch):
    hub = FakeHub(tmp_path / "hub")
    (tmp_path / "hub").mkdir(exist_ok=True)
    monkeypatch.setattr(dispatch, "HfApi", lambda token: hub)
    monkeypatch.setattr(dispatch, "SshGrid", lambda: grid)
    monkeypatch.setattr(dispatch, "POOLS", (GRES, MUSA))
    code = tmp_path / "code"
    for name in models.PROFILES["gemma"].env_files:
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).write_text(name)
    return hub


def _main_args(tmp_path, job_id):
    return [
        "--model",
        "gemma",
        "--site",
        "nancy",
        "--job-id",
        job_id,
        "--budget-minutes",
        "1",
        "--code-dir",
        str(tmp_path / "code"),
        "--stage",
        str(tmp_path / "stage"),
        "--status",
        str(tmp_path / "status.json"),
    ]


def test_a_successful_preparation_unlocks_the_site(grid, tmp_path):
    (grid.site("sophia").root / "READY").unlink()
    dispatcher = make(grid, tmp_path, pools=(MUSA,))
    dispatcher.cycle(NOW)
    grid.end("sophia", next(iter(grid.jobs["sophia"])))
    grid.ready("sophia")
    grid.submitted.clear()
    dispatcher.cycle(NOW)
    assert dispatcher.blocked == {}
    assert [argv[argv.index("-n") + 1] for _, argv in grid.submitted] == ["gcap-musa"]


def test_each_cycle_writes_the_progress_report(grid, tmp_path):
    dispatcher = make(grid, tmp_path, finished=ITEMS[:1])
    dispatcher.items = ITEMS[1:]
    dispatcher.status_path = tmp_path / "status.json"
    dispatcher.cycle(NOW)
    dispatcher.cycle(NOW + timedelta(minutes=1))
    report = json.loads((tmp_path / "status.json").read_text())
    assert (report["done"], report["total"]) == (1, 3)
    assert report["workers"] == {"nancy/gres": [0, 1], "sophia/musa": [0, 1]}
    assert report["rate_per_hour"] == 0.0


def test_main_abaca_only_gives_the_dispatcher_the_production_pools_and_limits(grid, tmp_path, monkeypatch):
    _main_setup(grid, tmp_path, monkeypatch)
    monkeypatch.setattr(dispatch, "ABACA_POOLS", (GRES,))
    seen = []

    class Spy(Dispatcher):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(dispatch, "Dispatcher", Spy)
    with pytest.raises(SystemExit):
        dispatch.main([*_main_args(tmp_path, "8"), "--abaca-only"])
    assert seen[0]["pools"] == (GRES,)
    assert seen[0]["limits"] == policy.ABACA_LIMITS


def test_work_items_of_an_embedding_profile_are_the_single_caption_files(hub_root, write_table):
    profile = next(p for p in models.PROFILES.values() if p.items != "data")
    write_table(hub_root / f"{profile.items}/flickr/shard-00003.parquet", {"photo_id": ["3"]})
    write_table(hub_root / f"{profile.items}/flickr/shards-00000-00002.parquet", {"photo_id": ["0"]})
    assert dispatch.work_items(FakeHub(hub_root), profile) == [f"{profile.items}/flickr/shard-00003.parquet"]
