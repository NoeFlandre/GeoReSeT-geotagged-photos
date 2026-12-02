from datetime import datetime

from georeset_photos.g5k import plan as planner
from georeset_photos.g5k.oar import Job
from georeset_photos.g5k.plan import SiteView
from georeset_photos.g5k.policy import PARIS, WORKER_WALLTIME, Limits, Pool

NIGHT = datetime(2026, 11, 17, 22, 0, tzinfo=PARIS)
DAY = datetime(2026, 11, 17, 10, 0, tzinfo=PARIS)
FP = "fp1"
GRES = Pool("nancy", "gres", "L40S", 45, "abaca")
GRUSS = Pool("nancy", "gruss", "A40", 45, "abaca")
MUSA = Pool("sophia", "musa", "H100", 94, "abaca")
CHUC = Pool("lille", "chuc", "A100", 40, "default")
POOLS = (GRES, GRUSS, MUSA, CHUC)
LIMITS = Limits(abaca=10, besteffort=2, default=3, waiting_per_cluster=2, shards_per_worker=1, queue_depth=2)
ITEMS = [f"flickr/shard-{n:05d}.parquet" for n in range(20)]


def snap(queue=(), claimed=None, outbox=(), stats=None, ready=FP):
    return {
        "queue": list(queue),
        "claimed": claimed or {},
        "outbox": list(outbox),
        "stats": stats or {},
        "ready": ready,
    }


def worker(job_id, cluster, state="Running", queue="abaca", walltime=4 * 3600):
    return Job(job_id, f"gcap-{cluster}", state, queue, walltime)


def views(**sites):
    base = {"nancy": SiteView([], snap()), "sophia": SiteView([], snap()), "lille": SiteView([], snap())}
    return {**base, **sites}


def make(sites, *, items=ITEMS, finished=(), now=NIGHT, blocked=(), limits=LIMITS):
    return planner.plan(
        items, set(finished), sites, now=now, fingerprint=FP, blocked=set(blocked), limits=limits, pools=POOLS
    )


def test_nothing_left_means_done_and_no_action():
    result = make(views(), finished=ITEMS)
    assert result.done
    assert result.submit == [] and result.enqueue == {} and result.prepare == []


def test_captions_still_in_an_outbox_are_not_done_yet():
    sites = views(nancy=SiteView([], snap(outbox=ITEMS[:1])))
    result = make(sites, finished=ITEMS[1:])
    assert not result.done
    assert result.submit == []


def test_workers_are_submitted_up_to_the_waiting_cap_of_each_cluster():
    result = make(views())
    counts = {}
    for target, kind, _ in result.submit:
        counts[(target.cluster, kind)] = counts.get((target.cluster, kind), 0) + 1
    assert counts == {
        ("gres", "abaca"): 2,
        ("gruss", "abaca"): 2,
        ("musa", "abaca"): 2,
        ("chuc", "default"): 2,
    }


def test_no_more_workers_than_the_work_left_needs():
    result = make(views(), items=ITEMS[:3])
    assert len(result.submit) == 3


def test_waiting_jobs_count_against_the_cluster_cap():
    sites = views(nancy=SiteView([worker("1", "gres", "Waiting"), worker("2", "gres", "Waiting")], snap()))
    assert all(target.cluster != "gres" for target, _, _ in make(sites).submit)


def test_the_abaca_cap_counts_every_worker():
    jobs = [worker(str(n), "gruss") for n in range(10)]
    sites = views(nancy=SiteView(jobs, snap()))
    assert all(kind != "abaca" for _, kind, _ in make(sites).submit)


def test_default_pools_go_besteffort_in_restricted_time_within_the_besteffort_cap():
    result = make(views(), now=DAY)
    assert [(t.cluster, k, w) for t, k, w in result.submit if t.site == "lille"] == [
        ("chuc", "besteffort", WORKER_WALLTIME),
        ("chuc", "besteffort", WORKER_WALLTIME),
    ]
    busy = views(lille=SiteView([worker("1", "chuc", queue="besteffort")] * 2, snap()))
    assert all(t.site != "lille" for t, _, _ in make(busy, now=DAY).submit)


def test_a_site_without_the_environment_gets_a_prepare_job_and_no_worker():
    sites = views(sophia=SiteView([], snap(ready=None)))
    result = make(sites)
    assert ("sophia", "abaca") in result.prepare
    assert all(t.site != "sophia" for t, _, _ in result.submit)


def test_a_site_with_a_prepare_job_gets_no_second_one():
    sites = views(sophia=SiteView([Job("5", "gprep", "Running", "abaca", 3600)], snap(ready="old")))
    assert make(sites).prepare == []


def test_a_default_queue_site_is_prepared_besteffort_in_restricted_time():
    sites = views(lille=SiteView([], snap(ready=None)))
    assert ("lille", "default") in make(sites).prepare
    assert ("lille", "besteffort") in make(sites, now=DAY).prepare


def test_besteffort_preparations_count_against_the_besteffort_cap():
    prep = Job("9", "gprep", "Running", "besteffort", 3600)
    sites = views(lille=SiteView([prep, worker("1", "chuc", queue="besteffort")], snap()))
    assert all(t.site != "lille" for t, _, _ in make(sites, now=DAY).submit)


def test_blocked_clusters_and_prepares_are_skipped():
    sites = views(sophia=SiteView([], snap(ready=None)))
    result = make(sites, blocked={"nancy/gres", "sophia/prepare"})
    assert all(t.cluster != "gres" for t, _, _ in result.submit)
    assert result.prepare == []


def test_an_unreachable_site_gets_nothing():
    sites = views(sophia=SiteView([], None))
    result = make(sites)
    assert all(t.site != "sophia" for t, _, _ in result.submit)
    assert "sophia" not in result.enqueue and result.prepare == []


def test_sites_with_running_workers_get_queue_depth_shards_each():
    sites = views(nancy=SiteView([worker("1", "gres"), worker("2", "gres", "Waiting")], snap()))
    result = make(sites)
    assert result.enqueue == {"nancy": ITEMS[:2]}


def test_shards_already_queued_or_claimed_somewhere_are_not_queued_again():
    sites = views(
        nancy=SiteView([worker("1", "gres")], snap(queue=ITEMS[:1])),
        sophia=SiteView([worker("2", "musa")], snap(claimed={"2": ITEMS[1:2]})),
    )
    result = make(sites)
    assert result.enqueue == {"nancy": ITEMS[2:3], "sophia": ITEMS[3:5]}


def test_stale_and_excess_queued_shards_are_taken_back():
    sites = views(
        nancy=SiteView([worker("1", "gres")], snap(queue=ITEMS[:4])),
        sophia=SiteView([], snap(queue=ITEMS[4:5])),
    )
    result = make(sites, finished=ITEMS[:1])
    assert result.dequeue == {"nancy": [ITEMS[0], ITEMS[3]], "sophia": [ITEMS[4]]}


def test_reclaim_keeps_the_claims_of_live_workers():
    sites = views(nancy=SiteView([worker("1", "gres")], snap(claimed={"1": ITEMS[:1], "9": ITEMS[1:2]})))
    assert make(sites).reclaim == {"nancy": {"1"}}


def test_waiting_workers_are_cancelled_when_no_work_is_left():
    jobs = [worker("1", "gres"), worker("2", "gres", "Waiting")]
    sites = views(nancy=SiteView(jobs, snap(claimed={"1": ITEMS[:1]})))
    assert make(sites, finished=ITEMS[1:]).cancel == {"nancy": ["2"]}


def test_extra_waiting_workers_beyond_the_work_left_are_cancelled_newest_first():
    jobs = [worker("1", "gres"), worker("2", "gres", "Waiting"), worker("3", "gruss", "Waiting")]
    sites = views(nancy=SiteView(jobs, snap()))
    assert make(sites, items=ITEMS[:2]).cancel == {"nancy": ["3"]}


def test_a_waiting_default_job_that_could_cross_09_00_is_cancelled():
    early = datetime(2026, 11, 17, 6, 0, tzinfo=PARIS)
    jobs = [worker("7", "chuc", "Waiting", queue="default", walltime=4 * 3600)]
    sites = views(lille=SiteView(jobs, snap()))
    assert make(sites, now=early).cancel == {"lille": ["7"]}


def test_jobs_of_other_projects_are_ignored():
    sites = views(nancy=SiteView([Job("1", "dev", "Waiting", "abaca", 60)], snap()))
    result = make(sites)
    assert result.cancel == {}
    assert len([t for t, _, _ in result.submit if t.site == "nancy"]) == 4


def test_a_site_without_pools_is_never_prepared():
    sites = views(rennes=SiteView([], snap(ready=None)))
    assert all(site != "rennes" for site, _ in make(sites).prepare)
