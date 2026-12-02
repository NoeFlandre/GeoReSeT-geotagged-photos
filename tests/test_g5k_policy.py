from datetime import datetime, timedelta

import pytest

from georeset_photos.g5k import policy
from georeset_photos.g5k.policy import PARIS, Pool

ABACA = Pool("nancy", "gres", "L40S", 48, "abaca")
NIGHT = Pool("lille", "chuc", "A100-SXM4-40GB", 40, "default")


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=PARIS)


@pytest.mark.parametrize(
    ("when", "expected"),
    [
        ("2026-11-17 08:59", False),  # Tuesday before 09:00
        ("2026-11-17 09:00", True),
        ("2026-11-17 18:59", True),
        ("2026-11-17 19:00", False),
        ("2026-11-21 12:00", False),  # Saturday
        ("2026-11-22 12:00", False),  # Sunday
    ],
)
def test_restricted_time_is_working_days_from_9_to_19(when, expected):
    assert policy.restricted(at(when)) is expected


def test_restricted_time_is_read_in_paris_time():
    utc = datetime.fromisoformat("2026-11-17 08:30+00:00")  # 09:30 in Paris
    assert policy.restricted(utc)


@pytest.mark.parametrize(
    ("when", "start"),
    [
        ("2026-11-17 03:00", "2026-11-17 09:00"),
        ("2026-11-17 20:00", "2026-11-18 09:00"),
        ("2026-11-20 20:00", "2026-11-23 09:00"),  # Friday night runs to Monday
        ("2026-11-22 10:00", "2026-11-23 09:00"),
    ],
)
def test_next_restricted_start(when, start):
    assert policy.next_restricted_start(at(when)) == at(start)


def test_default_walltime_is_none_in_restricted_time():
    assert policy.default_walltime(at("2026-11-17 10:00")) is None


def test_default_walltime_is_capped_at_the_worker_walltime():
    assert policy.default_walltime(at("2026-11-17 20:00")) == policy.WORKER_WALLTIME


def test_default_walltime_ends_a_margin_before_09_00():
    assert policy.default_walltime(at("2026-11-17 06:00")) == timedelta(hours=2, minutes=30)


def test_default_walltime_rounds_down_to_the_minute():
    assert policy.default_walltime(at("2026-11-17 06:00:30")) == timedelta(hours=2, minutes=29)


def test_no_default_job_when_less_than_the_minimum_walltime_is_left():
    assert policy.default_walltime(at("2026-11-17 07:45")) is None


def test_abaca_pools_run_in_the_abaca_queue_at_any_time():
    assert policy.queue_for(ABACA, at("2026-11-17 10:00")) == ("abaca", policy.WORKER_WALLTIME)


def test_default_pools_run_besteffort_in_restricted_time_and_default_at_night():
    assert policy.queue_for(NIGHT, at("2026-11-17 10:00")) == ("besteffort", policy.WORKER_WALLTIME)
    assert policy.queue_for(NIGHT, at("2026-11-17 22:00")) == ("default", policy.WORKER_WALLTIME)


def test_a_waiting_default_job_is_cancelled_before_it_could_cross_09_00():
    hours4 = policy.WORKER_WALLTIME
    assert not policy.must_cancel("default", hours4, at("2026-11-17 04:30"))
    assert policy.must_cancel("default", hours4, at("2026-11-17 04:55"))
    assert policy.must_cancel("default", hours4, at("2026-11-17 10:00"))


def test_only_default_jobs_are_cancelled_for_the_boundaries():
    assert not policy.must_cancel("abaca", policy.WORKER_WALLTIME, at("2026-11-17 10:00"))
    assert not policy.must_cancel("besteffort", policy.WORKER_WALLTIME, at("2026-11-17 10:00"))


@pytest.mark.parametrize(
    ("oar_queue", "kind"),
    [("default", "default"), ("besteffort", "besteffort"), ("p3", "abaca"), ("abaca", "abaca")],
)
def test_queue_kind_of_an_oar_queue(oar_queue, kind):
    assert policy.queue_kind(oar_queue) == kind


def test_pools_are_unique_bf16_gpus_of_24_gb_or_more():
    keys = [(p.site, p.cluster) for p in policy.POOLS]
    assert len(keys) == len(set(keys))
    assert all(p.memory_gb >= 24 for p in policy.POOLS)
    assert {p.queue for p in policy.POOLS} == {"abaca", "default"}
    assert {p.site for p in policy.POOLS if p.queue == "abaca"} <= {"grenoble", "nancy", "rennes", "sophia"}


def test_pool_lookup_by_site_and_cluster():
    found = policy.pool("nancy", "gres")
    assert found is not None and found.gpu == "L40S"
    assert policy.pool("nancy", "nope") is None


def test_abaca_only_limits_allow_no_default_queue_and_no_besteffort():
    assert policy.ABACA_LIMITS.default == 0 and policy.ABACA_LIMITS.besteffort == 0
    assert policy.ABACA_LIMITS.abaca <= 100  # 128 Abaca jobs at most, the embedding jobs take the rest


def test_abaca_only_pools_are_the_production_clusters():
    assert policy.ABACA_POOLS and all(p.queue == "abaca" for p in policy.ABACA_POOLS)
    assert {p.site for p in policy.ABACA_POOLS} == {"nancy", "grenoble", "rennes", "sophia"}
