import io
import json
import os
import random

import pytest

from georeset_photos.g5k import worksite
from georeset_photos.g5k.worksite import WorkSite

A, B, C = "flickr/shard-00001.parquet", "flickr/shard-00002.parquet", "mapillary/shard-00000.parquet"


@pytest.fixture
def site(tmp_path):
    return WorkSite(tmp_path / "work")


def _write(text):
    return lambda path: path.write_text(text)


def test_an_empty_site_has_an_empty_snapshot(site):
    assert site.snapshot() == {"queue": [], "claimed": {}, "outbox": [], "stats": {}, "ready": None}


def test_enqueued_shards_are_listed_in_the_queue(site):
    site.enqueue([B, A, C])
    assert site.snapshot()["queue"] == [A, B, C]


def test_enqueue_keeps_a_shard_once(site):
    site.enqueue([A])
    site.enqueue([A])
    assert site.snapshot()["queue"] == [A]


def test_claim_moves_one_shard_from_the_queue_to_the_job(site):
    site.enqueue([A])
    assert site.claim("7", random.Random(0)) == A
    assert site.snapshot()["queue"] == []
    assert site.snapshot()["claimed"] == {"7": [A]}


def test_claim_on_an_empty_queue_gives_nothing(site):
    assert site.claim("7") is None


def test_every_shard_is_claimed_once(site):
    site.enqueue([A, B, C])
    claimed = [site.claim(job, random.Random(1)) for job in "123"]
    assert sorted(claimed) == [A, B, C]
    assert site.claim("4") is None


def test_a_shard_taken_by_another_worker_is_skipped(site, monkeypatch):
    site.enqueue([A, B])
    real_rename = worksite.os.rename
    calls = []

    def rename(src, dst):
        calls.append(src)
        if len(calls) == 1:
            raise FileNotFoundError(src)
        real_rename(src, dst)

    monkeypatch.setattr(worksite.os, "rename", rename)
    assert site.claim("7", random.Random(0)) in {A, B}
    assert len(calls) == 2


def test_release_puts_a_claimed_shard_back_in_the_queue(site):
    site.enqueue([A])
    site.claim("7")
    site.release("7", A)
    assert site.snapshot()["queue"] == [A]
    assert site.snapshot()["claimed"] == {}


def test_complete_writes_the_outbox_file_and_counts_the_shard(site):
    site.enqueue([A, B])
    for _ in range(2):
        site.complete("7", site.claim("7"), _write("captions"))
    snap = site.snapshot()
    assert snap["outbox"] == [A, B]
    assert snap["claimed"] == {}
    assert snap["stats"] == {"7": 2}
    assert (site.outbox_file(A)).read_text() == "captions"


def test_a_failed_write_leaves_no_outbox_file_and_keeps_the_claim(site):
    site.enqueue([A])
    item = site.claim("7")

    def fail(path):
        path.write_text("half")
        raise OSError("disk")

    with pytest.raises(OSError):
        site.complete("7", item, fail)
    assert site.snapshot()["outbox"] == []
    assert site.snapshot()["claimed"] == {"7": [A]}


def test_reclaim_requeues_the_shards_of_ended_jobs_only(site):
    site.enqueue([A, B, C])
    site.claim("1", random.Random(0))
    site.claim("2", random.Random(0))
    held = site.snapshot()["claimed"]
    assert site.reclaim({"2"}) == held["1"]
    snap = site.snapshot()
    assert snap["claimed"] == {"2": held["2"]}
    assert sorted(snap["queue"]) == sorted([*held["1"], *(set([A, B, C]) - {*held["1"], *held["2"]})])


def test_reclaim_drops_a_claim_whose_caption_is_already_in_the_outbox(site):
    site.enqueue([A])
    site.claim("1")
    site.outbox_file(A).parent.mkdir(parents=True)
    site.outbox_file(A).write_text("done")
    assert site.reclaim(set()) == []
    assert site.snapshot()["queue"] == []
    assert site.snapshot()["claimed"] == {}


def test_dequeue_removes_only_the_queued_shards_asked_for(site):
    site.enqueue([A, B])
    assert site.dequeue([A, C]) == [A]
    assert site.snapshot()["queue"] == [B]


def test_remove_outbox_deletes_the_files_sent(site):
    site.enqueue([A, B])
    for _ in range(2):
        site.complete("7", site.claim("7"), _write("x"))
    site.remove_outbox([A, C])
    assert site.snapshot()["outbox"] == [B]


def test_partial_outbox_files_are_not_listed(site):
    site.outbox_file(A).parent.mkdir(parents=True)
    (site.outbox_file(A).parent / ".shard-00001.parquet.7.part").write_text("x")
    assert site.snapshot()["outbox"] == []


def test_ready_is_the_fingerprint_of_the_prepared_environment(site):
    site.root.mkdir(parents=True)
    (site.root / "READY").write_text("abc\n")
    assert site.snapshot()["ready"] == "abc"


def test_a_stats_file_that_is_not_a_number_counts_zero(site):
    (site.root / "stats").mkdir(parents=True)
    (site.root / "stats" / "9").write_text("")
    assert site.snapshot()["stats"] == {"9": 0}


def test_an_item_must_be_a_source_and_a_shard_name(site):
    for bad in ["shard.parquet", "../x/shard.parquet", "a/b/c.parquet", "a/.hidden"]:
        with pytest.raises(ValueError, match="bad item"):
            site.enqueue([bad])


def _main(monkeypatch, capsys, root, *args, stdin=None):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(stdin)))
    worksite.main([str(root), *args])
    out = capsys.readouterr().out
    return json.loads(out) if out else None


def test_main_runs_each_command_with_json_in_and_out(tmp_path, monkeypatch, capsys):
    root = tmp_path / "work"
    assert _main(monkeypatch, capsys, root, "enqueue", stdin=[A, B, C]) is None
    assert _main(monkeypatch, capsys, root, "dequeue", stdin=[C]) == [C]
    WorkSite(root).claim("5")
    assert _main(monkeypatch, capsys, root, "reclaim", stdin=["9"]) in ([A], [B])
    assert _main(monkeypatch, capsys, root, "remove-outbox", stdin=[A]) is None
    assert _main(monkeypatch, capsys, root, "snapshot")["queue"] == [A, B]


def test_main_rejects_an_unknown_command(tmp_path):
    with pytest.raises(SystemExit):
        worksite.main([str(tmp_path), "explode"])


def test_claim_takes_the_shards_queued_first(site, monkeypatch):
    monkeypatch.setattr(worksite, "CLAIM_WINDOW", 1)
    site.enqueue([C, A])
    os.utime(site.root / "queue" / C, ns=(1, 1))
    os.utime(site.root / "queue" / A, ns=(2, 2))
    assert site.claim("7") == C
