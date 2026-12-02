import json
from datetime import datetime, timedelta

from georeset_photos.g5k import status
from georeset_photos.g5k.oar import Job
from georeset_photos.g5k.plan import SiteView
from georeset_photos.g5k.policy import PARIS

NOW = datetime(2026, 11, 17, 12, 0, tzinfo=PARIS)
ITEMS = ["flickr/a", "flickr/b", "kartaview/c", "kartaview/d"]


def _view(jobs, outbox=()):
    snap = {"queue": [], "claimed": {}, "outbox": list(outbox), "stats": {}, "ready": "fp"}
    return SiteView(jobs, snap)


def test_summary_counts_shards_per_source_and_workers_per_cluster():
    views = {
        "nancy": _view(
            [Job("1", "gcap-gres", "Running", "abaca", 1), Job("2", "gcap-gres", "Waiting", "abaca", 1)],
            outbox=["flickr/b"],
        ),
        "sophia": SiteView([], None),
    }
    summary = status.summary(ITEMS, {"kartaview/c"}, views, NOW, history=[])
    assert summary["done"] == 2 and summary["total"] == 4
    assert summary["sources"] == {"flickr": [1, 2], "kartaview": [1, 2]}
    assert summary["workers"] == {"nancy/gres": [1, 1]}
    assert summary["unreachable"] == ["sophia"]
    assert summary["rate_per_hour"] is None and summary["eta"] is None


def test_rate_and_eta_come_from_the_last_hour_of_history():
    history = [(NOW - timedelta(minutes=60), 0), (NOW - timedelta(minutes=30), 1)]
    summary = status.summary(ITEMS, {"flickr/a", "flickr/b"}, {}, NOW, history=history)
    assert summary["rate_per_hour"] == 2.0
    assert summary["eta"] == "2026-11-17T13:00"
    assert summary["updated"] == "2026-11-17T12:00"


def test_history_keeps_one_hour_of_samples():
    history = [(NOW - timedelta(minutes=90), 0), (NOW - timedelta(minutes=50), 3)]
    assert status.record(history, NOW, 5) == [(NOW - timedelta(minutes=50), 3), (NOW, 5)]


def test_render_is_a_readable_report():
    summary = {
        "updated": "2026-11-17T12:00",
        "done": 3,
        "total": 4,
        "sources": {"flickr": [1, 2], "kartaview": [2, 2]},
        "workers": {"nancy/gres": [2, 1], "sophia/musa": [0, 2]},
        "unreachable": ["lyon"],
        "rate_per_hour": 120.0,
        "eta": "2026-11-17T12:30",
    }
    text = status.render(summary, now=datetime(2026, 11, 17, 12, 1, tzinfo=PARIS))
    assert "3 / 4 shards (75.0%)" in text
    assert "flickr" in text and "50.0%" in text
    assert "GPUs running 2, waiting 3" in text
    assert "nancy/gres" in text
    assert "120 shards/hour" in text and "2026-11-17 12:30" in text
    assert "unreachable: lyon" in text
    assert "updated 1 min ago" in text


def test_render_before_any_rate_says_so():
    summary = {
        "updated": "2026-11-17T12:00",
        "done": 0,
        "total": 0,
        "sources": {},
        "workers": {},
        "unreachable": [],
        "rate_per_hour": None,
        "eta": None,
    }
    text = status.render(summary, now=datetime(2026, 11, 17, 12, 0, tzinfo=PARIS))
    assert "0 / 0 shards" in text and "measuring" in text


def test_main_prints_the_status_file(tmp_path, capsys):
    path = tmp_path / "status.json"
    path.write_text(
        json.dumps(
            {
                "updated": "2026-11-17T12:00",
                "done": 1,
                "total": 2,
                "sources": {"flickr": [1, 2]},
                "workers": {},
                "unreachable": [],
                "rate_per_hour": None,
                "eta": None,
            }
        )
    )
    status.main([str(path)])
    assert "1 / 2 shards" in capsys.readouterr().out


def test_main_without_a_status_file_says_the_dispatcher_has_not_written_it(tmp_path, capsys):
    status.main([str(tmp_path / "none.json")])
    assert "no status yet" in capsys.readouterr().out
