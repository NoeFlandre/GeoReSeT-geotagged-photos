import io

from georeset_photos.progress import Progress


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_progress_prints_how_far_how_fast_and_how_long_is_left():
    clock, out = Clock(), io.StringIO()
    progress = Progress("scan", total=100, every_s=60, clock=clock, out=out)
    clock.now = 60
    progress.advance(20)
    assert out.getvalue() == "scan: 20/100 (20%), elapsed 1 min, left 4 min\n"


def test_progress_stays_quiet_between_lines_and_prints_the_last_one():
    clock, out = Clock(), io.StringIO()
    progress = Progress("scan", total=3, every_s=60, clock=clock, out=out)
    clock.now = 10
    progress.advance()
    assert out.getvalue() == ""
    clock.now = 20
    progress.advance(2)
    assert out.getvalue() == "scan: 3/3 (100%), elapsed 20 s, left 0 s\n"


def test_progress_reports_days_when_the_work_is_long():
    clock, out = Clock(), io.StringIO()
    progress = Progress("scan", total=1000, every_s=60, clock=clock, out=out)
    clock.now = 3600
    progress.advance(1)
    assert "left 41.6 days" in out.getvalue()


def test_progress_without_a_rate_says_unknown():
    clock, out = Clock(), io.StringIO()
    progress = Progress("scan", total=10, every_s=60, clock=clock, out=out)
    clock.now = 30
    progress.advance(0)
    clock.now = 180
    progress.advance(0)
    assert out.getvalue() == "scan: 0/10 (0%), elapsed 3 min, left unknown\n"


def test_progress_with_nothing_to_do_says_done():
    out = io.StringIO()
    Progress("scan", total=0, out=out).advance(0)
    assert out.getvalue() == "scan: 0/0 (100%), elapsed 0 s, left 0 s\n"
