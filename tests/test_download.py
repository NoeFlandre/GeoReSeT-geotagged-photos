import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from recovery import download


def _item(url: str = "https://example.org/a.jpg") -> dict:
    return {"platform": "flickr", "photo_id": "1", "fetch_url": url}


class ScriptedRunner:
    """Answers curl calls from a script of (returncode, http_code, content_type, body) tuples."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def __call__(self, cmd, capture_output, text):
        self.calls += 1
        code, http, ctype, body = self.script.pop(0)
        out = Path(cmd[cmd.index("-o") + 1])
        if body is not None:
            out.write_bytes(body)
        return subprocess.CompletedProcess(cmd, code, stdout=f"{http} {ctype}", stderr="")


def _sleeps():
    recorded = []
    return recorded, recorded.append


def test_fetch_url_takes_the_medium_size_for_inaturalist():
    original = "https://inaturalist-open-data.s3.amazonaws.com/photos/1/original.jpg"
    assert download.fetch_url("inaturalist", original).endswith("/photos/1/medium.jpg")
    assert download.fetch_url("inaturalist", "https://x.org/photos/1/large.png").endswith("/medium.jpg")


def test_fetch_url_leaves_other_links_and_unsized_inaturalist_links_alone():
    assert download.fetch_url("flickr", "https://live.staticflickr.com/1/2_3.jpg") == (
        "https://live.staticflickr.com/1/2_3.jpg"
    )
    assert download.fetch_url("inaturalist", "https://x.org/photo.jpg") == "https://x.org/photo.jpg"


def test_backoff_doubles_and_is_capped():
    assert [download.backoff_s(a) for a in (1, 2, 3)] == [2, 4, 8]
    assert download.backoff_s(20) == download.MAX_BACKOFF_S


def test_success_returns_the_image_and_its_extension(tmp_path):
    runner = ScriptedRunner([(0, "200", "image/png", b"PNGDATA")])
    sleeps, sleep = _sleeps()
    out = download.fetch(_item(), tmp_path, runner=runner, sleep=sleep)
    assert out["status"] == "ok" and out["content"] == b"PNGDATA" and out["ext"] == "png"
    assert runner.calls == 1 and sleeps == []
    assert list(tmp_path.iterdir()) == []


def test_unknown_content_type_is_stored_as_jpg(tmp_path):
    runner = ScriptedRunner([(0, "200", "image/jpeg", b"JPG")])
    assert download.fetch(_item(), tmp_path, runner=runner)["ext"] == "jpg"


def test_not_found_is_final_and_not_retried(tmp_path):
    runner = ScriptedRunner([(0, "404", "text/html", b"gone")])
    sleeps, sleep = _sleeps()
    out = download.fetch(_item(), tmp_path, runner=runner, sleep=sleep)
    assert (out["status"], out["content"], out["ext"]) == ("http_404", None, None)
    assert runner.calls == 1 and sleeps == []


def test_rate_limit_is_retried_with_back_off_until_success(tmp_path):
    runner = ScriptedRunner([(0, "429", "", b""), (0, "200", "image/webp", b"WEBP")])
    sleeps, sleep = _sleeps()
    out = download.fetch(_item(), tmp_path, runner=runner, sleep=sleep)
    assert out["status"] == "ok" and out["ext"] == "webp"
    assert sleeps == [2]


def test_empty_200_is_a_failure_and_is_retried(tmp_path):
    runner = ScriptedRunner([(0, "200", "image/jpeg", b""), (0, "200", "image/jpeg", b"OK")])
    sleeps, sleep = _sleeps()
    assert download.fetch(_item(), tmp_path, runner=runner, sleep=sleep)["status"] == "ok"
    assert runner.calls == 2 and sleeps == [2]


def test_transport_errors_exhaust_the_attempts(tmp_path):
    runner = ScriptedRunner([(6, "", "", None)] * 3)
    sleeps, sleep = _sleeps()
    out = download.fetch(_item(), tmp_path, runner=runner, sleep=sleep, max_attempts=3)
    assert out["status"] == "curl_6"
    assert runner.calls == 3 and sleeps == [2, 4]


def test_forbidden_is_final(tmp_path):
    runner = ScriptedRunner([(0, "403", "", b"")])
    assert download.fetch(_item(), tmp_path, runner=runner)["status"] == "http_403"


@pytest.fixture
def local_server(tmp_path):
    """A local HTTP server with one photo at /photo.jpg; every other path is a 404."""
    root = tmp_path / "www"
    root.mkdir()
    (root / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0 real jpeg bytes")
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl not installed")
def test_real_curl_downloads_the_bytes_and_reports_404(tmp_path, local_server):
    ok = download.fetch(
        {"platform": "flickr", "photo_id": "1", "fetch_url": f"{local_server}/photo.jpg"}, tmp_path
    )
    assert ok["status"] == "ok" and ok["content"].startswith(b"\xff\xd8\xff")
    missing = download.fetch(
        {"platform": "flickr", "photo_id": "2", "fetch_url": f"{local_server}/no.jpg"},
        tmp_path,
        sleep=lambda s: None,
    )
    assert missing["status"] == "http_404"
