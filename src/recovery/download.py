"""Download one photo with curl: retries with back-off, and a final status for every outcome."""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "GeoReSeT-photo-recovery/1.0 (research dataset audit)"
MAX_ATTEMPTS = 6
MAX_BACKOFF_S = 60
FINAL_CODES = frozenset({"403", "404", "410"})
FINAL_STATUSES = frozenset(f"http_{code}" for code in FINAL_CODES)
_INAT_SIZE = re.compile(r"/(square|small|medium|large|original)\.(jpg|jpeg|png)$")
_EXTENSIONS = {"image/png": "png", "image/webp": "webp"}

Runner = Callable[..., Any]


@dataclass(frozen=True)
class Attempt:
    """Outcome of one curl call: a status, the bytes when it worked, and whether retrying is pointless."""

    status: str
    content: bytes | None = None
    ext: str | None = None
    final: bool = False


def fetch_url(source: str, url: str) -> str:
    """The link to download. iNaturalist: the medium size (about 100 KB) instead of the 1.3 MB original."""
    return _INAT_SIZE.sub("/medium.jpg", url) if source == "inaturalist" else url


def backoff_s(attempt: int) -> int:
    """Seconds to wait after the attempt number `attempt` (starting at 1), capped."""
    return min(MAX_BACKOFF_S, 2**attempt)


def _curl_command(url: str, out: Path) -> list[str]:
    return [
        "curl",
        "-sS",
        "-L",
        "-m",
        "90",
        "-A",
        USER_AGENT,
        "-o",
        str(out),
        "-w",
        "%{http_code} %{content_type}",
        url,
    ]


def _attempt(url: str, out: Path, runner: Runner) -> Attempt:
    """One download: classify the curl result and read the file when it is a usable image."""
    proc = runner(_curl_command(url, out), capture_output=True, text=True)
    if proc.returncode != 0:
        return Attempt(f"curl_{proc.returncode}")
    code, _, content_type = proc.stdout.partition(" ")
    if code != "200":
        return Attempt(f"http_{code}", final=code in FINAL_CODES)
    if not out.is_file() or out.stat().st_size == 0:
        return Attempt("empty_response")
    return Attempt("ok", out.read_bytes(), _EXTENSIONS.get(content_type.strip(), "jpg"))


def fetch(
    item: dict[str, Any],
    tmp_dir: Path,
    *,
    runner: Runner = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, Any]:
    """Download `item["fetch_url"]`. Returns the item with status, content and extension added."""
    out = tmp_dir / f"{item['platform']}__{item['photo_id']}.part"
    outcome = Attempt("error")
    for attempt in range(1, max_attempts + 1):
        outcome = _attempt(item["fetch_url"], out, runner)
        out.unlink(missing_ok=True)
        if outcome.content is not None or outcome.final:
            break
        if attempt < max_attempts:
            sleep(backoff_s(attempt))
    return {**item, "status": outcome.status, "content": outcome.content, "ext": outcome.ext}
