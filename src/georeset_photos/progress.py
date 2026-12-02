"""Progress lines for long jobs: how far, how long so far, and how long is left (seconds to days).

    progress = Progress("scan captions/inaturalist", total=7858)
    for path in paths:
        ...
        progress.advance()

A line is printed at most once a minute, and at the end. The output goes to the job's log (out and err files).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from math import inf
from typing import TextIO


def _span(seconds: float) -> str:
    if seconds == inf:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


class Progress:
    """Prints how far a long loop has got, with a rate and an estimated end."""

    def __init__(
        self,
        label: str,
        total: int,
        *,
        every_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        out: TextIO = sys.stdout,
    ) -> None:
        self.label = label
        self.total = total
        self.every_s = every_s
        self.clock = clock
        self.out = out
        self.start = clock()
        self.last = self.start
        self.done = 0

    def advance(self, n: int = 1) -> None:
        """Count `n` more items done, and print a line when one is due."""
        self.done += n
        now = self.clock()
        if now - self.last >= self.every_s or self.done >= self.total:
            self.last = now
            self._line(now)

    def _line(self, now: float) -> None:
        elapsed = now - self.start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        left = (self.total - self.done) / rate if rate > 0 else (0.0 if self.done >= self.total else inf)
        share = self.done / self.total if self.total else 1.0
        print(
            f"{self.label}: {self.done:,}/{self.total:,} ({share:.0%}), "
            f"elapsed {_span(elapsed)}, left {_span(left)}",
            file=self.out,
            flush=True,
        )
