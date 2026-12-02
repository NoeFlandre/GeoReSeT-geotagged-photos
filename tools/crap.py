"""Fail when any function's CRAP score reaches a threshold.

``CRAP = complexity**2 * (1 - coverage)**3 + complexity``, per function or method,
where complexity is Radon's cyclomatic complexity and coverage is the share of the
function's statements that the tests ran.

Usage: ``python -m tools.crap coverage.json 6`` after ``coverage json``. The same file
is used, unchanged, in every GeoReSeT repository.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from radon.complexity import cc_visit
from radon.visitors import Function as RadonFunction


@dataclass(frozen=True)
class Function:
    """One function's location, cyclomatic complexity and line coverage (0 to 1)."""

    path: str
    name: str
    line: int
    complexity: int
    coverage: float


def crap(complexity: int, coverage: float) -> float:
    """Return the CRAP score of a function."""
    return complexity**2 * (1 - coverage) ** 3 + complexity


def functions(cov: dict) -> list[Function]:
    """Return every function and method in a ``coverage json`` report."""
    out = []
    for path, data in cov["files"].items():
        executed, missing = set(data["executed_lines"]), set(data["missing_lines"])
        for block in cc_visit(Path(path).read_text(encoding="utf-8")):
            if isinstance(block, RadonFunction):
                body = set(range(block.lineno, block.endline + 1))
                run = len(body & executed)
                total = len(body & (executed | missing))
                hit = run / total if total else 1.0
                line, cc = block.lineno, block.complexity
                out.append(Function(path, block.fullname, line, cc, hit))
    return out


def report(fns: list[Function], threshold: float) -> tuple[list[str], float]:
    """Return a line per function scoring ``threshold`` or more, and the worst score."""
    scores = sorted(
        ((crap(f.complexity, f.coverage), f) for f in fns),
        key=lambda s: -s[0],
    )
    lines = [f"CRAP {score:5.1f}  {f.path}:{f.line} {f.name}" for score, f in scores if score >= threshold]
    return lines, scores[0][0] if scores else 0.0


def main(argv: list[str]) -> int:
    """Print the functions over the threshold and the worst score; return 1 if any."""
    cov_path, threshold = argv[0], float(argv[1])
    cov = json.loads(Path(cov_path).read_text(encoding="utf-8"))
    lines, worst = report(functions(cov), threshold)
    summary = f"max CRAP {worst:.1f} (threshold {threshold:g})"
    sys.stdout.write("\n".join([*lines, summary]) + "\n")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
