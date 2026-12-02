import json
from pathlib import Path

import pytest

from tools import crap as module
from tools.crap import Function, crap, functions, report


def coverage_of(path: Path, executed: list[int], missing: list[int]) -> dict:
    lines = {"executed_lines": executed, "missing_lines": missing}
    return {"files": {str(path): lines}}


def test_crap_formula() -> None:
    assert crap(complexity=1, coverage=1.0) == 1
    assert crap(complexity=3, coverage=0.0) == 12
    assert crap(complexity=2, coverage=0.5) == pytest.approx(2 + 4 * 0.125)


def test_functions_join_complexity_and_coverage(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    f = "def f(x):\n    if x:\n        return 1\n    return 2\n"
    source.write_text(f + "\n\ndef g():\n    return 3\n")
    cov = coverage_of(source, executed=[1, 2, 4, 7], missing=[3, 8])

    out = sorted(functions(cov), key=lambda f: f.name)

    assert out == [
        Function(str(source), "f", 1, 2, 3 / 4),
        Function(str(source), "g", 7, 1, 1 / 2),
    ]


def test_functions_score_methods_not_classes(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    source.write_text("class C:\n    def m(self):\n        return 1\n")

    out = functions(coverage_of(source, executed=[1, 2, 3], missing=[]))

    assert [f.name for f in out] == ["C.m"]


def test_function_without_measured_statements_counts_as_covered(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    source.write_text("def f():\n    pass\n")

    (out,) = functions(coverage_of(source, executed=[], missing=[]))

    assert out.coverage == 1.0


def test_report_flags_functions_at_or_over_threshold() -> None:
    fns = [Function("a.py", "ok", 1, 1, 1.0), Function("a.py", "bad", 5, 3, 0.0)]

    lines, worst = report(fns, threshold=6)

    assert worst == 12
    assert lines == ["CRAP  12.0  a.py:5 bad"]


def test_report_of_nothing_is_zero() -> None:
    assert report([], threshold=6) == ([], 0.0)


def test_main_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(json.dumps({"files": {}}))
    assert module.main([str(cov_file), "6"]) == 0
    assert "max CRAP 0.0 (threshold 6)" in capsys.readouterr().out

    bad = [Function("a.py", "bad", 1, 9, 1.0)]
    monkeypatch.setattr(module, "functions", lambda _: bad)
    assert module.main([str(cov_file), "6"]) == 1
