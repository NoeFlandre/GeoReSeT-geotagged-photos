"""One version, the same in ``pyproject.toml``, the package and ``CITATION.cff``."""

import re
import tomllib
from pathlib import Path

import georeset_photos

ROOT = Path(__file__).parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def test_the_version_follows_semantic_versioning() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION)


def test_the_package_reports_the_project_version() -> None:
    assert georeset_photos.__version__ == VERSION


def test_the_citation_cites_the_project_version() -> None:
    assert f'version: "{VERSION}"' in (ROOT / "CITATION.cff").read_text()
