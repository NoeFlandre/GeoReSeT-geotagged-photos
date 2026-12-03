"""Shared helpers. No test touches the network or the real Hub (see fakes.py)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def write_table():
    """Write a dict of columns (or a pyarrow table) to a Parquet file and return its path."""

    def _write(path: Path, data: dict[str, list] | pa.Table) -> Path:
        table = data if isinstance(data, pa.Table) else pa.table(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return path

    return _write


@pytest.fixture
def hub_root(tmp_path: Path) -> Path:
    """An empty folder that plays the dataset repo for FakeHub."""
    root = tmp_path / "hub"
    root.mkdir()
    return root


@pytest.fixture(autouse=True)  # noqa: vulture (autouse, used by every test)
def _no_pacing(monkeypatch):
    """Tests make no requests to the Hub: the pacer must not slow them down."""
    from georeset_photos import hub

    monkeypatch.setattr(hub, "PACER", hub.Pacer(1e9))


@pytest.fixture(autouse=True)  # noqa: vulture (autouse, used by every test)
def _offline(monkeypatch):
    """A test that reaches for the real Hub fails at once, instead of passing only when the network is up."""
    from georeset_photos import hub

    def refuse() -> None:
        raise AssertionError("tests make no network requests: fake the Hub (see fakes.py)")

    monkeypatch.setattr(hub, "get_session", refuse)
