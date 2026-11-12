# Development

```bash
make check    # ruff format --check and ruff check, ty, pytest with 100% branch coverage, CRAP < 6
make mutate   # mutation testing with mutmut
```

* **Environment**: `uv sync` (locked by `uv.lock`). The project is an application, so `package = false`. Commands run
  with `PYTHONPATH=src`, which the Makefile sets.
* **Tests** run without the network. `tests/fakes.py` holds `FakeHub`, an in-memory dataset repo that answers the calls
  the package makes (listing, commits, reads). One test runs real `curl` against a local HTTP server.
* **Types**: `ty` checks `src`, `tools` and `tests`. The Hub code depends on the small `HubApi` and `HubFs` protocols in
  `recovery/hub.py`, which the real clients and `FakeHub` both satisfy.
* **Commits**: the Hub allows 128 commits per hour. Every write goes through `hub.commit` (one atomic commit) or
  `CommitBuffer` (batches of about 1 GB). Never upload one file per commit.
* **Re-sharding is safe by construction**: pieces are staged locally and their rows are checked against each original;
  the pieces and the deletion of the originals are one commit. If the commit fails, nothing changes.
* **CRAP** (`tools/crap.py`): `complexity² × (1 − coverage)³ + complexity`. Every function must stay under 6. Keep
  functions small and split them.
* **Mutation testing**: mutmut runs the whole suite per mutant. A survivor means a behaviour no test pins down. Pin it
  with a test, or remove the code if nothing needs it.
* **Outputs**: everything the pipeline writes is Parquet, locally and on the Hub. No tar, JSON or CSV.
