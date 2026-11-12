.PHONY: check lint type test crap mutate

check: lint type test crap  ## Everything CI runs

lint:
	PYTHONPATH=src uv run ruff format --check .
	PYTHONPATH=src uv run ruff check .

type:
	PYTHONPATH=src uv run ty check src tools tests

test:
	PYTHONPATH=src uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	PYTHONPATH=src uv run python -m tools.crap coverage.json 6

mutate:
	PYTHONPATH=src uv run mutmut run --max-children 4
	PYTHONPATH=src uv run mutmut results
