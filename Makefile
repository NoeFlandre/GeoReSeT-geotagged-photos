.PHONY: check lint dead-code duplicates type test crap mutate

export PYTHONPATH := src

check: lint type crap

lint: dead-code duplicates
	uv run ruff format --check .
	uv run ruff check .

dead-code:
	uv run vulture

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests tools

type:
	uv run ty check src tools tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run python -m tools.crap coverage.json 7

mutate:
	uv run mutmut run --max-children 4
	uv run mutmut results
