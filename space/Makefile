.PHONY: check lint dead-code duplicates type test crap 

check: lint type test crap

lint: dead-code duplicates
	uv run ruff format --check .
	uv run ruff check .

dead-code:
	uv run vulture

duplicates:
	uv run pylint --disable=all --enable=duplicate-code photos_explorer tests app.py

type:
	uv run ty check photos_explorer tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run python ../tools/crap.py coverage.json 6

