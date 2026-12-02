.PHONY: check lint type test crap requirements

check: lint type test crap

lint:
	uv run ruff format --check .
	uv run ruff check .

type:
	uv run ty check photos_explorer tests

test:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run python ../tools/crap.py coverage.json 7

# The Space installs requirements.txt: the app and the GPU group, pinned by uv.lock.
requirements:
	uv export --no-dev --group gpu --no-hashes --no-emit-project -o requirements.txt
