.PHONY: check lint type test crap mutate space

check: lint type test crap space

lint:
	PYTHONPATH=src uv run ruff format --check .
	PYTHONPATH=src uv run ruff check .

type:
	PYTHONPATH=src uv run ty check src tools tests

test:
	PYTHONPATH=src uv run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	PYTHONPATH=src uv run python -m tools.crap coverage.json 7

mutate:
	PYTHONPATH=src uv run mutmut run --max-children 4
	PYTHONPATH=src uv run mutmut results

# The Space in space/ has its own environment (space/.venv: Python 3.12, Gradio) and the same checks.
space:
	env -u UV_PROJECT_ENVIRONMENT $(MAKE) -C space check
