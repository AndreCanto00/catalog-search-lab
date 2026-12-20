.PHONY: setup format check test data demo

setup:
	uv sync --locked --group agent --group train

format:
	uv run ruff format .
	uv run ruff check --fix .

check:
	uv lock --check
	uv run ruff format --check .
	uv run ruff check .
	uv run --group agent --group train mypy

test:
	uv run --group agent --group train pytest

# Download the ABO subset (280 MB) and the model (1.5 GB), then embed the catalog.
data:
	uv run python -m catalog_search.data.abo
	uv run python -m catalog_search.evaluation.embed

demo:
	uv run python -m catalog_search.demo
