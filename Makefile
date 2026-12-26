.PHONY: setup format check test data demo demo-site

setup:
	uv sync --locked --group agent --group train --group export

format:
	uv run ruff format .
	uv run ruff check --fix .

check:
	uv lock --check
	uv run ruff format --check .
	uv run ruff check .
	uv run --group agent --group train --group export mypy

test:
	uv run --group agent --group train --group export pytest

# Download the ABO subset (280 MB) and the model (1.5 GB), then embed the catalog with
# the original and the fine-tuned model.
data:
	uv run python -m catalog_search.data.abo
	uv run python -m catalog_search.evaluation.embed
	uv run python -m catalog_search.evaluation.embed --adapter models/random/epoch-3 \
		--output results/training/embedding.json

demo:
	uv run python -m catalog_search.demo

# The public demo as static files. It needs `make data`, protocol v3 and artifacts/exported-int8.
demo-site:
	uv run python demo/build.py
	uv run python -m http.server 8010 --bind 127.0.0.1 --directory artifacts/demo-site
