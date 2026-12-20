.PHONY: setup format check test

setup:
	uv sync --locked

format:
	uv run ruff format .
	uv run ruff check --fix .

check:
	uv lock --check
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy

test:
	uv run pytest
