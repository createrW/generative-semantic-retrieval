.PHONY: test lint

test:
	scripts/locked.sh .venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check src tests
