PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup generate train eval test lint serve clean

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

generate:
	$(PYTHON) -m payshield.cli generate

train:
	$(PYTHON) -m payshield.cli train

eval:
	$(PYTHON) -m payshield.cli eval

test:
	$(PYTEST)

lint:
	.venv/bin/ruff check src tests

serve:
	$(PYTHON) -m payshield.cli serve --host 127.0.0.1 --port 8000

clean:
	rm -rf data/payshield.db data/artifacts reports/latest_benchmark.json reports/BENCHMARK.md
