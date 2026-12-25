.PHONY: setup lint format typecheck test check demo results report export

UV ?= uv
PY_ENV = OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4

setup:
	$(UV) sync --extra dev

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy src

test:
	$(PY_ENV) $(UV) run pytest

check: lint format typecheck test

demo:
	$(PY_ENV) $(UV) run llm-quant demo

results:
	$(PY_ENV) $(UV) run llm-quant benchmark --output results/benchmark.jsonl
	$(PY_ENV) $(UV) run llm-quant cliff --output results/cliff.jsonl
	$(PY_ENV) $(UV) run llm-quant sensitivity --output results/sensitivity.jsonl

report:
	$(PY_ENV) $(UV) run llm-quant report --results-dir results --readme README.md --svg docs/quant_cliff.svg

export:
	$(PY_ENV) $(UV) run llm-quant export --method smoothquant --bits 4 --group-size 64 --output-dir results/sample_export
