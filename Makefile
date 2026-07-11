.PHONY: install lock lock-check lint format format-check type test coverage pip-check security check run-api run-dashboard clean

UV ?= uv
UV_RUN = $(UV) run --locked --extra dev
PYTHON = .venv/bin/python

install:
	$(UV) sync --locked --extra dev

lock:
	$(UV) lock

lock-check:
	$(UV) lock --check

lint:
	$(UV_RUN) ruff check .

format:
	$(UV_RUN) ruff format .

format-check:
	$(UV_RUN) ruff format --check .

type:
	$(UV_RUN) mypy config db features models

test:
	$(UV_RUN) pytest -q

coverage:
	$(UV_RUN) pytest --cov=config --cov=db --cov=features --cov=models --cov=scrapers --cov-report=term-missing

pip-check:
	$(UV) pip check --python $(PYTHON)

security: pip-check
	$(UV_RUN) pip-audit
	$(UV_RUN) detect-secrets scan $$(git ls-files -co --exclude-standard) | $(PYTHON) -c 'import json, sys; results = json.load(sys.stdin)["results"]; [print(path) for path in results]; raise SystemExit(bool(results))'

check: lock-check lint format-check type coverage security

run-api:
	$(PYTHON) -m uvicorn api.main:app --reload

run-dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov
