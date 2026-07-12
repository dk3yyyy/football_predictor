.PHONY: install lock lock-check init-db demo-data lint format format-check type test coverage pip-check security check run-api run-dashboard clean

UV ?= uv
UV_RUN = $(UV) run --locked --extra dev
PYTHON = .venv/bin/python
TRACKED_PYTHON = $(shell git ls-files '*.py')

install:
	$(UV) sync --locked --extra dev

lock:
	$(UV) lock

lock-check:
	$(UV) lock --check

init-db:
	$(UV_RUN) python -m db.migrations

demo-data:
	$(UV_RUN) python -m db.demo_data

lint:
	$(UV_RUN) ruff check $(TRACKED_PYTHON)

format:
	$(UV_RUN) ruff format $(TRACKED_PYTHON)

format-check:
	$(UV_RUN) ruff format --check $(TRACKED_PYTHON)

type:
	$(UV_RUN) mypy config db features models api dashboard scheduler.py

test:
	$(UV_RUN) pytest -q

coverage:
	$(UV_RUN) pytest --cov=config --cov=db --cov=features --cov=models --cov=scrapers --cov=api --cov=dashboard --cov=scheduler --cov=migrations --cov-report=term-missing --cov-fail-under=69

pip-check:
	$(UV) pip check --python $(PYTHON)

security: pip-check
	$(UV_RUN) pip-audit
	$(UV_RUN) detect-secrets scan $$(git ls-files -co --exclude-standard) | $(PYTHON) -c 'import json, sys; results = json.load(sys.stdin)["results"]; [print(path) for path in results]; raise SystemExit(bool(results))'

check: lock-check lint format-check type coverage security

run-api:
	$(PYTHON) -m uvicorn api.main:app --reload

run-dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py --server.address=127.0.0.1

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov
