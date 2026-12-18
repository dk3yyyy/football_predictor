.PHONY: install lock lock-check init-db demo-data benchmark market-experiment lint format format-check type test coverage pip-check bandit security check run-api run-dashboard clean

UV ?= uv
UV_RUN = $(UV) run --locked --extra dev
PYTHON = .venv/bin/python
TRACKED_PYTHON = $(shell git ls-files '*.py')
# Generated evaluation reports and pinned source hashes contain SHA-256 digests, not secrets.
SECRET_SCAN_EXCLUDE = ^(docs/evaluation/.*\.json|evaluation/pinned_sources\.json)$$
BANDIT_TARGETS = api config dashboard db evaluation features migrations models scrapers scheduler.py backfill.py seed_accuracy.py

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

LEAGUE ?= E0
benchmark:
	$(UV_RUN) python -m evaluation.rolling --league $(LEAGUE) --output-dir docs/evaluation

market-experiment:
	$(UV_RUN) python -m evaluation.market --output-dir docs/evaluation

lint:
	$(UV_RUN) ruff check $(TRACKED_PYTHON)

format:
	$(UV_RUN) ruff format $(TRACKED_PYTHON)

format-check:
	$(UV_RUN) ruff format --check $(TRACKED_PYTHON)

type:
	$(UV_RUN) mypy $(TRACKED_PYTHON)

test:
	$(UV_RUN) pytest -q

coverage:
	$(UV_RUN) pytest --cov=config --cov=db --cov=evaluation --cov=features --cov=models --cov=scrapers --cov=api --cov=dashboard --cov=scheduler --cov=migrations --cov-report=term-missing --cov-fail-under=69

pip-check:
	$(UV) pip check --python $(PYTHON)

bandit:
	$(UV_RUN) bandit -c .bandit -r $(BANDIT_TARGETS) -ll

security: pip-check bandit
	$(UV_RUN) pip-audit
	$(UV_RUN) detect-secrets scan --exclude-files '$(SECRET_SCAN_EXCLUDE)' $$(git ls-files -co --exclude-standard) | $(PYTHON) -c 'import json, sys; results = json.load(sys.stdin)["results"]; [print(path) for path in results]; raise SystemExit(bool(results))'

check: lock-check lint format-check type coverage security

run-api:
	$(PYTHON) -m uvicorn api.main:app --reload

run-dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py --server.address=127.0.0.1

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov
