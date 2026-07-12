# ⚽ Advanced AI Football Predictor

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11--3.14-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)

An experimental end-to-end machine-learning pipeline for retrospective football outcome and expected-goal evaluation with XGBoost.

The project includes data scraping, leakage-aware temporal feature engineering, chronological model evaluation, a FastAPI backend, and a Streamlit dashboard. Model probabilities are experimental and do not establish betting profitability.

---

## 📐 Architecture

```mermaid
graph TD
    A[Scrapers] -->|Historical Data| B[(SQLite DB)]
    A -->|Upcoming Fixtures| B
    B --> C[Feature Pipeline]
    C --> D[Model Training]
    D --> E[XGBoost Models]
    E --> F[Prediction Engine]
    F --> G[API Backend - FastAPI]
    F --> H[Dashboard - Streamlit]

```

## 🌟 Features

- **Automated Data Pipeline:** Fetches upcoming fixtures and historical match data from multiple sources.
- **Machine Learning Models:** 
  - **Outcome Classifier:** XGBoost multiclass classifier predicts Home Win, Draw, or Away Win probabilities.
  - **Goals Regressors:** XGBoost regressors with Poisson objectives estimate expected goals for both teams.
- **Honest Temporal Evaluation:** Expanding-window goal-model stacking, a separate calibration window, and an untouched chronological holdout.
- **RESTful API (`FastAPI`):** Programmatic access to the predictions, enabling easy integration with other tools or bots.
- **Interactive Dashboard (`Streamlit`):** A clean, user-friendly UI to view upcoming fixture predictions, model accuracy metrics, and expected probabilities.
- **Job Scheduler:** Automated daily updates for fetching fixtures and updating predictions.

## 🛠️ Tech Stack

- **Python 3.11–3.14**
- **Machine Learning:** `xgboost`, `scikit-learn`, `pandas`, `numpy`
- **Backend/API:** `FastAPI`, `uvicorn`, `SQLAlchemy`, `SQLite`
- **Frontend/Dashboard:** `Streamlit`
- **Web Scraping:** `BeautifulSoup`, `requests`

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dk3yyyy/football_predictor.git
   cd football_predictor
   ```

2. **Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then sync the locked development environment:**
   ```bash
   make install
   ```

   `pyproject.toml` is the only hand-edited dependency source. `uv.lock` is committed for reproducible Python 3.11–3.14 installs. After intentionally changing dependencies, run `make lock` and commit both files.

3. **Create the schema, or load the deterministic offline demo:**
   ```bash
   make init-db
   # or: make demo-data
   ```

   Schema changes are explicit Alembic migrations; importing the API, database, or scheduler never creates tables. A legacy SQLite database is copied to `*.pre-0001_harden.bak` before its first upgrade. Restore that backup to roll back because destructive downgrades are intentionally disabled.

4. **Configure Environment Variables only for optional real-data work:**
   ```bash
   cp .env.example .env
   # Edit .env and add your FOOTBALL_DATA_API_KEY
   ```

   The current season is derived automatically with a July 1 rollover. For reproducible backfills or tests, set `FOOTBALL_CURRENT_SEASON` and/or a comma-separated `FOOTBALL_SEASONS` list as shown in `.env.example`. Demo data requires no credentials or network and is always stored as `run_kind=demo`; it is not real model performance. `make demo-data` writes to the isolated `db/football_predictor_demo.db` by default, never the primary `DATABASE_URL`. Set `DEMO_DATABASE_URL` only to choose another demo-only database.

## 🏃‍♂️ Usage

### 🛠️ Development Tasks
The project includes a `Makefile` for common tasks:
- `make lint`: Run code quality checks.
- `make format-check`: Verify formatting without changing files.
- `make type`: Type-check the core Python packages.
- `make test`: Run the test suite.
- `make coverage`: Run tests with coverage reporting.
- `make security`: Check installed dependencies and scan tracked files for secrets.
- `make check`: Run the complete local CI gate.
- `make format`: Automatically format the code.
- `make init-db`: Apply migration-safe schema upgrades.
- `make demo-data`: Load the idempotent synthetic offline preview fixture.

GitHub Actions runs the quality suite on Python 3.11, 3.12, 3.13, and 3.14. Tests are offline and do not require API credentials.

### 📈 Training the Models
Before generating predictions, you need to train the machine learning models:
```bash
python -m models.train
```

### 🌐 Running the API Server
To start the FastAPI backend:
```bash
make run-api
```
The API will be available at `http://127.0.0.1:8000`. Explore the interactive docs at `/docs`.

Cross-origin access and prediction generation both default to off. API policy is configured through these optional environment variables:

| Key | Default | Accepted format and behavior |
| --- | --- | --- |
| `CORS_ORIGINS` | empty (no cross-origin access) | Comma-separated exact origins, for example `http://localhost:8501,https://preview.example.com`. Surrounding whitespace and duplicates are removed. Wildcard (`*`) origins are rejected, and credentialed CORS is not enabled. |
| `ENABLE_MUTATION_ENDPOINTS` | `false` | `1`, `true`, `yes`, or `on` enables generation (case-insensitive). Any other value leaves it disabled and `POST /predictions/generate` returns `404`. |
| `MUTATION_API_KEY` | unset | Required when generation is enabled. Send it as `Authorization: Bearer <MUTATION_API_KEY>`; the same authorization protects preview and persistent generation. Keep the value long, random, and outside source control. |

Generation is synchronous, single-instance, limited to 100 matches per request, and returns `409` on overlap. Use `?preview=true` (also accepts `1`; `false` and `0` select persistence) to run inference without writing predictions; `max_matches` may reduce the request to 1–100 fixtures. Preview requests remain disabled and authenticated like persistent requests because inference is expensive. Request bodies and unsupported query keys are rejected.

Live inference rebuilds temporal features from the complete finished-match history and fails closed once that history exceeds 5,000 matches. Deploy a persisted Elo/rolling-state checkpoint or an equivalent archival redesign before crossing this operational ceiling rather than truncating history and changing model semantics. `GET /predictions/upcoming` is capped at 100 rows. No current API endpoint accepts a caller-controlled date span.

Shared request constraints live in `api/validation.py`, backed by fixed ceilings in `config/settings.py`: page size 100 (default 50), pagination offset 10,000, inclusive date span 366 days, synchronous prediction batch 100, historical backfill configuration 10 seasons, and live feature history 5,000 matches. The current public API does not expose offset or date-range parameters; those ceilings are the required contract for any route that adds them. Upcoming reads accept only `live` or `demo`, evaluation metrics additionally accept `backtest`, and the migration-only `legacy` mode remains persistence-only. Existing documented defaults remain unchanged; oversized values, contradictory modes, and unknown fields are rejected instead of expanding work silently.

**Upgrade note:** no database migration is required for these API policy settings. Existing deployments that do not add the new variables adopt the safe defaults: no CORS and no generation endpoint. Operators intentionally enabling generation must configure both `ENABLE_MUTATION_ENDPOINTS` and `MUTATION_API_KEY`, update clients to send Bearer authentication, and use `preview=true` for a no-write verification before allowing persistent generation. Clients that previously sent unknown query keys must remove them because the API now returns `422` instead of ignoring them.

### ⏱️ Running the Scheduler
```bash
uv run --locked python -m scheduler
```

Jobs use the derived or overridden current season, coalesce delayed executions, reject overlapping instances, and surface partial failures in scheduler events and logs. Set `SCHEDULER_RUN_ON_STARTUP=true` only when an immediate live fixture fetch is intended. The in-memory scheduler is suitable for one preview process, not high availability.

Focused scheduler and persistence checks (offline; no API key or scheduler process required):
```bash
uv run --locked --extra dev pytest \
  tests/test_scheduler.py tests/test_settings.py tests/test_database.py -q
```

Focused demo safety checks (also offline):
```bash
uv run --locked --extra dev pytest \
  tests/test_demo_safety_contracts.py tests/test_database.py -q \
  -k 'demo or prediction_upsert_is_idempotent_and_separates_run_kinds or prediction_rerun_preserves_existing_evaluation or live_accuracy_excludes_backtest_and_demo_rows'
```

Run the offline demo against an explicit disposable database:
```bash
DEMO_DATABASE_URL=sqlite:////tmp/football_predictor_demo.db \
  uv run --locked --extra dev python -m db.demo_data
```

No football-data credentials or network access are required for either test command or the demo. `DEMO_DATABASE_URL` is optional; omitting it uses the isolated `db/football_predictor_demo.db`, while setting it must point to a demo-only database. Repeating the demo command is idempotent and produces the same sorted JSON report with `mode="offline_demo"`, `data_provenance="synthetic_fixture"`, counts for four matches and four predictions, and an explicit disclaimer that the output is not real model performance. Stored rows are likewise labelled `synthetic-demo`, `Synthetic Preview League`, and `run_kind=demo`. Demo API responses from `/predictions/upcoming?run_kind=demo` and `/metrics?run_kind=demo` carry the same provenance and disclaimer fields.

### 📊 Running the Streamlit Dashboard
To launch the interactive dashboard:
```bash
make run-dashboard
```


## 📂 Project Structure

```text
football_predictor/
│
├── api/                   # FastAPI backend implementation
├── config/                # Configuration settings & environment variables
├── dashboard/             # Streamlit dashboard UI
├── db/                    # Database models and SQLite setup
├── features/              # Feature engineering pipeline scripts
├── models/                # ML model definition and training scripts
├── scrapers/              # Scripts to fetch football fixture and result data
├── tests/                 # Unit testing suite
│
├── Makefile               # Task runner for development
├── pyproject.toml         # Project configuration and dependencies
├── backfill.py            # Historical data backfilling utility
├── predict_advanced.py    # Advanced prediction logic
├── seed_accuracy.py       # Displays the frozen holdout report without mutating live logs
└── README.md              # Project documentation
```

## 🤝 Contributing
Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
