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

   The current season is derived automatically with a July 1 rollover. For reproducible backfills or tests, set `FOOTBALL_CURRENT_SEASON` and/or a comma-separated `FOOTBALL_SEASONS` list as shown in `.env.example`. Demo data requires no credentials or network and is always stored as `run_kind=demo`; it is not real model performance.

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

Cross-origin access defaults to off. Set `CORS_ORIGINS` to a comma-separated explicit allowlist such as `http://localhost:8501`; wildcard origins are rejected and credentialed CORS is not used. `POST /predictions/generate` is hidden by default. A preview operator must set both `ENABLE_MUTATION_ENDPOINTS=true` and a long `MUTATION_API_KEY`, then send `Authorization: Bearer YOUR_PREVIEW_KEY`. Generation is synchronous, single-instance, and returns `409` on overlap.

### ⏱️ Running the Scheduler
```bash
uv run --locked python -m scheduler
```

Jobs use the derived or overridden current season, coalesce delayed executions, reject overlapping instances, and surface partial failures in scheduler events and logs. Set `SCHEDULER_RUN_ON_STARTUP=true` only when an immediate live fixture fetch is intended. The in-memory scheduler is suitable for one preview process, not high availability.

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
