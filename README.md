# ⚽ Advanced AI Football Predictor

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11--3.14-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)

An end-to-end Machine Learning pipeline that predicts football match outcomes, expected goals, and highlights value bets using XGBoost.

This project encompasses data scraping, feature engineering, model training, an API backend (FastAPI), and an interactive frontend dashboard (Streamlit) to present high-confidence match predictions and betting suggestions.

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
    F --> I[Betting Suggestions]
```

## 🌟 Features

- **Automated Data Pipeline:** Fetches upcoming fixtures and historical match data from multiple sources.
- **Machine Learning Models:** 
  - **Outcome Classifier:** XGBoost multiclass classifier predicts Home Win, Draw, or Away Win probabilities.
  - **Goals Regressors:** XGBoost regressors with Poisson objectives estimate expected goals for both teams.
- **Betting Engine (`suggest_bets.py`):** Automatically identifies and suggests the best value bets based on calculated model confidence and projected goal totals.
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

3. **Configure Environment Variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your FOOTBALL_DATA_API_KEY
   ```

   The current season is derived automatically with a July 1 rollover. For reproducible backfills or tests, set `FOOTBALL_CURRENT_SEASON` and/or a comma-separated `FOOTBALL_SEASONS` list as shown in `.env.example`.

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

### 📊 Running the Streamlit Dashboard
To launch the interactive dashboard:
```bash
make run-dashboard
```

### 💰 Getting Betting Suggestions
To get a quick terminal output of the top recommended bets for today:
```bash
python suggest_bets.py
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
├── suggest_bets.py        # Analyzes predictions to output recommended bets
└── README.md              # Project documentation
```

## 🤝 Contributing
Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
