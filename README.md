# Football Forecasting Lab

An experimental football forecasting and sports-analytics project. It produces Home/Draw/Away probabilities, keeps live, retrospective backtest and synthetic demo records separate, and evaluates a frozen chronological holdout with proper probabilistic scores.

Probabilities are uncertain estimates, not certainties or financial recommendations. Retrospective performance does not establish future accuracy or betting profitability.

## What is included

- Temporal feature engineering using only information available before kickoff
- Expanding-window out-of-fold goal-model stacking
- Separate chronological training, calibration and test windows
- Accuracy, log loss, unscaled multiclass Brier score and calibration error
- Training-derived majority-class and prior-probability baselines
- FastAPI reads and guarded prediction generation
- Streamlit views that keep live, backtest and synthetic demo contexts separate
- Deterministic, credential-free synthetic data for interface testing

Python 3.11 through 3.14 is supported. The locked environment is managed with [uv](https://docs.astral.sh/uv/).

## Architecture and data boundaries

```mermaid
flowchart LR
    S[External football sources] --> M[(SQLite matches)]
    M --> F[Pre-kickoff feature pipeline]
    F --> T[Chronological train / calibrate / test]
    T --> B[Versioned model bundle]
    B --> P[Prediction service]
    P --> L[(Live prediction rows)]
    T --> R[(Backtest rows)]
    D[Synthetic fixture generator] --> X[(Isolated demo database)]
    L --> API[FastAPI]
    R --> API
    X --> API
    B --> UI[Streamlit evaluation]
    L --> UI
    X --> UI
```

`run_kind` is the provenance boundary: `live`, `backtest`, `demo` and migration-only `legacy` rows are never combined in dashboard metrics. The model bundle, not prediction-log naming conventions, is the authoritative frozen holdout artifact.

## Offline interface demo

This path needs no credentials or network access. It creates four fictional fixtures with hand-authored probabilities in `db/football_predictor_demo.db` and does not train a model or create performance evidence.

```bash
git clone https://github.com/dk3yyyy/football_predictor.git
cd football_predictor
make install
make demo-data
make run-dashboard
```

Open the local Streamlit URL printed in the terminal. When the primary database has no prediction rows, the dashboard selects the isolated demo database and displays a persistent synthetic-data notice. Expect two scheduled fictional fixtures. Accuracy and calibration claims are suppressed in demo context.

To choose a different demo-only file:

```bash
DEMO_DATABASE_URL=sqlite:////tmp/football_predictor_demo.db make demo-data
DATABASE_URL=sqlite:////tmp/football_predictor_demo.db make run-dashboard
```

Repeated demo loads are idempotent. They do not call football providers or write to the default primary database.

## Real retrospective evaluation

This path writes historical data and a model artifact locally. Before running it, review these constraints:

- A Football-data.org API key is required for its authenticated endpoints.
- Historical loading requires network access and writes to the configured SQLite database.
- Provider coverage, rate limits and response formats can change; no scraper is guaranteed to remain available.
- Competitions and seasons come from `config/settings.py` and optional `FOOTBALL_CURRENT_SEASON` / `FOOTBALL_SEASONS` overrides.
- Historical xG, odds, injuries and lineups are excluded unless a reliable as-of snapshot contract exists.

Configure a local environment without committing secrets:

```bash
cp .env.example .env
# Set FOOTBALL_DATA_API_KEY in .env, then review season and database settings.
```

Apply the schema, load history, train, print the frozen report, then start the interfaces:

```bash
make init-db
uv run --locked python backfill.py
uv run --locked python -m models.train
uv run --locked python seed_accuracy.py
make run-dashboard
make run-api
```

At least 80 finished matches are required; training otherwise exits without creating a bundle. The calibration window must contain all three outcome classes. `seed_accuracy.py` prints bundle metadata and does not insert retrospective rows into live logs.

The training artifact records model/schema versions, split boundaries and counts, holdout hash, label order, scores, baselines, calibration method and limitations. If source, competition or season coverage is absent from an older bundle, the dashboard says `Coverage metadata unavailable` rather than inferring it.

## Evaluation method

The dataset is sorted by kickoff time and split into disjoint training, calibration and test windows. Goal-model features for the classifier are generated out of fold with expanding chronological training windows. The fitted classifier is calibrated on the separate calibration window. The untouched test window is evaluated once and stored in the versioned bundle.

Metrics shown by the dashboard:

- **Accuracy:** share of matches where the highest-probability outcome was correct. Higher is better.
- **Log loss:** penalizes confident wrong probabilities. Lower is better.
- **Multiclass Brier:** mean squared error across Home/Draw/Away probabilities, using the unscaled 0–2 range. Lower is better.
- **Classwise and maximum ECE:** summary calibration error. Lower is better, but estimates from small samples are unstable.
- **Majority baseline:** always selects the most common training-window outcome.
- **Prior-probability baseline:** assigns the training-window class frequencies to every holdout match.

Live accuracy is operational monitoring and is displayed separately from the frozen holdout. The dashboard calculates rolling live results oldest to newest and discloses the sample and evaluation window.

## API and dashboard

Start the dashboard:

```bash
make run-dashboard
```

Start the API:

```bash
make run-api
```

The API listens on `http://127.0.0.1:8000`; interactive documentation is at `http://127.0.0.1:8000/docs` while the server is running.

CORS and mutation endpoints are disabled by default. Enabling prediction generation requires both `ENABLE_MUTATION_ENDPOINTS=true` and a long random `MUTATION_API_KEY`; callers must send it as a Bearer token. Use `POST /predictions/generate?preview=true` for authenticated no-write inference before allowing persistent generation. Generation is synchronous, single-instance and capped at 100 matches.

Upcoming reads expose `live` or `demo`. Evaluation metrics additionally accept `backtest`. `legacy` remains migration-only. API validation rejects unknown fields, unsupported run kinds and oversized requests.

## Scheduler

```bash
uv run --locked python -m scheduler
```

Jobs coalesce delayed runs, reject overlap and log partial failures. `SCHEDULER_RUN_ON_STARTUP=true` intentionally triggers an immediate live fetch. The in-memory scheduler is suitable for one preview process, not high availability.

## Tests and quality gates

All tests are offline and need no provider credentials.

```bash
make test
make lint
make format-check
make type
make coverage
make security
make check
```

`make check` verifies the lockfile, Ruff lint/format, mypy, coverage tests, installed-package consistency, dependency advisories and tracked-file secret scanning. GitHub Actions runs the quality suite on Python 3.11, 3.12, 3.13 and 3.14.

Focused dashboard and documentation contracts:

```bash
uv run --locked --extra dev pytest tests/test_dashboard.py tests/test_documentation.py -q
```

Focused scheduler, database and synthetic-data contracts:

```bash
uv run --locked --extra dev pytest \
  tests/test_scheduler.py tests/test_settings.py tests/test_database.py \
  tests/test_demo_safety_contracts.py -q
```

## Data access and provenance

Football-data.org is the main authenticated fixture/result source. Other scraper modules are experimental and may be affected by site changes, robots policies, throttling or incomplete historical coverage. Review provider terms before use. The project does not bundle third-party datasets.

Schema changes use explicit Alembic migrations. A legacy SQLite database is copied to `*.pre-0001_harden.bak` before its first upgrade. Destructive downgrade is disabled; restore that backup to roll back. Importing the API, database or scheduler does not create tables.

Synthetic rows use fictional team names, `source=synthetic-demo`, `model_name=synthetic-demo-model`, `model_version=fixture-v1` and `run_kind=demo`. They are interface fixtures, not observations or model output.

## Known limitations and responsible use

- Football outcomes are noisy and affected by information absent from this feature set.
- Provider availability, league coverage and historical completeness vary.
- Calibration and classwise metrics are unstable on small holdouts.
- A historical holdout can still become stale under distribution shift.
- Live accuracy alone does not measure probability quality.
- Expected goals are model estimates, not exact-score forecasts.
- No result in this repository establishes profitability or supports wagering decisions.
- The scheduler is single-process and in-memory.
- Live feature reconstruction currently fails closed above 5,000 finished matches until a persisted temporal-state design is added.

Use the project for learning, reproducible forecasting experiments and sports analytics. Do not treat its output as a guarantee, financial recommendation or substitute for independent judgment.

## Project layout

```text
api/            FastAPI application and request validation
dashboard/      Streamlit UI and testable query/presentation helpers
config/         Runtime settings and fixed safety limits
db/             SQLAlchemy schema, migrations and synthetic demo loader
features/       Temporal feature engineering
models/         Training, bundle persistence and inference
scrapers/       External data adapters
tests/          Offline unit and integration tests
backfill.py     Historical loading entry point
seed_accuracy.py  Read-only frozen holdout report
```

## License

MIT. See [LICENSE](LICENSE).
