# Football Forecasting Lab | Temporal ML Evaluation Pipeline

[![CI](https://github.com/dk3yyyy/football_predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/dk3yyyy/football_predictor/actions/workflows/ci.yml)
![Python 3.11–3.14](https://img.shields.io/badge/Python-3.11--3.14-3776AB?logo=python&logoColor=white)
[![MIT licence](https://img.shields.io/github/license/dk3yyyy/football_predictor)](LICENSE)

A temporal machine-learning pipeline for football forecasting and evaluation. It produces calibrated Home/Draw/Away probabilities from online team-strength ratings, a regularized logistic classifier and independent-Poisson score estimates, and keeps frozen backtests, live forecasts and synthetic interface data separate.

**Status:** experimental research and engineering project. The forecasts are uncertain estimates, not betting advice or evidence of future profitability.

[Try the offline demo](#offline-interface-demo) · [Inspect the evaluation](#verified-evaluation-snapshot) · [Understand the method](#evaluation-method) · [Run the API](#api-and-dashboard-usage) · [Contribute](CONTRIBUTING.md)

![Football Forecasting Lab Overview page using the isolated synthetic demo dataset](docs/assets/dashboard-overview.jpg)

The screenshot shows the credential-free synthetic demo. Its fictional teams and hand-authored probabilities exercise the interface; they are not model-performance evidence.

## Verified evaluation snapshot

`make benchmark` regenerates the checked-in evaluation from hash-pinned [football-data.co.uk](https://www.football-data.co.uk/) files through the same training function the production trainer uses. Each fold trains on earlier seasons, calibrates on the previous season and scores one untouched season. Reports for five leagues and an old-versus-new comparison are in [`docs/evaluation`](docs/evaluation/v4-rating-model.md).

Trainer 4.0.0 compared with the previous 3.1.0 model on the **sealed 2025-26 season**, which was scored once after every design choice was frozen (Premier League, La Liga, Serie A, Bundesliga and Ligue 1; 1,752 matches):

| Measure | 3.1.0 | 4.0.0 | Bookmaker closing |
| --- | ---: | ---: | ---: |
| Accuracy | 51.66% | 51.60% | 53.59% |
| Log loss (lower is better) | 1.0036 | **0.9968** | 0.9779 |
| Multiclass Brier (lower is better) | 0.5996 | **0.5949** | 0.5823 |

The new model produces better probabilities but **did not improve top-pick accuracy on unseen data**; the 0.06-point difference is far inside the ~1.2-point standard error. On the three development seasons used for model selection (5,330 matches) it scored 53.15% against 52.10%, which was optimistic for the reason selection implies. Neither model beats bookmaker closing probabilities on log loss or Brier score in any evaluated fold (each does edge bookmaker top-pick accuracy in two folds). Benchmark reports now include paired-bootstrap 95% intervals: pooled over 2022-23 to 2025-26, the model's log loss is worse than closing odds in all five leagues, by 0.019 to 0.023, and every interval excludes zero. On a single 380-match season even that gap is often not distinguishable from noise, so compare candidates on pooled leagues.

Trainer 4.0.1 fixes a row-order dependence in the team ratings: promoted or returning teams sharing a kickoff could receive slightly different priors depending on match-ID order. The paired comparison with 4.0.0 shows no measurable change (log-loss difference −0.00001, 95% CI −0.00006 to +0.00004 on 5,330 development matches; [evidence](docs/evaluation/v4.0.1-ordering-fix.json)), so the 4.0.0 evaluation above still describes 4.0.1.

The original six-season Premier League report for the 3.1.0 model is preserved as a [narrative report](docs/evaluation/epl-rolling-2019-2025.md) and [machine-readable JSON](docs/evaluation/epl-rolling-2019-2025.json). The operational backfill path uses Football-data.org and optional FBref collection, so it is a separate data workflow from the benchmark.

### Does the model add anything to the betting market?

This was tested with a design committed before any candidate was fitted ([pre-registration](docs/evaluation/v5-market-preregistration.md)). Inputs were Bet365 pre-closing odds, which the provider collects on Friday afternoons for weekend games, so they are available before a forecast. Closing odds were used only as the benchmark.

| Development seasons, five leagues (5,330 matches) | Log loss | Minus pre-closing odds (95% CI) |
| --- | ---: | --- |
| Model 4.0.1 alone | 0.9856 | +0.0193 (+0.0149 to +0.0237) |
| Pre-closing odds alone | **0.9663** | reference |
| Odds plus rating features (logistic stack) | 0.9700 | +0.0037 (+0.0010 to +0.0063) |
| Odds added to the model's classifier | 0.9806 | +0.0142 (+0.0103 to +0.0181) |
| Closing odds (benchmark) | 0.9638 | −0.0025 |

The pre-registered conclusion is that **the model adds no measurable information beyond pre-match odds**: combining them was worse than the odds alone. The honest live baseline is therefore the as-of pre-match market, not a claim to beat it. Reproduce with `make market-experiment` ([full results](docs/evaluation/v5-market-experiment.md)).

## Engineering highlights

- Temporal features use only results available before each kickoff, including online attack/defence and Elo ratings with promoted-team priors and season-break regression.
- Expanding-window out-of-fold goal estimates feed the outcome classifier without in-sample stacking leakage.
- Training, calibration and untouched test windows are chronological and non-overlapping.
- A logistic outcome model is calibrated before a fixed 50/50 blend with Poisson score probabilities derived from the ratings.
- One command reproduces the retrospective benchmark from hash-pinned public data.
- Model artifacts bind evaluation identity, data coverage, fitted state and a frozen holdout contract.
- `live`, `backtest`, `demo` and migration-only `legacy` rows remain separate in storage and reporting.
- FastAPI exposes bounded reads and a disabled-by-default mutation route; Streamlit presents model context and evaluation evidence.

CI is configured for Python 3.11 through 3.14. The locked environment is managed with [uv](https://docs.astral.sh/uv/).

## Contents

- [Offline interface demo](#offline-interface-demo)
- [Dashboard guide](#dashboard-guide)
- [Architecture and data boundaries](#architecture-and-data-boundaries)
- [Real-data prerequisites](#real-data-prerequisites-and-constraints)
- [Real retrospective evaluation](#real-retrospective-evaluation)
- [Evaluation method](#evaluation-method)
- [Live forecasting](#live-forecasting)
- [API and dashboard](#api-and-dashboard-usage)
- [Scheduler](#scheduler)
- [Tests and quality gates](#tests-and-quality-gates)
- [Limitations and responsible use](#known-limitations-and-responsible-use)

## Offline interface demo

This path needs no credentials or network access. It creates four fictional fixtures with hand-authored probabilities in `db/football_predictor_demo.db`. It does not train a model or create performance evidence.

### Make

Install Python `>=3.11.5,<3.15`, Git, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/dk3yyyy/football_predictor.git
cd football_predictor
make install
make demo-data
make run-dashboard
```

`make install` runs `uv sync --locked --extra dev` and creates `.venv`. Open the loopback-only Streamlit URL printed in the terminal.

### Portable uv commands

On systems without Make, including Windows, run the equivalent commands directly:

```bash
git clone https://github.com/dk3yyyy/football_predictor.git
cd football_predictor
uv sync --locked --extra dev
uv run --locked --extra dev python -m db.demo_data
uv run --locked --extra dev streamlit run dashboard/app.py --server.address=127.0.0.1
```

When `DATABASE_URL` is unset and the primary database has no prediction rows, the dashboard can select the isolated demo database. **An explicit `DATABASE_URL` always takes precedence**, even when that database contains no rows. To select a different demo-only file:

```bash
DEMO_DATABASE_URL=sqlite:////tmp/football_predictor_demo.db make demo-data
DATABASE_URL=sqlite:////tmp/football_predictor_demo.db make run-dashboard
```

Repeated demo loads are idempotent. They do not contact football providers or write to the default primary database. The dashboard displays a persistent synthetic-data notice and suppresses accuracy and calibration claims in demo context.

## Dashboard guide

The Streamlit workspace has five views:

- **Overview** shows the selected data context, model identity, operational counts and the next forecasts.
- **Upcoming forecasts** compares all three outcome probabilities and filters the loaded rows by team or minimum top-outcome probability.
- **Evaluation** reads the frozen model bundle and presents holdout coverage, selective accuracy, log loss, multiclass Brier score, baselines and calibration evidence.
- **Live results** monitors completed pre-kickoff forecasts separately from the frozen holdout and splits correct, incorrect and all evaluated rows.
- **Methodology** explains temporal splits, calibration, provenance boundaries and the limits of the available evidence.

Dashboard reads are cached for five minutes. “Refresh local data” clears that cache without contacting an external provider. The interface loads at most **50 upcoming forecasts** and **100 completed results** for the selected context. Demo, live and backtest scopes are never combined.

## Architecture and data boundaries

### Training and evaluation

```mermaid
flowchart LR
    S[Historical source data] --> F[Pre-kickoff features + online team ratings]
    F --> T[Chronological training window]
    F --> C[Separate calibration window]
    F --> H[Untouched test window]
    T --> X[Logistic outcome model]
    T --> P[Rating-anchored Poisson goal models]
    X --> K[Probability calibration]
    C --> K
    K --> E[Fixed 50/50 ensemble]
    P --> E
    E --> B[Versioned bundle + manifest + checksum]
    H --> R[Frozen holdout report]
    B --> R
```

### Runtime and provenance

```mermaid
flowchart LR
    B[Verified model bundle] --> G[Prediction generation]
    G --> L[(Live prediction rows)]
    R[(Optional retrospective rows)] --> API[FastAPI]
    L --> API
    B --> UI[Streamlit]
    L --> UI
    R --> UI
    D[Synthetic fixture generator] --> X[(Isolated demo database)]
    X --> API
    X --> UI
```

`run_kind` is the storage and reporting boundary. The schema retains `backtest` for separately generated retrospective records, but the trainer writes only versioned model artifacts; the training command itself does not create them. The frozen bundle and its holdout contract are the authoritative evaluation artifacts.

## Real-data prerequisites and constraints

The repository includes neither a third-party dataset nor a pretrained `models/model_bundle.joblib`. Real-data commands require network access, provider access and enough valid historical matches. They write to the configured database and create local model artifacts.

- Football-data.org requires an API key. Account tier and competition coverage determine which seasons are available.
- `backfill.py` also attempts FBref collection. FBref can throttle or reject automated requests; failed league/season combinations are logged and skipped, so collection may be partial.
- Provider coverage, terms, rate limits and response formats can change. Review provider terms before collecting data.
- Without overrides, configuration selects the current season and the previous two seasons. `FOOTBALL_SEASONS` accepts at most ten distinct season start years.
- The model uses results-derived, pre-kickoff temporal features and team ratings. Stored xG, possession, defensive, odds, injury and lineup fields are not training features because they lack a complete as-of snapshot contract.

Configure a local environment without committing secrets:

```bash
cp .env.example .env
# Set FOOTBALL_DATA_API_KEY in .env, then review season and database settings.
```

The default database is `db/football_predictor.db`. Set `DATABASE_URL` to an absolute SQLite URL when isolation is required. Do not commit `.env`, provider data, generated databases or model artifacts.

## Real retrospective evaluation

Apply the schema, load history, train a frozen chronological holdout and print its report:

```bash
make init-db
uv run --locked python backfill.py
uv run --locked python -m models.train
uv run --locked python seed_accuracy.py
```

Inspect collection logs and database coverage before training. At least 80 finished matches are required; training otherwise exits unsuccessfully without creating a bundle. The chronological calibration window must contain all three outcome classes. Invalid data shapes or split boundaries also stop training rather than producing a misleading artifact.

Successful training writes four files:

```text
models/model_bundle.holdout.json   auditable frozen train/calibration/test identity
models/model_bundle.joblib         fitted estimators and embedded metadata; required at runtime
models/model_bundle.manifest.json  human-readable artifact metadata and fitted-state identity
models/model_bundle.sha256         required runtime checksum sidecar
```

Runtime loading requires `model_bundle.joblib` and `model_bundle.sha256`; keep them together. Preserve all four files when sharing or archiving the evaluation so its separate holdout contract and readable manifest remain auditable. The current loader verifies the bundle checksum, then validates provenance, data coverage and fitted-state identity embedded in the bundle. It does not read the manifest or holdout JSON during normal loading. A missing bundle or checksum, checksum mismatch, or invalid embedded metadata fails closed; the dashboard reports that no evaluated model bundle is available rather than inventing coverage. Training binds source, competition and season coverage into bundle metadata. The helper label `Coverage metadata unavailable` is retained for compatibility with explicitly supplied report dictionaries, but it is not the normal loader path for a current bundle missing required provenance.

The holdout contract stores row-key manifests, chronological boundaries and content hashes. Later rows after the test window do not silently move the evaluation set. Missing, changed or newly inserted historical rows fail closed. Creating another holdout requires a new evaluation version and `allow_new_evaluation=True` through the training API. That evaluation version becomes the persisted model version; the trainer software version is recorded separately.

`seed_accuracy.py` requires the complete verified bundle, prints its frozen holdout report and does not insert retrospective rows into live logs. The checked-in rolling report’s “v2” label names that report configuration; generated bundles currently default to evaluation/model version `4.0.1`. They are different identifiers.

### Reproducible public-data benchmark

The benchmark needs network access on first run but no API key or database. Downloads are cached in the ignored `data/` directory and verified against pinned SHA-256 hashes; a revised upstream file fails closed unless `--allow-unpinned` is passed.

```bash
make benchmark                 # Premier League, test seasons 2022-23 to 2025-26
make benchmark LEAGUE=SP1      # E0, SP1, I1, D1 or F1
uv run --locked python -m evaluation.rolling --league D1 --history-start 2019 --test-seasons 2024 2025
```

Each run writes a Markdown table and JSON report with per-fold accuracy, log loss, Brier score, training-prior baselines, the rating-only Poisson score and normalized bookmaker closing probabilities.

### Backtesting is not live forecasting

Backtesting evaluates a model on historical matches after fitting and calibration on earlier windows. It does not prove how future live forecasts will perform. Separately generated `run_kind=backtest` rows remain isolated for provenance, and the frozen bundle report remains the authoritative holdout result.

## Evaluation method

The dataset is ordered by kickoff time and split into disjoint training, calibration and test windows. Goal-model features for the classifier are generated out of fold with expanding chronological training windows. The fitted classifier is calibrated on the separate calibration window. Its probabilities are blended at a fixed 50/50 weight with Home/Draw/Away probabilities derived from fitted home and away goal rates under an independent-Poisson assumption. The untouched test window is evaluated once and stored in the versioned bundle.

- **Selective accuracy:** correct predictions among rows with one unique highest-probability outcome. Probability ties are abstentions; the report shows the evaluated denominator, abstention count and coverage.
- **Log loss:** penalizes confident wrong probabilities. Lower is better.
- **Multiclass Brier:** mean squared error across Home/Draw/Away probabilities on the unscaled 0–2 range. Lower is better.
- **Classwise and maximum ECE:** calibration summaries. They are unstable on small samples and depend on binning.
- **Majority baseline:** selects the most common training-window outcome and uses the same non-tied holdout subset as selective accuracy.
- **Prior-probability baseline:** assigns the training-window class frequencies to every holdout match.

Read scores beside their baselines, sample size, class support and holdout dates. Live accuracy is operational monitoring, not the frozen evaluation.

## Live forecasting

Live generation requires a verified model bundle, upcoming fixtures and earlier finished matches in the configured database. It writes or previews `run_kind=live`; it does not recreate the frozen backtest. Persisted rows require valid UTC creation and kickoff timestamps with creation strictly before kickoff.

Set `ENABLE_MUTATION_ENDPOINTS=true` and a random `MUTATION_API_KEY` of **at least 32 characters** in the untracked `.env` file. Initialize the database and start the API:

```bash
make init-db
make run-api
```

From another terminal, authenticated preview mode runs inference without writing prediction rows:

```bash
read -rsp 'Mutation key: ' MUTATION_KEY; echo
curl -X POST \
  -H "Authorization: Bearer ${MUTATION_KEY}" \
  'http://127.0.0.1:8000/predictions/generate?preview=true&max_matches=10'
```

Preview can legitimately return `generated_count: 0` when the bundle or upcoming fixtures are absent. Persistent generation uses `preview=false` and should be enabled only after checking the database, model identity and destination. Generation is synchronous, guarded against overlap and capped at 100 matches.

## API and dashboard usage

A fresh database must be migrated before API readiness checks, generation or scheduler leases can work:

```bash
make init-db
make run-api
```

In another terminal, start the dashboard:

```bash
make run-dashboard
```

The API listens on `http://127.0.0.1:8000`; interactive documentation is at `http://127.0.0.1:8000/docs`.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
curl 'http://127.0.0.1:8000/predictions/upcoming?run_kind=live&limit=20'
curl 'http://127.0.0.1:8000/metrics?run_kind=live&model_name=temporal-rating-stack&model_version=4.0.1&artifact_id=<bundle-build-id>'
```

CORS and mutation endpoints are disabled by default. CORS requires an explicit `CORS_ORIGINS` allowlist; wildcard origins are rejected. Mutation access requires the enable flag, a key of at least 32 characters and a matching Bearer token.

Upcoming reads expose `live` or `demo`. `/metrics` also accepts `backtest`, requires an explicit `model_version`, and requires an explicit `artifact_id`. It returns evaluated count, correct count and accuracy for one immutable artifact and run kind. Probability ties are abstentions and are **excluded from live/API accuracy**, so the evaluated count can be smaller than the number of completed rows. Demo requests return provenance and a non-performance notice. Probabilistic scores come from the frozen bundle and the dashboard’s Evaluation page; `legacy` remains migration-only.

## Scheduler

Migrate the database before starting the scheduler:

```bash
make init-db
ENABLE_SCHEDULER=true SCHEDULER_RUN_ON_STARTUP=false \
  uv run --locked python -m scheduler
```

The explicit enable flag starts scheduled jobs without an immediate fetch. Set `SCHEDULER_RUN_ON_STARTUP=true` only when an immediate live fixture fetch is intentional and credentials are configured.

| Job | UTC schedule |
| --- | --- |
| Fixtures | Daily at 02:00 |
| Results | Daily at 04:00 |
| Squad statistics | Mondays at 06:00 |
| Injuries | Daily at 08:00 |
| Odds | Daily at 10:00 |

APScheduler holds the in-process schedule. Database-backed owner leases prevent overlapping work across enabled instances. Delayed runs coalesce, provider failures remain observable as failed jobs, and partial source failures are logged. This is not a high-availability scheduler.

## Tests and quality gates

The pytest suite is offline and needs no provider credentials:

```bash
make test
```

Run all canonical checks with:

```bash
make check
```

`make check` verifies the lockfile, Ruff lint and formatting, mypy over every tracked Python file, and coverage across the API, dashboard, scheduler, migrations, model code and supporting packages with a 69% minimum. It also checks installed-package consistency, dependency advisories, and scans tracked plus unignored untracked files for secrets. Security checks may need network access for current advisory data.

Focused documentation and dashboard contracts:

```bash
uv run --locked --extra dev pytest tests/test_dashboard.py tests/test_documentation.py -q
```

GitHub Actions runs the quality suite on Python 3.11, 3.12, 3.13 and 3.14, plus a separate security job.

## Data access, migrations and provenance

Football-data.org is the main authenticated fixture/result source. Other adapters are experimental and may be affected by site changes, robots policies, throttling or incomplete coverage. The project does not bundle third-party datasets.

Schema changes use Alembic migrations. Before SQLite advances to the current `0005_match_detail_source` revision, the online backup API writes `*.pre-0005_match_detail_source.bak` with owner-only permissions and verifies its integrity, including committed WAL state. Destructive downgrade is disabled; stop writers and restore the backup to roll back. Importing the API, database or scheduler does not create tables.

Synthetic rows use fictional team names, `source=synthetic-demo`, `model_name=synthetic-demo-model`, `model_version=fixture-v1` and `run_kind=demo`. They are interface fixtures, not observations or model output.

## Known limitations and responsible use

- Football outcomes depend on information absent from this feature set.
- Provider availability, coverage and historical completeness vary.
- Calibration estimates are unstable on small holdouts.
- Historical results can become stale under distribution shift.
- Live accuracy alone does not measure probability quality, and the API does not expose log loss, Brier score, calibration error or evaluation dates.
- Expected goals are model estimates, not exact-score forecasts.
- The scheduler is disabled unless `ENABLE_SCHEDULER=true`.
- Live feature reconstruction fails closed above 50,000 finished matches until temporal state is persisted; rebuilding about 21,600 matches takes roughly three seconds.
- Team ratings assume domestic-league data. A team that changes competition across a season break is treated as promoted.

Use this repository for learning, reproducible forecasting experiments and sports analytics. Do not treat its output as a guarantee, financial recommendation, safety-critical signal or substitute for independent judgment. Check data provenance, model identity, sample size and evaluation dates before communicating a result.

## Project layout

```text
api/              FastAPI application and request validation
dashboard/        Streamlit pages and presentation helpers
config/           Runtime settings and safety limits
db/               SQLAlchemy persistence and synthetic demo loader
docs/             Checked-in evaluation evidence and visual assets
evaluation/       Reproducible football-data.co.uk benchmark
features/         Temporal feature engineering
migrations/       Alembic environment and revision files
models/           Training, artifact persistence and inference
scrapers/         External data adapters
tests/            Offline unit and integration tests
backfill.py       Historical loading entry point
scheduler.py      Scheduled collection and lease coordination
seed_accuracy.py  Read-only frozen holdout report
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow and [SECURITY.md](SECURITY.md) for vulnerability reporting. The `predict_*`, `suggest_bets.py` and `scratch/` utilities are not the canonical documented entry points; use the workflows above when evaluating or operating the current system.

## License

MIT. See [LICENSE](LICENSE).
