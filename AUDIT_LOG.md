# Branch audit log

Audit timestamp: 2026-07-12T18:59:21+00:00

## Scope and starting state

- Branch: `repair/football-predictor-hardening`
- Audited HEAD: `9daf2f0fc39384ce5b3e4893095abe5e1fd1840b`
- Comparison base: `origin/main` / merge base `196862f2cfaf352590a08e4c28222de155e8438d`
- Starting working tree: clean; no staged or unstaged changes
- Branch range reviewed: 18 commits, 54 changed files

## Evidence reviewed

- Complete branch name/status, stat and numstat diff against the merge base
- Commit graph and commit-by-commit history, including the provenance, migration and packaging follow-ups
- Public claims and usage instructions in `README.md`
- Holdout split, OOF stacking, calibration, metrics and bundle metadata in `models/train.py`
- Live inference identity and persistence in `models/predict.py`
- API validation, authentication, CORS and metric filtering in `api/main.py` and `api/validation.py`
- Prediction identity, outcome updates and metric queries in `db/database.py`
- Legacy-data provenance and correctness recomputation in `migrations/versions/0001_harden_schema.py`
- Dashboard scope filtering, labels and bundle-only holdout reporting in `dashboard/app.py` and `dashboard/helpers.py`
- Synthetic fixture provenance in `db/demo_data.py`
- Scheduler defaults and startup behavior in `scheduler.py` and `config/settings.py`
- Documentation, dashboard, temporal-training, prediction-generation and database regression tests
- Tracked-file and dependency security checks

## Findings and corrections

No additional unsupported public metric, embedded secret, production credential, unsafe production binding, or accidental mixing of live, backtest, demo and legacy results was found at the audited HEAD. No application-code or public-copy correction was required in this pass.

The branch already removes the untraceable `56% backtest`, “value bet” and “high-confidence” claims from the base branch. It also replaces the old in-sample/backfilled accuracy path with a bundle-backed frozen holdout report, disables confidence-only betting recommendations, labels synthetic fixtures explicitly, and keeps migrated rows as `legacy` rather than inferring live or backtest provenance.

Consequential backend changes appear deliberate and tested rather than accidental: mutation endpoints and CORS are disabled by default, API generation is authenticated and bounded, compatibility prediction scripts use read-only canonical fixtures, evaluated prediction outcomes survive reruns, and scheduler startup fetching is opt-in. Running the scheduler process still enables its configured cron jobs; this is documented and no scheduler or deployment was activated during the audit.

## Metric provenance

- The repository ships no real evaluated dataset or model bundle, so it publishes no genuine numeric performance result.
- Holdout metrics originate in `models/train.py`: kickoff-group chronological train/calibration/test windows, expanding-window OOF goal predictions for stack training, a frozen prefit classifier calibrated on the later calibration window, and one untouched test-window evaluation.
- Bundle metadata records sample count, class support, exact split boundaries, holdout row-key hash, accuracy, log loss, unscaled multiclass Brier score, classwise/maximum ECE, training-derived baselines, calibration method, runtime versions and limitations.
- `seed_accuracy.py` is read-only and prints that stored bundle report; it does not insert retrospective prediction rows.
- Dashboard Evaluation reads only bundle metadata. Stored `live`, `backtest` and `demo` rows are separate selector scopes; demo performance is suppressed and stored backtest rows are not presented as the authoritative holdout.
- API `/metrics` reports descriptive accuracy only for one explicit model name, model version and `live` or `backtest` run kind. Demo requests return a non-performance notice; `legacy` is not publicly evaluable.

## Verification completed

- Focused provenance/dashboard/training/database suite: `59 passed`
- Canonical `make check`: lockfile check, Ruff lint/format, mypy, coverage suite, package consistency, dependency audit and secret scan all passed; pytest reported `211 passed`
- `make security`: dependency consistency passed, no known third-party vulnerabilities were reported, and tracked-file secret scanning returned no findings
- Additional repository text scan found no private-key, GitHub-token, AWS-key or non-placeholder generic secret assignment
- `git diff --check` passed for the complete branch range

The canonical pytest run emitted 67 `ResourceWarning` messages for unclosed SQLite connections in tests. They did not fail the gate, but connection disposal is a remaining test-hygiene issue and was not changed because it is outside this provenance audit.

## Focused human review

- `models/train.py` and `features/pipeline.py`: temporal methodology and train/serve parity
- `migrations/versions/0001_harden_schema.py`: legacy deduplication, provenance assignment and correctness recomputation before applying to valuable data
- `api/main.py` and `scheduler.py`: intended operational policy, authentication and external-fetch behavior
- `dashboard/app.py` and `dashboard/helpers.py`: final wording and visual distinction among holdout, live monitoring, stored backtest rows and synthetic demo data
- `README.md`: provider prerequisites, responsible-use wording and operational instructions

No merge, deployment, remote mutation, production credential use, scheduler activation or external provider call was performed.
