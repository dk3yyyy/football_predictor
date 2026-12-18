# Pre-registration: does the model add information to pre-match odds?

Committed before any market-aware candidate was fitted or scored. Results go in `v5-market-experiment.md`; this file is not edited afterwards.

## Question

Trainer 4.0.1 uses results-derived features only. Its log loss is worse than bookmaker closing odds in all five benchmark leagues (by 0.019 to 0.023, every 95% interval excluding zero). Closing odds price lineups, injuries and late team news.

The question is whether combining the model with **pre-match odds available before the forecast** beats those odds alone. Beating the 4.0.1 model is not the test: any market-aware candidate is expected to do that almost by construction.

## Data and timing

- **Source.** football-data.co.uk files already pinned by SHA-256 in `evaluation/pinned_sources.json`, for 2019-20 to 2025-26 in E0, SP1, I1, D1 and F1.
- **Market input.** Bet365 pre-closing odds (`B365H`, `B365D`, `B365A`), normalized to probabilities. The provider states these are collected on Friday afternoons for weekend games and Tuesday afternoons for midweek games, so they are available before a forecast made after collection.
- **Benchmark only.** Closing odds (`B365CH`, `B365CD`, `B365CA`) are never used as model inputs.
- **Coverage.** Matches without pre-closing odds are excluded from every candidate's comparison and reported as coverage.

## Folds

- **Development folds (selection):** 2022-23, 2023-24 and 2024-25 in each league (15 folds).
- **Training window:** each fold trains on every earlier season from 2019-20, and calibrates where a candidate needs it on the season before the test season, exactly as `evaluation.rolling` does.
- **2025-26:** reported as post-selection information only. It was already used to evaluate 4.0.0, so it is **not** a sealed test for any candidate here.
- **Sealed test:** the completed 2026-27 season, scored once after it ends, with the candidate chosen below frozen.

## Candidates (fixed; no settings will be changed after seeing results)

| Name | Definition |
|---|---|
| C0 | Trainer 4.0.1 unchanged (`fit_and_evaluate_split`). |
| C1 | Market only: normalized pre-closing Bet365 probabilities. |
| C2 | Market-aware stack. Multinomial logistic regression (`C=1.0`, standardized inputs, `max_iter=5000`) on six features: the market's home/away log-odds `log(m_home/m_away)`, the market draw logit `log(m_draw/(1-m_draw))`, `rating_goal_log_ratio`, `log(rating_home_goals)`, `log(rating_away_goals)` and `rating_elo_home_expectancy`. Fitted on all priced rows before the test season. No separate calibration, no blend. |
| C3 | Minimal integration: trainer 4.0.1 with the two market log-odds features appended to the classifier's inputs; goal models, calibration and the fixed 50/50 blend unchanged. |

## Metrics and decision rule

- **Primary metric:** per-match log-loss difference, candidate minus C1, pooled over all priced development matches, with a paired bootstrap 95% interval (2,000 resamples, seed 20261218, `evaluation.rolling.paired_bootstrap`).
- **Secondary metrics:** the same difference against C0 and against closing odds; accuracy and Brier score per candidate.

**Decision:**
1. If C2 or C3 has a primary interval entirely below zero, the better of the two (by pooled development log loss) becomes the v5 candidate. It then gets an as-of odds snapshot pipeline for live use and the sealed 2026-27 test.
2. If neither interval is entirely below zero, the conclusion is that the model adds no measurable information beyond pre-match odds. In that case the live product should present the pre-match market as its reference forecast rather than claim to improve on it, and no snapshot pipeline is built for a model that does not beat its own input.

Whatever the outcome, results are reported in full, including candidates that lose.
