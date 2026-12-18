# Trainer 4.0.0: online team ratings

## Verdict

**Better probabilities, unchanged top-pick accuracy on unseen data. Still not competitive with bookmaker closing probabilities.**

Trainer 4.0.0 (`temporal-rating-stack`) replaces the 3.1.0 XGBoost stack (`temporal-stacked-xgboost`). On the sealed 2025-26 season across five leagues it lowered log loss and multiclass Brier score, but it did not improve top-pick accuracy. These are retrospective results, not evidence of future accuracy or betting profitability.

## What changed

- **Online team ratings** (`FeaturePipeline.compute_team_ratings`). One chronological pass emits, before each kickoff:
  - attack and defence ratings on the log goal-rate scale, with a learned per-competition base rate and home advantage, giving expected home and away goals;
  - an Elo rating with home advantage and a goal-margin multiplier;
  - exponentially weighted goals for, goals against and points.
- **Promoted-team priors.** Teams that are new, return after a long absence, or change competition across a season break start below their competition's mean instead of at the league average. This was the largest single improvement during development.
- **Season-break regression.** Attack and defence ratings move 15% of the way back towards the competition mean at each season break.
- **Score model.** A Poisson GLM on the ratings' log expected goals replaces the XGBoost count regressor.
- **Outcome classifier.** Strongly regularized multinomial logistic regression replaces the depth-3 XGBoost classifier.
- **Unchanged contracts.** Sigmoid calibration on a separate window, the fixed 50/50 classifier/Poisson blend, frozen holdouts and bundle provenance all work as before.

Rating hyper-parameters are recorded in `features.pipeline.RatingConfig` and in each bundle's `feature_parameters` metadata.

## Protocol

Both models were scored with the same code path and data:

- [football-data.co.uk](https://www.football-data.co.uk/) files pinned by SHA-256.
- One as-of feature pass from 2019-20 onward.
- Each fold trains on seasons up to two before the test season, calibrates on the previous season, and scores the test season once.

The 3.1.0 baseline was run from commit `7551c51` with the same loader. Selection discipline:

- **Development seasons:** 2022-23, 2023-24 and 2024-25. All 4.0.0 design choices were made on Premier League development folds, then checked on the other four leagues' development folds.
- **Sealed season:** 2025-26. It was scored once, for every league, after every choice was frozen. Nothing was changed after seeing it.

Reproduce any league with:

```bash
uv run --locked python -m evaluation.rolling --league E0 --output-dir docs/evaluation
```

## Results

Pooled over Premier League, La Liga, Serie A, Bundesliga and Ligue 1 (from [`v4-model-comparison.json`](v4-model-comparison.json)):

| Split | Matches | Model | Accuracy | Log loss | Brier |
|---|---:|---|---:|---:|---:|
| Development (15 folds) | 5,330 | 3.1.0 | 52.10% | 0.9949 | 0.5935 |
| | | **4.0.0** | **53.15%** | **0.9856** | **0.5876** |
| | | Bookmaker closing | 54.99% | 0.9638 | 0.5727 |
| Sealed 2025-26 (5 folds) | 1,752 | 3.1.0 | 51.66% | 1.0036 | 0.5996 |
| | | **4.0.0** | 51.60% | **0.9968** | **0.5949** |
| | | Bookmaker closing | 53.59% | 0.9779 | 0.5823 |

How each split went:

- **Development:** 4.0.0 beat 3.1.0 on log loss in 13 of 15 folds and on accuracy in 14 of 15.
- **Sealed season:** it beat 3.1.0 on log loss in 3 of 5 leagues (Premier League, Serie A, Bundesliga) and on accuracy in 3 of 5.
- **Accuracy:** the pooled sealed difference (−0.06 points) is far inside its standard error of about 1.2 points. The new model therefore **did not improve top-pick accuracy on unseen data**. The development-season accuracy gain was optimistic, as selection on those seasons would predict.
- **Probability quality:** log loss and Brier improved on both splits, which is the more reliable signal of a better model.

Premier League sealed season, which had an unusually high 27% draw rate:

| Model | Accuracy | Log loss | Brier |
|---|---:|---:|---:|
| 3.1.0 | 48.42% | 1.0432 | 0.6296 |
| 4.0.0 | 46.58% | 1.0298 | 0.6207 |
| Bookmaker closing | 49.47% | 1.0131 | 0.6082 |

Per-league fold tables are in the generated `*-rolling-1920-2223-2324-2425-2526.md` reports beside this file.

## 4.0.1: order-independence fix

A review found that `compute_team_ratings` processed teams sharing a kickoff one at a time, so a promoted or returning team's starting rating could depend on match-ID order. Reversing the order within each kickoff changed 1,898 of 2,660 Premier League rows (largest change 0.045 expected goals, 7.2 Elo points), because the first difference propagated through later updates.

Trainer 4.0.1 decides every entry and season-break reset from the pre-kickoff state and applies them together, and sums league-level updates with exactly rounded arithmetic. Reordering now changes no value. Regression tests cover a hostile same-kickoff case and random permutations.

The fix was adopted for correctness, not for its score, and changed no setting. Paired over the same matches ([`v4.0.1-ordering-fix.json`](v4.0.1-ordering-fix.json)):

| Split | Matches | Log loss 4.0.0 | Log loss 4.0.1 | Difference (95% CI) | Top picks changed |
|---|---:|---:|---:|---|---:|
| Development | 5,330 | 0.9856 | 0.9856 | −0.00001 (−0.00006 to +0.00004) | 2 |
| 2025-26 | 1,752 | 0.9968 | 0.9969 | +0.00008 (−0.00007 to +0.00023) | 3 |

The results above therefore also describe 4.0.1. The per-league reports beside this file were regenerated with 4.0.1 and now include paired-bootstrap intervals for the gap to closing odds.

## Ideas tested and rejected during development

| Idea | Outcome |
|---|---|
| XGBoost classifier with the new rating features | Worse log loss than the logistic classifier; overfit on 2,000–3,000 training matches. |
| Fitting the classifier/Poisson blend weight on the calibration season | Overfit that single season; the fixed 50/50 blend scored better. |
| Dixon-Coles low-score correction | Fitted ρ was about −0.01; draws were already well calibrated, so it made no difference. |
| Multinomial recalibration of Poisson probabilities | No improvement over raw rating probabilities. |
| Mixing Championship (E1) data into Premier League ratings | Hurt, because rating scales differ between divisions. |
| Shots-on-target-weighted ratings | Small log-loss gain (about 0.003), but the live data source does not supply shots, so it was left out to keep training and live features identical. |
| Eleven seasons of history instead of six | Mixed: better development log loss, worse on the sealed Premier League season. The canonical benchmark keeps the six-season window used by the original report. |

## Limitations

- Accuracy differences below about 2.5 points on one 380-match season are statistical noise.
- Team ratings assume domestic-league data. A team that changes competition across a season break is treated as promoted, which would be wrong for relegated teams if lower divisions were ingested.
- The remaining gap to closing odds reflects information the market prices and results-only features lack, such as lineups, injuries and late team news.
- Independent Poisson goals, no transaction costs, no bet selection, and no profitability study.
- Historical performance does not guarantee future performance.
