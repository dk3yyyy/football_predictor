# English Premier League rolling-origin evaluation

## Status

**Experimental, not competitive with bookmaker closing probabilities.**

The v2 model learns real predictive signal and consistently beats naive baselines, but it does not beat normalized Bet365 closing probabilities. These are retrospective results, not evidence of future accuracy or betting profitability.

## Data

- Provider: [football-data.co.uk](https://www.football-data.co.uk/)
- Competition: English Premier League (`E0`)
- Seasons downloaded: 2019-20 through 2024-25
- Total matches: 2,280
- Evaluation protocol: three expanding-window folds
- Untouched test seasons: 2022-23, 2023-24, 2024-25
- Total test matches: 1,140
- Bookmaker benchmark: normalized Bet365 closing odds, excluded from model features

Every fold trains on earlier seasons, calibrates on the immediately preceding season, and evaluates once on the next untouched season. Temporal features and goal-model out-of-fold predictions use only matches with earlier kickoff timestamps.

## Model change selected before final confirmation

Candidate selection used the 2022-23 and 2023-24 folds. The selected configuration was then evaluated once on the reserved 2024-25 confirmation season.

The selected v2 configuration:

- Reduces XGBoost classifier depth from 6 to 3.
- Adds stronger regularization.
- Converts the two fitted goal rates into independent-Poisson Home/Draw/Away probabilities.
- Uses a fixed 50/50 blend of calibrated classifier and Poisson probabilities.
- Does not use bookmaker odds, post-match fields from the predicted fixture, xG, injuries or lineups.

Reserved 2024-25 confirmation results:

| Metric | v1 | v2 | Bookmaker benchmark |
|---|---:|---:|---:|
| Accuracy | 49.21% | **52.11%** | 54.28% |
| Log loss (lower is better) | 1.0214 | **0.9954** | 0.9708 |
| Multiclass Brier (lower is better) | 0.6130 | **0.5952** | 0.5787 |

## Rolling-origin results

| Test season | Accuracy model / majority / bookmaker | Log loss model / prior / bookmaker | Brier model / prior / bookmaker |
|---|---|---|---|
| 2022-23 | 51.84% / 48.42% / 56.42% | 0.9897 / 1.0591 / 0.9662 | 0.5907 / 0.6400 / 0.5735 |
| 2023-24 | 57.37% / 46.05% / 59.42% | 0.9434 / 1.0564 / 0.9092 | 0.5556 / 0.6391 / 0.5331 |
| 2024-25 | 52.11% / 40.79% / 54.28% | 0.9954 / 1.0792 / 0.9708 | 0.5952 / 0.6543 / 0.5787 |
| **Weighted** | **53.77% / 45.09% / 56.70%** | **0.9762 / 1.0649 / 0.9487** | **0.5805 / 0.6445 / 0.5618** |

Across the three untouched test seasons, v2 beat:

- Majority-class accuracy in 3/3 folds.
- Training-prior log loss in 3/3 folds.
- Training-prior Brier score in 3/3 folds.
- Bookmaker accuracy, log loss and Brier score in 0/3 folds.

## Source manifests

| Season | Source | Rows | SHA-256 |
|---|---|---:|---|
| 2019-20 | `https://www.football-data.co.uk/mmz4281/201920/E0.csv` | 380 | `100037618b94f94057400bb02bf6bac4ef74ddaa58cde4b38370839c39caee61` |
| 2020-21 | `https://www.football-data.co.uk/mmz4281/202021/E0.csv` | 380 | `5afe63f69401457b8354eaacee24f9a3e520b3c3af6329564a9783e20d789c62` |
| 2021-22 | `https://www.football-data.co.uk/mmz4281/202122/E0.csv` | 380 | `335afcbabeb2939fa10ab39ba3e8215072d0b577cb8d0705c1e44c56e934e703` |
| 2022-23 | `https://www.football-data.co.uk/mmz4281/202223/E0.csv` | 380 | `8442792d3b614c94ea3cf381bd2736805889cc1713169035368fff19c3d02380` |
| 2023-24 | `https://www.football-data.co.uk/mmz4281/202324/E0.csv` | 380 | `b2e057b0ed959f198b0f63d2391c01239f3608e6de5db68edab3f88e04d07ff3` |
| 2024-25 | `https://www.football-data.co.uk/mmz4281/202425/E0.csv` | 380 | `d0c8ce4a96d886cf60cf101f570f4a3893844226f91c7bd769eb568c49edbfa4` |

The repository intentionally does not commit downloaded provider data or generated model bundles. The machine-readable fold results are stored beside this report in `epl-rolling-2019-2025.json`.

## Limitations

- Only one competition was evaluated.
- Independent Poisson assumes home and away goal counts are conditionally independent.
- Candidate selection used two historical test seasons; only 2024-25 served as the reserved confirmation season.
- Closing odds are a strong benchmark with information gathered near kickoff; they are not model inputs.
- The evaluation does not include transaction costs, bookmaker margins, bet selection or profitability.
- COVID-era seasons may create structural regime effects.
- Historical performance does not guarantee future performance.
