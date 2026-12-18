# Market experiment results

Pre-registered in [`v5-market-preregistration.md`](v5-market-preregistration.md); trainer `4.0.1`; generated 2026-12-18T22:49:36.700302+00:00.

**Decision: no-measurable-gain.** Neither C2 nor C3 beats pre-closing odds with a 95% interval entirely below zero.

## Development folds (selection): 5,330 priced matches

| Candidate | Log loss | Accuracy | Brier | Minus pre-closing odds (95% CI) | Minus closing odds (95% CI) |
|---|---:|---:|---:|---|---|
| C0 model 4.x | 0.9856 | 53.17% | 0.5876 | +0.0193 (+0.0149 to +0.0237) | +0.0218 (+0.0167 to +0.0266) |
| C1 pre-closing odds | 0.9663 | 54.22% | 0.5744 | reference | +0.0025 (+0.0007 to +0.0043) |
| C2 market stack | 0.9700 | 54.30% | 0.5768 | +0.0037 (+0.0010 to +0.0063) | +0.0062 (+0.0028 to +0.0096) |
| C3 model + market inputs | 0.9806 | 53.70% | 0.5840 | +0.0142 (+0.0103 to +0.0181) | +0.0168 (+0.0123 to +0.0212) |
| Closing odds (benchmark) | 0.9638 | 54.75% | 0.5727 | n/a | reference |

| League | C0 model 4.x | C1 pre-closing odds | C2 market stack | C3 model + market inputs | Closing odds (benchmark) |
|---|---:|---:|---:|---:|---:|
| E0 | 0.9671 | 0.9487 | 0.9586 | 0.9615 | 0.9431 |
| SP1 | 0.9848 | 0.9602 | 0.9631 | 0.9797 | 0.9583 |
| I1 | 0.9866 | 0.9681 | 0.9641 | 0.9802 | 0.9661 |
| D1 | 0.9955 | 0.9771 | 0.9830 | 0.9905 | 0.9764 |
| F1 | 0.9977 | 0.9816 | 0.9856 | 0.9947 | 0.9798 |

## 2025-26 (post-selection, not sealed): 1,752 priced matches

| Candidate | Log loss | Accuracy | Brier | Minus pre-closing odds (95% CI) | Minus closing odds (95% CI) |
|---|---:|---:|---:|---|---|
| C0 model 4.x | 0.9969 | 51.66% | 0.5949 | +0.0178 (+0.0099 to +0.0256) | +0.0189 (+0.0106 to +0.0274) |
| C1 pre-closing odds | 0.9790 | 53.14% | 0.5827 | reference | +0.0011 (-0.0020 to +0.0045) |
| C2 market stack | 0.9802 | 53.31% | 0.5831 | +0.0012 (-0.0029 to +0.0054) | +0.0023 (-0.0027 to +0.0077) |
| C3 model + market inputs | 0.9900 | 52.23% | 0.5901 | +0.0110 (+0.0046 to +0.0174) | +0.0121 (+0.0048 to +0.0194) |
| Closing odds (benchmark) | 0.9779 | 53.37% | 0.5823 | n/a | reference |

| League | C0 model 4.x | C1 pre-closing odds | C2 market stack | C3 model + market inputs | Closing odds (benchmark) |
|---|---:|---:|---:|---:|---:|
| E0 | 1.0300 | 1.0185 | 1.0203 | 1.0252 | 1.0131 |
| SP1 | 0.9787 | 0.9637 | 0.9629 | 0.9713 | 0.9647 |
| I1 | 0.9964 | 0.9821 | 0.9785 | 0.9875 | 0.9774 |
| D1 | 0.9707 | 0.9514 | 0.9587 | 0.9659 | 0.9535 |
| F1 | 1.0050 | 0.9729 | 0.9757 | 0.9968 | 0.9756 |

Differences are per-match log loss, candidate minus reference, paired bootstrap over matches; negative means the candidate is better.
