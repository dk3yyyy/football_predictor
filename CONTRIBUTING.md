# Contributing to football_predictor

First off, thank you for considering contributing to football_predictor! It's people like you that make the open-source community such a great place to learn, inspire, and create.

## How Can I Contribute?

### Reporting Bugs
This section guides you through submitting a bug report. Following these guidelines helps maintainers and the community understand your report, reproduce the behavior, and find related reports.

* Use a clear and descriptive title for the issue to identify the problem.
* Describe the exact steps which reproduce the problem in as many details as possible.
* Describe the behavior you observed after following the steps and explain precisely what is the problem with that behavior.
* Explain which behavior you expected to see instead and why.

### Suggesting Enhancements
This section guides you through submitting an enhancement suggestion, including completely new features and minor improvements to existing functionality.

* Use a clear and descriptive title for the issue to identify the suggestion.
* Provide a step-by-step description of the suggested enhancement in as many details as possible.
* Describe the current behavior and explain which behavior you expected to see instead and why.
* Explain why this enhancement would be useful to most football_predictor users.

### Pull Requests
* Fill in the pull request template (if available).
* Ensure the PR includes a clear description of the changes.
* Ensure the full quality gate passes by running `make check` (lockfile, lint, formatting, type checks, tests with coverage and security scans). `make test` and `make lint` run the faster subsets.
* If the change affects features or models, include benchmark evidence (see below).

### Changing features or models
Model changes need measured evidence, not just passing tests:

* Run `make benchmark` (and `make benchmark LEAGUE=SP1` and so on for other leagues) before and after the change, and report accuracy, log loss and Brier score beside the bookmaker benchmark.
* Treat log loss and Brier score as the primary measures. Accuracy differences under about 2.5 points on a single 380-match season are noise.
* Choose settings on development seasons only. Keep at least one later season untouched until the design is frozen, score it once, and report that result even when it is worse.
* Keep training and live features identical: do not train on data the live provider cannot supply before kickoff.

## Styleguides

### Git Commit Messages
* Use the present tense ("Add feature" not "Added feature")
* Use the imperative mood ("Move cursor to..." not "Moves cursor to...")
* Limit the first line to 72 characters or less
* Reference issues and pull requests liberally after the first line

### Python Styleguide
We use `ruff` for linting and formatting. Please run `make format` before submitting your PR.
