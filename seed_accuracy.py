"""Display frozen holdout metrics without inserting backtests into the live prediction log."""

import json

from models.train import MODEL_BUNDLE_PATH, load_model_bundle


def main() -> None:
    if not MODEL_BUNDLE_PATH.exists():
        raise SystemExit("No model bundle found. Run `python -m models.train` first.")
    bundle = load_model_bundle(MODEL_BUNDLE_PATH)
    report = {
        "model_name": bundle.metadata["model_name"],
        "model_version": bundle.metadata["model_version"],
        "split_boundaries": bundle.metadata["split_boundaries"],
        "metrics": bundle.metadata["metrics"],
        "limitations": bundle.metadata["limitations"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
