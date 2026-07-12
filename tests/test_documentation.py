from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _make_targets() -> set[str]:
    makefile = (ROOT / "Makefile").read_text()
    return set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile, flags=re.MULTILINE))


def test_readme_documents_verified_offline_and_real_data_paths() -> None:
    readme = (ROOT / "README.md").read_text()

    assert "git clone https://github.com/dk3yyyy/football_predictor.git" in readme
    assert "## Offline interface demo" in readme
    assert "## Real retrospective evaluation" in readme
    assert "make install" in readme
    assert "make demo-data" in readme
    assert "make run-dashboard" in readme
    assert "uv run --locked python backfill.py" in readme
    assert "uv run --locked python -m models.train" in readme
    assert "uv run --locked python seed_accuracy.py" in readme
    assert "At least 80 finished matches" in readme
    assert "all three outcome classes" in readme
    assert "no credentials or network access" in readme.lower()


def test_documented_make_commands_exist() -> None:
    readme = (ROOT / "README.md").read_text()
    documented = set(re.findall(r"\bmake ([a-zA-Z0-9_-]+)", readme))

    assert documented <= _make_targets()


def test_canonical_type_gate_includes_dashboard() -> None:
    makefile = (ROOT / "Makefile").read_text()

    type_recipe = makefile.split("type:\n", 1)[1].split("\n\n", 1)[0]
    assert "dashboard" in type_recipe


def test_public_copy_avoids_unsupported_product_claims() -> None:
    copy = "\n".join(
        [
            (ROOT / "README.md").read_text(),
            (ROOT / "dashboard" / "app.py").read_text(),
        ]
    ).lower()

    forbidden = [
        "50% random",
        "high-confidence",
        "high confidence",
        "ai-powered",
        "value bet",
        "value bets",
        "guaranteed outcome",
    ]
    assert not [term for term in forbidden if term in copy]
