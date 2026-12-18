from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from importlib import resources
from pathlib import Path

from PIL import Image

from db.migrations import migrate_database

ROOT = Path(__file__).resolve().parents[1]


def _make_targets() -> set[str]:
    makefile = (ROOT / "Makefile").read_text()
    return set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile, flags=re.MULTILINE))


def test_readme_documents_verified_offline_and_real_data_paths() -> None:
    readme = (ROOT / "README.md").read_text()

    assert readme.startswith("# Football Forecasting Lab | Temporal ML Evaluation Pipeline")
    assert "git clone https://github.com/dk3yyyy/football_predictor.git" in readme
    assert "## Offline interface demo" in readme
    assert "## Real retrospective evaluation" in readme
    assert "make install" in readme
    assert "make demo-data" in readme
    assert "make run-dashboard" in readme
    assert "uv run --locked python backfill.py" in readme
    assert "uv run --locked python -m models.train" in readme
    assert "uv run --locked python seed_accuracy.py" in readme
    assert "model_version=4.0.0" in readme
    assert "requires an explicit `model_version`" in readme
    assert "At least 80 finished matches" in readme
    assert "all three outcome classes" in readme
    assert "no credentials or network access" in readme.lower()
    assert "trainer writes only versioned model artifacts" in readme
    assert "training command itself does not create them" in readme
    assert "training otherwise exits unsuccessfully without creating a bundle" in readme
    assert "T --> R" not in readme


def test_checked_in_real_data_report_is_machine_readable_and_conservatively_scoped() -> None:
    report_path = ROOT / "docs" / "evaluation" / "epl-rolling-2019-2025.json"
    narrative = (ROOT / "docs" / "evaluation" / "epl-rolling-2019-2025.md").read_text()
    report = json.loads(report_path.read_text())
    summary = report["summary"]
    sources = report["sources"]

    assert report["verdict"] == "poor"
    assert len(sources) == 6
    assert sum(source["rows"] for source in sources) == 2280
    assert all(source["url"] in narrative for source in sources)
    assert summary["total_test_rows"] == 1140
    assert summary["folds_beating_majority_accuracy"] == 3
    assert summary["folds_beating_prior_log_loss"] == 3
    assert summary["folds_beating_prior_brier"] == 3
    assert summary["folds_beating_bookmaker_accuracy"] == 0
    assert summary["weighted_majority_accuracy"] < summary["weighted_model_accuracy"]
    assert summary["weighted_model_accuracy"] < summary["weighted_bookmaker_accuracy"]
    assert "not competitive with bookmaker" in narrative.lower()
    assert "not evidence of future accuracy or betting profitability" in narrative.lower()


def test_authenticated_preview_uses_the_prompted_mutation_key() -> None:
    readme = (ROOT / "README.md").read_text()
    mutation_key_reference = "$" + "{MUTATION_KEY}"
    redacted_placeholder = "*" * 3

    assert "read -rsp 'Mutation key: ' MUTATION_KEY" in readme
    assert f'-H "Authorization: Bearer {mutation_key_reference}"' in readme
    assert f'-H "Authorization: Bearer {redacted_placeholder}"' not in readme


def test_documented_metrics_request_is_artifact_scoped() -> None:
    readme = (ROOT / "README.md").read_text()
    metrics_command = next(
        line for line in readme.splitlines() if line.startswith("curl '") and "/metrics?" in line
    )

    assert "artifact_id=" in metrics_command
    assert "requires an explicit `artifact_id`" in readme
    assert "Probability ties are abstentions" in readme
    assert "excluded from live/API accuracy" in readme


def test_readme_documents_complete_artifact_and_startup_contracts() -> None:
    readme = (ROOT / "README.md").read_text()
    api_section = readme.split("## API and dashboard usage", 1)[1].split("## Scheduler", 1)[0]
    scheduler_section = readme.split("## Scheduler", 1)[1].split("## Tests and quality gates", 1)[0]

    assert "models/model_bundle.sha256" in readme
    assert "Runtime loading requires `model_bundle.joblib` and `model_bundle.sha256`" in readme
    assert "It does not read the manifest or holdout JSON during normal loading" in readme
    assert "An explicit `DATABASE_URL` always takes precedence" in readme
    assert "make init-db" in api_section
    assert "make init-db" in scheduler_section
    assert "at least 32 characters" in readme


def test_readme_documents_current_five_view_dashboard() -> None:
    readme = (ROOT / "README.md").read_text()
    dashboard_image = ROOT / "docs/assets/dashboard-overview.jpg"

    assert "docs/assets/dashboard-overview.jpg" in readme
    assert dashboard_image.is_file()
    assert dashboard_image.stat().st_size > 0
    with Image.open(dashboard_image) as image:
        image.verify()
    with Image.open(dashboard_image) as image:
        assert image.format == "JPEG"
        assert image.size == (1440, 1000)
    for page in ("Overview", "Upcoming forecasts", "Evaluation", "Live results", "Methodology"):
        assert f"**{page}**" in readme
    assert "five minutes" in readme
    assert "50 upcoming forecasts" in readme
    assert "100 completed results" in readme


def test_documented_make_commands_exist() -> None:
    readme = (ROOT / "README.md").read_text()
    documented = set(re.findall(r"\bmake ([a-zA-Z0-9_-]+)", readme))

    assert documented <= _make_targets()


def test_documented_project_layout_paths_exist() -> None:
    expected_paths = {
        "api",
        "dashboard",
        "config",
        "db",
        "docs",
        "features",
        "migrations",
        "models",
        "scrapers",
        "tests",
        "backfill.py",
        "scheduler.py",
        "seed_accuracy.py",
        "CONTRIBUTING.md",
        "SECURITY.md",
    }

    assert all((ROOT / path).exists() for path in expected_paths)


def test_generated_model_artifacts_and_migration_backups_are_ignored() -> None:
    gitignore = (ROOT / ".gitignore").read_text().splitlines()

    assert "models/*.joblib" in gitignore
    assert "models/*.manifest.json" in gitignore
    assert "models/*.sha256" in gitignore
    assert "*.pre-*.bak" in gitignore


def test_migration_runtime_assets_are_included_in_built_packages() -> None:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        setuptools_config = tomllib.load(pyproject_file)["tool"]["setuptools"]

    assert set(setuptools_config["py-modules"]) >= {"scheduler", "backfill", "seed_accuracy"}
    assert "migrations*" in setuptools_config["packages"]["find"]["include"]
    assert "script.py.mako" in setuptools_config["package-data"]["migrations"]
    migration_package = resources.files("migrations")
    assert migration_package.joinpath("env.py").is_file()
    assert migration_package.joinpath("versions", "0001_harden_schema.py").is_file()
    assert migration_package.joinpath("versions", "0002_artifact_identity.py").is_file()
    assert migration_package.joinpath("versions", "0003_persistence_invariants.py").is_file()
    assert migration_package.joinpath("versions", "0004_backend_safety.py").is_file()
    assert migration_package.joinpath("versions", "0005_match_detail_source.py").is_file()


def test_documented_python_entry_points_are_runnable_files_or_modules() -> None:
    expected_files = {
        "backfill.py",
        "seed_accuracy.py",
        "dashboard/app.py",
        "api/main.py",
        "models/train.py",
        "db/migrations.py",
        "db/demo_data.py",
        "scheduler.py",
    }

    assert all((ROOT / path).is_file() for path in expected_files)


def test_documented_training_module_executes_safely_against_an_empty_database(
    tmp_path: Path,
) -> None:
    database_url = f"sqlite:///{tmp_path / 'empty-training.db'}"
    migrate_database(database_url)
    environment = {**os.environ, "DATABASE_URL": database_url}

    result = subprocess.run(
        [sys.executable, "-m", "models.train"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "At least 80 finished matches are required" in result.stderr


def test_canonical_type_gate_includes_dashboard() -> None:
    makefile = (ROOT / "Makefile").read_text()

    type_recipe = makefile.split("type:\n", 1)[1].split("\n\n", 1)[0]
    assert "$(TRACKED_PYTHON)" in type_recipe


def test_ci_actions_are_pinned_to_full_commits() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    action_refs = re.findall(r"uses:\s+([^\s]+)", workflow)
    assert action_refs
    assert all(re.fullmatch(r"[^@]+@[0-9a-f]{40}", ref) for ref in action_refs)


def test_documented_scheduler_command_is_explicitly_enabled_without_startup_fetch() -> None:
    readme = (ROOT / "README.md").read_text()
    env_example = (ROOT / ".env.example").read_text()

    assert "ENABLE_SCHEDULER=true SCHEDULER_RUN_ON_STARTUP=false" in readme
    assert "only when an immediate live fixture fetch is intentional" in readme
    assert "# ENABLE_SCHEDULER=false" in env_example
    assert "# SCHEDULER_RUN_ON_STARTUP=false" in env_example


def test_migration_backup_documentation_tracks_dynamic_head_revision() -> None:
    from db.migrations import HEAD_REVISION

    readme = (ROOT / "README.md").read_text()
    assert f"*.pre-{HEAD_REVISION}.bak" in readme


def test_canonical_coverage_and_quality_gates_cover_central_tracked_surfaces() -> None:
    makefile = (ROOT / "Makefile").read_text()
    coverage_recipe = makefile.split("coverage:\n", 1)[1].split("\n\n", 1)[0]
    lint_recipe = makefile.split("lint:\n", 1)[1].split("\n\n", 1)[0]
    format_recipe = makefile.split("format-check:\n", 1)[1].split("\n\n", 1)[0]

    for target in ("api", "dashboard", "scheduler", "models"):
        assert f"--cov={target}" in coverage_recipe
    assert "--cov-fail-under=69" in coverage_recipe
    assert "git ls-files '*.py'" in makefile
    assert "$(TRACKED_PYTHON)" in lint_recipe
    assert "$(TRACKED_PYTHON)" in format_recipe


def test_documented_local_dashboard_binds_only_to_loopback() -> None:
    readme = (ROOT / "README.md").read_text()
    makefile = (ROOT / "Makefile").read_text()

    assert "loopback-only Streamlit URL" in readme
    assert "streamlit run dashboard/app.py --server.address=127.0.0.1" in makefile


def test_mypy_checks_each_ci_interpreter_without_a_fixed_python_target() -> None:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        mypy_config = tomllib.load(pyproject_file)["tool"]["mypy"]

    assert "python_version" not in mypy_config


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


def test_python_matrix_wording_describes_configuration_not_unverified_results() -> None:
    readme = (ROOT / "README.md").read_text()

    assert "CI is configured for Python 3.11 through 3.14" in readme
    assert "supported and tested in CI" not in readme
