from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_built_wheel_runs_documented_operational_modules_outside_checkout(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(
        ROOT,
        source,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            ".pytest_cache",
            ".pytest-tmp",
            ".ruff_cache",
            ".mypy_cache",
            "__pycache__",
            "*.joblib",
            "*.db",
            "*.bak",
        ),
    )
    wheelhouse = tmp_path / "wheelhouse"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheelhouse), str(source)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(wheelhouse.glob("*.whl"))
    extracted = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(extracted)

    outside = tmp_path / "outside"
    outside.mkdir()
    database_path = outside / "wheel-smoke.db"
    script = """
from importlib import resources
from pathlib import Path

import backfill
import scheduler
import seed_accuracy
from db.migrations import HEAD_REVISION, migrate_database

assert callable(backfill.main)
assert callable(scheduler.main)
assert callable(seed_accuracy.main)
assert resources.files("migrations").joinpath("script.py.mako").is_file()
assert resources.files("migrations").joinpath("versions", "0002_artifact_identity.py").is_file()
assert resources.files("migrations").joinpath("versions", "0003_persistence_invariants.py").is_file()
assert resources.files("migrations").joinpath("versions", "0004_backend_safety.py").is_file()
assert resources.files("migrations").joinpath("versions", "0005_match_detail_source.py").is_file()
revision = migrate_database("sqlite:///" + str(Path.cwd() / "wheel-smoke.db"))
assert revision == HEAD_REVISION
print("wheel-smoke-ok", revision)
"""
    environment = {
        **os.environ,
        "PYTHONPATH": str(extracted),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=outside,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "wheel-smoke-ok 0005_match_detail_source"
    assert database_path.is_file()
    assert str(ROOT) not in result.stdout + result.stderr
