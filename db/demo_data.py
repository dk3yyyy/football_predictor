"""Deterministic, clearly synthetic data for an offline portfolio preview."""

from __future__ import annotations

import json
import os

from sqlalchemy import text

from config.settings import PROJECT_ROOT
from db.database import Database
from db.migrations import migrate_database

DEMO_DATA_PROVENANCE = "synthetic_fixture"
DEMO_DISCLAIMER = "Synthetic fixture data for offline demonstration; not real model performance."


def demo_notice() -> dict[str, str]:
    """Return the provenance fields required on every demo-facing output."""
    return {
        "data_provenance": DEMO_DATA_PROVENANCE,
        "disclaimer": DEMO_DISCLAIMER,
    }


def demo_report(counts: dict[str, int]) -> dict[str, object]:
    """Label demo bootstrap counts so CLI output cannot be mistaken for live data."""
    return {
        "mode": "offline_demo",
        **demo_notice(),
        "counts": counts,
    }


def default_demo_database_url() -> str:
    """Return a demo-only database path that cannot contaminate the live default."""
    return f"sqlite:///{PROJECT_ROOT / 'db' / 'football_predictor_demo.db'}"


def bootstrap_demo_data(url: str | None = None) -> dict[str, int]:
    """Create/update a tiny synthetic dataset; repeated calls have stable logical rows."""
    url = url or os.getenv("DEMO_DATABASE_URL") or default_demo_database_url()
    migrate_database(url)
    db = Database(url)
    fixtures = [
        (900001, "2026-06-01T15:00:00+00:00", "FINISHED", "HOME_TEAM", 2, 0),
        (900002, "2026-06-08T15:00:00+00:00", "FINISHED", "DRAW", 1, 1),
        (900003, "2099-08-15T15:00:00+00:00", "SCHEDULED", None, None, None),
        (900004, "2099-08-16T15:00:00+00:00", "SCHEDULED", None, None, None),
    ]
    match_records = []
    for index, (match_id, kickoff, status, winner, home_goals, away_goals) in enumerate(fixtures):
        match_records.append(
            {
                "match_id": match_id,
                "source": "synthetic-demo",
                "competition_name": "Synthetic Preview League",
                "season": 2026,
                "home_team_name": f"Demo Home {index + 1}",
                "away_team_name": f"Demo Away {index + 1}",
                "utc_date": kickoff,
                "status": status,
                "winner": winner,
                "home_goals_ft": home_goals,
                "away_goals_ft": away_goals,
                "scraped_at": "2026-07-01T00:00:00+00:00",
            }
        )
    db.upsert_matches(match_records)

    for index, match in enumerate(match_records):
        probabilities = (0.55, 0.25, 0.20) if index % 2 == 0 else (0.30, 0.40, 0.30)
        predicted = max(zip(probabilities, ("HOME_TEAM", "DRAW", "AWAY_TEAM")))[1]
        db.log_prediction(
            {
                "match_id": match["match_id"],
                "source": "synthetic-demo",
                "home_team": match["home_team_name"],
                "away_team": match["away_team_name"],
                "match_date": match["utc_date"],
                "league_key": "synthetic_demo",
                "model_name": "synthetic-demo-model",
                "model_version": "fixture-v1",
                "run_kind": "demo",
                "run_id": "synthetic-fixture-v1",
                "artifact_id": "synthetic-fixture-v1",
                "pred_home_win": probabilities[0],
                "pred_draw": probabilities[1],
                "pred_away_win": probabilities[2],
                "confidence": max(probabilities),
                "actual_winner": match["winner"],
                "correct": predicted == match["winner"] if match["winner"] else None,
                "features_json": {"data_source": "synthetic fixture; not real performance"},
                "created_at": "2026-07-01T00:00:00+00:00",
            }
        )

    with db.engine.connect() as connection:
        return {
            "matches": int(
                connection.execute(
                    text("SELECT COUNT(*) FROM matches WHERE source = 'synthetic-demo'")
                ).scalar_one()
            ),
            "predictions": int(
                connection.execute(
                    text(
                        """
                        SELECT COUNT(*) FROM predictions_log
                        WHERE run_kind = 'demo'
                          AND model_name = 'synthetic-demo-model'
                          AND model_version = 'fixture-v1'
                        """
                    )
                ).scalar_one()
            ),
        }


if __name__ == "__main__":
    print(json.dumps(demo_report(bootstrap_demo_data()), sort_keys=True))
