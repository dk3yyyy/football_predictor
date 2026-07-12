"""Compatibility entry point for fixture predictions backed by canonical scheduled rows."""

from models.predict import get_predictions


def predict_real_match(home_query: str, away_query: str) -> dict | None:
    matches = get_predictions(persist=False)
    for match in matches:
        if (
            home_query.casefold() in str(match["home_team"]).casefold()
            and away_query.casefold() in str(match["away_team"]).casefold()
        ):
            return match
    return None


if __name__ == "__main__":
    result = predict_real_match("Atlético", "FC Barcelona")
    print(result if result is not None else "No matching canonical scheduled fixture found.")
