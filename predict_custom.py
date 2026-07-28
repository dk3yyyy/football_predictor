"""Arbitrary fixture predictions are disabled until they have an as-of feature contract."""


def predict_custom_match(home_team: str, away_team: str) -> None:
    raise ValueError(
        f"Cannot honestly predict {home_team} vs {away_team}: arbitrary fixtures do not have "
        "a canonical kickoff and as-of feature snapshot. Add the fixture to the data source and "
        "use `python -m models.predict`."
    )


if __name__ == "__main__":
    predict_custom_match("Gabon", "Trinidad and Tobago")
