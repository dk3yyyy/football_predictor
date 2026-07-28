"""Batch prediction over canonical scheduled fixtures only."""

from models.predict import get_predictions


def predict_custom_batch(matches_list: list[tuple[str, str]]) -> list[dict]:
    requested = {(home.casefold(), away.casefold()) for home, away in matches_list}
    return [
        prediction
        for prediction in get_predictions(persist=False)
        if (
            str(prediction["home_team"]).casefold(),
            str(prediction["away_team"]).casefold(),
        )
        in requested
    ]


if __name__ == "__main__":
    print(predict_custom_batch([]))
