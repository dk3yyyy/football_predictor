"""Filter honest predictions to requested canonical scheduled fixtures."""

from predict_advanced import predict_custom_batch

if __name__ == "__main__":
    requested_matches = [
        ("Inter", "Cagliari"),
        ("RC Lens", "Toulouse"),
        ("Sassuolo", "Como"),
    ]
    print(predict_custom_batch(requested_matches))
