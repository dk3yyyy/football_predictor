"""Betting recommendations are intentionally unavailable."""


def main() -> None:
    raise SystemExit(
        "Betting recommendations are disabled. Model confidence alone is not betting value; "
        "this project has no timestamp-aligned market benchmark or profitability study."
    )


if __name__ == "__main__":
    main()
