"""Generate synthetic airline reviews data for local pipeline smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    rng = np.random.default_rng(42)
    n = 1500
    airlines = ["AB Aviation", "Aegean Airlines", "Adria Airways", "EasyJet", "Ryanair", "Qatar Airways"]
    traveller_types = ["Solo Leisure", "Couple Leisure", "Business", "Family Leisure"]
    seat_types = ["Economy Class", "Business Class", "Premium Economy"]
    routes = ["London to Athens", "Paris to Rome", "Dubai to Doha", "Vienna to Berlin", "Madrid to Lisbon"]
    aircrafts = ["A320", "A321neo", "B737", "E190", "CRJ900"]
    verified = ["TRUE", "FALSE"]

    review_dates = pd.date_range("2018-01-01", "2024-12-31", periods=n)
    base_value = rng.integers(1, 6, size=n)
    cabin = np.clip(base_value + rng.integers(-1, 2, size=n), 1, 5)
    seat = np.clip(base_value + rng.integers(-1, 2, size=n), 1, 5)
    ground = np.clip(base_value + rng.integers(-2, 2, size=n), 1, 5)
    food = np.clip(base_value + rng.integers(-2, 2, size=n), 1, 5)
    inflight = np.clip(base_value + rng.integers(-2, 2, size=n), 1, 5)
    wifi = np.clip(base_value + rng.integers(-2, 2, size=n), 1, 5)

    overall = np.clip(
        (
            0.35 * seat
            + 0.4 * cabin
            + 0.45 * ground
            + 0.25 * food
            + 0.2 * inflight
            + 0.2 * wifi
            + rng.normal(0, 1.1, size=n)
        ),
        1,
        10,
    )
    overall = np.round(overall, 1)

    recommended = (overall >= 6).astype(int)
    noise_flip = rng.choice(np.arange(n), size=int(0.12 * n), replace=False)
    recommended[noise_flip] = 1 - recommended[noise_flip]
    rec_text = np.where(recommended == 1, "yes", "no")

    positive_phrases = [
        "great cabin crew and smooth flight",
        "good value and comfortable seat",
        "pleasant service and on time",
        "friendly staff and clean cabin",
        "would fly again excellent experience",
    ]
    negative_phrases = [
        "long delay and poor communication",
        "unhelpful ground staff and bad service",
        "seat uncomfortable and overpriced ticket",
        "wifi failed and food was disappointing",
        "would not recommend due to disruption",
    ]

    review_text = []
    review_title = []
    for i in range(n):
        if recommended[i] == 1:
            text = rng.choice(positive_phrases)
            title = "Good flight overall"
        else:
            text = rng.choice(negative_phrases)
            title = "Disappointing travel experience"
        if rng.random() < 0.15:
            # Inject mixed sentiment to create ambiguity.
            text = text + " but check in process was frustrating"
        review_text.append(text)
        review_title.append(title)

    df = pd.DataFrame(
        {
            "Airline Name": rng.choice(airlines, size=n),
            "Overall Rating": overall,
            "Review Title": review_title,
            "Review": review_text,
            "Review Date": review_dates,
            "Verified": rng.choice(verified, size=n, p=[0.75, 0.25]),
            "Type Of Aircraft": rng.choice(aircrafts, size=n),
            "Type Of Traveller": rng.choice(traveller_types, size=n),
            "Seat Type": rng.choice(seat_types, size=n),
            "Route": rng.choice(routes, size=n),
            "Date Flown": review_dates - pd.to_timedelta(rng.integers(1, 60, size=n), unit="D"),
            "Seat Comfort": seat,
            "Cabin Staff Service": cabin,
            "Food & Beverages": food,
            "Ground Service": ground,
            "Inflight Entertainment": inflight,
            "Wifi & Connectivity": wifi,
            "Value For Money": base_value,
            "Recommended": rec_text,
        }
    )

    # Inject realistic missingness.
    for col, frac in [("Wifi & Connectivity", 0.18), ("Inflight Entertainment", 0.14), ("Ground Service", 0.08)]:
        idx = rng.choice(df.index, size=int(frac * n), replace=False)
        df.loc[idx, col] = np.nan

    output = Path("data/generated/airline_reviews_sample.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Sample dataset written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
