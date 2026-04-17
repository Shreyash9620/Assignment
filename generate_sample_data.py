"""
Generate a realistic sample dataset for testing the analytics pipeline.
This simulates the Kaggle airline reviews dataset structure.
Run this only if the actual dataset is not available.

Usage: python generate_sample_data.py
"""

import numpy as np
import pandas as pd
from src.config import DATA_DIR, RANDOM_SEED

np.random.seed(RANDOM_SEED)

N = 2000

airlines = [
    "British Airways", "Emirates", "Qatar Airways", "Lufthansa",
    "Singapore Airlines", "Ryanair", "American Airlines",
    "United Airlines", "Air France", "Delta Air Lines",
]
seat_types = ["Economy Class", "Business Class", "First Class", "Premium Economy"]
traveller_types = ["Solo Leisure", "Couple Leisure", "Family Leisure", "Business"]
routes = [
    "London-New York", "Dubai-London", "Singapore-Sydney",
    "Frankfurt-Tokyo", "Paris-Los Angeles", "Dublin-London",
    "Chicago-Miami", "Amsterdam-Beijing", "Doha-Melbourne",
]
aircraft = ["Boeing 777", "Airbus A380", "Boeing 787", "Airbus A320",
            "Boeing 737", "Airbus A350", None]

positive_phrases = [
    "Excellent service and comfortable seats. The crew were very attentive.",
    "Great experience overall. Food was decent and entertainment was top notch.",
    "Very impressed with the cabin crew. Smooth flight and on time arrival.",
    "Best airline I have ever flown with. Will definitely fly again.",
    "Clean aircraft, friendly staff, and good value for money.",
    "The business class lounge was outstanding. Highly recommend this airline.",
    "Smooth check-in process and the boarding was well organised.",
    "Wonderful flight experience. The seats were spacious and comfortable.",
]

negative_phrases = [
    "Terrible experience. Flight was delayed by 4 hours with no communication.",
    "The seat was broken and cabin crew were unhelpful and rude.",
    "Worst airline experience ever. Lost my luggage and no compensation offered.",
    "Food was inedible and entertainment system was not working.",
    "Cramped seats, no legroom, and the wifi was completely unusable.",
    "Staff were dismissive when I asked for help. Very disappointing.",
    "Never flying with this airline again. Everything was below standard.",
    "Check-in was chaotic, boarding was delayed, and the flight was bumpy.",
]

mixed_phrases = [
    "Decent flight but the food could be much better. Staff were okay.",
    "Good value but don't expect luxury. Seats are average at best.",
    "Not bad for a budget airline. WiFi worked intermittently though.",
    "The crew were nice but the seat was uncomfortable for a long flight.",
]

rec_probs = np.random.random(N)
recommended = (rec_probs > 0.4).astype(int)

overall_rating = np.where(
    recommended == 1,
    np.random.choice([6, 7, 8, 9, 10], N),
    np.random.choice([1, 2, 3, 4, 5], N),
)

for i in range(N):
    if np.random.random() < 0.05:
        overall_rating[i] = np.random.choice([3, 4, 7, 8])


def gen_sub_rating(recommended_arr, noise=1.0):
    base = np.where(recommended_arr == 1,
                    np.random.normal(3.8, noise, N),
                    np.random.normal(2.2, noise, N))
    return np.clip(np.round(base), 1, 5).astype(float)


seat_comfort = gen_sub_rating(recommended)
cabin_staff = gen_sub_rating(recommended)
food_bev = gen_sub_rating(recommended, noise=1.2)
ground_service = gen_sub_rating(recommended, noise=1.1)
inflight_ent = gen_sub_rating(recommended, noise=1.3)
wifi = gen_sub_rating(recommended, noise=1.5)
value_money = gen_sub_rating(recommended, noise=0.9)

for arr in [seat_comfort, cabin_staff, food_bev, ground_service,
            inflight_ent, wifi, value_money]:
    mask = np.random.random(N) < 0.08
    arr[mask] = np.nan

reviews = []
titles = []
for i in range(N):
    if recommended[i] == 1:
        review = np.random.choice(positive_phrases)
        title = np.random.choice(["Great flight", "Excellent!", "Highly recommended",
                                   "Wonderful experience", "Would fly again"])
    else:
        review = np.random.choice(negative_phrases)
        title = np.random.choice(["Terrible", "Avoid this airline", "Very disappointing",
                                   "Worst flight ever", "Not recommended"])
    if np.random.random() < 0.15:
        review = np.random.choice(mixed_phrases)
        title = "Mixed feelings"
    reviews.append(review)
    titles.append(title)

start_date = pd.Timestamp("2015-01-01")
end_date = pd.Timestamp("2024-12-31")
date_range_days = (end_date - start_date).days
review_dates = [start_date + pd.Timedelta(days=int(np.random.uniform(0, date_range_days)))
                for _ in range(N)]
flown_dates = [rd - pd.Timedelta(days=int(np.random.uniform(1, 90))) for rd in review_dates]

verified = np.random.choice(["Verified", "Not Verified"], N, p=[0.7, 0.3])

df = pd.DataFrame({
    "Airline Name": np.random.choice(airlines, N),
    "Overall Rating": overall_rating,
    "Review Title": titles,
    "Review": reviews,
    "Review Date": review_dates,
    "Verified": verified,
    "Aircraft": np.random.choice(aircraft, N),
    "Type of Traveller": np.random.choice(traveller_types, N),
    "Seat Type": np.random.choice(seat_types, N),
    "Route": np.random.choice(routes, N),
    "Date Flown": flown_dates,
    "Seat Comfort": seat_comfort,
    "Cabin Staff Service": cabin_staff,
    "Food & Beverages": food_bev,
    "Ground Service": ground_service,
    "Inflight Entertainment": inflight_ent,
    "Wifi & Connectivity": wifi,
    "Value For Money": value_money,
    "Recommended": np.where(recommended == 1, "yes", "no"),
})

filepath = DATA_DIR / "airline_reviews.csv"
df.to_csv(filepath, index=False)
print(f"Sample dataset saved to {filepath} ({len(df)} rows, {len(df.columns)} columns)")
print(f"Columns: {list(df.columns)}")
print(f"Recommended distribution:\n{df['Recommended'].value_counts()}")
