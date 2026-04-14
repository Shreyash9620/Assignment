"""Domain constants and helper selectors for airline review analytics."""

from __future__ import annotations

from typing import Dict, List


DEFAULT_SCHEMA_CANDIDATES: Dict[str, List[str]] = {
    "airline_name": ["airline_name", "airline", "airline name"],
    "overall_rating": ["overall_rating", "overall rating"],
    "review_title": ["review_title", "review title"],
    "review_text": ["review", "review_text", "detailed_review", "review_texts", "text"],
    "review_date": ["review_date", "review date"],
    "verified": ["verified", "is_verified", "if_the_review_was_verified"],
    "aircraft": ["aircraft", "type_of_aircraft", "type of aircraft"],
    "type_of_traveller": ["type_of_traveller", "type of traveller", "traveller_type"],
    "seat_type": ["seat_type", "seat type"],
    "route": ["route", "travel_route_taken", "travel route taken"],
    "date_flown": ["date_flown", "date flown"],
    "seat_comfort": ["seat_comfort", "seat comfort"],
    "cabin_staff_service": ["cabin_staff_service", "cabin staff service"],
    "food_beverages": ["food_beverages", "food_and_beverages", "food & beverages"],
    "ground_service": ["ground_service", "ground service"],
    "inflight_entertainment": ["inflight_entertainment", "inflight entertainment"],
    "wifi_connectivity": ["wifi_connectivity", "wifi & connectivity"],
    "value_for_money": ["value_for_money", "value for money"],
    "recommended": ["recommended", "recommender", "recommend"],
}


NUMERIC_CANONICALS: List[str] = [
    "overall_rating",
    "seat_comfort",
    "cabin_staff_service",
    "food_beverages",
    "ground_service",
    "inflight_entertainment",
    "wifi_connectivity",
    "value_for_money",
]


CATEGORICAL_CANONICALS: List[str] = [
    "airline_name",
    "verified",
    "aircraft",
    "type_of_traveller",
    "seat_type",
    "route",
]


def canonical_to_observed(mapping: Dict[str, str], canonicals: List[str]) -> List[str]:
    """Resolve canonical feature names to observed dataset column names."""
    return [mapping[c] for c in canonicals if c in mapping]

