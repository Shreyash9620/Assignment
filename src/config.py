"""
Global Configuration
====================
Centralised settings for paths, random seeds, column mappings, and
hyperparameter grids. Every module imports from here so that changes
propagate consistently across the pipeline.
"""

import os
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────
RANDOM_SEED = 42

# ── Paths ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

for _dir in (DATA_DIR, OUTPUT_DIR, FIGURE_DIR, TABLE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ── Dataset Schema ───────────────────────────────────────────────
RAW_DATA_FILENAME = "airline_reviews.csv"

TARGET_COLUMN = "Recommended"

NUMERICAL_RATING_COLS = [
    "Overall Rating",
    "Seat Comfort",
    "Cabin Staff Service",
    "Food & Beverages",
    "Ground Service",
    "Inflight Entertainment",
    "Wifi & Connectivity",
    "Value For Money",
]

CATEGORICAL_COLS = [
    "Airline Name",
    "Verified",
    "Type of Traveller",
    "Seat Type",
]

TEXT_COLS = [
    "Review Title",
    "Review",
]

DATE_COLS = [
    "Review Date",
    "Date Flown",
]

ID_COLS = [
    "Aircraft",
    "Route",
]

# ── Modelling ────────────────────────────────────────────────────
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.15
CV_FOLDS = 5

HYPERPARAMETER_GRIDS = {
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, None],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1],
    },
}

# ── Visualisation ────────────────────────────────────────────────
FIGURE_DPI = 150
FIGURE_FORMAT = "png"
COLOUR_PALETTE = "Set2"
RECOMMEND_COLOURS = {0: "#e74c3c", 1: "#27ae60"}

# ── Text Analytics ───────────────────────────────────────────────
MIN_WORD_LENGTH = 3
MAX_FEATURES_TFIDF = 5000
NGRAM_RANGE = (1, 2)
