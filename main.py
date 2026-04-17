"""
Main Analysis Orchestrator
==========================
Runs the complete airline customer reviews analytics pipeline
from data loading through combined predictive modelling.

Usage
-----
    python main.py                          # default CSV name
    python main.py --data my_reviews.csv    # custom filename

Reproducibility: all random operations use RANDOM_SEED = 42
(configured in src/config.py).
"""

import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RAW_DATA_FILENAME
from src.data_loader import initial_profile, load_dataset
from src.preprocessing import clean_numerical, preprocess_text
from src.descriptive_analytics import run_descriptive_analytics
from src.predictive_analytics import run_predictive_numerical
from src.text_analytics import run_text_analytics
from src.combined_analytics import run_combined_analytics
from src.utils import get_logger, print_section_header

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(RANDOM_SEED)

logger = get_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Airline Customer Reviews Analytics Pipeline"
    )
    parser.add_argument(
        "--data", type=str, default=RAW_DATA_FILENAME,
        help="Filename of the CSV dataset (must be in data/ directory)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    start_time = datetime.now()
    logger.info("Pipeline started at %s", start_time.strftime("%Y-%m-%d %H:%M:%S"))

    # ── 1. Data Loading ──────────────────────────────────────────
    print_section_header("Section 1 – Data Loading & Initial Profile")
    df_raw = load_dataset(args.data)
    profile = initial_profile(df_raw)

    # ── 2. Data Pre-Processing (Section 3) ───────────────────────
    print_section_header("Section 3 – Data Pre-Processing")
    df_clean, pre_post = clean_numerical(df_raw.copy())
    df_clean = preprocess_text(df_clean)

    # ── 3. Descriptive Analytics – Numerical (Section 4.a) ───────
    print_section_header("Section 4.a – Descriptive Analytics (Numerical)")
    desc_results = run_descriptive_analytics(df_clean)

    # ── 4. Predictive Analytics – Numerical (Section 4.a) ────────
    print_section_header("Section 4.a – Predictive Analytics (Numerical)")
    pred_num_results = run_predictive_numerical(df_clean)

    # ── 5. Text Analytics (Section 4.b) ──────────────────────────
    print_section_header("Section 4.b – Text Analytics")
    text_results = run_text_analytics(df_clean, pred_num_results["models"])
    df_clean = text_results["sentiment_df"]

    # ── 6. Combined Analytics (Section 4.c) ──────────────────────
    print_section_header("Section 4.c – Combined Analytics")
    X_tfidf = text_results["text_model_results"]["X_tfidf"]
    combined_results = run_combined_analytics(
        df_clean,
        X_tfidf,
        numerical_metrics=pred_num_results["standard_metrics"],
        text_metrics=text_results["text_model_results"]["metrics"],
    )

    # ── Summary ──────────────────────────────────────────────────
    elapsed = (datetime.now() - start_time).total_seconds()
    print_section_header("Pipeline Complete")
    logger.info("Total runtime: %.1f seconds", elapsed)
    print(f"\nOutputs saved to: outputs/")
    print(f"  Figures: outputs/figures/")
    print(f"  Tables:  outputs/tables/")
    print(f"\nFull comparison table:")
    print(combined_results["comparison_table"].round(4).to_string())


if __name__ == "__main__":
    main()
