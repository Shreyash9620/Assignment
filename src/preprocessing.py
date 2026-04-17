"""
Data Pre-Processing (Section 3)
================================
Numerical cleaning / imputation  **and**  text preprocessing pipeline.

Design choices
--------------
* Two imputation strategies are implemented for numerical ratings:
    1. Median imputation (selected)  – robust to outliers in ordinal scales.
    2. KNN imputation (alternative)  – preserves inter-feature correlations
       but risks data leakage if not handled inside a pipeline.
  Median imputation is chosen because airline ratings are ordinal (1-5)
  and the missingness is largely MCAR; KNN adds complexity with marginal
  gain on ordinal data.

* Text pipeline: lowercasing → URL/email removal → punctuation stripping →
  tokenisation → stopword removal → lemmatisation.  Negation tokens
  ("not", "no", "never", etc.) are deliberately retained so that
  downstream sentiment models capture polarity reversals.
"""

import re
import string
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.config import (
    CATEGORICAL_COLS,
    DATE_COLS,
    MIN_WORD_LENGTH,
    NUMERICAL_RATING_COLS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEXT_COLS,
)
from src.utils import get_logger, print_section_header, save_table

logger = get_logger(__name__)

# Ensure NLTK resources are available
for _res in ("punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger",
             "averaged_perceptron_tagger_eng", "omw-1.4"):
    try:
        nltk.data.find(f"tokenizers/{_res}" if "punkt" in _res else f"corpora/{_res}"
                       if _res in ("stopwords", "wordnet", "omw-1.4") else f"taggers/{_res}")
    except LookupError:
        nltk.download(_res, quiet=True)

# Negation words to KEEP during stopword removal
NEGATION_TOKENS = {"not", "no", "nor", "never", "neither", "nobody",
                   "nothing", "nowhere", "hardly", "scarcely", "barely",
                   "don", "don't", "doesn", "doesn't", "didn", "didn't",
                   "won", "won't", "wouldn", "wouldn't", "shouldn",
                   "shouldn't", "couldn", "couldn't", "isn", "isn't",
                   "aren", "aren't", "wasn", "wasn't", "weren", "weren't",
                   "hasn", "hasn't", "haven", "haven't", "hadn", "hadn't"}


# ══════════════════════════════════════════════════════════════════
#  NUMERICAL PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def _flag_logical_conflicts(df: pd.DataFrame) -> pd.Series:
    """
    Identify rows where Overall Rating contradicts Recommended:
      - Recommended = yes  but  Overall Rating <= 3
      - Recommended = no   but  Overall Rating >= 8
    Returns a boolean mask of conflicting rows.
    """
    if "Overall Rating" not in df.columns or TARGET_COLUMN not in df.columns:
        return pd.Series(False, index=df.index)

    rec = df[TARGET_COLUMN]
    rating = pd.to_numeric(df["Overall Rating"], errors="coerce")

    conflict = (
        ((rec == "yes") & (rating <= 3)) |
        ((rec == 1) & (rating <= 3)) |
        ((rec == "no") & (rating >= 8)) |
        ((rec == 0) & (rating >= 8))
    )
    return conflict.fillna(False)


def _impute_median(series: pd.Series) -> pd.Series:
    """Strategy 1 (selected): median imputation for ordinal ratings."""
    median_val = series.median()
    filled = series.fillna(median_val)
    logger.info("Median imputation for '%s': fill value = %.1f, filled %d nulls",
                series.name, median_val, series.isna().sum())
    return filled


def _impute_knn_simple(df: pd.DataFrame, cols: List[str], k: int = 5) -> pd.DataFrame:
    """
    Strategy 2 (alternative – demonstrated but not used):
    KNN imputation using available rating features.
    """
    from sklearn.impute import KNNImputer
    imputer = KNNImputer(n_neighbors=k)
    existing_cols = [c for c in cols if c in df.columns]
    if not existing_cols:
        return df
    df[existing_cols] = imputer.fit_transform(df[existing_cols])
    logger.info("KNN imputation (k=%d) applied to %d columns", k, len(existing_cols))
    return df


def clean_numerical(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full numerical cleaning pipeline.

    Steps
    -----
    1. Coerce rating columns to numeric.
    2. Flag logical conflicts (Overall Rating vs Recommended).
    3. Apply median imputation (chosen strategy).
    4. Encode target variable to binary (0/1).
    5. Parse date columns.

    Returns
    -------
    (cleaned_df, pre_post_comparison)  – the comparison table is used in
    Section 3 of the report.
    """
    print_section_header("Numerical Data Cleaning")

    # Build pre-cleaning snapshot
    rating_cols_present = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    pre_stats = df[rating_cols_present].describe().T if rating_cols_present else pd.DataFrame()

    # Step 1 – coerce to numeric
    for col in rating_cols_present:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Step 2 – flag logical conflicts
    conflicts = _flag_logical_conflicts(df)
    n_conflicts = conflicts.sum()
    logger.info("Logical conflicts detected: %d rows (%.1f%%)",
                n_conflicts, 100 * n_conflicts / len(df))
    df["has_conflict"] = conflicts.astype(int)

    # Step 3 – median imputation (selected strategy)
    for col in rating_cols_present:
        df[col] = _impute_median(df[col])

    # Step 4 – encode target
    if TARGET_COLUMN in df.columns:
        target_map = {"yes": 1, "no": 0, True: 1, False: 0}
        df[TARGET_COLUMN] = (
            df[TARGET_COLUMN]
            .map(target_map)
            .fillna(df[TARGET_COLUMN])
        )
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        df.dropna(subset=[TARGET_COLUMN], inplace=True)
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Step 5 – parse dates
    for col in DATE_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)

    # Encode Verified column
    if "Verified" in df.columns:
        df["Verified"] = df["Verified"].map(
            {True: 1, False: 0, "True": 1, "False": 0,
             "Verified": 1, "Not Verified": 0, "yes": 1, "no": 0}
        ).fillna(0).astype(int)

    # Post-cleaning snapshot
    post_stats = df[rating_cols_present].describe().T if rating_cols_present else pd.DataFrame()

    comparison = pd.DataFrame({
        "pre_mean": pre_stats["mean"] if "mean" in pre_stats.columns else None,
        "post_mean": post_stats["mean"] if "mean" in post_stats.columns else None,
        "pre_null_pct": (pre_stats["count"].rsub(len(df)) / len(df) * 100).round(2)
        if "count" in pre_stats.columns else None,
        "post_null_count": df[rating_cols_present].isnull().sum(),
    })
    save_table(comparison, "pre_post_cleaning_comparison")
    print("\nPre- vs Post-Cleaning Comparison:")
    print(comparison.to_string())
    logger.info("Numerical cleaning complete. Shape: %s", df.shape)
    return df, comparison


# ══════════════════════════════════════════════════════════════════
#  TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def _build_stopword_set() -> set:
    """Custom stopword set that retains negation tokens."""
    base = set(stopwords.words("english"))
    return base - NEGATION_TOKENS


def _clean_single_review(text: str, stop_words: set, lemmatiser) -> str:
    """
    Apply the full text-cleaning pipeline to a single review string.

    Pipeline: lowercase → URL removal → email removal → digit removal →
    punctuation stripping → tokenisation → stopword filtering (negation-aware) →
    lemmatisation → short-token removal.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)
    tokens = [
        lemmatiser.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) >= MIN_WORD_LENGTH
    ]
    return " ".join(tokens)


def preprocess_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build and apply the text preprocessing pipeline.

    Creates new columns: 'clean_review', 'clean_title',
    'review_word_count', 'review_char_count'.
    """
    print_section_header("Text Data Preprocessing")

    stop_words = _build_stopword_set()
    lemmatiser = WordNetLemmatizer()

    review_col = None
    for candidate in ["Review", "review", "Reviews"]:
        if candidate in df.columns:
            review_col = candidate
            break
    if review_col is None:
        logger.warning("No review text column found; skipping text preprocessing.")
        return df

    df["clean_review"] = df[review_col].apply(
        lambda x: _clean_single_review(x, stop_words, lemmatiser)
    )
    logger.info("Cleaned %d reviews", len(df))

    title_col = None
    for candidate in ["Review Title", "review_title"]:
        if candidate in df.columns:
            title_col = candidate
            break
    if title_col:
        df["clean_title"] = df[title_col].apply(
            lambda x: _clean_single_review(x, stop_words, lemmatiser)
        )

    df["review_word_count"] = df["clean_review"].str.split().str.len().fillna(0).astype(int)
    df["review_char_count"] = df["clean_review"].str.len().fillna(0).astype(int)

    logger.info("Average cleaned review length: %.0f words",
                df["review_word_count"].mean())

    empty_mask = df["clean_review"].str.strip() == ""
    logger.info("Empty reviews after cleaning: %d (%.1f%%)",
                empty_mask.sum(), 100 * empty_mask.sum() / len(df))

    return df
