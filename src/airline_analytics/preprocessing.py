"""Data loading and preprocessing steps for numerical and textual features."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer

from .schema import require_columns, standardize_columns


@dataclass
class DataAudit:
    """Summary of key data quality findings."""

    rows: int
    cols: int
    missing_percent: Dict[str, float]
    duplicate_rows: int
    high_rating_not_recommended: int
    low_rating_recommended: int


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load CSV and normalize column names."""
    df = pd.read_csv(csv_path)
    return standardize_columns(df)


def to_binary_recommended(value: object) -> float:
    """Map assorted recommendation labels to binary 0/1, else NaN."""
    if pd.isna(value):
        return np.nan
    token = str(value).strip().lower()
    if token in {"yes", "y", "1", "true", "recommended"}:
        return 1.0
    if token in {"no", "n", "0", "false", "not_recommended", "not recommended"}:
        return 0.0
    return np.nan


def cast_dates(df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
    """Parse date columns with coercion to NaT on invalid entries."""
    out = df.copy()
    for col in date_columns:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce", dayfirst=False)
    return out


def cast_numeric(df: pd.DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
    """Coerce selected columns to numeric."""
    out = df.copy()
    for col in numeric_columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def compute_audit(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    contradiction_high_threshold: float,
    contradiction_low_threshold: float,
) -> DataAudit:
    """Compute pre-cleaning data audit metrics."""
    required = ["recommended", "overall_rating"]
    require_columns(mapping, required)
    rec_col = mapping["recommended"]
    rating_col = mapping["overall_rating"]

    work = df.copy()
    work["recommended_binary"] = work[rec_col].apply(to_binary_recommended)
    high_rating_not_recommended = int(
        ((work[rating_col] >= contradiction_high_threshold) & (work["recommended_binary"] == 0)).sum()
    )
    low_rating_recommended = int(
        ((work[rating_col] <= contradiction_low_threshold) & (work["recommended_binary"] == 1)).sum()
    )

    missing = (work.isna().mean() * 100).sort_values(ascending=False)
    return DataAudit(
        rows=int(work.shape[0]),
        cols=int(work.shape[1]),
        missing_percent={k: float(v) for k, v in missing.items()},
        duplicate_rows=int(work.duplicated().sum()),
        high_rating_not_recommended=high_rating_not_recommended,
        low_rating_recommended=low_rating_recommended,
    )


def strategy_median(df: pd.DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
    """Simple median imputation strategy."""
    out = df.copy()
    for col in numeric_columns:
        if col in out.columns:
            out[col] = out[col].fillna(out[col].median())
    return out


def strategy_grouped_median(
    df: pd.DataFrame,
    numeric_columns: List[str],
    grouping_columns: List[str],
) -> pd.DataFrame:
    """Grouped median imputation with fallback to global median."""
    out = df.copy()
    valid_groups = [c for c in grouping_columns if c in out.columns]
    if valid_groups:
        for col in numeric_columns:
            if col in out.columns:
                out[col] = out.groupby(valid_groups)[col].transform(lambda s: s.fillna(s.median()))
                out[col] = out[col].fillna(out[col].median())
        return out
    return strategy_median(out, numeric_columns)


def build_text_cleaner() -> Tuple[set, WordNetLemmatizer]:
    """Initialize NLTK text normalization resources."""
    try:
        stop_words = set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "NLTK stopwords not found. Run: python scripts/bootstrap_nltk.py"
        ) from exc
    for neg in ("no", "not", "nor", "never"):
        stop_words.discard(neg)
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


def build_text_stemmer() -> Tuple[set, PorterStemmer]:
    """Alternative text preprocessor for method comparison."""
    try:
        stop_words = set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "NLTK stopwords not found. Run: python scripts/bootstrap_nltk.py"
        ) from exc
    for neg in ("no", "not", "nor", "never"):
        stop_words.discard(neg)
    stemmer = PorterStemmer()
    return stop_words, stemmer


def clean_review_text_stemmed(text: object, stop_words: set, stemmer: PorterStemmer) -> str:
    """Alternative stem-based text cleaning for sensitivity checks."""
    if pd.isna(text):
        return ""
    tokenized = re.sub(r"http\S+|www\S+", " ", str(text).lower())
    tokenized = re.sub(r"[^a-z\s]", " ", tokenized)
    tokens = [t for t in tokenized.split() if len(t) > 2 and t not in stop_words]
    stems = [stemmer.stem(t) for t in tokens]
    return " ".join(stems)


def clean_review_text(text: object, stop_words: set, lemmatizer: WordNetLemmatizer) -> str:
    """Clean free-text reviews while preserving negation cues."""
    if pd.isna(text):
        return ""
    tokenized = re.sub(r"http\S+|www\S+", " ", str(text).lower())
    tokenized = re.sub(r"[^a-z\s]", " ", tokenized)
    tokens = [t for t in tokenized.split() if len(t) > 2 and t not in stop_words]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)


def prepare_modeling_dataframe(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    numeric_cols: List[str],
    text_col_canonical: str,
    target_col_canonical: str,
    imputation_strategy: str = "median",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build cleaned modeling dataframe and pre/post summaries.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned data with standardized target and text fields.
    comparison_table : pd.DataFrame
        Pre/post missingness and moments for numeric features.
    """
    require_columns(mapping, [text_col_canonical, target_col_canonical])
    text_col = mapping[text_col_canonical]
    target_col = mapping[target_col_canonical]

    work = df.copy()
    work["recommended_binary"] = work[target_col].apply(to_binary_recommended)
    before = summarize_numeric(work, numeric_cols, label="pre")

    if imputation_strategy == "grouped":
        group_cols = [mapping[c] for c in ("seat_type", "type_of_traveller") if c in mapping]
        work = strategy_grouped_median(work, numeric_cols, group_cols)
    else:
        work = strategy_median(work, numeric_cols)

    stop_words, lemmatizer = build_text_cleaner()
    work["clean_review"] = work[text_col].apply(
        lambda t: clean_review_text(t, stop_words=stop_words, lemmatizer=lemmatizer)
    )
    after = summarize_numeric(work, numeric_cols, label="post")
    comparison = pd.concat([before, after], ignore_index=True)
    return work, comparison


def summarize_numeric(df: pd.DataFrame, numeric_cols: List[str], label: str) -> pd.DataFrame:
    """Return summary stats for numeric columns."""
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        rows.append(
            {
                "stage": label,
                "feature": col,
                "missing_pct": float(df[col].isna().mean() * 100),
                "mean": float(df[col].mean(skipna=True)) if df[col].notna().any() else np.nan,
                "median": float(df[col].median(skipna=True)) if df[col].notna().any() else np.nan,
                "std": float(df[col].std(skipna=True)) if df[col].notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)
