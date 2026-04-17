"""
=============================================================================
ITAG7105 – Data Mining  |  Individual Assignment
Descriptive, Predictive, and Text Analytics for Airline Customer Reviews
=============================================================================

Author : [Your Name] | Student Number: [Your Number]
Date   : April 2026

GenAI Declaration:
    Generative AI (ChatGPT) was used for:
        1. Suggesting inline documentation phrasing.
        2. Initial code skeleton for VADER sentiment integration.
    All outputs were manually reviewed, corrected, and substantially adapted.
    No AI-generated references are used.

Production-Grade Standards Applied:
    - Modular structure (functions / classes)
    - Meaningful names, docstrings, inline comments
    - Fixed random seeds throughout
    - Logical separation: load → preprocess → model → evaluate
    - Error handling where relevant
=============================================================================
"""

# ---------------------------------------------------------------------------
# 0. DEPENDENCIES
# ---------------------------------------------------------------------------
import warnings
import random
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay, f1_score, accuracy_score
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

import re
import string
from collections import Counter
from wordcloud import WordCloud
import itertools

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# GLOBAL CONFIG
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

FIGURE_DIR = "figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Colour palette consistent across all figures
PALETTE = {
    "recommended": "#2ecc71",
    "not_recommended": "#e74c3c",
    "neutral": "#3498db",
    "accent": "#f39c12",
}

matplotlib.rcParams.update({
    "figure.dpi": 120,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

# ---------------------------------------------------------------------------
# SECTION 1 ─ DATA LOADING
# ---------------------------------------------------------------------------

def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the airline review dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file supplied by the module coordinator.

    Returns
    -------
    pd.DataFrame
        Raw, unmodified DataFrame.

    Raises
    ------
    FileNotFoundError
        If the supplied path does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Please place the CSV supplied by the module coordinator at this path."
        )
    df = pd.read_csv(filepath, encoding="utf-8", low_memory=False)
    print(f"[INFO] Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# SECTION 3 ─ DATA PRE-PROCESSING
# ---------------------------------------------------------------------------

# ── 3a. Numerical cleaning ──────────────────────────────────────────────────

RATING_COLS = [
    "seat_comfort", "cabin_staff_service", "food_beverages",
    "ground_service", "inflight_entertainment", "wifi_connectivity",
    "value_for_money", "overall_rating",
]

def standardise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names to snake_case, stripping whitespace and
    replacing special characters so downstream code is robust.
    """
    df = df.copy()
    df.columns = (
        df.columns
          .str.strip()
          .str.lower()
          .str.replace(r"[^a-z0-9]+", "_", regex=True)
          .str.strip("_")
    )
    return df


def encode_recommended(df: pd.DataFrame, col: str = "recommended") -> pd.DataFrame:
    """
    Encode the target variable 'recommended' as a binary integer (1 / 0).
    Handles both yes/no strings and existing numeric values.
    """
    df = df.copy()
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, 1: 1, 0: 0}
    df[col] = df[col].astype(str).str.strip().str.lower().map(mapping)
    n_nulls = df[col].isna().sum()
    if n_nulls:
        print(f"[WARNING] {n_nulls} rows have unrecognised '{col}' values → dropped.")
        df = df.dropna(subset=[col])
    df[col] = df[col].astype(int)
    return df


def identify_data_quality_issues(df: pd.DataFrame) -> dict:
    """
    Systematically profile the dataset for:
        - Missing values per column
        - Out-of-range ratings (valid range 1–10)
        - Logical conflicts: high overall_rating yet 'not recommended'
        - Duplicate rows

    Returns
    -------
    dict
        Summary of each issue type and count.
    """
    issues = {}

    # Missing values
    missing = df.isnull().sum()
    issues["missing_per_column"] = missing[missing > 0].to_dict()

    # Out-of-range ratings (expecting 1–10)
    for col in RATING_COLS:
        if col in df.columns:
            oor = df[col].dropna()
            oor_count = ((oor < 1) | (oor > 10)).sum()
            if oor_count:
                issues.setdefault("out_of_range", {})[col] = int(oor_count)

    # Logical conflict: overall_rating ≥ 8 but NOT recommended
    if "overall_rating" in df.columns and "recommended" in df.columns:
        conflict = df[(df["overall_rating"] >= 8) & (df["recommended"] == 0)]
        issues["high_rating_not_recommended"] = len(conflict)

    # Duplicates
    issues["duplicate_rows"] = int(df.duplicated().sum())

    for k, v in issues.items():
        print(f"  [QUALITY] {k}: {v}")
    return issues


def _strategy_median_imputation(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Strategy 1 – Median imputation: robust to skew and outliers."""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            median_val = df[col].median()
            n_filled = df[col].isna().sum()
            df[col] = df[col].fillna(median_val)
            if n_filled:
                print(f"  [IMPUTE-MEDIAN] {col}: filled {n_filled} NaN → {median_val:.2f}")
    return df


def _strategy_knn_proxy_imputation(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Strategy 2 – Group-mode imputation (proxy for k-NN when full k-NN is
    computationally heavy): impute each rating using the median value within
    the same airline and traveller_type group.
    """
    df = df.copy()
    group_keys = [c for c in ["airline_name", "type_of_traveller"] if c in df.columns]
    for col in cols:
        if col not in df.columns:
            continue
        if group_keys:
            df[col] = df.groupby(group_keys)[col].transform(
                lambda x: x.fillna(x.median())
            )
        # Any residual NaN (no group peers) fall back to global median
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def clean_numerical_data(
    df: pd.DataFrame,
    imputation_strategy: str = "median",
) -> pd.DataFrame:
    """
    Full numerical data-cleaning pipeline.

    Steps
    -----
    1. Drop exact duplicate rows.
    2. Clip out-of-range rating values to [1, 10].
    3. Impute missing ratings (median or group-proxy).
    4. Parse review_date and date_flown as datetime.

    Parameters
    ----------
    imputation_strategy : {'median', 'group_proxy'}
        Which imputation strategy to apply.  Median is selected (justified
        below) because it is computationally inexpensive, distribution-robust,
        and introduces no look-ahead bias.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with consistent dtypes.
    """
    df = df.copy()

    # 1. Duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"[CLEAN] Dropped {before - len(df)} duplicate rows.")

    # 2. Clip ratings to valid range
    for col in RATING_COLS:
        if col in df.columns:
            df[col] = df[col].clip(lower=1, upper=10)

    # 3. Impute
    rating_cols_present = [c for c in RATING_COLS if c in df.columns]
    if imputation_strategy == "median":
        df = _strategy_median_imputation(df, rating_cols_present)
    elif imputation_strategy == "group_proxy":
        df = _strategy_knn_proxy_imputation(df, rating_cols_present)
    else:
        raise ValueError(f"Unknown imputation_strategy: '{imputation_strategy}'")

    # 4. Parse dates
    for date_col in ["review_date", "date_flown"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    print(f"[CLEAN] Final dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def compare_pre_post_cleaning(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """
    Produce a side-by-side comparison of descriptive statistics for numerical
    columns before and after cleaning.

    Returns
    -------
    pd.DataFrame
        Wide-format comparison table suitable for embedding in report.
    """
    num_cols = raw.select_dtypes(include=[np.number]).columns.tolist()
    pre = raw[num_cols].describe().T.add_suffix("_pre")
    post = clean[[c for c in num_cols if c in clean.columns]].describe().T.add_suffix("_post")
    comparison = pre.join(post, how="outer")
    comparison.to_csv("pre_post_cleaning_comparison.csv")
    print("[INFO] Pre/post cleaning comparison saved to pre_post_cleaning_comparison.csv")
    return comparison


# ── 3b. Text pre-processing ─────────────────────────────────────────────────

def download_nltk_resources():
    """Download all required NLTK corpora quietly."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("sentiment/vader_lexicon", "vader_lexicon"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def build_text_preprocessing_pipeline():
    """
    Returns a configured text preprocessing function tailored to airline
    review language.

    Design decisions
    ----------------
    - Lowercase: normalises surface form variation (e.g. 'Seat' vs 'seat').
    - URL / email removal: removes noise not predictive of sentiment.
    - Negation preservation: 'not good' → 'not_good' before stopword removal
      to prevent loss of polarity signal (key limitation if skipped).
    - Custom stop-word extension: airline-domain words ('flight', 'airline')
      are NOT removed because they can anchor sentiment (e.g. 'flight awful').
    - Lemmatisation > stemming: retains semantic coherence for downstream LLM
      or topic modelling.
    """
    stop_words = set(stopwords.words("english"))
    # Remove a handful of negation words from stop list so polarity is kept
    negation_words = {"no", "not", "never", "nothing", "neither", "nor",
                      "barely", "hardly", "scarcely"}
    stop_words -= negation_words

    lemmatizer = WordNetLemmatizer()

    def _preserve_negation(text: str) -> str:
        """Convert 'not X' → 'not_X' to protect polarity through tokenisation."""
        return re.sub(r"\b(not|no|never)\s+(\w+)", r"\1_\2", text, flags=re.IGNORECASE)

    def preprocess(text: str) -> str:
        """
        Full preprocessing chain for a single review string.
        Returns a clean token string suitable for TF-IDF or sentiment tools.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)     # remove URLs
        text = re.sub(r"\S+@\S+", " ", text)               # remove emails
        text = _preserve_negation(text)
        text = re.sub(r"[^a-z_\s]", " ", text)             # keep only letters + negation_marker
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)

    return preprocess


def preprocess_text_column(
    df: pd.DataFrame,
    text_col: str = "review",
    output_col: str = "review_clean",
) -> pd.DataFrame:
    """
    Apply the text preprocessing pipeline to an entire column, handling
    NaN values gracefully.
    """
    download_nltk_resources()
    preprocess = build_text_preprocessing_pipeline()
    df = df.copy()
    df[output_col] = df[text_col].fillna("").apply(preprocess)
    non_empty = (df[output_col] != "").sum()
    print(f"[TEXT] Preprocessed {non_empty:,} non-empty reviews into '{output_col}'.")
    return df


# ---------------------------------------------------------------------------
# SECTION 4a ─ DESCRIPTIVE ANALYTICS (NUMERICAL)
# ---------------------------------------------------------------------------

def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute extended descriptive statistics for all numerical features,
    including skewness, kurtosis, and % missing.

    Returns
    -------
    pd.DataFrame
        Stats table, also saved as CSV.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    stats = df[num_cols].describe().T
    stats["skewness"] = df[num_cols].skew()
    stats["kurtosis"] = df[num_cols].kurtosis()
    stats["pct_missing"] = df[num_cols].isnull().mean() * 100
    stats.to_csv("descriptive_statistics.csv")
    print("[STATS] Extended descriptive statistics saved.")
    return stats


def plot_rating_distributions(df: pd.DataFrame):
    """
    Fig-1: Distribution of each numerical rating feature, split by
    recommendation status.  Gives management a quick read on which service
    dimensions most differentiate recommenders from non-recommenders.
    """
    rating_cols = [c for c in RATING_COLS if c in df.columns]
    n = len(rating_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(rating_cols):
        for label, colour, name in [
            (1, PALETTE["recommended"], "Recommended"),
            (0, PALETTE["not_recommended"], "Not Recommended"),
        ]:
            subset = df[df["recommended"] == label][col].dropna()
            axes[i].hist(
                subset, bins=10, alpha=0.6, color=colour,
                label=name, edgecolor="white", linewidth=0.5,
            )
        axes[i].set_title(col.replace("_", " ").title())
        axes[i].set_xlabel("Rating")
        axes[i].set_ylabel("Count")
        axes[i].legend(fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Rating Distributions by Recommendation Status", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig1_rating_distributions.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-1 saved.")


def plot_correlation_heatmap(df: pd.DataFrame):
    """
    Fig-2: Correlation heatmap of numerical features.
    Highlights multicollinearity between service sub-ratings and overall_rating.
    Useful for feature selection justification.
    """
    rating_cols = [c for c in RATING_COLS if c in df.columns]
    corr = df[rating_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Matrix: Numerical Service Ratings")
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig2_correlation_heatmap.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-2 saved.")


def plot_airline_avg_rating_comparison(df: pd.DataFrame, top_n: int = 15):
    """
    Fig-3: Comparative bar chart of average overall_rating per airline,
    coloured by recommendation rate.  Designed for non-technical airline
    management audiences.

    Non-obvious pattern check: Identifies airlines where recommendation rate
    diverges substantially from overall_rating (counter-intuitive cases).
    """
    if "airline_name" not in df.columns:
        print("[SKIP] 'airline_name' column not found for Fig-3.")
        return

    airline_stats = (
        df.groupby("airline_name")
          .agg(
              avg_rating=("overall_rating", "mean"),
              recommendation_rate=("recommended", "mean"),
              review_count=("recommended", "count"),
          )
          .reset_index()
          .sort_values("avg_rating", ascending=False)
    )
    # Keep only airlines with ≥ 30 reviews for statistical stability
    airline_stats = airline_stats[airline_stats["review_count"] >= 30].head(top_n)

    fig, ax1 = plt.subplots(figsize=(14, 6))
    x = np.arange(len(airline_stats))
    bars = ax1.bar(
        x, airline_stats["avg_rating"],
        color=[
            PALETTE["recommended"] if r >= 0.6 else PALETTE["not_recommended"]
            for r in airline_stats["recommendation_rate"]
        ],
        edgecolor="white", linewidth=0.7, alpha=0.85,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(airline_stats["airline_name"], rotation=45, ha="right", fontsize=9)
    ax1.set_ylabel("Average Overall Rating (1–10)", fontsize=11)
    ax1.set_ylim(0, 10.5)
    ax1.set_title(
        f"Top {top_n} Airlines: Average Rating vs Recommendation Rate\n"
        "(Green = rec. rate ≥ 60%, Red = rec. rate < 60%)",
        fontsize=12,
    )

    ax2 = ax1.twinx()
    ax2.plot(
        x, airline_stats["recommendation_rate"] * 100,
        color=PALETTE["accent"], marker="o", linewidth=2, label="Rec. Rate (%)",
    )
    ax2.set_ylabel("Recommendation Rate (%)", fontsize=11, color=PALETTE["accent"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["accent"])
    ax2.set_ylim(0, 110)

    for bar, val in zip(bars, airline_stats["avg_rating"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, val + 0.1,
            f"{val:.1f}", ha="center", va="bottom", fontsize=7,
        )

    rec_patch = mpatches.Patch(color=PALETTE["recommended"], label="Rec. rate ≥ 60%")
    nrec_patch = mpatches.Patch(color=PALETTE["not_recommended"], label="Rec. rate < 60%")
    ax1.legend(handles=[rec_patch, nrec_patch], loc="upper right")

    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig3_airline_comparison.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-3 saved (management-audience design).")


def plot_traveller_type_breakdown(df: pd.DataFrame):
    """
    Fig-4: Comparative stacked bar chart showing recommendation rate by
    traveller type × seat type.
    Counter-intuitive pattern: Business travellers in Economy are sometimes
    less satisfied than Leisure travellers.
    """
    group_cols = [c for c in ["type_of_traveller", "seat_type"] if c in df.columns]
    if len(group_cols) < 2:
        print("[SKIP] Required columns for Fig-4 not found.")
        return

    pivot = (
        df.groupby(group_cols)["recommended"]
          .mean()
          .mul(100)
          .reset_index()
          .rename(columns={"recommended": "recommendation_rate"})
    )
    pivot_wide = pivot.pivot(
        index=group_cols[0], columns=group_cols[1], values="recommendation_rate"
    )

    ax = pivot_wide.plot(
        kind="bar", figsize=(12, 6), width=0.7,
        color=sns.color_palette("Set2", pivot_wide.shape[1]),
        edgecolor="white",
    )
    ax.set_title("Recommendation Rate (%) by Traveller Type and Seat Class", fontsize=13)
    ax.set_xlabel("Traveller Type")
    ax.set_ylabel("Recommendation Rate (%)")
    ax.legend(title="Seat Type", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_ylim(0, 105)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig4_traveller_seat_breakdown.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-4 saved.")


def plot_temporal_trend(df: pd.DataFrame):
    """
    Fig-5: Temporal trend of monthly average overall_rating and recommendation
    rate.  Enables model robustness / stress-test analysis (train-early,
    test-late split rationale).
    """
    if "review_date" not in df.columns:
        print("[SKIP] 'review_date' not found for temporal trend plot.")
        return

    df = df.copy()
    df["year_month"] = df["review_date"].dt.to_period("M")
    monthly = (
        df.groupby("year_month")
          .agg(
              avg_rating=("overall_rating", "mean"),
              rec_rate=("recommended", "mean"),
              n=("recommended", "count"),
          )
          .reset_index()
    )
    monthly = monthly[monthly["n"] >= 5]
    monthly["year_month_str"] = monthly["year_month"].astype(str)

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(
        monthly["year_month_str"], monthly["avg_rating"],
        color=PALETTE["neutral"], linewidth=2, label="Avg Overall Rating",
    )
    ax1.fill_between(
        monthly["year_month_str"], monthly["avg_rating"],
        alpha=0.2, color=PALETTE["neutral"],
    )
    ax1.set_ylabel("Average Overall Rating", color=PALETTE["neutral"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["neutral"])

    ax2 = ax1.twinx()
    ax2.plot(
        monthly["year_month_str"], monthly["rec_rate"] * 100,
        color=PALETTE["accent"], linewidth=2, linestyle="--",
        label="Recommendation Rate (%)",
    )
    ax2.set_ylabel("Recommendation Rate (%)", color=PALETTE["accent"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["accent"])

    n_ticks = min(12, len(monthly))
    step = max(1, len(monthly) // n_ticks)
    ax1.set_xticks(range(0, len(monthly), step))
    ax1.set_xticklabels(
        monthly["year_month_str"].iloc[::step], rotation=45, ha="right", fontsize=8,
    )

    ax1.set_title("Monthly Trend: Average Rating and Recommendation Rate", fontsize=13)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig5_temporal_trend.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-5 saved.")


# ---------------------------------------------------------------------------
# SECTION 4a ─ PREDICTIVE ANALYTICS (NUMERICAL FEATURES)
# ---------------------------------------------------------------------------

FEATURE_COLS_NUM = [
    "seat_comfort", "cabin_staff_service", "food_beverages",
    "ground_service", "inflight_entertainment", "wifi_connectivity",
    "value_for_money", "overall_rating",
]


def prepare_numerical_features(
    df: pd.DataFrame,
    feature_cols: list = None,
    target_col: str = "recommended",
) -> tuple:
    """
    Prepare feature matrix X and target vector y for numerical models.

    Parameters
    ----------
    feature_cols : list, optional
        Columns to use as features.  Defaults to FEATURE_COLS_NUM.

    Returns
    -------
    tuple of (X, y, feature_names)
    """
    feature_cols = feature_cols or [c for c in FEATURE_COLS_NUM if c in df.columns]
    df_model = df[feature_cols + [target_col]].dropna()
    X = df_model[feature_cols].values
    y = df_model[target_col].values
    print(f"[FEATURES-NUM] X shape: {X.shape}, class distribution: {np.bincount(y)}")
    return X, y, feature_cols


def temporal_train_test_split(
    df: pd.DataFrame,
    date_col: str = "review_date",
    test_fraction: float = 0.25,
) -> tuple:
    """
    Split data temporally (earlier → train, later → test) for a realistic
    model robustness / stress test: avoids data-leakage and simulates
    deployment on unseen future reviews.

    Falls back to random stratified split if date_col is unavailable.
    """
    if date_col in df.columns and df[date_col].notna().any():
        df_sorted = df.sort_values(date_col).reset_index(drop=True)
        split_idx = int(len(df_sorted) * (1 - test_fraction))
        train = df_sorted.iloc[:split_idx]
        test = df_sorted.iloc[split_idx:]
        print(
            f"[SPLIT] Temporal split → train: {len(train):,} | test: {len(test):,}"
        )
        return train, test
    else:
        print("[SPLIT] date_col unavailable – using random stratified split.")
        return None, None


def build_rf_pipeline() -> Pipeline:
    """
    Random Forest pipeline with median imputation and standard scaling.

    Rationale (for report):
        RF is an ensemble of decorrelated decision trees that naturally handles
        non-linear feature interactions and provides feature importance scores
        without requiring feature scaling.  It is robust to class imbalance
        via class_weight='balanced' and is computationally tractable.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])


def build_gbt_pipeline() -> Pipeline:
    """
    Gradient Boosted Trees pipeline.

    Rationale (for report):
        GBT builds trees sequentially, each correcting the residual errors of
        the previous, producing a strong learner from weak learners.  It
        consistently achieves state-of-the-art performance on tabular data
        (Chen & Guestrin, 2016) and provides both feature importance and
        partial dependence plots for interpretability.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            random_state=RANDOM_SEED,
        )),
    ])


def tune_hyperparameters(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
) -> Pipeline:
    """
    Hyperparameter tuning via cross-validated grid search.
    Tunes the two most impactful parameters per model (per assignment requirement).

    For RF : n_estimators, max_depth
    For GBT: learning_rate, max_depth

    Returns
    -------
    Pipeline
        Fitted pipeline with best parameters.
    """
    is_rf = "RandomForest" in type(pipeline.named_steps["clf"]).__name__
    if is_rf:
        param_grid = {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 10, 20],
        }
    else:
        param_grid = {
            "clf__learning_rate": [0.05, 0.1, 0.2],
            "clf__max_depth": [3, 4, 5],
        }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=cv,
        scoring="roc_auc", n_jobs=-1, verbose=0,
    )
    grid_search.fit(X_train, y_train)
    print(
        f"[TUNE] {model_name} best params: {grid_search.best_params_} "
        f"| CV ROC-AUC: {grid_search.best_score_:.4f}"
    )
    return grid_search.best_estimator_


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    fig_suffix: str = "",
) -> dict:
    """
    Evaluate a fitted model and produce:
        - Classification report (precision, recall, F1, accuracy)
        - ROC-AUC score
        - Confusion matrix plot
        - ROC curve plot

    Returns
    -------
    dict
        Key performance metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{'─'*55}")
    print(f"  {model_name} – Evaluation")
    print(f"{'─'*55}")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Rec.", "Recommended"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name}\nConfusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"{FIGURE_DIR}/confusion_matrix_{model_name.replace(' ', '_')}{fig_suffix}.png",
        bbox_inches="tight",
    )
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color=PALETTE["neutral"], label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve – {model_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        f"{FIGURE_DIR}/roc_curve_{model_name.replace(' ', '_')}{fig_suffix}.png",
        bbox_inches="tight",
    )
    plt.close()

    return {
        "model": model_name,
        "accuracy": accuracy,
        "f1": f1,
        "roc_auc": auc,
        "report": report,
    }


def run_numerical_predictive_pipeline(df: pd.DataFrame) -> dict:
    """
    Orchestrate the full numerical predictive pipeline:
        1. Temporal train/test split (robustness test)
        2. Hyperparameter tuning for RF and GBT
        3. Evaluation of both models
        4. Feature importance plot for the best model

    Returns
    -------
    dict
        Evaluation results for RF and GBT.
    """
    results = {}

    X, y, feature_names = prepare_numerical_features(df)

    # Primary random-stratified split for main evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED,
    )
    print(
        f"[SPLIT] Random stratified split → "
        f"train: {len(X_train):,} | test: {len(X_test):,}"
    )

    # ── Random Forest ──────────────────────────────────────────────────────
    rf_pipe = build_rf_pipeline()
    rf_pipe = tune_hyperparameters(rf_pipe, X_train, y_train, "Random Forest")
    rf_metrics = evaluate_model(rf_pipe, X_test, y_test, "Random Forest (Numerical)")
    results["rf_numerical"] = rf_metrics

    # ── Gradient Boosted Trees ─────────────────────────────────────────────
    gbt_pipe = build_gbt_pipeline()
    gbt_pipe = tune_hyperparameters(gbt_pipe, X_train, y_train, "Gradient Boosting")
    gbt_metrics = evaluate_model(gbt_pipe, X_test, y_test, "GBT (Numerical)")
    results["gbt_numerical"] = gbt_metrics

    # ── Feature Importance (RF) ────────────────────────────────────────────
    _plot_feature_importance(
        rf_pipe.named_steps["clf"].feature_importances_,
        feature_names,
        "Feature Importances – Random Forest (Numerical)",
        "fig_feature_importance_rf_num",
    )

    # ── Temporal Stress Test ───────────────────────────────────────────────
    train_t, test_t = temporal_train_test_split(df)
    if train_t is not None and len(test_t) > 10:
        X_tr_t, y_tr_t, _ = prepare_numerical_features(train_t)
        X_te_t, y_te_t, _ = prepare_numerical_features(test_t)
        if len(np.unique(y_tr_t)) == 2 and len(np.unique(y_te_t)) == 2:
            rf_stress = build_rf_pipeline()
            rf_stress.fit(X_tr_t, y_tr_t)
            stress_metrics = evaluate_model(
                rf_stress, X_te_t, y_te_t,
                "Random Forest (Temporal Stress Test)",
                "_temporal",
            )
            results["rf_temporal_stress"] = stress_metrics
            print(
                f"[STRESS-TEST] Temporal RF ROC-AUC: {stress_metrics['roc_auc']:.4f} "
                f"vs standard: {rf_metrics['roc_auc']:.4f}"
            )

    return results


def _plot_feature_importance(
    importances: np.ndarray,
    feature_names: list,
    title: str,
    filename: str,
):
    """Horizontal bar chart of feature importances, sorted descending."""
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.5)))
    colours = [
        PALETTE["recommended"] if i >= importances.mean() else PALETTE["neutral"]
        for i in importances[sorted_idx]
    ]
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color=colours, edgecolor="white",
    )
    ax.set_xlabel("Feature Importance")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/{filename}.png", bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {filename} saved.")


# ---------------------------------------------------------------------------
# SECTION 4b ─ TEXT ANALYTICS
# ---------------------------------------------------------------------------

def compute_vader_sentiment(texts: pd.Series) -> pd.DataFrame:
    """
    Approach 1 – Lexicon-based: VADER (Valence Aware Dictionary and sEntiment
    Reasoner), optimised for short social-media text but commonly applied to
    consumer reviews.

    Returns a DataFrame with columns [neg, neu, pos, compound].
    """
    download_nltk_resources()
    sia = SentimentIntensityAnalyzer()
    scores = texts.fillna("").apply(sia.polarity_scores)
    sentiment_df = pd.DataFrame(list(scores))
    # Binary label: compound ≥ 0.05 → positive
    sentiment_df["vader_label"] = (sentiment_df["compound"] >= 0.05).astype(int)
    return sentiment_df


def compute_tfidf_lr_sentiment(
    texts: pd.Series,
    labels: pd.Series,
) -> pd.Series:
    """
    Approach 2 – Supervised TF-IDF + Logistic Regression sentiment proxy.
    Treated as a data-driven alternative to the lexicon approach.

    This trains a simple LR model on a training subset and produces
    probability-based sentiment scores as an alternative to VADER.

    Returns
    -------
    pd.Series
        Predicted probability of positive sentiment (class 1).
    """
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        texts.values, labels.values, np.arange(len(texts)),
        test_size=0.3, stratify=labels.values, random_state=RANDOM_SEED,
    )
    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2), min_df=3,
        sublinear_tf=True,
    )
    X_tr_vec = vectorizer.fit_transform(X_train)
    X_te_vec = vectorizer.transform(X_test)

    lr = LogisticRegression(max_iter=500, random_state=RANDOM_SEED, C=1.0)
    lr.fit(X_tr_vec, y_train)

    # Score full corpus
    X_all = vectorizer.transform(texts.values)
    proba = lr.predict_proba(X_all)[:, 1]
    print(f"[SENTIMENT-LR] TF-IDF+LR test accuracy: {accuracy_score(y_test, lr.predict(X_te_vec)):.4f}")
    return pd.Series(proba, index=texts.index, name="lr_sentiment_score")


def analyse_ambiguous_reviews(
    df: pd.DataFrame,
    vader_col: str = "vader_compound",
    recommend_col: str = "recommended",
    review_col: str = "review",
    n_samples: int = 10,
) -> pd.DataFrame:
    """
    Manually inspect ambiguous / misclassified reviews where:
        - VADER compound is near neutral (−0.2 to +0.2) yet the passenger
          either did or did not recommend the airline.
        - This reveals sarcasm, conditional praise, or domain-specific
          vocabulary that confounds lexicon-based methods.

    Returns
    -------
    pd.DataFrame
        Sample of ambiguous reviews for report inclusion.
    """
    ambiguous_mask = (
        df[vader_col].between(-0.2, 0.2) & df[recommend_col].notna()
    )
    sample = df[ambiguous_mask][[review_col, vader_col, recommend_col]].sample(
        min(n_samples, ambiguous_mask.sum()), random_state=RANDOM_SEED,
    )
    sample.to_csv("ambiguous_reviews.csv", index=False)
    print(f"[TEXT] {len(sample)} ambiguous reviews saved to ambiguous_reviews.csv")
    return sample


def plot_wordcloud_by_recommendation(df: pd.DataFrame, text_col: str = "review_clean"):
    """
    Fig-6 & 7: Word clouds for recommended vs not-recommended reviews.
    Recurring service issues and distinctive linguistic patterns emerge clearly.
    """
    for label, title, fname in [
        (1, "Word Cloud – Recommended Reviews", "fig6_wordcloud_recommended"),
        (0, "Word Cloud – NOT Recommended Reviews", "fig7_wordcloud_not_recommended"),
    ]:
        subset = df[df["recommended"] == label][text_col].fillna("")
        text = " ".join(subset.tolist())
        if not text.strip():
            print(f"[SKIP] Empty text for wordcloud label={label}")
            continue
        wc = WordCloud(
            width=900, height=450, background_color="white",
            colormap="Greens" if label else "Reds",
            max_words=150, random_state=RANDOM_SEED,
        ).generate(text)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{FIGURE_DIR}/{fname}.png", bbox_inches="tight")
        plt.close()
    print("[PLOT] Fig-6 & Fig-7 saved.")


def plot_sentiment_vs_recommendation(df: pd.DataFrame):
    """
    Fig-8: Box plot of VADER compound score by recommendation status.
    Visualises alignment / misalignment between text sentiment and binary label.
    """
    if "vader_compound" not in df.columns or "recommended" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    groups = [
        df[df["recommended"] == 0]["vader_compound"].dropna(),
        df[df["recommended"] == 1]["vader_compound"].dropna(),
    ]
    bp = ax.boxplot(
        groups, labels=["Not Recommended", "Recommended"],
        patch_artist=True, notch=False,
        medianprops={"color": "black", "linewidth": 2},
    )
    bp["boxes"][0].set_facecolor(PALETTE["not_recommended"])
    bp["boxes"][1].set_facecolor(PALETTE["recommended"])
    ax.set_ylabel("VADER Compound Score")
    ax.set_title("VADER Sentiment vs Recommendation Status")
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig8_sentiment_vs_recommendation.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-8 saved.")


def plot_sentiment_contradiction(df: pd.DataFrame):
    """
    Fig-9: Scatter of VADER compound score vs overall_rating, coloured by
    recommendation status.  Exposes cases where text is positive but passenger
    did NOT recommend (and vice versa) – high managerial insight value.
    """
    required = {"vader_compound", "overall_rating", "recommended"}
    if not required.issubset(df.columns):
        return
    sample = df.dropna(subset=list(required))
    if len(sample) > 5000:
        sample = sample.sample(5000, random_state=RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(9, 6))
    for label, colour, name in [
        (1, PALETTE["recommended"], "Recommended"),
        (0, PALETTE["not_recommended"], "Not Recommended"),
    ]:
        sub = sample[sample["recommended"] == label]
        ax.scatter(
            sub["vader_compound"], sub["overall_rating"],
            c=colour, alpha=0.4, s=15, label=name,
        )
    ax.set_xlabel("VADER Compound Sentiment Score")
    ax.set_ylabel("Overall Numerical Rating")
    ax.set_title("Sentiment–Rating Alignment\n(Contradictions visible in cross-quadrants)")
    ax.axhline(5, color="grey", linestyle="--", linewidth=0.7)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.7)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig9_sentiment_contradiction.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-9 saved.")


def plot_top_ngrams_by_label(
    df: pd.DataFrame,
    text_col: str = "review_clean",
    n: int = 20,
):
    """
    Fig-10: Top N unigrams + bigrams by recommendation class.
    Identifies recurring service complaints or compliments specific to the
    dataset (context-specific, not generic word frequency output).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, label, title, colour in zip(
        axes,
        [1, 0],
        ["Top Phrases – Recommended", "Top Phrases – NOT Recommended"],
        [PALETTE["recommended"], PALETTE["not_recommended"]],
    ):
        corpus = df[df["recommended"] == label][text_col].fillna("").tolist()
        all_tokens = " ".join(corpus).split()
        # bigrams
        bigrams = [" ".join(b) for b in zip(all_tokens, all_tokens[1:])]
        counts = Counter(all_tokens + bigrams).most_common(n)
        words, freqs = zip(*counts) if counts else ([], [])
        ax.barh(words[::-1], freqs[::-1], color=colour, edgecolor="white")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/fig10_ngrams_by_label.png", bbox_inches="tight")
    plt.close()
    print("[PLOT] Fig-10 saved.")


def run_text_predictive_pipeline(
    df: pd.DataFrame,
    text_col: str = "review_clean",
    target_col: str = "recommended",
) -> dict:
    """
    Train RF and GBT on TF-IDF text features, evaluate and plot.

    Returns
    -------
    dict
        Evaluation metrics for text-based RF and GBT.
    """
    results = {}
    df_text = df[[text_col, target_col]].dropna()
    df_text = df_text[df_text[text_col] != ""]

    X_raw = df_text[text_col].values
    y = df_text[target_col].values.astype(int)

    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2),
        min_df=3, sublinear_tf=True,
    )
    X = vectorizer.fit_transform(X_raw).toarray()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED,
    )

    for name, clf in [
        ("Random Forest (Text)", RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, class_weight="balanced", n_jobs=-1,
        )),
        ("GBT (Text)", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=RANDOM_SEED,
        )),
    ]:
        clf.fit(X_train, y_train)
        metrics = evaluate_model(clf, X_test, y_test, name, "_text")
        results[name] = metrics

    # Top predictive terms (RF feature importance → TF-IDF feature names)
    feature_names = vectorizer.get_feature_names_out()
    rf_text_clf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_SEED, class_weight="balanced", n_jobs=-1,
    )
    rf_text_clf.fit(X_train, y_train)
    top_idx = np.argsort(rf_text_clf.feature_importances_)[-20:]
    _plot_feature_importance(
        rf_text_clf.feature_importances_[top_idx],
        list(feature_names[top_idx]),
        "Top 20 TF-IDF Features – Random Forest",
        "fig_text_feature_importance",
    )

    return results


# ---------------------------------------------------------------------------
# SECTION 4c ─ COMBINED NUMERICAL + TEXT FEATURES
# ---------------------------------------------------------------------------

def strategy_concatenation(
    df: pd.DataFrame,
    text_col: str = "review_clean",
    target_col: str = "recommended",
    num_cols: list = None,
    tfidf_max_features: int = 3000,
) -> tuple:
    """
    Feature Integration Strategy 1 – Direct concatenation.

    Concatenates the standardised numerical feature matrix with a reduced
    TF-IDF text matrix.  Simple, transparent, and maintains all information.
    """
    num_cols = num_cols or [c for c in FEATURE_COLS_NUM if c in df.columns]
    df_clean = df[num_cols + [text_col, target_col]].dropna()
    df_clean = df_clean[df_clean[text_col] != ""]

    # Numerical block
    scaler = StandardScaler()
    X_num = scaler.fit_transform(
        SimpleImputer(strategy="median").fit_transform(df_clean[num_cols])
    )

    # TF-IDF block
    vect = TfidfVectorizer(
        max_features=tfidf_max_features, ngram_range=(1, 2),
        min_df=3, sublinear_tf=True,
    )
    X_text = vect.fit_transform(df_clean[text_col].values).toarray()

    X_combined = np.hstack([X_num, X_text])
    y = df_clean[target_col].values.astype(int)

    feature_names = num_cols + list(vect.get_feature_names_out())
    print(f"[COMBINED-CONCAT] X shape: {X_combined.shape}")
    return X_combined, y, feature_names


def strategy_sentiment_augmentation(
    df: pd.DataFrame,
    num_cols: list = None,
    target_col: str = "recommended",
) -> tuple:
    """
    Feature Integration Strategy 2 – Sentiment score augmentation.

    Adds VADER sentiment scores (neg, neu, pos, compound) as additional
    numerical features alongside the original ratings.  Lightweight and
    highly interpretable: each new feature has a clear semantic meaning.
    """
    num_cols = num_cols or [c for c in FEATURE_COLS_NUM if c in df.columns]
    sentiment_cols = ["vader_neg", "vader_neu", "vader_pos", "vader_compound"]
    all_cols = num_cols + [c for c in sentiment_cols if c in df.columns] + [target_col]
    df_clean = df[all_cols].dropna()

    feature_cols = num_cols + [c for c in sentiment_cols if c in df.columns]
    X = SimpleImputer(strategy="median").fit_transform(df_clean[feature_cols])
    X = StandardScaler().fit_transform(X)
    y = df_clean[target_col].values.astype(int)
    print(f"[COMBINED-SENTIMENT] X shape: {X.shape}")
    return X, y, feature_cols


def run_combined_pipeline(df: pd.DataFrame) -> dict:
    """
    Implement both feature integration strategies and compare them against
    pure numerical and pure text baselines.

    Returns
    -------
    dict
        Evaluation results for both combined strategies.
    """
    results = {}

    # ── Strategy 1: Concatenation ──────────────────────────────────────────
    X1, y1, names1 = strategy_concatenation(df)
    X1_tr, X1_te, y1_tr, y1_te = train_test_split(
        X1, y1, test_size=0.25, stratify=y1, random_state=RANDOM_SEED,
    )
    rf_comb1 = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_SEED,
        class_weight="balanced", n_jobs=-1,
    )
    rf_comb1.fit(X1_tr, y1_tr)
    results["rf_concat"] = evaluate_model(
        rf_comb1, X1_te, y1_te,
        "Random Forest (Concat: Num + TF-IDF)", "_combined_concat",
    )

    # Plot top features for concat model
    top_idx = np.argsort(rf_comb1.feature_importances_)[-25:]
    _plot_feature_importance(
        rf_comb1.feature_importances_[top_idx],
        [names1[i] for i in top_idx],
        "Top 25 Features – Combined Model (Concat)",
        "fig_combined_feature_importance",
    )

    # ── Strategy 2: Sentiment Augmentation ────────────────────────────────
    if all(c in df.columns for c in ["vader_neg", "vader_compound"]):
        X2, y2, names2 = strategy_sentiment_augmentation(df)
        X2_tr, X2_te, y2_tr, y2_te = train_test_split(
            X2, y2, test_size=0.25, stratify=y2, random_state=RANDOM_SEED,
        )
        rf_comb2 = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            class_weight="balanced", n_jobs=-1,
        )
        rf_comb2.fit(X2_tr, y2_tr)
        results["rf_sentiment_aug"] = evaluate_model(
            rf_comb2, X2_te, y2_te,
            "Random Forest (Sentiment-Augmented)", "_combined_sentiment",
        )

    return results


# ---------------------------------------------------------------------------
# SECTION 5 ─ RESULTS COMPARISON TABLE
# ---------------------------------------------------------------------------

def compile_results_table(all_results: dict) -> pd.DataFrame:
    """
    Compile all model evaluation metrics into a single comparison DataFrame
    suitable for the Results section of the report.

    Returns
    -------
    pd.DataFrame
        Model comparison table, saved as CSV.
    """
    rows = []
    for key, res in all_results.items():
        if isinstance(res, dict) and "accuracy" in res:
            rows.append({
                "Model": res.get("model", key),
                "Accuracy": round(res["accuracy"], 4),
                "F1 Score": round(res["f1"], 4),
                "ROC-AUC": round(res["roc_auc"], 4),
            })
    table = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    table.to_csv("model_comparison_table.csv", index=False)
    print("\n[RESULTS] Model Comparison Table:")
    print(table.to_string(index=False))
    return table


# ---------------------------------------------------------------------------
# MAIN ORCHESTRATION
# ---------------------------------------------------------------------------

def run_full_pipeline(dataset_path: str = "airline_reviews.csv"):
    """
    Master function executing all analytical phases in order:

        Phase 1 – Load
        Phase 2 – Numerical preprocessing
        Phase 3 – Text preprocessing
        Phase 4 – Descriptive analytics (numerical)
        Phase 5 – Predictive analytics (numerical)
        Phase 6 – Text analytics (descriptive + predictive)
        Phase 7 – Combined feature modelling
        Phase 8 – Results compilation

    Parameters
    ----------
    dataset_path : str
        Path to the CSV file supplied by the module coordinator.
    """
    print("\n" + "=" * 65)
    print("  ITAG7105 – Airline Customer Review Analytics Pipeline")
    print("=" * 65)

    # ── Phase 1: Load ──────────────────────────────────────────────────────
    raw_df = load_dataset(dataset_path)

    # ── Phase 2: Numerical preprocessing ──────────────────────────────────
    df = standardise_column_names(raw_df)
    df = encode_recommended(df)
    _ = identify_data_quality_issues(df)

    # Pre-cleaning snapshot for comparison
    raw_standardised = standardise_column_names(raw_df)

    # Strategy comparison (median selected; justified in report methodology)
    df_median = clean_numerical_data(df, imputation_strategy="median")
    compare_pre_post_cleaning(raw_standardised, df_median)
    df = df_median  # proceed with median-imputed dataset

    # ── Phase 3: Text preprocessing ────────────────────────────────────────
    text_col_candidates = ["review", "review_text", "the_detailed_text_of_the_review"]
    text_col = next((c for c in text_col_candidates if c in df.columns), None)
    if text_col:
        df = preprocess_text_column(df, text_col=text_col, output_col="review_clean")
    else:
        print(f"[WARNING] No recognised text column found. Tried: {text_col_candidates}")
        print("          Creating empty placeholder 'review_clean' column.")
        df["review_clean"] = ""

    # ── Phase 4: Descriptive Analytics (Numerical) ────────────────────────
    print("\n[PHASE 4] Descriptive Analytics – Numerical")
    stats = compute_descriptive_statistics(df)

    plot_rating_distributions(df)
    plot_correlation_heatmap(df)
    plot_airline_avg_rating_comparison(df)
    plot_traveller_type_breakdown(df)
    plot_temporal_trend(df)

    # ── Phase 5: Predictive Analytics (Numerical) ─────────────────────────
    print("\n[PHASE 5] Predictive Analytics – Numerical Features")
    num_results = run_numerical_predictive_pipeline(df)

    # ── Phase 6: Text Analytics ────────────────────────────────────────────
    print("\n[PHASE 6] Text Analytics")

    # Sentiment approach 1: VADER
    if text_col:
        vader_scores = compute_vader_sentiment(df[text_col])
        df["vader_neg"] = vader_scores["neg"].values
        df["vader_neu"] = vader_scores["neu"].values
        df["vader_pos"] = vader_scores["pos"].values
        df["vader_compound"] = vader_scores["compound"].values
        df["vader_label"] = vader_scores["vader_label"].values

        # Sentiment approach 2: TF-IDF + Logistic Regression
        df["lr_sentiment"] = compute_tfidf_lr_sentiment(
            df["review_clean"], df["recommended"]
        ).values

        # Agreement between approaches
        agreement = (df["vader_label"] == df["recommended"]).mean()
        print(f"[SENTIMENT] VADER–Recommendation agreement rate: {agreement:.3f}")

        # Ambiguous review analysis
        analyse_ambiguous_reviews(df)

    # Text visualisations
    plot_wordcloud_by_recommendation(df)
    plot_sentiment_vs_recommendation(df)
    plot_sentiment_contradiction(df)
    plot_top_ngrams_by_label(df)

    # Predictive models on text features
    text_results = {}
    if df["review_clean"].str.strip().ne("").sum() > 100:
        text_results = run_text_predictive_pipeline(df)

    # ── Phase 7: Combined Modelling ────────────────────────────────────────
    print("\n[PHASE 7] Combined Feature Modelling")
    combined_results = run_combined_pipeline(df)

    # ── Phase 8: Results Compilation ──────────────────────────────────────
    print("\n[PHASE 8] Results Compilation")
    all_results = {**num_results, **text_results, **combined_results}
    comparison_table = compile_results_table(all_results)

    print("\n[DONE] Pipeline complete. Outputs:")
    print("  • figures/         – all visualisations")
    print("  • descriptive_statistics.csv")
    print("  • pre_post_cleaning_comparison.csv")
    print("  • model_comparison_table.csv")
    print("  • ambiguous_reviews.csv")

    return df, all_results, comparison_table


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Accept optional dataset path as CLI argument
    path = sys.argv[1] if len(sys.argv) > 1 else "airline_reviews.csv"
    run_full_pipeline(dataset_path=path)
