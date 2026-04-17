"""
End-to-end analytics pipeline for airline recommendation prediction.

This script is designed to support an assignment covering:
1) Descriptive analytics,
2) Predictive analytics on numerical features,
3) Predictive analytics on text features,
4) Predictive analytics on combined numerical + text features.

The code is intentionally modular and reproducible. It exports tables and
figures that can be embedded into a report.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")

try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk

    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

try:
    from textblob import TextBlob

    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False


RANDOM_SEED = 42
NEGATIONS = {"no", "nor", "not", "never", "n't"}
TEXT_STOPWORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS


@dataclass(frozen=True)
class PathConfig:
    input_csv: Path
    output_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def models_dir(self) -> Path:
        return self.output_dir / "models"


CANONICAL_ALIASES = {
    "airline_name": ["airline_name", "airline", "airline_name_"],
    "overall_rating": ["overall_rating", "overall", "rating_overall"],
    "review_title": ["review_title", "title"],
    "review_text": ["review", "review_text", "detailed_text_of_the_review"],
    "review_date": ["review_date", "date_reviewed"],
    "verified": ["verified", "if_the_review_was_verified", "is_verified"],
    "aircraft_type": ["type_of_aircraft", "aircraft_type", "aircraft"],
    "traveller_type": ["type_of_traveller", "traveller_type"],
    "seat_type": ["seat_type"],
    "route": ["travel_route_taken", "route", "travel_route"],
    "date_flown": ["date_flown"],
    "seat_comfort": ["seat_comfort"],
    "cabin_staff_service": ["cabin_staff_service"],
    "food_beverages": ["food_beverages", "food_and_beverages"],
    "ground_service": ["ground_service"],
    "inflight_entertainment": ["inflight_entertainment"],
    "wifi_connectivity": ["wifi_connectivity", "wifi_and_connectivity"],
    "value_for_money": ["value_for_money"],
    "recommended": ["recommended"],
}


def normalize_column_name(name: str) -> str:
    """Convert a raw column name into a lowercase snake_case key."""
    normalized = name.strip().lower().replace("&", " and ")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return normalized.strip("_")


def rename_to_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known columns from arbitrary names into canonical names."""
    normalized_lookup = {normalize_column_name(col): col for col in df.columns}
    rename_map: Dict[str, str] = {}

    for canonical, aliases in CANONICAL_ALIASES.items():
        for alias in aliases:
            if alias in normalized_lookup:
                original_name = normalized_lookup[alias]
                rename_map[original_name] = canonical
                break

    return df.rename(columns=rename_map)


def safe_mkdirs(config: PathConfig) -> None:
    """Create output directories if they do not exist."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    config.tables_dir.mkdir(parents=True, exist_ok=True)
    config.models_dir.mkdir(parents=True, exist_ok=True)


def load_dataset(input_csv: Path) -> pd.DataFrame:
    """Load CSV and normalize column names."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input dataset not found at: {input_csv}")

    df = pd.read_csv(input_csv)
    if df.empty:
        raise ValueError("Input dataset is empty.")

    # Normalize names first, then map to canonical aliases.
    df.columns = [normalize_column_name(c) for c in df.columns]
    df = rename_to_canonical_columns(df)
    return df


def to_binary_recommended(value: object) -> Optional[int]:
    """Map recommended field into binary label: 1=yes, 0=no."""
    if pd.isna(value):
        return None
    v = str(value).strip().lower()
    if v in {"yes", "y", "true", "1", "recommended"}:
        return 1
    if v in {"no", "n", "false", "0", "not_recommended"}:
        return 0
    return None


def prepare_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create target label and parse dates if present."""
    if "recommended" not in df.columns:
        raise KeyError("Column 'Recommended' was not found in the dataset.")

    df["target_recommended"] = df["recommended"].apply(to_binary_recommended)
    df = df.dropna(subset=["target_recommended"]).copy()
    df["target_recommended"] = df["target_recommended"].astype(int)

    for col in ["review_date", "date_flown"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def coerce_numeric_columns(df: pd.DataFrame, numeric_columns: Iterable[str]) -> pd.DataFrame:
    """Convert selected columns to numeric with coercion."""
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_numerical_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean numeric fields and output a pre/post summary.

    Two imputation strategies are prepared:
    - Strategy A: global median imputation.
    - Strategy B: group median by airline_name then fallback to global median.
    Strategy B is implemented if airline_name exists, else Strategy A.
    """
    rating_columns = [
        "overall_rating",
        "seat_comfort",
        "cabin_staff_service",
        "food_beverages",
        "ground_service",
        "inflight_entertainment",
        "wifi_connectivity",
        "value_for_money",
    ]
    numeric_cols = [c for c in rating_columns if c in df.columns]
    df = coerce_numeric_columns(df, numeric_cols)

    pre_stats = df[numeric_cols].describe(include="all").T if numeric_cols else pd.DataFrame()
    missing_before = df[numeric_cols].isna().sum() if numeric_cols else pd.Series(dtype=float)

    # Identify non-trivial logical conflicts: high rating but no recommendation and vice versa.
    conflict_count = 0
    if "overall_rating" in df.columns:
        conflict_mask = ((df["overall_rating"] <= 4) & (df["target_recommended"] == 1)) | (
            (df["overall_rating"] >= 8) & (df["target_recommended"] == 0)
        )
        conflict_count = int(conflict_mask.sum())

    strategy_used = "global_median"
    if numeric_cols:
        if "airline_name" in df.columns:
            strategy_used = "airline_group_median_then_global"
            for col in numeric_cols:
                df[col] = df.groupby("airline_name")[col].transform(
                    lambda s: s.fillna(s.median())
                )
                df[col] = df[col].fillna(df[col].median())
        else:
            for col in numeric_cols:
                df[col] = df[col].fillna(df[col].median())

    missing_after = df[numeric_cols].isna().sum() if numeric_cols else pd.Series(dtype=float)
    post_stats = df[numeric_cols].describe(include="all").T if numeric_cols else pd.DataFrame()

    summary_rows = []
    for col in numeric_cols:
        summary_rows.append(
            {
                "column": col,
                "missing_before": int(missing_before[col]),
                "missing_after": int(missing_after[col]),
                "mean_before": float(pre_stats.loc[col, "mean"]),
                "mean_after": float(post_stats.loc[col, "mean"]),
                "std_before": float(pre_stats.loc[col, "std"]),
                "std_after": float(post_stats.loc[col, "std"]),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.attrs["strategy_used"] = strategy_used
    summary.attrs["strategy_alternatives"] = (
        "A) global median, B) airline-group median then global median fallback"
    )
    summary.attrs["logical_conflicts_overall_rating_vs_target"] = conflict_count

    return df, summary


def normalize_text(value: object) -> str:
    """Basic context-aware text preprocessing for airline reviews."""
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    tokens = text.split()
    clean_tokens = [tok for tok in tokens if tok not in TEXT_STOPWORDS and len(tok) > 1]
    return " ".join(clean_tokens)


def prepare_text_data(df: pd.DataFrame) -> pd.DataFrame:
    """Create cleaned review text feature and basic language diagnostics."""
    if "review_text" not in df.columns:
        raise KeyError("Column with review text was not found after canonical mapping.")

    df["clean_review_text"] = df["review_text"].astype(str).apply(normalize_text)
    df["review_length_chars"] = df["review_text"].astype(str).str.len()
    df["review_length_words"] = df["clean_review_text"].str.split().str.len()
    return df


def vader_sentiment_score(text: str) -> float:
    """Lexicon-based sentiment score using VADER."""
    if not NLTK_AVAILABLE:
        return 0.0
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    analyzer = SentimentIntensityAnalyzer()
    return float(analyzer.polarity_scores(text)["compound"])


def secondary_sentiment_score(text: str) -> float:
    """
    Alternative sentiment extraction approach.

    Primary fallback is TextBlob polarity. If unavailable, use a simple
    token-count polarity score to preserve reproducibility.
    """
    if TEXTBLOB_AVAILABLE:
        return float(TextBlob(text).sentiment.polarity)

    positive_lex = {"good", "great", "excellent", "friendly", "helpful", "comfortable", "amazing"}
    negative_lex = {"bad", "poor", "awful", "rude", "delay", "dirty", "terrible", "worst"}
    tokens = set(text.split())
    score = (len(tokens & positive_lex) - len(tokens & negative_lex)) / max(len(tokens), 1)
    return float(score)


def sentiment_to_label(score: float, positive_thr: float = 0.05, negative_thr: float = -0.05) -> str:
    """Convert continuous sentiment score to class label."""
    if score >= positive_thr:
        return "positive"
    if score <= negative_thr:
        return "negative"
    return "neutral"


def add_text_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create two sentiment approaches and conflict indicators."""
    df["sentiment_vader"] = df["clean_review_text"].apply(vader_sentiment_score)
    df["sentiment_alt"] = df["clean_review_text"].apply(secondary_sentiment_score)
    df["sentiment_vader_label"] = df["sentiment_vader"].apply(sentiment_to_label)
    df["sentiment_alt_label"] = df["sentiment_alt"].apply(sentiment_to_label)
    df["sentiment_disagreement"] = (
        df["sentiment_vader_label"] != df["sentiment_alt_label"]
    ).astype(int)
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute standard classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics


def evaluate_trained_model(model: Pipeline, x_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, object]:
    """Run inference and return metrics + diagnostics."""
    y_pred = model.predict(x_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {"metrics": metrics, "classification_report": report, "confusion_matrix": cm}


def tune_and_fit_model(
    pipeline: Pipeline,
    param_grid: Dict[str, List[object]],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    scoring: str = "f1",
) -> GridSearchCV:
    """Grid search with stratified cross-validation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    return search


def create_numerical_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Identify numerical and categorical structured features."""
    numeric_cols = [
        c
        for c in [
            "overall_rating",
            "seat_comfort",
            "cabin_staff_service",
            "food_beverages",
            "ground_service",
            "inflight_entertainment",
            "wifi_connectivity",
            "value_for_money",
            "review_length_words",
        ]
        if c in df.columns
    ]
    categorical_cols = [
        c
        for c in ["airline_name", "verified", "aircraft_type", "traveller_type", "seat_type", "route"]
        if c in df.columns
    ]
    return numeric_cols, categorical_cols


def build_structured_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """ColumnTransformer for structured features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            (
                "to_string",
                FunctionTransformer(_coerce_categories_to_string, validate=False),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def _coerce_categories_to_string(x: pd.DataFrame) -> pd.DataFrame:
    """
    Convert mixed categorical dtypes into pure strings for stable encoding.

    This avoids pandas dtype edge cases (e.g., bool/string extension dtypes)
    that can trigger sklearn imputer casting errors in recent versions.
    """
    if isinstance(x, pd.DataFrame):
        return x.astype("string").fillna("missing").astype(str)
    return pd.DataFrame(x).astype("string").fillna("missing").astype(str)


def run_structured_modeling(df: pd.DataFrame, config: PathConfig) -> pd.DataFrame:
    """Train and evaluate models on structured (numerical + categorical) features."""
    numeric_cols, categorical_cols = create_numerical_feature_sets(df)
    feature_cols = numeric_cols + categorical_cols
    if not feature_cols:
        raise ValueError("No structured features were available for modeling.")

    model_df = df.dropna(subset=feature_cols).copy()
    x = model_df[feature_cols]
    y = model_df["target_recommended"].values
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    preprocessor = build_structured_preprocessor(numeric_cols, categorical_cols)

    logistic_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    logistic_grid = {"clf__C": [0.5, 1.0, 2.0]}

    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_SEED,
                    class_weight="balanced_subsample",
                    n_estimators=300,
                ),
            ),
        ]
    )
    rf_grid = {"clf__max_depth": [10, 20, None], "clf__min_samples_leaf": [1, 3]}

    logistic_search = tune_and_fit_model(logistic_pipeline, logistic_grid, x_train, y_train)
    rf_search = tune_and_fit_model(rf_pipeline, rf_grid, x_train, y_train)

    results = []
    for model_name, search in [("structured_logistic", logistic_search), ("structured_random_forest", rf_search)]:
        eval_pack = evaluate_trained_model(search.best_estimator_, x_test, y_test)
        row = {"model": model_name, **eval_pack["metrics"], "best_params": json.dumps(search.best_params_)}
        results.append(row)

    # Robustness stress test: temporal split if review_date exists and enough values.
    robustness_row = {"model": "structured_temporal_robustness", "accuracy": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan, "roc_auc": np.nan, "best_params": "{}"}
    if "review_date" in model_df.columns and model_df["review_date"].notna().sum() > 100:
        temp_df = model_df.dropna(subset=["review_date"]).sort_values("review_date")
        split_point = int(len(temp_df) * 0.8)
        train_temporal = temp_df.iloc[:split_point]
        test_temporal = temp_df.iloc[split_point:]
        if len(test_temporal) > 0 and train_temporal["target_recommended"].nunique() == 2:
            best_structured = logistic_search if logistic_search.best_score_ >= rf_search.best_score_ else rf_search
            robust_model = clone(best_structured.best_estimator_)
            robust_model.fit(train_temporal[feature_cols], train_temporal["target_recommended"])
            robust_eval = evaluate_trained_model(
                robust_model,
                test_temporal[feature_cols],
                test_temporal["target_recommended"].values,
            )["metrics"]
            robustness_row.update(robust_eval)
    results.append(robustness_row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(config.tables_dir / "structured_model_results.csv", index=False)
    return results_df


def run_text_modeling(df: pd.DataFrame, config: PathConfig) -> pd.DataFrame:
    """Train and evaluate models using text-derived features."""
    model_df = df[df["clean_review_text"].str.len() > 0].copy()
    x = model_df["clean_review_text"]
    y = model_df["target_recommended"].values
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    logistic_grid = {"clf__C": [0.5, 1.0, 2.0], "tfidf__max_df": [0.9, 1.0]}

    rf_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=10000)),
            ("svd", TruncatedSVD(n_components=20, random_state=RANDOM_SEED)),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_SEED,
                    class_weight="balanced_subsample",
                    n_estimators=400,
                ),
            ),
        ]
    )
    rf_grid = {"svd__n_components": [5, 10, 20], "clf__max_depth": [10, None]}

    logistic_search = tune_and_fit_model(logistic_pipeline, logistic_grid, x_train, y_train)
    rf_search = tune_and_fit_model(rf_pipeline, rf_grid, x_train, y_train)

    results = []
    for model_name, search in [("text_logistic", logistic_search), ("text_random_forest", rf_search)]:
        eval_pack = evaluate_trained_model(search.best_estimator_, x_test, y_test)
        row = {"model": model_name, **eval_pack["metrics"], "best_params": json.dumps(search.best_params_)}
        results.append(row)

    # Failure analysis: high-confidence wrong predictions for best text model.
    best_text_search = logistic_search if logistic_search.best_score_ >= rf_search.best_score_ else rf_search
    best_model = best_text_search.best_estimator_
    pred = best_model.predict(x_test)
    if hasattr(best_model, "predict_proba"):
        confidence = np.abs(best_model.predict_proba(x_test)[:, 1] - 0.5)
    else:
        confidence = np.full_like(pred, fill_value=0.5, dtype=float)

    failures = pd.DataFrame(
        {
            "review_text": x_test.values,
            "actual": y_test,
            "predicted": pred,
            "confidence": confidence,
        }
    )
    failures = failures[failures["actual"] != failures["predicted"]].sort_values("confidence", ascending=False)
    failures.head(20).to_csv(config.tables_dir / "text_failure_analysis_top20.csv", index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(config.tables_dir / "text_model_results.csv", index=False)
    return results_df


def run_combined_modeling(df: pd.DataFrame, config: PathConfig) -> pd.DataFrame:
    """
    Combined feature modelling.

    Proposed integration strategies:
    1) Early fusion (implemented): concatenate structured + TF-IDF features in one model.
    2) Late fusion (not implemented): blend probability outputs from structured and text models.
    """
    numeric_cols, categorical_cols = create_numerical_feature_sets(df)
    structured_cols = numeric_cols + categorical_cols
    required_cols = structured_cols + ["clean_review_text"]
    model_df = df.dropna(subset=required_cols).copy()
    x = model_df[required_cols]
    y = model_df["target_recommended"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    structured_preprocessor = build_structured_preprocessor(numeric_cols, categorical_cols)
    combined_preprocessor = ColumnTransformer(
        transformers=[
            ("structured", structured_preprocessor, structured_cols),
            ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=10000), "clean_review_text"),
        ],
        remainder="drop",
    )

    combined_pipeline = Pipeline(
        steps=[
            ("preprocess", combined_preprocessor),
            ("clf", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    combined_grid = {"clf__C": [0.5, 1.0, 2.0]}
    combined_search = tune_and_fit_model(combined_pipeline, combined_grid, x_train, y_train)

    eval_pack = evaluate_trained_model(combined_search.best_estimator_, x_test, y_test)
    results_df = pd.DataFrame(
        [
            {
                "model": "combined_logistic_early_fusion",
                **eval_pack["metrics"],
                "best_params": json.dumps(combined_search.best_params_),
                "implemented_strategy": "early_fusion",
                "alternative_strategy": "late_fusion_probability_blending",
            }
        ]
    )
    results_df.to_csv(config.tables_dir / "combined_model_results.csv", index=False)

    # Feature dominance for interpretation.
    try:
        feature_names = combined_search.best_estimator_.named_steps["preprocess"].get_feature_names_out()
        coef = combined_search.best_estimator_.named_steps["clf"].coef_[0]
        feat_importance = pd.DataFrame({"feature": feature_names, "coefficient": coef})
        feat_importance["abs_coef"] = feat_importance["coefficient"].abs()
        feat_importance = feat_importance.sort_values("abs_coef", ascending=False)
        feat_importance.head(40).to_csv(config.tables_dir / "combined_top_features.csv", index=False)
    except Exception:
        pass

    # Failure analysis where combined model behaves unexpectedly.
    pred = combined_search.best_estimator_.predict(x_test)
    prob = combined_search.best_estimator_.predict_proba(x_test)[:, 1]
    failure_df = x_test.copy()
    failure_df["actual"] = y_test
    failure_df["predicted"] = pred
    failure_df["confidence"] = np.abs(prob - 0.5)
    failure_df = failure_df[failure_df["actual"] != failure_df["predicted"]].sort_values(
        "confidence", ascending=False
    )
    failure_df.head(20).to_csv(config.tables_dir / "combined_failure_analysis_top20.csv", index=False)
    return results_df


def save_descriptive_tables(df: pd.DataFrame, config: PathConfig) -> None:
    """Export descriptive stats and cross-tab patterns for report writing."""
    numeric_cols, categorical_cols = create_numerical_feature_sets(df)
    if numeric_cols:
        desc = df[numeric_cols].describe().T
        desc.to_csv(config.tables_dir / "descriptive_numeric_statistics.csv")

    if "airline_name" in categorical_cols:
        airline_table = (
            df.groupby("airline_name")
            .agg(
                reviews=("target_recommended", "size"),
                recommend_rate=("target_recommended", "mean"),
                avg_overall_rating=("overall_rating", "mean") if "overall_rating" in df.columns else ("target_recommended", "mean"),
            )
            .sort_values("reviews", ascending=False)
        )
        airline_table.to_csv(config.tables_dir / "airline_level_summary.csv")

    contradiction = df.copy()
    contradiction["text_positive_vader"] = (contradiction["sentiment_vader"] > 0.05).astype(int)
    contradiction["recommend_yes"] = contradiction["target_recommended"]
    contradiction["text_rating_contradiction"] = (
        (contradiction["text_positive_vader"] == 1) & (contradiction["recommend_yes"] == 0)
    ).astype(int)
    contradiction_summary = contradiction["text_rating_contradiction"].value_counts(dropna=False).rename_axis("label").reset_index(name="count")
    contradiction_summary.to_csv(config.tables_dir / "text_recommendation_contradiction_counts.csv", index=False)

    # Export at least 10 ambiguous reviews for critical discussion.
    ambiguous = contradiction[
        (contradiction["sentiment_vader_label"] != contradiction["sentiment_alt_label"])
        | (
            (contradiction["sentiment_vader"] > 0.05)
            & (contradiction["target_recommended"] == 0)
        )
        | (
            (contradiction["sentiment_vader"] < -0.05)
            & (contradiction["target_recommended"] == 1)
        )
    ][
        ["review_text", "sentiment_vader", "sentiment_alt", "sentiment_vader_label", "sentiment_alt_label", "target_recommended"]
    ]
    ambiguous.head(20).to_csv(config.tables_dir / "ambiguous_or_misclassified_reviews.csv", index=False)


def save_visualizations(df: pd.DataFrame, config: PathConfig) -> None:
    """Create required visualizations (numeric and text focused)."""
    fig_dir = config.figures_dir

    # --- Numerical/structured visualizations ---
    if {"overall_rating", "target_recommended"}.issubset(df.columns):
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="target_recommended", y="overall_rating")
        plt.title("Overall Rating by Recommendation")
        plt.xlabel("Recommended (0=No, 1=Yes)")
        plt.tight_layout()
        plt.savefig(fig_dir / "num_01_overall_rating_vs_recommendation.png", dpi=180)
        plt.close()

    numeric_cols, _ = create_numerical_feature_sets(df)
    if len(numeric_cols) >= 2:
        corr_df = df[numeric_cols + ["target_recommended"]].corr(numeric_only=True)
        plt.figure(figsize=(9, 7))
        sns.heatmap(corr_df, annot=False, cmap="coolwarm", center=0)
        plt.title("Correlation Heatmap of Numerical Features")
        plt.tight_layout()
        plt.savefig(fig_dir / "num_02_correlation_heatmap.png", dpi=180)
        plt.close()

    if {"airline_name", "target_recommended", "overall_rating"}.issubset(df.columns):
        summary = (
            df.groupby("airline_name")
            .agg(recommend_rate=("target_recommended", "mean"), avg_rating=("overall_rating", "mean"), n=("target_recommended", "size"))
            .query("n >= 30")
        )
        if not summary.empty:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=summary, x="avg_rating", y="recommend_rate", size="n", legend=False)
            plt.title("Airline-Level Recommendation vs Average Rating")
            plt.tight_layout()
            plt.savefig(fig_dir / "num_03_airline_comparative_scatter.png", dpi=180)
            plt.close()

    if {"traveller_type", "target_recommended"}.issubset(df.columns):
        traveller = (
            df.groupby("traveller_type")["target_recommended"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        plt.figure(figsize=(9, 5))
        sns.barplot(data=traveller, x="traveller_type", y="target_recommended")
        plt.xticks(rotation=30, ha="right")
        plt.title("Recommendation Rate by Traveller Type")
        plt.ylabel("Recommendation Rate")
        plt.tight_layout()
        plt.savefig(fig_dir / "num_04_traveller_type_comparison.png", dpi=180)
        plt.close()

    # Custom management-oriented chart.
    service_cols = [c for c in ["seat_comfort", "cabin_staff_service", "food_beverages", "ground_service", "inflight_entertainment", "wifi_connectivity", "value_for_money"] if c in df.columns]
    if service_cols:
        pos = df[df["target_recommended"] == 1][service_cols].mean()
        neg = df[df["target_recommended"] == 0][service_cols].mean()
        gap = (pos - neg).sort_values()
        plt.figure(figsize=(10, 5))
        plt.barh(gap.index, gap.values, color=np.where(gap.values >= 0, "#2E8B57", "#B22222"))
        plt.title("Management View: Service Score Gaps (Recommended - Not Recommended)")
        plt.xlabel("Average Score Difference")
        plt.tight_layout()
        plt.savefig(fig_dir / "num_05_management_gap_chart.png", dpi=180)
        plt.close()

    # --- Text visualizations ---
    plt.figure(figsize=(8, 5))
    sns.histplot(df["sentiment_vader"], bins=30, kde=True)
    plt.title("Text Sentiment Distribution (VADER)")
    plt.tight_layout()
    plt.savefig(fig_dir / "text_01_vader_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df.sample(min(len(df), 4000), random_state=RANDOM_SEED), x="sentiment_vader", y="sentiment_alt", hue="target_recommended", alpha=0.6)
    plt.title("Sentiment Comparison: Approach A vs Approach B")
    plt.tight_layout()
    plt.savefig(fig_dir / "text_02_sentiment_comparison_scatter.png", dpi=180)
    plt.close()

    contradiction = pd.DataFrame(
        {
            "Positive text / Not recommended": int(((df["sentiment_vader"] > 0.05) & (df["target_recommended"] == 0)).sum()),
            "Negative text / Recommended": int(((df["sentiment_vader"] < -0.05) & (df["target_recommended"] == 1)).sum()),
            "Model sentiment disagreement": int((df["sentiment_vader_label"] != df["sentiment_alt_label"]).sum()),
        },
        index=[0],
    ).T.reset_index()
    contradiction.columns = ["type", "count"]
    plt.figure(figsize=(9, 5))
    sns.barplot(data=contradiction, x="type", y="count")
    plt.title("Contradictions Between Text Sentiment and Recommendation")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "text_03_contradiction_bars.png", dpi=180)
    plt.close()

    # Top bigrams for airline-service language patterns.
    vectorizer = CountVectorizerSafe(ngram_range=(2, 2), min_df=5, max_features=25)
    bigram_df = vectorizer.fit_transform_to_dataframe(df["clean_review_text"])
    if not bigram_df.empty:
        plt.figure(figsize=(10, 7))
        sns.barplot(data=bigram_df, x="count", y="term")
        plt.title("Top Recurring Service Bigrams in Reviews")
        plt.tight_layout()
        plt.savefig(fig_dir / "text_04_top_bigrams.png", dpi=180)
        plt.close()
        bigram_df.to_csv(config.tables_dir / "text_top_bigrams.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.violinplot(data=df, x="target_recommended", y="review_length_words")
    plt.title("Review Length Distribution by Recommendation")
    plt.xlabel("Recommended (0=No, 1=Yes)")
    plt.tight_layout()
    plt.savefig(fig_dir / "text_05_review_length_violin.png", dpi=180)
    plt.close()


class CountVectorizerSafe:
    """Lightweight wrapper for robust n-gram extraction without failing on edge cases."""

    def __init__(self, ngram_range: Tuple[int, int] = (1, 1), min_df: int = 2, max_features: int = 25):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            use_idf=False,
            norm=None,
        )

    def fit_transform_to_dataframe(self, texts: pd.Series) -> pd.DataFrame:
        if texts.empty:
            return pd.DataFrame(columns=["term", "count"])
        try:
            matrix = self.vectorizer.fit_transform(texts)
            terms = self.vectorizer.get_feature_names_out()
            counts = np.asarray(matrix.sum(axis=0)).ravel()
            out = pd.DataFrame({"term": terms, "count": counts}).sort_values("count", ascending=False)
            return out
        except ValueError:
            return pd.DataFrame(columns=["term", "count"])


def build_master_results_table(
    structured_results: pd.DataFrame,
    text_results: pd.DataFrame,
    combined_results: pd.DataFrame,
    config: PathConfig,
) -> pd.DataFrame:
    """Merge result tables for report-ready comparison."""
    all_results = pd.concat([structured_results, text_results, combined_results], ignore_index=True, sort=False)
    metric_cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"] if c in all_results.columns]
    all_results[metric_cols] = all_results[metric_cols].round(4)
    all_results.to_csv(config.tables_dir / "model_comparison_master.csv", index=False)
    return all_results


def persist_run_metadata(df: pd.DataFrame, numeric_summary: pd.DataFrame, config: PathConfig) -> None:
    """Save assignment-relevant metadata and cleaning decisions."""
    metadata = {
        "rows_after_target_filtering": int(len(df)),
        "columns_available": sorted(df.columns.tolist()),
        "cleaning_strategy_used": numeric_summary.attrs.get("strategy_used"),
        "cleaning_alternatives_considered": numeric_summary.attrs.get("strategy_alternatives"),
        "logical_conflicts_overall_rating_vs_target": numeric_summary.attrs.get(
            "logical_conflicts_overall_rating_vs_target"
        ),
        "sentiment_approach_a": "VADER lexicon" if NLTK_AVAILABLE else "VADER unavailable; neutral fallback",
        "sentiment_approach_b": "TextBlob polarity" if TEXTBLOB_AVAILABLE else "Token polarity fallback",
        "seed": RANDOM_SEED,
    }
    with open(config.tables_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def run_pipeline(input_csv: Path, output_dir: Path) -> None:
    """Main orchestrator."""
    config = PathConfig(input_csv=input_csv, output_dir=output_dir)
    safe_mkdirs(config)

    df = load_dataset(config.input_csv)
    df = prepare_target(df)
    df, numeric_summary = clean_numerical_data(df)
    numeric_summary.to_csv(config.tables_dir / "numeric_cleaning_pre_post_summary.csv", index=False)

    df = prepare_text_data(df)
    df = add_text_sentiment_features(df)

    save_descriptive_tables(df, config)
    save_visualizations(df, config)

    structured_results = run_structured_modeling(df, config)
    text_results = run_text_modeling(df, config)
    combined_results = run_combined_modeling(df, config)
    build_master_results_table(structured_results, text_results, combined_results, config)

    # Persist processed dataset to support reproducibility and report appendix.
    df.to_csv(config.tables_dir / "processed_dataset_snapshot.csv", index=False)
    persist_run_metadata(df, numeric_summary, config)

    print(f"Pipeline complete. Outputs saved in: {config.output_dir}")


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="Airline recommendation analytics pipeline")
    parser.add_argument(
        "--input_csv",
        required=True,
        type=Path,
        help="Path to the airline reviews CSV dataset",
    )
    parser.add_argument(
        "--output_dir",
        default=Path("outputs"),
        type=Path,
        help="Directory for generated tables, figures, and metadata",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(input_csv=args.input_csv, output_dir=args.output_dir)
