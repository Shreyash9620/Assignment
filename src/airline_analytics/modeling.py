"""Model training and evaluation for numeric, text, and combined feature sets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ModelResult:
    """Standardized model result bundle."""

    model_name: str
    feature_set: str
    metrics: Dict[str, float]
    best_params: Dict[str, object]
    estimator: object


def evaluate_binary(y_true: pd.Series, y_pred: np.ndarray, y_proba: Optional[np.ndarray]) -> Dict[str, float]:
    """Compute core binary classification metrics."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out


def split_xy(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create stratified train/test split from selected features."""
    work = df.dropna(subset=[target_col]).copy()
    y = work[target_col].astype(int)
    x = work[feature_cols].copy()
    return train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=random_state
    )


def train_numeric_models(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    test_size: float,
    random_state: int,
    logistic_c_values: List[float],
    rf_estimators: List[int],
    rf_depths: List[Optional[int]],
    cv_folds: int,
) -> List[ModelResult]:
    """Train logistic regression and random forest on structured features."""
    feature_cols = numeric_cols + categorical_cols
    x_train, x_test, y_train, y_test = split_xy(
        df, feature_cols=feature_cols, target_col=target_col, test_size=test_size, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    results: List[ModelResult] = []

    # Logistic regression
    pipeline_lr = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )
    grid_lr = GridSearchCV(
        pipeline_lr,
        param_grid={"clf__C": logistic_c_values},
        cv=cv_folds,
        scoring="f1",
        n_jobs=-1,
    )
    grid_lr.fit(x_train, y_train)
    pred_lr = grid_lr.predict(x_test)
    proba_lr = grid_lr.predict_proba(x_test)[:, 1]
    results.append(
        ModelResult(
            model_name="logistic_regression",
            feature_set="numeric",
            metrics=evaluate_binary(y_test, pred_lr, proba_lr),
            best_params=grid_lr.best_params_,
            estimator=grid_lr.best_estimator_,
        )
    )

    # Random forest
    pipeline_rf = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(random_state=random_state, n_jobs=-1)),
        ]
    )
    grid_rf = GridSearchCV(
        pipeline_rf,
        param_grid={
            "clf__n_estimators": rf_estimators,
            "clf__max_depth": rf_depths,
        },
        cv=cv_folds,
        scoring="f1",
        n_jobs=-1,
    )
    grid_rf.fit(x_train, y_train)
    pred_rf = grid_rf.predict(x_test)
    proba_rf = grid_rf.predict_proba(x_test)[:, 1]
    results.append(
        ModelResult(
            model_name="random_forest",
            feature_set="numeric",
            metrics=evaluate_binary(y_test, pred_rf, proba_rf),
            best_params=grid_rf.best_params_,
            estimator=grid_rf.best_estimator_,
        )
    )

    return results


def train_text_models(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
    test_size: float,
    random_state: int,
    min_df: int,
    max_text_features: int,
    svd_components: int,
    logistic_c_values: List[float],
    rf_estimators: List[int],
    rf_depths: List[Optional[int]],
    cv_folds: int,
) -> List[ModelResult]:
    """Train logistic regression and random forest on text features."""
    work = df.dropna(subset=[target_col]).copy()
    x = work[text_col].fillna("").astype(str)
    y = work[target_col].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit a lightweight vocabulary probe to bound SVD dimensions safely.
    probe_vectorizer = TfidfVectorizer(
        min_df=min_df,
        max_features=max_text_features,
        ngram_range=(1, 2),
    )
    try:
        probe_vectorizer.fit(x_train)
        vocab_size = len(probe_vectorizer.vocabulary_)
    except ValueError:
        # Fallback for tiny corpora where min_df removes all tokens.
        vocab_size = 1

    results: List[ModelResult] = []

    # Logistic regression with TF-IDF
    pipeline_lr = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    min_df=min_df,
                    max_features=max_text_features,
                    ngram_range=(1, 2),
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )
    grid_lr = GridSearchCV(
        pipeline_lr,
        param_grid={"clf__C": logistic_c_values},
        cv=cv_folds,
        scoring="f1",
        n_jobs=-1,
    )
    grid_lr.fit(x_train, y_train)
    pred_lr = grid_lr.predict(x_test)
    proba_lr = grid_lr.predict_proba(x_test)[:, 1]
    results.append(
        ModelResult(
            model_name="logistic_regression",
            feature_set="text",
            metrics=evaluate_binary(y_test, pred_lr, proba_lr),
            best_params=grid_lr.best_params_,
            estimator=grid_lr.best_estimator_,
        )
    )

    # Random forest on reduced TF-IDF embedding
    safe_components = max(1, min(svd_components, max(1, vocab_size - 1)))
    pipeline_rf = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    min_df=min_df,
                    max_features=max_text_features,
                    ngram_range=(1, 2),
                ),
            ),
            ("svd", TruncatedSVD(n_components=safe_components, random_state=random_state)),
            ("clf", RandomForestClassifier(random_state=random_state, n_jobs=-1)),
        ]
    )
    grid_rf = GridSearchCV(
        pipeline_rf,
        param_grid={
            "clf__n_estimators": rf_estimators,
            "clf__max_depth": rf_depths,
        },
        cv=max(2, cv_folds),
        scoring="f1",
        n_jobs=-1,
    )
    grid_rf.fit(x_train, y_train)
    pred_rf = grid_rf.predict(x_test)
    proba_rf = grid_rf.predict_proba(x_test)[:, 1]
    results.append(
        ModelResult(
            model_name="random_forest",
            feature_set="text",
            metrics=evaluate_binary(y_test, pred_rf, proba_rf),
            best_params=grid_rf.best_params_,
            estimator=grid_rf.best_estimator_,
        )
    )
    return results


def train_combined_model(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    text_col: str,
    target_col: str,
    test_size: float,
    random_state: int,
    min_df: int,
    max_text_features: int,
) -> ModelResult:
    """Train an early-fusion logistic model combining numeric and text features."""
    work = df.dropna(subset=[target_col]).copy()
    feature_cols = numeric_cols + categorical_cols + [text_col]
    x = work[feature_cols].copy()
    y = work[target_col].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
            (
                "text",
                TfidfVectorizer(
                    min_df=min_df,
                    max_features=max_text_features,
                    ngram_range=(1, 2),
                ),
                text_col,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)
    proba = pipeline.predict_proba(x_test)[:, 1]

    return ModelResult(
        model_name="logistic_regression",
        feature_set="combined_early_fusion",
        metrics=evaluate_binary(y_test, preds, proba),
        best_params={},
        estimator=pipeline,
    )


def temporal_robustness_test(
    df: pd.DataFrame,
    date_col: str,
    feature_cols: List[str],
    target_col: str,
    estimator: object,
    train_fraction: float,
) -> Optional[Dict[str, float]]:
    """Train on older data and evaluate on newer data to test drift robustness."""
    if date_col not in df.columns:
        return None

    work = df.dropna(subset=[date_col, target_col]).copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if len(work) < 50:
        return None

    split_idx = int(len(work) * train_fraction)
    if split_idx <= 0 or split_idx >= len(work):
        return None

    train_df = work.iloc[:split_idx]
    test_df = work.iloc[split_idx:]
    if train_df[target_col].nunique() < 2 or test_df[target_col].nunique() < 2:
        return None

    x_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int)
    x_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(int)

    estimator.fit(x_train, y_train)
    pred = estimator.predict(x_test)
    proba = estimator.predict_proba(x_test)[:, 1] if hasattr(estimator, "predict_proba") else None
    return evaluate_binary(y_test, pred, proba)


def results_to_dataframe(results: List[ModelResult]) -> pd.DataFrame:
    """Flatten model results into a single comparison table."""
    rows = []
    for result in results:
        row = {"model": result.model_name, "feature_set": result.feature_set}
        row.update(result.metrics)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
