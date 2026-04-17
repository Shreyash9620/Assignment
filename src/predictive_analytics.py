"""
Predictive Analytics – Numerical Features (Section 4.a)
=======================================================
Trains Random Forest and Gradient Boosting classifiers with
hyperparameter tuning, evaluates performance, and conducts
robustness / stress tests (temporal split, airline-group split).

Algorithm Selection Rationale
-----------------------------
1. **Random Forest (RF)**: Ensemble of decorrelated decision trees.
   Strong baseline for tabular data; handles mixed feature types
   natively, provides feature-importance estimates, and is resilient
   to overfitting when n_estimators is adequate (Breiman, 2001).
   Limitation: limited interpretability compared to a single tree;
   can struggle with highly imbalanced classes without weighting.

2. **Gradient Boosting (GB)**: Sequential boosting of weak learners
   that minimises the loss gradient (Friedman, 2001). Typically
   achieves higher accuracy than RF on structured data and offers
   learning-rate control for regularisation.
   Limitation: more sensitive to hyperparameters; slower to train;
   prone to overfitting on small datasets if not tuned.
"""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

from src.config import (
    CV_FOLDS,
    HYPERPARAMETER_GRIDS,
    NUMERICAL_RATING_COLS,
    RANDOM_SEED,
    RECOMMEND_COLOURS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.utils import get_logger, print_section_header, save_figure, save_table

logger = get_logger(__name__)


# ── Feature Matrix Construction ──────────────────────────────────

def prepare_numerical_features(
    df: pd.DataFrame,
    extra_cols: list = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target vector y from the cleaned
    numerical rating columns.  Rows with any remaining NaN in X or y
    are dropped.
    """
    feature_cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    if extra_cols:
        feature_cols += [c for c in extra_cols if c in df.columns]

    df_model = df[feature_cols + [TARGET_COLUMN]].dropna()
    X = df_model[feature_cols]
    y = df_model[TARGET_COLUMN].astype(int)
    logger.info("Numerical feature matrix: %s, target dist: %s",
                X.shape, dict(y.value_counts()))
    return X, y


# ── Model Training with Hyperparameter Tuning ───────────────────

def _tune_and_train(
    model,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
) -> object:
    """
    Run GridSearchCV with stratified K-fold, refit on entire training
    set, and log the best parameters.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    logger.info("[%s] Best params: %s  |  Best CV F1: %.4f",
                model_name, search.best_params_, search.best_score_)
    return search.best_estimator_


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, object]:
    """Train both Random Forest and Gradient Boosting with tuning."""
    print_section_header("Model Training – Numerical Features")

    models = {}

    rf = RandomForestClassifier(random_state=RANDOM_SEED, class_weight="balanced")
    models["RandomForest"] = _tune_and_train(
        rf, HYPERPARAMETER_GRIDS["RandomForest"], X_train, y_train, "RandomForest"
    )

    gb = GradientBoostingClassifier(random_state=RANDOM_SEED)
    models["GradientBoosting"] = _tune_and_train(
        gb, HYPERPARAMETER_GRIDS["GradientBoosting"], X_train, y_train, "GradientBoosting"
    )

    return models


# ── Evaluation ───────────────────────────────────────────────────

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    label_suffix: str = "",
) -> Dict[str, float]:
    """Compute and log classification metrics for a single model."""
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    suffix = f" ({label_suffix})" if label_suffix else ""
    logger.info("[%s%s] Accuracy=%.4f  F1=%.4f  AUC=%.4f",
                model_name, suffix, metrics["accuracy"], metrics["f1"], metrics["roc_auc"])
    print(f"\n{model_name}{suffix} Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Rec.", "Recommended"]))
    return metrics


def plot_confusion_matrices(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    suffix: str = "",
) -> None:
    """Side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Not Rec.", "Rec."],
                    yticklabels=["Not Rec.", "Rec."])
        ax.set_title(f"{name}", fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices" + (f" – {suffix}" if suffix else ""), fontsize=13)
    tag = suffix.replace(" ", "_").lower() if suffix else "standard"
    save_figure(fig, f"confusion_matrices_{tag}", subdir="predictive")


def plot_roc_curves(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    suffix: str = "",
) -> None:
    """Overlay ROC curves for both models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves" + (f" – {suffix}" if suffix else ""), fontsize=13)
    ax.legend()
    tag = suffix.replace(" ", "_").lower() if suffix else "standard"
    save_figure(fig, f"roc_curves_{tag}", subdir="predictive")


def plot_feature_importance(
    models: Dict[str, object],
    feature_names: list,
) -> None:
    """Bar chart of feature importances for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (name, model) in zip(axes, models.items()):
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1]
        ax.barh(
            [feature_names[i] for i in idx],
            importances[idx],
            color=sns.color_palette("viridis", len(feature_names)),
        )
        ax.set_title(f"{name} – Feature Importance", fontsize=12)
        ax.invert_yaxis()
    save_figure(fig, "feature_importance_numerical", subdir="predictive")
    logger.info("Saved feature importance plots")


# ── Robustness / Stress Test ─────────────────────────────────────

def temporal_stress_test(
    df: pd.DataFrame,
    models: Dict[str, object],
    feature_cols: list,
) -> pd.DataFrame:
    """
    Train on earlier reviews, test on later reviews.
    Splits by median Review Date to assess temporal generalisability.
    """
    print_section_header("Temporal Stress Test")

    if "Review Date" not in df.columns:
        logger.warning("Review Date missing; skipping temporal test.")
        return pd.DataFrame()

    df_temp = df.dropna(subset=["Review Date"] + feature_cols + [TARGET_COLUMN]).copy()
    median_date = df_temp["Review Date"].median()
    train_mask = df_temp["Review Date"] <= median_date
    test_mask = ~train_mask

    X_early = df_temp.loc[train_mask, feature_cols]
    y_early = df_temp.loc[train_mask, TARGET_COLUMN].astype(int)
    X_late = df_temp.loc[test_mask, feature_cols]
    y_late = df_temp.loc[test_mask, TARGET_COLUMN].astype(int)

    logger.info("Temporal split: train=%d (≤%s), test=%d (>%s)",
                len(X_early), median_date.date(), len(X_late), median_date.date())

    results = []
    retrained_models = {}
    for name, model in models.items():
        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_early, y_early)
        retrained_models[name] = model_clone
        m = evaluate_model(model_clone, X_late, y_late, name, label_suffix="temporal")
        m["model"] = name
        m["test_type"] = "temporal"
        results.append(m)

    plot_confusion_matrices(retrained_models, X_late, y_late, suffix="Temporal Split")
    return pd.DataFrame(results)


def airline_group_stress_test(
    df: pd.DataFrame,
    models: Dict[str, object],
    feature_cols: list,
) -> pd.DataFrame:
    """
    Train on top-5 airlines, test on remaining airlines.
    Assesses cross-airline generalisability.
    """
    print_section_header("Airline-Group Stress Test")

    if "Airline Name" not in df.columns:
        logger.warning("Airline Name missing; skipping airline-group test.")
        return pd.DataFrame()

    df_temp = df.dropna(subset=feature_cols + [TARGET_COLUMN]).copy()
    top5 = df_temp["Airline Name"].value_counts().head(5).index.tolist()
    train_mask = df_temp["Airline Name"].isin(top5)

    X_train_a = df_temp.loc[train_mask, feature_cols]
    y_train_a = df_temp.loc[train_mask, TARGET_COLUMN].astype(int)
    X_test_a = df_temp.loc[~train_mask, feature_cols]
    y_test_a = df_temp.loc[~train_mask, TARGET_COLUMN].astype(int)

    logger.info("Airline split: train=%d (top-5), test=%d (others)",
                len(X_train_a), len(X_test_a))

    results = []
    retrained_models = {}
    for name, model in models.items():
        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_train_a, y_train_a)
        retrained_models[name] = model_clone
        m = evaluate_model(model_clone, X_test_a, y_test_a, name, label_suffix="airline-group")
        m["model"] = name
        m["test_type"] = "airline_group"
        results.append(m)

    plot_confusion_matrices(retrained_models, X_test_a, y_test_a, suffix="Airline Group Split")
    return pd.DataFrame(results)


# ── Orchestrator ─────────────────────────────────────────────────

def run_predictive_numerical(df: pd.DataFrame) -> Dict:
    """
    Execute the full predictive analytics pipeline for numerical features.

    Returns
    -------
    dict with keys: 'models', 'standard_metrics', 'temporal_metrics',
                    'airline_metrics', 'feature_names'
    """
    X, y = prepare_numerical_features(df)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    models = train_models(X_train, y_train)

    standard_metrics = {}
    for name, model in models.items():
        standard_metrics[name] = evaluate_model(model, X_test, y_test, name)

    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    plot_feature_importance(models, feature_names)

    save_table(pd.DataFrame(standard_metrics).T, "standard_metrics_numerical")

    temporal_results = temporal_stress_test(df, models, feature_names)
    airline_results = airline_group_stress_test(df, models, feature_names)

    return {
        "models": models,
        "standard_metrics": standard_metrics,
        "temporal_metrics": temporal_results,
        "airline_metrics": airline_results,
        "feature_names": feature_names,
    }
