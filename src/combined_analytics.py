"""
Combined Predictive Analytics – Numerical + Text Features (Section 4.c)
=======================================================================
Implements two feature-integration strategies, evaluates the impact on
predictive performance, identifies dominant features, and performs
failure analysis.

Integration Strategies
----------------------
1. **Early Fusion (Concatenation)**: Horizontal stack of scaled numerical
   features and TF-IDF text features into a single feature matrix.
   Rationale: simple and preserves all information; the model learns
   cross-domain interactions implicitly.

2. **Augmented Numerical (Sentiment-as-Feature)**: Append text-derived
   summary statistics (polarity, subjectivity, word count, sentiment
   label encoded) to the numerical features.  This is a lightweight
   alternative that avoids the high dimensionality of TF-IDF.

Strategy 1 (Early Fusion) is implemented as primary because it retains
the richest textual signal.  Strategy 2 is evaluated for comparison.
"""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import hstack, issparse
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    NUMERICAL_RATING_COLS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.utils import get_logger, print_section_header, save_figure, save_table

logger = get_logger(__name__)


# ── Strategy 1: Early Fusion ────────────────────────────────────

def _build_early_fusion_features(
    df: pd.DataFrame,
    X_tfidf,
) -> Tuple:
    """
    Concatenate scaled numerical features with TF-IDF text features.

    Returns (X_combined, y, num_feature_names, n_num_features)
    """
    num_cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    df_model = df[num_cols + [TARGET_COLUMN]].dropna()
    valid_idx = df_model.index

    X_num = df_model[num_cols].values
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num)

    X_text = X_tfidf[valid_idx] if hasattr(valid_idx, '__len__') else X_tfidf

    if issparse(X_text):
        from scipy.sparse import csr_matrix
        X_num_sparse = csr_matrix(X_num_scaled)
        X_combined = hstack([X_num_sparse, X_text])
    else:
        X_combined = np.hstack([X_num_scaled, X_text])

    y = df_model[TARGET_COLUMN].astype(int)

    return X_combined, y, num_cols, len(num_cols)


# ── Strategy 2: Augmented Numerical ─────────────────────────────

def _build_augmented_features(df: pd.DataFrame) -> Tuple:
    """
    Append text-derived summary features to numerical ratings.

    Text-derived features: tb_polarity, vader_compound,
    review_word_count, review_char_count, sentiment_encoded.
    """
    num_cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    text_derived = []
    for col in ["tb_polarity", "vader_compound", "review_word_count", "review_char_count"]:
        if col in df.columns:
            text_derived.append(col)

    if "tb_sentiment" in df.columns:
        df = df.copy()
        df["sentiment_encoded"] = df["tb_sentiment"].map(
            {"negative": 0, "neutral": 1, "positive": 2}
        ).fillna(1)
        text_derived.append("sentiment_encoded")

    all_cols = num_cols + text_derived
    df_model = df[all_cols + [TARGET_COLUMN]].dropna()
    X = df_model[all_cols]
    y = df_model[TARGET_COLUMN].astype(int)

    return X, y, all_cols


# ── Training and Evaluation ─────────────────────────────────────

def _train_and_evaluate(
    X_train, y_train, X_test, y_test, strategy_name: str,
) -> Dict:
    """Train both models on combined features and return metrics."""

    models = {}
    metrics = {}

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        random_state=RANDOM_SEED, class_weight="balanced", n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["RF"] = rf

    gb = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5,
        random_state=RANDOM_SEED,
    )
    gb.fit(X_train, y_train)
    models["GB"] = gb

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        m = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        metrics[f"{name}_{strategy_name}"] = m
        logger.info("[%s – %s] Acc=%.4f  F1=%.4f  AUC=%.4f",
                    name, strategy_name, m["accuracy"], m["f1"], m["roc_auc"])
        print(f"\n{name} ({strategy_name}) Classification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=["Not Rec.", "Recommended"]))

    return {"models": models, "metrics": metrics}


# ── Feature Dominance Analysis ───────────────────────────────────

def analyse_feature_dominance(
    model,
    feature_names: list,
    n_numerical: int,
    strategy_name: str,
) -> pd.DataFrame:
    """
    Determine whether numerical or text features dominate predictions.
    """
    importances = model.feature_importances_
    num_importance = importances[:n_numerical].sum()
    text_importance = importances[n_numerical:].sum()

    print(f"\nFeature Dominance ({strategy_name}):")
    print(f"  Numerical features total importance: {num_importance:.4f}")
    print(f"  Text features total importance:      {text_importance:.4f}")
    print(f"  Text features add {'substantive' if text_importance > 0.15 else 'marginal'} value.")

    top_idx = np.argsort(importances)[-15:][::-1]
    top_df = pd.DataFrame({
        "feature": [feature_names[i] if i < len(feature_names) else f"tfidf_{i}" for i in top_idx],
        "importance": importances[top_idx],
        "type": ["numerical" if i < n_numerical else "text" for i in top_idx],
    })
    print("\nTop 15 Features (combined model):")
    print(top_df.to_string(index=False))
    return top_df


# ── Failure Analysis ─────────────────────────────────────────────

def failure_analysis(
    model,
    X_test,
    y_test: pd.Series,
    model_name: str,
) -> None:
    """
    Identify where the combined model underperforms or behaves
    unexpectedly compared to numerical-only or text-only models.
    """
    print_section_header(f"Failure Analysis – {model_name}")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    misclassified = y_test != y_pred
    n_errors = misclassified.sum()
    error_rate = n_errors / len(y_test)
    logger.info("[%s] Total misclassifications: %d (%.1f%%)",
                model_name, n_errors, error_rate * 100)

    confident_wrong = (
        ((y_prob > 0.8) & (y_test == 0)) |
        ((y_prob < 0.2) & (y_test == 1))
    )
    n_confident_wrong = confident_wrong.sum()
    print(f"High-confidence misclassifications: {n_confident_wrong} "
          f"({100 * n_confident_wrong / max(1, n_errors):.1f}% of all errors)")
    print("These cases suggest overfitting to feature patterns that do not "
          "generalise (e.g., specific TF-IDF terms that are airline-specific "
          "or time-period-specific).")


# ── Visualisations ───────────────────────────────────────────────

def plot_performance_comparison(
    all_metrics: Dict[str, Dict],
    numerical_metrics: Dict,
    text_metrics: Dict,
) -> None:
    """
    Bar chart comparing F1 and AUC across numerical-only,
    text-only, and combined strategies.
    """
    rows = []
    for name, m in numerical_metrics.items():
        rows.append({"Model": name, "Scope": "Numerical", "F1": m["f1"], "AUC": m["roc_auc"]})
    for name, m in text_metrics.items():
        rows.append({"Model": name, "Scope": "Text", "F1": m["f1"], "AUC": m["roc_auc"]})
    for name, m in all_metrics.items():
        rows.append({"Model": name, "Scope": "Combined", "F1": m["f1"], "AUC": m["roc_auc"]})

    comp_df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, metric in zip(axes, ["F1", "AUC"]):
        sns.barplot(data=comp_df, x="Model", y=metric, hue="Scope", ax=ax,
                    palette="Set2")
        ax.set_title(f"{metric} Score Comparison", fontsize=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    fig.suptitle("Model Performance: Numerical vs Text vs Combined", fontsize=13)
    save_figure(fig, "performance_comparison_all_scopes", subdir="combined")


# ── Orchestrator ─────────────────────────────────────────────────

def run_combined_analytics(
    df: pd.DataFrame,
    X_tfidf,
    numerical_metrics: Dict,
    text_metrics: Dict,
) -> Dict:
    """
    Execute combined-feature predictive analytics.

    Returns
    -------
    dict with keys: 'early_fusion', 'augmented', 'comparison_table'
    """
    print_section_header("Combined Predictive Analytics (Numerical + Text)")

    # Strategy 1: Early Fusion
    print("\n─── Strategy 1: Early Fusion (TF-IDF + Numerical) ───")
    X_ef, y_ef, num_cols, n_num = _build_early_fusion_features(df, X_tfidf)
    X_tr_ef, X_te_ef, y_tr_ef, y_te_ef = train_test_split(
        X_ef, y_ef, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_ef,
    )
    ef_results = _train_and_evaluate(X_tr_ef, y_tr_ef, X_te_ef, y_te_ef, "EarlyFusion")

    # Feature dominance (RF from early fusion)
    tfidf_vocab_size = X_tfidf.shape[1] if hasattr(X_tfidf, 'shape') else 0
    all_feature_names = num_cols + [f"tfidf_{i}" for i in range(tfidf_vocab_size)]
    analyse_feature_dominance(
        ef_results["models"]["RF"], all_feature_names, n_num, "EarlyFusion"
    )

    # Strategy 2: Augmented Numerical
    print("\n─── Strategy 2: Augmented Numerical (Ratings + Sentiment Scores) ───")
    X_aug, y_aug, aug_cols = _build_augmented_features(df)
    X_tr_aug, X_te_aug, y_tr_aug, y_te_aug = train_test_split(
        X_aug, y_aug, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_aug,
    )
    aug_results = _train_and_evaluate(X_tr_aug, y_tr_aug, X_te_aug, y_te_aug, "Augmented")

    analyse_feature_dominance(
        aug_results["models"]["RF"],
        aug_cols,
        len([c for c in aug_cols if c in NUMERICAL_RATING_COLS]),
        "Augmented",
    )

    # Failure analysis on early-fusion RF
    failure_analysis(ef_results["models"]["RF"], X_te_ef, y_te_ef, "RF_EarlyFusion")

    # Comparison visualisation
    combined_metrics = {**ef_results["metrics"], **aug_results["metrics"]}
    plot_performance_comparison(combined_metrics, numerical_metrics, text_metrics)

    comparison = pd.DataFrame({**numerical_metrics, **text_metrics, **combined_metrics}).T
    save_table(comparison, "full_model_comparison")
    print("\nFull Model Comparison Table:")
    print(comparison.round(4).to_string())

    return {
        "early_fusion": ef_results,
        "augmented": aug_results,
        "comparison_table": comparison,
    }
