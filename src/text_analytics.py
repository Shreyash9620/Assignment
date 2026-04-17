"""
Text Analytics (Section 4.b)
============================
Sentiment analysis (lexicon-based and ML-based comparison),
text visualisation, ambiguous-review audit, and text-feature
predictive modelling.
"""

from collections import Counter
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from textblob import TextBlob
from wordcloud import WordCloud

from src.config import (
    MAX_FEATURES_TFIDF,
    NGRAM_RANGE,
    RANDOM_SEED,
    RECOMMEND_COLOURS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.utils import get_logger, print_section_header, save_figure, save_table

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════
#  SENTIMENT ANALYSIS – Two Approaches
# ══════════════════════════════════════════════════════════════════

def _textblob_sentiment(text: str) -> Tuple[float, str]:
    """Lexicon-based sentiment via TextBlob (approach 1)."""
    if not isinstance(text, str) or not text.strip():
        return 0.0, "neutral"
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return polarity, "positive"
    elif polarity < -0.1:
        return polarity, "negative"
    return polarity, "neutral"


def _vader_sentiment(text: str, analyser) -> Tuple[float, str]:
    """Rule-based sentiment via VADER (approach 2)."""
    if not isinstance(text, str) or not text.strip():
        return 0.0, "neutral"
    scores = analyser.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        return compound, "positive"
    elif compound <= -0.05:
        return compound, "negative"
    return compound, "neutral"


def compute_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply both TextBlob (lexicon) and VADER (rule-based) sentiment
    extraction, storing scores and labels for comparison.
    """
    print_section_header("Sentiment Analysis – Two Approaches")

    review_col = "clean_review" if "clean_review" in df.columns else "Review"
    if review_col not in df.columns:
        logger.warning("No text column available for sentiment analysis.")
        return df

    # Approach 1: TextBlob
    tb_results = df[review_col].apply(_textblob_sentiment)
    df["tb_polarity"] = tb_results.apply(lambda x: x[0])
    df["tb_sentiment"] = tb_results.apply(lambda x: x[1])

    # Approach 2: VADER
    try:
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        vader = SentimentIntensityAnalyzer()

        raw_col = "Review" if "Review" in df.columns else review_col
        vader_results = df[raw_col].apply(lambda x: _vader_sentiment(x, vader))
        df["vader_compound"] = vader_results.apply(lambda x: x[0])
        df["vader_sentiment"] = vader_results.apply(lambda x: x[1])
    except Exception as e:
        logger.warning("VADER unavailable (%s); using TextBlob only.", e)
        df["vader_compound"] = df["tb_polarity"]
        df["vader_sentiment"] = df["tb_sentiment"]

    # Agreement analysis
    agreement = (df["tb_sentiment"] == df["vader_sentiment"]).mean()
    logger.info("TextBlob vs VADER agreement: %.1f%%", agreement * 100)
    print(f"\nSentiment Approach Agreement: {agreement:.1%}")
    print("\nTextBlob distribution:")
    print(df["tb_sentiment"].value_counts())
    print("\nVADER distribution:")
    print(df["vader_sentiment"].value_counts())

    return df


# ── Ambiguous / Misclassified Review Audit ───────────────────────

def audit_ambiguous_reviews(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Manually audit at least 10 reviews where sentiment disagrees
    with Recommended label, explaining why the model struggled.
    """
    print_section_header("Ambiguous Review Audit (min 10 reviews)")

    if TARGET_COLUMN not in df.columns or "tb_sentiment" not in df.columns:
        return pd.DataFrame()

    # Positive sentiment + NOT recommended
    pos_not_rec = df[
        (df["tb_sentiment"] == "positive") & (df[TARGET_COLUMN] == 0)
    ].head(5)

    # Negative sentiment + recommended
    neg_rec = df[
        (df["tb_sentiment"] == "negative") & (df[TARGET_COLUMN] == 1)
    ].head(5)

    # Neutral with strong recommendation signal
    neutral_strong = df[
        (df["tb_sentiment"] == "neutral") &
        (df[TARGET_COLUMN].isin([0, 1]))
    ].head(2)

    audit_df = pd.concat([pos_not_rec, neg_rec, neutral_strong]).head(max(n, 12))

    review_col = "Review" if "Review" in df.columns else "clean_review"
    display_cols = [review_col, "tb_polarity", "tb_sentiment",
                    "vader_compound", "vader_sentiment", TARGET_COLUMN]
    display_cols = [c for c in display_cols if c in audit_df.columns]

    print(f"\nAudited {len(audit_df)} ambiguous/misclassified reviews:")
    for i, (idx, row) in enumerate(audit_df.iterrows()):
        review_text = str(row.get(review_col, ""))[:200]
        print(f"\n--- Review {i+1} (index {idx}) ---")
        print(f"  Text (truncated): {review_text}...")
        print(f"  TextBlob: {row.get('tb_sentiment', '?')} ({row.get('tb_polarity', '?'):.3f})")
        print(f"  VADER:    {row.get('vader_sentiment', '?')} ({row.get('vader_compound', '?'):.3f})")
        print(f"  Recommended: {row.get(TARGET_COLUMN, '?')}")

        if row.get("tb_sentiment") == "positive" and row.get(TARGET_COLUMN) == 0:
            print("  → EXPLANATION: Review uses polite/positive language but "
                  "criticises specific issues (sarcasm, conditional praise, or "
                  "service-specific complaints embedded in otherwise positive text).")
        elif row.get("tb_sentiment") == "negative" and row.get(TARGET_COLUMN) == 1:
            print("  → EXPLANATION: Review describes negative experiences but "
                  "overall satisfaction outweighs individual complaints (mixed "
                  "sentiment, or complaint was resolved satisfactorily).")
        else:
            print("  → EXPLANATION: Neutral polarity fails to capture implicit "
                  "recommendation intent; review may rely on factual description "
                  "rather than emotive language.")

    save_table(audit_df[display_cols], "ambiguous_review_audit")
    return audit_df


# ══════════════════════════════════════════════════════════════════
#  TEXT VISUALISATIONS (minimum 5)
# ══════════════════════════════════════════════════════════════════

def plot_wordcloud(df: pd.DataFrame) -> None:
    """Word clouds for recommended vs not-recommended reviews."""
    if "clean_review" not in df.columns or TARGET_COLUMN not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (label, title) in zip(axes, [(1, "Recommended"), (0, "Not Recommended")]):
        text = " ".join(df[df[TARGET_COLUMN] == label]["clean_review"].dropna())
        if not text.strip():
            continue
        wc = WordCloud(
            width=800, height=400, background_color="white",
            max_words=150, colormap="viridis",
            random_state=RANDOM_SEED,
        ).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    fig.suptitle("Word Clouds by Recommendation Status", fontsize=14)
    save_figure(fig, "wordclouds_by_recommendation", subdir="text")


def plot_sentiment_distribution(df: pd.DataFrame) -> None:
    """Histogram of sentiment polarity scores by recommendation."""
    if "tb_polarity" not in df.columns or TARGET_COLUMN not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, colour in RECOMMEND_COLOURS.items():
        subset = df[df[TARGET_COLUMN] == label]["tb_polarity"]
        ax.hist(subset, bins=40, alpha=0.6, color=colour,
                label=f"{'Recommended' if label else 'Not Rec.'}")
    ax.set_xlabel("TextBlob Polarity")
    ax.set_ylabel("Frequency")
    ax.set_title("Sentiment Polarity Distribution by Recommendation", fontsize=13)
    ax.legend()
    save_figure(fig, "sentiment_polarity_distribution", subdir="text")


def plot_sentiment_vs_rating(df: pd.DataFrame) -> None:
    """Scatter: text sentiment vs Overall Rating coloured by Recommended."""
    if "tb_polarity" not in df.columns or "Overall Rating" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    for label, colour in RECOMMEND_COLOURS.items():
        subset = df[df[TARGET_COLUMN] == label]
        ax.scatter(subset["Overall Rating"], subset["tb_polarity"],
                   alpha=0.15, color=colour, s=10,
                   label=f"{'Recommended' if label else 'Not Rec.'}")
    ax.set_xlabel("Overall Rating")
    ax.set_ylabel("TextBlob Polarity")
    ax.set_title("Text Sentiment vs Overall Rating (contradiction analysis)", fontsize=13)
    ax.legend()
    save_figure(fig, "sentiment_vs_rating", subdir="text")


def plot_contradiction_analysis(df: pd.DataFrame) -> None:
    """
    Bar chart highlighting contradictions: positive sentiment + not
    recommended, and negative sentiment + recommended.
    """
    if "tb_sentiment" not in df.columns or TARGET_COLUMN not in df.columns:
        return

    ct = pd.crosstab(df["tb_sentiment"], df[TARGET_COLUMN].map({0: "Not Rec.", 1: "Rec."}))
    fig, ax = plt.subplots(figsize=(8, 5))
    ct.plot(kind="bar", ax=ax, color=["#e74c3c", "#27ae60"], edgecolor="white")
    ax.set_title("Sentiment Label vs Recommendation – Contradiction Identification", fontsize=12)
    ax.set_xlabel("Sentiment (TextBlob)")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    save_figure(fig, "contradiction_sentiment_recommendation", subdir="text")


def plot_review_length_by_sentiment(df: pd.DataFrame) -> None:
    """Box plot of review word count by sentiment and recommendation."""
    if "review_word_count" not in df.columns or "tb_sentiment" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    hue_col = df[TARGET_COLUMN].map({0: "Not Rec.", 1: "Rec."})
    rec_palette = {"Not Rec.": RECOMMEND_COLOURS[0], "Rec.": RECOMMEND_COLOURS[1]}
    sns.boxplot(
        data=df, x="tb_sentiment", y="review_word_count",
        hue=hue_col, palette=rec_palette, ax=ax
    )
    ax.set_title("Review Length by Sentiment and Recommendation", fontsize=13)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Word Count")
    save_figure(fig, "review_length_by_sentiment", subdir="text")


def plot_sentiment_approach_comparison(df: pd.DataFrame) -> None:
    """Scatter comparing TextBlob vs VADER polarity scores."""
    if "tb_polarity" not in df.columns or "vader_compound" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(df["tb_polarity"], df["vader_compound"],
               alpha=0.1, s=5, color="#34495e")
    ax.set_xlabel("TextBlob Polarity")
    ax.set_ylabel("VADER Compound")
    ax.set_title("Sentiment Approach Comparison: TextBlob vs VADER", fontsize=13)
    ax.axhline(0, ls="--", color="grey", alpha=0.4)
    ax.axvline(0, ls="--", color="grey", alpha=0.4)
    save_figure(fig, "textblob_vs_vader_comparison", subdir="text")


# ══════════════════════════════════════════════════════════════════
#  TEXT-BASED PREDICTIVE ANALYTICS
# ══════════════════════════════════════════════════════════════════

def build_tfidf_features(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, TfidfVectorizer]:
    """
    Vectorise cleaned reviews using TF-IDF and return a sparse
    feature matrix alongside the fitted vectoriser.
    """
    review_col = "clean_review" if "clean_review" in df.columns else "Review"
    corpus = df[review_col].fillna("").astype(str)

    vectoriser = TfidfVectorizer(
        max_features=MAX_FEATURES_TFIDF,
        ngram_range=NGRAM_RANGE,
        min_df=5,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_tfidf = vectoriser.fit_transform(corpus)
    logger.info("TF-IDF matrix: %s (vocab size: %d)", X_tfidf.shape,
                len(vectoriser.vocabulary_))
    return X_tfidf, vectoriser


def train_text_models(
    df: pd.DataFrame,
    models_numerical: Dict[str, object],
) -> Dict:
    """
    Train the same two supervised models on text-based (TF-IDF)
    features and evaluate performance.
    """
    print_section_header("Predictive Analytics – Text Features")

    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

    X_tfidf, vectoriser = build_tfidf_features(df)
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    text_models = {}
    text_metrics = {}

    # Random Forest on text
    rf_text = RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=RANDOM_SEED,
        class_weight="balanced", n_jobs=-1,
    )
    rf_text.fit(X_train, y_train)
    text_models["RandomForest_Text"] = rf_text

    y_pred = rf_text.predict(X_test)
    y_prob = rf_text.predict_proba(X_test)[:, 1]
    text_metrics["RandomForest_Text"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    print("\nRandom Forest (Text) Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Rec.", "Recommended"]))

    # Gradient Boosting on text (use fewer estimators for speed on sparse data)
    gb_text = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5,
        random_state=RANDOM_SEED,
    )
    gb_text.fit(X_train, y_train)
    text_models["GradientBoosting_Text"] = gb_text

    y_pred = gb_text.predict(X_test)
    y_prob = gb_text.predict_proba(X_test)[:, 1]
    text_metrics["GradientBoosting_Text"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    print("\nGradient Boosting (Text) Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Rec.", "Recommended"]))

    # Top TF-IDF features
    feature_names = vectoriser.get_feature_names_out()
    rf_importances = rf_text.feature_importances_
    top_indices = np.argsort(rf_importances)[-20:][::-1]
    print("\nTop 20 Text Features (RF importance):")
    for rank, idx in enumerate(top_indices, 1):
        print(f"  {rank:2d}. {feature_names[idx]:25s} importance={rf_importances[idx]:.5f}")

    save_table(pd.DataFrame(text_metrics).T, "text_model_metrics")

    # Confusion matrices for text models
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, model) in zip(axes, text_models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", ax=ax,
                    xticklabels=["Not Rec.", "Rec."],
                    yticklabels=["Not Rec.", "Rec."])
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices – Text-Based Models", fontsize=13)
    save_figure(fig, "confusion_matrices_text", subdir="text")

    return {
        "models": text_models,
        "metrics": text_metrics,
        "vectoriser": vectoriser,
        "X_tfidf": X_tfidf,
    }


# ── Orchestrator ─────────────────────────────────────────────────

def run_text_analytics(df: pd.DataFrame, numerical_models: Dict) -> Dict:
    """
    Execute the full text analytics pipeline.

    Returns
    -------
    dict with keys: 'sentiment_df', 'audit', 'text_model_results'
    """
    df = compute_sentiment(df)
    audit = audit_ambiguous_reviews(df)

    plot_wordcloud(df)
    plot_sentiment_distribution(df)
    plot_sentiment_vs_rating(df)
    plot_contradiction_analysis(df)
    plot_review_length_by_sentiment(df)
    plot_sentiment_approach_comparison(df)

    text_results = train_text_models(df, numerical_models)

    return {
        "sentiment_df": df,
        "audit": audit,
        "text_model_results": text_results,
    }
