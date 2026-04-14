"""Text-specific descriptive analytics and visualization utilities."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer


def _save_current_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def extract_service_issue_patterns(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
) -> pd.DataFrame:
    """
    Detect recurring service issue themes in review text.

    The keyword map is intentionally airline-domain specific to avoid generic word frequency output.
    """
    issue_keywords = {
        "delay_disruption": ["delay", "late", "cancel", "disruption", "wait", "hours"],
        "cabin_staff": ["cabin crew", "crew", "staff", "attendant", "service"],
        "seat_comfort": ["seat", "legroom", "comfort", "recline", "space"],
        "food_drink": ["food", "meal", "drink", "beverage", "snack"],
        "baggage_ground": ["baggage", "luggage", "check in", "ground", "desk"],
        "value_price": ["value", "price", "cost", "expensive", "worth"],
        "wifi_entertainment": ["wifi", "internet", "entertainment", "screen", "movie"],
    }
    work = df.dropna(subset=[target_col]).copy()
    work[text_col] = work[text_col].fillna("").astype(str).str.lower()

    rows: List[Dict[str, object]] = []
    for issue_name, keywords in issue_keywords.items():
        mask = work[text_col].apply(lambda x: any(k in x for k in keywords))
        issue_df = work[mask]
        if issue_df.empty:
            continue
        rec_rate = float(issue_df[target_col].mean())
        rows.append(
            {
                "issue_theme": issue_name,
                "matched_reviews": int(len(issue_df)),
                "share_of_dataset_pct": float((len(issue_df) / len(work)) * 100),
                "recommendation_rate": rec_rate,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["issue_theme", "matched_reviews", "share_of_dataset_pct", "recommendation_rate"]
        )
    return pd.DataFrame(rows).sort_values("matched_reviews", ascending=False).reset_index(drop=True)


def _top_ngrams(text_series: pd.Series, ngram_range: Tuple[int, int], top_n: int) -> List[Tuple[str, int]]:
    vectorizer = CountVectorizer(ngram_range=ngram_range, min_df=2, max_features=2000)
    matrix = vectorizer.fit_transform(text_series.fillna("").astype(str))
    counts = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    return sorted(zip(terms, counts), key=lambda x: x[1], reverse=True)[:top_n]


def create_text_visualizations(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
    date_col: str | None,
    output_dir: str,
) -> Dict[str, str]:
    """Generate text-focused visuals, including contradiction analysis charts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1) Sentiment method distributions
    if {"sentiment_vader", "sentiment_alt"}.issubset(df.columns):
        sent_df = (
            pd.concat(
                [
                    df["sentiment_vader"].value_counts(normalize=True).rename("vader"),
                    df["sentiment_alt"].value_counts(normalize=True).rename("alt"),
                ],
                axis=1,
            )
            .fillna(0.0)
            .reset_index(names="sentiment")
            .melt(id_vars="sentiment", var_name="method", value_name="share")
        )
        plt.figure(figsize=(8, 5))
        sns.barplot(data=sent_df, x="sentiment", y="share", hue="method")
        plt.title("Sentiment Distribution by Extraction Method")
        plt.ylabel("Share of Reviews")
        path = out_dir / "06_sentiment_distribution_comparison.png"
        _save_current_plot(path)
        paths["sentiment_distribution_comparison"] = str(path)

    # 2) Sentiment vs recommendation (VADER)
    if {"sentiment_vader", target_col}.issubset(df.columns):
        tmp = df.dropna(subset=[target_col]).copy()
        ctab = (
            pd.crosstab(tmp["sentiment_vader"], tmp[target_col], normalize="index")
            .rename(columns={0: "not_recommended", 1: "recommended"})
            .reset_index()
            .melt(id_vars="sentiment_vader", var_name="recommended_flag", value_name="share")
        )
        plt.figure(figsize=(8, 5))
        sns.barplot(data=ctab, x="sentiment_vader", y="share", hue="recommended_flag")
        plt.title("Recommendation Share by VADER Sentiment")
        plt.ylabel("Within-sentiment share")
        path = out_dir / "07_sentiment_vs_recommendation.png"
        _save_current_plot(path)
        paths["sentiment_vs_recommendation"] = str(path)

    # 3) Contradiction chart
    if {"sentiment_vader", target_col}.issubset(df.columns):
        tmp = df.dropna(subset=[target_col]).copy()
        tmp["target_sent"] = tmp[target_col].map({1: "positive", 0: "negative"})
        tmp["contradiction"] = tmp["sentiment_vader"] != tmp["target_sent"]
        contradiction_counts = (
            tmp.groupby(["sentiment_vader", "target_sent", "contradiction"])
            .size()
            .reset_index(name="count")
        )
        plt.figure(figsize=(10, 5))
        sns.barplot(
            data=contradiction_counts,
            x="sentiment_vader",
            y="count",
            hue="contradiction",
        )
        plt.title("Contradictions: Sentiment vs Recommendation Signal")
        path = out_dir / "08_contradiction_counts.png"
        _save_current_plot(path)
        paths["contradiction_counts"] = str(path)

    # 4) Top bi-grams by recommendation class
    if text_col in df.columns and target_col in df.columns:
        tmp = df.dropna(subset=[target_col]).copy()
        class_0 = tmp[tmp[target_col] == 0][text_col]
        class_1 = tmp[tmp[target_col] == 1][text_col]
        try:
            top_0 = _top_ngrams(class_0, ngram_range=(2, 2), top_n=12)
            top_1 = _top_ngrams(class_1, ngram_range=(2, 2), top_n=12)
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=False)
            if top_0:
                terms_0, counts_0 = zip(*top_0)
                axes[0].barh(list(terms_0)[::-1], list(counts_0)[::-1], color="#c0392b")
                axes[0].set_title("Top Bigrams: Not Recommended")
            if top_1:
                terms_1, counts_1 = zip(*top_1)
                axes[1].barh(list(terms_1)[::-1], list(counts_1)[::-1], color="#27ae60")
                axes[1].set_title("Top Bigrams: Recommended")
            path = out_dir / "09_top_bigrams_by_class.png"
            _save_current_plot(path)
            paths["top_bigrams_by_class"] = str(path)
        except ValueError:
            # Skip n-gram chart when corpus is too small after cleaning.
            pass

    # 5) Contradiction trend over time
    if date_col and {date_col, "sentiment_vader", target_col}.issubset(df.columns):
        tmp = df.dropna(subset=[date_col, target_col]).copy()
        if not tmp.empty:
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna(subset=[date_col])
            if not tmp.empty:
                tmp["target_sent"] = tmp[target_col].map({1: "positive", 0: "negative"})
                tmp["contradiction"] = (tmp["sentiment_vader"] != tmp["target_sent"]).astype(int)
                tmp["year_month"] = tmp[date_col].dt.to_period("M").astype(str)
                monthly = tmp.groupby("year_month")["contradiction"].mean().tail(24)
                plt.figure(figsize=(12, 4))
                plt.plot(monthly.index, monthly.values, marker="o")
                plt.xticks(rotation=65)
                plt.title("Monthly Contradiction Rate (Sentiment vs Recommendation)")
                plt.ylabel("Contradiction rate")
                path = out_dir / "10_contradiction_trend.png"
                _save_current_plot(path)
                paths["contradiction_trend"] = str(path)

    return paths
