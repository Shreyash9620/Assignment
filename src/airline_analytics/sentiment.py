"""Sentiment extraction and ambiguity analysis for review text."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


def vader_label(text: str, analyzer: SentimentIntensityAnalyzer) -> str:
    """Classify text sentiment with VADER."""
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def build_vader_sentiment(df: pd.DataFrame, text_col: str) -> pd.Series:
    """Compute VADER labels for each review row."""
    try:
        analyzer = SentimentIntensityAnalyzer()
    except LookupError as exc:
        raise RuntimeError(
            "NLTK vader_lexicon not found. Run: python scripts/bootstrap_nltk.py"
        ) from exc
    return df[text_col].fillna("").astype(str).apply(lambda x: vader_label(x, analyzer))


def build_textblob_sentiment(df: pd.DataFrame, text_col: str) -> pd.Series:
    """Compute TextBlob labels for each review as an alternative method."""
    from textblob import TextBlob

    def classify(text: str) -> str:
        polarity = TextBlob(text).sentiment.polarity
        if polarity > 0.1:
            return "positive"
        if polarity < -0.1:
            return "negative"
        return "neutral"

    return df[text_col].fillna("").astype(str).apply(classify)


def optional_transformer_sentiment(
    df: pd.DataFrame,
    text_col: str,
    model_name: str,
) -> pd.Series:
    """
    Compute transformer sentiment labels.

    Raises
    ------
    RuntimeError
        If transformers/torch is unavailable.
    """
    try:
        from transformers import pipeline
    except Exception as exc:
        raise RuntimeError("Transformers is unavailable in this environment.") from exc

    clf = pipeline("sentiment-analysis", model=model_name)

    def classify(text: str) -> str:
        t = (text or "")[:512]
        if not t.strip():
            return "neutral"
        label = clf(t)[0]["label"].lower()
        return "positive" if "pos" in label else "negative"

    return df[text_col].fillna("").astype(str).apply(classify)


@dataclass
class SentimentComparison:
    """Agreement and contradiction diagnostics for sentiment methods."""

    agreement_rate: float
    contradiction_rate_vader: float
    contradiction_rate_alt: float
    ambiguous_rows: pd.DataFrame
    annotated_df: pd.DataFrame


def compare_sentiment_methods(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
    alt_method: str = "textblob",
    transformer_model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    ambiguous_sample_size: int = 10,
) -> SentimentComparison:
    """Run two sentiment extraction methods and produce ambiguity samples."""
    out = df.copy()
    out["sentiment_vader"] = build_vader_sentiment(out, text_col)

    if alt_method == "transformer":
        try:
            out["sentiment_alt"] = optional_transformer_sentiment(
                out, text_col=text_col, model_name=transformer_model_name
            )
        except RuntimeError:
            out["sentiment_alt"] = build_textblob_sentiment(out, text_col)
    else:
        out["sentiment_alt"] = build_textblob_sentiment(out, text_col)

    valid = out[target_col].notna().copy()
    out_valid = out.loc[valid].copy()
    out_valid["target_sent"] = out_valid[target_col].map({1: "positive", 0: "negative"})

    agreement_rate = float((out_valid["sentiment_vader"] == out_valid["sentiment_alt"]).mean())
    contradiction_rate_vader = float((out_valid["sentiment_vader"] != out_valid["target_sent"]).mean())
    contradiction_rate_alt = float((out_valid["sentiment_alt"] != out_valid["target_sent"]).mean())

    ambiguous = out_valid[
        (out_valid["sentiment_vader"] != out_valid["target_sent"])
        | (out_valid["sentiment_alt"] != out_valid["target_sent"])
        | (out_valid["sentiment_vader"] != out_valid["sentiment_alt"])
    ].copy()
    ambiguous = ambiguous.head(ambiguous_sample_size)

    cols = [text_col, target_col, "sentiment_vader", "sentiment_alt", "target_sent"]
    return SentimentComparison(
        agreement_rate=agreement_rate,
        contradiction_rate_vader=contradiction_rate_vader,
        contradiction_rate_alt=contradiction_rate_alt,
        ambiguous_rows=ambiguous[cols],
        annotated_df=out,
    )

