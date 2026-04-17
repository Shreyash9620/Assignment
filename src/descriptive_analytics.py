"""
Descriptive Analytics – Numerical Features (Section 4.a)
========================================================
Computes descriptive statistics, identifies non-obvious patterns,
and produces the required visualisations including two comparative plots
and one management-audience custom chart.
"""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    COLOUR_PALETTE,
    NUMERICAL_RATING_COLS,
    RECOMMEND_COLOURS,
    TARGET_COLUMN,
)
from src.utils import get_logger, print_section_header, save_figure, save_table

logger = get_logger(__name__)


# ── Descriptive Statistics ───────────────────────────────────────

def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute extended descriptive statistics (mean, median, std, skew,
    kurtosis, IQR) for all numerical rating features and export to CSV.
    """
    print_section_header("Descriptive Statistics – Numerical Features")

    cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    stats = df[cols].describe().T
    stats["skewness"] = df[cols].skew()
    stats["kurtosis"] = df[cols].kurtosis()
    stats["iqr"] = stats["75%"] - stats["25%"]

    save_table(stats, "descriptive_stats_numerical")
    print(stats.round(3).to_string())
    return stats


def identify_patterns(df: pd.DataFrame) -> List[str]:
    """
    Identify at least two non-obvious / counterintuitive patterns in the
    numerical data.  Returns a list of textual findings.
    """
    findings = []

    cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    if TARGET_COLUMN not in df.columns:
        return findings

    # Pattern 1: High Value-For-Money but NOT recommended
    if "Value For Money" in df.columns:
        high_value_not_rec = df[(df["Value For Money"] >= 4) & (df[TARGET_COLUMN] == 0)]
        pct = 100 * len(high_value_not_rec) / max(1, (df["Value For Money"] >= 4).sum())
        findings.append(
            f"PATTERN 1 (counterintuitive): {pct:.1f}% of passengers who rated "
            f"Value For Money >= 4 still did NOT recommend the airline "
            f"({len(high_value_not_rec)} reviews). This suggests value perception "
            f"alone is insufficient; other service dimensions override it."
        )

    # Pattern 2: Wifi rated but other services unrated
    if "Wifi & Connectivity" in df.columns and "Seat Comfort" in df.columns:
        wifi_rated = df["Wifi & Connectivity"].notna() & (df["Wifi & Connectivity"] > 0)
        seat_missing = df["Seat Comfort"].isna() | (df["Seat Comfort"] == 0)
        overlap = (wifi_rated & seat_missing).sum()
        findings.append(
            f"PATTERN 2 (non-obvious): {overlap} reviews have a Wifi rating but "
            f"no Seat Comfort rating, indicating that digital-service engagement "
            f"does not correlate with physical-comfort attention."
        )

    # Pattern 3: Overall Rating vs individual ratings disagreement
    if "Overall Rating" in df.columns:
        avg_subs = df[cols].drop(columns=["Overall Rating"], errors="ignore").mean(axis=1)
        df_temp = df.copy()
        df_temp["avg_sub_ratings"] = avg_subs
        corr = df_temp[["Overall Rating", "avg_sub_ratings"]].corr().iloc[0, 1]
        low_overall_high_sub = df_temp[
            (df_temp["Overall Rating"] <= 3) & (df_temp["avg_sub_ratings"] >= 3.5)
        ]
        findings.append(
            f"PATTERN 3 (counterintuitive): {len(low_overall_high_sub)} reviews have "
            f"Overall Rating ≤ 3 despite average sub-ratings ≥ 3.5 "
            f"(correlation = {corr:.2f}). Overall satisfaction is not simply the "
            f"arithmetic mean of individual service dimensions."
        )

    for f in findings:
        print(f"\n• {f}")
    return findings


# ── Visualisations (minimum 5, including 2 comparative + 1 custom) ──

def plot_rating_distributions(df: pd.DataFrame) -> None:
    """Histogram grid of all numerical rating features."""
    cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns]
    n = len(cols)
    ncols_grid = 3
    nrows = (n + ncols_grid - 1) // ncols_grid

    fig, axes = plt.subplots(nrows, ncols_grid, figsize=(14, 4 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        sns.histplot(df[col].dropna(), bins=10, kde=True, ax=axes[i],
                     color=sns.color_palette(COLOUR_PALETTE)[i % 8])
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Distribution of Numerical Rating Features", fontsize=14, y=1.02)
    save_figure(fig, "rating_distributions", subdir="descriptive")
    logger.info("Saved rating distributions plot")


def plot_comparative_boxplots(df: pd.DataFrame) -> None:
    """COMPARATIVE VIS 1: Box plots of service ratings by Recommended status."""
    cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns and c != "Overall Rating"]
    if TARGET_COLUMN not in df.columns:
        return

    melted = df[cols + [TARGET_COLUMN]].melt(
        id_vars=TARGET_COLUMN, var_name="Service Dimension", value_name="Rating"
    )
    melted["Recommended"] = melted[TARGET_COLUMN].map({1: "Yes", 0: "No"})

    fig, ax = plt.subplots(figsize=(14, 6))
    rec_palette = {"No": RECOMMEND_COLOURS[0], "Yes": RECOMMEND_COLOURS[1]}
    sns.boxplot(
        data=melted, x="Service Dimension", y="Rating", hue="Recommended",
        palette=rec_palette, ax=ax
    )
    ax.set_title("Service Ratings: Recommended vs Not Recommended", fontsize=13)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    save_figure(fig, "comparative_boxplots_by_recommendation", subdir="descriptive")
    logger.info("Saved comparative box plot")


def plot_comparative_seat_type(df: pd.DataFrame) -> None:
    """COMPARATIVE VIS 2: Recommendation rate by Seat Type."""
    if "Seat Type" not in df.columns or TARGET_COLUMN not in df.columns:
        return

    rec_rate = (
        df.groupby("Seat Type")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    rec_rate.columns = ["Seat Type", "Recommendation Rate"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        rec_rate["Seat Type"],
        rec_rate["Recommendation Rate"],
        color=sns.color_palette(COLOUR_PALETTE, len(rec_rate)),
        edgecolor="white",
    )
    ax.set_ylabel("Recommendation Rate")
    ax.set_title("Recommendation Rate by Seat Class", fontsize=13)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=10)
    save_figure(fig, "comparative_recommendation_by_seat_type", subdir="descriptive")
    logger.info("Saved seat-type comparison chart")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap of numerical ratings + target."""
    cols = [c for c in NUMERICAL_RATING_COLS + [TARGET_COLUMN] if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Matrix – Ratings & Recommendation", fontsize=13)
    save_figure(fig, "correlation_heatmap", subdir="descriptive")
    logger.info("Saved correlation heatmap")


def plot_executive_dashboard(df: pd.DataFrame) -> None:
    """
    CUSTOM VISUALISATION for non-technical airline management audience.

    A radar/spider chart showing average service scores for the top-5
    airlines by review volume, overlaid to allow quick visual comparison.
    """
    cols = [c for c in NUMERICAL_RATING_COLS if c in df.columns and c != "Overall Rating"]
    if "Airline Name" not in df.columns or not cols:
        return

    top_airlines = df["Airline Name"].value_counts().head(5).index.tolist()
    airline_means = df[df["Airline Name"].isin(top_airlines)].groupby("Airline Name")[cols].mean()

    categories = [c.replace(" & ", "\n& ") for c in cols]
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    palette = sns.color_palette("tab10", len(top_airlines))

    for idx, airline in enumerate(top_airlines):
        values = airline_means.loc[airline].values.tolist()
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=airline, color=palette[idx])
        ax.fill(angles, values, alpha=0.08, color=palette[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 5)
    ax.set_title("Service Quality Radar – Top 5 Airlines by Review Volume",
                 fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    save_figure(fig, "executive_radar_dashboard", subdir="descriptive")
    logger.info("Saved executive radar dashboard")


def plot_trend_over_time(df: pd.DataFrame) -> None:
    """Line chart showing average Overall Rating over time (quarterly)."""
    if "Review Date" not in df.columns or "Overall Rating" not in df.columns:
        return

    df_temp = df.dropna(subset=["Review Date"]).copy()
    df_temp["quarter"] = df_temp["Review Date"].dt.to_period("Q")
    trend = df_temp.groupby("quarter")["Overall Rating"].mean()

    if len(trend) < 2:
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    trend.plot(ax=ax, marker="o", linewidth=2, color="#2c3e50")
    ax.set_ylabel("Average Overall Rating")
    ax.set_xlabel("")
    ax.set_title("Quarterly Trend in Average Overall Rating", fontsize=13)
    ax.axhline(trend.mean(), ls="--", color="grey", alpha=0.5, label=f"Mean = {trend.mean():.2f}")
    ax.legend()
    save_figure(fig, "rating_trend_quarterly", subdir="descriptive")
    logger.info("Saved quarterly trend plot")


def run_descriptive_analytics(df: pd.DataFrame) -> Dict:
    """
    Execute all descriptive analytics tasks for numerical features.

    Returns
    -------
    dict with keys: 'stats', 'patterns'
    """
    stats = compute_descriptive_stats(df)
    patterns = identify_patterns(df)

    plot_rating_distributions(df)
    plot_comparative_boxplots(df)
    plot_comparative_seat_type(df)
    plot_correlation_heatmap(df)
    plot_executive_dashboard(df)
    plot_trend_over_time(df)

    return {"stats": stats, "patterns": patterns}
