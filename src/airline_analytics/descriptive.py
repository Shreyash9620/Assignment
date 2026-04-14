"""Descriptive statistics and visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def compute_descriptive_stats(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Compute summary statistics for numeric features."""
    stats = df[numeric_cols].describe().T
    stats["median"] = df[numeric_cols].median()
    stats["missing_pct"] = df[numeric_cols].isna().mean() * 100
    stats["skew"] = df[numeric_cols].skew(numeric_only=True)
    return stats.reset_index(names="feature")


def _save_current_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def create_visualizations(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    date_col: str | None,
    output_dir: str,
    target_col: str = "recommended_binary",
    canonical_name_map: Dict[str, str] | None = None,
) -> Dict[str, str]:
    """
    Generate the minimum required visualization set.

    Returns
    -------
    Dict[str, str]
        Plot name -> absolute output file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1) Correlation heatmap
    corr_cols = [c for c in numeric_cols + [target_col] if c in df.columns]
    if len(corr_cols) >= 2:
        plt.figure(figsize=(11, 7))
        sns.heatmap(df[corr_cols].corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap: Service Attributes and Recommendation")
        heatmap_path = out_dir / "01_correlation_heatmap.png"
        _save_current_plot(heatmap_path)
        paths["correlation_heatmap"] = str(heatmap_path)

    # 2) Comparative boxplot of value_for_money vs target
    value_for_money_col = "value_for_money"
    if canonical_name_map:
        value_for_money_col = canonical_name_map.get("value_for_money", value_for_money_col)
    if value_for_money_col in df.columns and target_col in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x=target_col, y=value_for_money_col)
        plt.title("Value for Money by Recommendation")
        plt.xlabel("Recommended (0=No, 1=Yes)")
        boxplot_path = out_dir / "02_boxplot_value_for_money.png"
        _save_current_plot(boxplot_path)
        paths["boxplot_value_for_money"] = str(boxplot_path)

    # 3) Comparative category chart (airline recommendation rates)
    default_airline_col = "airline_name"
    if canonical_name_map:
        default_airline_col = canonical_name_map.get("airline_name", default_airline_col)
    cat_choice = default_airline_col if default_airline_col in df.columns else (categorical_cols[0] if categorical_cols else None)
    if cat_choice and target_col in df.columns:
        grouped = (
            df.groupby(cat_choice, dropna=False)[target_col]
            .mean()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        plt.figure(figsize=(10, 7))
        sns.barplot(data=grouped, x=target_col, y=cat_choice, hue=cat_choice, palette="viridis", legend=False)
        plt.title(f"Top 15 {cat_choice.replace('_', ' ').title()} by Recommendation Rate")
        plt.xlabel("Recommendation Rate")
        bar_path = out_dir / "03_top_category_recommendation.png"
        _save_current_plot(bar_path)
        paths["top_category_recommendation"] = str(bar_path)

    # 4) Temporal trend
    if date_col and date_col in df.columns and target_col in df.columns:
        tmp = df.dropna(subset=[date_col]).copy()
        if not tmp.empty:
            tmp["year_month"] = pd.to_datetime(tmp[date_col], errors="coerce").dt.to_period("M").astype(str)
            monthly = tmp.groupby("year_month")[target_col].mean().tail(24)
            plt.figure(figsize=(12, 4))
            plt.plot(monthly.index, monthly.values, marker="o")
            plt.xticks(rotation=65)
            plt.title("Monthly Recommendation Trend")
            plt.ylabel("Recommendation Rate")
            trend_path = out_dir / "04_monthly_trend.png"
            _save_current_plot(trend_path)
            paths["monthly_trend"] = str(trend_path)

    # 5) Management chart: score gaps (recommended - not recommended)
    driver_cols = [c for c in numeric_cols if c in df.columns]
    if driver_cols and target_col in df.columns:
        means = df.groupby(target_col)[driver_cols].mean().T
        if 0 in means.columns and 1 in means.columns:
            means["gap"] = means[1] - means[0]
            means = means.sort_values("gap")
            plt.figure(figsize=(9, 6))
            colors = ["#c0392b" if g < 0 else "#27ae60" for g in means["gap"]]
            plt.barh(means.index, means["gap"], color=colors)
            plt.axvline(0.0, color="black", linewidth=1)
            plt.title("Service Attribute Gap (Recommended - Not Recommended)")
            plt.xlabel("Average Score Gap")
            mgmt_path = out_dir / "05_management_driver_gap.png"
            _save_current_plot(mgmt_path)
            paths["management_driver_gap"] = str(mgmt_path)

    return paths
