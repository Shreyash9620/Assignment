"""Top-level orchestration for the full airline analytics assignment pipeline."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import joblib

from .config import PipelineConfig
from .descriptive import compute_descriptive_stats, create_visualizations
from .domain import (
    CATEGORICAL_CANONICALS,
    DEFAULT_SCHEMA_CANDIDATES,
    NUMERIC_CANONICALS,
    canonical_to_observed,
)
from .io_utils import ensure_dir, save_dataframe, save_json
from .modeling import (
    ModelResult,
    results_to_dataframe,
    temporal_robustness_test,
    train_combined_model,
    train_numeric_models,
    train_text_models,
)
from .preprocessing import (
    cast_dates,
    cast_numeric,
    compute_audit,
    load_dataset,
    prepare_modeling_dataframe,
)
from .schema import map_schema, require_columns
from .sentiment import compare_sentiment_methods
from .text_descriptive import create_text_visualizations, extract_service_issue_patterns


def _resolve_schema_candidates(config: PipelineConfig) -> Dict[str, List[str]]:
    if config.schema.candidates:
        return config.schema.candidates
    return DEFAULT_SCHEMA_CANDIDATES


def _persist_models(results: List[ModelResult], output_models_dir: Path) -> None:
    for result in results:
        model_filename = f"{result.feature_set}__{result.model_name}.joblib"
        joblib.dump(result.estimator, output_models_dir / model_filename)


def run_pipeline(config: PipelineConfig) -> Dict[str, object]:
    """Execute the full assignment-ready analysis flow and persist outputs."""
    out_root = ensure_dir(config.paths.output_dir)
    out_figures = ensure_dir(out_root / config.paths.figures_dir)
    out_tables = ensure_dir(out_root / config.paths.tables_dir)
    out_models = ensure_dir(out_root / config.paths.models_dir)
    out_logs = ensure_dir(out_root / config.paths.logs_dir)

    df = load_dataset(config.paths.input_csv)
    candidates = _resolve_schema_candidates(config)
    mapping = map_schema(df, candidates)

    require_columns(mapping, ["recommended", "review_text", "overall_rating"])

    numeric_cols = canonical_to_observed(mapping, NUMERIC_CANONICALS)
    categorical_cols = canonical_to_observed(mapping, CATEGORICAL_CANONICALS)
    date_cols = [mapping[c] for c in ("review_date", "date_flown") if c in mapping]

    df = cast_dates(df, date_columns=date_cols)
    df = cast_numeric(df, numeric_columns=numeric_cols)

    audit = compute_audit(
        df=df,
        mapping=mapping,
        contradiction_high_threshold=config.data.contradiction_high_rating_threshold,
        contradiction_low_threshold=config.data.contradiction_low_rating_threshold,
    )
    save_json(asdict(audit), out_logs / "data_audit.json")

    cleaned_df, prepost_table = prepare_modeling_dataframe(
        df=df,
        mapping=mapping,
        numeric_cols=numeric_cols,
        text_col_canonical=config.data.review_text_col_canonical,
        target_col_canonical=config.data.target_col_canonical,
        imputation_strategy="grouped",
    )
    cleaned_df = cleaned_df.dropna(subset=["recommended_binary"]).copy()

    save_dataframe(prepost_table, out_tables / "prepost_numeric_cleaning.csv")
    save_dataframe(cleaned_df.head(200), out_tables / "cleaned_data_preview.csv")

    descriptive = compute_descriptive_stats(cleaned_df, numeric_cols)
    save_dataframe(descriptive, out_tables / "descriptive_stats_numeric.csv")

    date_col = mapping.get(config.data.review_date_col_canonical)
    viz_paths = create_visualizations(
        df=cleaned_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        date_col=date_col,
        output_dir=str(out_figures),
        target_col="recommended_binary",
        canonical_name_map=mapping,
    )
    save_json(viz_paths, out_logs / "figure_paths.json")

    numeric_results = train_numeric_models(
        df=cleaned_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        target_col="recommended_binary",
        test_size=config.data.test_size,
        random_state=config.data.random_state,
        logistic_c_values=config.model.logistic_c_values,
        rf_estimators=config.model.rf_estimators,
        rf_depths=config.model.rf_depths,
        cv_folds=config.model.cv_folds_numeric,
    )

    sentiment_result = compare_sentiment_methods(
        df=cleaned_df,
        text_col="clean_review",
        target_col="recommended_binary",
        alt_method="transformer" if config.sentiment.use_transformer else "textblob",
        transformer_model_name=config.sentiment.transformer_model_name,
        ambiguous_sample_size=config.sentiment.ambiguous_sample_size,
    )
    sentiment_summary = {
        "agreement_rate": sentiment_result.agreement_rate,
        "contradiction_rate_vader": sentiment_result.contradiction_rate_vader,
        "contradiction_rate_alt": sentiment_result.contradiction_rate_alt,
    }
    save_json(sentiment_summary, out_logs / "sentiment_summary.json")
    save_dataframe(sentiment_result.ambiguous_rows, out_tables / "ambiguous_reviews_sample.csv")
    issue_patterns = extract_service_issue_patterns(
        sentiment_result.annotated_df, text_col="clean_review", target_col="recommended_binary"
    )
    save_dataframe(issue_patterns, out_tables / "text_service_issue_patterns.csv")
    text_viz_paths = create_text_visualizations(
        df=sentiment_result.annotated_df,
        text_col="clean_review",
        target_col="recommended_binary",
        date_col=date_col,
        output_dir=str(out_figures),
    )
    save_json(text_viz_paths, out_logs / "text_figure_paths.json")

    text_results = train_text_models(
        df=cleaned_df,
        text_col="clean_review",
        target_col="recommended_binary",
        test_size=config.data.test_size,
        random_state=config.data.random_state,
        min_df=config.data.min_text_df,
        max_text_features=config.data.max_text_features,
        svd_components=config.data.svd_components,
        logistic_c_values=config.model.logistic_c_values,
        rf_estimators=config.model.rf_estimators,
        rf_depths=config.model.rf_depths,
        cv_folds=config.model.cv_folds_text,
    )

    combined_result = train_combined_model(
        df=cleaned_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        text_col="clean_review",
        target_col="recommended_binary",
        test_size=config.data.test_size,
        random_state=config.data.random_state,
        min_df=config.data.min_text_df,
        max_text_features=config.data.max_text_features,
    )

    all_results = numeric_results + text_results + [combined_result]
    results_table = results_to_dataframe(all_results)
    save_dataframe(results_table, out_tables / "model_comparison.csv")

    if config.model.enable_temporal_robustness and date_col:
        numeric_best = max(
            [r for r in numeric_results if r.feature_set == "numeric"],
            key=lambda r: r.metrics.get("f1", 0.0),
        )
        robust_metrics = temporal_robustness_test(
            df=cleaned_df,
            date_col=date_col,
            feature_cols=numeric_cols + categorical_cols,
            target_col="recommended_binary",
            estimator=numeric_best.estimator,
            train_fraction=config.model.temporal_train_fraction,
        )
        if robust_metrics is not None:
            save_json(robust_metrics, out_logs / "temporal_robustness.json")

    _persist_models(all_results, out_models)
    save_json(mapping, out_logs / "schema_mapping.json")
    save_json(config_to_dict(config), out_logs / "config_used.json")

    return {
        "output_root": str(Path(out_root).resolve()),
        "rows_processed": int(len(cleaned_df)),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "figures_generated": list(viz_paths.keys()) + list(text_viz_paths.keys()),
    }


def config_to_dict(config: PipelineConfig) -> Dict[str, object]:
    """Convert config dataclasses to plain dictionary safely."""
    return {
        "paths": asdict(config.paths),
        "data": asdict(config.data),
        "model": asdict(config.model),
        "sentiment": asdict(config.sentiment),
        "schema": asdict(config.schema),
    }

