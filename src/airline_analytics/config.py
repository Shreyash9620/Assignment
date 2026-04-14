"""Configuration models and YAML loading for the analytics pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class PathsConfig:
    """Filesystem paths used by the pipeline."""

    input_csv: str
    output_dir: str = "outputs/run"
    figures_dir: str = "figures"
    tables_dir: str = "tables"
    models_dir: str = "models"
    logs_dir: str = "logs"


@dataclass
class DataConfig:
    """Dataset and preprocessing controls."""

    target_col_canonical: str = "recommended"
    review_text_col_canonical: str = "review_text"
    review_date_col_canonical: str = "review_date"
    random_state: int = 42
    test_size: float = 0.2
    min_text_df: int = 3
    max_text_features: int = 20000
    svd_components: int = 300
    contradiction_high_rating_threshold: float = 8.0
    contradiction_low_rating_threshold: float = 3.0


@dataclass
class ModelConfig:
    """Hyperparameter search ranges and robustness options."""

    logistic_c_values: List[float] = field(default_factory=lambda: [0.1, 1.0, 5.0])
    rf_estimators: List[int] = field(default_factory=lambda: [200, 400])
    rf_depths: List[Optional[int]] = field(default_factory=lambda: [None, 10, 20])
    cv_folds_numeric: int = 5
    cv_folds_text: int = 3
    enable_temporal_robustness: bool = True
    temporal_train_fraction: float = 0.8


@dataclass
class SentimentConfig:
    """Sentiment extraction options."""

    use_transformer: bool = False
    transformer_model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    ambiguous_sample_size: int = 10


@dataclass
class SchemaConfig:
    """Canonical-to-observed column candidate map."""

    candidates: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    """Root pipeline configuration."""

    paths: PathsConfig
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    schema: SchemaConfig = field(default_factory=SchemaConfig)


def load_config(config_path: str) -> PipelineConfig:
    """Load config from YAML file into strongly typed dataclasses."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    paths_cfg = PathsConfig(**raw.get("paths", {}))
    data_cfg = DataConfig(**raw.get("data", {}))
    model_cfg = ModelConfig(**raw.get("model", {}))
    sentiment_cfg = SentimentConfig(**raw.get("sentiment", {}))
    schema_cfg = SchemaConfig(**raw.get("schema", {}))

    return PipelineConfig(
        paths=paths_cfg,
        data=data_cfg,
        model=model_cfg,
        sentiment=sentiment_cfg,
        schema=schema_cfg,
    )

