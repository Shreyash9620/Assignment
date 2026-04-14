# Airline Customer Review Analytics Pipeline

Production-grade, end-to-end Python pipeline for the ITAG7105 assignment:

- Data auditing and preprocessing (numeric + text)
- Descriptive analytics with assignment-ready visualizations
- Predictive modeling on numeric, text, and combined features
- Sentiment method comparison and ambiguity analysis
- Robustness testing with temporal split
- Reproducible artifacts: tables, figures, logs, and serialized models

## Project structure

- `src/airline_analytics/` - core package modules
- `config/pipeline.yaml` - run configuration
- `scripts/generate_sample_data.py` - synthetic dataset generator for smoke tests
- `scripts/bootstrap_nltk.py` - one-time NLTK resource download
- `scripts/run_pipeline.py` - CLI wrapper
- `outputs/` - generated artifacts

## Quick start

1) Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

2) Download NLTK resources:

```bash
python scripts/bootstrap_nltk.py
```

3) (Optional) Generate sample data:

```bash
python scripts/generate_sample_data.py
```

4) Run pipeline:

```bash
python scripts/run_pipeline.py --config config/pipeline.yaml
```

## Using your module dataset

- Place your CSV in `data/` (or any path you prefer).
- Update `paths.input_csv` in `config/pipeline.yaml`.
- If column names differ, adjust `schema.candidates` aliases in the same config.

## Outputs

All artifacts are written under `paths.output_dir`, including:

- `tables/model_comparison.csv`
- `tables/descriptive_stats_numeric.csv`
- `tables/ambiguous_reviews_sample.csv`
- `tables/text_service_issue_patterns.csv`
- `figures/*.png`
- `logs/data_audit.json`
- `logs/sentiment_summary.json`
- `logs/schema_mapping.json`
- `models/*.joblib`
