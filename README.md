# Airline Customer Reviews – Data Mining Analytics Pipeline

**Module:** ITAG7105 – Data Mining  
**Assignment:** Descriptive, Predictive, and Text Analytics for Airline Customer Reviews

## Project Structure

```
├── main.py                         # Pipeline orchestrator (run this)
├── generate_sample_data.py         # Generate test data (optional)
├── requirements.txt                # Python dependencies
├── data/
│   └── airline_reviews.csv         # Dataset (place here)
├── src/
│   ├── __init__.py                 # Package docstring
│   ├── config.py                   # Global configuration, seeds, paths
│   ├── utils.py                    # Logging, figure/table export helpers
│   ├── data_loader.py              # Data ingestion and initial profiling
│   ├── preprocessing.py            # Numerical cleaning + text pipeline
│   ├── descriptive_analytics.py    # Descriptive stats & visualisations
│   ├── predictive_analytics.py     # RF & GB on numerical features
│   ├── text_analytics.py           # Sentiment, text viz, text models
│   └── combined_analytics.py       # Feature integration & combined models
└── outputs/
    ├── figures/                    # All generated visualisations
    └── tables/                     # Exported CSV summary tables
```

## Quick Start

```bash
pip install -r requirements.txt
# Place airline_reviews.csv in data/
python3 main.py
```

## Pipeline Sections (mapped to report structure)

| Report Section | Code Module | Key Outputs |
|---|---|---|
| 3. Data Pre-Processing | `preprocessing.py` | Pre/post cleaning comparison |
| 4.a Descriptive (Numerical) | `descriptive_analytics.py` | 6 visualisations, pattern findings |
| 4.a Predictive (Numerical) | `predictive_analytics.py` | RF & GB with tuning, stress tests |
| 4.b Text Analytics | `text_analytics.py` | Sentiment (TextBlob + VADER), 6 text plots |
| 4.c Combined Analytics | `combined_analytics.py` | Early fusion + augmented strategies |

## Algorithms Selected

1. **Random Forest** – Ensemble of decorrelated decision trees (Breiman, 2001)
2. **Gradient Boosting** – Sequential boosting of weak learners (Friedman, 2001)

## Reproducibility

- Random seed: `42` (set in `config.py`)
- All splits use `stratify=y` to maintain class balance
- Dependencies pinned in `requirements.txt`
