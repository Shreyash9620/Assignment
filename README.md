# Airline Data Mining Assignment Toolkit

This repository includes production-grade Python code to support an individual
report on descriptive, predictive, and text analytics for airline customer
reviews.

## Files

- `airline_assignment_pipeline.py`  
  End-to-end script that covers:
  - Data loading and canonical column mapping
  - Numerical cleaning with alternative imputation strategies
  - Text preprocessing and dual sentiment extraction approaches
  - Descriptive analytics tables and visualisations
  - Predictive modelling on:
    - structured (numerical + categorical) features,
    - text features,
    - combined structured + text features (early fusion)
  - Model robustness and failure analysis outputs

## Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the pipeline:

```bash
python airline_assignment_pipeline.py --input_csv /path/to/your_dataset.csv --output_dir outputs
```

3. Use generated outputs from:

- `outputs/figures/` for charts
- `outputs/tables/` for descriptive/modeling tables and diagnostics

## Notes

- Set your report narrative around the generated evidence, not just screenshots.
- Critically discuss preprocessing trade-offs and model failure cases.
- If you use GenAI assistance, include a declaration and document validation steps.
