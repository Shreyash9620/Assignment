# ITAG7105 – Data Mining Assignment

**Descriptive, Predictive, and Text Analytics for Airline Customer Reviews**

---

## Files

| File | Description |
|---|---|
| `airline_review_analytics.py` | Production-grade Python script – full pipeline |
| `airline_review_analytics.ipynb` | Jupyter Notebook version (embed in report appendix) |

---

## Usage

1. Place the dataset CSV supplied by the module coordinator in this directory and name it `airline_reviews.csv` (or pass the path as a CLI argument).

2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud
   ```

3. Run the script:
   ```bash
   python3 airline_review_analytics.py
   # or with a custom path:
   python3 airline_review_analytics.py path/to/your_dataset.csv
   ```

4. Or open and run the notebook:
   ```bash
   jupyter notebook airline_review_analytics.ipynb
   ```

---

## Outputs Generated

| Artefact | Content |
|---|---|
| `figures/fig1_rating_distributions.png` | Rating histograms by recommendation status |
| `figures/fig2_correlation_heatmap.png` | Numerical feature correlation matrix |
| `figures/fig3_airline_comparison.png` | Airline avg rating vs rec. rate (management audience) |
| `figures/fig4_traveller_seat.png` | Rec. rate by traveller × seat type |
| `figures/fig5_temporal_trend.png` | Monthly rating & recommendation rate trend |
| `figures/fig6_wordcloud_recommended.png` | Word cloud – recommended reviews |
| `figures/fig7_wordcloud_not_recommended.png` | Word cloud – not-recommended reviews |
| `figures/fig8_vader_vs_recommendation.png` | VADER compound score vs recommendation status |
| `figures/fig9_sentiment_contradiction.png` | Sentiment–rating alignment scatter |
| `figures/fig10_ngrams.png` | Top n-grams by recommendation class |
| `descriptive_statistics.csv` | Extended descriptive stats table |
| `pre_post_cleaning_comparison.csv` | Pre/post imputation comparison |
| `ambiguous_reviews.csv` | 10 ambiguous VADER-labelled reviews for manual audit |
| `model_comparison_table.csv` | All model metrics consolidated |

---

## Report Section Coverage

| Assignment Section | Code Coverage |
|---|---|
| 3 – Data Pre-Processing (Numerical) | `standardise_column_names`, `encode_recommended`, `identify_data_quality_issues`, `clean_numerical_data`, `compare_pre_post_cleaning` |
| 3 – Data Pre-Processing (Text) | `build_text_preprocessing_pipeline`, `preprocess_text_column` |
| 4a – Descriptive Analytics (Numerical) | `compute_descriptive_statistics`, Fig-1 through Fig-5 |
| 4a – Predictive Analytics (Numerical) | `build_rf_pipeline`, `build_gbt_pipeline`, `tune_hyperparameters`, `evaluate_model`, `temporal_train_test_split` |
| 4b – Descriptive Analytics (Text) | `compute_vader_sentiment`, `compute_tfidf_lr_sentiment`, `analyse_ambiguous_reviews`, Fig-6 through Fig-10 |
| 4b – Predictive Analytics (Text) | `run_text_predictive_pipeline` |
| 4c – Combined Features | `strategy_concatenation`, `strategy_sentiment_augmentation`, `run_combined_pipeline` |
| 5 – Results | `compile_results_table` |
