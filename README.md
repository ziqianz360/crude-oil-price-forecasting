# Forecasting next-day WTI crude oil direction

Does oil news improve forecasts beyond price history and macroeconomic data? This study compares LightGBM, CNN, RNN and BiLSTM models using WTI prices and FRED-MD indicators, then adds FinBERT sentiment to each model.

[Research report](docs/final_report_15_18_pages.md) · [Paired tests](results/four_model_sentiment_results/sentiment_statistical_comparison.csv) · [Model training](scripts/run_four_models_with_sentiment.py)

## What the experiment found

Adding sentiment changed accuracy by **+0.78 percentage points for CNN** and **+0.52 for BiLSTM**, compared with **−3.63 for LightGBM** and **−2.85 for RNN**. None of the four changes was statistically significant at the 5% level in paired McNemar tests.

![Change in evaluation metrics after adding FinBERT sentiment to each model](results/four_model_sentiment_results/sentiment_delta_metrics.png)

The [prediction frequencies](results/four_model_sentiment_results/predicted_up_rate.png) show why accuracy alone can mislead. Some neural models predicted almost exclusively one direction. In a separate [strategy backtest](results/summary_tables/strategy_summary.csv), volatility targeting reduced drawdown relative to buy-and-hold, but the Sharpe ratio remained negative.

## Reproduction scope

The saved tables and figures can be inspected directly. Retraining requires the original `vip_dataset_oil_with_sentiment/` directory. Raw datasets, trained models and generated Office files are excluded.

## Folder Structure

```text
notebooks/
  Original and project-development notebooks.
scripts/
  Reproducible Python/Node scripts used to generate final results and deliverables.
results/
  Lightweight result tables, figures, and JSON summaries.
docs/
  Final report/deck notes and supporting writeups.
```

## Main Reproducible Scripts

### `scripts/run_four_models_with_sentiment.py`

Final modeling script. It trains and evaluates all four models twice:

- Baseline: WTI price + FRED-MD macro features.
- Enhanced: WTI price + FRED-MD macro features + FinBERT sentiment.

It outputs:

- Classification metrics.
- Confusion matrices.
- Prediction CSVs.
- McNemar paired tests.
- Bootstrap confidence intervals.
- PNG figures for the report and presentation.

Recommended command:

```bash
conda run -n mac_tf python -u scripts/run_four_models_with_sentiment.py --epochs 25 --batch-size 64 --bootstrap 500
```

Note: this command assumes it is run from the original project root where `vip_dataset_oil_with_sentiment/` exists. In my local environment, `mac_tf` was used because it had compatible `lightgbm`, `torch`, `sklearn`, `scipy`, and `matplotlib`.

### `scripts/build_long_final_report.py`

Builds the long final report draft from the saved modeling results. It writes:

- `final_report_15_18_pages.md`
- `final_report_15_18_pages.docx`

This script is included for transparency, but it should be run from the original project root because it expects the generated result folders and figures.

### `scripts/build_final_presentation.mjs`

Builds the final 5-slide PowerPoint deck with speaker notes. The design adapts the `blue-professional` style from `beautiful-html-templates` into PowerPoint form.

### `scripts/build_final_submission_assets.py`

Earlier asset builder that consolidated the first report/deck tables, extracted notebook figures, and produced summary CSV/JSON files.

### `scripts/extract_dates.py`

Utility script used during the financial-news preprocessing workflow to extract dates from raw news content.

## Notebooks

### Core four-model notebooks

- `notebooks/LightGBM_updated.ipynb`: baseline LightGBM pipeline for WTI direction forecasting.
- `notebooks/CNN_updated.ipynb`: baseline CNN sequence model.
- `notebooks/RNN_updated.ipynb`: baseline RNN sequence model.
- `notebooks/BiLSTM_updated.ipynb`: baseline BiLSTM sequence model.
- `notebooks/VIP_Abstract_Class.ipynb`: abstract class/interface work used early in the project.

### Strategy notebook

- `notebooks/LightGBM_with_volatility_strategy.ipynb`: LightGBM model plus volatility-targeted directional trading strategy.
- `notebooks/volatility_strategy.ipynb`: early/placeholder strategy notebook.

### Alternative-data and sentiment notebooks

- `notebooks/financial_news_sentiment.ipynb`: filters and explores oil-related financial news.
- `notebooks/finbert_sentiment_analysis.ipynb`: applies FinBERT sentiment analysis to oil-related news.
- `notebooks/preprocess_with_sentiment.ipynb`: builds baseline and sentiment-enhanced train/validation/test datasets.
- `notebooks/train_with_sentiment.ipynb`: original LightGBM-only sentiment comparison.

## Results Included

### `results/four_model_sentiment_results/`

Key results from the final programming phase:

- `analysis.md`: written interpretation of the four-model sentiment experiment.
- `metrics_by_model.csv`: accuracy, precision, recall, F1, AUC, Brier, and confusion matrix values.
- `sentiment_statistical_comparison.csv`: enhanced-minus-baseline deltas and McNemar p-values.
- `four_model_sentiment_results.json`: full machine-readable results, including bootstrap intervals.
- `metric_comparison.png`: baseline vs sentiment model metrics.
- `sentiment_delta_metrics.png`: incremental sentiment effects by model.
- `confusion_matrices_all_models.png`: confusion matrices for all model/feature-set combinations.
- `predicted_up_rate.png`: class-balance diagnostic.

### `results/summary_tables/`

Summary outputs used for earlier report and presentation drafts:

- `model_comparison.csv`
- `sentiment_experiment.csv`
- `strategy_summary.csv`
- `submission_summary.json`
- `data_validation.json`
