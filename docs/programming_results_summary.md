# Programming Results: FinBERT Sentiment Integrated Across Four Models

## What changed

- Added `run_four_models_with_sentiment.py`.
- Trained each required model twice on the same sentiment dataset split:
  - Baseline: WTI price window + FRED-MD macro window.
  - Enhanced: WTI price window + FRED-MD macro window + FinBERT sentiment window.
- Used the `mac_tf` Conda environment because it contains compatible `lightgbm`, `torch`, `sklearn`, `scipy`, and `matplotlib`.

Rebuild command:

```bash
conda run -n mac_tf python -u run_four_models_with_sentiment.py --epochs 25 --batch-size 64 --bootstrap 500
```

## Main outputs

- `four_model_sentiment_results/metrics_by_model.csv`
- `four_model_sentiment_results/sentiment_statistical_comparison.csv`
- `four_model_sentiment_results/four_model_sentiment_results.json`
- `four_model_sentiment_results/analysis.md`
- `four_model_sentiment_results/*_predictions.csv`
- `four_model_sentiment_results/metric_comparison.png`
- `four_model_sentiment_results/sentiment_delta_metrics.png`
- `four_model_sentiment_results/confusion_matrices_all_models.png`
- `four_model_sentiment_results/predicted_up_rate.png`

## High-level interpretation

The four-model integration does not support a broad claim that FinBERT sentiment consistently improves all models. CNN and BiLSTM show small accuracy gains, while LightGBM and RNN decline in accuracy on the shared test set. None of the McNemar paired tests are significant at the 5% level.

This is still useful for the final report: it creates a more honest and specific story. The earlier LightGBM-only sentiment notebook showed a small improvement, but the broader four-model rerun suggests the sentiment signal is fragile and model-dependent. That strengthens the discussion of limitations, class collapse, probability calibration, and why trading value is harder than classification accuracy.
