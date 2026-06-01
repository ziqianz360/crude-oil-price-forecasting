# Four-Model Sentiment Integration Results

## Setup

This experiment extends the FinBERT oil-news sentiment dataset to all four required model families: LightGBM, CNN, RNN, and BiLSTM. Each model is trained twice on the same chronological split:

- Baseline: WTI price window + FRED-MD macro window.
- Enhanced: WTI price window + FRED-MD macro window + FinBERT sentiment window.

The train/validation/test sample counts are 3096/527/386. The baseline input shape is [30, 32]; the enhanced input shape is [30, 33]. Metrics are evaluated on the shared test set.

## Metrics

| Model | Feature set | Accuracy | Precision | Recall | F1 | AUC | Brier | Predicted up rate | TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | Price+Macro | 0.5544 | 0.5818 | 0.6154 | 0.5981 | 0.5579 | 0.2536 | 0.5699 | 86/92/80/128 |
| LightGBM | Price+Macro+Sentiment | 0.5181 | 0.5775 | 0.3942 | 0.4686 | 0.5394 | 0.2608 | 0.3679 | 118/60/126/82 |
| CNN | Price+Macro | 0.5311 | 0.5370 | 0.9423 | 0.6841 | 0.4690 | 0.2594 | 0.9456 | 9/169/12/196 |
| CNN | Price+Macro+Sentiment | 0.5389 | 0.5389 | 1.0000 | 0.7003 | 0.4632 | 0.2533 | 1.0000 | 0/178/0/208 |
| RNN | Price+Macro | 0.5389 | 0.5472 | 0.8365 | 0.6616 | 0.5101 | 0.2497 | 0.8238 | 34/144/34/174 |
| RNN | Price+Macro+Sentiment | 0.5104 | 0.5438 | 0.5673 | 0.5553 | 0.4977 | 0.2510 | 0.5622 | 79/99/90/118 |
| BiLSTM | Price+Macro | 0.5389 | 0.5389 | 1.0000 | 0.7003 | 0.4980 | 0.2491 | 1.0000 | 0/178/0/208 |
| BiLSTM | Price+Macro+Sentiment | 0.5440 | 0.5435 | 0.9615 | 0.6944 | 0.4804 | 0.2500 | 0.9534 | 10/168/8/200 |

## Statistical Comparison

The paired comparison uses the same test dates for baseline and sentiment-enhanced predictions. McNemar's exact test compares days where one version is correct and the other is wrong. A small p-value would suggest that the two paired classifiers differ beyond random disagreement. Bootstrap confidence intervals are saved in `four_model_sentiment_results.json`.

| Model | Delta accuracy | Delta F1 | Delta AUC | Delta Brier | McNemar p | Baseline wrong / Sentiment correct | Baseline correct / Sentiment wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | -0.0363 | -0.1296 | -0.0184 | +0.0072 | 0.2391 | 54 | 68 |
| CNN | +0.0078 | +0.0162 | -0.0058 | -0.0061 | 0.6636 | 12 | 9 |
| RNN | -0.0285 | -0.1063 | -0.0124 | +0.0013 | 0.3291 | 47 | 58 |
| BiLSTM | +0.0052 | -0.0059 | -0.0176 | +0.0008 | 0.8145 | 10 | 8 |

## Bootstrap Uncertainty

Each entry reports the mean bootstrap delta and the 95% percentile interval. Intervals that include zero should be treated as inconclusive.

| Model | Delta accuracy 95% CI | Delta F1 95% CI | Delta AUC 95% CI |
|---|---:|---:|---:|
| LightGBM | -0.0366 [-0.0946, +0.0195] | -0.1306 [-0.1882, -0.0708] | -0.0195 [-0.0691, +0.0265] |
| CNN | +0.0079 [-0.0155, +0.0337] | +0.0163 [+0.0009, +0.0351] | -0.0072 [-0.0327, +0.0177] |
| RNN | -0.0286 [-0.0817, +0.0181] | -0.1067 [-0.1516, -0.0625] | -0.0124 [-0.0448, +0.0189] |
| BiLSTM | +0.0045 [-0.0169, +0.0273] | -0.0064 [-0.0213, +0.0076] | -0.0179 [-0.0797, +0.0472] |

## Interpretation

The largest accuracy improvement comes from CNN with a delta of +0.0078. The largest F1 improvement comes from CNN with a delta of +0.0162. Positive delta Brier is worse because Brier score is an error metric; negative delta Brier means sentiment improved probability calibration. None of the McNemar tests are significant at the 5% level, so the paired test does not support a strong claim that FinBERT sentiment changed classification accuracy on this test set.

These results should be read as an incremental-signal test rather than a market-efficiency claim. If sentiment improves recall or F1 but worsens Brier or produces a skewed predicted-up rate, it may help classification while still being difficult to trade. The final report should connect this directly to the strategy result: economic value depends on calibrated probabilities and balanced signals, not only directional accuracy.

## Generated Figures

- `metric_comparison.png`: baseline versus sentiment accuracy, F1, and AUC.
- `sentiment_delta_metrics.png`: enhanced-minus-baseline deltas by model.
- `confusion_matrices_all_models.png`: all model confusion matrices.
- `predicted_up_rate.png`: class-balance diagnostic.
