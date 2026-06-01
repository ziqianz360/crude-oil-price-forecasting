# Speaker Notes

## Slide 1
Introduce the project as next-day WTI direction prediction. Emphasize the four required models, the FinBERT alternative dataset, and the volatility-targeted strategy.

## Slide 2
Explain the leakage-aware pipeline: next-day labels, 30-day windows, FRED-MD t-code transformations, one-month macro lag, chronological splits, and train-only scaling.

## Slide 3
Present the new programming result: sentiment was integrated into all four models. The effect is mixed and model-dependent, not a universal improvement.

## Slide 4
Discuss statistical evidence. None of the McNemar tests are significant at 5%, and class-balance diagnostics show why some metrics can be misleading.

## Slide 5
Conclude with the trading lesson. Volatility targeting reduced some risk but did not create positive Sharpe; future work should focus on calibration, threshold selection, and stronger alternative data.
