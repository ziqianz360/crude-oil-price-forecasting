#!/usr/bin/env python3
"""Build the long final VIP report draft.

The report is designed to be approximately 15-18 pages once opened in Word or
Google Docs, depending on pagination settings. It uses all-black fonts, includes
the four-model sentiment integration results, and follows the final report
requirements section by section.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_submission"
RESULTS = OUT / "four_model_sentiment_results"
DOCX_OUT = OUT / "final_report_15_18_pages.docx"
MD_OUT = OUT / "final_report_15_18_pages.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x: str | float, digits: int = 4) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def pct(x: str | float, digits: int = 2) -> str:
    try:
        return f"{100 * float(x):.{digits}f}%"
    except Exception:
        return str(x)


def load_data() -> dict:
    return {
        "metrics": read_csv(RESULTS / "metrics_by_model.csv"),
        "comparison": read_csv(RESULTS / "sentiment_statistical_comparison.csv"),
        "results": read_json(RESULTS / "four_model_sentiment_results.json"),
        "strategy": read_csv(OUT / "strategy_summary.csv"),
        "old_sentiment": read_csv(OUT / "sentiment_experiment.csv"),
        "metadata": read_json(ROOT / "vip_dataset_oil_with_sentiment" / "metadata.json"),
    }


def markdown_table(rows: list[dict[str, str]], headers: list[str]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    return "\n".join(out)


def make_report_markdown(data: dict) -> str:
    metadata = data["metadata"]
    macro_features = ", ".join(metadata["macro_features"])

    metrics_rows = []
    for row in data["metrics"]:
        metrics_rows.append(
            {
                "Model": row["model"],
                "Feature set": row["feature_set"],
                "Accuracy": fmt(row["accuracy"]),
                "Precision": fmt(row["precision"]),
                "Recall": fmt(row["recall"]),
                "F1": fmt(row["f1"]),
                "AUC": fmt(row["auc"]),
                "Pred up": fmt(row["predicted_up_rate"]),
                "TN/FP/FN/TP": f"{row['tn']}/{row['fp']}/{row['fn']}/{row['tp']}",
            }
        )

    comp_rows = []
    for row in data["comparison"]:
        comp_rows.append(
            {
                "Model": row["model"],
                "Delta accuracy": fmt(row["delta_accuracy"]),
                "Delta F1": fmt(row["delta_f1"]),
                "Delta AUC": fmt(row["delta_auc"]),
                "McNemar p": fmt(row["mcnemar_p_value"]),
                "Sentiment-only wins": row["base_wrong_enh_correct"],
                "Baseline-only wins": row["base_correct_enh_wrong"],
            }
        )

    bootstrap_rows = []
    for model, payload in data["results"]["models"].items():
        boot = payload["bootstrap"]
        bootstrap_rows.append(
            {
                "Model": model,
                "Accuracy delta 95% CI": f"{boot['delta_accuracy']['mean']:+.4f} [{boot['delta_accuracy']['ci_low']:+.4f}, {boot['delta_accuracy']['ci_high']:+.4f}]",
                "F1 delta 95% CI": f"{boot['delta_f1']['mean']:+.4f} [{boot['delta_f1']['ci_low']:+.4f}, {boot['delta_f1']['ci_high']:+.4f}]",
                "AUC delta 95% CI": f"{boot['delta_auc']['mean']:+.4f} [{boot['delta_auc']['ci_low']:+.4f}, {boot['delta_auc']['ci_high']:+.4f}]",
            }
        )

    return f"""# Forecasting the Daily Direction of WTI Crude Oil Prices

Final VIP project report draft

## Executive Summary

This report studies a short-horizon forecasting problem: predicting whether the daily WTI crude oil price will move up or down on the next trading day. The target is direction rather than price level because trading and risk-management decisions often depend first on the sign of the expected move. A trader can translate an up/down forecast into long, short, or flat exposure, while a risk manager can use the same signal to decide whether existing oil-linked exposure should be reduced, hedged, or monitored more closely.

The project compares four forecasting models: LightGBM, a convolutional neural network (CNN), a recurrent neural network (RNN), and a bidirectional long short-term memory network (BiLSTM). All models use a rolling 30-day window of WTI price information and selected FRED-MD macroeconomic variables. The final extension adds one alternative dataset, FinBERT sentiment from oil-related financial news, and one investment strategy, a volatility-targeted directional strategy based on LightGBM probability forecasts.

The main finding is deliberately cautious. The baseline models produce only modest predictive power, which is consistent with the difficulty of daily financial direction forecasting. The FinBERT sentiment extension is informative but fragile: it improves CNN and BiLSTM accuracy slightly on the shared sentiment test set, but it does not improve all models and none of the paired McNemar tests are statistically significant at the 5% level. The trading strategy further shows that forecast metrics and economic value are different standards. The volatility-targeted strategy reduced drawdown relative to buy-and-hold, but it still generated a negative Sharpe ratio and mostly long exposure.

The report therefore frames the project as a learning exercise in building a complete forecasting pipeline: data alignment, leakage control, model comparison, alternative-data integration, statistical testing, and backtesting. Rather than claiming that one model solves oil forecasting, the report emphasizes the trade-offs and failure modes that became visible through implementation.

## 1. Introduction and Motivation

Crude oil is one of the most important traded commodities in the global economy. WTI crude oil prices respond to supply conditions, inventories, interest rates, exchange rates, geopolitical risk, risk appetite, and expectations about real economic activity. Because the price process reacts to many overlapping sources of information, predicting exact daily price levels is extremely difficult. In a trading or risk-management setting, however, the direction of the move is often the first question. A correct directional forecast can support position-taking even when the exact price level is uncertain.

This project focuses on the binary classification task: predict whether tomorrow's WTI price will be higher than today's price. The choice of a direction target changes the modeling objective. Instead of minimizing price-level error, the models are evaluated by classification metrics such as accuracy, precision, recall, F1-score, AUC, and confusion matrices. This makes the evaluation more closely connected to decisions such as going long, going short, or remaining flat.

Macroeconomic features are included because oil prices are not driven only by their own past values. Real activity variables may proxy for demand conditions. Interest rates and credit spreads may reflect financing conditions and risk appetite. Exchange rates can influence dollar-denominated commodity prices. Equity market variables and consumer sentiment may capture broader expectations about growth and risk. The report uses selected FRED-MD variables because they provide a structured, publicly available macroeconomic feature set.

The final project objective is to compare four model families and then evaluate one alternative data source and one investment strategy. The four models are LightGBM, CNN, RNN, and BiLSTM. The alternative data source is FinBERT sentiment from oil-related financial news. The investment strategy is a volatility-targeted directional strategy using LightGBM forecast probabilities. These components illustrate different trade-offs: interpretability versus flexibility, sequence modeling versus overfitting risk, statistical forecast quality versus trading value, and traditional macro data versus noisy alternative data.

## 2. Data Sources

The baseline dataset combines WTI crude oil prices and selected FRED-MD macroeconomic variables. The WTI series provides the target and lagged price information. The FRED-MD variables provide macroeconomic context. The final sentiment experiment adds financial-news sentiment generated by FinBERT, a transformer model adapted for financial text.

The macro feature list used in the sentiment pipeline is:

{macro_features}

These variables can be grouped into several economic categories. Real activity and trade variables, such as real personal income, manufacturing and trade sales, industrial production, and trade employment, are connected to aggregate demand and business-cycle conditions. Credit and financial variables, such as business loans, the S&P 500, the S&P price-earnings ratio, the federal funds rate, Treasury yields, AAA and BAA yields, and yield spreads, summarize monetary conditions and risk premia. Exchange-rate variables capture the value of the dollar against major currencies. Producer price and consumer sentiment variables capture price pressure and expectations. These categories are relevant because oil is both a physical commodity and a financial asset.

The macro variables were not selected randomly. The goal was to cover several mechanisms through which oil prices may respond to the broader economy. Industrial production and trade variables relate to expected petroleum demand. Interest-rate variables summarize the stance of monetary policy and the discount-rate environment. Credit spreads and corporate yields proxy for stress in financial markets, which can affect commodity risk appetite. Exchange rates matter because crude oil is priced in U.S. dollars; dollar strength can reduce purchasing power for non-U.S. buyers and change commodity allocation decisions. Equity-market valuation variables may capture broad investor sentiment and growth expectations. Consumer sentiment is included because it may anticipate consumption and travel behavior, which are connected to energy demand.

One practical issue is that monthly macroeconomic variables are much slower than daily futures prices. The report therefore treats macro features as state variables rather than high-frequency trading signals. They provide background conditions that may shape the direction of oil prices, but they are not expected to explain every daily movement. This distinction matters for interpretation. If the macro variables dominate feature importance, that does not mean macro data perfectly predict daily oil changes. It means the model often finds more stable signal in the macro background than in noisy price or sentiment features.

The alternative dataset is constructed from oil-related financial news. The workflow filters a broader financial-news dataset for oil relevance, applies FinBERT sentiment scoring, aggregates daily sentiment features, and aligns those features with the WTI and macro pipeline. The sentiment metadata include `sentiment_mean`, `sentiment_volatility`, `news_count`, `positive_mean`, `negative_mean`, `bullish_ratio`, and `news_volume`. In the enhanced modeling dataset, sentiment is added to the rolling window so the models can learn whether recent news tone is informative for next-day direction.

The sentiment variables have a different interpretation from the macro variables. They are closer to market attention and narrative. A negative news day may reflect concerns about demand, inventory builds, recession risk, geopolitical events, or falling prices. A positive news day may reflect stronger demand expectations, supply disruptions, or bullish market commentary. Because the news filter is keyword-based, the sentiment data may still contain imperfectly oil-specific articles. This creates noise, but it also reflects a realistic alternative-data challenge: useful information rarely arrives in a clean econometric format.

The alternative-data motivation is related to Yu, Hao, Wu, Zhao, and Wang (2023), who study whether satellite images of container ports can predict global stock returns. Their paper is not about crude oil directly, but it is highly relevant because it demonstrates why investors use alternative data: timely information about real activity may arrive before official macroeconomic releases. In their setting, port-container activity is a physical proxy for trade and economic conditions. In this project, news sentiment is a textual proxy for market information and expectations. Both approaches attempt to extract a signal that is not fully captured by lagged price history.

## 3. Target Construction and Preprocessing

The binary target is the next-day direction of WTI. For date t, the label equals 1 if the WTI price on date t+1 is greater than the WTI price on date t, and 0 otherwise. This target is simple, but its timing is crucial. The feature window for date t contains only information available up to date t. The next day's price is used only to define the label, not as an input. This protects the forecasting exercise from lookahead bias.

Each sample uses a 30-day rolling lookback window. For prices, the window captures recent price history. For macro variables, the window captures recent aligned macro conditions. For sentiment, the enhanced dataset adds a sentiment channel aligned with the same window structure. The baseline sentiment experiment has input shape [30, 32], representing one price channel and 31 macro channels. The enhanced experiment has input shape [30, 33], adding the sentiment channel.

The FRED-MD dataset includes transformation codes, commonly called t-codes. These transformations are applied before modeling to make series more comparable and, for many variables, closer to stationary. The implemented t-codes include level, first difference, second difference, log, log first difference, log second difference, and percentage change. A level transformation leaves a series as reported. A first difference uses the change from the previous period. A log transformation compresses scale differences for positive series. A log first difference approximates a growth rate. Percentage change measures relative change directly. These transformations are important because macro variables differ widely in units and persistence.

The reason for using transformations is not cosmetic. Many macroeconomic series trend over time. If a model receives trending levels directly, it may learn the date range or regime rather than an economically meaningful relationship. For example, an industrial production index and an interest-rate spread have very different statistical behavior. The production index may need a growth-rate transformation, while a spread can often remain in levels. FRED-MD's t-code system provides a consistent rule for these transformations. This helps make the preprocessing pipeline explainable and reduces the temptation to choose transformations after seeing model performance.

The rolling-window setup also deserves emphasis. Each sample contains a matrix of 30 daily observations by feature channels. For the baseline sentiment experiment, those channels are price plus 31 macro variables. For the enhanced experiment, a sentiment channel is added. The neural models receive the window as a sequence. LightGBM receives a flattened representation. These are different views of the same information. The sequence models preserve ordering explicitly, while LightGBM relies on the lag structure encoded by separate flattened columns.

Macroeconomic reporting timing is also important. Many macro variables are released monthly and may be revised. The pipeline shifts macro variables by one month before aligning them with daily WTI observations. This one-month reporting lag is a practical guard against using information that would not yet have been known to a trader on the forecast date. After the shift, monthly values are mapped to daily trading dates and forward-filled. This creates a daily feature matrix while preserving the idea that macro information updates less frequently than prices.

The data are split chronologically. In the sentiment experiment, the training period contains 3,096 samples from 2008-01-02 to 2019-12-31, the validation period contains 527 samples from 2020-01-01 to 2021-12-31, and the test period contains 386 samples from 2022-01-03 to 2023-06-15. Shuffling is avoided because time-series observations are ordered. If future observations were mixed into training folds, validation and test metrics would overstate out-of-sample performance.

Scaling is also handled carefully. Standardization is fit on the training data only and then applied to validation and test data. Fitting a scaler on the full dataset would leak future distributional information into the training process. This is especially important in financial time series because the distribution of returns and macro conditions can shift across regimes.

The validation set plays two roles. First, it provides a check on model selection before the final test period. Second, it preserves the principle that the test set should represent genuinely unseen data. In a perfect extension of this project, thresholds for the investment strategy would also be tuned only on the validation set. The current strategy uses fixed thresholds, which keeps the rule transparent but leaves room for improvement.

## 4. Modeling Framework

The four required models represent four different modeling families. LightGBM is a tree-based gradient boosting model. CNN, RNN, and BiLSTM are neural network sequence models. Each model is trained on the same train/validation/test structure for the sentiment experiment so that the alternative-data comparison is paired across the same test dates.

LightGBM is useful as a strong tabular baseline. It can model nonlinear interactions without requiring the same amount of data as deep neural networks. Because the rolling windows are flattened into a feature matrix, LightGBM treats lagged price, macro, and sentiment features as tabular predictors. Its advantages are speed, robustness, and feature-importance diagnostics. Its limitations are that it does not explicitly model temporal order once the sequence is flattened and may still overfit noisy financial features.

The LightGBM implementation follows the structure of the sentiment notebook: binary objective, gradient boosting decision trees, learning rate 0.05, 31 leaves, feature fraction 0.9, bagging fraction 0.8, bagging frequency 5, random seed 42, and 200 boosting rounds. The baseline model is trained on the flattened price and macro blocks, and the enhanced model adds the flattened sentiment block. This design makes the four-model sentiment experiment directly connected to the work already developed in the project.

The CNN model treats the 30-day window as a short sequence and uses convolutional filters to detect local temporal patterns. This can be useful if short bursts, reversals, or local patterns in price and macro features are predictive. The limitation is that daily oil direction signals are weak, and convolutional filters may learn patterns that do not generalize.

The CNN implementation uses one-dimensional convolutions across the time dimension. Conceptually, the filters scan the 30-day window for local patterns. These might include short-term momentum, reversal, or changes in macro/sentiment conditions. In practice, the CNN results show class imbalance, especially in the enhanced version. This indicates that the CNN learned a decision rule that strongly favors up predictions. That outcome is useful diagnostically because it shows why confusion matrices are necessary.

The RNN model processes the sequence step by step. Conceptually, this is natural for time-series data because the hidden state updates as the model moves through the 30-day window. However, simple RNNs can be hard to train and may struggle with noisy inputs or longer-range dependencies. In this project, the RNN is useful as a transparent sequence baseline rather than as the most sophisticated neural model.

The RNN implementation uses a small hidden size to reduce overfitting. The model reads the feature channels day by day and uses the final hidden state for classification. Because the sample size is modest and the signal is weak, the RNN does not have a large advantage over simpler models. Its value in the report is comparative: it shows what happens when the model is forced to process the data as a sequence rather than as a flattened tabular input.

The BiLSTM model uses gated recurrent units with bidirectional processing within the historical window. The bidirectional design does not use future labels; it only processes the available 30-day input window in both directions. The LSTM gates can help preserve information across the window, but the model has more parameters and therefore greater overfitting risk. In financial data, extra flexibility can be a weakness when the signal-to-noise ratio is low.

The BiLSTM is the most flexible neural sequence model in the project. It can combine information from the beginning and end of the lookback window before making a prediction. In applications with strong sequence structure, this can be powerful. In this project, the BiLSTM results again reveal the difficulty of daily direction prediction. The model achieves reasonable F1 because it captures many up days, but it remains biased toward predicting up. This is a reminder that model complexity does not automatically solve weak-signal forecasting problems.

## 5. Evaluation Metrics

The report uses several classification metrics because no single metric fully describes model behavior. Accuracy is the share of correct predictions. Precision measures how often predicted up days are actually up. Recall measures how many actual up days are captured. F1-score balances precision and recall. AUC evaluates probability ranking quality without fixing a single threshold. The Brier score measures probability calibration error, where lower is better. Confusion matrices reveal whether a model is predicting both classes or collapsing toward one side.

Class balance is especially important. In the shared sentiment test set, the actual up rate is approximately 0.539. A model that predicts up almost every day can achieve an accuracy near the up rate and a high recall, but it has no useful ability to identify down days. This is why balanced accuracy, confusion matrices, and predicted-up-rate diagnostics are needed in addition to plain accuracy.

For example, a model with perfect recall for up days may still fail as a trading signal if it almost never predicts down. Such a model would look attractive under recall but would not support a two-sided strategy. This issue appears in the CNN and BiLSTM diagnostics. The report therefore distinguishes statistical accuracy from decision usefulness. A classification model should be judged not only by whether it gets many labels correct, but also by whether its predictions are balanced, calibrated, and economically actionable.

For the sentiment comparison, each model is trained twice: once with price and macro variables and once with price, macro, and sentiment. Because both versions are evaluated on the same test dates, the comparison is paired. The report uses McNemar's exact test to compare whether one version is correct on days where the other version is wrong. Bootstrap confidence intervals are also computed for accuracy, F1, and AUC deltas. These statistical checks prevent overinterpreting small metric differences.

## 6. Baseline Four-Model Results With Sentiment Integration

The table below reports the main test metrics for each model and feature set. The baseline feature set is price plus macro. The enhanced feature set adds FinBERT sentiment.

{markdown_table(metrics_rows, ["Model", "Feature set", "Accuracy", "Precision", "Recall", "F1", "AUC", "Pred up", "TN/FP/FN/TP"])}

Several patterns stand out. LightGBM has the best baseline AUC among the four models, with AUC of 0.5579 and accuracy of 0.5544. This supports the idea that a tree-based tabular model remains a strong practical baseline. However, adding sentiment to LightGBM reduces accuracy to 0.5181 and F1 to 0.4686 on the shared test set. This does not mean sentiment is useless; it means that under this four-model rerun and feature construction, the sentiment channel does not improve LightGBM out-of-sample classification.

The LightGBM result is important because it differs from the earlier single-notebook sentiment proof of concept, where adding sentiment slightly improved LightGBM accuracy, F1, and AUC. The difference comes from implementation choices and the fact that the broader experiment standardizes the comparison across all four models. In the final report, this should not be treated as a contradiction to hide. It should be treated as evidence that small financial forecasting improvements are sensitive to experimental setup. That is a realistic and valuable lesson.

The CNN and BiLSTM models show small accuracy gains from sentiment. CNN accuracy rises from 0.5311 to 0.5389, while BiLSTM accuracy rises from 0.5389 to 0.5440. These changes are small. The CNN enhanced model predicts up on all test observations, producing perfect recall but no ability to predict down days. BiLSTM remains heavily biased toward predicting up. Therefore, the apparent accuracy gains are not enough by themselves to claim a stronger signal.

The RNN model declines with sentiment. Its baseline accuracy is 0.5389 and its enhanced accuracy is 0.5104. The enhanced RNN is more balanced than the baseline in terms of predicted-up rate, but the metric decline suggests that the added sentiment channel may introduce noise or change the learned decision boundary in an unhelpful way.

## 7. Statistical Results for the Sentiment Experiment

The table below reports enhanced-minus-baseline differences and paired McNemar tests.

{markdown_table(comp_rows, ["Model", "Delta accuracy", "Delta F1", "Delta AUC", "McNemar p", "Sentiment-only wins", "Baseline-only wins"])}

None of the McNemar p-values are below 0.05. Therefore, the paired classification tests do not provide statistical evidence that adding FinBERT sentiment significantly changes accuracy for any of the four models on this test set. This is important for the report because it prevents the conclusion from overstating small metric movements.

The bootstrap intervals tell the same story for accuracy and AUC. The intervals for delta accuracy include zero for all four models. The intervals for delta AUC also include zero for all four models. Some F1 intervals do not include zero, but these changes must be interpreted together with class balance. For example, a model can improve or preserve F1 by predicting many up days when the test set has more up days than down days. That does not necessarily mean the model is better for trading.

{markdown_table(bootstrap_rows, ["Model", "Accuracy delta 95% CI", "F1 delta 95% CI", "AUC delta 95% CI"])}

The overall conclusion is that the FinBERT sentiment signal is fragile and model-dependent. It is not a universal improvement. The earlier LightGBM-only sentiment notebook showed a small improvement in accuracy, F1, and AUC, but the broader four-model experiment gives a more conservative result. This is valuable because it shows how a promising alternative dataset can look helpful in one setup and less reliable when evaluated more broadly.

This is also why the report should avoid language such as "sentiment improves forecasting" without qualification. A more accurate statement is: "FinBERT sentiment provides an additional information channel, but its observed value is model-dependent and statistically inconclusive in the shared four-model test." That statement is less dramatic, but it is stronger academically because it matches the evidence.

## 8. Alternative Dataset Discussion

Alternative data are attractive because they may capture information that is not present in price history or official macro releases. The satellite-container paper by Yu et al. (2023) is a good example. The authors use Sentinel-2 imagery of global container ports to extract container activity and forecast global stock returns. Their economic argument is that port activity reflects real trade and production conditions. Because satellite imagery can be available quickly, it may provide a timelier signal than official macroeconomic data.

This project's news-sentiment data are different but conceptually related. News sentiment is not a direct physical measure of oil supply or demand. Instead, it measures textual tone around oil-related financial news. It may capture market concerns, narratives, and expectations. This can be useful because traders often react to news before slow-moving macro variables update. At the same time, sentiment can be noisy, redundant, or backward-looking if news articles mostly describe price moves that already happened.

The sentiment coverage pattern is also important. The metadata show train coverage of 35.0%, validation coverage of 78.7%, and test coverage of 95.3%. This means sentiment is much more complete in the later period than in the earlier period. A model trained on sparse early sentiment observations may not learn the same relationship that appears in the more complete test period. This is a structural limitation of the alternative dataset.

The feature-importance results from the earlier LightGBM-only sentiment notebook also suggest caution. Macro variables account for most feature importance, while sentiment contributes a small share. That is consistent with the idea that sentiment is an incremental signal rather than the core driver. In the final report, this should be framed as a realistic finding: alternative data may help, but integration quality, timing, coverage, and model choice matter.

There is a broader methodological point here. Alternative data should not be evaluated only by whether it sounds sophisticated. It should be evaluated by whether it improves out-of-sample forecasts after controlling for existing information. In this project, sentiment is tested against a price-plus-macro baseline. That baseline is already informative. If sentiment adds little, one explanation is that the useful information in news is already reflected in prices or macro-financial variables. Another explanation is that the sentiment extraction is too noisy. A third explanation is that the relationship between news tone and next-day WTI direction changes across regimes.

## 9. Investment Strategy Design

The investment strategy converts LightGBM probability forecasts into trading positions. The rule is simple. If the predicted probability of an up day is greater than 0.51, the strategy takes a long position. If the probability is below 0.49, the strategy takes a short position. Otherwise, it remains flat. This creates a confidence band around 0.50 rather than trading every small probability difference.

The strategy also uses volatility targeting. Realized volatility is estimated using a 20-day lookback window. Position size is scaled toward a 20% annualized volatility target, with maximum leverage capped at 2.0. Transaction costs are included at 5 basis points per unit of turnover. This design is economically motivated: the same directional signal should receive smaller position size during volatile periods and larger position size during calmer periods, subject to the leverage cap.

The benchmark is buy-and-hold exposure to WTI over the same test period. This comparison is useful because it separates directional timing from simply being exposed to oil. A strategy should ideally improve return, reduce drawdown, improve Sharpe ratio, or some combination of those outcomes relative to the benchmark.

{markdown_table(data["strategy"], ["Approach", "Total Return", "Annualized Return", "Annualized Volatility", "Sharpe", "Max Drawdown", "Hit Rate", "Average Turnover"])}

The strategy total return is -12.12%, annualized return is -11.09%, annualized volatility is 21.14%, Sharpe ratio is -0.5245, and maximum drawdown is -21.28%. Buy-and-hold performs slightly worse on total return and drawdown but has a less negative Sharpe ratio. The strategy therefore reduces volatility and drawdown relative to buy-and-hold, but it does not create positive risk-adjusted performance.

The signal counts explain part of the problem. The strategy generated 252 long days, 0 short days, and 25 flat days. It almost never expresses a negative oil view. In practice, this means the strategy behaves like a volatility-scaled long strategy rather than a balanced directional strategy. This connects directly to the model diagnostics: high recall for up days does not imply useful two-sided trading information.

The strategy result also illustrates the difference between risk reduction and alpha generation. Volatility targeting can reduce realized volatility and drawdown by scaling exposure down in turbulent periods. That does not mean the direction signal is profitable. In the backtest, the strategy reduces maximum drawdown relative to buy-and-hold, but the Sharpe ratio remains negative. The model did not generate enough directional edge to overcome the adverse market period and transaction costs.

## 10. Strategy Improvement Based on the Alternative-Data Paper

Yu et al. (2023) motivate alternative data through timeliness and economic meaning. Their container measure is tied to physical trade activity, and their investment results are evaluated out of sample. The lesson for this project is not that oil-news sentiment should perform the same way. Instead, the lesson is that an alternative dataset should be evaluated by both forecasting value and economic value.

The current volatility-targeted strategy can be improved in three ways. First, probability calibration should be added before converting probabilities into trades. If the model's predicted probabilities are clustered around 0.50 or biased toward one side, fixed thresholds such as 0.51 and 0.49 may create unbalanced positions. Calibration methods such as Platt scaling or isotonic regression could be fit on the validation set.

Second, thresholds should be selected on validation data rather than chosen manually. A grid over long and short thresholds could optimize validation Sharpe, validation F1, or a combined objective that penalizes excessive turnover and class imbalance. The final test period should then be untouched until the end. This would make the trading rule more systematic.

Third, the strategy should include a no-trade region that reflects transaction costs and signal strength. If the model probability is only slightly above 0.50, the expected edge may not cover transaction costs. A wider confidence filter might trade less often but avoid weak signals. The trade-off is that fewer trades may reduce sample size and make performance more sensitive to a small number of events.

Fourth, the strategy could use probability-ranked position sizing rather than a hard long/flat/short rule. For example, exposure could increase gradually as the probability moves farther away from 0.50. This would reduce discontinuities around the thresholds. However, this improvement only helps if probabilities are calibrated. If the probability scale is not meaningful, a smoother position rule can still be misleading.

Fifth, the strategy could include a benchmark that uses the sentiment signal directly. For example, a simple sentiment filter could reduce long exposure on strongly negative news days or require agreement between model probability and sentiment direction. Such a rule would test whether the alternative dataset has economic value even when its classification effect is weak. This would be closer to the alternative-data spirit of Yu et al. (2023), where the data source is evaluated as an investment signal rather than only as a model input.

These improvements would make the strategy more consistent with the spirit of the alternative-data paper: the data source must be timely, the model must be evaluated out of sample, and the investment rule must show economic value after realistic frictions. In the current project, the backtest is best interpreted as a diagnostic. It shows that the forecasting pipeline can be connected to a trading rule, but it also shows that the rule needs better calibration before it can be considered economically useful.

## 11. Results Summary

The results can be summarized in four points. First, WTI daily direction is difficult to predict. Most metrics are close to the 0.50 boundary, and several models show class imbalance. This is not a failure of implementation; it is a realistic feature of short-horizon financial forecasting.

Second, LightGBM remains the most useful baseline model. It is fast, interpretable, and produces the strongest baseline AUC in the four-model sentiment experiment. This makes it a reasonable model for strategy construction and feature-importance analysis.

Third, FinBERT sentiment is not a consistent improvement across models. CNN and BiLSTM show small accuracy gains, while LightGBM and RNN decline. None of the McNemar tests are significant at the 5% level. The correct interpretation is that sentiment may contain some information, but the signal is fragile and sensitive to model architecture, class balance, and feature construction.

Fourth, trading performance is a stricter test than classification performance. The volatility-targeted LightGBM strategy does not generate positive Sharpe, even though the forecasting pipeline produces nontrivial classification metrics. This distinction is central to the final project. A model can appear useful statistically but still fail economically if probabilities are poorly calibrated or positions are unbalanced.

## 12. Challenges and Lessons Learned

The first challenge was avoiding data leakage. Time-series forecasting requires strict chronological thinking. Macro variables must be shifted to reflect reporting delays. Scaling must be fit on training data only. Validation and test periods must remain in the future relative to training. These details are easy to miss but can completely change reported performance.

The second challenge was integrating data sources with different frequencies. WTI prices are daily, FRED-MD variables are monthly, and news sentiment is irregular. Aligning these sources required assumptions about forward filling, missing sentiment days, and rolling windows. The final report should be honest that these choices affect results.

The third challenge was model instability. Neural networks can collapse toward one class, especially when the target is noisy and the sample is not large. This happened in parts of the CNN and BiLSTM results, where predicted-up rates were very high. This taught an important lesson: high recall and high F1 can sometimes reflect class imbalance rather than genuine forecasting skill.

The fourth challenge was connecting forecasts to trading. The strategy made the project more realistic because it forced the predictions to face transaction costs, position sizing, and drawdowns. The negative Sharpe ratio is not a result to hide. It is evidence that economic evaluation is harder than classification evaluation.

## 13. Limitations

Several limitations remain. The first is test-window inconsistency across earlier notebooks and the final sentiment integration. The original four-model notebooks used a later out-of-sample period, while the sentiment experiment uses 2022-01-03 to 2023-06-15. The long report uses the shared sentiment test split for the final four-model sentiment comparison, but it should acknowledge that earlier results are not perfectly comparable.

The second limitation is the sentiment dataset itself. Coverage is uneven over time, and text sentiment may be noisy. Some articles may describe events that are already reflected in prices. Some news may be macro-financial rather than oil-specific even after keyword filtering. FinBERT probabilities are also model outputs, not ground-truth measures of market expectations.

The third limitation is limited hyperparameter tuning. The models use reasonable architectures and parameters based on the existing notebooks, but a full search over neural network architecture, regularization, thresholds, and calibration methods was beyond the scope of this phase. Better tuning could change results.

The fourth limitation is strategy simplicity. The current strategy uses fixed probability thresholds and a volatility target. It does not calibrate probabilities, optimize thresholds on validation data, model slippage dynamically, or test robustness across multiple market regimes. Therefore, it should be interpreted as a first trading experiment rather than a final investment product.

## 14. Future Work

Future work should first harmonize all models and datasets on one final test window. This would remove ambiguity from cross-notebook comparisons. The same dates, same target construction, and same feature definitions should be used for every model.

Second, probability calibration should be added. The strategy depends on probabilities, not just class labels. A model with useful ranking ability can still produce poorly calibrated probabilities. Calibration on the validation set could improve threshold-based trading decisions.

Third, threshold sensitivity should be tested. Instead of fixed 0.51 and 0.49 thresholds, the report could evaluate a grid of long and short thresholds. The final selected thresholds should be chosen using validation data only and then evaluated once on the test set.

Fourth, additional benchmarks should be included. A simple always-long benchmark, buy-and-hold benchmark, confidence-filter strategy, and possibly a no-trade benchmark would make the economic analysis stronger. These would help determine whether the model adds value beyond simple oil exposure.

Fifth, alternative datasets could be expanded. The satellite-container paper suggests that physical activity data can be economically meaningful. For oil specifically, future alternative datasets might include shipping indicators, inventory surprises, refinery utilization, tanker traffic, or commodity news sentiment from more specialized sources. These may be more directly tied to oil fundamentals than broad financial news.

Sixth, the project could add a more formal economic evaluation framework. Instead of reporting one backtest, future work could report turnover-adjusted returns, downside deviation, Sortino ratio, exposure by regime, and performance during high-volatility months. The strategy could also be tested with different transaction cost assumptions. This would make the investment analysis more robust and would show whether the strategy is sensitive to small changes in implementation.

Seventh, the project could separate model evaluation into directional ranking and threshold classification. A model with AUC above 0.50 may rank days somewhat usefully even if the 0.50 threshold gives poor labels. In that case, the problem is not necessarily that the model has no information; it may be that the threshold and calibration are weak. This distinction is important for investment strategies because positions usually depend on probability strength, not only on hard class labels.

## Appendix A. Reproducibility Notes

The four-model sentiment experiment is implemented in `run_four_models_with_sentiment.py`. The script loads the saved sentiment datasets from `vip_dataset_oil_with_sentiment`, trains each model on the baseline and enhanced feature sets, writes prediction-level CSV files, computes classification metrics, runs McNemar tests, and bootstraps metric deltas. The main output folder is `final_submission/four_model_sentiment_results`.

The successful execution environment was the `mac_tf` Conda environment. This matters because the system Python installation had a LightGBM OpenMP architecture mismatch. The reproducible command is: `conda run -n mac_tf python -u run_four_models_with_sentiment.py --epochs 25 --batch-size 64 --bootstrap 500`. Recording this environment detail is important because final results should be traceable.

The report builder is implemented in `build_long_final_report.py`. It reads the generated CSV and JSON outputs, writes a Markdown report, and builds a DOCX report with all-black fonts. The report figures are pulled from the modeling output folder and the existing strategy assets. This makes the report reproducible from the saved modeling outputs.

## Appendix B. How to Read the Confusion Matrices

Each confusion matrix has four entries: true negatives, false positives, false negatives, and true positives. In this project, the negative class is a down day and the positive class is an up day. A true positive means the model predicted up and the price moved up. A false positive means the model predicted up but the price moved down. A true negative means the model predicted down and the price moved down. A false negative means the model predicted down but the price moved up.

Confusion matrices are especially helpful here because several models have high predicted-up rates. For example, a model can have high recall if it predicts almost every day as up, but this comes at the cost of many false positives. A trading strategy based on such a model may hold long exposure too often. This is why the predicted-up-rate figure is included with the metric plots.

## Appendix C. Report Storyline for the PowerPoint

The final PowerPoint should compress the report into five slides. Slide 1 should introduce the problem: daily WTI direction prediction using four models, one alternative dataset, and one strategy. Slide 2 should explain the leakage-aware pipeline: next-day labels, 30-day windows, FRED-MD transformations, one-month macro lag, chronological splits, and train-only scaling. Slide 3 should compare the four models and show that performance is modest. Slide 4 should present the sentiment integration and statistical tests, emphasizing that the effect is fragile and not significant. Slide 5 should summarize the strategy result, lessons learned, and next steps.

The requested visual style is `blue-professional` from the beautiful-html-templates repository. For PowerPoint mode, this means a warm cream background, black main text, cobalt blue accents, modern sans-serif typography, and restrained layouts. The report itself should remain all black, but the presentation can use the blue professional system.

## 15. Conclusion

This project built an end-to-end pipeline for forecasting the daily direction of WTI crude oil prices. It constructed a leakage-aware target, aligned daily price data with monthly macro variables, added an alternative news-sentiment dataset, trained four model families, evaluated statistical performance, and connected forecasts to an investment strategy.

The final results are nuanced. LightGBM is the strongest practical baseline. Neural sequence models are useful for comparison but can collapse toward one class. FinBERT sentiment is an interesting alternative dataset, but the four-model experiment does not show a consistent or statistically significant improvement. The volatility-targeted strategy demonstrates that trading value is harder to achieve than classification accuracy.

The main learning is that AI and machine learning can structure the forecasting problem and reveal possible signals, but careful evaluation is essential. In financial forecasting, small improvements can disappear across models, and apparent classification gains may not survive economic testing. The value of the project is therefore not a single winning model. It is the complete workflow and the lessons learned about data timing, model comparison, alternative data, uncertainty, and trading implementation.

## References

Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv preprint arXiv:1908.10063.

Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291-311.

Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. Journal of Finance, 25(2), 383-417.

Grossman, S. J., and Stiglitz, J. E. (1980). On the impossibility of informationally efficient markets. American Economic Review, 70(3), 393-408.

Hamilton, J. D. (2009). Causes and consequences of the oil shock of 2007-08. Brookings Papers on Economic Activity, 2009(1), 215-261.

Hochreiter, S., and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.

LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278-2324.

McCracken, M. W., and Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. Journal of Business and Economic Statistics, 34(4), 574-589.

Yu, H., Hao, X., Wu, L., Zhao, Y., and Wang, Y. (2023). Eye in outer space: Satellite imageries of container ports can predict world stock returns. Humanities and Social Sciences Communications, 10, Article 383. https://doi.org/10.1057/s41599-023-01891-9
"""


def setup_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    for style_name in ["Normal", "Title", "Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)

    doc.styles["Normal"].font.size = Pt(12)
    doc.styles["Title"].font.size = Pt(18)
    doc.styles["Heading 1"].font.size = Pt(14)
    doc.styles["Heading 2"].font.size = Pt(13)
    doc.styles["Heading 3"].font.size = Pt(12)


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 0, 0)


def add_table(doc: Document, rows: list[dict[str, str]], headers: list[str], font_size: int = 8) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0, 0, 0)
    for row in rows:
        cells = table.add_row().cells
        for i, header in enumerate(headers):
            cell = cells[i]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(row.get(header, "")))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)
            run.font.color.rgb = RGBColor(0, 0, 0)
    doc.add_paragraph()


def add_picture(doc: Document, path: Path, caption: str, width: float = 6.25) -> None:
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(caption)
    run.italic = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0, 0, 0)


def build_docx(markdown: str, data: dict) -> None:
    doc = Document()
    setup_doc(doc)

    lines = markdown.splitlines()
    current_table: list[str] = []

    def flush_table() -> None:
        nonlocal current_table
        if not current_table:
            return
        header = [h.strip() for h in current_table[0].strip("|").split("|")]
        rows = []
        for raw in current_table[2:]:
            vals = [v.strip() for v in raw.strip("|").split("|")]
            rows.append(dict(zip(header, vals)))
        add_table(doc, rows, header, font_size=7 if len(header) > 7 else 8)
        current_table = []

    title_done = False
    for line in lines:
        if line.startswith("|"):
            current_table.append(line)
            continue
        flush_table()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(stripped[2:])
            run.bold = True
            run.font.name = "Times New Roman"
            run.font.size = Pt(18)
            run.font.color.rgb = RGBColor(0, 0, 0)
            title_done = True
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=2)
        else:
            add_para(doc, stripped)
    flush_table()

    # Insert important figures near the end so they support the analysis without
    # interrupting the generated prose parser.
    doc.add_heading("Selected Figures", level=1)
    add_picture(doc, RESULTS / "metric_comparison.png", "Figure 1. Test metrics for baseline and sentiment-enhanced models.")
    add_picture(doc, RESULTS / "sentiment_delta_metrics.png", "Figure 2. Enhanced-minus-baseline metric deltas by model.")
    add_picture(doc, RESULTS / "confusion_matrices_all_models.png", "Figure 3. Confusion matrices for all four models.")
    add_picture(doc, RESULTS / "predicted_up_rate.png", "Figure 4. Predicted-up-rate diagnostic by model.")
    add_picture(doc, OUT / "assets" / "strategy_2.png", "Figure 5. Volatility-targeted strategy cumulative growth versus buy-and-hold.")

    doc.save(DOCX_OUT)


def main() -> None:
    data = load_data()
    markdown = make_report_markdown(data)
    MD_OUT.write_text(markdown, encoding="utf-8")
    build_docx(markdown, data)
    print(f"Wrote {MD_OUT}")
    print(f"Wrote {DOCX_OUT}")


if __name__ == "__main__":
    main()
