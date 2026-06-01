#!/usr/bin/env python3
"""Build final VIP report assets from existing notebooks and saved results.

This script intentionally treats the current notebooks and saved outputs as the
source of truth. It consolidates metrics, validates saved arrays, extracts
existing figures, and writes a report draft in Markdown and DOCX form.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_submission"
ASSETS = OUT / "assets"

CORE_NOTEBOOKS = {
    "LightGBM": ROOT / "LightGBM_updated.ipynb",
    "CNN": ROOT / "CNN_updated.ipynb",
    "RNN": ROOT / "RNN_updated.ipynb",
    "BiLSTM": ROOT / "BiLSTM_updated.ipynb",
}

STRATEGY_NOTEBOOK = ROOT / "LightGBM_with_volatility_strategy.ipynb"
SENTIMENT_NOTEBOOK = ROOT / "train_with_sentiment.ipynb"
SENTIMENT_RESULTS = ROOT / "vip_dataset_oil_with_sentiment" / "final_results.json"


def read_notebook(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def notebook_text_outputs(path: Path) -> list[str]:
    texts: list[str] = []
    nb = read_notebook(path)
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            if "text" in out:
                texts.append("".join(out["text"]))
            data = out.get("data", {})
            if "text/plain" in data:
                texts.append("".join(data["text/plain"]))
    return texts


def extract_notebook_images(path: Path, prefix: str) -> list[Path]:
    """Extract PNG outputs from a notebook for reuse in the report/deck."""
    written: list[Path] = []
    nb = read_notebook(path)
    image_count = 0
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            png = data.get("image/png")
            if not png:
                continue
            image_count += 1
            target = ASSETS / f"{prefix}_{image_count}.png"
            target.write_bytes(base64.b64decode(png))
            written.append(target)
    return written


def parse_metric_block(texts: list[str]) -> dict[str, float]:
    combined = "\n".join(texts)
    metrics: dict[str, float] = {}
    patterns = {
        "accuracy": r"Accuracy:\s*([-+]?\d*\.?\d+)",
        "precision": r"Precision:\s*([-+]?\d*\.?\d+)",
        "recall": r"Recall:\s*([-+]?\d*\.?\d+)",
        "f1": r"F1-Score:\s*([-+]?\d*\.?\d+)",
        "auc": r"ROC-AUC:\s*([-+]?\d*\.?\d+)",
    }
    for key, pattern in patterns.items():
        matches = re.findall(pattern, combined)
        if matches:
            metrics[key] = float(matches[-1])
    return metrics


def parse_best_params(texts: list[str]) -> str:
    combined = "\n".join(texts)
    matches = re.findall(r"Best Parameters Found:\s*(\{[^\n]+\})", combined)
    return matches[-1] if matches else "See notebook"


def parse_strategy(texts: list[str]) -> tuple[dict[str, float], dict[str, int]]:
    combined = "\n".join(texts)
    metric_names = [
        "Total Return",
        "Annualized Return",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Max Drawdown",
        "Hit Rate",
        "Average Turnover",
    ]
    metrics: dict[str, float] = {}
    for name in metric_names:
        match = re.findall(rf"{re.escape(name)}:\s*([-+]?\d*\.?\d+)", combined)
        if match:
            metrics[name] = float(match[-1])

    counts: dict[str, int] = {}
    for label, key in [("Long days", "long_days"), ("Short days", "short_days"), ("Flat days", "flat_days")]:
        match = re.findall(rf"{re.escape(label)}\s*:\s*(\d+)", combined)
        if match:
            counts[key] = int(match[-1])
    return metrics, counts


def pct(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return ""
    return f"{100 * x:.2f}%"


def num(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return ""
    return f"{x:.4f}"


def load_saved_results() -> dict[str, Any]:
    return json.loads(SENTIMENT_RESULTS.read_text(encoding="utf-8"))


def validate_npz_files() -> dict[str, dict[str, Any]]:
    validation: dict[str, dict[str, Any]] = {}
    for folder in ["vip_dataset_oil", "vip_dataset_oil_with_sentiment"]:
        folder_path = ROOT / folder
        validation[folder] = {}
        for npz_path in sorted(folder_path.glob("*.npz")):
            data = np.load(npz_path, allow_pickle=True)
            details: dict[str, Any] = {key: list(data[key].shape) for key in data.files}
            if "dates" in data.files:
                dates = data["dates"]
                if len(dates):
                    details["date_range"] = [str(dates[0]), str(dates[-1])]
            validation[folder][npz_path.name] = details
    return validation


def compute_buy_hold_metrics() -> dict[str, float]:
    test = np.load(ROOT / "vip_dataset_oil" / "test_raw.npz", allow_pickle=True)
    returns = test["ret"].astype(float)
    total_return = float(np.prod(1.0 + returns) - 1.0)
    ann_return = float((1.0 + total_return) ** (252.0 / len(returns)) - 1.0)
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(252))
    sharpe = float(ann_return / ann_vol) if ann_vol else 0.0
    curve = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(curve)
    max_drawdown = float(np.min(curve / running_max - 1.0))
    hit_rate = float(np.mean(returns > 0))
    return {
        "Total Return": total_return,
        "Annualized Return": ann_return,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
        "Hit Rate": hit_rate,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def build_tables() -> dict[str, Any]:
    model_rows: list[dict[str, Any]] = []
    for model, notebook in CORE_NOTEBOOKS.items():
        texts = notebook_text_outputs(notebook)
        metrics = parse_metric_block(texts)
        model_rows.append(
            {
                "Model": model,
                "Accuracy": num(metrics.get("accuracy")),
                "Precision": num(metrics.get("precision")),
                "Recall": num(metrics.get("recall")),
                "F1": num(metrics.get("f1")),
                "AUC": num(metrics.get("auc")),
                "Selected hyperparameters": parse_best_params(texts),
            }
        )

    saved = load_saved_results()
    sentiment_rows = []
    for label, key in [("Price + Macro", "baseline"), ("Price + Macro + Sentiment", "enhanced")]:
        metrics = saved["test_results"][key]
        sentiment_rows.append(
            {
                "Feature set": label,
                "Accuracy": num(metrics["accuracy"]),
                "Precision": num(metrics["precision"]),
                "Recall": num(metrics["recall"]),
                "F1": num(metrics["f1"]),
                "AUC": num(metrics["auc"]),
            }
        )

    strategy_metrics, signal_counts = parse_strategy(notebook_text_outputs(STRATEGY_NOTEBOOK))
    buy_hold = compute_buy_hold_metrics()
    strategy_rows = [
        {
            "Approach": "Volatility-targeted strategy",
            "Total Return": pct(strategy_metrics.get("Total Return")),
            "Annualized Return": pct(strategy_metrics.get("Annualized Return")),
            "Annualized Volatility": pct(strategy_metrics.get("Annualized Volatility")),
            "Sharpe": num(strategy_metrics.get("Sharpe Ratio")),
            "Max Drawdown": pct(strategy_metrics.get("Max Drawdown")),
            "Hit Rate": pct(strategy_metrics.get("Hit Rate")),
            "Average Turnover": num(strategy_metrics.get("Average Turnover")),
        },
        {
            "Approach": "Buy and hold benchmark",
            "Total Return": pct(buy_hold.get("Total Return")),
            "Annualized Return": pct(buy_hold.get("Annualized Return")),
            "Annualized Volatility": pct(buy_hold.get("Annualized Volatility")),
            "Sharpe": num(buy_hold.get("Sharpe Ratio")),
            "Max Drawdown": pct(buy_hold.get("Max Drawdown")),
            "Hit Rate": pct(buy_hold.get("Hit Rate")),
            "Average Turnover": "0.0000",
        },
    ]

    write_csv(
        OUT / "model_comparison.csv",
        model_rows,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "Selected hyperparameters"],
    )
    write_csv(
        OUT / "sentiment_experiment.csv",
        sentiment_rows,
        ["Feature set", "Accuracy", "Precision", "Recall", "F1", "AUC"],
    )
    write_csv(
        OUT / "strategy_summary.csv",
        strategy_rows,
        [
            "Approach",
            "Total Return",
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe",
            "Max Drawdown",
            "Hit Rate",
            "Average Turnover",
        ],
    )

    return {
        "model_rows": model_rows,
        "sentiment_rows": sentiment_rows,
        "strategy_rows": strategy_rows,
        "strategy_metrics": strategy_metrics,
        "signal_counts": signal_counts,
        "buy_hold": buy_hold,
        "saved_results": saved,
    }


def markdown_table(rows: list[dict[str, Any]], headers: list[str]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(row.get(h, "")) for h in headers) + " |" for row in rows]
    return "\n".join([header_line, divider, *body])


def build_report_markdown(tables: dict[str, Any], validation: dict[str, Any]) -> str:
    saved = tables["saved_results"]
    coverage = saved["data"]
    macro_features = saved["features"]
    feature_importance = saved["feature_importance"]["by_type"]
    signal_counts = tables["signal_counts"]

    return f"""# Forecasting Daily Direction of WTI Crude Oil Prices

## 1. Introduction and Motivation

This report studies the daily direction of WTI crude oil prices: whether the next trading day closes higher or lower than the current day. Direction prediction is directly relevant to trading and risk management because many decisions depend on the sign of the move rather than the exact price level. A trading rule can translate an up/down forecast into a long, short, or flat position, while a risk manager can use directional signals to adjust exposure before adverse moves.

The project uses price history together with macroeconomic variables because oil prices respond to both market momentum and broader economic conditions. Industrial activity, interest rates, credit spreads, equity market conditions, exchange rates, and consumer sentiment can all affect demand expectations, financing conditions, and risk appetite. The central objective is not to identify a single best model, but to understand the trade-offs across model families and the gap between statistical forecast quality and economic trading value.

The four forecasting models are LightGBM, CNN, RNN, and BiLSTM. The final enhancement keeps one investment strategy, a LightGBM volatility-targeted directional strategy, and one alternative dataset, FinBERT sentiment extracted from oil-related financial news.

## 2. Data and Preprocessing

The target variable is next-day direction. For each date `t`, the label is `1` if the next WTI price is greater than the current WTI price and `0` otherwise. The implementation uses only information available up to date `t`: the model receives a 30-day rolling lookback window of price and macro features and predicts the direction from `t` to `t+1`.

Price features are organized as lagged 30-day windows. The macro data come from FRED-MD and are transformed using the dataset's t-code rules before alignment. These transformations make series more comparable and, in many cases, closer to stationary. The implemented t-codes are: level, first difference, second difference, log, log first difference, log second difference, and percentage change. For example, interest rate spreads can remain in levels, while production or price index series often use log differences.

The selected FRED-MD variables are:

`RPI`, `W875RX1`, `CMRMTSPLx`, `IPFPNSS`, `USWTRADE`, `USTRADE`, `BUSLOANS`, `CONSPI`, `S&P 500`, `S&P PE ratio`, `FEDFUNDS`, `TB3MS`, `TB6MS`, `GS1`, `GS5`, `GS10`, `AAA`, `BAA`, `TB3SMFFM`, `TB6SMFFM`, `T1YFFM`, `T5YFFM`, `T10YFFM`, `AAAFFM`, `BAAFFM`, `EXSZUSx`, `EXJPUSx`, `EXUSUKx`, `EXCAUSx`, `PPICMM`, and `UMCSENTx`.

These variables cover real activity, trade, business credit, equity valuation, short- and long-term interest rates, credit spreads, exchange rates, commodity-related producer prices, and consumer sentiment. The macro variables are shifted by one month to reduce lookahead bias, then mapped from monthly observations to daily trading dates with forward filling. Chronological train/validation/test splits are used because shuffling a time series would leak future information into model selection. Scaling is fit on the training data only and then applied to validation and test data.

Saved dataset validation confirms that the baseline model pipeline contains `vip_dataset_oil/*.npz` files and the sentiment pipeline contains `vip_dataset_oil_with_sentiment/*.npz` files. The sentiment experiment uses train `2008-01-02` to `2019-12-31`, validation `2020-01-01` to `2021-12-31`, and test `2022-01-03` to `2023-06-15`. The original four-model pipeline uses a later out-of-sample period beginning in 2025, so the report treats the sentiment experiment as a separate enhancement rather than directly merging every result into one single test window.

## 3. Forecasting Models

LightGBM is a gradient-boosted decision tree model. It handles nonlinear interactions and mixed feature scales well after flattening the rolling windows, and it is relatively interpretable through feature importance. Its weakness is that it can still overfit noisy financial signals and may produce unbalanced predictions.

CNN is a neural sequence model that applies convolutional filters across the 30-day window. It can detect local temporal patterns but may struggle when the signal is weak, the sample is modest, or the relationship changes across regimes.

RNN is a recurrent neural network designed for sequential dependence. It processes the rolling window step by step, which makes it conceptually natural for time series. In practice, simple RNNs can be difficult to train and may underperform when long-range dependencies or noisy features dominate.

BiLSTM is a bidirectional long short-term memory network. It has gating mechanisms that can handle temporal dependence better than a vanilla RNN. In this project, the bidirectional architecture is used within each historical window, not to access future labels. Its complexity increases training risk and interpretability costs.

{markdown_table(tables["model_rows"], ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "Selected hyperparameters"])}

The four models illustrate useful trade-offs. LightGBM is the strongest practical baseline because it is fast, tunable, and easier to interpret. The neural models provide sequence-learning alternatives, but their test results remain close to random direction prediction, which is common in short-horizon financial forecasting.

## 4. Alternative Dataset: FinBERT News Sentiment

The alternative dataset is oil-related financial news. The workflow filters financial news for oil relevance, applies FinBERT sentiment scoring, aggregates sentiment by date, and merges daily sentiment features with the WTI and macro pipeline. The saved metadata reports seven sentiment features: `sentiment_mean`, `sentiment_volatility`, `news_count`, `positive_mean`, `negative_mean`, `bullish_ratio`, and `news_volume`. The final enhanced dataset adds 30 sentiment columns after repeating the daily sentiment feature across the 30-day modeling window.

Coverage improves across time: train coverage is {coverage["train"]["coverage_pct"]:.1f}%, validation coverage is {coverage["val"]["coverage_pct"]:.1f}%, and test coverage is {coverage["test"]["coverage_pct"]:.1f}%. This matters because the sentiment signal is much more complete in the final test period than in the early training period.

{markdown_table(tables["sentiment_rows"], ["Feature set", "Accuracy", "Precision", "Recall", "F1", "AUC"])}

The sentiment-enhanced LightGBM improves accuracy by about 0.52 percentage points, F1 by about 3.61 percentage points, and AUC by about 0.91 percentage points. Precision decreases slightly, but recall improves meaningfully. Feature importance remains dominated by macro variables: price contributes {feature_importance["price"]["pct"]:.1f}%, macro contributes {feature_importance["macro"]["pct"]:.1f}%, and sentiment contributes {feature_importance["sentiment"]["pct"]:.1f}% of total importance. The interpretation is that sentiment adds a modest but useful signal rather than replacing the macro/price foundation.

## 5. Investment Strategy

The investment strategy converts LightGBM probabilities into positions. If the predicted probability of an up day is above 0.51, the raw signal is long. If it is below 0.49, the raw signal is short. Otherwise, the strategy is flat. Position size is scaled by realized volatility using a 20-day lookback, a 20% target annualized volatility, a 2.0 maximum leverage cap, and 5 basis points of transaction cost per unit of turnover.

{markdown_table(tables["strategy_rows"], ["Approach", "Total Return", "Annualized Return", "Annualized Volatility", "Sharpe", "Max Drawdown", "Hit Rate", "Average Turnover"])}

The strategy produced {signal_counts.get("long_days", 0)} long days, {signal_counts.get("short_days", 0)} short days, and {signal_counts.get("flat_days", 0)} flat days. This is an important result: the model's probabilities clustered near the long threshold, creating almost no short exposure. The negative Sharpe ratio and drawdown show that higher statistical metrics, especially high recall for up days, do not automatically translate into profitable trading performance. A trading system also needs calibrated probabilities, balanced signals, robust thresholds, and careful cost control.

## 6. Evaluation and Results Summary

Accuracy measures the share of correct up/down forecasts. Precision measures how often predicted up days are actually up. Recall measures how many actual up days the model captures. F1 balances precision and recall, which is useful when predictions are uneven across classes. AUC evaluates the ranking quality of predicted probabilities independent of a fixed classification threshold.

Across the four-model comparison, performance is modest and close to the difficulty boundary of daily oil direction forecasting. The sentiment experiment gives the clearest enhancement: FinBERT sentiment slightly improves LightGBM's test metrics. The strategy experiment gives a different lesson: even a model with some directional signal can fail economically if the signal is not well calibrated for position taking.

## 7. Conclusion

The project achieved a complete WTI direction forecasting pipeline with four models, macroeconomic features, a FinBERT alternative dataset, and a model-driven investment strategy. The strongest final story is not that one model solves the market, but that each design choice exposes a trade-off. LightGBM is practical and interpretable. Neural sequence models are conceptually appealing but harder to train on noisy financial data. Sentiment adds a small incremental signal. The trading strategy shows why economic value requires more than classification accuracy.

Important limitations remain. The news sentiment data have uneven historical coverage. The four-model and sentiment experiments use different test windows. The trading strategy depends heavily on probability calibration and threshold choice. With more time, I would harmonize all experiments onto one final test window, add probability calibration, test threshold sensitivity, and compare the volatility-targeted strategy against a simpler long-only or confidence-filter benchmark.

## Appendix: Generated Asset Checks

The final builder loaded the saved sentiment JSON, validated the NPZ files, extracted notebook figures, and generated CSV tables for model comparison, sentiment comparison, and strategy summary. The validation details are saved in `final_submission/data_validation.json`.
"""


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(str(text))
    run.font.size = Pt(9)
    run.bold = bold
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, rows: list[dict[str, Any]], headers: list[str]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, header in enumerate(headers):
            set_cell_text(cells[i], row.get(header, ""))


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)
    styles["Title"].font.size = Pt(22)
    styles["Title"].font.bold = True
    styles["Heading 1"].font.color.rgb = RGBColor(46, 116, 181)
    styles["Heading 1"].font.size = Pt(16)
    styles["Heading 2"].font.color.rgb = RGBColor(31, 77, 120)
    styles["Heading 2"].font.size = Pt(13)


def add_figure(doc: Document, path: Path, caption: str, width: float = 6.2) -> None:
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(9)


def build_docx(tables: dict[str, Any], markdown: str) -> None:
    doc = Document()
    style_document(doc)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Forecasting Daily Direction of WTI Crude Oil Prices")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Final VIP report draft | One strategy + one alternative dataset").italic = True

    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(
        "This report studies next-day up/down prediction for WTI crude oil using four models: "
        "LightGBM, CNN, RNN, and BiLSTM. The final extension keeps one investment strategy, "
        "a volatility-targeted LightGBM directional strategy, and one alternative dataset, "
        "FinBERT sentiment from oil-related financial news."
    )
    add_bullets(
        doc,
        [
            "Direction prediction is useful for trading and risk management because positions depend on the sign of the expected move.",
            "Macro variables are shifted by one month and aligned to daily prices to reduce lookahead bias.",
            "FinBERT sentiment modestly improves LightGBM accuracy, F1, and AUC.",
            "The trading strategy has negative Sharpe, showing that statistical signal and economic value are different tests.",
        ],
    )

    doc.add_heading("Introduction And Motivation", level=1)
    doc.add_paragraph(
        "The forecasting task is deliberately narrow: predict whether WTI crude oil closes up or down on the "
        "next trading day. This direction-focused setup is useful because trading and risk-management decisions "
        "often depend on the sign of the expected move rather than an exact price forecast. A direction forecast "
        "can be translated into long, short, or flat exposure, while risk managers can use it to adjust oil-linked "
        "positions before potentially adverse moves."
    )
    doc.add_paragraph(
        "The report compares four model families and then evaluates two practical extensions: one alternative "
        "dataset and one investment strategy. The goal is not to present a single best model, but to understand "
        "the trade-offs between interpretability, sequence modeling, incremental alternative-data signal, and "
        "economic usefulness."
    )

    doc.add_heading("Data And Preprocessing", level=1)
    doc.add_paragraph(
        "The target is next-day direction: 1 when the next WTI price is above the current price, "
        "and 0 otherwise. Each observation uses a 30-day rolling window of price and macro features. "
        "FRED-MD variables are transformed with t-codes, shifted by one month, and forward-filled from "
        "monthly reports to daily trading dates. Chronological train, validation, and test splits are used; "
        "scalers are fit on training data only."
    )
    doc.add_paragraph(
        "The macro feature set includes real activity, trade, business credit, equity valuation, interest-rate, "
        "credit-spread, exchange-rate, producer-price, and consumer-sentiment variables. The t-code transformations "
        "include levels, first and second differences, logs, log differences, and percentage changes. These "
        "transformations are intended to make macro series more comparable and reduce non-stationarity before the "
        "features are aligned with daily WTI observations."
    )

    doc.add_heading("Forecasting Models", level=1)
    doc.add_paragraph(
        "LightGBM is a gradient-boosted decision tree model that handles nonlinear interactions and provides "
        "feature-importance diagnostics. CNN, RNN, and BiLSTM models provide neural sequence-learning alternatives "
        "over the same 30-day windows. CNNs look for local temporal patterns, RNNs process the sequence step by step, "
        "and BiLSTMs use gated memory in both directions within each historical window."
    )
    compact_model_rows = [
        {key: row[key] for key in ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]}
        for row in tables["model_rows"]
    ]
    add_table(
        doc,
        compact_model_rows,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"],
    )
    doc.add_paragraph(
        "Selected hyperparameters: LightGBM uses learning_rate=0.05 and num_leaves=63; "
        "CNN uses learning_rate=0.001, batch_size=64, and 15 epochs; RNN uses "
        "learning_rate=0.005, hidden_size=16, and 15 epochs; BiLSTM uses "
        "learning_rate=0.001, hidden_size=16, and 15 epochs."
    )
    doc.add_paragraph(
        "The results should be interpreted as trade-off evidence rather than as a leaderboard. Daily oil direction "
        "is noisy, and several models remain close to random-direction performance. LightGBM remains the most "
        "practical baseline because it is fast, tunable, and easier to interpret."
    )

    doc.add_heading("Alternative Dataset: FinBERT Sentiment", level=1)
    doc.add_paragraph(
        "Oil-related financial news is scored with FinBERT and aggregated into daily sentiment features. "
        "The enhanced feature set adds sentiment to the price and macro baseline."
    )
    doc.add_paragraph(
        "The sentiment-enhanced LightGBM improves accuracy from 0.5285 to 0.5337, F1 from 0.4800 to 0.5161, "
        "and AUC from 0.5391 to 0.5482. Precision falls slightly, but recall rises, meaning the model captures "
        "more actual up days. Feature importance remains dominated by macro variables, so sentiment is best "
        "framed as a modest incremental signal rather than a replacement for the original feature set."
    )
    add_table(doc, tables["sentiment_rows"], ["Feature set", "Accuracy", "Precision", "Recall", "F1", "AUC"])
    add_figure(
        doc,
        ROOT / "vip_dataset_oil_with_sentiment" / "model_results.png",
        "Figure 1. Baseline versus sentiment-enhanced LightGBM results.",
    )
    add_figure(
        doc,
        ROOT / "vip_dataset_oil_with_sentiment" / "confusion_matrices.png",
        "Figure 2. Confusion matrices for baseline and sentiment-enhanced models.",
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("Investment Strategy", level=1)
    doc.add_paragraph(
        "The LightGBM strategy goes long when predicted up probability exceeds 0.51, short below 0.49, "
        "and flat otherwise. Position size is volatility targeted using a 20-day realized-volatility window, "
        "20% target annualized volatility, 2.0 maximum leverage, and 5 bps transaction costs."
    )
    doc.add_paragraph(
        "The strategy generated 252 long days, 0 short days, and 25 flat days. This imbalance is important: "
        "the model probabilities cluster on one side of the threshold, so the trading system mostly behaves like "
        "a volatility-scaled long strategy rather than a balanced directional strategy."
    )
    add_table(
        doc,
        tables["strategy_rows"],
        [
            "Approach",
            "Total Return",
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe",
            "Max Drawdown",
            "Hit Rate",
            "Average Turnover",
        ],
    )
    add_figure(
        doc,
        ASSETS / "strategy_2.png",
        "Figure 3. Volatility-targeted strategy cumulative growth versus buy and hold.",
    )
    add_figure(
        doc,
        ASSETS / "strategy_3.png",
        "Figure 4. Volatility-targeted position size over time.",
    )

    doc.add_heading("Evaluation And Results Summary", level=1)
    doc.add_paragraph(
        "Accuracy measures the share of correct up/down forecasts. Precision measures how often predicted up days "
        "are actually up. Recall measures how many actual up days the model captures. F1 balances precision and "
        "recall, and AUC evaluates probability-ranking quality independent of one fixed threshold."
    )
    doc.add_paragraph(
        "The main finding is that the forecasting signal is modest. Sentiment improves the LightGBM model, "
        "especially F1 and recall, but the strategy result shows that model accuracy alone is not enough. "
        "Trading performance depends on calibrated probabilities, balanced signals, thresholds, transaction costs, "
        "and risk scaling."
    )

    doc.add_heading("Conclusion", level=1)
    doc.add_paragraph(
        "The project achieved a complete WTI direction forecasting pipeline with four models, macroeconomic "
        "features, a FinBERT alternative dataset, and a model-driven investment strategy. The strongest final "
        "story is that each design choice reveals a trade-off: LightGBM is practical and interpretable, neural "
        "sequence models are conceptually attractive but difficult on noisy short-horizon data, sentiment adds a "
        "small signal, and trading results expose the gap between statistical accuracy and economic value."
    )
    doc.add_paragraph(
        "Future work should harmonize all experiments onto one final test window, add probability calibration, "
        "test threshold sensitivity, and compare against a simpler confidence-filter or long-only benchmark."
    )

    doc.save(OUT / "final_report_draft.docx")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)

    strategy_images = extract_notebook_images(STRATEGY_NOTEBOOK, "strategy")
    sentiment_images = extract_notebook_images(SENTIMENT_NOTEBOOK, "sentiment_notebook")

    validation = validate_npz_files()
    (OUT / "data_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    tables = build_tables()
    tables["extracted_images"] = [str(p) for p in strategy_images + sentiment_images]
    (OUT / "submission_summary.json").write_text(json.dumps(tables, indent=2), encoding="utf-8")

    markdown = build_report_markdown(tables, validation)
    (OUT / "final_report.md").write_text(markdown, encoding="utf-8")
    build_docx(tables, markdown)

    print(f"Wrote {OUT / 'final_report.md'}")
    print(f"Wrote {OUT / 'final_report_draft.docx'}")
    print(f"Wrote summary CSV/JSON assets in {OUT}")


if __name__ == "__main__":
    main()
