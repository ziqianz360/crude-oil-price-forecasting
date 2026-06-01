#!/usr/bin/env python3
"""Train all four WTI direction models with and without FinBERT sentiment.

The original final-project sentiment notebook only compares LightGBM on
Price+Macro versus Price+Macro+Sentiment. This script extends that experiment to
the four required model families:

  1. LightGBM
  2. CNN
  3. RNN
  4. BiLSTM

It writes model metrics, prediction-level outputs, McNemar paired tests, and
bootstrap confidence intervals for the incremental value of sentiment.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "vip_dataset_oil_with_sentiment"
OUT_DIR = ROOT / "final_submission" / "four_model_sentiment_results"


@dataclass
class DatasetBundle:
    name: str
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    dates_test: np.ndarray


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.backends.mps.is_available():
        # Deterministic MPS coverage is uneven; CPU is more reproducible here.
        pass


def combine_features(npz: Any, include_sentiment: bool) -> np.ndarray:
    x_price = npz["X_price"].astype(np.float32)
    x_macro = npz["X_macro"].astype(np.float32)
    parts = [x_price, x_macro]
    if include_sentiment:
        parts.append(npz["X_sentiment"].astype(np.float32))
    return np.concatenate(parts, axis=2)


def load_bundle(include_sentiment: bool) -> DatasetBundle:
    suffix = "enhanced" if include_sentiment else "baseline"
    train = np.load(DATA_DIR / f"train_{suffix}.npz", allow_pickle=True)
    val = np.load(DATA_DIR / f"val_{suffix}.npz", allow_pickle=True)
    test = np.load(DATA_DIR / f"test_{suffix}.npz", allow_pickle=True)
    return DatasetBundle(
        name="Price+Macro+Sentiment" if include_sentiment else "Price+Macro",
        x_train=combine_features(train, include_sentiment),
        x_val=combine_features(val, include_sentiment),
        x_test=combine_features(test, include_sentiment),
        y_train=train["y"].astype(int),
        y_val=val["y"].astype(int),
        y_test=test["y"].astype(int),
        dates_test=test["dates"],
    )


def scale_sequence(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Scale each channel using train windows only."""
    n_train, steps, channels = train.shape
    scaler = StandardScaler()
    scaler.fit(train.reshape(-1, channels))

    def transform(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        return scaler.transform(x.reshape(-1, channels)).reshape(n, steps, channels).astype(np.float32)

    return transform(train), transform(val), transform(test), scaler


def flatten_timestep_scaled(bundle: DatasetBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_train, x_val, x_test, _ = scale_sequence(bundle.x_train, bundle.x_val, bundle.x_test)
    return (
        x_train.reshape(x_train.shape[0], -1),
        x_val.reshape(x_val.shape[0], -1),
        x_test.reshape(x_test.shape[0], -1),
    )


def flatten_blocks_from_npz(npz: Any, include_sentiment: bool) -> np.ndarray:
    """Match train_with_sentiment.ipynb: price block, macro block, then sentiment block."""
    parts = [
        npz["X_price"].astype(np.float32).reshape(npz["X_price"].shape[0], -1),
        npz["X_macro"].astype(np.float32).reshape(npz["X_macro"].shape[0], -1),
    ]
    if include_sentiment:
        parts.append(npz["X_sentiment"].astype(np.float32).reshape(npz["X_sentiment"].shape[0], -1))
    return np.concatenate(parts, axis=1)


def load_flat_block_data(include_sentiment: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    suffix = "enhanced" if include_sentiment else "baseline"
    train = np.load(DATA_DIR / f"train_{suffix}.npz", allow_pickle=True)
    val = np.load(DATA_DIR / f"val_{suffix}.npz", allow_pickle=True)
    test = np.load(DATA_DIR / f"test_{suffix}.npz", allow_pickle=True)
    x_train = flatten_blocks_from_npz(train, include_sentiment)
    x_val = flatten_blocks_from_npz(val, include_sentiment)
    x_test = flatten_blocks_from_npz(test, include_sentiment)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)
    return (
        x_train_scaled,
        x_val_scaled,
        x_test_scaled,
        train["y"].astype(int),
        val["y"].astype(int),
        test["y"].astype(int),
    )


def safe_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, prob))
    except ValueError:
        return float("nan")


def evaluate_predictions(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auc": safe_auc(y_true, prob),
        "brier": float(brier_score_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6))),
        "log_loss": float(log_loss(y_true, np.column_stack([1 - prob, prob]), labels=[0, 1])),
        "predicted_up_rate": float(pred.mean()),
        "actual_up_rate": float(y_true.mean()),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def train_lightgbm(bundle: DatasetBundle, seed: int) -> tuple[np.ndarray, np.ndarray]:
    include_sentiment = bundle.name.endswith("Sentiment")
    x_train, x_val, x_test, y_train, y_val, _ = load_flat_block_data(include_sentiment)
    params = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": seed,
        "n_estimators": 200,
    }
    train_data = lgb.Dataset(x_train, label=y_train)
    val_data = lgb.Dataset(x_val, label=y_val, reference=train_data)
    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
    )
    prob = model.predict(x_test)
    importance = model.feature_importance(importance_type="gain").astype(float)
    return prob.astype(float), importance


class CNNModel(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2)).squeeze(1)


class RNNModel(nn.Module):
    def __init__(self, channels: int, hidden_size: int = 16):
        super().__init__()
        self.rnn = nn.RNN(channels, hidden_size, batch_first=True, nonlinearity="tanh")
        self.dropout = nn.Dropout(0.20)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(1)


class BiLSTMModel(nn.Module):
    def __init__(self, channels: int, hidden_size: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(channels, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.25)
        self.head = nn.Linear(hidden_size * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(1)


def train_torch_model(
    model_name: str,
    bundle: DatasetBundle,
    seed: int,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    set_seed(seed)
    x_train, x_val, x_test, _ = scale_sequence(bundle.x_train, bundle.x_val, bundle.x_test)
    channels = x_train.shape[2]
    if model_name == "CNN":
        model: nn.Module = CNNModel(channels)
        lr = 0.001
    elif model_name == "RNN":
        model = RNNModel(channels, hidden_size=16)
        lr = 0.005
    elif model_name == "BiLSTM":
        model = BiLSTMModel(channels, hidden_size=16)
        lr = 0.001
    else:
        raise ValueError(f"unknown torch model: {model_name}")

    train_ds = TensorDataset(torch.tensor(x_train), torch.tensor(bundle.y_train.astype(np.float32)))
    val_x = torch.tensor(x_val)
    val_y = torch.tensor(bundle.y_val.astype(np.float32))
    test_x = torch.tensor(x_test)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_state = None
    best_val_loss = float("inf")
    patience = 6
    bad_epochs = 0

    for _epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x), val_y).item())
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(test_x)).cpu().numpy()
    return prob.astype(float)


def mcnemar_exact(y_true: np.ndarray, pred_base: np.ndarray, pred_enh: np.ndarray) -> dict[str, Any]:
    base_correct = pred_base == y_true
    enh_correct = pred_enh == y_true
    base_only = int(np.sum(base_correct & ~enh_correct))
    enh_only = int(np.sum(~base_correct & enh_correct))
    discordant = base_only + enh_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(base_only, enh_only), discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "base_correct_enh_wrong": base_only,
        "base_wrong_enh_correct": enh_only,
        "discordant_pairs": discordant,
        "exact_p_value": p_value,
    }


def bootstrap_deltas(
    y_true: np.ndarray,
    prob_base: np.ndarray,
    prob_enh: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rows = []
    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        y = y_true[idx]
        pb = prob_base[idx]
        pe = prob_enh[idx]
        if len(np.unique(y)) < 2:
            continue
        mb = evaluate_predictions(y, pb)
        me = evaluate_predictions(y, pe)
        rows.append(
            {
                "delta_accuracy": me["accuracy"] - mb["accuracy"],
                "delta_f1": me["f1"] - mb["f1"],
                "delta_auc": me["auc"] - mb["auc"],
                "delta_brier": me["brier"] - mb["brier"],
            }
        )
    df = pd.DataFrame(rows)
    out: dict[str, Any] = {}
    for col in df.columns:
        values = df[col].dropna().values
        out[col] = {
            "mean": float(np.mean(values)),
            "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
        }
    return out


def save_predictions(
    model: str,
    y_true: np.ndarray,
    dates: np.ndarray,
    prob_base: np.ndarray,
    prob_enh: np.ndarray,
) -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "true_label": y_true,
            "prob_up_baseline": prob_base,
            "pred_baseline": (prob_base >= 0.5).astype(int),
            "prob_up_sentiment": prob_enh,
            "pred_sentiment": (prob_enh >= 0.5).astype(int),
        }
    )
    df["baseline_correct"] = df["pred_baseline"] == df["true_label"]
    df["sentiment_correct"] = df["pred_sentiment"] == df["true_label"]
    df.to_csv(OUT_DIR / f"{model.lower()}_predictions.csv", index=False)


def run(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    baseline = load_bundle(include_sentiment=False)
    enhanced = load_bundle(include_sentiment=True)
    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))

    model_order = ["LightGBM", "CNN", "RNN", "BiLSTM"]
    results: dict[str, Any] = {
        "metadata": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "bootstrap_iterations": args.bootstrap,
            "train_samples": int(len(baseline.y_train)),
            "val_samples": int(len(baseline.y_val)),
            "test_samples": int(len(baseline.y_test)),
            "baseline_shape": list(baseline.x_train.shape[1:]),
            "enhanced_shape": list(enhanced.x_train.shape[1:]),
            "source_metadata": metadata,
        },
        "models": {},
    }

    summary_rows = []
    comparison_rows = []

    for model_name in model_order:
        print(f"\n=== {model_name} ===", flush=True)
        t0 = time.time()

        if model_name == "LightGBM":
            prob_base, base_importance = train_lightgbm(baseline, args.seed)
            prob_enh, enh_importance = train_lightgbm(enhanced, args.seed)
            extra = {
                "baseline_feature_importance_sum": float(np.sum(base_importance)),
                "enhanced_feature_importance_sum": float(np.sum(enh_importance)),
                "sentiment_importance_sum": float(np.sum(enh_importance[-30:])),
                "sentiment_importance_pct": float(np.sum(enh_importance[-30:]) / max(np.sum(enh_importance), 1.0) * 100),
            }
        else:
            prob_base = train_torch_model(model_name, baseline, args.seed, args.epochs, args.batch_size)
            prob_enh = train_torch_model(model_name, enhanced, args.seed, args.epochs, args.batch_size)
            extra = {}

        y = baseline.y_test
        metrics_base = evaluate_predictions(y, prob_base)
        metrics_enh = evaluate_predictions(y, prob_enh)
        pred_base = (prob_base >= 0.5).astype(int)
        pred_enh = (prob_enh >= 0.5).astype(int)
        mcnemar = mcnemar_exact(y, pred_base, pred_enh)
        bootstrap = bootstrap_deltas(y, prob_base, prob_enh, args.bootstrap, args.seed + model_order.index(model_name) + 10)

        save_predictions(model_name, y, baseline.dates_test, prob_base, prob_enh)

        elapsed = time.time() - t0
        results["models"][model_name] = {
            "baseline": metrics_base,
            "with_sentiment": metrics_enh,
            "delta": {
                key: metrics_enh[key] - metrics_base[key]
                for key in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc", "brier", "log_loss"]
                if math.isfinite(metrics_base[key]) and math.isfinite(metrics_enh[key])
            },
            "mcnemar": mcnemar,
            "bootstrap": bootstrap,
            "extra": extra,
            "elapsed_seconds": elapsed,
        }

        for feature_set, metrics in [("Price+Macro", metrics_base), ("Price+Macro+Sentiment", metrics_enh)]:
            summary_rows.append(
                {
                    "model": model_name,
                    "feature_set": feature_set,
                    **{k: metrics[k] for k in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc", "brier", "log_loss", "predicted_up_rate", "actual_up_rate"]},
                    **metrics["confusion_matrix"],
                }
            )

        comparison_rows.append(
            {
                "model": model_name,
                "delta_accuracy": metrics_enh["accuracy"] - metrics_base["accuracy"],
                "delta_f1": metrics_enh["f1"] - metrics_base["f1"],
                "delta_auc": metrics_enh["auc"] - metrics_base["auc"],
                "delta_brier": metrics_enh["brier"] - metrics_base["brier"],
                "mcnemar_p_value": mcnemar["exact_p_value"],
                "base_wrong_enh_correct": mcnemar["base_wrong_enh_correct"],
                "base_correct_enh_wrong": mcnemar["base_correct_enh_wrong"],
            }
        )

        print(
            f"baseline acc={metrics_base['accuracy']:.4f}, f1={metrics_base['f1']:.4f}, auc={metrics_base['auc']:.4f}",
            flush=True,
        )
        print(
            f"sentiment acc={metrics_enh['accuracy']:.4f}, f1={metrics_enh['f1']:.4f}, auc={metrics_enh['auc']:.4f}",
            flush=True,
        )
        print(
            f"delta acc={metrics_enh['accuracy'] - metrics_base['accuracy']:+.4f}, "
            f"McNemar p={mcnemar['exact_p_value']:.4f}, elapsed={elapsed:.1f}s",
            flush=True,
        )

    metrics_df = pd.DataFrame(summary_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    metrics_df.to_csv(OUT_DIR / "metrics_by_model.csv", index=False)
    comparison_df.to_csv(OUT_DIR / "sentiment_statistical_comparison.csv", index=False)
    (OUT_DIR / "four_model_sentiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_plots(metrics_df, comparison_df)

    analysis = build_analysis_markdown(results, metrics_df, comparison_df)
    (OUT_DIR / "analysis.md").write_text(analysis, encoding="utf-8")
    print(f"\nWrote results to {OUT_DIR}", flush=True)


def fmt(x: float) -> str:
    if not math.isfinite(float(x)):
        return "nan"
    return f"{x:.4f}"


def make_plots(metrics_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    """Write lightweight publication-ready PNGs when Matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plots because Matplotlib is unavailable: {exc}", flush=True)
        return

    blue = "#1f5fae"
    orange = "#d07a2d"
    green = "#2d7d46"
    red = "#a33a32"
    gray = "#5f6b7a"
    models = ["LightGBM", "CNN", "RNN", "BiLSTM"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for ax, metric in zip(axes, ["accuracy", "f1", "auc"]):
        base = metrics_df[metrics_df["feature_set"] == "Price+Macro"].set_index("model").loc[models, metric]
        enh = metrics_df[metrics_df["feature_set"] == "Price+Macro+Sentiment"].set_index("model").loc[models, metric]
        x = np.arange(len(models))
        ax.bar(x - 0.18, base, width=0.36, label="Price+Macro", color=blue)
        ax.bar(x + 0.18, enh, width=0.36, label="With Sentiment", color=orange)
        ax.axhline(0.5, color=gray, linewidth=0.8, linestyle="--")
        ax.set_title(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20)
        ax.set_ylim(0.35, 0.75)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Four-Model Test Metrics: Baseline vs FinBERT Sentiment", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "metric_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(models))
    width = 0.25
    comp = comparison_df.set_index("model").loc[models]
    ax.bar(x - width, comp["delta_accuracy"], width=width, label="Delta accuracy", color=blue)
    ax.bar(x, comp["delta_f1"], width=width, label="Delta F1", color=green)
    ax.bar(x + width, comp["delta_auc"], width=width, label="Delta AUC", color=orange)
    ax.axhline(0, color=gray, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Enhanced minus baseline")
    ax.set_title("Incremental Effect of FinBERT Sentiment")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sentiment_delta_metrics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(8, 11))
    for i, model in enumerate(models):
        for j, feature_set in enumerate(["Price+Macro", "Price+Macro+Sentiment"]):
            row = metrics_df[(metrics_df["model"] == model) & (metrics_df["feature_set"] == feature_set)].iloc[0]
            cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
            ax = axes[i, j]
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{model} | {feature_set}", fontsize=9)
            ax.set_xticks([0, 1], labels=["Down", "Up"])
            ax.set_yticks([0, 1], labels=["Down", "Up"])
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=9)
            ax.set_xlabel("Predicted", fontsize=8)
            ax.set_ylabel("Actual", fontsize=8)
    fig.suptitle("Confusion Matrices on Shared Test Set", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrices_all_models.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.3))
    base = metrics_df[metrics_df["feature_set"] == "Price+Macro"].set_index("model").loc[models, "predicted_up_rate"]
    enh = metrics_df[metrics_df["feature_set"] == "Price+Macro+Sentiment"].set_index("model").loc[models, "predicted_up_rate"]
    actual = metrics_df["actual_up_rate"].iloc[0]
    x = np.arange(len(models))
    ax.bar(x - 0.18, base, width=0.36, label="Price+Macro", color=blue)
    ax.bar(x + 0.18, enh, width=0.36, label="With Sentiment", color=orange)
    ax.axhline(actual, color=red, linewidth=1.0, linestyle="--", label=f"Actual up rate ({actual:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Predicted up rate")
    ax.set_title("Class Balance Diagnostic")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "predicted_up_rate.png", dpi=180)
    plt.close(fig)


def build_analysis_markdown(results: dict[str, Any], metrics_df: pd.DataFrame, comparison_df: pd.DataFrame) -> str:
    rows = []
    for _, row in metrics_df.iterrows():
        rows.append(
            f"| {row['model']} | {row['feature_set']} | {fmt(row['accuracy'])} | {fmt(row['precision'])} | "
            f"{fmt(row['recall'])} | {fmt(row['f1'])} | {fmt(row['auc'])} | {fmt(row['brier'])} | "
            f"{fmt(row['predicted_up_rate'])} | {int(row['tn'])}/{int(row['fp'])}/{int(row['fn'])}/{int(row['tp'])} |"
        )
    comparison_rows = []
    for _, row in comparison_df.iterrows():
        comparison_rows.append(
            f"| {row['model']} | {row['delta_accuracy']:+.4f} | {row['delta_f1']:+.4f} | "
            f"{row['delta_auc']:+.4f} | {row['delta_brier']:+.4f} | {row['mcnemar_p_value']:.4f} | "
            f"{int(row['base_wrong_enh_correct'])} | {int(row['base_correct_enh_wrong'])} |"
        )

    ci_rows = []
    for model, payload in results["models"].items():
        boot = payload["bootstrap"]
        ci_rows.append(
            f"| {model} | {boot['delta_accuracy']['mean']:+.4f} "
            f"[{boot['delta_accuracy']['ci_low']:+.4f}, {boot['delta_accuracy']['ci_high']:+.4f}] | "
            f"{boot['delta_f1']['mean']:+.4f} "
            f"[{boot['delta_f1']['ci_low']:+.4f}, {boot['delta_f1']['ci_high']:+.4f}] | "
            f"{boot['delta_auc']['mean']:+.4f} "
            f"[{boot['delta_auc']['ci_low']:+.4f}, {boot['delta_auc']['ci_high']:+.4f}] |"
        )

    best_acc = comparison_df.sort_values("delta_accuracy", ascending=False).iloc[0]
    best_f1 = comparison_df.sort_values("delta_f1", ascending=False).iloc[0]
    significant = comparison_df[comparison_df["mcnemar_p_value"] < 0.05]
    sig_sentence = (
        "None of the McNemar tests are significant at the 5% level, so the paired test does not support a strong claim that FinBERT sentiment changed classification accuracy on this test set."
        if significant.empty
        else f"The significant McNemar results at the 5% level are: {', '.join(significant['model'].tolist())}."
    )
    metadata = results["metadata"]
    return f"""# Four-Model Sentiment Integration Results

## Setup

This experiment extends the FinBERT oil-news sentiment dataset to all four required model families: LightGBM, CNN, RNN, and BiLSTM. Each model is trained twice on the same chronological split:

- Baseline: WTI price window + FRED-MD macro window.
- Enhanced: WTI price window + FRED-MD macro window + FinBERT sentiment window.

The train/validation/test sample counts are {metadata["train_samples"]}/{metadata["val_samples"]}/{metadata["test_samples"]}. The baseline input shape is {metadata["baseline_shape"]}; the enhanced input shape is {metadata["enhanced_shape"]}. Metrics are evaluated on the shared test set.

## Metrics

| Model | Feature set | Accuracy | Precision | Recall | F1 | AUC | Brier | Predicted up rate | TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Statistical Comparison

The paired comparison uses the same test dates for baseline and sentiment-enhanced predictions. McNemar's exact test compares days where one version is correct and the other is wrong. A small p-value would suggest that the two paired classifiers differ beyond random disagreement. Bootstrap confidence intervals are saved in `four_model_sentiment_results.json`.

| Model | Delta accuracy | Delta F1 | Delta AUC | Delta Brier | McNemar p | Baseline wrong / Sentiment correct | Baseline correct / Sentiment wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(comparison_rows)}

## Bootstrap Uncertainty

Each entry reports the mean bootstrap delta and the 95% percentile interval. Intervals that include zero should be treated as inconclusive.

| Model | Delta accuracy 95% CI | Delta F1 95% CI | Delta AUC 95% CI |
|---|---:|---:|---:|
{chr(10).join(ci_rows)}

## Interpretation

The largest accuracy improvement comes from {best_acc['model']} with a delta of {best_acc['delta_accuracy']:+.4f}. The largest F1 improvement comes from {best_f1['model']} with a delta of {best_f1['delta_f1']:+.4f}. Positive delta Brier is worse because Brier score is an error metric; negative delta Brier means sentiment improved probability calibration. {sig_sentence}

These results should be read as an incremental-signal test rather than a market-efficiency claim. If sentiment improves recall or F1 but worsens Brier or produces a skewed predicted-up rate, it may help classification while still being difficult to trade. The final report should connect this directly to the strategy result: economic value depends on calibrated probabilities and balanced signals, not only directional accuracy.

## Generated Figures

- `metric_comparison.png`: baseline versus sentiment accuracy, F1, and AUC.
- `sentiment_delta_metrics.png`: enhanced-minus-baseline deltas by model.
- `confusion_matrices_all_models.png`: all model confusion matrices.
- `predicted_up_rate.png`: class-balance diagnostic.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
