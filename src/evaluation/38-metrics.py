"""Metrics used to judge the permit-delay model.

The target is zero-inflated (most permits are issued the same day), so plain
MAE on its own hides what matters. We report it split by the two kinds of
permit, plus interval coverage and the same-day classifier's quality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "mae_days": float(np.mean(np.abs(error))),
        "median_abs_error_days": float(np.median(np.abs(error))),
        "rmse_days": float(np.sqrt(np.mean(error**2))),
        "within_30_days_share": float(np.mean(np.abs(error) <= 30)),
        "mean_error_days": float(np.mean(error)),
    }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def interval_coverage(y_true: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    return float(np.mean((y_true >= low) & (y_true <= high)))


def baseline_by_permit_type(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median days per permit type, learned on train and applied to test.

    This is the benchmark the model has to beat: "just tell me the usual time
    for this kind of permit".
    """
    medians = train.groupby("permit_type_definition")["days_to_issue"].median()
    fallback = float(train["days_to_issue"].median())
    return (
        test["permit_type_definition"].map(medians).fillna(fallback).to_numpy(dtype=float)
    )


def segment_metrics(
    test: pd.DataFrame, y_pred: np.ndarray, segments: dict[str, pd.Series]
) -> dict:
    out = {}
    for name, mask in segments.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.sum() == 0:
            continue
        out[name] = regression_metrics(test["days_to_issue"].to_numpy()[mask], y_pred[mask])
    return out


def by_permit_type(test: pd.DataFrame, y_pred: np.ndarray, min_rows: int = 50) -> list[dict]:
    rows = []
    frame = pd.DataFrame(
        {
            "permit_type_definition": test["permit_type_definition"].to_numpy(),
            "actual": test["days_to_issue"].to_numpy(dtype=float),
            "pred": np.asarray(y_pred, dtype=float),
        }
    )
    for permit_type, group in frame.groupby("permit_type_definition"):
        if len(group) < min_rows:
            continue
        rows.append(
            {
                "permit_type_definition": permit_type,
                "n": int(len(group)),
                "median_actual_days": float(group["actual"].median()),
                "median_predicted_days": float(group["pred"].median()),
                "mae_days": float(np.mean(np.abs(group["pred"] - group["actual"]))),
            }
        )
    return sorted(rows, key=lambda r: r["n"], reverse=True)
