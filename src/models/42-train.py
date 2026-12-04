"""Train the permit-delay models and write artifacts + metrics.

Five models, each answering one question a person actually asks:

    clf_same_day   Will this be issued the same day?          (probability)
    med_all        Median days to issuance, all permits        (quantile 0.5)
    q90_all        9 in 10 permits are issued within N days    (quantile 0.9)
    q10_pos        If it goes to review, the fast case          (quantile 0.1, days > 0)
    q90_pos        If it goes to review, the slow case          (quantile 0.9, days > 0)

Training is time-split: permits filed before the cutoff train the model,
permits filed after it are the honest test set.

Usage:
    python -m src.models.train --table data/processed/model_table.parquet
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.data.build_dataset import CATEGORICAL_FEATURES, FEATURES, TARGET, split_by_date
from src.evaluation import metrics

RANDOM_STATE = 42

BASE_PARAMS = dict(
    n_estimators=350,
    learning_rate=0.07,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)


def prepare_features(df: pd.DataFrame, categories: dict[str, list[str]] | None = None):
    """Build the model matrix. Category levels are frozen from the training set."""
    X = df[FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].astype(str)
        if categories is not None:
            X[column] = pd.Categorical(X[column], categories=categories[column])
        else:
            X[column] = X[column].astype("category")
    return X


def train_models(train: pd.DataFrame, test: pd.DataFrame, models_dir: pathlib.Path) -> dict:
    categories = {
        column: sorted(train[column].astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }

    X_train = prepare_features(train, categories)
    X_test = prepare_features(test, categories)
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)

    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir.parent / "reports").mkdir(parents=True, exist_ok=True)

    # 1. Same-day classifier
    same_day_train = (y_train == 0).astype(int)
    same_day_test = (y_test == 0).astype(int)
    clf = lgb.LGBMClassifier(**BASE_PARAMS)
    clf.fit(X_train, same_day_train, categorical_feature=CATEGORICAL_FEATURES)
    p_same = clf.predict_proba(X_test)[:, 1]

    # 2. Median and 90th percentile over all permits
    med_all = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **BASE_PARAMS)
    med_all.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)
    median_pred = med_all.predict(X_test)

    q90_all = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **BASE_PARAMS)
    q90_all.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)
    q90_pred = q90_all.predict(X_test)

    # 3. Conditional quantiles for permits that are not issued the same day.
    #    Trained in log space: days are heavily right-skewed, and a monotone
    #    transform keeps the quantiles meaning the same thing.
    positive_train = y_train > 0
    positive_test = y_test > 0
    X_train_pos = X_train.loc[positive_train]
    log_days_train = np.log1p(y_train[positive_train])

    q10_pos = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **BASE_PARAMS)
    q10_pos.fit(X_train_pos, log_days_train, categorical_feature=CATEGORICAL_FEATURES)

    q90_pos = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **BASE_PARAMS)
    q90_pos.fit(X_train_pos, log_days_train, categorical_feature=CATEGORICAL_FEATURES)

    fast_if_reviewed = np.expm1(q10_pos.predict(X_test))
    slow_if_reviewed = np.expm1(q90_pos.predict(X_test))

    # --- evaluation -------------------------------------------------------
    baseline = metrics.baseline_by_permit_type(train, test)
    non_otc = test["permit_type_definition"].to_numpy() != "otc alterations permit"

    results = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_period": [
            str(train["filed_date"].min().date()),
            str(train["filed_date"].max().date()),
        ],
        "test_period": [
            str(test["filed_date"].min().date()),
            str(test["filed_date"].max().date()),
        ],
        "median_model": metrics.regression_metrics(y_test, median_pred),
        "median_model_non_otc": metrics.regression_metrics(y_test[non_otc], median_pred[non_otc]),
        "median_model_otc": metrics.regression_metrics(y_test[~non_otc], median_pred[~non_otc]),
        "baseline_by_type": metrics.regression_metrics(y_test, baseline),
        "baseline_by_type_non_otc": metrics.regression_metrics(y_test[non_otc], baseline[non_otc]),
        "median_pinball_loss": metrics.pinball_loss(y_test, median_pred, 0.5),
        "q90_coverage": metrics.interval_coverage(y_test, np.zeros_like(y_test), q90_pred),
        "same_day": {
            "auc": float(roc_auc_score(same_day_test, p_same)),
            "brier": float(brier_score_loss(same_day_test, p_same)),
            "accuracy_at_0_5": float(np.mean((p_same >= 0.5) == same_day_test)),
            "positive_rate_test": float(same_day_test.mean()),
        },
        "review_interval_coverage": metrics.interval_coverage(
            y_test[positive_test], fast_if_reviewed[positive_test], slow_if_reviewed[positive_test]
        ),
        "by_permit_type": metrics.by_permit_type(test, median_pred),
    }

    # --- artifacts --------------------------------------------------------
    clf.booster_.save_model(str(models_dir / "clf_same_day.txt"))
    med_all.booster_.save_model(str(models_dir / "med_all.txt"))
    q90_all.booster_.save_model(str(models_dir / "q90_all.txt"))
    q10_pos.booster_.save_model(str(models_dir / "q10_pos.txt"))
    q90_pos.booster_.save_model(str(models_dir / "q90_pos.txt"))

    metadata = {
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "trained_at": results["trained_at"],
        "train_period": results["train_period"],
        "test_period": results["test_period"],
        "versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "metrics": results,
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Predictions for the test set, used by the report script for charts.
    preds = pd.DataFrame(
        {
            "permit_type_definition": test["permit_type_definition"].to_numpy(),
            "filed_date": test["filed_date"].to_numpy(),
            "actual_days": y_test,
            "median_days": median_pred,
            "q90_days": q90_pred,
            "fast_if_reviewed": fast_if_reviewed,
            "slow_if_reviewed": slow_if_reviewed,
            "p_same_day": p_same,
            "baseline_days": baseline,
        }
    )
    preds.to_parquet(models_dir.parent / "reports" / "test_predictions.parquet", index=False)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="data/processed/model_table.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--cutoff", default="2025-01-01", help="Test set starts on this date")
    args = parser.parse_args()

    table = pd.read_parquet(args.table)
    train, test = split_by_date(table, args.cutoff)
    print(f"train {len(train):,} rows, test {len(test):,} rows")

    models_dir = pathlib.Path(args.models_dir)
    (models_dir.parent / "reports").mkdir(parents=True, exist_ok=True)
    results = train_models(train, test, models_dir)

    (models_dir.parent / "reports" / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "by_permit_type"}, indent=2))


if __name__ == "__main__":
    main()
