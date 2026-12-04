"""Build the figures used in the README and the app's Data tab.

Usage:
    python -m scripts.make_reports
"""

from __future__ import annotations

import json
import pathlib

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.build_dataset import CATEGORICAL_FEATURES, FEATURES
from src.models.predict import PermitDelayModel

FIGURES = pathlib.Path("reports/figures")
PLOT_STYLE = {
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
}
plt.rcParams.update(PLOT_STYLE)
BLUE = "#1f5fa9"
ORANGE = "#e07a1f"


def fig_distribution(table: pd.DataFrame) -> None:
    days = table["days_to_issue"]
    same_day_share = float((days == 0).mean())

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    counts = days.value_counts().sort_index()
    axes[0].bar([0], [counts.get(0, 0)], color=ORANGE, label="same day")
    axes[0].bar(counts.index[1:31], counts.iloc[1:31].values, color=BLUE, label="1-30 days")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("days from filing to issuance")
    axes[0].set_ylabel("permits (log scale)")
    axes[0].set_title(f"Most permits never wait: {same_day_share:.0%} are issued the same day")
    axes[0].legend(frameon=False)

    reviewed = days[days > 0].clip(upper=730)
    axes[1].hist(reviewed, bins=60, color=BLUE)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("days from filing to issuance, permits that were not same-day")
    axes[1].set_ylabel("permits (log scale)")
    axes[1].set_title(f"The other {1 - same_day_share:.0%} spread out over years")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_days_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_by_type(table: pd.DataFrame) -> None:
    stats = (
        table.groupby("permit_type_definition")["days_to_issue"]
        .agg(n="size", median="median")
        .query("n >= 100")
        .sort_values("median")
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bars = ax.barh(stats.index, stats["median"], color=BLUE)
    for bar, (_, row) in zip(bars, stats.iterrows()):
        ax.text(
            bar.get_width() + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{row['median']:.0f} d  (n={int(row['n']):,})",
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("median days to issuance")
    ax.set_title("Permit type decides almost everything")
    ax.set_xlim(0, stats["median"].max() * 1.28)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_median_days_by_type.png", bbox_inches="tight")
    plt.close(fig)


def fig_trend(table: pd.DataFrame) -> None:
    frame = table.copy()
    frame["year"] = frame["filed_date"].dt.year
    focus = {
        "otc alterations permit": "OTC alterations",
        "additions alterations or repairs": "Additions / alterations",
        "new construction wood frame": "New construction (wood frame)",
    }
    fig, ax = plt.subplots(figsize=(8.6, 4))
    for permit_type, label in focus.items():
        series = (
            frame[frame["permit_type_definition"] == permit_type]
            .groupby("year")["days_to_issue"]
            .median()
        )
        series = series[series.index >= 2019]
        if series.empty:
            continue
        ax.plot(series.index, series.values, marker="o", label=label)
    ax.set_xlabel("year the permit was filed")
    ax.set_ylabel("median days to issuance")
    ax.set_title("Waiting times over time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_trend_by_year.png", bbox_inches="tight")
    plt.close(fig)


def fig_pred_vs_actual(preds: pd.DataFrame) -> None:
    """Lift chart: do the permits we call slow actually take longer?"""
    non_otc = preds[preds["permit_type_definition"] != "otc alterations permit"].copy()
    non_otc["decile"] = pd.qcut(non_otc["median_days"], 10, labels=False, duplicates="drop")
    grouped = non_otc.groupby("decile").agg(
        predicted=("median_days", "median"),
        actual=("actual_days", "median"),
        n=("actual_days", "size"),
    )

    fig, ax = plt.subplots(figsize=(8.2, 4))
    positions = np.arange(len(grouped))
    ax.bar(positions, grouped["actual"], color=BLUE, alpha=0.85, label="actual median wait")
    ax.plot(
        positions,
        grouped["predicted"],
        color=ORANGE,
        marker="o",
        linewidth=2,
        label="predicted median wait",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{i + 1}" for i in positions])
    ax.set_xlabel("predicted-speed decile (1 = fastest, 10 = slowest), permits that needed review")
    ax.set_ylabel("days to issuance")
    ax.set_title("The ranking holds: permits we call slow really do take longer")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_lift_by_decile.png", bbox_inches="tight")
    plt.close(fig)


def fig_calibration(preds: pd.DataFrame) -> None:
    frame = preds.copy()
    frame["bucket"] = pd.qcut(frame["p_same_day"], 10, duplicates="drop")
    grouped = frame.groupby("bucket", observed=True).agg(
        predicted=("p_same_day", "mean"), actual=("actual_days", lambda s: float((s == 0).mean()))
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    ax.plot(grouped["predicted"], grouped["actual"], marker="o", color=BLUE, label="model")
    ax.set_xlabel("predicted chance of same-day issuance")
    ax.set_ylabel("actual share issued the same day")
    ax.set_title("Same-day probability is calibrated")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_shap(table: pd.DataFrame, sample_size: int = 3000) -> None:
    import shap

    model = PermitDelayModel("models")
    sample = table.sample(min(sample_size, len(table)), random_state=7)
    matrix = model._matrix(sample)
    explainer = shap.TreeExplainer(model.boosters["median"])
    values = explainer.shap_values(matrix)
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[0]

    display = matrix.copy()
    for column in CATEGORICAL_FEATURES:
        codes = matrix[column].cat.codes.to_numpy()
        names = np.array(model.categories[column], dtype=object)
        display[column] = np.where((codes >= 0) & (codes < len(names)), names[codes], "other")
    display = display.rename(columns={c: c.replace("_", " ") for c in FEATURES})

    shap.summary_plot(
        values, display, max_display=10, show=False, plot_size=(8.4, 4.6), color_bar_label=""
    )
    fig = plt.gcf()
    fig.axes[0].set_title("What moves the predicted wait (SHAP, median model)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_shap_summary.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet("data/processed/model_table.parquet")
    preds = pd.read_parquet("reports/test_predictions.parquet")

    fig_distribution(table)
    fig_by_type(table)
    fig_trend(table)
    fig_pred_vs_actual(preds)
    fig_calibration(preds)
    fig_shap(table)

    metrics = json.loads(pathlib.Path("reports/metrics.json").read_text())
    print(f"figures written to {FIGURES}")
    print(f"median model MAE {metrics['median_model']['mae_days']:.1f} days")
    print(f"baseline MAE      {metrics['baseline_by_type']['mae_days']:.1f} days")


if __name__ == "__main__":
    main()
