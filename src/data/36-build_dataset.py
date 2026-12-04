"""Turn the raw DataSF export into the modelling table.

Two jobs live here:

1. `clean_permits` decides which rows are usable and builds the target
   `days_to_issue` = issued date - filed date.
2. `add_features` builds the feature frame the models see.

Every cleaning rule below drops rows for a stated reason, and the counts are
returned so the training script can print and store them.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# A permit that takes more than three years to issue is almost always an
# administrative artefact (stale applications that were reactivated years
# later), not a real queueing time. We drop those instead of letting them
# dominate the error metrics.
MAX_DAYS = 365 * 3

# The download holds permits filed from November 2018 onwards. We keep
# everything and let the date-based split handle recency.
MIN_FILED_DATE = pd.Timestamp("2019-01-01")

CATEGORICAL_FEATURES = [
    "permit_type_definition",
    "supervisor_district",
    "neighborhood",
    "zipcode",
    "existing_use",
    "proposed_use",
    "existing_construction_type",
    "proposed_construction_type",
    "application_submission_method",
    "adu",
    "fire_only_permit",
]

NUMERIC_FEATURES = [
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "stories_delta",
    "estimated_cost_log",
    "estimated_cost_missing",
    "existing_units",
    "proposed_units",
    "units_delta",
    "filed_year",
    "filed_month",
    "filed_dayofweek",
    "filed_hour",
    "filed_is_weekend",
    "is_new_construction",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "days_to_issue"


@dataclass
class CleaningReport:
    input_rows: int = 0
    missing_dates: int = 0
    before_min_filed_date: int = 0
    negative_days: int = 0
    above_max_days: int = 0
    output_rows: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "input_rows": self.input_rows,
            "missing_dates": self.missing_dates,
            "before_min_filed_date": self.before_min_filed_date,
            "negative_days": self.negative_days,
            f"above_{MAX_DAYS}_days": self.above_max_days,
            "output_rows": self.output_rows,
            "notes": self.notes,
        }


def load_raw(path: str | pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def clean_permits(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return the usable rows plus a report of what was dropped and why."""
    report = CleaningReport(input_rows=len(raw))
    df = raw.copy()

    df["filed_date"] = pd.to_datetime(df["filed_date"], errors="coerce")
    df["issued_date"] = pd.to_datetime(df["issued_date"], errors="coerce")

    missing = df["filed_date"].isna() | df["issued_date"].isna()
    report.missing_dates = int(missing.sum())
    df = df.loc[~missing]

    early = df["filed_date"] < MIN_FILED_DATE
    report.before_min_filed_date = int(early.sum())
    df = df.loc[~early]

    df[TARGET] = (df["issued_date"] - df["filed_date"]).dt.days

    negative = df[TARGET] < 0
    report.negative_days = int(negative.sum())
    df = df.loc[~negative]

    too_long = df[TARGET] > MAX_DAYS
    report.above_max_days = int(too_long.sum())
    df = df.loc[~too_long]

    df = df.reset_index(drop=True)
    report.output_rows = len(df)
    report.notes.append(
        "Rows with no issued date are excluded because the target is unknown; "
        "permits still in review are not part of this model."
    )
    return df, report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature frame. Categoricals stay as strings here."""
    out = pd.DataFrame(index=df.index)

    out["permit_type_definition"] = df["permit_type_definition"].fillna("unknown")
    out["supervisor_district"] = df["supervisor_district"].astype("string").fillna("unknown")
    out["neighborhood"] = (
        df["neighborhoods_analysis_boundaries"].astype("string").fillna("unknown")
    )
    out["zipcode"] = df["zipcode"].astype("string").fillna("unknown")
    out["existing_use"] = df["existing_use"].fillna("unknown")
    out["proposed_use"] = df["proposed_use"].fillna("unknown")
    out["existing_construction_type"] = (
        df["existing_construction_type"].astype("string").fillna("unknown")
    )
    out["proposed_construction_type"] = (
        df["proposed_construction_type"].astype("string").fillna("unknown")
    )
    out["application_submission_method"] = (
        df["application_submission_method"].astype("string").fillna("unknown")
    )
    out["adu"] = df["adu"].astype("string").fillna("unknown")
    out["fire_only_permit"] = df["fire_only_permit"].astype("string").fillna("unknown")

    existing_stories = pd.to_numeric(df["number_of_existing_stories"], errors="coerce")
    proposed_stories = pd.to_numeric(df["number_of_proposed_stories"], errors="coerce")
    out["number_of_existing_stories"] = existing_stories
    out["number_of_proposed_stories"] = proposed_stories
    out["stories_delta"] = proposed_stories - existing_stories

    cost = pd.to_numeric(df["estimated_cost"], errors="coerce")
    out["estimated_cost_log"] = np.log1p(cost.clip(lower=0))
    out["estimated_cost_missing"] = cost.isna().astype(int)

    existing_units = pd.to_numeric(df["existing_units"], errors="coerce")
    proposed_units = pd.to_numeric(df["proposed_units"], errors="coerce")
    out["existing_units"] = existing_units
    out["proposed_units"] = proposed_units
    out["units_delta"] = proposed_units - existing_units

    filed = df["filed_date"]
    out["filed_year"] = filed.dt.year
    out["filed_month"] = filed.dt.month
    out["filed_dayofweek"] = filed.dt.dayofweek
    out["filed_hour"] = filed.dt.hour
    out["filed_is_weekend"] = (filed.dt.dayofweek >= 5).astype(int)

    out["is_new_construction"] = (
        df["permit_type_definition"]
        .fillna("")
        .str.contains("new construction", case=False)
        .astype(int)
    )

    return out[FEATURES]


def split_by_date(df: pd.DataFrame, cutoff: str = "2025-01-01"):
    """Time-based split: train on older permits, test on newer ones.

    A random split would let the model see permits filed the same week as the
    test rows and would overstate performance. A time split asks the question
    that matters: how well does this predict the future?
    """
    cutoff_ts = pd.Timestamp(cutoff)
    train = df[df["filed_date"] < cutoff_ts]
    test = df[df["filed_date"] >= cutoff_ts]
    return train, test


def build(raw_path: str | pathlib.Path, out_path: str | pathlib.Path) -> dict:
    raw = load_raw(raw_path)
    cleaned, report = clean_permits(raw)
    features = add_features(cleaned)
    table = pd.concat([features, cleaned[[TARGET, "filed_date", "issued_date"]]], axis=1)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        table.to_parquet(out_path, index=False)
    else:
        table.to_csv(out_path, index=False)

    print(f"cleaning: {report.as_dict()}")
    print(f"wrote {len(table):,} rows x {table.shape[1]} columns to {out_path}")
    return report.as_dict()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/permits_raw.csv")
    parser.add_argument("--out", default="data/processed/model_table.parquet")
    args = parser.parse_args()
    build(args.raw, args.out)
