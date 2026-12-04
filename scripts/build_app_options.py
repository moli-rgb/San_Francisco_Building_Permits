"""Write the dropdown options and per-type reference numbers the app needs.

Keeping this in `models/app_options.json` means the Streamlit app can run from
the `models/` folder alone: it does not need the 195k-row training table or the
raw download.

Usage:
    python -m scripts.build_app_options
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd

TABLE = pathlib.Path("data/processed/model_table.parquet")
OUT = pathlib.Path("models/app_options.json")

CATEGORICAL_COLUMNS = {
    "permit_type_definition": 40,
    "supervisor_district": 20,
    "neighborhood": 60,
    "zipcode": 80,
    "existing_use": 25,
    "proposed_use": 25,
    "existing_construction_type": 20,
    "proposed_construction_type": 20,
    "application_submission_method": 10,
    "adu": 5,
    "fire_only_permit": 5,
}


def top_values(series: pd.Series, limit: int) -> list[str]:
    counts = series.astype(str).value_counts().head(limit)
    return [str(value) for value in counts.index]


def main() -> None:
    table = pd.read_parquet(TABLE)
    options = {
        column: top_values(table[column], limit)
        for column, limit in CATEGORICAL_COLUMNS.items()
    }

    type_stats = (
        table.groupby("permit_type_definition")["days_to_issue"]
        .agg(n="size", median="median", p90=lambda s: s.quantile(0.9))
        .sort_values("n", ascending=False)
        .head(15)
        .reset_index()
    )
    options["permit_type_stats"] = [
        {
            "permit_type_definition": row["permit_type_definition"],
            "n": int(row["n"]),
            "median_days": float(row["median"]),
            "p90_days": float(row["p90"]),
        }
        for _, row in type_stats.iterrows()
    ]
    options["trained_on_rows"] = int(len(table))
    options["data_period"] = [
        str(table["filed_date"].min().date()),
        str(table["filed_date"].max().date()),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(options, indent=2))
    print(f"wrote {OUT} with {len(options['permit_type_stats'])} permit types")


if __name__ == "__main__":
    main()
