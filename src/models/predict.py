"""Load the trained artifacts and produce predictions and explanations.

The app and the tests both go through `PermitDelayModel`, so there is exactly
one place where a raw permit record becomes a number.
"""

from __future__ import annotations

import json
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

MODEL_FILES = {
    "same_day": "clf_same_day",
    "median": "med_all",
    "q90": "q90_all",
    "fast_if_reviewed": "q10_pos",
    "slow_if_reviewed": "q90_pos",
}


class PermitDelayModel:
    """Predict how long a San Francisco building permit takes to be issued."""

    def __init__(self, models_dir: str | pathlib.Path = "models"):
        self.dir = pathlib.Path(models_dir)
        metadata_path = self.dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"{metadata_path} is missing. Run `python -m src.models.train` first."
            )
        self.metadata = json.loads(metadata_path.read_text())
        self.features: list[str] = self.metadata["features"]
        self.categorical: list[str] = self.metadata["categorical_features"]
        self.categories: dict[str, list[str]] = self.metadata["categories"]
        self.boosters = {
            key: lgb.Booster(model_file=str(self.dir / f"{filename}.txt"))
            for key, filename in MODEL_FILES.items()
        }
        self._explainer = None

    # -- input handling ----------------------------------------------------
    def _matrix(self, records, as_codes: bool = False) -> pd.DataFrame:
        if isinstance(records, dict):
            records = [records]
        frame = pd.DataFrame(records)

        missing = [column for column in self.features if column not in frame.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")

        matrix = frame[self.features].copy()
        for column in self.categorical:
            matrix[column] = pd.Categorical(
                matrix[column].astype(str), categories=self.categories[column]
            )
        if as_codes:
            for column in self.categorical:
                matrix[column] = matrix[column].cat.codes
        return matrix

    # -- predictions -------------------------------------------------------
    def predict(self, records) -> pd.DataFrame:
        """Return a tidy frame with one row per input permit."""
        matrix = self._matrix(records)
        p_same = self.boosters["same_day"].predict(matrix)
        median = self.boosters["median"].predict(matrix)
        q90 = self.boosters["q90"].predict(matrix)
        fast = np.expm1(self.boosters["fast_if_reviewed"].predict(matrix))
        slow = np.expm1(self.boosters["slow_if_reviewed"].predict(matrix))

        out = pd.DataFrame(
            {
                "p_same_day": np.clip(p_same, 0, 1),
                "median_days": np.clip(median, 0, None),
                "slow_case_days": np.clip(q90, 0, None),
                "fast_if_reviewed_days": np.clip(fast, 0, None),
                "slow_if_reviewed_days": np.clip(slow, 0, None),
            }
        )
        for column in out.columns:
            if column != "p_same_day":
                out[column] = out[column].round().astype(int)
        return out

    def predict_one(self, record: dict) -> dict:
        row = self.predict(record).iloc[0].to_dict()
        row["p_same_day"] = float(row["p_same_day"])
        return row

    # -- explanations ------------------------------------------------------
    def explain(self, record: dict, top_n: int = 8) -> pd.DataFrame:
        """SHAP contributions for one permit, in days of the median model."""
        import shap

        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.boosters["median"])

        matrix = self._matrix(record)
        values = self._explainer.shap_values(matrix)
        values = np.asarray(values)
        if values.ndim == 3:  # older shap versions return one array per output
            values = values[0]
        contributions = values[0]

        frame = pd.DataFrame(
            {
                "feature": self.features,
                "contribution_log_days": contributions,
                "value": [str(record.get(column, "")) for column in self.features],
            }
        )
        frame["abs"] = frame["contribution_log_days"].abs()
        frame = frame.sort_values("abs", ascending=False).head(top_n)
        return frame.drop(columns="abs").reset_index(drop=True)


def build_record(
    permit_type_definition: str,
    supervisor_district: str,
    neighborhood: str,
    zipcode: str,
    existing_use: str,
    proposed_use: str,
    existing_construction_type: str,
    proposed_construction_type: str,
    application_submission_method: str,
    adu: str,
    fire_only_permit: str,
    number_of_existing_stories: float,
    number_of_proposed_stories: float,
    estimated_cost: float,
    existing_units: float,
    proposed_units: float,
    filed_date: pd.Timestamp | str = "2026-12-01",
) -> dict:
    """Turn human inputs into the feature row the model expects."""
    filed = pd.Timestamp(filed_date)
    cost = np.nan if estimated_cost is None or pd.isna(estimated_cost) else float(estimated_cost)
    existing_stories = float(number_of_existing_stories)
    proposed_stories = float(number_of_proposed_stories)

    return {
        "permit_type_definition": permit_type_definition,
        "supervisor_district": str(supervisor_district),
        "neighborhood": neighborhood,
        "zipcode": str(zipcode),
        "existing_use": existing_use,
        "proposed_use": proposed_use,
        "existing_construction_type": str(existing_construction_type),
        "proposed_construction_type": str(proposed_construction_type),
        "application_submission_method": application_submission_method,
        "adu": adu,
        "fire_only_permit": fire_only_permit,
        "number_of_existing_stories": existing_stories,
        "number_of_proposed_stories": proposed_stories,
        "stories_delta": proposed_stories - existing_stories,
        "estimated_cost_log": np.nan if pd.isna(cost) else float(np.log1p(max(cost, 0))),
        "estimated_cost_missing": int(pd.isna(cost)),
        "existing_units": float(existing_units),
        "proposed_units": float(proposed_units),
        "units_delta": float(proposed_units) - float(existing_units),
        "filed_year": int(filed.year),
        "filed_month": int(filed.month),
        "filed_dayofweek": int(filed.dayofweek),
        "filed_hour": int(filed.hour),
        "filed_is_weekend": int(filed.dayofweek >= 5),
        "is_new_construction": int("new construction" in str(permit_type_definition).lower()),
    }
