"""The prediction path: one record in, a usable answer out."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from src.data.build_dataset import FEATURES
from src.models.predict import PermitDelayModel, build_record

MODELS_DIR = pathlib.Path(__file__).resolve().parent.parent / "models"
pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "metadata.json").exists(),
    reason="models are not trained yet; run python -m src.models.train",
)


@pytest.fixture(scope="module")
def model() -> PermitDelayModel:
    return PermitDelayModel(MODELS_DIR)


def make_record(permit_type: str = "additions alterations or repairs") -> dict:
    return build_record(
        permit_type_definition=permit_type,
        supervisor_district="5",
        neighborhood="Hayes Valley",
        zipcode="94117",
        existing_use="2 family dwelling",
        proposed_use="2 family dwelling",
        existing_construction_type="5",
        proposed_construction_type="5",
        application_submission_method="in-house",
        adu="N",
        fire_only_permit="N",
        number_of_existing_stories=2,
        number_of_proposed_stories=3,
        estimated_cost=250_000,
        existing_units=2,
        proposed_units=3,
        filed_date="2026-12-01",
    )


def test_record_has_every_feature_the_model_expects():
    record = make_record()

    assert set(FEATURES) == set(record)
    assert record["stories_delta"] == 1
    assert record["units_delta"] == 1
    assert record["is_new_construction"] == 0


def test_prediction_is_in_a_sane_range(model: PermitDelayModel):
    result = model.predict_one(make_record())

    assert 0.0 <= result["p_same_day"] <= 1.0
    assert result["median_days"] >= 0
    assert result["slow_case_days"] >= result["median_days"]
    assert result["slow_if_reviewed_days"] >= result["fast_if_reviewed_days"]


def test_over_the_counter_permits_are_predicted_faster_than_plan_review(model: PermitDelayModel):
    otc = model.predict_one(make_record("otc alterations permit"))
    plan_review = model.predict_one(make_record("additions alterations or repairs"))

    assert otc["p_same_day"] > plan_review["p_same_day"]
    assert otc["median_days"] <= plan_review["median_days"]


def test_batch_prediction_returns_one_row_per_record(model: PermitDelayModel):
    records = [make_record(), make_record("otc alterations permit")]

    frame = model.predict(records)

    assert len(frame) == 2
    assert list(frame.columns) == [
        "p_same_day",
        "median_days",
        "slow_case_days",
        "fast_if_reviewed_days",
        "slow_if_reviewed_days",
    ]


def test_unknown_category_does_not_crash(model: PermitDelayModel):
    record = make_record()
    record["neighborhood"] = "a neighborhood that does not exist"

    result = model.predict_one(record)

    assert np.isfinite(result["p_same_day"])


def test_missing_feature_is_reported_clearly(model: PermitDelayModel):
    record = make_record()
    record.pop("estimated_cost_log")

    with pytest.raises(ValueError, match="missing feature columns"):
        model.predict_one(record)


def test_explanation_returns_the_top_drivers(model: PermitDelayModel):
    explanation = model.explain(make_record(), top_n=5)

    assert len(explanation) == 5
    assert list(explanation.columns) == ["feature", "contribution_log_days", "value"]
    assert explanation["contribution_log_days"].abs().is_monotonic_decreasing
