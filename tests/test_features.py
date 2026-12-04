"""Feature engineering: the model only sees what these tests pin down."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.build_dataset import CATEGORICAL_FEATURES, FEATURES, add_features, clean_permits


def sample_cleaned():
    raw = pd.DataFrame(
        [
            {
                "permit_number": "1",
                "permit_type_definition": "new construction wood frame",
                "filed_date": "2024-03-01T09:00:00.000",
                "issued_date": "2024-06-01T09:00:00.000",
                "estimated_cost": 1_000_000.0,
                "supervisor_district": "3",
                "neighborhoods_analysis_boundaries": "North Beach",
                "zipcode": "94133",
                "existing_use": "vacant lot",
                "proposed_use": "3 family dwelling",
                "existing_construction_type": "0",
                "proposed_construction_type": "5",
                "number_of_existing_stories": 0,
                "number_of_proposed_stories": 3,
                "existing_units": 0,
                "proposed_units": 3,
                "application_submission_method": "paper",
                "adu": "N",
                "fire_only_permit": "N",
            }
        ]
    )
    cleaned, _ = clean_permits(raw)
    return cleaned


def test_features_cover_the_declared_columns():
    features = add_features(sample_cleaned())

    assert list(features.columns) == FEATURES
    assert set(CATEGORICAL_FEATURES).issubset(features.columns)


def test_derived_numeric_features_are_correct():
    features = add_features(sample_cleaned())

    assert features.loc[0, "stories_delta"] == 3
    assert features.loc[0, "units_delta"] == 3
    assert features.loc[0, "is_new_construction"] == 1
    assert features.loc[0, "estimated_cost_missing"] == 0
    assert np.isclose(features.loc[0, "estimated_cost_log"], np.log1p(1_000_000.0))


def test_missing_cost_is_flagged_not_guessed():
    cleaned = sample_cleaned()
    cleaned.loc[cleaned.index[0], "estimated_cost"] = np.nan
    features = add_features(cleaned)

    assert features.loc[0, "estimated_cost_missing"] == 1
    assert np.isnan(features.loc[0, "estimated_cost_log"])


def test_date_features_follow_the_filed_date():
    features = add_features(sample_cleaned())

    assert features.loc[0, "filed_year"] == 2024
    assert features.loc[0, "filed_month"] == 3
    assert features.loc[0, "filed_dayofweek"] == 4  # 2024-03-01 was a Friday
    assert features.loc[0, "filed_is_weekend"] == 0
