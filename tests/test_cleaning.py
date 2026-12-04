"""The cleaning rules decide which permits are usable. They are tested directly."""

from __future__ import annotations

import pandas as pd

from src.data.build_dataset import MAX_DAYS, clean_permits


def make_raw(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def base_row(**overrides) -> dict:
    row = {
        "permit_number": "202600000001",
        "permit_type_definition": "otc alterations permit",
        "filed_date": "2024-03-01T09:00:00.000",
        "issued_date": "2024-03-01T15:00:00.000",
        "estimated_cost": 10000.0,
        "supervisor_district": "5",
        "neighborhoods_analysis_boundaries": "Hayes Valley",
        "zipcode": "94117",
        "existing_use": "2 family dwelling",
        "proposed_use": "2 family dwelling",
        "existing_construction_type": "5",
        "proposed_construction_type": "5",
        "number_of_existing_stories": 2,
        "number_of_proposed_stories": 2,
        "existing_units": 2,
        "proposed_units": 2,
        "application_submission_method": "in-house",
        "adu": "N",
        "fire_only_permit": None,
    }
    row.update(overrides)
    return row


def test_keeps_valid_rows_and_builds_target():
    cleaned, report = clean_permits(make_raw([base_row()]))

    assert len(cleaned) == 1
    assert cleaned.loc[0, "days_to_issue"] == 0
    assert report.output_rows == 1


def test_drops_missing_issued_date():
    raw = make_raw([base_row(issued_date=None), base_row(permit_number="202600000002")])
    cleaned, report = clean_permits(raw)

    assert report.missing_dates == 1
    assert len(cleaned) == 1


def test_drops_negative_durations():
    raw = make_raw(
        [
            base_row(filed_date="2024-05-10T09:00:00.000", issued_date="2024-05-01T09:00:00.000"),
            base_row(permit_number="202600000002"),
        ]
    )
    cleaned, report = clean_permits(raw)

    assert report.negative_days == 1
    assert len(cleaned) == 1


def test_drops_absurdly_long_durations():
    long_row = base_row(
        filed_date="2019-01-02T09:00:00.000", issued_date="2026-01-02T09:00:00.000"
    )
    raw = make_raw([long_row, base_row(permit_number="202600000002")])
    cleaned, report = clean_permits(raw)

    assert report.above_max_days == 1
    assert len(cleaned) == 1
    assert cleaned["days_to_issue"].max() <= MAX_DAYS


def test_drops_permits_filed_before_the_window():
    raw = make_raw(
        [
            base_row(filed_date="2018-12-01T09:00:00.000", issued_date="2018-12-02T09:00:00.000"),
            base_row(permit_number="202600000002"),
        ]
    )
    cleaned, report = clean_permits(raw)

    assert report.before_min_filed_date == 1
    assert len(cleaned) == 1
