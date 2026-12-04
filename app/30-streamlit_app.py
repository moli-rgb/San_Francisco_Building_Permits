"""Streamlit app: how long will a San Francisco building permit take?

Run it with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.predict import PermitDelayModel, build_record  # noqa: E402
MODELS_DIR = ROOT / "models"
OPTIONS_PATH = MODELS_DIR / "app_options.json"
FIGURES_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(
    page_title="SF permit delay predictor",
    page_icon="🏗️",
    layout="wide",
)


@st.cache_resource
def load_model() -> PermitDelayModel:
    return PermitDelayModel(MODELS_DIR)


@st.cache_data
def load_options() -> dict:
    return json.loads(OPTIONS_PATH.read_text())


@st.cache_data
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def index_of(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def render_prediction(result: dict) -> None:
    p_same = result["p_same_day"]
    median = result["median_days"]
    slow = result["slow_case_days"]
    fast = result["fast_if_reviewed_days"]
    slow_reviewed = result["slow_if_reviewed_days"]

    left, right = st.columns([1.1, 1])

    with left:
        st.metric("Chance it is issued the same day", f"{p_same:.0%}")
        st.metric("Typical wait (median)", f"{median:,} days")
        st.metric("9 in 10 permits are issued within", f"{slow:,} days")

    with right:
        if p_same >= 0.5:
            st.success(
                "Most permits of this kind are issued over the counter, the same day "
                "they are filed."
            )
        else:
            st.warning(
                "This permit type usually needs plan review. If it is not issued the "
                f"same day, expect roughly {fast:,} to {slow_reviewed:,} days."
            )
        st.caption(
            "Estimates come from permits filed between 2019 and 2026 in San Francisco. "
            "They describe the queue, not a promise from the city."
        )


def render_drivers(model: PermitDelayModel, record: dict) -> None:
    st.subheader("What pushes this estimate up or down")
    explanation = model.explain(record, top_n=8)
    explanation["effect"] = explanation["contribution_log_days"].map(
        lambda value: "longer wait" if value > 0 else "shorter wait"
    )
    table = explanation.assign(
        contribution=explanation["contribution_log_days"].round(1)
    )[["feature", "value", "contribution", "effect"]]
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "SHAP values from the median model, in days. Positive numbers push the "
        "predicted wait up, negative numbers pull it down."
    )


def predict_tab() -> None:
    model = load_model()
    options = load_options()

    st.title("How long will this permit take?")
    st.write(
        "Enter the permit details and the model returns the typical wait, the chance "
        "it is issued the same day, and the slow case worth planning for."
    )

    with st.form("permit_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            permit_type = st.selectbox(
                "Permit type",
                options["permit_type_definition"],
                index=index_of(options["permit_type_definition"], "additions alterations or repairs"),
            )
            district = st.selectbox("Supervisor district", options["supervisor_district"])
            neighborhood = st.selectbox("Neighborhood", options["neighborhood"])
            zipcode = st.selectbox("ZIP code", options["zipcode"])

        with col2:
            existing_use = st.selectbox("Existing use", options["existing_use"])
            proposed_use = st.selectbox("Proposed use", options["proposed_use"])
            existing_construction = st.selectbox(
                "Existing construction type", options["existing_construction_type"]
            )
            proposed_construction = st.selectbox(
                "Proposed construction type", options["proposed_construction_type"]
            )

        with col3:
            estimated_cost = st.number_input(
                "Estimated construction cost (USD)", min_value=0, value=50_000, step=5_000
            )
            existing_stories = st.number_input(
                "Existing stories", min_value=0, max_value=40, value=2
            )
            proposed_stories = st.number_input(
                "Proposed stories", min_value=0, max_value=40, value=2
            )
            existing_units = st.number_input("Existing units", min_value=0, value=1)
            proposed_units = st.number_input("Proposed units", min_value=0, value=1)

        col4, col5 = st.columns(2)
        with col4:
            submission = st.selectbox(
                "Application submission method", options["application_submission_method"]
            )
        with col5:
            adu = st.selectbox("Accessory dwelling unit (ADU)", options["adu"])

        submitted = st.form_submit_button("Estimate the wait")

    if not submitted:
        st.info("Fill in the details and press Estimate the wait.")
        return

    record = build_record(
        permit_type_definition=permit_type,
        supervisor_district=district,
        neighborhood=neighborhood,
        zipcode=zipcode,
        existing_use=existing_use,
        proposed_use=proposed_use,
        existing_construction_type=existing_construction,
        proposed_construction_type=proposed_construction,
        application_submission_method=submission,
        adu=adu,
        fire_only_permit="N",
        number_of_existing_stories=existing_stories,
        number_of_proposed_stories=proposed_stories,
        estimated_cost=estimated_cost,
        existing_units=existing_units,
        proposed_units=proposed_units,
        filed_date=pd.Timestamp.today().normalize(),
    )

    result = model.predict_one(record)
    st.divider()
    render_prediction(result)

    reference = next(
        (
            row
            for row in options["permit_type_stats"]
            if row["permit_type_definition"] == permit_type
        ),
        None,
    )
    if reference:
        st.caption(
            f"Reference for {permit_type}: {reference['n']:,} permits filed 2019-2026, "
            f"median {reference['median_days']:.0f} days, 90th percentile "
            f"{reference['p90_days']:.0f} days."
        )

    st.divider()
    render_drivers(model, record)


def data_tab() -> None:
    st.title("What the data says")
    figures = [
        ("01_days_distribution.png", "Waiting times are extremely uneven"),
        ("02_median_days_by_type.png", "Permit type decides most of the wait"),
        ("03_trend_by_year.png", "How the wait has moved over the years"),
        ("06_shap_summary.png", "What the model learned to rely on"),
        ("04_lift_by_decile.png", "Slow predictions really are slower"),
        ("05_calibration.png", "The same-day probability is calibrated"),
    ]
    for filename, caption in figures:
        path = FIGURES_DIR / filename
        if path.exists():
            st.subheader(caption)
            st.image(str(path), use_container_width=True)


def model_tab() -> None:
    st.title("Model and limits")
    metrics = load_metrics()
    if metrics:
        col1, col2, col3 = st.columns(3)
        col1.metric("Median-model MAE, all permits", f"{metrics['median_model']['mae_days']:.1f} days")
        col2.metric(
            "MAE for permits that need review",
            f"{metrics['median_model_non_otc']['mae_days']:.1f} days",
        )
        col3.metric("Same-day classifier AUC", f"{metrics['same_day']['auc']:.2f}")

        st.write(
            f"Trained on {metrics['train_rows']:,} permits filed "
            f"{metrics['train_period'][0]} to {metrics['train_period'][1]}; tested on "
            f"{metrics['test_rows']:,} permits filed {metrics['test_period'][0]} to "
            f"{metrics['test_period'][1]}."
        )
        st.subheader("By permit type")
        st.dataframe(pd.DataFrame(metrics["by_permit_type"]), hide_index=True, use_container_width=True)

    st.subheader("What this model does not do")
    st.markdown(
        """
- It only covers permits that were **issued**. Permits still in review are not in
  the training data, so the model cannot tell you about a permit that never comes out.
- It predicts the **queue**, not the outcome. It says nothing about whether a
  permit will be approved.
- Rare permit types have little history, so their estimates are weak.
- The data is a 200,000-row download, not the full 450,000-row dataset.
- It has no information about the applicant, the architect, or how complete the
  first submission is, which are the things a plan checker actually reacts to.
        """
    )


def main() -> None:
    if not OPTIONS_PATH.exists():
        st.error(
            "models/app_options.json is missing. Run "
            "`python -m scripts.build_app_options` first."
        )
        return

    tab1, tab2, tab3 = st.tabs(["Predict", "Data", "Model and limits"])
    with tab1:
        predict_tab()
    with tab2:
        data_tab()
    with tab3:
        model_tab()


if __name__ == "__main__":
    main()
