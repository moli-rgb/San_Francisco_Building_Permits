# San Francisco Building Permit Delay Predictor

How long will a San Francisco building permit take to be issued? This project answers that with a set of LightGBM models trained on about 195,000 real permits from the city's open data portal, explains each estimate with SHAP, and serves it in a Streamlit app.

It started as an 8-cell exploration notebook. It is now a tested, reproducible pipeline with an honest evaluation.

![Distribution of days to issuance](reports/figures/01_days_distribution.png)

## What it does

For one permit, the app returns:

- the **chance it is issued the same day** (over-the-counter permits are)
- the **typical wait** (median days)
- the **slow case**: the number of days within which 9 in 10 similar permits are issued
- for permits that need plan review: a **fast-to-slow range**
- the **top factors** pushing the estimate up or down (SHAP)

## Key findings

- **55% of permits are issued the same day.** The other 45% spread out over months and years.
- **Permit type decides most of the wait.** Median days: OTC alterations 0, sign permits 9 to 17, demolitions 137, additions and alterations 231, new construction 398 to 495.
- **Recent waits look shorter, partly an artefact.** The median for new wood-frame construction falls from about 720 days (filed 2019) to about 110 days (filed 2026). Recent filings only appear once issued, so the newest years are biased toward fast permits (see limitations).
- The SHAP chart below shows which other inputs move the estimates.

![Median days by permit type](reports/figures/02_median_days_by_type.png)

## Results

The test set is **out of time**: models train on permits filed 2019 to 2024 (154,236 permits) and are scored on permits filed 2025 to 2026 (41,224 permits). A random split would leak information from the same weeks into the test set.

The baseline is the obvious alternative: "the usual median for this permit type".

| Metric (test set) | Baseline | Model |
|---|---:|---:|
| MAE, all permits (days) | 20.6 | **18.2** |
| MAE, permits that need review (days) | 98.8 | **70.6** |
| Same-day classifier, AUC | | **0.79** |
| Same-day classifier, accuracy | | 0.72 |
| 90th percentile model, share of permits at or under it | | 0.91 (target 0.90) |
| Fast-to-slow range for reviewed permits, coverage | | 0.75 (target 0.80) |

The gain over the baseline is small on all permits, because most of them are same-day and trivial. It is large where it matters: for permits that need review, error drops by 28%.

Calibration of the same-day probability, and predicted against actual wait by decile for reviewed permits:

| Calibration | Ranking by predicted speed |
|---|---|
| ![Calibration](reports/figures/05_calibration.png) | ![Lift by decile](reports/figures/04_lift_by_decile.png) |

### What the model relies on

![SHAP summary](reports/figures/06_shap_summary.png)

## Limitations

These matter, and the app repeats them.

- **It overestimates on average for reviewed permits** (mean error +18 days, against +48 for the baseline). The ranking is right (see the lift chart), but read the numbers for slow permits as a planning figure, not a forecast.
- **Only issued permits are in the data.** Permits still in review or abandoned never appear, so the model is blind to the longest waits.
- **It predicts the queue, not the decision.** It says nothing about whether a permit will be approved.
- **No information about the application itself**: the applicant, the architect, or how complete the first submission was. Those drive real plan-check time.
- **Rare permit types have little history.** Estimates for them are weak.
- **The download is capped at 200,000 rows** of the roughly 450,000 available.
- Permits that took more than three years, or have a negative duration, are dropped as data artefacts. Counts are in the cleaning report printed by `build_dataset`.

## How it works

```text
DataSF Socrata API
        |
 src/data/fetch_data.py       download only issued permits, only needed columns
        |
 src/data/build_dataset.py    cleaning rules + features + time-based split
        |
 src/models/train.py          5 LightGBM models, metrics, artifacts
        |
 src/models/predict.py        one place where a permit record becomes a number
        |
 app/streamlit_app.py         Predict, Data and Model tabs
```

Five models, each answering one question:

| Model | Question | Type |
|---|---|---|
| `clf_same_day` | Will it be issued the same day? | classifier |
| `med_all` | Typical wait | quantile 0.5 |
| `q90_all` | Slow case, 9 in 10 are issued within | quantile 0.9 |
| `q10_pos`, `q90_pos` | Range if it goes to review | quantile 0.1 and 0.9, log days |

The target is zero-inflated (most permits are 0 days), which is why a single average-based regressor is the wrong tool. Quantile models plus a same-day classifier fit the shape of the data.

## Run it

Requires Python 3.10 or newer.

```bash
git clone <this repo>
cd <this repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 1. get the data (public, no API key), about 1 minute
python -m src.data.fetch_data

# 2. clean it and build features
python -m src.data.build_dataset

# 3. train the models and write metrics (about 30 seconds)
python -m src.models.train

# 4. figures and app options
python -m scripts.make_reports
python -m scripts.build_app_options

# 5. launch the app
streamlit run app/streamlit_app.py
```

The repository already includes trained models in `models/` and figures in `reports/`, so you can skip to step 5.

### Tests

```bash
python -m pytest tests -q
```

18 tests cover the cleaning rules, the feature engineering, the prediction path (including unknown categories and missing columns) and the Streamlit app rendering.

### Docker

```bash
docker build -t sf-permit-delay .
docker run --rm -p 8501:8501 sf-permit-delay
```

Then open http://localhost:8501.

## Project structure

```text
app/streamlit_app.py        the app
src/data/                   download, cleaning, features, split
src/models/                 training and prediction
src/evaluation/metrics.py   metrics and baseline
scripts/                    figures and app options
models/                     trained LightGBM boosters + metadata
reports/                    metrics.json and figures
tests/                      pytest suite
```

## Data

[Building Permits filed on or after January 1, 2013](https://data.sfgov.org/Housing-and-Buildings/Building-Permits-filed-on-or-after-January-1-2013/p4e4-a5a7), published by the City and County of San Francisco on DataSF (Socrata dataset `p4e4-a5a7`). The data is not stored in this repository.

## Possible next steps

- Reduce the overestimate for reviewed permits with a calibration step on a held-out period
- Add permit description text (TF-IDF or embeddings) as a feature
- Add workload features such as the number of permits filed in the previous 30 days
- Train on the full 450,000 rows
- Deploy a public demo

## Author

Mostafa Ali. [GitHub](https://github.com/moli-rgb)

Licensed under the MIT License.
