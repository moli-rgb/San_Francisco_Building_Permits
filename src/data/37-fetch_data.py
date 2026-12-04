"""Download the San Francisco Building Permits dataset from DataSF.

The dataset is public and needs no account or API key. It is published through
Socrata at https://data.sfgov.org/resource/p4e4-a5a7 (Building Permits filed on
or after January 1, 2013).

We pull only the columns the model uses, only permits that already have both a
filed date and an issued date (otherwise the target is unknown), and we cap the
number of rows so a fresh clone builds in about a minute.

Usage:
    python -m src.data.fetch_data --out data/raw/permits_raw.csv --limit 200000
"""

from __future__ import annotations

import argparse
import pathlib
import urllib.parse
import urllib.request

DATASET_ID = "p4e4-a5a7"
BASE_URL = f"https://data.sfgov.org/resource/{DATASET_ID}.csv"

COLUMNS = [
    "permit_number",
    "permit_type",
    "permit_type_definition",
    "filed_date",
    "issued_date",
    "status",
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "estimated_cost",
    "existing_use",
    "proposed_use",
    "existing_units",
    "proposed_units",
    "existing_construction_type",
    "proposed_construction_type",
    "supervisor_district",
    "neighborhoods_analysis_boundaries",
    "zipcode",
    "application_submission_method",
    "adu",
    "fire_only_permit",
]

# Only permits that have been issued: the target is days from filing to issuance.
WHERE = "issued_date IS NOT NULL AND filed_date IS NOT NULL"


def build_url(limit: int) -> str:
    query = urllib.parse.urlencode(
        {"$select": ",".join(COLUMNS), "$where": WHERE, "$limit": str(limit)}
    )
    return f"{BASE_URL}?{query}"


def download(url: str, out_path: pathlib.Path, timeout: int = 300) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = response.read()
    out_path.write_bytes(payload)
    rows = payload.count(b"\n") - 1  # minus the header line
    return max(rows, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/permits_raw.csv", type=pathlib.Path)
    parser.add_argument(
        "--limit",
        default=200_000,
        type=int,
        help="Maximum rows to download (the dataset holds ~450k issued permits).",
    )
    args = parser.parse_args()

    url = build_url(args.limit)
    print(f"GET {url[:120]}...")
    rows = download(url, args.out)
    print(f"wrote {rows:,} rows to {args.out}")


if __name__ == "__main__":
    main()
