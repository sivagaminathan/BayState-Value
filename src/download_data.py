"""Reproducible real-world City of Boston residential property dataset downloader.

Fetches public residential property assessment records from the City of Boston
Open Data CKAN API (no API key required), cleans missing/zero values, maps
land-use codes to property types, and saves the cleaned dataset to
``data/boston_housing.csv``.
"""

from pathlib import Path
import pandas as pd
import requests


CKAN_URL = "https://data.boston.gov/api/3/action/datastore_search"
RESOURCE_ID = "ee73430d-96c0-423e-ad21-c4cfb54c8961"

LU_TO_PROPERTY_TYPE = {
    "R1": "Single Family",
    "CD": "Condo",
    "R2": "Multi-Family",
    "R3": "Multi-Family",
    "R4": "Multi-Family",
    "A": "Multi-Family",
}


def _parse_numeric(series: pd.Series) -> pd.Series:
    """Strip commas/dollar signs and coerce to numeric."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.strip(),
        errors="coerce",
    )


def fetch_boston_records(total_limit: int = 10000, batch_size: int = 5000) -> list[dict]:
    """Fetch records in batches from the City of Boston CKAN datastore API."""
    records: list[dict] = []
    for offset in range(0, total_limit, batch_size):
        params = {
            "resource_id": RESOURCE_ID,
            "limit": batch_size,
            "offset": offset,
        }
        resp = requests.get(CKAN_URL, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("success"):
            raise RuntimeError(f"CKAN API returned unsuccessful response at offset {offset}")
        batch = payload["result"]["records"]
        if not batch:
            break
        records.extend(batch)
    return records


def clean_records(records: list[dict]) -> pd.DataFrame:
    """Clean raw CKAN records into the BayState Value schema."""
    raw = pd.DataFrame(records)

    # Filter to residential land-use codes
    raw = raw[raw["LU"].isin(LU_TO_PROPERTY_TYPE.keys())].copy()

    df = pd.DataFrame()
    df["town"] = raw["CITY"].fillna("Boston").astype(str).str.strip().str.title()
    df["zip_code"] = (
        raw["ZIP_CODE"]
        .fillna("02108")
        .astype(str)
        .str.strip()
        .str.zfill(5)
        .str[:5]
    )
    df["property_type"] = raw["LU"].map(LU_TO_PROPERTY_TYPE)
    df["bedrooms"] = _parse_numeric(raw["BED_RMS"])
    full_bth = _parse_numeric(raw["FULL_BTH"]).fillna(0.0)
    hlf_bth = _parse_numeric(raw["HLF_BTH"]).fillna(0.0)
    df["bathrooms"] = full_bth + 0.5 * hlf_bth
    df["living_sqft"] = _parse_numeric(raw["LIVING_AREA"])
    df["lot_sqft"] = _parse_numeric(raw["LAND_SF"]).fillna(0.0)
    df["year_built"] = _parse_numeric(raw["YR_BUILT"])
    df["price"] = _parse_numeric(raw["TOTAL_VALUE"])

    # Drop rows with invalid/missing core fields or extreme non-residential outliers
    df = df.dropna(subset=["bedrooms", "living_sqft", "price"])
    df = df[
        (df["living_sqft"] >= 300)
        & (df["living_sqft"] <= 15000)
        & (df["price"] >= 100_000)
        & (df["price"] <= 15_000_000)
        & (df["bathrooms"] >= 0.5)
        & (df["bedrooms"] >= 0)
    ].copy()

    df["bedrooms"] = df["bedrooms"].astype(int)
    df["living_sqft"] = df["living_sqft"].astype(int)
    df["year_built"] = df["year_built"].fillna(df["year_built"].median()).astype(int)

    return df.reset_index(drop=True)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / "boston_housing.csv"

    print("Fetching real property assessment records from data.boston.gov...")
    records = fetch_boston_records(total_limit=10000, batch_size=5000)
    df = clean_records(records)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} real Boston residential rows to {output_path}")


if __name__ == "__main__":
    main()
