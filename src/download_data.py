"""Reproducible Greater Boston sold-property & assessment dataset downloader.

Fetches public residential sales (2024+) and tax assessment records from the
MassGIS Level 3 Property Tax Parcels FeatureServer (no API key required),
cleans missing/zero values, and saves the dataset to ``data/boston_housing.csv``.
"""

from pathlib import Path
import pandas as pd
import requests


MASSGIS_ASSESS_URL = (
    "https://arcgisserver.digital.mass.gov/arcgisserver/rest/services/"
    "AGOL/MassachusettsPropertyTaxParcels/FeatureServer/4/query"
)

USE_CODE_TO_PROPERTY_TYPE = {
    "101": "Single Family",
    "102": "Condo",
    "104": "Multi-Family",
    "105": "Multi-Family",
}

TARGET_CITIES = (
    "BOSTON",
    "CAMBRIDGE",
    "SOMERVILLE",
    "BROOKLINE",
    "NEWTON",
    "MEDFORD",
    "ARLINGTON",
    "WATERTOWN",
    "QUINCY",
    "MALDEN",
)


def fetch_city_sales(city: str, max_records: int = 1500) -> list[dict]:
    """Fetch recent residential sales (2024+) for a single MA municipality."""
    where = (
        f"UPPER(CITY) = '{city}' "
        "AND USE_CODE IN ('101','102','104','105') "
        "AND LS_DATE >= '20240101' "
        "AND LS_PRICE >= 150000 AND LS_PRICE <= 5000000 "
        "AND TOTAL_VAL >= 50000 "
        "AND (RES_AREA >= 400 OR BLD_AREA >= 400)"
    )
    fields = (
        "SITE_ADDR,CITY,ZIP,USE_CODE,LS_DATE,LS_PRICE,TOTAL_VAL,"
        "RES_AREA,BLD_AREA,LOT_SIZE,YEAR_BUILT,NUM_ROOMS,STORIES_NUM,STYLE"
    )
    params = {
        "where": where,
        "outFields": fields,
        "resultOffset": 0,
        "resultRecordCount": max_records,
        "returnGeometry": "false",
        "f": "json",
    }
    resp = requests.get(MASSGIS_ASSESS_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    return [f["attributes"] for f in payload.get("features", [])]


def clean_records(records: list[dict]) -> pd.DataFrame:
    """Clean raw MassGIS L3_ASSESS records into the BayState Value v2 schema."""
    raw = pd.DataFrame(records)
    if raw.empty:
        raise RuntimeError("No records returned from MassGIS API.")

    df = pd.DataFrame()
    df["address"] = raw["SITE_ADDR"].fillna("").astype(str).str.strip()
    df["town"] = raw["CITY"].fillna("Boston").astype(str).str.strip().str.title()
    df["zip_code"] = (
        raw["ZIP"].fillna("02108").astype(str).str.strip().str.zfill(5).str[:5]
    )
    df["property_type"] = raw["USE_CODE"].map(USE_CODE_TO_PROPERTY_TYPE)
    df["style"] = raw["STYLE"].fillna("Unknown").astype(str).str.strip().str.title()
    df["rooms"] = pd.to_numeric(raw["NUM_ROOMS"], errors="coerce")
    df["stories"] = pd.to_numeric(raw["STORIES_NUM"], errors="coerce").fillna(2.0)
    res_area = pd.to_numeric(raw["RES_AREA"], errors="coerce").fillna(0.0)
    bld_area = pd.to_numeric(raw["BLD_AREA"], errors="coerce").fillna(0.0)
    df["living_sqft"] = res_area.where(res_area >= 400, bld_area)
    df["lot_sqft"] = pd.to_numeric(raw["LOT_SIZE"], errors="coerce").fillna(0.0)
    df["year_built"] = pd.to_numeric(raw["YEAR_BUILT"], errors="coerce")
    df["assessed_value"] = pd.to_numeric(raw["TOTAL_VAL"], errors="coerce")
    df["sale_date"] = raw["LS_DATE"].astype(str).str.strip()
    df["price"] = pd.to_numeric(raw["LS_PRICE"], errors="coerce")

    df = df.dropna(subset=["property_type", "living_sqft", "assessed_value", "price"])
    df = df[
        (df["living_sqft"] >= 400)
        & (df["living_sqft"] <= 10000)
        & (df["price"] >= 150_000)
        & (df["price"] <= 5_000_000)
        & (df["assessed_value"] >= 50_000)
    ].copy()

    df["rooms"] = df["rooms"].fillna(df["rooms"].median()).clip(lower=1, upper=20).astype(int)
    df["living_sqft"] = df["living_sqft"].astype(int)
    df["year_built"] = (
        df["year_built"].fillna(df["year_built"].median()).clip(lower=1700, upper=2027).astype(int)
    )
    df["assessed_value"] = df["assessed_value"].astype(float)
    df["price"] = df["price"].astype(float)

    return df.reset_index(drop=True)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / "boston_housing.csv"

    print("Fetching real 2024+ Greater Boston sold records from MassGIS...")
    all_records: list[dict] = []
    for city in TARGET_CITIES:
        city_rows = fetch_city_sales(city, max_records=1500)
        print(f"  {city.title()}: {len(city_rows)} records")
        all_records.extend(city_rows)

    df = clean_records(all_records)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} Greater Boston sold residential rows to {output_path}")


if __name__ == "__main__":
    main()
