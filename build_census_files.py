"""build_census_files.py - Phase 1: build data/canada_census_2021.csv and data/usa_census_2021.csv.

The course provides two synthetic practice files (raw/*_synthetic.csv). This script
  1. reads them with area_code as text (US FIPS codes keep their leading zeros),
  2. puts the 15 schema columns in the required order,
  3. checks / fills median_household_income_usd from the local-currency income
     (Canada: CAD -> USD with one yearly rate; USA: already USD),
  4. writes the two files into data/.

Usage:
    python build_census_files.py                 # keep the USD column of the provided file
    python build_census_files.py --recompute     # recompute it with --cad-to-usd
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = ["country", "region", "area_code", "area_name", "population", "land_area_km2",
          "pop_density", "median_age", "pct_age_65_plus", "median_household_income",
          "median_household_income_usd", "pct_bachelor_or_higher", "unemployment_rate",
          "avg_household_size", "pct_foreign_born"]

# Rate implied by the provided Canadian file: median_household_income_usd / median_household_income.
# (See report question D2 for the comparison with the Bank of Canada 2021 annual average.)
DEFAULT_CAD_TO_USD = 0.7454

HERE = Path(__file__).resolve().parent


def build(src, dst, country, recompute, cad_to_usd):
    table = pd.read_csv(src, dtype={"area_code": str})
    missing = [c for c in SCHEMA if c not in table.columns and c != "median_household_income_usd"]
    if missing:
        raise SystemExit(f"{src.name}: missing columns {missing}")
    table = table[table["country"] == country].copy()
    if country == "USA":
        table["area_code"] = table["area_code"].str.zfill(5)        # 5-digit FIPS
        rate = 1.0
    else:
        rate = cad_to_usd
    if recompute or "median_household_income_usd" not in table.columns:
        table["median_household_income_usd"] = (table["median_household_income"] * rate).round(0)
    else:
        known = table.dropna(subset=["median_household_income", "median_household_income_usd"])
        implied = (known["median_household_income_usd"] / known["median_household_income"]).median()
        print(f"{src.name}: implied local->USD rate = {implied:.4f}")
    table = table[SCHEMA]
    dst.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dst, index=False)
    print(f"wrote {dst.relative_to(HERE)}: {len(table)} rows, {len(table.columns)} columns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(HERE / "raw"))
    ap.add_argument("--out-dir", default=str(HERE / "data"))
    ap.add_argument("--recompute", action="store_true", help="recompute the USD column")
    ap.add_argument("--cad-to-usd", type=float, default=DEFAULT_CAD_TO_USD)
    args = ap.parse_args()
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    build(raw / "canada_census_2021_synthetic.csv", out / "canada_census_2021.csv", "Canada",
          args.recompute, args.cad_to_usd)
    build(raw / "usa_census_2021_synthetic.csv", out / "usa_census_2021.csv", "USA",
          args.recompute, args.cad_to_usd)


if __name__ == "__main__":
    main()
