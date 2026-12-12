"""check_census_files.py - Phase 1: check both census files against the shared schema.

For each file it prints: the columns in order compared with the schema, the number of rows,
duplicate area_code values, missing values per column, and percentages outside 0-100.
Exit code 1 if any ERROR was found (missing cells are reported as warnings: they are
expected and handled by the server).
"""
import sys
from pathlib import Path

import pandas as pd

from build_census_files import SCHEMA

HERE = Path(__file__).resolve().parent
FILES = {"census.canada": HERE / "data" / "canada_census_2021.csv",
         "census.usa": HERE / "data" / "usa_census_2021.csv"}
EXPECTED_ROWS = {"census.canada": 292, "census.usa": 600}
PCT_COLUMNS = ["pct_age_65_plus", "pct_bachelor_or_higher", "unemployment_rate", "pct_foreign_born"]
NUMERIC = SCHEMA[4:]


def check(topic, path):
    errors = 0
    print(f"=== {path.name}  (topic {topic})")
    table = pd.read_csv(path, dtype={"area_code": str})
    cols = list(table.columns)
    if cols == SCHEMA:
        print(f"columns : OK, {len(cols)} columns in schema order")
    else:
        errors += 1
        print("columns : ERROR")
        for i, (want, got) in enumerate(zip(SCHEMA, cols + [None] * len(SCHEMA))):
            print(f"   {i:2d} expected {want:30s} got {got}  {'' if want == got else '<--'}")
    rows = len(table)
    flag = "OK" if rows == EXPECTED_ROWS[topic] else "WARNING (expected %d)" % EXPECTED_ROWS[topic]
    print(f"rows    : {rows}  {flag}")
    dup = table["area_code"][table["area_code"].duplicated()].tolist()
    if dup:
        errors += 1
    print(f"duplicate area_code: {len(dup)} {dup[:10] if dup else ''}")
    if topic == "census.usa":
        bad = table["area_code"][table["area_code"].str.len() != 5].tolist()
        if bad:
            errors += 1
        print(f"FIPS codes not 5 digits: {len(bad)}")
    countries = sorted(table["country"].unique())
    print(f"country values: {countries}")
    for c in NUMERIC:
        if not pd.api.types.is_numeric_dtype(table[c]):
            errors += 1
            print(f"ERROR: column {c} is not numeric")
    missing = table.isna().sum()
    print("missing values per column:")
    for c in SCHEMA:
        print(f"   {c:30s} {int(missing[c])}")
    for c in PCT_COLUMNS:
        outside = table[(table[c] < 0) | (table[c] > 100)]
        if len(outside):
            errors += 1
        print(f"percent outside 0-100 in {c:24s}: {len(outside)}")
    neg = int((table[NUMERIC] < 0).sum().sum())
    if neg:
        errors += 1
    print(f"negative numeric values: {neg}")
    print(f"result  : {'OK - no errors' if errors == 0 else f'{errors} ERROR(S)'}\n")
    return errors


def main():
    total = sum(check(t, p) for t, p in FILES.items())
    print("ALL FILES OK" if total == 0 else f"TOTAL ERRORS: {total}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
