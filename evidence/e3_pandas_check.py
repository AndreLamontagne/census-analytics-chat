"""E3: check the numbers of one chart from the tests in pandas, straight from the CSV files.

Chart: charts/q_5c6ee3f4_bar.csv, drawn in the C1 test conversation for
"Compare the median age of Canadian provinces and US states"
(query_census topic=both, metric=median_age, group_by=region, agg=mean, top 10).
Run from census_final_project/:  python evidence/e3_pandas_check.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
chart = pd.read_csv(ROOT / "charts" / "q_5c6ee3f4_bar.csv")
can = pd.read_csv(ROOT / "data" / "canada_census_2021.csv", dtype={"area_code": str})
usa = pd.read_csv(ROOT / "data" / "usa_census_2021.csv", dtype={"area_code": str})
both = pd.concat([can, usa], ignore_index=True)

ref = (both.groupby(["region", "country"])["median_age"].agg(["mean", "size"])
       .sort_values("mean", ascending=False).head(10).reset_index())
print("chart CSV (charts/q_5c6ee3f4_bar.csv):")
print(chart.to_string(index=False))
print("\npandas: both.groupby(['region', 'country'])['median_age'].agg(['mean', 'size']), largest 10:")
print(ref.round(4).to_string(index=False))

merged = chart.merge(ref, left_on=["group", "country"], right_on=["region", "country"], how="outer")
merged["diff"] = (merged["value"] - merged["mean"]).abs()
same_groups = merged["value"].notna().all() and merged["mean"].notna().all()
match = same_groups and (merged["diff"] < 1e-3).all() and (merged["n"] == merged["size"]).all()
print(f"\nsame 10 groups: {same_groups}; largest |difference| {merged['diff'].max():.6f}; "
      f"same n per group: {(merged['n'] == merged['size']).all()}")
print("MATCH" if match else "MISMATCH")
