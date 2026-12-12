"""test_census_ml.py - compare my census_ml.py with scikit-learn on the same data.

Loads the CSVs directly (no Kafka), runs one regression and one clustering per country
(plus one with both countries), and prints PASS / FAIL:
  - linear regression (normal equation): R² train and test must match to 4 decimals;
  - KMeans: my inertia must be within 2% of sklearn KMeans(n_clusters=k, n_init=10,
    random_state=seed) on the same z-scored data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score as sk_r2

import census_ml as ml

HERE = Path(__file__).resolve().parent
DATA = {"canada": HERE / "data" / "canada_census_2021.csv",
        "usa": HERE / "data" / "usa_census_2021.csv"}

REGRESSIONS = [
    ("canada", "median_household_income_usd", ["pct_bachelor_or_higher", "unemployment_rate"]),
    ("usa", "median_household_income_usd", ["pct_bachelor_or_higher", "unemployment_rate"]),
    ("both", "median_household_income_usd", ["pct_bachelor_or_higher"]),
]
CLUSTERINGS = [
    ("canada", ["median_age", "pop_density"], 3),
    ("usa", ["median_household_income_usd", "pct_bachelor_or_higher"], 4),
    ("both", ["median_age", "pct_foreign_born", "pct_age_65_plus"], 4),
]


def load(topic):
    if topic == "both":
        return pd.concat([load("canada"), load("usa")], ignore_index=True)
    return pd.read_csv(DATA[topic], dtype={"area_code": str})


def test_regression(topic, target, features, seed=42, test_size=0.2):
    table = load(topic).dropna(subset=[target] + features)
    X, y = table[features].to_numpy(float), table[target].to_numpy(float)
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, test_size=test_size, seed=seed)
    b0, b = ml.fit_linear_regression(X_tr, y_tr)
    mine_tr = ml.r2_score(y_tr, ml.predict(X_tr, b0, b))
    mine_te = ml.r2_score(y_te, ml.predict(X_te, b0, b))
    sk = LinearRegression().fit(X_tr, y_tr)                  # same split, same rows
    sk_tr, sk_te = sk_r2(y_tr, sk.predict(X_tr)), sk_r2(y_te, sk.predict(X_te))
    ok = round(mine_tr, 4) == round(sk_tr, 4) and round(mine_te, 4) == round(sk_te, 4)
    print(f"[{'PASS' if ok else 'FAIL'}] linreg {topic:6s} {target} ~ {features}")
    print(f"        mine:    R2 train {mine_tr:.4f}  R2 test {mine_te:.4f}  RMSE test "
          f"{ml.rmse(y_te, ml.predict(X_te, b0, b)):.1f}  intercept {b0:.2f}  coefs {np.round(b, 3).tolist()}")
    print(f"        sklearn: R2 train {sk_tr:.4f}  R2 test {sk_te:.4f}  "
          f"intercept {sk.intercept_:.2f}  coefs {np.round(sk.coef_, 3).tolist()}")
    return ok


def test_kmeans(topic, features, k, seed=42):
    table = load(topic).dropna(subset=features)
    Z, _, _ = ml.zscore(table[features].to_numpy(float))
    _, _, mine = ml.kmeans(Z, k, seed=seed, n_init=10)
    sk = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z).inertia_
    diff = abs(mine - sk) / sk * 100
    ok = diff <= 2.0
    print(f"[{'PASS' if ok else 'FAIL'}] kmeans {topic:6s} k={k} {features}")
    print(f"        mine inertia {mine:.4f}   sklearn inertia {sk:.4f}   difference {diff:.3f}%")
    return ok


def main():
    results = [test_regression(*r) for r in REGRESSIONS]
    results += [test_kmeans(*c) for c in CLUSTERINGS]
    table = load("usa").dropna(subset=["median_household_income_usd", "pct_bachelor_or_higher"])
    Z, _, _ = ml.zscore(table[["median_household_income_usd", "pct_bachelor_or_higher"]].to_numpy(float))
    curve = ml.elbow(Z)
    print("elbow usa income+education:", {k: round(v, 1) for k, v in curve.items()},
          "-> picked k =", ml.pick_elbow(curve))
    passed = sum(results)
    print(f"\n{passed}/{len(results)} comparisons PASS")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
