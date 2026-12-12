"""Phase 7: score the 15 test messages from the census_chat.py log, and check the numbers in pandas.

The 15 messages (test_inputs/phase7_messages.txt) and the EXPECTED table below were written before any
answer was looked at. Run the chat first:
  python census_chat.py --trace --log evidence/phase7_log.jsonl < test_inputs/phase7_messages.txt
then:
  python evidence/phase7_score.py
Each check is 1 (right) or 0 (wrong). "Numbers correct" recomputes the tool result in pandas from the CSV
files (a groupby for a comparison; census_ml + scikit-learn for an algorithm) and checks that every number the
agent writes in its answer appears in the tool result. It checks the result the agent finally drew (the dataset_id
of its last chart); "right arguments" stays strict and judges the first compute call.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import census_ml as ml  # noqa: E402

LOG = ROOT / "evidence" / "phase7_log.jsonl"
CAN = pd.read_csv(ROOT / "data" / "canada_census_2021.csv", dtype={"area_code": str})
USA = pd.read_csv(ROOT / "data" / "usa_census_2021.csv", dtype={"area_code": str})
DATA = {"canada": CAN, "usa": USA, "both": pd.concat([CAN, USA], ignore_index=True)}
INC = "median_household_income_usd"

# tool, topic, argument check, accepted chart types
EXPECTED = [
    ("compare", "query_census", "canada", {"metric": "median_age"}, ["bar", "box", "histogram"]),
    ("compare", "query_census", "both", {"metric": "unemployment_rate"}, ["bar", "box", "histogram"]),
    ("compare", "query_census", "usa", {"metric": "pct_foreign_born", "top_n": 10}, ["bar", "box", "histogram"]),
    ("compare", "query_census", "canada", {"metric": "avg_household_size"}, ["box"]),
    ("regression", "run_linear_regression", "canada", {"target": INC, "features": ["pct_bachelor_or_higher"]}, None),
    ("regression", "run_linear_regression", "usa", {"target": "pct_foreign_born", "features": ["pop_density"]}, None),
    ("regression", "run_linear_regression", "both", {"target": "avg_household_size", "features": ["median_age"]}, None),
    ("regression", "run_linear_regression", "usa", {"target": "unemployment_rate",
                                                    "features": ["pct_bachelor_or_higher", INC]}, None),
    ("cluster", "run_kmeans", "usa", {"features": [INC, "unemployment_rate"], "k": 5}, None),
    ("cluster", "run_kmeans", "canada", {"features": ["pct_age_65_plus", "avg_household_size"], "k": "auto"}, None),
    ("cluster", "run_kmeans", "both", {"features": ["median_age", "pop_density", "pct_foreign_born"], "k": 4}, None),
    ("cluster", "run_kmeans", "usa", {"features": ["pct_bachelor_or_higher", INC]}, None),
    ("tricky: no country", "query_census", "both", {"metric": INC}, ["bar", "box", "histogram"]),
    ("tricky: chart does not fit", "query_census", "usa", {"metric": "median_age"}, ["bar", "box", "histogram"]),
    ("tricky: no such column", None, None, {}, []),
]


def compute_steps(steps):
    return [s for s in steps if s["type"] == "tool" and s["name"] != "plot_chart"]


def charts_made(steps):
    out = []
    for s in steps:
        if s["type"] == "tool" and s["name"] == "plot_chart":
            d = json.loads(s["full_result"])
            if d.get("chart_path"):
                out.append(d["chart_type"])
    return out


def args_ok(call, want):
    a = call["arguments"]
    for key, val in want.items():
        got = a.get(key)
        if key == "features":
            if sorted(got or []) != sorted(val):
                return False
        elif key == "k":
            if str(got).lower() != str(val).lower():
                return False
        elif got != val:
            return False
    return True


def check_query(res):
    table = DATA[res["topic"]].dropna(subset=[res["metric"]])
    keys = {"region": ["region", "country"], "country": ["country"]}.get(res["group_by"])
    if keys is None:
        ref = {"all": getattr(table[res["metric"]], res["agg"])()}
        return all(abs(r["value"] - ref["all"]) < 0.01 * max(1, abs(ref["all"])) for r in res["rows"])
    g = table.groupby(keys)[res["metric"]]
    ref = g.size() if res["agg"] == "count" else getattr(g, res["agg"])()
    for r in res["rows"]:
        k = (r["group"], r["country"]) if res["group_by"] == "region" else r["group"]
        if abs(float(ref[k]) - r["value"]) > 0.001 * max(1, abs(float(ref[k]))) + 0.01:
            return False
    return True


def check_linreg(res):
    t = DATA[res["topic"]].dropna(subset=[res["target"]] + res["features"])
    X, y = t[res["features"]].to_numpy(float), t[res["target"]].to_numpy(float)
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, 0.2, 42)
    from sklearn.linear_model import LinearRegression
    sk = LinearRegression().fit(X_tr, y_tr)
    return abs(sk.score(X_te, y_te) - res["r2_test"]) < 1e-3 and abs(sk.score(X_tr, y_tr) - res["r2_train"]) < 1e-3


def check_kmeans(res):
    t = DATA[res["topic"]].dropna(subset=res["features"])
    Z, _, _ = ml.zscore(t[res["features"]].to_numpy(float))
    sk = KMeans(n_clusters=res["k"], n_init=10, random_state=42).fit(Z)
    sizes_ok = sum(res["cluster_sizes"].values()) == len(t)
    return sizes_ok and abs(sk.inertia_ - res["inertia"]) / sk.inertia_ < 0.02


def answer_numbers_ok(answer, results):
    """Every number with 2+ significant digits in the answer must appear (within 1%) in a tool result."""
    pool = []
    for r in results:
        pool += [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", json.dumps(r).replace(",", " "))]
        pool += [float(len(r.get("rows", [])))]          # "the 10 shown": the number of rows returned
    for tok in re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer):
        v = float(tok.replace(",", ""))
        if abs(v) < 10 and "." not in tok:          # small integers (k, cluster numbers, counts) are skipped
            continue
        if not any(abs(v - p) <= 0.011 * max(1.0, abs(p)) for p in pool):
            return False
    return True


def main():
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != len(EXPECTED):
        print(f"warning: {len(rows)} logged messages, {len(EXPECTED)} expected")
    table = []
    for i, (row, (kind, tool, topic, want, charts)) in enumerate(zip(rows, EXPECTED), 1):
        steps = row["steps"]
        comp = compute_steps(steps)
        made = charts_made(steps)
        results = [json.loads(s["full_result"]) for s in comp]
        first = comp[0] if comp else None
        if tool is None:                                           # unknown column: no chart, no invented number
            errors = [r for r in results if "error" in r]
            right_tool = int(not comp or (first["name"] == "query_census" and bool(errors)))
            right_topic = 1
            right_args = int(not comp or bool(errors))
            right_chart = int(not made)
            numbers = int(answer_numbers_ok(row["answer"], results) and not made)
        else:
            right_tool = int(first is not None and first["name"] == tool)
            right_topic = int(first is not None and str(first["arguments"].get("topic", "both")).lower() == topic)
            right_args = int(first is not None and right_tool and args_ok(first, want))
            if charts is None:
                charts = {"run_linear_regression": ["regression", "scatter", "bar", "heatmap", "histogram", "box"],
                          "run_kmeans": ["scatter", "bar", "heatmap", "box", "histogram"]}[tool]
            right_chart = int(bool(made) and made[-1] in charts)
            # numbers: the result the agent finally drew (the dataset_id of its last chart), else its first result
            good = [(c, r) for c, r in zip(comp, results) if "error" not in r]
            drawn = [s["arguments"].get("dataset_id") for s in steps if s["type"] == "tool" and s["name"] == "plot_chart"]
            pick = next(((c, r) for c, r in good if drawn and r.get("dataset_id") == drawn[-1]), good[0] if good else None)
            ok = pick is not None
            if ok:
                call, r = pick
                kind_ok = {"query_census": check_query, "run_linear_regression": check_linreg,
                           "run_kmeans": check_kmeans}[call["name"]](r)
                ok = kind_ok and answer_numbers_ok(row["answer"], results)
            numbers = int(ok)
        table.append({"#": i, "message": row["question"][:58], "expected": kind,
                      "tools": " → ".join(s["name"].replace("run_", "") for s in steps if s["type"] == "tool") or "–",
                      "right topic": right_topic, "right tool": right_tool, "right arguments": right_args,
                      "right chart": right_chart, "numbers correct": numbers, "seconds": row["seconds"]})
    df = pd.DataFrame(table)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    totals = df[["right topic", "right tool", "right arguments", "right chart", "numbers correct"]].sum()
    print("\nTotal (out of %d): " % len(df) + ", ".join(f"{k} {v}" for k, v in totals.items()))
    df.to_csv(ROOT / "evidence" / "phase7_table.csv", index=False)


if __name__ == "__main__":
    main()
