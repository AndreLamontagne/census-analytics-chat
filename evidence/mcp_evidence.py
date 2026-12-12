"""Evidence over MCP with Kafka (questions M2, M3, M4, S1, S2, S3, K1 rows).

Run from census_final_project/ with Kafka up:  python evidence/mcp_evidence.py
Charts go to charts/ (the submitted folder); the printed output is saved by the caller.
M3 (with vs without z-scores) calls census_ml.kmeans directly on raw and on z-scored data: this is the
"change the code once" experiment, done in a separate script so the server code stays as submitted.
"""
import asyncio
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import census_ml as ml  # noqa: E402
from census_chat import MCPConnection, server_parameters, tool_result_text  # noqa: E402

CHARTS = ROOT / "charts"


async def call(session, name, args):
    text = tool_result_text(await session.call_tool(name, args), limit=None)
    print(f"\n>>> {name}({json.dumps(args)})\n{text}")
    return json.loads(text)


async def main():
    conn = MCPConnection(server_parameters(ROOT / "census_mcp_server.py", ROOT / "census_schema.md", CHARTS))
    await conn.connect()
    s = conn.session
    try:
        print("=" * 30, "S1: one call per tool (Kafka)")
        await call(s, "list_topics", {"refresh": True})
        q = await call(s, "query_census", {"topic": "both", "metric": "median_household_income_usd",
                                           "group_by": "country", "agg": "median"})
        await call(s, "plot_chart", {"dataset_id": q["dataset_id"], "chart_type": "box"})
        print("=" * 30, "M2")
        lr = await call(s, "run_linear_regression", {"topic": "both", "target": "median_household_income_usd",
                                                     "features": ["pct_bachelor_or_higher"]})
        await call(s, "plot_chart", {"dataset_id": lr["dataset_id"], "chart_type": "regression"})
        print("=" * 30, "M4: k=auto")
        km = await call(s, "run_kmeans", {"topic": "both", "features": ["median_household_income_usd",
                                                                         "pct_bachelor_or_higher"], "k": "auto"})
        await call(s, "plot_chart", {"dataset_id": km["dataset_id"], "chart_type": "bar"})
        await call(s, "plot_chart", {"dataset_id": km["dataset_id"], "chart_type": "scatter"})
        print("=" * 30, "S1 errors (the 3 required + 2 more)")
        await call(s, "query_census", {"topic": "usa", "metric": "gdp_per_capita"})
        await call(s, "plot_chart", {"dataset_id": q["dataset_id"], "chart_type": "scatter"})
        await call(s, "run_kmeans", {"topic": "canada", "features": ["median_age", "pop_density"], "k": 12})
        await call(s, "run_linear_regression", {"topic": "usa", "target": "median_age", "features": ["median_age"]})
        lr2 = await call(s, "run_linear_regression", {"topic": "usa", "target": "median_household_income_usd",
                                                      "features": ["pct_bachelor_or_higher", "unemployment_rate"]})
        await call(s, "plot_chart", {"dataset_id": lr2["dataset_id"], "chart_type": "regression"})
        await call(s, "plot_chart", {"dataset_id": km["dataset_id"], "chart_type": "regression"})
        print("=" * 30, "S2: two identical calls")
        a = await call(s, "run_kmeans", {"topic": "usa", "features": ["median_age", "pop_density"], "k": 3})
        b = await call(s, "run_kmeans", {"topic": "usa", "features": ["median_age", "pop_density"], "k": 3})
        print(f"\nS2 same dataset_id: {a['dataset_id']} == {b['dataset_id']} -> {a['dataset_id'] == b['dataset_id']}")
    finally:
        await conn.close()


def m3():
    print("=" * 30, "M3: KMeans k=4, both countries, income (USD) + education, with and without z-scores")
    can = pd.read_csv(ROOT / "data" / "canada_census_2021.csv", dtype={"area_code": str})
    usa = pd.read_csv(ROOT / "data" / "usa_census_2021.csv", dtype={"area_code": str})
    feats = ["median_household_income_usd", "pct_bachelor_or_higher"]
    t = pd.concat([can, usa], ignore_index=True).dropna(subset=feats)
    X = t[feats].to_numpy(float)
    sns.set_theme(style="whitegrid")
    for label, data in (("with_zscores", ml.zscore(X)[0]), ("without_zscores", X)):
        labels, cents, inertia = ml.kmeans(data, 4, seed=42)
        t["cluster"] = (labels + 1).astype(str)
        fig, ax = plt.subplots(figsize=(9, 6.5))
        sns.scatterplot(data=t, x=feats[0], y=feats[1], hue="cluster", hue_order=["1", "2", "3", "4"],
                        style="country", palette="tab10", s=30, alpha=0.75, ax=ax)
        ax.set_xlabel("median_household_income_usd (USD)")
        ax.set_ylabel("pct_bachelor_or_higher (% of adults)")
        ax.set_title(f"M3: KMeans k=4 {label.replace('_', ' ')} (both countries)", loc="left", fontweight="bold")
        fig.text(0.01, 0.01, "Source: data/*.csv (same rows as census.canada + census.usa). Synthetic practice data.",
                 fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        path = ROOT / "evidence" / f"m3_kmeans_{label}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        sizes = pd.Series(labels + 1).value_counts().sort_index().to_dict()
        ranges = t.groupby("cluster")[feats].agg(["min", "max"]).round(1)
        print(f"\n{label}: sizes {sizes}\n{ranges.to_string()}\nsaved {path.name}")


if __name__ == "__main__":
    asyncio.run(main())
    m3()
