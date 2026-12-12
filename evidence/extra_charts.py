"""Direct tool calls over MCP + Kafka (no model) that complete charts/ to at least 2 PNG + CSV pairs per type.

The chat tests (C1, Phase 7) drew histogram and heatmap only once each; these calls draw one more of each,
from the other kinds of result (KMeans histogram, regression correlation heatmap) so all three rows of the
section 6 table are shown. Run from census_final_project/:  python evidence/extra_charts.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from census_chat import MCPConnection, server_parameters, tool_result_text  # noqa: E402


async def call(session, name, args):
    text = tool_result_text(await session.call_tool(name, args), limit=None)
    print(f"\n>>> {name}({json.dumps(args)})\n{text}")
    return json.loads(text)


async def main():
    conn = MCPConnection(server_parameters(ROOT / "census_mcp_server.py", ROOT / "census_schema.md", ROOT / "charts"))
    await conn.connect()
    s = conn.session
    try:
        q = await call(s, "query_census", {"topic": "both", "metric": "median_household_income_usd",
                                           "group_by": "country", "agg": "median"})
        await call(s, "plot_chart", {"dataset_id": q["dataset_id"], "chart_type": "histogram"})
        km = await call(s, "run_kmeans", {"topic": "both", "features": ["median_household_income_usd",
                                                                         "pct_bachelor_or_higher"], "k": "auto"})
        await call(s, "plot_chart", {"dataset_id": km["dataset_id"], "chart_type": "heatmap"})
        lr = await call(s, "run_linear_regression", {"topic": "usa", "target": "median_household_income_usd",
                                                     "features": ["pct_bachelor_or_higher", "unemployment_rate"]})
        await call(s, "plot_chart", {"dataset_id": lr["dataset_id"], "chart_type": "heatmap"})
        await call(s, "plot_chart", {"dataset_id": lr["dataset_id"], "chart_type": "histogram"})
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
