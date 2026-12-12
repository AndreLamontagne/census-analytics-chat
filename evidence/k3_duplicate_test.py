"""K3 evidence: run the producer a second time for census.canada and show what the server reports.

Prints the end offsets and list_topics(refresh=true) before and after the second run.
Run from census_final_project/:  python evidence/k3_duplicate_test.py
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from census_chat import MCPConnection, server_parameters, tool_result_text  # noqa: E402


def end_offsets():
    for topic in ("census.canada", "census.usa"):
        out = subprocess.run(["docker", "exec", "census-kafka", "/opt/kafka/bin/kafka-get-offsets.sh",
                              "--bootstrap-server", "localhost:9092", "--topic", topic],
                             capture_output=True, text=True).stdout.strip()
        print("   kafka-get-offsets:", out)


async def topics(session, label):
    data = json.loads(tool_result_text(await session.call_tool("list_topics", {"refresh": True}), limit=None))
    print(f"-- list_topics(refresh=true) {label}")
    for t in data["topics"]:
        print(f"   {t['topic']}: rows={t['rows']} messages_read={t['messages_read']} "
              f"duplicates_removed={t['duplicates_removed']} offsets={t['offsets']} source={t['source']}")


async def main():
    conn = MCPConnection(server_parameters(ROOT / "census_mcp_server.py", ROOT / "census_schema.md",
                                           ROOT / "charts"))
    await conn.connect()
    try:
        print("== BEFORE the second producer run")
        end_offsets()
        await topics(conn.session, "before")
        print("\n== second run: python produce_census.py --file data/canada_census_2021.csv --topic census.canada")
        out = subprocess.run([sys.executable, str(ROOT / "produce_census.py"), "--file",
                              str(ROOT / "data" / "canada_census_2021.csv"), "--topic", "census.canada"],
                             capture_output=True, text=True, cwd=ROOT)
        print("  ", out.stdout.strip())
        print("\n== AFTER the second producer run")
        end_offsets()
        await topics(conn.session, "after")
    finally:
        await conn.close()


asyncio.run(main())
