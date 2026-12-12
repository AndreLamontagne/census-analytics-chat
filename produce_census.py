"""produce_census.py - one CSV row = one Kafka message (key = area_code).

Usage:
    python produce_census.py --file data/canada_census_2021.csv --topic census.canada
    python produce_census.py --file data/usa_census_2021.csv    --topic census.usa

Value = JSON object with every schema column + schema_version (1) + source_file.
Empty CSV cells (NaN) are sent as JSON null. A delivery callback counts the messages
and records the offsets; the last line prints the offsets sent.
"""
import argparse
import json
import math
import sys
from pathlib import Patha

import pandas as pd
from confluent_kafka import Producer

from build_census_files import SCHEMA

INTEGER_COLUMNS = {"population"}


def clean(value, column):
    """NaN -> None (JSON null); numpy types -> plain Python types."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if column in INTEGER_COLUMNS and value is not None:
        value = int(value)
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--topic", required=True, choices=["census.canada", "census.usa"])
    ap.add_argument("--bootstrap-servers", default="localhost:9092")
    args = ap.parse_args()

    path = Path(args.file)
    table = pd.read_csv(path, dtype={"area_code": str})
    if list(table.columns) != SCHEMA:
        sys.exit(f"{path.name}: columns do not match the schema (run check_census_files.py)")

    stats = {"delivered": 0, "failed": 0, "offsets": []}

    def on_delivery(err, msg):
        if err is not None:
            stats["failed"] += 1
            print(f"delivery failed for key {msg.key()}: {err}", file=sys.stderr)
        else:
            stats["delivered"] += 1
            stats["offsets"].append(msg.offset())

    producer = Producer({"bootstrap.servers": args.bootstrap_servers,
                         "acks": "all", "enable.idempotence": True})
    for row in table.to_dict(orient="records"):
        value = {"schema_version": 1, "source_file": path.name}
        value.update({c: clean(row[c], c) for c in SCHEMA})
        producer.produce(args.topic, key=str(row["area_code"]).encode("utf-8"),
                         value=json.dumps(value).encode("utf-8"), callback=on_delivery)
        producer.poll(0)
    remaining = producer.flush(30)
    if remaining:
        print(f"WARNING: {remaining} messages not delivered", file=sys.stderr)

    offs = stats["offsets"]
    first, last = (min(offs), max(offs)) if offs else (None, None)
    print(f"sent {stats['delivered']} messages to {args.topic} "
          f"(failed {stats['failed']}) from {path.name}: offsets {first}..{last}")


if __name__ == "__main__":
    main()
