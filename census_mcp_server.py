#!/usr/bin/env python3
"""census_mcp_server.py - MCP server "census-analytics": census data from Kafka, my own ML, seaborn charts.

Started from canada_mcp_server.py (assignment 10): the MCPServer set-up, log, tool_error,
_safe_filename, the charts folder and main are kept; the tools are replaced by five new ones.

Tools
  list_topics            the two Kafka topics, their rows, columns and offsets (refresh=true re-reads Kafka)
  query_census           compare / average / top: one metric aggregated per region, per country or overall
  run_linear_regression  predict / explain / relationship: my normal-equation regression (census_ml.py)
  run_kmeans             group / cluster / segment: my KMeans on z-scores (census_ml.py), k=2..8 or "auto"
  plot_chart             draw one of six seaborn charts for a dataset_id: bar, box, histogram, scatter,
                         regression, heatmap. A chart that does not fit the result is refused.

Resource  census://schema         census_schema.md (the meaning and unit of every column)
Prompt    compare_countries       a ready-made comparison request for one metric

Data source: the server is the only consumer of the topics census.canada and census.usa. It reads
each topic from its first offset to its last with a fresh group.id, keeps the last message per
area_code, and reports the offsets it read in every result ("source"). --offline-dir reads the CSV
files instead (tests only; results then say "source": "csv-offline").

Run (stdio):  python census_mcp_server.py --knowledge census_schema.md --charts-dir charts
Never print to stdout: stdout is the MCP connection. Logs go to stderr.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import textwrap
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field

import logging
import matplotlib
matplotlib.use("Agg")                      # draw to files; never open a window
logging.getLogger("matplotlib").setLevel(logging.WARNING)
import matplotlib.pyplot as plt            # noqa: E402
import seaborn as sns                      # noqa: E402

try:                                       # MCP Python SDK 2.x
    from mcp.server import MCPServer
except ImportError:                        # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import census_ml as ml                     # noqa: E402  my own linear regression and KMeans

mcp = MCPServer("census-analytics")

HERE = Path(__file__).resolve().parent
KNOWLEDGE_FILE = Path(os.environ.get("CENSUS_KNOWLEDGE", HERE / "census_schema.md"))
CHARTS_DIR = Path(os.environ.get("CENSUS_CHARTS_DIR", "charts"))
BOOTSTRAP = os.environ.get("CENSUS_BOOTSTRAP", "localhost:9092")
OFFLINE_DIR = None                         # set by --offline-dir

TOPICS = {"canada": "census.canada", "usa": "census.usa"}
OFFLINE_FILES = {"census.canada": "canada_census_2021.csv", "census.usa": "usa_census_2021.csv"}
SCHEMA = ["country", "region", "area_code", "area_name", "population", "land_area_km2",
          "pop_density", "median_age", "pct_age_65_plus", "median_household_income",
          "median_household_income_usd", "pct_bachelor_or_higher", "unemployment_rate",
          "avg_household_size", "pct_foreign_born"]
NUMERIC = SCHEMA[4:]
UNITS = {
    "population": "persons", "land_area_km2": "km²", "pop_density": "persons per km²",
    "median_age": "years", "pct_age_65_plus": "% of population",
    "median_household_income": "local currency, CAD or USD", "median_household_income_usd": "USD",
    "pct_bachelor_or_higher": "% of adults", "unemployment_rate": "% of labour force",
    "avg_household_size": "persons per household", "pct_foreign_born": "% of population",
}
CHART_TYPES = ["bar", "box", "histogram", "scatter", "regression", "heatmap"]
REFUSED_WHY = {
    ("query", "scatter"): "a query_census result has one metric only, a scatter plot needs two",
    ("query", "regression"): "a query_census result has no fitted model",
    ("query", "heatmap"): "a query_census result has one metric only, a heatmap needs several",
    ("linreg", "regression"): "a regression line can only be drawn when the model has exactly one feature",
    ("kmeans", "regression"): "a KMeans result has no target and no fitted line",
}

_topics = {}          # "census.canada" -> {"df", "offsets", "messages", "duplicates", "loaded_at", "source"}
_load_error = {}      # topic -> error text of the last failed load
_results = {}         # dataset_id -> stored result (aggregates for the model + rows for the charts)


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def tool_error(message):
    """Errors are returned as normal results, so the model can read the message and correct its call."""
    return json.dumps({"error": message})


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, default=_to_py)


def _to_py(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _r(value, digits=4):
    """Round a float for the model; keep big numbers readable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    value = float(value)
    if abs(value) >= 1000:
        return round(value, 1)
    return round(value, digits)


# ============================================================================ Kafka loading
def read_topic(topic, bootstrap="localhost:9092", timeout=10.0):
    """Read every message of a one-partition topic from the first offset.

    -> (DataFrame with one row per area_code (last message wins), first_offset, last_offset,
        messages_read, duplicates_removed)
    """
    from confluent_kafka import Consumer, KafkaException, TopicPartition
    consumer = Consumer({"bootstrap.servers": bootstrap,
                         "group.id": f"census-mcp-{uuid.uuid4()}",   # fresh group each time
                         "enable.auto.commit": False,
                         "auto.offset.reset": "earliest"})
    try:
        meta = consumer.list_topics(topic, timeout=timeout)
        tmeta = meta.topics.get(topic)
        if tmeta is None or tmeta.error is not None:
            raise KafkaException(f"topic {topic} does not exist")
        low, high = consumer.get_watermark_offsets(TopicPartition(topic, 0), timeout=timeout)
        consumer.assign([TopicPartition(topic, 0, low)])                 # start at the first offset
        rows, offsets = [], []
        while len(offsets) < high - low:
            msg = consumer.poll(timeout)
            if msg is None:                                              # nothing more: do not hang
                break
            if msg.error():                                              # skip broken messages
                log(f"[census-mcp] {topic}: skipped message with error {msg.error()}")
                continue
            offsets.append(msg.offset())
            value = json.loads(msg.value())
            value["_offset"] = msg.offset()
            rows.append(value)
    finally:
        consumer.close()
    table = pd.DataFrame(rows)
    messages = len(table)
    if messages:
        table["area_code"] = table["area_code"].astype(str)
        table = table.sort_values("_offset").drop_duplicates("area_code", keep="last")
        table = table.sort_values("_offset").reset_index(drop=True)
    first, last = (min(offsets), max(offsets)) if offsets else (None, None)
    return table, first, last, messages, messages - len(table)


def load_topic(topic):
    """(Re)load one topic into memory, from Kafka or from the offline CSV."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if OFFLINE_DIR is not None:
        path = Path(OFFLINE_DIR) / OFFLINE_FILES[topic]
        table = pd.read_csv(path, dtype={"area_code": str})
        table["_offset"] = range(len(table))
        info = {"df": table, "offsets": [0, len(table) - 1], "messages": len(table), "duplicates": 0,
                "loaded_at": now, "source": "csv-offline"}
    else:
        table, first, last, messages, dups = read_topic(topic, BOOTSTRAP)
        if messages == 0:
            raise RuntimeError(f"topic {topic} is empty: run produce_census.py first")
        info = {"df": table, "offsets": [first, last], "messages": messages, "duplicates": dups,
                "loaded_at": now, "source": "kafka"}
    for c in NUMERIC:
        info["df"][c] = pd.to_numeric(info["df"][c], errors="coerce")
    _topics[topic] = info
    _load_error.pop(topic, None)
    log(f"[census-mcp] loaded {topic}: {len(info['df'])} rows ({info['messages']} messages, "
        f"{info['duplicates']} duplicates removed), offsets {info['offsets']}, source {info['source']}")
    return info


def load_all():
    for topic in TOPICS.values():
        try:
            load_topic(topic)
        except Exception as err:                                         # never crash the server
            _load_error[topic] = str(err)
            log(f"[census-mcp] could not load {topic}: {err}")


def _kafka_error(topic):
    detail = _load_error.get(topic, "")
    if OFFLINE_DIR is None and "does not exist" not in detail and "is empty" not in detail:
        return f"Kafka is not reachable at {BOOTSTRAP}. Is the broker running? (docker start census-kafka)"
    return f"Could not load {topic}: {detail}"


def get_tables(topic_arg):
    """'canada' | 'usa' | 'both' -> (list of topic names, combined DataFrame, source) or an error string."""
    key = str(topic_arg or "").strip().lower().replace("census.", "")
    key = {"us": "usa", "united states": "usa", "ca": "canada", "all": "both"}.get(key, key)
    if key not in ("canada", "usa", "both"):
        return f"Unknown topic '{topic_arg}'. Valid topics: canada, usa, both."
    names = list(TOPICS.values()) if key == "both" else [TOPICS[key]]
    frames, sources = [], []
    for name in names:
        if name not in _topics:
            try:
                load_topic(name)
            except Exception as err:
                _load_error[name] = str(err)
                return _kafka_error(name)
        info = _topics[name]
        frames.append(info["df"])
        sources.append({"topic": name, "offsets": info["offsets"], "source": info["source"]})
    table = pd.concat(frames, ignore_index=True)
    return key, names, table, (sources[0] if len(sources) == 1 else sources)


def _source_text(source):
    items = source if isinstance(source, list) else [source]
    return "; ".join(f"{s['topic']} offsets {s['offsets'][0]}-{s['offsets'][1]} ({s['source']})" for s in items)


def make_dataset_id(prefix, tool, args, source):
    """Fingerprint of the request: tool name + arguments + topic offsets -> same request, same ID."""
    items = source if isinstance(source, list) else [source]
    payload = json.dumps({"tool": tool, "args": args,
                          "offsets": {s["topic"]: s["offsets"] for s in items}}, sort_keys=True)
    return prefix + hashlib.sha1(payload.encode()).hexdigest()[:8]


# ============================================================================ argument checks
def _column_error(name, what="column"):
    return f"Unknown {what} '{name}'. Valid numeric columns: {', '.join(NUMERIC)}."


def _as_list(value):
    """Accept ["a","b"], '["a","b"]' or 'a, b'."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if text.startswith("["):
        try:
            return [str(v).strip() for v in json.loads(text)]
        except ValueError:
            pass
    return [t.strip().strip("'\"") for t in re.split(r"[,;]", text) if t.strip()]


# ============================================================================ tools
@mcp.tool()
def list_topics(
    refresh: Annotated[bool, Field(description="true: re-read Kafka")] = False,
) -> str:
    """List the Kafka topics census.canada and census.usa: rows, columns, offsets. Use it for "which topics", "how many rows", or to reload Kafka."""
    if isinstance(refresh, str):
        refresh = refresh.strip().lower() in ("true", "1", "yes")
    if refresh or not _topics:
        load_all()
    topics = []
    for name in TOPICS.values():
        if name not in _topics:
            return tool_error(_kafka_error(name))
        info = _topics[name]
        topics.append({"topic": name, "rows": len(info["df"]), "messages_read": info["messages"],
                       "duplicates_removed": info["duplicates"], "columns": SCHEMA,
                       "offsets": info["offsets"], "loaded_at": info["loaded_at"], "source": info["source"]})
    return _json({"topics": topics})


@mcp.tool()
def query_census(
    topic: Annotated[str, Field(description='"canada", "usa" or "both".')] = "both",
    metric: Annotated[str, Field(description="one numeric column")] = "",
    group_by: Annotated[str, Field(description='"region", "country" or "none"')] = "region",
    agg: Annotated[str, Field(description='"mean", "median", "sum" or "count"')] = "mean",
    region: Annotated[str, Field(description="optional region names, comma-separated")] = "",
    min_population: Annotated[int, Field(description="optional minimum population")] = 0,
    top_n: Annotated[int, Field(description="groups returned, 3-20")] = 10,
) -> str:
    """COMPARE regions or countries on ONE metric (average, median, sum, count). Use it for "compare", "average", "top", "which region". Returns a dataset_id (q_) for plot_chart."""
    loaded = get_tables(topic)
    if isinstance(loaded, str):
        return tool_error(loaded)
    key, names, table, source = loaded
    metric = str(metric or "").strip()
    if metric not in NUMERIC:
        return tool_error(_column_error(metric, "metric"))
    group_by = str(group_by or "region").strip().lower()
    if group_by not in ("region", "country", "none"):
        return tool_error(f"Unknown group_by '{group_by}'. Valid values: region, country, none.")
    agg = str(agg or "mean").strip().lower()
    if agg not in ("mean", "median", "sum", "count"):
        return tool_error(f"Unknown agg '{agg}'. Valid values: mean, median, sum, count.")
    try:
        top_n = max(3, min(int(top_n), 20))
        min_population = max(0, int(float(min_population or 0)))
    except (TypeError, ValueError):
        return tool_error("top_n and min_population must be numbers (top_n 3-20).")
    regions = _as_list(region)
    rows = table.copy()
    if regions:
        valid = {r.lower(): r for r in table["region"].unique()}
        unknown = [r for r in regions if r.lower() not in valid]
        if unknown:
            return tool_error(f"Unknown region {unknown}. Valid regions for topic {key}: "
                              f"{', '.join(sorted(valid.values()))}.")
        rows = rows[rows["region"].str.lower().isin([r.lower() for r in regions])]
    if min_population:
        rows = rows[rows["population"] >= min_population]
    rows = rows.dropna(subset=[metric])
    if rows.empty:
        return tool_error("No rows left after the filters. Remove the region filter or lower min_population.")

    if group_by == "region":
        keys = ["region", "country"]
    elif group_by == "country":
        keys = ["country"]
    else:
        keys = []
    if keys:
        grouped = rows.groupby(keys)[metric]
        values = getattr(grouped, "size" if agg == "count" else agg)().rename("value")
        table_out = pd.concat([values, grouped.size().rename("n")], axis=1).reset_index()
        table_out["group"] = table_out[keys[0]]
        if "country" not in table_out:
            table_out["country"] = table_out["group"]
    else:
        value = len(rows) if agg == "count" else getattr(rows[metric], agg)()
        countries = sorted(rows["country"].unique())
        table_out = pd.DataFrame([{"group": "all", "country": " + ".join(countries), "value": value, "n": len(rows)}])
    table_out = table_out.sort_values("value", ascending=False).head(top_n).reset_index(drop=True)

    args = {"topic": key, "metric": metric, "group_by": group_by, "agg": agg,
            "region": sorted(r.lower() for r in regions), "min_population": min_population, "top_n": top_n}
    dataset_id = make_dataset_id("q_", "query_census", args, source)
    out_rows = [{"group": g, "country": c, "value": _r(v), "n": int(n)}
                for g, c, v, n in table_out[["group", "country", "value", "n"]].itertuples(index=False)]
    # Box and histogram need every row: keep the filtered rows in memory under the same dataset_id.
    if group_by == "region":
        chart_rows = rows[rows["region"].isin(table_out["group"])]
    else:
        chart_rows = rows
    _results[dataset_id] = {"kind": "query", "topic": key, "metric": metric, "group_by": group_by, "agg": agg,
                            "table": table_out, "rows": chart_rows[["country", "region", "area_code", metric]].copy(),
                            "source": source, "allowed_charts": ["bar", "box", "histogram"]}
    return _json({"dataset_id": dataset_id, "topic": key, "metric": metric, "unit": UNITS[metric],
                  "group_by": group_by, "agg": agg, "rows": out_rows, "n_rows_used": int(len(rows)),
                  "allowed_charts": ["bar", "box", "histogram"], "source": source})


@mcp.tool()
def run_linear_regression(
    topic: Annotated[str, Field(description='"canada", "usa" or "both".')] = "both",
    target: Annotated[str, Field(description="numeric column to predict or explain")] = "",
    features: Annotated[list[str], Field(description="1-4 numeric columns, not the target")] = None,
    test_size: Annotated[float, Field(description="0.1-0.4")] = 0.2,
    seed: Annotated[int, Field(description="random seed")] = 42,
) -> str:
    """Linear regression: PREDICT or EXPLAIN a target column from 1-4 features. Use it for "predict", "explain", "relationship", "depends on", "effect of". Not for grouping (run_kmeans). Returns R² train/test, RMSE, coefficients and a dataset_id (lr_) for plot_chart."""
    loaded = get_tables(topic)
    if isinstance(loaded, str):
        return tool_error(loaded)
    key, names, table, source = loaded
    target = str(target or "").strip()
    if target not in NUMERIC:
        return tool_error(_column_error(target, "target"))
    feats = _as_list(features)
    if not 1 <= len(feats) <= 4:
        return tool_error(f"Give 1 to 4 features (got {len(feats)}). Valid numeric columns: {', '.join(NUMERIC)}.")
    for f in feats:
        if f not in NUMERIC:
            return tool_error(_column_error(f, "feature"))
    if target in feats:
        return tool_error(f"The target '{target}' cannot also be a feature. Remove it from features.")
    if len(set(feats)) != len(feats):
        return tool_error("A feature is listed twice. Give each feature once.")
    try:
        test_size, seed = float(test_size), int(seed)
    except (TypeError, ValueError):
        return tool_error("test_size must be a number between 0.1 and 0.4 and seed an integer.")
    if not 0.1 <= test_size <= 0.4:
        return tool_error(f"test_size {test_size} is out of range. Use a value from 0.1 to 0.4 (default 0.2).")

    used = table.dropna(subset=[target] + feats).reset_index(drop=True)
    dropped = len(table) - len(used)
    if len(used) < 10:
        return tool_error("Fewer than 10 complete rows: choose other columns.")
    X, y = used[feats].to_numpy(float), used[target].to_numpy(float)
    idx = np.arange(len(used))
    X_tr, X_te, y_tr, y_te = ml.train_test_split(X, y, test_size=test_size, seed=seed)
    i_tr, i_te, _, _ = ml.train_test_split(idx, idx, test_size=test_size, seed=seed)   # same permutation
    i_tr, i_te = i_tr.ravel().astype(int), i_te.ravel().astype(int)
    b0, b = ml.fit_linear_regression(X_tr, y_tr)
    pred_tr, pred_te = ml.predict(X_tr, b0, b), ml.predict(X_te, b0, b)
    r2_tr, r2_te, rmse_te = ml.r2_score(y_tr, pred_tr), ml.r2_score(y_te, pred_te), ml.rmse(y_te, pred_te)
    coefs = {f: _r(c, 4) for f, c in zip(feats, b)}
    equation = f"{target} = {b0:,.2f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):,.4g}*{f}" for f, c in zip(feats, b))
    allowed = ["bar", "box", "histogram", "scatter", "heatmap"] + (["regression"] if len(feats) == 1 else [])

    args = {"topic": key, "target": target, "features": feats, "test_size": test_size, "seed": seed}
    dataset_id = make_dataset_id("lr_", "run_linear_regression", args, source)
    test = used.iloc[i_te][["country", "region", "area_code"]].copy()
    test["actual"], test["predicted"] = y_te, pred_te
    test["residual"] = y_te - pred_te
    _results[dataset_id] = {"kind": "linreg", "topic": key, "target": target, "features": feats,
                            "intercept": b0, "coefs": b, "used": used, "test": test,
                            "source": source, "allowed_charts": allowed, "r2_test": r2_te}
    return _json({"dataset_id": dataset_id, "kind": "linreg", "topic": key, "target": target, "features": feats,
                  "intercept": _r(b0, 4), "coefficients": coefs, "equation": equation,
                  "r2_train": round(r2_tr, 4), "r2_test": round(r2_te, 4), "rmse_test": _r(rmse_te, 4),
                  "target_unit": UNITS[target], "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
                  "n_dropped_missing": int(dropped), "allowed_charts": allowed, "source": source})


@mcp.tool()
def run_kmeans(
    topic: Annotated[str, Field(description='"canada", "usa" or "both".')] = "both",
    features: Annotated[list[str], Field(description="2-4 numeric columns")] = None,
    k: Annotated[int | str, Field(description='2-8, or "auto" (elbow)')] = "auto",
    seed: Annotated[int, Field(description="random seed")] = 42,
) -> str:
    """KMeans on z-scores: GROUP similar areas into k clusters. Use it for "group", "cluster", "segment", "similar", "types of regions". Not for predicting (run_linear_regression). Returns cluster sizes, centroids and a dataset_id (km_) for plot_chart."""
    loaded = get_tables(topic)
    if isinstance(loaded, str):
        return tool_error(loaded)
    key, names, table, source = loaded
    feats = _as_list(features)
    if not 2 <= len(feats) <= 4:
        return tool_error(f"Give 2 to 4 features (got {len(feats)}). Valid numeric columns: {', '.join(NUMERIC)}.")
    for f in feats:
        if f not in NUMERIC:
            return tool_error(_column_error(f, "feature"))
    if len(set(feats)) != len(feats):
        return tool_error("A feature is listed twice. Give each feature once.")
    auto = str(k).strip().lower() == "auto"
    if not auto:
        try:
            k = int(float(k))
        except (TypeError, ValueError):
            return tool_error(f"k must be an integer from 2 to 8 or \"auto\" (got {k!r}).")
        if not 2 <= k <= 8:
            return tool_error(f"k={k} is out of range. Use k from 2 to 8, or k=\"auto\" to pick it with the elbow.")
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        return tool_error("seed must be an integer.")

    used = table.dropna(subset=feats).reset_index(drop=True)
    dropped = len(table) - len(used)
    Z, means, stds = ml.zscore(used[feats].to_numpy(float))
    inertia_by_k = None
    if auto:
        inertia_by_k = ml.elbow(Z, range(2, 9), seed=seed)
        k = ml.pick_elbow(inertia_by_k)
    labels, cz, inertia = ml.kmeans(Z, k, seed=seed)
    # Number the clusters 1..k in increasing order of the first feature, so names are stable.
    order = np.argsort(cz[:, 0])
    remap = {int(old): new + 1 for new, old in enumerate(order)}
    labels = np.array([remap[int(l)] for l in labels])
    cz = cz[order]
    c_orig = cz * stds + means
    sizes = {str(j): int((labels == j).sum()) for j in range(1, k + 1)}
    centroids = [{"cluster": j + 1, **{f: _r(v, 2) for f, v in zip(feats, row)}} for j, row in enumerate(c_orig)]
    allowed = ["bar", "box", "histogram", "scatter", "heatmap"]

    args = {"topic": key, "features": feats, "k": "auto" if auto else k, "seed": seed}
    dataset_id = make_dataset_id("km_", "run_kmeans", args, source)
    rows = used[["country", "region", "area_code"] + feats].copy()
    rows["cluster"] = labels
    _results[dataset_id] = {"kind": "kmeans", "topic": key, "features": feats, "k": k, "auto": auto,
                            "rows": rows, "centroids": c_orig, "centroids_z": cz, "inertia_by_k": inertia_by_k,
                            "source": source, "allowed_charts": allowed}
    by_country = None
    if key == "both":
        by_country = {str(j): {c: int(((labels == j) & (used["country"] == c)).sum()) for c in ("Canada", "USA")}
                      for j in range(1, k + 1)}
    return _json({"dataset_id": dataset_id, "kind": "kmeans", "topic": key, "k": int(k), "k_mode": "auto" if auto else "fixed",
                  "features": feats, "cluster_sizes": sizes, "cluster_sizes_by_country": by_country,
                  "centroids": centroids, "inertia": round(float(inertia), 3),
                  "inertia_by_k": {str(kk): round(v, 2) for kk, v in inertia_by_k.items()} if inertia_by_k else None,
                  "n_rows_used": int(len(used)), "n_dropped_missing": int(dropped),
                  "allowed_charts": allowed, "source": source})


# ============================================================================ charts
def _safe_filename(name, default):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name or default).stem)[:80] or default
    return stem


def _label(col):
    return f"{col} ({UNITS[col]})" if col in UNITS else col


def _finish(fig, ax, title, source, path_png, data, path_csv):
    ax.set_title(textwrap.fill(title, 70), fontsize=13, fontweight="bold", loc="left")
    if ax.get_legend() is not None and ax.get_legend().get_title().get_text() == "country":
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.text(0.01, 0.01, f"Source: {_source_text(source)}. Synthetic practice data.",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path_png, dpi=120)
    plt.close(fig)
    data.to_csv(path_csv, index=False)


@mcp.tool()
def plot_chart(
    dataset_id: Annotated[str, Field(description="from query_census, run_linear_regression or run_kmeans")] = "",
    chart_type: Annotated[str, Field(description='bar, box, histogram, scatter, regression or heatmap; one of allowed_charts')] = "bar",
    x: Annotated[str, Field(description="optional x column")] = "",
    y: Annotated[str, Field(description="optional y column")] = "",
    hue: Annotated[str, Field(description="optional colour column")] = "",
    title: Annotated[str, Field(description="optional title")] = "",
) -> str:
    """Draw a seaborn chart of a result (PNG + CSV of the points). Call it after query_census, run_linear_regression or run_kmeans with their dataset_id. A chart that does not fit is refused: pick one from allowed_charts."""
    dataset_id = str(dataset_id or "").strip()
    if dataset_id not in _results:
        known = ", ".join(list(_results)[-6:]) or "none yet"
        return tool_error(f"Unknown dataset_id '{dataset_id}' (known: {known}). Call query_census, "
                          "run_linear_regression or run_kmeans first and use the dataset_id it returns.")
    res = _results[dataset_id]
    chart_type = str(chart_type or "").strip().lower()
    chart_type = {"hist": "histogram", "boxplot": "box", "barplot": "bar", "regplot": "regression",
                  "scatterplot": "scatter", "line": "regression"}.get(chart_type, chart_type)
    if chart_type not in CHART_TYPES:
        return tool_error(f"Unknown chart_type '{chart_type}'. Valid chart types: {', '.join(CHART_TYPES)}. "
                          f"Allowed for this result: {', '.join(res['allowed_charts'])}.")
    if chart_type not in res["allowed_charts"]:
        why = REFUSED_WHY.get((res["kind"], chart_type), "it does not fit this result")
        return tool_error(f"chart_type '{chart_type}' is refused for {dataset_id}: {why}. "
                          f"Allowed charts for this result: {', '.join(res['allowed_charts'])}.")
    x, y, hue = str(x or "").strip(), str(y or "").strip(), str(hue or "").strip()
    sns.set_theme(style="whitegrid", context="notebook")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_id}_{chart_type}"
    if x or y or hue:
        stem += "_" + "_".join(v for v in (x, y, hue) if v)
    stem = _safe_filename(stem, f"{dataset_id}_{chart_type}")
    png, csv = (CHARTS_DIR / f"{stem}.png").resolve(), (CHARTS_DIR / f"{stem}.csv").resolve()
    try:
        drawer = {"query": _plot_query, "linreg": _plot_linreg, "kmeans": _plot_kmeans}[res["kind"]]
        out = drawer(res, chart_type, x, y, hue, title, png, csv)
    except ValueError as err:                                            # bad x / y / hue
        plt.close("all")
        return tool_error(str(err))
    except Exception as err:                                             # never raise
        plt.close("all")
        log(f"[census-mcp] plot error: {err!r}")
        return tool_error(f"Could not draw the chart: {err}")
    return _json({"chart_path": str(png), "data_path": str(csv), "chart_type": chart_type,
                  "dataset_id": dataset_id, "n_points": int(out)})


def _check_hue(hue, options):
    if hue and hue not in options:
        raise ValueError(f"hue '{hue}' is not available for this chart. Valid hue values: {', '.join(options)}.")


def _plot_query(res, chart_type, x, y, hue, title, png, csv):
    metric, agg, src = res["metric"], res["agg"], res["source"]
    both = res["topic"] == "both"
    if chart_type == "bar":
        _check_hue(hue, ["country"])
        data = res["table"][["group", "country", "value", "n"]].copy()
        fig, ax = plt.subplots(figsize=(10, max(4.5, 0.42 * len(data) + 1.5)))
        sns.barplot(data=data, x="value", y="group", hue="country" if (both or hue) else None,
                    order=list(data["group"]), dodge=False, palette="Set2" if both else None,
                    color=None if both else "#3B6EA8", ax=ax)
        ax.set_xlabel(f"{agg} of {_label(metric)}")
        ax.set_ylabel({"region": "region (province / state)", "country": "country", "none": ""}[res["group_by"]])
        title = title or f"{agg.capitalize()} {metric} by {res['group_by']} ({res['topic']}), largest first"
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    rows = res["rows"].copy()
    if chart_type == "box":
        group = x if x in ("country", "region") else ("country" if res["group_by"] != "region" else "region")
        _check_hue(hue, ["country"])
        order = list(res["table"]["group"]) if group == "region" else sorted(rows["country"].unique())
        fig, ax = plt.subplots(figsize=(10, max(4.5, 0.42 * len(order) + 1.5)))
        sns.boxplot(data=rows, x=metric, y=group, order=order, hue="country" if both else None,
                    palette="Set2" if both else None, color=None if both else "#3B6EA8",
                    dodge=False, ax=ax)
        ax.set_xlabel(_label(metric))
        ax.set_ylabel("region (province / state)" if group == "region" else "country")
        title = title or f"Spread of {metric} per {group} ({res['topic']})"
        data = rows[["country", "region", "area_code", metric]]
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    # histogram
    _check_hue(hue, ["country", "region"])
    hue = hue or "country"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(data=rows, x=metric, hue=hue, kde=True, element="step", stat="count",
                 common_norm=False, palette="Set2", ax=ax)
    ax.set_xlabel(_label(metric))
    ax.set_ylabel("number of areas")
    title = title or f"Distribution of {metric} ({res['topic']})"
    data = rows[["country", "region", "area_code", metric]]
    _finish(fig, ax, title, src, png, data, csv)
    return len(data)


def _plot_linreg(res, chart_type, x, y, hue, title, png, csv):
    target, feats, src, test = res["target"], res["features"], res["source"], res["test"]
    if chart_type == "bar":
        data = pd.DataFrame({"feature": feats, "coefficient": res["coefs"]})
        fig, ax = plt.subplots(figsize=(9, max(4, 0.7 * len(feats) + 2)))
        sns.barplot(data=data, x="coefficient", y="feature", hue="feature", palette="Set2", legend=False, ax=ax)
        ax.axvline(0, color="#333333", linewidth=1)
        ax.set_xlabel(f"coefficient ({UNITS[target]} per unit of the feature)")
        ax.set_ylabel("feature")
        title = title or f"Linear regression coefficients for {target} ({res['topic']})"
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    if chart_type == "box":
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=test, x="country", y="residual", hue="country", palette="Set2", legend=False, ax=ax)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_xlabel("country")
        ax.set_ylabel(f"test residual: actual - predicted ({UNITS[target]})")
        title = title or f"Test residuals per country, {target} ({res['topic']})"
        _finish(fig, ax, title, src, png, test, csv)
        return len(test)
    if chart_type == "histogram":
        fig, ax = plt.subplots(figsize=(10, 5.5))
        sns.histplot(data=test, x="residual", hue="country", kde=True, element="step", palette="Set2", ax=ax)
        ax.axvline(0, color="#333333", linewidth=1)
        ax.set_xlabel(f"test residual: actual - predicted ({UNITS[target]})")
        ax.set_ylabel("number of test areas")
        title = title or f"Distribution of test residuals, {target} ({res['topic']})"
        _finish(fig, ax, title, src, png, test, csv)
        return len(test)
    if chart_type == "scatter":
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.scatterplot(data=test, x="actual", y="predicted", hue="country", palette="Set2", s=40, ax=ax)
        lo = float(min(test["actual"].min(), test["predicted"].min()))
        hi = float(max(test["actual"].max(), test["predicted"].max()))
        ax.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1.2, label="y = x (perfect)")
        ax.legend()
        ax.set_xlabel(f"actual {_label(target)}")
        ax.set_ylabel(f"predicted {_label(target)}")
        title = title or f"Actual vs predicted {target}, test set, R² = {res['r2_test']:.3f}"
        _finish(fig, ax, title, src, png, test, csv)
        return len(test)
    if chart_type == "regression":
        feat = feats[0]
        used = res["used"]
        data = used[["country", "region", "area_code", feat, target]].copy()
        fig, ax = plt.subplots(figsize=(9, 6.5))
        palette = dict(zip(sorted(data["country"].unique()), sns.color_palette("Set2", 2)))
        for country, part in data.groupby("country"):                   # sns.regplot, one per country
            sns.regplot(data=part, x=feat, y=target, ax=ax, color=palette[country],
                        scatter_kws={"s": 18, "alpha": 0.55}, line_kws={"linewidth": 1.5},
                        label=f"{country} (seaborn fit)", ci=95)
        xs = np.linspace(data[feat].min(), data[feat].max(), 50)
        ax.plot(xs, res["intercept"] + res["coefs"][0] * xs, color="#111111", linewidth=2.2, linestyle="--",
                label=f"my model: {res['intercept']:,.0f} + {res['coefs'][0]:,.1f} × {feat}")
        ax.legend()
        ax.set_xlabel(_label(feat))
        ax.set_ylabel(_label(target))
        title = title or f"{target} vs {feat} ({res['topic']}), fitted line"
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    # heatmap: correlation matrix of target and features
    cols = [target] + feats
    corr = res["used"][cols].corr()
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 3, 1.3 * len(cols) + 2.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax,
                cbar_kws={"label": "Pearson correlation (no unit)"})
    ax.set_xlabel("column")
    ax.set_ylabel("column")
    title = title or f"Correlation of {target} and its features ({res['topic']})"
    _finish(fig, ax, title, src, png, corr.reset_index().rename(columns={"index": "column"}), csv)
    return int(corr.size)


def _plot_kmeans(res, chart_type, x, y, hue, title, png, csv):
    feats, rows, src, k = res["features"], res["rows"].copy(), res["source"], res["k"]
    for name, val in (("x", x), ("y", y)):
        if val and val not in feats:
            raise ValueError(f"{name} '{val}' is not a feature of this clustering. Valid values: {', '.join(feats)}.")
    rows["cluster"] = rows["cluster"].astype(str)
    order = [str(j) for j in range(1, k + 1)]
    pal = dict(zip(order, sns.color_palette("tab10", k)))
    if chart_type == "bar":
        if res["auto"]:
            data = pd.DataFrame({"k": list(res["inertia_by_k"]), "inertia": list(res["inertia_by_k"].values())})
            data["chosen"] = data["k"] == k
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.barplot(data=data, x="k", y="inertia", hue="chosen", palette={True: "#D1495B", False: "#8DA0CB"},
                        dodge=False, ax=ax)
            ax.legend(title=f"chosen by the elbow (k={k})")
            ax.set_xlabel("number of clusters k")
            ax.set_ylabel("inertia (sum of squared z-score distances)")
            title = title or f"Elbow: inertia per k ({res['topic']}, {', '.join(feats)})"
        else:
            data = rows["cluster"].value_counts().reindex(order).rename_axis("cluster").reset_index(name="areas")
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.barplot(data=data, x="cluster", y="areas", hue="cluster", palette=pal, legend=False, ax=ax)
            ax.set_xlabel("cluster")
            ax.set_ylabel("number of areas")
            title = title or f"Cluster sizes, k={k} ({res['topic']})"
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    if chart_type in ("box", "histogram"):
        feat = x or feats[0]
        data = rows[["country", "region", "area_code", feat, "cluster"]]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        if chart_type == "box":
            sns.boxplot(data=data, x="cluster", y=feat, order=order, hue="cluster", palette=pal, legend=False, ax=ax)
            ax.set_xlabel("cluster")
            ax.set_ylabel(_label(feat))
            title = title or f"Spread of {feat} per cluster, k={k} ({res['topic']})"
        else:
            sns.histplot(data=data, x=feat, hue="cluster", hue_order=order, palette=pal, kde=True,
                         element="step", ax=ax)
            ax.set_xlabel(_label(feat))
            ax.set_ylabel("number of areas")
            title = title or f"Distribution of {feat} per cluster, k={k} ({res['topic']})"
        _finish(fig, ax, title, src, png, data, csv)
        return len(data)
    if chart_type == "scatter":
        fx = x or feats[0]
        fy = y or next(f for f in feats if f != fx)
        if fx == fy:
            raise ValueError(f"x and y must be two different features. Valid values: {', '.join(feats)}.")
        data = rows[["country", "region", "area_code", fx, fy, "cluster"]].copy()
        data["kind"] = "area"
        fig, ax = plt.subplots(figsize=(9.5, 7))
        sns.scatterplot(data=data, x=fx, y=fy, hue="cluster", hue_order=order, palette=pal,
                        style="country" if res["topic"] == "both" else None, s=36, alpha=0.75, ax=ax)
        cent = pd.DataFrame(res["centroids"], columns=feats)
        cent["cluster"] = order
        ax.scatter(cent[fx], cent[fy], marker="X", s=260, c=[pal[c] for c in order],
                   edgecolors="black", linewidths=1.5, zorder=5, label="centroid")
        ax.legend(loc="best", fontsize=8)
        ax.set_xlabel(_label(fx))
        ax.set_ylabel(_label(fy))
        title = title or f"KMeans clusters (k={k}) of {fy} vs {fx} ({res['topic']}), X = centroid"
        cent_rows = cent[[fx, fy, "cluster"]].assign(kind="centroid")
        _finish(fig, ax, title, src, png, pd.concat([data, cent_rows], ignore_index=True), csv)
        return len(data) + len(cent_rows)
    # heatmap: centroids in z-scores
    z = pd.DataFrame(res["centroids_z"], columns=feats, index=[f"cluster {c}" for c in order])
    fig, ax = plt.subplots(figsize=(1.9 * len(feats) + 3.5, 0.75 * k + 2.8))
    sns.heatmap(z, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax,
                cbar_kws={"label": "centroid in z-scores (standard deviations from the mean)"})
    ax.set_xlabel("feature")
    ax.set_ylabel("cluster")
    ax.tick_params(axis="x", rotation=20)
    title = title or f"KMeans centroids in z-scores, k={k} ({res['topic']})"
    _finish(fig, ax, title, src, png, z.reset_index().rename(columns={"index": "cluster"}), csv)
    return int(z.size)


# ============================================================================ resource + prompt
@mcp.resource("census://schema")
def census_schema() -> str:
    """census_schema.md: the meaning and unit of every census column and how the two censuses measure it."""
    if not Path(KNOWLEDGE_FILE).exists():
        return f"Schema file not found: {KNOWLEDGE_FILE}"
    return Path(KNOWLEDGE_FILE).read_text(encoding="utf-8")


@mcp.prompt()
def compare_countries(metric: str = "median_household_income_usd") -> str:
    """A ready-made request that compares Canada and the USA on one metric, with a chart."""
    return (f"Compare the average {metric} of Canadian provinces and US states "
            f"(topic both, group by region) and show it as a bar chart.")


# ============================================================================ entry point
def main():
    global KNOWLEDGE_FILE, CHARTS_DIR, BOOTSTRAP, OFFLINE_DIR
    parser = argparse.ArgumentParser(description="census-analytics MCP server (stdio).")
    parser.add_argument("--bootstrap-servers", default=BOOTSTRAP, help="Kafka broker (default localhost:9092)")
    parser.add_argument("--offline-dir", default=None, help="read the CSV files of this folder instead of Kafka (tests only)")
    parser.add_argument("--charts-dir", type=Path, default=CHARTS_DIR, help="folder where charts are saved")
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE_FILE, help="census_schema.md (census://schema)")
    args = parser.parse_args()
    KNOWLEDGE_FILE, CHARTS_DIR, BOOTSTRAP = args.knowledge, args.charts_dir, args.bootstrap_servers
    OFFLINE_DIR = args.offline_dir
    log(f"[census-mcp] bootstrap={BOOTSTRAP} offline={OFFLINE_DIR} charts={CHARTS_DIR.resolve()} schema={KNOWLEDGE_FILE}")
    load_all()                       # read both topics at start-up
    mcp.run()                        # stdio transport


if __name__ == "__main__":
    main()
