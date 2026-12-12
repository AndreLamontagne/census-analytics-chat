# Census Analytics Chat — Kafka, MCP, seaborn, ML and a fine-tuned Qwen3 agent

A chat assistant that answers questions about the 2021 census of Canada and the USA in plain English.
The census rows are streamed into **Apache Kafka**, served to the model through an **MCP server**,
analysed with **linear regression and k-means written from scratch**, and drawn with **seaborn**.
The language model is **Qwen3-0.6B** with a **LoRA adapter** fine-tuned to pick and call the right tools.

> Final project for a database / data engineering course (December 2026). The census files are the
> synthetic practice data provided by the course, not real Statistics Canada / US Census data.

```
CSV files ──produce_census.py──▶ Kafka topics ──▶ census_mcp_server.py (MCP tools) ◀──▶ census_chat.py
                                 census.canada      query_census                        Qwen3-0.6B + LoRA
                                 census.usa         run_linear_regression  (census_ml.py)
                                                    run_kmeans             (census_ml.py)
                                                    plot_chart             (seaborn → charts/)
```

## Example

```
you [auto]: Compare the median age of Canadian provinces and US states
  [tool call 1] query_census({"topic": "both", "metric": "median_age", "group_by": "region", "agg": "mean"})
  [tool call 2] plot_chart({"dataset_id": "q_5c6ee3f4", "chart_type": "bar"})
agent: Here is a bar chart of the mean median_age by region (both, 892 areas). Highest: Yukon (Canada)
       with 45.5 years; lowest of the 10 shown: Oregon (USA) with 43.0111 years.
  Source: census.canada offsets 0-583 (kafka); census.usa offsets 0-599 (kafka)
```

The full recorded conversation is in [`evidence/c1_transcript.txt`](evidence/c1_transcript.txt).

| Comparison | Regression | Clustering |
|---|---|---|
| ![bar](docs/images/compare_bar.png) | ![regression](docs/images/regression.png) | ![kmeans](docs/images/kmeans_scatter.png) |

## Repository layout

| Path | What it is |
|---|---|
| `build_census_files.py`, `check_census_files.py` | Phase 1: clean `raw/*_synthetic.csv` into `data/*.csv` (one shared schema) and check them |
| `produce_census.py` | Kafka producer: one CSV row = one JSON message, key = `area_code` |
| `census_mcp_server.py` | MCP server: reads the Kafka topics and exposes `list_topics`, `query_census`, `run_linear_regression`, `run_kmeans`, `plot_chart`, plus the `census://schema` resource |
| `census_ml.py` | Linear regression (normal equation) and k-means (k-means++, z-scores, elbow rule) in NumPy |
| `test_census_ml.py` | Checks `census_ml.py` against scikit-learn |
| `census_chat.py` | The chat app: loads Qwen3 + LoRA, talks to the MCP server, runs the tool-calling loop |
| `census_schema.md` | Column dictionary served to the model |
| `Census_MCP_Agent.ipynb` | Full notebook (with outputs): server, tests, tool-use data, LoRA training, evaluation |
| `census_agent_ft/qwen3-census-agent-lora/` | **The trained LoRA adapter** (40 MB) and `training_info.json` |
| `tools/` | Scripts that generate the notebook, the training conversations and the report |
| `evidence/` | Outputs that back the report: Kafka logs, ML tests, evaluation transcripts and scores |
| `docs/Census_Final_Project_Report.pdf` | The written report |

## Running it

Requirements: Python 3.12, Docker (for Kafka). Everything runs on CPU.

```bash
pip install -r requirements.txt
```

**1. Start Kafka and create the topics**

```bash
docker run -d --name census-kafka -p 9092:9092 apache/kafka:3.8.0
docker exec census-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic census.canada
docker exec census-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic census.usa
```

**2. Build the data and send it to Kafka**

```bash
python build_census_files.py
python check_census_files.py
python produce_census.py --file data/canada_census_2021.csv --topic census.canada
python produce_census.py --file data/usa_census_2021.csv    --topic census.usa
```

**3. Chat**

```bash
python census_chat.py
```

The first run downloads `Qwen/Qwen3-0.6B` (about 1.5 GB) from Hugging Face; the adapter in
`census_agent_ft/` is loaded on top of it. Useful commands in the chat: `/topic canada|usa|both`,
`/trace on`, `/topics`, `/charts`, `/data`, `/exit`. Charts are saved to `charts/`.

Without Kafka, the server can read the CSV files directly (tests only):

```bash
python census_chat.py --offline-dir data
```

**Tests of the ML code**

```bash
python test_census_ml.py
```

## Results

**Machine learning (own code vs scikit-learn)** — 6/6 checks pass: identical R² and coefficients for
the regression, k-means inertia within 0.01 % of scikit-learn
([`evidence/outputs_test_census_ml.txt`](evidence/outputs_test_census_ml.txt)).

**Fine-tuning the agent** ([`training_info.json`](census_agent_ft/qwen3-census-agent-lora/training_info.json))

| | Before LoRA | After LoRA |
|---|---|---|
| Validation loss | 0.72 | 0.04 |
| Evaluation tasks solved | 1 / 12 | 10 / 12 |

64 recorded tool-use conversations (compare, regression, cluster, follow-up, direct answer, error recovery),
2 epochs, LoRA r=16, about 12 hours on CPU.

**End-to-end test on 15 new questions** ([`evidence/phase7_table.csv`](evidence/phase7_table.csv))

| Right topic | Right tool | Right arguments | Right chart | Numbers correct |
|---|---|---|---|---|
| 13 / 15 | 13 / 15 | 7 / 15 | 13 / 15 | 12 / 15 |

The weakest point is choosing the exact arguments (for example the right column or `group_by`);
the model almost always picks the right tool and chart.

## Re-training the model

The trained adapter is included, so nothing needs to be re-trained to run the chat.
To train it again, open `Census_MCP_Agent.ipynb` and set `TRAIN_TOOL_USE = True` (Steps 8–10).
The notebook records the training conversations by calling the real MCP tools, then fine-tunes the LoRA.
It expects the earlier course adapter `qwen3-champlain-lora` (set `KNOWLEDGE_MODEL_DIR`), and takes about
12 hours on CPU.

## Author

André Lamontagne
