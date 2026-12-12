"""Build Census_MCP_Agent.ipynb from the class tutorial Canada_Qwen3_MCP_Agent_Tutorial.ipynb (Phase 5).

The tutorial's text and agent code are kept; the configuration (Step 1), the server (Step 2), the tests
(Steps 3-4), the system prompt (Step 6), the evaluation tasks (Step 7/11), the training conversations
(Step 8), the save step (Step 12) and the chat (Step 13) are adapted to the census project.
Run from census_final_project/:  python tools/build_census_nb.py
"""
from pathlib import Path

from nbtools import NB

ROOT = Path(__file__).resolve().parent.parent
nb = NB()

# ---------------------------------------------------------------- title
nb.set(0, """# Census analytics agent — Qwen3-0.6B + LoRA as an AI agent with Kafka, MCP, seaborn and my own ML (CPU)

**Final project — André Lamontagne.** Adapted from the class tutorial `Canada_Qwen3_MCP_Agent_Tutorial.ipynb`
(assignment 10). The agent starts from my Champlain LoRA model (assignment 9) and learns the five tools of my
MCP server `census_mcp_server.py` (server name `census-analytics`):

| Tool | What it does |
|---|---|
| `list_topics` | the two Kafka topics `census.canada` and `census.usa`: rows, columns, offsets |
| `query_census` | compare / average / top: one metric aggregated per region, per country or overall |
| `run_linear_regression` | predict / explain: my normal-equation linear regression (`census_ml.py`) |
| `run_kmeans` | group / cluster: my KMeans on z-scores (`census_ml.py`), k = 2–8 or `"auto"` (elbow) |
| `plot_chart` | one of six seaborn charts: bar, box, histogram, scatter, regression, heatmap |

The server is the only Kafka consumer: it reads both topics from the first offset with a fresh `group.id`,
keeps the last message per `area_code`, and reports the offsets it read in every result (`source`).
Every analysis takes two tool calls (compute, then `plot_chart` with the `dataset_id`). A chart that does not fit
the result is refused with the list of `allowed_charts`.

The data are **synthetic practice files**: province, state and code formats are real, every number was generated.

The tutorial text below is kept where it still applies; the code cells are adapted.

---
""")

# ---------------------------------------------------------------- Step 0
nb.rep(2, '"matplotlib": "matplotlib", "pandas": "pandas"}',
       '"matplotlib": "matplotlib", "pandas": "pandas",\n'
       '                "confluent_kafka": "confluent-kafka", "sklearn": "scikit-learn", "numpy": "numpy"}')

# ---------------------------------------------------------------- Step 1
nb.set(4, """## Step 1 — Configuration

`KNOWLEDGE_MODEL_DIR` is my Champlain LoRA model from assignment 9, as in assignment 10. The census agent adapter
that this notebook trains is saved separately, in `census_agent_ft/qwen3-census-agent-lora`, so the earlier models
are never overwritten. `KNOWLEDGE_FILE` is `census_schema.md`: the server serves it as `census://schema`, and the
*direct* training conversations answer column questions from it.

| Setting | Meaning |
|---|---|
| `TRAIN_TOOL_USE` | `True` to record conversations and fine-tune tool use (Steps 8–10) |
| `AGENT_TRAINING_MODE` | `"quick"` (64 conversations, 2 epochs) or `"full"` (160 conversations) |
| `EVAL_LIMIT` | how many of the 12 evaluation instructions to run |
""")
nb.set(5, '''KNOWLEDGE_CANDIDATES = [
    Path("champlain_ft/qwen3-champlain-lora"),
    Path(r"C:\\Users\\andre\\OneDrive\\Desktop\\Assignment 09\\Assignment09_Solution\\champlain_ft\\qwen3-champlain-lora"),
]
if os.environ.get("KNOWLEDGE_MODEL_DIR"):
    KNOWLEDGE_MODEL_DIR = Path(os.environ["KNOWLEDGE_MODEL_DIR"])
else:
    KNOWLEDGE_MODEL_DIR = next((p for p in KNOWLEDGE_CANDIDATES if (p / "training_info.json").exists()), None)
if KNOWLEDGE_MODEL_DIR is None or not (KNOWLEDGE_MODEL_DIR / "training_info.json").exists():
    raise FileNotFoundError("No Champlain LoRA model found. Set KNOWLEDGE_MODEL_DIR to its folder.")
KNOWLEDGE_MODEL_DIR = KNOWLEDGE_MODEL_DIR.resolve()
KNOWLEDGE_FILE = Path("census_schema.md").resolve()         # served as census://schema; used by "direct" answers
DATA_DIR = Path("data").resolve()                           # the CSV files (Step 3 offline tests only)

WORK_DIR = Path(os.environ.get("WORK_DIR", "census_agent_ft")).resolve()
AGENT_DIR = WORK_DIR / "qwen3-census-agent-lora"
CHARTS_DIR = WORK_DIR / "charts"
CHECKPOINT_DIR = WORK_DIR / "checkpoints"
for d in (WORK_DIR, CHARTS_DIR, CHECKPOINT_DIR):
    d.mkdir(parents=True, exist_ok=True)
SERVER_SCRIPT = Path("census_mcp_server.py").resolve()

TRAIN_TOOL_USE = True
AGENT_TRAINING_MODE = os.environ.get("AGENT_TRAINING_MODE", "quick")
if AGENT_TRAINING_MODE == "quick":
    N_TRAJECTORIES, AGENT_EPOCHS, AGENT_LR = 64, 2, 2e-4
else:
    N_TRAJECTORIES, AGENT_EPOCHS, AGENT_LR = 160, 2, 1e-4
N_TRAJECTORIES = int(os.environ.get("N_TRAJECTORIES", N_TRAJECTORIES))
AGENT_EPOCHS = int(os.environ.get("AGENT_EPOCHS", AGENT_EPOCHS))
AGENT_LR = float(os.environ.get("AGENT_LR", AGENT_LR))
AGENT_MAX_SEQ_LEN = int(os.environ.get("AGENT_MAX_SEQ_LEN", 2304))
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GRAD_ACCUM_STEPS = 8
GRADIENT_CHECKPOINTING = True
SEED = 42

MAX_AGENT_STEPS = 5                 # at most 4 tool calls + the final answer
AGENT_MAX_NEW_TOKENS = int(os.environ.get("AGENT_MAX_NEW_TOKENS", 320))
EVAL_LIMIT = int(os.environ.get("EVAL_LIMIT", 12))

USER_INSTRUCTION = "Cluster US counties into 4 groups by income and education, as a scatter plot"

transformers.set_seed(SEED)
random.seed(SEED)
print(f"Knowledge model: {KNOWLEDGE_MODEL_DIR}")
print(f"Knowledge file:  {KNOWLEDGE_FILE} ({len(KNOWLEDGE_FILE.read_text(encoding='utf-8').split())} words)")
print(f"Agent output:    {AGENT_DIR}")
print(f"Tool-use training: {TRAIN_TOOL_USE} ({AGENT_TRAINING_MODE}: {N_TRAJECTORIES} conversations, "
      f"{AGENT_EPOCHS} epochs, lr={AGENT_LR})")
''')

# ---------------------------------------------------------------- Step 2
nb.set(6, """## Step 2 — Write the MCP server

`census_mcp_server.py` (server name `census-analytics`) started from `canada_mcp_server.py`: the `MCPServer`
set-up, `log`, `tool_error`, `_safe_filename`, the charts folder and `main` are kept; the tools are new.

| Primitive | Name | What it does |
|---|---|---|
| Tool | `list_topics(refresh)` | topics, rows, columns, offsets, `loaded_at`, `source` |
| Tool | `query_census(topic, metric, group_by, agg, region, min_population, top_n)` | aggregates for a comparison (`q_…`) |
| Tool | `run_linear_regression(topic, target, features, test_size, seed)` | my normal equation (`lr_…`) |
| Tool | `run_kmeans(topic, features, k, seed)` | my KMeans on z-scores, `k="auto"` = elbow (`km_…`) |
| Tool | `plot_chart(dataset_id, chart_type, x, y, hue, title)` | six seaborn chart types, PNG + CSV of the points drawn |
| Resource | `census://schema` | `census_schema.md` |
| Prompt | `compare_countries(metric)` | a ready-made comparison request |

Rules: seaborn charts with labelled axes (units), a title and a source line (topic + offsets); `dataset_id` is a
fingerprint of the tool name, its arguments and the topic offsets; errors are returned as results (never raised);
`chart_path` + `data_path` are returned (the host hides them from the model); logs only to stderr; my own
algorithms from `census_ml.py`; Kafka is the source (`--offline-dir` only for Step 3).
""")
nb.set(7, "%%writefile census_mcp_server.py\n" + (ROOT / "census_mcp_server.py").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- Step 3
nb.set(8, """## Step 3 — Test the tools as plain Python (no LLM, no MCP), with `--offline-dir data`

The decorators `@mcp.tool()` leave each function callable as ordinary Python. Here the server reads the CSV
files (`OFFLINE_DIR`), so every result says `"source": "csv-offline"`. Step 4 uses Kafka.
""")
nb.set(9, '''import census_mcp_server as server_module
importlib.reload(server_module)                 # pick up changes if you edit the server and re-run
server_module.OFFLINE_DIR = DATA_DIR            # Step 3 only: read the CSV files instead of Kafka
server_module.KNOWLEDGE_FILE = KNOWLEDGE_FILE
server_module.CHARTS_DIR = CHARTS_DIR / "direct_test"
server_module.load_all()

print("list_topics ->", server_module.list_topics()[:400], "...\\n")
q = json.loads(server_module.query_census(topic="both", metric="median_age", group_by="region", agg="mean", top_n=8))
print("query_census ->", json.dumps(q, ensure_ascii=False)[:600], "...\\n")
print(pd.DataFrame(q["rows"]).to_string(index=False), "\\n")
lr = json.loads(server_module.run_linear_regression(topic="both", target="median_household_income_usd",
                                                    features=["pct_bachelor_or_higher"]))
print("run_linear_regression ->", json.dumps(lr, ensure_ascii=False), "\\n")
km = json.loads(server_module.run_kmeans(topic="usa", features=["median_household_income_usd", "pct_bachelor_or_higher"], k=4))
print("run_kmeans ->", json.dumps(km, ensure_ascii=False))
''')
nb.set(10, '''# All six chart types (plot_chart), each from a result it fits
km_auto = json.loads(server_module.run_kmeans(topic="both", features=["median_age", "pop_density", "pct_foreign_born"], k="auto"))
for dataset, chart_type in [(q, "bar"), (q, "box"), (q, "histogram"), (lr, "scatter"), (lr, "regression"),
                            (lr, "heatmap"), (km, "scatter"), (km_auto, "bar"), (km_auto, "heatmap")]:
    result = json.loads(server_module.plot_chart(dataset_id=dataset["dataset_id"], chart_type=chart_type))
    print(result)
    display(Image(filename=result["chart_path"], width=700))
''')
nb.set(11, '''# The 3 required error calls (returned as results, never raised), and the same-request-same-id rule
print("Unknown column        ->", server_module.query_census(topic="usa", metric="gdp_per_capita"), "\\n")
print("scatter on a query    ->", server_module.plot_chart(dataset_id=q["dataset_id"], chart_type="scatter"), "\\n")
print("k=12                  ->", server_module.run_kmeans(topic="canada", features=["median_age", "pop_density"], k=12), "\\n")
print("target in features    ->", server_module.run_linear_regression(topic="usa", target="median_age", features=["median_age"]), "\\n")
print("regression, 2 features->", server_module.plot_chart(dataset_id=json.loads(server_module.run_linear_regression(
    topic="usa", target="median_household_income_usd", features=["pct_bachelor_or_higher", "unemployment_rate"]))["dataset_id"],
    chart_type="regression"), "\\n")
again = json.loads(server_module.query_census(topic="both", metric="median_age", group_by="region", agg="mean", top_n=8))
print("Same request, same dataset_id:", q["dataset_id"], again["dataset_id"], again["dataset_id"] == q["dataset_id"])
''')

# ---------------------------------------------------------------- Step 4
nb.rep(13, 'if k != "chart_path"}}', 'if k not in ("chart_path", "data_path")}}')
nb.rep(14, 'result = await session.call_tool("extract_historical_years", {"max_events": 5})',
       'result = await session.call_tool("list_topics", {"refresh": True})')
nb.rep(14, 'sections = await session.read_resource("canada://sections")', 'sections = await session.read_resource("census://schema")')
nb.rep(14, 'prompt = await session.get_prompt("history_chart", {"start_year": "1800"})',
       'prompt = await session.get_prompt("compare_countries", {"metric": "median_age"})')
nb.rep(14, 'print("\\ntools/call result:", tool_result_text(call_result)[:300])',
       'print("\\ntools/call result (Kafka):", tool_result_text(call_result, limit=None))')
nb.set(15, '''CHAT_TOOLS = mcp_tools_to_chat_tools(mcp_tools)
print("What the model will be told about plot_chart:\\n")
print(json.dumps(next(t for t in CHAT_TOOLS if t["function"]["name"] == "plot_chart"), indent=2))
''')

# ---------------------------------------------------------------- Step 6
nb.set(19, '''from census_chat import topic_line        # the exact line the chat host adds for /topic canada|usa|both

AGENT_SYSTEM_PROMPT = (
    "You are a census analytics assistant for two Kafka topics: census.canada (Canadian census divisions) and "
    "census.usa (US counties), and you can use tools. To compare regions or countries (compare, average, top, "
    "which region), call query_census. To predict or explain one column from others (predict, explain, "
    "relationship, depends on, effect of), call run_linear_regression. To group similar areas (group, cluster, "
    "segment, similar, types of regions), call run_kmeans. Then call plot_chart with the dataset_id it returned "
    "and a chart_type from its allowed_charts; if plot_chart refuses a chart, choose one from allowed_charts. "
    "Use topic \\"canada\\" for Canada or provinces, \\"usa\\" for the US, states or counties, and \\"both\\" to "
    "compare the two countries. To list the topics, call list_topics. Answer questions about what a column "
    "means directly, without tools. When the tools are done, reply briefly with the key numbers."
)
print(AGENT_SYSTEM_PROMPT + topic_line("usa"))
''')
nb.set(25, '''for test in ['<tool_call>\\n{"name": "run_kmeans", "arguments": {"topic": "usa", "features": ["median_age", "pop_density"], "k": 3}}\\n</tool_call>',
             '{"name": "plot_chart", "arguments": {"dataset_id": "km_1234abcd", "chart_type": "scatter"}}',
             '<tool_call>{"name": "draw_chart", "arguments": {}}</tool_call>',
             '<tool_call>{"name": "plot_chart", "arguments": {dataset_id: km_1}}</tool_call>',
             'pct_foreign_born is the share of people born outside the country.']:
    print(f"{test[:60]!r:<64} -> {parse_tool_calls(test, [t['function']['name'] for t in CHAT_TOOLS])}")
''')

# ---------------------------------------------------------------- Step 7 / 11 evaluation
nb.set(31, """### An evaluation suite (12 instructions)

One example proves little. Twelve instructions with wordings that do **not** appear in the Step 8 templates:
3 compare, 3 regression, 3 cluster, 1 follow-up, 1 list and 1 direct. For each one we record:

- **valid format**: every tool call was well-formed;
- **right first action**: the expected first tool, or no tool for a direct question;
- **right topic**: the expected topic (canada, usa or both) in the first call;
- **chart made**: for analysis requests, a PNG was produced (with an accepted chart type);
- **success**: all of the above, and the agent finished with an answer.

The follow-up task is a two-message chat: it succeeds when "now as a box plot" reuses the same `dataset_id`.
""")
nb.set(32, '''EVAL_TASKS = [
    {"instruction": "Compare the median age of Canadian provinces and US states", "expect": "compare", "topic": "both"},
    {"instruction": "Which US states have the highest unemployment rate? Show me a chart.", "expect": "compare", "topic": "usa"},
    {"instruction": "Show how household income is distributed in Canada with a histogram.", "expect": "compare",
     "topic": "canada", "charts": ["histogram"]},
    {"instruction": "Does education explain household income in the USA?", "expect": "regression", "topic": "usa"},
    {"instruction": "Predict the share of immigrants in Canadian census divisions from population density and median age.",
     "expect": "regression", "topic": "canada"},
    {"instruction": "Is there a relationship between unemployment and income in both countries? Plot it.",
     "expect": "regression", "topic": "both"},
    {"instruction": "Cluster Canadian census divisions by age and density into 3 groups", "expect": "cluster", "topic": "canada"},
    {"instruction": "Group the Canadian and US regions into 4 clusters by income and education, and show them as a scatter plot",
     "expect": "cluster", "topic": "both", "charts": ["scatter"]},
    {"instruction": "Find natural groups of US counties by age, share of seniors and household size, and pick the number of clusters automatically.",
     "expect": "cluster", "topic": "usa"},
    {"instruction": "Compare the average share of people born abroad across US states.", "followup": "now as a box plot",
     "expect": "followup", "topic": "usa"},
    {"instruction": "What Kafka topics do you have and how many rows does each one hold?", "expect": "list"},
    {"instruction": "What does pct_foreign_born mean?", "expect": "direct"},
][:EVAL_LIMIT]
FIRST_TOOL = {"compare": "query_census", "regression": "run_linear_regression", "cluster": "run_kmeans",
              "followup": "query_census", "list": "list_topics", "direct": None}

async def eval_conversation(task, model):
    """One task in one MCP session; a follow-up task sends its second message in the same conversation."""
    async with stdio_client(server_parameters(SERVER_SCRIPT, KNOWLEDGE_FILE, CHARTS_DIR / "eval"),
                            errlog=server_errlog()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_chat_tools((await session.list_tools()).tools)
            messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": task["instruction"]}]
            first = await run_agent_turn(session, model, tokenizer, tools, messages, max_steps=MAX_AGENT_STEPS,
                                         max_new_tokens=AGENT_MAX_NEW_TOKENS, trace=lambda *_: None)
            second = None
            if task.get("followup"):
                messages.append({"role": "user", "content": task["followup"]})
                second = await run_agent_turn(session, model, tokenizer, tools, messages, max_steps=MAX_AGENT_STEPS,
                                              max_new_tokens=AGENT_MAX_NEW_TOKENS, trace=lambda *_: None)
            return first, second

def evaluate_agent(model, label):
    rows = []
    for task in EVAL_TASKS:
        t0 = time.time()
        (answer, charts, steps), second = run_sync(eval_conversation(task, model))
        tool_steps = [s for s in steps if s["type"] == "tool"]
        first_tool = tool_steps[0]["name"] if tool_steps else None
        plots = [s for s in tool_steps if s["name"] == "plot_chart"]
        valid = not any(s["type"] == "malformed" for s in steps)
        right = first_tool == FIRST_TOOL[task["expect"]]
        topic_ok = "topic" not in task or (bool(tool_steps) and
                                           str(tool_steps[0]["arguments"].get("topic", "both")).lower() == task["topic"])
        chart_ok = True
        if task["expect"] in ("compare", "regression", "cluster", "followup"):
            made = [json.loads(s["full_result"]).get("chart_type") for s in plots if "chart_path" in s["full_result"]]
            chart_ok = bool(made) and ("charts" not in task or any(c in task["charts"] for c in made))
        finished = bool(steps) and steps[-1]["type"] == "answer"
        used = " → ".join(s["name"].replace("run_", "").split("_")[0] for s in tool_steps) or "–"
        if second is not None:                       # follow-up: same dataset_id, box plot, no new computation
            s2 = [s for s in second[2] if s["type"] == "tool"]
            first_id = json.loads(plots[0]["full_result"]).get("dataset_id") if plots else None
            reuse = bool(s2) and s2[0]["name"] == "plot_chart" and s2[0]["arguments"].get("dataset_id") == first_id \\
                and s2[0]["arguments"].get("chart_type") == "box" and "chart_path" in s2[0]["full_result"]
            chart_ok = chart_ok and reuse
            finished = finished and bool(second[2]) and second[2][-1]["type"] == "answer"
            used += " | " + (" → ".join(s["name"].replace("run_", "").split("_")[0] for s in s2) or "–")
        rows.append({"instruction": task["instruction"][:60], "expect": task["expect"], "tools used": used,
                     "valid format": valid, "right first action": right, "right topic": topic_ok,
                     "chart made": chart_ok, "success": valid and right and topic_ok and chart_ok and finished,
                     "seconds": round(time.time() - t0)})
    table = pd.DataFrame(rows)
    print(f"{label}: success on {table['success'].sum()}/{len(table)} instructions")
    return table

eval_before = evaluate_agent(model, "Before tool training")
eval_before
''')

# ---------------------------------------------------------------- Step 8 training conversations
nb.set(33, """## Step 8 — Teach tool use: record example conversations through MCP

The examples are generated **by running the real tools through MCP (reading Kafka)**, so every tool result in the
training data is genuine. Seven kinds of conversation:

| Kind | Correct behaviour |
|---|---|
| compare | `query_census` → `plot_chart` (bar, box or histogram) → a short answer with the top and bottom values |
| regression | `run_linear_regression` → `plot_chart` → an answer that gives R² on the test set |
| cluster | `run_kmeans` → `plot_chart` → an answer that gives k and the cluster sizes |
| follow-up | a chart, then "now as a box plot" (same `dataset_id`), "now only for the USA" (a new call) or "try 5 clusters" (a new run) |
| recovery | a `plot_chart` that returns an error (e.g. a regression line with two features), then a chart from `allowed_charts` |
| list | `list_topics` → an answer naming the topics and their rows |
| direct | a question about a column, answered from `census_schema.md` with no tool |

About a quarter of the analysis conversations carry the host's line `Selected topic: …` in the system message
(what `/topic canada|usa|both` adds in `census_chat.py`); their requests name no country, so the agent learns to
use the selected topic, and a few name another country, so it learns that the person's words win.

The lists the templates draw from are `METRICS`, `REG_SETS` / `FEATURE_SETS`, `K_VALUES` and the phrasings of each
topic (`TOPIC_WORDS`). Each kind also has two phrasings of my own, written the way a student would ask
(marked `# my own phrasing`). Every chart type and every topic appears in the recorded conversations.

**The model never sees a file path**: `model_view` hides `chart_path` and `data_path`; the host prints them.
""")
nb.set(34, (ROOT / "tools" / "step8_training_conversations.py").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- Step 11 title
nb.set(40, """## Step 11 — Evaluate again: before vs. after

The same twelve instructions, with the trained agent. Then the worked example once more, with the full trace and the chart.
""")

# ---------------------------------------------------------------- Step 12
nb.rep(44, '    shutil.copy(KNOWLEDGE_FILE, AGENT_DIR / "canada_knowledge.jsonl")\n',
       '    shutil.copy(KNOWLEDGE_FILE, AGENT_DIR / "census_schema.md")\n')
nb.rep(44, '        "eval_success_after": int(eval_after["success"].sum()), "eval_tasks": len(EVAL_TASKS),\n',
       '        "eval_success_after": int(eval_after["success"].sum()), "eval_tasks": len(EVAL_TASKS),\n'
       '        "knowledge_file": "census_schema.md", "server": "census_mcp_server.py",\n'
       '        "conversation_kinds": dict(pd.Series([s["kind"] for s in specs]).value_counts()),\n'
       '        "training_examples": len(train_examples), "validation_examples": len(val_examples),\n'
       '        "training_minutes": round(train_minutes, 1), "val_loss_before": round(loss_before, 4),\n'
       '        "val_loss_after": round(loss_after, 4),\n'
       '        "trained_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),\n')
nb.rep(44, "    }, indent=2))", "    }, indent=2, default=int))")
nb.insert_after(44, '''print(json.dumps(json.loads((AGENT_DIR / "training_info.json").read_text()), indent=2)[:2500])''')

# ---------------------------------------------------------------- Step 13
nb.set(45, """## Step 13 — A continuous chat with the agent

The chat host is `census_chat.py` (Phase 6). It keeps **one MCP session** and **one conversation**, trims the
history to the last requests, and prints what the model never sees: the chart and data paths, the regression
equation and R², the KMeans sizes and centroids, and the source line (topic + offsets read from Kafka).
The cell below drives the same host functions with a scripted three-message chat, including a follow-up.
""")
nb.set(46, '''import census_chat
importlib.reload(census_chat)
from census_chat import MCPConnection, ResultBook, format_result_report, trim_history, system_message
''')
nb.set(47, '''async def chat_demo(questions, model, topic="auto"):
    """A scripted chat through the census_chat.py host: one MCP session, one growing conversation."""
    conn = MCPConnection(census_chat.server_parameters(SERVER_SCRIPT, KNOWLEDGE_FILE, CHARTS_DIR / "chat"))
    await conn.connect()
    tools = census_chat.mcp_tools_to_chat_tools(conn.mcp_tools)
    book, made = ResultBook(), []
    messages = [system_message(AGENT_SYSTEM_PROMPT, topic)]
    try:
        for question in questions:
            print(f"\\nyou: {question}")
            messages = trim_history(messages + [{"role": "user", "content": question}], max_user_turns=3)
            answer, steps = await census_chat.run_agent_turn(conn.session, model, tokenizer, tools, messages,
                                                             max_new_tokens=AGENT_MAX_NEW_TOKENS, trace=print)
            print(f"[topic: {', '.join(census_chat.topics_used(steps)) or 'none'}]")
            print("agent:", answer)
            for chart in book.update(steps):
                print(format_result_report(chart, book.results.get(chart["dataset_id"])))
                made.append(chart["chart_path"])
    finally:
        await conn.close()
    return made

CHAT_QUESTIONS = [USER_INSTRUCTION, "now as a heatmap", "Does education explain household income in the USA?"]
t0 = time.time()
for path in run_sync(chat_demo(CHAT_QUESTIONS, model)):
    display(Image(filename=path, width=700))
print(f"({time.time() - t0:.0f}s for {len(CHAT_QUESTIONS)} messages)")
''')
nb.set(48, """### The command-line chat host: `census_chat.py`

`census_chat.py` (Phase 6) loads Qwen3-0.6B with the census adapter once, opens one MCP connection to
`census_mcp_server.py`, and keeps the selected topic (`/topic canada|usa|both|auto`) and the commands
`/topics`, `/charts`, `/data`, `/trace on|off`, `/reset`, `/exit`. The next cell runs it once on the worked example.

```bash
python census_chat.py --model-dir census_agent_ft/qwen3-census-agent-lora --server census_mcp_server.py --knowledge census_schema.md
```
""")
nb.cells[48]["cell_type"] = "markdown"
nb.cells[48].pop("outputs", None)
nb.cells[48].pop("execution_count", None)
nb.set(49, '''print(Path("census_chat.py").read_text(encoding="utf-8")[:1500])   # the chat host (Phase 6)''')
nb.rep(50, 'cmd = [sys.executable, "canada_agent.py", "--model-dir", str(AGENT_MODEL_DIR), "--knowledge", str(KNOWLEDGE_FILE),',
       'cmd = [sys.executable, "census_chat.py", "--model-dir", str(AGENT_MODEL_DIR), "--server", str(SERVER_SCRIPT),\n'
       '       "--knowledge", str(KNOWLEDGE_FILE),')
nb.rep(50, '"--show-trace", "--once", "-q", USER_INSTRUCTION]', '"--trace", "--once", "-q", USER_INSTRUCTION]')
nb.rep(50, '                if line.lstrip().startswith("[") and "canada-mcp" not in line))',
       '                if line.lstrip().startswith("[") and "census-mcp" not in line))')
nb.rep(50, 'cli_charts = re.findall(r"Image: (.+)", result.stdout)', 'cli_charts = re.findall(r"Chart \\(.*?\\): (.+)", result.stdout)')
nb.rep(50, 'print("  python canada_agent.py --model-dir", shlex.quote(str(AGENT_MODEL_DIR)), "--knowledge", shlex.quote(str(KNOWLEDGE_FILE)))',
       'print("  python census_chat.py --model-dir census_agent_ft/qwen3-census-agent-lora --server census_mcp_server.py "\n'
       '      "--knowledge census_schema.md")')
nb.rep(52, 'config = {"mcpServers": {"canada-wikipedia": {', 'config = {"mcpServers": {"census-analytics": {')

nb.save(ROOT / "Census_MCP_Agent.ipynb")
print("Census_MCP_Agent.ipynb written:", len(nb.nb["cells"]), "cells")
