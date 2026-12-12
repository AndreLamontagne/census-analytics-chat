"""Build the report PDF (HTML printed by Edge) from the real outputs of the runs, then the submission zip.

Run from census_final_project/:  python tools/build_report.py
Every ★ answer pastes a file written by a run (evidence/, the executed notebook, charts/), never retyped text.
"""
import ast
import base64
import html
import json
import re
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent.parent
SUB = R / "submission"
SUB.mkdir(exist_ok=True)
NB = "Census_MCP_Agent.ipynb"
AUTHOR = "André Lamontagne"
read = lambda p: (R / p).read_text(encoding="utf-8", errors="replace")


def short(text):
    """Shorten the long local folder in pasted outputs and drop progress bars."""
    for form in (str(R).replace("\\", "\\\\"), str(R)):
        text = text.replace(form + "\\\\", "").replace(form + "\\", "").replace(form, ".")
    return "\n".join(l for l in text.splitlines() if "Loading weights" not in l and "it/s]" not in l)


def pre(text, small=False):
    return f'<pre class="{"small" if small else ""}">{html.escape(short(text).strip())}</pre>'


def img(path, caption="", width=100):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return (f'<figure><img style="width:{width}%" src="data:image/png;base64,{data}">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def table(rows, header):
    out = "<table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in header) + "</tr>"
    for r in rows:
        out += "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
    return out + "</table>"


def nb_cells():
    return [c for c in json.loads(read(NB))["cells"] if c["cell_type"] == "code"]


def cell_output(marker, html_table=False):
    """The text output of the first code cell whose source starts with `marker`."""
    for c in nb_cells():
        if "".join(c["source"]).lstrip().startswith(marker):
            if html_table:
                tab = next("".join(o["data"]["text/html"]) for o in c["outputs"] if "text/html" in o.get("data", {}))
                return re.sub(r"<style.*?</style>", "", tab, flags=re.S).replace('border="1" ', "")
            parts = ["".join(o.get("text", "")) for o in c["outputs"] if o.get("name") == "stdout"]
            return "\n".join(p for p in parts if p)
    raise KeyError(marker)


def transcript_block(text, question):
    """The lines of one message of a chat transcript: from its 'you [...]:' line to the next one."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("you [") and l.rstrip().endswith(question))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("you [")), len(lines))
    return "\n".join(lines[start:end])


def docstring(fn_name):
    tree = ast.parse(read("census_mcp_server.py"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            return ast.get_docstring(node)
    raise KeyError(fn_name)


def md_to_html(md):
    out = []
    for block in md.strip().split("\n\n"):
        b = html.escape(block.strip())
        b = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", b)
        b = re.sub(r"`(.+?)`", r"<code>\1</code>", b)
        if b.startswith("### "):
            out.append(f"<h4>{b[4:]}</h4>")
        elif b.startswith("## "):
            out.append(f"<h4>{b[3:]}</h4>")
        elif b.startswith("# "):
            continue
        elif b.startswith("- "):
            out.append("<ul>" + "".join(f"<li>{x[2:]}</li>" for x in b.splitlines()) + "</ul>")
        else:
            out.append(f"<p>{b}</p>")
    return "\n".join(out)


def jsonl(path):
    p = R / path
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


# --------------------------------------------------------------------------------------------- inputs
info = json.loads(read("census_agent_ft/qwen3-census-agent-lora/training_info.json"))
c1 = read("evidence/c1_transcript.txt")
mcp = read("evidence/outputs_mcp_evidence.txt")
p7 = pd.read_csv(R / "evidence" / "phase7_table.csv")
p7_text = read("evidence/outputs_phase7_score.txt")
c1_log, p7_log = jsonl("evidence/c1_log.jsonl"), jsonl("evidence/phase7_log.jsonl")
eval_src = "".join(next(c["source"] for c in nb_cells() if "".join(c["source"]).lstrip().startswith("EVAL_TASKS")))
eval_instr = re.findall(r'"instruction": "(.*?)"', eval_src)


def mcp_block(title):
    """One section of outputs_mcp_evidence.txt, from its ===== title line to the next one."""
    parts = re.split(r"^=+ ", mcp, flags=re.M)
    return next(p for p in parts if p.startswith(title)).split("\n", 1)[1]


def timing(log, pred):
    rows = [r for r in log if pred(r)]
    return rows[0] if rows else None


def tools_of(row):
    return [s for s in row["steps"] if s["type"] == "tool"]


lr_row = timing(c1_log + p7_log, lambda r: any(s["name"] == "run_linear_regression" for s in tools_of(r)))
km_auto = timing(p7_log + c1_log, lambda r: any(s["name"] == "run_kmeans" and str(s["arguments"].get("k")) == "auto"
                                                 for s in tools_of(r)))
km_any = timing(c1_log + p7_log, lambda r: any(s["name"] == "run_kmeans" for s in tools_of(r)))
all_rows = c1_log + p7_log
ram_max = max(r["ram_mb"] for r in all_rows)
secs = [r["seconds"] for r in all_rows if tools_of(r)]

charts = {t: sorted((R / "charts").glob(f"*_{t}.png")) for t in ["bar", "box", "histogram", "scatter", "regression", "heatmap"]}
CHART_NOTE = {t: len(v) for t, v in charts.items()}

# --------------------------------------------------------------------------------------------- written answers
TEXT = json.loads(read("tools/report_text.json"))   # the answers that depend on the runs (E1, E2, C1 notes...)
T = lambda k: TEXT[k]

S = []   # html sections
h = lambda level, text: S.append(f"<h{level}>{html.escape(text)}</h{level}>")
p = lambda text: S.append(f"<p>{text}</p>")
add = S.append

add(f"""<div class="title"><h1>Final Project: Census Analytics Chat with Kafka, MCP, Seaborn and ML</h1>
<p>{AUTHOR} · Champlain College Saint-Lambert · December 2026</p>
<p class="muted">Qwen3-0.6B + LoRA agent · one MCP server (census-analytics) · two Kafka topics · my own linear regression
and KMeans · six seaborn charts. The data are the synthetic practice files of the course: never read the numbers as facts about
Canada or the USA.</p></div>""")

h(2, "Summary")
add(table([
    ["Kafka", "census.canada 292 rows (584 messages after the K3 test), census.usa 600 rows, 1 partition each, key = area_code"],
    ["Data checks", "check_census_files.py: ALL FILES OK (3 empty cells in income, income_usd and unemployment per file, kept as missing)"],
    ["ML vs scikit-learn", "test_census_ml.py: 6/6 PASS (R² equal to 4 decimals, KMeans inertia within 0.01 %)"],
    ["MCP server", "5 tools, 6 chart types, errors returned as results, source = kafka in every result"],
    ["Agent (Step 11)", f"{info['eval_success_before']}/12 before tool training → {info['eval_success_after']}/12 after "
                        f"({info['trajectories']} conversations, {info['training_examples']} examples, {info['epochs']} epochs, "
                        f"validation loss {info['val_loss_before']} → {info['val_loss_after']})"],
    ["trained_at", f"{info['trained_at']} (training_info.json). training_minutes = {info['training_minutes']} is wall-clock "
                   "time and includes about 7.7 h while the computer was asleep overnight: about 4.3 h of CPU training on 6 cores"],
    ["Phase 7 (15 messages)", T("p7_summary")],
], ["Part", "Result"]))

# ============================================================================================ K
h(2, "K — Kafka (Phase 2)")
h(3, "K1 ★ Topics, --describe and kafka-get-offsets")
add(pre(read("evidence/outputs_kafka.txt")))
add(pre(read("evidence/outputs_kafka_now.txt")))
p("census.usa holds <b>600</b> messages (offsets 0–599). census.canada held <b>292</b> messages after the first producer run "
  "(offsets 0–291) and holds <b>584</b> now, because I ran the producer a second time for the K3 test. The server still "
  "keeps 292 rows for Canada (K3).")
h(3, "K2 ★ First 3 messages of census.usa, with keys and offsets")
p("Printed by Kafka's own console consumer (<code>--property print.key=true --property print.offset=true</code>), in the K1 "
  "output above under <i>first 3 messages census.usa</i>. Each value is one CSV row as JSON, with <code>schema_version</code> 1 "
  "and <code>source_file</code>; the key is the 5-digit FIPS code with its leading zero.")
h(3, "K3 ★ Second producer run: end offsets and list_topics before and after")
add(pre(read("evidence/outputs_k3_duplicates.txt")))
p("The server reads every message of the topic, then keeps only the <b>last</b> message per <code>area_code</code> "
  "(<code>drop_duplicates(subset='area_code', keep='last')</code> after sorting by offset). It reports how many messages it read "
  "and how many duplicates it removed, and the source offsets [0, 583] show that all 584 messages were read.")
h(3, "K4 Why a fresh group.id and read from the beginning?")
p("The server keeps the whole table in memory, so every start (and every <code>refresh=true</code>) must rebuild it from "
  "offset 0. A fresh <code>group.id</code> has no committed offset, and I assign the partition at the low watermark myself, "
  "so every read sees all messages. With a fixed group and auto-commit, Kafka would store the position after the first read; "
  "the next start would resume <i>after</i> the last message and read nothing (or only the new rows), so the server would "
  "start with an empty or partial table, and the duplicate removal would no longer see the older copy of a row.")
h(3, "K5 One advantage and one cost of Kafka here")
p("<b>Advantage:</b> the data have a provenance and a history: every row has a topic, partition and offset that the server "
  "quotes in each result, new census rows can be appended without touching the server, and any number of consumers (a second "
  "server, a dashboard) can replay the same topic. <b>Cost:</b> one more system to run (Docker, a broker, topics) and slower "
  "start-up than <code>pd.read_csv</code>; the messages are JSON, so the types must be restored (area_code as text), and "
  "a second producer run creates duplicates that the server has to remove.")

# ============================================================================================ D
h(2, "D — Data (Phase 1)")
h(3, "D1 ★ check_census_files.py")
add(pre(read("evidence/outputs_check_census_files.txt"), small=True))
p("Nothing in the values had to be fixed: both files have the 15 columns in schema order, the right number of rows, no "
  "duplicate codes and no percentage outside 0–100. What I did: <code>build_census_files.py</code> copies the provided files "
  "from <code>raw/</code> to the spec names in <code>data/</code> and checks the schema; every read uses "
  "<code>dtype={'area_code': str}</code> so FIPS codes keep their leading zero; the 3 empty cells per file "
  "(median_household_income, its USD version and unemployment_rate) stay missing: the server drops those rows only for the "
  "tools that use the column and reports <code>n_dropped_missing</code>.")
h(3, "D2 Exchange rate and its source")
p("The provided files already contain <code>median_household_income_usd</code>. Dividing it by the CAD income gives one "
  "constant rate, <b>0.7454 USD per CAD</b> (1.3415 CAD per USD). That is exactly the <b>Bank of Canada annual average for "
  "2020</b>, 1.3415 CAD per USD (Bank of Canada, <i>Annual Exchange Rates</i>, "
  "https://www.bankofcanada.ca/rates/exchange/annual-average-exchange-rates/), which fits, because the 2021 Canadian census asks "
  "for the income of 2020. I kept this rate (it is <code>DEFAULT_CAD_TO_USD</code> in build_census_files.py; "
  "<code>--recompute --rate</code> rebuilds the column with another one). The 2021 average would be 1.2535 CAD per USD "
  "(0.7978 USD per CAD), which would raise every Canadian income in USD by about 7 %.")
p("One yearly rate is only an approximation: the rate moves every day (in 2020 it went from about 1.30 to 1.45 CAD per USD "
  "and back to 1.27), incomes are earned over the whole year, the US ACS 2017–2021 incomes are 5-year estimates in 2021 "
  "dollars while the Canadian ones are for 2020, and a market rate ignores the difference in prices (purchasing power) "
  "between the two countries.")
h(3, "D3 Two columns the countries measure differently")
p("<b>pct_bachelor_or_higher:</b> the Canadian census profile counts adults aged 25 to 64, the ACS (table S1501) adults "
  "aged 25 and over, so the US value includes older people, who less often have a degree. A side-by-side bar or box chart "
  "then shows the USA a little lower than with the same age range: part of the gap comes from the denominator, not from "
  "education. <b>unemployment_rate</b> is also different: Canada measures one week of May 2021, during the pandemic, at "
  "15+, the USA averages 2017–2021 at 16+, so a chart can show Canada higher because of the timing. "
  "<b>median_household_income:</b> CAD for 2020 (a year with large pandemic benefits) versus 2021 USD over five "
  "years; even in USD, one exchange rate (D2) moves every Canadian bar up or down together, so a ranking of provinces next to "
  "states depends on the rate chosen. (Also: Canadian census divisions and US counties are not the same size, so a "
  "per-region mean gives each area the same weight whatever its population.)")
h(3, "census_schema.md (served as census://schema)")
add(f'<div class="schema">{md_to_html(read("census_schema.md"))}</div>')

# ============================================================================================ M
h(2, "M — Linear regression and KMeans (Phase 3)")
h(3, "M1 ★ test_census_ml.py")
add(pre(read("evidence/outputs_test_census_ml.txt"), small=True))
p("Yes. With the normal equation (<code>numpy.linalg.lstsq</code> on [1, X]) the R² values, intercepts and coefficients equal "
  "scikit-learn's to every printed decimal, and my KMeans (random initial centroids from the data, n_init=10, tol 1e-4) is within "
  "0.01 % of <code>sklearn.cluster.KMeans(n_clusters=k, n_init=10, random_state=seed)</code> on the same z-scores (the limit is 2 %).")
h(3, "M2 ★ run_linear_regression(topic=\"both\", target=\"median_household_income_usd\", features=[\"pct_bachelor_or_higher\"])")
add(pre(mcp_block("M2"), small=True))
lr_png = next(iter(sorted((R / "charts").glob("lr_a32493af_regression.png"))), None)
if lr_png:
    add(img(lr_png, "M2: charts/lr_a32493af_regression.png", 78))
p("<b>Coefficient:</b> across both countries, each additional percentage point of adults with a bachelor's degree or higher "
  "goes with a median household income about <b>1,064 USD higher</b> (on this synthetic data; a correlation, not a cause). "
  "R² is 0.453 on train and 0.560 on test. I did <b>not</b> add the <code>is_usa</code> feature: the M2 request has one feature, "
  "and a second feature would remove the regression-line chart that M2 asks for (a line needs exactly one feature).")
h(3, "M3 ★ KMeans with and without z-scores")
add(pre(mcp_block("M3"), small=True))
add('<div class="two">' + img(R / "evidence/m3_kmeans_with_zscores.png", "with z-scores (as submitted)") +
    img(R / "evidence/m3_kmeans_without_zscores.png", "without z-scores (the one-time change)") + "</div>")
p("Without scaling, income (tens of thousands of USD) dominates the Euclidean distance and education (0–60 %) is ignored: "
  "the four clusters become four vertical income bands, each with education from about 4 % to 45 %. With z-scores both "
  "features count equally, and the clusters follow the diagonal (low income + low education … high + high). I ran the "
  "unscaled version from a separate script (evidence/mcp_evidence.py calls <code>census_ml.kmeans</code> on the raw "
  "columns), so the server code stays as submitted. The normal equation does not care: scaling a feature by a factor only "
  "divides its coefficient by the same factor, the predictions and R² stay the same, because the least-squares solution is "
  "exact and has no distance or step size.")
h(3, "M4 ★ k=\"auto\": inertia_by_k, bar chart and elbow rule")
add(pre(mcp_block("M4"), small=True))
add(img(R / "charts/km_3af56fa6_bar.png", "M4: charts/km_3af56fa6_bar.png (inertia per k, the elbow marked)", 70))
p("<b>My elbow rule</b> (<code>pick_elbow</code> in census_ml.py): scale k and inertia to 0–1, draw the straight line (chord) "
  "from the first point (k=2) to the last (k=8), and pick the k whose point is farthest below that line. It picked "
  "<b>k = 4</b> here (805.8 → 557.1 → 439.0 → 362.8: the drops get smaller after 4), and k = 4 for the US alone in M1. I agree: "
  "after 4 each extra cluster only removes 40–75 units of inertia, and the 4 clusters have a clear meaning (low/low, "
  "mid-low, mid-high and high income + education).")
h(3, "M5 R² on train and test")
p("In my results the gap is small and sometimes negative: 0.453 train vs 0.560 test (both), 0.504 vs 0.472 (USA, 2 "
  "features), 0.624 vs 0.684 (Canada). With 1–4 features and hundreds of rows a linear model cannot overfit much, and with "
  "about 120–180 test rows the test R² moves a few points with the split. A large gap (train much higher than test) would "
  "mean overfitting: the model learned noise of the training rows (too many features for too few rows, or leakage). A test "
  "R² much higher than train, as for both countries, only means the random test set happened to be easier.")

# ============================================================================================ S
h(2, "S — MCP server (Phase 4)")
h(3, "S1 ★ Step 3 tests (notebook, --offline-dir data) and the same calls over Kafka")
add(pre(cell_output("import census_mcp_server as server_module"), small=True))
add(pre(cell_output("# All six chart types"), small=True))
add(pre(cell_output("# The 3 required error calls"), small=True))
p("Step 4 of the notebook, over MCP with Kafka:")
add(pre(cell_output("from mcp import ClientSession"), small=True))
p("The same five tools over MCP and Kafka, outside the notebook (evidence/mcp_evidence.py), with two more refused charts:")
add(pre(mcp_block("S1: one call per tool"), small=True))
add(pre(mcp_block("S1 errors"), small=True))
h(3, "S2 ★ Two identical calls, same dataset_id")
add(pre(mcp_block("S2"), small=True))
p("The fingerprint is a hash of the tool name, its arguments <i>and the topic offsets read</i>. The offsets say which "
  "version of the data the result was computed from: after a new producer run (new rows, or a corrected row with the same "
  "area_code) the same question gives different numbers, so it must get a new dataset_id. Otherwise "
  "<code>plot_chart</code> could draw an old stored result, and a chart file named by an old id would be overwritten with "
  "data that do not match its CSV.")
h(3, "S3 Refused charts")
add(table([
    ["query_census", "scatter, regression, heatmap", "one aggregated metric: there is no second variable, no fitted model, no matrix"],
    ["run_linear_regression", "regression when there are 2+ features", "a single line exists only for one feature (the others are drawn as scatter actual vs predicted)"],
    ["run_kmeans", "regression", "clusters have no target and no fitted line"],
], ["Result", "Refused chart types", "Why"]))
p("A small model often guesses: if the server drew whatever it was asked, a 0.6B model would produce charts that look "
  "right but mean nothing (a regression line through cluster labels). A refusal is a clear, short result that lists "
  "<code>allowed_charts</code>; the model only has to pick one item from that list in its next call, which it learns easily "
  "(the recovery conversations of Step 8). The rule lives in one place (the server), not in the model's memory.")
h(3, "S4 Docstrings of run_linear_regression and run_kmeans")
add(pre("run_linear_regression:\n    " + docstring("run_linear_regression") + "\n\nrun_kmeans:\n    " + docstring("run_kmeans")))
p("The verbs keep them apart: <b>PREDICT / EXPLAIN</b>, \"relationship\", \"depends on\", \"effect of\" for the regression, "
  "and <b>GROUP</b>, \"cluster\", \"segment\", \"similar\", \"types of regions\" for KMeans, the same words as the table of "
  "section 7 and the system prompt. Each docstring also says what the tool is <i>not</i> for (\"Not for grouping\", "
  "\"Not for predicting\") and names the other tool. I shortened them to keep the prompt small (each token costs CPU time "
  "per message); these words were kept on purpose.")

# ============================================================================================ A
h(2, "A — Agent training (Phase 5)")
h(3, "A1 ★ Step 11 table, before and after training")
add(pre(cell_output("EVAL_TASKS").split("\n")[0] + "\n" + cell_output("eval_after").split("\n")[0]))
add(cell_output("eval_after", html_table=True))
add("<p class='muted'>The 12 instructions, in order:</p><ol class='small'>" +
    "".join(f"<li>{html.escape(i)}</li>" for i in eval_instr) + "</ol>")
p(f"<b>{info['eval_success_before']}/12 before</b> tool training and <b>{info['eval_success_after']}/12 after</b>. Before "
  "training the model picked the right first tool most of the time (the docstrings and system prompt already help), but it "
  "repeated the same call and never reached <code>plot_chart</code> with the dataset_id, so only the direct question "
  "succeeded. After training it chains compute → plot in 10 of 12. " + T("a1_failures"))
p(f"Training: {info['trajectories']} recorded conversations over MCP and Kafka "
  f"({', '.join(f'{k} {v}' for k, v in info['conversation_kinds'].items())}), {info['training_examples']} training and "
  f"{info['validation_examples']} validation examples, {info['epochs']} epochs at learning rate {info['learning_rate']}, "
  f"LoRA on top of the Champlain knowledge adapter of Assignment 9. trained_at = <b>{info['trained_at']}</b>.")
h(3, "A2 Templates per kind of conversation (Step 8), with my own phrasings")
add(table([
    ["compare", "Compare the average {m} of {R}", "which {R} got the highest {m}?? need a chart for my project | can you show me how {m} is spread out in {P}, like a histogram"],
    ["regression", "Does {f} explain {t} in {P}?", "does {f} actually affect {t} in {P}? show me the line | i want to predict {t} using {f} in {P}, show me the errors"],
    ["cluster", "Group {A} into {k} clusters by {f} and show them as a scatter plot", "put {A} into {k} groups based on {f}, scatter plot pls | what kinds of areas are there in {P} based on {f}? you choose how many groups"],
    ["follow-up", "now as a {c} / now only for {country} / try {k} clusters", "same thing but as a {c} | what about {k} groups instead?"],
    ["recovery", "Predict {t} from {f1} and {f2} in {P} and draw the regression line", "{compare request}, and draw it as a scatter plot | {cluster request}, then draw a regression chart"],
    ["list", "Which topics can I query?", "what datasets r loaded rn? | how much data is in kafka for each country"],
    ["direct", "What does {c} mean?", "wait what is {c} exactly? | quick question, what does the {c} column mean"],
], ["Kind", "One template", "My 2 own phrasings"]))
p("{m}/{t}/{f} are filled from METRICS (several words per column), {R}/{A}/{P} from TOPIC_WORDS (regions, areas and plain "
  "names per topic, plus a no-country set used with a selected topic), {k} from K_VALUES. The lists:")
step8 = read("tools/step8_training_conversations.py")
add(pre(step8[: step8.index("UNIT_WORDS")], small=True))
h(3, "A3 ★ Follow-up \"now as a box plot\": same dataset_id?")
add(pre(transcript_block(c1, "Compare the median age of Canadian provinces and US states") + "\n" +
        transcript_block(c1, "now as a box plot"), small=True))
p(T("a3"))
h(3, "A4 ★ A refused chart and the recovery")
add(pre(transcript_block(c1, "Predict household income from education and unemployment in both countries and draw the regression line"), small=True))
p(T("a4"))

# ============================================================================================ C
h(2, "C — Chat host (Phase 6)")
h(3, "C1 ★ The 8-message test conversation (/trace on)")
p("Run with <code>python census_chat.py --model-dir census_agent_ft/qwen3-census-agent-lora --server census_mcp_server.py "
  "--knowledge census_schema.md --log evidence/c1_log.jsonl &lt; test_inputs/c1_conversation.txt</code>. The full transcript is "
  "evidence/c1_transcript.txt (the screenshot evidence of the submission); here it is, then the charts it produced.")
add(pre(c1, small=True))
c1_charts = []
for line in c1.splitlines():
    m = re.search(r"Chart \((\w+), [\d,]+ points\): (.+\.png)", line)
    if m and Path(m.group(2).strip()).exists() and m.group(2).strip() not in c1_charts:
        c1_charts.append(m.group(2).strip())
add('<div class="two">' + "".join(img(c, Path(c).name) for c in c1_charts) + "</div>")
p(T("c1"))
h(3, "C2 How the selected topic reaches the model")
p("With <code>/topic canada|usa|both</code> the host rebuilds the system message with one more line: "
  "<code>Selected topic: canada. Use topic=\"canada\" unless the person names another country.</code> (topic_line in "
  "census_chat.py, the same function used for the training conversations of Step 8, so the model saw that line during "
  "training). With <code>/topic auto</code> no line is added and the model chooses from the words of the message. The host "
  "prints <code>[topic: …]</code> from the arguments of the compute call (or, for a plot-only follow-up, from the stored "
  "result it draws).")
p(T("c2"))
h(3, "C3 ★ RAM and time per message")
rows = []
for label, r in [("linear regression", lr_row), ("KMeans k=\"auto\"", km_auto), ("KMeans (fixed k)", km_any)]:
    if r:
        rows.append([label, r["question"][:70], f"{r['seconds']} s", f"{r['ram_mb']:,} MB",
                     " → ".join(s["name"] for s in tools_of(r))])
add(table(rows, ["Message", "Question", "Time", "RAM (process)", "Tool calls"]))
ram_load = max(int(m.replace(",", "")) for m in re.findall(r"RAM ([\d,]+) MB\)", c1))
ram_min = min(r["ram_mb"] for r in all_rows)
p(f"Measured by the host (<code>--log</code>: psutil RSS of the chat process, which holds the model; the MCP server is a "
  f"separate, much smaller process). The chat uses about <b>{ram_min / 1000:.1f}–{max(ram_max, ram_load) / 1000:.1f} GB</b> "
  f"of RAM ({ram_load:,} MB right after loading Qwen3-0.6B merged with the LoRA, float32 on CPU). A message with tools took "
  f"{min(secs):.0f}–{max(secs):.0f} s (median {pd.Series(secs).median():.0f} s) on an Intel i5-8500 (6 cores): each model "
  "call that writes a tool call takes 12–25 s, the final answer 12–52 s, and a message has 2–4 model calls. The tools "
  "themselves are fast: the k=\"auto\" elbow runs 7 × 10 KMeans in under a second.")

# ============================================================================================ E
h(2, "E — Evaluation (Phase 7)")
h(3, "E1 ★ The filled test table (15 messages written before any answer)")
add(table(p7.values.tolist(), list(p7.columns)))
add(pre(p7_text.strip().splitlines()[-1]))
p("The messages are in test_inputs/phase7_messages.txt, the expected tool, topic, arguments and charts were written in "
  "evidence/phase7_score.py before the run, and the full trace is evidence/phase7_transcript.txt. Numbers were checked in "
  "pandas from the CSV files: the same groupby for a comparison, census_ml + scikit-learn for an algorithm, and every "
  "number of the answer must appear in the tool result.")
p(T("e1"))
h(3, "E2 Which algorithm was called more reliably?")
p(T("e2"))
h(3, "E3 ★ One chart checked in pandas")
add(pre(read("evidence/outputs_e3_pandas_check.txt"), small=True))
p(T("e3"))
h(3, "E4 A new census is published")
p("<b>Re-run, no training:</b> build_census_files.py and check_census_files.py on the new files (same 15 columns), the producer "
  "for both topics (better into new topics, e.g. census.canada.2026, or after deleting the old ones, so old and new rows "
  "are not mixed), then restart the server or call <code>list_topics(refresh=true)</code>; every dataset_id changes because "
  "the offsets change, so the charts are drawn again. Update census_schema.md if a definition changed, and the exchange rate. "
  "<b>Retrain only if the questions change:</b> the agent learned how to call tools, not the numbers, so new values need no "
  "training. Retrain (Steps 8–12) if a column is added or renamed, a tool or argument changes, or the schema text used for "
  "direct answers changes enough that the old answers become wrong.")
h(3, "E5 A third topic, census.mexico")
add(table([
    ["Producer", "nothing in the code (it takes --file and --topic); build data/mexico_census_2021.csv with the same 15 columns and income in MXN + USD, create the topic, run it once"],
    ["Server", "add census.mexico to the topic map and \"mexico\" to the topic argument; \"all\" (or a list) instead of \"both\"; country colours for 3 countries; group_by=country and cluster_sizes_by_country for 3; schema paragraphs for how INEGI measures each column"],
    ["Training conversations", "TOPIC_WORDS for mexico (Mexican states, municipios), compare across three countries, follow-ups \"now only for Mexico\", new direct questions; record them again and retrain, then add Mexico tasks to Step 11"],
    ["Chat host", "/topic mexico, the selected-topic line, the auto topic words; /topics prints three topics"],
], ["Part", "What changes"]))

# ============================================================================================ charts
h(2, "Two charts of each of the six types (charts/)")
p("Every chart is saved by the server as charts/&lt;dataset_id&gt;_&lt;chart_type&gt;.png (dpi 120) with the CSV of the points "
  "drawn; one seaborn theme (whitegrid) for all six. Count in the submitted charts/ folder: " +
  ", ".join(f"{t} {n}" for t, n in CHART_NOTE.items()) + ".")
for t, files in charts.items():
    pick = files[:2]
    add(f"<div style='page-break-inside: avoid'><h4>{t}</h4><div class='two'>" +
        "".join(img(f, f"charts/{f.name}") for f in pick) + "</div></div>")

h(2, "Files")
add(table([
    ["build_census_files.py, check_census_files.py, census_schema.md", "Phase 1"],
    ["produce_census.py, evidence/outputs_kafka*.txt, evidence/k3_duplicate_test.py", "Phase 2"],
    ["census_ml.py, test_census_ml.py", "Phase 3"],
    ["census_mcp_server.py, evidence/mcp_evidence.py, evidence/extra_charts.py (direct tool calls: 1 more histogram and 2 more heatmaps)", "Phase 4"],
    ["Census_MCP_Agent.ipynb (with outputs), tools/step8_training_conversations.py, tools/build_census_nb.py", "Phase 5"],
    ["census_chat.py, evidence/c1_transcript.txt, test_inputs/c1_conversation.txt", "Phase 6"],
    ["test_inputs/phase7_messages.txt, evidence/phase7_*.{jsonl,txt,csv}, evidence/phase7_score.py, evidence/e3_pandas_check.py", "Phase 7"],
    ["charts/ (PNG + CSV pairs), VIDEO_SCRIPT.md, this report", "Phase 8"],
], ["File", "Phase"]))
p("Not submitted, as required: the model weights and adapters (census_agent_ft/), the Docker container, raw/.")

CSS = """
@page { size: Letter; margin: 14mm 13mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; line-height: 1.38; color: #1d1d1f; }
h1 { font-size: 19pt; margin: 0 0 4px; } h2 { font-size: 14pt; border-bottom: 2px solid #2b5797; padding-bottom: 2px;
margin-top: 22px; color: #2b5797; page-break-after: avoid; } h3 { font-size: 11pt; margin: 14px 0 4px; page-break-after: avoid; }
h4 { font-size: 10pt; margin: 8px 0 2px; } .title { border-bottom: 3px solid #2b5797; margin-bottom: 8px; }
.muted { color: #555; } pre { font-family: Consolas, monospace; font-size: 7.4pt; background: #f5f6f8; border: 1px solid #dde;
padding: 6px; white-space: pre-wrap; word-break: break-all; } pre.small { font-size: 6.6pt; }
table { border-collapse: collapse; width: 100%; margin: 6px 0; font-size: 8.3pt; } th, td { border: 1px solid #ccd;
padding: 3px 5px; text-align: left; vertical-align: top; } th { background: #e8edf6; }
figure { margin: 6px 0; page-break-inside: avoid; text-align: center; } figure img { border: 1px solid #ddd; }
figcaption { font-size: 8pt; color: #555; } .two { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.schema { font-size: 8.8pt; border-left: 3px solid #2b5797; padding-left: 8px; } ol.small { font-size: 8.5pt; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f2f5; padding: 0 2px; }
"""
html_text = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Census Analytics Chat report</title><style>{CSS}</style></head><body>{''.join(S)}</body></html>"
assert "TODO" not in html_text, "unfinished answer"
html_path = SUB / "report.html"
html_path.write_text(html_text, encoding="utf-8")
pdf = SUB / "Census_Final_Project_Report.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html_path.as_uri()],
               check=True, capture_output=True, timeout=180)
print("report:", pdf, f"{pdf.stat().st_size / 1e6:.1f} MB")

# ============================================================================================ zip
FILES = ["build_census_files.py", "check_census_files.py", "census_schema.md", "produce_census.py", "census_ml.py",
         "test_census_ml.py", "census_mcp_server.py", "census_chat.py", "Census_MCP_Agent.ipynb", "VIDEO_SCRIPT.md"]
DIRS = ["data", "charts", "evidence", "test_inputs", "tools"]
zpath = SUB / "census_final_project_Andre_Lamontagne.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(R / f, f"census_final_project/{f}")
    for d in DIRS:
        for f in sorted((R / d).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f"census_final_project/{f.relative_to(R).as_posix()}")
    z.write(pdf, f"census_final_project/{pdf.name}")
print("zip:", zpath, f"{zpath.stat().st_size / 1e6:.1f} MB")
