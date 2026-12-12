# ---- Step 8 lists: what the request templates draw from -----------------------------------------------
METRICS = {   # numeric column -> the words a person uses for it
    "median_age": ["median age", "age"],
    "median_household_income_usd": ["household income", "median household income", "income"],
    "pct_bachelor_or_higher": ["education", "share of university graduates", "bachelor's degree rate"],
    "unemployment_rate": ["unemployment rate", "unemployment"],
    "pct_foreign_born": ["share of immigrants", "foreign-born share", "share of people born abroad"],
    "pct_age_65_plus": ["share of seniors", "share of people over 65"],
    "pop_density": ["population density", "density"],
    "avg_household_size": ["household size", "average household size"],
    "population": ["population", "total population"],
}
REG_SETS = [   # (target, features): relationships that make sense in a census
    ("median_household_income_usd", ["pct_bachelor_or_higher"]),
    ("median_household_income_usd", ["pct_bachelor_or_higher", "unemployment_rate"]),
    ("median_household_income_usd", ["pct_bachelor_or_higher", "unemployment_rate", "median_age"]),
    ("unemployment_rate", ["pct_bachelor_or_higher"]),
    ("median_age", ["pct_age_65_plus"]),
    ("pct_foreign_born", ["pop_density"]),
    ("pct_foreign_born", ["pop_density", "median_age"]),
    ("median_age", ["pop_density", "pct_foreign_born"]),
    ("avg_household_size", ["median_age"]),
    ("avg_household_size", ["median_age", "pct_age_65_plus"]),
]
FEATURE_SETS = [   # 2-4 columns that make sense together for clustering
    ["median_household_income_usd", "pct_bachelor_or_higher"],
    ["median_age", "pop_density"],
    ["median_age", "pct_foreign_born"],
    ["median_age", "pop_density", "pct_foreign_born"],
    ["unemployment_rate", "median_household_income_usd"],
    ["pct_age_65_plus", "avg_household_size"],
    ["median_household_income_usd", "pct_bachelor_or_higher", "unemployment_rate"],
    ["median_age", "pct_age_65_plus", "avg_household_size", "pct_foreign_born"],
]
K_VALUES = [2, 3, 4, 5, 6, "auto"]
TOPICS = ["canada", "usa", "both"]
TOPIC_WORDS = {   # topic -> how a person names its regions, its areas, or the country
    "canada": {"regions": ["Canadian provinces", "the provinces of Canada", "provinces"],
               "areas": ["Canadian census divisions", "census divisions in Canada"], "plain": ["Canada"]},
    "usa": {"regions": ["US states", "American states", "the states"],
            "areas": ["US counties", "American counties", "counties in the US"], "plain": ["the USA", "the US"]},
    "both": {"regions": ["Canadian provinces and US states", "provinces and states"],
             "areas": ["Canadian and US areas", "census divisions and counties of both countries"],
             "plain": ["Canada and the USA", "both countries"]},
    None: {"regions": ["the regions", "each region"], "areas": ["the areas", "all areas"],   # selected topic:
           "plain": ["the data", "this topic"]},                                            # no country named
}
UNIT_WORDS = {"median_household_income_usd": "USD", "median_age": "years", "unemployment_rate": "%",
              "pct_bachelor_or_higher": "%", "pct_foreign_born": "%", "pct_age_65_plus": "%",
              "pop_density": "people/km²", "avg_household_size": "persons", "population": "persons"}

COMPARE_REQUESTS = [   # (template, group_by, agg, chart_type); {m} metric words, {R}/{A}/{P} topic words
    ("Compare the average {m} of {R}", "region", "mean", "bar"),
    ("Which of the {R} have the highest {m}?", "region", "mean", "bar"),
    ("Show the top {n} {R} by median {m}", "region", "median", "bar"),
    ("Rank {R} by {m} in a bar chart", "region", "mean", "bar"),
    ("Make a box plot of {m} across {R}", "region", "mean", "box"),
    ("How spread out is {m} in {P}? Use a box plot", "country", "mean", "box"),
    ("Show the distribution of {m} in {P} as a histogram", "country", "mean", "histogram"),
    ("Plot a histogram of {m} for {A}", "none", "mean", "histogram"),
    ("which {R} got the highest {m}?? need a chart for my project", "region", "mean", "bar"),   # my own phrasing
    ("can you show me how {m} is spread out in {P}, like a histogram", "country", "median", "histogram"),  # my own phrasing
]
REGRESSION_REQUESTS = {   # chart_type -> templates; {t} target, {f} feature words
    "regression": ["Does {f} explain {t} in {P}?", "What is the relationship between {f} and {t} for {A}?",
                   "Show the effect of {f} on {t} in {P} with a regression line",
                   "does {f} actually affect {t} in {P}? show me the line"],                       # my own phrasing
    "scatter": ["Predict {t} from {f} for {A}", "How well can {f} predict {t} in {P}? Plot actual vs predicted",
                "Fit a linear regression of {t} on {f} for {A}"],
    "bar": ["How does {t} depend on {f} in {P}? Show the coefficients",
            "Explain {t} with {f} for {A} and plot the coefficients"],
    "heatmap": ["Show how {t} and {f} are related in {P} with a correlation heatmap"],
    "histogram": ["Fit a regression of {t} on {f} for {A} and show the residuals as a histogram",
                  "i want to predict {t} using {f} in {P}, show me the errors"],                    # my own phrasing
    "box": ["Explain {t} from {f} in {P} and compare the residuals per country with a box plot"],
}
CLUSTER_REQUESTS = {   # chart_type -> templates; {k} clusters, {f} feature words
    "scatter": ["Group {A} into {k} clusters by {f} and show them as a scatter plot",
                "Cluster {A} by {f} into {k} groups",
                "put {A} into {k} groups based on {f}, scatter plot pls"],                          # my own phrasing
    "bar": ["Which {A} are similar in {f}? Make {k} clusters and show the cluster sizes",
            "Segment {A} into {k} segments by {f} and show how big each cluster is"],
    "elbow": ["Find types of regions in {P} using {f}; choose the number of clusters yourself",
              "Cluster {A} by {f} and pick the best number of clusters with the elbow method",
              "what kinds of areas are there in {P} based on {f}? you choose how many groups"],     # my own phrasing
    "heatmap": ["Segment {A} into {k} groups by {f} and show the centroids as a heatmap"],
    "box": ["Cluster {A} by {f} into {k} groups and show the spread of {f0} per cluster"],
    "histogram": ["Make {k} clusters of {A} from {f} and show a histogram of {f0} by cluster"],
}
FOLLOWUP_CHART = ["now as a {c}", "Now show it as a {c}.", "same thing but as a {c}", "can I see that as a {c}?"]
FOLLOWUP_TOPIC = ["now only for {country}", "Now do the same for {country} only.", "and just {country}?"]
FOLLOWUP_K = ["try {k} clusters", "Now with {k} clusters.", "what about {k} groups instead?"]
CHART_WORDS = {"bar": "bar chart", "box": "box plot", "histogram": "histogram", "scatter": "scatter plot",
               "regression": "regression line", "heatmap": "heatmap"}
COUNTRY_NAME = {"canada": "Canada", "usa": "the USA"}
LIST_REQUESTS = ["Which topics can I query?", "What data do you have?", "How many rows are in each Kafka topic?",
                 "List the census topics and their sizes.", "Reload the census topics from Kafka and tell me their rows.",
                 "what datasets r loaded rn?",                                                       # my own phrasing
                 "how much data is in kafka for each country"]                                       # my own phrasing
DIRECT_REQUESTS = ["What does {c} mean?", "What is {c}?", "Explain the column {c}.", "What unit is {c} in?",
                   "How do the two countries measure {c}?",
                   "wait what is {c} exactly?",                                                      # my own phrasing
                   "quick question, what does the {c} column mean"]                                  # my own phrasing

SCHEMA_PARAGRAPHS = {}
for block in KNOWLEDGE_FILE.read_text(encoding="utf-8").split("\n\n"):
    m = re.match(r"\*\*(\w+)\*\* \(([^)]*)\): (.*)", block.strip(), re.DOTALL)
    if m:
        SCHEMA_PARAGRAPHS[m.group(1)] = f"{m.group(1)} ({m.group(2)}): " + " ".join(m.group(3).split())


def words(column, rng, raw_share=0.3):
    """A column as a person writes it: usually plain words, sometimes the column name itself."""
    return column if rng.random() < raw_share else rng.choice(METRICS[column])


def join_words(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def topic_setup(rng, topic):
    """Pick how the topic reaches the model: named in the request (default), or only by the host's
    'Selected topic' line (the request names no country), or a selected topic the request overrides."""
    r = rng.random()
    if r < 0.22:
        return {"selected": topic, "named": None}                 # /topic X, request names no country
    if r < 0.30:
        other = rng.choice([t for t in TOPICS if t != topic])
        return {"selected": other, "named": topic}                # /topic other, but the person names a country
    return {"selected": None, "named": topic}


def fill(template, setup, rng, **kw):
    tw = TOPIC_WORDS[setup["named"]]
    return template.format(R=rng.choice(tw["regions"]), A=rng.choice(tw["areas"]), P=rng.choice(tw["plain"]), **kw)


def make_task_specs(n, rng):
    """Deterministic shares per kind, cycling chart types and topics so that every one appears."""
    shares = {"compare": 0.20, "regression": 0.19, "cluster": 0.19, "followup": 0.16, "recovery": 0.09,
              "list": 0.06, "direct": 0.11}
    counts = {k: max(1, round(n * s)) for k, s in shares.items()}
    while sum(counts.values()) > n:
        counts["compare"] -= 1
    while sum(counts.values()) < n:
        counts["compare"] += 1
    specs = []
    reg_charts = ["regression", "scatter", "bar", "heatmap", "histogram", "box"]
    km_charts = ["scatter", "elbow", "heatmap", "box", "histogram", "bar"]
    for i in range(counts["compare"]):
        specs.append(compare_spec(rng, TOPICS[i % 3], COMPARE_REQUESTS[i % len(COMPARE_REQUESTS)]))
    for i in range(counts["regression"]):
        specs.append(regression_spec(rng, TOPICS[(i + 1) % 3], reg_charts[i % len(reg_charts)]))
    for i in range(counts["cluster"]):
        specs.append(cluster_spec(rng, TOPICS[(i + 2) % 3], km_charts[i % len(km_charts)]))
    for i in range(counts["followup"]):
        specs.append(followup_spec(rng, i))
    for i in range(counts["recovery"]):
        specs.append(recovery_spec(rng, i))
    for i in range(counts["list"]):
        specs.append({"kind": "list", "instruction": LIST_REQUESTS[i % len(LIST_REQUESTS)], "selected": None,
                      "calls": [("list_topics", {"refresh": True} if "eload" in LIST_REQUESTS[i % len(LIST_REQUESTS)] else {})]})
    columns = list(SCHEMA_PARAGRAPHS)
    for i in range(counts["direct"]):
        col = columns[(i * 5) % len(columns)]
        specs.append({"kind": "direct", "selected": None, "column": col,
                      "instruction": DIRECT_REQUESTS[i % len(DIRECT_REQUESTS)].format(c=col)})
    rng.shuffle(specs)
    return specs


def compare_spec(rng, topic, request):
    template, group_by, agg, chart = request
    if group_by == "country" or "{P}" in template and group_by != "none":
        topic = "both" if group_by == "country" else topic
    setup = topic_setup(rng, topic)
    metric = rng.choice([m for m in METRICS if m != "population"] if agg != "sum" else ["population"])
    args = {"topic": topic, "metric": metric, "group_by": group_by, "agg": agg}
    n = rng.choice([5, 8, 10, 12, 15])
    if "{n}" in template:
        args["top_n"] = n
    text = fill(template, setup, rng, m=words(metric, rng), n=n)
    return {"kind": "compare", "instruction": text[0].upper() + text[1:], "selected": setup["selected"],
            "calls": [("query_census", args)], "chart": chart}


def regression_spec(rng, topic, chart):
    if chart == "box":
        topic = "both"                                   # residuals per country need both countries
    sets = [s for s in REG_SETS if (len(s[1]) == 1) == (chart == "regression")] if chart in ("regression",) else REG_SETS
    target, feats = rng.choice(sets)
    setup = topic_setup(rng, topic)
    args = {"topic": topic, "target": target, "features": feats}
    if rng.random() < 0.15:
        args["test_size"] = rng.choice([0.25, 0.3])
    text = fill(rng.choice(REGRESSION_REQUESTS[chart]), setup, rng, t=words(target, rng),
                f=join_words([words(f, rng) for f in feats]))
    if "test_size" in args:
        text += f" (keep {int(args['test_size'] * 100)}% for the test set)"
    return {"kind": "regression", "instruction": text[0].upper() + text[1:], "selected": setup["selected"],
            "calls": [("run_linear_regression", args)], "chart": chart}


def cluster_spec(rng, topic, chart):
    feats = rng.choice(FEATURE_SETS)
    k = "auto" if chart == "elbow" else rng.choice([v for v in K_VALUES if v != "auto"])
    setup = topic_setup(rng, topic)
    text = fill(rng.choice(CLUSTER_REQUESTS[chart]), setup, rng, k=k, f=join_words([words(f, rng) for f in feats]),
                f0=words(feats[0], rng))
    return {"kind": "cluster", "instruction": text[0].upper() + text[1:], "selected": setup["selected"],
            "calls": [("run_kmeans", {"topic": topic, "features": feats, "k": k})],
            "chart": "bar" if chart == "elbow" else chart}


def followup_spec(rng, i):
    kind = ["chart", "topic", "k", "chart", "topic"][i % 5]
    if kind == "k":
        base = cluster_spec(rng, TOPICS[i % 3], rng.choice(["scatter", "bar", "heatmap"]))
        k2 = rng.choice([v for v in (2, 3, 4, 5, 6, 7) if v != base["calls"][0][1]["k"]])
        base.update(followup=rng.choice(FOLLOWUP_K).format(k=k2),
                    followup_call=("run_kmeans", {**base["calls"][0][1], "k": k2}), followup_chart=base["chart"])
    elif kind == "topic":
        maker = [compare_spec, regression_spec, cluster_spec][i % 3]
        if maker is compare_spec:
            base = compare_spec(rng, "both", COMPARE_REQUESTS[rng.choice([0, 1, 4])])
        elif maker is regression_spec:
            base = regression_spec(rng, "both", rng.choice(["regression", "scatter"]))
        else:
            base = cluster_spec(rng, "both", "scatter")
        new_topic = rng.choice(["canada", "usa"])
        name, args = base["calls"][0]
        base.update(followup=rng.choice(FOLLOWUP_TOPIC).format(country=COUNTRY_NAME[new_topic]),
                    followup_call=(name, {**args, "topic": new_topic}), followup_chart=base["chart"])
    else:
        maker = [compare_spec, regression_spec, cluster_spec][i % 3]
        if maker is compare_spec:
            base = compare_spec(rng, TOPICS[i % 3], COMPARE_REQUESTS[0])
            options = ["box", "histogram"]
        elif maker is regression_spec:
            base = regression_spec(rng, TOPICS[i % 3], "regression")
            options = ["scatter", "heatmap", "histogram", "bar"]
        else:
            base = cluster_spec(rng, TOPICS[i % 3], "scatter")
            options = ["box", "heatmap", "histogram", "bar"]
        new_chart = rng.choice(options)
        base.update(followup=rng.choice(FOLLOWUP_CHART).format(c=CHART_WORDS[new_chart]),
                    followup_call=None, followup_chart=new_chart)        # same dataset_id: plot again only
    base["kind"] = "followup"
    return base


def recovery_spec(rng, i):
    """The person asks for a chart that does not fit; plot_chart refuses; the agent picks an allowed one."""
    case = i % 3
    if case == 0:     # one metric only -> no scatter
        base = compare_spec(rng, TOPICS[i % 3], COMPARE_REQUESTS[0])
        base["instruction"] += rng.choice([" as a scatter plot", ", and draw it as a scatter plot"])
        base.update(bad_chart="scatter", chart="bar")
    elif case == 1:   # regression line needs exactly one feature
        base = regression_spec(rng, TOPICS[i % 3], "scatter")
        name, args = base["calls"][0]
        if len(args["features"]) == 1:
            extra = [c for c in ("unemployment_rate", "median_age", "pop_density", "pct_age_65_plus")
                     if c != args["target"] and c not in args["features"]]
            args["features"] = args["features"] + [rng.choice(extra)]
        base["instruction"] = (f"Predict {words(args['target'], rng)} from {join_words([words(f, rng) for f in args['features']])} "
                               f"in {COUNTRY_NAME.get(args['topic'], 'both countries')} and draw the regression line")
        base.update(bad_chart="regression", chart="scatter", selected=None)
    else:             # KMeans has no fitted line
        base = cluster_spec(rng, TOPICS[i % 3], "scatter")
        base["instruction"] += rng.choice([" with a regression line", ", then draw a regression chart"])
        base.update(bad_chart="regression", chart="scatter")
    base["kind"] = "recovery"
    return base


# ---- recording through MCP --------------------------------------------------------------------------
def call_text(name, arguments):
    """How Qwen3 writes a tool call."""
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def fmt(v):
    if isinstance(v, (int, float)) and abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}" if isinstance(v, float) else str(v)


def describe_compare(data, chart):
    rows, unit = data["rows"], UNIT_WORDS.get(data["metric"], "")
    what = {"bar": "bar chart", "box": "box plot", "histogram": "histogram"}[chart]
    head = f"Here is a {what} of the {data['agg']} {data['metric']} by {data['group_by']} ({data['topic']}, {data['n_rows_used']} areas)."
    if data["group_by"] == "none":
        return head + f" Overall {data['agg']}: {fmt(rows[0]['value'])} {unit}."
    if data["group_by"] == "country" or len(rows) <= 2:
        return head + " " + "; ".join(f"{r['group']}: {fmt(r['value'])} {unit}" for r in rows) + "."
    top, low = rows[0], rows[-1]
    return head + (f" Highest: {top['group']} ({top['country']}) with {fmt(top['value'])} {unit}; "
                   f"lowest of the {len(rows)} shown: {low['group']} ({low['country']}) with {fmt(low['value'])} {unit}.")


def describe_regression(data):
    unit = UNIT_WORDS.get(data["target"], "")
    coefs = "; ".join(f"each extra unit of {f} changes {data['target']} by {fmt(c)} {unit}"
                      for f, c in data["coefficients"].items())
    return (f"R² on the test set is {data['r2_test']:.3f} (train {data['r2_train']:.3f}), RMSE {fmt(data['rmse_test'])} {unit}, "
            f"with {data['n_train']} training and {data['n_test']} test areas ({data['topic']}). {coefs[0].upper() + coefs[1:]}.")


def describe_kmeans(data):
    f0 = data["features"][0]
    cents = sorted(data["centroids"], key=lambda c: c[f0])
    sizes = ", ".join(f"cluster {c}: {n}" for c, n in data["cluster_sizes"].items())
    how = " (k chosen by the elbow)" if data["k_mode"] == "auto" else ""
    return (f"{data['k']} clusters found{how} for {data['topic']}: {sizes}. Cluster {cents[-1]['cluster']} has the highest "
            f"{f0} ({fmt(cents[-1][f0])}), cluster {cents[0]['cluster']} the lowest ({fmt(cents[0][f0])}).")


def describe(data, chart):
    if data.get("kind") == "linreg":
        return describe_regression(data)
    if data.get("kind") == "kmeans":
        return describe_kmeans(data)
    return describe_compare(data, chart)


async def record_one(session, spec):
    msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT + topic_line(spec.get("selected"))},
            {"role": "user", "content": spec["instruction"]}]
    say = lambda content: msgs.append({"role": "assistant", "content": content})

    async def act(name, arguments):
        say(call_text(name, arguments))
        full = tool_result_text(await session.call_tool(name, arguments), limit=None)
        msgs.append({"role": "tool", "content": model_view(full)})        # exactly what the agent sees later
        return json.loads(full)

    if spec["kind"] == "direct":
        say(SCHEMA_PARAGRAPHS[spec["column"]])
        return msgs
    if spec["kind"] == "list":
        data = await act(*spec["calls"][0])
        parts = [f"{t['topic']} with {t['rows']} rows (offsets {t['offsets'][0]}-{t['offsets'][1]}"
                 + (f", {t['duplicates_removed']} duplicate messages removed" if t["duplicates_removed"] else "") + ")"
                 for t in data["topics"]]
        say(f"There are {len(parts)} topics, read from {data['topics'][0]['source']}: " + " and ".join(parts) +
            ". Both have the same 15 columns.")
        return msgs
    name, args = spec["calls"][0]
    data = await act(name, args)
    if "error" in data:
        say("I could not run that: " + data["error"])
        return msgs
    if spec["kind"] == "recovery":
        bad = await act("plot_chart", {"dataset_id": data["dataset_id"], "chart_type": spec["bad_chart"]})
        reason = bad.get("error", "").split(": ", 1)[-1].split(". Allowed")[0]
        await act("plot_chart", {"dataset_id": data["dataset_id"], "chart_type": spec["chart"]})
        say(f"A {CHART_WORDS[spec['bad_chart']]} does not fit this result ({reason}), so I drew a "
            f"{CHART_WORDS[spec['chart']]} instead. " + describe(data, spec["chart"]))
        return msgs
    await act("plot_chart", {"dataset_id": data["dataset_id"], "chart_type": spec["chart"]})
    say(describe(data, spec["chart"]))
    if spec["kind"] == "followup":
        msgs.append({"role": "user", "content": spec["followup"]})
        if spec["followup_call"] is not None:                 # a new computation: other topic or other k
            data = await act(*spec["followup_call"])
            if "error" in data:
                say("I could not run that: " + data["error"])
                return msgs
        await act("plot_chart", {"dataset_id": data["dataset_id"], "chart_type": spec["followup_chart"]})
        say(describe(data, spec["followup_chart"]))
    return msgs


async def record_trajectories(specs):
    params = server_parameters(SERVER_SCRIPT, KNOWLEDGE_FILE, WORK_DIR / "recorded_charts")
    async with stdio_client(params, errlog=server_errlog()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_chat_tools((await session.list_tools()).tools)
            return tools, [await record_one(session, spec) for spec in specs]

if TRAIN_TOOL_USE:
    specs = make_task_specs(N_TRAJECTORIES, random.Random(SEED))
    t0 = time.time()
    CHAT_TOOLS, conversations = run_sync(record_trajectories(specs))
    shutil.rmtree(WORK_DIR / "recorded_charts", ignore_errors=True)   # charts drawn while recording are not needed
    print(f"Recorded {len(conversations)} conversations in {time.time() - t0:.0f}s:",
          dict(pd.Series([s["kind"] for s in specs]).value_counts()))
    charts_used = pd.Series([json.loads(m["content"][len("<tool_call>\n"):-len("\n</tool_call>")])["arguments"].get("chart_type")
                             for c in conversations for m in c
                             if m["role"] == "assistant" and m["content"].startswith("<tool_call>") and '"plot_chart"' in m["content"]])
    topics_used = pd.Series([json.loads(m["content"][len("<tool_call>\n"):-len("\n</tool_call>")])["arguments"].get("topic")
                             for c in conversations for m in c
                             if m["role"] == "assistant" and m["content"].startswith("<tool_call>") and '"topic"' in m["content"]])
    print("plot_chart chart types:", dict(charts_used.value_counts()))
    print("topics:", dict(topics_used.value_counts()))
    print("with a 'Selected topic' line:", sum(1 for s in specs if s.get("selected")))
    errors = [m["content"][:150] for c in conversations for m in c if m["role"] == "tool" and m["content"].startswith('{"error"')]
    print(f"tool errors in the recordings: {len(errors)} (recovery conversations have one each)")
    for kind in ["compare", "regression", "cluster", "followup", "recovery", "list", "direct"]:
        example = next(c for c, s in zip(conversations, specs) if s["kind"] == kind)
        print(f"\n--- example {kind} ---")
        for m in example[1:]:
            print(f"  [{m['role']}] {m['content'][:220]}")
