#!/usr/bin/env python3
"""census_chat.py - the census analytics chat: fine-tuned Qwen3-0.6B + census LoRA agent + one MCP server.

Started from the chat loop of champlain_agent.py (assignment 10). The host loads Qwen3-0.6B with the census
adapter once, opens ONE MCPConnection to census_mcp_server.py (which reads the Kafka topics census.canada
and census.usa), and keeps one conversation history. The host never touches Kafka or seaborn itself:
everything goes through the server's five tools.

Run:
  python census_chat.py --model-dir census_agent_ft/qwen3-census-agent-lora --server census_mcp_server.py --knowledge census_schema.md
  python census_chat.py ... --once -q "Cluster US counties into 4 groups by income and education, as a scatter plot"

Commands:
  /topic canada|usa|both|auto   fix or release the selected topic (default auto)
  /topics                       call list_topics directly and print rows and offsets per topic
  /charts                       list the charts made in this session
  /data                         print the first 10 rows of the last chart's CSV
  /trace on|off                 show or hide every tool call, its arguments and its JSON result
  /reset                        clear the conversation history (keeps the topic)
  /help                         this help
  /exit                         quit

Safety limits: at most 4 tool calls per message; a tool call that cannot be parsed is shown in the trace and
the model gets one more try, then the host answers "I could not complete that request".
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent

AGENT_SYSTEM_PROMPT = (     # fallback only: the prompt saved in training_info.json is used when present
    "You are a census analytics assistant for two Kafka topics: census.canada (Canadian census divisions) and "
    "census.usa (US counties), and you can use tools. To compare regions or countries (compare, average, top, "
    "which region), call query_census. To predict or explain one column from others (predict, explain, "
    "relationship, depends on, effect of), call run_linear_regression. To group similar areas (group, cluster, "
    "segment, similar, types of regions), call run_kmeans. Then call plot_chart with the dataset_id it returned "
    "and a chart_type from its allowed_charts; if plot_chart refuses a chart, choose one from allowed_charts. "
    "Use topic \"canada\" for Canada or provinces, \"usa\" for the US, states or counties, and \"both\" to "
    "compare the two countries. To list the topics, call list_topics. Answer questions about what a column "
    "means directly, without tools. When the tools are done, reply briefly with the key numbers."
)
MAX_TOOL_CALLS = 4
MAX_TOOL_RESULT_CHARS = 2000


# ============================================================================ topic
def topic_line(topic):
    """The one line the host adds to the system message when a topic is fixed with /topic."""
    if topic in (None, "auto"):
        return ""
    return f"\nSelected topic: {topic}. Use topic=\"{topic}\" unless the person names another country."


def system_message(base_prompt, topic):
    return {"role": "system", "content": base_prompt + topic_line(topic)}


# ============================================================================ model
def load_agent_model(model_dir, threads=None):
    """Load the census LoRA adapter on its base model (merged for fast CPU inference)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if threads:
        torch.set_num_threads(threads)
    model_dir = Path(model_dir)
    info_file = model_dir / "training_info.json"
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if (model_dir / "adapter_config.json").exists():
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(info.get("base_model", "Qwen/Qwen3-0.6B"), dtype=torch.float32)
        model = PeftModel.from_pretrained(base, model_dir).merge_and_unload()
        kind = "LoRA adapter on " + info.get("base_model", "Qwen/Qwen3-0.6B")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
        kind = "full model"
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, info, kind


def render_agent_prompt(tokenizer, messages, tools):
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def generate_text(model, tokenizer, prompt, max_new_tokens=320, temperature=0.0):
    import torch
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    vocab = tokenizer.get_vocab()
    end_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in vocab else []
    sampling = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True,
                                eos_token_id=end_ids + [tokenizer.eos_token_id],
                                pad_token_id=tokenizer.pad_token_id, **sampling)
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    for marker in ("<|im_end|>", tokenizer.eos_token or "<|endoftext|>"):
        text = text.split(marker)[0]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ============================================================================ tools <-> model
def _strip_titles(schema):
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def mcp_tools_to_chat_tools(mcp_tools):
    chat_tools = []
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
        chat_tools.append({"type": "function", "function": {
            "name": tool.name, "description": tool.description or "", "parameters": _strip_titles(schema)}})
    return chat_tools


def tool_result_text(result, limit=MAX_TOOL_RESULT_CHARS):
    is_error = getattr(result, "is_error", None)
    if is_error is None:
        is_error = getattr(result, "isError", False)
    text = "\n".join(getattr(c, "text", "") for c in result.content if getattr(c, "type", "") == "text")
    if is_error:
        text = json.dumps({"error": text})
    return text if limit is None else text[:limit]


def model_view(full_text):
    """What the model sees of a tool result: chart_path and data_path are hidden (the host prints them)."""
    try:
        data = json.loads(full_text)
    except json.JSONDecodeError:
        return full_text[:MAX_TOOL_RESULT_CHARS]
    if isinstance(data, dict) and "chart_path" in data:
        data = {"status": "chart saved", **{k: v for k, v in data.items() if k not in ("chart_path", "data_path")}}
        return json.dumps(data, ensure_ascii=False)[:MAX_TOOL_RESULT_CHARS]
    return full_text[:MAX_TOOL_RESULT_CHARS]


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_tool_calls(text, tool_names):
    """Return (calls, error). calls is a list of {"name", "arguments"}; error explains a malformed call."""
    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        stripped = text.strip()
        if stripped.startswith("{") and '"name"' in stripped:
            blocks = [stripped]
        else:
            return [], None
    calls = []
    for block in blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError as err:
            return [], f"The tool call is not valid JSON ({err.msg}). Write it exactly as " \
                       '<tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
        if not isinstance(data, dict):
            return [], "The tool call must be a JSON object with name and arguments."
        name, args = data.get("name"), data.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return [], "The arguments must be a JSON object."
        if name not in tool_names:
            return [], f"Unknown tool '{name}'. Available tools: {', '.join(tool_names)}."
        if not isinstance(args, dict):
            return [], "The arguments must be a JSON object."
        calls.append({"name": name, "arguments": args})
    return calls, None


# ============================================================================ agent loop
RETRY_PREFIX = "Your last tool call could not be used"
GIVE_UP = "I could not complete that request."


async def run_agent_turn(session, model, tokenizer, tools, messages, max_tool_calls=MAX_TOOL_CALLS,
                         max_new_tokens=320, temperature=0.0, trace=print):
    """think -> act -> observe for the last user message. `messages` is updated in place.

    Returns (answer, steps). Each tool step keeps the full result; the model sees only model_view(result).
    """
    tool_names = [t["function"]["name"] for t in tools]
    steps, retries, n_calls, seen = [], 0, 0, set()
    while True:
        t0 = time.time()
        reply = generate_text(model, tokenizer, render_agent_prompt(tokenizer, messages, tools),
                              max_new_tokens=max_new_tokens, temperature=temperature)
        calls, error = parse_tool_calls(reply, tool_names)
        if error:
            trace(f"  [model] tool call could not be parsed ({time.time() - t0:.0f}s): {error}\n          raw: {reply[:300]}")
            steps.append({"type": "malformed", "text": reply, "error": error})
            if retries >= 1:                                       # one more try only
                messages.append({"role": "assistant", "content": GIVE_UP})
                return GIVE_UP, steps
            retries += 1
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"{RETRY_PREFIX}: {error} Try again, or answer directly."})
            continue
        if not calls:
            reply = re.sub(r"</?tool_call>|</?tool_response>", "", reply).strip() or GIVE_UP
            messages.append({"role": "assistant", "content": reply})
            steps.append({"type": "answer", "text": reply})
            trace(f"  [model] final answer ({time.time() - t0:.0f}s)")
            return reply, steps
        if n_calls + len(calls) > max_tool_calls:                   # safety limit: 4 tool calls per message
            trace(f"  [host] limit of {max_tool_calls} tool calls per message reached")
            messages.append({"role": "assistant", "content": GIVE_UP})
            steps.append({"type": "limit"})
            return GIVE_UP, steps
        messages.append({"role": "assistant", "content": reply})
        for call in calls:
            n_calls += 1
            key = json.dumps(call, sort_keys=True)
            trace(f"  [tool call {n_calls}] {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})  "
                  f"({time.time() - t0:.0f}s)")
            if key in seen:
                full = json.dumps({"error": "You already made this exact call. Use its result or answer."})
            else:
                seen.add(key)
                full = tool_result_text(await session.call_tool(call["name"], call["arguments"]), limit=None)
            trace(f"  [result] {full[:1500]}{' ...' if len(full) > 1500 else ''}")
            steps.append({"type": "tool", "name": call["name"], "arguments": call["arguments"],
                          "result": model_view(full), "full_result": full})
            messages.append({"role": "tool", "content": model_view(full)})


def trim_history(messages, max_user_turns=3):
    """Keep the system message and the last `max_user_turns` requests (dropping failed tool-call attempts)."""
    system, rest = messages[:1], []
    for m in messages[1:]:
        if m["role"] == "user" and m["content"].startswith(RETRY_PREFIX):
            if rest and rest[-1]["role"] == "assistant":
                rest.pop()
            continue
        rest.append(m)
    starts = [i for i, m in enumerate(rest) if m["role"] == "user"]
    if len(starts) > max_user_turns:
        rest = rest[starts[-max_user_turns]:]
    return system + rest


# ============================================================================ printed results
class ResultBook:
    """Remembers the full result behind every dataset_id, so the host can print what each chart shows."""

    def __init__(self):
        self.results = {}
        self.charts = []                    # (chart_path, data_path, chart_type, dataset_id)

    def update(self, steps):
        reports = []
        for step in steps:
            if step["type"] != "tool":
                continue
            try:
                data = json.loads(step["full_result"])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("dataset_id") and "chart_path" not in data and "error" not in data:
                self.results[data["dataset_id"]] = data
            if isinstance(data, dict) and data.get("chart_path"):
                self.charts.append((data["chart_path"], data.get("data_path"), data.get("chart_type"),
                                    data.get("dataset_id")))
                reports.append(data)
        return reports


def source_line(source):
    items = source if isinstance(source, list) else [source]
    return "  Source: " + "; ".join(f"{s['topic']} offsets {s['offsets'][0]}-{s['offsets'][1]} ({s['source']})"
                                    for s in items if isinstance(s, dict))


def format_result_report(chart, result):
    """What the host prints after a chart: paths, the numbers of the result, and the source line."""
    lines = [f"  Chart ({chart.get('chart_type')}, {chart.get('n_points')} points): {chart['chart_path']}",
             f"  Data:  {chart.get('data_path')}"]
    if not result:
        return "\n".join(lines)
    kind = result.get("kind", "query")
    if kind == "linreg":
        lines.append(f"  Equation: {result['equation']}")
        lines.append(f"  R² train {result['r2_train']:.4f} | R² test {result['r2_test']:.4f} | "
                     f"RMSE test {result['rmse_test']:,} {result.get('target_unit', '')} | "
                     f"n_train {result['n_train']}, n_test {result['n_test']}, dropped {result.get('n_dropped_missing', 0)}")
    elif kind == "kmeans":
        lines.append(f"  KMeans: k={result['k']} ({result.get('k_mode')}), features {', '.join(result['features'])}, "
                     f"inertia {result['inertia']}")
        lines.append("  Cluster sizes: " + ", ".join(f"{c}: {n}" for c, n in result["cluster_sizes"].items()))
        feats = result["features"]
        widths = [max(12, len(f) + 2) for f in feats]
        lines.append("  Centroids (original units):")
        lines.append("    cluster " + "".join(f"{f:>{w}}" for f, w in zip(feats, widths)))
        for c in result["centroids"]:
            lines.append(f"    {c['cluster']:>7} " + "".join(f"{c[f]:>{w},.2f}" for f, w in zip(feats, widths)))
        if result.get("inertia_by_k"):
            lines.append("  Inertia by k: " + ", ".join(f"{k}: {v:,.1f}" for k, v in result["inertia_by_k"].items()))
    else:
        lines.append(f"  {result['agg']} of {result['metric']} ({result.get('unit', '')}) by {result['group_by']}:")
        for r in result["rows"]:
            lines.append(f"    {str(r['group']):<28} {r['country']:<8} {r['value']:>14,.2f}   (n={r['n']})")
    lines.append(source_line(result.get("source")))
    return "\n".join(lines)


def topics_used(steps, results=None):
    """Topics of the tool calls of one message; a follow-up that only calls plot_chart takes the topic of
    the earlier result it draws (looked up by dataset_id in results, the ResultBook)."""
    topics = []
    for s in steps:
        if s["type"] != "tool":
            continue
        args = s.get("arguments") or {}
        if s["name"] == "plot_chart":
            t = ((results or {}).get(args.get("dataset_id")) or {}).get("topic")
        else:
            t = args.get("topic")
        if t and str(t).lower() not in topics:
            topics.append(str(t).lower())
    return topics


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


# ============================================================================ MCP connection
_SERVER_LOG = None


def server_errlog():
    global _SERVER_LOG
    try:
        sys.stderr.fileno()
        return sys.stderr
    except (AttributeError, OSError, ValueError):
        if _SERVER_LOG is None:
            _SERVER_LOG = open(Path("mcp_server.log").resolve(), "a", encoding="utf-8")
        return _SERVER_LOG


def server_parameters(server_script, knowledge_file, charts_dir, bootstrap=None, offline_dir=None):
    from mcp import StdioServerParameters
    args = [str(server_script), "--knowledge", str(knowledge_file), "--charts-dir", str(charts_dir)]
    if bootstrap:
        args += ["--bootstrap-servers", bootstrap]
    if offline_dir:
        args += ["--offline-dir", str(offline_dir)]
    return StdioServerParameters(command=sys.executable, args=args,
                                 env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


class MCPConnection:
    """One MCP session for the whole chat."""

    def __init__(self, params):
        self.params, self.stack, self.session, self.mcp_tools = params, None, None, []

    async def connect(self):
        from contextlib import AsyncExitStack
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        self.stack = AsyncExitStack()
        read, write = await self.stack.enter_async_context(stdio_client(self.params, errlog=server_errlog()))
        self.session = await self.stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.mcp_tools = (await self.session.list_tools()).tools
        return self.session

    async def close(self):
        if self.stack is not None:
            try:
                await self.stack.aclose()
            except BaseException:
                pass
            self.stack = None


def _run_in_new_loop(coroutine):
    loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def run_sync(coroutine):
    """Run a coroutine from ordinary code, including inside Jupyter."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_in_new_loop, coroutine).result()


# ============================================================================ chat
HELP = __doc__.split("Commands:", 1)[1].split("Safety limits", 1)[0].rstrip()


async def print_topics(session):
    data = json.loads(tool_result_text(await session.call_tool("list_topics", {"refresh": False}), limit=None))
    if "error" in data:
        print("  " + data["error"])
        return
    print(f"  {'topic':<15}{'rows':>6}{'messages':>10}{'duplicates':>12}  offsets     source  loaded_at")
    for t in data["topics"]:
        print(f"  {t['topic']:<15}{t['rows']:>6}{t['messages_read']:>10}{t['duplicates_removed']:>12}  "
              f"{t['offsets'][0]}-{t['offsets'][1]:<8}  {t['source']:<6}  {t['loaded_at']}")


async def chat(args, model, tokenizer, base_prompt):
    state = {"trace": args.trace, "topic": args.topic}
    trace = lambda msg: print(msg, flush=True) if state["trace"] else None
    conn = MCPConnection(server_parameters(args.server, args.knowledge, args.charts_dir,
                                           args.bootstrap_servers, args.offline_dir))
    await conn.connect()
    tools = mcp_tools_to_chat_tools(conn.mcp_tools)
    print(f"Connected to census-analytics. Tools: {', '.join(t.name for t in conn.mcp_tools)}", flush=True)
    messages = [system_message(base_prompt, state["topic"])]
    book = ResultBook()
    pending = list(args.question or [])
    if not args.once:
        print("Census analytics chat ready. Type /help for commands, /exit to quit.", flush=True)
    try:
        while True:
            if pending:
                question = pending.pop(0)
                print(f"\nyou [{state['topic']}]: {question}", flush=True)
            elif args.once:
                break
            else:
                try:
                    question = input(f"\nyou [{state['topic']}]: ").lstrip("﻿").strip()   # a piped file may start with a BOM
                    if not sys.stdin.isatty():
                        print(question, flush=True)            # scripted input: echo it in the transcript
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
            if not question:
                continue
            cmd = question.lower().split()
            if cmd[0] in ("/exit", "/quit", "exit", "quit"):
                break
            if cmd[0] == "/help":
                print(HELP)
                continue
            if cmd[0] == "/topic":
                if len(cmd) == 2 and cmd[1] in ("canada", "usa", "both", "auto"):
                    state["topic"] = cmd[1]
                    print(f"Selected topic: {cmd[1]}" + ("" if cmd[1] != "auto" else " (the agent chooses from your message)"))
                else:
                    print("Usage: /topic canada|usa|both|auto")
                continue
            if cmd[0] == "/topics":
                await print_topics(conn.session)
                continue
            if cmd[0] == "/charts":
                print("\n".join(f"  [{i}] {c[2]:<10} {c[3]:<12} {c[0]}" for i, c in enumerate(book.charts, 1))
                      or "  No charts yet.")
                continue
            if cmd[0] == "/data":
                if not book.charts:
                    print("  No chart yet.")
                else:
                    import pandas as pd
                    path = book.charts[-1][1]
                    print(f"  {path}\n" + pd.read_csv(path).head(10).to_string(index=False))
                continue
            if cmd[0] == "/trace":
                state["trace"] = not (len(cmd) > 1 and cmd[1] == "off")
                print(f"Trace {'on' if state['trace'] else 'off'}.")
                continue
            if cmd[0] == "/reset":
                messages = [system_message(base_prompt, state["topic"])]
                print("Conversation cleared (topic kept: %s)." % state["topic"])
                continue
            if cmd[0].startswith("/"):
                print("Unknown command. Type /help.")
                continue

            messages[0] = system_message(base_prompt, state["topic"])      # the selected topic reaches the model here
            messages = trim_history(messages + [{"role": "user", "content": question}], args.history_turns)
            snapshot = list(messages)
            t0 = time.time()
            try:
                answer, steps = await run_agent_turn(conn.session, model, tokenizer, tools, messages,
                                                     max_new_tokens=args.max_new_tokens, trace=trace)
            except Exception as err:
                print(f"agent: Sorry, something went wrong: {err}")
                messages = snapshot[:-1]
                continue
            seconds = time.time() - t0
            used = topics_used(steps, book.results)
            shown = ", ".join(used) if used else (state["topic"] if state["topic"] != "auto" else "none (no tool)")
            print(f"[topic: {shown}]")
            print(f"agent: {answer}", flush=True)
            for chart in book.update(steps):
                print(format_result_report(chart, book.results.get(chart.get("dataset_id"))))
            trace(f"  ({seconds:.0f}s, {sum(s['type'] == 'tool' for s in steps)} tool calls, "
                  f"RAM {rss_mb():,.0f} MB)")
            if args.log:                                                   # one JSON line per message (Phase 7 scoring)
                with open(args.log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"question": question, "selected_topic": state["topic"], "topic_shown": shown,
                                         "answer": answer, "seconds": round(seconds, 1), "ram_mb": round(rss_mb()),
                                         "steps": steps}, ensure_ascii=False) + "\n")
    finally:
        await conn.close()
    if not args.once:
        print("Goodbye.")


def parse_args():
    p = argparse.ArgumentParser(description="Census analytics chat: Qwen3 + census LoRA + census-analytics MCP server.")
    p.add_argument("--model-dir", type=Path, default=HERE / "census_agent_ft" / "qwen3-census-agent-lora")
    p.add_argument("--server", type=Path, default=HERE / "census_mcp_server.py")
    p.add_argument("--knowledge", type=Path, default=HERE / "census_schema.md")
    p.add_argument("--charts-dir", type=Path, default=Path("charts"))
    p.add_argument("--bootstrap-servers", default=None, help="Kafka broker passed to the server (default localhost:9092)")
    p.add_argument("--offline-dir", default=None, help="tests only: the server reads these CSV files instead of Kafka")
    p.add_argument("--topic", default="auto", choices=["canada", "usa", "both", "auto"])
    p.add_argument("-q", "--question", action="append", help="a first message (repeatable)")
    p.add_argument("--once", action="store_true", help="answer the -q messages and exit")
    p.add_argument("--trace", action="store_true", help="start with /trace on")
    p.add_argument("--show-trace", dest="trace", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--history-turns", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--log", default=None, help="append one JSON line per message (question, tool calls, results, time)")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.server.exists():
        sys.exit(f"MCP server not found: {args.server}")
    if not (args.model_dir / "adapter_config.json").exists() and not (args.model_dir / "config.json").exists():
        sys.exit(f"No model found in {args.model_dir}. Train it with Census_MCP_Agent.ipynb first.")
    t0 = time.time()
    print(f"Loading {args.model_dir} on CPU ...", flush=True)
    model, tokenizer, info, kind = load_agent_model(args.model_dir, args.threads)
    print(f"Loaded {kind} in {time.time() - t0:.0f}s (RAM {rss_mb():,.0f} MB).", flush=True)
    try:
        asyncio.run(chat(args, model, tokenizer, info.get("agent_system_prompt", AGENT_SYSTEM_PROMPT)))
    except KeyboardInterrupt:
        print("\nGoodbye.")


if __name__ == "__main__":
    main()
