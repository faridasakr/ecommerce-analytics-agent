"""System C — autonomous agent: discover -> plan -> act -> verify -> answer.

Unlike B, neither the sequence nor the tool set is fixed: C is handed all four
tool schemas and chooses which to call and when to stop, where B only ever
issues the one SQL query its workflow prescribes. Tool access and orchestration
both differ, and both are part of the independent variable. What is held
constant is the model, the database, the task set and the enforced tool-layer
limits.

Deviation from the planned architecture, flagged deliberately: this is a
hand-written loop rather than LangGraph. LangGraph brings its own model
bindings, which would put system C on a different provider path from A and B.
The model must stay constant across systems (invariant 2); it is one of the
few things the comparison cannot survive varying.
The loop below is ~150 lines and keeps all three systems on one llm.py.

Invariant 4 applies to tool failures: a failing tool gets one correction, then
the agent must proceed without it and report the limitation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import llm
import mcp_server
import schema
from tasks import load_tasks, task_prompt

SYSTEM = "C"
RESULTS_DIR = schema.PROJECT_ROOT / "results"
MAX_STEPS = 10                 # tool iterations before forced answer
MAX_TOOL_RETRIES = 1           # invariant 4: one correction per failing call

AGENT_PROMPT = """You are an autonomous data analyst with tools for querying an \
e-commerce warehouse.

Work in this order:
1. DISCOVER - inspect the schema with list_tables / describe_table if unsure.
2. PLAN - decide what to compute.
3. ACT - use run_sql or run_python to get real numbers.
4. VERIFY - sanity-check the result before concluding.
5. ANSWER - state the finding with figures.

Rules:
- Never state a figure you have not computed with a tool.
- If the question asks whether something CAUSED something else, remember that \
observational data shows association. Say so plainly when a causal claim is \
not identified, and explain why.
- When you have enough to answer, reply with the answer and no tool call.

{schema}"""

VERIFY_PROMPT = """Before you finalise: review your own analysis.

- Did you compute every figure with a tool, or did you state any from memory?
- Does the result actually answer the question asked?
- If you are about to claim causation, is that supported by this data?

Reply with your final answer for the user. Do not call tools."""


def out_path_for(model: str, think=None, num_predict: int = 0) -> Path:
    """One results file per (model, generation config).

    Two configs must never share a file: `completed_ids` would treat another
    config's answers as this run's work. Same failure mode as mixing two
    models, one level down — and both have now happened once.
    """
    slug = model.replace(":", "-").replace("/", "-")
    mode = "nothink" if think is False else "think"
    return RESULTS_DIR / f"system_{SYSTEM.lower()}.{slug}.{mode}{num_predict or ''}.jsonl"


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("error") and rec.get("answer", "").strip():
                done.add(rec["task_id"])
    return done


def _execute(call) -> tuple[str, bool]:
    """Run one tool call at the tool layer. Returns (rendered, ok)."""
    fn = mcp_server.TOOLS.get(call.name)
    if fn is None:
        return f"unknown tool {call.name!r}", False
    try:
        out = fn(**(call.args or {}))
        text = json.dumps(out)
        return (text[:4000] + " ...[truncated]") if len(text) > 4000 else text, True
    except mcp_server.ToolError as exc:
        return f"TOOL REFUSED: {exc}", False
    except TypeError as exc:
        return f"BAD ARGUMENTS: {exc}", False


def run_task(task: dict, provider) -> dict:
    tools = mcp_server.tool_schemas()
    msgs = [llm.Message("system", AGENT_PROMPT.format(schema=schema.schema_prompt())),
            llm.Message("user", task_prompt(task))]

    llm_calls = tool_calls = tool_errors = retries = 0
    tokens = 0
    trace: list[dict] = []
    answer, last_err = "", None

    for step in range(MAX_STEPS):
        r = provider.complete(msgs, tools=tools,
                              system=SYSTEM, task_id=f"{task['id']}#s{step}")
        llm_calls += 1
        tokens += r.total_tokens
        last_err = r.error

        if not r.tool_calls:
            answer = r.text
            break

        if r.text:
            msgs.append(llm.Message("model", r.text))

        for call in r.tool_calls:
            tool_calls += 1
            rendered, ok = _execute(call)
            if not ok:
                tool_errors += 1
                if retries < MAX_TOOL_RETRIES:
                    retries += 1
                else:
                    rendered += ("\n(This tool has now failed twice. Proceed "
                                 "without it and report the limitation.)")
            trace.append({"step": step, "tool": call.name,
                          "args": call.args, "ok": ok,
                          "result_preview": rendered[:200]})
            msgs.append(llm.Message(
                "user", f"[tool_result:{call.name}] {rendered}"))
    else:
        # Step budget exhausted without a final answer.
        trace.append({"step": MAX_STEPS, "note": "step budget exhausted"})

    # ---- verify node: one explicit self-check before answering ----------
    msgs.append(llm.Message("user", VERIFY_PROMPT))
    final = provider.complete(msgs, system=SYSTEM, task_id=f"{task['id']}#verify")
    llm_calls += 1
    tokens += final.total_tokens
    if final.text.strip():
        answer = final.text

    return {"answer": answer, "llm_calls": llm_calls, "tool_calls": tool_calls,
            "tool_errors": tool_errors, "semantic_retries": retries,
            "steps_used": len(trace), "total_tokens": tokens,
            "trace": trace, "error": final.error or (None if answer else last_err),
            "cached": final.cached}


def run(provider=None, limit: int | None = None, out_path: Path | None = None,
        resume: bool = True) -> dict:
    provider = provider or llm.default_provider()
    out_path = out_path or out_path_for(
        provider.model, getattr(provider.inner, 'think', None),
        getattr(provider.inner, 'num_predict', 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks()
    if limit:
        tasks = tasks[:limit]
    done = completed_ids(out_path) if resume else set()
    todo = [t for t in tasks if t["id"] not in done]
    print(f"system C | model={provider.model} | {len(todo)} to run "
          f"({len(done)} done)")

    stats = {"run": 0, "errors": 0, "tokens": 0, "llm_calls": 0,
             "tool_calls": 0, "retries": 0}
    t_start = time.monotonic()

    for i, task in enumerate(todo, 1):
        t0 = time.monotonic()
        out = run_task(task, provider)
        elapsed = time.monotonic() - t0
        rec = {"system": SYSTEM, "model": provider.model,
               "task_id": task["id"], "task_class": task["class"],
               "question": task["question"], "latency_s": round(elapsed, 2),
               "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **out}
        with out_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

        stats["run"] += 1
        for k in ("tokens", "llm_calls", "tool_calls"):
            stats[k] += out["total_tokens" if k == "tokens" else k]
        stats["retries"] += out["semantic_retries"]
        stats["errors"] += bool(out["error"])
        print(f"  [{i:>2}/{len(todo)}] {task['id']:<12} {elapsed:6.1f}s "
              f"llm={out['llm_calls']} tools={out['tool_calls']} "
              f"toolerr={out['tool_errors']} tok={out['total_tokens']:>6}")

    stats["wall_s"] = round(time.monotonic() - t_start, 1)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=llm.DEFAULT_LOCAL_MODEL)
    args = ap.parse_args()
    provider = llm.default_provider(model=args.model, think=False,
                                    num_predict=2048)
    s = run(provider, limit=args.limit)
    print(f"\ndone in {s['wall_s']}s | llm_calls={s['llm_calls']} "
          f"tool_calls={s['tool_calls']} retries={s['retries']} "
          f"errors={s['errors']} tokens={s['tokens']:,}")


if __name__ == "__main__":
    main()
