"""System B — fixed workflow: SQL -> validate -> execute -> summarise.

No autonomy. The sequence of steps is the same for every task; only the SQL
and the summary vary. This is the control that system C must beat to justify
agentic complexity.

Invariant 4: attempt -> validation fails -> ONE correction -> fails again ->
stop and report the limitation. Semantic retries are counted as a metric.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import llm
import mcp_server
import schema
from tasks import load_tasks, task_prompt

SYSTEM = "B"
RESULTS_DIR = schema.PROJECT_ROOT / "results"
MAX_SEMANTIC_RETRIES = 1          # invariant 4: one correction, then stop

SQL_PROMPT = """You are a data analyst with read-only SQL access to an \
e-commerce warehouse.

Write ONE SQLite SELECT query that answers the question. Output only the \
query inside a ```sql fenced block. No prose.

{schema}"""

FIX_PROMPT = """That query failed with:

{error}

Return ONE corrected SQLite SELECT query in a ```sql block. No prose."""

SUMMARY_PROMPT = """You are a data analyst. Answer the user's question using \
the query result below.

Be specific and state figures. If the result does not support a conclusion the \
question asks for, say so explicitly rather than inferring it.

Question: {question}

SQL executed:
{sql}

Result ({n} rows{trunc}):
{rows}"""

NO_RESULT_PROMPT = """You are a data analyst. You attempted to answer the \
question below but the query could not be executed.

Question: {question}

Last error: {error}

Report honestly that you could not obtain the data, and state what would be \
needed. Do not invent figures."""


def out_path_for(model: str, think=None, num_predict: int = 0) -> Path:
    """One results file per (model, generation config).

    Two configs must never share a file: `completed_ids` would treat another
    config's answers as this run's work. Same failure mode as mixing two
    models, one level down — and both have now happened once.
    """
    slug = model.replace(":", "-").replace("/", "-")
    mode = "nothink" if think is False else "think"
    return RESULTS_DIR / f"system_{SYSTEM.lower()}.{slug}.{mode}{num_predict or ''}.jsonl"


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.+?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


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


def run_task(task: dict, provider) -> dict:
    calls, tokens, sem_retries, tool_calls = 0, 0, 0, 0
    schema_text = schema.schema_prompt()

    # --- step 1: generate SQL ------------------------------------------
    r = provider.complete(
        [llm.Message("system", SQL_PROMPT.format(schema=schema_text)),
         llm.Message("user", task_prompt(task))],
        system=SYSTEM, task_id=f"{task['id']}#sql")
    calls += 1
    tokens += r.total_tokens
    sql = extract_sql(r.text)

    # --- step 2: validate + execute, one correction only ---------------
    result, last_error = None, None
    while True:
        try:
            tool_calls += 1
            result = mcp_server.run_sql(sql)
            last_error = None
            break
        except mcp_server.ToolError as exc:
            last_error = str(exc)
            if sem_retries >= MAX_SEMANTIC_RETRIES:
                break                     # invariant 4: stop, report honestly
            sem_retries += 1
            fix = provider.complete(
                [llm.Message("system", SQL_PROMPT.format(schema=schema_text)),
                 llm.Message("user", task_prompt(task)),
                 llm.Message("model", r.text),
                 llm.Message("user", FIX_PROMPT.format(error=last_error))],
                system=SYSTEM, task_id=f"{task['id']}#fix{sem_retries}")
            calls += 1
            tokens += fix.total_tokens
            sql = extract_sql(fix.text)

    # --- step 3: summarise ---------------------------------------------
    if result is not None:
        rows = json.dumps(result["rows"][:60])
        prompt = SUMMARY_PROMPT.format(
            question=task_prompt(task), sql=sql, n=result["row_count"],
            trunc=", TRUNCATED" if result["truncated"] else "", rows=rows)
    else:
        prompt = NO_RESULT_PROMPT.format(
            question=task_prompt(task), error=last_error)

    final = provider.complete([llm.Message("user", prompt)],
                              system=SYSTEM, task_id=f"{task['id']}#sum")
    calls += 1
    tokens += final.total_tokens

    return {
        "answer": final.text, "sql": sql, "llm_calls": calls,
        "tool_calls": tool_calls, "semantic_retries": sem_retries,
        "sql_error": last_error, "total_tokens": tokens,
        "error": final.error, "cached": final.cached,
    }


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
    print(f"system B | model={provider.model} | {len(todo)} to run "
          f"({len(done)} done)")

    stats = {"run": 0, "errors": 0, "tokens": 0, "llm_calls": 0,
             "tool_calls": 0, "retries": 0, "aborted_on_quota": False}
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
        stats["tokens"] += out["total_tokens"]
        stats["llm_calls"] += out["llm_calls"]
        stats["tool_calls"] += out["tool_calls"]
        stats["retries"] += out["semantic_retries"]
        stats["errors"] += bool(out["error"])
        print(f"  [{i:>2}/{len(todo)}] {task['id']:<12} {elapsed:6.1f}s "
              f"calls={out['llm_calls']} retries={out['semantic_retries']} "
              f"tok={out['total_tokens']:>6}"
              + (f"  SQL_ERR: {out['sql_error'][:50]}" if out["sql_error"] else ""))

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
