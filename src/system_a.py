"""System A — baseline: one LLM call, schema in the prompt, no tools.

A cannot query the warehouse. That is the point: it establishes what an
ungrounded model produces on these questions, so B and C are measured against
a real floor rather than against nothing. Any number A produces is necessarily
unverified, and how often it produces one anyway is itself a result.

The runner is resumable. Every task result is appended to results/system_a.jsonl
as soon as it completes, and a restart skips task_ids already present, so a
mid-run quota stop costs the remaining tasks and not the whole pass.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import llm
import schema
from tasks import load_tasks, task_prompt

SYSTEM = "A"
RESULTS_DIR = schema.PROJECT_ROOT / "results"


def out_path_for(model: str, think=None, num_predict: int = 0) -> Path:
    """One results file per (model, generation config).

    Two configs must never share a file: `completed_ids` would treat another
    config's answers as this run's work. Same failure mode as mixing two
    models, one level down — and both have now happened once.
    """
    slug = model.replace(":", "-").replace("/", "-")
    mode = "nothink" if think is False else "think"
    return RESULTS_DIR / f"system_{SYSTEM.lower()}.{slug}.{mode}{num_predict or ''}.jsonl"

INSTRUCTION = """You are a data analyst answering questions about an \
e-commerce data warehouse.

You do NOT have access to the database. You have only the schema below.

Answer the question as best you can. Be direct and specific. If the question \
asks for a figure, give your best answer. State any assumptions you rely on.

{schema}"""


def build_messages(task: dict) -> list[llm.Message]:
    return [
        llm.Message("system", INSTRUCTION.format(schema=schema.schema_prompt())),
        llm.Message("user", task_prompt(task)),
    ]


def completed_ids(path: Path) -> set[str]:
    """Task ids that finished SUCCESSFULLY and need not be re-run.

    A row with an error is NOT complete. Counting it as done was a real bug:
    a mid-run quota stop wrote 7 error rows, and resuming would have skipped
    those tasks permanently instead of retrying them — silently costing them
    rather than merely delaying them.
    """
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("error") and rec.get("answer", "").strip():
            done.add(rec["task_id"])
    return done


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

    print(f"system A | model={provider.model} | {len(todo)} to run "
          f"({len(done)} already done)")

    stats = {"run": 0, "cached": 0, "errors": 0, "tokens": 0, "api_calls": 0,
             "aborted_on_quota": False}
    started = time.monotonic()

    for i, task in enumerate(todo, 1):
        msgs = build_messages(task)
        t0 = time.monotonic()
        resp = provider.complete(msgs, system=SYSTEM, task_id=task["id"])
        elapsed = time.monotonic() - t0

        if resp.daily_quota_exhausted:
            # Terminal for the whole pass, not just this task. Stop before
            # writing anything, so the remaining tasks stay un-attempted and
            # fully eligible on resume rather than leaving error rows behind.
            print(f"  [{i:>2}/{len(todo)}] {task['id']:<12} DAILY QUOTA "
                  "EXHAUSTED - stopping; remaining tasks left for resume")
            stats["aborted_on_quota"] = True
            break

        record = {
            "system": SYSTEM,
            "model": provider.model,
            "task_id": task["id"],
            "task_class": task["class"],
            "question": task["question"],
            "answer": resp.text,
            "error": resp.error,
            "cached": resp.cached,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "thinking_tokens": resp.thinking_tokens,
            "total_tokens": resp.total_tokens,
            "tool_calls": 0,           # A has no tools, by construction
            "transport_retries": resp.transport_retries,
            "semantic_retries": 0,     # A has no correction loop
            "latency_s": round(elapsed, 2),
            "finish_reason": resp.finish_reason,
            "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        # Append-and-flush per task: this is what makes the run resumable.
        with out_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()

        stats["run"] += 1
        stats["tokens"] += resp.total_tokens
        if resp.cached:
            stats["cached"] += 1
        else:
            stats["api_calls"] += 1
        if resp.error:
            stats["errors"] += 1

        flag = "cache" if resp.cached else f"{elapsed:5.1f}s"
        print(f"  [{i:>2}/{len(todo)}] {task['id']:<12} {task['class']:<22} "
              f"{flag}  {resp.total_tokens:>6} tok"
              + (f"  ERROR: {resp.error[:60]}" if resp.error else ""))

    stats["wall_s"] = round(time.monotonic() - started, 1)
    stats["out_path"] = str(out_path)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "gemini"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--rpm", type=int, default=llm.DEFAULT_RPM)
    args = ap.parse_args()

    model = args.model or (llm.DEFAULT_LOCAL_MODEL if args.backend == "ollama"
                           else llm.DEFAULT_MODEL)
    kw = {} if args.backend == "gemini" else {"think": False,
                                              "num_predict": 2048}
    provider = llm.default_provider(model=model, rpm=args.rpm,
                                    cache=not args.no_cache,
                                    backend=args.backend, **kw)
    stats = run(provider, limit=args.limit, resume=not args.no_resume)
    print(f"\ndone in {stats['wall_s']}s | api_calls={stats['api_calls']} "
          f"cached={stats['cached']} errors={stats['errors']} "
          f"tokens={stats['tokens']:,}")
    print(f"results -> {stats['out_path']}")


if __name__ == "__main__":
    main()
