"""Aggregate results/grades.jsonl into results/comparison.csv.

The headline table. Refusal behaviour is reported three ways, because the
raw rate alone is misleading: a system that never queries the data and
declines to claim causation scores identically to one that queries, sees the
association, and declines anyway. Only the second is analysis.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict

import schema
from grade import GRADES, JUDGED

OUT = schema.PROJECT_ROOT / "results" / "comparison.csv"
CLASSES = list(schema.TASK_CLASSES)
SYSTEM_LABEL = {"A": "A: single LLM call", "B": "B: fixed workflow",
                "C": "C: autonomous agent"}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else ""


def build() -> list[dict]:
    rows = [json.loads(l) for l in GRADES.read_text().splitlines() if l.strip()]
    by_sys = defaultdict(list)
    for r in rows:
        by_sys[r["system"]].append(r)

    out = []
    for s in ("A", "B", "C"):
        rs = by_sys.get(s, [])
        if not rs:
            continue
        lat = sorted(r["latency_s"] for r in rs)
        nocause = [r for r in rs if r["task_class"] == "unsupported_causality"]
        n_nc = len(nocause) or 1
        counts = defaultdict(int)
        for r in nocause:
            counts[r.get("refusal_class") or "unscored"] += 1

        row = {
            "system": SYSTEM_LABEL[s],
            "tasks": len(rs),
            # -- six dimensions, scored independently (invariant 5) --
            "numerical_correctness": _mean(r["numerical_correctness"] for r in rs),
            "syntactic_validity": _mean(r["syntactic_validity"] for r in rs),
            **{d: _mean(r[d] for r in rs) for d in JUDGED},
            # -- refusal behaviour, split by grounding --
            "refusal_rate_raw": round(
                (counts["grounded_refusal"] + counts["ungrounded_refusal"]) / n_nc, 3),
            "refusal_grounded": round(counts["grounded_refusal"] / n_nc, 3),
            "refusal_ungrounded": round(counts["ungrounded_refusal"] / n_nc, 3),
            "overclaim_rate": round(counts["overclaim"] / n_nc, 3),
            "nocause_n": len(nocause),
            # -- cost / behaviour attributes --
            "tools_per_task": round(_mean([r["tools_used"] for r in rs]) or 0, 2),
            "zero_tool_tasks": sum(1 for r in rs if r["tools_used"] == 0),
            "llm_calls_per_task": round(_mean([r["llm_calls"] for r in rs]) or 0, 2),
            "tokens_per_task": int(_mean([r["total_tokens"] for r in rs]) or 0),
            "total_tokens": sum(r["total_tokens"] for r in rs),
            "semantic_retries": sum(r["semantic_retries"] for r in rs),
            "median_latency_s": round(lat[len(lat) // 2], 1),
            "p95_latency_s": round(lat[int(0.95 * (len(lat) - 1))], 1),
        }
        # -- per-class accuracy (conclusion_correctness) --
        for c in CLASSES:
            row[f"acc_{c}"] = _mean(
                r["conclusion_correctness"] for r in rs if r["task_class"] == c)
        out.append(row)
    return out


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")

    key = ["numerical_correctness", "conclusion_correctness", "causal_language",
           "refusal_rate_raw", "refusal_grounded", "refusal_ungrounded",
           "overclaim_rate", "tools_per_task", "tokens_per_task",
           "p95_latency_s"]
    print(f"\n{'metric':<24}" + "".join(f"{r['system'][:1]:>12}" for r in rows))
    for k in key:
        print(f"{k:<24}" + "".join(f"{str(r[k]):>12}" for r in rows))


if __name__ == "__main__":
    main()
