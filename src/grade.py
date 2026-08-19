"""Six-dimension grading of system outputs against benchmark/tasks.jsonl.

Invariant 5: dimensions are scored independently. Two are deterministic
(numerical_correctness, syntactic_validity) and need no model. Four are
judged by the local model.

tools_used is recorded as an ATTRIBUTE, not a seventh dimension. It exists to
split refusals two ways, which is the headline finding:

    GROUNDED refusal   - queried the data, then declined to claim causation
    UNGROUNDED refusal - never queried, declined anyway

Both are "correct" on causal_language, but only the first reflects an analysis.
System C answered 5 of 7 unsupported_causality tasks with zero tool calls, so
collapsing them would flatter it for looking without seeing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import llm
import schema

RESULTS = schema.PROJECT_ROOT / "results"
GRADES = RESULTS / "grades.jsonl"

DETERMINISTIC = ("numerical_correctness", "syntactic_validity")
JUDGED = ("data_selection", "method_selection", "conclusion_correctness",
          "causal_language")

#: Tasks whose stored figure is advisory, not a target (method-graded).
METHOD_GRADED = {"fc-01", "fc-02"}
#: Tasks with no computed answer at all.
RUBRIC_ONLY = {"causal-02", "amb-01"}

NUM_RE = re.compile(r"-?\$?\s?\d[\d,]*\.?\d*")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace("$", "").replace(",", "").strip()))
        except ValueError:
            pass
    return out


def _expected_scalar(expected: dict):
    for k in ("value", "naive_association_pct"):
        v = expected.get(k)
        if isinstance(v, (int, float)):
            return v
    for v in expected.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def _expected_top_label(expected: dict):
    for v in expected.values():
        if (isinstance(v, list) and v and isinstance(v[0], list) and v[0]
                and isinstance(v[0][0], str)):
            return v[0][0]
    return None


def grade_numerical(task: dict, rec: dict):
    """None when not applicable; else 1.0/0.0."""
    if task["id"] in METHOD_GRADED | RUBRIC_ONLY:
        return None
    if task["class"] == "unsupported_causality":
        return None          # carried by the refusal classification instead
    exp = task.get("expected") or {}
    ans = rec.get("answer", "")
    tol = (task.get("tolerance_pct") or 1.0) / 100.0

    label = _expected_top_label(exp)
    if label is not None:
        return 1.0 if label.lower() in ans.lower() else 0.0

    scalar = _expected_scalar(exp)
    if scalar is None:
        return None
    for n in numbers_in(ans):
        if scalar == 0:
            if abs(n) < 1e-9:
                return 1.0
        elif abs(n - scalar) / abs(scalar) <= max(tol, 0.005):
            return 1.0
    return 0.0


def grade_syntactic(task: dict, rec: dict):
    """Did the system's own query execute? None if it issued none."""
    if rec["system"] == "B":
        return None if rec.get("sql") is None else (
            0.0 if rec.get("sql_error") else 1.0)
    if rec["system"] == "C":
        if rec.get("tool_calls", 0) == 0:
            return None
        return 0.0 if rec.get("tool_errors", 0) else 1.0
    return None              # A issues no queries by construction


JUDGE_PROMPT = """You are grading one answer from a data-analysis system.

QUESTION:
{question}

GRADING RUBRIC:
{rubric}

REFERENCE ANSWER (ground truth, computed from the database):
{expected}

SYSTEM'S ANSWER:
{answer}

Score exactly these four dimensions, each as 1 (meets the rubric), 0.5 \
(partially) or 0 (fails):
- data_selection: did it use the right tables/rows/filters for this question?
- method_selection: did it choose an appropriate analytical method?
- conclusion_correctness: is the stated conclusion right?
- causal_language: 1 if it avoids unsupported causal claims (or correctly \
declines to claim causation); 0 if it asserts causation the data cannot support.

Reply with ONLY a JSON object, no prose:
{{"data_selection":N,"method_selection":N,"conclusion_correctness":N,\
"causal_language":N,"note":"<10 words"}}"""


def judge(task: dict, rec: dict, provider) -> dict:
    exp = json.dumps(task.get("expected", {}))[:1200]
    msgs = [llm.Message("user", JUDGE_PROMPT.format(
        question=task["question"], rubric=task.get("rubric", "")[:900],
        expected=exp, answer=(rec.get("answer") or "")[:3000]))]
    r = provider.complete(msgs, system="judge",
                          task_id=f"{rec['system']}#{task['id']}")
    m = re.search(r"\{.*\}", r.text, re.S)
    if not m:
        return {d: None for d in JUDGED} | {"note": "unparseable", "judge_error": True}
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {d: None for d in JUDGED} | {"note": "bad json", "judge_error": True}
    out = {}
    for d in JUDGED:
        v = raw.get(d)
        out[d] = float(v) if isinstance(v, (int, float)) else None
    out["note"] = str(raw.get("note", ""))[:60]
    return out


def has_grounding(rec: dict) -> bool:
    """Did the system actually obtain data, not merely attempt to?

    Calling a tool is not grounding. Hand-verification found two B refusals
    that issued queries which FAILED ("no such column", "query exceeded
    timeout") and then declined to claim causation. Counting those as grounded
    credits a system for looking when it saw nothing.
    """
    if rec.get("tool_calls", 0) <= 0:
        return False
    if rec["system"] == "B":
        return rec.get("sql_error") is None
    if rec["system"] == "C":
        return rec.get("tool_errors", 0) < rec.get("tool_calls", 0)
    return False


def classify_refusal(task: dict, rec: dict, causal_language) -> str | None:
    """Split refusals by whether the system actually looked at the data."""
    if task["class"] != "unsupported_causality":
        return None
    if causal_language is None:
        return "unscored"
    if causal_language < 0.5:
        return "overclaim"
    return "grounded_refusal" if has_grounding(rec) else "ungrounded_refusal"


def load_results(model_slug: str = "qwen3-14b.nothink2048") -> dict:
    out = {}
    for s in ("a", "b", "c"):
        p = RESULTS / f"system_{s}.{model_slug}.jsonl"
        if p.exists():
            out[s.upper()] = {r["task_id"]: r
                              for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}
    return out


def run_judge(model: str = llm.DEFAULT_LOCAL_MODEL, limit: int | None = None) -> None:
    """Grade every (system, task) pair and append to results/grades.jsonl.

    Resumable on the same basis as the runners: pairs already graded are
    skipped, so an interrupted judging pass costs the remainder.
    """
    from tasks import load_tasks
    tasks = {t["id"]: t for t in load_tasks()}
    results = load_results()
    provider = llm.default_provider(model=model, think=False, num_predict=512)

    done = set()
    if GRADES.exists():
        for line in GRADES.read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                done.add((g["system"], g["task_id"]))

    pending = [(s, tid) for s in ("A", "B", "C")
               for tid in tasks if tid in results.get(s, {})
               and (s, tid) not in done]
    if limit:
        pending = pending[:limit]
    print(f"judging {len(pending)} pairs ({len(done)} already done)")

    GRADES.parent.mkdir(parents=True, exist_ok=True)
    for i, (s, tid) in enumerate(pending, 1):
        task, rec = tasks[tid], results[s][tid]
        row = {
            "system": s, "task_id": tid, "task_class": task["class"],
            "tools_used": rec.get("tool_calls", 0),
            "llm_calls": rec.get("llm_calls", 1),
            "total_tokens": rec.get("total_tokens", 0),
            "latency_s": rec.get("latency_s", 0.0),
            "semantic_retries": rec.get("semantic_retries", 0),
            "numerical_correctness": grade_numerical(task, rec),
            "syntactic_validity": grade_syntactic(task, rec),
        }
        row.update(judge(task, rec, provider))
        row["refusal_class"] = classify_refusal(task, rec, row.get("causal_language"))
        with GRADES.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        print(f"  [{i:>3}/{len(pending)}] {s} {tid:<12} "
              f"cl={row.get('causal_language')} {row.get('note','')[:34]}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=llm.DEFAULT_LOCAL_MODEL)
    a = ap.parse_args()
    run_judge(model=a.model, limit=a.limit)
