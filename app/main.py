"""Two tabs: the comparison table, and a trace browser. Nothing else."""

from __future__ import annotations

import csv
import json

import pandas as pd
import streamlit as st

import data_contract as dc

st.set_page_config(page_title="Agent vs Workflow Benchmark",
                   layout="wide", page_icon="📊")


@st.cache_data
def load(fingerprint: str):
    """Artefacts. The fingerprint argument is the cache key.

    st.cache_data keys on this function's source, not on the files it reads,
    so the fingerprint must be passed in or a redeploy serves stale data.
    """
    comparison = list(csv.DictReader(dc.COMPARISON_CSV.open()))
    grades = [json.loads(l) for l in
              dc.GRADES_JSONL.read_text().splitlines() if l.strip()]
    runs = {}
    for s in dc.SYSTEMS:
        runs[s] = {r["task_id"]: r for r in
                   (json.loads(l) for l in
                    dc.system_path(s).read_text().splitlines() if l.strip())}
    return comparison, grades, runs


try:
    dc.validate()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Artefacts are missing or incomplete: {exc}")
    st.stop()

comparison, grades, runs = load(dc.fingerprint())
grade_idx = {(g["system"], g["task_id"]): g for g in grades}

st.title("Does agentic complexity beat a fixed workflow?")
st.caption("38 tasks · qwen3:14b · same model, database and tasks for all three "
           "— tool access and orchestration differ by design")

tab_table, tab_trace = st.tabs(["Comparison", "Trace browser"])

# ----------------------------------------------------------- Comparison
with tab_table:
    st.subheader("Both B and C refuse 100% — in opposite ways")
    split = pd.DataFrame([{
        "System": r["system"],
        "Refusal rate (raw)": f"{float(r['refusal_rate_raw']):.0%}",
        "Grounded in a query": f"{float(r['refusal_grounded']):.1%}",
        "Ungrounded": f"{float(r['refusal_ungrounded']):.1%}",
        "Overclaim": f"{float(r['overclaim_rate']):.1%}",
    } for r in comparison])
    st.dataframe(split, hide_index=True, width='stretch')
    st.info(
        f"C spends "
        f"{int(comparison[2]['total_tokens']) / int(comparison[1]['total_tokens']):.1f}× "
        f"B's tokens and "
        f"{float(comparison[2]['p95_latency_s']) / float(comparison[1]['p95_latency_s']):.1f}× "
        f"its p95 latency to reach the same headline number mostly by not "
        f"looking at the data — and scores lower on conclusion correctness. "
        f"n={comparison[0]['nocause_n']} on these tasks, so the metric "
        f"resolves to ~14pp.")

    st.subheader("Six grading dimensions")
    dims = ["numerical_correctness", "syntactic_validity", "data_selection",
            "method_selection", "conclusion_correctness", "causal_language"]
    st.dataframe(pd.DataFrame([
        {"System": r["system"], **{d: (float(r[d]) if r[d] else None) for d in dims}}
        for r in comparison]), hide_index=True, width='stretch')

    st.subheader("Cost")
    st.dataframe(pd.DataFrame([{
        "System": r["system"],
        "Tool calls/task": float(r["tools_per_task"]),
        "Zero-tool tasks": int(r["zero_tool_tasks"]),
        "LLM calls/task": float(r["llm_calls_per_task"]),
        "Tokens/task": int(r["tokens_per_task"]),
        "Median latency (s)": float(r["median_latency_s"]),
        "p95 latency (s)": float(r["p95_latency_s"]),
    } for r in comparison]), hide_index=True, width='stretch')

    st.subheader("Accuracy by task class")
    classes = [k[4:] for k in comparison[0] if k.startswith("acc_")]
    st.dataframe(pd.DataFrame([
        {"Class": c, **{r["system"][0]: (float(r[f"acc_{c}"])
                                         if r[f"acc_{c}"] else None)
                        for r in comparison}}
        for c in classes]), hide_index=True, width='stretch')

# --------------------------------------------------------- Trace browser
with tab_trace:
    ids = sorted(runs["A"])
    labels = {t: f"{t} — {runs['A'][t]['task_class']}" for t in ids}
    picked = st.selectbox("Task", ids, format_func=lambda t: labels[t])

    st.markdown(f"**Question**  \n{runs['A'][picked]['question']}")
    st.divider()

    for s, col in zip(dc.SYSTEMS, st.columns(3)):
        rec = runs[s][picked]
        g = grade_idx.get((s, picked), {})
        with col:
            st.markdown(f"### System {s}")
            st.metric("Tool calls", rec.get("tool_calls", 0))
            bits = [f"{rec.get('latency_s', 0):.0f}s",
                    f"{rec.get('total_tokens', 0):,} tok"]
            if g.get("refusal_class"):
                bits.append(g["refusal_class"])
            st.caption(" · ".join(bits))
            st.caption(f"conclusion={g.get('conclusion_correctness')} · "
                       f"causal={g.get('causal_language')}")

            if rec.get("sql"):
                with st.expander("SQL issued"):
                    st.code(rec["sql"], language="sql")
                    if rec.get("sql_error"):
                        st.error(rec["sql_error"])
            if rec.get("trace"):
                with st.expander(f"Tool trace ({len(rec['trace'])} steps)"):
                    for step in rec["trace"]:
                        if "tool" not in step:
                            st.caption(step.get("note", ""))
                            continue
                        st.markdown(f"**{step['tool']}** "
                                    f"{'✅' if step.get('ok') else '❌'}")
                        st.code(json.dumps(step.get("args", {}))[:600])
                        st.caption(str(step.get("result_preview", ""))[:300])
            st.markdown(rec.get("answer") or "_no answer_")
