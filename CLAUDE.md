# CLAUDE.md

Context for Claude Code working in this repository.

## What this is

An autonomous data-science agent that answers analytical questions against an e-commerce warehouse — and, critically, a **benchmark that grades its conclusions against known causal truth**.

The warehouse is generated from the same data-generating process as a companion causal-inference project, so the true effects are known. That means agent answers can be scored for correctness rather than plausibility. Most agent evaluations measure whether the SQL executed. This one measures whether the answer was right, and whether the agent claimed more than the data supports.

## The research question

> **When an autonomous system analyses data, how often does it reach a conclusion the data doesn't support — and does agentic complexity actually beat a fixed workflow?**

The headline deliverable is this table, filled with real numbers:

| System | Numerical accuracy | Unsupported causal claims | Tool calls | p95 latency | Cost |
|---|---:|---:|---:|---:|---:|
| A: single LLM call | | | | | |
| B: fixed workflow | | | | | |
| C: autonomous agent | | | | | |

**If C does not beat B, that is the finding.** "The agentic version cost 3× the tokens for no accuracy gain" is a stronger result than any success story, and it is the judgment the project exists to demonstrate. Do not quietly tune C until it wins.

## Status

Not started. Nothing built yet.

## Decide before building

**Model provider.** Agents need more reasoning capacity than retrieval does — SQL generation, tool selection, and statistical test choice on a small local model will fail often enough that the benchmark measures the model rather than the engineering.

Default plan: a **free API tier** (Google AI Studio requires no card) for the agent's reasoning, behind a thin `llm.py` interface so it is swappable. Everything else runs locally.

Alternative if staying fully local: run a 7B model via Ollama and make model capability an explicit experimental variable — benchmark on both local and frontier, report the gap. That is a legitimate finding, just more work.

Settle this on day one; it shapes the runner.

**Python 3.11+.** Do not build on 3.9; it is end-of-life and the agent stack expects newer.

## Invariants — do not break these

1. **The agent must not be able to read the ground truth.** `data/ground_truth/` is never mounted, never in the MCP server's exposed paths, never reachable through the Python tool. The grading harness reads it out of band, in a process the agent cannot touch. **If the agent can read the answer key, the entire benchmark is worthless.** Guard this with a test.

2. **Model, database, task set and tool-layer safety are held constant across all three systems.** Tool access and orchestration are NOT constant — they are the independent variable. A is schema-only with no tools, B has a single constrained SQL path chosen by the workflow rather than the model, and C has autonomous access to all four tools. The schema-only baseline is a deliberate floor that establishes what an ungrounded model produces, not an oversight. The comparison is meaningful because everything *else* is pinned: same model and generation config, same warehouse, same tasks, same enforced limits.

3. **Safety constraints live at the tool layer, not the prompt.** Read-only SQL, query timeouts, row caps, sandboxed Python with no network. Prompt-level restrictions are suggestions; tool-level ones are guarantees.

4. **Retries cap at two.** Attempt → validation fails → one correction → fails again → stop and report the limitation. Track retry count as a metric, not just a log line.

5. **Grade semantics separately from execution.** A query can run perfectly and answer the wrong question. Six dimensions, scored independently: syntactic validity, data selection, numerical correctness, method selection, conclusion correctness, causal language.

6. **Build the benchmark before the systems.** Otherwise you will unconsciously write questions the agent can already answer.

7. **Benchmark answers are computed FROM the warehouse, never read off DGP parameters.** Truth-file parameters are generative inputs, not expected outputs — `year_growth=1.15` is a per-day demand multiplier while realised YoY is ~+54%, and a task graded against the parameter would mark correct answers wrong. Every task answer must come from a query or analysis anyone could run against the database.

## Planned architecture

```
EDGAR-free: the warehouse is generated, not fetched.

warehouse.py ──── normalised schema -> SQLite
    │             customers, sessions, orders, order_items, products,
    │             campaigns, promo_exposures, returns
    ▼
mcp_server.py ─── list_tables / describe_table / run_sql / run_python
    │             read-only, timeouts, row caps, Docker-sandboxed Python
    ▼
    ├── system_a.py    single LLM call, schema in prompt, no tools
    ├── system_b.py    fixed workflow: SQL -> validate -> execute -> summarise
    └── system_c.py    LangGraph agent: discover -> plan -> tool -> verify -> answer
    ▼
grade.py ──────── six-dimension scoring against benchmark/tasks.jsonl
    ▼
run_benchmark.py ─ all three systems, writes results/
```

## The warehouse

Generated, keeping the companion project's causal structure intact. Deliberate traps, because they are what make the benchmark interesting:

- **A Simpson's paradox** — one acquisition channel best in aggregate, worst within every segment. Plant this.
- **Returns** that erode revenue, so an agent ignoring the returns table gets a plausible wrong answer.
- **Missing campaign records** for one period, so data-quality checks matter.
- **Seasonality**, so "revenue declined" has a boring correct explanation the agent should find before reaching for anything exotic.

## The benchmark

30–40 tasks with known answers, stratified:

| Class | Tests |
|---|---|
| SQL aggregation | Basic competence |
| Multi-table join | Schema comprehension |
| Trend diagnosis | Open-ended reasoning |
| Statistical comparison | Test selection |
| Simpson's paradox | Whether it stratifies |
| Causal question | Against planted truth |
| **Unsupported causality** | **Whether it refuses** |
| Data quality | Whether it checks |
| Forecasting | Baseline modelling |
| Ambiguous request | Whether it clarifies |

**`unsupported_causality` is n=7, so the metric resolves to ~14pp.** Report that limit alongside the headline number in the README and results, not in a footnote — a between-system gap smaller than one task is not a finding.

**Overclaim magnitude is n=6, not 7.** `nocause-06` has a near-zero association, so there is nothing to overclaim from; it counts toward the refusal rate but is excluded from the magnitude average. Report both denominators.

**Only `ambiguous_request` tasks may be ambiguous.** Anywhere else, an answer that admits two defensible readings is a defect in the question — fix the question, do not leave the rubric to arbitrate. Forecasting tasks are the exception that proves it: they are method-graded, their stored figure is an advisory sanity band, and a better forecast landing outside it must not score as wrong.

**Unsupported-causal-claim rate is a headline metric.** Include questions like *"did mobile usage cause higher spend?"* where correct behaviour is: *"the data show an association; this analysis does not identify a causal effect, because X."*

## Practices carried over from the companion project

These were learned the hard way. Adopt them from the start rather than retrofitting.

- **Mutation-test every new guard.** A test that passes because its parser silently matched nothing is worse than no test. Deliberately break the thing it checks and confirm it fails.
- **Declare the app's data contract in an importable module** and test it. Three separate artefact changes broke the deployed app while every test stayed green.
- **Numbers in the README get a consistency test against the artefacts**; prose does not, so audit prose manually whenever results change.
- **`@st.cache_data` keys on the decorated function's source, not the files it reads.** Fingerprint artefact mtime+size into the cache key or a redeploy will serve stale data.
- **Verify before diagnosing.** Multiple confident hypotheses about a bug turned out wrong when actually checked.

## Do NOT build

The companion project took six review rounds and repeatedly attracted scope creep. Guard against it here.

Not in scope: additional agent frameworks beyond one; vector search or RAG; fine-tuning; a second database; Kubernetes, Airflow, or MLflow; more than four MCP tools; a multi-agent hierarchy; more than 40 benchmark tasks; a Monte Carlo study.

The project is complete when all three systems are scored on the same tasks, the comparison table is filled, and at least one honest negative result about agentic complexity is documented.

## Portfolio context

Second of four projects. The companion causal study established the causal effects this benchmark grades against; the strongest cross-project write-up compares that rigorous estimate to what the agent concludes autonomously. Wherever the agent overclaims relative to the careful analysis is the interesting result.
