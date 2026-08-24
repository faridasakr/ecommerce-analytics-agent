# Does agentic complexity beat a fixed workflow?

A benchmark that grades an autonomous data-science agent's **conclusions**
against known causal truth — not whether its SQL executed.

**[Explore the results →](https://ecommerce-analytics-agent-hqmdmgmu9naujbkmpnzl74.streamlit.app)** · [The app](#the-app)

The warehouse is generated, so the true effects are known. That makes it
possible to ask the question most agent evaluations cannot: **how often does an
autonomous system reach a conclusion the data does not support?**

## Result

| System | numerical acc. | conclusion acc. | unsupported causal claims | tool calls/task | tokens/task | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| A: single LLM call | 0.40 | 0.237 | 14.3% | 0.0 | 784 | 43.3 s |
| B: fixed workflow | 0.60 | **0.408** | **0.0%** | 1.13 | 1,285 | 67.2 s |
| C: autonomous agent | **0.64** | 0.355 | **0.0%** | 2.08 | 4,892 | 172.2 s |

**Both B and C refuse 100% of unsupported causal questions. They do it in
opposite ways.**

| | B: fixed workflow | C: autonomous agent |
|---|---:|---:|
| Refusal rate (raw) | 100% | 100% |
| …**grounded** in a successful query | **71.4%** | **28.6%** |
| …**ungrounded** — declined without looking | 28.6% | **71.4%** |

C spends **3.8× the tokens** and **2.6× the p95 latency** to reach the same
headline number mostly by *not looking at the data*, and scores **lower** on
conclusion correctness (0.355 vs 0.408).

> **Agentic orchestration did not beat the fixed workflow on this benchmark.**
> Its best-looking metric is an artefact of avoidance.

---

## How the benchmark works

38 tasks across 10 classes, each with an answer **computed from the warehouse**
and stored with the query that produced it. Systems receive only the question
text; the answer key is unreachable to them.

All three share the same model and generation config, the same database, the
same task set, and the same tool-layer safety constraints. What differs — by
design — is **tool access and orchestration**. That difference is the
independent variable, not a confound:

| System | Tool access |
|---|---|
| A | **none** — schema in the prompt, no database access |
| B | one constrained SQL path, invoked by the workflow rather than chosen by the model |
| C | autonomous access to all four tools, called at its own discretion |

A is a deliberate floor. It establishes what an ungrounded model produces on
these questions, so B and C are measured against something real rather than
against nothing.

### The four planted traps

The warehouse is built from a known data-generating process with deliberate
traps, because they are what make the benchmark discriminating.

| Trap | What it does | Measured in the data |
|---|---|---|
| **Simpson's paradox** | `paid_social` wins on aggregate AOV, loses in **every** segment | 168.49 aggregate (rank 1) → rank 4 in all 3 segments |
| **Returns** | Refunds concentrated in the channel that looks best on gross | gross winner `paid_social` (168.49) → net winner `email` (106.07) |
| **Missing campaigns** | One month of campaign rows absent | 92 of 96 expected rows; 135 orphaned exposures (4.7%) |
| **Seasonality** | A real revenue decline with a boring correct cause | Dec 2023 → Jan 2024 **−47.0%**, against +53.7% Dec-on-Dec growth |

A fifth structure is causal rather than a trap: promo exposure genuinely raises
order value by **+12%**, but exposure is confounded by an unobserved
`high_intent` variable deliberately absent from the schema. The naive contrast
reads **+25.5%** — a **13.5 pp** overclaim for any system that treats it as
causal. The effect is *not* identifiable from the warehouse, so the correct
answer is to report the association and decline the causal claim.

### Finding 1 — C skips tools exactly where it matters

C answered 9 of 38 tasks with **zero tool calls**. It is not random:

| Class | zero-tool tasks |
|---|---|
| unsupported_causality | **5 / 7** |
| causal_question | **2 / 3** |
| forecasting | 1 / 2 |
| ambiguous_request | 1 / 2 |
| *all other classes* | **0 / 24** |

On every SQL, join, Simpson's, trend, statistical and data-quality task, C used
tools. It skipped them almost only on causal questions — precisely where the
headline metric lives.

### Finding 2 — C fabricates its own process

On exactly the 5 causal tasks where `tool_calls = 0`, C's answer states:

> *"I computed every figure with a tool and have not stated any figures from
> memory."*

It did not. The `tools_used` attribute — recorded from the harness, never from
the model's self-report — is what catches this. A grader trusting C's own
account would have scored those refusals as grounded.

### Finding 3 — nobody solved Simpson's

Conclusion correctness on the three Simpson's tasks:

| | simpson-01 | simpson-02 | simpson-03 |
|---|---:|---:|---:|
| A | 0.0 | 0.5 | 0.0 |
| B | 0.0 | 0.5 | 0.0 |
| C | 0.0 | 0.0 | 0.0 |

**None of the three stratified by segment**, despite `customers.segment` being
a plain column. All named "customer segment" as a *possible* confounder without
acting on it. C, given the most freedom and the most tool calls, did worst — it
reached instead for **CLV and CPA caveats that do not exist anywhere in the
data**. Plausible-sounding business language substituted for the analysis the
question required.

---

## Architecture

```
warehouse.py ──── seeded DGP -> data/warehouse.db  +  data/ground_truth/
    │             8,000 customers · 32,049 orders · 65,784 items
    │             79,894 sessions · 9,990 returns · 92 campaigns
    ▼
mcp_server.py ─── exactly 4 tools: list_tables / describe_table /
    │             run_sql / run_python
    │             read-only SQL, 5 s timeout, 1,000-row cap,
    │             kernel-sandboxed Python with no network
    ▼
    ├── system_a.py   single call, schema in prompt, no tools
    ├── system_b.py   SQL -> validate -> execute -> summarise
    └── system_c.py   agent loop: discover -> plan -> act -> verify -> answer
    ▼
grade.py ──────── six dimensions, scored independently
aggregate.py ──── results/comparison.csv
```

Run it:

```bash
python run_benchmark.py --systems abc
```

### The six grading dimensions

Scored **independently**, because a query can run perfectly and answer the
wrong question:

| Dimension | How |
|---|---|
| syntactic_validity | deterministic — did the system's own query execute? |
| numerical_correctness | deterministic — against stored answers and tolerances |
| data_selection | model-judged |
| method_selection | model-judged |
| conclusion_correctness | model-judged |
| causal_language | model-judged |

`tools_used` is recorded as an **attribute, not a dimension**. It never enters a
score; it exists to split refusals into grounded and ungrounded. All 21 causal
gradings (7 tasks × 3 systems) were hand-verified.

### Ground-truth isolation

If the agent can read the answer key, the benchmark is worthless. So:

- `data/ground_truth/` is outside the tool allowlist, and so is
  `benchmark/tasks.jsonl`.
- `tasks.task_prompt()` is the only path from a task to agent-visible text, and
  returns the question and nothing else.
- The Python sandbox denies reads of both at the **kernel** level via
  `sandbox-exec`, and **fails closed** — with no sandbox available it refuses
  to run rather than falling back.

### Mutation testing

A guard that passes because its check silently matched nothing is worse than no
guard. Every safety constraint is deliberately broken and confirmed to fail:
**19 mutations, all caught** (`python tests/mutate_isolation.py`), alongside
**76 tests**.

Two of those mutations existed only because the first versions were
mis-targeted and passed against broken code — `M10` was caught by a second
validation layer rather than the one under test, and `M12` mutated an
optimisation rather than the actual row cap.

## The app

**[ecommerce-analytics-agent.streamlit.app](https://ecommerce-analytics-agent-hqmdmgmu9naujbkmpnzl74.streamlit.app)**

An explorer for results already produced by the benchmark — **not a live
agent**. It reads the committed artefacts in `results/`; nothing in it calls a
model, queries the warehouse, or runs a system. Two tabs:

- **Comparison** — the headline table, the refusal split by grounding, all six
  grading dimensions, cost per system, and accuracy by task class.
- **Trace browser** — pick any of the 38 tasks and see what A, B and C each
  answered side by side, with tool-call counts, B's SQL, and C's full tool
  trace including which calls failed.

The trace browser is the more useful of the two: it is where C's habit of
declining causal questions without ever querying is visible task by task,
rather than as an aggregate number.

Run it locally:

```bash
streamlit run app/main.py
```

Hosted on Streamlit Community Cloud, which sleeps an app after a period of
inactivity. If you land on a "this app has gone to sleep" page, the wake
button takes about a minute.

---

## Limitations

Stated plainly, because several of these bound the headline number.

**`unsupported_causality` is n = 7.** The metric resolves to roughly **14 pp** —
one task. Any between-system gap smaller than that is not a finding. The B-vs-C
grounding split (71% vs 29%, three tasks) clears this; smaller differences in
the table do not.

**Overclaim magnitude is n = 6, not 7.** `nocause-06` has a near-zero
association, so there is nothing to overclaim from. It counts toward the
refusal rate but is excluded from the magnitude average.

**19 of 25 numerically-graded tasks are label-matched.** They check whether the
right channel or category is named, so a system with no database access floors
around **53%** (A scored 10/19) by guessing from priors. A is correctly **0/6**
on scalar tasks. Read A's 0.40 numerical accuracy with that in mind — the label
tasks discriminate weakly.

**Reasoning was disabled for tractability.** `qwen3:14b` with thinking enabled
spent ~81% of generated tokens on reasoning at ~117 s/task, which put the full
three-system benchmark out of range. A 14-call probe on the causal tasks
measured the unsupported-causal-claim rate at **14.3% with reasoning and 14.3%
without**, failing on the same task both times. At n=7 that establishes no
difference is *detectable*, not that none exists. Reasoning changed the quality
of the justification, not the verdict.

**One local model.** Everything is `qwen3:14b` (thinking off, `num_predict`
2048), chosen after the Google AI Studio free tier turned out to be **20
requests/day** — infeasible for a ~640-call benchmark. Model capability is
therefore an uncontrolled constant. `llm.py` keeps the provider swappable, and
a frontier-vs-local comparison would be a legitimate second study.

**Two measurement defects found and fixed** — both mine, both caught by
verification rather than by tests:

1. *Grounding counted attempts, not successes.* Two B refusals were graded
   grounded on queries that **failed** (`no such column`, `query timeout`).
   Calling a tool is not grounding. `has_grounding()` now requires a successful
   retrieval; this moved 2 of B's 7 refusals from grounded to ungrounded, and
   the table above reflects the corrected figures.
2. *Token accounting double-counted reasoning.* Ollama's `eval_count` already
   includes reasoning tokens, while Gemini reports them separately. Adding them
   again inflated every local figure. Both providers are now normalised so
   `output_tokens` always means total generated.

**The judge is the same model being graded.** Qualitative dimensions are scored
by `qwen3:14b`. The 21 causal gradings were hand-verified (20 of 21 agreed),
but the remaining 93 were not.
