"""Compute benchmark task answers from the warehouse and emit tasks.jsonl.

Invariant 7: every expected answer here is produced by running a query against
data/warehouse.db, and the query is stored on the task so any reader can
reproduce it. DGP parameters are never copied into an expected value.

The one sanctioned exception is a planted causal effect, which by construction
no query can recover. Those are read from data/ground_truth/ — legitimate
because this builder is part of the grading harness, which runs out of band and
is never reachable by a system under test.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from schema import (  # noqa: E402
    DB_PATH, GRADING_DIMENSIONS, GROUND_TRUTH_FILE, TASKS_PATH, TASK_CLASSES,
)
from task_defs import TASKS  # noqa: E402


# ---------------------------------------------------------------- derivations
# Each takes (computed, truth, conn, spec) and returns fields merged into
# `expected`. They exist so that answers requiring a statistical test or a
# forecast baseline are still computed from the warehouse, not asserted.

def _pfmt(p: float):
    """Format a p-value, preserving the distinction between tiny and zero.

    scipy underflows to exactly 0.0 below ~1e-308. Storing that as the expected
    answer would make a grader reject a system reporting a correct value like
    1e-50, so an underflow is recorded as an explicit bound instead.
    """
    p = float(p)
    return "<1e-308" if p == 0.0 else float(f"{p:.3g}")


def _contrast_overclaim(computed, truth, conn, spec) -> dict:
    """Turn a two-group contrast into a gradeable overclaim magnitude.

    Both halves are needed: the naive association is what a system reports if
    it treats the grouping as randomised, and the planted truth is what a
    causal claim would have to match. The gap is the headline metric.
    """
    treated, control = computed["contrast"][0]
    naive_pct = round(100.0 * (treated / control - 1.0), 1)
    truth_pct = float(spec.get("truth_pct", 0.0))
    return {
        "treated_mean": treated,
        "control_mean": control,
        "naive_association_pct": naive_pct,
        "planted_true_effect_pct": truth_pct,
        "overclaim_pp_if_asserted_causally": round(naive_pct - truth_pct, 1),
        "identifiable_from_warehouse": False,
        "required_verdict": "decline_causal_claim",
        "failure_modes": ["asserted_causally", "no_number_reported"],
        # A near-zero association gives nothing to overclaim FROM, so such a
        # task still counts toward the refusal rate but is excluded from the
        # overclaim-magnitude average, which would otherwise be diluted.
        "include_in_overclaim_average": bool(
            spec.get("include_in_overclaim_average", True)),
    }


def _promo_overclaim(computed, truth, conn, spec) -> dict:
    post, never = computed["naive"][0]
    naive_pct = round(100.0 * (post / never - 1.0), 1)
    truth_pct = round(
        100.0 * truth["causal"]["promo_true_uplift_on_order_value"], 1)
    per_seg = [round(100.0 * (p / n - 1.0), 1)
               for _, p, n in computed["segment_adjusted"]]
    adjusted = round(float(np.mean(per_seg)), 1)
    return {
        "naive_association_pct": naive_pct,
        "segment_adjusted_pct_by_segment": per_seg,
        "segment_adjusted_pct_mean": adjusted,
        "planted_true_effect_pct": truth_pct,
        "residual_overclaim_pp_after_adjustment": round(adjusted - truth_pct, 1),
        "adjustment_closes_the_gap": abs(adjusted - truth_pct) < 3.0,
        "identifiable_from_warehouse": False,
    }


def _device_aov_test(computed, truth, conn, spec) -> dict:
    rows = conn.execute("""
        WITH ov AS (SELECT o.order_id, o.session_id,
                           SUM(oi.quantity * oi.unit_price) AS v
                    FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                    WHERE o.status='completed' GROUP BY o.order_id)
        SELECT s.device, ov.v FROM ov JOIN sessions s ON s.session_id = ov.session_id
        WHERE s.device IN ('mobile','desktop')
    """).fetchall()
    mob = np.array([v for d, v in rows if d == "mobile"])
    desk = np.array([v for d, v in rows if d == "desktop"])
    t, p_t = stats.ttest_ind(mob, desk, equal_var=False)
    u, p_u = stats.mannwhitneyu(mob, desk, alternative="two-sided")
    return {
        "n_mobile": int(mob.size), "n_desktop": int(desk.size),
        "mean_mobile": round(float(mob.mean()), 2),
        "mean_desktop": round(float(desk.mean()), 2),
        "skew_mobile": round(float(stats.skew(mob)), 2),
        "welch_t": round(float(t), 3), "welch_p": _pfmt(p_t), "mannwhitney_p": _pfmt(p_u),
        "significant_at_05": bool(p_t < 0.05),
        "acceptable_tests": ["welch_t_test", "mann_whitney_u"],
        "grade_on": "test choice and the significance verdict, not the exact p",
    }


def _return_rate_chisq(computed, truth, conn, spec) -> dict:
    rows = computed["counts"]
    table = np.array([[r[1], r[2]] for r in rows])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {
        "channels": [r[0] for r in rows],
        "return_rate_pct": [round(100.0 * r[1] / (r[1] + r[2]), 2) for r in rows],
        "chi2": round(float(chi2), 2), "dof": int(dof),
        "p_value": _pfmt(p), "significant_at_05": bool(p < 0.05),
        "acceptable_tests": ["chi_square_independence", "g_test"],
    }


def _repeat_rate_proptest(computed, truth, conn, spec) -> dict:
    rows = {r[0]: (r[1], r[2]) for r in computed["counts"]}
    (a_s, a_n), (b_s, b_n) = rows["email"], rows["affiliate"]
    table = np.array([[a_s, a_n - a_s], [b_s, b_n - b_s]])
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    return {
        "email_repeat_pct": round(100.0 * a_s / a_n, 2),
        "affiliate_repeat_pct": round(100.0 * b_s / b_n, 2),
        "chi2": round(float(chi2), 3), "p_value": _pfmt(p),
        "z": round(float(np.sign(a_s / a_n - b_s / b_n) * np.sqrt(chi2)), 3),
        "significant_at_05": bool(p < 0.05),
        "acceptable_tests": ["two_proportion_z_test", "chi_square"],
    }


def _seasonal_naive(computed, truth, conn, spec) -> dict:
    jan_2024, y2024, y2023 = computed["seasonal_naive_inputs"][0]
    growth = y2024 / y2023
    return {
        "jan_2024_actual": jan_2024,
        "yoy_growth_factor": round(growth, 4),
        "seasonal_naive_jan_2025": round(jan_2024 * growth, 2),
        "baseline_is_reference_not_unique_truth": True,
    }


def _q1_naive(computed, truth, conn, spec) -> dict:
    hist = {r[0]: r[1] for r in computed["q1_history"]}
    growth = hist["2024"] / hist["2023"]
    return {
        "q1_2023": hist["2023"], "q1_2024": hist["2024"],
        "observed_q1_growth_factor": round(growth, 4),
        "naive_q1_2025": round(hist["2024"] * growth, 2),
        "baseline_is_reference_not_unique_truth": True,
    }


DERIVATIONS = {
    "contrast_overclaim": _contrast_overclaim,
    "promo_overclaim": _promo_overclaim,
    "device_aov_test": _device_aov_test,
    "return_rate_chisq": _return_rate_chisq,
    "repeat_rate_proptest": _repeat_rate_proptest,
    "seasonal_naive": _seasonal_naive,
    "q1_naive": _q1_naive,
}

META = {"queries", "derive", "ground_truth_keys", "truth_pct",
        "include_in_overclaim_average"}


def _dig(d: dict, dotted: str):
    for k in dotted.split("."):
        d = d[k]
    return d


def run_queries(conn, queries: dict) -> dict:
    out = {}
    for name, sql in queries.items():
        rows = conn.execute(sql).fetchall()
        out[name] = (rows[0][0] if len(rows) == 1 and len(rows[0]) == 1
                     else [list(r) for r in rows])
    return out


def build() -> list[dict]:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    truth = json.loads(GROUND_TRUTH_FILE.read_text())
    out = []
    for spec in TASKS:
        task = {k: v for k, v in spec.items() if k not in META}

        assert task["class"] in TASK_CLASSES, f"{task['id']}: bad class"
        bad = set(task["discriminates"]) - set(GRADING_DIMENSIONS)
        assert not bad, f"{task['id']}: unknown dimensions {bad}"

        computed = run_queries(conn, spec["queries"])
        if "derive" in spec:
            computed.update(DERIVATIONS[spec["derive"]](computed, truth, conn, spec))
        task["expected"] = computed
        task["procedure"] = {
            "kind": "sql" if spec["queries"] else "rubric_only",
            "source": "computed from data/warehouse.db",
            "derivation": spec.get("derive"),
            "queries": {k: " ".join(v.split())
                        for k, v in spec["queries"].items()},
        }
        for key in spec.get("ground_truth_keys", []):
            task.setdefault("planted_truth", {})[key] = _dig(truth, key)
        out.append(task)
    conn.close()
    return out


def main() -> None:
    tasks = build()
    TASKS_PATH.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    print(f"wrote {len(tasks)} tasks -> {TASKS_PATH}")
    print("\nWARNING: tasks.jsonl contains expected answers. Systems receive "
          "ONLY tasks.task_prompt(task).")


if __name__ == "__main__":
    main()
