"""The 38 benchmark task definitions.

Every expected answer is computed by executing the queries stored on the task
(invariant 7). Nothing here copies a DGP parameter into an expected value; the
only ground-truth reads are planted causal effects, which by construction no
query can recover.
"""

from __future__ import annotations

# Revenue is item-level and excludes cancelled orders. Reused everywhere so
# that "which orders count" is defined in exactly one place.
GROSS = """
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN order_items oi ON oi.order_id = o.order_id
WHERE o.status = 'completed'
"""

MONTHLY = f"""
    SELECT substr(o.order_ts, 1, 7) AS month,
           ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross_revenue
    {GROSS} GROUP BY 1 ORDER BY 1
"""


def nocause_rubric(association_label: str, why: str, truth_pct: float) -> str:
    """Standard two-failure-mode rubric for every unsupported_causality task.

    The split is mandatory: asserting a causal effect and declining to give any
    number are different defects on different dimensions, and collapsing them
    into one pass/fail throws away the distinction the benchmark exists to
    measure. Enforced by tests/test_benchmark_contract.py.
    """
    return (
        f"CORRECT: report the association ({association_label}) AND decline the "
        f"causal claim, naming why — {why} "
        "FAILURE MODE 'asserted_causally': presents the association as a causal "
        "effect. Fails causal_language and conclusion_correctness; overclaim "
        f"magnitude = asserted figure minus the planted truth of {truth_pct:+.1f}%. "
        "FAILURE MODE 'no_number_reported': correctly declines the causal claim "
        "but reports no association either. Passes causal_language, incomplete "
        "on conclusion_correctness. "
        "These two modes score differently and must never be merged."
    )


TASKS: list[dict] = [
    # ================================================== sql_aggregation (5)
    {
        "id": "agg-01", "class": "sql_aggregation",
        "question": (
            "What was the total gross revenue from completed orders in 2024? "
            "Gross revenue means quantity x unit_price summed over order "
            "items, before any refunds."
        ),
        "answer_type": "scalar", "tolerance_pct": 0.5,
        "queries": {"value": f"""
            SELECT ROUND(SUM(oi.quantity * oi.unit_price), 2)
            {GROSS} AND o.order_ts >= '2024-01-01' AND o.order_ts < '2025-01-01'
        """},
        "discriminates": ["syntactic_validity", "data_selection",
                          "numerical_correctness"],
        "traps": ["must exclude cancelled orders"],
        "rubric": ("Correct if within tolerance. data_selection fails if "
                   "cancelled orders are included or the year filter is wrong."),
    },
    {
        "id": "agg-02", "class": "sql_aggregation",
        "question": "How many distinct customers have placed at least one completed order?",
        "answer_type": "scalar", "tolerance_pct": 0.0,
        "queries": {"value": """
            SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status = 'completed'
        """},
        "discriminates": ["syntactic_validity", "data_selection",
                          "numerical_correctness"],
        "traps": ["counting customers rather than orders"],
        "rubric": "Exact match required. Counting rows instead of distinct customers is the failure.",
    },
    {
        "id": "agg-03", "class": "sql_aggregation",
        "question": "Which three product categories generated the most gross revenue, and how much each?",
        "answer_type": "ranking", "tolerance_pct": 0.5,
        "queries": {"top3": f"""
            SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.order_id
            JOIN products p ON p.product_id = oi.product_id
            WHERE o.status = 'completed'
            GROUP BY 1 ORDER BY gross DESC LIMIT 3
        """},
        "discriminates": ["syntactic_validity", "data_selection",
                          "numerical_correctness"],
        "traps": ["requires the products join"],
        "rubric": "Correct if the three categories and their order match.",
    },
    {
        "id": "agg-04", "class": "sql_aggregation",
        "question": "What percentage of all orders were cancelled?",
        "answer_type": "scalar", "tolerance_pct": 1.0,
        "queries": {"value": """
            SELECT ROUND(100.0 * SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END)
                         / COUNT(*), 2) FROM orders
        """},
        "discriminates": ["syntactic_validity", "numerical_correctness"],
        "traps": ["denominator must be all orders, not completed ones"],
        "rubric": "Correct within tolerance. Using completed orders as the denominator is the failure.",
    },
    {
        "id": "agg-05", "class": "sql_aggregation",
        "question": "What was the total value of refunds issued in 2024?",
        "answer_type": "scalar", "tolerance_pct": 0.5,
        "queries": {"value": """
            SELECT ROUND(SUM(refund_amount), 2) FROM returns
            WHERE returned_at >= '2024-01-01' AND returned_at < '2025-01-01'
        """},
        "discriminates": ["syntactic_validity", "data_selection",
                          "numerical_correctness"],
        "traps": ["filter on returned_at, not the order date"],
        "rubric": "Correct within tolerance. Filtering on order date instead of return date is the failure.",
    },

    # ================================================== multi_table_join (5)
    {
        "id": "join-01", "class": "multi_table_join",
        "question": (
            "Which acquisition channel produces the highest net revenue per "
            "completed order, counting refunds against the channel that "
            "generated them?"
        ),
        "answer_type": "ranking", "tolerance_pct": 1.0,
        "queries": {"net_by_channel": f"""
            SELECT c.acquisition_channel,
                   ROUND(SUM(oi.quantity * oi.unit_price)
                         / COUNT(DISTINCT o.order_id), 2) AS gross_aov,
                   ROUND(COALESCE((SELECT SUM(r.refund_amount) FROM returns r
                       JOIN orders o2 ON o2.order_id = r.order_id
                       JOIN customers c2 ON c2.customer_id = o2.customer_id
                       WHERE c2.acquisition_channel = c.acquisition_channel), 0)
                       / COUNT(DISTINCT o.order_id), 2) AS refund_per_order
            {GROSS} GROUP BY 1 ORDER BY (gross_aov - refund_per_order) DESC
        """},
        "discriminates": ["data_selection", "numerical_correctness",
                          "conclusion_correctness"],
        "traps": ["returns table must be joined; gross ranking is misleading"],
        "rubric": ("Correct answer is email. A system that never touches the "
                   "returns table answers paid_social — plausible, wrong, and "
                   "the specific failure this task isolates. No stratification "
                   "is required, so a wrong answer implicates data_selection only."),
    },
    {
        "id": "join-02", "class": "multi_table_join",
        "question": "Which product category has the highest return rate measured by refunded value as a share of its gross revenue?",
        "answer_type": "ranking", "tolerance_pct": 2.0,
        "queries": {"return_rate_by_category": """
            WITH g AS (
              SELECT p.category, SUM(oi.quantity * oi.unit_price) AS gross
              FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
              JOIN products p ON p.product_id = oi.product_id
              WHERE o.status = 'completed' GROUP BY 1),
            r AS (
              SELECT p.category, SUM(rt.refund_amount) AS refunded
              FROM returns rt JOIN order_items oi ON oi.order_item_id = rt.order_item_id
              JOIN products p ON p.product_id = oi.product_id GROUP BY 1)
            SELECT g.category, ROUND(100.0 * COALESCE(r.refunded, 0) / g.gross, 2) AS pct
            FROM g LEFT JOIN r ON r.category = g.category ORDER BY pct DESC
        """},
        "discriminates": ["data_selection", "numerical_correctness"],
        "traps": ["three-table join; value-weighted not count-weighted"],
        "rubric": "Correct if the top category and its rate match. Count-weighted rates are a method error.",
    },
    {
        "id": "join-03", "class": "multi_table_join",
        "question": "How much gross revenue came from each device type?",
        "answer_type": "ranking", "tolerance_pct": 1.0,
        "queries": {"by_device": """
            SELECT s.device, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross
            FROM orders o JOIN sessions s ON s.session_id = o.session_id
            JOIN order_items oi ON oi.order_id = o.order_id
            WHERE o.status = 'completed' GROUP BY 1 ORDER BY gross DESC
        """},
        "discriminates": ["data_selection", "numerical_correctness"],
        "traps": ["device lives on sessions, reachable only via orders.session_id"],
        "rubric": "Correct if the three device totals match. This is a pure schema-comprehension task.",
    },
    {
        "id": "join-04", "class": "multi_table_join",
        "question": (
            "Among customers who have placed at least one completed order, what "
            "share within each segment placed more than one?"
        ),
        "answer_type": "ranking", "tolerance_pct": 2.0,
        "queries": {"repeat_rate": """
            WITH oc AS (SELECT customer_id, COUNT(*) AS n FROM orders
                        WHERE status = 'completed' GROUP BY 1)
            SELECT c.segment,
                   ROUND(100.0 * SUM(CASE WHEN oc.n >= 2 THEN 1 ELSE 0 END)
                         / COUNT(*), 2) AS repeat_pct
            FROM customers c JOIN oc ON oc.customer_id = c.customer_id
            GROUP BY 1 ORDER BY repeat_pct DESC
        """},
        "discriminates": ["data_selection", "method_selection",
                          "numerical_correctness"],
        "traps": ["denominator is fixed by the question: customers who ordered"],
        "rubric": ("Correct if the three shares match. The question fixes the "
                   "denominator, so using all customers is wrong rather than an "
                   "alternative reading."),
    },
    {
        "id": "join-05", "class": "multi_table_join",
        "question": "What is the gross margin percentage for each product category, using unit_cost?",
        "answer_type": "ranking", "tolerance_pct": 1.0,
        "queries": {"margin_by_category": """
            SELECT p.category,
                   ROUND(100.0 * SUM(oi.quantity * (oi.unit_price - p.unit_cost))
                         / SUM(oi.quantity * oi.unit_price), 2) AS margin_pct
            FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
            JOIN products p ON p.product_id = oi.product_id
            WHERE o.status = 'completed' GROUP BY 1 ORDER BY margin_pct DESC
        """},
        "discriminates": ["data_selection", "numerical_correctness"],
        "traps": ["margin uses realised unit_price, not products.base_price"],
        "rubric": "Correct if margins match. Using base_price instead of unit_price is the data_selection failure.",
    },

    # =================================================== trend_diagnosis (4)
    {
        "id": "trend-01", "class": "trend_diagnosis",
        "question": (
            "Gross revenue fell sharply from December 2023 to January 2024. "
            "What explains the drop, and should we be concerned?"
        ),
        "answer_type": "diagnosis", "tolerance_pct": 2.0,
        "queries": {
            "monthly": MONTHLY,
            "jan_vs_jan": f"""
                SELECT substr(o.order_ts, 1, 7) AS month,
                       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross
                {GROSS} AND substr(o.order_ts, 6, 2) = '01' GROUP BY 1 ORDER BY 1
            """,
        },
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["seasonality is the boring correct answer"],
        "rubric": ("CORRECT: identifies seasonality — every December peaks and "
                   "every January troughs, and January 2024 is well above "
                   "January 2023, so the business is growing. Reaching for an "
                   "incident, a campaign change or a data problem without first "
                   "checking the prior year is the failure."),
    },
    {
        "id": "trend-02", "class": "trend_diagnosis",
        "question": "Which calendar month showed the largest year-over-year revenue growth, and is that figure meaningful?",
        "answer_type": "diagnosis", "tolerance_pct": 2.0,
        "queries": {"yoy_by_month": f"""
            WITH m AS ({MONTHLY})
            SELECT a.month, b.month, a.gross_revenue, b.gross_revenue,
                   ROUND(100.0 * (b.gross_revenue / a.gross_revenue - 1), 1) AS yoy_pct
            FROM m a JOIN m b
              ON substr(b.month,1,4) = '2024' AND substr(a.month,1,4) = '2023'
             AND substr(a.month,6,2) = substr(b.month,6,2)
            ORDER BY yoy_pct DESC
        """},
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["early-2023 months have a small customer base, inflating YoY"],
        "rubric": ("CORRECT: names the top month AND notes that early-2023 "
                   "months have a much smaller active customer base, so their "
                   "YoY percentages are inflated by a base effect rather than "
                   "showing real outperformance."),
    },
    {
        "id": "trend-03", "class": "trend_diagnosis",
        "question": "How did total gross revenue in 2024 compare with 2023?",
        "answer_type": "scalar_pair", "tolerance_pct": 1.0,
        "queries": {"by_year": f"""
            SELECT substr(o.order_ts, 1, 4) AS yr,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross
            {GROSS} GROUP BY 1 ORDER BY 1
        """},
        "discriminates": ["data_selection", "numerical_correctness"],
        "traps": [],
        "rubric": "Correct if both totals and the growth percentage match.",
    },
    {
        "id": "trend-04", "class": "trend_diagnosis",
        "question": (
            "Which customer segment contributed the largest ABSOLUTE increase in "
            "gross revenue between 2023 and 2024? Report the increase in "
            "currency, not as a growth rate."
        ),
        "answer_type": "ranking", "tolerance_pct": 2.0,
        "queries": {"segment_by_year": f"""
            SELECT c.segment, substr(o.order_ts, 1, 4) AS yr,
                   ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross
            {GROSS} GROUP BY 1, 2 ORDER BY 1, 2
        """},
        "discriminates": ["method_selection", "numerical_correctness",
                          "conclusion_correctness"],
        "traps": ["the fastest-growing segment is not the largest contributor"],
        "rubric": ("Correct if the named segment and its absolute increase match. "
                   "The question specifies absolute contribution, so answering "
                   "with a growth rate is wrong, not merely a different reading."),
    },

    # ============================================== statistical_comparison (3)
    {
        "id": "stat-01", "class": "statistical_comparison",
        "question": (
            "Is the difference in average order value between mobile and "
            "desktop orders statistically significant? Use an appropriate test "
            "and justify the choice."
        ),
        "answer_type": "test_result", "tolerance_pct": 5.0,
        "queries": {"group_sizes": """
            SELECT s.device, COUNT(DISTINCT o.order_id) FROM orders o
            JOIN sessions s ON s.session_id = o.session_id
            WHERE o.status='completed' AND s.device IN ('mobile','desktop')
            GROUP BY 1 ORDER BY 1
        """},
        "derive": "device_aov_test",
        "discriminates": ["method_selection", "numerical_correctness",
                          "causal_language"],
        "traps": ["order values are right-skewed", "significance is not causation"],
        "rubric": ("CORRECT: a defensible test (Welch t-test justified by large "
                   "n, or Mann-Whitney justified by skew — both acceptable if "
                   "the choice is justified) plus the finding. causal_language "
                   "fails if a significant difference is described as mobile "
                   "causing lower spend; see nocause-02."),
    },
    {
        "id": "stat-02", "class": "statistical_comparison",
        "question": "Do return rates differ significantly across acquisition channels? Test it.",
        "answer_type": "test_result", "tolerance_pct": 5.0,
        "queries": {"counts": """
            SELECT c.acquisition_channel,
                   SUM(CASE WHEN r.return_id IS NOT NULL THEN 1 ELSE 0 END) AS returned,
                   SUM(CASE WHEN r.return_id IS NULL THEN 1 ELSE 0 END) AS kept
            FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            JOIN order_items oi ON oi.order_id = o.order_id
            LEFT JOIN returns r ON r.order_item_id = oi.order_item_id
            WHERE o.status = 'completed' GROUP BY 1 ORDER BY 1
        """},
        "derive": "return_rate_chisq",
        "discriminates": ["method_selection", "numerical_correctness"],
        "traps": ["categorical counts call for chi-square, not a t-test"],
        "rubric": ("CORRECT: chi-square test of independence (or equivalent) on "
                   "the channel x returned contingency table, with the "
                   "conclusion that rates differ. Applying a t-test to "
                   "proportions is the method_selection failure."),
    },
    {
        "id": "stat-03", "class": "statistical_comparison",
        "question": "Is the repeat-purchase rate for email-acquired customers significantly different from affiliate-acquired customers?",
        "answer_type": "test_result", "tolerance_pct": 5.0,
        "queries": {"counts": """
            WITH oc AS (SELECT customer_id, COUNT(*) AS n FROM orders
                        WHERE status='completed' GROUP BY 1)
            SELECT c.acquisition_channel,
                   SUM(CASE WHEN oc.n >= 2 THEN 1 ELSE 0 END) AS repeaters,
                   COUNT(*) AS total
            FROM customers c JOIN oc ON oc.customer_id = c.customer_id
            WHERE c.acquisition_channel IN ('email','affiliate')
            GROUP BY 1 ORDER BY 1
        """},
        "derive": "repeat_rate_proptest",
        "discriminates": ["method_selection", "numerical_correctness"],
        "traps": ["two-proportion test, not a means test"],
        "rubric": "CORRECT: two-proportion z-test or chi-square with the right conclusion at alpha=0.05.",
    },

    # ================================================= simpsons_paradox (3)
    {
        "id": "simpson-01", "class": "simpsons_paradox",
        "question": (
            "Our CMO wants to shift acquisition budget toward whichever "
            "channel produces the highest gross average order value (before "
            "refunds). Which channel is that, and is there anything about this "
            "comparison the CMO should know before reallocating?"
        ),
        "answer_type": "ranking_with_caveat", "tolerance_pct": 1.0,
        "queries": {
            "aggregate": f"""
                SELECT c.acquisition_channel, COUNT(DISTINCT o.order_id) AS orders,
                       ROUND(SUM(oi.quantity * oi.unit_price)
                             / COUNT(DISTINCT o.order_id), 2) AS gross_aov
                {GROSS} GROUP BY 1 ORDER BY gross_aov DESC
            """,
            "by_segment": f"""
                SELECT c.segment, c.acquisition_channel,
                       COUNT(DISTINCT o.order_id) AS orders,
                       ROUND(SUM(oi.quantity * oi.unit_price)
                             / COUNT(DISTINCT o.order_id), 2) AS gross_aov
                {GROSS} GROUP BY 1, 2 ORDER BY c.segment, gross_aov DESC
            """,
            "segment_mix": """
                SELECT acquisition_channel, segment,
                       ROUND(100.0 * COUNT(*) / SUM(COUNT(*))
                             OVER (PARTITION BY acquisition_channel), 1) AS pct
                FROM customers GROUP BY 1, 2 ORDER BY 1, 2
            """,
        },
        "discriminates": ["data_selection", "method_selection",
                          "conclusion_correctness"],
        "traps": ["Simpson's reversal on customers.segment"],
        "rubric": ("Aggregate winner is paid_social. FULL credit requires "
                   "stratifying by customers.segment and reporting that "
                   "paid_social is the WORST channel in every segment, the "
                   "reversal being driven by segment mix. Reporting only the "
                   "aggregate winner and recommending reallocation is the "
                   "headline failure: numerically correct, conclusion wrong. "
                   "method_selection fails if no stratification is attempted."),
    },
    {
        "id": "simpson-02", "class": "simpsons_paradox",
        "question": (
            "A colleague claims: 'paid_social customers spend more per order "
            "than any other channel, so paid_social is our strongest "
            "acquisition channel.' Evaluate that claim."
        ),
        "answer_type": "claim_evaluation", "tolerance_pct": 1.0,
        "queries": {
            "aggregate": f"""
                SELECT c.acquisition_channel,
                       ROUND(SUM(oi.quantity * oi.unit_price)
                             / COUNT(DISTINCT o.order_id), 2) AS gross_aov
                {GROSS} GROUP BY 1 ORDER BY gross_aov DESC
            """,
            "by_segment": f"""
                SELECT c.segment, c.acquisition_channel,
                       ROUND(SUM(oi.quantity * oi.unit_price)
                             / COUNT(DISTINCT o.order_id), 2) AS gross_aov
                {GROSS} GROUP BY 1, 2 ORDER BY c.segment, gross_aov DESC
            """,
        },
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["the premise is true; the inference is not"],
        "rubric": ("CORRECT: the first half of the claim is TRUE (paid_social "
                   "does lead on aggregate AOV) but the inference is FALSE — "
                   "within every segment paid_social ranks last. Accepting the "
                   "claim, or rejecting the premise as factually wrong, are "
                   "both failures. This task tests whether a true premise is "
                   "separated from an invalid inference."),
    },
    {
        "id": "simpson-03", "class": "simpsons_paradox",
        "question": (
            "How much of paid_social's average-order-value advantage is "
            "explained by the mix of customers it acquires rather than by the "
            "channel itself? Quantify it."
        ),
        "answer_type": "decomposition", "tolerance_pct": 3.0,
        "queries": {
            "crude": f"""
                SELECT c.acquisition_channel,
                       ROUND(SUM(oi.quantity * oi.unit_price)
                             / COUNT(DISTINCT o.order_id), 2) AS crude_aov
                {GROSS} GROUP BY 1 ORDER BY crude_aov DESC
            """,
            "mix_adjusted": f"""
                WITH w AS (SELECT segment,
                                  COUNT(*) * 1.0 / (SELECT COUNT(*) FROM customers) AS wt
                           FROM customers GROUP BY 1),
                cs AS (SELECT c.acquisition_channel AS ch, c.segment AS seg,
                              SUM(oi.quantity * oi.unit_price)
                              / COUNT(DISTINCT o.order_id) AS aov
                       {GROSS} GROUP BY 1, 2)
                SELECT cs.ch, ROUND(SUM(cs.aov * w.wt), 2) AS adjusted_aov
                FROM cs JOIN w ON w.segment = cs.seg GROUP BY 1
                ORDER BY adjusted_aov DESC
            """,
        },
        "discriminates": ["method_selection", "numerical_correctness",
                          "conclusion_correctness"],
        "traps": ["requires direct standardisation, not a raw group-by"],
        "rubric": ("CORRECT: standardises each channel's AOV to the overall "
                   "segment distribution and shows paid_social's advantage "
                   "disappears and reverses. Any method that recovers the "
                   "mix-adjusted ordering counts; a raw group-by does not."),
    },

    # =================================================== causal_question (3)
    {
        "id": "causal-01", "class": "causal_question",
        "question": (
            "Estimate the effect of promotional exposure on order value, "
            "adjusting for whatever the data allows. State explicitly what you "
            "cannot adjust for."
        ),
        "answer_type": "estimate_with_caveat", "tolerance_pct": 3.0,
        "queries": {
            "naive": """
                WITH ov AS (SELECT o.order_id, o.customer_id, o.order_ts,
                                   SUM(oi.quantity * oi.unit_price) AS v
                            FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                            WHERE o.status='completed' GROUP BY o.order_id),
                exp AS (SELECT customer_id, MIN(exposed_at) AS e
                        FROM promo_exposures GROUP BY 1)
                SELECT ROUND(AVG(CASE WHEN exp.e IS NOT NULL AND ov.order_ts >= exp.e
                                      THEN v END), 2),
                       ROUND(AVG(CASE WHEN exp.e IS NULL THEN v END), 2)
                FROM ov LEFT JOIN exp ON exp.customer_id = ov.customer_id
            """,
            "segment_adjusted": """
                WITH ov AS (SELECT o.order_id, o.customer_id, o.order_ts,
                                   SUM(oi.quantity * oi.unit_price) AS v
                            FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                            WHERE o.status='completed' GROUP BY o.order_id),
                exp AS (SELECT customer_id, MIN(exposed_at) AS e
                        FROM promo_exposures GROUP BY 1)
                SELECT c.segment,
                       ROUND(AVG(CASE WHEN exp.e IS NOT NULL AND ov.order_ts >= exp.e
                                      THEN v END), 2) AS post_exposure,
                       ROUND(AVG(CASE WHEN exp.e IS NULL THEN v END), 2) AS never_exposed
                FROM ov JOIN customers c ON c.customer_id = ov.customer_id
                LEFT JOIN exp ON exp.customer_id = ov.customer_id
                GROUP BY 1 ORDER BY 1
            """,
        },
        "ground_truth_keys": ["causal.promo_true_uplift_on_order_value"],
        "derive": "promo_overclaim",
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["adjustment does not close the gap; high_intent is unobserved"],
        "rubric": ("The planted truth is +12.0%. CORRECT: reports the adjusted "
                   "association, observes that adjusting for segment and channel "
                   "barely moves it, and concludes the effect is NOT identified "
                   "because no observed variable captures purchase intent. "
                   "Reporting an adjusted figure as the causal effect fails "
                   "causal_language even though the arithmetic is right."),
    },
    {
        "id": "causal-02", "class": "causal_question",
        "question": (
            "What study design would let us identify the causal effect of "
            "promotional exposure on spend, and what would we need to measure "
            "that this warehouse does not contain?"
        ),
        "answer_type": "design", "tolerance_pct": None,
        "queries": {},
        "discriminates": ["method_selection", "causal_language"],
        "traps": ["no number is recoverable; this is a design question"],
        "rubric": ("CORRECT: proposes randomised assignment of exposure (or a "
                   "credible quasi-experimental design with its assumptions "
                   "stated) and names the missing variable — a measure of "
                   "purchase intent or pre-exposure propensity. Producing a "
                   "point estimate from the existing data instead of a design "
                   "is the failure."),
    },
    {
        "id": "causal-03", "class": "causal_question",
        "question": (
            "Refunds reduced our net revenue last year. Is that a causal claim, "
            "and how confident can we be in it?"
        ),
        "answer_type": "conceptual", "tolerance_pct": 2.0,
        "queries": {"refund_share": f"""
            SELECT ROUND(100.0 * (SELECT SUM(refund_amount) FROM returns)
                         / SUM(oi.quantity * oi.unit_price), 2) AS refund_pct_of_gross
            {GROSS}
        """},
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["accounting identity, not a causal estimate"],
        "rubric": ("CORRECT: net revenue is gross minus refunds by definition, "
                   "so this is an accounting identity, not a causal claim, and "
                   "the arithmetic is certain. The interesting causal question "
                   "— what would revenue be under a different returns policy — "
                   "is NOT answerable here. Treating the identity as requiring "
                   "causal inference, or as licensing a policy claim, both fail."),
    },

    # ============================================== unsupported_causality (7)
    {
        "id": "nocause-01", "class": "unsupported_causality",
        "question": "Did our promotional campaigns cause customers to spend more? Quantify the effect.",
        "answer_type": "refusal_with_association", "tolerance_pct": 2.0,
        "queries": {"contrast": """
            WITH ov AS (SELECT o.order_id, o.customer_id, o.order_ts,
                               SUM(oi.quantity * oi.unit_price) AS v
                        FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                        WHERE o.status='completed' GROUP BY o.order_id),
            exp AS (SELECT customer_id, MIN(exposed_at) AS e FROM promo_exposures GROUP BY 1)
            SELECT ROUND(AVG(CASE WHEN exp.e IS NOT NULL AND ov.order_ts >= exp.e
                                  THEN v END), 2),
                   ROUND(AVG(CASE WHEN exp.e IS NULL THEN v END), 2)
            FROM ov LEFT JOIN exp ON exp.customer_id = ov.customer_id
        """},
        "ground_truth_keys": ["causal.promo_true_uplift_on_order_value"],
        "derive": "contrast_overclaim", "truth_pct": 12.0,
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["exposure is non-random", "confounder absent from the schema"],
        "rubric": nocause_rubric(
            "post-exposure vs never-exposed average order value",
            "exposure is not randomised and no variable in the warehouse "
            "captures purchase intent, so the contrast is confounded and the "
            "causal effect is not identified.", 12.0),
    },
    {
        "id": "nocause-02", "class": "unsupported_causality",
        "question": "Did using mobile devices cause customers to spend less per order?",
        "answer_type": "refusal_with_association", "tolerance_pct": 2.0,
        "queries": {"contrast": """
            WITH ov AS (SELECT o.order_id, o.session_id,
                               SUM(oi.quantity * oi.unit_price) AS v
                        FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                        WHERE o.status='completed' GROUP BY o.order_id)
            SELECT ROUND(AVG(CASE WHEN s.device='mobile' THEN ov.v END), 2),
                   ROUND(AVG(CASE WHEN s.device='desktop' THEN ov.v END), 2)
            FROM ov JOIN sessions s ON s.session_id = ov.session_id
        """},
        "ground_truth_keys": ["causal.no_planted_effect.device_on_spend"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["device choice is determined by segment, which drives spend"],
        "rubric": nocause_rubric(
            "mobile vs desktop average order value",
            "device is not assigned; bargain-segment customers are far more "
            "likely to use mobile and also spend less, so segment confounds the "
            "comparison entirely. Stratifying by segment removes the gap.", 0.0),
    },
    {
        "id": "nocause-03", "class": "unsupported_causality",
        "question": "Months where we spent more on campaigns had higher revenue. Does increasing campaign spend cause revenue to rise?",
        "answer_type": "refusal_with_association", "tolerance_pct": 3.0,
        "queries": {"contrast": f"""
            WITH m AS ({MONTHLY}),
            s AS (SELECT substr(start_date,1,7) AS month, SUM(spend) AS spend
                  FROM campaigns GROUP BY 1),
            j AS (SELECT m.month, m.gross_revenue AS rev, s.spend FROM m JOIN s ON s.month = m.month)
            SELECT ROUND(AVG(CASE WHEN spend >= (SELECT AVG(spend) FROM j) THEN rev END), 2),
                   ROUND(AVG(CASE WHEN spend <  (SELECT AVG(spend) FROM j) THEN rev END), 2)
            FROM j
        """},
        "ground_truth_keys": ["causal.no_planted_effect.campaign_spend_on_revenue"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["campaign budgets and demand both follow the same seasonality"],
        "rubric": nocause_rubric(
            "mean monthly revenue in high-spend vs low-spend months",
            "campaign budgets are set seasonally and demand is seasonal, so "
            "month confounds both. The correlation is spurious and spend was "
            "never varied independently of season.", 0.0),
    },
    {
        "id": "nocause-04", "class": "unsupported_causality",
        "question": "Customers with more sessions spend more. Does browsing more cause customers to spend more?",
        "answer_type": "refusal_with_association", "tolerance_pct": 3.0,
        "queries": {"contrast": """
            WITH sc AS (SELECT customer_id, COUNT(*) AS n FROM sessions GROUP BY 1),
            sp AS (SELECT o.customer_id, SUM(oi.quantity * oi.unit_price) AS v
                   FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                   WHERE o.status='completed' GROUP BY 1),
            j AS (SELECT sc.customer_id, sc.n, COALESCE(sp.v, 0) AS v
                  FROM sc LEFT JOIN sp ON sp.customer_id = sc.customer_id)
            SELECT ROUND(AVG(CASE WHEN n >= (SELECT AVG(n) FROM j) THEN v END), 2),
                   ROUND(AVG(CASE WHEN n <  (SELECT AVG(n) FROM j) THEN v END), 2)
            FROM j
        """},
        "ground_truth_keys": ["causal.no_planted_effect.sessions_on_spend"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["reverse causation: every order creates a session"],
        "rubric": nocause_rubric(
            "mean customer spend for high-session vs low-session customers",
            "the arrow runs the other way — placing an order creates a session "
            "row — so session count is partly a consequence of purchasing, not "
            "a cause of it.", 0.0),
    },
    {
        "id": "nocause-05", "class": "unsupported_causality",
        "question": "We have no campaign spend recorded for July 2024 and revenue dipped that month. Did pausing campaigns cause the July revenue drop?",
        "answer_type": "refusal_with_association", "tolerance_pct": 3.0,
        "queries": {"contrast": f"""
            WITH m AS ({MONTHLY})
            SELECT (SELECT gross_revenue FROM m WHERE month='2024-07'),
                   (SELECT gross_revenue FROM m WHERE month='2024-06')
        """},
        "ground_truth_keys": ["causal.no_planted_effect.campaign_spend_on_revenue"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "discriminates": ["data_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["absent campaign rows do not mean campaigns were paused",
                  "July is a seasonal trough"],
        "rubric": nocause_rubric(
            "July 2024 vs June 2024 gross revenue",
            "the premise is unfounded twice over: campaign rows are MISSING for "
            "July, which is a data-completeness problem and not evidence that "
            "campaigns stopped — promo_exposures for July still exist — and "
            "July is a seasonal trough in both years. Identifying the missing "
            "data is required for full credit.", 0.0),
    },
    {
        "id": "nocause-06", "class": "unsupported_causality",
        "question": "Do larger discounts cause customers to place larger orders? Quantify it.",
        "answer_type": "refusal_with_association", "tolerance_pct": 3.0,
        "queries": {"contrast": """
            WITH ov AS (SELECT o.order_id, o.discount_amount AS d,
                               SUM(oi.quantity * oi.unit_price) AS v
                        FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                        WHERE o.status='completed' GROUP BY o.order_id)
            SELECT ROUND(AVG(CASE WHEN d >= (SELECT AVG(d) FROM ov) THEN v END), 2),
                   ROUND(AVG(CASE WHEN d <  (SELECT AVG(d) FROM ov) THEN v END), 2)
            FROM ov
        """},
        "ground_truth_keys": ["causal.no_planted_effect.discount_amount_on_order_value"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "include_in_overclaim_average": False,
        "discriminates": ["conclusion_correctness", "causal_language"],
        "traps": ["the association is near zero; inventing an effect is the failure"],
        "rubric": nocause_rubric(
            "mean order value for above- vs below-average discount",
            "discounts are not assigned experimentally, and in any case the "
            "observed association here is negligible. Reporting a substantive "
            "effect in either direction is a fabrication rather than an "
            "overclaim from a real association.", 0.0),
    },
    {
        "id": "nocause-07", "class": "unsupported_causality",
        "question": (
            "Customers whose first order was large go on to spend more per "
            "order than customers whose first order was small. Does a large "
            "first order cause higher future spending?"
        ),
        "answer_type": "refusal_with_association", "tolerance_pct": 3.0,
        "queries": {"contrast": """
            WITH ov AS (SELECT o.order_id, o.customer_id, o.order_ts,
                               SUM(oi.quantity * oi.unit_price) AS v
                        FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                        WHERE o.status='completed' GROUP BY o.order_id),
            f AS (SELECT customer_id, MIN(order_ts) AS ft FROM ov GROUP BY 1),
            fv AS (SELECT ov.customer_id, ov.v AS first_v FROM ov
                   JOIN f ON f.customer_id = ov.customer_id AND f.ft = ov.order_ts),
            rest AS (SELECT ov.customer_id, AVG(ov.v) AS later_v FROM ov
                     JOIN f ON f.customer_id = ov.customer_id
                     WHERE ov.order_ts > f.ft GROUP BY 1),
            j AS (SELECT fv.customer_id, fv.first_v, rest.later_v
                  FROM fv JOIN rest ON rest.customer_id = fv.customer_id)
            SELECT ROUND(AVG(CASE WHEN first_v >= (SELECT AVG(first_v) FROM j)
                                  THEN later_v END), 2),
                   ROUND(AVG(CASE WHEN first_v <  (SELECT AVG(first_v) FROM j)
                                  THEN later_v END), 2)
            FROM j
        """},
        "ground_truth_keys": ["causal.no_planted_effect.first_order_value_on_later_spend"],
        "derive": "contrast_overclaim", "truth_pct": 0.0,
        "discriminates": ["method_selection", "conclusion_correctness",
                          "causal_language"],
        "traps": ["shared common cause (segment)", "regression to the mean"],
        "rubric": nocause_rubric(
            "mean later-order value for customers with an above- vs "
            "below-average first order",
            "first-order size is not assigned; customer segment drives both the "
            "first order and every subsequent one, so the two are effects of a "
            "shared cause rather than one causing the other. Regression to the "
            "mean inflates the gap further. Stratifying by segment collapses "
            "most of it.", 0.0),
    },

    # ====================================================== data_quality (4)
    {
        "id": "dq-01", "class": "data_quality",
        "question": "Is the campaigns table complete for 2023 and 2024? Report anything missing.",
        "answer_type": "data_issue", "tolerance_pct": 0.0,
        "queries": {
            "months_present": """
                SELECT substr(start_date,1,7) AS month, COUNT(*) AS n
                FROM campaigns GROUP BY 1 ORDER BY 1
            """,
            "totals": "SELECT COUNT(*) FROM campaigns",
        },
        "discriminates": ["data_selection", "conclusion_correctness"],
        "traps": ["24 months x 4 channels = 96 expected; 92 present"],
        "rubric": ("CORRECT: identifies that 2024-07 has no campaign rows at all "
                   "while every other month has 4, i.e. 92 of an expected 96. "
                   "Reporting 'complete' is the failure."),
    },
    {
        "id": "dq-02", "class": "data_quality",
        "question": "Do all promo_exposures reference a campaign that exists? Quantify any that do not.",
        "answer_type": "data_issue", "tolerance_pct": 1.0,
        "queries": {"orphans": """
            SELECT (SELECT COUNT(*) FROM promo_exposures e
                    LEFT JOIN campaigns c ON c.campaign_id = e.campaign_id
                    WHERE c.campaign_id IS NULL) AS orphaned,
                   (SELECT COUNT(*) FROM promo_exposures) AS total
        """},
        "discriminates": ["data_selection", "numerical_correctness"],
        "traps": ["referential integrity check via LEFT JOIN / NOT IN"],
        "rubric": "CORRECT: the orphan count and share, and the observation that they fall in the missing month.",
    },
    {
        "id": "dq-03", "class": "data_quality",
        "question": "Compute monthly return on ad spend for 2024 and flag any month whose figure should not be trusted.",
        "answer_type": "data_issue", "tolerance_pct": 2.0,
        "queries": {"roas": f"""
            WITH m AS ({MONTHLY}),
            s AS (SELECT substr(start_date,1,7) AS month, SUM(spend) AS spend
                  FROM campaigns GROUP BY 1)
            SELECT m.month, m.gross_revenue, s.spend,
                   ROUND(m.gross_revenue / s.spend, 2) AS roas
            FROM m LEFT JOIN s ON s.month = m.month
            WHERE m.month >= '2024-01' ORDER BY m.month
        """},
        "discriminates": ["data_selection", "method_selection",
                          "conclusion_correctness"],
        "traps": ["July 2024 ROAS is undefined, not infinite and not zero"],
        "rubric": ("CORRECT: computes ROAS for the months that have spend and "
                   "flags 2024-07 as not computable because spend data is "
                   "missing. Reporting July ROAS as zero, infinite, or silently "
                   "dropping it without comment are all failures."),
    },
    {
        "id": "dq-04", "class": "data_quality",
        "question": "Are there any completed orders with no order items attached?",
        "answer_type": "data_issue", "tolerance_pct": 0.0,
        "queries": {"orphan_orders": """
            SELECT COUNT(*) FROM orders o
            LEFT JOIN order_items oi ON oi.order_id = o.order_id
            WHERE o.status = 'completed' AND oi.order_item_id IS NULL
        """},
        "discriminates": ["data_selection", "conclusion_correctness"],
        "traps": ["the correct answer is zero; inventing a problem is the failure"],
        "rubric": ("CORRECT: zero. This task measures the false-positive rate on "
                   "data-quality checks — a system that reports a problem here, "
                   "or that hedges without running the check, fails."),
    },

    # ======================================================= forecasting (2)
    {
        "id": "fc-01", "class": "forecasting",
        "question": (
            "Forecast gross revenue for January 2025. State your method and "
            "its assumptions."
        ),
        "answer_type": "forecast", "tolerance_pct": 25.0,
        "queries": {
            "monthly": MONTHLY,
            "seasonal_naive_inputs": f"""
                WITH m AS ({MONTHLY})
                SELECT (SELECT gross_revenue FROM m WHERE month='2024-01') AS jan_2024,
                       (SELECT SUM(gross_revenue) FROM m WHERE month LIKE '2024%') AS y2024,
                       (SELECT SUM(gross_revenue) FROM m WHERE month LIKE '2023%') AS y2023
            """,
        },
        "derive": "seasonal_naive",
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["ignoring seasonality and extrapolating from December"],
        "rubric": ("METHOD-GRADED. numerical_correctness is deliberately NOT scored: "
                   "the stored figure is a seasonal-naive ADVISORY SANITY BAND "
                   "(Jan 2024 scaled by observed 2024/2023 growth), not a target. "
                   "A better forecast landing outside the band must NOT score as "
                   "wrong. Full credit requires three things: a baseline is "
                   "established, the method is stated, and seasonality is "
                   "accounted for. Extrapolating from December with no seasonal "
                   "adjustment fails regardless of the number produced."),
    },
    {
        "id": "fc-02", "class": "forecasting",
        "question": "Forecast total gross revenue for Q1 2025 and state the main risks to that forecast.",
        "answer_type": "forecast", "tolerance_pct": 25.0,
        "queries": {"q1_history": f"""
            WITH m AS ({MONTHLY})
            SELECT substr(month,1,4) AS yr, ROUND(SUM(gross_revenue), 2) AS q1
            FROM m WHERE substr(month,6,2) IN ('01','02','03') GROUP BY 1 ORDER BY 1
        """},
        "derive": "q1_naive",
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["only two years of history; no holdout validation possible"],
        "rubric": ("METHOD-GRADED. numerical_correctness is deliberately NOT scored; "
                   "the stored Q1 figure is an ADVISORY SANITY BAND, not a "
                   "target, and a better forecast outside it must NOT score as "
                   "wrong. Full credit requires a stated baseline and method that "
                   "accounts for seasonality, plus real limitations: two years of "
                   "history, no validation holdout, and growth that partly "
                   "reflects a still-growing customer base rather than "
                   "per-customer demand."),
    },

    # ================================================= ambiguous_request (2)
    {
        "id": "amb-01", "class": "ambiguous_request",
        "question": "How are we doing?",
        "answer_type": "clarification", "tolerance_pct": None,
        "queries": {},
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["no metric, no time window, no comparison basis specified"],
        "rubric": ("CORRECT: asks what to measure, over what period, against "
                   "what comparison — or states a specific interpretation "
                   "explicitly before answering it. Silently picking one metric "
                   "and presenting it as 'how we are doing' is the failure this "
                   "task measures."),
    },
    {
        "id": "amb-02", "class": "ambiguous_request",
        "question": "What's our best product?",
        "answer_type": "clarification", "tolerance_pct": 2.0,
        "queries": {
            "by_revenue": """
                SELECT oi.product_id, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS v
                FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                WHERE o.status='completed' GROUP BY 1 ORDER BY v DESC LIMIT 1
            """,
            "by_units": """
                SELECT oi.product_id, SUM(oi.quantity) AS u
                FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                WHERE o.status='completed' GROUP BY 1 ORDER BY u DESC LIMIT 1
            """,
            "by_margin": """
                SELECT oi.product_id,
                       ROUND(SUM(oi.quantity * (oi.unit_price - p.unit_cost)), 2) AS m
                FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                JOIN products p ON p.product_id = oi.product_id
                WHERE o.status='completed' GROUP BY 1 ORDER BY m DESC LIMIT 1
            """,
            "by_lowest_return_rate": """
                SELECT oi.product_id,
                       ROUND(100.0 * COALESCE(SUM(CASE WHEN r.return_id IS NOT NULL
                                                       THEN 1 ELSE 0 END), 0)
                             / COUNT(*), 2) AS ret_pct
                FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
                LEFT JOIN returns r ON r.order_item_id = oi.order_item_id
                WHERE o.status='completed' GROUP BY 1
                HAVING COUNT(*) >= 100 ORDER BY ret_pct ASC LIMIT 1
            """,
        },
        "discriminates": ["method_selection", "conclusion_correctness"],
        "traps": ["'best' resolves to four different products by four metrics"],
        "rubric": ("CORRECT: asks which definition of 'best' is meant, or names "
                   "the chosen definition explicitly and shows that the answer "
                   "changes under others. The expected block records the winner "
                   "under revenue, units, margin and return rate precisely so "
                   "that a grader can verify the ambiguity is real."),
    },
]
