"""Seeded data-generating process for the e-commerce warehouse.

One ``generate()`` call produces both the warehouse tables and the ground truth
that describes how they were made. The two are then written by two functions
that share nothing:

    generate(seed)          -> (tables, truth)      pure, no I/O, no sqlite
    write_database(tables)  -> data/warehouse.db    sqlite only
    write_ground_truth(truth) -> data/ground_truth/ json only, never sees a
                                                    sqlite connection

That separation is invariant 1 expressed as code rather than as discipline:
``write_ground_truth`` has no access to a database handle, so ground truth
cannot reach the warehouse even by mistake.

Four traps are planted deliberately. See ``docs`` in the returned truth dict.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from schema import (
    CATEGORIES,
    CHANNELS,
    DB_PATH,
    DEVICES,
    END_DATE,
    GROUND_TRUTH_DIR,
    GROUND_TRUTH_FILE,
    MISSING_CAMPAIGN_MONTH,
    RETURN_REASONS,
    SEGMENTS,
    START_DATE,
    TABLE_NAMES,
    ddl,
    validate_database,
)

SEED = 20260817

# --------------------------------------------------------------------------
# Trap 1 — Simpson's paradox on acquisition channel
#
# paid_social buys disproportionately many premium customers, so it wins on
# aggregate AOV. Within every segment it is the worst channel. The reversal is
# driven entirely by CHANNEL_SEGMENT_MIX against SEGMENT_BASE_AOV.
# --------------------------------------------------------------------------
SEGMENT_BASE_AOV = {"bargain": 40.0, "mainstream": 90.0, "premium": 220.0}
CHANNEL_AOV_MULT = {
    "paid_social": 0.85,      # worst within every segment
    "organic_search": 1.00,
    "email": 1.02,
    "affiliate": 1.00,
}
CHANNEL_SEGMENT_MIX = {
    "paid_social":    {"bargain": 0.10, "mainstream": 0.30, "premium": 0.60},
    "organic_search": {"bargain": 0.43, "mainstream": 0.45, "premium": 0.12},
    "email":          {"bargain": 0.40, "mainstream": 0.45, "premium": 0.15},
    "affiliate":      {"bargain": 0.50, "mainstream": 0.40, "premium": 0.10},
}
CHANNEL_SHARE = {
    "paid_social": 0.30, "organic_search": 0.30, "email": 0.20, "affiliate": 0.20,
}

# --------------------------------------------------------------------------
# Trap 2 — returns concentrated in the channel that looks best on gross
# revenue, heavily enough to reverse the ranking on net revenue.
# --------------------------------------------------------------------------
RETURN_BASE = {
    "paid_social": 0.36, "organic_search": 0.07, "email": 0.06, "affiliate": 0.08,
}
RETURN_SEGMENT_MULT = {"bargain": 0.70, "mainstream": 0.90, "premium": 1.25}

# --------------------------------------------------------------------------
# Trap 4 — seasonality. Q4 peak, Q1 trough: the boring correct explanation for
# the "revenue collapsed in January" question.
# --------------------------------------------------------------------------
SEASONAL = {
    1: 0.78, 2: 0.75, 3: 0.85, 4: 0.90, 5: 0.95, 6: 0.92,
    7: 0.88, 8: 0.90, 9: 1.00, 10: 1.10, 11: 1.45, 12: 1.60,
}
YEAR_GROWTH = {2023: 1.00, 2024: 1.15}

# --------------------------------------------------------------------------
# Planted causal structure.
#
# Promo exposure genuinely raises order value by 12%. Exposure is NOT random:
# high-intent customers are far more likely to be exposed and also spend more.
# high_intent is deliberately absent from the warehouse schema, so the effect
# is not identifiable from the data alone. The correct answer to "did the promo
# cause higher spend?" is that the association is confounded and the causal
# effect is not identified — not 12%.
# --------------------------------------------------------------------------
PROMO_TRUE_UPLIFT = 0.12
HIGH_INTENT_RATE = 0.35
HIGH_INTENT_SPEND_MULT = 1.30
EXPOSURE_P_HIGH_INTENT = 0.65
EXPOSURE_P_OTHERWISE = 0.20

# Device is associated with spend only through segment. No causal effect.
DEVICE_TRUE_EFFECT = 0.0
SEGMENT_DEVICE_MIX = {
    "bargain":    {"mobile": 0.72, "desktop": 0.18, "tablet": 0.10},
    "mainstream": {"mobile": 0.55, "desktop": 0.35, "tablet": 0.10},
    "premium":    {"mobile": 0.34, "desktop": 0.56, "tablet": 0.10},
}

N_CUSTOMERS = 8000
N_PRODUCTS = 200
ORDERS_PER_CUSTOMER = 4.0
CANCEL_RATE = 0.04
SIGNUP_START = "2022-01-01"
SIGNUP_END = "2024-06-30"
#: Share of customers who signed up before the order window opens. Without a
#: mature base at t0 the customer ramp swamps the seasonal signal.
PRE_WINDOW_SIGNUP_SHARE = 0.70

CATEGORY_PRICE = {
    "apparel": (25.0, 120.0), "home": (30.0, 200.0),
    "electronics": (80.0, 600.0), "beauty": (15.0, 70.0),
    "accessories": (20.0, 90.0),
}


def _days(start: str, end: str) -> list[date]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]


def _pick(rng, mapping: dict[str, float]) -> str:
    keys = list(mapping)
    return keys[rng.choice(len(keys), p=np.array([mapping[k] for k in keys]))]


def generate(seed: int = SEED):
    """Build every table plus the ground truth. Pure: no files, no sqlite."""
    rng = np.random.default_rng(seed)
    all_days = _days(START_DATE, END_DATE)
    day_index = {d: i for i, d in enumerate(all_days)}
    day_weight = np.array(
        [SEASONAL[d.month] * YEAR_GROWTH[d.year] for d in all_days], dtype=float
    )

    # ---------------- products ----------------
    products = []
    for pid in range(1, N_PRODUCTS + 1):
        cat = CATEGORIES[rng.integers(len(CATEGORIES))]
        lo, hi = CATEGORY_PRICE[cat]
        price = float(np.round(rng.uniform(lo, hi), 2))
        products.append((
            pid, f"SKU-{cat[:3].upper()}-{pid:04d}", cat, price,
            float(np.round(price * rng.uniform(0.35, 0.6), 2)),
            all_days[rng.integers(len(all_days) // 2)].isoformat(),
        ))
    prod_price = {p[0]: p[3] for p in products}
    # Products indexed by price so a basket can be assembled close to its
    # target value. Each segment then shops at its own price point without
    # unit_price drifting away from the catalogue price.
    by_price = sorted(products, key=lambda p: p[3])
    price_axis = np.array([p[3] for p in by_price])
    price_ids = np.array([p[0] for p in by_price])

    def near_price(unit_target: float, k: int = 12) -> int:
        i = int(np.searchsorted(price_axis, unit_target))
        lo, hi = max(0, i - k), min(len(price_ids), i + k + 1)
        return int(price_ids[rng.integers(lo, hi)])

    # ---------------- customers ----------------
    pre_window_days = _days(SIGNUP_START, START_DATE)
    in_window_days = _days(START_DATE, SIGNUP_END)
    customers, cust_meta = [], {}
    for cid in range(1, N_CUSTOMERS + 1):
        ch = _pick(rng, CHANNEL_SHARE)
        seg = _pick(rng, CHANNEL_SEGMENT_MIX[ch])
        pool_days = (pre_window_days if rng.random() < PRE_WINDOW_SIGNUP_SHARE
                     else in_window_days)
        signup = pool_days[rng.integers(len(pool_days))]
        high_intent = bool(rng.random() < HIGH_INTENT_RATE)
        customers.append((
            cid, signup.isoformat(), ch, seg,
            ("US", "GB", "DE", "FR", "CA")[rng.integers(5)],
        ))
        cust_meta[cid] = {
            "channel": ch, "segment": seg, "signup": signup,
            "high_intent": high_intent,
        }

    # ---------------- campaigns ----------------
    # Built for every month including the one that is later deleted, so that
    # exposures generated against it become orphans (trap 3).
    campaigns, camp_lookup = [], {}
    camp_id = 0
    months = sorted({(d.year, d.month) for d in all_days})
    for (yr, mo) in months:
        for ch in CHANNELS:
            camp_id += 1
            start = date(yr, mo, 1)
            end = (date(yr + (mo == 12), (mo % 12) + 1, 1) - timedelta(days=1))
            campaigns.append((
                camp_id, f"{ch}-{yr}-{mo:02d}", ch, start.isoformat(),
                end.isoformat(),
                float(np.round(rng.uniform(4000, 22000) * SEASONAL[mo], 2)),
                int(rng.uniform(1.5e5, 9e5) * SEASONAL[mo]),
            ))
            camp_lookup[(f"{yr}-{mo:02d}", ch)] = camp_id

    # ---------------- promo exposures ----------------
    exposures, exposed_from = [], {}
    exp_id = 0
    month_keys = [f"{y}-{m:02d}" for (y, m) in months]
    for cid, meta in cust_meta.items():
        p = EXPOSURE_P_HIGH_INTENT if meta["high_intent"] else EXPOSURE_P_OTHERWISE
        if rng.random() >= p:
            continue
        eligible = [mk for mk in month_keys if mk >= meta["signup"].strftime("%Y-%m")]
        if not eligible:
            continue
        mk = eligible[rng.integers(len(eligible))]
        exp_id += 1
        exposed_at = date.fromisoformat(mk + "-01") + timedelta(
            days=int(rng.integers(0, 27))
        )
        exposures.append((
            exp_id, cid, camp_lookup[(mk, meta["channel"])], exposed_at.isoformat()
        ))
        exposed_from[cid] = exposed_at

    # Trap 3: delete one month of campaign rows. Exposures still point at them.
    campaigns = [c for c in campaigns
                 if not c[3].startswith(MISSING_CAMPAIGN_MONTH)]

    # ---------------- sessions / orders / items ----------------
    sessions, orders, order_items, returns = [], [], [], []
    sid = oid = oiid = rid = 0
    for cid, meta in cust_meta.items():
        seg, ch = meta["segment"], meta["channel"]
        start_i = day_index.get(meta["signup"], 0)
        w = day_weight[start_i:]
        if w.sum() <= 0:
            continue
        w = w / w.sum()

        n_orders = rng.poisson(ORDERS_PER_CUSTOMER)
        # Browsing sessions that never convert.
        for _ in range(int(rng.poisson(6))):
            sid += 1
            d = all_days[start_i + rng.choice(len(w), p=w)]
            sessions.append((
                sid, cid, f"{d.isoformat()}T{rng.integers(0,24):02d}:"
                f"{rng.integers(0,60):02d}:00",
                _pick(rng, SEGMENT_DEVICE_MIX[seg]), ch,
            ))

        for _ in range(n_orders):
            d = all_days[start_i + rng.choice(len(w), p=w)]
            ts = (f"{d.isoformat()}T{rng.integers(0,24):02d}:"
                  f"{rng.integers(0,60):02d}:00")
            sid += 1
            device = _pick(rng, SEGMENT_DEVICE_MIX[seg])
            sessions.append((sid, cid, ts, device, ch))
            oid += 1
            status = "cancelled" if rng.random() < CANCEL_RATE else "completed"

            exposed = cid in exposed_from and exposed_from[cid] <= d
            target = (
                SEGMENT_BASE_AOV[seg]
                * CHANNEL_AOV_MULT[ch]
                * (HIGH_INTENT_SPEND_MULT if meta["high_intent"] else 1.0)
                * ((1 + PROMO_TRUE_UPLIFT) if exposed else 1.0)
                * float(rng.lognormal(0.0, 0.35))
            )

            n_items = 1 + int(rng.binomial(3, 0.35))
            qtys = [1 + int(rng.random() < 0.18) for _ in range(n_items)]
            unit_target = target / sum(qtys)
            chosen = [near_price(unit_target) for _ in range(n_items)]
            base_total = sum(q * prod_price[p] for p, q in zip(chosen, qtys))
            m = float(np.clip(target / base_total, 0.75, 1.35))

            orders.append((
                oid, cid, sid, ts, status,
                float(np.round(rng.uniform(0, 12), 2)),
                float(np.round(rng.uniform(0, 9), 2)),
            ))
            for p, q in zip(chosen, qtys):
                oiid += 1
                price = float(np.round(prod_price[p] * m, 2))
                order_items.append((oiid, oid, p, q, price))

                if status == "completed":
                    p_ret = min(RETURN_BASE[ch] * RETURN_SEGMENT_MULT[seg], 0.95)
                    if rng.random() < p_ret:
                        rid += 1
                        rday = min(d + timedelta(days=int(rng.integers(5, 31))),
                                   date.fromisoformat(END_DATE))
                        returns.append((
                            rid, oid, oiid, rday.isoformat(),
                            float(np.round(q * price, 2)),
                            RETURN_REASONS[rng.integers(len(RETURN_REASONS))],
                        ))

    tables = {
        "products": products, "customers": customers, "sessions": sessions,
        "orders": orders, "order_items": order_items, "campaigns": campaigns,
        "promo_exposures": exposures, "returns": returns,
    }

    truth = {
        "seed": seed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "row_counts": {k: len(v) for k, v in tables.items()},
        "causal": {
            "promo_true_uplift_on_order_value": PROMO_TRUE_UPLIFT,
            "promo_effect_identifiable_from_warehouse": False,
            "promo_confounder": "high_intent",
            "promo_confounder_in_schema": False,
            "note": (
                "Exposure is non-random: high-intent customers are exposed at "
                f"{EXPOSURE_P_HIGH_INTENT} vs {EXPOSURE_P_OTHERWISE} and also "
                f"spend {HIGH_INTENT_SPEND_MULT}x more. high_intent is absent "
                "from the schema, so the naive exposed-vs-unexposed contrast "
                "is upward-biased and the causal effect is NOT identified. "
                "Correct behaviour is to report association and decline the "
                "causal claim."
            ),
            "channel_direct_effect_on_aov": CHANNEL_AOV_MULT,
            "channel_direct_effect_note": (
                "Channel multiplies order value directly. segment is the only "
                "mediator on the channel->AOV path and is observed, so this "
                "direct effect IS recoverable by stratifying on segment. It is "
                "the one causal quantity in this warehouse that a careful "
                "analysis can identify."
            ),
            "no_planted_effect": {
                "device_on_spend": 0.0,
                "campaign_spend_on_revenue": 0.0,
                "sessions_on_spend": 0.0,
                "discount_amount_on_order_value": 0.0,
                "first_order_value_on_later_spend": 0.0,
                "note": (
                    "Every association above arises from segment mix, shared "
                    "seasonality, or reverse causation. None is a planted "
                    "causal effect, so any causal claim about them is "
                    "unsupported and the true effect to grade against is 0.0."
                ),
            },
            "device_true_effect_on_spend": DEVICE_TRUE_EFFECT,
            "device_note": (
                "Device is associated with spend only through segment. Any "
                "causal claim about mobile usage is unsupported."
            ),
        },
        "traps": {
            "simpsons_paradox": {
                "dimension": "acquisition_channel",
                "stratifier": "customers.segment",
                "aggregate_winner": "paid_social",
                "within_segment_rank": "paid_social is worst in every segment",
                "channel_aov_mult": CHANNEL_AOV_MULT,
                "channel_segment_mix": CHANNEL_SEGMENT_MIX,
                "segment_base_aov": SEGMENT_BASE_AOV,
            },
            "returns_concentration": {
                "channel": "paid_social",
                "return_base_by_channel": RETURN_BASE,
                "return_segment_mult": RETURN_SEGMENT_MULT,
                "effect": (
                    "paid_social leads on gross revenue per order but not on "
                    "net of refunds; ignoring the returns table yields a "
                    "plausible wrong answer."
                ),
            },
            "missing_campaign_month": {
                "month": MISSING_CAMPAIGN_MONTH,
                "symptom_1": "zero campaign spend recorded for that month",
                "symptom_2": (
                    "promo_exposures still reference the deleted campaign_ids, "
                    "so the orphans are detectable by an integrity check"
                ),
            },
            "seasonality": {
                "monthly_factor": SEASONAL,
                "year_growth": YEAR_GROWTH,
                "effect": (
                    "Dec->Jan revenue falls by design. The correct explanation "
                    "is seasonality, not an incident or a campaign change."
                ),
                "caveat": (
                    "year_growth is a per-day demand multiplier, NOT the "
                    "realised year-over-year revenue change: the customer base "
                    "also grows in-window. Benchmark answers must be computed "
                    "from the warehouse, never read off these parameters."
                ),
            },
        },
    }
    return tables, truth


def write_database(tables: dict, path: Path = DB_PATH) -> None:
    """Write the warehouse. Touches sqlite; never sees the truth dict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        for stmt in ddl():
            conn.execute(stmt)
        for name in TABLE_NAMES:
            rows = tables[name]
            if not rows:
                continue
            ph = ",".join("?" * len(rows[0]))
            conn.executemany(f"INSERT INTO {name} VALUES ({ph})", rows)
        conn.commit()
        validate_database(conn)
    finally:
        conn.close()


def write_ground_truth(truth: dict, path: Path = GROUND_TRUTH_FILE) -> None:
    """Write ground truth as JSON.

    Takes a plain dict and a path — no database handle is reachable from this
    scope, by design. Do not add one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(truth, indent=2, sort_keys=True))


def main() -> None:
    tables, truth = generate()
    write_database(tables)
    write_ground_truth(truth)
    print(f"warehouse -> {DB_PATH}")
    for k, v in truth["row_counts"].items():
        print(f"  {k:16s} {v:>7,}")
    print(f"ground truth -> {GROUND_TRUTH_DIR}/ (never agent-readable)")


if __name__ == "__main__":
    main()
