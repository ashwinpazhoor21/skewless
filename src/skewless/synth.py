"""Seeded synthetic card-transaction generator. SYNTHETIC DATA, NOT REAL.

It exists so the engine can be built and tested before the IEEE-CIS files are
downloaded, and it models the things that make point-in-time features hard,
not the true statistics of fraud:

* repeat entities: card activity is heavy-tailed (lognormal rates), devices are
  shared by a few cards, and one email domain carries ~40% of traffic (a hot key);
* fraud near 3% of transactions, arriving in bursts on a compromised card:
  optional small "card testing" charges, then several larger ones within
  minutes to hours, often from a device reused across many victims and from
  riskier email domains. Legitimate cards also have short shopping sessions, so
  velocity alone is not a perfect signal;
* late and out-of-order arrival: most events arrive within seconds, ~7% arrive
  10 s to 4 min late (out of order but within the 300 s allowed lateness), and
  ~1% arrive 10 min to 2 h late (behind the watermark).

Every result computed from this data is labeled synthetic. Model metrics on
it measure how this generator was written, not how fraud behaves.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DAY = 86_400

EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com", "aol.com",
                 "comcast.net", "att.net", "anonymous.com", "protonmail.com", "mail.com", "live.com"]
LEGIT_EMAIL_P = [0.39, 0.15, 0.09, 0.07, 0.07, 0.05, 0.05, 0.04, 0.05, 0.005, 0.005, 0.03]
FRAUD_EMAIL_P = [0.30, 0.10, 0.08, 0.07, 0.02, 0.02, 0.01, 0.01, 0.20, 0.08, 0.08, 0.03]
# Relative activity by hour of day (legit traffic is daytime-heavy, fraud less so).
LEGIT_HOURS = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.5, 1, 2, 3.5, 4.5, 5, 5.5, 6, 6, 5.5, 5.5, 5.5, 6, 6, 5.5, 4.5, 3.5, 2.5, 1.5])
FRAUD_HOURS = np.array([3, 3, 3.5, 3.5, 3, 2.5, 2, 2, 2, 2.5, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3])
LEGIT_PRODUCT_P = [0.60, 0.15, 0.10, 0.10, 0.05]
FRAUD_PRODUCT_P = [0.35, 0.30, 0.10, 0.10, 0.15]


@dataclass(frozen=True)
class SynthConfig:
    seed: int = 7
    days: int = 90
    n_cards: int = 40_000
    card_rate_median_per_day: float = 0.09
    card_rate_sigma: float = 1.0
    session_prob: float = 0.08
    fraud_rate: float = 0.03
    fraud_device_pool: int = 300
    p_out_of_order: float = 0.07
    p_too_late: float = 0.01


def _hour_times(rng, n, days, weights):
    day = rng.integers(0, days, n)
    hour = rng.choice(24, size=n, p=weights / weights.sum())
    return day * DAY + hour * 3600 + rng.integers(0, 3600, n)


def generate(cfg: SynthConfig = SynthConfig()) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (events in arrival order, labels, summary). Deterministic in cfg.seed."""
    rng = np.random.default_rng(cfg.seed)
    C = cfg.n_cards
    # --- cards: activity, spend level, email domain, devices (households share some)
    rate = np.clip(rng.lognormal(np.log(cfg.card_rate_median_per_day), cfg.card_rate_sigma, C), 0.003, 6.0)
    spend = rng.lognormal(np.log(35.0), 0.6, C)
    card_email = rng.choice(len(EMAIL_DOMAINS), size=C, p=LEGIT_EMAIL_P)
    n_dev = int(C * 0.9)
    dev_a = rng.integers(0, n_dev, C)
    dev_b = np.where(rng.random(C) < 0.3, rng.integers(0, n_dev, C), dev_a)

    # --- legitimate transactions
    counts = rng.poisson(rate * cfg.days)
    card = np.repeat(np.arange(C), counts)
    t = _hour_times(rng, card.size, cfg.days, LEGIT_HOURS)
    # short legit shopping sessions: 1-3 follow-ups 2-20 min apart
    lead = rng.random(card.size) < cfg.session_prob
    k = rng.integers(1, 4, lead.sum())
    s_card = np.repeat(card[lead], k)
    s_t = np.repeat(t[lead], k) + np.concatenate([np.cumsum(rng.integers(120, 1200, kk)) for kk in k]) if k.size else np.array([], dtype=np.int64)
    card = np.concatenate([card, s_card])
    t = np.concatenate([t, s_t])
    n_legit = card.size
    legit = pd.DataFrame({
        "card": card,
        "event_time": t,
        "device": np.where(rng.random(n_legit) < 0.5, dev_a[card], dev_b[card]).astype(np.int64),
        "email": card_email[card],
        "amount": spend[card] * rng.lognormal(0.0, 0.7, n_legit),
        "product_code": rng.choice(5, size=n_legit, p=LEGIT_PRODUCT_P),
        "is_fraud": 0,
    })

    # --- fraud episodes until fraud is cfg.fraud_rate of all transactions
    target = int(round(cfg.fraud_rate / (1 - cfg.fraud_rate) * n_legit))
    pool_w = 1.0 / np.arange(1, cfg.fraud_device_pool + 1)  # Zipf-like reuse of ring devices
    pool_w /= pool_w.sum()
    rows = []
    n_fraud = 0
    next_fresh_device = n_dev + cfg.fraud_device_pool
    while n_fraud < target:
        victim = int(rng.integers(0, C))
        t0 = int(_hour_times(rng, 1, cfg.days, FRAUD_HOURS)[0])
        if rng.random() < 0.6:
            device = n_dev + int(rng.choice(cfg.fraud_device_pool, p=pool_w))
        else:
            device, next_fresh_device = next_fresh_device, next_fresh_device + 1
        email = int(card_email[victim]) if rng.random() < 0.5 else int(rng.choice(len(EMAIL_DOMAINS), p=FRAUD_EMAIL_P))
        n_test = int(rng.integers(0, 4))
        n_big = 1 + int(rng.poisson(2.5))
        tt = t0
        for i in range(n_test + n_big):
            if i > 0:
                tt += int(rng.integers(30, 300)) if i <= n_test else int(rng.exponential(600)) + 20
            amount = rng.uniform(0.5, 5.0) if i < n_test else rng.lognormal(np.log(180.0), 0.8)
            rows.append((victim, tt, device, email, amount, int(rng.choice(5, p=FRAUD_PRODUCT_P)), 1))
            n_fraud += 1
    fraud = pd.DataFrame(rows, columns=["card", "event_time", "device", "email", "amount", "product_code", "is_fraud"])

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df[df.event_time < cfg.days * DAY].copy()
    df["amount_milli"] = np.maximum(1, np.round(df.amount * 1000)).astype(np.int64)
    df = df.sort_values(["event_time", "card", "amount_milli"], kind="stable").reset_index(drop=True)
    df["txn_id"] = [f"S{i:07d}" for i in range(len(df))]

    # --- arrival: in order within seconds, some out of order, some too late
    n = len(df)
    u = rng.random(n)
    delay = rng.geometric(0.6, n) - 1
    ooo = u < cfg.p_out_of_order
    late = (u >= cfg.p_out_of_order) & (u < cfg.p_out_of_order + cfg.p_too_late)
    delay[ooo] = rng.integers(10, 240, ooo.sum())
    delay[late] = rng.integers(600, 7200, late.sum())
    df["arrival_time"] = df.event_time + delay
    df = df.sort_values(["arrival_time", "event_time", "txn_id"], kind="stable").reset_index(drop=True)

    events = pd.DataFrame({
        "txn_id": df.txn_id,
        "event_time": df.event_time.astype(np.int64),
        "card_id": "c" + df.card.astype(str),
        "device_id": "d" + df.device.astype(str),
        "email_domain": [EMAIL_DOMAINS[i] for i in df.email],
        "amount_milli": df.amount_milli,
        "product_code": df.product_code.astype(np.int64),
    })
    labels = pd.DataFrame({"txn_id": df.txn_id, "is_fraud": df.is_fraud.astype(np.int8),
                           "event_time": df.event_time, "arrival_time": df.arrival_time})
    per_card = events.card_id.value_counts()
    summary = {
        "data_source": "synthetic",
        "generator": "skewless.synth",
        "config": asdict(cfg),
        "transactions": int(n),
        "fraud_transactions": int(df.is_fraud.sum()),
        "fraud_rate": float(df.is_fraud.mean()),
        "out_of_order_fraction_configured": cfg.p_out_of_order,
        "too_late_fraction_configured": cfg.p_too_late,
        "cards_with_transactions": int(per_card.size),
        "cards_with_2plus_transactions": int((per_card >= 2).sum()),
        "max_transactions_per_card": int(per_card.max()),
        "top_email_domain_share": float(events.email_domain.value_counts(normalize=True).iloc[0]),
        "span_days": cfg.days,
    }
    return events, labels, summary


def write(cfg: SynthConfig, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events, labels, summary = generate(cfg)
    # JSON lines in arrival order: this is what gets produced to Kafka.
    with open(out / "events.jsonl", "w") as fh:
        for rec in events.to_dict("records"):
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    duckdb.from_df(labels).write_parquet(str(out / "labels.parquet"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
