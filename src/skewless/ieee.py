"""Loader for the IEEE-CIS Fraud Detection data (Kaggle). REAL DATA.

The files are not in this repository and must never be committed (Kaggle
competition rules). To get them: sign in to Kaggle, open the "IEEE-CIS Fraud
Detection" competition, join it and accept its rules, then download
train_transaction.csv and train_identity.csv into data/ieee-cis/.

Mapping to the log schema, and what it does NOT support:
* event_time = TransactionDT, a relative offset in seconds from an unknown
  reference (not a real timestamp), so hour_of_day is an hour of that relative
  clock, not local time.
* card_id = card1..card6 joined. The fields are anonymized; this identifies a
  card-like group, not necessarily one card.
* device_id = DeviceInfo from the identity table (a device model string, e.g.
  "SM-G9650", present for a minority of rows): a weak entity, not a device.
* email_domain = P_emaildomain (purchaser email domain).
* amount_milli = TransactionAmt rounded to thousandths.
* There are no arrival times. The log is produced in TransactionDT order, so
  the real replay has no out-of-order or late events; lateness handling is only
  exercised on synthetic data.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

PRODUCT_CODES = {"W": 0, "H": 1, "C": 2, "S": 3, "R": 4}
REQUIRED = ("train_transaction.csv", "train_identity.csv")


def available(src_dir: str | Path) -> bool:
    return all((Path(src_dir) / f).exists() for f in REQUIRED)


def convert(src_dir: str | Path, out_dir: str | Path, threads: int = 4) -> dict:
    src, out = Path(src_dir), Path(out_dir)
    if not available(src):
        raise FileNotFoundError(f"need {REQUIRED} in {src}; see skewless/ieee.py for how to download them")
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}; SET memory_limit = '3GB'; SET preserve_insertion_order = true;")
    pc = " ".join(f"WHEN '{k}' THEN {v}" for k, v in PRODUCT_CODES.items())
    con.execute(f"""
        CREATE TABLE ev AS
        SELECT CAST(t.TransactionID AS VARCHAR) AS txn_id,
               CAST(t.TransactionDT AS BIGINT) AS event_time,
               CASE WHEN t.card1 IS NULL THEN NULL ELSE concat_ws('|', t.card1, coalesce(CAST(t.card2 AS VARCHAR), ''),
                    coalesce(CAST(t.card3 AS VARCHAR), ''), coalesce(t.card4, ''), coalesce(CAST(t.card5 AS VARCHAR), ''),
                    coalesce(t.card6, '')) END AS card_id,
               CAST(i.DeviceInfo AS VARCHAR) AS device_id,
               CAST(t.P_emaildomain AS VARCHAR) AS email_domain,
               CAST(round(t.TransactionAmt * 1000) AS BIGINT) AS amount_milli,
               CASE t.ProductCD {pc} ELSE 5 END AS product_code,
               CAST(t.isFraud AS TINYINT) AS is_fraud
        FROM read_csv('{(src / 'train_transaction.csv').as_posix()}', header=true) t
        LEFT JOIN read_csv('{(src / 'train_identity.csv').as_posix()}', header=true) i USING (TransactionID)
    """)
    con.execute(f"""COPY (SELECT txn_id, event_time, card_id, device_id, email_domain, amount_milli, product_code
                         FROM ev ORDER BY event_time, CAST(txn_id AS BIGINT))
                   TO '{(out / 'events.jsonl').as_posix()}' (FORMAT json)""")
    con.execute(f"COPY (SELECT txn_id, is_fraud, event_time FROM ev) TO '{(out / 'labels.parquet').as_posix()}' (FORMAT parquet)")
    n, fraud, rate, span = con.execute("SELECT count(*), sum(is_fraud), avg(is_fraud), max(event_time) - min(event_time) FROM ev").fetchone()
    summary = {
        "data_source": "ieee-cis",
        "files": list(REQUIRED),
        "transactions": int(n),
        "fraud_transactions": int(fraud),
        "fraud_rate": float(rate),
        "span_days": float(span) / 86400,
        "arrival_order": "TransactionDT order (no arrival times in the data)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
