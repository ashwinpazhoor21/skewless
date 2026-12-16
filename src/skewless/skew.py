"""Skew checker: compare, value by value, what the live path served with what
the point-in-time backfill computes from the same log.

A mismatch is any (record, feature) where the two differ, including one side
NULL and the other not. There is no tolerance: values are integers (counts,
sums of integer milli-units), so any difference is a real disagreement.
The check also accounts for every record: missing from the served output,
served but not in the log, or served twice with different values (a replay
after a crash may serve a record twice; identical repeats are fine).
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from .compile import backfill_sql
from .spec import Spec


def _served_view(con: duckdb.DuckDBPyConnection, spec: Spec, served_path: str | Path, with_score: bool) -> None:
    cols = {"offset": "BIGINT", "txn_id": "VARCHAR", "accepted": "BOOLEAN"}
    cols.update({n: "BIGINT" for n in spec.feature_names})
    if with_score:
        cols.update({"raw": "DOUBLE", "score": "DOUBLE"})
    colspec = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW served_raw AS SELECT * FROM read_json('{Path(served_path).as_posix()}', "
        f"format='newline_delimited', columns={{{colspec}}})"
    )


def check(spec: Spec, con: duckdb.DuckDBPyConnection, served_path: str | Path, max_examples: int = 10) -> dict:
    """`con` must already have relation `log` registered."""
    con.execute(backfill_sql(spec))
    _served_view(con, spec, served_path, with_score=False)
    feats = spec.feature_names
    all_cols = ", ".join(['"offset"', "txn_id", "accepted"] + feats)
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731

    con.execute(f"CREATE OR REPLACE TEMP TABLE served_distinct AS SELECT DISTINCT {all_cols} FROM served_raw")
    n_served_lines = q("SELECT count(*) FROM served_raw")
    conflicting = q('SELECT count(*) FROM (SELECT "offset" FROM served_distinct GROUP BY "offset" HAVING count(*) > 1)')
    con.execute('CREATE OR REPLACE TEMP TABLE served AS SELECT * FROM served_distinct QUALIFY row_number() OVER (PARTITION BY "offset" ORDER BY txn_id) = 1')
    n_log = q("SELECT count(*) FROM pit_features")
    n_served = q("SELECT count(*) FROM served")
    missing = q('SELECT count(*) FROM pit_features p ANTI JOIN served s USING ("offset")')
    extra = q('SELECT count(*) FROM served s ANTI JOIN pit_features p USING ("offset")')

    sel = ", ".join(["p.txn_id AS p_txn_id", "s.txn_id AS s_txn_id", "p.accepted AS p_accepted", "s.accepted AS s_accepted"]
                    + [f"p.{n} AS p_{n}, s.{n} AS s_{n}" for n in feats])
    con.execute(f'CREATE OR REPLACE TEMP TABLE pairs AS SELECT "offset", {sel} FROM pit_features p JOIN served s USING ("offset")')
    per_feature = {
        n: q(f"SELECT count(*) FROM pairs WHERE p_{n} IS DISTINCT FROM s_{n}") for n in feats
    }
    txn_mismatch = q("SELECT count(*) FROM pairs WHERE p_txn_id IS DISTINCT FROM s_txn_id")
    accepted_mismatch = q("SELECT count(*) FROM pairs WHERE p_accepted IS DISTINCT FROM s_accepted")
    compared = q("SELECT count(*) FROM pairs") * len(feats)
    non_null = sum(q(f"SELECT count(p_{n}) FROM pairs") for n in feats)
    any_diff = " OR ".join(f"p_{n} IS DISTINCT FROM s_{n}" for n in feats)
    examples = (
        con.execute(f'SELECT "offset", {", ".join(f"p_{n} AS backfill_{n}, s_{n} AS served_{n}" for n in feats)} '
                    f'FROM pairs WHERE {any_diff} ORDER BY "offset" LIMIT {max_examples}')
        .df()
        .to_dict("records")
    )
    late = q("SELECT count(*) FROM pit_features WHERE NOT accepted")
    total = sum(per_feature.values())
    return {
        "records_in_log": n_log,
        "served_lines": n_served_lines,
        "records_served": n_served,
        "identical_repeats": n_served_lines - n_served - conflicting,
        "conflicting_repeats": conflicting,
        "missing_from_served": missing,
        "served_not_in_log": extra,
        "txn_id_mismatches": txn_mismatch,
        "accepted_flag_mismatches": accepted_mismatch,
        "too_late_records": late,
        "feature_values_compared": compared,
        "feature_values_non_null": non_null,
        "mismatches_by_feature": per_feature,
        "mismatches_total": total,
        "examples": examples,
        "zero_skew": total == 0 and missing == 0 and extra == 0 and conflicting == 0 and txn_mismatch == 0 and accepted_mismatch == 0,
    }
