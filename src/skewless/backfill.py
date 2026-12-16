"""Run the compiled point-in-time backfill over a log with DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .compile import backfill_sql
from .logio import register_log
from .spec import Spec


def connect(threads: int = 4, memory_limit: str = "2GB") -> duckdb.DuckDBPyConnection:
    # Modest limits: this machine is shared with other workloads.
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}; SET memory_limit = '{memory_limit}'; SET preserve_insertion_order = true;")
    return con


def run(spec: Spec, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Expects relation `log` in `con`. Returns one row per log record."""
    con.execute(backfill_sql(spec))
    return con.execute("SELECT * FROM pit_features ORDER BY \"offset\"").df()


def run_file(spec: Spec, log_path: str | Path, out_parquet: str | Path | None = None) -> pd.DataFrame:
    con = connect()
    register_log(con, log_path)
    con.execute(backfill_sql(spec))
    if out_parquet:
        con.execute(f"COPY (SELECT * FROM pit_features ORDER BY \"offset\") TO '{Path(out_parquet).as_posix()}' (FORMAT parquet)")
    return con.execute("SELECT * FROM pit_features ORDER BY \"offset\"").df()


def run_records(spec: Spec, records: list[dict]) -> pd.DataFrame:
    con = connect(threads=1)
    df = pd.DataFrame.from_records(records)
    for col in ("card_id", "device_id", "email_domain"):
        if col not in df:
            df[col] = None
    con.register("log_df", df)
    con.execute(
        "CREATE OR REPLACE TEMP VIEW log AS SELECT CAST(\"offset\" AS BIGINT) AS \"offset\", CAST(txn_id AS VARCHAR) AS txn_id, "
        "CAST(event_time AS BIGINT) AS event_time, CAST(amount_milli AS BIGINT) AS amount_milli, "
        "CAST(card_id AS VARCHAR) AS card_id, CAST(device_id AS VARCHAR) AS device_id, CAST(email_domain AS VARCHAR) AS email_domain FROM log_df"
    )
    return run(spec, con)
