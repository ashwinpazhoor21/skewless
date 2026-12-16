"""The transaction log record and its on-disk form (JSON lines, one record per line).

A log record is what the stream engine consumes from Kafka plus its offset.
Labels are never in the log: they live in a separate labels file keyed by
txn_id, so no feature can read a label by accident.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import duckdb

LOG_COLUMNS = {
    "offset": "BIGINT",
    "txn_id": "VARCHAR",
    "event_time": "BIGINT",
    "card_id": "VARCHAR",
    "device_id": "VARCHAR",
    "email_domain": "VARCHAR",
    "amount_milli": "BIGINT",
    "product_code": "BIGINT",
}
EVENT_FIELDS = [c for c in LOG_COLUMNS if c != "offset"]


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    n = 0
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def register_log(con: duckdb.DuckDBPyConnection, path: str | Path) -> None:
    """Expose a log JSONL file (records with offsets) as relation `log`."""
    cols = ", ".join(f"'{k}': '{v}'" for k, v in LOG_COLUMNS.items())
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW log AS SELECT * FROM read_json('{Path(path).as_posix()}', format='newline_delimited', columns={{{cols}}})"
    )
