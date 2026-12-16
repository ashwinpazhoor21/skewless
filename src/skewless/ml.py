"""Training sets, the leaky baseline join, and the LightGBM model.

The model is the workload, not the project: it exists to show what correct
and incorrect feature joins do to offline metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .compile import backfill_sql
from .spec import Spec

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 1.0,
    "metric": "average_precision",
    "num_threads": 4,  # shared machine
    "deterministic": True,
    "force_row_wise": True,
    "seed": 7,
    "verbosity": -1,
}


def naive_sql(spec: Spec, exclude_self: bool = False, table: str = "naive_features") -> str:
    """The leaky join a team writes first: aggregate each entity per tumbling
    window (group by entity, event_time // window) and join every row back to
    its own window. Each row then sees its own amount and every event later in
    the same window, and late arrivals are counted as if they had been there.
    exclude_self=True subtracts the row's own contribution, which isolates the
    part of the leak that comes from future events alone.
    Expects relation `log`; leaves table `table`."""
    parts = []
    joins = []
    for f in spec.features:
        val = "count(*)" if f.agg == "count" else "sum(amount_milli)"
        parts.append(
            f"CREATE OR REPLACE TEMP TABLE n_{f.name} AS SELECT {f.entity} AS k, event_time // {f.window_s} AS w, "
            f"CAST({val} AS BIGINT) AS v FROM log WHERE {f.entity} IS NOT NULL GROUP BY ALL;"
        )
        joins.append(f"LEFT JOIN n_{f.name} ON n_{f.name}.k = log.{f.entity} AND n_{f.name}.w = log.event_time // {f.window_s}")
    def col(f):
        if not exclude_self:
            return f"n_{f.name}.v AS {f.name}"
        own = "1" if f.agg == "count" else "log.amount_milli"
        return f"n_{f.name}.v - {own} AS {f.name}"

    cols = ", ".join(col(f) for f in spec.features)
    parts.append(f'CREATE OR REPLACE TEMP TABLE {table} AS SELECT log."offset", log.txn_id, {cols} FROM log {" ".join(joins)};')
    return "\n".join(parts)


def build_frames(spec: Spec, con: duckdb.DuckDBPyConnection, labels_path: str | Path,
                 naive_exclude_self: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (point-in-time frame, naive frame), aligned row for row, sorted by
    event_time. `con` must have relation `log` registered."""
    con.execute(backfill_sql(spec))
    con.execute(naive_sql(spec, exclude_self=naive_exclude_self))
    con.execute(f"CREATE OR REPLACE TEMP VIEW labels AS SELECT * FROM read_parquet('{Path(labels_path).as_posix()}')")
    raw = "l.amount_milli, (l.event_time % 86400) // 3600 AS hour_of_day, l.product_code"
    base = (
        f'SELECT l."offset", l.txn_id, l.event_time, {raw}, lab.is_fraud, {{cols}} '
        'FROM log l JOIN labels lab USING (txn_id) JOIN {tbl} f USING ("offset") ORDER BY l.event_time, l."offset"'
    )
    fcols = ", ".join(f"f.{n}" for n in spec.feature_names)
    pit = con.execute(base.format(cols=fcols, tbl="pit_features")).df()
    naive = con.execute(base.format(cols=fcols, tbl="naive_features")).df()
    assert (pit.txn_id.values == naive.txn_id.values).all()
    return pit, naive


@dataclass
class Split:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    cut_train: int
    cut_valid: int


def time_split(event_time: np.ndarray, train: float = 0.7, valid: float = 0.1) -> Split:
    """Split by event time, never at random: the model is always evaluated on a
    period after everything it was trained on, as it will be in production.
    A random split lets the model learn a fraud burst from its neighbours in
    the same hour and look better than it can be."""
    lo, hi = int(event_time.min()), int(event_time.max())
    c1 = lo + int((hi - lo) * train)
    c2 = lo + int((hi - lo) * (train + valid))
    return Split(event_time < c1, (event_time >= c1) & (event_time < c2), event_time >= c2, c1, c2)


def to_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].astype("float64").to_numpy()


def train(df: pd.DataFrame, cols: list[str], split: Split, max_rounds: int = 3000) -> lgb.Booster:
    X = to_matrix(df, cols)
    y = df.is_fraud.to_numpy()
    dtrain = lgb.Dataset(X[split.train], y[split.train], feature_name=cols, free_raw_data=False)
    dvalid = lgb.Dataset(X[split.valid], y[split.valid], reference=dtrain)
    return lgb.train(
        LGB_PARAMS, dtrain, num_boost_round=max_rounds, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def export_for_engine(booster: lgb.Booster, path: str | Path) -> None:
    Path(path).write_text(json.dumps(booster.dump_model(num_iteration=booster.best_iteration)))
