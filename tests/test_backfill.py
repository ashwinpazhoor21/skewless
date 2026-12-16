import math

import pandas as pd
import pytest

from skewless import backfill, oracle
from tests.conftest import random_log


def _as_dict(df, names):
    out = {}
    for row in df.to_dict("records"):
        out[int(row["offset"])] = {
            n: (None if row[n] is None or (isinstance(row[n], float) and math.isnan(row[n])) else int(row[n])) for n in names
        }
    return out


@pytest.mark.parametrize("seed", range(12))
def test_compiled_sql_matches_bruteforce_definition(small_spec, seed):
    log = random_log(seed)
    got = _as_dict(backfill.run_records(small_spec, log), small_spec.feature_names)
    want = oracle.features(small_spec, log)
    assert got == want


def test_in_order_log_has_no_rejections(small_spec):
    log = random_log(1, disorder=0.0, late=0.0)
    df = backfill.run_records(small_spec, log)
    assert df["accepted"].all()


def test_too_late_event_gets_null_features_and_no_state(small_spec):
    base = {"device_id": "d", "email_domain": "a.com", "product_code": 0}
    log = [
        {"offset": 0, "txn_id": "a", "event_time": 1000, "card_id": "c", "amount_milli": 5, **base},
        # 1000 - 30 lateness = 970; 900 is too late
        {"offset": 1, "txn_id": "b", "event_time": 900, "card_id": "c", "amount_milli": 7, **base},
        {"offset": 2, "txn_id": "c", "event_time": 1001, "card_id": "c", "amount_milli": 11, **base},
    ]
    df = backfill.run_records(small_spec, log).set_index("txn_id")
    assert not df.loc["b", "accepted"]
    assert pd.isna(df.loc["b", "c_count_60"])
    # c sees a only: b never entered state
    assert df.loc["c", "c_count_60"] == 1 and df.loc["c", "c_sum_60"] == 5


def test_late_but_accepted_event_counts_only_for_later_arrivals(small_spec):
    base = {"device_id": "d", "email_domain": "a.com", "product_code": 0}
    log = [
        {"offset": 0, "txn_id": "a", "event_time": 96, "card_id": "c", "amount_milli": 1, **base},
        {"offset": 1, "txn_id": "b", "event_time": 95, "card_id": "c", "amount_milli": 2, **base},  # out of order, accepted
        {"offset": 2, "txn_id": "c", "event_time": 101, "card_id": "c", "amount_milli": 4, **base},
    ]
    df = backfill.run_records(small_spec, log).set_index("txn_id")
    assert df.loc["a", "c_count_60"] == 0  # b had not arrived yet
    assert df.loc["b", "c_sum_60"] == 1  # a arrived earlier and shares b's bucket: in b's window even though a's event time is later (bucket granularity)
    assert df.loc["c", "c_sum_60"] == 3
