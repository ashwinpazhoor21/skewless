import duckdb
import pandas as pd

from skewless.ml import naive_sql


def test_naive_join_sees_future_and_self(small_spec):
    rows = [
        {"offset": 0, "txn_id": "a", "event_time": 0, "card_id": "c", "email_domain": "x", "amount_milli": 1},
        {"offset": 1, "txn_id": "b", "event_time": 30, "card_id": "c", "email_domain": "x", "amount_milli": 2},
        {"offset": 2, "txn_id": "c", "event_time": 59, "card_id": "c", "email_domain": "x", "amount_milli": 4},
        {"offset": 3, "txn_id": "d", "event_time": 61, "card_id": "c", "email_domain": "x", "amount_milli": 8},
    ]
    con = duckdb.connect()
    con.register("log_df", pd.DataFrame(rows))
    con.execute('CREATE VIEW log AS SELECT * FROM log_df')
    con.execute(naive_sql(small_spec))
    got = con.execute('SELECT txn_id, c_count_60, c_sum_60 FROM naive_features ORDER BY "offset"').fetchall()
    # window 60s tumbling: a, b, c share window 0 and each sees all three, including the future
    assert got == [("a", 3, 7), ("b", 3, 7), ("c", 3, 7), ("d", 1, 8)]
    con.execute(naive_sql(small_spec, exclude_self=True, table="naive2"))
    got = con.execute('SELECT txn_id, c_count_60, c_sum_60 FROM naive2 ORDER BY "offset"').fetchall()
    assert got == [("a", 2, 6), ("b", 2, 5), ("c", 2, 3), ("d", 0, 0)]
