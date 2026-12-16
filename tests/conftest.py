import random
from pathlib import Path

import pytest

from skewless.spec import load, parse

ROOT = Path(__file__).resolve().parents[1]

SMALL_SPEC = """
[source]
order_column = "offset"
time_column = "event_time"
value_column = "amount_milli"
allowed_lateness_s = 30

[model]
raw_inputs = ["amount_milli", "hour_of_day"]

[[feature]]
name = "c_count_60"
entity = "card_id"
agg = "count"
window_s = 60
bucket_s = 10

[[feature]]
name = "c_sum_60"
entity = "card_id"
agg = "sum"
window_s = 60
bucket_s = 10

[[feature]]
name = "c_count_20_b1"
entity = "card_id"
agg = "count"
window_s = 20
bucket_s = 1

[[feature]]
name = "e_count_100"
entity = "email_domain"
agg = "count"
window_s = 100
bucket_s = 50
"""


def random_log(seed: int, n: int = 300, keys: int = 6, span: int = 400, disorder: float = 0.3, late: float = 0.05):
    """Small logs with repeat keys, out-of-order and too-late arrivals, null keys and equal timestamps."""
    rng = random.Random(seed)
    events = []
    for i in range(n):
        t = rng.randrange(0, span)
        delay = 0
        u = rng.random()
        if u < late:
            delay = rng.randrange(40, 120)
        elif u < late + disorder:
            delay = rng.randrange(0, 30)
        events.append(
            {
                "txn_id": f"t{i}",
                "event_time": t,
                "arrival": t + delay,
                "card_id": None if rng.random() < 0.05 else f"c{rng.randrange(keys)}",
                "device_id": f"d{rng.randrange(keys)}",
                "email_domain": None if rng.random() < 0.1 else rng.choice(["a.com", "b.com"]),
                "amount_milli": rng.randrange(1, 100_000),
                "product_code": rng.randrange(3),
            }
        )
    events.sort(key=lambda e: (e["arrival"], e["txn_id"]))
    out = []
    for off, e in enumerate(events):
        e = dict(e)
        e.pop("arrival")
        e["offset"] = off
        out.append(e)
    return out


@pytest.fixture
def small_spec():
    return parse(SMALL_SPEC)


@pytest.fixture
def repo_spec():
    return load(ROOT / "features.toml")


@pytest.fixture(scope="session")
def engine_bin(tmp_path_factory):
    from tests.engine_bin import build_engine

    return build_engine(tmp_path_factory.mktemp("bin"))
