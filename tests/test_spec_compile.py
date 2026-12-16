import json

import pytest

from skewless.compile import stream_plan
from skewless.spec import SpecError, parse
from tests.conftest import SMALL_SPEC


def test_repo_declaration_compiles(repo_spec):
    plan = stream_plan(repo_spec)
    assert plan["model_inputs"][:3] == ["amount_milli", "hour_of_day", "product_code"]
    assert len(plan["features"]) == len(repo_spec.features)
    for f in plan["features"]:
        g = plan["groups"][f["group"]]
        assert (g["entity"], g["bucket_s"]) == (f["entity"], f["bucket_s"])
        assert f["n_buckets"] <= g["max_buckets"]
    json.dumps(plan)


@pytest.mark.parametrize(
    "patch, msg",
    [
        (("window_s = 60\nbucket_s = 10", "window_s = 65\nbucket_s = 10"), "multiple"),
        (('agg = "count"', 'agg = "max"'), "agg"),
        (('entity = "card_id"', 'entity = "ssn"'), "entity"),
        (('name = "c_sum_60"', 'name = "c_count_60"'), "duplicate"),
        (("allowed_lateness_s = 30", "allowed_lateness_s = -1"), "lateness"),
    ],
)
def test_bad_declarations_are_rejected(patch, msg):
    with pytest.raises(SpecError, match=msg):
        parse(SMALL_SPEC.replace(*patch, 1))


def test_declaration_hash_changes_with_content():
    assert parse(SMALL_SPEC).sha256 != parse(SMALL_SPEC.replace("window_s = 100", "window_s = 150")).sha256
