"""Integration: the Go stream engine against the DuckDB backfill and the brute-force definition."""

import json
import subprocess

import pytest

from skewless import backfill, logio, oracle, skew
from skewless.compile import write_plans
from tests.conftest import random_log

pytestmark = pytest.mark.integration


def _replay(engine_bin, plan, log_path, state, served, *extra):
    return subprocess.run(
        [str(engine_bin), "replay", "--source", "file", "--plan", str(plan), "--log", str(log_path),
         "--state", str(state), "--served", str(served), *extra],
        capture_output=True, text=True,
    )


def _setup(tmp_path, spec, seed, n=400):
    log = random_log(seed, n=n)
    log_path = tmp_path / "log.jsonl"
    logio.write_jsonl(log, log_path)
    plan, _ = write_plans(spec, tmp_path / "build")
    return log, log_path, plan


@pytest.mark.parametrize("seed", range(6))
def test_engine_zero_skew_against_backfill_and_definition(tmp_path, small_spec, engine_bin, seed):
    log, log_path, plan = _setup(tmp_path, small_spec, seed)
    p = _replay(engine_bin, plan, log_path, tmp_path / "state", tmp_path / "served.jsonl", "--checkpoint-every", "37")
    assert p.returncode == 0, p.stderr
    con = backfill.connect(threads=1)
    logio.register_log(con, log_path)
    report = skew.check(small_spec, con, tmp_path / "served.jsonl")
    assert report["zero_skew"], report
    assert report["records_served"] == len(log)
    assert report["too_late_records"] > 0  # the test log really exercises lateness
    # and both equal the literal definition
    want = oracle.features(small_spec, log)
    for row in logio.read_jsonl(tmp_path / "served.jsonl"):
        assert {n: row[n] for n in small_spec.feature_names} == want[row["offset"]]


def test_crash_and_resume_from_checkpoint_keeps_zero_skew(tmp_path, small_spec, engine_bin):
    log, log_path, plan = _setup(tmp_path, small_spec, 99, n=600)
    served = tmp_path / "served.jsonl"
    first = _replay(engine_bin, plan, log_path, tmp_path / "state", served, "--checkpoint-every", "50", "--crash-after", "333")
    assert first.returncode == 3, first.stderr
    second = _replay(engine_bin, plan, log_path, tmp_path / "state", served, "--checkpoint-every", "50")
    assert second.returncode == 0, second.stderr
    summary = json.loads(second.stdout)
    assert summary["restored_from_checkpoint"] and summary["start_offset"] == 300
    con = backfill.connect(threads=1)
    logio.register_log(con, log_path)
    report = skew.check(small_spec, con, served)
    assert report["zero_skew"], report
    assert report["identical_repeats"] == 33  # offsets 300..332 served twice, same values


def test_checker_detects_a_single_corrupted_value(tmp_path, small_spec, engine_bin):
    log, log_path, plan = _setup(tmp_path, small_spec, 7)
    served = tmp_path / "served.jsonl"
    assert _replay(engine_bin, plan, log_path, tmp_path / "state", served).returncode == 0
    rows = logio.read_jsonl(served)
    victim = next(r for r in rows if r["c_count_60"] is not None and r["c_count_60"] > 0)
    victim["c_count_60"] -= 1  # a stale read: one event not yet seen
    logio.write_jsonl(rows, served)
    con = backfill.connect(threads=1)
    logio.register_log(con, log_path)
    report = skew.check(small_spec, con, served)
    assert not report["zero_skew"]
    assert report["mismatches_total"] == 1 and report["mismatches_by_feature"]["c_count_60"] == 1
