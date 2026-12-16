"""End to end over Kafka: produce -> engine replay from the topic -> dump -> backfill -> skew check.
Skips unless a broker is reachable (scripts/kafka.sh up, or SKEWLESS_KAFKA=host:port)."""

import json
import os
import socket
import subprocess
import uuid

import pytest

from skewless import backfill, logio, skew
from skewless.compile import write_plans
from tests.conftest import random_log

BROKER = os.environ.get("SKEWLESS_KAFKA", "127.0.0.1:19092")


def _reachable(addr: str) -> bool:
    host, port = addr.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


pytestmark = [pytest.mark.integration, pytest.mark.skipif(not _reachable(BROKER), reason=f"no Kafka broker at {BROKER}")]


def test_kafka_replay_has_zero_skew(tmp_path, small_spec, engine_bin):
    log = random_log(5, n=800)
    events = tmp_path / "events.jsonl"
    logio.write_jsonl([{k: v for k, v in r.items() if k != "offset"} for r in log], events)
    plan, _ = write_plans(small_spec, tmp_path / "build")
    topic = f"skewless-test-{uuid.uuid4().hex[:8]}"
    run = lambda *a: subprocess.run([str(engine_bin), *a, "--brokers", BROKER, "--topic", topic],  # noqa: E731
                                    capture_output=True, text=True, timeout=120)
    p = run("produce", "--in", str(events))
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["produced"] == 800
    served = tmp_path / "served.jsonl"
    p = run("replay", "--plan", str(plan), "--state", str(tmp_path / "state"), "--served", str(served), "--checkpoint-every", "100")
    assert p.returncode == 0, p.stderr
    dumped = tmp_path / "log.jsonl"
    p = run("dump", "--out", str(dumped))
    assert p.returncode == 0, p.stderr
    # the topic holds exactly the records we produced, in order, at offsets 0..n-1
    assert logio.read_jsonl(dumped) == log
    con = backfill.connect(threads=1)
    logio.register_log(con, dumped)
    report = skew.check(small_spec, con, served)
    assert report["zero_skew"], report
