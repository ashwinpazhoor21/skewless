"""IEEE-CIS loader. The mapping is tested on a tiny fabricated file; the real
files are only used if present in data/ieee-cis/ (they are never committed)."""

import json

import pytest

from skewless import ieee, logio
from tests.conftest import ROOT

TXN = """TransactionID,isFraud,TransactionDT,TransactionAmt,ProductCD,card1,card2,card3,card4,card5,card6,P_emaildomain
2987001,0,86400,29.0,W,13926,,150.0,discover,142.0,credit,gmail.com
2987000,1,86400,68.5,W,2755,404.0,150.0,mastercard,102.0,credit,
2987002,0,86469,59.005,H,,,,,,,yahoo.com
"""
IDN = """TransactionID,DeviceInfo
2987001,SM-G9650
"""


def test_mapping_on_fabricated_rows(tmp_path):
    (tmp_path / "train_transaction.csv").write_text(TXN)
    (tmp_path / "train_identity.csv").write_text(IDN)
    s = ieee.convert(tmp_path, tmp_path / "out")
    assert s["data_source"] == "ieee-cis" and s["transactions"] == 3 and s["fraud_transactions"] == 1
    ev = logio.read_jsonl(tmp_path / "out" / "events.jsonl")
    assert [e["txn_id"] for e in ev] == ["2987000", "2987001", "2987002"]  # time order, ties by id
    assert ev[0]["email_domain"] is None and ev[0]["amount_milli"] == 68500 and ev[0]["product_code"] == 0
    assert ev[1]["device_id"] == "SM-G9650" and ev[1]["card_id"].startswith("13926|")
    assert ev[2]["card_id"] is None and ev[2]["amount_milli"] == 59005 and ev[2]["product_code"] == 1
    assert "is_fraud" not in ev[0]


@pytest.mark.skipif(not ieee.available(ROOT / "data" / "ieee-cis"), reason="IEEE-CIS files not downloaded (see README)")
def test_real_files_convert(tmp_path):
    s = ieee.convert(ROOT / "data" / "ieee-cis", tmp_path)
    assert s["transactions"] > 500_000
    assert 0.02 < s["fraud_rate"] < 0.05
    json.dumps(s)
