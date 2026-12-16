import numpy as np

from skewless import synth

SMALL = synth.SynthConfig(seed=3, days=10, n_cards=3000)


def test_deterministic_in_seed():
    a, la, _ = synth.generate(SMALL)
    b, lb, _ = synth.generate(SMALL)
    assert a.equals(b) and la.equals(lb)
    c, _, _ = synth.generate(synth.SynthConfig(seed=4, days=10, n_cards=3000))
    assert not a.equals(c)


def test_models_what_makes_this_hard():
    ev, lab, summary = synth.generate(SMALL)
    assert summary["data_source"] == "synthetic"
    assert 0.025 <= summary["fraud_rate"] <= 0.035
    # repeat entities
    assert summary["cards_with_2plus_transactions"] > 0.5 * summary["cards_with_transactions"]
    assert summary["top_email_domain_share"] > 0.3
    # arrival order differs from event order: some out of order, some far behind the watermark
    t = ev.event_time.to_numpy()
    running_max = np.maximum.accumulate(t)
    behind = running_max - t
    assert (behind > 0).mean() > 0.03
    assert (behind > 300).mean() > 0.002
    # labels are not in the log
    assert "is_fraud" not in ev.columns
    assert set(lab.txn_id) == set(ev.txn_id)
    # fraud comes in bursts on the same card
    fr = ev[lab.is_fraud.to_numpy() == 1]
    assert fr.card_id.value_counts().median() >= 2
