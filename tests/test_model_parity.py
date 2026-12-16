"""The Go LightGBM evaluator must reproduce Python's raw scores, including NaN and zero routing."""

import json
import subprocess

import lightgbm as lgb
import numpy as np
import pytest

pytestmark = pytest.mark.integration


def test_go_evaluator_matches_lightgbm(tmp_path, engine_bin):
    rng = np.random.default_rng(0)
    n = 5000
    X = rng.normal(size=(n, 5))
    X[rng.random((n, 5)) < 0.15] = np.nan  # missing values take the default branch
    X[:, 3] = np.round(X[:, 3])  # many exact zeros
    y = ((np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 3]) + rng.normal(0, 0.5, n)) > 1).astype(int)
    b = lgb.train({"objective": "binary", "num_leaves": 15, "verbosity": -1, "num_threads": 1, "deterministic": True},
                  lgb.Dataset(X, y), num_boost_round=50)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(b.dump_model()))
    lines = "\n".join(json.dumps([None if np.isnan(v) else float(v) for v in row]) for row in X) + "\n"
    out = subprocess.run([str(engine_bin), "predict", "--model", str(path)], input=lines, capture_output=True, text=True, check=True)
    go = np.array([float(v) for v in out.stdout.split()])
    py = b.predict(X, raw_score=True)
    assert np.max(np.abs(go - py)) < 1e-9
