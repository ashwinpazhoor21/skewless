"""Benchmarks. Each one writes a raw JSON file to results/ via results.write."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import backfill, logio, metrics, ml, results, skew
from .spec import Spec


def _load_json(path: str | Path | None) -> dict:
    return json.loads(Path(path).read_text()) if path else {}


def skew_bench(spec: Spec, log: str, served: str, out: str, data_source: str, data_summary: str | None,
               replay_runs: list[str], label: str = "kafka replay") -> dict:
    con = backfill.connect()
    logio.register_log(con, log)
    t0 = time.time()
    report = skew.check(spec, con, served)
    report["check_seconds"] = round(time.time() - t0, 3)
    report["path"] = label
    report["replay_runs"] = [_load_json(p) for p in replay_runs]
    report["target"] = {"metric": "online/offline feature mismatches over a full replay", "target": 0,
                        "met": bool(report["zero_skew"])}
    results.write(out, "skew", data_source, _load_json(data_summary), report)
    return report


def _parity(engine_bin: str, model_json: str, X: np.ndarray, py_raw: np.ndarray) -> dict:
    lines = "\n".join(json.dumps([None if np.isnan(v) else float(v) for v in row]) for row in X) + "\n"
    p = subprocess.run([engine_bin, "predict", "--model", model_json], input=lines, capture_output=True, text=True, check=True)
    go_raw = np.array([float(v) for v in p.stdout.split()])
    diff = np.abs(go_raw - py_raw)
    return {"rows": int(len(X)), "max_abs_raw_score_diff": float(diff.max()), "rows_with_diff_over_1e-9": int((diff > 1e-9).sum())}


def model_bench(spec: Spec, log: str, labels: str, out: str, data_source: str, data_summary: str | None,
                model_out: str, engine_bin: str | None, n_boot: int = 1000) -> dict:
    con = backfill.connect()
    logio.register_log(con, log)
    pit, _ = ml.build_frames(spec, con, labels)
    split = ml.time_split(pit.event_time.to_numpy())
    y = pit.is_fraud.to_numpy()
    raw_cols, all_cols = list(spec.raw_inputs), spec.model_inputs
    res: dict = {
        "split": {
            "method": "by event_time: first 70% of the time span train, next 10% validation (early stopping), last 20% test",
            "rows": {k: int(getattr(split, k).sum()) for k in ("train", "valid", "test")},
            "fraud_rate": {k: float(y[getattr(split, k)].mean()) for k in ("train", "valid", "test")},
            "cut_event_time": [split.cut_train, split.cut_valid],
        },
        "lightgbm_params": ml.LGB_PARAMS,
        "metric": "average precision (PR-AUC) on the time-ordered test period",
    }
    scores = {}
    for name, cols in (("raw_fields_only", raw_cols), ("raw_plus_windowed", all_cols)):
        b = ml.train(pit, cols, split)
        Xt = ml.to_matrix(pit[split.test], cols)
        s = b.predict(Xt)
        scores[name] = s
        res[name] = {
            "inputs": cols,
            "best_iteration": b.best_iteration,
            "test_pr_auc": metrics.average_precision(y[split.test], s),
            "test_roc_auc": float(roc_auc_score(y[split.test], s)),
        }
        if name == "raw_plus_windowed":
            ml.export_for_engine(b, model_out)
            res[name]["exported_for_engine"] = model_out
            if engine_bin:
                n = min(20_000, len(Xt))
                res[name]["go_python_parity"] = _parity(engine_bin, model_out, Xt[:n], b.predict(Xt[:n], raw_score=True))
    blocks = pit.event_time.to_numpy()[split.test] // 3600
    boot = metrics.block_bootstrap(y[split.test], scores, blocks, n_boot=n_boot)
    diff = boot["raw_plus_windowed"] - boot["raw_fields_only"]
    point = res["raw_plus_windowed"]["test_pr_auc"] - res["raw_fields_only"]["test_pr_auc"]
    res["pr_auc_gain_windowed_over_raw"] = {
        "point": point, "ci95": metrics.ci(diff), "bootstrap": f"{n_boot} resamples of whole event-time hours of the test period",
    }
    res["target"] = {"metric": "PR-AUC gain of windowed features over raw fields", "target": ">= 0.05", "met": bool(point >= 0.05)}
    if data_source == "synthetic":
        res["caveat"] = ("Synthetic data: the generator was written with velocity-driven fraud, so this gain measures "
                         "the generator, not real fraud. Only the IEEE-CIS run can test the target.")
    results.write(out, "model", data_source, _load_json(data_summary), res)
    return res


def _leakage_variant(spec: Spec, con, labels: str, exclude_self: bool, n_boot: int) -> dict:
    pit, naive = ml.build_frames(spec, con, labels, naive_exclude_self=exclude_self)
    split = ml.time_split(pit.event_time.to_numpy())
    y = pit.is_fraud.to_numpy()
    cols = spec.model_inputs
    b_naive = ml.train(naive, cols, split)
    b_pit = ml.train(pit, cols, split)
    X_naive_test = ml.to_matrix(naive[split.test], cols)
    X_pit_test = ml.to_matrix(pit[split.test], cols)
    s = {
        "naive_model_on_naive_features": b_naive.predict(X_naive_test),   # what the team reports offline
        "naive_model_on_served_features": b_naive.predict(X_pit_test),    # what that model does in production
        "pit_model_on_served_features": b_pit.predict(X_pit_test),        # honest offline estimate = production
    }
    yt = y[split.test]
    point = {k: metrics.average_precision(yt, v) for k, v in s.items()}
    boot = metrics.block_bootstrap(yt, s, pit.event_time.to_numpy()[split.test] // 3600, n_boot=n_boot)

    def stat(a: str, b: str, definition: str) -> dict:
        return {"definition": definition, "point": point[a] - point[b], "ci95": metrics.ci(boot[a] - boot[b])}

    shift = {}
    for n in spec.feature_names:
        a, b = naive[n][split.test].to_numpy(dtype="float64"), pit[n][split.test].to_numpy(dtype="float64")
        both = ~np.isnan(a) & ~np.isnan(b)
        shift[n] = {
            "rows_where_naive_differs": float(np.mean((a != b) | (np.isnan(a) != np.isnan(b)))),
            "mean_naive": float(np.nanmean(a)), "mean_served": float(np.nanmean(b)),
            "mean_naive_minus_served_where_both_present": float(np.mean(a[both] - b[both])),
        }
    return {
        "test_pr_auc": point,
        "offline_inflation": stat("naive_model_on_naive_features", "naive_model_on_served_features",
                                  "naive model PR-AUC on naive test features minus the same model on served (point-in-time) features"),
        "gap_vs_honest_estimate": stat("naive_model_on_naive_features", "pit_model_on_served_features",
                                       "naive model offline PR-AUC minus point-in-time model PR-AUC"),
        "production_loss_from_naive_training": stat("pit_model_on_served_features", "naive_model_on_served_features",
                                                    "point-in-time model minus naive model, both on served features"),
        "feature_shift_on_test": shift,
        "best_iterations": {"naive": b_naive.best_iteration, "pit": b_pit.best_iteration},
        "test_rows": int(split.test.sum()),
    }


def leakage_bench(spec: Spec, log: str, labels: str, out: str, data_source: str, data_summary: str | None,
                  n_boot: int = 1000) -> dict:
    con = backfill.connect()
    logio.register_log(con, log)
    res = {
        "naive_join": ("tumbling-window aggregates joined on (entity, event_time // window): each row sees its own "
                       "amount, later events in its window, and late arrivals; see ml.naive_sql"),
        "point_in_time_join": "the compiled backfill: exactly the values the engine served (zero skew in the skew benchmark)",
        "bootstrap": f"{n_boot} paired resamples of whole event-time hours of the test period",
        "naive_including_self": _leakage_variant(spec, con, labels, False, n_boot),
        "naive_excluding_self": _leakage_variant(spec, con, labels, True, n_boot),
        "target": {"metric": "offline inflation of naive vs point-in-time join", "target": "a measured gap with 95% CI",
                   "met": True},
    }
    results.write(out, "leakage", data_source, _load_json(data_summary), res)
    return res


def latency_bench(spec: Spec, loadgen: str, http_log: str, http_served: str, out: str, data_source: str,
                  data_summary: str | None, warm_n: int, model_json: str) -> dict:
    lg = _load_json(loadgen)
    con = backfill.connect()
    logio.register_log(con, http_log)
    sk = skew.check(spec, con, http_served)
    p99 = lg["server"]["feature_read_plus_score"]["p99_ms"]
    p99_e2e = lg["client_end_to_end"]["p99_ms"]
    res = {
        "what_is_timed": {
            "feature_read_plus_score": "inside the server: acceptance check, read of every feature from in-memory state, model score (excludes the state update, JSON and HTTP)",
            "server_handler": "handler entry to response written: body read, JSON decode, lock wait, engine, JSON encode",
            "client_end_to_end": "from each request's scheduled send time to response read, over loopback HTTP (open loop: includes client queueing)",
        },
        "warm_records": warm_n,
        "model": model_json,
        "loadgen": lg,
        "http_path_skew": {k: sk[k] for k in ("records_in_log", "records_served", "mismatches_total", "missing_from_served", "zero_skew")},
        "target": {"metric": "p99 feature read + score at 5,000 tps", "target_ms": 10,
                   "offered_rate_per_s": lg["offered_rate_per_s"], "errors": lg["errors"],
                   "p99_ms_inside_server": p99, "met_inside_server": bool(p99 < 10 and lg["errors"] == 0),
                   "p99_ms_client_end_to_end": p99_e2e, "met_end_to_end": bool(p99_e2e < 10 and lg["errors"] == 0)},
        "caveat": "load generator and server on the same machine; no Feast/Redis baseline run yet",
    }
    results.write(out, "latency", data_source, _load_json(data_summary), res)
    return res
