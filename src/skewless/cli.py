"""skewless: compile features, generate or load data, backfill, and run benchmarks."""

from __future__ import annotations

import argparse
import json
import sys

from . import backfill, bench, ieee, synth
from .compile import write_plans
from .spec import load


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="skewless")
    ap.add_argument("--features", default="features.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compile", help="features.toml -> build/plan.json + build/backfill.sql")
    c.add_argument("--out", default="build")

    s = sub.add_parser("synth", help="generate the SYNTHETIC dataset")
    s.add_argument("--out", default="data/synth")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--days", type=int, default=90)
    s.add_argument("--cards", type=int, default=40_000)

    i = sub.add_parser("ieee", help="convert IEEE-CIS CSVs (REAL data) to the log format")
    i.add_argument("--src", default="data/ieee-cis")
    i.add_argument("--out", default="data/ieee")

    b = sub.add_parser("backfill", help="point-in-time features for every log record")
    b.add_argument("--log", required=True)
    b.add_argument("--out", required=True, help="parquet")

    for name in ("bench-skew", "bench-model", "bench-leakage", "bench-latency"):
        p = sub.add_parser(name)
        p.add_argument("--data-source", required=True, choices=["synthetic", "ieee-cis"])
        p.add_argument("--data-summary")
        p.add_argument("--out", required=True)
        p.add_argument("--log", required=True)
        if name == "bench-skew":
            p.add_argument("--served", required=True)
            p.add_argument("--replay-run", action="append", default=[])
        if name in ("bench-model", "bench-leakage"):
            p.add_argument("--labels", required=True)
            p.add_argument("--n-boot", type=int, default=1000)
        if name == "bench-model":
            p.add_argument("--model-out", required=True)
            p.add_argument("--engine-bin")
        if name == "bench-latency":
            p.add_argument("--loadgen", required=True)
            p.add_argument("--served", required=True)
            p.add_argument("--warm-n", type=int, required=True)
            p.add_argument("--model", required=True)

    a = ap.parse_args(argv)
    spec = load(a.features)
    if a.cmd == "compile":
        plan, sql = write_plans(spec, a.out)
        print(json.dumps({"plan": str(plan), "backfill": str(sql), "declaration_sha256": spec.sha256}))
    elif a.cmd == "synth":
        print(json.dumps(synth.write(synth.SynthConfig(seed=a.seed, days=a.days, n_cards=a.cards), a.out), indent=2))
    elif a.cmd == "ieee":
        print(json.dumps(ieee.convert(a.src, a.out), indent=2))
    elif a.cmd == "backfill":
        df = backfill.run_file(spec, a.log, a.out)
        print(json.dumps({"rows": len(df), "out": a.out}))
    elif a.cmd == "bench-skew":
        r = bench.skew_bench(spec, a.log, a.served, a.out, a.data_source, a.data_summary, a.replay_run)
        print(json.dumps({k: r[k] for k in ("records_in_log", "mismatches_total", "zero_skew")}))
    elif a.cmd == "bench-model":
        r = bench.model_bench(spec, a.log, a.labels, a.out, a.data_source, a.data_summary, a.model_out, a.engine_bin, a.n_boot)
        print(json.dumps({k: r[k] for k in ("raw_fields_only", "raw_plus_windowed", "pr_auc_gain_windowed_over_raw")}, default=str, indent=1))
    elif a.cmd == "bench-leakage":
        r = bench.leakage_bench(spec, a.log, a.labels, a.out, a.data_source, a.data_summary, a.n_boot)
        print(json.dumps({v: {k: r[v][k] for k in ("test_pr_auc", "offline_inflation")} for v in ("naive_including_self", "naive_excluding_self")}, indent=1))
    elif a.cmd == "bench-latency":
        r = bench.latency_bench(spec, a.loadgen, a.log, a.served, a.out, a.data_source, a.data_summary, a.warm_n, a.model)
        print(json.dumps(r["target"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
