"""Brute-force reference: the feature definition written as literally as possible.

O(N^2). Used only in tests, to check the compiled SQL and the Go engine on
small logs with heavy disorder. It shares no code with either.
"""

from __future__ import annotations

from .spec import Spec


def features(spec: Spec, records: list[dict]) -> dict[int, dict[str, int | None]]:
    recs = sorted(records, key=lambda r: r["offset"])
    L = spec.allowed_lateness_s
    accepted: dict[int, bool] = {}
    max_prior = None
    for r in recs:
        accepted[r["offset"]] = max_prior is None or r["event_time"] >= max_prior - L
        max_prior = r["event_time"] if max_prior is None else max(max_prior, r["event_time"])
    out: dict[int, dict[str, int | None]] = {}
    for e in recs:
        row: dict[str, int | None] = {}
        for f in spec.features:
            key = e.get(f.entity)
            if not accepted[e["offset"]] or key is None:
                row[f.name] = None
                continue
            B = e["event_time"] // f.bucket_s
            total = 0
            for p in recs:
                if p["offset"] >= e["offset"]:
                    break
                if not accepted[p["offset"]] or p.get(f.entity) != key:
                    continue
                if B - f.n_buckets + 1 <= p["event_time"] // f.bucket_s <= B:
                    total += 1 if f.agg == "count" else p["amount_milli"]
            row[f.name] = total
        out[e["offset"]] = row
    return out
