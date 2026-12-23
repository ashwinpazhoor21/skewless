# Skewless

[![CI](https://github.com/ashwinpazhoor21/skewless/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinpazhoor21/skewless/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A point-in-time feature engine for real-time fraud scoring. Features are declared once and compiled into two plans: a streaming plan the live scorer runs, and a backfill plan that builds training rows. A skew checker then compares the two value by value.

All results below come from **synthetic data**. The real-data (IEEE-CIS) run is waiting on a download that only the user can do; see [Real data](#real-data-ieee-cis).

## Who this is for, and the problem

**Who it's for:** a fraud or risk ML team at a payments company. The team scores every card transaction before it is approved, with velocity features such as "transactions on this card in the last 10 minutes" or "cards seen on this device today".

**The problem:** three failures that nobody sees until money is lost.

1. **Training-serving skew.** Training features come from a batch SQL job. Serving features come from a stream job or an online store. Two implementations of "count in the last hour" drift apart: one counts the current transaction and one doesn't, the window edges differ, or late events are handled differently. The model is trained on one distribution and served another.
2. **Label leakage through the feature join.** The obvious training join (aggregate per window, join back on entity and window) lets each row see its own transaction and events that happen after it. Offline PR-AUC looks great. In production, where only the past exists, it drops.
3. **Stale online features.** If the online store is filled by a periodic batch materialization, a card-testing burst that started three minutes ago is not in the store yet. The velocity feature reads 0 and the fraud gets through.

**Why existing tools fall short for this team.** A common setup has three parts: a feature store's offline point-in-time join over tables computed by batch jobs, an online store filled by materialization, and a separate stream job for the fresh features. That makes the join point-in-time correct, but the values on the two sides still come from different code on different schedules, so their agreement is assumed, not checked. Stream processors such as Flink do event time and watermarks well, but they don't produce the training set; someone writes that backfill again in SQL. Systems built for exactly this problem do exist (Airbnb's Chronon, Tecton). This project is a small version whose every line I can explain, built around the part that is usually missing: a **value-by-value proof** that live and training values agree, plus a measurement of what the naive join costs.

## What it does, and why each piece exists

| Piece | Problem it addresses |
|---|---|
| One declaration (`features.toml`), compiled to a stream plan and a DuckDB backfill | Skew: one definition, not two hand-written ones |
| Stream engine (Go): event time, watermark, bucketed windows in memory, Pebble checkpoints | Stale features: values are current to the last record, not to the last batch job |
| Arrival order (log offset) is part of the feature definition | Leakage: a training row sees exactly what the server could have seen when it scored |
| Skew checker: every record, every feature, no tolerance | Skew: proves agreement instead of assuming it |
| Naive-join measurement with a bootstrap CI | Leakage: puts a number on the offline inflation |
| Time-split LightGBM, PR-AUC | Evaluation that matches deployment: future period, rare positives |
| Seeded synthetic generator with late and out-of-order events | Lets all of the above run before real data is available |

## Semantics (both paths implement exactly this)

For a feature with entity `k`, window `W`, bucket size `b`, and `n = W / b`:

- `bucket(t) = floor(t / b)`.
- The **watermark** before a record is the maximum event time of all earlier records in the log, minus the allowed lateness `L` (300 s).
- A record is **accepted** if it is the first record or its event time is at or after the watermark. A **too-late** record is still scored, but all its windowed features are NULL and it never enters state.
- `value(e)` is the count, or the sum of `amount_milli`, over accepted records `p` that have the same entity value, come **earlier in the log** than `e`, and fall in buckets `[bucket(e) - n + 1, bucket(e)]`. A NULL entity value gives a NULL feature.

"Earlier in the log" means arrival order, not event time. A record that arrives late but within `L` counts for records that arrive after it, and not for those already scored. That is what the server could know, so it is what the training row gets.

## Design decisions and their trade-offs

- **Declare once, compile twice.** One small compiler produces both plans. *Trade-off:* the declaration language only expresses count and sum over one entity and a time window. A team with ratio or distinct-count features would have to extend the compiler, not write ad-hoc SQL. That limit is deliberate: anything outside the compiler is exactly where skew comes from.
- **Bucketed windows, not exact per-event sliding windows.** Each entity keeps at most `n + L/b + 1` buckets, whatever its traffic. That bound matters for hot keys: one email domain carries about 38% of synthetic traffic. *Trade-off:* the window's left edge moves in steps of `b`, so a "1 hour" feature covers between 59 and 60 minutes. Records in the current bucket that arrived earlier are included even if their event time is a few seconds later. Both paths do the same thing, so this costs precision, not agreement.
- **Watermark with a fixed allowed lateness; too-late records get NULL features.** *Trade-off:* about 1% of synthetic records (6,308) are scored without history. The alternative, keeping old buckets to admit very late records, costs memory on every entity and rarely changes a decision. Dropping late records unscored is not an option for payments. NULLs are also what the model sees in training, so they create no skew.
- **Integer milli-units for amounts.** Sums are exact and order-independent, so the checker needs no tolerance. With floats, a 1e-12 difference from summation order would force a tolerance that could also hide real skew.
- **One Kafka partition.** It gives a total order and a single watermark. *Trade-off:* one consumer bounds throughput. The resume replay measured 210,238 records/s, about 42 times the 5,000 tps target. Scaling past that needs a watermark per partition and partitioned state, which is not built.
- **Apache Kafka 4.4 from Homebrew (KRaft mode), in place of Redpanda.** Redpanda needs Docker, which this machine lacks. Both speak the Kafka API, and `scripts/kafka.sh` runs a single local broker on port 19092.
- **State served from memory, checkpointed to Pebble.** Pebble is a pure-Go LSM store with RocksDB's design and no cgo. Dirty buckets and the log offset go into one synced batch every 50,000 records. *Trade-off:* after a crash, up to 50,000 records are replayed and served output is at-least-once. Replays are deterministic, so repeats are identical, and the checker verifies that.
- **Go for the engine.** Rust isn't installed here, and Go gives a single static binary with a good Kafka client (franz-go) and Pebble. The model runs in a small (~200-line) LightGBM evaluator rather than cgo bindings. *Trade-off:* it has to match LightGBM exactly, including how missing values and zeros route. `tests/test_model_parity.py` checks that on a model trained with missing values. The benchmark compared the exported fraud model on 20,000 test rows: max absolute difference 0.0 from Python's raw scores.
- **The backfill as `A - C`, not a self-join.** `A` is the bucket totals in the window, from cumulative sums and ASOF joins. `C` subtracts records that arrived at or after `e`. The watermark guarantees those sit within `L` of `e`, so `C` touches at most `L/b + 2` buckets. A naive range self-join is O(window) per row on a hot key. *Trade-off:* the SQL is harder to read than the definition. That is why a brute-force oracle checks it on randomized disordered logs.
- **Single-threaded engine behind one mutex in the HTTP server.** The lock order *is* the log order, so served traffic can be replayed and checked. *Trade-off:* one core does all the scoring. Measured at 5,000 req/s, p99 inside the server was 0.030 ms.

## How to run

```bash
brew install kafka libomp          # Kafka 4.4 (KRaft) and OpenMP for LightGBM
uv sync
(cd engine && go test ./...)       # Go unit tests
scripts/kafka.sh up                # local broker on 127.0.0.1:19092 (Kafka tests skip without it)
uv run pytest                      # Python unit + integration tests
scripts/bench.sh synthetic         # full run: writes results/*_synthetic.json (about 2-3 minutes)
scripts/kafka.sh down
```

Individual steps: `uv run skewless compile`, `uv run skewless synth`, `engine/bin/skewless-engine produce|replay|dump|serve|loadgen`, and `uv run skewless bench-skew|bench-model|bench-leakage|bench-latency`. `scripts/bench.sh` shows the exact sequence.

## Results (SYNTHETIC data)

Every number here is copied from a file in `results/`. Each file records the command, data source, commit (`d924898`), date and machine (Apple M1 Ultra, 64 GB, shared with other workloads at 1-minute load average 9.8 to 12.6). **These are synthetic.** The data is 630,202 transactions over 90 days, 18,907 of them fraud (3.00%), seed 7. Model metrics on it measure how the generator was written, not how fraud behaves.

**Skew: online vs offline over a full Kafka replay** (`results/skew_synthetic.json`, synthetic)
- 630,202 records; 5,041,616 feature values compared (4,991,152 non-null); **0 mismatches**; 0 missing; 0 conflicting repeats.
- 6,308 records were too late; both paths gave them NULL.
- The replay was killed at offset 316,334 and resumed from the checkpoint at offset 299,999. 16,335 records were served twice, identically each time.
- The resume run processed 330,202 records at 210,238 records/s. At the end it held 9,879 entities, 12,184 buckets, at most 32 buckets per entity, and 32.9 MB of Go heap in use.

**Latency: feature read plus score at 5,000 req/s** (`results/latency_synthetic.json`, synthetic)
- 150,000 requests over 30 s, open loop, 0 errors. The server was warmed with 450,000 records and scored with the 233-tree LightGBM model.
- Inside the server (acceptance check, read every feature, score): p50 0.016 ms, **p99 0.030 ms**, p99.9 0.040 ms, max 0.255 ms.
- Client end to end over loopback HTTP, measured from each request's scheduled time: p50 0.127 ms, **p99 0.243 ms**, p99.9 3.743 ms, max 29.4 ms.
- The skew check on everything the HTTP path served (600,000 records including warm-up) found **0 mismatches**.

**Model: time-split LightGBM** (`results/model_synthetic.json`, synthetic)
- Split by event time: 70% train, 10% validation, 20% test (126,390 rows, 3.11% fraud).
- Test PR-AUC is 0.509 on raw fields only and 0.921 with the windowed features. The gain is 0.412, 95% CI [0.387, 0.437] (hour-block bootstrap, 1,000 resamples).
- ROC AUC is 0.942 and 0.993. It looks strong even for the raw model, which is why PR-AUC is the headline.

**Leakage: naive join vs point-in-time join** (`results/leakage_synthetic.json`, synthetic)

| Test PR-AUC | naive join incl. own row | naive join excl. own row |
|---|---|---|
| Naive model on naive features (what the team would report) | 0.957 | 0.960 |
| Same model on served features (what production gets) | 0.629 | 0.786 |
| Point-in-time model on served features (honest estimate) | 0.921 | 0.921 |
| **Offline inflation** (row 1 minus row 2), 95% CI | **0.328 [0.313, 0.344]** | **0.175 [0.165, 0.185]** |

The naive model's offline score is only 0.036 to 0.039 above the honest estimate, so nothing looks wrong offline. In production it does worse than the point-in-time model by 0.293 [0.279, 0.306] including its own row, and 0.136 [0.128, 0.144] excluding it.

### Targets from SPEC.md

| Target | Status |
|---|---|
| 0 online/offline mismatches over the full replay | **Met on synthetic** (630,202 records). Not yet run on IEEE-CIS. Feast baseline not run. |
| p99 feature read + score under 10 ms at 5,000 tps | **Met on synthetic**: 0.030 ms in-server, 0.243 ms end to end. Feast + Redis baseline not run. The request path does not yet append to Kafka (see limitations). |
| PR-AUC at least 0.05 above raw fields | **Not tested.** The synthetic gain (0.412) only reflects the generator; this target needs IEEE-CIS. |
| Measured naive-join inflation with 95% CI | **Met on synthetic.** Not yet run on IEEE-CIS. |

## Real data (IEEE-CIS)

The data is not in this repository and must not be committed (Kaggle competition rules). To get it:

1. Sign in to Kaggle.
2. Open the **IEEE-CIS Fraud Detection** competition, join it, and accept its rules.
3. Download `train_transaction.csv` and `train_identity.csv` into `data/ieee-cis/`. The folder is gitignored.

Then run `scripts/bench.sh ieee-cis`. It writes `results/*_ieee.json`, labeled as real data. Until the files are present, the real-data test skips. The loader mapping is documented in `src/skewless/ieee.py`, along with what the data cannot support: relative timestamps, anonymized entities, and no arrival times, so the real replay has no late events.

## Limitations

The main ones: there are no real-data numbers yet, and no Feast baseline. The HTTP request path appends to a local file, not Kafka. Watermark, partitioning, durability and scale are single-machine. [WALKTHROUGH.md](WALKTHROUGH.md#limitations) lists every limitation.

## Layout

```
features.toml                 the declaration (single source of truth)
src/skewless/                 spec, compiler, backfill, oracle, skew checker, synth, IEEE loader, ML, benchmarks
engine/                       Go: plan, engine (state, watermark), store (Pebble), model (LightGBM), kafkaio, CLI
tests/                        Python unit + integration tests (engine vs backfill vs brute force, Kafka path)
scripts/kafka.sh, bench.sh    local broker; full benchmark run
results/                      raw benchmark JSON (the only source of numbers above)
```
