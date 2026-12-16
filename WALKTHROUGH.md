# Walkthrough

This is a reading guide for learning the code before an interview. It covers the request path file by file, the hardest questions with honest answers and where the code answers each one, and every known limitation. All numbers quoted here come from `results/*_synthetic.json` and are **synthetic**.

## 1. The request path, file by file

### Definition: what a feature is

1. **`features.toml`** holds the eight features, the allowed lateness (300 s), and the raw model inputs. The comment at the top states the exact semantics.
2. **`src/skewless/spec.py`** parses and validates the declaration. It rejects unknown entities, unknown aggregates, windows that are not a multiple of the bucket size, and duplicate names. It also hashes the declaration text (`Spec.sha256`).
3. **`src/skewless/compile.py`** is the only place feature logic is written. It produces two plans:
   - `stream_plan()` groups features by `(entity, bucket_s)` so they share bucket state, and records `max_buckets` per group (used for eviction) and the model input order.
   - `backfill_sql()` emits DuckDB SQL. The module docstring explains the `A - C` decomposition: `A` is bucket totals from cumulative sums and two ASOF joins; `C` subtracts records that arrived at or after `e`, bounded by the watermark to `L/b + 2` buckets.
4. **`src/skewless/oracle.py`** is the definition written as an O(N²) loop. It shares no code with either path and exists so both can be tested against it.

### Data: the log

5. **`src/skewless/synth.py`** (synthetic) and **`src/skewless/ieee.py`** (real) write `events.jsonl` in arrival order, with labels in a separate parquet file. Labels are never in the log.
6. **`engine/internal/kafkaio/kafkaio.go`**: `ProduceLines` appends each event to a one-partition topic with an idempotent producer, so the order is fixed. `Consume` reads a range of offsets and checks that they are contiguous. `engine produce` refuses a non-empty topic so offsets start at 0.

### Live path: Kafka replay

7. **`engine/cmd/skewless-engine/main.go`, `cmdReplay`** follows these steps:
   1. Load the plan (`internal/plan/plan.go` validates it) and, optionally, the model.
   2. Open Pebble and `store.Load` the last checkpoint.
   3. Start consuming at `LastOffset + 1`.
   4. For each record: decode it, call `Process`, and write the served line (`writeServed`).
   5. Every 50,000 records, flush and fsync the served file, then checkpoint.

   The order matters: output goes first, then state. A crash can duplicate served lines but cannot lose them. `--crash-after` simulates a crash by exiting without the final checkpoint.
8. **`engine/internal/engine/engine.go`, `Process`** is the core. In order:
   1. Reject a record whose offset is not after the last one. Log order is the contract.
   2. Decide `Accepted` against the watermark (`maxT - AllowedLatenessS`).
   3. For each feature, look up the entity's `series` and call `rangeSum(B-n+1, B)`. A missing entity value or a too-late record gives `Valid=false` (NULL).
   4. `fillInputs` builds the model vector: raw inputs, then features, with NaN for NULL. Then score. The timer stops here, so "feature read plus score" excludes the update.
   5. **Only then** add the record to state, so it never sees itself.
   6. If `maxT` advanced, evict this record's own entities below `minLiveIdx`. `Sweep` (every 100,000 records and at the end of a replay) evicts idle entities and deletes empty ones.
9. **`engine/internal/engine/state.go`** stores one `series` per entity: a slice of `bucket{Idx, Count, Sum}` sorted by bucket. `add` has a fast path for in-order arrivals. `minLiveIdx` is the eviction floor: any record accepted from now on has event time at least `maxT - L`, so its window cannot start before `floor((maxT - L)/b) - max_buckets + 1`.
10. **`engine/internal/engine/checkpoint.go`** and **`engine/internal/store/store.go`**: `DrainDirty` yields the entities changed since the last checkpoint, varint-encoded. `Checkpoint` writes them, plus the meta (offset, `maxT`, counters, declaration hash), in one synced Pebble batch. `Restore` refuses a checkpoint written for a different declaration.
11. **`engine/internal/model/model.go`** evaluates a LightGBM `dump_model()` JSON. `predict` mirrors LightGBM's numerical decision rule:
    - NaN becomes 0 unless the node's missing type is NaN.
    - Missing values (NaN, or zero when the missing type is Zero) go to the default child.
    - Otherwise the rule is `<=` threshold.

### Live path: HTTP

12. **`engine/cmd/skewless-engine/serve.go`** warms the engine from the first N log records. `score` handles each request: decode it, lock, `apply` (assign the next offset, `Process`, append the event to the log file and the served line to the served file), unlock, and respond. The mutex order is the log order, so the HTTP traffic can be backfilled and skew-checked afterwards. The benchmark does exactly that.
13. **`engine/cmd/skewless-engine/loadgen.go`** is an open-loop load generator. Request `i` is due at `start + i/rate`, and its latency is measured from that due time. A server stall therefore shows up as latency instead of quietly lowering the offered rate (coordinated omission).

### Training path and checks

14. **`src/skewless/backfill.py`** runs the compiled SQL in DuckDB with 4 threads and a 2 GB limit.
15. **`src/skewless/skew.py`, `check`** joins served values with the backfill on offset. It counts mismatches per feature with `IS DISTINCT FROM` (so NULL vs value is a mismatch), plus records missing from the served file, served records not in the log, and offsets served twice with different values.
16. **`src/skewless/ml.py`**:
    - `build_frames` makes aligned point-in-time and naive frames.
    - `naive_sql` is the leaky tumbling-window join, with and without the row's own contribution.
    - `time_split` splits by event time (70% train, 10% validation, 20% test).
    - `train` is LightGBM with early stopping on validation average precision, 4 threads, deterministic.
    - `export_for_engine` writes the model JSON the Go evaluator reads.
17. **`src/skewless/metrics.py`** has `average_precision` (tested equal to sklearn, with ties and weights) and `block_bootstrap`, which resamples whole hours with the same resample for every score vector, so differences are paired.
18. **`src/skewless/bench.py`** and **`src/skewless/results.py`** run each benchmark and write raw JSON with command, data source, commit, date and machine. `scripts/bench.sh` runs the whole sequence.

### Tests worth reading first

- `tests/test_backfill.py`: the compiled SQL equals the brute-force definition on 12 randomized logs with out-of-order, too-late and null-key records.
- `tests/test_stream_vs_backfill.py`: the Go engine has zero skew against both the backfill and the definition. It stays at zero after a simulated crash and resume. The checker catches a single corrupted value.
- `engine/internal/engine/engine_test.go`: the engine equals the definition with eviction off and on, and the memory bound holds on a hot key.
- `tests/test_kafka_path.py`: produce, replay from Kafka, dump, then the skew check. The dumped topic equals the input exactly.

## 2. The hardest interview questions

### Q1. "You say zero skew. Why should I believe it?"

Three independent implementations of one definition agree:

- the Go engine (incremental, in memory);
- the DuckDB backfill (set-based, the `A - C` decomposition);
- a brute-force loop.

They agree on randomized logs built to be nasty: out of order, too late, null keys, equal timestamps. The checker has no tolerance (values are integers). It accounts for every record, not just the ones that joined, and a test shows it catches one corrupted value.

On the full synthetic replay that is 5,041,616 values with 0 mismatches. That includes a crash at offset 316,334 and a resume from the checkpoint at 299,999, after which 16,335 records were served twice, identically. Zero also held for the 600,000 records the HTTP server processed: 450,000 warm-up records, then 150,000 requests at 5,000 req/s.

*Honest limits:*
- Zero is shown on synthetic data.
- The real data has no arrival disorder.
- Zero means the two paths agree with *each other and the definition*. It does not mean the definition is the best feature.

*Code:* `src/skewless/skew.py`, `tests/test_backfill.py`, `tests/test_stream_vs_backfill.py`, `results/skew_synthetic.json`.

### Q2. "What does the engine do with an event that arrives after its window closed, and what does each choice cost?"

The watermark is the maximum event time seen minus 300 s. A record behind it is still **scored**, because a payment needs a decision, but all its windowed features are NULL and it is **not added** to state. The backfill applies the same rule, so training rows for those records also have NULLs. That gives no skew, at the cost of those records losing their history: 6,308 of 630,202 (1.0%) in the synthetic run.

Records that are late but within 300 s are accepted. They count for records that arrive after them, not for records already scored, because arrival order is part of the definition.

The alternatives and their costs:
- **Keep old buckets and admit very late events.** Memory grows on every entity, and the training set must still reproduce arrival order.
- **Drop late events unscored.** Unacceptable for payments.
- **Correct earlier features retroactively.** That changes values that were already served, which creates skew by construction.
- **Raise `L`.** Fewer NULLs, but more buckets retained per entity: the bound is `n + L/b + 1`.

One more cost: the watermark is driven by the maximum event time, so one record with a far-future timestamp would make everything after it "too late". Nothing clamps event time to processing time yet.

*Code:* `engine/internal/engine/engine.go` (`Process`, the `Accepted` line), the `acc` table in `compile.backfill_sql`, `tests/test_backfill.py::test_too_late_event_gets_null_features_and_no_state`.

### Q3. "Show the offline inflation from a naive join, and explain why it disappears in production."

The naive join aggregates per tumbling window and joins each row back to its own window. Each training row then sees its own amount plus every later event in that window, including the rest of a fraud burst.

On synthetic test data (from `results/leakage_synthetic.json`):

| | PR-AUC |
|---|---|
| Naive model on naive features (offline) | 0.957 |
| Same model on the features production actually serves | 0.629 |
| Inflation, 95% CI (hour-block bootstrap) | 0.328 [0.313, 0.344] |

Excluding the row's own contribution still leaves an inflation of 0.175 [0.165, 0.185]. So it is not just an off-by-one: future events alone do it.

Why it disappears in production: the features' distribution shifts. Mean `card_count_10m` on test is 1.087 under the naive join and 0.092 when served. The model learned thresholds on a distribution it never sees live.

The dangerous part: the naive model's offline score is only 0.036 above the honest point-in-time estimate (0.921). Nothing looks wrong until production.

*Code:* `ml.naive_sql`, `bench._leakage_variant`, `results/leakage_synthetic.json`.

### Q4. "Why a time-based split and precision-recall, not a random split and accuracy?"

**Accuracy:** with 3% positives, "never fraud" is 97% accurate.

**ROC AUC:** it is dominated by ranking the large negative class. In the synthetic run the raw-fields model has ROC AUC 0.942 but PR-AUC only 0.509. Average precision moves when the top of the ranking (the cases an analyst reviews) improves.

**Random split:** fraud comes in bursts on one card. A random split puts part of a burst in training and the rest in test, and the model gets graded on neighbours it has already seen. A time split evaluates on a later period, as deployment does, and it also exposes drift.

**Bootstrap:** the CI resamples whole hours, not rows, for the same burst reason. Bursts crossing an hour boundary are still split, so it is an approximation.

*Code:* `ml.time_split`, `metrics.py` (module docstring), `results/model_synthetic.json`.

### Q5. "State design: how do you bound memory per entity, keep reads fast, and recover after a crash?"

**Memory.** Buckets per `(entity, bucket size)`, kept in a sorted slice. Eviction below `floor((maxT - L)/b) - max_buckets + 1` is safe because no future accepted record can reach it. That bounds each entity at `max_buckets + L/b + 1` buckets, whatever the traffic, which matters for the email-domain hot key (38% of traffic). A Go test drives 100,000 records through one key and checks the bound. At the end of the synthetic replay there were 9,879 entities, 12,184 buckets, at most 32 buckets per entity, and 32.9 MB of Go heap in use.

**Reads.** A read sums at most `n` buckets, and there is no I/O on the read path. In-server feature read plus score, including scoring the 233-tree model, had p99 0.030 ms at 5,000 req/s. Read and score were not timed separately.

**Recovery.** Every 50,000 records the served output is flushed and fsynced, then dirty buckets and the offset go into one synced Pebble batch. On restart, load the checkpoint and resume at `offset + 1`. Processing is deterministic, so replayed records get the same values. The crash test shows 16,335 repeats, all identical.

*Costs:*
- up to 50,000 records of replay after a crash;
- served output is at-least-once;
- one process holds all state, with no replication.

*Code:* `engine/internal/engine/state.go`, `engine.go` (`Process`, `Sweep`, `minLiveIdx`), `checkpoint.go`, `internal/store/store.go`, `cmdReplay` in `cmd/skewless-engine/main.go`.

### Q6. "Evaluation discipline from your IBM grading work: how does your ground truth stay valid as the data changes?"

The ground truth is the **definition**, not a stored file of expected values. The oracle computes features from any log, so the tests generate fresh randomized logs instead of comparing against a snapshot that goes stale. The skew checker recomputes the truth from the log every time it runs.

Changing a feature changes the declaration hash. Plans carry that hash, and a checkpoint written under a different declaration is refused (`Engine.Restore`), so state can't silently mix definitions.

Every results file records the commit, data source and machine, so a number can always be traced to the code and data that produced it. Synthetic and real results are labeled in the file itself.

*Honest limit:* labels are taken as given, and there is no label-delay model (chargebacks arrive weeks later). A production evaluation would only use labels that were known at training time.

*Code:* `src/skewless/oracle.py`, `spec.py` (`sha256`), `engine/internal/engine/checkpoint.go` (`Restore`), `src/skewless/results.py`.

### Shorter ones that may come up

- **Why Go, not Rust?** Rust isn't installed here, and Go gave a static binary, a mature Kafka client and Pebble. The engine is not CPU-bound at 5,000 tps (in-server p99 0.030 ms), so Rust's advantages would not show up in these targets.
- **Why Pebble, not RocksDB?** It has the same LSM design and is pure Go, so no cgo and no Homebrew RocksDB build. State is served from memory anyway; the store is only for recovery.
- **Why one partition?** It gives a total order, which makes "earlier in the log" and a single watermark well defined. The ceiling is one consumer, measured at 210,238 records/s on the resume replay.
- **Why integer milli-units?** Exact sums let the checker require exact equality, so there is no tolerance to hide real skew.

## 3. Limitations

**Data and evidence**
- All numbers are synthetic. IEEE-CIS has not been run, because it needs a Kaggle download only the user can do.
- Model metrics on synthetic data measure the generator, which was written with velocity-driven fraud. The 0.412 PR-AUC gain over raw fields is not evidence about real fraud. The PR-AUC target is untested.
- IEEE-CIS has no arrival times. The real replay will be in `TransactionDT` order, with no late or out-of-order events, so lateness handling is only exercised on synthetic data.
- IEEE-CIS entities are proxies: `card_id` is `card1`..`card6` joined (anonymized, not necessarily one card), `device_id` is `DeviceInfo` (a device model string, mostly missing), and `TransactionDT` is a relative offset, so "hour of day" is an hour of a relative clock.
- The leakage size depends on which naive join is measured (a tumbling-window join on entity and window). Other leaky joins would give other numbers.
- Bootstrap CIs cover test-set sampling only, not training variance (one generator seed, one training seed). Hour blocks split bursts that cross an hour boundary.
- Labels are assumed known for every training row. There is no chargeback-delay model and no label-derived features.

**Baselines not run**
- No Feast baseline for skew (batch-materialized online store) or latency (Feast with Redis). The SPEC's comparisons against them are not done.

**Engine and serving**
- The HTTP request path appends events to a local file, not to Kafka. The latency numbers therefore exclude a durable log append. Producing to Kafka in lock order is the next step.
- Single process, single mutex. Scoring is serialized on one core. There is no horizontal scaling, no replication, and no failover.
- One Kafka partition, one global watermark. Scaling out needs per-partition watermarks (minimum across partitions) and partitioned state.
- The watermark follows the maximum event time. One far-future timestamp would mark everything after it too late, and nothing clamps event time to processing time.
- Too-late records get NULL features. This is a choice with a cost (1.0% of synthetic records).
- Bucket granularity: a window covers between `W - b` and `W` of history, and it includes same-bucket records that arrived earlier even when their event time is a few seconds later.
- Only count and sum. No distinct counts, ratios or last-value features, and no on-demand transforms.
- Checkpoints run every 50,000 records, so recovery replays up to that many. Served output is at-least-once (repeats are identical, and the checker verifies that).
- The model evaluator supports binary objectives with numerical splits only. Scores are not calibrated. Shadow comparison of feature sets is not built.
- The HTTP server has no authentication, TLS or request validation beyond JSON decoding.

**Measurement conditions**
- The load generator and server share the machine and talk over loopback. The machine was shared with other workloads (1-minute load average 9.8 to 12.6), and that noise likely dominates the client p99.9 (3.743 ms) and max (29.4 ms).
- The latency run is 30 s at a fixed 5,000 req/s. Higher rates and saturation were not measured.
- The backfill and skew checker load the whole log into DuckDB (2 GB limit). They were tested up to 630,202 records.

**Process**
- CI (`.github/workflows/ci.yml`) has never run: no remote exists, by instruction. Its Kafka service container (`apache/kafka:3.9.0`) is unverified. The Kafka test skips if the broker is unreachable.
- Redpanda was replaced by Apache Kafka 4.4 from Homebrew, because Redpanda needs Docker, which this machine lacks.
