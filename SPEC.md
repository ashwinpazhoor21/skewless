# Skewless: Point-in-Time Feature Engine for Real-Time Fraud Scoring: spec

_A streaming feature engine that computes the same windowed features for training and for live scoring, so a fraud model sees no future data offline and no stale data online; the hard part is exact agreement between the two paths with late and out-of-order events inside a latency bound._

Status: Building (started 2026-12-16). Success metrics are fixed here **before** building; results are only what the committed benchmarks produce.

## Success metrics (set before building)
- Online and offline feature mismatches over the full IEEE-CIS replay (about 590,000 transactions): baseline Feast with a batch-materialized online store; target 0
- p99 feature read plus model score latency at 5,000 transactions per second on one machine: baseline Feast with Redis; target under 10 ms
- Precision-recall AUC on the time-ordered holdout: baseline the same model on raw fields with no windowed features; target at least 0.05 higher
- Offline score inflation from a naive (leaky) join against the point-in-time join: baseline the naive join; target a measured gap reported with 95% confidence interval

## Architecture
- Features are declared once (entity, window, aggregate) and compiled to two plans: a streaming plan for live updates and a backfill plan for training sets.
- Stream path consumes transactions from Redpanda in event time with watermarks; windowed aggregates are kept in an embedded store (RocksDB) and served from memory.
- Backfill path replays the same log to build point-in-time-correct training rows: each label joins only feature values that existed before its timestamp.
- Skew checker replays the stream, records what the live path served for every event, and compares it value by value with the backfill.
- Model is gradient-boosted trees trained on the IEEE-CIS fraud dataset in time order, with a time-based split and calibrated scores.
- Scoring service returns features plus score per transaction; shadow mode compares a new feature set against the current one before it is used.

## Stack
Rust or Go (stream engine), Python (training, evaluation), Redpanda (Kafka API), RocksDB, LightGBM, DuckDB (backfill), Feast (baseline), GitHub Actions

## Adaptations for this machine
- Streaming log: Redpanda needs Docker, which this Mac lacks. Use Apache Kafka in KRaft mode from Homebrew (same Kafka API), or an embedded append-only log if Kafka is impractical; say which in the README.
- Data: IEEE-CIS (Kaggle) needs the user to sign in and accept the competition rules, then place the CSVs in data/ieee-cis/ (gitignored; never committed, per Kaggle terms). Until then, develop against a seeded synthetic transaction generator, clearly labeled synthetic in every result. Real-data results are reported only from the real files.

## Scope
- **minimal_version**: Sliding-window count and sum features on one entity, the backfill path, and the skew checker showing zero mismatches on a replay. Shippable in the first three weeks.
- **in**: Late and out-of-order events with watermarks; Multi-entity features (card, device, email domain); Time-split training and precision-recall evaluation; Latency benchmark for feature read plus score; Shadow comparison of feature sets
- **out**: Deep or graph models; A labeling or case-review UI; Distributed state across machines; Real payment data

## Milestones
- Week 1-2: feature declarations, stream path, embedded state
- Week 3: backfill path and skew checker; minimal version tagged
- Week 4: late events, multi-entity features
- Week 5: model training, the leaky-join baseline, latency benchmark
- Week 6: Feast comparison, shadow mode, README with results

## Interview questions this must answer
- Training-serving skew and label leakage: show the measured offline inflation from a naive join and why it disappears in production.
- Event time, watermarks and late data: what the engine does with an event that arrives after its window closed, and the cost of each choice.
- Why a time-based split and precision-recall, not accuracy or a random split, for a problem with rare positives and drift.
- State design for sliding windows at low latency: bucketed aggregates, memory bound per entity, recovery after a crash.
- Evaluation discipline carried over from the IBM grading work: ground truth that stays valid as the data changes.

## Risks
- Can slide into a Kaggle model exercise; the engine and the skew checker are the project, the model is the workload.
- IEEE-CIS timestamps are relative offsets and fields are anonymized; say so, and keep claims to what the data supports.
- Model training here is classical, so it only partly answers postings that mean LLM post-training.

## Rules
- Every number in the README comes from a committed script and its raw output in `results/`, with the command, data, commit, date and machine.
- Baselines are run locally on the same machine and data; published figures are never quoted as ours.
- Not built yet: anything listed under out of scope.
