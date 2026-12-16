#!/usr/bin/env bash
# Full benchmark run on SYNTHETIC data. Writes raw JSON to results/*_synthetic.json.
#   1. compile the declaration, generate the seeded synthetic log
#   2. produce it to Kafka; replay through the engine with a simulated crash
#      halfway, resuming from the Pebble checkpoint; dump the topic
#   3. skew check: served values vs the point-in-time backfill
#   4. time-split LightGBM, raw fields vs raw + windowed features
#   5. leaky (naive) join vs point-in-time join
#   6. latency: HTTP server warmed with the first 450,000 records, 5,000 req/s
#      for 30 s, then a skew check of everything the HTTP path served
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BIN=engine/bin/skewless-engine
OUT=build/synth
BROKERS="${SKEWLESS_KAFKA:-127.0.0.1:19092}"
TOPIC="transactions-synth-$(date +%Y%m%d%H%M%S)"
WARM_N=450000
RATE="${RATE:-5000}"
DURATION="${DURATION:-30s}"
mkdir -p "$OUT" results

(cd engine && go build -o bin/skewless-engine ./cmd/skewless-engine)
uv run skewless compile --out build
uv run skewless synth --seed 7 --out data/synth > /dev/null

scripts/kafka.sh up
"$BIN" produce --brokers "$BROKERS" --topic "$TOPIC" --in data/synth/events.jsonl | tee "$OUT/produce.json"

rm -rf "$OUT/state" "$OUT/served.jsonl"
HALF=$(( $(wc -l < data/synth/events.jsonl) / 2 + 1234 ))
set +e
"$BIN" replay --brokers "$BROKERS" --topic "$TOPIC" --plan build/plan.json --state "$OUT/state" \
  --served "$OUT/served.jsonl" --checkpoint-every 50000 --crash-after "$HALF"
rc=$?
set -e
[[ $rc -eq 3 ]] || { echo "expected simulated crash (exit 3), got $rc" >&2; exit 1; }
"$BIN" replay --brokers "$BROKERS" --topic "$TOPIC" --plan build/plan.json --state "$OUT/state" \
  --served "$OUT/served.jsonl" --checkpoint-every 50000 | tee "$OUT/replay_resume.json"
"$BIN" dump --brokers "$BROKERS" --topic "$TOPIC" --out "$OUT/log.jsonl"

uv run skewless bench-skew --data-source synthetic --data-summary data/synth/summary.json \
  --log "$OUT/log.jsonl" --served "$OUT/served.jsonl" --replay-run "$OUT/replay_resume.json" \
  --out results/skew_synthetic.json
uv run skewless bench-model --data-source synthetic --data-summary data/synth/summary.json \
  --log "$OUT/log.jsonl" --labels data/synth/labels.parquet --model-out "$OUT/model.json" \
  --engine-bin "$BIN" --out results/model_synthetic.json
uv run skewless bench-leakage --data-source synthetic --data-summary data/synth/summary.json \
  --log "$OUT/log.jsonl" --labels data/synth/labels.parquet --out results/leakage_synthetic.json

"$BIN" serve --plan build/plan.json --model "$OUT/model.json" --warm "$OUT/log.jsonl" --warm-n "$WARM_N" \
  --addr 127.0.0.1:18080 --log-out "$OUT/http_log.jsonl" --served-out "$OUT/http_served.jsonl" &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do nc -z 127.0.0.1 18080 2>/dev/null && break; sleep 0.5; done
"$BIN" loadgen --url http://127.0.0.1:18080 --events "$OUT/log.jsonl" --skip "$WARM_N" \
  --rate "$RATE" --duration "$DURATION" --workers 128 --out "$OUT/loadgen.json" > /dev/null
kill $SERVER; wait $SERVER 2>/dev/null || true
uv run skewless bench-latency --data-source synthetic --data-summary data/synth/summary.json \
  --loadgen "$OUT/loadgen.json" --log "$OUT/http_log.jsonl" --served "$OUT/http_served.jsonl" \
  --warm-n "$WARM_N" --model "$OUT/model.json" --out results/latency_synthetic.json

echo "results written to results/*_synthetic.json (topic $TOPIC)"
