#!/usr/bin/env bash
# Full benchmark run. Writes raw JSON to results/<name>_<data>.json.
#   scripts/bench.sh synthetic   seeded synthetic data (labeled synthetic in every file)
#   scripts/bench.sh ieee-cis    REAL data; needs data/ieee-cis/train_{transaction,identity}.csv
#   1. compile the declaration, generate (or convert) the log
#   2. produce it to Kafka; replay through the engine with a simulated crash
#      halfway, resuming from the Pebble checkpoint; dump the topic
#   3. skew check: served values vs the point-in-time backfill
#   4. time-split LightGBM, raw fields vs raw + windowed features
#   5. leaky (naive) join vs point-in-time join
#   6. latency: HTTP server warmed with the first WARM_N records, 5,000 req/s
#      for 30 s, then a skew check of everything the HTTP path served
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA="${1:-}"
BIN=engine/bin/skewless-engine
BROKERS="${SKEWLESS_KAFKA:-127.0.0.1:19092}"
RATE="${RATE:-5000}"
DURATION="${DURATION:-30s}"
RES="${RESULTS_DIR:-results}"
case "$DATA" in
  synthetic) OUT=build/synth; DD=data/synth; SUFFIX=synthetic; WARM_N="${WARM_N:-450000}" ;;
  ieee-cis)  OUT=build/ieee;  DD=data/ieee;  SUFFIX=ieee; WARM_N="${WARM_N:-400000}"; IEEE_SRC="${IEEE_SRC:-data/ieee-cis}" ;;
  *) echo "usage: $0 synthetic|ieee-cis" >&2; exit 2 ;;
esac
TOPIC="transactions-$SUFFIX-$(date +%Y%m%d%H%M%S)"
mkdir -p "$OUT" "$RES"

(cd engine && go build -o bin/skewless-engine ./cmd/skewless-engine)
uv run skewless compile --out build
if [[ "$DATA" == synthetic ]]; then
  uv run skewless synth --seed 7 --out "$DD" > /dev/null
else
  uv run skewless ieee --src "$IEEE_SRC" --out "$DD" > /dev/null
fi

scripts/kafka.sh up
"$BIN" produce --brokers "$BROKERS" --topic "$TOPIC" --in "$DD/events.jsonl" | tee "$OUT/produce.json"

rm -rf "$OUT/state" "$OUT/served.jsonl"
HALF=$(( $(wc -l < "$DD/events.jsonl") / 2 + 1234 ))
set +e
"$BIN" replay --brokers "$BROKERS" --topic "$TOPIC" --plan build/plan.json --state "$OUT/state" \
  --served "$OUT/served.jsonl" --checkpoint-every 50000 --crash-after "$HALF"
rc=$?
set -e
[[ $rc -eq 3 ]] || { echo "expected simulated crash (exit 3), got $rc" >&2; exit 1; }
"$BIN" replay --brokers "$BROKERS" --topic "$TOPIC" --plan build/plan.json --state "$OUT/state" \
  --served "$OUT/served.jsonl" --checkpoint-every 50000 | tee "$OUT/replay_resume.json"
"$BIN" dump --brokers "$BROKERS" --topic "$TOPIC" --out "$OUT/log.jsonl"

uv run skewless bench-skew --data-source "$DATA" --data-summary "$DD/summary.json" \
  --log "$OUT/log.jsonl" --served "$OUT/served.jsonl" --replay-run "$OUT/replay_resume.json" \
  --out "$RES/skew_$SUFFIX.json"
uv run skewless bench-model --data-source "$DATA" --data-summary "$DD/summary.json" \
  --log "$OUT/log.jsonl" --labels "$DD/labels.parquet" --model-out "$OUT/model.json" \
  --engine-bin "$BIN" --out "$RES/model_$SUFFIX.json"
uv run skewless bench-leakage --data-source "$DATA" --data-summary "$DD/summary.json" \
  --log "$OUT/log.jsonl" --labels "$DD/labels.parquet" --out "$RES/leakage_$SUFFIX.json"

"$BIN" serve --plan build/plan.json --model "$OUT/model.json" --warm "$OUT/log.jsonl" --warm-n "$WARM_N" \
  --addr 127.0.0.1:18080 --log-out "$OUT/http_log.jsonl" --served-out "$OUT/http_served.jsonl" &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do nc -z 127.0.0.1 18080 2>/dev/null && break; sleep 0.5; done
"$BIN" loadgen --url http://127.0.0.1:18080 --events "$OUT/log.jsonl" --skip "$WARM_N" \
  --rate "$RATE" --duration "$DURATION" --workers 128 --out "$OUT/loadgen.json" > /dev/null
kill $SERVER; wait $SERVER 2>/dev/null || true
uv run skewless bench-latency --data-source "$DATA" --data-summary "$DD/summary.json" \
  --loadgen "$OUT/loadgen.json" --log "$OUT/http_log.jsonl" --served "$OUT/http_served.jsonl" \
  --warm-n "$WARM_N" --model "$OUT/model.json" --out "$RES/latency_$SUFFIX.json"

echo "results written to $RES/*_$SUFFIX.json (topic $TOPIC)"
