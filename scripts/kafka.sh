#!/usr/bin/env bash
# Single-node Apache Kafka (KRaft mode, Homebrew) for local runs.
# Stands in for Redpanda, which needs Docker (not available on this Mac).
# Repo-local data dir and non-default ports so it cannot collide with
# any other Kafka on the machine. Usage: scripts/kafka.sh up|down|status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/.kafka"
KAFKA_BIN="${KAFKA_BIN:-/opt/homebrew/opt/kafka/bin}"
PORT="${SKEWLESS_KAFKA_PORT:-19092}"
CPORT="${SKEWLESS_KAFKA_CONTROLLER_PORT:-19093}"
CONF="$DIR/server.properties"
PIDFILE="$DIR/kafka.pid"

write_conf() {
  mkdir -p "$DIR/logs"
  cat > "$CONF" <<CONF
process.roles=broker,controller
node.id=1
controller.quorum.bootstrap.servers=localhost:$CPORT
listeners=PLAINTEXT://127.0.0.1:$PORT,CONTROLLER://127.0.0.1:$CPORT
advertised.listeners=PLAINTEXT://127.0.0.1:$PORT,CONTROLLER://127.0.0.1:$CPORT
inter.broker.listener.name=PLAINTEXT
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
log.dirs=$DIR/logs
num.partitions=1
offsets.topic.replication.factor=1
share.coordinator.state.topic.replication.factor=1
share.coordinator.state.topic.min.isr=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
log.retention.hours=-1
auto.create.topics.enable=false
CONF
}

case "${1:-}" in
  up)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "kafka already running (pid $(cat "$PIDFILE")) on 127.0.0.1:$PORT"; exit 0
    fi
    write_conf
    if [[ ! -f "$DIR/logs/meta.properties" ]]; then
      "$KAFKA_BIN/kafka-storage" format --standalone -t "$("$KAFKA_BIN/kafka-storage" random-uuid)" -c "$CONF" >/dev/null
    fi
    # Keep the JVM small: other workloads share this machine.
    KAFKA_HEAP_OPTS="-Xms256m -Xmx512m" LOG_DIR="$DIR/applogs" \
      nohup "$KAFKA_BIN/kafka-server-start" "$CONF" > "$DIR/server.out" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 60); do
      if nc -z 127.0.0.1 "$PORT" 2>/dev/null; then echo "kafka up on 127.0.0.1:$PORT (pid $(cat "$PIDFILE"))"; exit 0; fi
      sleep 1
    done
    echo "kafka did not start; see $DIR/server.out" >&2; exit 1 ;;
  down)
    if [[ -f "$PIDFILE" ]]; then
      PID="$(cat "$PIDFILE")"
      kill "$PID" 2>/dev/null || true
      for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
      rm -f "$PIDFILE"; echo "kafka stopped"
    else echo "kafka not running"; fi ;;
  status)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "running pid $(cat "$PIDFILE") 127.0.0.1:$PORT"; else echo "not running"; fi ;;
  *) echo "usage: $0 up|down|status" >&2; exit 2 ;;
esac
