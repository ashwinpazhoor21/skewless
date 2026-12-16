// Command skewless-engine is the live path: it produces the log to Kafka,
// replays it through the stream engine (recording what it served), dumps the
// log for the backfill, and serves features plus score over HTTP.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"skewless/internal/engine"
	"skewless/internal/kafkaio"
	"skewless/internal/model"
	"skewless/internal/plan"
	"skewless/internal/store"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "produce":
		err = cmdProduce(os.Args[2:])
	case "dump":
		err = cmdDump(os.Args[2:])
	case "replay":
		err = cmdReplay(os.Args[2:])
	case "serve":
		err = cmdServe(os.Args[2:])
	case "loadgen":
		err = cmdLoadgen(os.Args[2:])
	case "predict":
		err = cmdPredict(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: skewless-engine produce|dump|replay|serve|loadgen|predict [flags]")
	os.Exit(2)
}

func brokerList(s string) []string { return strings.Split(s, ",") }

func cmdProduce(args []string) error {
	fs := flag.NewFlagSet("produce", flag.ExitOnError)
	brokers := fs.String("brokers", "127.0.0.1:19092", "")
	topic := fs.String("topic", "transactions", "")
	in := fs.String("in", "", "JSONL events in arrival order (no offsets)")
	fs.Parse(args)
	ctx := context.Background()
	if err := kafkaio.EnsureTopic(ctx, brokerList(*brokers), *topic); err != nil {
		return err
	}
	end, err := kafkaio.EndOffset(ctx, brokerList(*brokers), *topic)
	if err != nil {
		return err
	}
	if end != 0 {
		return fmt.Errorf("topic %s already has %d records; use a fresh topic so offsets start at 0", *topic, end)
	}
	f, err := os.Open(*in)
	if err != nil {
		return err
	}
	defer f.Close()
	t0 := time.Now()
	n, err := kafkaio.ProduceLines(ctx, brokerList(*brokers), *topic, f)
	if err != nil {
		return err
	}
	return printJSON(map[string]any{"produced": n, "topic": *topic, "seconds": time.Since(t0).Seconds()})
}

func cmdDump(args []string) error {
	fs := flag.NewFlagSet("dump", flag.ExitOnError)
	brokers := fs.String("brokers", "127.0.0.1:19092", "")
	topic := fs.String("topic", "transactions", "")
	out := fs.String("out", "", "JSONL with offsets")
	fs.Parse(args)
	ctx := context.Background()
	end, err := kafkaio.EndOffset(ctx, brokerList(*brokers), *topic)
	if err != nil {
		return err
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	err = kafkaio.Consume(ctx, brokerList(*brokers), *topic, 0, end, func(off int64, v []byte) error {
		if len(v) < 2 || v[0] != '{' {
			return fmt.Errorf("offset %d: not a JSON object", off)
		}
		w.WriteString(`{"offset":`)
		w.WriteString(strconv.FormatInt(off, 10))
		w.WriteByte(',')
		w.Write(v[1:])
		return w.WriteByte('\n')
	})
	if err != nil {
		return err
	}
	if err := w.Flush(); err != nil {
		return err
	}
	return printJSON(map[string]any{"dumped": end, "topic": *topic})
}

func loadEngine(planPath, modelPath string) (*engine.Engine, error) {
	p, err := plan.Load(planPath)
	if err != nil {
		return nil, err
	}
	var sc engine.Scorer
	if modelPath != "" {
		m, err := model.Load(modelPath)
		if err != nil {
			return nil, err
		}
		if len(m.FeatureNames) != len(p.ModelInputs) {
			return nil, fmt.Errorf("model has %d inputs, plan %d", len(m.FeatureNames), len(p.ModelInputs))
		}
		for i, n := range m.FeatureNames {
			if n != p.ModelInputs[i] {
				return nil, fmt.Errorf("model input %d is %q, plan says %q", i, n, p.ModelInputs[i])
			}
		}
		sc = m
	}
	return engine.New(p, sc)
}

// writeServed appends one served record as a JSON line.
func writeServed(w *bufio.Writer, p *plan.Plan, r *engine.Result) {
	w.WriteString(`{"offset":`)
	w.WriteString(strconv.FormatInt(r.Offset, 10))
	w.WriteString(`,"txn_id":`)
	b, _ := json.Marshal(r.TxnID)
	w.Write(b)
	w.WriteString(`,"accepted":`)
	w.WriteString(strconv.FormatBool(r.Accepted))
	for i, f := range p.Features {
		w.WriteString(`,"`)
		w.WriteString(f.Name)
		w.WriteString(`":`)
		if r.Valid[i] {
			w.WriteString(strconv.FormatInt(r.Values[i], 10))
		} else {
			w.WriteString("null")
		}
	}
	if r.HasScore {
		w.WriteString(`,"raw":`)
		w.WriteString(strconv.FormatFloat(r.Raw, 'g', 17, 64))
		w.WriteString(`,"score":`)
		w.WriteString(strconv.FormatFloat(r.Score, 'g', 17, 64))
	}
	w.WriteString("}\n")
}

func cmdReplay(args []string) error {
	fs := flag.NewFlagSet("replay", flag.ExitOnError)
	planPath := fs.String("plan", "build/plan.json", "")
	modelPath := fs.String("model", "", "LightGBM dump_model JSON (optional)")
	stateDir := fs.String("state", "", "Pebble checkpoint directory")
	servedPath := fs.String("served", "", "append served values here (JSONL)")
	source := fs.String("source", "kafka", "kafka or file")
	brokers := fs.String("brokers", "127.0.0.1:19092", "")
	topic := fs.String("topic", "transactions", "")
	logPath := fs.String("log", "", "log JSONL with offsets (source=file)")
	ckEvery := fs.Int64("checkpoint-every", 50_000, "records between checkpoints")
	crashAfter := fs.Int64("crash-after", 0, "exit without a final checkpoint after N records (crash test)")
	fs.Parse(args)
	if *stateDir == "" || *servedPath == "" {
		return fmt.Errorf("--state and --served are required")
	}
	eng, err := loadEngine(*planPath, *modelPath)
	if err != nil {
		return err
	}
	st, err := store.Open(*stateDir)
	if err != nil {
		return err
	}
	defer st.Close()
	restored, err := st.Load(eng)
	if err != nil {
		return err
	}
	start := eng.LastOffset() + 1
	sf, err := os.OpenFile(*servedPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer sf.Close()
	w := bufio.NewWriterSize(sf, 1<<20)

	var res engine.Result
	var n int64
	lastCheckpoint := eng.LastOffset()
	t0 := time.Now()
	handle := func(off int64, v []byte) error {
		var ev engine.Event
		if err := json.Unmarshal(v, &ev); err != nil {
			return fmt.Errorf("offset %d: %w", off, err)
		}
		ev.Offset = off
		if err := eng.Process(&ev, &res); err != nil {
			return err
		}
		writeServed(w, eng.Plan, &res)
		n++
		if *crashAfter > 0 && n == *crashAfter {
			// Simulated crash: output since the last checkpoint is on disk,
			// state since the last checkpoint is lost.
			w.Flush()
			sf.Sync()
			fmt.Fprintf(os.Stderr, "simulated crash at offset %d after %d records; last checkpoint covers offsets up to %d\n", off, n, lastCheckpoint)
			os.Exit(3)
		}
		if n%*ckEvery == 0 {
			// Output first, then state: after a crash the log is replayed from
			// the checkpoint, so served lines may repeat but are never missing.
			if err := w.Flush(); err != nil {
				return err
			}
			if err := sf.Sync(); err != nil {
				return err
			}
			if _, err := st.Checkpoint(eng); err != nil {
				return err
			}
			lastCheckpoint = eng.LastOffset()
		}
		return nil
	}

	ctx := context.Background()
	switch *source {
	case "kafka":
		end, err := kafkaio.EndOffset(ctx, brokerList(*brokers), *topic)
		if err != nil {
			return err
		}
		err = kafkaio.Consume(ctx, brokerList(*brokers), *topic, start, end, handle)
		if err != nil {
			return err
		}
	case "file":
		f, err := os.Open(*logPath)
		if err != nil {
			return err
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() {
			var hdr struct {
				Offset int64 `json:"offset"`
			}
			if err := json.Unmarshal(sc.Bytes(), &hdr); err != nil {
				return err
			}
			if hdr.Offset < start {
				continue
			}
			if err := handle(hdr.Offset, sc.Bytes()); err != nil {
				return err
			}
		}
		if err := sc.Err(); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown source %q", *source)
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if err := sf.Sync(); err != nil {
		return err
	}
	eng.Sweep()
	if _, err := st.Checkpoint(eng); err != nil {
		return err
	}
	secs := time.Since(t0).Seconds()
	runtime.GC() // so heap in use reflects live state, not garbage
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return printJSON(map[string]any{
		"go_heap_inuse_bytes":      ms.HeapInuse,
		"restored_from_checkpoint": restored,
		"start_offset":             start,
		"processed_this_run":       n,
		"last_offset":              eng.LastOffset(),
		"late_dropped_total":       eng.LateDropped(),
		"state":                    eng.Stats(),
		"seconds":                  secs,
		"records_per_second":       float64(n) / secs,
	})
}

// cmdPredict scores input vectors, for the Go/Python model parity test.
func cmdPredict(args []string) error {
	fs := flag.NewFlagSet("predict", flag.ExitOnError)
	modelPath := fs.String("model", "", "")
	fs.Parse(args)
	m, err := model.Load(*modelPath)
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for sc.Scan() {
		var x []*float64
		if err := json.Unmarshal(sc.Bytes(), &x); err != nil {
			return err
		}
		v := make([]float64, len(x))
		for i, p := range x {
			if p == nil {
				v[i] = nan()
			} else {
				v[i] = *p
			}
		}
		raw, _ := m.Predict(v)
		w.WriteString(strconv.FormatFloat(raw, 'g', 17, 64))
		w.WriteByte('\n')
	}
	return sc.Err()
}

func printJSON(v any) error {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
