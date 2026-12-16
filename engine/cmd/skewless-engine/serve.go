package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"runtime"
	"sort"
	"sync"
	"time"

	"skewless/internal/engine"
)

func nan() float64 { return math.NaN() }

// server is the request path: one engine behind one mutex. The mutex order is
// the log order; every request is appended to the log file in that order, so
// the backfill can replay exactly what was served.
type server struct {
	mu        sync.Mutex
	eng       *engine.Engine
	next      int64
	res       engine.Result
	logW      *bufio.Writer
	servedW   *bufio.Writer
	readScore []int64 // ns, feature read + score, per request
	handler   []int64 // ns, handler entry to response written
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	planPath := fs.String("plan", "build/plan.json", "")
	modelPath := fs.String("model", "", "")
	warm := fs.String("warm", "", "log JSONL with offsets used to warm state")
	warmN := fs.Int64("warm-n", 0, "records of --warm to process before serving")
	addr := fs.String("addr", "127.0.0.1:18080", "")
	logOut := fs.String("log-out", "", "write the log (warm + served requests, with offsets) here")
	servedOut := fs.String("served-out", "", "write served values here")
	fs.Parse(args)
	eng, err := loadEngine(*planPath, *modelPath)
	if err != nil {
		return err
	}
	s := &server{eng: eng}
	if *logOut != "" {
		f, err := os.Create(*logOut)
		if err != nil {
			return err
		}
		defer f.Close()
		s.logW = bufio.NewWriterSize(f, 1<<20)
	}
	if *servedOut != "" {
		f, err := os.Create(*servedOut)
		if err != nil {
			return err
		}
		defer f.Close()
		s.servedW = bufio.NewWriterSize(f, 1<<20)
	}
	if *warm != "" && *warmN > 0 {
		f, err := os.Open(*warm)
		if err != nil {
			return err
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() && s.next < *warmN {
			var ev engine.Event
			if err := json.Unmarshal(sc.Bytes(), &ev); err != nil {
				return err
			}
			if ev.Offset != s.next {
				return fmt.Errorf("warm log offset %d, expected %d", ev.Offset, s.next)
			}
			if err := s.apply(&ev); err != nil {
				return err
			}
		}
		f.Close()
	}
	eng.Timing = true
	warmed := s.next
	s.readScore = make([]int64, 0, 1<<20)
	s.handler = make([]int64, 0, 1<<20)

	mux := http.NewServeMux()
	mux.HandleFunc("POST /score", s.score)
	mux.HandleFunc("GET /stats", s.stats)
	mux.HandleFunc("POST /flush", func(w http.ResponseWriter, _ *http.Request) {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.logW != nil {
			s.logW.Flush()
		}
		if s.servedW != nil {
			s.servedW.Flush()
		}
		w.Write([]byte("ok\n"))
	})
	fmt.Fprintf(os.Stderr, "serving on %s after warming %d records; state %+v\n", *addr, warmed, eng.Stats())
	srv := &http.Server{Addr: *addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	return srv.ListenAndServe()
}

// apply runs one event through the engine under the lock held by the caller
// (or before serving starts) and appends it to the log and served files.
func (s *server) apply(ev *engine.Event) error {
	ev.Offset = s.next
	if err := s.eng.Process(ev, &s.res); err != nil {
		return err
	}
	s.next++
	if s.logW != nil {
		b, _ := json.Marshal(ev)
		s.logW.Write(b)
		s.logW.WriteByte('\n')
	}
	if s.servedW != nil {
		writeServed(s.servedW, s.eng.Plan, &s.res)
	}
	return nil
}

type scoreResponse struct {
	Offset   int64             `json:"offset"`
	TxnID    string            `json:"txn_id"`
	Accepted bool              `json:"accepted"`
	Features map[string]*int64 `json:"features"`
	Score    *float64          `json:"score,omitempty"`
}

func (s *server) score(w http.ResponseWriter, r *http.Request) {
	t0 := time.Now()
	body, err := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	var ev engine.Event
	if err := json.Unmarshal(body, &ev); err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	s.mu.Lock()
	if err := s.apply(&ev); err != nil {
		s.mu.Unlock()
		http.Error(w, err.Error(), 400)
		return
	}
	resp := scoreResponse{Offset: s.res.Offset, TxnID: s.res.TxnID, Accepted: s.res.Accepted, Features: make(map[string]*int64, len(s.res.Values))}
	for i, f := range s.eng.Plan.Features {
		if s.res.Valid[i] {
			v := s.res.Values[i]
			resp.Features[f.Name] = &v
		} else {
			resp.Features[f.Name] = nil
		}
	}
	if s.res.HasScore {
		sc := s.res.Score
		resp.Score = &sc
	}
	rs := s.res.ReadScoreNanos
	s.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
	total := time.Since(t0).Nanoseconds()
	s.mu.Lock()
	s.readScore = append(s.readScore, rs)
	s.handler = append(s.handler, total)
	s.mu.Unlock()
}

func percentiles(ns []int64) map[string]float64 {
	if len(ns) == 0 {
		return map[string]float64{"n": 0}
	}
	v := append([]int64(nil), ns...)
	sort.Slice(v, func(i, j int) bool { return v[i] < v[j] })
	q := func(p float64) float64 {
		i := int(math.Ceil(p*float64(len(v)))) - 1
		if i < 0 {
			i = 0
		}
		return float64(v[i]) / 1e6
	}
	return map[string]float64{
		"n": float64(len(v)), "p50_ms": q(0.50), "p90_ms": q(0.90), "p99_ms": q(0.99), "p999_ms": q(0.999), "max_ms": float64(v[len(v)-1]) / 1e6,
	}
}

func (s *server) stats(w http.ResponseWriter, r *http.Request) {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	s.mu.Lock()
	out := map[string]any{
		"go_heap_inuse_bytes":     ms.HeapInuse,
		"feature_read_plus_score": percentiles(s.readScore),
		"server_handler":          percentiles(s.handler),
		"records_in_log":          s.next,
		"late_dropped_total":      s.eng.LateDropped(),
		"state":                   s.eng.Stats(),
	}
	if r.URL.Query().Get("reset") == "1" {
		s.readScore, s.handler = s.readScore[:0], s.handler[:0]
	}
	s.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(out)
}
