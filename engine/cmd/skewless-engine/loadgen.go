package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"runtime"
	"sync"
	"time"
)

// cmdLoadgen sends events at a fixed rate, open loop: request i is due at
// start + i/rate, and its latency is measured from that due time, not from
// when it was actually sent. A stalled server therefore shows up as latency
// instead of silently lowering the offered rate (coordinated omission).
func cmdLoadgen(args []string) error {
	fs := flag.NewFlagSet("loadgen", flag.ExitOnError)
	url := fs.String("url", "http://127.0.0.1:18080", "")
	events := fs.String("events", "", "log JSONL; offsets are ignored, the server assigns them")
	skip := fs.Int64("skip", 0, "skip the first N records (already used to warm the server)")
	rate := fs.Float64("rate", 5000, "requests per second")
	duration := fs.Duration("duration", 20*time.Second, "")
	workers := fs.Int("workers", 128, "concurrent connections")
	out := fs.String("out", "", "write raw result JSON here")
	fs.Parse(args)

	total := int(*rate * duration.Seconds())
	bodies := make([][]byte, 0, total)
	f, err := os.Open(*events)
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	var i int64
	for sc.Scan() && len(bodies) < total {
		if i++; i <= *skip {
			continue
		}
		bodies = append(bodies, append([]byte(nil), sc.Bytes()...))
	}
	f.Close()
	if len(bodies) < total {
		return fmt.Errorf("only %d events after skip, need %d", len(bodies), total)
	}

	tr := &http.Transport{MaxIdleConns: *workers, MaxIdleConnsPerHost: *workers, MaxConnsPerHost: *workers, DisableCompression: true}
	cl := &http.Client{Transport: tr, Timeout: 10 * time.Second}
	type job struct {
		i   int
		due time.Time
	}
	jobs := make(chan job, total)
	lat := make([]int64, total)
	var errs, errMu = 0, sync.Mutex{}
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				resp, err := cl.Post(*url+"/score", "application/json", bytes.NewReader(bodies[j.i]))
				if err == nil {
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
					if resp.StatusCode != 200 {
						err = fmt.Errorf("status %d", resp.StatusCode)
					}
				}
				lat[j.i] = time.Since(j.due).Nanoseconds()
				if err != nil {
					errMu.Lock()
					errs++
					errMu.Unlock()
				}
			}
		}()
	}
	// Reset server-side counters so they cover exactly this run.
	if r, err := http.Get(*url + "/stats?reset=1"); err == nil {
		r.Body.Close()
	}
	interval := time.Duration(float64(time.Second) / *rate)
	start := time.Now()
	for k := 0; k < total; k++ {
		due := start.Add(time.Duration(k) * interval)
		if d := time.Until(due); d > 0 {
			time.Sleep(d)
		}
		jobs <- job{k, due}
	}
	sendSecs := time.Since(start).Seconds()
	close(jobs)
	wg.Wait()
	wall := time.Since(start).Seconds()

	var serverStats map[string]any
	if r, err := http.Get(*url + "/stats"); err == nil {
		json.NewDecoder(r.Body).Decode(&serverStats)
		r.Body.Close()
	}
	if r, err := http.Post(*url+"/flush", "text/plain", nil); err == nil {
		r.Body.Close()
	}
	res := map[string]any{
		"offered_rate_per_s":       *rate,
		"requests":                 total,
		"errors":                   errs,
		"achieved_send_rate_per_s": float64(total) / sendSecs,
		"wall_seconds":             wall,
		"workers":                  *workers,
		"client_end_to_end":        percentiles(lat),
		"server":                   serverStats,
		"go_version":               runtime.Version(),
	}
	b, _ := json.MarshalIndent(res, "", "  ")
	if *out != "" {
		if err := os.WriteFile(*out, append(b, '\n'), 0o644); err != nil {
			return err
		}
	}
	os.Stdout.Write(append(b, '\n'))
	return nil
}
