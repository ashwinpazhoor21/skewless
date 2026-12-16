// Package engine is the live path: event-time windowed aggregates with a
// bounded-out-of-orderness watermark, kept in memory and checkpointed to an
// embedded store. Process is single-threaded and deterministic: the served
// value for a record depends only on the records before it in the log.
package engine

import (
	"fmt"
	"math"
	"time"

	"skewless/internal/plan"
)

// Scorer turns a model input vector into a probability. Implemented by
// internal/model; nil means "features only".
type Scorer interface {
	Predict(x []float64) (raw float64, prob float64)
	NumFeatures() int
}

type Result struct {
	Offset         int64
	TxnID          string
	Accepted       bool
	Values         []int64 // one per plan feature
	Valid          []bool  // false = NULL (too late, or entity missing)
	HasScore       bool
	Raw            float64
	Score          float64
	ReadScoreNanos int64 // time to read features and score (excludes the state update)
}

type Engine struct {
	Plan        *plan.Plan
	groups      []*groupState
	seen        bool
	maxT        int64
	lastOffset  int64
	processed   int64
	lateDropped int64
	scorer      Scorer
	x           []float64
	// EvictEvery sweeps idle entities every N processed events (0 = never).
	EvictEvery int64
	// Timing turns on ReadScoreNanos measurement.
	Timing bool
}

func New(p *plan.Plan, scorer Scorer) (*Engine, error) {
	e := &Engine{Plan: p, lastOffset: -1, scorer: scorer, EvictEvery: 100_000}
	for _, g := range p.Groups {
		e.groups = append(e.groups, &groupState{
			entity: g.Entity, bucketS: g.BucketS, maxBuckets: g.MaxBuckets,
			m: map[string]*series{}, dirty: map[string]struct{}{},
		})
	}
	if scorer != nil {
		if scorer.NumFeatures() != len(p.ModelInputs) {
			return nil, fmt.Errorf("model expects %d inputs, plan has %d", scorer.NumFeatures(), len(p.ModelInputs))
		}
		e.x = make([]float64, len(p.ModelInputs))
	}
	return e, nil
}

func (e *Engine) LastOffset() int64  { return e.lastOffset }
func (e *Engine) Processed() int64   { return e.processed }
func (e *Engine) LateDropped() int64 { return e.lateDropped }

// Watermark returns the current watermark and whether one exists yet.
func (e *Engine) Watermark() (int64, bool) { return e.maxT - e.Plan.AllowedLatenessS, e.seen }

// Process serves one record: decide acceptance against the watermark, read
// every feature from state (before the record itself is added), score, then
// update state. Records must arrive in log order.
func (e *Engine) Process(ev *Event, out *Result) error {
	if ev.Offset <= e.lastOffset {
		return fmt.Errorf("offset %d not after %d: records must be processed in log order", ev.Offset, e.lastOffset)
	}
	if ev.EventTime < 0 {
		return fmt.Errorf("offset %d: negative event_time", ev.Offset)
	}
	var t0 time.Time
	if e.Timing {
		t0 = time.Now()
	}
	nf := len(e.Plan.Features)
	if cap(out.Values) < nf {
		out.Values = make([]int64, nf)
		out.Valid = make([]bool, nf)
	}
	out.Values, out.Valid = out.Values[:nf], out.Valid[:nf]
	out.Offset, out.TxnID = ev.Offset, ev.TxnID
	out.Accepted = !e.seen || ev.EventTime >= e.maxT-e.Plan.AllowedLatenessS

	for i, f := range e.Plan.Features {
		out.Values[i], out.Valid[i] = 0, false
		if !out.Accepted {
			continue
		}
		key := ev.entity(f.Entity)
		if key == nil {
			continue
		}
		g := e.groups[f.Group]
		B := ev.EventTime / f.BucketS
		if s, ok := g.m[*key]; ok {
			c, sum := s.rangeSum(B-f.NBuckets+1, B)
			if f.Agg == "count" {
				out.Values[i] = c
			} else {
				out.Values[i] = sum
			}
		}
		out.Valid[i] = true
	}

	out.HasScore = false
	if e.scorer != nil {
		e.fillInputs(ev, out)
		out.Raw, out.Score = e.scorer.Predict(e.x)
		out.HasScore = true
	}
	if e.Timing {
		out.ReadScoreNanos = time.Since(t0).Nanoseconds()
	}

	// Update state after serving: a record never sees itself.
	if out.Accepted {
		for _, g := range e.groups {
			key := ev.entity(g.entity)
			if key == nil {
				continue
			}
			s, ok := g.m[*key]
			if !ok {
				s = &series{}
				g.m[*key] = s
			}
			s.add(ev.EventTime/g.bucketS, ev.AmountMilli)
			g.dirty[*key] = struct{}{}
		}
	} else {
		e.lateDropped++
	}
	if !e.seen || ev.EventTime > e.maxT {
		e.maxT = ev.EventTime
		if out.Accepted {
			// Evict this record's own entities eagerly; idle ones go in Sweep.
			for _, g := range e.groups {
				if key := ev.entity(g.entity); key != nil {
					g.m[*key].evictBelow(g.minLiveIdx(e.maxT, e.Plan.AllowedLatenessS))
				}
			}
		}
	}
	e.seen = true
	e.lastOffset = ev.Offset
	e.processed++
	if e.EvictEvery > 0 && e.processed%e.EvictEvery == 0 {
		e.Sweep()
	}
	return nil
}

func (e *Engine) fillInputs(ev *Event, out *Result) {
	j := 0
	for _, r := range e.Plan.RawInputs {
		switch r {
		case "amount_milli":
			e.x[j] = float64(ev.AmountMilli)
		case "hour_of_day":
			e.x[j] = float64((ev.EventTime % 86400) / 3600)
		case "product_code":
			e.x[j] = float64(ev.ProductCode)
		}
		j++
	}
	for i := range e.Plan.Features {
		if out.Valid[i] {
			e.x[j] = float64(out.Values[i])
		} else {
			e.x[j] = math.NaN()
		}
		j++
	}
}

// Sweep evicts buckets behind the watermark from every entity and drops
// entities left empty. This is what bounds memory for idle entities.
func (e *Engine) Sweep() {
	if !e.seen {
		return
	}
	for _, g := range e.groups {
		min := g.minLiveIdx(e.maxT, e.Plan.AllowedLatenessS)
		for k, s := range g.m {
			if s.evictBelow(min) {
				g.dirty[k] = struct{}{}
			}
			if len(s.B) == 0 {
				delete(g.m, k)
				g.dirty[k] = struct{}{}
			}
		}
	}
}

// Stats reports the state size, for the memory bound.
type Stats struct {
	Entities            int64 `json:"entities"`
	Buckets             int64 `json:"buckets"`
	MaxBucketsPerEntity int64 `json:"max_buckets_per_entity"`
}

func (e *Engine) Stats() Stats {
	var st Stats
	for _, g := range e.groups {
		st.Entities += int64(len(g.m))
		for _, s := range g.m {
			n := int64(len(s.B))
			st.Buckets += n
			if n > st.MaxBucketsPerEntity {
				st.MaxBucketsPerEntity = n
			}
		}
	}
	return st
}
