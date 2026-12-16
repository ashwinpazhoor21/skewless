package engine

import (
	"math/rand"
	"testing"

	"skewless/internal/plan"
)

func testPlan(t *testing.T) *plan.Plan {
	t.Helper()
	p, err := plan.Parse([]byte(`{
	  "version": 1, "declaration_sha256": "x", "allowed_lateness_s": 30,
	  "groups": [{"entity": "card_id", "bucket_s": 10, "max_buckets": 6}],
	  "features": [
	    {"name": "c60", "entity": "card_id", "agg": "count", "window_s": 60, "bucket_s": 10, "n_buckets": 6, "group": 0},
	    {"name": "s20", "entity": "card_id", "agg": "sum", "window_s": 20, "bucket_s": 10, "n_buckets": 2, "group": 0}],
	  "raw_inputs": [], "model_inputs": ["c60", "s20"]}`))
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func str(s string) *string { return &s }

func randomEvents(seed int64, n int) []Event {
	r := rand.New(rand.NewSource(seed))
	evs := make([]Event, n)
	base := int64(0)
	for i := range evs {
		base += int64(r.Intn(3))
		t := base - int64(r.Intn(40)) // out of order, some beyond lateness
		if t < 0 {
			t = 0
		}
		evs[i] = Event{Offset: int64(i), TxnID: "t", EventTime: t, CardID: str([]string{"a", "b", "c"}[r.Intn(3)]), AmountMilli: int64(r.Intn(1000))}
	}
	return evs
}

// brute is the definition, literally.
func brute(p *plan.Plan, evs []Event) [][]*int64 {
	out := make([][]*int64, len(evs))
	var maxT int64
	acc := make([]bool, len(evs))
	for i, e := range evs {
		acc[i] = i == 0 || e.EventTime >= maxT-p.AllowedLatenessS
		if i == 0 || e.EventTime > maxT {
			maxT = e.EventTime
		}
	}
	for i, e := range evs {
		row := make([]*int64, len(p.Features))
		for fi, f := range p.Features {
			if !acc[i] {
				continue
			}
			B := e.EventTime / f.BucketS
			var v int64
			for j := 0; j < i; j++ {
				q := evs[j]
				qb := q.EventTime / f.BucketS
				if acc[j] && *q.CardID == *e.CardID && qb >= B-f.NBuckets+1 && qb <= B {
					if f.Agg == "count" {
						v++
					} else {
						v += q.AmountMilli
					}
				}
			}
			row[fi] = &v
		}
		out[i] = row
	}
	return out
}

func TestEngineMatchesDefinitionWithAndWithoutEviction(t *testing.T) {
	p := testPlan(t)
	for seed := int64(0); seed < 20; seed++ {
		evs := randomEvents(seed, 400)
		want := brute(p, evs)
		for _, every := range []int64{0, 1, 7} {
			e, _ := New(p, nil)
			e.EvictEvery = every
			var r Result
			for i := range evs {
				ev := evs[i]
				if err := e.Process(&ev, &r); err != nil {
					t.Fatal(err)
				}
				for fi := range p.Features {
					w := want[i][fi]
					if (w == nil) != !r.Valid[fi] || (w != nil && *w != r.Values[fi]) {
						t.Fatalf("seed %d evict %d offset %d feature %s: got %v/%v want %v", seed, every, i, p.Features[fi].Name, r.Values[fi], r.Valid[fi], w)
					}
				}
			}
		}
	}
}

func TestRejectsOutOfOrderOffsets(t *testing.T) {
	e, _ := New(testPlan(t), nil)
	var r Result
	ev := Event{Offset: 5, EventTime: 1, CardID: str("a")}
	if err := e.Process(&ev, &r); err != nil {
		t.Fatal(err)
	}
	ev.Offset = 5
	if err := e.Process(&ev, &r); err == nil {
		t.Fatal("expected error for repeated offset")
	}
}

func TestMemoryBoundPerEntity(t *testing.T) {
	p := testPlan(t)
	e, _ := New(p, nil)
	e.EvictEvery = 1000
	var r Result
	for i := int64(0); i < 100_000; i++ {
		ev := Event{Offset: i, EventTime: i, CardID: str("hot"), AmountMilli: 1}
		if err := e.Process(&ev, &r); err != nil {
			t.Fatal(err)
		}
	}
	st := e.Stats()
	// max_buckets (6) + lateness/bucket (3) + 1
	if st.MaxBucketsPerEntity > 10 {
		t.Fatalf("hot entity holds %d buckets, bound is 10", st.MaxBucketsPerEntity)
	}
}

func TestCheckpointRoundTripContinuesIdentically(t *testing.T) {
	p := testPlan(t)
	evs := randomEvents(42, 1000)
	full, _ := New(p, nil)
	var want []Result
	for i := range evs {
		var r Result
		ev := evs[i]
		full.Process(&ev, &r)
		want = append(want, Result{Values: append([]int64(nil), r.Values...), Valid: append([]bool(nil), r.Valid...)})
	}
	a, _ := New(p, nil)
	var r Result
	for i := 0; i < 500; i++ {
		ev := evs[i]
		a.Process(&ev, &r)
	}
	saved := map[[2]string][]byte{}
	a.DrainDirty(func(g int, k string, enc []byte) {
		if enc != nil {
			saved[[2]string{string(rune('0' + g)), k}] = enc
		}
	})
	b, _ := New(p, nil)
	err := b.Restore(a.Meta(), func(yield func(int, string, []byte) error) error {
		for k, v := range saved {
			if err := yield(int(k[0][0]-'0'), k[1], v); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := 500; i < len(evs); i++ {
		ev := evs[i]
		b.Process(&ev, &r)
		for fi := range r.Values {
			if r.Values[fi] != want[i].Values[fi] || r.Valid[fi] != want[i].Valid[fi] {
				t.Fatalf("offset %d diverged after restore", i)
			}
		}
	}
}

func TestRestoreRefusesOtherDeclaration(t *testing.T) {
	e, _ := New(testPlan(t), nil)
	err := e.Restore(Meta{PlanSHA: "other"}, func(func(int, string, []byte) error) error { return nil })
	if err == nil {
		t.Fatal("expected refusal")
	}
}
