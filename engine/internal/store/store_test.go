package store

import (
	"testing"

	"skewless/internal/engine"
	"skewless/internal/plan"
)

func s(v string) *string { return &v }

func TestPebbleCheckpointRecovers(t *testing.T) {
	p, err := plan.Parse([]byte(`{"version":1,"declaration_sha256":"x","allowed_lateness_s":5,
	 "groups":[{"entity":"card_id","bucket_s":10,"max_buckets":3},{"entity":"email_domain","bucket_s":10,"max_buckets":3}],
	 "features":[{"name":"c","entity":"card_id","agg":"count","window_s":30,"bucket_s":10,"n_buckets":3,"group":0},
	             {"name":"e","entity":"email_domain","agg":"sum","window_s":30,"bucket_s":10,"n_buckets":3,"group":1}],
	 "raw_inputs":[],"model_inputs":["c","e"]}`))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	evs := make([]engine.Event, 300)
	for i := range evs {
		evs[i] = engine.Event{Offset: int64(i), EventTime: int64(i * 2), CardID: s([]string{"a", "b"}[i%2]), EmailDomain: s("x.com"), AmountMilli: int64(i)}
	}
	ref, _ := engine.New(p, nil)
	var want []engine.Result
	for i := range evs {
		var r engine.Result
		ref.Process(&evs[i], &r)
		want = append(want, engine.Result{Values: append([]int64(nil), r.Values...)})
	}
	// Run 150, checkpoint, run 20 more (lost in the "crash"), reopen.
	st, _ := Open(dir)
	a, _ := engine.New(p, nil)
	a.EvictEvery = 13
	var r engine.Result
	for i := 0; i < 150; i++ {
		a.Process(&evs[i], &r)
		if i%40 == 0 {
			if _, err := st.Checkpoint(a); err != nil {
				t.Fatal(err)
			}
		}
	}
	st.Checkpoint(a)
	for i := 150; i < 170; i++ {
		a.Process(&evs[i], &r)
	}
	st.Close()
	st, _ = Open(dir)
	defer st.Close()
	b, _ := engine.New(p, nil)
	ok, err := st.Load(b)
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	if b.LastOffset() != 149 {
		t.Fatalf("resume at %d", b.LastOffset())
	}
	for i := 150; i < len(evs); i++ {
		b.Process(&evs[i], &r)
		for fi := range r.Values {
			if r.Values[fi] != want[i].Values[fi] {
				t.Fatalf("offset %d feature %d: %d vs %d", i, fi, r.Values[fi], want[i].Values[fi])
			}
		}
	}
}
