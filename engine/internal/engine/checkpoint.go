package engine

import (
	"encoding/binary"
	"fmt"
)

// Meta is the engine's scalar state. It is written in the same atomic batch
// as the dirty buckets, so a checkpoint is a consistent cut at LastOffset.
type Meta struct {
	LastOffset  int64  `json:"last_offset"`
	Seen        bool   `json:"seen"`
	MaxT        int64  `json:"max_t"`
	Processed   int64  `json:"processed"`
	LateDropped int64  `json:"late_dropped"`
	PlanSHA     string `json:"plan_sha256"`
}

func (e *Engine) Meta() Meta {
	return Meta{e.lastOffset, e.seen, e.maxT, e.processed, e.lateDropped, e.Plan.DeclarationSHA256}
}

// DrainDirty calls fn for every entity changed since the last drain; enc is
// nil when the entity no longer has state and its key should be deleted.
func (e *Engine) DrainDirty(fn func(group int, key string, enc []byte)) {
	for gi, g := range e.groups {
		for k := range g.dirty {
			if s, ok := g.m[k]; ok && len(s.B) > 0 {
				fn(gi, k, encodeSeries(s))
			} else {
				fn(gi, k, nil)
			}
		}
		clear(g.dirty)
	}
}

// Restore loads a checkpoint into an empty engine.
func (e *Engine) Restore(m Meta, entries func(yield func(group int, key string, enc []byte) error) error) error {
	if m.PlanSHA != e.Plan.DeclarationSHA256 {
		return fmt.Errorf("checkpoint was written for declaration %s, plan is %s: rebuild state from the log", m.PlanSHA, e.Plan.DeclarationSHA256)
	}
	err := entries(func(gi int, key string, enc []byte) error {
		if gi < 0 || gi >= len(e.groups) {
			return fmt.Errorf("checkpoint group %d out of range", gi)
		}
		s, err := decodeSeries(enc)
		if err != nil {
			return err
		}
		e.groups[gi].m[key] = s
		return nil
	})
	if err != nil {
		return err
	}
	e.lastOffset, e.seen, e.maxT, e.processed, e.lateDropped = m.LastOffset, m.Seen, m.MaxT, m.Processed, m.LateDropped
	return nil
}

func encodeSeries(s *series) []byte {
	buf := make([]byte, 0, 4+len(s.B)*12)
	buf = binary.AppendUvarint(buf, uint64(len(s.B)))
	for _, b := range s.B {
		buf = binary.AppendVarint(buf, b.Idx)
		buf = binary.AppendVarint(buf, b.Count)
		buf = binary.AppendVarint(buf, b.Sum)
	}
	return buf
}

func decodeSeries(buf []byte) (*series, error) {
	n, k := binary.Uvarint(buf)
	if k <= 0 {
		return nil, fmt.Errorf("bad series header")
	}
	buf = buf[k:]
	s := &series{B: make([]bucket, 0, n)}
	for i := uint64(0); i < n; i++ {
		var v [3]int64
		for j := range v {
			x, k := binary.Varint(buf)
			if k <= 0 {
				return nil, fmt.Errorf("bad series body")
			}
			v[j], buf = x, buf[k:]
		}
		s.B = append(s.B, bucket{Idx: v[0], Count: v[1], Sum: v[2]})
	}
	return s, nil
}
