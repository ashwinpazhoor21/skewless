package engine

import "sort"

// bucket holds the aggregates of the accepted events of one entity whose
// event time falls in [idx*bucket_s, (idx+1)*bucket_s).
type bucket struct {
	Idx   int64
	Count int64
	Sum   int64
}

// series is one entity's buckets, sorted by Idx. It never holds more than
// max_buckets + lateness/bucket_s + 1 buckets after eviction, which is the
// memory bound per entity.
type series struct {
	B []bucket
}

func (s *series) add(idx, value int64) {
	n := len(s.B)
	// Fast path: in-order events land in the last bucket or a new one after it.
	if n > 0 && s.B[n-1].Idx == idx {
		s.B[n-1].Count++
		s.B[n-1].Sum += value
		return
	}
	if n == 0 || s.B[n-1].Idx < idx {
		s.B = append(s.B, bucket{Idx: idx, Count: 1, Sum: value})
		return
	}
	i := sort.Search(n, func(i int) bool { return s.B[i].Idx >= idx })
	if i < n && s.B[i].Idx == idx {
		s.B[i].Count++
		s.B[i].Sum += value
		return
	}
	s.B = append(s.B, bucket{})
	copy(s.B[i+1:], s.B[i:])
	s.B[i] = bucket{Idx: idx, Count: 1, Sum: value}
}

// rangeSum returns count and sum over buckets with lo <= Idx <= hi.
func (s *series) rangeSum(lo, hi int64) (int64, int64) {
	n := len(s.B)
	i := 0
	if n > 8 {
		i = sort.Search(n, func(i int) bool { return s.B[i].Idx >= lo })
	}
	var c, sum int64
	for ; i < n; i++ {
		b := s.B[i]
		if b.Idx < lo {
			continue
		}
		if b.Idx > hi {
			break
		}
		c += b.Count
		sum += b.Sum
	}
	return c, sum
}

// evictBelow drops buckets with Idx < minIdx. Returns true if it changed.
func (s *series) evictBelow(minIdx int64) bool {
	i := 0
	for i < len(s.B) && s.B[i].Idx < minIdx {
		i++
	}
	if i == 0 {
		return false
	}
	s.B = append(s.B[:0], s.B[i:]...)
	return true
}

type groupState struct {
	entity     string
	bucketS    int64
	maxBuckets int64
	m          map[string]*series
	dirty      map[string]struct{}
}

func (g *groupState) minLiveIdx(maxT, lateness int64) int64 {
	// Any event accepted from now on has event_time >= maxT - lateness, so its
	// window starts at or after this bucket. Older buckets are unreachable.
	return floorDiv(maxT-lateness, g.bucketS) - g.maxBuckets + 1
}
