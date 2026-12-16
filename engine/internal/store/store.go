// Package store checkpoints engine state to Pebble, an embedded LSM
// key-value store (RocksDB's design, pure Go, no cgo). State is served from
// memory; Pebble is only for recovery: on restart the engine loads the last
// checkpoint and resumes the log at LastOffset+1, and because Process is
// deterministic the replayed records get the same values they got before.
package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/cockroachdb/pebble"

	"skewless/internal/engine"
)

var metaKey = []byte("meta")

const statePrefix = "s/"

type Store struct{ db *pebble.DB }

func Open(dir string) (*Store, error) {
	db, err := pebble.Open(dir, &pebble.Options{Logger: quietLogger{}})
	if err != nil {
		return nil, err
	}
	return &Store{db: db}, nil
}

func (s *Store) Close() error { return s.db.Close() }

// Checkpoint writes every entity changed since the last checkpoint and the
// engine meta in one synced batch: either all of it lands or none of it.
func (s *Store) Checkpoint(e *engine.Engine) (int, error) {
	b := s.db.NewBatch()
	defer b.Close()
	n := 0
	var err error
	e.DrainDirty(func(gi int, key string, enc []byte) {
		if err != nil {
			return
		}
		k := []byte(statePrefix + strconv.Itoa(gi) + "/" + key)
		if enc == nil {
			err = b.Delete(k, nil)
		} else {
			err = b.Set(k, enc, nil)
		}
		n++
	})
	if err != nil {
		return 0, err
	}
	m, err := json.Marshal(e.Meta())
	if err != nil {
		return 0, err
	}
	if err := b.Set(metaKey, m, nil); err != nil {
		return 0, err
	}
	return n, b.Commit(pebble.Sync)
}

// Load restores the last checkpoint into e. ok=false means the store is empty.
func (s *Store) Load(e *engine.Engine) (bool, error) {
	v, closer, err := s.db.Get(metaKey)
	if errors.Is(err, pebble.ErrNotFound) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var m engine.Meta
	err = json.Unmarshal(v, &m)
	closer.Close()
	if err != nil {
		return false, err
	}
	err = e.Restore(m, func(yield func(int, string, []byte) error) error {
		it, err := s.db.NewIter(&pebble.IterOptions{LowerBound: []byte(statePrefix), UpperBound: []byte("s0")})
		if err != nil {
			return err
		}
		defer it.Close()
		for it.First(); it.Valid(); it.Next() {
			rest := strings.TrimPrefix(string(it.Key()), statePrefix)
			slash := strings.IndexByte(rest, '/')
			if slash < 0 {
				return fmt.Errorf("bad state key %q", it.Key())
			}
			gi, err := strconv.Atoi(rest[:slash])
			if err != nil {
				return err
			}
			val := append([]byte(nil), it.Value()...)
			if err := yield(gi, rest[slash+1:], val); err != nil {
				return err
			}
		}
		return it.Error()
	})
	return err == nil, err
}

type quietLogger struct{}

func (quietLogger) Infof(string, ...interface{})      {}
func (quietLogger) Errorf(f string, a ...interface{}) { fmt.Printf("pebble: "+f+"\n", a...) }
func (quietLogger) Fatalf(f string, a ...interface{}) { panic(fmt.Sprintf("pebble: "+f, a...)) }
