// Package kafkaio reads and writes the transaction log on Kafka.
//
// The log is one topic with ONE partition. A single partition gives a total
// order, so "earlier in the log" is well defined and the watermark is a
// single number. The cost is that throughput is bounded by one partition and
// one consumer; scaling out needs a watermark per partition (min across
// partitions) and per-partition state, which is out of scope.
package kafkaio

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/twmb/franz-go/pkg/kadm"
	"github.com/twmb/franz-go/pkg/kerr"
	"github.com/twmb/franz-go/pkg/kgo"
)

func EnsureTopic(ctx context.Context, brokers []string, topic string) error {
	cl, err := kgo.NewClient(kgo.SeedBrokers(brokers...))
	if err != nil {
		return err
	}
	defer cl.Close()
	adm := kadm.NewClient(cl)
	resp, err := adm.CreateTopic(ctx, 1, 1, map[string]*string{"retention.ms": ptr("-1")}, topic)
	if err != nil && !errors.Is(resp.Err, kerr.TopicAlreadyExists) {
		return err
	}
	if resp.Err != nil && !errors.Is(resp.Err, kerr.TopicAlreadyExists) {
		return resp.Err
	}
	return nil
}

func ptr(s string) *string { return &s }

// EndOffset returns the offset one past the last record of partition 0.
func EndOffset(ctx context.Context, brokers []string, topic string) (int64, error) {
	cl, err := kgo.NewClient(kgo.SeedBrokers(brokers...))
	if err != nil {
		return 0, err
	}
	defer cl.Close()
	adm := kadm.NewClient(cl)
	ends, err := adm.ListEndOffsets(ctx, topic)
	if err != nil {
		return 0, err
	}
	o, ok := ends.Lookup(topic, 0)
	if !ok {
		return 0, fmt.Errorf("topic %s partition 0 not found", topic)
	}
	return o.Offset, o.Err
}

// ProduceLines appends each line of r as one record, in order. The producer is
// idempotent (franz-go default), so retries cannot reorder or duplicate.
func ProduceLines(ctx context.Context, brokers []string, topic string, r io.Reader) (int64, error) {
	cl, err := kgo.NewClient(kgo.SeedBrokers(brokers...), kgo.DefaultProduceTopic(topic),
		kgo.RecordPartitioner(kgo.ManualPartitioner()), kgo.ProducerLinger(5e6))
	if err != nil {
		return 0, err
	}
	defer cl.Close()
	var (
		mu      sync.Mutex
		prodErr error
		n       int64
	)
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := append([]byte(nil), sc.Bytes()...)
		if len(line) == 0 {
			continue
		}
		cl.Produce(ctx, &kgo.Record{Value: line, Partition: 0}, func(_ *kgo.Record, err error) {
			if err != nil {
				mu.Lock()
				if prodErr == nil {
					prodErr = err
				}
				mu.Unlock()
			}
		})
		n++
	}
	if err := sc.Err(); err != nil {
		return n, err
	}
	if err := cl.Flush(ctx); err != nil {
		return n, err
	}
	return n, prodErr
}

// Consume calls fn for every record of partition 0 with from <= offset < to, in order.
func Consume(ctx context.Context, brokers []string, topic string, from, to int64, fn func(offset int64, value []byte) error) error {
	if from >= to {
		return nil
	}
	cl, err := kgo.NewClient(kgo.SeedBrokers(brokers...),
		kgo.ConsumePartitions(map[string]map[int32]kgo.Offset{topic: {0: kgo.NewOffset().At(from)}}),
		kgo.FetchMaxBytes(16<<20))
	if err != nil {
		return err
	}
	defer cl.Close()
	next := from
	for next < to {
		fs := cl.PollFetches(ctx)
		if errs := fs.Errors(); len(errs) > 0 {
			return fmt.Errorf("fetch: %v", errs[0].Err)
		}
		var ferr error
		fs.EachRecord(func(r *kgo.Record) {
			if ferr != nil || r.Offset >= to {
				return
			}
			if r.Offset != next {
				ferr = fmt.Errorf("expected offset %d, got %d", next, r.Offset)
				return
			}
			ferr = fn(r.Offset, r.Value)
			next++
		})
		if ferr != nil {
			return ferr
		}
	}
	return nil
}
