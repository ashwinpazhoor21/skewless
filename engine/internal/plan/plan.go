// Package plan loads the stream plan compiled from features.toml.
// The engine never reads the declaration itself: one compiler, two plans.
package plan

import (
	"encoding/json"
	"fmt"
	"os"
)

type Group struct {
	Entity     string `json:"entity"`
	BucketS    int64  `json:"bucket_s"`
	MaxBuckets int64  `json:"max_buckets"`
}

type Feature struct {
	Name     string `json:"name"`
	Entity   string `json:"entity"`
	Agg      string `json:"agg"`
	WindowS  int64  `json:"window_s"`
	BucketS  int64  `json:"bucket_s"`
	NBuckets int64  `json:"n_buckets"`
	Group    int    `json:"group"`
}

type Plan struct {
	Version           int       `json:"version"`
	DeclarationSHA256 string    `json:"declaration_sha256"`
	AllowedLatenessS  int64     `json:"allowed_lateness_s"`
	Groups            []Group   `json:"groups"`
	Features          []Feature `json:"features"`
	RawInputs         []string  `json:"raw_inputs"`
	ModelInputs       []string  `json:"model_inputs"`
}

var knownEntities = map[string]bool{"card_id": true, "device_id": true, "email_domain": true}
var knownRaw = map[string]bool{"amount_milli": true, "hour_of_day": true, "product_code": true}

func Load(path string) (*Plan, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(b)
}

func Parse(b []byte) (*Plan, error) {
	var p Plan
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, err
	}
	if p.Version != 1 {
		return nil, fmt.Errorf("plan version %d not supported", p.Version)
	}
	if p.AllowedLatenessS < 0 {
		return nil, fmt.Errorf("allowed_lateness_s < 0")
	}
	for i, g := range p.Groups {
		if !knownEntities[g.Entity] || g.BucketS <= 0 || g.MaxBuckets <= 0 {
			return nil, fmt.Errorf("group %d invalid: %+v", i, g)
		}
	}
	for _, f := range p.Features {
		if f.Group < 0 || f.Group >= len(p.Groups) {
			return nil, fmt.Errorf("feature %s: bad group", f.Name)
		}
		g := p.Groups[f.Group]
		if g.Entity != f.Entity || g.BucketS != f.BucketS || f.NBuckets <= 0 || f.NBuckets > g.MaxBuckets || f.NBuckets*f.BucketS != f.WindowS {
			return nil, fmt.Errorf("feature %s inconsistent with its group", f.Name)
		}
		if f.Agg != "count" && f.Agg != "sum" {
			return nil, fmt.Errorf("feature %s: agg %q", f.Name, f.Agg)
		}
	}
	for _, r := range p.RawInputs {
		if !knownRaw[r] {
			return nil, fmt.Errorf("unknown raw input %q", r)
		}
	}
	if len(p.ModelInputs) != len(p.RawInputs)+len(p.Features) {
		return nil, fmt.Errorf("model_inputs must be raw inputs then features")
	}
	return &p, nil
}
