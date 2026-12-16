package model

import (
	"math"
	"testing"
)

const tiny = `{"max_feature_idx": 1, "objective": "binary sigmoid:1", "feature_names": ["a", "b"],
 "tree_info": [
  {"tree_structure": {"split_feature": 0, "threshold": 1.5, "decision_type": "<=", "default_left": true, "missing_type": "NaN",
     "left_child": {"leaf_value": -1.0},
     "right_child": {"split_feature": 1, "threshold": 0.0, "decision_type": "<=", "default_left": false, "missing_type": "Zero",
        "left_child": {"leaf_value": 0.25}, "right_child": {"leaf_value": 0.5}}}},
  {"tree_structure": {"leaf_value": 0.125}}]}`

func TestDecisionRules(t *testing.T) {
	m, err := Parse([]byte(tiny))
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		x    []float64
		want float64
	}{
		{[]float64{1, 5}, -1.0 + 0.125},
		{[]float64{math.NaN(), 5}, -1.0 + 0.125}, // NaN goes default_left
		{[]float64{2, 5}, 0.5 + 0.125},
		{[]float64{2, 0}, 0.5 + 0.125}, // zero is "missing" here, default right
		{[]float64{2, -1}, 0.25 + 0.125},
		{[]float64{2, math.NaN()}, 0.5 + 0.125}, // NaN with Zero type -> 0 -> missing -> right
	}
	for _, c := range cases {
		if got := m.Raw(c.x); got != c.want {
			t.Errorf("x=%v got %v want %v", c.x, got, c.want)
		}
	}
}
