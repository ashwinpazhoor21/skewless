// Package model evaluates a LightGBM binary model from its dump_model() JSON.
//
// A small evaluator instead of cgo bindings keeps the engine a single static
// binary. Its cost is that it must reproduce LightGBM's numerical decision
// rule exactly, including missing-value routing; parity with Python's
// predict(raw_score=True) is checked in tests on real exported models.
// Only numerical splits are supported (the plan feeds no categorical inputs).
package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

const (
	missingNone = 0
	missingZero = 1
	missingNaN  = 2
	// LightGBM kZeroThreshold (1e-35f as a float).
	zeroThreshold = 1.0000000180025095e-35
)

type flatTree struct {
	feat      []int32
	thr       []float64
	defLeft   []bool
	missing   []uint8
	left      []int32 // >= 0 internal node index, < 0 means leaf ^idx
	right     []int32
	leafValue []float64
}

type Model struct {
	trees        []flatTree
	numFeatures  int
	sigmoid      float64
	FeatureNames []string
}

type jsonNode struct {
	SplitFeature *int            `json:"split_feature"`
	Threshold    json.RawMessage `json:"threshold"`
	DecisionType string          `json:"decision_type"`
	DefaultLeft  bool            `json:"default_left"`
	MissingType  string          `json:"missing_type"`
	LeftChild    *jsonNode       `json:"left_child"`
	RightChild   *jsonNode       `json:"right_child"`
	LeafValue    *float64        `json:"leaf_value"`
}

type jsonModel struct {
	MaxFeatureIdx int      `json:"max_feature_idx"`
	Objective     string   `json:"objective"`
	FeatureNames  []string `json:"feature_names"`
	TreeInfo      []struct {
		TreeStructure jsonNode `json:"tree_structure"`
	} `json:"tree_info"`
}

func Load(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(b)
}

func Parse(b []byte) (*Model, error) {
	var jm jsonModel
	if err := json.Unmarshal(b, &jm); err != nil {
		return nil, err
	}
	obj := strings.Fields(jm.Objective)
	if len(obj) == 0 || obj[0] != "binary" {
		return nil, fmt.Errorf("objective %q: only binary is supported", jm.Objective)
	}
	m := &Model{numFeatures: jm.MaxFeatureIdx + 1, sigmoid: 1, FeatureNames: jm.FeatureNames}
	for _, o := range obj[1:] {
		if v, ok := strings.CutPrefix(o, "sigmoid:"); ok {
			s, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return nil, err
			}
			m.sigmoid = s
		}
	}
	for i, ti := range jm.TreeInfo {
		var t flatTree
		if _, err := t.add(&ti.TreeStructure); err != nil {
			return nil, fmt.Errorf("tree %d: %w", i, err)
		}
		m.trees = append(m.trees, t)
	}
	return m, nil
}

// add appends node n and returns its encoded reference.
func (t *flatTree) add(n *jsonNode) (int32, error) {
	if n.SplitFeature == nil {
		if n.LeafValue == nil {
			return 0, fmt.Errorf("node is neither split nor leaf")
		}
		t.leafValue = append(t.leafValue, *n.LeafValue)
		return ^int32(len(t.leafValue) - 1), nil
	}
	if n.DecisionType != "<=" {
		return 0, fmt.Errorf("decision_type %q not supported (numerical splits only)", n.DecisionType)
	}
	thr, err := parseThreshold(n.Threshold)
	if err != nil {
		return 0, err
	}
	idx := int32(len(t.feat))
	t.feat = append(t.feat, int32(*n.SplitFeature))
	t.thr = append(t.thr, thr)
	t.defLeft = append(t.defLeft, n.DefaultLeft)
	var mt uint8
	switch n.MissingType {
	case "None", "":
		mt = missingNone
	case "Zero":
		mt = missingZero
	case "NaN":
		mt = missingNaN
	default:
		return 0, fmt.Errorf("missing_type %q", n.MissingType)
	}
	t.missing = append(t.missing, mt)
	t.left = append(t.left, 0)
	t.right = append(t.right, 0)
	l, err := t.add(n.LeftChild)
	if err != nil {
		return 0, err
	}
	r, err := t.add(n.RightChild)
	if err != nil {
		return 0, err
	}
	t.left[idx], t.right[idx] = l, r
	return idx, nil
}

func parseThreshold(raw json.RawMessage) (float64, error) {
	s := strings.Trim(string(raw), `"`)
	switch s {
	case "inf", "Infinity", "1.0000000000000001e+300":
		return math.Inf(1), nil
	case "-inf", "-Infinity":
		return math.Inf(-1), nil
	}
	return strconv.ParseFloat(s, 64)
}

func (m *Model) NumFeatures() int { return m.numFeatures }

// Raw returns the sum of leaf values (LightGBM folds the initial score into
// the first tree, so no separate bias is added).
func (m *Model) Raw(x []float64) float64 {
	var sum float64
	for i := range m.trees {
		sum += m.trees[i].predict(x)
	}
	return sum
}

func (m *Model) Predict(x []float64) (float64, float64) {
	r := m.Raw(x)
	return r, 1.0 / (1.0 + math.Exp(-m.sigmoid*r))
}

// predict mirrors LightGBM Tree::NumericalDecision.
func (t *flatTree) predict(x []float64) float64 {
	if len(t.feat) == 0 {
		return t.leafValue[0]
	}
	node := int32(0)
	for node >= 0 {
		v := x[t.feat[node]]
		mt := t.missing[node]
		if math.IsNaN(v) && mt != missingNaN {
			v = 0
		}
		if (mt == missingZero && v >= -zeroThreshold && v <= zeroThreshold) || (mt == missingNaN && math.IsNaN(v)) {
			if t.defLeft[node] {
				node = t.left[node]
			} else {
				node = t.right[node]
			}
			continue
		}
		if v <= t.thr[node] {
			node = t.left[node]
		} else {
			node = t.right[node]
		}
	}
	return t.leafValue[^node]
}
