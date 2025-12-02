package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"strconv"
)

// Model is the same structure as in ridgefit.
//
// Fields:
//   - Name: a label for the model (e.g., "MkB_FOV1_reflect").
//   - Lambda: ridge regularization strength used when fitting.
//   - Intercept: bias term of the linear model.
//   - Coef: coefficients for each feature in FeatureNames.
//   - FeatureNames: names of features, same order as Coef.
//   - FeatureMeans: means of features used for centering when fitting; we
//     subtract these means from new data before applying Coef.

type Model struct {
	Name         string    `json:"name"`
	Lambda       float64   `json:"lambda"`
	Intercept    float64   `json:"intercept"`
	Coef         []float64 `json:"coef"`
	FeatureNames []string  `json:"feature_names"`
	FeatureMeans []float64 `json:"feature_means"`
}

// main loads a saved ridge model (JSON) and a feature CSV,
// then predicts the response for exactly one row in the CSV.
//
// Workflow:
//  1. Parse CLI flags: model path, feature CSV path, row index.
//  2. Load and decode the JSON model.
//  3. Read the feature CSV header and locate columns that match
//     the model's FeatureNames.
//  4. Scan rows until we reach the requested row index.
//  5. Extract that row's feature values, check they are valid numbers.
//  6. Make a prediction using: intercept + sum_j coef_j * (x_j - mean_j).
//  7. Print the prediction as a single float, which is easy to read
//     from R / Shiny via system(..., intern=TRUE).
func main() {
	modelPath := flag.String("model", "", "model json saved by ridgefit")
	featPath := flag.String("feat", "", "feature CSV (one or more rows)")
	rowIdx := flag.Int("row", 0, "row index to predict (0-based)")
	flag.Parse()

	// Require both model file and feature CSV
	if *modelPath == "" || *featPath == "" {
		log.Fatalf("need -model and -feat")
	}

	// ---------- 1) Load model from JSON ----------by YZ
	mf, err := os.Open(*modelPath)
	if err != nil {
		log.Fatalf("open model: %v", err)
	}
	defer mf.Close()

	var m Model
	if err := json.NewDecoder(mf).Decode(&m); err != nil {
		log.Fatalf("decode model: %v", err)
	}

	// Basic sanity check on model dimensions:
	// coef length must match feature names and feature means.
	p := len(m.Coef)
	if len(m.FeatureNames) != p || len(m.FeatureMeans) != p {
		log.Fatalf("model dimension mismatch: coef=%d, names=%d, means=%d",
			len(m.Coef), len(m.FeatureNames), len(m.FeatureMeans))
	}

	// ---------- 2) Read feature CSV header ----------by YZ
	ff, err := os.Open(*featPath)
	if err != nil {
		log.Fatalf("open feat csv: %v", err)
	}
	defer ff.Close()

	r := csv.NewReader(ff)
	header, err := r.Read()
	if err != nil {
		log.Fatalf("read header: %v", err)
	}

	// Build map from column name to index for fast lookup
	colIdx := make(map[string]int)
	for i, h := range header {
		colIdx[h] = i
	}

	// For each feature name in the model, check that the feature CSV
	// has a matching column, and record its column index.
	indexes := make([]int, p)
	for j, name := range m.FeatureNames {
		idx, ok := colIdx[name]
		if !ok {
			log.Fatalf("feature csv missing column %q", name)
		}
		indexes[j] = idx
	}

	// ---------- 3) Find the row with index rowIdx ----------
	cur := -1
	var row []string
	for {
		rec, err := r.Read()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			log.Fatalf("read row: %v", err)
		}
		cur++
		// When we reach the desired row index, store that row and stop.
		if cur == *rowIdx {
			row = rec
			break
		}
	}
	if row == nil {
		log.Fatalf("feat csv has no row index %d", *rowIdx)
	}

	// ---------- 4) Extract feature values and predict ----------by YZ
	// x will hold the numeric feature values for this row in the same
	// order as m.FeatureNames / m.Coef.
	x := make([]float64, p)
	for j := 0; j < p; j++ {
		s := row[indexes[j]]
		v, err := strconv.ParseFloat(s, 64)
		// If we cannot parse a valid float here, treat it as a hard error
		// because the model cannot make a meaningful prediction.
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			log.Fatalf("invalid value in feature %s: %q", m.FeatureNames[j], s)
		}
		x[j] = v
	}

	// Compute prediction:
	// pred = intercept + sum_j coef_j * (x_j - feature_mean_j)
	// We subtract feature means to apply the same centering as in training.
	pred := m.Intercept
	for j := 0; j < p; j++ {
		pred += m.Coef[j] * (x[j] - m.FeatureMeans[j])
	}

	// Print a single numeric value, formatted to 6 decimal places.
	// This is convenient for scripts that capture stdout.
	fmt.Printf("%.6f\n", pred)
}
