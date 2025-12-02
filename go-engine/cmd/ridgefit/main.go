package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// -------- Model struct (for ridgepredict / Shiny / later loading) --------by YZ

// Model stores everything we need to use a fitted ridge regression later:
//
//   - Name: a human-readable name for this model (e.g., "MkB_FOV1_reflect").
//   - Lambda: the regularization strength used when fitting.
//   - Intercept: the bias term (scalar) of the regression.
//   - Coef: slice of coefficients, one per feature.
//   - FeatureNames: names of the features, in the same order as Coef.
//   - FeatureMeans: mean of each feature used for centering when fitting.
//     We store these means so we can apply the same centering at prediction time.
type Model struct {
	Name         string    `json:"name"`
	Lambda       float64   `json:"lambda"`
	Intercept    float64   `json:"intercept"`
	Coef         []float64 `json:"coef"`
	FeatureNames []string  `json:"feature_names"`
	FeatureMeans []float64 `json:"feature_means"`
}

// --------  helper functions --------by YZ

// normalizeID makes an ID string consistent between feature CSV and stimulus CSV.
// It performs the same normalization logic as the ridge code, so that:
//  1. leading and trailing spaces are removed,
//  2. only the base file name is kept (no directory path),
//  3. the extension (like ".png") is removed,
//  4. suffixes like "_reflect" and "_shading" are removed.
//
// This way, "path/to/stim_00001_reflect.png" and "stim_00001" map to the same ID.
func normalizeID(s string) string {
	s = strings.TrimSpace(s)
	base := filepath.Base(s)
	base = strings.TrimSuffix(base, filepath.Ext(base))
	base = strings.TrimSuffix(base, "_reflect")
	base = strings.TrimSuffix(base, "_shading")
	return base
}

// loadXY loads feature matrix X, response vector y, and feature names
// by joining a feature CSV and a stimuli CSV on a shared ID.
//
// Arguments:
//
//	featsPath  : path to feature CSV (one row per stimulus/image).
//	stimPath   : path to stimulus CSV (contains IDs and responses).
//	idColFeats : column name in feature CSV that stores ID (e.g., "image").
//	idColStim  : column name in stimulus CSV that stores ID (e.g., "stimulus_id").
//	respCol    : column name in stimulus CSV that stores the response (e.g., "response_mean").
//
// Returns:
//
//	X          : 2D slice [nSamples][nFeatures] with feature values.
//	y          : slice [nSamples] with responses.
//	featNames  : slice of feature names, in the same order as columns in X.
//
// Steps:
//  1. Read feature CSV, build a map: normalized ID -> feature vector.
//  2. Read stimulus CSV, for each row:
//     - normalize ID,
//     - parse response,
//     - look up feature row in map,
//     - if both exist and are valid, append to X and y.
//  3. Check that at least one joined row exists.
func loadXY(
	featsPath, stimPath string,
	idColFeats, idColStim, respCol string,
) ([][]float64, []float64, []string) {

	// ---- 1) Read feature CSV ----
	ff, err := os.Open(featsPath)
	if err != nil {
		log.Fatalf("open feats csv: %v", err)
	}
	defer ff.Close()

	fr := csv.NewReader(ff)
	header, err := fr.Read()
	if err != nil {
		log.Fatalf("read feats header: %v", err)
	}

	// Map from feature column name to index
	featColIdx := make(map[string]int)
	for i, h := range header {
		featColIdx[h] = i
	}

	// Find the ID column index in feature CSV
	idIdxFeats, ok := featColIdx[idColFeats]
	if !ok {
		log.Fatalf("feats csv missing id column %q", idColFeats)
	}

	// All non-ID columns are treated as feature columns
	var featIdx []int
	var featNames []string
	for i, name := range header {
		if i == idIdxFeats {
			continue
		}
		featIdx = append(featIdx, i)
		featNames = append(featNames, name)
	}
	p := len(featIdx)
	if p == 0 {
		log.Fatalf("no feature columns in feats csv (excluding id %q)", idColFeats)
	}

	// featMap: normalized ID -> feature vector
	featMap := make(map[string][]float64)

	for {
		rec, err := fr.Read()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			log.Fatalf("read feats csv: %v", err)
		}
		if len(rec) != len(header) {
			log.Fatalf("feats csv row length mismatch: expect %d, got %d", len(header), len(rec))
		}
		id := normalizeID(rec[idIdxFeats])
		if id == "" {
			continue
		}
		// Build one feature vector for this row
		x := make([]float64, p)
		for j, col := range featIdx {
			vStr := rec[col]
			v, err := strconv.ParseFloat(vStr, 64)
			// If parsing fails or value is NaN/Inf, we simply set to 0.
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				v = 0.0
			}
			x[j] = v
		}
		featMap[id] = x
	}

	if len(featMap) == 0 {
		log.Fatalf("no feature rows loaded from %s", featsPath)
	}

	// ---- 2) Read stimuli CSV and perform inner join ----by YZ
	sf, err := os.Open(stimPath)
	if err != nil {
		log.Fatalf("open stim csv: %v", err)
	}
	defer sf.Close()

	sr := csv.NewReader(sf)
	sHeader, err := sr.Read()
	if err != nil {
		log.Fatalf("read stim header: %v", err)
	}

	// Map from stimulus column name to index
	stimColIdx := make(map[string]int)
	for i, h := range sHeader {
		stimColIdx[h] = i
	}

	// Find ID and response columns in stimulus CSV
	idIdxStim, ok := stimColIdx[idColStim]
	if !ok {
		log.Fatalf("stim csv missing id column %q", idColStim)
	}
	respIdx, ok := stimColIdx[respCol]
	if !ok {
		log.Fatalf("stim csv missing response column %q", respCol)
	}

	var X [][]float64
	var y []float64

	for {
		rec, err := sr.Read()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			log.Fatalf("read stim csv: %v", err)
		}
		if len(rec) != len(sHeader) {
			log.Fatalf("stim csv row length mismatch: expect %d, got %d", len(sHeader), len(rec))
		}
		// Normalize ID and parse response
		id := normalizeID(rec[idIdxStim])
		respStr := strings.TrimSpace(rec[respIdx])
		if id == "" || respStr == "" {
			continue
		}
		resp, err := strconv.ParseFloat(respStr, 64)
		if err != nil || math.IsNaN(resp) || math.IsInf(resp, 0) {
			continue
		}
		// Look up feature vector by ID
		x, ok := featMap[id]
		if !ok {
			// This stimulus row has no matching feature row, skip it
			continue
		}
		// Copy feature row so we do not modify the original map slice later
		row := make([]float64, p)
		copy(row, x)
		X = append(X, row)
		y = append(y, resp)
	}

	if len(y) == 0 {
		log.Fatalf("no matched rows between %s and %s", featsPath, stimPath)
	}

	log.Printf("loaded %d samples, %d features (after join)", len(y), p)
	return X, y, featNames
}

// mean computes the arithmetic mean of a slice of float64.
// For an empty slice it returns 0.
func mean(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	sum := 0.0
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

// solveSymmetric solves a linear system A w = b using basic Gaussian elimination
// with partial pivoting.
//
// Assumptions:
//   - A is a square matrix (p x p).
//   - A is symmetric positive-definite in the intended use case (ridge).
//   - b is a vector of length p.
//
// It builds an augmented matrix [A | b], performs elimination, and returns w.
//
// Note: this is a simple educational solver and not optimized for large problems.
// In production, you would typically use a tested linear algebra library.
func solveSymmetric(A [][]float64, b []float64) []float64 {
	p := len(b)
	// Build augmented matrix M = [A | b]
	M := make([][]float64, p)
	for i := 0; i < p; i++ {
		M[i] = make([]float64, p+1)
		for j := 0; j < p; j++ {
			M[i][j] = A[i][j]
		}
		M[i][p] = b[i]
	}

	// Gaussian elimination with partial pivoting
	for i := 0; i < p; i++ {
		// Find row with maximum absolute value in column i (pivot row)
		maxRow := i
		maxVal := math.Abs(M[i][i])
		for k := i + 1; k < p; k++ {
			if v := math.Abs(M[k][i]); v > maxVal {
				maxVal = v
				maxRow = k
			}
		}
		if maxVal == 0 {
			log.Fatalf("matrix is singular or ill-conditioned")
		}
		// Swap current row with pivot row if needed
		if maxRow != i {
			M[i], M[maxRow] = M[maxRow], M[i]
		}
		// Normalize pivot row so the pivot element becomes 1
		piv := M[i][i]
		for j := i; j <= p; j++ {
			M[i][j] /= piv
		}
		// Eliminate the current column i from all other rows
		for k := 0; k < p; k++ {
			if k == i {
				continue
			}
			f := M[k][i]
			if f == 0 {
				continue
			}
			for j := i; j <= p; j++ {
				M[k][j] -= f * M[i][j]
			}
		}
	}

	// Extract solution vector w from the last column of M
	w := make([]float64, p)
	for i := 0; i < p; i++ {
		w[i] = M[i][p]
	}
	return w
}

// fitRidge fits a ridge regression model:
//
// Given:
//
//	X: n x p matrix (n samples, p features)
//	y: length n response vector
//	lambda: regularization strength (λ)
//
// Steps:
//  1. Compute mean of each feature and mean of y.
//  2. Center X by subtracting feature means (but do this on the fly).
//  3. Build system: A = Xc^T Xc + λ I,  b = Xc^T y,
//     where Xc is the centered version of X.
//  4. Solve for coefficients w: A w = b.
//  5. Compute intercept as: intercept = yMean - sum_j w_j * meanX_j.
//
// Returns:
//
//	intercept: scalar bias term.
//	coef: slice of length p with ridge coefficients.
//	featureMeans: slice of feature means, used later for centering in prediction.
func fitRidge(X [][]float64, y []float64, lambda float64) (float64, []float64, []float64) {
	n := len(y)
	p := len(X[0])

	// 1) Compute feature means and y mean
	featMeans := make([]float64, p)
	for j := 0; j < p; j++ {
		sum := 0.0
		for i := 0; i < n; i++ {
			sum += X[i][j]
		}
		featMeans[j] = sum / float64(n)
	}
	yMean := mean(y)

	// 2) Build A = Xc^T Xc + λ I, and b = Xc^T y
	A := make([][]float64, p)
	for i := 0; i < p; i++ {
		A[i] = make([]float64, p)
	}
	bvec := make([]float64, p)

	for i := 0; i < n; i++ {
		// xc is the centered version of row X[i]
		xc := make([]float64, p)
		for j := 0; j < p; j++ {
			xc[j] = X[i][j] - featMeans[j]
		}
		// Update b and upper triangle of A
		for j := 0; j < p; j++ {
			bvec[j] += xc[j] * y[i]
			for k := j; k < p; k++ {
				A[j][k] += xc[j] * xc[k]
			}
		}
	}

	// Fill the lower triangle by symmetry and add lambda to the diagonal
	for j := 0; j < p; j++ {
		for k := 0; k < j; k++ {
			A[j][k] = A[k][j]
		}
		A[j][j] += lambda
	}

	// Solve A * coef = bvec
	coef := solveSymmetric(A, bvec)

	// 3) Compute intercept: yMean - sum_j w_j * meanX_j
	intercept := yMean
	for j := 0; j < p; j++ {
		intercept -= coef[j] * featMeans[j]
	}

	return intercept, coef, featMeans
}

// main ties everything together:
//   - parses command-line flags,
//   - loads and joins features + stimuli to get X and y,
//   - fits a ridge regression model with the given lambda,
//   - wraps the result into a Model struct,
//   - saves the model as a JSON file for later use.
func main() {
	var (
		featsPath  = flag.String("feats", "", "feature CSV (z-scored or raw)")
		stimPath   = flag.String("stim", "", "stimulus CSV with responses")
		idColFeats = flag.String("id_col_feats", "image", "ID column in feature CSV")
		idColStim  = flag.String("id_col_stim", "stimulus_id", "ID column in stimulus CSV")
		respCol    = flag.String("resp_col", "response_mean", "response column in stimulus CSV")
		lambda     = flag.Float64("lambda", 1.0, "ridge regularization strength")
		modelName  = flag.String("name", "ridge_model", "model name for saving")
		outPath    = flag.String("out", "model.json", "output model json")
	)
	flag.Parse()

	// We need both feature CSV and stimulus CSV to fit a model.
	if *featsPath == "" || *stimPath == "" {
		log.Fatalf("need -feats and -stim")
	}

	// Load X, y, and feature names by joining feats and stimuli on IDs.
	X, y, featNames := loadXY(*featsPath, *stimPath, *idColFeats, *idColStim, *respCol)
	log.Printf("fitting ridge: n=%d, p=%d, lambda=%g", len(y), len(featNames), *lambda)

	// Fit ridge regression with the selected lambda.
	intercept, coef, featMeans := fitRidge(X, y, *lambda)

	// Build the model struct to be saved as JSON.
	m := Model{
		Name:         *modelName,
		Lambda:       *lambda,
		Intercept:    intercept,
		Coef:         coef,
		FeatureNames: featNames,
		FeatureMeans: featMeans,
	}

	// Create output file and write JSON.
	f, err := os.Create(*outPath)
	if err != nil {
		log.Fatalf("create model file: %v", err)
	}
	defer f.Close()

	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(&m); err != nil {
		log.Fatalf("encode model: %v", err)
	}

	log.Printf("saved model to %s", *outPath)
}
