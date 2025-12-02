package main

import (
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"gonum.org/v1/gonum/mat"
)

// ---------- CLI flags ----------by YZ
var (
	featsCSV   = flag.String("feats", "", "features CSV (e.g., feats_reflect.csv or feats_shading.csv)")
	stimCSV    = flag.String("stim", "", "stimuli CSV with responses (e.g., stimuli_list.csv)")
	idColFeats = flag.String("id_col_feats", "image", "ID column name in features CSV (e.g., image)")
	idColStim  = flag.String("id_col_stim", "id", "ID column name in stimuli CSV (e.g., id or stimulus_id)")
	respCol    = flag.String("resp_col", "response_mean", "response column name in stimuli CSV")
	kFolds     = flag.Int("k", 5, "K-fold cross-validation")
	lambda     = flag.Float64("lambda", 1.0, "ridge regularization strength (lambda)")
	standard   = flag.Bool("standardize", true, "standardize features to zero mean / unit variance")
	verbose    = flag.Bool("v", true, "verbose logs")
)

// ---------- utils ----------by YZ

// mustOpen opens a file path and exits the program if it cannot be opened.
// It returns an *os.File that the caller must close.
func mustOpen(path string) *os.File {
	f, err := os.Open(path)
	if err != nil {
		log.Fatalf("open %s: %v", path, err)
	}
	return f
}

// readCSV reads an entire CSV file into memory as [][]string.
// It returns an error if the file cannot be read or is empty.
func readCSV(path string) ([][]string, error) {
	f := mustOpen(path)
	defer f.Close()
	r := csv.NewReader(f)
	r.ReuseRecord = true
	rows, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, errors.New("empty CSV: " + path)
	}
	return rows, nil
}

// indexOf finds the index of a column name in the header row (case-insensitive).
// It returns -1 if the column is not found.
func indexOf(header []string, name string) int {
	for i, h := range header {
		if strings.TrimSpace(strings.ToLower(h)) == strings.ToLower(name) {
			return i
		}
	}
	return -1
}

// toFloat converts a string to float64, after trimming spaces.
// It returns an error if the string is empty or not a valid number.
func toFloat(s string) (float64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return math.NaN(), errors.New("empty")
	}
	return strconv.ParseFloat(s, 64)
}

// basenameNoSuffix takes a file path and returns a cleaned ID without:
// - directory prefix
// - reflect/shading suffix
// - extension.
// This helps match image file names to stimulus IDs.
func basenameNoSuffix(p string) string {
	b := filepath.Base(p)
	// remove reflect/shading suffix we added during decomposition, to align IDs
	b = strings.TrimSuffix(b, "_reflect.png")
	b = strings.TrimSuffix(b, "_shading.png")
	b = strings.TrimSuffix(b, filepath.Ext(b))
	return b
}

// pearson computes the Pearson correlation coefficient between two slices.
// It returns NaN if lengths differ, length is zero, or standard deviation is zero.
func pearson(x, y []float64) float64 {
	if len(x) != len(y) || len(x) == 0 {
		return math.NaN()
	}
	var mx, my float64
	for i := range x {
		mx += x[i]
		my += y[i]
	}
	n := float64(len(x))
	mx /= n
	my /= n
	var num, dx2, dy2 float64
	for i := range x {
		dx := x[i] - mx
		dy := y[i] - my
		num += dx * dy
		dx2 += dx * dx
		dy2 += dy * dy
	}
	den := math.Sqrt(dx2 * dy2)
	if den == 0 {
		return math.NaN()
	}
	return num / den
}

// ---------- data join & matrix build ----------by YZ

// dataset holds the design matrix X (n x p) and the response vector Y (length n).
type dataset struct {
	X *mat.Dense // n x p feature matrix
	Y []float64  // n-length response vector
}

// loadAndJoin loads the features CSV and the stimuli CSV, matches rows by ID,
// and builds a dataset with aligned X and Y.
// It returns the dataset and the list of matched IDs (one per row in X/Y).
func loadAndJoin(featsPath, stimPath, idFeats, idStim, resp string) (*dataset, []string) {
	// features CSV
	rowsF, err := readCSV(featsPath)
	if err != nil {
		log.Fatalf("read feats: %v", err)
	}
	headerF := rowsF[0]
	idxIDF := indexOf(headerF, idFeats)
	if idxIDF < 0 {
		log.Fatalf("features CSV missing id column %q", idFeats)
	}
	// remaining columns are features
	var featIdx []int
	for j := range headerF {
		if j == idxIDF {
			continue
		}
		featIdx = append(featIdx, j)
	}

	// stimuli CSV
	rowsS, err := readCSV(stimPath)
	if err != nil {
		log.Fatalf("read stim: %v", err)
	}
	headerS := rowsS[0]
	idxIDS := indexOf(headerS, idStim)
	if idxIDS < 0 {
		log.Fatalf("stim CSV missing id column %q", idStim)
	}
	idxResp := indexOf(headerS, resp)
	if idxResp < 0 {
		log.Fatalf("stim CSV missing response column %q", resp)
	}

	// build map: id -> response
	respMap := make(map[string]float64)
	for i := 1; i < len(rowsS); i++ {
		r := rowsS[i]
		if len(r) <= idxIDS || len(r) <= idxResp {
			continue
		}
		id := strings.TrimSpace(r[idxIDS])
		// some data may store full filenames; normalize once here
		id = basenameNoSuffix(id)
		val, err := toFloat(r[idxResp])
		if err != nil {
			continue
		}
		respMap[id] = val
	}

	// build X, Y by matching IDs
	var ids []string
	var Xdata [][]float64
	var Y []float64

	for i := 1; i < len(rowsF); i++ {
		r := rowsF[i]
		if len(r) <= idxIDF {
			continue
		}
		id := basenameNoSuffix(strings.TrimSpace(r[idxIDF]))
		y, ok := respMap[id]
		if !ok { // no response for this ID, skip
			continue
		}
		// parse features
		row := make([]float64, 0, len(featIdx))
		skip := false
		for _, j := range featIdx {
			if j >= len(r) {
				skip = true
				break
			}
			v, err := toFloat(r[j])
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				skip = true
				break
			}
			row = append(row, v)
		}
		if skip {
			continue
		}
		Xdata = append(Xdata, row)
		Y = append(Y, y)
		ids = append(ids, id)
	}

	if len(Xdata) == 0 {
		log.Fatalf("no matched rows after join. Check your id columns/suffix.")
	}

	n := len(Xdata)
	p := len(Xdata[0])
	X := mat.NewDense(n, p, nil)
	for i := 0; i < n; i++ {
		for j := 0; j < p; j++ {
			X.Set(i, j, Xdata[i][j])
		}
	}
	return &dataset{X: X, Y: Y}, ids
}

// scaler stores per-feature mean and std for standardization.
// It can be fitted on a matrix, then applied to any matrix with same number of columns.
type scaler struct {
	mean []float64
	std  []float64
}

// fit computes the mean and standard deviation of each column in X,
// and stores them in the scaler. It does not modify X.
func (s *scaler) fit(X *mat.Dense) {
	_, p := X.Dims()
	s.mean = make([]float64, p)
	s.std = make([]float64, p)
	n, _ := X.Dims()
	for j := 0; j < p; j++ {
		var m, m2 float64
		for i := 0; i < n; i++ {
			v := X.At(i, j)
			m += v
			m2 += v * v
		}
		m /= float64(n)
		variance := m2/float64(n) - m*m
		if variance < 0 {
			variance = 0
		}
		std := math.Sqrt(variance)
		if std < 1e-12 {
			std = 1
		} // avoid division by zero
		s.mean[j] = m
		s.std[j] = std
	}
}

// transform applies standardization to X in-place,
// using the mean and std stored in the scaler.
func (s *scaler) transform(X *mat.Dense) {
	n, p := X.Dims()
	for j := 0; j < p; j++ {
		m := s.mean[j]
		st := s.std[j]
		for i := 0; i < n; i++ {
			X.Set(i, j, (X.At(i, j)-m)/st)
		}
	}
}

// ridgeFitPredict fits a ridge regression model on (Xtrain, ytrain) and
// returns predictions for Xtest using the closed-form solution:
//
//	beta = (X^T X + λI)^-1 X^T y
//
// It returns a slice of predictions or an error if solving fails.
func ridgeFitPredict(Xtrain *mat.Dense, ytrain []float64, Xtest *mat.Dense, lambda float64) ([]float64, error) {
	nTrain, p := Xtrain.Dims()
	if len(ytrain) != nTrain {
		return nil, errors.New("ytrain length mismatch")
	}
	// XtX
	var Xt mat.Dense
	Xt.CloneFrom(Xtrain.T())
	var XtX mat.Dense
	XtX.Mul(&Xt, Xtrain)

	// XtX + λI
	for i := 0; i < p; i++ {
		XtX.Set(i, i, XtX.At(i, i)+lambda)
	}

	// Xt y
	yv := mat.NewVecDense(nTrain, ytrain)
	var Xty mat.VecDense
	Xty.MulVec(&Xt, yv)

	// Solve (XtX) beta = Xty
	var beta mat.VecDense
	err := beta.SolveVec(&XtX, &Xty)
	if err != nil {
		return nil, fmt.Errorf("solve ridge: %w", err)
	}

	// yhat = Xtest beta
	nTest, _ := Xtest.Dims()
	yhat := make([]float64, nTest)
	for i := 0; i < nTest; i++ {
		var s float64
		for j := 0; j < p; j++ {
			s += Xtest.At(i, j) * beta.AtVec(j)
		}
		yhat[i] = s
	}
	return yhat, nil
}

// kfoldIndices splits n samples into k folds (as index slices).
// It does a simple, non-random chunking; you can shuffle indices before if needed.
func kfoldIndices(n, k int) [][]int {
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	// simple slicing (no random shuffle; shuffle outside if needed)
	folds := make([][]int, k)
	chunk := (n + k - 1) / k
	for i := 0; i < k; i++ {
		start := i * chunk
		end := start + chunk
		if end > n {
			end = n
		}
		if start >= n {
			break
		}
		folds[i] = idx[start:end]
	}
	return folds
}

// main parses CLI flags, loads and joins feature/stimulus data,
// standardizes features if requested, runs K-fold ridge regression,
// prints Pearson r, and optionally writes predictions to a TSV file.
func main() {
	flag.Parse()
	if *featsCSV == "" || *stimCSV == "" {
		log.Fatal("usage: -feats feats_reflect.csv -stim stimuli.csv [-id_col_feats image] [-id_col_stim id] [-resp_col response_mean] [-k 5] [-lambda 1.0]")
	}
	if *verbose {
		log.Printf("feats=%s stim=%s k=%d lambda=%.3g", *featsCSV, *stimCSV, *kFolds, *lambda)
	}

	data, ids := loadAndJoin(*featsCSV, *stimCSV, *idColFeats, *idColStim, *respCol)
	n, p := data.X.Dims()
	if *verbose {
		log.Printf("matched rows: %d, features: %d", n, p)
	}

	// standardization (enabled by default)
	var sc scaler
	if *standard {
		sc.fit(data.X)
		sc.transform(data.X)
	}

	// K-fold cross-validation
	folds := kfoldIndices(n, *kFolds)
	var allTrue, allPred []float64
	for fold := 0; fold < len(folds); fold++ {
		// build train/test split
		testIdx := folds[fold]
		inTest := make(map[int]bool, len(testIdx))
		for _, t := range testIdx {
			inTest[t] = true
		}

		// count training size
		nTrain := n - len(testIdx)
		Xtr := mat.NewDense(nTrain, p, nil)
		ytr := make([]float64, nTrain)
		Xte := mat.NewDense(len(testIdx), p, nil)
		yte := make([]float64, len(testIdx))

		it, ie := 0, 0
		for i := 0; i < n; i++ {
			if inTest[i] {
				for j := 0; j < p; j++ {
					Xte.Set(ie, j, data.X.At(i, j))
				}
				yte[ie] = data.Y[i]
				ie++
			} else {
				for j := 0; j < p; j++ {
					Xtr.Set(it, j, data.X.At(i, j))
				}
				ytr[it] = data.Y[i]
				it++
			}
		}

		yhat, err := ridgeFitPredict(Xtr, ytr, Xte, *lambda)
		if err != nil {
			log.Fatalf("ridge fold %d: %v", fold, err)
		}

		allTrue = append(allTrue, yte...)
		allPred = append(allPred, yhat...)
	}

	// report Pearson correlation between true and predicted responses
	r := pearson(allTrue, allPred)
	fmt.Printf("K=%d Ridge (λ=%.3g) Pearson r = %.4f\n", *kFolds, *lambda, r)

	// if verbose, also write predictions to a TSV file (id, true, pred)
	if *verbose {
		outPath := "ridge_predictions.tsv"
		f, _ := os.Create(outPath)
		defer f.Close()
		fmt.Fprintf(f, "id\ttrue\tpred\n")
		for i := range allTrue {
			// if you want to write IDs instead of indices, you need to track folds and IDs together;
			// here we only write row index.
			fmt.Fprintf(f, "%d\t%.6f\t%.6f\n", i, allTrue[i], allPred[i])
		}
		log.Printf("wrote predictions to %s", outPath)
	}
	_ = ids
}
