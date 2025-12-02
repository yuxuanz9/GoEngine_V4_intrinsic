package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// runRidge calls the existing ridge command as a child process.
// It passes feature CSV, stimulus CSV, ID columns, response column, K-fold value, and a given lambda to the ridge program.
// The function returns the stdout string from the ridge program, or an error.
func runRidge(feats, stim string, k int, lambda string) (string, error) {
	cmd := exec.Command("go", "run", "./go-engine/cmd/ridge",
		"-feats", feats,
		"-stim", stim,
		"-id_col_feats", "image",
		"-id_col_stim", "stimulus_id",
		"-resp_col", "response_mean",
		"-k", fmt.Sprint(k),
		"-lambda", lambda,
	)
	// Pass stderr through to the terminal so we can see ridge errors directly.
	cmd.Stderr = os.Stderr
	out, err := cmd.Output()
	return string(out), err
}

// rePearson is a regular expression to capture the Pearson r value
// from ridge's stdout. It matches a line like: "Pearson r = 0.1234".
var rePearson = regexp.MustCompile(`Pearson r = ([\-0-9.]+)`)

// extractR searches the ridge output string for the Pearson r value.
// If the pattern is found, it returns the numeric string; otherwise it returns "".
func extractR(out string) string {
	m := rePearson.FindStringSubmatch(out)
	if len(m) == 2 {
		return m[1]
	}
	return ""
}

// parseGrid parses a lambda grid string into a slice of individual lambda strings.
// It accepts commas and spaces as separators. If the input is empty,
// it returns a default grid covering approximately 1e-3 to 1e2.
func parseGrid(grid string) []string {
	// Allow both comma and space as separators
	grid = strings.ReplaceAll(grid, ",", " ")
	fields := strings.Fields(grid)
	if len(fields) == 0 {
		// Default grid (same as earlier code, covers 1e-3 ~ 1e2)
		return []string{"0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30", "100"}
	}
	return fields
}

// oneResult stores the best result for one (FOV, channel) pair.
// - fov: FOV name (derived from CSV filename without extension)
// - channel: "reflect" or "shading"
// - lambda: best lambda (as string) from the grid
// - r: best Pearson r (as formatted string)
type oneResult struct {
	fov     string
	channel string
	lambda  string
	r       string
}

// sweepOne runs ridge over a list of lambda values for a single (FOV, channel).
// It:
//  1. loops over all lambdas,
//  2. calls runRidge for each lambda,
//  3. parses and tracks the best Pearson r,
//  4. optionally writes a per-FOV lambda–r grid CSV,
//  5. returns the best (fov, channel, lambda, r) as a oneResult.
func sweepOne(fovPath, channel, feats string, k int, lambdas []string, saveGridDir string) oneResult {
	bestR := -1e9
	bestL := ""
	// Prepare per-FOV lambda–r table in memory (optional CSV output).
	var gridRows [][]string
	gridRows = append(gridRows, []string{"lambda", "r"})

	for _, L := range lambdas {
		// Run ridge with a specific lambda.
		out, err := runRidge(feats, fovPath, k, L)
		if err != nil {
			log.Printf("[%s][%s] ridge failed @ λ=%s: %v", filepath.Base(fovPath), channel, L, err)
			continue
		}
		// Extract Pearson r from ridge stdout.
		rStr := extractR(out)
		gridRows = append(gridRows, []string{L, rStr})

		// Convert r string to float64 for comparison.
		var r float64
		fmt.Sscanf(rStr, "%f", &r)
		if r > bestR {
			bestR = r
			bestL = L
		}
	}

	// Optionally write the per-FOV lambda–r grid to a CSV file.
	if saveGridDir != "" {
		_ = os.MkdirAll(saveGridDir, 0o755)
		base := strings.TrimSuffix(filepath.Base(fovPath), ".csv")
		gridName := fmt.Sprintf("%s_%s_grid.csv", base, channel)
		fp := filepath.Join(saveGridDir, gridName)
		f, err := os.Create(fp)
		if err == nil {
			w := csv.NewWriter(f)
			_ = w.WriteAll(gridRows)
			w.Flush()
			_ = f.Close()
			log.Printf("saved grid → %s", fp)
		} else {
			log.Printf("save grid failed (%s): %v", fp, err)
		}
	}

	return oneResult{
		fov:     strings.TrimSuffix(filepath.Base(fovPath), ".csv"),
		channel: channel,
		lambda:  bestL,
		r:       fmt.Sprintf("%.4f", bestR),
	}
}

// main coordinates the whole grid search over lambda for all FOVs and channels.
// Steps:
//  1. Parse CLI flags (directories, feature CSVs, lambda grid, workers, etc.).
//  2. Find all FOV stimulus CSV files with the given prefix in tp_dir.
//  3. Build jobs for each (FOV × {reflect, shading}).
//  4. Run sweepOne in parallel using a worker pool.
//  5. Collect all oneResult items and write them into a summary CSV,
//     including best lambda, best r, k-fold value, and grid size.
func main() {
	var (
		tpDir        = flag.String("tp_dir", "data/tp_csv", "dir with FOV stimuli CSV files")
		prefix       = flag.String("prefix", "stimuli_MkB_FOV", "filename prefix filter")
		featsReflect = flag.String("reflect", "feats_reflect_z.csv", "reflect features CSV")
		featsShading = flag.String("shading", "feats_shading_z.csv", "shading features CSV")
		k            = flag.Int("k", 5, "k-fold CV")
		gridStr      = flag.String("grid", "0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100", "lambda grid (comma or space separated)")
		outCSV       = flag.String("out", "summary_mkB_best.csv", "output summary CSV (best per FOV & channel)")
		saveGridDir  = flag.String("save_grids", "grids", "directory to save per-FOV lambda–r CSV (empty to disable)")
		workers      = flag.Int("workers", runtime.NumCPU(), "parallel workers")
	)
	flag.Parse()

	// Parse lambda grid: string → []string
	lambdas := parseGrid(*gridStr)

	// Read all entries under tp_dir and collect FOV CSV files with the given prefix.
	entries, err := os.ReadDir(*tpDir)
	if err != nil {
		log.Fatal(err)
	}
	var fovFiles []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasPrefix(name, *prefix) && strings.HasSuffix(name, ".csv") {
			fovFiles = append(fovFiles, filepath.Join(*tpDir, name))
		}
	}
	if len(fovFiles) == 0 {
		log.Fatalf("no FOV csv found in %s with prefix %s", *tpDir, *prefix)
	}
	// Sort FOV files so output order is stable.
	sort.Strings(fovFiles)

	// job describes one ridge grid search task for a single FOV and channel.
	type job struct {
		fovPath string
		channel string
		feats   string
	}
	// Build jobs: for each FOV, create one job for reflect and one for shading.
	var jobs []job
	for _, f := range fovFiles {
		jobs = append(jobs, job{f, "reflect", *featsReflect})
		jobs = append(jobs, job{f, "shading", *featsShading})
	}

	// Parallel execution:
	// sem controls the maximum number of concurrent goroutines (workers).
	// results channel collects oneResult values from all jobs.
	sem := make(chan struct{}, *workers)
	var wg sync.WaitGroup
	results := make(chan oneResult, len(jobs))

	for _, jb := range jobs {
		sem <- struct{}{}
		wg.Add(1)
		go func(j job) {
			defer wg.Done()
			defer func() { <-sem }()
			// Run grid search for this job and send result.
			res := sweepOne(j.fovPath, j.channel, j.feats, *k, lambdas, *saveGridDir)
			results <- res
		}(jb)
	}

	// Wait for all jobs to complete, then close the results channel.
	wg.Wait()
	close(results)

	// Create summary CSV for best lambda and r for each (FOV, channel).
	f, err := os.Create(*outCSV)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()
	_ = w.Write([]string{"fov", "channel", "best_lambda", "best_r", "kfolds", "grid_size"})

	// Collect results so we can sort them by FOV and channel.
	var out []oneResult
	for r := range results {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].fov == out[j].fov {
			return out[i].channel < out[j].channel
		}
		return out[i].fov < out[j].fov
	})

	// Write each result row with consistent ordering.
	for _, r := range out {
		_ = w.Write([]string{r.fov, r.channel, r.lambda, r.r, fmt.Sprint(*k), fmt.Sprint(len(lambdas))})
	}
	w.Flush()
	if err := w.Error(); err != nil {
		log.Fatal(err)
	}
	log.Printf("wrote summary → %s (FOV=%d, grid=%v)", *outCSV, len(fovFiles), lambdas)
}
