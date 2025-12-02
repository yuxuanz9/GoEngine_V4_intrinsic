package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/canokii/v4-intrinsic/go-engine/internal/imutil"
	"github.com/canokii/v4-intrinsic/go-engine/internal/intrinsic"
)

// ---------- CLI flags ----------by YZ
var (
	inPath   = flag.String("in", "", "single input image path (.png/.jpg/.jpeg)")                           // path to a single image file
	inDir    = flag.String("indir", "", "process all images in a directory (recursively; .png/.jpg/.jpeg)") // directory for batch processing
	outDir   = flag.String("out", "out", "output directory for results")                                    // where to save output images
	sigmas   = flag.String("sigmas", "15,80,250", "Gaussian sigmas CSV (e.g., 15,80,250)")                  // scales for Retinex
	weights  = flag.String("weights", "0.33,0.33,0.34", "weights CSV (must match length of sigmas; sum≈1)") // weights for each sigma
	eps      = flag.Float64("eps", 1e-4, "epsilon for log in Retinex")                                      // small constant to avoid log(0)
	workers  = flag.Int("workers", 0, "number of concurrent workers (default: NumCPU)")                     // how many goroutines to use
	verbose  = flag.Bool("v", true, "verbose logging")                                                      // print detailed logs when true
	extAllow = map[string]bool{".png": true, ".jpg": true, ".jpeg": true}                                   // allowed image extensions
)

// ---------- helpers -------------by YZ
// parseFloatsCSV parses a "1.0,2.5,3" style string into a slice of float64.
func parseFloatsCSV(csv string) ([]float64, error) {
	var out []float64
	fs := strings.Split(csv, ",")
	if len(fs) == 0 {
		return nil, errors.New("empty CSV")
	}
	for _, f := range fs {
		f = strings.TrimSpace(f)
		if f == "" {
			continue
		}
		var v float64
		_, err := fmt.Sscanf(f, "%f", &v)
		if err != nil {
			return nil, fmt.Errorf("parse float %q: %w", f, err)
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil, errors.New("no numeric values parsed")
	}
	return out, nil
}

// listImagesRecursive walks a directory tree and collects all allowed image files.
func listImagesRecursive(root string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err // abort walk if there is an error
		}
		if d.IsDir() {
			return nil // skip directories
		}
		ext := strings.ToLower(filepath.Ext(p))
		if extAllow[ext] {
			files = append(files, p) // keep only allowed extensions
		}
		return nil
	})
	return files, err
}

type job struct {
	Path string // input image path
}

type result struct {
	InPath     string // input image path
	ReflectOut string // output reflect image path
	ShadingOut string // output shading image path
	Err        error  // error if any
}

// processOne runs the intrinsic decomposition on a single image.
func processOne(inputPath string, outBase string, p intrinsic.MSRParams) (reflectOut, shadingOut string, err error) {
	img, err := imutil.LoadImage(inputPath) // load input image
	if err != nil {
		return "", "", fmt.Errorf("load image %q: %w", inputPath, err)
	}

	reflectImg, shadingImg := intrinsic.MSR(img, p)                                  // compute reflectance and shading
	reflectImg, shadingImg = intrinsic.EnhanceReflectShading(reflectImg, shadingImg) // optional enhancement step

	// Keep relative structure under out dir when using indir
	// outBase may include subfolders; ensure dir exists
	if err := os.MkdirAll(filepath.Dir(outBase), 0o755); err != nil {
		return "", "", fmt.Errorf("mkdir out: %w", err)
	}
	reflectOut = outBase + "_reflect.png"
	shadingOut = outBase + "_shading.png"

	if err := imutil.SavePNG(reflectOut, reflectImg); err != nil { // save reflect image
		return "", "", fmt.Errorf("save reflect: %w", err)
	}
	if err := imutil.SavePNG(shadingOut, shadingImg); err != nil { // save shading image
		return "", "", fmt.Errorf("save shading: %w", err)
	}
	return reflectOut, shadingOut, nil
}

// buildOutBaseForSingle builds a base output path for a single image.
func buildOutBaseForSingle(inPath, outDir string) string {
	base := strings.TrimSuffix(filepath.Base(inPath), filepath.Ext(inPath)) // remove extension
	return filepath.Join(outDir, base)
}

// buildOutBaseForBatch builds base output path while preserving subdirectory structure.
func buildOutBaseForBatch(inPath, inDir, outDir string) string {
	// Preserve relative path structure under outDir
	rel, err := filepath.Rel(inDir, inPath) // relative path from input dir
	if err != nil {
		rel = filepath.Base(inPath) // fallback to just the file name
	}
	rel = strings.TrimSuffix(rel, filepath.Ext(rel))
	return filepath.Join(outDir, rel)
}

// ---------- main ------------by YZ
func main() {
	flag.Parse() // parse CLI flags

	if *workers <= 0 {
		*workers = runtime.NumCPU() // default: use all CPUs
	}
	if *verbose {
		log.Printf("workers=%d", *workers)
	}

	// parse params for Retinex
	sigmasF, err := parseFloatsCSV(*sigmas)
	if err != nil {
		log.Fatalf("sigmas: %v", err)
	}
	weightsF, err := parseFloatsCSV(*weights)
	if err != nil {
		log.Fatalf("weights: %v", err)
	}
	if len(sigmasF) != len(weightsF) {
		log.Fatalf("len(sigmas)=%d != len(weights)=%d", len(sigmasF), len(weightsF))
	}
	params := intrinsic.MSRParams{
		Sigmas:  sigmasF,
		Weights: weightsF,
		Eps:     *eps,
	}

	// Ensure out dir exists
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		log.Fatalf("mkdir out dir: %v", err)
	}

	startAll := time.Now() // record start time
	var toProcess []string // list of images to process

	// Single file
	if *inPath != "" {
		if _, err := os.Stat(*inPath); err != nil {
			log.Fatalf("input -in not found: %v", err)
		}
		toProcess = append(toProcess, *inPath)
	}

	// Batch dir
	if *inDir != "" {
		if fi, err := os.Stat(*inDir); err != nil || !fi.IsDir() {
			log.Fatalf("-indir must be a directory, got: %v", *inDir)
		}
		list, err := listImagesRecursive(*inDir)
		if err != nil {
			log.Fatalf("list images: %v", err)
		}
		if len(list) == 0 {
			log.Fatalf("no images found in %s (accepted: .png .jpg .jpeg)", *inDir)
		}
		toProcess = append(toProcess, list...)
	}

	if len(toProcess) == 0 {
		log.Fatal("no input provided. Use -in path/to/img.jpg or -indir path/to/dir")
	}

	// worker pool channels
	jobs := make(chan job, len(toProcess))       // queue of jobs
	results := make(chan result, len(toProcess)) // queue of results

	var wg sync.WaitGroup
	workerFn := func(id int) {
		defer wg.Done()
		for j := range jobs {
			in := j.Path
			var outBase string

			// Decide if we treat it as batch (keep relative dirs) or single image.
			if *inDir != "" && strings.HasPrefix(in, *inDir) {
				outBase = buildOutBaseForBatch(in, *inDir, *outDir)
			} else {
				outBase = buildOutBaseForSingle(in, *outDir)
			}

			t0 := time.Now()
			rp, sp, err := processOne(in, outBase, params)
			elapsed := time.Since(t0)

			if *verbose {
				if err == nil {
					log.Printf("[worker %d] OK: %s (%.2fs)", id, in, elapsed.Seconds())
				} else {
					log.Printf("[worker %d] ERR: %s (%v)", id, in, err)
				}
			}
			results <- result{InPath: in, ReflectOut: rp, ShadingOut: sp, Err: err}
		}
	}

	// start workers
	wg.Add(*workers)
	for i := 0; i < *workers; i++ {
		go workerFn(i + 1) // launch each worker goroutine
	}

	// feed jobs to workers
	for _, p := range toProcess {
		ext := strings.ToLower(filepath.Ext(p))
		if !extAllow[ext] {
			if *verbose {
				log.Printf("skip (ext not allowed): %s", p)
			}
			continue
		}
		jobs <- job{Path: p}
	}
	close(jobs) // no more jobs

	// wait & collect results
	go func() {
		wg.Wait()
		close(results)
	}()

	var nOK, nErr int
	for r := range results {
		if r.Err != nil {
			nErr++
			continue
		}
		nOK++
	}

	totalElapsed := time.Since(startAll)
	log.Printf("Done. processed=%d ok=%d err=%d time=%.2fs out=%s",
		len(toProcess), nOK, nErr, totalElapsed.Seconds(), *outDir)

	if nErr > 0 {
		os.Exit(1) // return non-zero exit code if there were errors
	}
}
