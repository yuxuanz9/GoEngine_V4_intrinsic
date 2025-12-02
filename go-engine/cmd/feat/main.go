package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/canokii/v4-intrinsic/go-engine/internal/imutil"
	"github.com/canokii/v4-intrinsic/go-engine/internal/intrinsic"
)

// allowed image extensions
var allowExt = map[string]bool{".png": true, ".jpg": true, ".jpeg": true}

func main() {
	// path to a single image (reflect or shading image)
	inPath := flag.String("in", "", "single image path (reflect or shading)")
	// directory for batch processing (recursively)
	inDir := flag.String("indir", "", "process all images in a directory (recursive)")
	// output CSV path (append if the file already exists)
	outCSV := flag.String("out", "features.csv", "output CSV (append if exists)")
	// optional suffix filter, e.g. "_reflect.png" or "_shading.png"
	suffix := flag.String("suffix", "", "optional: only process files ending with this suffix, e.g. _reflect.png or _shading.png")
	flag.Parse()

	// --------- collect input files ---------by YZ
	var files []string
	// single image
	if *inPath != "" {
		files = append(files, *inPath)
	}
	// images from directory (recursive)
	if *inDir != "" {
		err := filepath.WalkDir(*inDir, func(p string, d os.DirEntry, err error) error {
			if err != nil {
				return err // stop on error
			}
			if d.IsDir() {
				return nil // skip directories
			}
			ext := strings.ToLower(filepath.Ext(p))
			if !allowExt[ext] {
				return nil // skip unsupported extensions
			}
			// if suffix is set, only keep files ending with that suffix
			if *suffix != "" && !strings.HasSuffix(p, *suffix) {
				return nil
			}
			files = append(files, p)
			return nil
		})
		if err != nil {
			log.Fatalf("scan dir: %v", err)
		}
	}

	if len(files) == 0 {
		log.Fatal("no input found. Use -in path/to/image.png or -indir path/to/dir")
	}

	// --------- open CSV for append ---------by YZ
	// open file in create/read/write/append mode
	f, err := os.OpenFile(*outCSV, os.O_CREATE|os.O_RDWR|os.O_APPEND, 0o644)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()

	// write header if this is a new file (size == 0)
	fi, _ := f.Stat()
	if fi.Size() == 0 {
		var header []string
		header = append(header, "image")
		header = append(header, "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "grad_sum", "grad_mean")
		for i := 0; i < 256; i++ {
			header = append(header, fmt.Sprintf("lbp_%03d", i)) // LBP histogram bins
		}
		if err := w.Write(header); err != nil {
			log.Fatal(err)
		}
	}

	// --------- loop over images ---------by YZ
	for i, p := range files {
		// load image from disk
		img, err := imutil.LoadImage(p)
		if err != nil {
			log.Printf("skip %s (load err: %v)", p, err)
			continue
		}
		// extract basic features from image
		feat := intrinsic.ExtractBasicFeatures(img)

		// build one CSV row for this image
		var row []string
		row = append(row, filepath.Base(p)) // image file name only
		row = append(row,
			fmt.Sprintf("%.6f", feat.Mean[0]),
			fmt.Sprintf("%.6f", feat.Mean[1]),
			fmt.Sprintf("%.6f", feat.Mean[2]),
			fmt.Sprintf("%.6f", feat.Std[0]),
			fmt.Sprintf("%.6f", feat.Std[1]),
			fmt.Sprintf("%.6f", feat.Std[2]),
			fmt.Sprintf("%.6f", feat.GradSum),
			fmt.Sprintf("%.6f", feat.GradMean),
		)
		// LBP histogram values (256 bins)
		for j := 0; j < 256; j++ {
			row = append(row, fmt.Sprintf("%.6f", feat.LBP[j]))
		}
		// write row to CSV
		if err := w.Write(row); err != nil {
			log.Printf("write row err (%s): %v", p, err)
		}
		// flush every 50 images for safety
		if (i+1)%50 == 0 {
			w.Flush()
			log.Printf("processed %d/%d ...", i+1, len(files))
		}
	}
	w.Flush()
	log.Printf("done. wrote %s (rows: %d)", *outCSV, len(files))
}
