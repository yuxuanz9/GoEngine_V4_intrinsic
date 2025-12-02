package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
)

// main reads a feature CSV, z-scores all numeric feature columns (except the first ID column),
// and writes a new CSV with standardized features.
//
// Assumptions:
//   - The first column is an image or sample ID (string, not standardized).
//   - All remaining columns are numeric features (float-like strings).
//   - We use population mean and population std (divide by n, not n-1).
//
// Output:
//   - Same header and same number of rows.
//   - Column 0 is copied unchanged.
//   - Columns 1..m-1 are replaced by z-scores: (x - mean) / std.
func main() {
	in := flag.String("in", "", "input features CSV (first col = image id)")
	out := flag.String("out", "", "output z-scored CSV")
	flag.Parse()
	if *in == "" || *out == "" {
		log.Fatal("usage: zscorefeats -in feats.csv -out feats_z.csv")
	}

	// Open input CSV file for reading
	f, err := os.Open(*in)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	// Read all rows into memory (header + data)
	r := csv.NewReader(f)
	rows, err := r.ReadAll()
	if err != nil {
		log.Fatal(err)
	}
	if len(rows) == 0 {
		log.Fatal("empty CSV")
	}

	// header: first row contains column names
	header := rows[0]
	// data: remaining rows contain feature values
	data := rows[1:]
	n := len(data)
	if n == 0 {
		log.Fatal("no data rows")
	}
	m := len(header)

	// mean[j] and std[j] are for column j.
	// We only use columns 1..m-1 as features, but keep arrays size m for simplicity.
	mean := make([]float64, m)
	std := make([]float64, m)

	// ---------- pass 1: compute mean for each feature column [1..m-1] ----------
	for _, row := range data {
		for j := 1; j < m; j++ {
			var v float64
			// Parse each feature as float; errors are ignored and default to 0.
			fmt.Sscanf(row[j], "%f", &v)
			mean[j] += v
		}
	}
	for j := 1; j < m; j++ {
		mean[j] /= float64(n)
	}

	// ---------- pass 2: compute std (population) for each feature column ----------
	for _, row := range data {
		for j := 1; j < m; j++ {
			var v float64
			fmt.Sscanf(row[j], "%f", &v)
			d := v - mean[j]
			std[j] += d * d
		}
	}
	for j := 1; j < m; j++ {
		// std[j] = sqrt( sum (x - mean)^2 / n )
		std[j] = math.Sqrt(std[j] / float64(n))
		if std[j] == 0 {
			// Avoid division by zero later; if all values are identical,
			// we treat std as 1 so the z-score will be 0.
			std[j] = 1
		} // avoid div0
	}

	// ---------- write output CSV with z-scored features ----------
	g, err := os.Create(*out)
	if err != nil {
		log.Fatal(err)
	}
	defer g.Close()
	w := csv.NewWriter(g)
	defer w.Flush()

	// Write header unchanged
	if err := w.Write(header); err != nil {
		log.Fatal(err)
	}

	// For each data row, copy ID and z-score all feature columns
	for _, row := range data {
		outRow := make([]string, m)
		outRow[0] = row[0] // image id (copied as-is)
		for j := 1; j < m; j++ {
			var v float64
			fmt.Sscanf(row[j], "%f", &v)
			z := (v - mean[j]) / std[j]
			outRow[j] = fmt.Sprintf("%.6f", z)
		}
		if err := w.Write(outRow); err != nil {
			log.Fatal(err)
		}
	}
	log.Printf("wrote z-scored features → %s", *out)
}
