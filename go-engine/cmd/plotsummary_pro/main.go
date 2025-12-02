package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"image/color"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"

	"gonum.org/v1/gonum/stat/distuv"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
)

// one record from summary_*.csv
type rec struct {
	Monkey  string
	FOVName string
	FOVNum  int
	Channel string
	BestR   float64
}

// main parses command-line flags, loads the summary CSVs for each monkey, and generates three types of plots:(1) bar plots per monkey, (2) reflect vs shading scatter plot,
// and (3) histogram of (reflect - shading) with paired t-test p-values.
func main() {
	mkbPath := flag.String("mkb", "summary_MkB_best.csv", "summary CSV for monkey MkB")
	mkcPath := flag.String("mkc", "summary_MkC_best.csv", "summary CSV for monkey MkC")
	outPrefix := flag.String("out_prefix", "fig_", "prefix for output PNG files")
	flag.Parse()

	var all []rec

	if *mkbPath != "" {
		rs := loadSummary(*mkbPath, "MkB")
		all = append(all, rs...)
	}
	if *mkcPath != "" {
		rs := loadSummary(*mkcPath, "MkC")
		all = append(all, rs...)
	}

	if len(all) == 0 {
		log.Fatal("no records loaded – check -mkb / -mkc paths")
	}

	// split by monkey
	mkb := filterMonkey(all, "MkB")
	mkc := filterMonkey(all, "MkC")

	// 1) per-monkey bar plots
	if len(mkb) > 0 {
		if err := saveBarPlot(mkb, filepath.Base(*mkbPath), *outPrefix+"MkB_bars.png",
			"MkB: Reflect vs Shading (best r per FOV)"); err != nil {
			log.Fatal(err)
		}
	}
	if len(mkc) > 0 {
		if err := saveBarPlot(mkc, filepath.Base(*mkcPath), *outPrefix+"MkC_bars.png",
			"MkC: Reflect vs Shading (best r per FOV)"); err != nil {
			log.Fatal(err)
		}
	}

	// 2) combined scatter: reflect r vs shading r (all FOVs, all monkeys)
	if err := saveScatter(all, *outPrefix+"reflect_vs_shading_scatter.png"); err != nil {
		log.Fatal(err)
	}

	// 3) histogram of (reflect - shading) diff, with p-values from paired t-test
	if err := saveDiffHist(all, *outPrefix+"diff_hist.png"); err != nil {
		log.Fatal(err)
	}

	log.Printf("plots saved with prefix %s", *outPrefix)
}

// =======helpers ===== by YZ

// loadSummary reads one summary CSV (for a single monkey) and converts each row
// into a rec struct with monkey name, FOV name/number, channel type, and best r.
func loadSummary(path, monkey string) []rec {
	f, err := os.Open(path)
	if err != nil {
		log.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()

	r := csv.NewReader(f)
	rows, err := r.ReadAll()
	if err != nil {
		log.Fatalf("read %s: %v", path, err)
	}
	if len(rows) <= 1 {
		return nil
	}

	var out []rec
	for i, row := range rows {
		if i == 0 {
			// header: fov,channel,best_lambda,best_r,kfolds,grid_size
			continue
		}
		if len(row) < 4 {
			continue
		}
		fovName := row[0]
		channel := row[1]
		rStr := row[3]

		val, err := strconv.ParseFloat(rStr, 64)
		if err != nil {
			log.Printf("skip row %d in %s: bad r=%q (%v)", i, path, rStr, err)
			continue
		}
		out = append(out, rec{
			Monkey:  monkey,
			FOVName: fovName,
			FOVNum:  extractFOVNumber(fovName),
			Channel: channel,
			BestR:   val,
		})
	}
	return out
}

// extractFOVNumber extracts the numeric FOV index from a string like "MkB_FOV3".
// If parsing fails, it returns 0.
func extractFOVNumber(name string) int {
	re := regexp.MustCompile(`FOV(\d+)`)
	m := re.FindStringSubmatch(name)
	if len(m) == 2 {
		n, err := strconv.Atoi(m[1])
		if err == nil {
			return n
		}
	}
	return 0
}

// filterMonkey returns a new slice containing only the records
// that match the given monkey label (e.g., "MkB" or "MkC").
func filterMonkey(all []rec, monkey string) []rec {
	var out []rec
	for _, r := range all {
		if r.Monkey == monkey {
			out = append(out, r)
		}
	}
	return out
}

// ===== 1) per-monkey bar plot ===== by YZ

// saveBarPlot builds a grouped bar chart (Reflect vs Shading) for each FOV
// for a single monkey. It computes min/max r for setting the y-axis
// and saves the plot as a PNG to outPath.
func saveBarPlot(rs []rec, name, outPath, title string) error {
	type pair struct {
		FOVNum int
		Label  string
		RRef   float64
		RSha   float64
		HasRef bool
		HasSha bool
	}
	m := map[int]*pair{}
	for _, r := range rs {
		p, ok := m[r.FOVNum]
		if !ok {
			label := fmt.Sprintf("FOV%d", r.FOVNum)
			p = &pair{FOVNum: r.FOVNum, Label: label}
			m[r.FOVNum] = p
		}
		switch r.Channel {
		case "reflect":
			p.RRef = r.BestR
			p.HasRef = true
		case "shading":
			p.RSha = r.BestR
			p.HasSha = true
		}
	}

	var ps []*pair
	for _, v := range m {
		ps = append(ps, v)
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].FOVNum < ps[j].FOVNum })

	labels := make([]string, len(ps))
	valRef := make(plotter.Values, len(ps))
	valSha := make(plotter.Values, len(ps))

	minR := 1e9
	maxR := -1e9

	for i, p := range ps {
		labels[i] = p.Label
		if p.HasRef {
			valRef[i] = p.RRef
			if p.RRef < minR {
				minR = p.RRef
			}
			if p.RRef > maxR {
				maxR = p.RRef
			}
		}
		if p.HasSha {
			valSha[i] = p.RSha
			if p.RSha < minR {
				minR = p.RSha
			}
			if p.RSha > maxR {
				maxR = p.RSha
			}
		}
	}

	if minR == 1e9 {
		minR = -0.1
		maxR = 0.1
	} else if minR == maxR {
		minR -= 0.05
		maxR += 0.05
	} else {
		margin := 0.05 * (maxR - minR)
		minR -= margin
		maxR += margin
	}

	p := plot.New()
	p.Title.Text = title
	p.Y.Label.Text = "Pearson r"
	p.Y.Min = minR
	p.Y.Max = maxR

	w := vg.Points(12)

	bRef, err := plotter.NewBarChart(valRef, w)
	if err != nil {
		return err
	}
	bRef.LineStyle.Width = 0
	bRef.Color = color.RGBA{R: 230, G: 99, B: 99, A: 255}
	bRef.Offset = -w / 2

	bSha, err := plotter.NewBarChart(valSha, w)
	if err != nil {
		return err
	}
	bSha.LineStyle.Width = 0
	bSha.Color = color.RGBA{R: 99, G: 130, B: 230, A: 255}
	bSha.Offset = w / 2

	p.Add(bRef, bSha)
	p.Legend.Add("Reflect", bRef)
	p.Legend.Add("Shading", bSha)
	p.Legend.Top = true

	p.NominalX(labels...)

	if err := p.Save(10*vg.Inch, 5*vg.Inch, outPath); err != nil {
		return err
	}
	log.Printf("saved bar plot → %s", outPath)
	return nil
}

// ===== 2) scatter: reflect r vs shading r ===== by YZ

// saveScatter creates a scatter plot of shading r (x-axis) vs reflect r (y-axis),
// with separate point colors for each monkey. Each point represents one FOV.
func saveScatter(all []rec, outPath string) error {
	type pair struct {
		Monkey string
		FOVNum int
		RRef   float64
		RSha   float64
		HasRef bool
		HasSha bool
	}
	key := func(m string, n int) string { return fmt.Sprintf("%s_%d", m, n) }

	m := map[string]*pair{}
	for _, r := range all {
		k := key(r.Monkey, r.FOVNum)
		p, ok := m[k]
		if !ok {
			p = &pair{Monkey: r.Monkey, FOVNum: r.FOVNum}
			m[k] = p
		}
		if r.Channel == "reflect" {
			p.RRef = r.BestR
			p.HasRef = true
		} else if r.Channel == "shading" {
			p.RSha = r.BestR
			p.HasSha = true
		}
	}

	var ptsMkB, ptsMkC plotter.XYs
	for _, p := range m {
		if !p.HasRef || !p.HasSha {
			continue
		}
		pt := plotter.XY{X: p.RSha, Y: p.RRef}
		if p.Monkey == "MkB" {
			ptsMkB = append(ptsMkB, pt)
		} else if p.Monkey == "MkC" {
			ptsMkC = append(ptsMkC, pt)
		}
	}

	p := plot.New()
	p.Title.Text = "Reflect vs Shading prediction (per FOV)"
	p.X.Label.Text = "Shading r"
	p.Y.Label.Text = "Reflect r"

	sB, err := plotter.NewScatter(ptsMkB)
	if err != nil {
		return err
	}
	sB.GlyphStyle.Radius = vg.Points(3)
	sB.GlyphStyle.Color = color.RGBA{R: 230, G: 99, B: 99, A: 255}

	sC, err := plotter.NewScatter(ptsMkC)
	if err != nil {
		return err
	}
	sC.GlyphStyle.Radius = vg.Points(3)
	sC.GlyphStyle.Color = color.RGBA{R: 99, G: 130, B: 230, A: 255}

	p.Add(sB, sC)
	p.Legend.Add("MkB", sB)
	p.Legend.Add("MkC", sC)
	p.Legend.Top = true

	if err := p.Save(6*vg.Inch, 6*vg.Inch, outPath); err != nil {
		return err
	}
	log.Printf("saved scatter → %s", outPath)
	return nil
}

// ===== 3) histogram of (reflect - shading), with p-values ===== by YZ

// saveDiffHist builds histograms of (reflect - shading) for each monkey,
// performs paired t-tests (reflect vs shading) per monkey and overall,
// and writes the mean and p-values into the legend and logs.
func saveDiffHist(all []rec, outPath string) error {
	// First build (Monkey, FOV) → reflect / shading pairs
	type pair struct {
		Monkey string
		FOVNum int
		RRef   float64
		RSha   float64
		HasRef bool
		HasSha bool
	}
	key := func(m string, n int) string { return fmt.Sprintf("%s_%d", m, n) }

	m := map[string]*pair{}
	for _, r := range all {
		k := key(r.Monkey, r.FOVNum)
		p, ok := m[k]
		if !ok {
			p = &pair{Monkey: r.Monkey, FOVNum: r.FOVNum}
			m[k] = p
		}
		if r.Channel == "reflect" {
			p.RRef = r.BestR
			p.HasRef = true
		} else if r.Channel == "shading" {
			p.RSha = r.BestR
			p.HasSha = true
		}
	}

	var diffB, diffC []float64
	var refB, shaB []float64
	var refC, shaC []float64

	for _, p := range m {
		if !p.HasRef || !p.HasSha {
			continue
		}
		d := p.RRef - p.RSha
		if p.Monkey == "MkB" {
			diffB = append(diffB, d)
			refB = append(refB, p.RRef)
			shaB = append(shaB, p.RSha)
		} else if p.Monkey == "MkC" {
			diffC = append(diffC, d)
			refC = append(refC, p.RRef)
			shaC = append(shaC, p.RSha)
		}
	}

	// Combine for overall statistics
	diffAll := append(append([]float64{}, diffB...), diffC...)
	refAll := append(append([]float64{}, refB...), refC...)
	shaAll := append(append([]float64{}, shaB...), shaC...)

	// Compute paired t-tests
	meanB, pB := pairedT(refB, shaB)
	meanC, pC := pairedT(refC, shaC)
	meanAll, pAll := pairedT(refAll, shaAll)

	// Build histograms
	p := plot.New()
	p.BackgroundColor = color.White
	p.Title.Text = "Distribution of (reflect - shading) across FOVs"
	p.X.Label.Text = "reflect - shading (r)"
	p.Y.Label.Text = "density"

	p.BackgroundColor = color.White

	// Convert diffB / diffC into plotter.Values
	valB := make(plotter.Values, len(diffB))
	for i, v := range diffB {
		valB[i] = v
	}
	valC := make(plotter.Values, len(diffC))
	for i, v := range diffC {
		valC[i] = v
	}

	// MkB: orange
	hB, err := plotter.NewHist(valB, 6)
	if err != nil {
		return err
	}
	hB.LineStyle.Width = 0
	hB.FillColor = color.NRGBA{R: 255, G: 165, B: 0, A: 150} // orange
	hB.Normalize(1)

	// MkC: blue
	hC, err := plotter.NewHist(valC, 6)
	if err != nil {
		return err
	}
	hC.LineStyle.Width = 0
	hC.FillColor = color.NRGBA{R: 0, G: 90, B: 200, A: 150} // blue
	hC.Normalize(1)

	p.Add(hB, hC)

	// Legend shows mean difference and p-values (from paired t-test)
	p.Legend.Add(
		fmt.Sprintf("MkB (n=%d, mean=%.4f, p=%.3f)", len(diffB), meanB, pB),
		hB,
	)
	p.Legend.Add(
		fmt.Sprintf("MkC (n=%d, mean=%.4f, p=%.3f)", len(diffC), meanC, pC),
		hC,
	)
	p.Legend.Top = true

	// Log overall statistics
	log.Printf("Combined diff: n=%d, mean=%.4f, p=%.3f (paired t-test)", len(diffAll), meanAll, pAll)

	if err := p.Save(8*vg.Inch, 5*vg.Inch, outPath); err != nil {
		return err
	}
	log.Printf("saved diff histogram → %s", outPath)
	return nil
}

// ===== paired t-test (for annotation) =====by YZ

// pairedT performs a paired t-test between two slices (ref and sha).
// It returns the mean difference (ref - sha) and the two-sided p-value
// using a Student's t-distribution approximation.
func pairedT(ref, sha []float64) (meanDiff, p float64) {
	n := len(ref)
	if n == 0 || n != len(sha) {
		return math.NaN(), math.NaN()
	}
	diffs := make([]float64, n)
	var sum float64
	for i := 0; i < n; i++ {
		d := ref[i] - sha[i]
		diffs[i] = d
		sum += d
	}
	mean := sum / float64(n)

	// sample variance
	var sq float64
	for _, d := range diffs {
		sq += (d - mean) * (d - mean)
	}
	if n < 2 {
		return mean, math.NaN()
	}
	variance := sq / float64(n-1)
	std := math.Sqrt(variance)

	if std == 0 {
		return mean, 1.0
	}

	t := mean / (std / math.Sqrt(float64(n)))
	df := float64(n - 1)

	dist := distuv.StudentsT{
		Mu:    0,
		Sigma: 1,
		Nu:    df,
	}

	// two-sided p-value
	cdf := dist.CDF(math.Abs(t))
	pv := 2 * (1 - cdf)
	if pv < 0 {
		pv = 0
	}
	if pv > 1 {
		pv = 1
	}
	return mean, pv
}

// mean computes the average value of a slice of float64.
// It returns NaN for an empty slice.
func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	var s float64
	for _, v := range xs {
		s += v
	}
	return s / float64(len(xs))
}
