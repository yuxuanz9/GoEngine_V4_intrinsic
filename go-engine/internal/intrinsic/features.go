package intrinsic

import (
	"image"

	"github.com/canokii/v4-intrinsic/go-engine/internal/imutil"
)

// sobelX is the 3×3 Sobel kernel for horizontal gradient (∂/∂x).
var sobelX = [][]float64{
	{-1, 0, 1},
	{-2, 0, 2},
	{-1, 0, 1},
}

// sobelY is the 3×3 Sobel kernel for vertical gradient (∂/∂y).
var sobelY = [][]float64{
	{-1, -2, -1},
	{0, 0, 0},
	{1, 2, 1},
}

// conv3 applies a 3×3 convolution kernel K to a grayscale image G.
// G is a 2D slice indexed as G[y][x].
// K must be a 3×3 matrix (kernel[ky][kx] with ky,kx in {0,1,2}).
// At the image borders, this function skips pixels that fall outside
// the valid range (simple zero-padding behavior).
// Returns a new 2D slice with the same size as G.
func conv3(G [][]float64, K [][]float64) [][]float64 {
	h := len(G)
	w := len(G[0])
	out := make([][]float64, h)
	for y := 0; y < h; y++ {
		out[y] = make([]float64, w)
		for x := 0; x < w; x++ {
			var acc float64
			for ky := -1; ky <= 1; ky++ {
				yy := y + ky
				if yy < 0 || yy >= h {
					continue
				}
				for kx := -1; kx <= 1; kx++ {
					xx := x + kx
					if xx < 0 || xx >= w {
						continue
					}
					acc += G[yy][xx] * K[ky+1][kx+1]
				}
			}
			out[y][x] = acc
		}
	}
	return out
}

// GradEnergy computes gradient energy of a grayscale image using Sobel filters.
//
// Input:
//
//	imgGray: 2D slice of grayscale values in [0,1], indexed as imgGray[y][x].
//
// Steps:
//  1. Apply Sobel X and Sobel Y kernels to get gx and gy.
//  2. For each pixel, compute energy e = gx^2 + gy^2.
//  3. Sum all energies to get sumEnergy.
//  4. Divide by number of pixels to get meanEnergy.
//
// Returns:
//
//	sumEnergy : total gradient energy over the whole image.
//	meanEnergy: average gradient energy per pixel.
func GradEnergy(imgGray [][]float64) (sumEnergy, meanEnergy float64) {
	gx := conv3(imgGray, sobelX)
	gy := conv3(imgGray, sobelY)
	h := len(imgGray)
	w := len(imgGray[0])
	n := float64(w * h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			e := gx[y][x]*gx[y][x] + gy[y][x]*gy[y][x]
			sumEnergy += e
		}
	}
	meanEnergy = sumEnergy / n
	return
}

// LBP256 computes an 8-neighborhood Local Binary Pattern (LBP) histogram
// with 256 bins for a grayscale image.
//
// For each pixel (excluding the border), it:
//   - Uses the center pixel value c = imgGray[y][x].
//   - Looks at its 8 neighbors in a fixed order (starting top-left, clockwise).
//   - For each neighbor, sets one bit in "code" to 1 if neighbor >= c, else 0.
//   - The resulting 8-bit code is in [0,255] and used as a histogram index.
//
// The histogram is then normalized so that the sum of all 256 bins is 1.
//
// Input:
//
//	imgGray: 2D slice of grayscale values, imgGray[y][x].
//
// Returns:
//
//	hist: [256]float64 normalized histogram of LBP codes.
func LBP256(imgGray [][]float64) [256]float64 {
	h := len(imgGray)
	w := len(imgGray[0])
	var hist [256]float64
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			c := imgGray[y][x]
			var code int
			if imgGray[y-1][x-1] >= c {
				code |= 1 << 7
			}
			if imgGray[y-1][x] >= c {
				code |= 1 << 6
			}
			if imgGray[y-1][x+1] >= c {
				code |= 1 << 5
			}
			if imgGray[y][x+1] >= c {
				code |= 1 << 4
			}
			if imgGray[y+1][x+1] >= c {
				code |= 1 << 3
			}
			if imgGray[y+1][x] >= c {
				code |= 1 << 2
			}
			if imgGray[y+1][x-1] >= c {
				code |= 1 << 1
			}
			if imgGray[y][x-1] >= c {
				code |= 1 << 0
			}
			hist[code]++
		}
	}
	// Normalize histogram so that sum(hist) == 1 (if there are any samples).
	total := 0.0
	for i := 0; i < 256; i++ {
		total += hist[i]
	}
	if total > 0 {
		for i := 0; i < 256; i++ {
			hist[i] /= total
		}
	}
	return hist
}

// BasicFeat is a container for simple, global image features.
//
// Fields:
//
//	Mean     : RGB channel means (0: R, 1: G, 2: B).
//	Std      : RGB channel standard deviations.
//	GradSum  : total gradient energy from GradEnergy.
//	GradMean : mean gradient energy per pixel from GradEnergy.
//	LBP      : 256-bin LBP histogram from LBP256.
type BasicFeat struct {
	Mean     [3]float64
	Std      [3]float64
	GradSum  float64
	GradMean float64
	LBP      [256]float64
}

// ExtractBasicFeatures computes a set of basic features from one image.
//
// Steps:
//  1. Compute RGB mean and std over all pixels (MeanStdRGB).
//  2. Convert image to grayscale float matrix (ToGrayFloat).
//  3. Compute gradient energy (sum and mean) in the grayscale image.
//  4. Compute 256-bin LBP histogram in the grayscale image.
//
// Input:
//
//	img: image.Image to analyze.
//
// Returns:
//
//	BasicFeat struct containing all the above measurements.
func ExtractBasicFeatures(img image.Image) BasicFeat {
	mean, std := imutil.MeanStdRGB(img)
	G := imutil.ToGrayFloat(img)
	gs, gm := GradEnergy(G)
	lbp := LBP256(G)
	return BasicFeat{Mean: mean, Std: std, GradSum: gs, GradMean: gm, LBP: lbp}
}
