package imutil

import (
	"image"
	"math"
)

// ToGrayFloat converts an image to a 2D slice of grayscale float values in [0,1].
// Each pixel is converted using an approximate sRGB luminance formula:
//
//	gray = 0.299 * R + 0.587 * G + 0.114 * B
//
// The output is indexed as G[y][x].
func ToGrayFloat(img image.Image) [][]float64 {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	G := make([][]float64, h)
	for y := 0; y < h; y++ {
		G[y] = make([]float64, w)
		for x := 0; x < w; x++ {
			// RGBA() returns 16-bit values in [0, 65535] for each channel.
			r16, g16, b16, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			// Normalize 16-bit values to [0,1] as float64.
			r := float64(r16) / 65535.0
			g := float64(g16) / 65535.0
			bl := float64(b16) / 65535.0
			// Simple weighted sum (approximate sRGB luminance).
			G[y][x] = 0.299*r + 0.587*g + 0.114*bl
		}
	}
	return G
}

// MeanStdRGB computes the mean and standard deviation of each RGB channel
// over all pixels in the image.
//
// The image is treated as RGB in linear [0,1] space, where each channel
// is taken from the 16-bit RGBA() values and divided by 65535.
//
// Returns:
//
//	mean[0], std[0] = statistics of the red channel
//	mean[1], std[1] = statistics of the green channel
//	mean[2], std[2] = statistics of the blue channel
func MeanStdRGB(img image.Image) (mean [3]float64, std [3]float64) {
	b := img.Bounds()
	n := float64(b.Dx() * b.Dy())

	// s  accumulates the sum of each channel.
	// s2 accumulates the sum of squares of each channel.
	var s [3]float64
	var s2 [3]float64

	// Loop over all pixels in the image.
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			// Get 16-bit RGBA values.
			r16, g16, b16, _ := img.At(x, y).RGBA()
			// Normalize to [0,1].
			r := float64(r16) / 65535.0
			g := float64(g16) / 65535.0
			bl := float64(b16) / 65535.0

			vals := [3]float64{r, g, bl}
			for c := 0; c < 3; c++ {
				s[c] += vals[c]
				s2[c] += vals[c] * vals[c]
			}
		}
	}

	// Compute mean and standard deviation for each channel.
	for c := 0; c < 3; c++ {
		mean[c] = s[c] / n
		variance := s2[c]/n - mean[c]*mean[c]
		// Guard against small negative values from floating-point error.
		if variance < 0 {
			variance = 0
		}
		std[c] = math.Sqrt(variance)
	}
	return
}
