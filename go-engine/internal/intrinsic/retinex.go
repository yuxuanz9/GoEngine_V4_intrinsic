package intrinsic

import (
	"image"
	"image/color"
	"math"

	"github.com/canokii/v4-intrinsic/go-engine/internal/imutil"
	"github.com/disintegration/imaging"
)

// MSRParams holds the parameters for the Multi-Scale Retinex algorithm.
//
//	Sigmas  : Gaussian blur radii (one scale per value).
//	Weights : weight for each scale (same length as Sigmas, usually sum ≈ 1).
//	Eps     : small constant to avoid log(0) in the Retinex formula.
type MSRParams struct {
	Sigmas  []float64 // e.g., []float64{15, 80, 250}
	Weights []float64 // same len as Sigmas; sum≈1
	Eps     float64   // e.g., 1e-4
}

// MSR performs Multi-Scale Retinex on the input image.
//
// It computes a log-ratio between the original image and several blurred
// versions at different scales, then combines them with given weights.
// The result is split into:
//   - reflectance: high-frequency, detail / texture component.
//   - shading    : low-frequency, smooth illumination component.
//
// Returns:
//
//	reflect : image.Image with enhanced reflectance (normalized to [0,1]).
//	shading : image.Image approximating smooth shading / illumination.
func MSR(src image.Image, p MSRParams) (image.Image, image.Image) {
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()

	// Convert source to float [0..1] (imaging.Clone keeps format, we normalize manually).
	srcRGBA := imaging.Clone(src)

	// Prepare per-channel accumulators for the Retinex response.
	Rr := make([][]float64, h)
	Rg := make([][]float64, h)
	Rb := make([][]float64, h)
	for y := 0; y < h; y++ {
		Rr[y] = make([]float64, w)
		Rg[y] = make([]float64, w)
		Rb[y] = make([]float64, w)
	}

	// For shading, keep the blur at the largest scale as a smooth base.
	var shadingBase image.Image
	if len(p.Sigmas) > 0 {
		maxSigma := p.Sigmas[len(p.Sigmas)-1]
		shadingBase = imaging.Blur(srcRGBA, maxSigma)
	} else {
		// Fallback if no sigmas given: use a large blur.
		shadingBase = imaging.Blur(srcRGBA, 120)
	}

	// Multi-Scale Retinex accumulation over all Gaussian scales.
	for k, sigma := range p.Sigmas {
		weight := p.Weights[k]
		blur := imaging.Blur(srcRGBA, sigma)

		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r0, g0, b0, _ := srcRGBA.At(x, y).RGBA()
				br, bg, bb, _ := blur.At(x, y).RGBA()

				// Convert 16-bit channels to [0..1].
				r := float64(r0) / 65535.0
				g := float64(g0) / 65535.0
				b := float64(b0) / 65535.0
				rb := float64(br) / 65535.0
				gb := float64(bg) / 65535.0
				bb2 := float64(bb) / 65535.0

				// Weighted log-ratio: log(I + eps) - log(blur + eps).
				Rr[y][x] += weight * (math.Log(r+p.Eps) - math.Log(rb+p.Eps))
				Rg[y][x] += weight * (math.Log(g+p.Eps) - math.Log(gb+p.Eps))
				Rb[y][x] += weight * (math.Log(b+p.Eps) - math.Log(bb2+p.Eps))
			}
		}
	}

	// Min-max normalize reflectance to [0..1] per channel.
	minMaxNorm := func(M [][]float64) ([][]float64, float64, float64) {
		minv, maxv := math.Inf(1), math.Inf(-1)
		h := len(M)
		w := len(M[0])
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := M[y][x]
				if v < minv {
					minv = v
				}
				if v > maxv {
					maxv = v
				}
			}
		}
		if maxv-minv < 1e-9 {
			maxv = minv + 1e-9
		}
		out := make([][]float64, h)
		for y := 0; y < h; y++ {
			out[y] = make([]float64, w)
			for x := 0; x < w; x++ {
				out[y][x] = (M[y][x] - minv) / (maxv - minv)
			}
		}
		return out, minv, maxv
	}

	RrN, _, _ := minMaxNorm(Rr)
	RgN, _, _ := minMaxNorm(Rg)
	RbN, _, _ := minMaxNorm(Rb)

	// Compose reflectance image from normalized Retinex channels.
	reflect := imaging.New(w, h, color.NRGBA{0, 0, 0, 255})
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			reflect.Set(x, y, imutil.FloatToRGBA(RrN[y][x], RgN[y][x], RbN[y][x]))
		}
	}

	// Shading is approximated by the largest-scale blur of the original image.
	// Here we leave it as-is; any further normalization or tone mapping can be
	// done with enhanceDynamic below.
	shade := imaging.Clone(shadingBase)
	shade = imaging.AdjustFunc(shade, func(c color.NRGBA) color.NRGBA {
		// No change in AdjustFunc; placeholder to keep API shape consistent.
		return c
	})
	return reflect, shade
}

// enhanceDynamic applies log compression and gamma correction to an image.
//
// It works per channel as:
//  1. Convert channel to [0,1] from 16-bit RGBA.
//  2. Apply log compression with base logBase to reduce dynamic range.
//  3. Apply gamma correction with exponent 1/gamma.
//
// Finally, it converts back to 8-bit RGBA.
//
// This is mainly used to make reflectance and shading images look better
// for visualization (avoid over-exposed or under-exposed regions).
func enhanceDynamic(img image.Image, logBase float64, gamma float64) image.Image {
	b := img.Bounds()
	out := imaging.New(b.Dx(), b.Dy(), color.NRGBA{0, 0, 0, 255})

	// Simple pipeline for each channel:
	// [0..1] → log compression → gamma correction.
	lb := math.Max(1.000001, logBase)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r16, g16, b16, _ := img.At(x, y).RGBA()
			r := float64(r16) / 65535.0
			g := float64(g16) / 65535.0
			bl := float64(b16) / 65535.0

			// Log compression to push high values down and lift low values.
			r = math.Log(1+r*(lb-1.0)) / math.Log(lb)
			g = math.Log(1+g*(lb-1.0)) / math.Log(lb)
			bl = math.Log(1+bl*(lb-1.0)) / math.Log(lb)

			// Gamma correction to adjust contrast perception.
			r = math.Pow(r, 1.0/math.Max(1e-6, gamma))
			g = math.Pow(g, 1.0/math.Max(1e-6, gamma))
			bl = math.Pow(bl, 1.0/math.Max(1e-6, gamma))

			out.Set(x, y, imutil.FloatToRGBA(r, g, bl))
		}
	}
	return out
}

// EnhanceReflectShading is a public helper to post-process reflectance and shading.
//
// It applies different tone-mapping parameters for each component:
//   - reflect: higher logBase, slightly lower gamma → sharper, more contrast.
//   - shading: lower logBase, slightly higher gamma → softer, smoother look.
//
// This makes the output images more suitable for saving and visualization.
func EnhanceReflectShading(reflect, shading image.Image) (image.Image, image.Image) {
	// Empirical values: reflectance is "harder", shading is "softer".
	ref := enhanceDynamic(reflect, 10.0, 0.9)
	sh := enhanceDynamic(shading, 5.0, 1.2)
	return ref, sh
}
