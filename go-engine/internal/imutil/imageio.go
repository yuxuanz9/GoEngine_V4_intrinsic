package imutil

import (
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"strings"
)

// LoadImage opens an image file from disk and decodes it into an image.Image.
// It supports PNG and JPEG based on the file extension.
// If the extension is unknown, it tries PNG first, then JPEG.
//
// Arguments:
//
//	path: file system path to the image file.
//
// Returns:
//
//	image.Image: the decoded image if successful.
//	error: non-nil if the file cannot be opened or decoded.
func LoadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	// Decide decode method based on extension.
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".png":
		img, err := png.Decode(f)
		return img, err
	case ".jpg", ".jpeg":
		img, err := jpeg.Decode(f)
		return img, err
	default:
		// If the extension is not recognized, try PNG decode first.
		if img, err := png.Decode(f); err == nil {
			return img, nil
		}
		// If PNG decode failed, reset file offset and try JPEG decode.
		if _, err := f.Seek(0, 0); err == nil {
			if img, err := jpeg.Decode(f); err == nil {
				return img, nil
			}
		}
		// If both decoders fail, return an "unsupported format" error.
		return nil, fmt.Errorf("unsupported image format: %s", path)
	}
}

// SavePNG saves an image.Image to disk as a PNG file at the given path.
//
// Behavior:
//   - It creates all parent directories if they do not exist.
//   - It overwrites the target file if it already exists.
//
// Arguments:
//
//	path: output file path (including filename, usually ending with .png).
//	img : image to be written.
//
// Returns:
//
//	error: non-nil if directory creation, file creation, or encoding fails.
func SavePNG(path string, img image.Image) error {
	// Ensure the output directory exists.
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	// Create (or overwrite) the target file.
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	// Encode the image as PNG and write to the file.
	return png.Encode(f, img)
}

// FloatToRGBA clamps and converts float64 RGB values in [0,1] to a color.RGBA.
//
// Each input channel (r, g, b) is expected to be in the range [0.0, 1.0].
// Values below 0 are clamped to 0, and values above 1 are clamped to 1.
// Then each channel is scaled to [0,255] and rounded to the nearest uint8.
// Alpha is always set to 255 (fully opaque).
//
// Arguments:
//
//	r, g, b: red, green, blue channel values as float64.
//
// Returns:
//
//	color.RGBA: 8-bit per channel RGBA color with full opacity.
func FloatToRGBA(r, g, b float64) color.RGBA {
	// clamp converts a single float channel [0,1] to an 8-bit value [0,255].
	clamp := func(x float64) uint8 {
		if x < 0 {
			x = 0
		}
		if x > 1 {
			x = 1
		}
		return uint8(x*255 + 0.5)
	}
	return color.RGBA{R: clamp(r), G: clamp(g), B: clamp(b), A: 255}
}
