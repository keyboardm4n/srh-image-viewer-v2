# Yousef Sameh Module

This module adds image creation and 24 image processing operations to the SRH ImageViewer. Select **Yousef Sameh Module** in the app. The control panel has two tabs.

## Files

| File | Contents |
|---|---|
| `yousef_sameh_module.py` | The user interface (control panel, tabs, colour pickers) and the connection to the app |
| `algorithms.py` | All image processing and the shape drawing, with NumPy, SciPy and scikit-image. No interface code, so it can be tested on its own |
| `test_algorithms.py` | 27 unit tests for the algorithms |
| `__init__.py`, `.gitignore` | Package marker, and ignores Python cache files |

Run the tests from the `src` folder:

```
python -m unittest modules.yousef_sameh.test_algorithms -v
```

## Create image tab: shapes drawn in code

Draws a new image with NumPy, no picture file needed:

- **Shapes:** heart, concentric hearts, checkerboard, nested squares, circle, concentric rings, stripes and gradient.
- **Settings:** image size, number of repeats (bands, squares, rings or stripes), shape colour, background colour, and an optional transparent background.
- **Colours:** click a colour button to pick any colour.

The heart uses the curve `(x² + y² − 1)³ − x²·y³ ≤ 0`. Concentric hearts count how many scaled hearts contain each pixel and colour the odd and even bands differently. The created image becomes the **Original**, so every operation in the Edit image tab works on it.

## Edit image tab: operations

| Group | Operation | Parameters | What it does |
|---|---|---|---|
| Intensity | Image Negative | none | `s = (L-1) - r` |
| Intensity | Log Transform | none | `s = c·log(1 + r)`, where c maps the brightest pixel to 255 |
| Intensity | Power Law (Gamma) | γ | `s = r^γ`: γ < 1 brightens, γ > 1 darkens |
| Intensity | Contrast Stretching | new min, new max | Linear map of the input range to the new range |
| Intensity | Histogram Equalization | none | Maps each level through the CDF. Colour images are equalized on brightness (V of HSV) |
| Intensity | Thresholding | Otsu / manual T, invert | Binary image. Otsu's method is implemented from scratch |
| Intensity | Bit-Plane Slicing | bit 0–7 | Shows one bit of every pixel |
| Colour | Hue / Saturation / Brightness | hue shift, saturation %, brightness % | Rotates the colour wheel and scales S and V in HSV |
| Colour | RGB Channel Adjust | R %, G %, B % | Multiplies each channel. Also tints grayscale images |
| Colour | Replace Colour | colour to find, new colour, tolerance, keep shading | Changes every pixel within a Euclidean RGB distance of one colour to another |
| Colour | Colourize (Two Colours) | dark colour, bright colour | Black → colour 1, white → colour 2, grays mixed in between |
| Colour | Pseudocolour | Jet / Hot / Cool / Rainbow, levels | Colour map. With levels ≥ 2 it does intensity slicing |
| Colour | Colour Channels | grayscale, red / green / blue only, swap R↔B, sepia | Channel operations |
| Spatial | Mean (Box) Filter | kernel size | Neighbourhood average |
| Spatial | Gaussian Blur | σ | Gaussian-weighted average |
| Spatial | Median Filter | kernel size | Removes salt & pepper noise and keeps edges |
| Spatial | Laplacian Sharpening | 4/8-neighbour kernel, c | `g = f - c·∇²f`. Can also show ∇²f itself |
| Spatial | Unsharp Masking / High-Boost | σ, k | `g = f + k·(f - blur(f))` |
| Spatial | Edge Detection | Sobel / Prewitt / Roberts / Canny, threshold | Gradient magnitude `√(gx² + gy²)` |
| Frequency | Frequency Domain Filter | Ideal / Butterworth / Gaussian, low / high, D0, n | `G = H·F` with padding to 2M×2N |
| Frequency | Fourier Spectrum | none | `log(1 + \|F(u,v)\|)`, centred |
| Morphology | Morphology | erosion, dilation, opening, closing, gradient, top-hat, black-hat; square / disk; size | Grayscale morphology |
| Noise & geometry | Add Noise | salt & pepper density, Gaussian σ | Adds noise to test the filters |
| Noise & geometry | Geometric Transform | angle, scale, interpolation, flips | Rotate, scale and flip with nearest, bilinear or bicubic interpolation |

## Extra features

- **Apply to previous result (chain operations):** with this ticked, the operation runs on the last processed image instead of the original. For example, add salt & pepper noise, then tick the box and run the median filter. Or create a heart, replace its colour, then rotate it.
- **Explanations and numbers in the panel:** each operation shows a one-line explanation. After processing, the panel shows useful values, such as the threshold Otsu picked or how many pixels changed colour.
- **True intensities in the viewer:** for 8-bit images the viewer displays the real 0–255 range instead of auto-stretching every result, so effects like contrast stretching are actually visible.
- **Works with grayscale, RGB and RGBA images:** results keep the input's data type and transparency. The colour tools turn grayscale images into RGB so they can be coloured.
- **Grayscale ↔ colour switching:** napari layers cannot change between grayscale and colour. When this module is active, it replaces a layer that no longer fits, so you can load or create grayscale and colour images one after another.

## Implementation notes

Each image is converted to floats in [0, 1] (0 = black, 1 = the data type's maximum, e.g. 255). The formulas run on that scale, and the result is converted back to the original data type with clipping, so values can never wrap around.
