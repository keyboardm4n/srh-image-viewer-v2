# Smart Image Enhancement Toolkit

This student module adds seven coherent enhancement operations to SRH
ImageViewer. `imageio` is used only to decode files. Every image transformation
in `algorithms.py` is implemented with NumPy; the module does not use OpenCV,
SciPy, scikit-image, Pillow processing, or hidden enhancement functions.

## Operations and algorithms

1. **Brightness** adds a chosen percentage of the dtype's intensity range to
   every colour channel and clips the result.
2. **Contrast stretching** calculates robust lower and upper percentiles and
   applies the linear mapping
   `s = (r - r_low) * (L - 1) / (r_high - r_low)`.
3. **Gamma correction** normalises values to `[0, 1]`, applies `s = r^gamma`,
   and scales back. Gamma below one reveals dark detail; gamma above one
   suppresses over-bright midtones.
4. **Histogram equalization** builds the luminance histogram, computes its
   cumulative distribution function (CDF), and uses that CDF as a lookup map.
   Working on luminance avoids independently shifting RGB colours.
5. **Median denoising** uses reflected padding and NumPy sliding windows, then
   replaces each pixel with its neighbourhood median. It is particularly good
   at salt-and-pepper noise because isolated extremes do not control a median.
6. **Sharpening** performs unsharp masking. A NumPy 3x3 weighted convolution
   estimates a local blur, then computes `output = input + amount*(input-blur)`.
7. **Automatic enhancement** estimates impulse noise from the difference to a
   3x3 median, conditionally denoises, applies robust 1st/99th percentile
   stretching, selects gamma from mean luminance, and finishes with gentle
   unsharp masking.

All operations preserve shape and dtype. RGBA alpha is copied unchanged.
Constant images and invalid parameters are handled explicitly.

## Run and test

From the repository root:

```bash
cd src
python -m unittest modules.smart_enhancement.test_algorithms
python main_app.py
```

Select **Smart Image Enhancement**, load an image, choose an operation, and
click **Apply Processing**. The app displays original and processed images side
by side. Processing always starts from the original, which makes comparisons
fair but means operations are not interactively chained; the Automatic option
contains its own pipeline.

## Ten-minute presentation plan

- **0:00–1:00 — Problem:** real photographs can be too dark, flat, noisy, or
  soft. State the constraint: decoding is allowed, processing is NumPy only.
- **1:00–2:00 — Architecture:** show the dynamically discovered module, the UI
  parameter widgets, and the separate `algorithms.py` functions.
- **2:00–4:00 — Point operations:** explain the contrast-stretching line and
  gamma curve. Demo a dark or low-contrast image with synchronized before/after
  zoom.
- **4:00–6:00 — Histogram equalization:** show a photo with a narrow tonal
  range, explain histogram → CDF → lookup mapping, and mention luminance-based
  colour preservation.
- **6:00–7:30 — Neighbourhood operations:** use a salt-and-pepper image for the
  median and a slightly soft image for unsharp masking. Explain why the median
  rejects outliers and why subtracting a blur isolates detail.
- **7:30–9:00 — Automatic mode:** describe its measured decisions and demo one
  click on a difficult image. It is a deterministic pipeline, not machine
  learning.
- **9:00–10:00 — Evidence:** mention dtype/shape/alpha preservation and run or
  show the passing tests. Close with limitations: clipping can occur, large
  median windows cost more, and automatic settings are intentionally moderate.

## Before/after demo checklist

Prepare three images before presenting: a dim low-contrast photo, a clean photo
with synthetic salt-and-pepper pixels, and a mildly soft detailed image. Avoid
switching files during each comparison because loading a new image resets both
viewers. For each demo, note the exact setting used, zoom to a meaningful area,
and explain the visible change in terms of the formula—not only that it "looks
better." Keep Automatic Enhancement as the final combined demonstration.
