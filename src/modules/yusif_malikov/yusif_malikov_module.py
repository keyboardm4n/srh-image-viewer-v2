"""
Yusif Malikov - Image Processing Module
=======================================

Every image processing algorithm in this file is written with NumPy only.
(imageio is used only to LOAD the image file, which the assignment allows.)

Highlights:
  1. Old Photo Restorer  - objective enhancement of a faded, scratched, yellowed photo
  2. Deep Fried Meme     - creative "internet meme" filter (with a home-made JPEG compressor)
  3. Pixel Sort Glitch   - creative glitch-art effect

Plus NumPy re-implementations of the classic tools: Gaussian blur, median filter,
sharpening, Sobel edges, gamma, convolution, contrast stretching, histogram equalization.
"""

from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
                               QStackedWidget, QDoubleSpinBox, QSpinBox, QGridLayout, QCheckBox)
from PySide6.QtCore import Signal
import time
import numpy as np
import imageio  # Only used for loading image files (allowed by the assignment)

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


# =====================================================================================
# PART 1 - NumPy image processing toolbox
# =====================================================================================
# All helpers work on float images with values in [0, 1] and shape (H, W, C).
# C = 3 for colour photos, C = 1 for grayscale. This keeps every algorithm simple.

def to_float(image: np.ndarray):
    """Convert any input image to float (H, W, C) in [0, 1].

    Returns the float image plus an `info` dict that remembers how to convert back
    (original dtype, original shape, a separate alpha channel if the image had one).
    """
    info = {'dtype': image.dtype, 'shape': image.shape, 'alpha': None}
    img = image

    if img.ndim == 3 and img.shape[0] == 1:          # (1, H, W) grayscale from load_image
        img = img[0]
    if img.ndim == 2:                                # (H, W) grayscale
        img = img[:, :, np.newaxis]
    if img.shape[2] == 4:                            # RGBA: keep transparency aside
        info['alpha'] = img[:, :, 3:4].copy()
        img = img[:, :, :3]

    if np.issubdtype(image.dtype, np.integer):
        scale = float(np.iinfo(image.dtype).max)     # 255 for uint8, 65535 for uint16
    else:
        scale = float(max(image.max(), 1.0))
    info['scale'] = scale
    return img.astype(np.float32) / np.float32(scale), info


def from_float(img: np.ndarray, info: dict) -> np.ndarray:
    """Undo `to_float`: clip to [0, 1], scale back, restore shape and dtype."""
    out = np.clip(img, 0.0, 1.0) * info['scale']
    if info['alpha'] is not None:
        out = np.concatenate([out, info['alpha'].astype(np.float64)], axis=2)
    if np.issubdtype(info['dtype'], np.integer):
        out = np.round(out)
    out = out.astype(info['dtype'])

    shape = info['shape']
    if len(shape) == 2:
        out = out[:, :, 0]
    elif len(shape) == 3 and shape[0] == 1 and out.shape[2] == 1:
        out = out[:, :, 0][np.newaxis, :, :]
    return out


def luminance(img: np.ndarray) -> np.ndarray:
    """Perceived brightness (H, W). The eye is most sensitive to green, least to blue."""
    if img.shape[2] == 1:
        return img[:, :, 0]
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def convolve2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution of one channel (H, W) with a small kernel, edges mirrored.

    Idea: the output pixel is a weighted sum of its neighbours. Instead of looping over
    millions of pixels, we loop over the few kernel cells and add up shifted copies
    of the whole image, which NumPy does very fast.
    """
    kernel = np.flipud(np.fliplr(kernel))            # true convolution flips the kernel
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(channel, ((ph, ph), (pw, pw)), mode='reflect')
    h, w = channel.shape
    out = np.zeros_like(channel, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            if kernel[dy, dx] != 0:
                out += np.float32(kernel[dy, dx]) * padded[dy:dy + h, dx:dx + w]
    return out


def convolve_image(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply `convolve2d` to every colour channel separately."""
    return np.stack([convolve2d(img[:, :, c], kernel) for c in range(img.shape[2])], axis=2)


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Bell-curve weights: close neighbours count a lot, far ones almost nothing."""
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)          # weights add up to 1 = no brightness change


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur, done separately on each colour channel (so colours never mix).

    Separable trick: blurring rows and then columns gives the same result as a full
    2D Gaussian, but needs 2*k operations per pixel instead of k*k.
    """
    if sigma <= 0:
        return img.copy()
    k = gaussian_kernel_1d(sigma)
    r = len(k) // 2
    h, w, _ = img.shape
    # Pass 1: horizontal
    padded = np.pad(img, ((0, 0), (r, r), (0, 0)), mode='reflect')
    tmp = sum(k[i] * padded[:, i:i + w, :] for i in range(len(k)))
    # Pass 2: vertical
    padded = np.pad(tmp, ((r, r), (0, 0), (0, 0)), mode='reflect')
    return sum(k[i] * padded[i:i + h, :, :] for i in range(len(k)))


def median_2d(channel: np.ndarray, size: int) -> np.ndarray:
    """Median of every size x size neighbourhood of one channel (H, W).

    We stack the size*size shifted copies of the image and take the middle value
    along the stack with np.partition (faster than a full sort). Done in strips of
    rows so big phone photos don't use too much memory.
    """
    r = size // 2
    h, w = channel.shape
    padded = np.pad(channel, r, mode='reflect')
    mid = (size * size) // 2
    out = np.empty_like(channel)
    rows_per_chunk = max(1, 6_000_000 // (w * size * size))
    for y0 in range(0, h, rows_per_chunk):
        y1 = min(h, y0 + rows_per_chunk)
        stack = np.stack([padded[y0 + dy:y1 + dy, dx:dx + w]
                          for dy in range(size) for dx in range(size)])
        out[y0:y1] = np.partition(stack, mid, axis=0)[mid]
    return out


def median_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Median filter: each pixel becomes the MIDDLE value of its size x size neighbourhood.

    Real life: in a class of 9 students, one is 2.20 m tall. The average height jumps,
    but the median (the middle student) ignores the outlier. A white dust speck is the
    "2.20 m student", so the median removes it while edges stay sharp.
    """
    if size < 3:
        return img.copy()
    if size % 2 == 0:
        size += 1
    return np.stack([median_2d(img[:, :, c], size) for c in range(img.shape[2])], axis=2)


def unsharp_mask(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Sharpening: original + amount * (original - blurred).

    (original - blurred) is exactly the fine detail (edges). Adding it back on top
    makes edges crisper, like going over a pencil drawing again with a pen.
    """
    if amount <= 0:
        return img.copy()
    detail = img - gaussian_blur(img, sigma)
    return np.clip(img + amount * detail, 0.0, 1.0)


def gray_world_white_balance(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Remove a colour cast (e.g. yellowing) with the Gray World assumption.

    Assumption: on average, a normal scene is grey (R = G = B). If the red and green
    averages are much higher than blue, the photo has a yellow cast, so we scale each
    channel until their averages match. Like a sound engineer turning down the one
    instrument that is too loud.
    """
    if img.shape[2] < 3 or strength <= 0:
        return img.copy()
    means = img.reshape(-1, img.shape[2]).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    gains = 1.0 + strength * (gains - 1.0)           # strength 0 = no change, 1 = full fix
    return np.clip(img * gains, 0.0, 1.0)


def auto_contrast(img: np.ndarray, clip_percent: float = 1.0) -> np.ndarray:
    """Robust contrast stretch based on brightness percentiles.

    The darkest `clip_percent`% becomes black, the brightest `clip_percent`% becomes white,
    and everything in between is stretched linearly. Using percentiles (not min/max)
    ignores a few extreme pixels, e.g. one white scratch. All channels get the same
    mapping so colours (hues) are not changed.
    """
    lum = luminance(img)
    lo, hi = np.percentile(lum, [clip_percent, 100.0 - clip_percent])
    if hi - lo < 1e-6:
        return img.copy()
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """Push colours away from (factor > 1) or towards (factor < 1) their grey version."""
    if img.shape[2] < 3:
        return img.copy()
    grey = luminance(img)[:, :, np.newaxis]
    return np.clip(grey + factor * (img - grey), 0.0, 1.0)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """Spread the brightness values evenly over the full range.

    Real life: 30 students squeezed into 3 rows of a 10-row lecture hall get spread over
    all 10 rows. We equalize the brightness only and scale R, G, B by the same factor,
    so colours stay natural.
    """
    lum = luminance(img)
    levels = np.clip((lum * 255).round().astype(np.int64), 0, 255)
    hist = np.bincount(levels.ravel(), minlength=256)           # how many pixels per level
    cdf = np.cumsum(hist)                                       # running total
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    if cdf[-1] == cdf_min:
        return img.copy()
    lut = (cdf - cdf_min) / (cdf[-1] - cdf_min)                 # lookup table 0..1
    new_lum = lut[levels]                                       # "phone book" lookup
    if img.shape[2] == 1:
        return new_lum[:, :, np.newaxis]
    ratio = new_lum / np.maximum(lum, 1e-6)
    return np.clip(img * ratio[:, :, np.newaxis], 0.0, 1.0)


def sobel_edges(img: np.ndarray) -> np.ndarray:
    """Edge strength using the Sobel kernels (horizontal and vertical brightness change)."""
    lum = luminance(img)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    gx = convolve2d(lum, kx)
    gy = convolve2d(lum, kx.T)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag = mag / max(mag.max(), 1e-6)
    return np.repeat(mag[:, :, np.newaxis], img.shape[2], axis=2)


# --- Old Photo Restorer --------------------------------------------------------------

def remove_dust_and_scratches(img: np.ndarray, size: int, threshold: float) -> np.ndarray:
    """Selective median filter.

    A plain median filter also softens good detail. Here we only replace pixels that
    are VERY different from their neighbourhood median (more than `threshold`),
    because those are the dust specks and scratches. Everything else stays untouched,
    like a restorer who only touches up the damaged spots, not the whole painting.

    Speed trick: we find the damage using brightness only (1 channel instead of 3),
    then compute the colour medians only for the few damaged pixels.
    """
    if size < 3:
        return img.copy()
    if size % 2 == 0:
        size += 1
    lum = luminance(img)
    damaged = np.abs(lum - median_2d(lum, size)) > threshold
    ys, xs = np.nonzero(damaged)
    if len(ys) == 0:
        return img.copy()
    r = size // 2
    padded = np.pad(img, ((r, r), (r, r), (0, 0)), mode='reflect')
    dy, dx = np.mgrid[0:size, 0:size]
    neighbours = padded[ys[:, None] + dy.ravel(), xs[:, None] + dx.ravel()]   # (n, size*size, C)
    out = img.copy()
    out[ys, xs] = np.median(neighbours, axis=1)
    return out


def restore_old_photo(img: np.ndarray, scratch_size=5, scratch_threshold=0.12,
                      denoise_sigma=0.8, white_balance=0.8, contrast_clip=1.0,
                      saturation=1.15, sharpen_amount=0.8) -> np.ndarray:
    """Old Photo Restorer pipeline. The order matters:

    1. Dust & scratches first, so later steps don't sharpen or stretch the damage.
    2. Gentle denoise to calm film grain (otherwise sharpening amplifies grain).
    3. White balance to remove the yellow/brown cast of aged paper.
    4. Auto contrast to bring back deep blacks and clean whites (faded photo).
    5. A little colour revival (old dyes lose saturation).
    6. Unsharp mask last, to bring back crisp edges.
    """
    out = remove_dust_and_scratches(img, scratch_size, scratch_threshold)
    out = gaussian_blur(out, denoise_sigma)
    out = gray_world_white_balance(out, white_balance)
    out = auto_contrast(out, contrast_clip)
    out = adjust_saturation(out, saturation)
    out = unsharp_mask(out, sigma=1.5, amount=sharpen_amount)
    return out


# --- Deep Fried Meme -----------------------------------------------------------------

# Standard JPEG luminance quantization table (from the JPEG standard, Annex K)
JPEG_QUANT_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)


def dct_matrix(n: int = 8) -> np.ndarray:
    """The 8x8 DCT basis. Multiplying a block by it turns pixels into 'frequencies':
    the top-left number is the average colour, the others are finer and finer patterns."""
    k = np.arange(n)[:, np.newaxis]
    x = np.arange(n)[np.newaxis, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    m[0, :] = np.sqrt(1.0 / n)
    return m


def jpeg_crunch(channel: np.ndarray, quality: int) -> np.ndarray:
    """Home-made JPEG compression of one channel (H, W) in [0, 1].

    Like JPEG: cut the image into 8x8 blocks, convert each block into frequencies (DCT),
    divide by the quantization table and ROUND (this throws away fine detail), then go back.
    Low quality = big divisors = more detail thrown away = visible blocks.
    Real life: describing a painting over the phone with fewer and fewer words.
    """
    quality = int(np.clip(quality, 1, 100))
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality      # standard JPEG scaling
    q = np.maximum(np.floor((JPEG_QUANT_TABLE * scale + 50) / 100), 1)

    h, w = channel.shape
    H, W = int(np.ceil(h / 8)) * 8, int(np.ceil(w / 8)) * 8
    padded = np.pad(channel * 255.0 - 128.0, ((0, H - h), (0, W - w)), mode='edge')
    blocks = padded.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)  # (by, bx, 8, 8)

    D = dct_matrix(8)
    coeffs = D @ blocks @ D.T                        # forward 2D DCT of every block at once
    coeffs = np.round(coeffs / q) * q                # quantize: this is where detail is lost
    blocks = D.T @ coeffs @ D                        # inverse DCT

    out = blocks.transpose(0, 2, 1, 3).reshape(H, W)[:h, :w]
    return np.clip((out + 128.0) / 255.0, 0.0, 1.0)


def rgb_to_ycbcr(img):
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.5 + (b - y) * 0.564
    cr = 0.5 + (r - y) * 0.713
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.403 * (cr - 0.5)
    b = y + 1.773 * (cb - 0.5)
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0)


def chroma_subsample(channel: np.ndarray, factor: int = 2) -> np.ndarray:
    """Keep colour at lower resolution (like JPEG 4:2:0): average factor x factor blocks."""
    h, w = channel.shape
    H, W = int(np.ceil(h / factor)) * factor, int(np.ceil(w / factor)) * factor
    p = np.pad(channel, ((0, H - h), (0, W - w)), mode='edge')
    small = p.reshape(H // factor, factor, W // factor, factor).mean(axis=(1, 3))
    return np.repeat(np.repeat(small, factor, axis=0), factor, axis=1)[:h, :w]


def deep_fry(img: np.ndarray, level: int = 5, jpeg_quality: int = 8, passes: int = 2,
             seed: int = 42) -> np.ndarray:
    """Deep Fried meme filter: everything turned up way too far, on purpose.

    1. Warm tint + extreme saturation   (the 'radioactive' orange/red colours)
    2. Extreme contrast                 (blacks crushed, whites blown out)
    3. Over-sharpening                  (crunchy halos around edges)
    4. Noise                            (grain)
    5. Repeated bad JPEG compression    (blocky 8x8 artefacts, smeared colour)
    Like a photo that was screenshotted and re-uploaded 1000 times.
    """
    rng = np.random.default_rng(seed)
    out = img.copy()
    colour = out.shape[2] >= 3

    if colour:
        out = np.clip(out * np.array([1.0 + 0.04 * level, 1.0 + 0.01 * level, 1.0 - 0.05 * level]), 0, 1)
        out = adjust_saturation(out, 1.0 + 0.35 * level)
    out = np.clip((out - 0.5) * (1.0 + 0.2 * level) + 0.5, 0.0, 1.0)
    out = unsharp_mask(out, sigma=1.0, amount=0.6 * level)
    out = np.clip(out + rng.normal(0.0, 0.012 * level, out.shape), 0.0, 1.0)

    for _ in range(max(1, passes)):
        if colour:
            y, cb, cr = rgb_to_ycbcr(out)
            y = jpeg_crunch(y, jpeg_quality)
            cb = jpeg_crunch(chroma_subsample(cb), jpeg_quality)
            cr = jpeg_crunch(chroma_subsample(cr), jpeg_quality)
            out = ycbcr_to_rgb(y, cb, cr)
        else:
            out = jpeg_crunch(out[:, :, 0], jpeg_quality)[:, :, np.newaxis]
    return out


# --- Pixel Sort Glitch ---------------------------------------------------------------

def pixel_sort(img: np.ndarray, low: float = 0.25, high: float = 0.85,
               vertical: bool = False, descending: bool = False) -> np.ndarray:
    """Pixel sorting glitch art.

    In every row, find the 'spans' of pixels whose brightness lies between `low` and
    `high`, and sort the pixels inside each span from dark to bright. Pixels outside
    the threshold act as walls that stay in place.
    Real life: a bookshelf where only the books between two bookends get sorted by colour.

    Fully vectorised trick: give every span its own increasing ID, then sort all pixels
    by (span ID, brightness). Since IDs increase along each row, spans stay where they
    are and only their contents get sorted.
    """
    work = np.transpose(img, (1, 0, 2)) if vertical else img
    h, w, c = work.shape
    lum = luminance(work)
    inside = (lum >= low) & (lum <= high)

    # A new span starts at every pixel that is outside the threshold, at the start of
    # each row, and wherever a span begins after a 'wall' pixel.
    prev_inside = np.zeros_like(inside)
    prev_inside[:, 1:] = inside[:, :-1]
    starts = ~inside | ~prev_inside
    starts[:, 0] = True
    span_id = np.cumsum(starts.ravel())

    key = -lum.ravel() if descending else lum.ravel()
    order = np.lexsort((key, span_id))               # sort by span first, then brightness
    out = work.reshape(-1, c)[order].reshape(h, w, c)
    return np.transpose(out, (1, 0, 2)) if vertical else out


# =====================================================================================
# PART 2 - User interface (parameter widgets)
# =====================================================================================

def _double_box(minimum, maximum, value, step, decimals=2):
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


def _int_box(minimum, maximum, value, step=1):
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setValue(value)
    return box


class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class FormParamsWidget(BaseParamsWidget):
    """Small helper: builds a vertical list of 'label + input' rows."""
    def __init__(self, fields, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.inputs = {}
        for key, label, widget in fields:
            if not isinstance(widget, QCheckBox):
                layout.addWidget(QLabel(label))
            layout.addWidget(widget)
            self.inputs[key] = widget
        layout.addStretch()

    def get_params(self) -> dict:
        params = {}
        for key, widget in self.inputs.items():
            if isinstance(widget, QCheckBox):
                params[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                params[key] = widget.currentText()
            else:
                params[key] = widget.value()
        return params


class NoParamsWidget(BaseParamsWidget):
    """A placeholder widget for operations with no parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}


class OldPhotoParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([
            ('scratch_size', "Dust/scratch filter size (0 = off):", _int_box(0, 11, 5, 2)),
            ('scratch_threshold', "Scratch sensitivity (lower = removes more):", _double_box(0.01, 1.0, 0.12, 0.01)),
            ('denoise_sigma', "Grain removal (blur sigma):", _double_box(0.0, 5.0, 0.8, 0.1)),
            ('white_balance', "Yellow cast removal (0-1):", _double_box(0.0, 1.0, 0.8, 0.1)),
            ('contrast_clip', "Auto contrast clip (%):", _double_box(0.0, 10.0, 1.0, 0.5)),
            ('saturation', "Colour revival (1 = none):", _double_box(0.0, 3.0, 1.15, 0.05)),
            ('sharpen_amount', "Sharpening amount:", _double_box(0.0, 5.0, 0.8, 0.1)),
        ], parent)


class DeepFryParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([
            ('level', "Fry level (1-10):", _int_box(1, 10, 5)),
            ('jpeg_quality', "JPEG quality (1 = worst):", _int_box(1, 100, 8)),
            ('passes', "Re-uploads (JPEG passes):", _int_box(1, 10, 2)),
        ], parent)


class PixelSortParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        direction = QComboBox()
        direction.addItems(["Horizontal", "Vertical"])
        super().__init__([
            ('low', "Lower brightness threshold (0-1):", _double_box(0.0, 1.0, 0.25, 0.05)),
            ('high', "Upper brightness threshold (0-1):", _double_box(0.0, 1.0, 0.85, 0.05)),
            ('direction', "Direction:", direction),
            ('descending', "Bright to dark", QCheckBox("Sort bright to dark")),
        ], parent)


class GaussianParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([('sigma', "Sigma (Standard Deviation):", _double_box(0.1, 25.0, 1.0, 0.1))], parent)


class MedianParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([('filter_size', "Window size (odd number):", _int_box(3, 15, 3, 2))], parent)


class SharpenParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([
            ('sigma', "Blur sigma (detail size):", _double_box(0.1, 10.0, 1.5, 0.1)),
            ('amount', "Amount:", _double_box(0.0, 10.0, 1.0, 0.1)),
        ], parent)


class PowerLawParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([('gamma', "Gamma:", _double_box(0.01, 5.0, 1.0, 0.1))], parent)


class ContrastStretchingParamsWidget(FormParamsWidget):
    def __init__(self, parent=None):
        super().__init__([
            ('new_min', "New Minimum Intensity (0-255):", _double_box(0.0, 255.0, 0.0, 1.0)),
            ('new_max', "New Maximum Intensity (0-255):", _double_box(0.0, 255.0, 255.0, 1.0)),
        ], parent)


class ConvolutionParamsWidget(BaseParamsWidget):
    """A widget for defining a 3x3 convolution kernel."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("3x3 Kernel:"))
        grid_layout = QGridLayout()
        self.kernel_inputs = []
        for r in range(3):
            row_inputs = []
            for c in range(3):
                spinbox = _double_box(-100.0, 100.0, 1.0 if (r == 1 and c == 1) else 0.0, 0.1)
                grid_layout.addWidget(spinbox, r, c)
                row_inputs.append(spinbox)
            self.kernel_inputs.append(row_inputs)
        layout.addLayout(grid_layout)
        layout.addStretch()

    def get_params(self) -> dict:
        kernel = np.array([[spinbox.value() for spinbox in row] for row in self.kernel_inputs])
        return {'kernel': kernel}


# Operation name -> parameter widget. The order here is the order in the dropdown.
OPERATIONS = {
    "Old Photo Restorer": OldPhotoParamsWidget,
    "Deep Fried Meme": DeepFryParamsWidget,
    "Pixel Sort Glitch": PixelSortParamsWidget,
    "Histogram Equalization": NoParamsWidget,
    "Contrast Stretching": ContrastStretchingParamsWidget,
    "Sharpen (Unsharp Mask)": SharpenParamsWidget,
    "Median Filter": MedianParamsWidget,
    "Gaussian Blur": GaussianParamsWidget,
    "Sobel Edge Detect": NoParamsWidget,
    "Power Law (Gamma)": PowerLawParamsWidget,
    "Convolution": ConvolutionParamsWidget,
}


class YusifMalikovControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        for name, widget_class in OPERATIONS.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name  # Add operation name to params
        # Big phone photos take a few seconds: show that we are working.
        self.apply_button.setEnabled(False)
        self.apply_button.setText("Processing... please wait")
        QApplication.processEvents()
        start = time.time()
        try:
            self.process_requested.emit(params)
        finally:
            self.apply_button.setText("Apply Processing")
            self.apply_button.setEnabled(True)
        print(f"[Yusif Malikov Module] {operation_name} took {time.time() - start:.1f} s")

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


# =====================================================================================
# PART 3 - The module itself
# =====================================================================================

class YusifMalikovImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Yusif Malikov Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]  # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = YusifMalikovControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]:  # RGB or RGBA
                pass
            elif image_data.ndim == 2:  # Grayscale
                image_data = image_data[np.newaxis, :]  # Add a channel dimension for consistency
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        img, info = to_float(image_data)

        if operation == "Old Photo Restorer":
            out = restore_old_photo(
                img,
                scratch_size=int(params.get('scratch_size', 5)),
                scratch_threshold=params.get('scratch_threshold', 0.12),
                denoise_sigma=params.get('denoise_sigma', 0.8),
                white_balance=params.get('white_balance', 0.8),
                contrast_clip=params.get('contrast_clip', 1.0),
                saturation=params.get('saturation', 1.15),
                sharpen_amount=params.get('sharpen_amount', 0.8))
        elif operation == "Deep Fried Meme":
            out = deep_fry(img, level=int(params.get('level', 5)),
                           jpeg_quality=int(params.get('jpeg_quality', 8)),
                           passes=int(params.get('passes', 2)))
        elif operation == "Pixel Sort Glitch":
            low, high = params.get('low', 0.25), params.get('high', 0.85)
            out = pixel_sort(img, min(low, high), max(low, high),
                             vertical=params.get('direction') == "Vertical",
                             descending=params.get('descending', False))
        elif operation == "Histogram Equalization":
            out = histogram_equalization(img)
        elif operation == "Contrast Stretching":
            # Linear stretch: current [min, max] -> requested [new_min, new_max]
            new_min = params.get('new_min', 0.0) / 255.0
            new_max = params.get('new_max', 255.0) / 255.0
            cur_min, cur_max = img.min(), img.max()
            if cur_max == cur_min:
                return image_data.copy()
            out = (img - cur_min) * ((new_max - new_min) / (cur_max - cur_min)) + new_min
        elif operation == "Sharpen (Unsharp Mask)":
            out = unsharp_mask(img, params.get('sigma', 1.5), params.get('amount', 1.0))
        elif operation == "Median Filter":
            out = median_filter(img, int(params.get('filter_size', 3)))
        elif operation == "Gaussian Blur":
            out = gaussian_blur(img, params.get('sigma', 1.0))
        elif operation == "Sobel Edge Detect":
            out = sobel_edges(img)
        elif operation == "Power Law (Gamma)":
            out = np.power(img, params.get('gamma', 1.0))
        elif operation == "Convolution":
            kernel = params.get('kernel')
            out = convolve_image(img, kernel) if kernel is not None else img
        else:
            print(f"Unknown operation: {operation}")
            return image_data.copy()

        # Back to the original data type and shape (e.g. uint8, values clipped to 0-255)
        return from_float(out, info)
