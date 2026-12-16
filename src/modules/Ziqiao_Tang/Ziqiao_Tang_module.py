"""
Ziqiao_Tang module for the SRH ImageViewer (author: Ziqiao Tang).

Every image-processing algorithm in this file is written with NumPy only
(including numpy.fft and numpy.lib.stride_tricks). Pillow / imageio are used
only to read image files from disk, as the assignment allows.

Operations (grouped as in the dropdown):
  Contrast   : Auto Contrast Stretch, Histogram Equalization, CLAHE, Gamma Correction
  Denoise    : Add Noise (for demos), Gaussian Blur, Median Filter,
               Bilateral Filter, Anisotropic Diffusion (Perona-Malik)
  Sharpen    : Unsharp Masking, Frequency Filter (FFT), Homomorphic Filter
  Analysis   : Sobel Edges, Canny Edges, Otsu Threshold, Morphology
  Creative   : Pencil Sketch, Cartoon Effect

Extras:
  * "Chain" checkbox: apply the next operation to the previous result
    (the app itself always restarts from the original image).
  * Quality metrics (contrast, entropy, sharpness, grain, PSNR) shown after each run.
  * Fixed display range so enhancements are visible (napari would otherwise
    auto-stretch every image to its own min/max).

To rename the module: rename the folder and this file consistently
(e.g. modules/new_name/new_name_module.py) and change MODULE_DISPLAY_NAME.
"""

import os
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QFormLayout, QLabel, QPushButton,
                               QComboBox, QStackedWidget, QDoubleSpinBox, QSpinBox,
                               QCheckBox, QApplication, QFrame)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont

import imageio.v2 as imageio  # file loading only

from modules.i_image_module import IImageModule

MODULE_DISPLAY_NAME = "Ziqiao_Tang Module"
MAX_SIDE = 2048          # larger photos are downscaled on load so pure-NumPy filters stay fast
EPS = 1e-12


# =============================================================================
# 1. Generic helpers (NumPy only)
# =============================================================================

def to_unit(img):
    """Convert any image to float64 in [0, 1]; return (array, scale)."""
    img = np.asarray(img)
    if img.dtype == bool:
        return img.astype(np.float64), 1.0
    if np.issubdtype(img.dtype, np.integer):
        scale = float(np.iinfo(img.dtype).max)
    else:
        m = float(np.nanmax(img)) if img.size else 1.0
        scale = m if m > 1.0 else 1.0
    return img.astype(np.float64) / scale, scale


def from_unit(x, dtype, scale):
    """Clip to [0, 1], rescale and round back to the original dtype (no wrap-around)."""
    x = np.clip(np.nan_to_num(x), 0.0, 1.0)
    if dtype == bool:
        return x > 0.5
    x = x * scale
    if np.issubdtype(dtype, np.integer):
        x = np.rint(x)
    return x.astype(dtype)


def is_color(x):
    return x.ndim == 3 and x.shape[2] >= 3


def split_alpha(x):
    if x.ndim == 3 and x.shape[2] == 4:
        return x[..., :3], x[..., 3:]
    return x, None


def to_gray(x):
    """ITU-R BT.601 luma."""
    if is_color(x):
        return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
    return x


def rgb_to_ycbcr(rgb):
    y = to_gray(rgb)
    cb = (rgb[..., 2] - y) * 0.564 + 0.5
    cr = (rgb[..., 0] - y) * 0.713 + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.403 * (cr - 0.5)
    g = y - 0.344 * (cb - 0.5) - 0.714 * (cr - 0.5)
    b = y + 1.773 * (cb - 0.5)
    return np.stack([r, g, b], axis=-1)


def on_luminance(func, x):
    """Apply an intensity operation to the luminance only, so colours are preserved."""
    if not is_color(x):
        return func(x)
    rgb, alpha = split_alpha(x)
    y, cb, cr = rgb_to_ycbcr(rgb)
    out = ycbcr_to_rgb(np.clip(func(y), 0, 1), cb, cr)
    return out if alpha is None else np.concatenate([out, alpha], axis=-1)


def per_channel(func, x):
    """Apply a 2-D operation to every colour channel (alpha is left untouched)."""
    if not is_color(x):
        return func(x)
    rgb, alpha = split_alpha(x)
    out = np.stack([func(rgb[..., c]) for c in range(3)], axis=-1)
    return out if alpha is None else np.concatenate([out, alpha], axis=-1)


def match_shape(y, like):
    """Keep the output shape identical to the input (napari cannot switch a layer between RGB and gray)."""
    if like.ndim == 3 and y.ndim == 2:
        y = np.repeat(y[..., None], 3, axis=-1)
        if like.shape[2] == 4:
            y = np.concatenate([y, like[..., 3:]], axis=-1)
    return y


def robust_rescale(x, lo_pct=0.5, hi_pct=99.5):
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    if hi - lo < EPS:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def quantize(g, levels=256):
    return np.clip(np.rint(g * (levels - 1)), 0, levels - 1).astype(np.int64)


# ---------------------------------------------------------------- convolution

def correlate1d(x, k, axis):
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(x, pad, mode="reflect")
    windows = sliding_window_view(p, len(k), axis=axis)   # (H, W, len(k))
    return windows @ k


def correlate2d(x, k):
    ry, rx = k.shape[0] // 2, k.shape[1] // 2
    p = np.pad(x, ((ry, ry), (rx, rx)), mode="reflect")
    windows = sliding_window_view(p, k.shape)            # (H, W, kh, kw)
    return np.einsum("ijkl,kl->ij", windows, k)


def gaussian_kernel1d(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-t ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(x, sigma):
    """Separable Gaussian: two 1-D passes instead of one 2-D pass."""
    if sigma <= 0:
        return x.copy()
    g = gaussian_kernel1d(sigma)
    return correlate1d(correlate1d(x, g, axis=1), g, axis=0)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)


def sobel(x):
    return correlate2d(x, SOBEL_X), correlate2d(x, SOBEL_X.T)


# ---------------------------------------------------------------- rank filters

def median_filter(x, size):
    size = int(size) | 1                       # force odd
    r = size // 2
    p = np.pad(x.astype(np.float32), r, mode="reflect")
    windows = sliding_window_view(p, (size, size))
    out = np.empty(x.shape, dtype=np.float32)
    rows = max(1, 4_000_000 // (x.shape[1] * size * size))   # process in strips to limit memory
    for i in range(0, x.shape[0], rows):
        block = windows[i:i + rows]
        out[i:i + rows] = np.median(block.reshape(block.shape[0], block.shape[1], -1), axis=-1)
    return out.astype(np.float64)


def footprint(shape, r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    if shape == "Disk":
        return yy ** 2 + xx ** 2 <= r * r
    if shape == "Cross":
        return (yy == 0) | (xx == 0)
    return np.ones((2 * r + 1, 2 * r + 1), dtype=bool)


def rank_filter(x, fp, op):
    """Min (erosion) or max (dilation) over a structuring element, via shifted copies."""
    r = fp.shape[0] // 2
    p = np.pad(x, r, mode="edge")
    h, w = x.shape
    out = None
    for dy, dx in zip(*np.nonzero(fp)):
        s = p[dy:dy + h, dx:dx + w]
        out = s.copy() if out is None else op(out, s, out=out)
    return out


def dilate_bool(mask):
    p = np.pad(mask, 1)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + h, dx:dx + w]
    return out


# =============================================================================
# 2. The algorithms
# =============================================================================

# ---------------------------------------------------------------- contrast

def auto_contrast(x, low_pct, high_pct):
    g = to_gray(split_alpha(x)[0])
    lo, hi = np.percentile(g, [low_pct, 100 - high_pct])
    if hi - lo < EPS:
        return x
    rgb, alpha = split_alpha(x)
    out = np.clip((rgb - lo) / (hi - lo), 0, 1)
    return out if alpha is None else np.concatenate([out, alpha], axis=-1)


def histogram_equalization(g, bins=256):
    """T(r) = (CDF(r) - CDF_min) / (N - CDF_min)."""
    q = quantize(g, bins)
    hist = np.bincount(q.ravel(), minlength=bins)
    cdf = np.cumsum(hist).astype(np.float64)
    cdf_min = cdf[np.flatnonzero(hist)[0]]
    if cdf[-1] - cdf_min <= 0:
        return g
    lut = (cdf - cdf_min) / (cdf[-1] - cdf_min)
    return lut[q]


def clahe(g, tiles=8, clip_limit=2.0, bins=256):
    """Contrast Limited Adaptive Histogram Equalization.

    1. split the image into tiles x tiles regions,
    2. build a histogram per region and clip it at clip_limit x (average bin height),
       redistributing the clipped excess uniformly,
    3. turn each clipped histogram into a mapping (its normalised CDF),
    4. bilinearly interpolate the 4 nearest tile mappings for every pixel (no block artefacts).
    """
    h, w = g.shape
    ny, nx = max(1, min(tiles, h)), max(1, min(tiles, w))
    th, tw = int(np.ceil(h / ny)), int(np.ceil(w / nx))
    q = quantize(g, bins)
    qp = np.pad(q, ((0, ny * th - h), (0, nx * tw - w)), mode="reflect")

    tiles_px = qp.reshape(ny, th, nx, tw).transpose(0, 2, 1, 3).reshape(ny * nx, th * tw)
    idx = tiles_px + (np.arange(ny * nx) * bins)[:, None]
    hist = np.bincount(idx.ravel(), minlength=ny * nx * bins).reshape(ny * nx, bins).astype(np.float64)

    if clip_limit > 0:
        limit = max(clip_limit * th * tw / bins, 1.0)
        for _ in range(10):                       # a few passes: redistribution can re-exceed the limit
            excess = np.clip(hist - limit, 0, None).sum(axis=1, keepdims=True)
            if excess.max() < 1e-6:
                break
            hist = np.minimum(hist, limit) + excess / bins

    cdf = np.cumsum(hist, axis=1)
    lut = (cdf / cdf[:, -1:]).reshape(ny, nx, bins)

    def coords(n_px, size, n_tiles):
        f = (np.arange(n_px) + 0.5) / size - 0.5          # position in "tile-centre" units
        f0 = np.floor(f)
        i0 = np.clip(f0, 0, n_tiles - 1).astype(np.int64)
        i1 = np.clip(f0 + 1, 0, n_tiles - 1).astype(np.int64)
        wgt = np.clip(f - f0, 0, 1)
        return i0, i1, wgt

    y0, y1, wy = coords(h, th, ny)
    x0, x1, wx = coords(w, tw, nx)
    Y0, Y1, X0, X1 = y0[:, None], y1[:, None], x0[None, :], x1[None, :]
    wy, wx = wy[:, None], wx[None, :]
    top = (1 - wx) * lut[Y0, X0, q] + wx * lut[Y0, X1, q]
    bottom = (1 - wx) * lut[Y1, X0, q] + wx * lut[Y1, X1, q]
    return (1 - wy) * top + wy * bottom


def gamma_correction(x, gamma, auto):
    if auto:
        m = float(np.clip(to_gray(split_alpha(x)[0]).mean(), 1e-3, 0.999))
        gamma = float(np.clip(np.log(0.5) / np.log(m), 0.2, 5.0))   # maps the mean brightness to 0.5
    rgb, alpha = split_alpha(x)
    out = np.power(rgb, gamma)
    return (out if alpha is None else np.concatenate([out, alpha], axis=-1)), gamma


# ---------------------------------------------------------------- noise / denoise

def add_noise(x, sigma, sp_amount, seed=0):
    rng = np.random.default_rng(seed)
    rgb, alpha = split_alpha(x)
    out = rgb + rng.normal(0.0, sigma, rgb.shape)
    if sp_amount > 0:
        r = rng.random(rgb.shape[:2])
        out[r < sp_amount / 2] = 0.0
        out[r > 1 - sp_amount / 2] = 1.0
    out = np.clip(out, 0, 1)
    return out if alpha is None else np.concatenate([out, alpha], axis=-1)


def bilateral_filter(x, sigma_s, sigma_r):
    """Edge-preserving smoothing: weight = spatial Gaussian x range (intensity-difference) Gaussian."""
    img = x[..., None] if x.ndim == 2 else x
    img = img.astype(np.float32)
    h, w, _ = img.shape
    r = max(1, int(np.ceil(2 * sigma_s)))
    p = np.pad(img, ((r, r), (r, r), (0, 0)), mode="reflect")
    num = np.zeros_like(img)
    den = np.zeros((h, w), dtype=np.float32)
    inv_r = np.float32(1.0 / (2 * sigma_r ** 2))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx > r * r:
                continue
            ws = np.float32(np.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2)))
            s = p[r + dy:r + dy + h, r + dx:r + dx + w]
            diff2 = ((s - img) ** 2).sum(axis=-1)
            wgt = ws * np.exp(-diff2 * inv_r)
            num += wgt[..., None] * s
            den += wgt
    out = (num / den[..., None]).astype(np.float64)
    return out[..., 0] if x.ndim == 2 else out


def perona_malik(u, iterations, kappa, lam, conduction):
    """Anisotropic diffusion: u_t = div( c(|grad u|) grad u ).

    c(d) = exp(-(d/kappa)^2)        favours high-contrast edges, or
    c(d) = 1 / (1 + (d/kappa)^2)    favours wide regions.
    Explicit scheme on the 4-neighbourhood, stable for lam <= 0.25.
    """
    u = u.copy()
    for _ in range(int(iterations)):
        p = np.pad(u, 1, mode="edge")
        d_n = p[:-2, 1:-1] - u
        d_s = p[2:, 1:-1] - u
        d_e = p[1:-1, 2:] - u
        d_w = p[1:-1, :-2] - u
        if conduction.startswith("Exponential"):
            c = [np.exp(-(d / kappa) ** 2) for d in (d_n, d_s, d_e, d_w)]
        else:
            c = [1.0 / (1.0 + (d / kappa) ** 2) for d in (d_n, d_s, d_e, d_w)]
        u = u + lam * (c[0] * d_n + c[1] * d_s + c[2] * d_e + c[3] * d_w)
    return u


# ---------------------------------------------------------------- sharpening / frequency

def unsharp_mask(g, sigma, amount, threshold):
    mask = g - gaussian_blur(g, sigma)
    if threshold > 0:
        mask = np.where(np.abs(mask) < threshold, 0.0, mask)
    return g + amount * mask


def _freq_grid(shape):
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.sqrt(fy ** 2 + fx ** 2) / 0.5          # 1.0 = Nyquist frequency


def _fft_apply(g, transfer):
    """Pad (reflect) to reduce wrap-around artefacts, filter in the frequency domain, crop."""
    h, w = g.shape
    py, px = h // 2, w // 2
    p = np.pad(g, ((py, py), (px, px)), mode="reflect")
    F = np.fft.fft2(p)
    H = transfer(_freq_grid(p.shape))
    out = np.real(np.fft.ifft2(F * H))
    return out[py:py + h, px:px + w]


def lowpass_transfer(D, kind, d0, order):
    if kind == "Ideal":
        return (D <= d0).astype(np.float64)
    if kind == "Gaussian":
        return np.exp(-(D ** 2) / (2 * d0 ** 2))
    return 1.0 / (1.0 + (D / d0) ** (2 * order))     # Butterworth


def frequency_filter(g, kind, mode, cutoff, order, boost):
    lp = lambda D: lowpass_transfer(D, kind, cutoff, order)
    if mode == "Low-pass (smooth)":
        return _fft_apply(g, lp)
    if mode == "High-pass (edges)":
        return robust_rescale(_fft_apply(g, lambda D: 1.0 - lp(D)))
    return _fft_apply(g, lambda D: 1.0 + boost * (1.0 - lp(D)))   # high-frequency emphasis


def homomorphic_filter(g, gamma_low, gamma_high, cutoff, c):
    """I = L * R  ->  ln I = ln L + ln R. Attenuate low frequencies (illumination L),
    boost high frequencies (reflectance R), then exponentiate."""
    log_img = np.log1p(g * 255.0)
    transfer = lambda D: (gamma_high - gamma_low) * (1 - np.exp(-c * D ** 2 / cutoff ** 2)) + gamma_low
    return robust_rescale(np.expm1(_fft_apply(log_img, transfer)))


# ---------------------------------------------------------------- analysis

def sobel_edges(g, sigma):
    gx, gy = sobel(gaussian_blur(g, sigma) if sigma > 0 else g)
    mag = np.hypot(gx, gy)
    top = np.percentile(mag, 99.5)
    return np.clip(mag / (top + EPS), 0, 1)


def canny(g, sigma, low, high):
    """Gaussian smoothing -> Sobel gradients -> non-maximum suppression -> hysteresis."""
    s = gaussian_blur(g, sigma) if sigma > 0 else g
    gx, gy = sobel(s)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    h, w = mag.shape
    p = np.pad(mag, 1)
    sh = lambda dy, dx: p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    d0 = (ang < 22.5) | (ang >= 157.5)
    d45 = (ang >= 22.5) & (ang < 67.5)
    d90 = (ang >= 67.5) & (ang < 112.5)
    n1 = np.select([d0, d45, d90], [sh(0, 1), sh(1, 1), sh(1, 0)], sh(1, -1))
    n2 = np.select([d0, d45, d90], [sh(0, -1), sh(-1, -1), sh(-1, 0)], sh(-1, 1))
    nms = np.where((mag >= n1) & (mag >= n2), mag, 0.0)

    m = nms.max()
    if m <= 0:
        return np.zeros_like(g)
    strong = nms >= high * m
    weak = nms >= low * m
    edges = strong
    for _ in range(5000):                         # grow strong edges along connected weak pixels
        grown = dilate_bool(edges) & weak
        if np.array_equal(grown, edges):
            break
        edges = grown
    return edges.astype(np.float64)


def otsu_threshold(g, bins=256):
    """Choose t maximising the between-class variance  w0 w1 (mu0 - mu1)^2."""
    q = quantize(g, bins)
    prob = np.bincount(q.ravel(), minlength=bins) / q.size
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(bins))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b2 = np.nan_to_num(sigma_b2)
    k = int(np.argmax(sigma_b2))
    return k / (bins - 1)


def morphology(g, op, shape, radius):
    fp = footprint(shape, int(radius))
    erode = lambda a: rank_filter(a, fp, np.minimum)
    dilate = lambda a: rank_filter(a, fp, np.maximum)
    if op == "Erosion":
        return erode(g)
    if op == "Dilation":
        return dilate(g)
    if op == "Opening":
        return dilate(erode(g))
    if op == "Closing":
        return erode(dilate(g))
    if op == "Gradient":
        out = dilate(g) - erode(g)
    elif op == "Top-hat":
        out = g - dilate(erode(g))
    else:  # Black-hat
        out = erode(dilate(g)) - g
    return out / max(out.max(), EPS)


# ---------------------------------------------------------------- creative

def pencil_sketch(g, sigma):
    """Colour-dodge blend of the image with its blurred negative."""
    blurred_neg = gaussian_blur(1.0 - g, sigma)
    return np.clip(g / np.maximum(1.0 - blurred_neg, 1e-3), 0, 1)


def cartoon(x, levels, passes, edge_width):
    rgb, alpha = split_alpha(x)
    smooth = rgb
    for _ in range(int(passes)):
        smooth = bilateral_filter(smooth, 2.0, 0.08)
    flat = np.round(smooth * (levels - 1)) / (levels - 1)          # colour quantisation
    edges = canny(to_gray(rgb), 1.5, 0.08, 0.2) > 0
    for _ in range(int(edge_width) - 1):
        edges = dilate_bool(edges)
    out = flat * (~edges if flat.ndim == 2 else ~edges[..., None])
    return out if alpha is None else np.concatenate([out, alpha], axis=-1)


# =============================================================================
# 3. Quality metrics (to show the improvement objectively)
# =============================================================================

def entropy_bits(g):
    p = np.bincount(quantize(g).ravel(), minlength=256) / g.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def sharpness(g):
    gx, gy = sobel(g)
    return float(np.hypot(gx, gy).mean())


def grain(g):
    """Mean high-frequency energy |g - blur(g)|: how much fine grain / noise the image has."""
    return float(np.abs(g - gaussian_blur(g, 1.0)).mean())


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


# =============================================================================
# 4. Operation table: name -> parameters, help text, implementation
# =============================================================================

def F(key, label, lo, hi, default, step=0.1, decimals=2):
    return dict(key=key, label=label, kind="float", lo=lo, hi=hi, default=default, step=step, decimals=decimals)


def I(key, label, lo, hi, default, step=1):
    return dict(key=key, label=label, kind="int", lo=lo, hi=hi, default=default, step=step)


def C(key, label, options, default=None):
    return dict(key=key, label=label, kind="choice", options=options, default=default or options[0])


def B(key, label, default=False):
    return dict(key=key, label=label, kind="bool", default=default)


def _op_gamma(x, p):
    out, used = gamma_correction(x, p["gamma"], p["auto"])
    p["_note"] = f"gamma used: {used:.2f}"
    return out


def _op_otsu(x, p):
    g = to_gray(split_alpha(x)[0])
    t = otsu_threshold(g)
    p["_note"] = f"Otsu threshold: {t:.3f} ({t * 255:.0f}/255)"
    b = g > t
    return (~b if p["invert"] else b).astype(np.float64)


def _op_freq(x, p):
    f = lambda g: frequency_filter(g, p["kind"], p["mode"], p["cutoff"], p["order"], p["boost"])
    if p["mode"].startswith("Low"):
        return per_channel(f, x)
    if p["mode"].startswith("High-pass"):
        return f(to_gray(split_alpha(x)[0]))
    return on_luminance(f, x)


OPERATIONS = {
    # ------------------------------------------------------------ Contrast
    "Auto Contrast Stretch": dict(
        group="Contrast",
        help="Linear stretch so that the darkest/brightest x % of pixels map to black/white.",
        params=[F("low", "Clip dark tail (%)", 0, 20, 1.0), F("high", "Clip bright tail (%)", 0, 20, 1.0)],
        run=lambda x, p: auto_contrast(x, p["low"], p["high"])),
    "Histogram Equalization": dict(
        group="Contrast",
        help="Global equalisation: maps intensities through the image's own CDF to flatten the histogram. "
             "Colour images are processed on luminance only.",
        params=[],
        run=lambda x, p: on_luminance(histogram_equalization, x)),
    "CLAHE (Adaptive Equalization)": dict(
        group="Contrast",
        help="Contrast Limited Adaptive Histogram Equalization: per-tile equalisation with a clip limit "
             "against noise amplification, blended bilinearly between tiles.",
        params=[I("tiles", "Tiles per side", 1, 32, 8), F("clip", "Clip limit (x mean bin)", 0, 20, 3.0, 0.5, 1)],
        run=lambda x, p: on_luminance(lambda g: clahe(g, p["tiles"], p["clip"]), x)),
    "Gamma Correction": dict(
        group="Contrast",
        help="Power law s = r^gamma. gamma < 1 brightens dark areas, gamma > 1 darkens. "
             "'Auto' picks gamma so the mean brightness becomes 0.5.",
        params=[F("gamma", "Gamma", 0.05, 5.0, 0.6, 0.05), B("auto", "Auto gamma", False)],
        run=_op_gamma),
    # ------------------------------------------------------------ Denoise
    "Add Noise (demo input)": dict(
        group="Denoise",
        help="Adds Gaussian and/or salt-and-pepper noise. Then tick 'Chain' and run a denoiser: "
             "the PSNR against the clean original is reported.",
        params=[F("sigma", "Gaussian sigma (0-255)", 0, 100, 20, 1, 1),
                F("sp", "Salt & pepper fraction", 0, 0.5, 0.0, 0.01, 2), I("seed", "Random seed", 0, 9999, 0)],
        run=lambda x, p: add_noise(x, p["sigma"] / 255.0, p["sp"], p["seed"])),
    "Gaussian Blur": dict(
        group="Denoise",
        help="Separable Gaussian convolution (two 1-D passes).",
        params=[F("sigma", "Sigma (px)", 0.1, 25, 1.5)],
        run=lambda x, p: per_channel(lambda g: gaussian_blur(g, p["sigma"]), x)),
    "Median Filter": dict(
        group="Denoise",
        help="Replaces each pixel by the median of its window. Excellent against salt-and-pepper noise.",
        params=[I("size", "Window size (odd)", 3, 15, 3, 2)],
        run=lambda x, p: per_channel(lambda g: median_filter(g, p["size"]), x)),
    "Bilateral Filter": dict(
        group="Denoise",
        help="Edge-preserving smoothing: neighbours are weighted by distance AND by intensity similarity.",
        params=[F("sigma_s", "Spatial sigma (px)", 0.5, 8, 2.0, 0.5, 1),
                F("sigma_r", "Range sigma (0-255)", 1, 150, 50, 1, 0)],
        run=lambda x, p: (lambda rgb, a: rgb if a is None else np.concatenate([rgb, a], -1))(
            bilateral_filter(split_alpha(x)[0], p["sigma_s"], p["sigma_r"] / 255.0), split_alpha(x)[1])),
    "Anisotropic Diffusion (Perona-Malik)": dict(
        group="Denoise",
        help="Heat diffusion that stops at edges: smooths flat regions, keeps boundaries sharp.",
        params=[I("iters", "Iterations", 1, 200, 15), F("kappa", "Kappa / edge threshold (0-255)", 1, 150, 15, 1, 0),
                F("lam", "Lambda / step (<= 0.25)", 0.01, 0.25, 0.2, 0.01),
                C("cond", "Conduction function", ["Exponential (edges)", "Rational (regions)"], "Rational (regions)")],
        run=lambda x, p: per_channel(lambda g: perona_malik(g, p["iters"], p["kappa"] / 255.0, p["lam"], p["cond"]), x)),
    # ------------------------------------------------------------ Sharpen / frequency
    "Unsharp Masking": dict(
        group="Sharpen",
        help="sharp = image + amount x (image - blurred). Applied to luminance to avoid colour fringes.",
        params=[F("sigma", "Blur sigma (px)", 0.3, 10, 1.5), F("amount", "Amount", 0, 5, 1.0),
                F("thr", "Threshold (0-255)", 0, 50, 0, 1, 0)],
        run=lambda x, p: on_luminance(lambda g: unsharp_mask(g, p["sigma"], p["amount"], p["thr"] / 255.0), x)),
    "Frequency Filter (FFT)": dict(
        group="Sharpen",
        help="Filtering in the Fourier domain: G(u,v) = H(u,v) F(u,v). Cutoff is relative to the Nyquist "
             "frequency. High-boost = 1 + k * high-pass (sharpening).",
        params=[C("mode", "Mode", ["High-boost (sharpen)", "Low-pass (smooth)", "High-pass (edges)"]),
                C("kind", "Filter shape", ["Butterworth", "Gaussian", "Ideal"]),
                F("cutoff", "Cutoff D0 (0-1)", 0.01, 1.0, 0.15, 0.01),
                I("order", "Butterworth order n", 1, 10, 2), F("boost", "Boost k (high-boost)", 0, 5, 1.5)],
        run=_op_freq),
    "Homomorphic Filter": dict(
        group="Sharpen",
        help="Separates illumination (low freq.) from reflectance (high freq.) in the log domain: "
             "evens out uneven lighting and boosts local detail.",
        params=[F("gl", "gamma_L (illumination)", 0.1, 1.0, 0.5, 0.05), F("gh", "gamma_H (detail)", 1.0, 4.0, 1.8, 0.1),
                F("cutoff", "Cutoff D0 (0-1)", 0.01, 1.0, 0.08, 0.01), F("c", "Slope c", 0.1, 5, 1.0)],
        run=lambda x, p: on_luminance(lambda g: homomorphic_filter(g, p["gl"], p["gh"], p["cutoff"], p["c"]), x)),
    # ------------------------------------------------------------ Analysis
    "Sobel Edges": dict(
        group="Analysis",
        help="Gradient magnitude |G| = sqrt(Gx^2 + Gy^2) from the Sobel kernels.",
        params=[F("sigma", "Pre-smoothing sigma (0 = off)", 0, 5, 0.0)],
        run=lambda x, p: sobel_edges(to_gray(split_alpha(x)[0]), p["sigma"])),
    "Canny Edges": dict(
        group="Analysis",
        help="Gaussian smoothing, Sobel gradient, non-maximum suppression and hysteresis thresholding "
             "(thresholds as a fraction of the strongest edge).",
        params=[F("sigma", "Sigma (px)", 0.3, 6, 1.4), F("low", "Low threshold", 0.01, 0.9, 0.08, 0.01),
                F("high", "High threshold", 0.02, 1.0, 0.2, 0.01)],
        run=lambda x, p: canny(to_gray(split_alpha(x)[0]), p["sigma"], p["low"], min(1.0, max(p["high"], p["low"])))),
    "Otsu Threshold": dict(
        group="Analysis",
        help="Automatic global threshold that maximises the between-class variance.",
        params=[B("invert", "Invert result")],
        run=_op_otsu),
    "Morphology": dict(
        group="Analysis",
        help="Grey-level erosion / dilation (min / max over a structuring element) and their combinations.",
        params=[C("op", "Operation", ["Opening", "Closing", "Erosion", "Dilation", "Gradient", "Top-hat", "Black-hat"]),
                C("shape", "Structuring element", ["Disk", "Square", "Cross"]), I("radius", "Radius (px)", 1, 15, 2)],
        run=lambda x, p: per_channel(lambda g: morphology(g, p["op"], p["shape"], p["radius"]), x)),
    # ------------------------------------------------------------ Creative
    "Pencil Sketch": dict(
        group="Creative",
        help="Colour-dodge blend of the grey image with its blurred negative.",
        params=[F("sigma", "Blur sigma (px)", 1, 30, 8, 0.5, 1)],
        run=lambda x, p: pencil_sketch(to_gray(split_alpha(x)[0]), p["sigma"])),
    "Cartoon Effect": dict(
        group="Creative",
        help="Combines my own building blocks: bilateral smoothing + colour quantisation + Canny outlines.",
        params=[I("levels", "Colour levels", 2, 16, 6), I("passes", "Smoothing passes", 1, 5, 2),
                I("edge", "Outline width (px)", 1, 3, 1)],
        run=lambda x, p: cartoon(x, p["levels"], p["passes"], p["edge"])),
}


# =============================================================================
# 5. User interface
# =============================================================================

class OperationParamsWidget(QWidget):
    """Builds the parameter form for one operation from its specification."""

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        help_label = QLabel(spec["help"])
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(help_label)

        form = QFormLayout()
        self._getters = {}
        for p in spec["params"]:
            if p["kind"] == "float":
                w = QDoubleSpinBox()
                w.setDecimals(p["decimals"])
                w.setRange(p["lo"], p["hi"])
                w.setSingleStep(p["step"])
                w.setValue(p["default"])
                self._getters[p["key"]] = w.value
            elif p["kind"] == "int":
                w = QSpinBox()
                w.setRange(p["lo"], p["hi"])
                w.setSingleStep(p["step"])
                w.setValue(p["default"])
                self._getters[p["key"]] = w.value
            elif p["kind"] == "choice":
                w = QComboBox()
                w.addItems(p["options"])
                w.setCurrentText(p["default"])
                self._getters[p["key"]] = w.currentText
            else:
                w = QCheckBox()
                w.setChecked(p["default"])
                self._getters[p["key"]] = w.isChecked
            form.addRow(p["label"], w)
        if not spec["params"]:
            form.addRow(QLabel("This operation has no parameters."))
        layout.addLayout(form)
        layout.addStretch()

    def get_params(self) -> dict:
        return {k: get() for k, get in self._getters.items()}


class ZiqiaoTangControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<h3>{MODULE_DISPLAY_NAME}</h3>"))
        layout.addWidget(QLabel("Operation:"))

        self.operation_selector = QComboBox()
        self.params_stack = QStackedWidget()
        group = None
        for name, spec in OPERATIONS.items():
            if spec["group"] != group:
                if group is not None:
                    self.operation_selector.insertSeparator(self.operation_selector.count())
                group = spec["group"]
            widget = OperationParamsWidget(spec)
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(f"{name}", name)
        layout.addWidget(self.operation_selector)
        layout.addWidget(self.params_stack)

        self.chain_checkbox = QCheckBox("Chain: apply to previous result")
        self.chain_checkbox.setToolTip("Unticked: every operation starts from the original image (app default).")
        layout.addWidget(self.chain_checkbox)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        self.metrics_label = QLabel("Load an image, pick an operation and press Apply.")
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mono = QFont()
        mono.setFamilies(["Menlo", "Consolas", "DejaVu Sans Mono", "Courier New"])
        mono.setStyleHint(QFont.TypeWriter)
        self.metrics_label.setFont(mono)
        layout.addWidget(self.metrics_label)
        layout.addStretch()

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentIndexChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        name = self.operation_selector.currentData()
        params = self.param_widgets[name].get_params()
        params["operation"] = name
        params["chain"] = self.chain_checkbox.isChecked()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.process_requested.emit(params)
        finally:
            QApplication.restoreOverrideCursor()

    def _on_operation_changed(self, _index):
        name = self.operation_selector.currentData()
        if name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[name])

    def show_text(self, text):
        self.metrics_label.setText(text)


# =============================================================================
# 6. The module class (the app looks for a subclass of IImageModule)
# =============================================================================

class ZiqiaoTangImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None
        self._last_key = None
        self._last_result = None
        self._chain_step = 0

    def get_name(self) -> str:
        return MODULE_DISPLAY_NAME

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = ZiqiaoTangControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def _status(self, text):
        print(text)
        if self._controls_widget is not None:
            self._controls_widget.show_text(text)

    # ------------------------------------------------------------ loading
    @staticmethod
    def _read(file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".heic", ".heif"):
            raise ValueError("HEIC photos are not supported: export as JPEG or PNG first "
                             "(Preview > File > Export).")
        try:
            from PIL import Image, ImageOps
            with Image.open(file_path) as im:
                im = ImageOps.exif_transpose(im)          # phone photos: respect the rotation flag
                if im.mode in ("P", "PA"):
                    im = im.convert("RGBA" if (im.mode == "PA" or "transparency" in im.info) else "RGB")
                elif im.mode in ("CMYK", "YCbCr", "LAB", "HSV"):
                    im = im.convert("RGB")
                elif im.mode in ("LA", "1"):
                    im = im.convert("L")
                return np.array(im)
        except Exception:
            return np.asarray(imageio.imread(file_path))

    @staticmethod
    def _downscale(a):
        f = int(np.ceil(max(a.shape[:2]) / MAX_SIDE))
        if f <= 1:
            return a, 1
        h, w = a.shape[0] // f * f, a.shape[1] // f * f
        b = a[:h, :w].astype(np.float64).reshape(h // f, f, w // f, f, *a.shape[2:]).mean(axis=(1, 3))
        if np.issubdtype(a.dtype, np.integer):
            b = np.rint(b)
        return b.astype(a.dtype), f

    @staticmethod
    def _as_rgb(a):
        """Always hand the viewer an (H, W, 3) image.

        The app only hides old layers when a new file is loaded, and napari 0.10 then fails
        to switch a layer between grey (H, W) and colour (H, W, 3/4) data. Keeping one layout
        avoids that. Grey stays visually identical; transparency is composited over white.
        """
        if a.ndim == 2:
            return np.repeat(a[..., None], 3, axis=-1)
        if a.shape[2] == 4:
            x, scale = to_unit(a)
            alpha = x[..., 3:]
            return from_unit(x[..., :3] * alpha + (1.0 - alpha), a.dtype, scale)
        return a[..., :3]

    def load_image(self, file_path: str):
        try:
            data = self._read(file_path)
            if data.ndim == 3 and data.shape[2] == 1:
                data = data[..., 0]
            elif data.ndim == 3 and data.shape[2] == 2:
                data = data[..., 0]
            elif data.ndim == 3 and data.shape[0] in (3, 4) and data.shape[2] > 4:
                data = np.moveaxis(data, 0, -1)
            if data.ndim not in (2, 3):
                raise ValueError(f"unsupported image shape {data.shape}")
            data, factor = self._downscale(data)
            data = self._as_rgb(data)

            metadata = {"name": os.path.basename(file_path)}
            # Fixed display range: napari would otherwise stretch each image to its own min/max,
            # which hides any contrast enhancement in the side-by-side view.
            if data.dtype == np.uint8:
                metadata["contrast_limits"] = (0, 255)
            elif np.issubdtype(data.dtype, np.integer):
                metadata["contrast_limits"] = (0, int(data.max()) or 1)

            self._last_key, self._last_result, self._chain_step = None, None, 0
            note = f" (downscaled {factor}x for speed)" if factor > 1 else ""
            self._status(f"Loaded {metadata['name']}: {data.shape}, {data.dtype}{note}")
            return True, data, metadata, None
        except Exception as e:
            self._status(f"Could not load {os.path.basename(file_path)}: {e}")
            return False, None, {}, None

    # ------------------------------------------------------------ processing
    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        name = params.get("operation")
        spec = OPERATIONS.get(name)
        if spec is None:
            return image_data

        key = (metadata.get("name"), image_data.shape, str(image_data.dtype))
        chained = bool(params.get("chain")) and self._last_key == key and self._last_result is not None
        source = self._last_result if chained else image_data
        step = self._chain_step + 1 if chained else 1

        try:
            t0 = time.perf_counter()
            x_in, scale = to_unit(source)
            y = spec["run"](x_in, params)
            y = match_shape(np.asarray(y, dtype=np.float64), x_in)
            result = from_unit(y, image_data.dtype, scale)
            elapsed = time.perf_counter() - t0
        except Exception as e:
            self._status(f"{name} failed: {e}")
            return source

        self._last_key, self._last_result, self._chain_step = key, result, step
        self._status(self._report(name, image_data, source, result, elapsed, chained, step, params.get("_note"),
                                  show_psnr=spec["group"] == "Denoise" and not name.startswith("Add Noise")))
        return result

    @staticmethod
    def _report(name, original, source, result, elapsed, chained, step, note, show_psnr=False):
        g_orig = to_gray(split_alpha(to_unit(original)[0])[0])
        g_in = to_gray(split_alpha(to_unit(source)[0])[0])
        g_out = to_gray(split_alpha(to_unit(result)[0])[0])
        lines = [name,
                 f"time: {elapsed:.2f} s",
                 f"input: {'previous result (step ' + str(step) + ')' if chained else 'original'}",
                 "",
                 "metric            before -> after",
                 f"RMS contrast      {g_in.std():.3f} -> {g_out.std():.3f}",
                 f"Entropy (bits)    {entropy_bits(g_in):.2f} -> {entropy_bits(g_out):.2f}",
                 f"Sharpness |grad|  {sharpness(g_in):.3f} -> {sharpness(g_out):.3f}",
                 f"Grain (high-freq) {grain(g_in):.4f} -> {grain(g_out):.4f}",
                 f"Mean brightness   {g_in.mean():.3f} -> {g_out.mean():.3f}"]
        if show_psnr and chained and g_orig.shape == g_in.shape:   # PSNR only makes sense for denoising
            lines.append(f"PSNR vs original  {psnr(g_orig, g_in):.2f} -> {psnr(g_orig, g_out):.2f} dB")
        if note:
            lines += ["", note]
        return "\n".join(lines)
