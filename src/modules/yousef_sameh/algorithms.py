"""
Image processing algorithms of the Yousef Sameh module.

This file contains only the maths (NumPy, with SciPy and scikit-image where they fit) and no
user interface, so every algorithm can be used and unit-tested on its own:

    from modules.yousef_sameh import algorithms
    result, info = algorithms.run(algorithms.op_negative, image)

Every operation has the signature op_xxx(unit, params, ctx) -> unit where
    unit   : the image as floats in [0, 1] (see to_unit / from_unit)
    params : dict with the operation's settings
    ctx    : dict with 'dtype', 'n_bits' and an 'info' list the operation can write messages to
"""
import numpy as np
from scipy import ndimage
from scipy import fft as sp_fft
from skimage import color as sk_color
from skimage import feature as sk_feature


# =====================================================================================
# Helper functions (data type handling and channel handling)
# =====================================================================================

# Luminance weights (ITU-R BT.709), the same ones skimage.color.rgb2gray uses
LUMA_WEIGHTS = np.array([0.2125, 0.7154, 0.0721])


def is_color(data: np.ndarray) -> bool:
    """True for RGB (H, W, 3) and RGBA (H, W, 4) images."""
    return data.ndim == 3 and data.shape[-1] in (3, 4)


def _value_range(data: np.ndarray):
    """Returns (low, high): the values that stand for black and white for this data type."""
    if data.dtype == bool:
        return 0.0, 1.0
    if np.issubdtype(data.dtype, np.unsignedinteger):
        return 0.0, float(np.iinfo(data.dtype).max)          # uint8 -> (0, 255)
    low, high = float(np.min(data)), float(np.max(data))
    if np.issubdtype(data.dtype, np.floating) and low >= 0.0 and high <= 1.0:
        return 0.0, 1.0                                      # float image already in [0, 1]
    if high <= low:
        high = low + 1.0
    return low, high


def to_unit(data: np.ndarray):
    """Converts an image to float64 values in [0, 1]. Also returns the range used."""
    low, high = _value_range(data)
    return (data.astype(np.float64) - low) / (high - low), low, high


def from_unit(unit: np.ndarray, dtype, low: float, high: float) -> np.ndarray:
    """Converts [0, 1] floats back to the original data type (values are clipped first)."""
    out = np.clip(unit, 0.0, 1.0) * (high - low) + low
    if dtype == bool:
        return out >= 0.5
    if np.issubdtype(dtype, np.integer):
        return np.rint(out).astype(dtype)
    return out.astype(dtype)


def _rescale(x: np.ndarray) -> np.ndarray:
    """Min-max normalisation to [0, 1], used to make difference images visible."""
    low, high = float(np.min(x)), float(np.max(x))
    if high <= low:
        return np.zeros_like(x, dtype=np.float64)
    return (x - low) / (high - low)


def _map_channels(unit: np.ndarray, fn, include_alpha: bool = False) -> np.ndarray:
    """Applies fn to every 2-D plane of the image.

    Grayscale -> fn(image). RGB/RGBA -> fn on R, G and B (alpha is kept unchanged unless
    include_alpha is True). A stack of slices (Z, H, W) -> fn on every slice.
    """
    if unit.ndim == 2:
        return fn(unit)
    if is_color(unit):
        planes = []
        for i in range(unit.shape[-1]):
            if i < 3 or include_alpha:
                planes.append(fn(unit[..., i]))
            else:
                planes.append(unit[..., i])
        return np.stack(planes, axis=-1)
    if unit.ndim == 3:
        return np.stack([fn(s) for s in unit], axis=0)
    raise ValueError(f"Unsupported image shape {unit.shape}")


def _map_gray(unit: np.ndarray, fn) -> np.ndarray:
    """Applies fn to the grayscale version of the image.

    For colour images the grayscale result is copied into R, G and B (alpha is kept) so the
    output keeps the same shape as the input, which keeps the viewer happy.
    """
    if unit.ndim == 2:
        return fn(unit)
    if is_color(unit):
        gray_result = fn(unit[..., :3] @ LUMA_WEIGHTS)
        out = np.repeat(gray_result[..., np.newaxis], 3, axis=-1)
        if unit.shape[-1] == 4:
            out = np.concatenate([out, unit[..., 3:4]], axis=-1)
        return out
    if unit.ndim == 3:
        return np.stack([fn(s) for s in unit], axis=0)
    raise ValueError(f"Unsupported image shape {unit.shape}")


def _split_rgb(unit: np.ndarray):
    """Returns (rgb, alpha) for the colour tools. A grayscale image becomes RGB by copying
    the gray value into R, G and B. alpha is None when the image has no alpha channel."""
    if is_color(unit):
        return unit[..., :3], (unit[..., 3] if unit.shape[-1] == 4 else None)
    return np.repeat(unit[..., np.newaxis], 3, axis=-1), None


def _join_rgb(rgb: np.ndarray, alpha) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    if alpha is None:
        return rgb
    return np.concatenate([rgb, alpha[..., np.newaxis]], axis=-1)


def _rgb01(colour) -> np.ndarray:
    """(r, g, b) with values 0..255 -> numpy array with values 0..1."""
    return np.asarray(colour, dtype=np.float64)[:3] / 255.0


def _hex(colour01) -> str:
    r, g, b = (int(round(v * 255)) for v in colour01)
    return f"#{r:02X}{g:02X}{b:02X}"


def _odd(value) -> int:
    """Kernel sizes must be odd (3, 5, 7, ...)."""
    size = max(1, int(value))
    return size if size % 2 == 1 else size + 1


def _to_levels(gray: np.ndarray) -> np.ndarray:
    """[0, 1] floats -> integer gray levels 0..255 (L = 256)."""
    return np.clip(np.rint(gray * 255.0), 0, 255).astype(np.int64)


# =====================================================================================
# 1. Intensity transformations
# =====================================================================================

def op_negative(u, p, ctx):
    ctx['info'].append("s = (L - 1) - r")
    return _map_channels(u, lambda c: 1.0 - c)


def op_log(u, p, ctx):
    # s = c * log(1 + r), with c chosen so that the brightest input maps to L - 1
    r_max = float(np.max(u[..., :3] if is_color(u) else u)) * 255.0
    if r_max <= 0:
        ctx['info'].append("Image is completely black - nothing to do")
        return u
    c = 255.0 / np.log1p(r_max)
    ctx['info'].append(f"s = c·log(1 + r), c = {c:.2f}")
    return _map_channels(u, lambda ch: c * np.log1p(ch * 255.0) / 255.0)


def op_gamma(u, p, ctx):
    gamma = float(p['gamma'])
    ctx['info'].append(f"s = r^γ with γ = {gamma:g} ({'darker' if gamma > 1 else 'brighter' if gamma < 1 else 'no change'})")
    return _map_channels(u, lambda c: np.power(c, gamma))


def op_contrast_stretch(u, p, ctx):
    new_min, new_max = float(p['new_min']) / 255.0, float(p['new_max']) / 255.0
    channels = u[..., :3] if is_color(u) else u          # same mapping for R, G and B
    r_min, r_max = float(np.min(channels)), float(np.max(channels))
    if r_max <= r_min:
        ctx['info'].append("Image is flat (one intensity only) - returned unchanged")
        return u
    ctx['info'].append(f"Input range [{r_min * 255:.0f}, {r_max * 255:.0f}] → "
                       f"[{new_min * 255:.0f}, {new_max * 255:.0f}]")
    low, high = min(new_min, new_max), max(new_min, new_max)
    return _map_channels(u, lambda c: np.clip((c - r_min) * (new_max - new_min) / (r_max - r_min) + new_min,
                                              low, high))


def _equalize(gray: np.ndarray) -> np.ndarray:
    """Histogram equalization: s_k = (L - 1) * sum_{j <= k} p_r(r_j), i.e. the CDF."""
    levels = _to_levels(gray)
    hist = np.bincount(levels.ravel(), minlength=256)
    cdf = np.cumsum(hist) / levels.size
    return cdf[levels]


def op_hist_eq(u, p, ctx):
    if is_color(u):
        # Equalize only the brightness (V of HSV) so the colours do not shift
        hsv = sk_color.rgb2hsv(u[..., :3])
        hsv[..., 2] = _equalize(hsv[..., 2])
        rgb = sk_color.hsv2rgb(hsv)
        ctx['info'].append("Equalized the brightness (V channel of HSV)")
        if u.shape[-1] == 4:
            return np.concatenate([rgb, u[..., 3:4]], axis=-1)
        return rgb
    ctx['info'].append("Mapped each gray level through the cumulative histogram")
    return _map_channels(u, _equalize)


def otsu_threshold(gray: np.ndarray) -> float:
    """Otsu's method on 256 gray levels: pick k that maximises the between-class variance

        sigma_B^2(k) = (m_G * P1(k) - m(k))^2 / (P1(k) * (1 - P1(k)))
    """
    hist = np.bincount(_to_levels(gray).ravel(), minlength=256).astype(np.float64)
    prob = hist / hist.sum()
    p1 = np.cumsum(prob)                       # probability of class 1 (levels 0..k)
    m = np.cumsum(prob * np.arange(256))       # cumulative mean up to level k
    m_g = m[-1]                                # global mean
    denominator = p1 * (1.0 - p1)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_b = np.where(denominator > 0, (m_g * p1 - m) ** 2 / denominator, 0.0)
    best = np.flatnonzero(sigma_b == sigma_b.max())
    return float(best.mean())                  # if several k are best, take their average


def op_threshold(u, p, ctx):
    method = p['method']
    invert = bool(p['invert'])

    def fn(gray):
        t = otsu_threshold(gray) if method.startswith("Otsu") else float(p['threshold'])
        ctx['info'].append(f"Threshold T = {t:.1f}" + (" (chosen by Otsu)" if method.startswith("Otsu") else ""))
        binary = _to_levels(gray) > t          # g(x, y) = 1 if f(x, y) > T else 0
        if invert:
            binary = ~binary
        return binary.astype(np.float64)

    return _map_gray(u, fn)


def op_bitplane(u, p, ctx):
    n_bits = ctx['n_bits']
    bit = min(int(p['bit']), n_bits - 1)
    ctx['info'].append(f"Showing bit {bit} of {n_bits} "
                       f"({'most' if bit == n_bits - 1 else 'least' if bit == 0 else 'middle'} significant)")

    def fn(gray):
        levels = np.rint(gray * (2 ** n_bits - 1)).astype(np.int64)
        return ((levels >> bit) & 1).astype(np.float64)

    return _map_gray(u, fn)


# =====================================================================================
# 2. Colour tools (grayscale input becomes RGB so it can be coloured)
# =====================================================================================

def op_hsv_adjust(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    hsv = sk_color.rgb2hsv(rgb)
    hsv[..., 0] = (hsv[..., 0] + float(p['hue']) / 360.0) % 1.0           # rotate the colour wheel
    hsv[..., 1] = np.clip(hsv[..., 1] * float(p['saturation']) / 100.0, 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * float(p['brightness']) / 100.0, 0.0, 1.0)
    if not is_color(u):
        ctx['info'].append("Grayscale image: hue and saturation have no colour to change - try Colourize")
    ctx['info'].append(f"Hue {float(p['hue']):+g}°, saturation {p['saturation']:g}%, brightness {p['brightness']:g}%")
    return _join_rgb(sk_color.hsv2rgb(hsv), alpha)


def op_rgb_adjust(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    factors = np.array([p['red'], p['green'], p['blue']], dtype=np.float64) / 100.0
    ctx['info'].append(f"R × {factors[0]:.2f}, G × {factors[1]:.2f}, B × {factors[2]:.2f}")
    return _join_rgb(rgb * factors, alpha)


def op_replace_colour(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    source, target = _rgb01(p['from_colour']), _rgb01(p['to_colour'])
    tolerance = float(p['tolerance']) / 255.0
    distance = np.sqrt(np.sum((rgb - source) ** 2, axis=-1))     # Euclidean distance in RGB
    mask = distance <= tolerance
    if alpha is not None:
        mask &= alpha > 0                                        # ignore invisible pixels
    out = rgb.copy()
    if p['keep_shading']:
        out[mask] = rgb[mask] + (target - source)                # shift: keeps the texture
    else:
        out[mask] = target                                       # flat fill
    ctx['info'].append(f"Changed {int(mask.sum()):,} pixels ({100.0 * mask.mean():.1f}%) "
                       f"from {_hex(source)} to {_hex(target)}")
    return _join_rgb(out, alpha)


def op_colourize(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    luminance = rgb @ LUMA_WEIGHTS
    dark, bright = _rgb01(p['dark_colour']), _rgb01(p['bright_colour'])
    ctx['info'].append(f"Black → {_hex(dark)}, white → {_hex(bright)}, everything between is mixed")
    return _join_rgb(dark + luminance[..., np.newaxis] * (bright - dark), alpha)


def _colour_map(name: str, t: np.ndarray) -> np.ndarray:
    """Maps values t in [0, 1] to RGB colours."""
    if name == "Jet":
        return np.stack([np.clip(1.5 - np.abs(4 * t - 3), 0, 1),
                         np.clip(1.5 - np.abs(4 * t - 2), 0, 1),
                         np.clip(1.5 - np.abs(4 * t - 1), 0, 1)], axis=-1)
    if name == "Hot":
        return np.stack([np.clip(3 * t, 0, 1), np.clip(3 * t - 1, 0, 1), np.clip(3 * t - 2, 0, 1)], axis=-1)
    if name == "Cool":
        return np.stack([t, 1 - t, np.ones_like(t)], axis=-1)
    hsv = np.stack([(1 - t) * 2 / 3, np.ones_like(t), np.ones_like(t)], axis=-1)   # Rainbow
    return sk_color.hsv2rgb(hsv)


def op_pseudocolour(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    t = np.clip(rgb @ LUMA_WEIGHTS, 0.0, 1.0)
    levels = int(p['levels'])
    if levels >= 2:                                   # intensity slicing
        t = np.minimum(np.floor(t * levels), levels - 1) / (levels - 1)
        ctx['info'].append(f"Intensity slicing into {levels} colour levels")
    ctx['info'].append(f"{p['colormap']} colour map: dark pixels get the low end, bright the high end")
    return _join_rgb(_colour_map(p['colormap'], t), alpha)


SEPIA = np.array([[0.393, 0.769, 0.189],
                  [0.349, 0.686, 0.168],
                  [0.272, 0.534, 0.131]])


def op_channels(u, p, ctx):
    rgb, alpha = _split_rgb(u)
    mode = p['mode']
    if mode == "Grayscale":
        out = np.repeat((rgb @ LUMA_WEIGHTS)[..., np.newaxis], 3, axis=-1)
        ctx['info'].append("Gray = 0.2125 R + 0.7154 G + 0.0721 B")
    elif mode in ("Red only", "Green only", "Blue only"):
        index = ("Red only", "Green only", "Blue only").index(mode)
        out = np.zeros_like(rgb)
        out[..., index] = rgb[..., index]
        ctx['info'].append(f"Kept only the {mode.split()[0].lower()} channel")
    elif mode == "Swap red and blue":
        out = rgb[..., ::-1]
        ctx['info'].append("RGB → BGR")
    else:
        out = rgb @ SEPIA.T
        ctx['info'].append("Sepia: each new channel is a weighted sum of R, G and B")
    return _join_rgb(out, alpha)


# =====================================================================================
# 3. Spatial filtering
# =====================================================================================

LAPLACIAN_4 = np.array([[0, 1, 0],
                        [1, -4, 1],
                        [0, 1, 0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[1, 1, 1],
                        [1, -8, 1],
                        [1, 1, 1]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float64)
ROBERTS_1 = np.array([[1, 0],
                      [0, -1]], dtype=np.float64)
ROBERTS_2 = np.array([[0, 1],
                      [-1, 0]], dtype=np.float64)


def op_mean(u, p, ctx):
    k = _odd(p['size'])
    ctx['info'].append(f"{k}×{k} box kernel, every weight = 1/{k * k}")
    return _map_channels(u, lambda c: ndimage.uniform_filter(c, size=k, mode='reflect'))


def op_gaussian(u, p, ctx):
    sigma = float(p['sigma'])
    ctx['info'].append(f"σ = {sigma:g} (kernel reaches about {int(np.ceil(4 * sigma))} px each side)")
    return _map_channels(u, lambda c: ndimage.gaussian_filter(c, sigma=sigma, mode='reflect'))


def op_median(u, p, ctx):
    k = _odd(p['size'])
    ctx['info'].append(f"{k}×{k} neighbourhood, each pixel replaced by the median")
    if ctx['dtype'] == np.uint8:
        # Working on the 8-bit values directly is exact and much faster
        return _map_channels(u, lambda c: ndimage.median_filter(_to_levels(c).astype(np.uint8),
                                                                size=k, mode='reflect') / 255.0)
    return _map_channels(u, lambda c: ndimage.median_filter(c, size=k, mode='reflect'))


def op_laplacian(u, p, ctx):
    kernel = LAPLACIAN_8 if p['kernel'].startswith("8") else LAPLACIAN_4
    strength = float(p['strength'])
    if p['show_laplacian']:
        ctx['info'].append("Showing ∇²f itself (rescaled so it is visible)")
        return _map_gray(u, lambda g: _rescale(ndimage.convolve(g, kernel, mode='reflect')))
    # The centre coefficient is negative, so we subtract: g = f - c·∇²f
    ctx['info'].append(f"g = f - c·∇²f with c = {strength:g}")
    return _map_channels(u, lambda c: c - strength * ndimage.convolve(c, kernel, mode='reflect'))


def op_unsharp(u, p, ctx):
    sigma, k = float(p['sigma']), float(p['amount'])
    ctx['info'].append(f"g = f + k·(f - blurred f), k = {k:g}"
                       + (" (high-boost)" if k > 1 else " (unsharp masking)" if k == 1 else ""))
    return _map_channels(u, lambda c: c + k * (c - ndimage.gaussian_filter(c, sigma=sigma, mode='reflect')))


def op_edges(u, p, ctx):
    operator = p['operator']
    threshold = float(p['threshold']) / 100.0

    def fn(gray):
        if operator == "Canny":
            ctx['info'].append(f"Canny with σ = {p['sigma']:g}")
            return sk_feature.canny(gray, sigma=float(p['sigma'])).astype(np.float64)
        if operator == "Roberts":
            gx = ndimage.convolve(gray, ROBERTS_1, mode='reflect')
            gy = ndimage.convolve(gray, ROBERTS_2, mode='reflect')
        else:
            kx = SOBEL_X if operator == "Sobel" else PREWITT_X
            gx = ndimage.convolve(gray, kx, mode='reflect')
            gy = ndimage.convolve(gray, kx.T, mode='reflect')
        magnitude = np.hypot(gx, gy)            # M(x, y) = sqrt(gx^2 + gy^2)
        magnitude = _rescale(magnitude) if magnitude.max() > 0 else magnitude
        if threshold > 0:
            ctx['info'].append(f"{operator} gradient magnitude, kept edges above {threshold * 100:g}% of max")
            return (magnitude > threshold).astype(np.float64)
        ctx['info'].append(f"{operator} gradient magnitude M = √(gx² + gy²)")
        return magnitude

    return _map_gray(u, fn)


# =====================================================================================
# 4. Frequency domain
# =====================================================================================

def _lowpass_transfer(shape, kind: str, d0: float, order: int) -> np.ndarray:
    """Centred low-pass transfer function H(u, v) for a P x Q spectrum."""
    rows, cols = shape
    du = (np.arange(rows) - rows // 2).astype(np.float32)
    dv = (np.arange(cols) - cols // 2).astype(np.float32)
    dist = np.sqrt(du[:, None] ** 2 + dv[None, :] ** 2)     # D(u, v): distance from centre
    if kind == "Ideal":
        return (dist <= d0).astype(np.float32)
    if kind == "Butterworth":
        with np.errstate(over='ignore'):          # far from the centre H is simply 0
            return (1.0 / (1.0 + (dist / d0) ** (2 * order))).astype(np.float32)
    return np.exp(-(dist ** 2) / (2.0 * d0 ** 2)).astype(np.float32)    # Gaussian


def op_frequency_filter(u, p, ctx):
    kind, band = p['type'], p['band']
    d0, order = max(float(p['cutoff']), 1.0), int(p['order'])
    high_pass = band.startswith("High")
    plane_shape = u.shape[:2] if (u.ndim == 2 or is_color(u)) else u.shape[1:]
    rows, cols = plane_shape
    top, left = rows // 2, cols // 2
    # Padding to P = 2M, Q = 2N avoids wrap-around error. Mirror padding avoids dark borders.
    transfer = _lowpass_transfer((2 * rows, 2 * cols), kind, d0, order)
    if high_pass:
        transfer = 1.0 - transfer

    def fn(c):
        padded = np.pad(c.astype(np.float32), ((top, rows - top), (left, cols - left)), mode='symmetric')
        spectrum = sp_fft.fftshift(sp_fft.fft2(padded, workers=-1))
        result = np.real(sp_fft.ifft2(sp_fft.ifftshift(spectrum * transfer), workers=-1))
        result = result[top:top + rows, left:left + cols].astype(np.float64)
        return _rescale(result) if high_pass else result

    detail = f", order n = {order}" if kind == "Butterworth" else ""
    ctx['info'].append(f"{kind} {band.lower()}, D0 = {d0:g}{detail}, padded to {2 * rows}×{2 * cols}"
                       + (" (result rescaled to be visible)" if high_pass else ""))
    return _map_channels(u, fn)


def op_spectrum(u, p, ctx):
    ctx['info'].append("log(1 + |F(u, v)|), zero frequency in the centre")

    def fn(gray):
        magnitude = np.abs(sp_fft.fftshift(sp_fft.fft2(gray, workers=-1)))
        return _rescale(np.log1p(magnitude))

    return _map_gray(u, fn)


# =====================================================================================
# 5. Morphology
# =====================================================================================

def _structuring_element(shape: str, size: int) -> np.ndarray:
    if shape == "Disk":
        r = size // 2
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        return (x * x + y * y) <= r * r
    return np.ones((size, size), dtype=bool)


def op_morphology(u, p, ctx):
    operation, size = p['morph_op'], _odd(p['size'])
    se = _structuring_element(p['shape'], size)
    ctx['info'].append(f"{operation} with a {size}×{size} {p['shape'].lower()} structuring element")

    def fn(c):
        if operation == "Erosion":
            return ndimage.grey_erosion(c, footprint=se, mode='reflect')
        if operation == "Dilation":
            return ndimage.grey_dilation(c, footprint=se, mode='reflect')
        if operation == "Opening":
            return ndimage.grey_opening(c, footprint=se, mode='reflect')
        if operation == "Closing":
            return ndimage.grey_closing(c, footprint=se, mode='reflect')
        if operation == "Gradient":
            return _rescale(ndimage.grey_dilation(c, footprint=se, mode='reflect')
                            - ndimage.grey_erosion(c, footprint=se, mode='reflect'))
        if operation == "Top-hat":
            return _rescale(c - ndimage.grey_opening(c, footprint=se, mode='reflect'))
        return _rescale(ndimage.grey_closing(c, footprint=se, mode='reflect') - c)   # Black-hat

    return _map_channels(u, fn)


# =====================================================================================
# 6. Noise and geometry
# =====================================================================================

def op_noise(u, p, ctx):
    rng = np.random.default_rng()
    if p['type'] == "Gaussian":
        sigma = float(p['sigma']) / 255.0
        ctx['info'].append(f"Added Gaussian noise, σ = {p['sigma']:g} gray levels")
        return _map_channels(u, lambda c: c + rng.normal(0.0, sigma, c.shape))

    density = float(p['density']) / 100.0
    ctx['info'].append(f"Salt & pepper on {p['density']:g}% of the pixels - try the median filter next")
    shared = None
    if is_color(u):                      # same pixels in R, G and B -> real black / white dots
        draw = rng.random(u.shape[:2])
        shared = (draw < density / 2, (draw >= density / 2) & (draw < density))

    def fn(c):
        if shared is None:
            draw = rng.random(c.shape)
            pepper, salt = draw < density / 2, (draw >= density / 2) & (draw < density)
        else:
            pepper, salt = shared
        out = c.copy()
        out[pepper] = 0.0
        out[salt] = 1.0
        return out

    return _map_channels(u, fn)


MAX_OUTPUT_PIXELS = 40_000_000


def op_geometric(u, p, ctx):
    angle, scale = float(p['angle']), float(p['scale'])
    order = {"Nearest neighbour": 0, "Bilinear": 1, "Bicubic": 3}[p['interpolation']]
    rows, cols = (u.shape[:2] if (u.ndim == 2 or is_color(u)) else u.shape[1:])
    if rows * cols * scale * scale > MAX_OUTPUT_PIXELS:   # protect the computer's memory
        scale = float(np.sqrt(MAX_OUTPUT_PIXELS / (rows * cols)))
        ctx['info'].append(f"Scale reduced to {scale:.2f} to keep the image size reasonable")

    def fn(c):
        out = c
        if scale != 1.0:
            out = ndimage.zoom(out, scale, order=order, mode='nearest')
        if angle % 360 != 0:
            out = ndimage.rotate(out, angle, reshape=True, order=order, mode='constant', cval=0.0)
        if p['flip_h']:
            out = out[:, ::-1]
        if p['flip_v']:
            out = out[::-1, :]
        return out

    result = _map_channels(u, fn, include_alpha=True)   # alpha has to move with the pixels
    ctx['info'].append(f"Rotated {angle:g}°, scaled ×{scale:.2f}, {p['interpolation'].lower()} interpolation")
    return result


# =====================================================================================
# Create image: shapes drawn in code
# =====================================================================================

SHAPES = ["Heart", "Concentric hearts", "Checkerboard", "Nested squares", "Circle",
          "Concentric rings", "Stripes", "Gradient"]


def _heart_inside(x, y, scale=1.0):
    """Points inside the heart curve (x² + y² - 1)³ - x²·y³ <= 0, scaled around its centre."""
    hx = x * 1.2 / scale
    hy = y * 1.2 / scale + 0.118          # moves the heart's centre to the middle of the image
    return (hx ** 2 + hy ** 2 - 1.0) ** 3 - hx ** 2 * hy ** 3 <= 0


def create_shape_image(shape: str, size: int, repeats: int, shape_colour, background_colour,
                       transparent: bool) -> np.ndarray:
    """Draws a shape with numpy and returns an RGB (or RGBA) uint8 image of size x size."""
    n = int(size)
    repeats = max(1, int(repeats))
    coords = (np.arange(n) + 0.5) / n * 2.0 - 1.0          # pixel centres in [-1, 1]
    x, y = np.meshgrid(coords, -coords)                     # y points up, like in maths
    fg = np.asarray(shape_colour, dtype=np.float64)[:3]
    bg = np.asarray(background_colour, dtype=np.float64)[:3]

    if shape == "Gradient":                                 # left = background, right = shape colour
        t = ((x + 1.0) / 2.0)[..., np.newaxis]
        rgb = bg + t * (fg - bg)
        return np.rint(rgb).astype(np.uint8)

    if shape == "Heart":
        mask = _heart_inside(x, y)
    elif shape == "Concentric hearts":                      # count how many hearts contain each pixel
        count = np.zeros((n, n), dtype=np.int64)
        for k in range(repeats):
            count += _heart_inside(x, y, 1.0 - k / repeats)
        mask = count % 2 == 1
    elif shape == "Checkerboard":
        cell = np.arange(n) * repeats // n                  # which square each row / column is in
        mask = (cell[np.newaxis, :] + cell[:, np.newaxis]) % 2 == 0
    elif shape == "Nested squares":
        band = np.floor(np.maximum(np.abs(x), np.abs(y)) * repeats).astype(np.int64)
        mask = band % 2 == 0
    elif shape == "Circle":
        mask = x ** 2 + y ** 2 <= 0.8 ** 2
    elif shape == "Concentric rings":
        r = np.hypot(x, y)
        mask = (np.floor(r * repeats).astype(np.int64) % 2 == 0) & (r <= 1.0)
    else:  # Stripes
        mask = np.floor((x + 1.0) / 2.0 * repeats).astype(np.int64) % 2 == 0

    rgb = np.where(mask[..., np.newaxis], fg, bg)
    image = np.rint(rgb).astype(np.uint8)
    if transparent:                                         # background becomes see-through
        alpha = np.where(mask, 255, 0).astype(np.uint8)
        image = np.concatenate([image, alpha[..., np.newaxis]], axis=-1)
    return image


# =====================================================================================
# Running an operation
# =====================================================================================

def run(operation, image: np.ndarray, /, **params):
    """Runs one operation on an image exactly like the app does.

    Converts the image to [0, 1], applies the operation and converts the result back to the
    image's original data type. Returns (result, info) where info is a list of messages.
    (The "/" lets params contain a key called 'operation', which the app always sends.)
    """
    dtype = image.dtype
    n_bits = 8 * dtype.itemsize if np.issubdtype(dtype, np.integer) else 8
    ctx = {'dtype': dtype, 'n_bits': n_bits, 'info': []}
    unit, low, high = to_unit(image)
    result = from_unit(operation(unit, params, ctx), dtype, low, high)
    return result, list(dict.fromkeys(ctx['info']))     # remove repeated lines (one per channel)
