"""Poe's NumPy image enhancement and restoration module (Version 3.1).

The image-processing functions below use only NumPy. Pillow reads files;
PySide6 provides the controls required by the existing application.
"""
import numpy as np


# ------------------ Part 1: Image-processing algorithms ------------------

def luminance(image):
    """Return a 2D intensity image from normalized grayscale or RGB data."""
    if image.ndim == 2:
        return image
    return (0.299 * image[..., 0] + 0.587 * image[..., 1]
            + 0.114 * image[..., 2])


def change_luminance(image, old, new):
    """Apply a brightness change to RGB channels equally (subject to clipping)."""
    if image.ndim == 2:
        return new
    return np.clip(image + (new - old)[..., None], 0, 1)


def gamma_correction(image, gamma):
    """Power law: s = r ** gamma, with r and s in [0, 1]."""
    return np.power(np.clip(image, 0, 1), gamma)


def contrast_stretch(image, low_percent=1.0, high_percent=99.0):
    """Ignore extreme outliers by stretching between two percentiles."""
    low, high = np.percentile(image, [low_percent, high_percent])
    if high - low < 1e-8:
        return image.copy()
    return np.clip((image - low) / (high - low), 0, 1)


def histogram_equalization(image, levels=256):
    """Create a histogram, cumulative distribution and lookup table (LUT)."""
    indices = np.rint(np.clip(image, 0, 1) * (levels - 1)).astype(np.int32)
    histogram = np.bincount(indices.ravel(), minlength=levels)
    cdf = np.cumsum(histogram)
    first = cdf[histogram > 0][0]
    if cdf[-1] == first:  # Constant image: avoid division by zero.
        return image.copy()
    # Subtract first occupied CDF so the darkest occupied level maps to zero.
    lut = np.clip((cdf - first) / (cdf[-1] - first), 0, 1)
    return lut[indices]


def gaussian_kernel(sigma):
    """One-dimensional discretized Gaussian, normalized to sum to one."""
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-(x * x) / (2 * sigma * sigma))
    return weights / weights.sum()


def filter_axis(image, weights, axis):
    """Weighted sum of neighbors in one direction, with edge padding."""
    radius = len(weights) // 2
    padding = [(0, 0)] * image.ndim
    padding[axis] = (radius, radius)
    padded = np.pad(image, padding, mode="edge")
    result = np.zeros_like(image, dtype=np.float32)
    for i, weight in enumerate(weights):
        section = [slice(None)] * image.ndim
        section[axis] = slice(i, i + image.shape[axis])
        result += weight * padded[tuple(section)]
    return result


def gaussian_blur(image, sigma):
    """A 2D Gaussian is separable: horizontal pass then vertical pass."""
    weights = gaussian_kernel(sigma)
    return filter_axis(filter_axis(image, weights, 1), weights, 0)


def median_filter(image, size=3):
    """Replace each pixel by the median of an odd square neighborhood."""
    radius = size // 2
    padding = [(radius, radius), (radius, radius)]
    if image.ndim == 3:
        padding.append((0, 0))  # Never mix color channels.
    padded = np.pad(image, padding, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size), axis=(0, 1))
    result = np.empty_like(image)
    # Process a few rows at a time instead of copying all neighborhoods at once.
    values_per_row = image.shape[1] * size * size
    if image.ndim == 3:
        values_per_row *= image.shape[2]
    batch = max(1, 2000000 // values_per_row)
    for start in range(0, image.shape[0], batch):
        end = min(start + batch, image.shape[0])
        result[start:end] = np.median(windows[start:end], axis=(-2, -1))
    return result


def correlate_3x3(image, kernel):
    """Spatial correlation: sum of each neighboring pixel times its weight."""
    padding = [(1, 1), (1, 1)]
    if image.ndim == 3:
        padding.append((0, 0))
    padded = np.pad(image, padding, mode="edge")
    h, w = image.shape[:2]
    result = np.zeros_like(image, dtype=np.float32)
    for row in range(3):
        for col in range(3):
            result += kernel[row, col] * padded[row:row+h, col:col+w]
    return result


def sobel_edges(image):
    """Sobel x and y derivatives combined as sqrt(Gx^2 + Gy^2)."""
    gray = luminance(image)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    ky = kx.T
    gx = correlate_3x3(gray, kx)
    gy = correlate_3x3(gray, ky)
    magnitude = np.hypot(gx, gy)
    # Normalize by a fixed upper bound (4*sqrt(2)) for consistent display.
    edges = np.clip(magnitude / (4 * np.sqrt(2)), 0, 1)
    if image.ndim == 3:
        return np.repeat(edges[..., None], 3, axis=2)
    return edges


def laplacian_sharpen(image, strength):
    """Subtract the discrete second derivative from the original."""
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
    return np.clip(image - strength * correlate_3x3(image, kernel), 0, 1)


def unsharp_mask(image, sigma, amount):
    """Sharpen using original + amount * (original - blurred)."""
    blurred = gaussian_blur(image, sigma)
    detail = image - blurred
    return np.clip(image + amount * detail, 0, 1)


def adaptive_enhancement(image):
    """Use robust intensity statistics to select contrast and gamma changes.

    The thresholds are design heuristics, not universal image-quality rules.
    """
    gray = luminance(image)
    low, high = np.percentile(gray, [1, 99])
    adjusted = image.copy()
    steps = []
    if 1e-8 < high - low < 0.65:
        stretched = contrast_stretch(gray)
        adjusted = change_luminance(adjusted, gray, stretched)
        steps.append("percentile stretch")
    gray = luminance(adjusted)
    median = float(np.median(gray))
    if 0.02 < median < 0.40 or 0.65 < median < 0.98:
        # Solve median ** gamma = 0.5 for gamma.
        gamma = float(np.clip(np.log(0.5) / np.log(median), 0.45, 2.2))
        adjusted = change_luminance(adjusted, gray, gamma_correction(gray, gamma))
        steps.append(f"gamma {gamma:.2f}")
    return adjusted, " + ".join(steps) if steps else "No adjustment needed"



# ------------------ Advanced restoration (Version 2) ------------------

def clahe(image, tiles=8, clip_limit=2.0):
    """Contrast-limited adaptive histogram equalization for 2D intensity.

    Construct a clipped histogram and CDF for each tile. Interpolate the
    four neighboring tile mappings at each pixel to avoid tile seams.
    """
    h, w = image.shape
    rows, cols = min(int(tiles), h), min(int(tiles), w)
    y_edges = np.linspace(0, h, rows + 1, dtype=int)
    x_edges = np.linspace(0, w, cols + 1, dtype=int)
    y_centers = (y_edges[:-1] + y_edges[1:] - 1) / 2
    x_centers = (x_edges[:-1] + x_edges[1:] - 1) / 2
    levels = 256
    position = np.clip(image, 0, 1) * (levels - 1)
    indices = np.rint(position).astype(np.int32)
    luts = np.empty((rows, cols, levels), dtype=np.float32)
    identity = np.linspace(0, 1, levels, dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            tile = indices[y_edges[row]:y_edges[row + 1],
                           x_edges[col]:x_edges[col + 1]]
            histogram = np.bincount(tile.ravel(), minlength=levels)
            if np.count_nonzero(histogram) <= 1:
                luts[row, col] = identity
                continue
            # Clip counts relative to the average number of pixels per bin.
            limit = max(1, int(np.ceil(clip_limit * tile.size / levels)))
            clipped = np.minimum(histogram, limit)
            excess = int((histogram - clipped).sum())
            # Redistribute clipped counts over all intensity bins.
            share, remainder = divmod(excess, levels)
            clipped += share
            if remainder:
                spread = np.floor((np.arange(remainder) + 0.5) * levels / remainder).astype(int)
                clipped[spread] += 1
            luts[row, col] = np.cumsum(clipped) / tile.size

    # Find neighboring tile centers and interpolation weights on each axis.
    def neighbors(length, centers):
        grid = np.arange(length)
        right = np.clip(np.searchsorted(centers, grid, side="right"), 0, len(centers) - 1)
        left = np.maximum(0, right - 1)
        # At either outside edge, clamp to the nearest tile.
        left[grid >= centers[-1]] = len(centers) - 1
        delta = centers[right] - centers[left]
        weight = np.divide(grid - centers[left], delta,
                           out=np.zeros(length, dtype=float), where=delta > 0)
        return left, right, np.clip(weight, 0, 1)

    y0, y1, wy = neighbors(h, y_centers)
    x0, x1, wx = neighbors(w, x_centers)
    output = np.empty_like(image, dtype=np.float32)
    # Interpolate within each LUT too, useful for 16-bit and color luminance.
    for y in range(h):
        p = position[y]
        i0 = p.astype(np.int32)
        i1 = np.minimum(i0 + 1, levels - 1)
        fraction = p - i0
        def mapped(r, c):
            return luts[r, c, i0] * (1 - fraction) + luts[r, c, i1] * fraction
        upper = mapped(y0[y], x0) * (1 - wx) + mapped(y0[y], x1) * wx
        lower = mapped(y1[y], x0) * (1 - wx) + mapped(y1[y], x1) * wx
        output[y] = upper * (1 - wy[y]) + lower * wy[y]
    return np.clip(output, 0, 1)


def bilateral_filter(image, radius=2, spatial_sigma=2.0, range_sigma=0.10):
    """Edge-preserving denoising with spatial and intensity Gaussian weights."""
    gray = luminance(image)
    h, w = gray.shape
    padding = [(radius, radius), (radius, radius)]
    padded_gray = np.pad(gray, padding, mode="edge")
    padded_image = np.pad(image, padding + ([(0, 0)] if image.ndim == 3 else []), mode="edge")
    numerator = np.zeros_like(image, dtype=np.float32)
    denominator = np.zeros_like(gray, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = dy + radius, dx + radius
            neighbor_gray = padded_gray[yy:yy + h, xx:xx + w]
            neighbor = padded_image[yy:yy + h, xx:xx + w]
            spatial = np.exp(-(dx * dx + dy * dy) / (2 * spatial_sigma ** 2))
            intensity = np.exp(-((neighbor_gray - gray) ** 2) / (2 * range_sigma ** 2))
            weight = spatial * intensity
            numerator += neighbor * (weight[..., None] if image.ndim == 3 else weight)
            denominator += weight
    # The center pixel has weight 1, so denominator is never zero.
    return numerator / (denominator[..., None] if image.ndim == 3 else denominator)


def fft_filter(image, transfer):
    """Multiply F(u,v) by H(u,v), then inverse FFT to recover the image."""
    # Work one channel at a time to keep memory requirements reasonable.
    if image.ndim == 3:
        return np.stack([fft_filter(image[..., c], transfer)
                         for c in range(image.shape[-1])], axis=-1)
    spectrum = np.fft.fft2(image)
    return np.fft.ifft2(spectrum * transfer).real.astype(np.float32)


def butterworth_lowpass(image, cutoff=0.12, order=2):
    """Frequency-domain low-pass filter, with edge padding."""
    pad = 16
    padding = [(pad, pad), (pad, pad)]
    if image.ndim == 3:
        padding.append((0, 0))
    padded = np.pad(image, padding, mode="edge")
    h, w = padded.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    distance = np.hypot(fy, fx)
    transfer = 1 / (1 + (distance / cutoff) ** (2 * order))
    result = fft_filter(padded, transfer)
    return np.clip(result[pad:pad + image.shape[0], pad:pad + image.shape[1]], 0, 1)


def notch_filter(image, cycles_x=18, cycles_y=0, bandwidth=1.5):
    """Reject the two conjugate frequencies of a sinusoidal interference.

    Coordinates are cycles across the image width and height, in DFT bins.
    The Gaussian notches are smoother than an abrupt ideal frequency mask.
    """
    h, w = image.shape[:2]
    if (cycles_x == 0 and cycles_y == 0) or cycles_x >= w / 2 or cycles_y >= h / 2:
        return image.copy()
    u = np.fft.fftfreq(w) * w
    v = np.fft.fftfreq(h) * h
    def wrapped_distance(values, center, size):
        return (values - center + size / 2) % size - size / 2
    d1 = wrapped_distance(u, cycles_x, w)[None, :] ** 2 + wrapped_distance(v, cycles_y, h)[:, None] ** 2
    d2 = wrapped_distance(u, -cycles_x, w)[None, :] ** 2 + wrapped_distance(v, -cycles_y, h)[:, None] ** 2
    transfer = (1 - np.exp(-d1 / (2 * bandwidth ** 2))) * (1 - np.exp(-d2 / (2 * bandwidth ** 2)))
    transfer[0, 0] = 1  # Preserve average brightness (DC component).
    return np.clip(fft_filter(image, transfer), 0, 1)


def wiener_deblur(image, sigma=1.5, regularization=0.01):
    """Regularized Wiener deconvolution for an assumed Gaussian blur.

    Estimate H from the same separable Gaussian kernel used by this module.
    A positive regularization avoids unstable division by near-zero H.
    """
    pad = max(16, int(np.ceil(6 * sigma)))
    padding = [(pad, pad), (pad, pad)]
    if image.ndim == 3:
        padding.append((0, 0))
    padded = np.pad(image, padding, mode="edge")
    h, w = padded.shape[:2]
    weights = gaussian_kernel(sigma).astype(float)
    offsets = np.arange(len(weights)) - len(weights) // 2
    # DFT of a centered symmetric discrete Gaussian in each direction.
    hy = np.cos(2 * np.pi * np.fft.fftfreq(h)[:, None] * offsets) @ weights
    hx = np.cos(2 * np.pi * np.fft.fftfreq(w)[:, None] * offsets) @ weights
    transfer = hy[:, None] * hx[None, :]
    inverse = transfer / (transfer ** 2 + regularization)
    inverse *= 1 + regularization  # Preserve constant intensity.
    result = fft_filter(padded, inverse)
    return np.clip(result[pad:pad + image.shape[0], pad:pad + image.shape[1]], 0, 1)


def fourier_spectrum(image):
    """Visualize log magnitude of the centered Fourier spectrum."""
    gray = luminance(image)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    peak = float(spectrum.max())
    spectrum = (spectrum / peak if peak > 0 else spectrum).astype(np.float32)
    return np.repeat(spectrum[..., None], 3, axis=2) if image.ndim == 3 else spectrum


def intelligent_restoration(image):
    """Selective impulse correction plus adaptive contrast and brightness.

    This deterministic decision system uses interpretable heuristics. It
    does not claim to diagnose all possible degradation or recover lost data.
    """
    result = image.copy()
    gray = luminance(result)
    neighborhood_median = median_filter(gray, 3)
    # An isolated black/white extreme differing greatly from its neighbors.
    impulse = (((gray < 0.01) | (gray > 0.99)) &
               (np.abs(gray - neighborhood_median) > 0.22))
    fraction = float(impulse.mean())
    steps = []
    if 0.003 <= fraction < 0.25:
        result = change_luminance(result, gray, np.where(impulse, neighborhood_median, gray))
        # For detected black/white impulses on RGB, restore all channels.
        if result.ndim == 3:
            med = median_filter(image, 3)
            result[impulse] = med[impulse]
        steps.append(f"selective median ({fraction:.1%} candidates)")
    gray = luminance(result)
    lo, hi = np.percentile(gray, [1, 99])
    span = float(hi - lo)
    if 0.001 < span < 0.35:
        result = change_luminance(result, gray, contrast_stretch(gray))
        steps.append("robust contrast stretch")
    elif span < 0.75 and float(gray.std()) > 0.015:
        # Only use modest local enhancement on moderate-contrast images.
        enhanced = clahe(gray, tiles=6, clip_limit=1.5)
        result = change_luminance(result, gray, 0.45 * enhanced + 0.55 * gray)
        steps.append("blended CLAHE")
    gray = luminance(result)
    midpoint = float(np.median(gray))
    if 0.02 < midpoint < 0.32 or 0.70 < midpoint < 0.98:
        gamma = float(np.clip(np.log(0.5) / np.log(midpoint), 0.55, 1.8))
        result = change_luminance(result, gray, gamma_correction(gray, gamma))
        steps.append(f"gamma {gamma:.2f}")
    explanation = " + ".join(steps) if steps else "No confident adjustment selected"
    return result, explanation


def add_impulse_noise(image, percentage=5.0):
    """Simulate reproducible salt-and-pepper noise using seed 42."""
    rng = np.random.default_rng(42)
    probability = percentage / 100
    random = rng.random(image.shape[:2])
    noisy = image.copy()
    noisy[random < probability / 2] = 0
    noisy[random > 1 - probability / 2] = 1
    return noisy


def add_periodic_noise(image, cycles_x=18, cycles_y=0, amplitude=0.10):
    """Add a sinusoidal stripe pattern with known DFT frequencies."""
    h, w = image.shape[:2]
    if (cycles_x == 0 and cycles_y == 0) or cycles_x >= w / 2 or cycles_y >= h / 2:
        return image.copy()
    phase = cycles_x * np.arange(w)[None, :] / w + cycles_y * np.arange(h)[:, None] / h
    pattern = amplitude * np.sin(2 * np.pi * phase)
    return np.clip(image + (pattern[..., None] if image.ndim == 3 else pattern), 0, 1)


def psnr(reference, candidate):
    """PSNR in dB for normalized arrays; both images must share a reference."""
    error = float(np.mean((reference.astype(float) - candidate.astype(float)) ** 2))
    return float("inf") if error == 0 else 10 * np.log10(1 / error)


def benchmark_impulse(image, percentage, radius):
    """Known-reference benchmark: compare median and Gaussian denoising."""
    noisy = add_impulse_noise(image, percentage)
    median = median_filter(noisy, 2 * radius + 1)
    gaussian = gaussian_blur(noisy, 1.2)
    message = (f"Controlled test (seed 42, {percentage:.0f}% impulse probability)\n"
               f"Noisy PSNR: {psnr(image, noisy):.2f} dB\n"
               f"Median: {psnr(image, median):.2f} dB | Gaussian: {psnr(image, gaussian):.2f} dB\n"
               "Showing median output; reference = loaded image.")
    return median, message


def benchmark_periodic(image, cycles_x, cycles_y, amplitude, bandwidth):
    """Known-reference comparison: Gaussian notch vs low-pass filtering."""
    noisy = add_periodic_noise(image, cycles_x, cycles_y, amplitude)
    restored = notch_filter(noisy, cycles_x, cycles_y, bandwidth)
    lowpass = butterworth_lowpass(noisy, 0.12, 2)
    message = (f"Controlled periodic-noise test\n"
               f"Noisy PSNR: {psnr(image, noisy):.2f} dB\n"
               f"Notch: {psnr(image, restored):.2f} dB | Low-pass: {psnr(image, lowpass):.2f} dB\n"
               "Showing notch output; reference = loaded image.")
    return restored, message


def benchmark_deblur(image, sigma, regularization):
    """Known-reference experiment with simulated Gaussian blur."""
    blurred = gaussian_blur(image, sigma)
    restored = wiener_deblur(blurred, sigma, regularization)
    message = (f"Controlled Gaussian-blur test (sigma={sigma:.1f})\n"
               f"Blurred PSNR: {psnr(image, blurred):.2f} dB\n"
               f"Wiener PSNR: {psnr(image, restored):.2f} dB\n"
               "Showing deblurred output; reference = loaded image.")
    return restored, message



# ------------------ Advanced extensions (Version 3) ------------------

def automatic_notch(image, sensitivity=8.0, max_pairs=3, bandwidth=1.2):
    """Suggest and suppress isolated, strong conjugate spectral peaks.

    Spectral prominence is measured relative to an eight-neighbor median.
    A minimum amplitude and DC exclusion reduce accidental detections.
    Repeating scene textures can still be mistaken for interference.
    """
    gray = luminance(image)
    h, w = gray.shape
    if min(h, w) < 20:
        return image.copy(), "Image too small for automatic frequency detection."
    amplitude = (np.abs(np.fft.fft2(gray - gray.mean())) / gray.size).astype(np.float32)
    offsets = [(0, 3), (0, -3), (3, 0), (-3, 0),
               (3, 3), (3, -3), (-3, 3), (-3, -3)]
    background = np.median(np.stack([np.roll(amplitude, (dy, dx), axis=(0, 1))
                                     for dy, dx in offsets]), axis=0)
    prominence = amplitude / np.maximum(background, 1e-7)
    u = np.rint(np.fft.fftfreq(w) * w).astype(int)[None, :]
    v = np.rint(np.fft.fftfreq(h) * h).astype(int)[:, None]
    radius2 = u * u + v * v
    # Search one half-plane: the other peak of each pair is its conjugate.
    candidates = ((radius2 >= 8 ** 2) & ((v > 0) | ((v == 0) & (u > 0))) &
                  (prominence >= sensitivity) & (amplitude >= 0.0025))
    # Prefer strong, locally exceptional peaks.
    scores = np.where(candidates, amplitude * np.log1p(prominence), 0)
    transfer = np.ones_like(amplitude, dtype=np.float32)
    peaks = []

    def squared_distance(cx, cy):
        dx = (u - cx + w / 2) % w - w / 2
        dy = (v - cy + h / 2) % h - h / 2
        return dx * dx + dy * dy

    for _ in range(int(max_pairs)):
        pos = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[pos] <= 0:
            break
        cy, cx = int(v[pos[0], 0]), int(u[0, pos[1]])
        peaks.append((cx, cy))
        d1, d2 = squared_distance(cx, cy), squared_distance(-cx, -cy)
        transfer *= ((1 - np.exp(-d1 / (2 * bandwidth ** 2))) *
                     (1 - np.exp(-d2 / (2 * bandwidth ** 2))))
        # Avoid selecting the same broad peak repeatedly.
        scores[(d1 <= 16) | (d2 <= 16)] = 0

    if not peaks:
        return image.copy(), "No strong isolated spectral peak detected."
    transfer[0, 0] = 1
    result = np.clip(fft_filter(image, transfer), 0, 1)
    label = ", ".join(f"({x}, {y})" for x, y in peaks)
    return result, f"Detected frequency pairs ±(X,Y): {label}. Heuristic: inspect for lost texture."


def benchmark_automatic_notch(image, sensitivity=8.0, max_pairs=3, bandwidth=1.2):
    """Fixed controlled stripe-noise test on the loaded clean reference.

    The detector does not receive the simulated frequencies. It discovers
    spectral peaks from the noisy image, exactly like automatic_notch.
    PSNR is measured on normalized floating-point data before quantization.
    """
    h, w = image.shape[:2]
    if h < 20 or w <= 36:
        return image.copy(), "Benchmark needs a clean image at least 37 pixels wide and 20 pixels high."

    # Same controlled degradation used in validate_v3.py.
    noisy = add_periodic_noise(image, cycles_x=18, cycles_y=0, amplitude=0.10)
    restored, detection = automatic_notch(noisy, sensitivity, max_pairs, bandwidth)
    before = psnr(image, noisy)
    after = psnr(image, restored)
    gain = f"{after - before:+.2f} dB" if np.isfinite(before) and np.isfinite(after) else "not finite (exact match)"
    message = (
        "Controlled test: 18 X-cycles, amplitude 0.10\n"
        f"Noisy PSNR: {before:.2f} dB\n"
        f"Automatic notch PSNR: {after:.2f} dB\n"
        f"PSNR improvement: {gain}\n"
        f"{detection}\n"
        "Reference = loaded clean image; showing restored output."
    )
    return restored, message


def homomorphic_filter(gray, cutoff=0.035, low_gain=0.55, high_gain=1.10):
    """Reduce uneven illumination in the log-frequency domain.

    For a multiplicative illumination/reflectance model, log(i*r) separates
    the components. Attenuate low frequencies and emphasize details while
    maintaining the mean log intensity. This is not a physical calibration.
    """
    if np.ptp(gray) < 1e-8:
        return gray.copy()
    epsilon = 0.03
    log_image = np.log(np.clip(gray, 0, 1) + epsilon)
    average = float(log_image.mean())
    padding = 24
    padded = np.pad(log_image - average, ((padding, padding), (padding, padding)), mode="edge")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.fftfreq(padded.shape[1])[None, :]
    distance2 = fx * fx + fy * fy
    transfer = low_gain + (high_gain - low_gain) * (1 - np.exp(-distance2 / (2 * cutoff ** 2)))
    restored_log = fft_filter(padded, transfer)[padding:padding + gray.shape[0], padding:padding + gray.shape[1]]
    # Restore the baseline brightness, with no arbitrary min-max stretching.
    return np.clip(np.exp(restored_log + average) - epsilon, 0, 1)


def haar_wavelet_denoise(gray, levels=2, strength=0.65):
    """Multiresolution 2D Haar transform, soft threshold, inverse transform."""
    h, w = gray.shape
    levels = min(int(levels), int(np.floor(np.log2(min(h, w)))))
    if levels < 1:
        return gray.copy()
    block = 2 ** levels
    # Pad odd dimensions so each level can split the image into 2x2 blocks.
    padded = np.pad(gray, ((0, (-h) % block), (0, (-w) % block)), mode="edge")
    approx = padded.astype(np.float32)
    details = []
    threshold = None
    for _ in range(levels):
        a, b = approx[0::2, 0::2], approx[0::2, 1::2]
        c, d = approx[1::2, 0::2], approx[1::2, 1::2]
        # Orthonormal sum and difference combinations.
        low = (a + b + c + d) / 2
        horizontal = (a - b + c - d) / 2
        vertical = (a + b - c - d) / 2
        diagonal = (a - b - c + d) / 2
        if threshold is None:
            sigma_estimate = float(np.median(np.abs(diagonal))) / 0.6745
            threshold = strength * sigma_estimate * np.sqrt(2 * np.log(padded.size))
        def shrink(coeff):
            return np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
        details.append((shrink(horizontal), shrink(vertical), shrink(diagonal)))
        approx = low
    # Inverse transform from coarsest level back to the full resolution.
    for horizontal, vertical, diagonal in reversed(details):
        reconstructed = np.empty((approx.shape[0] * 2, approx.shape[1] * 2), dtype=np.float32)
        reconstructed[0::2, 0::2] = (approx + horizontal + vertical + diagonal) / 2
        reconstructed[0::2, 1::2] = (approx - horizontal + vertical - diagonal) / 2
        reconstructed[1::2, 0::2] = (approx + horizontal - vertical - diagonal) / 2
        reconstructed[1::2, 1::2] = (approx - horizontal - vertical + diagonal) / 2
        approx = reconstructed
    return np.clip(approx[:h, :w], 0, 1)


def nonlocal_means(image, search_radius=2, patch_radius=1, strength=0.10):
    """Patch-similarity weighted mean over a bounded search window.

    Distances use grayscale guidance; weights are shared by RGB channels.
    Patch squared error is averaged with two separable uniform filters.
    """
    gray = luminance(image)
    h, w = gray.shape
    radius = int(search_radius)
    pad = [(radius, radius), (radius, radius)]
    padded_gray = np.pad(gray, pad, mode="edge")
    padded_image = np.pad(image, pad + ([(0, 0)] if image.ndim == 3 else []), mode="edge")
    size = 2 * int(patch_radius) + 1
    weights = np.full(size, 1 / size, dtype=np.float32)
    total = np.zeros_like(gray)
    output = np.zeros_like(image)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = radius + dy, radius + dx
            neighbor_gray = padded_gray[yy:yy + h, xx:xx + w]
            squared = (gray - neighbor_gray) ** 2
            distance = filter_axis(filter_axis(squared, weights, 1), weights, 0)
            similarity = np.exp(-distance / strength ** 2)
            neighbor = padded_image[yy:yy + h, xx:xx + w]
            output += neighbor * (similarity[..., None] if image.ndim == 3 else similarity)
            total += similarity
    return output / (total[..., None] if image.ndim == 3 else total)


def otsu_threshold(gray):
    """Find a histogram split maximizing between-class intensity variance."""
    indices = np.rint(np.clip(gray, 0, 1) * 255).astype(np.int32)
    hist = np.bincount(indices.ravel(), minlength=256).astype(float)
    if np.count_nonzero(hist) <= 1:
        return gray.copy(), "Otsu: constant image; no meaningful split."
    probabilities = hist / gray.size
    omega = np.cumsum(probabilities)
    mu = np.cumsum(probabilities * np.arange(256))
    denominator = omega * (1 - omega)
    variance = np.divide((mu[-1] * omega - mu) ** 2, denominator,
                         out=np.zeros_like(omega), where=denominator > 1e-12)
    threshold = int(np.argmax(variance))
    binary = (indices > threshold).astype(np.float32)
    return binary, f"Otsu threshold: {threshold} / 255"


def morphology(gray, radius, operation):
    """Grayscale square-window min/max morphology with replicated edges."""
    radius = int(radius)
    def minmax(a, use_max):
        padded = np.pad(a, ((radius, radius), (radius, radius)), mode="edge")
        h, w = a.shape
        result = a.copy()
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                neighbor = padded[dy:dy + h, dx:dx + w]
                if use_max:
                    np.maximum(result, neighbor, out=result)
                else:
                    np.minimum(result, neighbor, out=result)
        return result
    if operation == "Morphology: erosion":
        return minmax(gray, False)
    if operation == "Morphology: dilation":
        return minmax(gray, True)
    if operation == "Morphology: opening":
        return minmax(minmax(gray, False), True)
    return minmax(minmax(gray, True), False)  # Closing.


def canny_edges(gray, sigma=1.2, low=0.10, high=0.25):
    """Gaussian smoothing, Sobel gradients, NMS and 8-connected hysteresis."""
    if np.ptp(gray) < 1e-8:
        return np.zeros_like(gray)
    smooth = gaussian_blur(gray, sigma)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    gx = correlate_3x3(smooth, kx)
    gy = correlate_3x3(smooth, kx.T)
    magnitude = np.hypot(gx, gy)
    angle = (np.degrees(np.arctan2(gy, gx)) + 180) % 180
    direction = (np.floor((angle + 22.5) / 45).astype(int)) % 4
    h, w = gray.shape
    padded = np.pad(magnitude, 1, mode="constant")
    thin = np.zeros_like(magnitude)
    # Keep a gradient only if it is a local maximum along its direction.
    for index, (dy, dx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        forward = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        backward = padded[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]
        mask = (direction == index) & (magnitude >= forward) & (magnitude >= backward)
        thin[mask] = magnitude[mask]
    peak = float(thin.max())
    if peak < 1e-8:
        return np.zeros_like(gray)
    strong = thin >= high * peak
    eligible = thin >= low * peak
    edges = strong.copy()
    # Grow strong edges through weak pixels, until connectivity is exhausted.
    # This is exact 8-connected hysteresis, not just a single threshold.
    while True:
        grown = morphology(edges, 1, "Morphology: dilation") & eligible
        if np.array_equal(grown, edges):
            break
        edges = grown
    return edges.astype(np.float32)


def benchmark_wavelet(gray, noise_sigma=0.06, levels=2, strength=0.65):
    """Controlled additive Gaussian-noise test on a known clean luminance."""
    rng = np.random.default_rng(42)
    noisy = np.clip(gray + rng.normal(0, noise_sigma, gray.shape), 0, 1).astype(np.float32)
    wavelet = haar_wavelet_denoise(noisy, levels, strength)
    gaussian = gaussian_blur(noisy, 1.2)
    msg = (f"Controlled Gaussian-noise test (sigma={noise_sigma:.2f}, seed 42)\n"
           f"Noisy PSNR: {psnr(gray, noisy):.2f} dB\n"
           f"Wavelet: {psnr(gray, wavelet):.2f} dB | Gaussian: {psnr(gray, gaussian):.2f} dB\n"
           "Showing wavelet output; reference = loaded luminance.")
    return wavelet, msg


# Each entry contains an explanation and parameter definitions:
# (parameter key, user-facing label, minimum, maximum, default, step, decimals).
OPERATIONS = {
    "Benchmark: automatic notch": ("Load a CLEAN reference. Internally add 18-cycle stripe noise (amplitude 0.10), detect peaks, restore and calculate PSNR.", [
        ("sensitivity", "Min peak/background ratio", 4, 20, 8, 1, 0),
        ("pairs", "Maximum peak pairs", 1, 5, 3, 1, 0),
        ("bandwidth", "Notch bandwidth (bins)", 0.5, 3, 1.2, 0.1, 1)]),
    "FFT automatic notch": ("Detect strong isolated conjugate spectral peaks automatically. Inspect for possible texture loss.", [
        ("sensitivity", "Min peak/background ratio", 4, 20, 8, 1, 0),
        ("pairs", "Maximum peak pairs", 1, 5, 3, 1, 0),
        ("bandwidth", "Notch bandwidth (bins)", 0.5, 3, 1.2, 0.1, 1)]),
    "Homomorphic illumination correction": ("Log-domain frequency filter attenuates uneven illumination.", [
        ("cutoff", "Cutoff (cycles/pixel)", 0.01, 0.15, 0.035, 0.005, 3),
        ("low_gain", "Low-frequency gain", 0.2, 1.0, 0.55, 0.05, 2),
        ("high_gain", "High-frequency gain", 1.0, 1.5, 1.10, 0.05, 2)]),
    "Haar wavelet denoising": ("Multiresolution transform with adaptive soft-thresholding of detail coefficients.", [
        ("levels", "Decomposition levels", 1, 4, 2, 1, 0),
        ("strength", "Threshold multiplier", 0, 1.5, 0.65, 0.05, 2)]),
    "Non-local means denoising": ("Average neighborhoods using patch similarity. Larger searches cost more time.", [
        ("search", "Search radius", 1, 4, 2, 1, 0),
        ("patch", "Patch radius", 1, 2, 1, 1, 0),
        ("strength", "Similarity strength (0-1)", 0.03, 0.25, 0.10, 0.01, 2)]),
    "Canny edge detection": ("Thin Sobel gradients and link weak edges to strong edges through hysteresis.", [
        ("sigma", "Smoothing sigma", 0.5, 3, 1.2, 0.1, 1),
        ("low", "Low threshold (relative)", 0.02, 0.19, 0.10, 0.01, 2),
        ("high", "High threshold (relative)", 0.20, 0.80, 0.25, 0.05, 2)]),
    "Otsu automatic threshold": ("Find a threshold maximizing between-class intensity variance.", []),
    "Morphology: erosion": ("Neighborhood minimum shrinks bright objects.", [
        ("radius", "Square-window radius", 1, 5, 1, 1, 0)]),
    "Morphology: dilation": ("Neighborhood maximum expands bright objects.", [
        ("radius", "Square-window radius", 1, 5, 1, 1, 0)]),
    "Morphology: opening": ("Erosion followed by dilation removes small bright regions.", [
        ("radius", "Square-window radius", 1, 5, 1, 1, 0)]),
    "Morphology: closing": ("Dilation followed by erosion fills small dark regions.", [
        ("radius", "Square-window radius", 1, 5, 1, 1, 0)]),
    "Benchmark: wavelet denoising": ("Load a clean reference. Add Gaussian noise, compare wavelets against Gaussian smoothing (luminance PSNR).", [
        ("noise", "Noise sigma (0-1)", 0.02, 0.15, 0.06, 0.01, 2),
        ("levels", "Decomposition levels", 1, 4, 2, 1, 0),
        ("strength", "Threshold multiplier", 0.1, 1.5, 0.65, 0.05, 2)]),
    "Intelligent restoration": ("Selective noise correction, local or global contrast and brightness. An interpretable heuristic.", []),
    "CLAHE (local contrast)": ("Clip tile histograms, redistribute counts and interpolate local CDF mappings.", [
        ("tiles", "Tiles per dimension", 2, 16, 8, 1, 0),
        ("clip", "Normalized clip limit", 1, 5, 2, 0.25, 2)]),
    "Bilateral denoising": ("Weight neighbors by spatial distance AND intensity difference; preserve edges.", [
        ("radius", "Window radius", 1, 4, 2, 1, 0),
        ("spatial", "Spatial sigma (pixels)", 0.5, 4, 2, 0.1, 1),
        ("range", "Intensity sigma (0-1)", 0.02, 0.50, 0.10, 0.01, 2)]),
    "FFT Butterworth low-pass": ("Smooth high frequencies; cutoff in cycles per pixel.", [
        ("cutoff", "Cutoff (cycles/pixel)", 0.02, 0.50, 0.12, 0.01, 2),
        ("order", "Filter order", 1, 6, 2, 1, 0)]),
    "FFT Gaussian notch reject": ("Remove a pair of conjugate frequencies. For the demo: X=18, Y=0.", [
        ("x", "Cycles across width (X)", 0, 128, 18, 1, 0),
        ("y", "Cycles across height (Y)", 0, 128, 0, 1, 0),
        ("bandwidth", "Notch bandwidth (bins)", 0.3, 5, 1.5, 0.1, 1)]),
    "Wiener deconvolution": ("Restore an assumed Gaussian blur using a regularized inverse filter.", [
        ("sigma", "Blur sigma (pixels)", 0.6, 4, 1.5, 0.1, 1),
        ("k", "Regularization K", 0.001, 0.10, 0.01, 0.001, 3)]),
    "FFT magnitude spectrum": ("Log magnitude of the centered spectrum; diagnostic view, not enhancement.", []),
    "Simulate impulse noise": ("Add repeatable black/white noise for experiments (not enhancement).", [
        ("percentage", "Noise probability (%)", 1, 20, 5, 1, 0)]),
    "Simulate periodic noise": ("Add known sinusoidal noise for a notch-filter experiment.", [
        ("x", "Cycles across width (X)", 0, 128, 18, 1, 0),
        ("y", "Cycles across height (Y)", 0, 128, 0, 1, 0),
        ("amplitude", "Noise amplitude (0-1)", 0.02, 0.25, 0.10, 0.01, 2)]),
    "Benchmark: impulse noise": ("Load a clean reference. Simulate noise and compare median vs Gaussian using PSNR.", [
        ("percentage", "Noise probability (%)", 1, 20, 5, 1, 0),
        ("radius", "Median radius", 1, 3, 1, 1, 0)]),
    "Benchmark: periodic noise": ("Load a clean reference. Compare targeted notch vs low-pass using PSNR.", [
        ("x", "Cycles across width (X)", 0, 128, 18, 1, 0),
        ("y", "Cycles across height (Y)", 0, 128, 0, 1, 0),
        ("amplitude", "Noise amplitude (0-1)", 0.02, 0.25, 0.10, 0.01, 2),
        ("bandwidth", "Notch bandwidth (bins)", 0.3, 5, 1.5, 0.1, 1)]),
    "Benchmark: Gaussian blur": ("Load a clean reference. Simulate Gaussian blur and assess Wiener recovery with PSNR.", [
        ("sigma", "Blur sigma (pixels)", 0.6, 4, 1.5, 0.1, 1),
        ("k", "Regularization K", 0.001, 0.10, 0.01, 0.001, 3)]),
    "Adaptive enhancement": ("Automatically checks contrast and median brightness.", []),
    "Gamma correction": ("Gamma < 1 brightens; gamma > 1 darkens.", [
        ("gamma", "Gamma", 0.1, 3.0, 0.60, 0.05, 2)]),
    "Percentile contrast stretch": ("Stretch useful intensity range; ignore extreme outliers.", [
        ("low", "Low percentile", 0, 10, 1, 0.5, 1),
        ("high", "High percentile", 90, 100, 99, 0.5, 1)]),
    "Histogram equalization": ("Redistribute intensities using the cumulative histogram.", []),
    "Gaussian smoothing": ("Weighted neighborhood averaging; reduces small variations.", [
        ("sigma", "Sigma", 0.3, 4.0, 1.2, 0.1, 1)]),
    "Median denoising": ("Replace each pixel with the neighborhood median.", [
        ("radius", "Radius (1 = 3x3, 2 = 5x5)", 1, 3, 1, 1, 0)]),
    "Unsharp masking": ("Add fine detail back to the original image.", [
        ("sigma", "Sigma", 0.3, 4.0, 1.2, 0.1, 1),
        ("amount", "Amount", 0, 3.0, 1.0, 0.1, 1)]),
    "Laplacian sharpening": ("Second derivative highlights sharp intensity changes.", [
        ("strength", "Strength", 0, 1.0, 0.35, 0.05, 2)]),
    "Sobel edge detection": ("Gradient magnitude highlights object boundaries.", []),
}


def process_array(image_data, operation, params=None):
    """Normalize, dispatch the selected algorithm, and restore input dtype."""
    params = {} if params is None else params
    image_data = np.asarray(image_data)
    if image_data.size == 0:
        raise ValueError("Empty image.")
    # Accept a singleton stack from the professor's sample module as well.
    singleton = image_data.ndim == 3 and image_data.shape[0] == 1 and image_data.shape[-1] not in (3, 4)
    source = image_data[0] if singleton else image_data
    color = source.ndim == 3 and source.shape[-1] in (3, 4)
    if source.ndim != 2 and not color:
        raise ValueError("Please load a 2D grayscale, RGB or RGBA image.")
    if source.dtype == np.uint8 or source.dtype == np.uint16:
        maximum = float(np.iinfo(source.dtype).max)
    elif np.issubdtype(source.dtype, np.floating) and np.isfinite(source).all() and source.min() >= 0 and source.max() <= 1:
        maximum = 1.0
    else:
        raise ValueError("Use an 8-bit, 16-bit unsigned or normalized float image.")
    # Preserve transparency exactly; never filter an alpha channel.
    alpha = source[..., 3].copy() if color and source.shape[-1] == 4 else None
    data = source[..., :3] if color else source
    normalized = data.astype(np.float32) / maximum
    gray = luminance(normalized)
    note = operation

    if operation == "FFT automatic notch":
        result, note = automatic_notch(normalized, params.get("sensitivity", 8), int(params.get("pairs", 3)), params.get("bandwidth", 1.2))
    elif operation == "Benchmark: automatic notch":
        result, note = benchmark_automatic_notch(normalized, params.get("sensitivity", 8), int(params.get("pairs", 3)), params.get("bandwidth", 1.2))
    elif operation == "Homomorphic illumination correction":
        adjusted = homomorphic_filter(gray, params.get("cutoff", 0.035), params.get("low_gain", 0.55), params.get("high_gain", 1.1))
        result = change_luminance(normalized, gray, adjusted)
    elif operation == "Haar wavelet denoising":
        adjusted = haar_wavelet_denoise(gray, int(params.get("levels", 2)), params.get("strength", 0.65))
        result = change_luminance(normalized, gray, adjusted)
    elif operation == "Non-local means denoising":
        result = nonlocal_means(normalized, int(params.get("search", 2)), int(params.get("patch", 1)), params.get("strength", 0.10))
    elif operation == "Canny edge detection":
        adjusted = canny_edges(gray, params.get("sigma", 1.2), params.get("low", 0.1), params.get("high", 0.25))
        result = np.repeat(adjusted[..., None], 3, axis=2) if color else adjusted
    elif operation == "Otsu automatic threshold":
        adjusted, note = otsu_threshold(gray)
        result = np.repeat(adjusted[..., None], 3, axis=2) if color else adjusted
    elif operation.startswith("Morphology:"):
        adjusted = morphology(gray, int(params.get("radius", 1)), operation)
        result = change_luminance(normalized, gray, adjusted)
    elif operation == "Benchmark: wavelet denoising":
        adjusted, note = benchmark_wavelet(gray, params.get("noise", 0.06), int(params.get("levels", 2)), params.get("strength", 0.65))
        result = change_luminance(normalized, gray, adjusted)
    elif operation == "Intelligent restoration":
        result, note = intelligent_restoration(normalized)
    elif operation == "CLAHE (local contrast)":
        result = change_luminance(normalized, gray, clahe(gray, int(params.get("tiles", 8)), params.get("clip", 2)))
    elif operation == "Bilateral denoising":
        result = bilateral_filter(normalized, int(params.get("radius", 2)), params.get("spatial", 2), params.get("range", 0.1))
    elif operation == "FFT Butterworth low-pass":
        result = butterworth_lowpass(normalized, params.get("cutoff", 0.12), int(params.get("order", 2)))
    elif operation in ("FFT Gaussian notch reject", "Simulate periodic noise", "Benchmark: periodic noise"):
        x, y = int(params.get("x", 18)), int(params.get("y", 0))
        h, w = normalized.shape[:2]
        if (x == 0 and y == 0) or x >= w / 2 or y >= h / 2:
            result = normalized.copy()
            note = "Choose nonzero frequencies below half the image width/height."
        elif operation == "FFT Gaussian notch reject":
            result = notch_filter(normalized, x, y, params.get("bandwidth", 1.5))
        elif operation == "Simulate periodic noise":
            result = add_periodic_noise(normalized, x, y, params.get("amplitude", 0.1))
        else:
            result, note = benchmark_periodic(normalized, x, y, params.get("amplitude", 0.1), params.get("bandwidth", 1.5))
    elif operation == "Wiener deconvolution":
        result = wiener_deblur(normalized, params.get("sigma", 1.5), params.get("k", 0.01))
    elif operation == "FFT magnitude spectrum":
        result = fourier_spectrum(normalized)
    elif operation == "Simulate impulse noise":
        result = add_impulse_noise(normalized, params.get("percentage", 5))
    elif operation == "Benchmark: impulse noise":
        result, note = benchmark_impulse(normalized, params.get("percentage", 5), int(params.get("radius", 1)))
    elif operation == "Benchmark: Gaussian blur":
        result, note = benchmark_deblur(normalized, params.get("sigma", 1.5), params.get("k", 0.01))
    elif operation == "Adaptive enhancement":
        result, note = adaptive_enhancement(normalized)
    elif operation == "Gamma correction":
        result = change_luminance(normalized, gray, gamma_correction(gray, params.get("gamma", 0.6)))
    elif operation == "Percentile contrast stretch":
        result = change_luminance(normalized, gray, contrast_stretch(gray, params.get("low", 1), params.get("high", 99)))
    elif operation == "Histogram equalization":
        levels = 65536 if source.dtype == np.uint16 else 256
        result = change_luminance(normalized, gray, histogram_equalization(gray, levels))
    elif operation == "Gaussian smoothing":
        result = gaussian_blur(normalized, params.get("sigma", 1.2))
    elif operation == "Median denoising":
        result = median_filter(normalized, 2 * int(params.get("radius", 1)) + 1)
    elif operation == "Unsharp masking":
        result = unsharp_mask(normalized, params.get("sigma", 1.2), params.get("amount", 1))
    elif operation == "Laplacian sharpening":
        result = laplacian_sharpen(normalized, params.get("strength", 0.35))
    elif operation == "Sobel edge detection":
        result = sobel_edges(normalized)
    else:
        raise ValueError(f"Unknown operation: {operation}")

    output = np.clip(result, 0, 1) * maximum
    if np.issubdtype(source.dtype, np.integer):
        output = np.rint(output)
    output = output.astype(source.dtype)
    if alpha is not None:
        output = np.concatenate((output, alpha[..., None]), axis=2)
    if singleton:
        output = output[None, ...]
    return output, note


def intensity_statistics(image_data):
    """Mean and standard deviation scaled to 0–255 for comparisons."""
    a = np.asarray(image_data)
    if a.ndim == 3 and a.shape[0] == 1 and a.shape[-1] not in (3, 4):
        a = a[0]
    scale = 255 / np.iinfo(a.dtype).max if np.issubdtype(a.dtype, np.integer) else 255
    gray = luminance(a.astype(np.float32)) * scale
    return float(gray.mean()), float(gray.std())


# ------------------ Part 2: Application integration ------------------
# These imports are only for loading files and the existing graphical interface.
from pathlib import Path
from PIL import Image
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton,
                               QComboBox, QStackedWidget, QDoubleSpinBox, QSizePolicy,
                               QMessageBox)
from PySide6.QtCore import Signal
from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


class PoeControlsWidget(QWidget):
    """Operation dropdown, parameter controls and Apply Processing button."""
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.parameter_inputs = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Poe | Image Restoration V3.1</h3>"))
        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)
        self.params_stack = QStackedWidget()
        self.params_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.params_stack)

        for name, (description, specifications) in OPERATIONS.items():
            page = QWidget()
            page_layout = QVBoxLayout(page)
            explanation = QLabel(description)
            explanation.setWordWrap(True)
            page_layout.addWidget(explanation)
            inputs = {}
            for key, label, minimum, maximum, default, step, decimals in specifications:
                page_layout.addWidget(QLabel(label))
                spin = QDoubleSpinBox()
                spin.setDecimals(decimals)
                spin.setRange(minimum, maximum)
                spin.setSingleStep(step)
                spin.setValue(default)
                page_layout.addWidget(spin)
                inputs[key] = spin
            self.parameter_inputs[name] = inputs
            self.params_stack.addWidget(page)
            self.operation_selector.addItem(name)

        self.operation_selector.currentIndexChanged.connect(self.params_stack.setCurrentIndex)
        self.apply_button = QPushButton("Apply Processing")
        self.apply_button.clicked.connect(self._on_apply_clicked)
        layout.addWidget(self.apply_button)
        self.results = QLabel("Load a 2D image to begin. Each operation uses the original image.")
        self.results.setWordWrap(True)
        layout.addWidget(self.results)

    def _on_apply_clicked(self):
        image, _, _ = ImageDataStore().get_image()
        if image is None:
            QMessageBox.information(self, "No image", "Load an image first.")
            return
        operation = self.operation_selector.currentText()
        params = {key: widget.value()
                  for key, widget in self.parameter_inputs[operation].items()}
        params["operation"] = operation
        # The signal is connected to the existing module manager.
        self.process_requested.emit(params)


class PoeImageModule(IImageModule):
    """Implements the interface required by the professor's module loader."""

    def __init__(self):
        self._controls_widget = None

    def get_name(self):
        return "Poe - Image Enhancement"

    def get_supported_formats(self):
        return ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "gif"]

    def create_control_widget(self, parent=None, module_manager=None):
        # The main window deletes old widgets when a module is changed.
        # Always create a fresh widget when this module is activated.
        self._controls_widget = PoeControlsWidget(module_manager, parent)
        self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params):
        if self._controls_widget.module_manager is not None:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def _prepare_viewers_for_new_image(self):
        """Remove only the previous app-managed layers before a new file.

        The shared viewer normally hides old layers and reuses their data.
        When the new file has a different dimensionality (gray vs RGB/RGBA),
        that reuse can leave stale display axes in napari. Fresh layers let
        the existing main window infer the correct dimensionality and reset
        the camera. No shared application code needs to be modified.
        """
        if self._controls_widget is None:
            return
        window = self._controls_widget.window()
        for viewer_name, layer_name in (
            ("processed_viewer", "Processed"),
            ("original_viewer", "Original"),
        ):
            viewer = getattr(window, viewer_name, None)
            if viewer is None:
                continue
            try:
                layer = viewer.layers[layer_name]
            except KeyError:
                continue
            viewer.layers.remove(layer)

    def load_image(self, file_path):
        try:
            with Image.open(file_path) as loaded:
                # Decode supported image types; palette/CMYK images become RGB.
                if loaded.mode == "1":
                    loaded = loaded.convert("L")
                elif loaded.mode == "P":
                    loaded = loaded.convert("RGBA" if "transparency" in loaded.info else "RGB")
                elif loaded.mode == "LA":
                    loaded = loaded.convert("RGBA")
                elif loaded.mode not in ("L", "RGB", "RGBA") and not loaded.mode.startswith("I;16"):
                    loaded = loaded.convert("RGB")
                data = np.array(loaded)
            if data.dtype.kind == "u" and data.dtype.itemsize == 2:
                data = data.astype(np.uint16)
            maximum = float(np.iinfo(data.dtype).max)
            # Decode first; a failed file read should leave the old view intact.
            self._prepare_viewers_for_new_image()
            if self._controls_widget is not None:
                self._controls_widget.results.setText("Image loaded. Select an operation and click Apply Processing.")
            # Fixed grayscale display limits make genuine contrast changes visible.
            metadata = {"name": Path(file_path).name, "contrast_limits": (0, maximum)}
            return True, data, metadata, None
        except Exception as error:
            print(f"Poe module could not load image: {error}")
            return False, None, {}, None

    def process_image(self, image_data, metadata, params=None):
        params = params or {}
        operation = params.get("operation", "Intelligent restoration")
        # This is the actual algorithm call, not merely a function definition.
        result, note = process_array(image_data, operation, params)
        if self._controls_widget is not None:
            before_mean, before_std = intensity_statistics(image_data)
            after_mean, after_std = intensity_statistics(result)
            self._controls_widget.results.setText(
                f"{note}\nBrightness (mean): {before_mean:.1f} → {after_mean:.1f}\n"
                f"Contrast (std): {before_std:.1f} → {after_std:.1f}\n"
                "Statistics describe the change; they do not prove quality.")
        return result
