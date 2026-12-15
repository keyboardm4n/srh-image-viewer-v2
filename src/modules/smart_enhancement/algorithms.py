"""Image enhancement algorithms implemented with NumPy only.

Image decoders are deliberately kept out of this file. Every transformation
accepts and returns a NumPy array, preserves the input shape and dtype, and
leaves the alpha channel of RGBA images unchanged.
"""

from __future__ import annotations

import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3):
        raise ValueError("expected a 2-D grayscale or 3-D channel-last image")
    if image.ndim == 3 and image.shape[-1] not in (1, 3, 4):
        raise ValueError("channel-last images must have 1, 3, or 4 channels")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.dtype.kind not in "uif":
        raise TypeError("image dtype must be an unsigned integer, integer, or float")


def _value_range(image: np.ndarray) -> tuple[float, float]:
    """Return the representable working range for an image."""
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return float(info.min), float(info.max)

    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise ValueError("image must contain at least one finite value")
    data_min = float(finite.min())
    data_max = float(finite.max())
    if 0.0 <= data_min and data_max <= 1.0:
        return 0.0, 1.0
    if data_max == data_min:
        return data_min, data_min + 1.0
    return data_min, data_max


def _split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    work = image.astype(np.float64)
    if image.ndim == 3 and image.shape[-1] == 4:
        return work[..., :3], image[..., 3].copy()
    return work, None


def _finish(
    processed: np.ndarray,
    original: np.ndarray,
    alpha: np.ndarray | None,
) -> np.ndarray:
    low, high = _value_range(original)
    result = np.nan_to_num(processed, nan=low, posinf=high, neginf=low)
    result = np.clip(result, low, high)
    if np.issubdtype(original.dtype, np.integer):
        result = np.rint(result)
    result = result.astype(original.dtype)
    if alpha is not None:
        result = np.concatenate((result, alpha[..., np.newaxis]), axis=-1)
    return result


def _luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[-1] >= 3:
        return (
            0.2126 * image[..., 0]
            + 0.7152 * image[..., 1]
            + 0.0722 * image[..., 2]
        )
    return image[..., 0] if image.ndim == 3 else image


def _replace_luminance(image: np.ndarray, new_luminance: np.ndarray) -> np.ndarray:
    """Change brightness while retaining RGB colour differences."""
    if image.ndim == 3 and image.shape[-1] >= 3:
        difference = new_luminance - _luminance(image)
        return image + difference[..., np.newaxis]
    if image.ndim == 3:
        return new_luminance[..., np.newaxis]
    return new_luminance


def adjust_brightness(image: np.ndarray, percent: float = 10.0) -> np.ndarray:
    """Add a percentage of the available intensity range to every colour channel."""
    _validate_image(image)
    work, alpha = _split_alpha(image)
    low, high = _value_range(image)
    result = work + float(percent) * (high - low) / 100.0
    return _finish(result, image, alpha)


def contrast_stretch(
    image: np.ndarray,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> np.ndarray:
    """Linearly stretch robust percentile bounds to the full intensity range."""
    _validate_image(image)
    if not 0.0 <= low_percentile < high_percentile <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")

    work, alpha = _split_alpha(image)
    low, high = _value_range(image)
    source_low, source_high = np.percentile(
        _luminance(work), (low_percentile, high_percentile)
    )
    if source_high <= source_low:
        return image.copy()
    result = (work - source_low) * (high - low) / (source_high - source_low) + low
    return _finish(result, image, alpha)


def gamma_correction(image: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Apply s = range * r**gamma after normalising intensities to [0, 1]."""
    _validate_image(image)
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    work, alpha = _split_alpha(image)
    low, high = _value_range(image)
    normalised = np.clip((work - low) / (high - low), 0.0, 1.0)
    result = low + (high - low) * np.power(normalised, float(gamma))
    return _finish(result, image, alpha)


def histogram_equalization(image: np.ndarray, bins: int = 256) -> np.ndarray:
    """Equalise the luminance CDF; RGB chroma and RGBA alpha are preserved."""
    _validate_image(image)
    if bins < 2:
        raise ValueError("bins must be at least 2")
    work, alpha = _split_alpha(image)
    low, high = _value_range(image)
    luminance = np.clip(_luminance(work), low, high)
    histogram, edges = np.histogram(luminance.ravel(), bins=bins, range=(low, high))
    cdf = histogram.cumsum(dtype=np.float64)
    nonzero = np.flatnonzero(histogram)
    if nonzero.size <= 1:
        return image.copy()
    cdf_min = cdf[nonzero[0]]
    denominator = luminance.size - cdf_min
    if denominator <= 0:
        return image.copy()
    mapped_values = low + (cdf - cdf_min) * (high - low) / denominator
    indices = np.searchsorted(edges[1:], luminance, side="right")
    indices = np.clip(indices, 0, bins - 1)
    new_luminance = mapped_values[indices]
    result = _replace_luminance(work, new_luminance)
    return _finish(result, image, alpha)


def median_denoise(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Replace each pixel by the median in an odd square neighbourhood."""
    _validate_image(image)
    if size < 3 or size % 2 == 0:
        raise ValueError("median filter size must be an odd integer of at least 3")
    work, alpha = _split_alpha(image)
    was_2d = work.ndim == 2
    channels = work[..., np.newaxis] if was_2d else work
    radius = size // 2
    padded = np.pad(channels, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size), axis=(0, 1)
    )
    result = np.median(windows, axis=(-2, -1))
    if was_2d:
        result = result[..., 0]
    return _finish(result, image, alpha)


def _convolve3x3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    was_2d = image.ndim == 2
    channels = image[..., np.newaxis] if was_2d else image
    padded = np.pad(channels, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (3, 3), axis=(0, 1)
    )
    result = np.einsum("...ij,ij->...", windows, kernel)
    return result[..., 0] if was_2d else result


def sharpen(image: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Unsharp masking: output = image + amount * (image - local blur)."""
    _validate_image(image)
    if amount < 0:
        raise ValueError("sharpening amount must not be negative")
    work, alpha = _split_alpha(image)
    blur_kernel = np.array(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=np.float64,
    ) / 16.0
    blurred = _convolve3x3(work, blur_kernel)
    result = work + float(amount) * (work - blurred)
    return _finish(result, image, alpha)


def automatic_enhancement(image: np.ndarray) -> np.ndarray:
    """Choose a conservative denoise, contrast, tone, and sharpness pipeline.

    Noise is estimated from disagreement with a 3x3 median. A noisy image is
    median-filtered first. Robust 1st/99th percentiles then reject outliers,
    gamma moves mean luminance toward mid-grey, and gentle unsharp masking
    restores edge crispness.
    """
    _validate_image(image)
    low, high = _value_range(image)
    span = high - low

    median_version = median_denoise(image, 3)
    source_luminance = _luminance(_split_alpha(image)[0])
    median_luminance = _luminance(_split_alpha(median_version)[0])
    noise_score = float(np.mean(np.abs(source_luminance - median_luminance)) / span)
    result = median_version if noise_score > 0.025 else image.copy()

    result = contrast_stretch(result, 1.0, 99.0)
    result_work, _ = _split_alpha(result)
    mean_level = float(np.mean((_luminance(result_work) - low) / span))
    if 0.01 < mean_level < 0.99:
        gamma = np.log(0.5) / np.log(mean_level)
        gamma = float(np.clip(gamma, 0.55, 1.8))
        result = gamma_correction(result, gamma)
    return sharpen(result, amount=0.55)
