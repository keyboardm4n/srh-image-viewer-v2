import os

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout, QSpinBox
from PySide6.QtCore import Signal
import numpy as np
import imageio.v2 as imageio  # Used ONLY for loading images (allowed). All processing below is pure NumPy.

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


# =============================================================================
# Helper functions (pure NumPy)
# =============================================================================

def _value_range(dtype):
    """Return (min, max) of the valid intensity range for a dtype."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return None, None  # float images: no fixed range


def _finalize(result: np.ndarray, dtype) -> np.ndarray:
    """Round, clip to the dtype's valid range and cast back.
    Clipping first prevents wrap-around (e.g. 256 -> 0, -1 -> 255 for uint8)."""
    lo, hi = _value_range(dtype)
    if lo is not None:
        result = np.clip(np.round(result), lo, hi)
    return result.astype(dtype)


def _apply_per_channel(image: np.ndarray, func) -> np.ndarray:
    """Apply a 2D function to every colour channel of an image.

    Handles the layouts the loader can produce:
      - (H, W)          grayscale
      - (1, H, W)       grayscale with a leading channel axis (from load_image)
      - (H, W, 3 or 4)  RGB / RGBA  (alpha channel is left untouched)
    Returns a float array with the same shape as the input.
    """
    img = image.astype(np.float64)
    if img.ndim == 2:
        return func(img)
    if img.ndim == 3 and img.shape[0] == 1:
        return func(img[0])[np.newaxis, ...]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        out = img.copy()
        for c in range(3):  # R, G, B only; keep alpha as is
            out[..., c] = func(img[..., c])
        return out
    # Fallback: treat the last axis as channels
    return np.stack([func(img[..., c]) for c in range(img.shape[-1])], axis=-1)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert any supported layout to a 2D float grayscale image (ITU-R BT.601 luma)."""
    img = image.astype(np.float64)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[0] == 1:
        return img[0]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img.mean(axis=-1)


def _gray_to_layout(gray: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Put a 2D result back into the same layout/shape as the original image."""
    if like.ndim == 2:
        return gray
    if like.ndim == 3 and like.shape[0] == 1:
        return gray[np.newaxis, ...]
    if like.ndim == 3 and like.shape[2] in (3, 4):
        out = np.repeat(gray[..., np.newaxis], like.shape[2], axis=2)
        if like.shape[2] == 4:
            out[..., 3] = like[..., 3]  # keep the original alpha
        return out
    return gray


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution of a single-channel image with any odd-sized kernel.

    g(x, y) = sum_s sum_t w(s, t) * f(x - s, y - t)
    The kernel is flipped by 180 degrees (true convolution), borders are
    handled by mirror (reflect) padding. Vectorised: one shifted-slice
    multiply-add per kernel element, no per-pixel Python loops.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")
    flipped = kernel[::-1, ::-1]
    H, W = image.shape
    out = np.zeros((H, W), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            w = flipped[i, j]
            if w != 0.0:
                out += w * padded[i:i + H, j:j + W]
    return out


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Normalised 1D Gaussian kernel, radius = ceil(3*sigma) (covers ~99.7% of the weight)."""
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur: 1D blur along rows, then along columns.
    Cost per pixel is O(2k) instead of O(k^2) for a k x k kernel."""
    k = gaussian_kernel_1d(sigma)
    tmp = convolve2d(image, k[np.newaxis, :])   # horizontal pass
    return convolve2d(tmp, k[:, np.newaxis])    # vertical pass


SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def unsharp_mask(channel: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Sharpening by unsharp masking / high-boost filtering.

    1. blurred = Gaussian blur of the image          (low frequencies)
    2. mask    = image - blurred                      (high frequencies: edges, detail)
    3. result  = image + amount * mask
    amount = 1 is classic unsharp masking, amount > 1 is high-boost filtering.
    """
    blurred = gaussian_blur(channel, sigma)
    mask = channel - blurred
    return channel + amount * mask


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Gradient magnitude M = sqrt(Gx^2 + Gy^2) using the Sobel operators."""
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    return np.sqrt(gx ** 2 + gy ** 2)


def bilateral_filter(channels: np.ndarray, guide: np.ndarray,
                     sigma_s: float, sigma_r: float) -> np.ndarray:
    """Edge-preserving smoothing with a bilateral filter (Tomasi & Manduchi, 1998).

    g(p) = sum_q w(p, q) * f(q) / sum_q w(p, q)
    w(p, q) = exp(-|p - q|^2 / (2 sigma_s^2))            spatial weight: near pixels count more
            * exp(-(I(p) - I(q))^2 / (2 sigma_r^2))      range weight: similar pixels count more

    A Gaussian blur only has the spatial weight, so it averages across edges.
    The range weight drops pixels on the other side of an edge (very different
    brightness), so flat areas are smoothed while edges stay sharp.

    channels: (H, W, C) float array of the channels to filter.
    guide:    (H, W) brightness used for the range weight (luma for colour
              images), so all colour channels share one set of weights.
    Vectorised: one shifted-slice pass per window offset, no per-pixel loops.
    """
    radius = max(1, int(np.ceil(2 * sigma_s)))
    H, W = guide.shape
    C = channels.shape[2]
    pad = ((radius, radius), (radius, radius))
    guide = guide.astype(np.float32)
    g_pad = np.pad(guide, pad, mode="reflect")
    c_pad = np.pad(channels.astype(np.float32), pad + ((0, 0),), mode="reflect")

    num = np.zeros((H, W, C), dtype=np.float32)
    den = np.zeros((H, W), dtype=np.float32)
    w = np.empty((H, W), dtype=np.float32)
    inv_2sr2 = np.float32(-1.0 / (2 * sigma_r ** 2))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius:   # circular window
                continue
            w_s = np.float32(np.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2)))
            ys, xs = radius + dy, radius + dx
            # range weight, computed in place to avoid temporary arrays
            np.subtract(g_pad[ys:ys + H, xs:xs + W], guide, out=w)
            np.square(w, out=w)
            w *= inv_2sr2
            np.exp(w, out=w)
            w *= w_s
            den += w
            for c in range(C):
                num[..., c] += w * c_pad[ys:ys + H, xs:xs + W, c]
    return (num / den[..., None]).astype(np.float64)


# -----------------------------------------------------------------------------
# Point operations and sharpening
# -----------------------------------------------------------------------------

def negative(channel: np.ndarray, hi: float) -> np.ndarray:
    """Image negative: s = (L-1) - r. Bright becomes dark and vice versa."""
    return hi - channel


def contrast_stretch(channel: np.ndarray, hi: float, low_pct: float, high_pct: float) -> np.ndarray:
    """Percentile-based linear contrast stretching.

    r_low / r_high are the low_pct / high_pct percentiles of the image
    (0% / 100% = the plain min / max). Using e.g. 1% / 99% ignores a few
    extreme pixels so they cannot block the stretch.
        s = (r - r_low) * (L-1) / (r_high - r_low), clipped to [0, L-1]
    """
    r_low, r_high = np.percentile(channel, [low_pct, high_pct])
    if r_high <= r_low:
        return channel.copy()  # flat image: nothing to stretch
    return np.clip((channel - r_low) * hi / (r_high - r_low), 0, hi)


# -----------------------------------------------------------------------------
# Colour handling: enhance brightness only, keep colours (YCbCr, ITU-R BT.601)
# -----------------------------------------------------------------------------

def _rgb_to_ycbcr(rgb: np.ndarray, mid: float):
    """Split RGB into luma Y (brightness) and chroma Cb, Cr (colour)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = mid - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = mid + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def _ycbcr_to_rgb(y, cb, cr, mid: float) -> np.ndarray:
    r = y + 1.402 * (cr - mid)
    g = y - 0.344136 * (cb - mid) - 0.714136 * (cr - mid)
    b = y + 1.772 * (cb - mid)
    return np.stack([r, g, b], axis=-1)


def _apply_to_luminance(image: np.ndarray, func, hi: float) -> np.ndarray:
    """Apply an intensity transform to brightness only.

    Grayscale: applied directly.
    Colour: RGB -> YCbCr, transform Y, YCbCr -> RGB. Equalising R, G and B
    separately would change their ratios and shift the colours.
    """
    img = image.astype(np.float64)
    if img.ndim == 3 and img.shape[2] in (3, 4):
        mid = (hi + 1) / 2 if hi >= 255 else hi / 2
        y, cb, cr = _rgb_to_ycbcr(img[..., :3], mid)
        y_new = func(np.clip(y, 0, hi))
        out = img.copy()
        out[..., :3] = _ycbcr_to_rgb(y_new, cb, cr, mid)
        return out
    return _apply_per_channel(image, func)


# -----------------------------------------------------------------------------
# Histogram equalisation (global) and CLAHE
# -----------------------------------------------------------------------------

N_BINS = 256  # number of grey levels used for histograms / lookup tables


def _quantize(channel: np.ndarray, hi: float) -> np.ndarray:
    """Map intensities in [0, hi] to integer bin indices 0..N_BINS-1."""
    idx = np.floor(channel / hi * (N_BINS - 1) + 0.5)
    return np.clip(idx, 0, N_BINS - 1).astype(np.int64)


def histogram_equalization(channel: np.ndarray, hi: float) -> np.ndarray:
    """Global histogram equalisation.

    s_k = (L-1) * sum_{j<=k} p(r_j)   -> a lookup table built from the CDF.
    One histogram, one LUT, applied to every pixel.
    """
    idx = _quantize(channel, hi)
    hist = np.bincount(idx.ravel(), minlength=N_BINS).astype(np.float64)
    cdf = np.cumsum(hist) / idx.size
    lut = cdf * hi                     # LUT: grey level -> new intensity
    return lut[idx]


def _clipped_lut(tile_idx: np.ndarray, clip_limit: float, hi: float) -> np.ndarray:
    """Build the equalisation LUT for one tile, with contrast limiting.

    1. Histogram of the tile.
    2. Clip every bin at `clip` and collect the excess counts.
    3. Spread the excess evenly over all bins (keeps the total count).
    4. CDF of the clipped histogram -> LUT.
    Clipping caps the slope of the CDF, i.e. how strongly contrast can be
    stretched, which stops noise in flat regions from being amplified.
    """
    n = tile_idx.size
    hist = np.bincount(tile_idx.ravel(), minlength=N_BINS).astype(np.float64)
    clip = max(1.0, clip_limit * n / N_BINS)   # clip_limit is relative to a flat histogram
    excess = np.maximum(hist - clip, 0).sum()
    hist = np.minimum(hist, clip) + excess / N_BINS
    cdf = np.cumsum(hist) / n
    return cdf * hi


def clahe(channel: np.ndarray, hi: float, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation (from scratch).

    1. Split the image into grid x grid tiles.
    2. Build a contrast-limited LUT for every tile.
    3. For each pixel, look up its value in the LUTs of the 4 nearest tile
       centres and blend them with bilinear interpolation (no visible tile seams).
    """
    H, W = channel.shape
    gy, gx = max(1, min(grid, H)), max(1, min(grid, W))
    idx = _quantize(channel, hi)

    # Tile boundaries and centres
    ry = np.linspace(0, H, gy + 1).round().astype(int)
    rx = np.linspace(0, W, gx + 1).round().astype(int)
    cy = (ry[:-1] + ry[1:] - 1) / 2.0
    cx = (rx[:-1] + rx[1:] - 1) / 2.0

    # Step 1 + 2: one LUT per tile -> array of shape (gy, gx, N_BINS)
    luts = np.empty((gy, gx, N_BINS), dtype=np.float64)
    for i in range(gy):
        for j in range(gx):
            luts[i, j] = _clipped_lut(idx[ry[i]:ry[i + 1], rx[j]:rx[j + 1]], clip_limit, hi)

    # Step 3: fractional tile coordinate of every row / column
    # (np.interp clamps at the borders, so edge pixels use the nearest tiles)
    fy = np.interp(np.arange(H), cy, np.arange(gy))
    fx = np.interp(np.arange(W), cx, np.arange(gx))
    y0 = np.floor(fy).astype(int); y1 = np.minimum(y0 + 1, gy - 1); wy = (fy - y0)[:, None]
    x0 = np.floor(fx).astype(int); x1 = np.minimum(x0 + 1, gx - 1); wx = (fx - x0)[None, :]

    Y0, Y1 = y0[:, None], y1[:, None]
    X0, X1 = x0[None, :], x1[None, :]
    top = (1 - wx) * luts[Y0, X0, idx] + wx * luts[Y0, X1, idx]
    bottom = (1 - wx) * luts[Y1, X0, idx] + wx * luts[Y1, X1, idx]
    return (1 - wy) * top + wy * bottom


# =============================================================================
# Parameter widgets for the different operations
# =============================================================================

class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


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


class GaussianParamsWidget(BaseParamsWidget):
    """A widget for Gaussian blur parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Sigma (Standard Deviation):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setMinimum(0.1)
        self.sigma_spinbox.setMaximum(25.0)
        self.sigma_spinbox.setValue(1.0)
        self.sigma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.sigma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma': self.sigma_spinbox.value()}


class PowerLawParamsWidget(BaseParamsWidget):
    """A widget for Power Law (Gamma) Transformation."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Gamma:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setMinimum(0.01)
        self.gamma_spinbox.setMaximum(5.0)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'gamma': self.gamma_spinbox.value()}


class ClaheParamsWidget(BaseParamsWidget):
    """A widget for CLAHE parameters: clip limit and tile grid size."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Clip limit (higher = more contrast, more noise):"))
        self.clip_spinbox = QDoubleSpinBox()
        self.clip_spinbox.setMinimum(1.0)
        self.clip_spinbox.setMaximum(10.0)
        self.clip_spinbox.setValue(2.0)
        self.clip_spinbox.setSingleStep(0.5)
        layout.addWidget(self.clip_spinbox)

        layout.addWidget(QLabel("Tile grid size (N x N tiles):"))
        self.grid_spinbox = QSpinBox()
        self.grid_spinbox.setMinimum(2)
        self.grid_spinbox.setMaximum(32)
        self.grid_spinbox.setValue(8)
        layout.addWidget(self.grid_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'clip_limit': self.clip_spinbox.value(),
                'grid': self.grid_spinbox.value()}


class SharpenParamsWidget(BaseParamsWidget):
    """A widget for unsharp masking: blur radius (sigma) and strength (amount)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Detail size - blur sigma (larger = coarser details):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setMinimum(0.5)
        self.sigma_spinbox.setMaximum(10.0)
        self.sigma_spinbox.setValue(1.5)
        self.sigma_spinbox.setSingleStep(0.5)
        layout.addWidget(self.sigma_spinbox)

        layout.addWidget(QLabel("Strength - amount (1 = unsharp mask, >1 = high-boost):"))
        self.amount_spinbox = QDoubleSpinBox()
        self.amount_spinbox.setMinimum(0.0)
        self.amount_spinbox.setMaximum(5.0)
        self.amount_spinbox.setValue(1.0)
        self.amount_spinbox.setSingleStep(0.25)
        layout.addWidget(self.amount_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma': self.sigma_spinbox.value(),
                'amount': self.amount_spinbox.value()}


class BilateralParamsWidget(BaseParamsWidget):
    """A widget for the bilateral filter: spatial and range sigma."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Spatial sigma (neighbourhood size, pixels):"))
        self.sigma_s_spinbox = QDoubleSpinBox()
        self.sigma_s_spinbox.setMinimum(0.5)
        self.sigma_s_spinbox.setMaximum(6.0)
        self.sigma_s_spinbox.setValue(3.0)
        self.sigma_s_spinbox.setSingleStep(0.5)
        layout.addWidget(self.sigma_s_spinbox)

        layout.addWidget(QLabel("Range sigma (grey levels; smaller = keeps more edges):"))
        self.sigma_r_spinbox = QDoubleSpinBox()
        self.sigma_r_spinbox.setMinimum(1.0)
        self.sigma_r_spinbox.setMaximum(150.0)
        self.sigma_r_spinbox.setValue(30.0)
        self.sigma_r_spinbox.setSingleStep(5.0)
        layout.addWidget(self.sigma_r_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma_s': self.sigma_s_spinbox.value(),
                'sigma_r': self.sigma_r_spinbox.value()}


class ContrastStretchParamsWidget(BaseParamsWidget):
    """A widget for percentile-based contrast stretching."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Lower percentile (%) mapped to black:"))
        self.low_spinbox = QDoubleSpinBox()
        self.low_spinbox.setRange(0.0, 49.0)
        self.low_spinbox.setValue(1.0)
        self.low_spinbox.setSingleStep(0.5)
        layout.addWidget(self.low_spinbox)

        layout.addWidget(QLabel("Upper percentile (%) mapped to white:"))
        self.high_spinbox = QDoubleSpinBox()
        self.high_spinbox.setRange(51.0, 100.0)
        self.high_spinbox.setValue(99.0)
        self.high_spinbox.setSingleStep(0.5)
        layout.addWidget(self.high_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'low_pct': self.low_spinbox.value(),
                'high_pct': self.high_spinbox.value()}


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
                spinbox = QDoubleSpinBox()
                spinbox.setMinimum(-100.0)
                spinbox.setMaximum(100.0)
                spinbox.setValue(0.0)
                # Set center to 1.0 for an identity-like default
                if r == 1 and c == 1:
                    spinbox.setValue(1.0)
                grid_layout.addWidget(spinbox, r, c)
                row_inputs.append(spinbox)
            self.kernel_inputs.append(row_inputs)
        layout.addLayout(grid_layout)

    def get_params(self) -> dict:
        kernel = np.array([[spinbox.value() for spinbox in row] for row in self.kernel_inputs])
        return {'kernel': kernel}


# =============================================================================
# Control panel
# =============================================================================

class AnirudhControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Anirudh's Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "CLAHE (Adaptive Contrast)": ClaheParamsWidget,
            "Histogram Equalization": NoParamsWidget,
            "Bilateral Filter (Edge-Preserving Smoothing)": BilateralParamsWidget,
            "Sharpening (Unsharp Mask)": SharpenParamsWidget,
            "Contrast Stretching": ContrastStretchParamsWidget,
            "Negative": NoParamsWidget,
            "Gaussian Blur": GaussianParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Power Law (Gamma)": PowerLawParamsWidget,
            "Convolution": ConvolutionParamsWidget,
        }

        for name, widget_class in operations.items():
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
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


# =============================================================================
# The module
# =============================================================================

class AnirudhImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Anirudh Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]  # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = AnirudhControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # The control widget holds a reference to the module manager,
        # which applies the processing to the currently displayed image.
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

            metadata = {'name': os.path.basename(file_path)}  # works with / and \\ paths
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        dtype = image_data.dtype

        if operation == "CLAHE (Adaptive Contrast)":
            clip_limit = params.get('clip_limit', 2.0)
            grid = params.get('grid', 8)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_to_luminance(
                image_data, lambda ch: clahe(ch, hi, clip_limit, grid), hi)

        elif operation == "Histogram Equalization":
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_to_luminance(
                image_data, lambda ch: histogram_equalization(ch, hi), hi)

        elif operation == "Bilateral Filter (Edge-Preserving Smoothing)":
            sigma_s = params.get('sigma_s', 3.0)
            sigma_r = params.get('sigma_r', 30.0)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            # sigma_r is given in 8-bit grey levels; rescale for other bit depths
            sigma_r = max(sigma_r * hi / 255.0, 1e-6)
            img = image_data.astype(np.float64)
            if img.ndim == 2:
                result = bilateral_filter(img[..., None], img, sigma_s, sigma_r)[..., 0]
            elif img.ndim == 3 and img.shape[0] == 1:
                result = bilateral_filter(img[0][..., None], img[0], sigma_s, sigma_r)[..., 0][np.newaxis, ...]
            else:
                # Colour: one set of weights from brightness, applied to R, G, B; alpha kept
                result = img.copy()
                result[..., :3] = bilateral_filter(img[..., :3], _to_gray(img), sigma_s, sigma_r)

        elif operation == "Sharpening (Unsharp Mask)":
            sigma = params.get('sigma', 1.5)
            amount = params.get('amount', 1.0)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            # Sharpen brightness only, so edges do not get coloured fringes
            result = _apply_to_luminance(
                image_data, lambda ch: unsharp_mask(ch, sigma, amount), hi)

        elif operation == "Contrast Stretching":
            low_pct = params.get('low_pct', 1.0)
            high_pct = params.get('high_pct', 99.0)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_to_luminance(
                image_data, lambda ch: contrast_stretch(ch, hi, low_pct, high_pct), hi)

        elif operation == "Negative":
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_per_channel(image_data, lambda ch: negative(ch, hi))

        elif operation == "Gaussian Blur":
            sigma = params.get('sigma', 1.0)
            result = _apply_per_channel(image_data, lambda ch: gaussian_blur(ch, sigma))

        elif operation == "Sobel Edge Detect":
            gray = _to_gray(image_data)
            magnitude = sobel_magnitude(gray)
            # Rescale magnitude to the full intensity range for display
            hi = _value_range(dtype)[1] or 1.0
            peak = magnitude.max()
            if peak > 0:
                magnitude = magnitude / peak * hi
            result = _gray_to_layout(magnitude, image_data)

        elif operation == "Power Law (Gamma)":
            # s = (L-1) * (r / (L-1)) ** gamma
            gamma = params.get('gamma', 1.0)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_per_channel(image_data, lambda ch: hi * np.power(ch / hi, gamma))

        elif operation == "Convolution":
            kernel = params.get('kernel')
            if kernel is None:
                return image_data.copy()
            result = _apply_per_channel(image_data, lambda ch: convolve2d(ch, kernel))

        else:
            return image_data.copy()  # Unknown operation: return unchanged

        # Ensure output has the same dtype (and a valid range) as the input
        return _finalize(result, dtype)