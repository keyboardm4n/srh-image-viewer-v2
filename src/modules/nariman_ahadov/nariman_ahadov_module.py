"""
Nariman Ahadov's module for the SRH ImageViewer (Imaging Technologies capstone).

All image processing below is written with NumPy only. imageio is used only
to LOAD image files, as the assignment allows. PySide6 is used for the UI.

Operations (16):
  Contrast:   Histogram Equalization, CLAHE, Contrast Stretch (auto),
              Gamma Correction, Auto Gamma, Negative
  Denoising:  Gaussian Blur, Median Filter, Bilateral Filter
  Sharpening: Unsharp Mask, Laplacian Sharpen, High-Frequency Emphasis
  Edges:      Sobel Edges
  Frequency:  Frequency Filter (ideal / gaussian / butterworth, low / high pass)
  Creative:   Pencil Sketch
"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
                               QStackedWidget, QDoubleSpinBox, QSpinBox)
from PySide6.QtCore import Signal
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import imageio  # only for loading image files

from modules.i_image_module import IImageModule


# Image processing algorithms (NumPy only)


# Helpers

def _to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def to_gray(img):
    """RGB -> gray with the ITU-R BT.601 luma weights."""
    img = np.asarray(img)
    if img.ndim == 2:
        return img.astype(np.uint8)
    rgb = img[..., :3].astype(np.float64)
    return _to_uint8(rgb @ np.array([0.299, 0.587, 0.114]))


def _rgb_to_ycbcr(rgb):
    rgb = rgb.astype(np.float64)
    m = np.array([[0.299, 0.587, 0.114],
                  [-0.168736, -0.331264, 0.5],
                  [0.5, -0.418688, -0.081312]])
    ycc = rgb @ m.T
    ycc[..., 1:] += 128.0
    return ycc


def _ycbcr_to_rgb(ycc):
    ycc = ycc.astype(np.float64).copy()
    ycc[..., 1:] -= 128.0
    m = np.array([[1.0, 0.0, 1.402],
                  [1.0, -0.344136, -0.714136],
                  [1.0, 1.772, 0.0]])
    return _to_uint8(ycc @ m.T)


def _on_luminance(func):
    """Decorator: for colour images, apply `func` to the Y (brightness)
    channel only, so colours are not shifted. Gray images pass straight in."""
    def wrapper(img, *args, **kwargs):
        img = np.asarray(img)
        if img.ndim == 2:
            return func(img.astype(np.uint8), *args, **kwargs)
        ycc = _rgb_to_ycbcr(img[..., :3])
        y = _to_uint8(ycc[..., 0])
        ycc[..., 0] = func(y, *args, **kwargs).astype(np.float64)
        return _ycbcr_to_rgb(ycc)
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


def _apply_lut(img, lut):
    """A LookUp Table maps every gray level r in 0..255 to a new level s.
    Indexing the LUT with the image applies it to all pixels at once."""
    return np.asarray(lut, dtype=np.uint8)[img]

# Point (intensity) transformations

@_on_luminance
def negative(img):
    """s = (L - 1) - r"""
    return _apply_lut(img, 255 - np.arange(256))


@_on_luminance
def gamma_correction(img, gamma=0.6):
    """Power law: s = 255 * (r / 255) ** gamma.
    gamma < 1 brightens dark images, gamma > 1 darkens bright ones."""
    r = np.arange(256) / 255.0
    return _apply_lut(img, _to_uint8(255 * r ** gamma))


@_on_luminance
def auto_gamma(img):
    """Picks gamma automatically so the mean brightness moves to mid-gray:
    (mean/255) ** gamma = 0.5  =>  gamma = log(0.5) / log(mean/255)."""
    mean = np.clip(img.mean() / 255.0, 1e-3, 1 - 1e-3)
    gamma = np.log(0.5) / np.log(mean)
    r = np.arange(256) / 255.0
    return _apply_lut(img, _to_uint8(255 * r ** gamma))


@_on_luminance
def contrast_stretch(img, low_pct=1.0, high_pct=99.0):
    """Piece-wise linear stretch. The r1/r2 breakpoints are taken from the
    image's own percentiles, so it adapts to each image."""
    r1, r2 = np.percentile(img, [low_pct, high_pct])
    if r2 <= r1:
        return img.copy()
    r = np.arange(256, dtype=np.float64)
    return _apply_lut(img, _to_uint8((r - r1) * 255.0 / (r2 - r1)))


def _equalization_lut(hist):
    cdf = np.cumsum(hist).astype(np.float64)
    nz = cdf[cdf > 0]
    cdf_min = nz[0] if nz.size else 0.0
    denom = max(cdf[-1] - cdf_min, 1.0)
    return _to_uint8((cdf - cdf_min) / denom * 255.0)


@_on_luminance
def histogram_equalization(img):
    """s_k = 255 * (cumul(k) - cumul_min) / (num_pixels - cumul_min).
    Spreads the histogram over the full 0..255 range."""
    hist = np.bincount(img.ravel(), minlength=256)
    return _apply_lut(img, _equalization_lut(hist))


@_on_luminance
def clahe(img, tiles=8, clip_limit=2.0):
    """Contrast Limited Adaptive Histogram Equalization.

    1. Split the image into tiles x tiles regions.
    2. In each tile compute the histogram, clip it at
       clip_limit * (average bin height) and spread the clipped excess
       evenly over all bins (this limits noise amplification).
    3. Build an equalization LUT per tile.
    4. For every pixel, bilinearly interpolate between the LUTs of the
       4 nearest tile centres (removes visible tile borders).
    """
    H, W = img.shape
    th, tw = int(np.ceil(H / tiles)), int(np.ceil(W / tiles))
    padded = np.pad(img, ((0, th * tiles - H), (0, tw * tiles - W)), mode="reflect")

    # (tiles, tiles, th*tw) view of every tile's pixels
    blocks = padded.reshape(tiles, th, tiles, tw).swapaxes(1, 2).reshape(tiles, tiles, -1)
    n = th * tw
    clip = max(clip_limit * n / 256.0, 1.0)

    luts = np.empty((tiles, tiles, 256), dtype=np.float64)
    for i in range(tiles):
        for j in range(tiles):
            h = np.bincount(blocks[i, j], minlength=256).astype(np.float64)
            excess = np.maximum(h - clip, 0).sum()
            h = np.minimum(h, clip) + excess / 256.0
            luts[i, j] = np.cumsum(h) / n * 255.0

    # Position of each pixel relative to the tile centres
    gy = np.clip((np.arange(H) + 0.5) / th - 0.5, 0, tiles - 1)
    gx = np.clip((np.arange(W) + 0.5) / tw - 0.5, 0, tiles - 1)
    y0 = np.floor(gy).astype(int); y1 = np.minimum(y0 + 1, tiles - 1); wy = (gy - y0)[:, None]
    x0 = np.floor(gx).astype(int); x1 = np.minimum(x0 + 1, tiles - 1); wx = (gx - x0)[None, :]

    Y0, X0 = y0[:, None], x0[None, :]
    Y1, X1 = y1[:, None], x1[None, :]
    v = img
    top = luts[Y0, X0, v] * (1 - wx) + luts[Y0, X1, v] * wx
    bot = luts[Y1, X0, v] * (1 - wx) + luts[Y1, X1, v] * wx
    return _to_uint8(top * (1 - wy) + bot * wy)


# Spatial filtering

def convolve2d(img, kernel):
    """g(x, y) = sum_s sum_t w(s, t) f(x - s, y - t)  (true convolution:
    the kernel is rotated 180 degrees). Borders use reflect padding.
    Returns float64 so negative values (gradients) are kept."""
    img = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    a, b = k.shape[0] // 2, k.shape[1] // 2
    padded = np.pad(img, ((a, a), (b, b)), mode="reflect")
    windows = sliding_window_view(padded, k.shape)      # (H, W, m, n), no copy
    return np.einsum("ijkl,kl->ij", windows, k)


def gaussian_kernel(sigma=1.0, size=None):
    """w(s, t) = K * exp(-(s^2 + t^2) / (2 sigma^2)), normalised to sum 1."""
    if size is None:
        size = 2 * int(np.ceil(3 * sigma)) + 1
    r = np.arange(size) - size // 2
    s, t = np.meshgrid(r, r, indexing="ij")
    k = np.exp(-(s ** 2 + t ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _gaussian_float(y, sigma):
    """Separable Gaussian (a 2D Gaussian = 1D in x, then 1D in y) — same
    result as the 2D kernel but m+n instead of m*n operations per pixel."""
    size = 2 * int(np.ceil(3 * sigma)) + 1
    r = np.arange(size) - size // 2
    g = np.exp(-r ** 2 / (2 * sigma ** 2)); g /= g.sum()
    tmp = convolve2d(y, g[None, :])
    return convolve2d(tmp, g[:, None])


@_on_luminance
def gaussian_blur(img, sigma=1.5):
    """Smoothing / denoising with a Gaussian low-pass kernel."""
    return _to_uint8(_gaussian_float(img, sigma))


@_on_luminance
def median_filter(img, size=3):
    """Each pixel becomes the median of its size x size neighbourhood.
    Non-linear; removes salt-and-pepper noise while keeping edges."""
    size = int(size) | 1                      # force an odd size
    a = size // 2
    padded = np.pad(img, a, mode="reflect")
    windows = sliding_window_view(padded, (size, size))
    out = np.empty(img.shape, dtype=np.uint8)
    step = max(1, 2_000_000 // (img.shape[1] * size * size))   # rows per chunk (limits memory)
    for r in range(0, img.shape[0], step):
        out[r:r + step] = np.median(windows[r:r + step], axis=(-2, -1))
    return out


@_on_luminance
def bilateral_filter(img, radius=3, sigma_space=3.0, sigma_range=25.0):
    """Edge-preserving smoothing. Each neighbour q of pixel p is weighted by
        w = exp(-|p-q|^2 / 2 sigma_s^2) * exp(-(I_p - I_q)^2 / 2 sigma_r^2)
    i.e. close in space AND similar in intensity. Across an edge the
    intensity difference is large, so the weight ~ 0 and the edge stays sharp."""
    f = img.astype(np.float64)
    padded = np.pad(f, radius, mode="reflect")
    H, W = f.shape
    num = np.zeros_like(f); den = np.zeros_like(f)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nb = padded[radius + dy: radius + dy + H, radius + dx: radius + dx + W]
            w = np.exp(-(dy * dy + dx * dx) / (2 * sigma_space ** 2)
                       - (nb - f) ** 2 / (2 * sigma_range ** 2))
            num += w * nb
            den += w
    return _to_uint8(num / den)


@_on_luminance
def unsharp_mask(img, sigma=2.0, amount=1.0):
    """sharp = f + amount * (f - blur(f)).
    (f - blur(f)) is the 'mask' of fine detail; adding it back boosts edges."""
    f = img.astype(np.float64)
    return _to_uint8(f + amount * (f - _gaussian_float(f, sigma)))


@_on_luminance
def laplacian_sharpen(img, strength=1.0):
    """I2 = I1 - strength * (Laplacian * I1), Laplacian kernel
    [[0,1,0],[1,-4,1],[0,1,0]]. strength=1 is the [[0,-1,0],[-1,5,-1],[0,-1,0]] kernel."""
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    f = img.astype(np.float64)
    return _to_uint8(f - strength * convolve2d(f, lap))


def sobel_edges(img):
    """Gradient magnitude sqrt(Gx^2 + Gy^2) with Sobel kernels.
    Returns a gray edge map (normalised to 0..255)."""
    g = to_gray(img).astype(np.float64)
    wx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    wy = wx.T
    mag = np.hypot(convolve2d(g, wx), convolve2d(g, wy))
    return _to_uint8(mag / max(mag.max(), 1e-9) * 255)


# Frequency-domain filtering

def _transfer_function(P, Q, kind, cutoff, order):
    u = np.arange(P)[:, None]; v = np.arange(Q)[None, :]
    D = np.sqrt((u - P / 2) ** 2 + (v - Q / 2) ** 2)
    if kind == "ideal":
        return (D <= cutoff).astype(np.float64)
    if kind == "gaussian":
        return np.exp(-D ** 2 / (2 * cutoff ** 2))
    if kind == "butterworth":
        return 1.0 / (1.0 + (D / cutoff) ** (2 * order))
    raise ValueError("kind must be 'ideal', 'gaussian' or 'butterworth'")


def _filter_freq(f, H_builder):
    """The 7 steps from the lecture: pad to 2M x 2N, multiply by (-1)^(x+y)
    to centre the spectrum, DFT, multiply by H(u,v), IDFT, take the real
    part, undo the centring and crop the top-left M x N."""
    M, N = f.shape
    P, Q = 2 * M, 2 * N
    fp = np.pad(f, ((0, M), (0, N)), mode="reflect")
    centre = (-1.0) ** (np.arange(P)[:, None] + np.arange(Q)[None, :])
    F = np.fft.fft2(fp * centre)
    H = H_builder(P, Q)
    gp = np.real(np.fft.ifft2(H * F)) * centre
    return gp[:M, :N]


@_on_luminance
def frequency_filter(img, kind="butterworth", mode="lowpass", cutoff=60, order=2):
    """Low-pass (smoothing) or high-pass (edges) filter in the frequency domain.
    H_hp = 1 - H_lp."""
    f = img.astype(np.float64)

    def build(P, Q):
        H = _transfer_function(P, Q, kind, cutoff, order)
        return H if mode == "lowpass" else 1.0 - H

    g = _filter_freq(f, build)
    if mode == "highpass":
        g = np.abs(g); g = g / max(g.max(), 1e-9) * 255
    return _to_uint8(g)


@_on_luminance
def high_frequency_emphasis(img, cutoff=40, k1=1.0, k2=1.0, kind="gaussian"):
    """H = k1 + k2 * H_highpass. Keeps the low frequencies (k1) while
    amplifying the high ones (k2) -> sharper image (Gonzalez & Woods ch. 4)."""
    f = img.astype(np.float64)
    g = _filter_freq(f, lambda P, Q: k1 + k2 * (1.0 - _transfer_function(P, Q, kind, cutoff, 2)))
    return _to_uint8(g)


# Creative

def pencil_sketch(img, sigma=8.0):
    """Colour-dodge blend of the gray image with its blurred negative:
    sketch = gray * 255 / (255 - blur(255 - gray)). Flat areas go white,
    edges stay dark -> looks like a pencil drawing."""
    g = to_gray(img).astype(np.float64)
    blurred_neg = _gaussian_float(255.0 - g, sigma)
    return _to_uint8(g * 255.0 / np.maximum(255.0 - blurred_neg, 1.0))


# Metrics

def entropy(img):
    """Shannon entropy of the gray histogram (bits). Higher = more of the
    gray levels are used = more information / contrast."""
    h = np.bincount(to_gray(img).ravel(), minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def rms_contrast(img):
    """Standard deviation of the gray levels."""
    return float(to_gray(img).astype(np.float64).std())


def sharpness(img):
    """Variance of the Laplacian — a standard focus/sharpness measure."""
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return float(convolve2d(to_gray(img), lap).var())


def psnr(reference, test):
    """Peak signal-to-noise ratio in dB (higher = closer to the reference)."""
    mse = np.mean((np.asarray(reference, float) - np.asarray(test, float)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


# User interface: parameter widgets

class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class FormParamsWidget(BaseParamsWidget):
    """Builds its inputs from a list of field descriptions:
       (key, label, 'float' | 'int', min, max, default, step)
       (key, label, 'choice', [options], default)"""
    def __init__(self, fields, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._inputs = {}
        if not fields:
            note = QLabel("This operation has no parameters.")
            note.setStyleSheet("font-style: italic; color: gray;")
            layout.addWidget(note)
        for field in fields:
            key, label, kind = field[0], field[1], field[2]
            layout.addWidget(QLabel(label))
            if kind == "choice":
                box = QComboBox()
                box.addItems(field[3])
                box.setCurrentText(field[4])
            else:
                box = QDoubleSpinBox() if kind == "float" else QSpinBox()
                box.setMinimum(field[3])
                box.setMaximum(field[4])
                box.setValue(field[5])
                box.setSingleStep(field[6])
                if kind == "float":
                    box.setDecimals(2)
            layout.addWidget(box)
            self._inputs[key] = (kind, box)
        layout.addStretch()

    def get_params(self) -> dict:
        params = {}
        for key, (kind, box) in self._inputs.items():
            params[key] = box.currentText() if kind == "choice" else box.value()
        return params


# Operation name (function, parameter fields)
OPERATIONS = {
    "Histogram Equalization": (histogram_equalization, []),
    "CLAHE (Adaptive Equalization)": (clahe, [
        ("tiles", "Tiles per side:", "int", 2, 32, 8, 1),
        ("clip_limit", "Clip limit:", "float", 1.0, 10.0, 2.0, 0.5)]),
    "Contrast Stretch (auto)": (contrast_stretch, [
        ("low_pct", "Dark cut-off (percentile):", "float", 0.0, 20.0, 1.0, 0.5),
        ("high_pct", "Bright cut-off (percentile):", "float", 80.0, 100.0, 99.0, 0.5)]),
    "Gamma Correction": (gamma_correction, [
        ("gamma", "Gamma (<1 brighter, >1 darker):", "float", 0.05, 5.0, 0.6, 0.05)]),
    "Auto Gamma": (auto_gamma, []),
    "Negative": (negative, []),
    "Gaussian Blur": (gaussian_blur, [
        ("sigma", "Sigma (blur strength):", "float", 0.3, 25.0, 1.5, 0.1)]),
    "Median Filter (salt & pepper noise)": (median_filter, [
        ("size", "Window size (odd):", "int", 3, 9, 3, 2)]),
    "Bilateral Filter (edge-preserving)": (bilateral_filter, [
        ("radius", "Radius:", "int", 1, 7, 3, 1),
        ("sigma_space", "Sigma space:", "float", 0.5, 10.0, 3.0, 0.5),
        ("sigma_range", "Sigma range (intensity):", "float", 1.0, 100.0, 25.0, 1.0)]),
    "Unsharp Mask": (unsharp_mask, [
        ("sigma", "Blur sigma:", "float", 0.3, 10.0, 2.0, 0.1),
        ("amount", "Amount:", "float", 0.0, 5.0, 1.0, 0.1)]),
    "Laplacian Sharpen": (laplacian_sharpen, [
        ("strength", "Strength:", "float", 0.0, 3.0, 1.0, 0.1)]),
    "High-Frequency Emphasis": (high_frequency_emphasis, [
        ("cutoff", "Cutoff frequency D0:", "float", 1.0, 500.0, 40.0, 5.0),
        ("k1", "k1 (keep low frequencies):", "float", 0.0, 3.0, 1.0, 0.1),
        ("k2", "k2 (boost high frequencies):", "float", 0.0, 5.0, 1.0, 0.1)]),
    "Sobel Edges": (sobel_edges, []),
    "Frequency Filter": (frequency_filter, [
        ("kind", "Filter type:", "choice", ["ideal", "gaussian", "butterworth"], "butterworth"),
        ("mode", "Mode:", "choice", ["lowpass", "highpass"], "lowpass"),
        ("cutoff", "Cutoff frequency D0:", "float", 1.0, 500.0, 60.0, 5.0),
        ("order", "Butterworth order n:", "int", 1, 10, 2, 1)]),
    "Pencil Sketch": (pencil_sketch, [
        ("sigma", "Blur sigma:", "float", 1.0, 30.0, 8.0, 0.5)]),
}


class NarimanAhadovControlsWidget(QWidget):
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

        for name, (_, fields) in OPERATIONS.items():
            widget = FormParamsWidget(fields)
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        params = self.param_widgets[operation_name].get_params()
        params['operation'] = operation_name  # Add operation name to params
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

# The module itself

def _as_uint8_image(data):
    """Bring any loaded image to uint8, H x W (gray) or H x W x 3 (RGB)."""
    data = np.asarray(data)
    if data.ndim == 3 and data.shape[0] == 1:           # (1, H, W) -> (H, W)
        data = data[0]
    if data.ndim == 3 and data.shape[2] == 4:           # drop alpha channel
        data = data[..., :3]
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[..., 0]
    if data.dtype != np.uint8:                          # e.g. 16-bit TIFF
        d = data.astype(np.float64)
        lo, hi = d.min(), d.max()
        data = _to_uint8((d - lo) / (hi - lo) * 255) if hi > lo else np.zeros(d.shape, np.uint8)
    return data


class NarimanAhadovImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Nariman Ahadov Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = NarimanAhadovControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = _as_uint8_image(imageio.imread(file_path))
            metadata = {
                'name': file_path.replace('\\', '/').split('/')[-1],
                # Show images with their true gray levels (0..255) instead of letting
                # the viewer auto-stretch them, so enhancements are visible honestly.
                'contrast_limits': (0, 255),
            }
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        params = dict(params or {})
        operation = params.pop('operation', None)
        if operation not in OPERATIONS:
            print(f"Unknown operation: {operation}")
            return image_data
        func, _ = OPERATIONS[operation]
        img = _as_uint8_image(image_data)
        out = func(img, **params)
        if img.ndim == 3 and out.ndim == 2:      # keep RGB shape for the viewer
            out = np.stack([out] * 3, axis=-1)
        return out
