"""Hadi Youssef's module for the SRH ImageViewer.

Operations: CLAHE, bilateral filter and cartoon effect.
imageio only loads files; all image processing is written with NumPy.
"""
import os

import imageio
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QLabel, QPushButton, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from modules.i_image_module import IImageModule


# --- Helpers ---------------------------------------------------------------
# All algorithms work on a 2D float image with values in [0, 1].

def value_range(image):
    """Lowest and highest value that the image's data type should represent."""
    if image.dtype == bool:
        return 0.0, 1.0
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return float(info.min), float(info.max)
    return float(image.min()), float(image.max())


def is_colour(image):
    return image.ndim == 3 and image.shape[2] in (3, 4)


def to_gray(image):
    """Luminance: the eye is most sensitive to green and least to blue."""
    if is_colour(image):
        return image[..., :3] @ np.array([0.299, 0.587, 0.114])
    return image


def apply_to_luminance(image, func):
    """Run func on the brightness only, so that colours keep their hue."""
    if not is_colour(image):
        return func(image)
    old = to_gray(image)
    change = func(old) - old
    return image[..., :3] + change[..., np.newaxis]


def apply_per_channel(image, func):
    if not is_colour(image):
        return func(image)
    return np.stack([func(image[..., c]) for c in range(3)], axis=-1)


# --- Algorithms ------------------------------------------------------------

def clahe(gray, tiles=8, clip_limit=3.0, bins=256):
    """Contrast Limited Adaptive Histogram Equalization.

    1. Split the image into tiles x tiles regions.
    2. Clip each region's histogram and share the excess among all bins.
       This limits the slope of the CDF, and so the amplification of noise.
    3. Use each region's CDF as its grey level mapping.
    4. Blend the mappings of the 4 nearest regions (bilinear interpolation),
       so that no borders are visible between regions.
    """
    h, w = gray.shape
    tiles = max(1, min(tiles, h, w))
    levels = np.clip((gray * (bins - 1)).round(), 0, bins - 1).astype(int)
    y_edges = np.linspace(0, h, tiles + 1).astype(int)
    x_edges = np.linspace(0, w, tiles + 1).astype(int)

    mappings = np.zeros((tiles, tiles, bins))
    for i in range(tiles):
        for j in range(tiles):
            tile = levels[y_edges[i]:y_edges[i + 1], x_edges[j]:x_edges[j + 1]]
            hist = np.bincount(tile.ravel(), minlength=bins).astype(float)
            limit = clip_limit * tile.size / bins
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / bins
            mappings[i, j] = np.cumsum(hist) / tile.size

    # Position of every pixel measured in tiles, relative to the tile centres.
    y = np.clip((np.arange(h) + 0.5) * tiles / h - 0.5, 0, tiles - 1)
    x = np.clip((np.arange(w) + 0.5) * tiles / w - 0.5, 0, tiles - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, tiles - 1), np.minimum(x0 + 1, tiles - 1)
    wy, wx = (y - y0)[:, np.newaxis], (x - x0)[np.newaxis, :]

    def look_up(rows, cols):
        return mappings[rows[:, np.newaxis], cols[np.newaxis, :], levels]

    top = (1 - wx) * look_up(y0, x0) + wx * look_up(y0, x1)
    bottom = (1 - wx) * look_up(y1, x0) + wx * look_up(y1, x1)
    return (1 - wy) * top + wy * bottom


def bilateral_filter(gray, sigma_space=2.0, sigma_range=0.1):
    """Edge-preserving smoothing.

    Each pixel becomes a weighted mean of its neighbours. The weight is
    (Gaussian of the distance) * (Gaussian of the difference in brightness),
    so pixels on the other side of an edge hardly count.

    The loop runs over neighbour offsets, not over pixels: for each offset the
    whole shifted image is processed at once.
    """
    h, w = gray.shape
    radius = max(1, int(np.ceil(2 * sigma_space)))
    padded = np.pad(gray, radius, mode="symmetric")
    total = np.zeros_like(gray)
    weights = np.zeros_like(gray)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            neighbour = padded[radius + dy:radius + dy + h,
                               radius + dx:radius + dx + w]
            spatial = np.exp(-(dy * dy + dx * dx) / (2 * sigma_space ** 2))
            similarity = np.exp(-(neighbour - gray) ** 2 / (2 * sigma_range ** 2))
            weight = spatial * similarity
            total += weight * neighbour
            weights += weight
    return total / weights


def sobel_magnitude(gray):
    p = np.pad(gray, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:])
    return np.hypot(gx, gy)


def cartoon(image, colours=6, edge_threshold=0.4):
    """Smooth with the bilateral filter, reduce the tones, draw dark outlines."""
    smooth = apply_per_channel(image, lambda c: bilateral_filter(c, 3.0, 0.1))
    flat = np.round(smooth * (colours - 1)) / (colours - 1)
    edges = sobel_magnitude(to_gray(smooth)) > edge_threshold
    flat[edges] = 0
    return flat


# --- User interface --------------------------------------------------------

class ParamsWidget(QWidget):
    """Builds one input per parameter: (key, label, min, max, default, step).

    Integer defaults give an integer input, float defaults a decimal one.
    """
    def __init__(self, description, fields, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        text = QLabel(description)
        text.setWordWrap(True)
        text.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(text)
        self.inputs = {}
        for key, label, minimum, maximum, default, step in fields:
            layout.addWidget(QLabel(label))
            box = QSpinBox() if isinstance(default, int) else QDoubleSpinBox()
            box.setRange(minimum, maximum)
            box.setSingleStep(step)
            box.setValue(default)
            layout.addWidget(box)
            self.inputs[key] = box
        layout.addStretch()

    def get_params(self) -> dict:
        return {key: box.value() for key, box in self.inputs.items()}


OPERATIONS = {
    "CLAHE (Local Contrast)": (
        "Brings out local detail in dark or flat regions.",
        [("tiles", "Tiles per side:", 1, 32, 8, 1),
         ("clip_limit", "Clip limit (higher = stronger):", 1.0, 20.0, 3.0, 0.5)]),
    "Bilateral Filter (Denoise)": (
        "Removes noise but keeps edges sharp.",
        [("sigma_space", "Spatial sigma (pixels):", 0.5, 6.0, 2.0, 0.5),
         ("sigma_range", "Range sigma (0-1):", 0.01, 1.0, 0.1, 0.01)]),
    "Cartoon Effect": (
        "Bilateral filter + fewer tones + Sobel outlines.",
        [("colours", "Tones per channel:", 2, 16, 6, 1),
         ("edge_threshold", "Edge threshold (lower = more lines):",
          0.05, 4.0, 0.4, 0.05)]),
}


class HadiYoussefControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))
        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)
        for name, (description, fields) in OPERATIONS.items():
            widget = ParamsWidget(description, fields)
            self.param_widgets[name] = widget
            self.params_stack.addWidget(widget)
            self.operation_selector.addItem(name)
        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.operation_selector.currentIndexChanged.connect(
            self.params_stack.setCurrentIndex)
        self.apply_button.clicked.connect(self._on_apply_clicked)

    def _on_apply_clicked(self):
        name = self.operation_selector.currentText()
        params = self.param_widgets[name].get_params()
        params["operation"] = name
        self.process_requested.emit(params)


# --- Module ----------------------------------------------------------------

class HadiYoussefImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Hadi Youssef Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        # Always build a new widget: the main window deletes the old one when
        # the user switches modules, so a stored widget could not be reused.
        self._controls_widget = HadiYoussefControlsWidget(module_manager, parent)
        self._controls_widget.process_requested.connect(
            self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        manager = self._controls_widget.module_manager
        if manager:
            manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image = np.asarray(imageio.imread(file_path))
            if image.ndim == 3 and image.shape[2] == 2:  # grey + alpha
                image = image[..., 0]
            if image.ndim != 2 and not is_colour(image):
                raise ValueError(f"unsupported image shape {image.shape}")
            if image.ndim == 2 and image.dtype == np.uint8:
                # The viewer reuses its layer and fails when a grey image
                # follows a colour one, so always pass on 3 channels.
                image = np.stack([image] * 3, axis=-1)
            metadata = {"name": os.path.basename(file_path)}
            if image.dtype == np.uint8:
                # Same display scale on both sides, for a fair comparison.
                metadata["contrast_limits"] = (0, 255)
            return True, image, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict,
                      params: dict) -> np.ndarray:
        params = dict(params)
        operation = params.pop("operation", None)

        low, high = value_range(image_data)
        if high <= low:
            return image_data.copy()  # flat image: nothing to enhance
        image = (image_data.astype(float) - low) / (high - low)

        if operation == "CLAHE (Local Contrast)":
            result = apply_to_luminance(image, lambda g: clahe(g, **params))
        elif operation == "Bilateral Filter (Denoise)":
            result = apply_per_channel(
                image, lambda c: bilateral_filter(c, **params))
        elif operation == "Cartoon Effect":
            result = cartoon(image[..., :3] if is_colour(image) else image, **params)
        else:
            return image_data.copy()

        # Back to the original layout, value range and data type.
        if is_colour(image_data):
            output = image.copy()  # keeps the alpha channel, if there is one
            output[..., :3] = result
        else:
            output = result
        output = np.clip(output, 0, 1) * (high - low) + low
        if np.issubdtype(image_data.dtype, np.integer):
            output = np.round(output)
        return output.astype(image_data.dtype)
