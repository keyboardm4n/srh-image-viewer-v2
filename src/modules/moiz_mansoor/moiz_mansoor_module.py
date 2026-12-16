from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QComboBox, QStackedWidget, QDoubleSpinBox, QCheckBox
)
from PySide6.QtCore import Signal
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import imageio  # Allowed for image loading only

from modules.i_image_module import IImageModule


# =====================================================================
# 1. PURE NUMPY VINTAGE FILM RESTORATION ALGORITHMS
# =====================================================================

def remove_color_cast(img_float: np.ndarray, clip_percent: float = 1.5) -> np.ndarray:
    """
    Stage 1: Neutralizes yellow/red/magenta dye fading in old film photos.
    Independently stretches each RGB channel between its low and high percentiles
    so shadows align to true black (0) and highlights align to true white (255).
    """
    if img_float.ndim == 2:
        low, high = np.percentile(img_float, [clip_percent, 100.0 - clip_percent])
        if high <= low:
            return img_float
        return np.clip((img_float - low) * (255.0 / (high - low)), 0.0, 255.0)

    out = np.empty_like(img_float)
    num_channels = min(img_float.shape[2], 3)  # Process R, G, B only (preserve Alpha if RGBA)
    for c in range(num_channels):
        channel = img_float[:, :, c]
        low, high = np.percentile(channel, [clip_percent, 100.0 - clip_percent])
        if high > low:
            out[:, :, c] = np.clip((channel - low) * (255.0 / (high - low)), 0.0, 255.0)
        else:
            out[:, :, c] = channel

    if img_float.shape[2] == 4:
        out[:, :, 3] = img_float[:, :, 3]
    return out


def recover_contrast_scurve(img_float: np.ndarray, strength: float = 0.5, gamma: float = 1.0) -> np.ndarray:
    """
    Stage 2: Restores milky, washed-out shadows and flat contrast using Gamma
    correction blended with a smooth trigonometric S-curve.
    """
    norm = np.clip(img_float / 255.0, 0.0, 1.0)

    if gamma != 1.0 and gamma > 0:
        norm = np.power(norm, gamma)

    # Trigonometric S-curve: deepens darks (<0.5) and lifts highlights (>0.5)
    s_curve = 0.5 * (1.0 - np.cos(np.pi * norm))
    blended = (1.0 - strength) * norm + strength * s_curve
    return np.clip(blended * 255.0, 0.0, 255.0)


def boost_vibrance(img_float: np.ndarray, vibrance: float = 0.45) -> np.ndarray:
    """
    Stage 3: Revives faded colors without oversaturating skin tones.
    Computes perceptual luminance (ITU-R BT.601) and boosts muted pixels
    more strongly than already-vivid pixels.
    """
    if img_float.ndim < 3 or img_float.shape[2] < 3 or vibrance == 0.0:
        return img_float

    rgb = img_float[:, :, :3] / 255.0

    # Perceptual luminance L = 0.299R + 0.587G + 0.114B
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[:, :, np.newaxis]

    # Estimate per-pixel saturation as channel spread (max - min)
    max_rgb = np.max(rgb, axis=2, keepdims=True)
    min_rgb = np.min(rgb, axis=2, keepdims=True)
    sat = max_rgb - min_rgb

    # Adaptive boost: low-saturation pixels receive stronger color revival
    adaptive_scale = 1.0 + vibrance * (1.0 - sat)
    boosted_rgb = lum + adaptive_scale * (rgb - lum)

    out = img_float.copy()
    out[:, :, :3] = np.clip(boosted_rgb * 255.0, 0.0, 255.0)
    return out


def denoise_film_grain(img_float: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Stage 4: Removes analog film grain and dust speckles using a pure-NumPy
    vectorized 2D Median Filter while preserving sharp edges.
    """
    if kernel_size <= 1:
        return img_float

    pad = kernel_size // 2
    if img_float.ndim == 2:
        padded = np.pad(img_float, pad_width=pad, mode="edge")
        windows = sliding_window_view(padded, (kernel_size, kernel_size))
        return np.median(windows, axis=(-2, -1))

    out = img_float.copy()
    num_channels = min(img_float.shape[2], 3)
    for c in range(num_channels):
        padded = np.pad(img_float[:, :, c], pad_width=pad, mode="edge")
        windows = sliding_window_view(padded, (kernel_size, kernel_size))
        out[:, :, c] = np.median(windows, axis=(-2, -1))
    return out


def unsharp_mask_details(img_float: np.ndarray, amount: float = 0.4) -> np.ndarray:
    """
    Stage 5: Restores soft vintage lens focus using a 3x3 Gaussian-weighted
    unsharp mask implemented purely with NumPy sliding windows.
    """
    if amount <= 0.0:
        return img_float

    kernel = np.array([
        [1.0, 2.0, 1.0],
        [2.0, 4.0, 2.0],
        [1.0, 2.0, 1.0]
    ]) / 16.0

    if img_float.ndim == 2:
        padded = np.pad(img_float, pad_width=1, mode="edge")
        windows = sliding_window_view(padded, (3, 3))
        blurred = np.einsum("ijkl,kl->ij", windows, kernel)
        return np.clip(img_float + amount * (img_float - blurred), 0.0, 255.0)

    out = img_float.copy()
    num_channels = min(img_float.shape[2], 3)
    for c in range(num_channels):
        channel = img_float[:, :, c]
        padded = np.pad(channel, pad_width=1, mode="edge")
        windows = sliding_window_view(padded, (3, 3))
        blurred = np.einsum("ijkl,kl->ij", windows, kernel)
        out[:, :, c] = np.clip(channel + amount * (channel - blurred), 0.0, 255.0)
    return out


# =====================================================================
# 2. PARAMETER WIDGETS FOR EACH OPERATION
# =====================================================================

class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class FullRestorationParamsWidget(BaseParamsWidget):
    """Controls for the complete 5-stage Vintage Film Restoration pipeline."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("1. Dye Cast Removal (Clip %):"))
        self.clip_spinbox = QDoubleSpinBox()
        self.clip_spinbox.setRange(0.0, 10.0)
        self.clip_spinbox.setSingleStep(0.5)
        self.clip_spinbox.setValue(1.5)
        layout.addWidget(self.clip_spinbox)

        layout.addWidget(QLabel("2. Contrast S-Curve Strength (0-1):"))
        self.contrast_spinbox = QDoubleSpinBox()
        self.contrast_spinbox.setRange(0.0, 1.0)
        self.contrast_spinbox.setSingleStep(0.1)
        self.contrast_spinbox.setValue(0.45)
        layout.addWidget(self.contrast_spinbox)

        layout.addWidget(QLabel("3. Color Vibrance Boost (-0.5 to 1.5):"))
        self.vibrance_spinbox = QDoubleSpinBox()
        self.vibrance_spinbox.setRange(-0.5, 1.5)
        self.vibrance_spinbox.setSingleStep(0.1)
        self.vibrance_spinbox.setValue(0.45)
        layout.addWidget(self.vibrance_spinbox)

        layout.addWidget(QLabel("4. Lens Clarity / Sharpen (0-1.5):"))
        self.sharpen_spinbox = QDoubleSpinBox()
        self.sharpen_spinbox.setRange(0.0, 1.5)
        self.sharpen_spinbox.setSingleStep(0.1)
        self.sharpen_spinbox.setValue(0.35)
        layout.addWidget(self.sharpen_spinbox)

        self.denoise_checkbox = QCheckBox("5. Denoise Film Grain (3x3 Median)")
        self.denoise_checkbox.setChecked(True)
        layout.addWidget(self.denoise_checkbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'clip_percent': self.clip_spinbox.value(),
            'contrast_strength': self.contrast_spinbox.value(),
            'vibrance': self.vibrance_spinbox.value(),
            'sharpen_amount': self.sharpen_spinbox.value(),
            'denoise': self.denoise_checkbox.isChecked(),
        }


class DyeCastParamsWidget(BaseParamsWidget):
    """Controls for Stage 1 standalone."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Channel Percentile Clip (%):"))
        self.clip_spinbox = QDoubleSpinBox()
        self.clip_spinbox.setRange(0.0, 15.0)
        self.clip_spinbox.setSingleStep(0.5)
        self.clip_spinbox.setValue(2.0)
        layout.addWidget(self.clip_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'clip_percent': self.clip_spinbox.value()}


class ContrastSCurveParamsWidget(BaseParamsWidget):
    """Controls for Stage 2 standalone."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("S-Curve Blend Strength (0-1):"))
        self.strength_spinbox = QDoubleSpinBox()
        self.strength_spinbox.setRange(0.0, 1.0)
        self.strength_spinbox.setSingleStep(0.1)
        self.strength_spinbox.setValue(0.6)
        layout.addWidget(self.strength_spinbox)

        layout.addWidget(QLabel("Gamma (1.0 = neutral):"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.1, 4.0)
        self.gamma_spinbox.setSingleStep(0.1)
        self.gamma_spinbox.setValue(1.0)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'contrast_strength': self.strength_spinbox.value(),
            'gamma': self.gamma_spinbox.value(),
        }


class VibranceParamsWidget(BaseParamsWidget):
    """Controls for Stage 3 standalone."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Vibrance Boost (-0.5 to 1.5):"))
        self.vibrance_spinbox = QDoubleSpinBox()
        self.vibrance_spinbox.setRange(-0.5, 1.5)
        self.vibrance_spinbox.setSingleStep(0.1)
        self.vibrance_spinbox.setValue(0.5)
        layout.addWidget(self.vibrance_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'vibrance': self.vibrance_spinbox.value()}


class DenoiseParamsWidget(BaseParamsWidget):
    """Controls for Stage 4 standalone."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Median Filter Kernel Size:"))
        self.kernel_combo = QComboBox()
        self.kernel_combo.addItems(["3", "5"])
        layout.addWidget(self.kernel_combo)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'kernel_size': int(self.kernel_combo.currentText())}


class SharpenParamsWidget(BaseParamsWidget):
    """Controls for Stage 5 standalone."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Unsharp Mask Amount (0-2.0):"))
        self.amount_spinbox = QDoubleSpinBox()
        self.amount_spinbox.setRange(0.0, 2.0)
        self.amount_spinbox.setSingleStep(0.1)
        self.amount_spinbox.setValue(0.5)
        layout.addWidget(self.amount_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sharpen_amount': self.amount_spinbox.value()}


# =====================================================================
# 3. MODULE CONTROL WIDGET & MAIN MODULE CLASS
# =====================================================================

class MoizMansoorControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Vintage Film Restoration</h3>"))

        layout.addWidget(QLabel("Restoration Stage:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Full Vintage Film Restoration": FullRestorationParamsWidget,
            "1. Dye Cast Removal (White Balance)": DyeCastParamsWidget,
            "2. Faded Black & Contrast S-Curve": ContrastSCurveParamsWidget,
            "3. Smart Color Vibrance Revival": VibranceParamsWidget,
            "4. Film Grain Median Denoise": DenoiseParamsWidget,
            "5. Unsharp Mask Lens Clarity": SharpenParamsWidget,
        }

        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Restoration")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


class MoizMansoorImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Vintage Film Restoration (Moiz Mansoor)"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = MoizMansoorControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim == 2:
                image_data = image_data[np.newaxis, :]
            metadata = {'name': file_path.replace('\\', '/').split('/')[-1]}
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation', "Full Vintage Film Restoration")
        img_float = image_data.astype(np.float64)

        # Handle (1, H, W) grayscale convention from load_image if present
        squeezed = False
        if img_float.ndim == 3 and img_float.shape[0] == 1:
            img_float = img_float[0]
            squeezed = True

        if operation == "Full Vintage Film Restoration":
            if params.get('denoise', True):
                img_float = denoise_film_grain(img_float, kernel_size=3)
            img_float = remove_color_cast(img_float, params.get('clip_percent', 1.5))
            img_float = recover_contrast_scurve(img_float, params.get('contrast_strength', 0.45))
            img_float = boost_vibrance(img_float, params.get('vibrance', 0.45))
            img_float = unsharp_mask_details(img_float, params.get('sharpen_amount', 0.35))

        elif operation == "1. Dye Cast Removal (White Balance)":
            img_float = remove_color_cast(img_float, params.get('clip_percent', 2.0))

        elif operation == "2. Faded Black & Contrast S-Curve":
            img_float = recover_contrast_scurve(
                img_float,
                params.get('contrast_strength', 0.6),
                params.get('gamma', 1.0)
            )

        elif operation == "3. Smart Color Vibrance Revival":
            img_float = boost_vibrance(img_float, params.get('vibrance', 0.5))

        elif operation == "4. Film Grain Median Denoise":
            img_float = denoise_film_grain(img_float, params.get('kernel_size', 3))

        elif operation == "5. Unsharp Mask Lens Clarity":
            img_float = unsharp_mask_details(img_float, params.get('sharpen_amount', 0.5))

        if squeezed:
            img_float = img_float[np.newaxis, :]

        # Preserve original data type safely
        if np.issubdtype(image_data.dtype, np.integer):
            info = np.iinfo(image_data.dtype)
            return np.clip(img_float, info.min, info.max).astype(image_data.dtype)
        return img_float.astype(image_data.dtype)