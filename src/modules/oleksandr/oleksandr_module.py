from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QStackedWidget,
    QDoubleSpinBox,
    QSpinBox,
)
from PySide6.QtCore import Signal
import numpy as np
import imageio

from modules.i_image_module import IImageModule


class BaseParamsWidget(QWidget):
    def get_params(self) -> dict:
        raise NotImplementedError


class NoParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}


class QuantizationParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Bits per channel (1-8):"))
        self.bits_spinbox = QSpinBox()
        self.bits_spinbox.setMinimum(1)
        self.bits_spinbox.setMaximum(8)
        self.bits_spinbox.setValue(4)
        layout.addWidget(self.bits_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"bits": self.bits_spinbox.value()}


class ContrastStretchParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Target Min (0.0-1.0):"))
        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setRange(0.0, 1.0)
        self.min_spinbox.setSingleStep(0.05)
        self.min_spinbox.setValue(0.0)
        layout.addWidget(self.min_spinbox)

        layout.addWidget(QLabel("Target Max (0.0-1.0):"))
        self.max_spinbox = QDoubleSpinBox()
        self.max_spinbox.setRange(0.0, 1.0)
        self.max_spinbox.setSingleStep(0.05)
        self.max_spinbox.setValue(1.0)
        layout.addWidget(self.max_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            "out_min": self.min_spinbox.value(),
            "out_max": self.max_spinbox.value(),
        }


class GammaParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Gamma:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.05, 5.0)
        self.gamma_spinbox.setSingleStep(0.1)
        self.gamma_spinbox.setValue(0.7)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"gamma": self.gamma_spinbox.value()}


class UnsharpParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Sharpening Amount:"))
        self.amount_spinbox = QDoubleSpinBox()
        self.amount_spinbox.setRange(0.0, 5.0)
        self.amount_spinbox.setSingleStep(0.1)
        self.amount_spinbox.setValue(1.2)
        layout.addWidget(self.amount_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"amount": self.amount_spinbox.value()}


class OleksandrControlsWidget(QWidget):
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

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Quantization": QuantizationParamsWidget,
            "Contrast Stretching": ContrastStretchParamsWidget,
            "Histogram Equalization": NoParamsWidget,
            "Power Law (Gamma)": GammaParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Unsharp Masking": UnsharpParamsWidget,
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
        op_name = self.operation_selector.currentText()
        params = self.param_widgets[op_name].get_params()
        params["operation"] = op_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, op_name: str):
        if op_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[op_name])


def _to_float_01(arr: np.ndarray) -> tuple[np.ndarray, float]:
    f = arr.astype(np.float64)
    if np.issubdtype(arr.dtype, np.integer):
        scale = float(np.iinfo(arr.dtype).max)
        return np.clip(f / scale, 0.0, 1.0), scale
    max_val = float(np.max(f)) if f.size > 0 else 1.0
    scale = max_val if max_val > 1.0 else 1.0
    return np.clip(f / scale, 0.0, 1.0), scale


def _from_float_01(norm_arr: np.ndarray, scale: float, orig_dtype: np.dtype) -> np.ndarray:
    clipped = np.clip(norm_arr, 0.0, 1.0)
    if np.issubdtype(orig_dtype, np.integer):
        return np.round(clipped * scale).astype(orig_dtype)
    return (clipped * scale).astype(orig_dtype)


def _op_quantization(img: np.ndarray, bits: int) -> np.ndarray:
    levels = max((2 ** int(bits)) - 1, 1)
    return np.round(img * levels) / levels


def _op_contrast_stretch(img: np.ndarray, out_min: float, out_max: float) -> np.ndarray:
    lo, hi = float(np.min(img)), float(np.max(img))
    if hi <= lo:
        return img.copy()
    stretched = (img - lo) / (hi - lo) * (out_max - out_min) + out_min
    return np.clip(stretched, 0.0, 1.0)


def _op_equalize_channel(ch: np.ndarray) -> np.ndarray:
    u8 = np.round(ch * 255.0).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256)
    cdf = np.cumsum(hist).astype(np.float64)
    nz = cdf[cdf > 0]
    cdf_min = nz[0] if nz.size > 0 else 0.0
    lut = np.clip((cdf - cdf_min) / max(u8.size - cdf_min, 1.0), 0.0, 1.0)
    return lut[u8]


def _op_histogram_equalization(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return _op_equalize_channel(img)
    if img.ndim == 3 and img.shape[2] >= 3:
        out = img.copy()
        for c in range(3):
            out[:, :, c] = _op_equalize_channel(img[:, :, c])
        return out
    return _op_equalize_channel(img)


def _op_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    return np.clip(img ** max(float(gamma), 1e-3), 0.0, 1.0)


def _op_sobel(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] >= 3:
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    else:
        gray = img
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (-p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]) / 8.0
    gy = (-p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) / 8.0
    mag = np.hypot(gx, gy)
    m = float(np.max(mag))
    out = np.clip(mag / m, 0.0, 1.0) if m > 0 else np.zeros_like(gray)
    if img.ndim == 3 and img.shape[2] >= 3:
        rgb_out = np.repeat(out[:, :, None], 3, axis=2)
        if img.shape[2] == 4:
            rgb_out = np.concatenate([rgb_out, img[:, :, 3:4]], axis=2)
        return rgb_out
    return out


def _box_blur_2d(ch: np.ndarray, radius: int = 2) -> np.ndarray:
    r = max(int(radius), 1)
    p = np.pad(ch, ((r, r), (r, r)), mode="edge")
    csum = np.cumsum(np.cumsum(p, axis=0), axis=1)
    h, w = ch.shape
    size = 2 * r + 1
    total = (
        csum[2 * r : 2 * r + h, 2 * r : 2 * r + w]
        - csum[:h, 2 * r : 2 * r + w]
        - csum[2 * r : 2 * r + h, :w]
        + csum[:h, :w]
    )
    return total / float(size * size)


def _op_unsharp(img: np.ndarray, amount: float) -> np.ndarray:
    if img.ndim == 2:
        blur = _box_blur_2d(img, radius=2)
        return np.clip(img + amount * (img - blur), 0.0, 1.0)
    out = img.copy()
    for c in range(min(img.shape[2], 3)):
        blur = _box_blur_2d(img[:, :, c], radius=2)
        out[:, :, c] = np.clip(img[:, :, c] + amount * (img[:, :, c] - blur), 0.0, 1.0)
    return out


class OleksandrImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Oleksandr Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = OleksandrControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            metadata = {"name": file_path.split("/")[-1]}
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        norm_img, scale = _to_float_01(image_data)
        op = params.get("operation")

        if op == "Quantization":
            res = _op_quantization(norm_img, params.get("bits", 4))
        elif op == "Contrast Stretching":
            res = _op_contrast_stretch(norm_img, params.get("out_min", 0.0), params.get("out_max", 1.0))
        elif op == "Histogram Equalization":
            res = _op_histogram_equalization(norm_img)
        elif op == "Power Law (Gamma)":
            res = _op_gamma(norm_img, params.get("gamma", 0.7))
        elif op == "Sobel Edge Detect":
            res = _op_sobel(norm_img)
        elif op == "Unsharp Masking":
            res = _op_unsharp(norm_img, params.get("amount", 1.2))
        else:
            res = norm_img

        return _from_float_01(res, scale, image_data.dtype)
