from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox
from PySide6.QtCore import Signal
import numpy as np
import imageio
from numpy.lib.stride_tricks import sliding_window_view

from modules.i_image_module import IImageModule


# ---------- The seven effects ----------
# Each one gets a single 2D picture with values from 0 (black) to 1 (white).

def negative(x, value):
    return 1.0 - x


def log_transform(x, value):
    # s = c * log(1 + r), with c chosen so that white stays white
    return np.log1p(x * 255) / np.log(256)


def sigmoid(x, alpha):
    # S-shaped curve centred on middle gray (128)
    return 1.0 / (1.0 + np.exp(-alpha * (x * 255 - 128)))


def histogram_equalization(x, value):
    levels = np.rint(x * 255).astype(int)
    counts = np.bincount(levels.ravel(), minlength=256)  # pixels per gray level
    lookup_table = np.cumsum(counts) / levels.size       # running total, 0 to 1
    return lookup_table[levels]


def box_blur(x, size):
    # Each pixel becomes the average of the square around it.
    # Averaging downwards and then sideways gives the same result, but faster.
    pad = int(size) // 2
    for axis in (0, 1):
        width = [(pad, pad) if a == axis else (0, 0) for a in (0, 1)]
        padded = np.pad(x, width, mode="symmetric")  # mirror the edges
        x = sliding_window_view(padded, int(size), axis=axis).mean(axis=-1)
    return x


def laplacian_sharpen(x, value):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    padded = np.pad(x, 1, mode="symmetric")
    squares = sliding_window_view(padded, (3, 3))  # 3x3 square around each pixel
    return np.sum(squares * kernel, axis=(2, 3))


def gaussian_lowpass(x, cutoff):
    rows, cols = x.shape
    P, Q = 2 * rows, 2 * cols                  # padded size
    u = np.fft.fftfreq(P) * P                  # distance from zero frequency
    v = np.fft.fftfreq(Q) * Q
    distance_squared = u[:, None] ** 2 + v[None, :] ** 2
    H = np.exp(-distance_squared / (2 * cutoff ** 2))
    F = np.fft.fft2(x, s=(P, Q))               # picture -> frequencies
    result = np.real(np.fft.ifft2(H * F))      # filter, then go back
    return result[:rows, :cols]


# name: (function, setting label, default, minimum, maximum, step)
OPERATIONS = {
    "Negative": (negative, None, 0, 0, 0, 0),
    "Log Transform": (log_transform, None, 0, 0, 0, 0),
    "Sigmoid": (sigmoid, "Alpha (strength):", 0.05, 0.01, 1.0, 0.01),
    "Histogram Equalization": (histogram_equalization, None, 0, 0, 0, 0),
    "Box Blur": (box_blur, "Box size (pixels):", 5, 3, 51, 2),
    "Laplacian Sharpening": (laplacian_sharpen, None, 0, 0, 0, 0),
    "Gaussian Low-Pass (Fourier)": (gaussian_lowpass, "Cutoff (smaller = blurrier):", 30, 1, 1000, 5),
}


# ---------- Buttons and menus ----------

class ParamsWidget(QWidget):
    """Shows one number box if the effect needs a setting."""
    def __init__(self, label, default, minimum, maximum, step, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.spinbox = None
        if label is None:
            layout.addWidget(QLabel("This operation has no settings."))
        else:
            layout.addWidget(QLabel(label))
            self.spinbox = QDoubleSpinBox()
            self.spinbox.setRange(minimum, maximum)
            self.spinbox.setSingleStep(step)
            self.spinbox.setValue(default)
            layout.addWidget(self.spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"value": self.spinbox.value() if self.spinbox else 0}


class HusseinMonemControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))
        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        for name, (_, label, default, minimum, maximum, step) in OPERATIONS.items():
            self.params_stack.addWidget(ParamsWidget(label, default, minimum, maximum, step))
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentIndexChanged.connect(self.params_stack.setCurrentIndex)

    def _on_apply_clicked(self):
        params = self.params_stack.currentWidget().get_params()
        params["operation"] = self.operation_selector.currentText()
        self.process_requested.emit(params)


# ---------- The module itself ----------

class HusseinMonemImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Hussein Monem Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = HusseinMonemControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim == 2:  # grayscale
                image_data = image_data[np.newaxis, :]
            metadata = {"name": file_path.split("/")[-1]}
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get("operation")
        if operation not in OPERATIONS:
            return image_data.copy()
        function = OPERATIONS[operation][0]
        value = params.get("value", OPERATIONS[operation][2])
        if operation == "Box Blur":
            value = int(value) | 1  # force an odd box size

        # Scale the picture to 0..1
        if np.issubdtype(image_data.dtype, np.integer):
            top = np.iinfo(image_data.dtype).max
        else:
            top = max(float(image_data.max()), 1.0)
        data = image_data.astype(float) / top
        result = data.copy()

        def run(plane):
            return np.clip(function(plane, value), 0, 1)

        if data.ndim == 2:
            result = run(data)
        elif data.shape[-1] in (3, 4):  # colour: do R, G, B; keep transparency
            for i in range(3):
                result[..., i] = run(data[..., i])
        else:  # grayscale stored as (1, height, width)
            for i in range(data.shape[0]):
                result[i] = run(data[i])

        result = result * top
        if np.issubdtype(image_data.dtype, np.integer):
            result = np.rint(result)
        return result.astype(image_data.dtype)