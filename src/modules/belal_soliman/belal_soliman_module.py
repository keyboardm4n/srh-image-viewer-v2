from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton,
                               QComboBox, QStackedWidget, QDoubleSpinBox)
from PySide6.QtCore import Signal
import numpy as np
import imageio
import skimage.exposure

from modules.i_image_module import IImageModule


# ---------- Helper functions ----------

def is_color(img):
    """True if the image is RGB or RGBA (last axis has 3 or 4 channels)."""
    return img.ndim == 3 and img.shape[-1] in (3, 4)


def max_value_for(dtype):
    """Brightest possible value for this image type (255 for normal images)."""
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).max)
    return 1.0


def to_gray(img):
    """Turn a color image into one gray channel. Gray images stay the same."""
    if is_color(img):
        rgb = img[..., :3].astype(float)
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return img.astype(float)


def apply_to_color_channels(img, func):
    """Run func on R, G, B separately. Alpha (transparency) is left untouched."""
    if is_color(img):
        out = img.astype(float).copy()
        for c in range(3):
            out[..., c] = func(img[..., c].astype(float))
        return out
    return func(img.astype(float))


# ---------- Parameter widgets (the inputs on the left panel) ----------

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


class ContrastStretchingParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("New Minimum Intensity (0-255):"))
        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setRange(0.0, 255.0)
        self.min_spinbox.setValue(0.0)
        layout.addWidget(self.min_spinbox)

        layout.addWidget(QLabel("New Maximum Intensity (0-255):"))
        self.max_spinbox = QDoubleSpinBox()
        self.max_spinbox.setRange(0.0, 255.0)
        self.max_spinbox.setValue(255.0)
        layout.addWidget(self.max_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'new_min': self.min_spinbox.value(),
                'new_max': self.max_spinbox.value()}


class ThresholdParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Threshold (0-255):"))
        self.threshold_spinbox = QDoubleSpinBox()
        self.threshold_spinbox.setRange(0.0, 255.0)
        self.threshold_spinbox.setValue(128.0)
        layout.addWidget(self.threshold_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'threshold': self.threshold_spinbox.value()}


# ---------- Control panel ----------

class BelalSolimanControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Belal's Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Contrast Stretching": ContrastStretchingParamsWidget,
            "Image Negative": NoParamsWidget,
            "Threshold (Black & White)": ThresholdParamsWidget,
            "Log Transform": NoParamsWidget,
            "Histogram Equalization": NoParamsWidget,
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
        params = self.param_widgets[operation_name].get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


# ---------- The module itself ----------

class BelalSolimanImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Belal Soliman Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = BelalSolimanControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Fixed display range (0-255 for normal images). Without this the viewer
            # auto-stretches every result, which hides the Contrast Stretching effect.
            metadata = {'name': file_path.split('/')[-1],
                        'contrast_limits': (0, max_value_for(image_data.dtype))}
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        max_val = max_value_for(image_data.dtype)
        result = image_data.astype(float)

        if operation == "Contrast Stretching":
            new_min = params.get('new_min', 0.0)
            new_max = params.get('new_max', 255.0)

            def stretch(channel):
                cur_min, cur_max = channel.min(), channel.max()
                if cur_max == cur_min:
                    return channel
                out = (channel - cur_min) * (new_max - new_min) / (cur_max - cur_min) + new_min
                return np.clip(out, new_min, new_max)

            result = apply_to_color_channels(image_data, stretch)

        elif operation == "Image Negative":
            # Dark becomes bright, bright becomes dark: s = L - 1 - r
            result = apply_to_color_channels(image_data, lambda ch: max_val - ch)

        elif operation == "Threshold (Black & White)":
            # Pixels brighter than T become white, the rest black
            t = params.get('threshold', 128.0)
            gray = to_gray(image_data)
            bw = np.where(gray > t, max_val, 0.0)
            if is_color(image_data):
                # Keep the same shape as the original (R, G, B [, A]) so the viewer can show it
                result = image_data.astype(float).copy()
                for c in range(3):
                    result[..., c] = bw
            else:
                result = bw

        elif operation == "Log Transform":
            # s = c * log(1 + r) -> brightens dark areas
            def log_t(channel):
                top = channel.max()
                if top <= 0:
                    return channel
                c = max_val / np.log(1 + top)
                return c * np.log(1 + channel)

            result = apply_to_color_channels(image_data, log_t)

        elif operation == "Histogram Equalization":
            # Spreads pixel values evenly -> better overall contrast
            result = apply_to_color_channels(
                image_data,
                lambda ch: skimage.exposure.equalize_hist(ch) * max_val
            )

        result = np.clip(result, 0, max_val)
        return result.astype(image_data.dtype)
