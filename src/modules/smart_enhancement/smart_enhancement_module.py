"""UI integration for the NumPy-only Smart Enhancement Toolkit."""

from pathlib import Path

import imageio.v3 as iio  # Loading only; every transformation is pure NumPy.
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from modules.i_image_module import IImageModule
from modules.smart_enhancement import algorithms


class BaseParamsWidget(QWidget):
    def _layout(self) -> QVBoxLayout:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        return layout

    def get_params(self) -> dict:
        raise NotImplementedError


class NoParamsWidget(BaseParamsWidget):
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        layout = self._layout()
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)

    def get_params(self) -> dict:
        return {}


class BrightnessParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self._layout()
        layout.addWidget(QLabel("Brightness change (% of intensity range):"))
        self.value = QSpinBox()
        self.value.setRange(-100, 100)
        self.value.setValue(10)
        layout.addWidget(self.value)

    def get_params(self) -> dict:
        return {"percent": self.value.value()}


class ContrastParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self._layout()
        layout.addWidget(QLabel("Black percentile:"))
        self.low = QDoubleSpinBox()
        self.low.setRange(0.0, 20.0)
        self.low.setValue(1.0)
        self.low.setSingleStep(0.5)
        layout.addWidget(self.low)
        layout.addWidget(QLabel("White percentile:"))
        self.high = QDoubleSpinBox()
        self.high.setRange(80.0, 100.0)
        self.high.setValue(99.0)
        self.high.setSingleStep(0.5)
        layout.addWidget(self.high)

    def get_params(self) -> dict:
        return {
            "low_percentile": self.low.value(),
            "high_percentile": self.high.value(),
        }


class GammaParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self._layout()
        layout.addWidget(QLabel("Gamma (< 1 brightens, > 1 darkens):"))
        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.10, 3.00)
        self.gamma.setValue(0.80)
        self.gamma.setSingleStep(0.05)
        layout.addWidget(self.gamma)

    def get_params(self) -> dict:
        return {"gamma": self.gamma.value()}


class MedianParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self._layout()
        layout.addWidget(QLabel("Square neighbourhood size:"))
        self.size = QComboBox()
        self.size.addItems(["3", "5", "7"])
        layout.addWidget(self.size)

    def get_params(self) -> dict:
        return {"size": int(self.size.currentText())}


class SharpenParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = self._layout()
        layout.addWidget(QLabel("Unsharp-mask amount:"))
        self.amount = QDoubleSpinBox()
        self.amount.setRange(0.0, 3.0)
        self.amount.setValue(1.0)
        self.amount.setSingleStep(0.1)
        layout.addWidget(self.amount)

    def get_params(self) -> dict:
        return {"amount": self.amount.value()}


class SmartEnhancementControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets: dict[str, BaseParamsWidget] = {}
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        title = QLabel("<h3>Smart Enhancement Toolkit</h3>")
        title.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Automatic Enhancement": lambda: NoParamsWidget(
                "Automatically denoises when needed, stretches contrast, "
                "corrects tone, and sharpens."
            ),
            "Brightness": BrightnessParamsWidget,
            "Contrast Stretching": ContrastParamsWidget,
            "Gamma Correction": GammaParamsWidget,
            "Histogram Equalization": lambda: NoParamsWidget(
                "Redistributes luminance using its cumulative histogram."
            ),
            "Median Denoising": MedianParamsWidget,
            "Sharpening": SharpenParamsWidget,
        }
        for name, factory in operations.items():
            widget = factory()
            self.param_widgets[name] = widget
            self.params_stack.addWidget(widget)
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        self.apply_button.clicked.connect(self._request_processing)
        self.operation_selector.currentTextChanged.connect(self._show_parameters)

    def _request_processing(self) -> None:
        operation = self.operation_selector.currentText()
        params = self.param_widgets[operation].get_params()
        params["operation"] = operation
        self.process_requested.emit(params)

    def _show_parameters(self, operation: str) -> None:
        self.params_stack.setCurrentWidget(self.param_widgets[operation])


class SmartEnhancementImageModule(IImageModule):
    """Course module exposing seven NumPy image-enhancement operations."""

    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Smart Image Enhancement"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = SmartEnhancementControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict) -> None:
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = iio.imread(file_path)
            algorithms._validate_image(image_data)
            metadata = {
                "name": Path(file_path).name,
                "original_shape": image_data.shape,
                "original_dtype": str(image_data.dtype),
            }
            return True, image_data, metadata, None
        except Exception as error:
            print(f"Smart Enhancement could not load {file_path}: {error}")
            return False, None, {}, None

    def process_image(self, image_data, metadata: dict, params: dict):
        operation = params.get("operation")
        processors = {
            "Automatic Enhancement": algorithms.automatic_enhancement,
            "Brightness": algorithms.adjust_brightness,
            "Contrast Stretching": algorithms.contrast_stretch,
            "Gamma Correction": algorithms.gamma_correction,
            "Histogram Equalization": algorithms.histogram_equalization,
            "Median Denoising": algorithms.median_denoise,
            "Sharpening": algorithms.sharpen,
        }
        if operation not in processors:
            raise ValueError(f"Unknown Smart Enhancement operation: {operation!r}")
        algorithm_params = {key: value for key, value in params.items() if key != "operation"}
        return processors[operation](image_data, **algorithm_params)
