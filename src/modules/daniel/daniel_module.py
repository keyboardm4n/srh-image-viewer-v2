from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox
from PySide6.QtCore import Signal
import numpy as np
import imageio  # For general image loading

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


# --- Parameter Widgets for Different Operations ---
class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class NoParamsWidget(BaseParamsWidget):
    def get_params(self) -> dict:
        return {}


class GammaParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Gamma Value:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.1, 5.0)
        self.gamma_spinbox.setSingleStep(0.1)
        self.gamma_spinbox.setValue(1.0)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"gamma": self.gamma_spinbox.value()}


class ThresholdParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Threshold Value (0-255):"))
        self.threshold_spinbox = QDoubleSpinBox()
        self.threshold_spinbox.setRange(0, 255)
        self.threshold_spinbox.setDecimals(0)
        self.threshold_spinbox.setValue(128)
        layout.addWidget(self.threshold_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"threshold": self.threshold_spinbox.value()}


class ContrastStretchingParamsWidget(BaseParamsWidget):
    """A widget for Contrast Stretching parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Input for the new minimum value
        layout.addWidget(QLabel("New Minimum Intensity (0-255):"))
        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setMinimum(0.0)
        self.min_spinbox.setMaximum(255.0)
        self.min_spinbox.setValue(0.0)
        layout.addWidget(self.min_spinbox)

        # Input for the new maximum value
        layout.addWidget(QLabel("New Maximum Intensity (0-255):"))
        self.max_spinbox = QDoubleSpinBox()
        self.max_spinbox.setMinimum(0.0)
        self.max_spinbox.setMaximum(255.0)
        self.max_spinbox.setValue(255.0)
        layout.addWidget(self.max_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'new_min': self.min_spinbox.value(),
            'new_max': self.max_spinbox.value()
        }


# --- Custom control widget ---
class DanielControlsWidget(QWidget):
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

        # Define operations and their corresponding parameter widgets
        operations = {
            "Contrast Stretching": ContrastStretchingParamsWidget,
            "Image Negative": NoParamsWidget,
            "Gamma Correction": GammaParamsWidget,
            "Histogram Equalization": NoParamsWidget,
            "Binary Thresholding": ThresholdParamsWidget,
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


class DanielImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Daniel Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = DanielControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # The control widget has a valid reference to the module manager
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]:  # RGB or RGBA
                pass
            elif image_data.ndim == 2:  # Grayscale
                pass
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()
        operation = params.get('operation')
        alpha = None
        if processed_data.ndim == 3 and processed_data.shape[-1] == 4:
            alpha = processed_data[..., 3].copy()
            processed_data = processed_data[..., :3].copy()


        if np.issubdtype(image_data.dtype, np.unsignedinteger):
            max_intensity = float(np.iinfo(image_data.dtype).max)
        else:
            max_intensity = 255.0

        if operation == "Contrast Stretching":
            # Ensure we are working with a floating point image for calculations
            img_float = processed_data.astype(float)

            # Get parameters from the UI
            new_min = params.get('new_min', 0.0)
            new_max = params.get('new_max', 255.0)
            new_min = new_min * max_intensity / 255.0
            new_max = new_max * max_intensity / 255.0

            if new_min > new_max:
                new_min, new_max = new_max, new_min

            # Get current image intensity range
            current_min = np.min(img_float)
            current_max = np.max(img_float)

            # Avoid division by zero if the image is flat
            if current_max == current_min:
                return image_data.copy()  # Return original image

            # Apply the linear stretching formula
            processed_data = (img_float - current_min) * \
                              ((new_max - new_min) / (current_max - current_min)) + new_min

            # Clip values to be safe, though the formula should handle it
            processed_data = np.clip(processed_data, new_min, new_max)

        elif operation == "Image Negative":
            processed_data = max_intensity - processed_data

        elif operation == "Gamma Correction":
            gamma = params.get("gamma", 1.0)
            img_float = processed_data.astype(float) / max_intensity
            processed_data = max_intensity * np.power(img_float, gamma)
            processed_data = np.clip(processed_data, 0, max_intensity)      
               

        elif operation == "Histogram Equalization":
            from skimage import exposure
            processed_data = exposure.equalize_hist(processed_data)
            processed_data = processed_data * max_intensity
        elif operation == "Binary Thresholding":
            threshold = params.get("threshold", 128) * max_intensity / 255.0

            if processed_data.ndim == 3 and processed_data.shape[-1] in (3, 4):
                gray = np.mean(processed_data[..., :3], axis=-1)
                binary = np.where(gray >= threshold, max_intensity, 0)
                processed_data = np.repeat(binary[..., np.newaxis], 3, axis=-1)
            else:
                processed_data = np.where(processed_data >= threshold, max_intensity, 0)

        if alpha is not None:
            processed_data = np.dstack((processed_data, alpha))

        # Ensure output data type is consistent
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data