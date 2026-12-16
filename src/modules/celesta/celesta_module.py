from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QComboBox, QDoubleSpinBox
)
from PySide6.QtCore import Signal
import numpy as np
import imageio
from scipy.ndimage import gaussian_filter
from skimage import exposure
from modules.i_image_module import IImageModule
class CelestaControlsWidget(QWidget):
    process_requested = Signal(dict)
    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Celesta Image Processing</h3>"))
        # Operation selection
        layout.addWidget(QLabel("Select Operation:"))
        self.operation_selector = QComboBox()
        self.operation_selector.addItems([
            "Contrast Stretching",
            "Gamma Correction",
            "Histogram Equalization",
            "Image Sharpening"
        ])
        layout.addWidget(self.operation_selector)
        # Minimum intensity
        layout.addWidget(QLabel("New Minimum Intensity:"))
        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setRange(0, 255)
        self.min_spinbox.setValue(0)
        layout.addWidget(self.min_spinbox)
        # Maximum intensity
        layout.addWidget(QLabel("New Maximum Intensity:"))
        self.max_spinbox = QDoubleSpinBox()
        self.max_spinbox.setRange(0, 255)
        self.max_spinbox.setValue(255)
        layout.addWidget(self.max_spinbox)
        # Gamma value
        layout.addWidget(QLabel("Gamma Value:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.1, 5.0)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_spinbox)
        # Apply button
        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        self.apply_button.clicked.connect(self._on_apply_clicked)
    def _on_apply_clicked(self):
        params = {
            "operation": self.operation_selector.currentText(),
            "new_min": self.min_spinbox.value(),
            "new_max": self.max_spinbox.value(),
            "gamma": self.gamma_spinbox.value()
        }
        self.process_requested.emit(params)
class CelestaImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None
    def get_name(self):
        return "Celesta Module"
    def get_supported_formats(self):
        return ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    def create_control_widget(self, parent=None, module_manager=None):
        if self._controls_widget is None:
            self._controls_widget = CelestaControlsWidget(
                module_manager, parent
            )
            self._controls_widget.process_requested.connect(
                self._handle_processing_request
            )
        return self._controls_widget
    def _handle_processing_request(self, params):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(
                params
            )
    def load_image(self, file_path):
        try:
            image_data = imageio.imread(file_path)
            metadata = {
                "name": file_path.split("/")[-1]
            }
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image: {e}")
            return False, None, {}, None
    def process_image(self, image_data, metadata, params):
        image = image_data.astype(np.float32)
        operation = params.get("operation")
        # Contrast Stretching
        if operation == "Contrast Stretching":
            new_min = params.get("new_min", 0)
            new_max = params.get("new_max", 255)
            current_min = np.min(image)
            current_max = np.max(image)
            if current_max == current_min:
                return image_data.copy()
            result = (
                (image - current_min)
                / (current_max - current_min)
            ) * (new_max - new_min) + new_min
            result = np.clip(result, new_min, new_max)
        # Gamma Correction
        elif operation == "Gamma Correction":
            normalized = np.clip(image / 255.0, 0, 1)
            gamma = params.get("gamma", 1.0)
            result = np.power(normalized, gamma) * 255
        # Histogram Equalization
        elif operation == "Histogram Equalization":
            if image.ndim == 2:
                result = exposure.equalize_hist(image) * 255
            elif image.ndim == 3:
                result = np.stack([
                    exposure.equalize_hist(image[:, :, channel]) * 255
                    for channel in range(min(image.shape[2], 3))
                ], axis=2)
                if image.shape[2] == 4:
                    result = np.concatenate(
                        [result, image[:, :, 3:4]], axis=2
                    )
            else:
                raise ValueError("Unsupported image dimensions")
        # Image Sharpening
        elif operation == "Image Sharpening":
            if image.ndim == 2:
                blurred = gaussian_filter(image, sigma=1)
            elif image.ndim == 3:
                blurred = np.stack([
                    gaussian_filter(image[:, :, channel], sigma=1)
                    for channel in range(image.shape[2])
                ], axis=2)
            else:
                raise ValueError("Unsupported image dimensions")
            result = image + (image - blurred)
        else:
            result = image
        result = np.clip(result, 0, 255)
        return result.astype(np.uint8)