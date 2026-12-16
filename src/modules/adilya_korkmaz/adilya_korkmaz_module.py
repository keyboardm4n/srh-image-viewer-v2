from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QSpinBox
from PySide6.QtCore import Signal
import numpy as np
import imageio
from scipy.ndimage import convolve, uniform_filter

from modules.i_image_module import IImageModule


# --- Parameter Widgets for Different Operations ---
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


class BoxBlurParamsWidget(BaseParamsWidget):
    """A widget for the box blur kernel size."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Kernel Size (odd number):"))
        self.size_spinbox = QSpinBox()
        self.size_spinbox.setMinimum(3)
        self.size_spinbox.setMaximum(51)
        self.size_spinbox.setSingleStep(2)
        self.size_spinbox.setValue(5)
        layout.addWidget(self.size_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'kernel_size': self.size_spinbox.value()}


class ContrastStretchingParamsWidget(BaseParamsWidget):
    """A widget for Contrast Stretching parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("New Minimum Intensity (0-255):"))
        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setMinimum(0.0)
        self.min_spinbox.setMaximum(255.0)
        self.min_spinbox.setValue(0.0)
        layout.addWidget(self.min_spinbox)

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


# --- Image Processing Functions ---
# Each function receives a float image and returns a float image.

def is_color(img: np.ndarray) -> bool:
    """True for RGB (3 channels) or RGBA (4 channels) images."""
    return img.ndim == 3 and img.shape[2] in [3, 4]


def filter_each_channel(img: np.ndarray, filter_2d) -> np.ndarray:
    """Apply a 2D filter to every color channel, or directly to a grayscale image."""
    if is_color(img):
        channels = [filter_2d(img[:, :, i]) for i in range(img.shape[2])]
        return np.stack(channels, axis=-1)
    if img.ndim == 3:
        # load_image stores grayscale images with shape (1, height, width)
        return np.stack([filter_2d(plane) for plane in img], axis=0)
    return filter_2d(img)


def image_negative(img: np.ndarray, max_value: float) -> np.ndarray:
    """s = (L - 1) - r"""
    return max_value - img


def box_blur(img: np.ndarray, kernel_size: int) -> np.ndarray:
    """Replace each pixel with the average of its neighbourhood."""
    if kernel_size % 2 == 0:
        kernel_size += 1  # Kernels need a central pixel, so the size must be odd
    return filter_each_channel(img, lambda ch: uniform_filter(ch, size=kernel_size, mode='reflect'))


def log_transform(img: np.ndarray, max_value: float) -> np.ndarray:
    """s = c * log(1 + r), with c chosen so the brightest pixel maps to max_value."""
    current_max = np.max(img)
    if current_max <= 0:
        return img  # Completely black image, nothing to brighten
    c = max_value / np.log(1 + current_max)
    return c * np.log(1 + img)


def contrast_stretching(img: np.ndarray, new_min: float, new_max: float) -> np.ndarray:
    """Linearly map the image's intensity range to [new_min, new_max]."""
    if new_min > new_max:
        new_min, new_max = new_max, new_min
    current_min = np.min(img)
    current_max = np.max(img)
    if current_max == current_min:
        return img  # Flat image: avoid division by zero
    return (img - current_min) * ((new_max - new_min) / (current_max - current_min)) + new_min


def laplacian_sharpen(img: np.ndarray) -> np.ndarray:
    """Subtract the Laplacian from the image, using one combined kernel."""
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return filter_each_channel(img, lambda ch: convolve(ch, kernel, mode='reflect'))


# --- Control Panel ---
class AdilyaKorkmazControlsWidget(QWidget):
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
            "Image Negative": NoParamsWidget,
            "Box Blur": BoxBlurParamsWidget,
            "Log Transform": NoParamsWidget,
            "Contrast Stretching": ContrastStretchingParamsWidget,
            "Laplacian Sharpening": NoParamsWidget,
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


# --- Main Module ---
class AdilyaKorkmazImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "AdilyaKorkmaz Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]  # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = AdilyaKorkmazControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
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

            metadata = {'name': file_path.split('/')[-1]}
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')

        # Highest possible intensity: 255 for normal 8-bit images
        is_integer = np.issubdtype(image_data.dtype, np.integer)
        max_value = float(np.iinfo(image_data.dtype).max) if is_integer else float(np.max(image_data))

        # Process only the colors of RGBA images, so transparency stays unchanged
        has_alpha = image_data.ndim == 3 and image_data.shape[2] == 4
        colors = image_data[:, :, :3] if has_alpha else image_data

        # Work in floating point so values can go outside 0-255 during calculations
        img = colors.astype(float)

        if operation == "Image Negative":
            result = image_negative(img, max_value)
        elif operation == "Box Blur":
            result = box_blur(img, params.get('kernel_size', 5))
        elif operation == "Log Transform":
            result = log_transform(img, max_value)
        elif operation == "Contrast Stretching":
            result = contrast_stretching(img, params.get('new_min', 0.0), params.get('new_max', 255.0))
        elif operation == "Laplacian Sharpening":
            result = laplacian_sharpen(img)
        else:
            return image_data.copy()

        # Clip and round before converting back, otherwise values like 260 would wrap around to 4
        if is_integer:
            result = np.round(np.clip(result, 0, max_value))
        result = result.astype(image_data.dtype)

        if has_alpha:
            result = np.dstack([result, image_data[:, :, 3]])
        return result
