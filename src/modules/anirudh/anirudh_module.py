from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio  # Used ONLY for loading images (allowed). All processing below is pure NumPy.

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


# =============================================================================
# Helper functions (pure NumPy)
# =============================================================================

def _value_range(dtype):
    """Return (min, max) of the valid intensity range for a dtype."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return None, None  # float images: no fixed range


def _finalize(result: np.ndarray, dtype) -> np.ndarray:
    """Round, clip to the dtype's valid range and cast back.
    Clipping first prevents wrap-around (e.g. 256 -> 0, -1 -> 255 for uint8)."""
    lo, hi = _value_range(dtype)
    if lo is not None:
        result = np.clip(np.round(result), lo, hi)
    return result.astype(dtype)


def _apply_per_channel(image: np.ndarray, func) -> np.ndarray:
    """Apply a 2D function to every colour channel of an image.

    Handles the layouts the loader can produce:
      - (H, W)          grayscale
      - (1, H, W)       grayscale with a leading channel axis (from load_image)
      - (H, W, 3 or 4)  RGB / RGBA  (alpha channel is left untouched)
    Returns a float array with the same shape as the input.
    """
    img = image.astype(np.float64)
    if img.ndim == 2:
        return func(img)
    if img.ndim == 3 and img.shape[0] == 1:
        return func(img[0])[np.newaxis, ...]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        out = img.copy()
        for c in range(3):  # R, G, B only; keep alpha as is
            out[..., c] = func(img[..., c])
        return out
    # Fallback: treat the last axis as channels
    return np.stack([func(img[..., c]) for c in range(img.shape[-1])], axis=-1)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert any supported layout to a 2D float grayscale image (ITU-R BT.601 luma)."""
    img = image.astype(np.float64)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[0] == 1:
        return img[0]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return img.mean(axis=-1)


def _gray_to_layout(gray: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Put a 2D result back into the same layout/shape as the original image."""
    if like.ndim == 2:
        return gray
    if like.ndim == 3 and like.shape[0] == 1:
        return gray[np.newaxis, ...]
    if like.ndim == 3 and like.shape[2] in (3, 4):
        out = np.repeat(gray[..., np.newaxis], like.shape[2], axis=2)
        if like.shape[2] == 4:
            out[..., 3] = like[..., 3]  # keep the original alpha
        return out
    return gray


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution of a single-channel image with any odd-sized kernel.

    g(x, y) = sum_s sum_t w(s, t) * f(x - s, y - t)
    The kernel is flipped by 180 degrees (true convolution), borders are
    handled by mirror (reflect) padding. Vectorised: one shifted-slice
    multiply-add per kernel element, no per-pixel Python loops.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")
    flipped = kernel[::-1, ::-1]
    H, W = image.shape
    out = np.zeros((H, W), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            w = flipped[i, j]
            if w != 0.0:
                out += w * padded[i:i + H, j:j + W]
    return out


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Normalised 1D Gaussian kernel, radius = ceil(3*sigma) (covers ~99.7% of the weight)."""
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur: 1D blur along rows, then along columns.
    Cost per pixel is O(2k) instead of O(k^2) for a k x k kernel."""
    k = gaussian_kernel_1d(sigma)
    tmp = convolve2d(image, k[np.newaxis, :])   # horizontal pass
    return convolve2d(tmp, k[:, np.newaxis])    # vertical pass


SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Gradient magnitude M = sqrt(Gx^2 + Gy^2) using the Sobel operators."""
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    return np.sqrt(gx ** 2 + gy ** 2)


# =============================================================================
# Parameter widgets for the different operations
# =============================================================================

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


class GaussianParamsWidget(BaseParamsWidget):
    """A widget for Gaussian blur parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Sigma (Standard Deviation):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setMinimum(0.1)
        self.sigma_spinbox.setMaximum(25.0)
        self.sigma_spinbox.setValue(1.0)
        self.sigma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.sigma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'sigma': self.sigma_spinbox.value()}


class PowerLawParamsWidget(BaseParamsWidget):
    """A widget for Power Law (Gamma) Transformation."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Gamma:"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setMinimum(0.01)
        self.gamma_spinbox.setMaximum(5.0)
        self.gamma_spinbox.setValue(1.0)
        self.gamma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'gamma': self.gamma_spinbox.value()}


class ConvolutionParamsWidget(BaseParamsWidget):
    """A widget for defining a 3x3 convolution kernel."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("3x3 Kernel:"))

        grid_layout = QGridLayout()
        self.kernel_inputs = []
        for r in range(3):
            row_inputs = []
            for c in range(3):
                spinbox = QDoubleSpinBox()
                spinbox.setMinimum(-100.0)
                spinbox.setMaximum(100.0)
                spinbox.setValue(0.0)
                # Set center to 1.0 for an identity-like default
                if r == 1 and c == 1:
                    spinbox.setValue(1.0)
                grid_layout.addWidget(spinbox, r, c)
                row_inputs.append(spinbox)
            self.kernel_inputs.append(row_inputs)
        layout.addLayout(grid_layout)

    def get_params(self) -> dict:
        kernel = np.array([[spinbox.value() for spinbox in row] for row in self.kernel_inputs])
        return {'kernel': kernel}


# =============================================================================
# Control panel
# =============================================================================

class AnirudhControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Anirudh's Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "Gaussian Blur": GaussianParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Power Law (Gamma)": PowerLawParamsWidget,
            "Convolution": ConvolutionParamsWidget,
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


# =============================================================================
# The module
# =============================================================================

class AnirudhImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Anirudh Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]  # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = AnirudhControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # The control widget holds a reference to the module manager,
        # which applies the processing to the currently displayed image.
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
        dtype = image_data.dtype

        if operation == "Gaussian Blur":
            sigma = params.get('sigma', 1.0)
            result = _apply_per_channel(image_data, lambda ch: gaussian_blur(ch, sigma))

        elif operation == "Sobel Edge Detect":
            gray = _to_gray(image_data)
            magnitude = sobel_magnitude(gray)
            # Rescale magnitude to the full intensity range for display
            hi = _value_range(dtype)[1] or 1.0
            peak = magnitude.max()
            if peak > 0:
                magnitude = magnitude / peak * hi
            result = _gray_to_layout(magnitude, image_data)

        elif operation == "Power Law (Gamma)":
            # s = (L-1) * (r / (L-1)) ** gamma
            gamma = params.get('gamma', 1.0)
            hi = _value_range(dtype)[1] or float(np.max(image_data)) or 1.0
            result = _apply_per_channel(image_data, lambda ch: hi * np.power(ch / hi, gamma))

        elif operation == "Convolution":
            kernel = params.get('kernel')
            if kernel is None:
                return image_data.copy()
            result = _apply_per_channel(image_data, lambda ch: convolve2d(ch, kernel))

        else:
            return image_data.copy()  # Unknown operation: return unchanged

        # Ensure output has the same dtype (and a valid range) as the input
        return _finalize(result, dtype)