from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio # For general image loading (can use Pillow too)
import skimage.filters
import skimage.morphology
import skimage.restoration
from skimage.color import rgb2gray
from scipy.ndimage import convolve

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore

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

class UnsharpMaskParamsWidget(BaseParamsWidget):
    """A widget for Unsharp Mask parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Radius (blur sigma):"))
        self.radius_spinbox = QDoubleSpinBox()
        self.radius_spinbox.setMinimum(0.1)
        self.radius_spinbox.setMaximum(25.0)
        self.radius_spinbox.setValue(2.0)
        self.radius_spinbox.setSingleStep(0.5)
        layout.addWidget(self.radius_spinbox)

        layout.addWidget(QLabel("Amount (strength):"))
        self.amount_spinbox = QDoubleSpinBox()
        self.amount_spinbox.setMinimum(0.0)
        self.amount_spinbox.setMaximum(10.0)
        self.amount_spinbox.setValue(1.5)
        self.amount_spinbox.setSingleStep(0.1)
        layout.addWidget(self.amount_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'radius': self.radius_spinbox.value(),
            'amount': self.amount_spinbox.value()
        }

class TotalVariationParamsWidget(BaseParamsWidget):
    """A widget for Total Variation denoising parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Weight (higher = smoother):"))
        self.weight_spinbox = QDoubleSpinBox()
        self.weight_spinbox.setMinimum(0.01)
        self.weight_spinbox.setMaximum(2.0)
        self.weight_spinbox.setDecimals(2)
        self.weight_spinbox.setSingleStep(0.05)
        self.weight_spinbox.setValue(0.1)
        layout.addWidget(self.weight_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {'weight': self.weight_spinbox.value()}

# Define a custom control widget
class chearomeControlsWidget(QWidget):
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
            "Gaussian Blur": GaussianParamsWidget,
            "Sobel Edge Detect": NoParamsWidget,
            "Power Law (Gamma)": PowerLawParamsWidget,
            "Convolution": ConvolutionParamsWidget,
            "Contrast Stretching": ContrastStretchingParamsWidget,
            "Unsharp Mask": UnsharpMaskParamsWidget,
            "Log Transform": NoParamsWidget,
            "Total Variation Denoise": TotalVariationParamsWidget,
            "Negative": NoParamsWidget,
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
        params['operation'] = operation_name # Add operation name to params
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

class chearomeImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "chearome Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif","tif", "tiff"] # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = chearomeControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # Here, the module needs a way to trigger processing in the main app
        # The control widget now has a valid reference to the module manager
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Ensure 2D images are correctly shaped (e.g., handle grayscale vs RGB)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]: # RGB or RGBA
                # napari handles this well, but for processing, sometimes a single channel is needed
                pass
            elif image_data.ndim == 2: # Grayscale
                image_data = image_data[np.newaxis, :] # Add a channel dimension for consistency if desired
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            # Add more metadata: original_shape, file_size, etc.
            return True, image_data, metadata, None # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()
        operation = params.get('operation')

        if operation == "Gaussian Blur":
            sigma = params.get('sigma', 1.0)
            # skimage.filters.gaussian expects float data
            processed_data = skimage.filters.gaussian(processed_data.astype(float), sigma=sigma, preserve_range=True)
        elif operation == "Median Filter":
            filter_size = params.get('filter_size', 3)
            if filter_size <= 1: return processed_data # No change
            # skimage.filters.median
            if processed_data.ndim == 3 and processed_data.shape[2] in [3, 4]: # RGB/RGBA
                # Apply to each channel
                channels = []
                for i in range(processed_data.shape[2]):
                    channels.append(skimage.filters.median(processed_data[:,:,i], footprint=skimage.morphology.disk(int(filter_size/2))))
                processed_data = np.stack(channels, axis=-1)
            else:
                processed_data = skimage.filters.median(processed_data, footprint=skimage.morphology.disk(int(filter_size/2)))
        elif operation == "Sobel Edge Detect":
            # Sobel works on 2D (grayscale) images. Convert if necessary.
            if processed_data.ndim == 3 and processed_data.shape[2] in [3, 4]:
                grayscale_img = rgb2gray(processed_data[:,:,:3])
            else:
                grayscale_img = processed_data
            
            processed_data = skimage.filters.sobel(grayscale_img)
        elif operation == "Power Law (Gamma)":
            gamma = params.get('gamma', 1.0)
            # Normalize to [0, 1]
            input_float = processed_data.astype(float)
            max_val = np.max(input_float)
            if max_val > 0:
                normalized = input_float / max_val
                # Apply gamma correction
                gamma_corrected = np.power(normalized, gamma)
                # Scale back to original range
                processed_data = gamma_corrected * max_val
        elif operation == "Convolution":
            kernel = params.get('kernel')
            if kernel is not None:
                # Convolve works best on float images
                input_float = processed_data.astype(float)
                if input_float.ndim == 3 and input_float.shape[2] in [3, 4]: # RGB/RGBA
                    channels = []
                    for i in range(input_float.shape[2]):
                        channels.append(convolve(input_float[:,:,i], kernel, mode='reflect'))
                    processed_data = np.stack(channels, axis=-1)
                else:
                    processed_data = convolve(input_float, kernel, mode='reflect')

        elif operation == "Contrast Stretching":
            # Ensure we are working with a floating point image for calculations
            img_float = processed_data.astype(float)

            # Get parameters from the UI
            new_min = params.get('new_min', 0.0)
            new_max = params.get('new_max', 255.0)

            # Get current image intensity range
            current_min = np.min(img_float)
            current_max = np.max(img_float)

            # Avoid division by zero if the image is flat
            if current_max == current_min:
                return processed_data # Return original image

            # Apply the linear stretching formula
            processed_data = (img_float - current_min) * \
                             ((new_max - new_min) / (current_max - current_min)) + new_min

            # Clip values to be safe, though the formula should handle it
            processed_data = np.clip(processed_data, new_min, new_max)

        elif operation == "Unsharp Mask":
            # sharpened = original + amount * (original - blurred)
            radius = params.get('radius', 2.0)
            amount = params.get('amount', 1.5)
            img_float = processed_data.astype(float)

            def sharpen(channel):
                return skimage.filters.unsharp_mask(
                    channel, radius=radius, amount=amount, preserve_range=True)

            if img_float.ndim == 3 and img_float.shape[2] in [3, 4]:  # RGB/RGBA
                # Sharpen colour channels only; leave alpha untouched
                n_color = 3
                channels = [sharpen(img_float[:, :, i]) for i in range(n_color)]
                if img_float.shape[2] == 4:
                    channels.append(img_float[:, :, 3])
                processed_data = np.stack(channels, axis=-1)
            else:
                processed_data = sharpen(img_float)

            # Sharpening overshoots the original range, so clip to it
            processed_data = np.clip(processed_data, image_data.min(), image_data.max())

        elif operation == "Log Transform":
            # s = c * log(1 + r), with c chosen so the max value maps to itself
            img_float = processed_data.astype(float)
            min_val = img_float.min()
            if min_val < 0:
                img_float = img_float - min_val  # log needs non-negative input
            max_val = img_float.max()
            if max_val > 0:
                c = max_val / np.log1p(max_val)
                processed_data = c * np.log1p(img_float)

        elif operation == "Total Variation Denoise":
            # Minimises the total variation (sum of gradient magnitudes), which
            # flattens noise in smooth regions while keeping strong edges.
            weight = params.get('weight', 0.1)
            img_float = processed_data.astype(float)

            # The weight is defined for data in [0, 1], so normalise first
            if np.issubdtype(image_data.dtype, np.integer):
                scale = float(np.iinfo(image_data.dtype).max)
            else:
                scale = float(np.max(np.abs(img_float))) or 1.0
            img_unit = img_float / scale

            def tv(arr):
                return skimage.restoration.denoise_tv_chambolle(arr, weight=weight)

            if img_unit.ndim == 3 and img_unit.shape[2] in [3, 4]:  # RGB/RGBA
                # Denoise the colour channels together; leave alpha untouched
                tv_color = skimage.restoration.denoise_tv_chambolle(
                    img_unit[:, :, :3], weight=weight, channel_axis=-1)
                if img_unit.shape[2] == 4:
                    tv_color = np.concatenate([tv_color, img_unit[:, :, 3:]], axis=-1)
                processed_data = tv_color * scale
            else:
                processed_data = tv(img_unit) * scale

        elif operation == "Negative":
            # s = L_max - r : dark becomes bright and bright becomes dark
            if np.issubdtype(image_data.dtype, np.integer):
                max_level = float(np.iinfo(image_data.dtype).max)  # e.g. 255 for uint8
            else:
                # Float images are usually in [0, 1]; otherwise use the image's own max
                max_level = 1.0 if image_data.max() <= 1.0 else float(image_data.max())

            img_float = processed_data.astype(float)
            if img_float.ndim == 3 and img_float.shape[2] == 4:  # RGBA
                # Invert colour only, keep transparency as it was
                inverted = max_level - img_float[:, :, :3]
                processed_data = np.concatenate([inverted, img_float[:, :, 3:]], axis=-1)
            else:
                processed_data = max_level - img_float

        # ... (keep the rest of the function)

        # Clip before casting so out-of-range floats don't wrap around in integer types
        if np.issubdtype(image_data.dtype, np.integer):
            info = np.iinfo(image_data.dtype)
            processed_data = np.clip(processed_data, info.min, info.max)

        # Ensure output data type is consistent
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data


        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data