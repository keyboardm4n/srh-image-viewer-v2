from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio # For general image loading (can use Pillow too)
import skimage.filters
import skimage.morphology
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

#my new first filter
class ThermalEffectParamsWidget(BaseParamsWidget):
    """A combined widget for the pseudo-thermal image effect."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 1. Gaussian Blur (Denoising)
        layout.addWidget(QLabel("Smoothing Sigma (Denoise):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.1, 10.0)
        self.sigma_spinbox.setValue(1.5)
        self.sigma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.sigma_spinbox)

        # 2. Power Law (Gamma)
        layout.addWidget(QLabel("Gamma (Shadow Boost < 1.0):"))
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setRange(0.1, 5.0)
        self.gamma_spinbox.setValue(0.7)
        self.gamma_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_spinbox)

        # 3. Sigmoid Contrast (S-Curve)
        layout.addWidget(QLabel("Sigmoid Gain (Contrast Steepness):"))
        self.gain_spinbox = QDoubleSpinBox()
        self.gain_spinbox.setRange(1.0, 25.0)
        self.gain_spinbox.setValue(8.0)
        self.gain_spinbox.setSingleStep(0.5)
        layout.addWidget(self.gain_spinbox)

        layout.addWidget(QLabel("Sigmoid Cutoff (Midpoint 0.0 - 1.0):"))
        self.cutoff_spinbox = QDoubleSpinBox()
        self.cutoff_spinbox.setRange(0.05, 0.95)
        self.cutoff_spinbox.setValue(0.45)
        self.cutoff_spinbox.setSingleStep(0.05)
        layout.addWidget(self.cutoff_spinbox)

        # 4. Laplacian Sharpening Strength
        layout.addWidget(QLabel("Edge Sharpening Strength:"))
        self.sharpen_spinbox = QDoubleSpinBox()
        self.sharpen_spinbox.setRange(0.0, 5.0)
        self.sharpen_spinbox.setValue(1.0)
        self.sharpen_spinbox.setSingleStep(0.2)
        layout.addWidget(self.sharpen_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'sigma': self.sigma_spinbox.value(),
            'gamma': self.gamma_spinbox.value(),
            'gain': self.gain_spinbox.value(),
            'cutoff': self.cutoff_spinbox.value(),
            'sharpen': self.sharpen_spinbox.value(),
        }

class MelancholicFilterParamsWidget(BaseParamsWidget):
    """Parameters for a painterly, desaturated melancholic filter."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 1. Smoothing (Painterly effect)
        layout.addWidget(QLabel("Painterly Smoothing (Sigma):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.5, 8.0)
        self.sigma_spinbox.setValue(2.5)
        self.sigma_spinbox.setSingleStep(0.5)
        layout.addWidget(self.sigma_spinbox)

        # 2. Posterization Levels (Banding)
        layout.addWidget(QLabel("Color Bands (Lower = More Cartoon):"))
        self.levels_spinbox = QDoubleSpinBox()
        self.levels_spinbox.setRange(3.0, 20.0)
        self.levels_spinbox.setValue(8.0)
        self.levels_spinbox.setSingleStep(1.0)
        layout.addWidget(self.levels_spinbox)

        # 3. Dark Outline Strength
        layout.addWidget(QLabel("Outline Ink Strength:"))
        self.edge_spinbox = QDoubleSpinBox()
        self.edge_spinbox.setRange(0.0, 2.0)
        self.edge_spinbox.setValue(0.8)
        self.edge_spinbox.setSingleStep(0.1)
        layout.addWidget(self.edge_spinbox)

        # 4. Desaturation (Mood)
        layout.addWidget(QLabel("Desaturation (0.0 = Color, 1.0 = Gray):"))
        self.desat_spinbox = QDoubleSpinBox()
        self.desat_spinbox.setRange(0.0, 1.0)
        self.desat_spinbox.setValue(0.55)
        self.desat_spinbox.setSingleStep(0.05)
        layout.addWidget(self.desat_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'sigma': self.sigma_spinbox.value(),
            'levels': self.levels_spinbox.value(),
            'edge_strength': self.edge_spinbox.value(),
            'desat': self.desat_spinbox.value(),
        }

# Define a custom control widget
class AmaliaMoisiControlsWidget(QWidget):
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
            "Sobel Edge Detect": NoParamsWidget,
            "Thermal Effect": ThermalEffectParamsWidget,
            "Melancholic Filter": MelancholicFilterParamsWidget,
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

class AmaliaMoisiImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Amalia Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"] # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget =AmaliaMoisiControlsWidget(module_manager, parent)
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

        if operation == "Sobel Edge Detect":
            # Sobel works on 2D (grayscale) images. Convert if necessary.
            if processed_data.ndim == 3 and processed_data.shape[2] in [3, 4]:
                grayscale_img = rgb2gray(processed_data[:,:,:3])
            else:
                grayscale_img = processed_data
            
            processed_data = skimage.filters.sobel(grayscale_img)

        elif operation == "Thermal Effect":
            sigma = params.get('sigma', 1.5)
            gamma = params.get('gamma', 0.7)
            gain = params.get('gain', 8.0)
            cutoff = params.get('cutoff', 0.45)
            sharpen = params.get('sharpen', 1.0)

            # Step 1: Convert to 2D grayscale intensity [0.0, 1.0]
            if processed_data.ndim == 3 and processed_data.shape[2] >= 3:
                gray = rgb2gray(processed_data[:, :, :3])
            else:
                gray = processed_data.astype(float)
                if np.max(gray) > 0:
                    gray = gray / np.max(gray)

            # Step 2: Gaussian Blur
            gray = skimage.filters.gaussian(gray, sigma=sigma, preserve_range=True)

            # Step 3: Contrast Stretching to full [0.0, 1.0] range
            g_min, g_max = np.min(gray), np.max(gray)
            if g_max > g_min:
                gray = (gray - g_min) / (g_max - g_min)

            # Step 4: Power Law (Gamma) Transformation
            gray = np.power(np.clip(gray, 0.0, 1.0), gamma)

            # Step 5: Sigmoid "S-Curve" Contrast
            gray = 1.0 / (1.0 + np.exp(gain * (cutoff - gray)))
            s_min, s_max = np.min(gray), np.max(gray)
            if s_max > s_min:
                gray = (gray - s_min) / (s_max - s_min)

            # Step 6: Laplacian Sharpening
            if sharpen > 0:
                laplacian_kernel = np.array([
                    [0.0, -sharpen, 0.0],
                    [-sharpen, 1.0 + 4.0 * sharpen, -sharpen],
                    [0.0, -sharpen, 0.0]
                ])
                gray = convolve(gray, laplacian_kernel, mode='reflect')
                gray = np.clip(gray, 0.0, 1.0)

            # Step 7: Map grayscale intensity to Thermal False-Color (Pure NumPy)
            r = np.clip(1.5 - np.abs(4.0 * gray - 3.0), 0.0, 1.0)
            g = np.clip(1.5 - np.abs(4.0 * gray - 2.0), 0.0, 1.0)
            b = np.clip(1.5 - np.abs(4.0 * gray - 1.0), 0.0, 1.0)
            thermal_rgb = np.stack([r, g, b], axis=-1)

            # Step 8: Scale back to original image dtype range (e.g., 255 for uint8)
            max_dtype_val = 255.0 if np.issubdtype(image_data.dtype, np.integer) else 1.0
            processed_data = thermal_rgb * max_dtype_val

        
        elif operation == "Melancholic Filter":
            sigma = params.get('sigma', 2.5)
            levels = max(2.0, params.get('levels', 8.0))
            edge_strength = params.get('edge_strength', 0.8)
            desat = params.get('desat', 0.55)

            # Normalize input to [0.0, 1.0] float
            is_int = np.issubdtype(image_data.dtype, np.integer)
            scale = 255.0 if is_int else 1.0
            img = processed_data.astype(float) / scale

            # Ensure 3 RGB channels for color grading
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=-1)
            elif img.ndim == 3 and img.shape[2] >= 3:
                img = img[:, :, :3]

            # Step 1: Painterly Smoothing (Gaussian blur per channel)
            smooth = skimage.filters.gaussian(img, sigma=sigma, channel_axis=-1)

            # Step 2: Posterization (Quantize into discrete tonal bands)
            posterized = np.floor(smooth * levels) / levels
            # Blend slightly with smooth image so transitions aren't overly harsh
            base = 0.65 * posterized + 0.35 * smooth

            # Step 3: Melancholic Color Grading (Desaturate + Cool Slate Tint + Faded Blacks)
            gray = rgb2gray(base)
            gray_3d = np.stack([gray, gray, gray], axis=-1)
            muted = (1.0 - desat) * base + desat * gray_3d

            # Subtle cool blue-gray shift and lifted shadows (faded look)
            muted[:, :, 0] *= 0.94  # Slightly reduce Red
            muted[:, :, 2] = np.clip(muted[:, :, 2] * 1.05 + 0.03, 0.0, 1.0)  # Cool Blue lift
            muted = muted * 0.88 + 0.08  # Lift blacks & soften bright whites

            # Step 4: Dark Ink Outlines using Sobel Edge Detection on original luminance
            orig_gray = rgb2gray(img)
            edges = skimage.filters.sobel(orig_gray)
            # Normalize edges and threshold minor noise
            if np.max(edges) > 0:
                edges = edges / np.max(edges)
            edges = np.clip((edges - 0.08) * 3.0, 0.0, 1.0)
            edge_mask = 1.0 - (edges * edge_strength)
            edge_mask = np.clip(edge_mask, 0.15, 1.0)[:, :, np.newaxis]

            # Combine muted painterly base with dark outlines
            result = np.clip(muted * edge_mask, 0.0, 1.0)
            processed_data = result * scale

        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data