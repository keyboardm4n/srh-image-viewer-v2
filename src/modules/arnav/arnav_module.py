# - By Arnav Varrier, 100001657
# - Custom filters added: Solarisation, Aged Paper, Pixel Art, VHS Glitch, Radial Swirl, Voronoi Stained Glass, Droste Spiral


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

class BaseParamsWidget(QWidget):
    """Builds labelled spin boxes and reports their values as a dict."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.box = QVBoxLayout(self)
        self.controls = {}

    def add(self, key, label, low, high, value, step=1):
        spin = QDoubleSpinBox()
        whole = isinstance(value, int)
        spin.setDecimals(0 if whole else 2)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(value)
        self.box.addWidget(QLabel(label))
        self.box.addWidget(spin)
        self.controls[key] = (spin, int if whole else float)

    def get_params(self) -> dict:
        return {key: cast(spin.value()) for key, (spin, cast) in self.controls.items()}

class BaseParamsWidget(QWidget):
    """Builds labelled spin boxes and reports their values as a dict."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.box = QVBoxLayout(self)
        self.controls = {}

    def add(self, key, label, low, high, value, step=1):
        spin = QDoubleSpinBox()
        whole = isinstance(value, int)
        spin.setDecimals(0 if whole else 2)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(value)
        self.box.addWidget(QLabel(label))
        self.box.addWidget(spin)
        self.controls[key] = (spin, int if whole else float)

    def get_params(self) -> dict:
        return {key: cast(spin.value()) for key, (spin, cast) in self.controls.items()}


# --- MY CUSTOM FILTER WIDGETS ---
class SolarisationParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('threshold', "Threshold:", 0.05, 0.95, 0.5, 0.05)
        self.box.addStretch()

class AgedPaperParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('intensity', "Intensity:", 0.1, 5.0, 1.0, 0.1)
        self.box.addStretch()

class PixelArtParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('block', "Block size (pixels):", 2, 64, 8)
        self.add('levels', "Colour levels:", 2, 32, 8)
        self.box.addStretch()

class VHSGlitchParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('amount', "Distortion amount:", 1, 100, 30)
        self.add('band', "Band height (pixels):", 2, 50, 10)
        self.box.addStretch()
        
class RadialSwirlParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('strength', "Swirl strength (degrees):", -720.0, 720.0, 180.0, 15.0)
        self.add('radius', "Falloff size (% of longer side):", 1.0, 100.0, 25.0, 5.0)
        self.add('center_x', "Centre X (%):", 0.0, 100.0, 50.0)
        self.add('center_y', "Centre Y (%):", 0.0, 100.0, 50.0)
        self.box.addStretch()

class VoronoiParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('cell', "Cell size (pixels):", 5, 100, 20)
        self.add('lead', "Lead line width (pixels):", 0.0, 8.0, 1.5, 0.5)
        self.box.addStretch()

class DrosteParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.add('zoom', "Zoom between copies:", 1.5, 20.0, 4.0, 0.5)
        self.add('arms', "Spiral arms (0 = rings):", -3, 3, 1)
        self.box.addStretch()



# Define a custom control widget
class ArnavControlsWidget(QWidget):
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
            "Solarisation": SolarisationParamsWidget,
            "Aged Paper": AgedPaperParamsWidget,
            "Pixel Art": PixelArtParamsWidget,
            "VHS Glitch": VHSGlitchParamsWidget,
            "Radial Swirl": RadialSwirlParamsWidget,
            "Voronoi Stained Glass": VoronoiParamsWidget,
            "Droste Spiral": DrosteParamsWidget,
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

class ArnavImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Arnav Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"] # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = ArnavControlsWidget(module_manager, parent)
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

        # ---------- Shared setup: every filter gets floats in 0..1, shape (H, W, C) ----------
        source = image_data
        # load_image() stores grayscale as (1, H, W); undo that here
        if source.ndim == 3 and source.shape[0] == 1 and source.shape[2] not in (2, 3, 4):
            source = source[0]

        scale = np.iinfo(source.dtype).max if np.issubdtype(source.dtype, np.integer) else 1.0
        img = np.clip(source.astype(np.float64) / scale, 0, 1)
        if img.ndim == 2:
            img = img[..., None]

        alpha = None
        if img.shape[2] in (2, 4):              # keep transparency away from colour maths
            img, alpha = img[..., :-1], img[..., -1:]

        h, w, channels = img.shape

        # --- REQUIRED EXTRA FUNCTIONS ---
        def sample(array, sx, sy):
            """Bilinear lookup at fractional (sx, sy), mirrored at the borders."""
            def reflect(c, size):
                period = max(2 * (size - 1), 1)
                c = np.mod(c, period)
                return np.minimum(c, period - c) if size > 1 else np.zeros_like(c)

            sx, sy = reflect(sx, w), reflect(sy, h)
            x0, y0 = sx.astype(int), sy.astype(int)
            x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
            wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
            top = array[y0, x0] * (1 - wx) + array[y0, x1] * wx
            bottom = array[y1, x0] * (1 - wx) + array[y1, x1] * wx
            return top * (1 - wy) + bottom * wy

        def luminance(array):
            if array.shape[2] == 1:
                return array[..., 0]
            return array @ np.array([0.2126, 0.7152, 0.0722])

        def posterise(array, levels):
            return np.minimum(np.floor(array * levels), levels - 1) / (levels - 1)

        # --- CUSTOM FILTER LOGIC ---

        # ===== 1) SOLARISATION =====
        if operation == "Solarisation":
            t = params.get('threshold', 0.5)
            out = np.where(img < t, img / t, (1 - img) / (1 - t))

        # ===== 2) AGED PAPER =====
        elif operation == "Aged Paper":
            intensity = params.get('intensity', 1.0)
            y, x = np.indices((h, w))
            distance = np.hypot(x / max(w - 1, 1) - 0.5, y / max(h - 1, 1) - 0.5)
            vignette = np.clip(1 - distance * intensity, 0.4, 1.0)
            grain = np.random.default_rng(42).normal(0, 0.04 * intensity, (h, w))
            tone = np.clip(luminance(img) * vignette + grain, 0, 1)

            out = tone[..., None] * np.array([0.95, 0.82, 0.60]) + np.array([0.05, 0.10, 0.12])

        # ===== 3) PIXEL ART =====
        elif operation == "Pixel Art":
            block = params.get('block', 8)
            rows, cols = np.arange(0, h, block), np.arange(0, w, block)
            heights = np.diff(np.append(rows, h))
            widths = np.diff(np.append(cols, w))

            sums = np.add.reduceat(np.add.reduceat(img, rows, axis=0), cols, axis=1)
            means = sums / np.outer(heights, widths)[..., None]

            small = posterise(means, params.get('levels', 8))
            out = small.repeat(heights, axis=0).repeat(widths, axis=1)

        # ===== 4) VHS GLITCH =====
        elif operation == "VHS Glitch":
            amount = params.get('amount', 30) / 100
            band = params.get('band', 10)
            rng = np.random.default_rng(42)
            max_shift = max(1, int(amount * 30))

            out = img.copy()
            for row in range(0, h, band):
                shift = rng.integers(-max_shift, max_shift + 1)
                out[row:row + band] = np.roll(out[row:row + band], shift, axis=1)

            if channels == 3:
                out[..., 0] = np.roll(out[..., 0], 2, axis=1)
                out[..., 2] = np.roll(out[..., 2], -2, axis=1)

            out *= np.where(np.arange(h) % 3 == 0, 0.85, 1.0)[:, None, None]
            out += rng.normal(0, amount * 0.04, out.shape)

        # ===== 5) RADIAL SWIRL =====
        elif operation == "Radial Swirl":
            cx = params.get('center_x', 50.0) / 100 * (w - 1)
            cy = params.get('center_y', 50.0) / 100 * (h - 1)
            sigma = max(1.0, params.get('radius', 25.0) / 100 * max(h, w))

            y, x = np.indices((h, w))
            dx, dy = x - cx, y - cy
            angle = np.deg2rad(params.get('strength', 180.0)) * np.exp(-(dx**2 + dy**2) / (2 * sigma**2))

            sx = cx + dx * np.cos(angle) - dy * np.sin(angle)
            sy = cy + dx * np.sin(angle) + dy * np.cos(angle)

            out = sample(img, sx, sy)
            if alpha is not None:
                alpha = sample(alpha, sx, sy)

        # ===== 6) VORONOI STAINED GLASS =====
        elif operation == "Voronoi Stained Glass":
            cell = params.get('cell', 20)
            ny, nx = -(-h // cell), -(-w // cell)
            rng = np.random.default_rng(42)
            seed_y = (np.arange(ny)[:, None] + rng.random((ny, nx))) * cell
            seed_x = (np.arange(nx)[None, :] + rng.random((ny, nx))) * cell

            y, x = np.indices((h, w))
            nearest = np.full((h, w), np.inf)
            second = np.full((h, w), np.inf)
            label = np.zeros((h, w), dtype=int)

            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    gy = np.clip(y // cell + oy, 0, ny - 1)
                    gx = np.clip(x // cell + ox, 0, nx - 1)
                    d = np.hypot(y - seed_y[gy, gx], x - seed_x[gy, gx])
                    index = gy * nx + gx

                    closer = d < nearest
                    runner_up = (d < second) & (index != label)
                    second = np.where(closer, nearest, np.where(runner_up, d, second))
                    label = np.where(closer, index, label)
                    nearest = np.where(closer, d, nearest)

            flat = label.ravel()
            counts = np.maximum(np.bincount(flat, minlength=ny * nx), 1)
            means = np.stack([
                np.bincount(flat, weights=img[..., c].ravel(), minlength=ny * nx) / counts
                for c in range(channels)
            ], axis=-1)

            out = means[label]
            out[second - nearest < params.get('lead', 1.5)] *= 0.15

        # ===== 7) DROSTE SPIRAL =====
        elif operation == "Droste Spiral":
            zoom = params.get('zoom', 4.0)
            arms = params.get('arms', 1)
            cx, cy = (w - 1) / 2, (h - 1) / 2
            outer = max(min(cx, cy), 1.0)
            inner = outer / zoom
            period = np.log(zoom)

            y, x = np.indices((h, w))
            z = (x - cx) + 1j * (y - cy)
            z = np.where(np.abs(z) < 0.5, 0.5, z)

            twist = 1 - 1j * arms * period / (2 * np.pi)
            t = np.log(z / inner) * twist
            source_z = inner * np.exp(np.mod(t.real, period) + 1j * t.imag)

            sx, sy = cx + source_z.real, cy + source_z.imag
            out = sample(img, sx, sy)
            if alpha is not None:
                alpha = sample(alpha, sx, sy)

        else:
            raise ValueError(f"Unknown operation: {operation}")

        # ---------- Put the filter result into processed_data ----------
        out = np.clip(out, 0, 1)
        if alpha is not None:
            out = np.concatenate([out, alpha], axis=2)
        elif out.shape[2] == 1:
            out = out[..., 0]

        processed_data = out * scale
        if np.issubdtype(image_data.dtype, np.integer):
            processed_data = np.round(processed_data)

        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data