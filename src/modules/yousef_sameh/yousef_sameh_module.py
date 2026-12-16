"""
Yousef Sameh Module - SRH ImageViewer (Imaging Technologies capstone)

This file is the user interface and the connection to the app. The image processing itself
lives in algorithms.py, and test_algorithms.py checks it with unit tests.

The control panel has two tabs:

  Edit image   - 24 operations on the loaded (or created) image, grouped like the course:
      1. Intensity transformations : negative, log, power law (gamma), contrast stretching,
                                     histogram equalization, thresholding (manual / Otsu),
                                     bit-plane slicing
      2. Colour                    : hue / saturation / brightness, RGB channel adjust,
                                     replace a colour, colourize with two colours,
                                     pseudocolour (colour maps, intensity slicing), channel tools
      3. Spatial filtering         : mean (box) filter, Gaussian blur, median filter,
                                     Laplacian sharpening, unsharp masking / high-boost,
                                     edge detection (Sobel, Prewitt, Roberts, Canny)
      4. Frequency domain          : ideal / Butterworth / Gaussian low- and high-pass filters,
                                     Fourier spectrum
      5. Morphology                : erosion, dilation, opening, closing, gradient, top-hat, black-hat
      6. Noise and geometry        : add Gaussian or salt & pepper noise, rotate / scale / flip

  Create image - draws a new image in code (heart, concentric hearts, checkerboard, nested
                 squares, circle, concentric rings, stripes, gradient) in the colours you pick.
                 The created image becomes the "Original", so every operation works on it.
"""
import os

import numpy as np
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QFormLayout, QLabel, QPushButton,
                               QComboBox, QStackedWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
                               QSizePolicy, QTabWidget, QColorDialog)
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from shiboken6 import isValid

try:  # imageio >= 2.16 keeps the classic API in imageio.v2
    import imageio.v2 as imageio
except ImportError:  # pragma: no cover - older imageio
    import imageio

from modules.i_image_module import IImageModule
from modules.yousef_sameh import algorithms as alg
from image_data_store import ImageDataStore


# =====================================================================================
# Operation catalogue: name -> (category, description, parameter fields, function)
# =====================================================================================

def _f(key, label, minimum, maximum, value, step=1.0, decimals=2):
    return {'key': key, 'label': label, 'kind': 'float', 'min': minimum, 'max': maximum,
            'value': value, 'step': step, 'decimals': decimals}


def _i(key, label, minimum, maximum, value, step=1):
    return {'key': key, 'label': label, 'kind': 'int', 'min': minimum, 'max': maximum,
            'value': value, 'step': step}


def _c(key, label, items):
    return {'key': key, 'label': label, 'kind': 'choice', 'items': items}


def _b(key, label, value=False):
    return {'key': key, 'label': label, 'kind': 'bool', 'value': value}


def _col(key, label, rgb):
    return {'key': key, 'label': label, 'kind': 'colour', 'value': tuple(rgb)}


OPERATIONS = {
    # ---- Intensity transformations ----
    "Image Negative": ("Intensity", "Reverses the intensities: dark becomes bright. "
                       "Good for seeing detail in dark areas.", [], alg.op_negative),
    "Log Transform": ("Intensity", "Expands dark values and compresses bright ones. "
                      "Used to display images with a huge range, like Fourier spectra.", [], alg.op_log),
    "Power Law (Gamma)": ("Intensity", "s = r^γ on normalised intensities. "
                          "γ < 1 brightens, γ > 1 darkens (gamma correction).",
                          [_f('gamma', "Gamma (γ):", 0.04, 10.0, 0.5, 0.1)], alg.op_gamma),
    "Contrast Stretching": ("Intensity", "Linearly maps the image's darkest and brightest values "
                            "to a new range. Try it on beans.tif.",
                            [_f('new_min', "New minimum (0-255):", 0.0, 255.0, 0.0, 1.0, 0),
                             _f('new_max', "New maximum (0-255):", 0.0, 255.0, 255.0, 1.0, 0)],
                            alg.op_contrast_stretch),
    "Histogram Equalization": ("Intensity", "Spreads the gray levels so the histogram becomes "
                               "roughly flat. Automatic contrast enhancement.", [], alg.op_hist_eq),
    "Thresholding": ("Intensity", "Turns the image black and white: pixels brighter than T become white. "
                     "Otsu chooses T automatically.",
                     [_c('method', "Method:", ["Otsu (automatic)", "Manual"]),
                      _f('threshold', "T for manual (0-255):", 0.0, 255.0, 128.0, 1.0, 0),
                      _b('invert', "Invert (object becomes black)")], alg.op_threshold),
    "Bit-Plane Slicing": ("Intensity", "Shows one bit of every pixel. High bits hold the shapes, "
                          "low bits look like noise.",
                          [_i('bit', "Bit plane (0 = least significant):", 0, 15, 7)], alg.op_bitplane),
    # ---- Colour ----
    "Hue / Saturation / Brightness": ("Colour", "Turns the colour wheel (hue), makes colours stronger or "
                                      "weaker (saturation) and the image lighter or darker.",
                                      [_f('hue', "Hue shift (degrees):", -180.0, 180.0, 120.0, 10.0, 0),
                                       _f('saturation', "Saturation (%):", 0.0, 300.0, 100.0, 10.0, 0),
                                       _f('brightness', "Brightness (%):", 0.0, 300.0, 100.0, 10.0, 0)],
                                      alg.op_hsv_adjust),
    "RGB Channel Adjust": ("Colour", "Multiplies the red, green and blue channels separately. "
                           "100% = unchanged. Works on grayscale images too.",
                           [_f('red', "Red (%):", 0.0, 300.0, 100.0, 10.0, 0),
                            _f('green', "Green (%):", 0.0, 300.0, 60.0, 10.0, 0),
                            _f('blue', "Blue (%):", 0.0, 300.0, 60.0, 10.0, 0)], alg.op_rgb_adjust),
    "Replace Colour": ("Colour", "Finds every pixel close to one colour and changes it to another. "
                       "Try black → red on hearts.png.",
                       [_col('from_colour', "Colour to find:", (0, 0, 0)),
                        _col('to_colour', "Replace with:", (220, 20, 60)),
                        _f('tolerance', "Tolerance (0-441):", 0.0, 441.0, 60.0, 5.0, 0),
                        _b('keep_shading', "Keep shading (shift instead of flat fill)", True)],
                       alg.op_replace_colour),
    "Colourize (Two Colours)": ("Colour", "Black becomes the first colour, white the second, and every "
                                "gray in between a mix. Great on grayscale photos.",
                                [_col('dark_colour', "Colour for dark parts:", (25, 25, 112)),
                                 _col('bright_colour', "Colour for bright parts:", (255, 215, 0))],
                                alg.op_colourize),
    "Pseudocolour": ("Colour", "Gives every gray level a colour from a colour map. With levels ≥ 2 this "
                     "is intensity slicing.",
                     [_c('colormap', "Colour map:", ["Jet", "Hot", "Cool", "Rainbow"]),
                      _i('levels', "Colour levels (0 = smooth):", 0, 64, 0)], alg.op_pseudocolour),
    "Colour Channels": ("Colour", "Grayscale conversion, one channel only, swap red and blue, or sepia.",
                        [_c('mode', "Mode:", ["Grayscale", "Red only", "Green only", "Blue only",
                                              "Swap red and blue", "Sepia"])], alg.op_channels),
    # ---- Spatial filtering ----
    "Mean (Box) Filter": ("Spatial filtering", "Replaces each pixel by the average of its neighbours. "
                          "Smooths noise but blurs edges.",
                          [_i('size', "Kernel size (odd):", 3, 51, 5, 2)], alg.op_mean),
    "Gaussian Blur": ("Spatial filtering", "Weighted average with a Gaussian kernel. "
                      "Smoother result than the box filter.",
                      [_f('sigma', "Sigma (σ):", 0.1, 25.0, 2.0, 0.5)], alg.op_gaussian),
    "Median Filter": ("Spatial filtering", "Replaces each pixel by the median of its neighbours. "
                      "Best for salt & pepper noise and keeps edges sharp.",
                      [_i('size', "Kernel size (odd):", 3, 31, 3, 2)], alg.op_median),
    "Laplacian Sharpening": ("Spatial filtering", "Second derivative filter. Subtracting the Laplacian "
                             "from the image makes edges and fine detail stand out.",
                             [_c('kernel', "Kernel:", ["4-neighbour", "8-neighbour"]),
                              _f('strength', "Strength (c):", 0.0, 5.0, 1.0, 0.1),
                              _b('show_laplacian', "Show the Laplacian only")], alg.op_laplacian),
    "Unsharp Masking / High-Boost": ("Spatial filtering", "Adds back the difference between the image and "
                                     "a blurred copy. k = 1 unsharp masking, k > 1 high-boost.",
                                     [_f('sigma', "Blur sigma (σ):", 0.1, 20.0, 2.0, 0.5),
                                      _f('amount', "Amount (k):", 0.0, 10.0, 1.5, 0.1)], alg.op_unsharp),
    "Edge Detection": ("Spatial filtering", "Gradient magnitude with Sobel, Prewitt or Roberts kernels, "
                       "or the Canny detector for thin, clean edges.",
                       [_c('operator', "Operator:", ["Sobel", "Prewitt", "Roberts", "Canny"]),
                        _f('threshold', "Keep edges above (% of max, 0 = off):", 0.0, 100.0, 0.0, 5.0, 0),
                        _f('sigma', "Sigma (Canny only):", 0.1, 10.0, 1.5, 0.5)], alg.op_edges),
    # ---- Frequency domain ----
    "Frequency Domain Filter": ("Frequency domain", "Filters in the Fourier domain: G = H·F. Low-pass blurs, "
                                "high-pass keeps edges. Ideal filters show ringing.",
                                [_c('type', "Filter type:", ["Gaussian", "Butterworth", "Ideal"]),
                                 _c('band', "Pass band:", ["Low-pass", "High-pass"]),
                                 _f('cutoff', "Cutoff D0 (pixels):", 1.0, 2000.0, 60.0, 5.0, 0),
                                 _i('order', "Butterworth order (n):", 1, 10, 2)], alg.op_frequency_filter),
    "Fourier Spectrum": ("Frequency domain", "Shows the centred magnitude spectrum on a log scale. "
                         "Low frequencies are in the middle.", [], alg.op_spectrum),
    # ---- Morphology ----
    "Morphology": ("Morphology", "Grayscale morphology with a square or disk structuring element. "
                   "Opening removes small bright spots, closing fills small dark holes.",
                   [_c('morph_op', "Operation:", ["Erosion", "Dilation", "Opening", "Closing",
                                                  "Gradient", "Top-hat", "Black-hat"]),
                    _c('shape', "Structuring element:", ["Square", "Disk"]),
                    _i('size', "Size (odd):", 3, 51, 5, 2)], alg.op_morphology),
    # ---- Noise and geometry ----
    "Add Noise": ("Noise & geometry", "Adds Gaussian or salt & pepper noise. Tick 'Apply to previous "
                  "result' and run a filter afterwards to remove it.",
                  [_c('type', "Noise type:", ["Salt & Pepper", "Gaussian"]),
                   _f('density', "Salt & pepper density (%):", 0.0, 100.0, 5.0, 1.0, 1),
                   _f('sigma', "Gaussian σ (gray levels):", 0.0, 128.0, 20.0, 1.0, 1)], alg.op_noise),
    "Geometric Transform": ("Noise & geometry", "Rotates, scales and flips the image with a choice of "
                            "interpolation method.",
                            [_f('angle', "Rotation (degrees):", -360.0, 360.0, 30.0, 15.0, 1),
                             _f('scale', "Scale factor:", 0.1, 4.0, 1.0, 0.25, 2),
                             _c('interpolation', "Interpolation:", ["Bilinear", "Nearest neighbour", "Bicubic"]),
                             _b('flip_h', "Flip horizontally"),
                             _b('flip_v', "Flip vertically")], alg.op_geometric),
}

CREATE_FIELDS = [
    _c('shape', "Shape:", alg.SHAPES),
    _i('size', "Image size (pixels):", 64, 2048, 400, 50),
    _i('repeats', "Repeats (bands, squares, rings, stripes):", 1, 64, 6),
    _col('shape_colour', "Shape colour:", (220, 20, 60)),
    _col('background_colour', "Background colour:", (255, 255, 255)),
    _b('transparent', "Transparent background"),
]


# =====================================================================================
# User interface
# =====================================================================================

class ColourButton(QPushButton):
    """A button that shows a colour and opens a colour picker when clicked."""
    def __init__(self, rgb, parent=None):
        super().__init__(parent)
        self._rgb = tuple(int(v) for v in rgb[:3])
        self.clicked.connect(self._pick)
        self._refresh()

    def _pick(self):
        colour = QColorDialog.getColor(QColor(*self._rgb), self, "Choose a colour")
        if colour.isValid():
            self.set_rgb((colour.red(), colour.green(), colour.blue()))

    def set_rgb(self, rgb):
        self._rgb = tuple(int(v) for v in rgb[:3])
        self._refresh()

    def rgb(self):
        return self._rgb

    def _refresh(self):
        r, g, b = self._rgb
        text = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"
        self.setText(f"#{r:02X}{g:02X}{b:02X}  (click to change)")
        self.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); color: {text}; padding: 4px;")


class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


class ParamsForm(BaseParamsWidget):
    """Builds the parameter inputs of one operation from its list of fields."""
    def __init__(self, fields, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)   # label above the input
        self._getters = {}
        self.inputs = {}

        if not fields:
            label = QLabel("This operation has no parameters.")
            label.setStyleSheet("font-style: italic; color: gray;")
            form.addRow(label)

        for field in fields:
            kind = field['kind']
            if kind == 'float':
                widget = QDoubleSpinBox()
                widget.setDecimals(field['decimals'])
                widget.setRange(field['min'], field['max'])
                widget.setSingleStep(field['step'])
                widget.setValue(field['value'])
                getter = widget.value
            elif kind == 'int':
                widget = QSpinBox()
                widget.setRange(field['min'], field['max'])
                widget.setSingleStep(field['step'])
                widget.setValue(field['value'])
                getter = widget.value
            elif kind == 'choice':
                widget = QComboBox()
                widget.addItems(field['items'])
                getter = widget.currentText
            elif kind == 'colour':
                widget = ColourButton(field['value'])
                getter = widget.rgb
            else:  # bool
                widget = QCheckBox(field['label'])
                widget.setChecked(field['value'])
                form.addRow(widget)
                self._getters[field['key']] = widget.isChecked
                self.inputs[field['key']] = widget
                continue
            form.addRow(field['label'], widget)
            self._getters[field['key']] = getter
            self.inputs[field['key']] = widget

    def get_params(self) -> dict:
        return {key: getter() for key, getter in self._getters.items()}


class YousefSamehControlsWidget(QWidget):
    # Signals to request processing / image creation from the module
    process_requested = Signal(dict)
    create_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<h3>Yousef Sameh - Control Panel</h3>"))

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # ---------- Tab 1: edit the current image ----------
        edit_tab = QWidget()
        edit_layout = QVBoxLayout(edit_tab)
        edit_layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        self.operation_selector.setMaxVisibleItems(30)
        edit_layout.addWidget(self.operation_selector)

        self.description_label = QLabel()
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet("color: gray;")
        edit_layout.addWidget(self.description_label)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        edit_layout.addWidget(self.params_stack)

        previous_category = None
        for name, (category, _description, fields, _function) in OPERATIONS.items():
            if previous_category is not None and category != previous_category:
                self.operation_selector.insertSeparator(self.operation_selector.count())
            previous_category = category
            widget = ParamsForm(fields)
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.chain_checkbox = QCheckBox("Apply to previous result (chain operations)")
        self.chain_checkbox.setToolTip("Uses the last processed image as input instead of the original.")
        edit_layout.addWidget(self.chain_checkbox)

        self.apply_button = QPushButton("Apply Processing")
        edit_layout.addWidget(self.apply_button)
        edit_layout.addStretch(1)
        self.tabs.addTab(edit_tab, "Edit image")

        # ---------- Tab 2: create a new image in code ----------
        create_tab = QWidget()
        create_layout = QVBoxLayout(create_tab)
        intro = QLabel("Draw a new image with code. It becomes the Original, so every "
                       "operation in 'Edit image' works on it.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: gray;")
        create_layout.addWidget(intro)
        self.create_form = ParamsForm(CREATE_FIELDS)
        create_layout.addWidget(self.create_form)
        self.create_button = QPushButton("Create Image")
        create_layout.addWidget(self.create_button)
        create_layout.addStretch(1)
        self.tabs.addTab(create_tab, "Create image")

        self.status_label = QLabel("Load or create an image, choose an operation and click Apply.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #2a7ae2;")
        layout.addWidget(self.status_label)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.create_button.clicked.connect(self._on_create_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)
        self._on_operation_changed(self.operation_selector.currentText())

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        if operation_name not in self.param_widgets:
            return
        params = self.param_widgets[operation_name].get_params()
        params['operation'] = operation_name  # Add operation name to params
        params['chain'] = self.chain_checkbox.isChecked()
        self.process_requested.emit(params)

    def _on_create_clicked(self):
        self.create_requested.emit(self.create_form.get_params())

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            # Only the visible page counts for the height, so there is no big empty gap
            for name, widget in self.param_widgets.items():
                policy = QSizePolicy.Policy.Preferred if name == operation_name else QSizePolicy.Policy.Ignored
                widget.setSizePolicy(policy, policy)
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])
            self.params_stack.adjustSize()
            self.description_label.setText(OPERATIONS[operation_name][1])

    def show_status(self, text: str):
        self.status_label.setText(text)


# =====================================================================================
# Viewer helper
# =====================================================================================

def _prepare_viewer_layer(viewer_attribute: str, layer_name: str, data: np.ndarray):
    """A napari image layer cannot switch between grayscale and colour. If the next image does
    not fit the layer that is already shown, remove that layer so the main window simply creates
    a new one (otherwise the viewer raises an error and shows nothing)."""
    try:
        app = QApplication.instance()
        if app is None:
            return
        for window in app.topLevelWidgets():
            viewer = getattr(window, viewer_attribute, None)
            if viewer is None or layer_name not in viewer.layers:
                continue
            layer = viewer.layers[layer_name]
            if bool(getattr(layer, 'rgb', False)) != alg.is_color(data) or layer.data.ndim != data.ndim:
                viewer.layers.remove(layer)
    except Exception as e:  # never let a display detail break the processing
        print(f"Could not prepare the '{layer_name}' layer: {e}")


# =====================================================================================
# The module
# =====================================================================================

class YousefSamehImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None
        self._last_result = None      # used by "Apply to previous result"
        self._last_session = None
        self._chain_step = 0
        self.last_info = ""

    def get_name(self) -> str:
        return "Yousef Sameh Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        # The main window deletes the panel when you switch to another module, so build a
        # new one if the old one is gone (otherwise switching back would crash).
        if self._controls_widget is None or not isValid(self._controls_widget):
            self._controls_widget = YousefSamehControlsWidget(module_manager, parent)
            # The widget's signals are connected to the module's handlers
            self._controls_widget.process_requested.connect(self._handle_processing_request)
            self._controls_widget.create_requested.connect(self._handle_create_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        widget = self._controls_widget
        if widget is None or widget.module_manager is None:
            return
        if ImageDataStore().get_image()[0] is None:
            widget.show_status("Please load or create an image first.")
            return
        self.last_info = ""
        widget.module_manager.apply_processing_to_current_image(params)
        widget.show_status(self.last_info)

    def _handle_create_request(self, params: dict):
        """Draws the image and shows it as the Original, exactly like loading a file."""
        image = alg.create_shape_image(params['shape'], params['size'], params['repeats'],
                                       params['shape_colour'], params['background_colour'],
                                       params['transparent'])
        metadata = {'name': f"Created {params['shape'].lower()}", 'contrast_limits': (0, 255)}
        self._last_result = None
        widget = self._controls_widget
        manager = widget.module_manager if widget is not None else None
        if manager is None:
            ImageDataStore().set_image(image, metadata)
            return image
        _prepare_viewer_layer('original_viewer', 'Original', image)
        manager.clear_viewer_requested.emit()                 # same steps as loading a file
        ImageDataStore().set_image(image, metadata)
        original_meta = dict(metadata, layer_name='Original')
        manager.image_loaded_and_processed.emit(image, original_meta, ImageDataStore().image_session_id)
        widget.show_status(f"Created a {params['size']}×{params['size']} {params['shape'].lower()}. "
                           "Now pick an operation in 'Edit image'.")
        return image

    def load_image(self, file_path: str):
        try:
            image_data = np.asarray(imageio.imread(file_path))
            if image_data.ndim == 3 and image_data.shape[0] == 1:   # (1, H, W) -> (H, W)
                image_data = image_data[0]
            if not (image_data.ndim == 2 or alg.is_color(image_data)):
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': os.path.basename(file_path)}
            if image_data.dtype == np.uint8:
                # Show the real intensities 0..255 instead of auto-stretching the display,
                # otherwise effects like contrast stretching would be invisible in the viewer.
                metadata['contrast_limits'] = (0, 255)
            self._last_result = None
            _prepare_viewer_layer('original_viewer', 'Original', image_data)
            return True, image_data, metadata, None  # Session ID generated by store
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get('operation')
        if operation not in OPERATIONS:
            self.last_info = f"Unknown operation: {operation}"
            return image_data.copy()

        session = ImageDataStore().image_session_id
        source = image_data
        if params.get('chain') and self._last_result is not None and self._last_session == session:
            source = self._last_result
            self._chain_step += 1
        else:
            self._chain_step = 1

        if source.ndim == 3 and source.shape[0] == 1:   # (1, H, W) from other modules -> (H, W)
            source = source[0]

        try:
            processed_data, info = alg.run(OPERATIONS[operation][3], source, **params)
        except Exception as e:
            self.last_info = f"Error in {operation}: {e}"
            raise

        self._last_result = processed_data
        self._last_session = session
        _prepare_viewer_layer('processed_viewer', 'Processed', processed_data)

        if self._chain_step > 1:
            info.insert(0, f"Step {self._chain_step} of a chain")
        shape = "×".join(str(s) for s in processed_data.shape)
        info.append(f"Output: {shape}, {processed_data.dtype}")
        self.last_info = "\n".join(info)
        return processed_data
