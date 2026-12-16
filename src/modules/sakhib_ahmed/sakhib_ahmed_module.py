"""
Image Doctor (Lite) - Sakhib Ahmed - Imaging Technologies capstone
=================================================================
The image is a patient:   1. DIAGNOSE   2. TREAT   3. VERIFY (PSNR)

All image processing below uses NumPy only (imageio only loads the file).
Every algorithm works on a 2-D grey image with values between 0 and 1.
Colour images are treated one channel (R, G, B) at a time.
"""
import numpy as np
import imageio.v2 as imageio
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
                               QStackedWidget, QDoubleSpinBox, QFormLayout)
from PySide6.QtCore import Signal

from modules.i_image_module import IImageModule

DISEASES = ["Gaussian noise", "Salt & pepper", "Periodic stripes", "Low contrast"]


# =====================================================================
# PART 1 - THE ALGORITHMS (NumPy only)
# =====================================================================

def contrast_stretch(img):
    """Lab 2 (intensity transformations): stretch the 1st..99th percentile of grey levels to the full range 0..1."""
    low, high = np.percentile(img, [1, 99])
    if high - low < 1e-6:
        return img
    return np.clip((img - low) / (high - low), 0, 1)


def histogram_equalization(img):
    """Lab 2 (histogram equalization): s = cumul(r) / number_of_pixels, applied as a LookUp Table (LUT)."""
    levels = np.round(img * 255).astype(int)              # grey levels 0..255
    hist = np.bincount(levels.ravel(), minlength=256)      # n_i
    lut = np.cumsum(hist) / levels.size                    # cumul(i) / N
    return lut[levels]                                     # look every pixel up


def gaussian_blur(img, sigma=1.0):
    """
    Lab 3 (spatial filtering): Gaussian filter  w(r) = K * exp(-r^2 / 2 sigma^2).
    The 2-D Gaussian is separable, so we blur the rows, then the columns
    (cost m + n instead of m * n per pixel). Each pass is a sum of shifted copies.
    """
    r = int(3 * sigma) + 1
    x = np.arange(-r, r + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()                                        # weights add up to 1
    h, w = img.shape
    p = np.pad(img, r, mode="reflect")
    rows = sum(k[i] * p[:, i:i + w] for i in range(len(k)))     # blur along x
    return sum(k[i] * rows[i:i + h, :] for i in range(len(k)))  # blur along y


def median_filter(img, size=3):
    """Each pixel becomes the MIDDLE value of its size x size neighbourhood.
    A 0 or 255 'salt/pepper' dot is never the middle value, so it disappears."""
    p = np.pad(img, size // 2, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(p, (size, size))
    return np.median(windows, axis=(-2, -1))


def find_spikes(img, threshold=3.5):
    """
    Lab 4 (Fourier transform): a repeating stripe pattern = a pair of bright dots in the Fourier spectrum.
    We compare log|F| with a blurred copy of itself; a point much brighter than its
    surroundings is a spike. The centre (the real image content) is protected.
    """
    F = np.fft.fftshift(np.fft.fft2(img - img.mean()))    # centred spectrum
    log_mag = np.log1p(np.abs(F))
    score = log_mag - gaussian_blur(log_mag, 6)            # how much it sticks out
    h, w = img.shape
    v, u = np.mgrid[0:h, 0:w]
    dist = np.sqrt((v - h / 2) ** 2 + (u - w / 2) ** 2)
    score[dist < 0.04 * min(h, w)] = 0                     # protect the centre
    spikes = np.argwhere(score > threshold)
    strongest = np.argsort(-score[spikes[:, 0], spikes[:, 1]])[:100]   # keep at most 100
    return F, spikes[strongest]


def notch_filter(img, threshold=3.5, radius=5.0):
    """
    Notch-reject filter: multiply the spectrum by a small Gaussian 'hole' at every spike,
        H(u,v) = product over spikes of [1 - exp(-D_k^2 / 2 D0^2)]
    then come back with the inverse FFT  g = Real( IFFT( H * F ) ).
    """
    F, spikes = find_spikes(img, threshold)
    h, w = img.shape
    v, u = np.mgrid[0:h, 0:w]
    H = np.ones((h, w))
    for (sv, su) in spikes:
        D2 = (v - sv) ** 2 + (u - su) ** 2
        H = H * (1 - np.exp(-D2 / (2 * radius ** 2)))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(H * F))) + img.mean()
    return np.clip(out, 0, 1), len(spikes)


def spectrum_image(img):
    """log(1 + |F|) of the centred spectrum, scaled to 0..1 so we can look at it."""
    F = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    s = np.log1p(np.abs(F))
    return s / s.max()


def per_channel(f, img):
    """Apply f to a grey image, or to each colour channel (R, G, B) of a colour image."""
    if img.ndim == 2:
        return f(img)
    return np.stack([f(img[:, :, c]) for c in range(img.shape[2])], axis=-1)


def psnr(original, test):
    """Peak Signal-to-Noise Ratio in dB:  10 * log10(1 / mean squared error). Higher = better."""
    mse = np.mean((original - test) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


# ---- the diseases (to test the cures) and the matching cures ----------

def make_sick(img, disease, seed=7):
    rng = np.random.default_rng(seed)
    if disease == "Gaussian noise":
        return np.clip(img + rng.normal(0, 0.06, img.shape), 0, 1)
    if disease == "Salt & pepper":
        out = img.copy()
        r = rng.random(img.shape)
        out[r < 0.04] = 0.0                                # pepper
        out[r > 0.96] = 1.0                                # salt
        return out
    if disease == "Periodic stripes":
        v, u = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        stripes = np.sin(2 * np.pi * (u / 9 + v / 23)) + 0.8 * np.sin(2 * np.pi * (u / 31 - v / 7))
        return np.clip(img + 0.12 * stripes, 0, 1)
    if disease == "Low contrast":
        return 0.35 + (img - img.mean()) / 3
    return img


CURES = {"Gaussian noise": "Gaussian blur", "Salt & pepper": "Median filter",
         "Periodic stripes": "Notch filter", "Low contrast": "Contrast stretch"}


def cure(img, disease):
    if disease == "Gaussian noise":
        return gaussian_blur(img, 1.0)
    if disease == "Salt & pepper":
        return median_filter(img, 3)
    if disease == "Periodic stripes":
        return notch_filter(img)[0]
    if disease == "Low contrast":
        return contrast_stretch(img)
    return img


# ---- the three checks of the Auto Doctor ----------------------------

def has_salt_pepper(img):
    """Pure black/white pixels that differ strongly from their neighbours' median."""
    dots = (img <= 0.01) | (img >= 0.99)
    jumps = np.abs(img - median_filter(img, 3)) > 0.3
    return np.mean(dots & jumps) > 0.005                   # more than 0.5 % of the pixels


def has_stripes(img):
    """Any spike in the Fourier spectrum (stricter threshold than the notch filter)."""
    return len(find_spikes(img, threshold=4.0)[1]) > 0


def has_low_contrast(img):
    """The 1st..99th percentile of grey levels covers less than 55 % of the range."""
    low, high = np.percentile(img, [1, 99])
    return high - low < 0.55


CHECKS = [("Salt & pepper", has_salt_pepper),             # order matters: dots first,
          ("Periodic stripes", has_stripes),               # they would fool the other checks
          ("Low contrast", has_low_contrast)]


def auto_doctor(img):
    """Examine -> treat -> examine again, one disease at a time."""
    found = []
    for disease, check in CHECKS:
        grey = img if img.ndim == 2 else img.mean(axis=2)
        if check(grey):
            found.append(disease)
            img = per_channel(lambda ch: cure(ch, disease), img)
    return img, found


# =====================================================================
# PART 2 - USER INTERFACE (same pattern as the sample module)
# =====================================================================

class ParamsWidget(QWidget):
    """One small form. `fields` = list of (label, key, choices_or_range, default)."""
    def __init__(self, help_text, fields=()):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        info = QLabel(help_text)
        info.setWordWrap(True)
        info.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(info)
        form = QFormLayout()
        layout.addLayout(form)
        self.inputs = {}
        for label, key, options, default in fields:
            if isinstance(options, list):                  # a drop-down list
                box = QComboBox()
                box.addItems(options)
            else:                                          # a number (min, max, step)
                box = QDoubleSpinBox()
                box.setRange(options[0], options[1])
                box.setSingleStep(options[2])
                box.setValue(default)
            form.addRow(label, box)
            self.inputs[key] = box
        layout.addStretch()

    def get_params(self) -> dict:
        return {k: (b.currentText() if isinstance(b, QComboBox) else b.value())
                for k, b in self.inputs.items()}


# operation name -> (help text, list of input fields). The widgets are built later,
# inside the control panel, because Qt widgets can only exist once the app is running.
OPERATIONS = {
    "1. Auto Doctor (diagnose + treat)": (
        "Measures salt & pepper dots, stripes and contrast, then applies the matching cures.", []),
    "2. Restoration Challenge (sick | cured)": (
        "Makes the image sick, cures it and reports PSNR (higher dB = closer to the original).",
        [("Disease:", "disease", DISEASES, None)]),
    "3. Make it sick": ("Adds a known problem to the image.", [("Disease:", "disease", DISEASES, None)]),
    "4. Contrast Stretch": ("Stretches the 1st..99th percentile to 0..255.", []),
    "5. Histogram Equalization": ("Spreads the grey levels evenly (lecture LUT).", []),
    "6. Gaussian Blur (noise)": ("Weighted average of neighbours.", [("Sigma:", "sigma", (0.3, 5.0, 0.1), 1.0)]),
    "7. Median Filter (salt & pepper)": ("Middle value of the neighbourhood.", [("Window size:", "size", (3, 7, 2), 3)]),
    "8. Notch Filter (stripes)": ("Removes bright spikes from the Fourier spectrum.",
                                  [("Spike threshold:", "threshold", (2.0, 8.0, 0.25), 3.5)]),
    "9. Show Fourier Spectrum": ("Shows log(1+|F|). Stripes appear as bright dots.", []),
}


class SakhibAhmedControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Image Doctor</h3><i>diagnose - treat - verify</i>"))
        self.operation_selector = QComboBox()
        self.params_stack = QStackedWidget()
        self.param_widgets = {}
        for name, (help_text, fields) in OPERATIONS.items():
            self.param_widgets[name] = ParamsWidget(help_text, fields)
            self.operation_selector.addItem(name)
            self.params_stack.addWidget(self.param_widgets[name])
        layout.addWidget(self.operation_selector)
        layout.addWidget(self.params_stack)
        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        layout.addWidget(QLabel("<b>Doctor's report</b>"))
        self.report = QLabel("Load an image and press Apply.")
        self.report.setWordWrap(True)
        layout.addWidget(self.report)
        layout.addStretch()
        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentIndexChanged.connect(self.params_stack.setCurrentIndex)

    def _on_apply_clicked(self):
        name = self.operation_selector.currentText()
        params = self.param_widgets[name].get_params()
        params['operation'] = name
        self.process_requested.emit(params)


# =====================================================================
# PART 3 - THE MODULE (connects the algorithms to the app)
# =====================================================================

class SakhibAhmedImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Sakhib Ahmed - Image Doctor"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = SakhibAhmedControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = np.squeeze(imageio.imread(file_path))
            if image_data.ndim == 3:
                image_data = image_data[:, :, :3]          # drop the transparency channel
            return True, image_data, {'name': file_path.split('/')[-1]}, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        op = params.get('operation', '')
        max_value = 255.0 if image_data.dtype == np.uint8 else float(image_data.max() or 1)
        img = image_data.astype(float) / max_value         # values 0..1

        def side_by_side(a, b):                            # a | white line | b
            line = np.ones((a.shape[0], 6) + a.shape[2:])
            return np.concatenate([a, line, b], axis=1)

        report = ""
        if op.startswith("1."):
            result, found = auto_doctor(img)
            report = ("Diagnosis: " + (", ".join(found) if found else "healthy") +
                      "\nTreatment: " + (", ".join(CURES[d] for d in found) if found else "none"))
        elif op.startswith("2."):
            d = params['disease']
            sick = per_channel(lambda ch: make_sick(ch, d), img)
            cured = per_channel(lambda ch: cure(ch, d), sick)
            result = side_by_side(sick, cured)
            report = (f"Disease: {d}\nCure: {CURES[d]}\n"
                      f"PSNR sick : {psnr(img, sick):.1f} dB\nPSNR cured: {psnr(img, cured):.1f} dB")
        elif op.startswith("3."):
            result = per_channel(lambda ch: make_sick(ch, params['disease']), img)
            report = f"PSNR after '{params['disease']}': {psnr(img, result):.1f} dB"
        elif op.startswith("4."):
            result, report = per_channel(contrast_stretch, img), "Contrast stretched"
        elif op.startswith("5."):
            result, report = per_channel(histogram_equalization, img), "Histogram equalized"
        elif op.startswith("6."):
            result = per_channel(lambda ch: gaussian_blur(ch, params['sigma']), img)
            report = f"Gaussian blur, sigma = {params['sigma']:.1f}"
        elif op.startswith("7."):
            size = int(params['size']) | 1                 # make sure the size is odd
            result, report = per_channel(lambda ch: median_filter(ch, size), img), f"Median {size}x{size}"
        elif op.startswith("8."):
            count = len(find_spikes(img if img.ndim == 2 else img[:, :, 0], params['threshold'])[1])
            result = per_channel(lambda ch: notch_filter(ch, params['threshold'])[0], img)
            report = f"Notch filter: {count} spike points removed"
        elif op.startswith("9."):
            result = per_channel(spectrum_image, img)
            report = f"{len(find_spikes(img if img.ndim == 2 else img[:, :, 0])[1])} spike points found"
        else:
            result, report = img, "Unknown operation"

        if self._controls_widget:
            self._controls_widget.report.setText(report)
        print(report)
        return (np.clip(result, 0, 1) * max_value).astype(image_data.dtype)
