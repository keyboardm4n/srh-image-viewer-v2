


from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
import imageio.v3 as iio
import numpy as np

from modules.i_image_module import IImageModule


class BaseParamsWidget(QWidget):
    def get_params(self) -> dict:
        raise NotImplementedError


class ContrastParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Low percentile to clip (0–20):"))
        self.low = QDoubleSpinBox()
        self.low.setRange(0.0, 20.0)
        self.low.setValue(1.0)
        self.low.setSingleStep(0.5)
        layout.addWidget(self.low)
        layout.addWidget(QLabel("High percentile to clip (80–100):"))
        self.high = QDoubleSpinBox()
        self.high.setRange(80.0, 100.0)
        self.high.setValue(99.0)
        self.high.setSingleStep(0.5)
        layout.addWidget(self.high)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"low_percentile": self.low.value(), "high_percentile": self.high.value()}


class EqualizationParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Histogram equalization maps the intensity distribution across its full range."))
        layout.addStretch()

    def get_params(self) -> dict:
        return {}


class SharpenParamsWidget(BaseParamsWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Gaussian blur sigma:"))
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0.5, 5.0)
        self.sigma.setValue(1.0)
        self.sigma.setSingleStep(0.25)
        layout.addWidget(self.sigma)
        layout.addWidget(QLabel("Sharpening amount:"))
        self.amount = QDoubleSpinBox()
        self.amount.setRange(0.1, 3.0)
        self.amount.setValue(1.0)
        self.amount.setSingleStep(0.1)
        layout.addWidget(self.amount)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"sigma": self.sigma.value(), "amount": self.amount.value()}


class DauletControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Daulet — Image Enhancement</h3>"))
        layout.addWidget(QLabel("Operation:"))
        self.selector = QComboBox()
        layout.addWidget(self.selector)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        operations = {
            "Percentile Contrast Stretch": ContrastParamsWidget,
            "Histogram Equalization": EqualizationParamsWidget,
            "Unsharp Mask": SharpenParamsWidget,
        }
        for name, widget_type in operations.items():
            widget = widget_type()
            self.param_widgets[name] = widget
            self.stack.addWidget(widget)
            self.selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        self.selector.currentTextChanged.connect(self._select_params)
        self.apply_button.clicked.connect(self._apply)

    def _select_params(self, name: str):
        if name in self.param_widgets:
            self.stack.setCurrentWidget(self.param_widgets[name])

    def _apply(self):
        name = self.selector.currentText()
        params = self.param_widgets[name].get_params()
        params["operation"] = name
        self.process_requested.emit(params)


class DauletImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Daulet Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = DauletControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        manager = self._controls_widget.module_manager if self._controls_widget else None
        if manager is not None:
            manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            data = iio.imread(file_path)
            return True, data, {"name": file_path.rsplit("/", 1)[-1]}, None
        except Exception as exc:
            print(f"Could not load image {file_path}: {exc}")
            return False, None, {}, None

    @staticmethod
    def _limits(image: np.ndarray) -> tuple[float, float]:
        if np.issubdtype(image.dtype, np.integer):
            info = np.iinfo(image.dtype)
            return float(info.min), float(info.max)
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            return 0.0, 1.0
        lo, hi = float(finite.min()), float(finite.max())
        return (lo, hi) if hi > lo else (0.0, 1.0)

    @staticmethod
    def _spatial_channels(image: np.ndarray):
        """Yield processable channels; leave an RGBA alpha channel untouched."""
        if image.ndim == 2:
            yield None, image
        elif image.ndim == 3 and image.shape[-1] in (1, 3, 4):
            color_channels = image.shape[-1] - (1 if image.shape[-1] == 4 else 0)
            for channel in range(color_channels):
                yield channel, image[..., channel]
        else:
            raise ValueError(f"Expected a 2D or channel-last image, got shape {image.shape}")

    @staticmethod
    def _put_channel(output: np.ndarray, index, values: np.ndarray):
        if index is None:
            output[...] = values
        else:
            output[..., index] = values

    @classmethod
    def _contrast_stretch(cls, image: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
        output = image.astype(np.float64, copy=True)
        target_min, target_max = cls._limits(image)
        for index, channel in cls._spatial_channels(image):
            values = channel.astype(np.float64)
            finite = np.isfinite(values)
            if not finite.any():
                continue
            low, high = np.percentile(values[finite], [low_pct, high_pct])
            if high <= low:
                continue
            stretched = (values - low) * ((target_max - target_min) / (high - low)) + target_min
            cls._put_channel(output, index, np.clip(stretched, target_min, target_max))
        return cls._restore_dtype(output, image.dtype)

    @classmethod
    def _equalize(cls, image: np.ndarray) -> np.ndarray:
        output = image.astype(np.float64, copy=True)
        target_min, target_max = cls._limits(image)
        for index, channel in cls._spatial_channels(image):
            values = channel.astype(np.float64)
            finite = np.isfinite(values)
            if not finite.any():
                continue
            lo, hi = float(values[finite].min()), float(values[finite].max())
            if hi <= lo:
                continue
            # A 4096-bin CDF keeps the operation practical for both integer and float images.
            bins = 4096
            quantized = np.clip(((values[finite] - lo) / (hi - lo) * (bins - 1)).astype(np.int64), 0, bins - 1)
            counts = np.bincount(quantized, minlength=bins)
            cdf = counts.cumsum(dtype=np.float64)
            occupied = np.flatnonzero(counts)
            cdf_min = cdf[occupied[0]]
            denom = cdf[-1] - cdf_min
            if denom <= 0:
                continue
            lut = np.clip((cdf - cdf_min) / denom, 0.0, 1.0)
            mapped = target_min + lut[quantized] * (target_max - target_min)
            result = values.copy()
            result[finite] = mapped
            cls._put_channel(output, index, result)
        return cls._restore_dtype(output, image.dtype)

    @staticmethod
    def _gaussian_blur_2d(channel: np.ndarray, sigma: float) -> np.ndarray:
        radius = max(1, int(np.ceil(3.0 * sigma)))
        axis = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel_1d = np.exp(-(axis ** 2) / (2.0 * sigma ** 2))
        kernel_1d /= kernel_1d.sum()
        values = channel.astype(np.float64)
        # Separable convolution with reflected borders, implemented with NumPy only.
        padded = np.pad(values, ((0, 0), (radius, radius)), mode="reflect")
        horizontal = np.zeros_like(values)
        for offset, weight in enumerate(kernel_1d):
            horizontal += weight * padded[:, offset:offset + values.shape[1]]
        padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
        blurred = np.zeros_like(values)
        for offset, weight in enumerate(kernel_1d):
            blurred += weight * padded[offset:offset + values.shape[0], :]
        return blurred

    @classmethod
    def _unsharp_mask(cls, image: np.ndarray, sigma: float, amount: float) -> np.ndarray:
        output = image.astype(np.float64, copy=True)
        low, high = cls._limits(image)
        for index, channel in cls._spatial_channels(image):
            values = channel.astype(np.float64)
            blurred = cls._gaussian_blur_2d(values, sigma)
            sharpened = values + amount * (values - blurred)
            cls._put_channel(output, index, np.clip(sharpened, low, high))
        return cls._restore_dtype(output, image.dtype)

    @staticmethod
    def _restore_dtype(values: np.ndarray, dtype) -> np.ndarray:
        if np.issubdtype(dtype, np.integer):
            bounds = np.iinfo(dtype)
            values = np.rint(np.clip(values, bounds.min, bounds.max))
        return values.astype(dtype)

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        operation = params.get("operation")
        if operation == "Percentile Contrast Stretch":
            return self._contrast_stretch(
                image_data,
                float(params.get("low_percentile", 1.0)),
                float(params.get("high_percentile", 99.0)),
            )
        if operation == "Histogram Equalization":
            return self._equalize(image_data)
        if operation == "Unsharp Mask":
            return self._unsharp_mask(
                image_data,
                max(0.1, float(params.get("sigma", 1.0))),
                float(params.get("amount", 1.0)),
            )
        return image_data.copy()
