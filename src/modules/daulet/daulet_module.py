


from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
import imageio.v3 as iio
import numpy as np

from modules.i_image_module import IImageModule


class BaseParamsWidget(QWidget):
    def get_params(self) -> dict:
        raise NotImplementedError


class UnsharpMaskParamsWidget(BaseParamsWidget):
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
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Daulet — Unsharp Masking</h3>"))
        self.params_widget = UnsharpMaskParamsWidget()
        layout.addWidget(self.params_widget)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)
        self.apply_button.clicked.connect(self._apply)

    def _apply(self):
        params = self.params_widget.get_params()
        params["operation"] = "Unsharp Mask"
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
        if params.get("operation") != "Unsharp Mask":
            return image_data.copy()
        return self._unsharp_mask(
            image_data,
            max(0.1, float(params.get("sigma", 1.0))),
            float(params.get("amount", 1.0)),
        )
