import os
import importlib
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget
from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore
class ModuleManager(QObject):
    module_activated = Signal(str, QWidget)
    image_loaded_and_processed = Signal(object, dict, str)
    clear_viewer_requested = Signal()
    def __init__(self, parent=None):
        super().__init__(parent)
        self._modules: dict[str, IImageModule] = {}
        self._active_module: IImageModule = None
        self._load_modules_from_directory("modules")
    def _load_modules_from_directory(self, path):
        print("Loading modules from repository")
        for item in os.listdir(path):
            print(item)
            module_path = os.path.join(path, item)
            if os.path.isdir(module_path) and not item.startswith('__'):
                try:
                    module_name = item
                    module_file_name = (
                        f"{item.replace('-', '_')}_module"
                    )
                    module_import_path = (
                        f"{path}.{module_name}.{module_file_name}"
                    )
                    print("Importing:", module_import_path)
                    module_spec = importlib.util.find_spec(
                        module_import_path
                    )
                    if module_spec:
                        module = importlib.util.module_from_spec(
                            module_spec
                        )
                        module_spec.loader.exec_module(module)
                        for attr_name in dir(module):
                            attr = getattr(module, attr_name)
                            if (
                                isinstance(attr, type)
                                and issubclass(attr, IImageModule)
                                and attr is not IImageModule
                            ):
                                module_instance = attr()
                                self.register_module(module_instance)
                                print(
                                    f"Loaded module: "
                                    f"{module_instance.get_name()}"
                                )
                                break
                except Exception as e:
                    print(
                        f"Could not load module {item}: {e}"
                    )
    def register_module(self, module: IImageModule):
        if module.get_name() in self._modules:
            print(
                f"Warning: Module '{module.get_name()}' "
                "already registered. Overwriting."
            )
        self._modules[module.get_name()] = module
    def get_module_names(self) -> list[str]:
        return list(self._modules.keys())
    def get_module_by_name(self, name: str) -> IImageModule:
        return self._modules.get(name)
    def activate_module(self, module_name: str):
        module = self.get_module_by_name(module_name)
        if module:
            self._active_module = module
            control_widget = module.create_control_widget(
                module_manager=self
            )
            self.module_activated.emit(
                module_name,
                control_widget
            )
            print(f"Module '{module_name}' activated.")
        else:
            print(f"Module '{module_name}' not found.")
    def get_active_module(self) -> IImageModule:
        return self._active_module
    def load_and_process_image(self, file_path: str):
        if not self._active_module:
            print("No active module to load image.")
            return
        try:
            success, image_data, metadata, session_id = (
                self._active_module.load_image(file_path)
            )
            if success:
                self.clear_viewer_requested.emit()
                ImageDataStore().set_image(
                    image_data,
                    metadata,
                    session_id
                )
                original_meta = metadata.copy()
                original_meta['layer_name'] = 'Original'
                self.image_loaded_and_processed.emit(
                    image_data,
                    original_meta,
                    session_id
                )
                print("Original image loaded successfully.")
            else:
                print(
                    f"Failed to load image with active module "
                    f"{self._active_module.get_name()}"
                )
        except Exception as e:
            print(
                f"Error loading image with module "
                f"{self._active_module.get_name()}: {e}"
            )
    def apply_processing_to_current_image(self, params: dict = None):
        print("\n--- PROCESSING STARTED ---")
        print("Parameters:", params)
        if not self._active_module:
            print("No active module for processing.")
            return
        current_data, current_meta, current_session_id = (
            ImageDataStore().get_image()
        )
        if current_data is None:
            print("No image loaded to process.")
            return
        try:
            # Always process from the original image
            processed_data = self._active_module.process_image(
                current_data.copy(),
                current_meta.copy(),
                params
            )
            print("Processing completed.")
            print("Original shape:", current_data.shape)
            print("Processed shape:", processed_data.shape)
            print("Processed dtype:", processed_data.dtype)
            print("Processed min:", processed_data.min())
            print("Processed max:", processed_data.max())
            # Prepare processed image metadata
            processed_meta = current_meta.copy()
            processed_meta['layer_name'] = 'Processed'
            # Send result to Napari
            self.image_loaded_and_processed.emit(
                processed_data,
                processed_meta,
                current_session_id
            )
            print("Processed image sent to viewer.")
            print("--- PROCESSING FINISHED ---\n")
        except Exception as e:
            print(
                f"Error processing image with module "
                f"{self._active_module.get_name()}: {e}"
            )