"""CPU-first UI for the separate in-project generative-model engine."""
from __future__ import annotations

import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget,
)
from engine.generative import GenerativeEngine, GenerativeModelError


class ImageGenerationWorker(QObject):
    status = Signal(str)
    completed = Signal(str, float)
    failed = Signal(str)
    done = Signal()

    def __init__(self, engine, model_path, prompt, output_path, options):
        super().__init__()
        self.engine = engine
        self.model_path = Path(model_path)
        self.prompt = prompt
        self.output_path = Path(output_path)
        self.options = options
        self.stop_event = threading.Event()

    def cancel(self):
        self.stop_event.set()

    @Slot()
    def run(self):
        started = time.perf_counter()
        english = self.options.get("language") == "en"
        try:
            self.status.emit(
                ("Checking image model and runtime (CPU + AMD Vulkan)…" if english else
                 "Проверка модели генерации и runtime (CPU + AMD Vulkan)…")
                if self.options.get("use_vulkan") else
                ("Checking image model and runtime (CPU)…" if english else
                 "Проверка модели генерации и runtime (CPU)…")
            )
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            engine_options = {key: value for key, value in self.options.items() if key != "language"}
            self.engine.generate(
                self.model_path, self.prompt, self.output_path,
                progress=self.status.emit, cancelled=self.stop_event.is_set,
                **engine_options,
            )
            if self.stop_event.is_set():
                raise RuntimeError("Генерация отменена пользователем.")
            if not self.output_path.is_file() or self.output_path.stat().st_size == 0:
                raise RuntimeError("Движок не создал файл изображения.")
            self.completed.emit(str(self.output_path), time.perf_counter() - started)
        except Exception as exc:
            logging.getLogger(__name__).exception("Image generation failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.done.emit()


class ImageGenerationPage(QWidget):
    """Image generation tab backed by the independent generative engine."""
    status_changed = Signal(str)

    def __init__(self, settings, project_root, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.language = settings.value("language", "ru", type=str)
        if self.language not in ("ru", "en"):
            self.language = "ru"
        self.project_root = Path(project_root).resolve()
        self.engine = GenerativeEngine(self.project_root)
        self.thread = None
        self.worker = None
        self.output_path = None

        layout = QVBoxLayout(self)
        form = QFormLayout()
        model_row = QHBoxLayout()
        detected = self.engine.find_image_model()
        remembered = settings.value("image_model_path", "", type=str)
        initial_model = remembered if remembered and Path(remembered).is_file() else str(detected or "")
        self.model_path = QLineEdit(initial_model)
        self.model_path.setPlaceholderText("Путь к модели генерации (.gguf, .safetensors, .ckpt)")
        self.model_path.editingFinished.connect(lambda: self._sync_model_controls(self.model_path.text().strip()))
        self.choose_model_button = QPushButton()
        self.choose_model_button.clicked.connect(self.choose_model)
        model_row.addWidget(self.model_path, 1)
        model_row.addWidget(self.choose_model_button)
        self.model_form_label = QLabel()
        form.addRow(self.model_form_label, model_row)

        self.prompt = QPlainTextEdit()
        self.prompt.setMaximumHeight(90)
        self.prompt.setPlaceholderText("Опишите изображение. Например: a red fox in a snowy forest, cinematic lighting")
        self.prompt_form_label = QLabel()
        form.addRow(self.prompt_form_label, self.prompt)
        self.negative_prompt = QLineEdit()
        self.negative_prompt.setPlaceholderText("Необязательный negative prompt")
        self.negative_form_label = QLabel()
        form.addRow(self.negative_form_label, self.negative_prompt)

        options = QHBoxLayout()
        self.width = self._spin(64, 2048, 512, 64)
        self.height = self._spin(64, 2048, 512, 64)
        self.steps = self._spin(1, 150, 20, 1)
        self.seed = self._spin(-1, 2147483647, -1, 1)
        self.option_labels = [QLabel() for _ in range(4)]
        for label, control in zip(self.option_labels, (self.width, self.height, self.steps, self.seed)):
            options.addWidget(label)
            options.addWidget(control)
        self.parameters_form_label = QLabel()
        form.addRow(self.parameters_form_label, options)
        self._selected_architecture = None
        if initial_model:
            self._sync_model_controls(initial_model)
        layout.addLayout(form)

        action_row = QHBoxLayout()
        self.generate_button = QPushButton()
        self.generate_button.clicked.connect(self.generate)
        self.cancel_button = QPushButton()
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_generation)
        self.open_output_button = QPushButton()
        self.open_output_button.clicked.connect(self.open_output)
        action_row.addWidget(self.generate_button)
        action_row.addWidget(self.cancel_button)
        action_row.addWidget(self.open_output_button)
        layout.addLayout(action_row)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(260)
        self.preview.setStyleSheet("QLabel { background: rgba(12, 15, 21, 175); color: white; border: 1px solid rgba(255,255,255,55); }")
        layout.addWidget(self.preview, 1)
        self.apply_language()

    @staticmethod
    def _spin(minimum, maximum, value, step):
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        control.setSingleStep(step)
        return control

    def choose_model(self):
        current_text = self.model_path.text().strip()
        current = Path(current_text).expanduser() if current_text else self.engine.models_dir
        start_dir = str(current if current.is_dir() else current.parent)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose image-generation model" if self.language == "en" else "Выберите модель генерации изображений",
            start_dir,
            ("Image models (*.gguf *.safetensors *.ckpt);;All files (*.*)" if self.language == "en" else
             "Модели изображений (*.gguf *.safetensors *.ckpt);;Все файлы (*.*)"),
        )
        if path:
            self.model_path.setText(path)
            self.settings.setValue("image_model_path", path)
            self._sync_model_controls(path)

    def _sync_model_controls(self, model_path):
        """Keep UI defaults aligned with the selected diffusion family."""
        try:
            info = self.engine.inspect_model(model_path)
        except (GenerativeModelError, OSError, ValueError):
            return
        self._selected_architecture = info.architecture
        is_flux3 = info.architecture == "flux3"
        is_anima_turbo = info.architecture == "anima" and "turbo" in info.path.name.casefold()
        self.steps.setEnabled(not is_flux3)
        if is_flux3:
            self.steps.setValue(16)
            self.negative_prompt.setEnabled(False)
            self.negative_prompt.setPlaceholderText(
                "FLUX.3 Klein distilled: CFG 1.0; negative prompt is not used"
                if self.language == "en" else
                "FLUX.3 Klein distilled: CFG 1.0, negative prompt не используется"
            )
        elif is_anima_turbo:
            self.steps.setValue(8)
            self.negative_prompt.setEnabled(False)
            self.negative_prompt.setPlaceholderText(
                "Anima Turbo (CFG 1.0): 8 steps recommended; negative prompt is not used"
                if self.language == "en" else
                "Anima Turbo (CFG 1.0): рекомендуется 8 шагов, negative prompt не используется"
            )
        else:
            self.negative_prompt.setEnabled(True)
            self.negative_prompt.setPlaceholderText(
                "Optional negative prompt" if self.language == "en" else "Необязательный negative prompt"
            )

    def set_language(self, language):
        if language not in ("ru", "en"):
            return
        self.language = language
        self.apply_language()

    def apply_language(self):
        en = self.language == "en"
        self.model_form_label.setText("Model:" if en else "Модель:")
        self.model_path.setPlaceholderText(
            "Path to image model (.gguf, .safetensors, .ckpt)" if en else
            "Путь к модели генерации (.gguf, .safetensors, .ckpt)"
        )
        self.choose_model_button.setText("Choose model…" if en else "Выбрать модель…")
        self.prompt_form_label.setText("Prompt:" if en else "Промпт:")
        self.prompt.setPlaceholderText(
            "Describe the image. For example: a red fox in a snowy forest, cinematic lighting" if en else
            "Опишите изображение. Например: a red fox in a snowy forest, cinematic lighting"
        )
        self.negative_form_label.setText("Negative prompt:" if en else "Исключить:")
        self.parameters_form_label.setText("Parameters:" if en else "Параметры:")
        for label, text in zip(self.option_labels, (
            ("Width", "Height", "Steps", "Seed (-1 = random)") if en else
            ("Ширина", "Высота", "Шаги", "Seed (-1 — случайный)")
        )):
            label.setText(text)
        self.generate_button.setText("Generate image" if en else "Сгенерировать изображение")
        self.cancel_button.setText("Stop" if en else "Остановить")
        self.open_output_button.setText("Open result…" if en else "Открыть результат…")
        if self.output_path is None:
            self.preview.setText("The generated image will appear here" if en else "Здесь появится готовое изображение")
        else:
            self.show_image()
        if self._selected_architecture == "flux3":
            self.negative_prompt.setPlaceholderText(
                "FLUX.3 Klein distilled: CFG 1.0; negative prompt is not used" if en else
                "FLUX.3 Klein distilled: CFG 1.0, negative prompt не используется"
            )
        elif self._selected_architecture == "anima" and not self.negative_prompt.isEnabled():
            self.negative_prompt.setPlaceholderText(
                "Anima Turbo (CFG 1.0): 8 steps recommended; negative prompt is not used" if en else
                "Anima Turbo (CFG 1.0): рекомендуется 8 шагов, negative prompt не используется"
            )
        elif self.negative_prompt.isEnabled():
            self.negative_prompt.setPlaceholderText("Optional negative prompt" if en else "Необязательный negative prompt")
        if self.thread is None:
            backend = "AMD Vulkan + CPU" if self.settings.value("image_vulkan_enabled", False, type=bool) else "CPU"
            model = self.model_path.text().strip() or ("not found in " if en else "не найдена в ") + str(self.engine.models_dir)
            self.status_label.setText(
                f"Separate image-generation engine · {backend}. Model: {model}. No external executable selection is required."
                if en else
                f"Отдельный движок генерации · {backend}. Модель: {model}. Выбирать внешний исполняемый файл не требуется."
            )

    @staticmethod
    def _build_output_path(output_dir: Path, model_path: Path) -> Path:
        raw_name = model_path.stem.strip()
        safe_name = re.sub(r"[^0-9A-Za-zА-Яа-яЁё._-]+", "_", raw_name).strip("._-")
        if not safe_name:
            safe_name = "image"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = f"{secrets.randbelow(10000):04d}"
        candidate = output_dir / f"{safe_name}_{stamp}_{suffix}.png"
        while candidate.exists():
            suffix = f"{secrets.randbelow(10000):04d}"
            candidate = output_dir / f"{safe_name}_{stamp}_{suffix}.png"
        return candidate

    def generate(self):
        if self.thread is not None:
            return
        model = Path(self.model_path.text().strip().strip('"')).expanduser()
        prompt = self.prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "No prompt" if self.language == "en" else "Нет промпта",
                                "Describe the image first." if self.language == "en" else "Сначала опишите изображение.")
            return
        try:
            self.engine.inspect_model(model)
        except GenerativeModelError as exc:
            QMessageBox.warning(self, "Unsupported model" if self.language == "en" else "Модель не подходит", str(exc))
            return
        self.settings.setValue("image_model_path", str(model.resolve()))
        output_dir = self.project_root / "generated_images"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = self._build_output_path(output_dir, model)
        options = {
            "negative_prompt": self.negative_prompt.text(),
            "width": self.width.value(), "height": self.height.value(),
            "steps": self.steps.value(), "seed": self.seed.value(),
            # Let stable-diffusion.cpp select physical cores (threads=0).
            "threads": 0,
            "use_vulkan": self.settings.value("image_vulkan_enabled", False, type=bool),
            "language": self.language,
        }
        self.generate_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status_label.setText("Checking model and its components…" if self.language == "en" else "Движок проверяет модель и её компоненты…")
        self.status_changed.emit(self.status_label.text())
        self.thread = QThread(self)
        self.worker = ImageGenerationWorker(self.engine, model.resolve(), prompt, output, options)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.status.connect(self.status_label.setText, Qt.ConnectionType.QueuedConnection)
        self.worker.completed.connect(self.generation_completed, Qt.ConnectionType.QueuedConnection)
        self.worker.failed.connect(self.generation_failed, Qt.ConnectionType.QueuedConnection)
        self.worker.done.connect(self.thread.quit)
        self.worker.done.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.generation_finished, Qt.ConnectionType.QueuedConnection)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    @Slot(str, float)
    def generation_completed(self, path, elapsed):
        self.output_path = Path(path)
        self.show_image()
        self.status_label.setText(
            f"Completed in {elapsed:.1f} s · {path}" if self.language == "en" else
            f"Готово за {elapsed:.1f} с · {path}"
        )
        self.status_changed.emit(self.status_label.text())

    @Slot(str)
    def generation_failed(self, message):
        cancelled = "отменена пользователем" in message.casefold() or "cancelled by user" in message.casefold()
        self.status_label.setText(
            ("Generation stopped." if cancelled else "Generation failed. See Console / Logs for details.")
            if self.language == "en" else
            ("Генерация остановлена." if cancelled else "Ошибка генерации. Подробности — в Консоли / Логи.")
        )
        self.status_changed.emit(self.status_label.text())
        if not cancelled:
            QMessageBox.critical(self, "Image generation error" if self.language == "en" else "Ошибка генерации изображения", message)

    def cancel_generation(self):
        if self.worker is not None:
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Stopping generation…" if self.language == "en" else "Остановка генерации…")
            self.worker.cancel()

    @Slot()
    def generation_finished(self):
        self.thread = None
        self.worker = None
        self.generate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

    def shutdown(self):
        """Request cancellation before the owning window is destroyed."""
        if self.worker is not None and self.thread is not None and self.thread.isRunning():
            self.worker.cancel()
            self.thread.quit()
            self.thread.wait(7000)

    def show_image(self):
        if not self.output_path:
            return
        pixmap = QPixmap(str(self.output_path))
        if pixmap.isNull():
            self.preview.setText(
                f"Image saved: {self.output_path}" if self.language == "en" else
                f"Изображение сохранено: {self.output_path}"
            )
            return
        self.preview.setPixmap(pixmap.scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.output_path:
            self.show_image()

    def open_output(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image" if self.language == "en" else "Открыть изображение",
            str(self.project_root / "generated_images"),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)" if self.language == "en" else
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if path:
            self.output_path = Path(path)
            self.show_image()
