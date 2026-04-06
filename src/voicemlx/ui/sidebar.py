"""VoiceMLX 侧边栏 - 模型选择/下载/存储/语言"""
from enum import Enum
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QRadioButton, QButtonGroup, QProgressBar, QComboBox,
    QGroupBox, QFrame
)
from PySide6.QtCore import Signal, Qt

from voicemlx.ui.styles import (
    COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING, COLOR_ERROR,
    COLOR_SURFACE, COLOR_BORDER, COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY,
    font_title, font_body, font_caption, SPACING_MEDIUM, SPACING_SMALL,
    BUTTON_HEIGHT
)


class ModelState(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    DOWNLOADED_NOT_LOADED = "downloaded_not_loaded"
    LOADING = "loading"
    LOADED = "loaded"


AVAILABLE_MODELS = {
    "qwen3-asr-0.6b-4bit": {
        "repo": "mlx-community/Qwen3-ASR-0.6B-4bit",
        "size_mb": 400,
        "ram_gb": 6,
        "target": "8GB Mac / 快速原型",
        "default": False,
    },
    "qwen3-asr-1.7b-4bit": {
        "repo": "mlx-community/Qwen3-ASR-1.7B-4bit",
        "size_mb": 1000,
        "ram_gb": 12,
        "target": "16GB Mac / 生产环境",
        "default": True,
    },
}

LANGUAGE_OPTIONS = [
    ("自动检测", "auto"),
    ("粤语 (香港/广东)", "yue"),
    ("中文普通话", "zh"),
    ("English", "en"),
    ("日本語", "ja"),
    ("한국어", "ko"),
]


class Sidebar(QWidget):
    # 信号
    model_selection_changed = Signal(str)  # model_key
    language_changed = Signal(str)  # language_code
    transcription_requested = Signal(str, str)  # file_path, language
    download_requested = Signal(str)  # model_key
    cancel_download_requested = Signal()
    load_model_requested = Signal(str)  # model_key

    def __init__(self) -> None:
        super().__init__()
        self._current_model: str | None = None
        self._model_states: dict[str, ModelState] = {}
        self._selected_language: str = "auto"
        self._download_progress: int = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 20, 16, 20)
        layout.setSpacing(SPACING_MEDIUM)

        # 标题
        title = QLabel("VoiceMLX")
        title.setFont(font_title())
        title.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY.name()};")
        layout.addWidget(title)

        # 模型选择
        layout.addWidget(self._create_model_group())

        # 下载进度
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedHeight(4)
        layout.addWidget(self._progress_bar)

        # 存储信息
        layout.addWidget(self._create_storage_info())

        # 语言选择
        layout.addWidget(self._create_language_group())

        layout.addStretch()

        # 状态标签
        self._status_label = QLabel()
        self._status_label.setFont(font_caption())
        self._status_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
        layout.addWidget(self._status_label)

    def _create_model_group(self) -> QGroupBox:
        group = QGroupBox("模型选择")
        group.setStyleSheet(f"""
            QGroupBox {{
                font-weight: 500;
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: 8px;
                margin-top: 8px;
                background-color: {COLOR_SURFACE.name()};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }}
        """)
        layout = QVBoxLayout(group)
        layout.setSpacing(4)

        self._model_group = QButtonGroup()

        for key, info in AVAILABLE_MODELS.items():
            self._model_states[key] = ModelState.NOT_DOWNLOADED

            btn = QRadioButton(f"{key.split('-')[2].upper()} ({info['size_mb']}MB)")
            btn.setFont(font_body())
            btn.setProperty("model_key", key)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

            if info["default"]:
                btn.setChecked(True)
                self._current_model = key

            btn.toggled.connect(
                lambda checked, k=key: self._on_model_toggled(k, checked)
            )
            self._model_group.addButton(btn)
            layout.addWidget(btn)

            # 目标说明
            target_label = QLabel(info["target"])
            target_label.setFont(font_caption())
            target_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
            layout.addWidget(target_label)

        # 操作按钮
        self._model_action_btn = QPushButton("下载")
        self._model_action_btn.setFixedHeight(BUTTON_HEIGHT)
        self._model_action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._model_action_btn.clicked.connect(self._on_action_clicked)
        layout.addWidget(self._model_action_btn)

        return group

    def _create_storage_info(self) -> QWidget:
        frame = QFrame()
        frame.setStyleSheet(f"""
            background-color: {COLOR_SURFACE.name()};
            border: 1px solid {COLOR_BORDER.name()};
            border-radius: 8px;
            padding: 8px;
        """)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 8, 12, 8)

        self._storage_label = QLabel("已用空间: 计算中...")
        self._storage_label.setFont(font_caption())
        self._storage_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
        layout.addWidget(self._storage_label)

        return frame

    def _create_language_group(self) -> QGroupBox:
        group = QGroupBox("语言")
        group.setStyleSheet(f"""
            QGroupBox {{
                font-weight: 500;
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: 8px;
                margin-top: 8px;
                background-color: {COLOR_SURFACE.name()};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }}
        """)

        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 16, 12, 12)

        self._language_combo = QComboBox()
        self._language_combo.setFont(font_body())
        self._language_combo.setFixedHeight(BUTTON_HEIGHT)
        for label, value in LANGUAGE_OPTIONS:
            self._language_combo.addItem(label, value)

        self._language_combo.currentIndexChanged.connect(
            lambda: self.language_changed.emit(self._selected_language)
        )
        layout.addWidget(self._language_combo)

        return group

    def _on_model_toggled(self, key: str, checked: bool) -> None:
        if checked:
            self._current_model = key
            self.model_selection_changed.emit(key)
            self._update_action_button()

    def _on_action_clicked(self) -> None:
        if self._current_model is None:
            return

        state = self._model_states[self._current_model]

        if state == ModelState.NOT_DOWNLOADED:
            self.download_requested.emit(self._current_model)
        elif state == ModelState.DOWNLOADING:
            self.cancel_download_requested.emit()
        elif state == ModelState.DOWNLOADED_NOT_LOADED:
            self.load_model_requested.emit(self._current_model)
        elif state == ModelState.LOADING:
            pass
        elif state == ModelState.LOADED:
            self._status_label.setText("当前使用中")

    def _update_action_button(self) -> None:
        if self._current_model is None:
            return

        state = self._model_states[self._current_model]
        btn = self._model_action_btn

        if state == ModelState.NOT_DOWNLOADED:
            info = AVAILABLE_MODELS[self._current_model]
            btn.setText(f"下载 ({info['size_mb']}MB)")
            btn.setEnabled(True)
            self._progress_bar.setVisible(False)
        elif state == ModelState.DOWNLOADING:
            btn.setText("取消")
            btn.setEnabled(True)
            self._progress_bar.setVisible(True)
        elif state == ModelState.DOWNLOADED_NOT_LOADED:
            btn.setText("加载")
            btn.setEnabled(True)
            self._progress_bar.setVisible(False)
        elif state == ModelState.LOADING:
            btn.setText("初始化...")
            btn.setEnabled(False)
            self._progress_bar.setVisible(True)
        elif state == ModelState.LOADED:
            btn.setText("当前使用 ✓")
            btn.setEnabled(False)
            self._progress_bar.setVisible(False)

    def update_download_progress(self, received: int, total: int) -> None:
        self._download_progress = int(received / total * 100)
        self._progress_bar.setValue(self._download_progress)

    def set_model_state(self, model_key: str, state: ModelState) -> None:
        self._model_states[model_key] = state
        self._update_action_button()

    def set_storage_info(self, used_mb: float) -> None:
        self._storage_label.setText(f"已用空间: {used_mb:.1f} MB")

    def handle_file_selected(self, file_path: str) -> None:
        self._status_label.setText(f"已选择: {Path(file_path).name}")

    def get_selected_language(self) -> str:
        return self._language_combo.currentData()
