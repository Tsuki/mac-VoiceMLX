"""VoiceMLX 侧边栏 - 模型选择/下载/存储/语言"""
from enum import Enum
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QRadioButton, QButtonGroup, QProgressBar, QComboBox,
    QFrame
)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QPainter, QPainterPath

from voicemlx.ui.styles import (
    COLOR_PRIMARY, COLOR_PRIMARY_LIGHT, COLOR_PRIMARY_PRESSED,
    COLOR_SUCCESS, COLOR_WARNING, COLOR_ERROR,
    COLOR_SURFACE, COLOR_SURFACE_LIFTED, COLOR_BORDER, COLOR_BORDER_LIGHT,
    COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY, COLOR_TEXT_TERTIARY,
    font_title, font_heading, font_body, font_caption, font_small,
    SPACING_MEDIUM, SPACING_SMALL, SPACING_LARGE, SPACING_XL,
    BUTTON_HEIGHT, RADIUS_MEDIUM, RADIUS_SMALL,
    SHADOW_CARD
)


class ModelState(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    DOWNLOADED_NOT_LOADED = "downloaded_not_loaded"
    LOADING = "loading"
    LOADED = "loaded"


AVAILABLE_MODELS = {
    "qwen3-asr-0.6b": {
        "repo": "Qwen/Qwen3-ASR-0.6B",
        "size_mb": 971,
        "ram_gb": 8,
        "target": "8GB Mac",
        "default": True,
    },
    "qwen3-asr-1.7b": {
        "repo": "Qwen/Qwen3-ASR-1.7B",
        "size_mb": 2300,
        "ram_gb": 16,
        "target": "16GB Mac",
        "default": False,
    },
}

LANGUAGE_OPTIONS = [
    ("自动检测", "auto"),
    ("粤语", "yue"),
    ("中文普通话", "zh"),
    ("English", "en"),
    ("日本語", "ja"),
    ("한국어", "ko"),
]

OUTPUT_FORMAT_OPTIONS = [
    ("SRT (时间戳)", "srt"),
    ("TXT (纯文本)", "txt"),
    ("JSON", "json"),
]


class Sidebar(QWidget):
    model_selection_changed = Signal(str)
    language_changed = Signal(str)
    transcription_requested = Signal(str, str, str)
    download_requested = Signal(str)
    cancel_download_requested = Signal()
    load_model_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._current_model: str | None = None
        self._model_states: dict[str, ModelState] = {}
        self._selected_language: str = "auto"
        self._selected_output_format: str = "srt"
        self._download_progress: int = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(SPACING_LARGE, SPACING_XL, SPACING_LARGE, SPACING_LARGE)
        layout.setSpacing(SPACING_MEDIUM)

        # Logo区域
        self._create_header(layout)

        # 模型选择卡片
        self._create_model_card(layout)

        # 下载进度
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        self._progress_bar.setFixedHeight(3)
        self._progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {COLOR_SURFACE.name()};
                border: none;
                border-radius: 2px;
            }}
            QProgressBar::chunk {{
                background-color: {COLOR_PRIMARY.name()};
                border-radius: 2px;
            }}
        """)
        layout.addWidget(self._progress_bar)

        # 语言选择卡片
        self._create_language_card(layout)

        layout.addStretch()

        # 状态标签
        self._status_label = QLabel()
        self._status_label.setFont(font_caption())
        self._status_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status_label)

    def _create_header(self, parent_layout: QVBoxLayout) -> None:
        header = QWidget()
        header_layout = QVBoxLayout(header)
        header_layout.setSpacing(2)

        title = QLabel("VoiceMLX")
        title.setFont(font_heading())
        title.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY.name()}; font-weight: 600;")
        header_layout.addWidget(title)

        subtitle = QLabel("本地离线语音转录")
        subtitle.setFont(font_caption())
        subtitle.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")
        header_layout.addWidget(subtitle)

        parent_layout.addWidget(header)

    def _create_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: {RADIUS_MEDIUM}px;
            }}
        """)
        layout = QVBoxLayout(card)
        layout.setSpacing(SPACING_SMALL)

        title_label = QLabel(title)
        title_label.setFont(font_caption())
        title_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()}; text-transform: uppercase; letter-spacing: 0.5px;")
        layout.addWidget(title_label)

        return card, layout

    def _create_model_card(self, parent_layout: QVBoxLayout) -> None:
        card, layout = self._create_card("模型")

        self._model_group = QButtonGroup()

        for key, info in AVAILABLE_MODELS.items():
            self._model_states[key] = ModelState.NOT_DOWNLOADED

            btn = QRadioButton()
            btn.setProperty("model_key", key)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(f"""
                QRadioButton {{
                    spacing: {SPACING_SMALL}px;
                }}
                QRadioButton::indicator {{
                    width: 18px;
                    height: 18px;
                    border-radius: 9px;
                    border: 2px solid {COLOR_BORDER_LIGHT.name()};
                    background-color: transparent;
                }}
                QRadioButton::indicator:checked {{
                    border: 2px solid {COLOR_PRIMARY.name()};
                    background-color: {COLOR_PRIMARY.name()};
                }}
                QRadioButton::indicator:hover {{
                    border-color: {COLOR_PRIMARY.name()};
                }}
            """)

            if info["default"]:
                btn.setChecked(True)
                self._current_model = key

            btn.toggled.connect(
                lambda checked, k=key: self._on_model_toggled(k, checked)
            )
            self._model_group.addButton(btn)

            # 模型信息行
            model_row = QWidget()
            row_layout = QHBoxLayout(model_row)
            row_layout.setContentsMargins(0, 4, 0, 4)
            row_layout.setSpacing(SPACING_SMALL)

            btn_container = QWidget()
            btn_layout = QVBoxLayout(btn_container)
            btn_layout.setContentsMargins(0, 0, 0, 0)
            btn_layout.addWidget(btn)

            size_label = QLabel(f"{info['size_mb']}MB")
            size_label.setFont(font_caption())
            size_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")

            ram_label = QLabel(f"RAM {info['ram_gb']}GB")
            ram_label.setFont(font_caption())
            ram_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")

            target_label = QLabel(info["target"])
            target_label.setFont(font_caption())
            target_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")

            row_layout.addWidget(btn_container)
            row_layout.addWidget(target_label)
            row_layout.addStretch()
            row_layout.addWidget(size_label)
            row_layout.addWidget(ram_label)

            layout.addWidget(model_row)

        # 操作按钮
        self._model_action_btn = QPushButton("下载模型")
        self._model_action_btn.setFixedHeight(BUTTON_HEIGHT)
        self._model_action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._model_action_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLOR_PRIMARY.name()};
                color: {COLOR_TEXT_PRIMARY.name()};
                border: none;
                border-radius: {RADIUS_SMALL}px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {COLOR_PRIMARY_LIGHT.name()};
            }}
            QPushButton:pressed {{
                background-color: {COLOR_PRIMARY_PRESSED.name()};
            }}
            QPushButton:disabled {{
                background-color: {COLOR_SURFACE_LIFTED.name()};
                color: {COLOR_TEXT_TERTIARY.name()};
            }}
        """)
        self._model_action_btn.clicked.connect(self._on_action_clicked)
        layout.addWidget(self._model_action_btn)

        parent_layout.addWidget(card)

    def _create_language_card(self, parent_layout: QVBoxLayout) -> None:
        card, layout = self._create_card("语言")

        self._language_combo = QComboBox()
        self._language_combo.setFont(font_body())
        self._language_combo.setFixedHeight(BUTTON_HEIGHT)
        self._language_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: {COLOR_SURFACE_LIFTED.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: {RADIUS_SMALL}px;
                padding: 0 12px;
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
            QComboBox:hover {{
                border-color: {COLOR_BORDER_LIGHT.name()};
            }}
            QComboBox::dropDown {{
                border: none;
                width: 30px;
            }}
            QComboBox::downArrow {{
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid {COLOR_TEXT_SECONDARY.name()};
                margin-right: 10px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                selection-background-color: {COLOR_PRIMARY.name()};
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
        """)
        for label, value in LANGUAGE_OPTIONS:
            self._language_combo.addItem(label, value)

        self._language_combo.currentIndexChanged.connect(
            lambda: self.language_changed.emit(self._selected_language)
        )
        layout.addWidget(self._language_combo)

        parent_layout.addWidget(card)

    def _create_output_format_card(self, parent_layout: QVBoxLayout) -> None:
        card, layout = self._create_card("输出格式")

        self._output_format_combo = QComboBox()
        self._output_format_combo.setFont(font_body())
        self._output_format_combo.setFixedHeight(BUTTON_HEIGHT)
        self._output_format_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: {COLOR_SURFACE_LIFTED.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: {RADIUS_SMALL}px;
                padding: 0 12px;
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
            QComboBox:hover {{
                border-color: {COLOR_BORDER_LIGHT.name()};
            }}
            QComboBox::dropDown {{
                border: none;
                width: 30px;
            }}
            QComboBox::downArrow {{
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid {COLOR_TEXT_SECONDARY.name()};
                margin-right: 10px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                selection-background-color: {COLOR_PRIMARY.name()};
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
        """)
        for label, value in OUTPUT_FORMAT_OPTIONS:
            self._output_format_combo.addItem(label, value)

        self._output_format_combo.currentIndexChanged.connect(
            lambda: setattr(self, "_selected_output_format", self._output_format_combo.currentData())
        )
        layout.addWidget(self._output_format_combo)

        parent_layout.addWidget(card)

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
            btn.setText("加载模型")
            btn.setEnabled(True)
            self._progress_bar.setVisible(False)
        elif state == ModelState.LOADING:
            btn.setText("初始化...")
            btn.setEnabled(False)
            self._progress_bar.setVisible(True)
        elif state == ModelState.LOADED:
            btn.setText("已加载 ✓")
            btn.setEnabled(False)
            self._progress_bar.setVisible(False)

    def update_download_progress(self, received: int, total: int) -> None:
        self._download_progress = int(received / total * 100)
        self._progress_bar.setValue(self._download_progress)

    def set_model_state(self, model_key: str, state: ModelState) -> None:
        self._model_states[model_key] = state
        self._update_action_button()

    def set_storage_info(self, used_mb: float) -> None:
        self._status_label.setText(f"已用空间: {used_mb:.1f} MB")

    def handle_file_selected(self, file_path: str) -> None:
        self._status_label.setText(f"已选择: {Path(file_path).name}")

    def get_selected_language(self) -> str:
        return self._language_combo.currentData()

    def get_selected_output_format(self) -> str:
        return self._selected_output_format
