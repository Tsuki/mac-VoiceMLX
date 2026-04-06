"""VoiceMLX 拖放区域"""
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QPushButton, QFileDialog
)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPainter, QPainterPath

from voicemlx.ui.styles import (
    COLOR_PRIMARY, COLOR_PRIMARY_LIGHT, COLOR_ERROR,
    COLOR_BORDER, COLOR_BORDER_LIGHT,
    COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY, COLOR_TEXT_TERTIARY,
    COLOR_SURFACE, COLOR_SURFACE_LIFTED,
    font_heading, font_body, font_caption, font_small,
    SPACING_MEDIUM, SPACING_LARGE, SPACING_SMALL,
    DROP_ZONE_MIN_HEIGHT, BUTTON_HEIGHT, BUTTON_HEIGHT_SM,
    RADIUS_MEDIUM, RADIUS_SMALL, RADIUS_LARGE
)


SUPPORTED_EXTENSIONS = {".wav", ".m4a", ".mp3", ".flac", ".ogg"}


class DropZone(QWidget):
    file_selected = Signal(str)
    transcription_completed = Signal(dict)
    transcription_requested = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._current_file: str | None = None
        self._file_info: dict | None = None
        self._is_dragging: bool = False

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING_MEDIUM)

        # 拖放区域
        self._drop_frame = QFrame()
        self._drop_frame.setFixedHeight(DROP_ZONE_MIN_HEIGHT)
        self._drop_frame.setAcceptDrops(True)
        self._update_drop_frame_style("default")

        drop_layout = QVBoxLayout(self._drop_frame)
        drop_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.setSpacing(SPACING_SMALL)

        # 图标
        self._drop_icon = QLabel()
        self._drop_icon.setFixedSize(56, 56)
        self._drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_icon.setText("🎙")
        self._drop_icon.setStyleSheet("font-size: 42px;")
        drop_layout.addWidget(self._drop_icon)

        # 主文本
        self._drop_label = QLabel("拖放音频文件至此")
        self._drop_label.setFont(font_heading())
        self._drop_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY.name()};")
        self._drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self._drop_label)

        # 副文本
        self._drop_sublabel = QLabel("或点击下方按钮选择文件")
        self._drop_sublabel.setFont(font_caption())
        self._drop_sublabel.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")
        self._drop_sublabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self._drop_sublabel)

        # 支持格式标签
        formats_label = QLabel("支持 WAV, M4A, MP3, FLAC, OGG")
        formats_label.setFont(font_small())
        formats_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")
        formats_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(formats_label)

        self._drop_frame.mousePressEvent = lambda e: self._open_file_dialog()

        layout.addWidget(self._drop_frame)

        # 文件信息卡片
        self._file_card = QFrame()
        self._file_card.setVisible(False)
        self._file_card.setStyleSheet(f"""
            QFrame {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: {RADIUS_MEDIUM}px;
                padding: {SPACING_MEDIUM}px;
            }}
        """)
        file_layout = QHBoxLayout(self._file_card)
        file_layout.setSpacing(SPACING_MEDIUM)

        self._file_icon = QLabel("📄")
        self._file_icon.setStyleSheet("font-size: 24px;")
        file_layout.addWidget(self._file_icon)

        file_info_layout = QVBoxLayout()
        file_info_layout.setSpacing(2)

        self._file_name_label = QLabel()
        self._file_name_label.setFont(font_body())
        self._file_name_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY.name()};")
        file_info_layout.addWidget(self._file_name_label)

        self._file_size_label = QLabel()
        self._file_size_label.setFont(font_caption())
        self._file_size_label.setStyleSheet(f"color: {COLOR_TEXT_TERTIARY.name()};")
        file_info_layout.addWidget(self._file_size_label)

        file_layout.addLayout(file_info_layout)
        file_layout.addStretch()

        layout.addWidget(self._file_card)

        # 操作按钮
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(SPACING_SMALL)

        self._select_btn = QPushButton("选择文件")
        self._select_btn.setFixedHeight(BUTTON_HEIGHT)
        self._select_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._select_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLOR_SURFACE_LIFTED.name()};
                color: {COLOR_TEXT_PRIMARY.name()};
                border: 1px solid {COLOR_BORDER_LIGHT.name()};
                border-radius: {RADIUS_SMALL}px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {COLOR_BORDER.name()};
            }}
            QPushButton:pressed {{
                background-color: {COLOR_BORDER_LIGHT.name()};
            }}
        """)
        self._select_btn.clicked.connect(self._open_file_dialog)
        btn_layout.addWidget(self._select_btn)

        self._transcribe_btn = QPushButton("开始转录")
        self._transcribe_btn.setFixedHeight(BUTTON_HEIGHT)
        self._transcribe_btn.setEnabled(False)
        self._transcribe_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._transcribe_btn.setStyleSheet(f"""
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
                background-color: #0056B3;
            }}
            QPushButton:disabled {{
                background-color: {COLOR_SURFACE_LIFTED.name()};
                color: {COLOR_TEXT_TERTIARY.name()};
            }}
        """)
        self._transcribe_btn.clicked.connect(self._on_transcribe_clicked)
        btn_layout.addWidget(self._transcribe_btn)

        layout.addLayout(btn_layout)
        layout.addStretch()

    def _update_drop_frame_style(self, state: str = "default") -> None:
        if state == "hover" or self._is_dragging:
            style = f"""
                QFrame {{
                    border: 2px solid {COLOR_PRIMARY.name()};
                    border-radius: {RADIUS_LARGE}px;
                    background-color: rgba(0, 122, 255, 0.08);
                }}
            """
        elif state == "error":
            style = f"""
                QFrame {{
                    border: 2px solid {COLOR_ERROR.name()};
                    border-radius: {RADIUS_LARGE}px;
                    background-color: rgba(255, 69, 58, 0.08);
                }}
            """
        else:
            style = f"""
                QFrame {{
                    border: 2px dashed {COLOR_BORDER_LIGHT.name()};
                    border-radius: {RADIUS_LARGE}px;
                    background-color: {COLOR_SURFACE.name()};
                }}
            """
        self._drop_frame.setStyleSheet(style)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._is_dragging = True
            event.acceptProposedAction()
            self._update_drop_frame_style("hover")

    def dragLeaveEvent(self, event) -> None:
        self._is_dragging = False
        self._update_drop_frame_style("default")

    def dropEvent(self, event: QDropEvent) -> None:
        event.acceptProposedAction()
        self._is_dragging = False
        self._update_drop_frame_style("default")

        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self._handle_file_path(file_path)

    def _handle_file_path(self, file_path: str) -> bool:
        path = Path(file_path)

        if not path.exists():
            self._show_error(f"文件不存在: {path.name}")
            return False

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            self._show_error(f"不支持的格式\n请使用 WAV/M4A/MP3/FLAC/OGG")
            return False

        self._current_file = file_path
        self._file_info = {
            "path": file_path,
            "name": path.name,
            "size_mb": path.stat().st_size / (1024 * 1024),
        }

        # 更新文件卡片
        self._file_name_label.setText(path.name)
        self._file_size_label.setText(f"{self._file_info['size_mb']:.1f} MB")
        self._file_card.setVisible(True)

        # 更新drop区域
        self._drop_label.setText(path.name)
        self._drop_sublabel.setText(f"{self._file_info['size_mb']:.1f} MB")
        self._drop_icon.setText("✅")

        self._transcribe_btn.setEnabled(True)
        self.file_selected.emit(file_path)

        return True

    def _show_error(self, message: str) -> None:
        self._drop_label.setText(message.split('\n')[0])
        self._drop_sublabel.setText(message.split('\n')[1] if '\n' in message else "")
        self._update_drop_frame_style("error")
        self._transcribe_btn.setEnabled(False)

        from PySide6.QtCore import QTimer
        QTimer.singleShot(3000, self._reset_drop_zone)

    def _reset_drop_zone(self) -> None:
        self._drop_label.setText("拖放音频文件至此")
        self._drop_sublabel.setText("或点击下方按钮选择文件")
        self._drop_icon.setText("🎙")
        self._update_drop_frame_style("default")

        if self._current_file and self._file_info:
            self._file_card.setVisible(False)
            self._transcribe_btn.setEnabled(True)

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择音频文件",
            str(Path.home() / "Downloads"),
            "音频文件 (*.wav *.m4a *.mp3 *.flac *.ogg)"
        )
        if path:
            self._handle_file_path(path)

    def _on_transcribe_clicked(self) -> None:
        if self._current_file:
            self.transcription_requested.emit(self._current_file, "")

    def handle_transcription_start(self, language: str) -> None:
        pass

    def display_result(self, result: dict) -> None:
        pass
