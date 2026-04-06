"""VoiceMLX 拖放区域"""
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QFrame, QPushButton, QFileDialog
)
from PySide6.QtCore import Signal, Qt, QSize
from PySide6.QtGui import QDragEnterEvent, QDropEvent

from voicemlx.ui.styles import (
    COLOR_PRIMARY, COLOR_ERROR, COLOR_BORDER, COLOR_BACKGROUND,
    COLOR_TEXT_SECONDARY, COLOR_SURFACE,
    font_body, font_caption, SPACING_MEDIUM, DROP_ZONE_MIN_HEIGHT,
    BUTTON_HEIGHT
)


SUPPORTED_EXTENSIONS = {".wav", ".m4a", ".mp3", ".flac", ".ogg"}


class DropZone(QWidget):
    # 信号
    file_selected = Signal(str)  # file_path
    transcription_completed = Signal(dict)  # result dict
    transcription_requested = Signal(str, str)  # file_path, language

    def __init__(self) -> None:
        super().__init__()
        self._current_file: str | None = None
        self._file_info: dict | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING_MEDIUM)

        # 拖放区域
        self._drop_frame = QFrame()
        self._drop_frame.setFixedHeight(DROP_ZONE_MIN_HEIGHT)
        self._drop_frame.setAcceptDrops(True)
        self._update_drop_frame_style()

        drop_layout = QVBoxLayout(self._drop_frame)
        drop_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._drop_icon = QLabel("🎤")
        self._drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_icon.setStyleSheet("font-size: 48px;")
        drop_layout.addWidget(self._drop_icon)

        self._drop_label = QLabel("拖放音频文件至此\n或点击选择")
        self._drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_label.setFont(font_body())
        self._drop_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
        drop_layout.addWidget(self._drop_label)

        self._drop_frame.mousePressEvent = lambda e: self._open_file_dialog()

        layout.addWidget(self._drop_frame)

        # 文件信息
        self._file_info_label = QLabel()
        self._file_info_label.setFont(font_caption())
        self._file_info_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
        self._file_info_label.setVisible(False)
        layout.addWidget(self._file_info_label)

        # 操作按钮
        self._transcribe_btn = QPushButton("开始转录")
        self._transcribe_btn.setFixedHeight(BUTTON_HEIGHT)
        self._transcribe_btn.setEnabled(False)
        self._transcribe_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._transcribe_btn.clicked.connect(self._on_transcribe_clicked)
        layout.addWidget(self._transcribe_btn)

        self._select_btn = QPushButton("选择文件")
        self._select_btn.setFixedHeight(BUTTON_HEIGHT)
        self._select_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._select_btn.clicked.connect(self._open_file_dialog)
        layout.addWidget(self._select_btn)

        layout.addStretch()

    def _update_drop_frame_style(self, state: str = "default") -> None:
        if state == "hover":
            style = f"""
                QFrame {{
                    border: 2px solid {COLOR_PRIMARY.name()};
                    border-radius: 12px;
                    background-color: #F0F7FF;
                }}
            """
        elif state == "error":
            style = f"""
                QFrame {{
                    border: 2px solid {COLOR_ERROR.name()};
                    border-radius: 12px;
                    background-color: #FFF0F0;
                }}
            """
        else:
            style = f"""
                QFrame {{
                    border: 2px dashed {COLOR_BORDER.name()};
                    border-radius: 12px;
                    background-color: {COLOR_SURFACE.name()};
                }}
            """
        self._drop_frame.setStyleSheet(style)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._update_drop_frame_style("hover")

    def dragLeaveEvent(self, event) -> None:
        self._update_drop_frame_style("default")

    def dropEvent(self, event: QDropEvent) -> None:
        event.acceptProposedAction()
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
            self._show_error(f"不支持的格式: {ext}\n请使用 WAV/M4A/MP3/FLAC/OGG")
            return False

        self._current_file = file_path
        self._file_info = {
            "path": file_path,
            "name": path.name,
            "size_mb": path.stat().st_size / (1024 * 1024),
        }
        self._file_info_label.setText(f"{path.name} ({self._file_info['size_mb']:.1f} MB)")
        self._file_info_label.setVisible(True)
        self._transcribe_btn.setEnabled(True)
        self.file_selected.emit(file_path)

        return True

    def _show_error(self, message: str) -> None:
        self._drop_label.setText(message)
        self._update_drop_frame_style("error")
        self._transcribe_btn.setEnabled(False)
        # 3秒后恢复默认状态
        from PySide6.QtCore import QTimer
        QTimer.singleShot(3000, self._reset_drop_zone)

    def _reset_drop_zone(self) -> None:
        """恢复拖放区默认状态"""
        self._drop_label.setText("拖放音频文件至此\n或点击选择")
        self._update_drop_frame_style("default")
        if self._current_file:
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
        """响应侧边栏的语言选择"""
        pass

    def display_result(self, result: dict) -> None:
        """显示转录结果"""
        pass
