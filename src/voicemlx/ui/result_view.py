"""VoiceMLX 转录结果视图"""
import json
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QTextEdit, QLabel, QHBoxLayout, QPushButton,
    QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

from voicemlx.ui.styles import (
    COLOR_SURFACE, COLOR_BORDER, COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY,
    COLOR_PRIMARY, COLOR_SUCCESS, COLOR_ERROR,
    font_body, font_caption, SPACING_MEDIUM, SPACING_SMALL, BUTTON_HEIGHT
)


class ResultView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._result: dict | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING_MEDIUM)

        # 标题
        title = QLabel("转录结果")
        title.setFont(font_body())
        title.setStyleSheet(f"font-weight: 500; color: {COLOR_TEXT_PRIMARY.name()};")
        layout.addWidget(title)

        # 结果文本区
        self._text_edit = QTextEdit()
        self._text_edit.setFont(font_body())
        self._text_edit.setPlaceholderText("转录结果将显示在此...")
        self._text_edit.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: 8px;
                padding: 12px;
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
        """)
        layout.addWidget(self._text_edit, 1)

        # 文件信息
        self._info_label = QLabel()
        self._info_label.setFont(font_caption())
        self._info_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY.name()};")
        self._info_label.setVisible(False)
        layout.addWidget(self._info_label)

        # 操作按钮
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(SPACING_SMALL)

        self._copy_btn = QPushButton("复制")
        self._copy_btn.setFixedHeight(BUTTON_HEIGHT)
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.clicked.connect(self._copy_to_clipboard)
        self._copy_btn.setEnabled(False)
        btn_layout.addWidget(self._copy_btn)

        self._save_txt_btn = QPushButton("保存 TXT")
        self._save_txt_btn.setFixedHeight(BUTTON_HEIGHT)
        self._save_txt_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_txt_btn.clicked.connect(self._save_as_txt)
        self._save_txt_btn.setEnabled(False)
        btn_layout.addWidget(self._save_txt_btn)

        self._save_json_btn = QPushButton("保存 JSON")
        self._save_json_btn.setFixedHeight(BUTTON_HEIGHT)
        self._save_json_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_json_btn.clicked.connect(self._save_as_json)
        self._save_json_btn.setEnabled(False)
        btn_layout.addWidget(self._save_json_btn)

        layout.addLayout(btn_layout)

    def display_result(self, result: dict) -> None:
        """显示转录结果"""
        self._result = result

        # 检查错误
        if result.get("error"):
            self._text_edit.setPlainText(f"错误: {result.get('message', '未知错误')}")
            self._text_edit.setStyleSheet(f"""
                QTextEdit {{
                    background-color: #FFF0F0;
                    border: 1px solid {COLOR_ERROR.name()};
                    border-radius: 8px;
                    padding: 12px;
                    color: {COLOR_ERROR.name()};
                }}
            """)
            self._info_label.setVisible(False)
            self._copy_btn.setEnabled(False)
            self._save_txt_btn.setEnabled(False)
            self._save_json_btn.setEnabled(False)
            return

        # 正常结果
        self._text_edit.setPlainText(result.get("text", ""))
        self._text_edit.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLOR_SURFACE.name()};
                border: 1px solid {COLOR_BORDER.name()};
                border-radius: 8px;
                padding: 12px;
                color: {COLOR_TEXT_PRIMARY.name()};
            }}
        """)

        # 文件信息
        info_parts = []
        if "language" in result:
            lang_map = {
                "auto": "自动检测",
                "yue": "粤语",
                "zh": "中文普通话",
                "en": "English",
                "ja": "日本語",
                "ko": "한국어",
            }
            info_parts.append(f"语言: {lang_map.get(result['language'], result['language'])}")

        if "duration" in result:
            info_parts.append(f"时长: {result['duration']:.1f}s")

        if "processing_time" in result:
            info_parts.append(f"耗时: {result['processing_time']:.1f}s")

        if "rtf" in result:
            info_parts.append(f"RTF: {result['rtf']:.2f}")

        if info_parts:
            self._info_label.setText(" | ".join(info_parts))
            self._info_label.setVisible(True)

        self._copy_btn.setEnabled(True)
        self._save_txt_btn.setEnabled(True)
        self._save_json_btn.setEnabled(True)

    def _copy_to_clipboard(self) -> None:
        clipboard = QGuiApplication.clipboard()
        clipboard.setText(self._text_edit.toPlainText())
        self._copy_btn.setText("已复制 ✓")
        self._copy_btn.setEnabled(False)

    def _save_as_txt(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存为 TXT",
            str(Path.home() / "Documents" / "transcription.txt"),
            "Text Files (*.txt)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._text_edit.toPlainText())

    def _save_as_json(self) -> None:
        if self._result is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存为 JSON",
            str(Path.home() / "Documents" / "transcription.json"),
            "JSON Files (*.json)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self._result, f, ensure_ascii=False, indent=2)
