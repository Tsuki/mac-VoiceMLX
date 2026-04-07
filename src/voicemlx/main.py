"""VoiceMLX Desktop - 应用入口"""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from voicemlx.ui.main_window import MainWindow


_DARK_STYLESHEET = """
QWidget {
    background-color: #1e1e1e;
    color: #e0e0e0;
}
QPushButton {
    background-color: #007AFF;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
}
QPushButton:hover {
    background-color: #0056b3;
}
QPushButton:disabled {
    background-color: #4a4a4a;
    color: #808080;
}
QRadioButton {
    color: #e0e0e0;
}
QComboBox {
    background-color: #2d2d2d;
    color: #e0e0e0;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 4px 8px;
}
QComboBox::drop-down {
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #2d2d2d;
    color: #e0e0e0;
    selection-background-color: #007AFF;
}
QTextEdit {
    background-color: #1e1e1e;
    color: #e0e0e0;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
}
QProgressBar {
    background-color: #3d3d3d;
    border: none;
    border-radius: 3px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #007AFF;
    border-radius: 3px;
}
QCheckBox {
    color: #e0e0e0;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid #808080;
    background-color: #2d2d2d;
}
QCheckBox::indicator:checked {
    background-color: #007AFF;
    border-color: #007AFF;
}
QLabel {
    color: #e0e0e0;
}
QFrame[frameShape="4"] {
    border: 1px solid #3d3d3d;
    background-color: #252525;
    border-radius: 4px;
}
"""


def main() -> int:
    app = QApplication(sys.argv)
    app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)
    app.setApplicationName("VoiceMLX")
    app.setApplicationVersion("0.1.0")
    app.setStyleSheet(_DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
