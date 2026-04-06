"""VoiceMLX Desktop - 应用入口"""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from voicemlx.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("VoiceMLX")
    app.setApplicationVersion("0.1.0")
    app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
