"""VoiceMLX Desktop - 应用入口"""
import sys
import qdarktheme
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from voicemlx.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("VoiceMLX")
    app.setApplicationVersion("0.1.0")

    qdarktheme.setup_theme(theme="dark", corner_shape="rounded", custom_colors={"primary": "#007AFF"})

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
