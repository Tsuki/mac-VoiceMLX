"""VoiceMLX 主窗口"""
from PySide6.QtWidgets import QMainWindow, QHBoxLayout, QWidget, QFrame
from PySide6.QtCore import QTimer

from voicemlx.ui.sidebar import Sidebar
from voicemlx.ui.drop_zone import DropZone
from voicemlx.ui.result_view import ResultView
from voicemlx.ui.styles import (
    SIDEBAR_WIDTH, SPACING_MEDIUM
)
from voicemlx.worker.transcription_worker import TranscriptionWorker


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VoiceMLX")
        self.setMinimumSize(1000, 650)

        self._worker: TranscriptionWorker | None = None
        self._current_file: str | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 左侧边栏
        self.sidebar = Sidebar()
        self.sidebar.setFixedWidth(SIDEBAR_WIDTH)
        layout.addWidget(self.sidebar)

        # 右侧内容区
        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(16)

        self.drop_zone = DropZone()
        self.result_view = ResultView()

        content_layout.addWidget(self.drop_zone, 1)
        content_layout.addWidget(self.result_view, 1)

        layout.addWidget(content, 1)

        # 信号连接 - Sidebar
        self.sidebar.download_requested.connect(self._on_download_requested)
        self.sidebar.cancel_download_requested.connect(self._on_cancel_download)
        self.sidebar.load_model_requested.connect(self._on_load_model_requested)
        self.sidebar.transcription_requested.connect(self._on_transcription_requested)

        # 信号连接 - DropZone
        self.drop_zone.file_selected.connect(self._on_file_selected)
        self.drop_zone.transcription_requested.connect(self._on_transcription_requested)

        # 初始化存储信息
        self._update_storage_info()

    def _update_storage_info(self) -> None:
        from voicemlx.core.model_hub import ModelHub
        hub = ModelHub()
        used = hub.get_storage_used()
        self.sidebar.set_storage_info(used)

    def _on_download_requested(self, model_key: str) -> None:
        from voicemlx.core.model_hub import ModelHub
        from voicemlx.ui.sidebar import ModelState

        hub = ModelHub()

        def progress_callback(msg: str) -> None:
            self.sidebar.update_download_progress(0, 1)  # indeterminate

        self.sidebar.set_model_state(model_key, ModelState.DOWNLOADING)

        try:
            hub.download(model_key, progress_callback)
            self.sidebar.set_model_state(model_key, ModelState.DOWNLOADED_NOT_LOADED)
            self._update_storage_info()
        except Exception as e:
            self.sidebar.set_model_state(model_key, ModelState.NOT_DOWNLOADED)
            self.result_view.display_result({
                "error": True,
                "message": f"下载失败: {e}"
            })

    def _on_cancel_download(self) -> None:
        # TODO: 实现取消下载
        pass

    def _on_load_model_requested(self, model_key: str) -> None:
        from voicemlx.ui.sidebar import ModelState
        self.sidebar.set_model_state(model_key, ModelState.LOADING)

        # 模拟加载完成
        QTimer.singleShot(1000, lambda: self.sidebar.set_model_state(model_key, ModelState.LOADED))

    def _on_file_selected(self, file_path: str) -> None:
        self._current_file = file_path
        self.sidebar.handle_file_selected(file_path)

    def _on_transcription_requested(self, file_path: str, language: str) -> None:
        if not file_path:
            return

        if self._worker and self._worker.isRunning():
            return  # 已有转录进行中

        model_key = self.sidebar._current_model
        if not model_key:
            self.result_view.display_result({
                "error": True,
                "message": "请先选择并加载模型"
            })
            return

        if language is None or language == "":
            language = self.sidebar.get_selected_language()

        output_format = self.sidebar.get_selected_output_format()
        preview = self.sidebar.get_preview_enabled()

        self._worker = TranscriptionWorker()
        self._worker.configure(model_key, file_path, language, output_format, preview)

        self._worker.progress_changed.connect(self._on_progress_changed)
        self._worker.transcription_finished.connect(self._on_transcription_finished)
        self._worker.transcription_started.connect(self._on_transcription_started)

        self._worker.start()

    def _on_transcription_started(self) -> None:
        """转录开始，禁用按钮防止重复点击"""
        self.sidebar.set_transcribing(True)
        self.drop_zone.set_transcribing(True)

    def _on_transcription_finished(self, result: dict) -> None:
        """转录完成，恢复按钮状态"""
        self.sidebar.set_transcribing(False)
        self.drop_zone.set_transcribing(False)

        if result.get("error"):
            self.result_view.display_result(result)
        else:
            result["model"] = self.sidebar._current_model
            self.result_view.display_result(result)

        self.sidebar._status_label.setText("转录完成")

    def _on_progress_changed(self, progress: float, message: str) -> None:
        self.sidebar.set_progress(progress, message)
