"""VoiceMLX 转录后台线程"""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from voicemlx.core.model_hub import ModelHub
from voicemlx.core.audio_processor import AudioProcessor
from voicemlx.core.asr_engine import ASREngine
from voicemlx.core.exceptions import AudioProcessingError, ModelLoadError


class TranscriptionWorker(QThread):
    """Qt 后台线程执行转录"""

    # 信号
    transcription_started = Signal()  # 转录开始
    progress_changed = Signal(float, str)  # 进度 0-1, 状态文本
    transcription_finished = Signal(dict)  # 结果或错误

    def __init__(self) -> None:
        super().__init__()
        self._model_key: str | None = None
        self._file_path: str | None = None
        self._language: str = "auto"
        self._output_format: str = "txt"
        self._preview: bool = False
        self._is_cancelled: bool = False

        self._model_hub = ModelHub()
        self._audio_processor = AudioProcessor()
        self._asr_engine = ASREngine()

    def configure(self, model_key: str, file_path: str, language: str, output_format: str = "txt", preview: bool = False) -> None:
        """配置转录参数"""
        self._model_key = model_key
        self._file_path = file_path
        self._language = language
        self._output_format = output_format
        self._preview = preview

    def cancel(self) -> None:
        """取消转录"""
        self._is_cancelled = True

    def run(self) -> None:
        """执行转录（后台线程）"""
        if not all([self._model_key, self._file_path]):
            self.transcription_finished.emit({
                "error": True,
                "message": "参数不完整"
            })
            return

        self._is_cancelled = False

        try:
            # 1. 检查模型
            self.progress_changed.emit(0.0, "检查模型...")
            if not self._model_hub.is_available(self._model_key):
                self.progress_changed.emit(0.0, "请先下载模型")
                self.transcription_finished.emit({
                    "error": True,
                    "message": "模型未下载"
                })
                return

            # 2. 加载模型
            self.progress_changed.emit(0.0, "加载模型...")
            model_path = self._model_hub.get_model_path(self._model_key)

            _load_ok = False
            _load_err = ""

            def load_callback(success: bool, error: str) -> None:
                nonlocal _load_ok, _load_err
                _load_ok = success
                _load_err = error
                if not success:
                    self.transcription_finished.emit({
                        "error": True,
                        "message": f"模型加载失败: {error}"
                    })

            self._asr_engine.load(self._model_key, model_path, load_callback)

            if not _load_ok:
                return

            if self._is_cancelled:
                self._cleanup()
                return

            # 3. 验证音频文件
            self.progress_changed.emit(0.0, "验证音频...")
            audio_path = Path(self._file_path)
            is_valid, error_msg = self._audio_processor.validate_file(audio_path)
            if not is_valid:
                self.transcription_finished.emit({
                    "error": True,
                    "message": error_msg
                })
                return

            # Preview 模式：复制前60秒到临时文件
            import tempfile
            if self._preview:
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.close()
                try:
                    import subprocess
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(audio_path), "-ss", "0",
                         "-t", "60", "-acodec", "pcm_s16le", tmp.name],
                        check=True, capture_output=True
                    )
                    audio_path = Path(tmp.name)
                except subprocess.CalledProcessError as e:
                    self.transcription_finished.emit({
                        "error": True,
                        "message": f"预览模式处理失败: {e}"
                    })
                    return

            # 4. 执行转录
            self.transcription_started.emit()
            self.progress_changed.emit(0.0, "正在转录...")

            def transcription_callback(result: dict) -> None:
                # 转换 numpy 类型为 Python 原生类型，防止 PySide6 信号错误
                clean_result = {
                    k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                    for k, v in result.items()
                }
                self.transcription_finished.emit(clean_result)

            self._asr_engine.transcribe(
                audio_path,
                self._language,
                self._output_format,
                completion_callback=transcription_callback,
                progress_callback=lambda p, m: self.progress_changed.emit(p, m),
            )

        except AudioProcessingError as e:
            self.transcription_finished.emit({
                "error": True,
                "message": f"音频处理失败: {e}"
            })
        except ModelLoadError as e:
            self.transcription_finished.emit({
                "error": True,
                "message": f"模型加载失败: {e}"
            })
        except Exception as e:
            self.transcription_finished.emit({
                "error": True,
                "message": f"转录失败: {e}"
            })
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """清理资源"""
        self._asr_engine.unload()
