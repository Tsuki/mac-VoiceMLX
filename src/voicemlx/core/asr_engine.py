"""VoiceMLX ASR 推理引擎"""
from pathlib import Path
from typing import Optional, Callable, Any

import numpy as np

from voicemlx.core.exceptions import ModelLoadError


LANGUAGE_CODES = {"auto", "yue", "zh", "en", "ja", "ko"}


class ASREngine:
    """MLX ASR 推理引擎

    注意：实际 MLX 调用应在后台线程执行。
    此处仅定义接口规范。
    """

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_path: Optional[Path] = None
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(
        self,
        model_path: Path,
        completion_callback: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """
        加载模型到统一内存

        Args:
            model_path: 模型目录路径
            completion_callback: 加载完成回调 (success, error_message)
        """
        if not model_path.exists():
            msg = f"模型路径不存在: {model_path}"
            if completion_callback:
                completion_callback(False, msg)
            raise ModelLoadError(msg)

        try:
            # 延迟导入避免 MLX 硬件依赖
            import mlx.core as mx
            import mlx_lm

            # 加载模型和 tokenizer
            self._model, self._tokenizer = mlx_lm.load(str(model_path))
            self._model_path = model_path
            self._is_loaded = True

            if completion_callback:
                completion_callback(True, "")

        except Exception as e:
            msg = f"模型加载失败: {e}"
            self._is_loaded = False
            if completion_callback:
                completion_callback(False, msg)

    def unload(self) -> None:
        """卸载模型，释放内存"""
        if self._is_loaded:
            import mlx.core as mx
            mx.clear_cache()

        self._model = None
        self._tokenizer = None
        self._is_loaded = False

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "auto",
        completion_callback: Optional[Callable[[dict], None]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """
        执行语音转录

        Args:
            audio: 预处理后的音频数据 (16kHz mono float32)
            language: 语言代码 ("auto", "yue", "zh", "en", "ja", "ko")
            completion_callback: 完成回调 (result_dict)
            progress_callback: 进度回调 (status_text)

        Returns:
            {
                "text": str,
                "language": str,
                "duration": float,
                "processing_time": float,
                "rtf": float
            }
        """
        if not self._is_loaded:
            raise RuntimeError("模型未加载")

        import time
        start_time = time.time()

        if progress_callback:
            progress_callback("正在转录...")

        # 实际推理逻辑
        try:
            # 构建输入
            text = self._infer(audio, language)

            elapsed = time.time() - start_time
            duration = len(audio) / 16000
            rtf = elapsed / duration if duration > 0 else 0

            result = {
                "text": text,
                "language": language,
                "duration": duration,
                "processing_time": elapsed,
                "rtf": rtf,
            }

            if completion_callback:
                completion_callback(result)

            return result

        except Exception as e:
            raise RuntimeError(f"转录失败: {e}")

    def _infer(self, audio: np.ndarray, language: str) -> str:
        """实际推理（子类可覆盖）"""
        # TODO: 实现 Qwen3-ASR 推理
        # 目前返回占位符
        return "[转录结果占位 - 待实现 MLX 推理]"
