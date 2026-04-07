"""VoiceMLX ASR 推理引擎"""
from pathlib import Path
from typing import Optional, Callable, Any

import numpy as np
import soundfile as sf

from voicemlx.core.exceptions import ModelLoadError


LANGUAGE_MAP = {
    "auto": None,
    "yue": "yue",
    "zh": "zh",
    "en": "en",
    "ja": "ja",
    "ko": "ko",
}


class ASREngine:
    """MLX ASR 推理引擎"""

    def __init__(self) -> None:
        self._session: Any = None
        self._model_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(
        self,
        model_key: str,
        model_path: Path,
        completion_callback: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """加载模型到统一内存"""
        from voicemlx.core.model_hub import MODEL_CONFIGS

        if not model_path.exists():
            msg = f"模型路径不存在: {model_path}"
            if completion_callback:
                completion_callback(False, msg)
            raise ModelLoadError(msg)

        try:
            from mlx_qwen3_asr import Session

            self._session = Session(model=str(model_path))

            if completion_callback:
                completion_callback(True, "")

        except Exception as e:
            msg = f"模型加载失败: {e}"
            self._session = None
            if completion_callback:
                completion_callback(False, msg)

    def unload(self) -> None:
        """卸载模型，释放内存"""
        self._session = None
        import mlx.core as mx
        mx.clear_cache()

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "auto",
        output_format: str = "txt",
        completion_callback: Optional[Callable[[dict], None]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """执行语音转录

        Args:
            audio: 音频数据 (numpy array)
            language: 语言 (auto/yue/zh/en/ja/ko)
            output_format: 输出格式 (txt/srt/vtt/json)
            completion_callback: 完成回调
            progress_callback: 进度回调
        """
        if self._session is None:
            raise RuntimeError("模型未加载")

        import time
        start_time = time.time()

        if progress_callback:
            progress_callback("正在转录...")

        # 写入临时 wav 文件（mlx_qwen3_asr 需要文件路径）
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            sf.write(tmp.name, audio, 16000)
            lang = LANGUAGE_MAP.get(language)
            # 需要时间戳用于 SRT/VTT 输出
            return_timestamps = output_format in ("srt", "vtt")
            result = self._session.transcribe(
                tmp.name,
                language=lang,
                return_timestamps=return_timestamps,
            )
            text = result.text if hasattr(result, "text") else str(result)
        finally:
            os.unlink(tmp.name)

        elapsed = time.time() - start_time
        duration = len(audio) / 16000
        rtf = elapsed / duration if duration > 0 else 0

        output = {
            "text": text,
            "language": language,
            "duration": duration,
            "processing_time": elapsed,
            "rtf": rtf,
            "segments": result.segments if hasattr(result, "segments") else None,
        }

        # SRT/VTT 需要额外处理
        if output_format == "srt" and result.segments:
            from mlx_qwen3_asr.writers import write_srt
            import tempfile as temp_lib
            with temp_lib.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
                srt_path = f.name
            write_srt(result, srt_path)
            with open(srt_path) as f:
                output["srt"] = f.read()
            os.unlink(srt_path)
            output["text"] = output["srt"]

        if completion_callback:
            completion_callback(output)

        return output
