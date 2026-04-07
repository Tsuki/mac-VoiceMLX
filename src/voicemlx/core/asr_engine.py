"""VoiceMLX ASR 推理引擎"""
from pathlib import Path
from typing import Optional, Callable, Any
import re
import tempfile, os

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


def _timestr_to_ms(t: str) -> int:
    """00:00:00,000 -> ms"""
    parts = t.replace(",", ":").split(":")
    h, m, s, ms = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    return (h * 3600 + m * 60 + s) * 1000 + ms


def _ms_to_timestr(ms: int) -> str:
    """ms -> 00:00:00,000"""
    ms = max(0, ms)
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    ms = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _merge_srt_by_sentence(srt_content: str) -> str:
    """将 SRT 片段按自然断句合并，句号/问号/感叹号处切分

    Args:
        srt_content: 原始 SRT 内容（按固定 chunk 输出）
        max_sentence_ms: 单句最大时长 (ms)，超过强制切分

    Returns:
        合并后的 SRT 内容
    """
    SENTENCE_END = re.compile(r'[。！？；\?!;]')
    MAX_SENTENCE_MS = 6000

    blocks = re.split(r'\n\n+', srt_content.strip())
    segments = []

    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) < 3:
            continue
        time_match = re.match(
            r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})',
            lines[1],
        )
        if not time_match:
            continue
        start, end = time_match.groups()
        text = '\n'.join(lines[2:])
        segments.append({"start": start, "end": end, "text": text})

    if not segments:
        return srt_content

    merged = []
    buffer = []
    buf_start, buf_end = None, None

    for seg in segments:
        buffer.append(seg["text"])
        if buf_start is None:
            buf_start = seg["start"]
        buf_end = seg["end"]

        current_text = "".join(buffer)
        end_ms = _timestr_to_ms(buf_end)
        start_ms = _timestr_to_ms(buf_start)

        has_sentence_end = SENTENCE_END.search(current_text) is not None
        is_too_long = (end_ms - start_ms) > MAX_SENTENCE_MS

        if has_sentence_end or is_too_long:
            merged.append({"text": current_text, "start": buf_start, "end": buf_end})
            buffer = []
            buf_start, buf_end = None, None

    # 剩余内容
    if buffer:
        merged.append({"text": "".join(buffer), "start": buf_start, "end": buf_end})

    # 生成 SRT
    lines = []
    for i, seg in enumerate(merged, 1):
        lines.append(f"{i}\n{seg['start']} --> {seg['end']}\n{seg['text']}\n")

    return "\n".join(lines)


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
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        """执行语音转录

        Args:
            audio: 音频数据 (numpy array)
            language: 语言 (auto/yue/zh/en/ja/ko)
            output_format: 输出格式 (txt/srt/vtt/json)
            completion_callback: 完成回调
            progress_callback: 进度回调 (progress: float 0-1, message: str)
        """
        if self._session is None:
            raise RuntimeError("模型未加载")

        import time
        start_time = time.time()

        # 写入临时 wav 文件（mlx_qwen3_asr 需要文件路径）
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            sf.write(tmp.name, audio, 16000)
            lang = LANGUAGE_MAP.get(language)
            # 需要时间戳用于 SRT/VTT 输出
            return_timestamps = output_format in ("srt", "vtt")

            # 包装 progress_callback 适配 mlx_qwen3_asr
            def on_progress(progress: float, message: str) -> None:
                if progress_callback:
                    progress_callback(progress, message)

            result = self._session.transcribe(
                tmp.name,
                language=lang,
                return_timestamps=return_timestamps,
                on_progress=on_progress,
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
            with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
                srt_path = f.name
            write_srt(result, srt_path)
            with open(srt_path) as f:
                raw_srt = f.read()
            os.unlink(srt_path)
            # 按自然断句合并
            output["srt"] = _merge_srt_by_sentence(raw_srt)
            output["text"] = output["srt"]

        if completion_callback:
            completion_callback(output)

        return output
