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


def _split_text_by_sentence(text: str, max_chars: int = 20) -> list[str]:
    """按标点和字数限制切分文本为句子列表

    优先级：
    1. 句末标点（。！？；?!;）处切分
    2. 超长句按逗号/顿号（，、）二次切分
    3. 仍超长则按字数强制切分

    Args:
        text: 原始文本
        max_chars: 单段最大字数

    Returns:
        切分后的文本片段列表
    """
    text = text.replace('\n', ' ').strip()
    if not text:
        return []

    SENTENCE_END = frozenset('。！？；?!;')
    CLAUSE_SEP = frozenset('，、')

    # 第一轮：按句末标点初步切分
    sentences = []
    current = ""
    i = 0

    while i < len(text):
        char = text[i]
        if char in SENTENCE_END:
            current += char
            sentences.append(current.strip())
            current = ""
        elif char in CLAUSE_SEP and len(current) > 0:
            # 意群分隔符，保留在当前片段
            current += char
        else:
            current += char
        i += 1

    if current.strip():
        sentences.append(current.strip())

    # 第二轮：超长句按意群/字数切分
    result = []
    for sent in sentences:
        if len(sent) <= max_chars:
            result.append(sent)
        else:
            # 按逗号/顿号切分
            buffer = ""
            i = 0

            while i < len(sent):
                char = sent[i]
                if char in CLAUSE_SEP:
                    if buffer:
                        result.append(buffer)
                        buffer = ""
                    buffer += char
                elif len(buffer) + 1 <= max_chars:
                    buffer += char
                else:
                    if buffer:
                        result.append(buffer)
                    # 强制切分：按字数截断
                    while i < len(sent) and len(sent[i]) > 0:
                        chunk = sent[i:i + max_chars]
                        result.append(chunk)
                        i += max_chars
                    buffer = ""
                    break
                i += 1

            if buffer:
                result.append(buffer)

    return result


def _redistribute_timestamps(
    start_ms: int,
    end_ms: int,
    segments: list[str],
    min_duration: int = 1000,
    max_duration: int = 7000,
) -> list[tuple[int, int]]:
    """按字数比例重新分配时间戳

    Args:
        start_ms: 起始时间（毫秒）
        end_ms: 结束时间（毫秒）
        segments: 文本片段列表
        min_duration: 单条最短时长（毫秒）
        max_duration: 单条最长时长（毫秒）

    Returns:
        [(start1, end1), (start2, end2), ...] 时间戳列表
    """
    if not segments:
        return []

    total_chars = sum(len(s) for s in segments)
    total_duration = end_ms - start_ms

    if total_chars == 0:
        return [(start_ms, end_ms)]

    char_time = total_duration / total_chars

    timestamps = []
    current = start_ms

    for i, seg in enumerate(segments):
        duration = len(seg) * char_time
        duration = max(min_duration, min(max_duration, duration))

        if i == len(segments) - 1:
            next_end = end_ms
        else:
            next_end = current + int(duration)

        timestamps.append((current, next_end))
        current = next_end

    return timestamps


def _enhance_srt_sentence_split(srt_content: str) -> str:
    """SRT 智能句子切分主函数

    1. 解析 SRT blocks
    2. 对每个 block 的文本进行句子切分
    3. 按字数比例重新分配时间戳
    4. 合并过短片段
    5. 生成新 SRT

    Args:
        srt_content: 原始 SRT 内容

    Returns:
        切分重分配后的 SRT 内容
    """
    BLOCK_PATTERN = re.compile(
        r'(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n(.*?)(?=\n\n\d+\s*\n|\Z)',
        re.DOTALL,
    )

    blocks = BLOCK_PATTERN.findall(srt_content.strip())
    if not blocks:
        return srt_content

    new_entries = []
    new_index = 1

    for block in blocks:
        if len(block) < 4:
            continue
        _idx, start_str, end_str, text = block[0], block[1], block[2], block[3]
        text = text.strip()
        if not text:
            continue

        start_ms = _timestr_to_ms(start_str)
        end_ms = _timestr_to_ms(end_str)

        # 句子切分
        segments = _split_text_by_sentence(text)
        if not segments:
            continue

        # 时间戳重分配
        timestamps = _redistribute_timestamps(start_ms, end_ms, segments)

        # 合并过短片段（< 500ms 的合并到上一条）
        MIN_MERGE_MS = 500
        merged_segments = []
        merged_timestamps = []

        for i, (seg, (s, e)) in enumerate(zip(segments, timestamps)):
            duration = e - s
            if i > 0 and duration < MIN_MERGE_MS:
                # 合并到上一条
                merged_segments[-1] += seg
                prev_s, _ = merged_timestamps[-1]
                merged_timestamps[-1] = (prev_s, e)
            else:
                merged_segments.append(seg)
                merged_timestamps.append((s, e))

        # 生成新 entries
        for seg, (s, e) in zip(merged_segments, merged_timestamps):
            new_entries.append({
                "index": new_index,
                "start": _ms_to_timestr(s),
                "end": _ms_to_timestr(e),
                "text": seg,
            })
            new_index += 1

    # 生成 SRT
    output_lines = []
    for entry in new_entries:
        output_lines.append(f"{entry['index']}")
        output_lines.append(f"{entry['start']} --> {entry['end']}")
        output_lines.append(entry['text'])
        output_lines.append("")

    return '\n'.join(output_lines)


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
            # 智能句子切分 + 时间戳重分配
            output["srt"] = _enhance_srt_sentence_split(raw_srt)
            output["text"] = output["srt"]

        if completion_callback:
            completion_callback(output)

        return output
