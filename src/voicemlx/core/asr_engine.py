"""VoiceMLX ASR 推理引擎"""
from dataclasses import dataclass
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


def _normalize_consecutive_punctuation(text: str) -> str:
    """规范化连续标点符号

    - 连续的 ! 或 ? 合并为一个（！！！→！）
    - 混合连续标点保留最后一个（？！→？）

    Args:
        text: 原始文本

    Returns:
        规范化后的文本
    """
    EMOTION_PUNCT = frozenset('!?！？')
    result = []
    i = 0

    while i < len(text):
        char = text[i]
        if char in EMOTION_PUNCT:
            # 保留第一个，跳过后续连续的 !?
            result.append(char)
            i += 1
            while i < len(text) and text[i] in EMOTION_PUNCT:
                i += 1
        else:
            result.append(char)
            i += 1

    return ''.join(result)


def _split_text_by_sentence(text: str, max_chars: int = 20) -> list[str]:
    """按标点和字数限制切分文本为句子列表

    优先级：
    1. 句末标点（。！？；?!;）处切分
    2. 超长句按逗号/顿号（，、）二次切分
    3. 仍超长则按字数强制切分
    4. 规范化连续感叹号/问号

    Args:
        text: 原始文本
        max_chars: 单段最大字数

    Returns:
        切分后的文本片段列表
    """
    text = text.replace('\n', ' ').strip()
    if not text:
        return []

    # 规范化连续标点
    text = _normalize_consecutive_punctuation(text)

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
            # 按意群/字数切分
            chunks: list[str] = []
            current = ""

            for char in sent:
                if char in CLAUSE_SEP:
                    # 意群分隔符，保留在当前片段并结束该片段
                    current += char
                    if current:
                        chunks.append(current)
                    current = ""
                elif len(current) + 1 > max_chars:
                    # 超过限制，保存当前片段并开始新的
                    if current:
                        chunks.append(current)
                    current = char
                else:
                    current += char

            # 处理剩余内容
            if current:
                if chunks and len(chunks[-1]) + len(current) <= max_chars:
                    # 合并到上一个片段
                    chunks[-1] += current
                else:
                    # 强制按字数截断剩余内容
                    while current:
                        chunk = current[:max_chars]
                        chunks.append(chunk)
                        current = current[max_chars:]

            result.extend(chunks)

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

    # === 跨 block 合并短片段 ===
    # 缓冲相邻片段，合并过短或时长超限的片段
    BUFFER_MAX_CHARS = 40
    BUFFER_MAX_MS = 6000
    SENTENCE_END = frozenset('。！？；.!?')

    final_entries: list[dict] = []
    buf_text = ""
    buf_start_ms = 0
    buf_end_ms = 0

    for entry in new_entries:
        text = entry["text"]
        start_ms = _timestr_to_ms(entry["start"])
        end_ms = _timestr_to_ms(entry["end"])

        combined_text = buf_text + text
        combined_ms = end_ms - buf_start_ms if buf_text else end_ms - start_ms

        if not buf_text:
            should_merge = True
        elif combined_ms < BUFFER_MAX_MS and len(combined_text) <= BUFFER_MAX_CHARS:
            should_merge = True
        else:
            should_merge = False

        if should_merge:
            if not buf_text:
                buf_start_ms = start_ms
            buf_text = combined_text
            buf_end_ms = end_ms
        else:
            if buf_text:
                final_entries.append({
                    "index": len(final_entries) + 1,
                    "start": _ms_to_timestr(buf_start_ms),
                    "end": _ms_to_timestr(buf_end_ms),
                    "text": buf_text,
                })
            buf_text = text
            buf_start_ms = start_ms
            buf_end_ms = end_ms

    # 输出最后的缓冲区
    if buf_text:
        final_entries.append({
            "index": len(final_entries) + 1,
            "start": _ms_to_timestr(buf_start_ms),
            "end": _ms_to_timestr(buf_end_ms),
            "text": buf_text,
        })

    # 生成 SRT
    output_lines = []
    for entry in final_entries:
        output_lines.append(f"{entry['index']}")
        output_lines.append(f"{entry['start']} --> {entry['end']}")
        output_lines.append(entry['text'])
        output_lines.append("")

    return '\n'.join(output_lines)


@dataclass
class SRTQualityIssue:
    """SRT 质量问题"""
    index: int
    line_number: int
    severity: str  # "warning" | "error"
    message: str
    suggestion: str | None = None


def _parse_srt_entries(srt_content: str) -> list[dict]:
    """解析 SRT 内容为条目列表

    Args:
        srt_content: SRT 文件内容

    Returns:
        [{"index": int, "start": str, "end": str, "text": str, "line": int}, ...]
    """
    BLOCK_PATTERN = re.compile(
        r'(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n(.*?)(?=\n\n\d+\s*\n|\Z)',
        re.DOTALL,
    )

    entries = []
    lines = srt_content.expandtabs().split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.isdigit():
            index = int(line)
            if i + 1 < len(lines):
                time_match = re.match(
                    r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})',
                    lines[i + 1].strip(),
                )
                if time_match:
                    start, end = time_match.groups()
                    # 收集文本行直到空行或下一个数字
                    text_lines = []
                    j = i + 2
                    while j < len(lines) and lines[j].strip() and not lines[j].strip().isdigit():
                        text_lines.append(lines[j].rstrip())
                        j += 1
                    entries.append({
                        "index": index,
                        "start": start,
                        "end": end,
                        "text": '\n'.join(text_lines),
                        "line": i + 1,
                    })
                    i = j
                    continue
        i += 1

    return entries


def validate_srt_quality(srt_content: str) -> list[SRTQualityIssue]:
    """校验 SRT 质量问题

    规则：
    1. 句末无标点的条目（悬疑留白）→ warning
    2. 连续 3 条以上无标点 → warning
    3. 中英文标点混用检测

    Args:
        srt_content: SRT 文件内容

    Returns:
        问题列表
    """
    SENTENCE_END = frozenset('。！？；.!?')
    issues: list[SRTQualityIssue] = []

    entries = _parse_srt_entries(srt_content)
    if not entries:
        return issues

    # 统计连续无标点条目
    consecutive_no_punct = 0

    for i, entry in enumerate(entries):
        text = entry["text"].strip()
        if not text:
            continue

        ends_with_punct = any(text.endswith(p) for p in SENTENCE_END)

        if not ends_with_punct:
            consecutive_no_punct += 1

            # 规则 1：句末无标点
            issues.append(SRTQualityIssue(
                index=entry["index"],
                line_number=entry["line"],
                severity="warning",
                message=f"字幕 #{entry['index']} 句末无标点，可能是悬疑留白或 ASR 断句错误",
                suggestion="如为悬疑留白可忽略，否则建议检查是否应在句末添加标点",
            ))

            # 规则 2：连续 3 条以上无标点
            if consecutive_no_punct >= 3:
                issues.append(SRTQualityIssue(
                    index=entry["index"],
                    line_number=entry["line"],
                    severity="warning",
                    message=f"连续 {consecutive_no_punct} 条字幕均无句末标点",
                    suggestion="检查是否应在逗号或分号处断句，而非直接换行",
                ))
        else:
            consecutive_no_punct = 0

    return issues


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
            def on_progress(progress_info: dict) -> None:
                if progress_callback:
                    progress_callback(
                        progress_info.get("progress", 0.0),
                        progress_info.get("message", ""),
                    )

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
