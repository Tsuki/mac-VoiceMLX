"""VoiceMLX ASR 推理引擎 — 基於 mlx-audio"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Any, Union

from voicemlx.core.exceptions import ModelLoadError


# mlx-audio 接受的名稱映射
LANGUAGE_MAP = {
    "auto": None,
    "yue": "Cantonese",
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}


# ─── SRT 增強邏輯（保留現有代碼） ────────────────────────────────────────────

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
    """規範化連續標點符號"""
    EMOTION_PUNCT = frozenset('!?！？')
    result = []
    i = 0
    while i < len(text):
        char = text[i]
        if char in EMOTION_PUNCT:
            result.append(char)
            i += 1
            while i < len(text) and text[i] in EMOTION_PUNCT:
                i += 1
        else:
            result.append(char)
            i += 1
    return ''.join(result)


def _split_text_by_sentence(text: str, max_chars: int = 20) -> list[str]:
    """按標點和字數限制切分文本為句子列表"""
    import re
    text = text.replace('\n', ' ').strip()
    if not text:
        return []
    text = _normalize_consecutive_punctuation(text)
    SENTENCE_END = frozenset('。！？；?!;')
    CLAUSE_SEP = frozenset('，、')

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
            current += char
        else:
            current += char
        i += 1
    if current.strip():
        sentences.append(current.strip())

    result = []
    for sent in sentences:
        if len(sent) <= max_chars:
            result.append(sent)
        else:
            chunks: list[str] = []
            current = ""
            for char in sent:
                if char in CLAUSE_SEP:
                    current += char
                    if current:
                        chunks.append(current)
                    current = ""
                elif len(current) + 1 > max_chars:
                    if current:
                        chunks.append(current)
                    current = char
                else:
                    current += char
            if current:
                if chunks and len(chunks[-1]) + len(current) <= max_chars:
                    chunks[-1] += current
                else:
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
    """按字數比例重新分配時間戳"""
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
    """SRT 智能句子切分主函數"""
    import re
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
        segments = _split_text_by_sentence(text)
        if not segments:
            continue

        timestamps = _redistribute_timestamps(start_ms, end_ms, segments)

        MIN_MERGE_MS = 500
        merged_segments = []
        merged_timestamps = []

        for i, (seg, (s, e)) in enumerate(zip(segments, timestamps)):
            duration = e - s
            if i > 0 and duration < MIN_MERGE_MS:
                merged_segments[-1] += seg
                prev_s, _ = merged_timestamps[-1]
                merged_timestamps[-1] = (prev_s, e)
            else:
                merged_segments.append(seg)
                merged_timestamps.append((s, e))

        for seg, (s, e) in zip(merged_segments, merged_timestamps):
            new_entries.append({
                "index": new_index,
                "start": _ms_to_timestr(s),
                "end": _ms_to_timestr(e),
                "text": seg,
            })
            new_index += 1

    BUFFER_MAX_CHARS = 40
    BUFFER_MAX_MS = 6000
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

        should_merge = True
        if buf_text and not (combined_ms < BUFFER_MAX_MS and len(combined_text) <= BUFFER_MAX_CHARS):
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

    if buf_text:
        final_entries.append({
            "index": len(final_entries) + 1,
            "start": _ms_to_timestr(buf_start_ms),
            "end": _ms_to_timestr(buf_end_ms),
            "text": buf_text,
        })

    output_lines = []
    for entry in final_entries:
        output_lines.append(f"{entry['index']}")
        output_lines.append(f"{entry['start']} --> {entry['end']}")
        output_lines.append(entry['text'])
        output_lines.append("")
    return '\n'.join(output_lines)


def _build_srt_from_segments(segments: list[dict]) -> str:
    """從 mlx-audio 返回的 segments 構建 SRT"""
    lines = []
    for i, seg in enumerate(segments, 1):
        start_ms = int(seg.get("start", 0) * 1000)
        end_ms = int(seg.get("end", 0) * 1000)
        text = seg.get("text", "")
        lines.append(f"{i}")
        lines.append(f"{_ms_to_timestr(start_ms)} --> {_ms_to_timestr(end_ms)}")
        lines.append(text)
        lines.append("")
    return '\n'.join(lines)


# ─── ASREngine ─────────────────────────────────────────────────────────────────

def _ms_to_timestr(ms: int) -> str:
    """ms -> 00:00:00,000"""
    ms = max(0, ms)
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    ms = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_srt_from_alignment(items: list) -> str:
    """從 word-level alignment 結果構建 SRT"""
    lines = []
    for i, item in enumerate(items, 1):
        start_ms = int(item.start_time * 1000)
        end_ms = int(item.end_time * 1000)
        lines.append(f"{i}")
        lines.append(f"{_ms_to_timestr(start_ms)} --> {_ms_to_timestr(end_ms)}")
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines)


class ASREngine:
    """MLX ASR 推理引擎 — 基於 mlx-audio"""

    def __init__(self) -> None:
        self._session: Any = None
        self._model_path: Optional[Path] = None
        self._aligner: Any = None  # AlignerEngine instance

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(
        self,
        model_key: str,
        model_path: Path,
        completion_callback: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """加載模型到統一內存"""
        if not model_path.exists():
            msg = f"模型路徑不存在: {model_path}"
            if completion_callback:
                completion_callback(False, msg)
            raise ModelLoadError(msg)

        try:
            from mlx_audio.stt.utils import load_model
            # 使用官方 utils load_model — 支援本地路徑和 HF repo ID
            # 會自動處理量化權重格式兼容問題
            self._session = load_model(str(model_path))
            self._model_path = model_path
            if completion_callback:
                completion_callback(True, "")
        except Exception as e:
            msg = f"模型加載失敗: {e}"
            self._session = None
            if completion_callback:
                completion_callback(False, msg)

    def unload(self) -> None:
        """卸載模型，釋放內存"""
        self._session = None
        self._model_path = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def set_aligner(self, aligner: Any) -> None:
        """注入 AlignerEngine 實例"""
        self._aligner = aligner

    def transcribe(
        self,
        audio_path: Path,
        language: str = "auto",
        output_format: str = "txt",
        alignment: bool = False,
        completion_callback: Optional[Callable[[dict], None]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        """執行語音轉錄

        Args:
            audio_path: 音頻文件路徑（支持 WAV/M4A/MP3/FLAC/OGG）
                        mlx-audio 內部處理重採樣到 16kHz 單聲道
            language: 語言代碼 (auto/yue/zh/en/ja/ko)
            output_format: 輸出格式 (txt/srt/vtt/json)
            completion_callback: 完成回調
            progress_callback: 進度回調 (progress: float 0-1, message: str)
        """
        if self._session is None:
            raise RuntimeError("模型未加載")

        import time

        start_time = time.time()

        # 轉換語言代碼
        lang = language
        if language in LANGUAGE_MAP:
            lang = LANGUAGE_MAP[language]

        def _progress(progress: float, message: str) -> None:
            if progress_callback:
                progress_callback(progress, message)

        _progress(0.1, "開始轉錄...")

        try:
            # 直接傳文件路徑，讓 mlx-audio 內部處理音頻載入和重採樣
            result = self._session.generate(
                str(audio_path),
                language=lang,
            )
        except Exception as e:
            raise RuntimeError(f"轉錄失敗: {e}")

        _progress(0.9, "處理結果...")

        text = result.text if hasattr(result, "text") else str(result)
        detected_lang = result.language if hasattr(result, "language") else language
        # Normalize to str (mlx-audio may return a list)
        if isinstance(detected_lang, list):
            detected_lang = detected_lang[0] if detected_lang else language
        segments = result.segments if hasattr(result, "segments") and result.segments else []

        elapsed = time.time() - start_time
        duration = self._get_audio_duration(audio_path)
        rtf = elapsed / duration if duration > 0 else 0

        output: dict[str, Any] = {
            "text": text,
            "language": detected_lang,
            "duration": duration,
            "processing_time": elapsed,
            "rtf": rtf,
        }

        # SRT 輸出：優先使用 sentence-level alignment，否則 fallback 到 sentence-level
        if output_format in ("srt", "vtt"):
            if alignment and self._aligner is not None and text:
                try:
                    _progress(0.5, "執行 sentence-level 強對齊...")
                    aligned_sentences = self._aligner.align_sentences(
                        audio_path, text, language=lang
                    )
                    # 轉為 segments 格式，餵給 _enhance_srt_sentence_split 做智能切分
                    aligned_segments = [
                        {
                            "start": item.start_time,
                            "end": item.end_time,
                            "text": item.text,
                        }
                        for item in aligned_sentences
                    ]
                    srt_content = _build_srt_from_segments(aligned_segments)
                    output["srt"] = _enhance_srt_sentence_split(srt_content)
                    output["text"] = output["srt"]
                    output["alignment"] = [
                        {"text": item.text, "start": item.start_time, "end": item.end_time}
                        for item in aligned_sentences
                    ]
                except Exception as e:
                    # Alignment 失敗時 fallback 到 sentence-level
                    import warnings
                    warnings.warn(f"Alignment failed, using sentence-level: {e}")
                    if segments:
                        srt_content = _build_srt_from_segments(segments)
                        output["srt"] = _enhance_srt_sentence_split(srt_content)
                        output["text"] = output["srt"]
            elif segments:
                srt_content = _build_srt_from_segments(segments)
                output["srt"] = _enhance_srt_sentence_split(srt_content)
                output["text"] = output["srt"]

        if completion_callback:
            completion_callback(output)

        return output

    def _get_audio_duration(self, audio_path: Path) -> float:
        """獲取音頻時長（秒）"""
        try:
            import soundfile as sf
            info = sf.info(str(audio_path))
            return info.frames / info.samplerate
        except Exception:
            return 0.0
