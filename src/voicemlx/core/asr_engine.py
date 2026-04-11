"""VoiceMLX ASR 推理引擎 — 基於 mlx-audio"""
from pathlib import Path
from typing import Optional, Callable, Any

from voicemlx.core.exceptions import ModelLoadError
from voicemlx.core.aligner_engine import AlignerEngine


# API 語言代碼 → mlx-audio 內部名稱
LANGUAGE_MAP = {
    "auto": None,
    "yue": "Cantonese",
    "zh": "Chinese",
    "en": "English",
}

# Aligner 固定為 0.6B
ALIGNER_KEY = "qwen3-aligner-0.6b"


# ─── SRT 輔助函數 ────────────────────────────────────────────────────────────

def _ms_to_timestr(ms: int) -> str:
    """ms -> 00:00:00,000"""
    ms = max(0, ms)
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    ms = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_srt_from_segments(segments: list[dict]) -> str:
    """從 segments 列表構建 SRT"""
    lines = []
    for i, seg in enumerate(segments, 1):
        start_ms = int((seg.get("start", 0)) * 1000)
        end_ms = int((seg.get("end", 0)) * 1000)
        text = seg.get("text", "")
        lines.append(f"{i}")
        lines.append(f"{_ms_to_timestr(start_ms)} --> {_ms_to_timestr(end_ms)}")
        lines.append(text)
        lines.append("")
    return '\n'.join(lines)


# ─── ASREngine ────────────────────────────────────────────────────────────────

class ASREngine:
    """MLX ASR 推理引擎 — 基於 mlx-audio"""

    def __init__(self) -> None:
        self._session: Any = None
        self._model_path: Optional[Path] = None
        self._aligner: Optional[AlignerEngine] = None
        self._aligner_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def is_aligner_loaded(self) -> bool:
        return self._aligner_loaded

    def load(
        self,
        model_key: str,
        model_path: Path,
        completion_callback: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        """加載 ASR 模型"""
        if not model_path.exists():
            msg = f"模型路徑不存在: {model_path}"
            if completion_callback:
                completion_callback(False, msg)
            raise ModelLoadError(msg)

        try:
            from mlx_audio.stt.utils import load_model
            self._session = load_model(str(model_path))
            self._model_path = model_path
            if completion_callback:
                completion_callback(True, "")
        except Exception as e:
            msg = f"模型加載失敗: {e}"
            self._session = None
            if completion_callback:
                completion_callback(False, msg)
            raise ModelLoadError(msg)

    def _ensure_aligner_loaded(self) -> None:
        """延遲加載 aligner（固定 0.6B）"""
        if self._aligner_loaded:
            return

        from voicemlx.core.model_hub import ALIGNER_CONFIGS, ModelHub

        aligner_config = ALIGNER_CONFIGS.get(ALIGNER_KEY)
        if not aligner_config:
            raise RuntimeError(f"未知的 aligner 型號: {ALIGNER_KEY}")

        hub = ModelHub()
        if not hub.is_available(ALIGNER_KEY):
            print(f"自動下載 aligner 模型: {ALIGNER_KEY}")
            hub.download(ALIGNER_KEY)

        model_path = hub.get_model_path(ALIGNER_KEY)
        self._aligner = AlignerEngine()
        self._aligner.load(ALIGNER_KEY, model_path)
        self._aligner_loaded = True
        print(f"Aligner 模型已加載: {ALIGNER_KEY}")

    def unload(self) -> None:
        """卸載模型，釋放內存"""
        self._session = None
        self._model_path = None
        if self._aligner:
            self._aligner.unload()
            self._aligner = None
        self._aligner_loaded = False
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def transcribe(
        self,
        audio_path: Path,
        language: str = "auto",
        output_format: str = "txt",
        completion_callback: Optional[Callable[[dict], None]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        """執行語音轉錄

        Args:
            audio_path: 音頻文件路徑
            language: 語言代碼（auto/yue/zh/en）
            output_format: 輸出格式（txt/srt/json）
                srt/json 自動觸發 sentence-level forced alignment
        """
        if self._session is None:
            raise RuntimeError("模型未加載")

        import time

        start_time = time.time()

        lang = language
        if language in LANGUAGE_MAP:
            lang = LANGUAGE_MAP[language]

        def _progress(progress: float, message: str) -> None:
            if progress_callback:
                progress_callback(progress, message)

        _progress(0.1, "開始轉錄...")

        try:
            result = self._session.generate(
                str(audio_path),
                language=lang,
            )
        except Exception as e:
            raise RuntimeError(f"轉錄失敗: {e}")

        _progress(0.5, "處理結果...")

        text = result.text if hasattr(result, "text") else str(result)
        detected_lang = result.language if hasattr(result, "language") else language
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
            "segments": [
                {"start": s.get("start", 0.0), "end": s.get("end", 0.0), "text": s.get("text", "")}
                for s in segments
            ],
        }

        # srt/json → 自動執行 sentence-level forced alignment
        if output_format in ("srt", "json") and text:
            try:
                _progress(0.7, "執行 sentence-level 強對齊...")
                self._ensure_aligner_loaded()
                if self._aligner is not None:
                    aligned_sentences = self._aligner.align_sentences(
                        audio_path, text, language=lang or "Chinese"
                    )
                    aligned_segments = [
                        {
                            "start": item.start_time,
                            "end": item.end_time,
                            "text": item.text,
                        }
                        for item in aligned_sentences
                    ]
                    output["segments"] = aligned_segments
                    output["text"] = _build_srt_from_segments(aligned_segments)
            except Exception as e:
                import warnings
                warnings.warn(f"Alignment failed, falling back: {e}")
                # alignment 失敗時用 ASR 原始 segments
                output["segments"] = [
                    {"start": s.get("start", 0.0), "end": s.get("end", 0.0), "text": s.get("text", "")}
                    for s in segments
                ]
                if output_format == "srt":
                    output["text"] = _build_srt_from_segments(output["segments"])
        elif output_format == "txt":
            # txt 只需要純文字
            output["text"] = text
        elif output_format == "srt":
            # 無 alignment 時用 ASR segments
            output["text"] = _build_srt_from_segments(output["segments"])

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
