"""VoiceMLX Forced Alignment 引擎 — 基於 mlx-audio + Qwen3-ForcedAligner"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from voicemlx.core.exceptions import ModelLoadError


LANGUAGE_MAP = {
    "auto": None,
    "yue": "Cantonese",
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}


@dataclass
class AlignmentResult:
    """單個對齊結果"""
    text: str
    start_time: float
    end_time: float


class AlignerEngine:
    """MLX Forced Alignment 引擎"""

    def __init__(self) -> None:
        self._model: Optional[object] = None
        self._model_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, model_path: Path) -> None:
        """載入 ForcedAligner 模型"""
        if not model_path.exists():
            raise ModelLoadError(f"模型路徑不存在: {model_path}")

        try:
            from mlx_audio.stt.utils import load_model
            self._model = load_model(str(model_path))
            self._model_path = model_path
        except Exception as e:
            raise ModelLoadError(f"模型載入失敗: {e}")

    def unload(self) -> None:
        """卸載模型，釋放記憶體"""
        self._model = None
        self._model_path = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def align(
        self,
        audio_path: Path,
        text: str,
        language: str = "auto",
    ) -> list[AlignmentResult]:
        """對齊音頻與文字，返回 sentence-level 時間戳

        Args:
            audio_path: 音頻文件路徑
            text: ASR 識別出的完整文字
            language: 語言代碼

        Returns:
            list[AlignmentResult] — 每個句子一個，包含 start/end 時間（秒）
        """
        if self._model is None:
            raise RuntimeError("模型未載入")

        lang = language
        if language in LANGUAGE_MAP:
            lang = LANGUAGE_MAP[language]

        result = self._model.generate(
            str(audio_path),
            text=text,
            language=lang,
        )

        # mlx-audio 的 Qwen3-ForcedAligner 返回 AlignmentResult 列表
        items = []
        for item in result:
            items.append(AlignmentResult(
                text=item.text,
                start_time=item.start_time,
                end_time=item.end_time,
            ))

        return items
