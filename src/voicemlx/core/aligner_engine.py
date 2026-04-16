"""VoiceMLX Forced Alignment 引擎 — 基於 mlx-audio Qwen3-ForcedAligner"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any

from voicemlx.core.exceptions import ModelLoadError


@dataclass
class AlignmentResult:
    """單個對齊結果"""

    text: str
    start_time: float  # 秒
    end_time: float  # 秒


class AlignerEngine:
    """MLX Forced Alignment 推理引擎 — 基於 mlx-audio Qwen3-ForcedAligner"""

    def __init__(self) -> None:
        self._session: Any = None
        self._model_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self, model_key: str, model_path: Path) -> None:
        """加載 ForcedAligner 模型

        使用 mlx_audio.stt.utils.load_model，
        與 ASR 使用相同模組。
        """
        if not model_path.exists():
            raise ModelLoadError(f"模型路徑不存在: {model_path}")

        try:
            from mlx_audio.stt.utils import load_model

            self._session = load_model(str(model_path))
            self._model_path = model_path
        except Exception as e:
            raise ModelLoadError(f"模型加載失敗: {e}")

    def unload(self) -> None:
        """卸載模型，釋放內存"""
        self._session = None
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
        language: str = "Chinese",
    ) -> list[AlignmentResult]:
        """執行 sentence-level forced alignment

        Args:
            audio_path: 音頻文件路徑
            text: 要對齊的文字（通常來自 ASR 轉錄結果）
            language: 語言名稱（mlx-audio 接受的名稱，如 'Chinese', 'English'）

        Returns:
            list[AlignmentResult]: 每個 element 對應一個 sentence 的時間戳
        """
        if self._session is None:
            raise RuntimeError("模型未加載")

        result = self._session.generate(
            str(audio_path),
            text=text,
            language=language,
        )

        # 轉為 AlignmentResult 列表
        aligned = []
        for item in result:
            aligned.append(
                AlignmentResult(
                    text=item.text,
                    start_time=item.start_time,
                    end_time=item.end_time,
                )
            )
        return aligned

    def align_sentences(
        self,
        audio_path: Path,
        text: str,
        language: str = "Chinese",
    ) -> list[AlignmentResult]:
        """align() 的別名，保持向後兼容"""
        return self.align(audio_path, text, language)
