"""VoiceMLX 模型下載與緩存管理 — 基於 mlx-audio"""
from pathlib import Path
from typing import Optional, Callable

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

from voicemlx.core.exceptions import ModelDownloadError, ModelNotFoundError


# mlx-community 預量化模型（mlx-audio 直接支持）
MODEL_CONFIGS: dict[str, dict] = {}
ALIGNER_CONFIGS: dict[str, dict] = {}

# ASR models
MODEL_CONFIGS["qwen3-asr-0.6b"] = {
    "repo": "mlx-community/Qwen3-ASR-0.6B-8bit",
    "size_mb": 1200,
    "description": "輕量版 — 8GB Mac",
}
MODEL_CONFIGS["qwen3-asr-1.7b"] = {
    "repo": "mlx-community/Qwen3-ASR-1.7B-8bit",
    "size_mb": 3600,
    "description": "標準版 — 16GB Mac",
}

# Forced alignment models (mlx-audio Qwen3-ForcedAligner)
ALIGNER_CONFIGS["qwen3-aligner-0.6b"] = {
    "repo": "mlx-community/Qwen3-ForcedAligner-0.6B-8bit",
    "size_mb": 1200,
    "description": "強對齊 — 8GB Mac",
}
ALIGNER_CONFIGS["qwen3-aligner-1.7b"] = {
    "repo": "mlx-community/Qwen3-ForcedAligner-1.7B-8bit",
    "size_mb": 3600,
    "description": "強對齊 — 16GB Mac",
}

ALL_CONFIGS = {**MODEL_CONFIGS, **ALIGNER_CONFIGS}


class ModelHub:
    """模型下載與緩存管理

    使用 HuggingFace 原生緩存機制，
    mlx-audio 的 load() 會自動從本地緩存加載。
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        if cache_dir is None:
            cache_dir = Path.home() / "Library" / "Application Support" / "VoiceMLX" / "models"

        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def get_model_path(self, model_key: str) -> Path:
        """獲取模型本地緩存路徑"""
        if model_key not in ALL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")
        return self._cache_dir / model_key

    def get_repo_id(self, model_key: str) -> str:
        """獲取模型的 HuggingFace repo ID"""
        if model_key not in ALL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")
        return ALL_CONFIGS[model_key]["repo"]

    def is_available(self, model_key: str) -> bool:
        """檢查模型是否已緩存本地"""
        model_path = self.get_model_path(model_key)
        if not model_path.exists():
            return False
        # mlx-audio 需要 model.safetensors 和 index.json 來加載量化模型
        required = ["model.safetensors", "model.safetensors.index.json"]
        return all((model_path / f).exists() for f in required)

    def is_aligner(self, model_key: str) -> bool:
        """判斷是否為 alignment 模型"""
        return model_key in ALIGNER_CONFIGS

    def download(
        self,
        model_key: str,
        progress_callback: Optional[Callable[[str], None]] = None,
        timeout: int = 30,
    ) -> bool:
        """下載模型到本地緩存目錄

        直接使用 huggingface_hub snapshot_download，
        mlx-audio 的 load() 會自動從本地加載。

        Args:
            model_key: 模型標識
            progress_callback: 進度消息回調
            timeout: 超時秒數

        Returns:
            True if successful

        Raises:
            ModelDownloadError: 下載失敗
        """
        if model_key not in ALL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")

        repo_id = self.get_repo_id(model_key)
        model_path = self.get_model_path(model_key)

        # 跳過已下載
        if self.is_available(model_key):
            return True

        def progress_msg(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        try:
            progress_msg(f"正在下載模型: {repo_id}")

            snapshot_download(
                repo_id=repo_id,
                local_dir=str(model_path),
                # 不使用 allow_patterns 限制——safetensors 模型必須保持
                # model.safetensors.index.json 才能正確加載量化權重
                ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
                resume_download=True,
            )

            progress_msg("下載完成")
            return True

        except RepositoryNotFoundError:
            raise ModelDownloadError(f"模型倉庫不存在: {repo_id}")
        except GatedRepoError:
            raise ModelDownloadError(f"模型需要授權訪問: {repo_id}")
        except Exception as e:
            raise ModelDownloadError(f"下載失敗: {e}")

    def get_storage_used(self) -> float:
        """獲取已用緩存空間 (MB)"""
        total = 0.0
        for model_key in ALL_CONFIGS:
            path = self.get_model_path(model_key)
            if path.exists():
                for f in path.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
        return total / (1024 * 1024)
