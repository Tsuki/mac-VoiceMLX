"""VoiceMLX 模型下载与缓存管理"""
from pathlib import Path
from typing import Optional, Callable

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

from voicemlx.core.exceptions import ModelDownloadError, ModelNotFoundError


MODEL_CONFIGS = {
    "qwen3-asr-0.6b-4bit": {
        "repo": "mlx-community/Qwen3-ASR-0.6B-4bit",
        "size_mb": 400,
        "description": "轻量版 - 8GB Mac",
    },
    "qwen3-asr-1.7b-4bit": {
        "repo": "mlx-community/Qwen3-ASR-1.7B-4bit",
        "size_mb": 1000,
        "description": "标准版 - 16GB Mac",
    },
}


class ModelHub:
    """模型下载与缓存管理"""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        if cache_dir is None:
            from voicemlx.utils.settings import get_app_cache_dir
            cache_dir = get_app_cache_dir() / "models"

        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def get_model_path(self, model_key: str) -> Path:
        """获取模型缓存路径"""
        if model_key not in MODEL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")
        return self._cache_dir / model_key

    def is_available(self, model_key: str) -> bool:
        """检查模型是否已下载"""
        model_path = self.get_model_path(model_key)
        # 检查必要文件
        required = ["config.json"]
        return all((model_path / f).exists() for f in required)

    def download(
        self,
        model_key: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        timeout: int = 30,
    ) -> bool:
        """
        下载模型到缓存目录

        Args:
            model_key: 模型标识
            progress_callback: 进度回调 (bytes_received, total_bytes)
            timeout: 超时秒数

        Returns:
            True if successful

        Raises:
            ModelDownloadError: 下载失败
        """
        if model_key not in MODEL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")

        config = MODEL_CONFIGS[model_key]
        repo_id = config["repo"]
        model_path = self.get_model_path(model_key)

        # 跳过已下载
        if self.is_available(model_key):
            return True

        try:
            # 仅下载必要文件
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(model_path),
                allow_patterns=["*.safetensors", "*.json", "tokenizer*"],
                ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
                progress_callback=progress_callback,
                timeout=timeout,
            )
            return True

        except RepositoryNotFoundError:
            raise ModelDownloadError(f"模型仓库不存在: {repo_id}")
        except GatedRepoError:
            raise ModelDownloadError(f"模型需要授权访问: {repo_id}")
        except Exception as e:
            raise ModelDownloadError(f"下载失败: {e}")

    def get_storage_used(self) -> float:
        """获取已用缓存空间 (MB)"""
        total = 0.0
        for model_key in MODEL_CONFIGS:
            path = self.get_model_path(model_key)
            if path.exists():
                for f in path.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
        return total / (1024 * 1024)
