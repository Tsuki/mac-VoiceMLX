"""VoiceMLX 模型下载与缓存管理"""
import json
from pathlib import Path
from typing import Optional, Callable

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

from voicemlx.core.exceptions import ModelDownloadError, ModelNotFoundError


MODEL_CONFIGS = {
    "qwen3-asr-0.6b": {
        "repo": "Qwen/Qwen3-ASR-0.6B",
        "size_mb": 1200,
        "description": "轻量版 - 8GB Mac",
    },
    "qwen3-asr-1.7b": {
        "repo": "Qwen/Qwen3-ASR-1.7B",
        "size_mb": 3600,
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
        """检查模型是否已转换缓存"""
        model_path = self.get_model_path(model_key)
        # 检查必要文件（转换后的模型包含 weights.safetensors）
        required = ["weights.safetensors", "config.json"]
        return all((model_path / f).exists() for f in required)

    def download(
        self,
        model_key: str,
        progress_callback: Optional[Callable[[str], None]] = None,
        timeout: int = 30,
    ) -> bool:
        """
        下载并转换模型到缓存目录

        Args:
            model_key: 模型标识
            progress_callback: 进度消息回调
            timeout: 超时秒数

        Returns:
            True if successful

        Raises:
            ModelDownloadError: 下载失败
        """
        if model_key not in MODEL_CONFIGS:
            raise ModelNotFoundError(f"未知模型: {model_key}")

        model_config = MODEL_CONFIGS[model_key]
        repo_id = model_config["repo"]
        model_path = self.get_model_path(model_key)

        # 跳过已转换
        if self.is_available(model_key):
            return True

        try:
            # 1. 下载到临时目录
            import tempfile, shutil

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)

                def progress_msg(msg: str) -> None:
                    if progress_callback:
                        progress_callback(msg)

                progress_msg("正在下载模型...")

                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(tmp_path / "raw"),
                    allow_patterns=["*.safetensors", "*.json", "merges.txt", "tokenizer_config.json", "vocab.json", "chat_template.json"],
                    ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
                )

                progress_msg("正在转换模型...")

                # 2. 转换模型
                import mlx.core as mx
                import mlx.utils as mlx_utils
                from mlx_qwen3_asr.config import Qwen3ASRConfig
                from mlx_qwen3_asr.convert import quantize_model, remap_weights
                from mlx_qwen3_asr.load_models import _load_safetensors

                raw_path = tmp_path / "raw"
                with open(raw_path / "config.json") as f:
                    raw_config = json.load(f)
                config = Qwen3ASRConfig.from_dict(raw_config)

                weights = _load_safetensors(raw_path)
                weights = remap_weights(weights)

                # 转换为 bfloat16
                weights = {k: v.astype(mx.bfloat16) for k, v in weights.items()}

                # 实例化并量化
                from mlx_qwen3_asr.model import Qwen3ASRModel
                model = Qwen3ASRModel(config)
                model.load_weights(list(weights.items()))

                # 8-bit 量化
                quantize_model(model, bits=8, group_size=64)

                # 3. 保存转换后的权重
                model_path.mkdir(parents=True, exist_ok=True)
                flat_weights = dict(mlx_utils.tree_flatten(model.parameters()))
                mx.save_safetensors(str(model_path / "weights.safetensors"), flat_weights)

                # 4. 复制配置文件
                for f in ["config.json", "merges.txt", "tokenizer_config.json", "vocab.json", "generation_config.json", "preprocessor_config.json"]:
                    src = raw_path / f
                    if src.exists():
                        shutil.copy2(src, model_path / f)

                # 5. 保存量化配置
                with open(model_path / "quantization_config.json", "w") as f:
                    json.dump({"bits": 8, "group_size": 64}, f)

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
