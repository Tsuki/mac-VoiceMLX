"""Tests for ModelHub"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import sys
sys.path.insert(0, "src")

from voicemlx.core.model_hub import ModelHub, MODEL_CONFIGS
from voicemlx.core.exceptions import ModelNotFoundError, ModelDownloadError


class TestModelHub:
    """ModelHub unit tests"""

    def test_cache_dir_creation(self, tmp_path):
        """Test cache directory is created"""
        hub = ModelHub(cache_dir=tmp_path / "models")
        assert hub.cache_dir.exists()

    def test_get_model_path_valid(self, tmp_path):
        """Test getting path for valid model key"""
        hub = ModelHub(cache_dir=tmp_path)
        for key in MODEL_CONFIGS:
            path = hub.get_model_path(key)
            assert key in str(path)

    def test_get_model_path_invalid(self, tmp_path):
        """Test getting path for invalid model key"""
        hub = ModelHub(cache_dir=tmp_path)
        with pytest.raises(ModelNotFoundError):
            hub.get_model_path("invalid-model-key")

    def test_is_available_missing(self, tmp_path):
        """Test is_available returns False when config.json missing"""
        hub = ModelHub(cache_dir=tmp_path)
        # Model directory doesn't exist, so is_available returns False
        assert hub.is_available("qwen3-asr-1.7b-4bit") is False

    def test_model_configs_structure(self):
        """Test MODEL_CONFIGS has required fields"""
        for key, config in MODEL_CONFIGS.items():
            assert "repo" in config
            assert "size_mb" in config
            assert config["size_mb"] > 0


class TestModelHubStorage:
    """ModelHub storage calculation tests"""

    def test_get_storage_used_empty(self, tmp_path):
        """Test storage used when no models downloaded"""
        hub = ModelHub(cache_dir=tmp_path / "models")
        used = hub.get_storage_used()
        assert used == 0.0

    def test_get_storage_used_with_files(self, tmp_path):
        """Test storage calculation with files present"""
        hub = ModelHub(cache_dir=tmp_path / "models")

        # Create fake model directory
        model_dir = tmp_path / "models" / "qwen3-asr-1.7b-4bit"
        model_dir.mkdir(parents=True)

        # Create fake files
        (model_dir / "config.json").write_text("{}")
        (model_dir / "model.safetensors").write_bytes(b"x" * 1024 * 1024)  # 1MB

        used = hub.get_storage_used()
        assert used > 0
        assert used < 2  # Should be ~1MB


class TestModelHubDownload:
    """ModelHub download tests"""

    @patch("voicemlx.core.model_hub.snapshot_download")
    def test_download_uses_valid_params_only(self, mock_snapshot, tmp_path):
        """Test download only passes valid params to snapshot_download.

        Regression test for: snapshot_download() got an unexpected keyword
        argument 'progress_callback' and 'timeout' in newer huggingface_hub.
        """
        hub = ModelHub(cache_dir=tmp_path)
        mock_snapshot.return_value = str(tmp_path / "model")

        hub.download("qwen3-asr-1.7b-4bit")

        mock_snapshot.assert_called_once()
        call_kwargs = mock_snapshot.call_args[1]

        # Verify only valid params are passed
        assert "repo_id" in call_kwargs
        assert "local_dir" in call_kwargs
        assert "allow_patterns" in call_kwargs
        assert "ignore_patterns" in call_kwargs

        # These params were removed in newer huggingface_hub versions
        assert "progress_callback" not in call_kwargs
        assert "timeout" not in call_kwargs
