"""Tests for ASREngine"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

import sys
sys.path.insert(0, "src")

from voicemlx.core.asr_engine import ASREngine, LANGUAGE_CODES


class TestASREngine:
    """ASREngine unit tests"""

    def test_initial_state(self):
        """Test engine starts unloaded"""
        engine = ASREngine()
        assert engine.is_loaded is False

    def test_language_codes_complete(self):
        """Test all expected language codes are supported"""
        expected = {"auto", "yue", "zh", "en", "ja", "ko"}
        assert LANGUAGE_CODES == expected

    def test_unload_when_not_loaded(self):
        """Test unload doesn't fail when model not loaded"""
        engine = ASREngine()
        engine.unload()  # Should not raise
        assert engine.is_loaded is False


class TestASREngineLoad:
    """ASREngine.load tests"""

    def test_load_nonexistent_path(self):
        """Test loading from non-existent path raises error"""
        engine = ASREngine()

        with patch.object(Path, "exists", return_value=False):
            with pytest.raises(Exception):  # ModelLoadError
                engine.load(Path("/nonexistent/path"))


class TestASREngineInfer:
    """ASREngine._infer placeholder tests"""

    def test_infer_returns_placeholder(self):
        """Test that _infer returns placeholder text until implemented"""
        engine = ASREngine()
        audio = np.zeros(16000, dtype=np.float32)  # 1 second of silence

        with patch.object(engine, "_is_loaded", True):
            result = engine._infer(audio, "auto")
            assert isinstance(result, str)
            assert "占位" in result or len(result) > 0
