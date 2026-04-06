"""Tests for AudioProcessor"""
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys
sys.path.insert(0, "src")

from voicemlx.core.audio_processor import AudioProcessor, AudioProcessingError
from voicemlx.core.exceptions import AudioProcessingError as AudioProcessingErrorEx


class TestAudioProcessor:
    """AudioProcessor unit tests"""

    def test_validate_file_nonexistent(self):
        """Test validation of non-existent file"""
        is_valid, msg = AudioProcessor.validate_file(Path("/nonexistent/file.wav"))
        assert is_valid is False
        assert "不存在" in msg

    def test_validate_file_unsupported_format(self):
        """Test validation of unsupported format"""
        with patch.object(Path, "exists", return_value=True):
            with patch.object(Path, "suffix", ".wma"):
                is_valid, msg = AudioProcessor.validate_file(Path("/fake/file.wma"))
                assert is_valid is False
                assert "不支持" in msg

    def test_validate_file_too_large(self):
        """Test validation of file exceeding size limit"""
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        mock_path.suffix.lower.return_value = ".wav"
        mock_path.stat.return_value.st_size = 600 * 1024 * 1024  # 600MB

        with patch.object(Path, "exists", return_value=True):
            is_valid, msg = AudioProcessor.validate_file(mock_path)
            assert is_valid is False
            assert "过大" in msg

    def test_get_duration(self):
        """Test getting audio duration"""
        with patch("soundfile.info") as mock_info:
            mock_info.return_value.duration = 120.5
            duration = AudioProcessor.get_duration(Path("/fake/audio.wav"))
            assert duration == 120.5


class TestAudioProcessorPreprocess:
    """AudioProcessor.preprocess tests"""

    def test_resample_identity(self):
        """Test that 16kHz audio passes through unchanged"""
        audio = np.random.randn(16000).astype(np.float32)  # 1 second
        result = AudioProcessor._resample(audio, 16000, 16000)
        np.testing.assert_array_almost_equal(audio, result)

    def test_resample_downsample(self):
        """Test downsampling from 32kHz to 16kHz"""
        audio = np.random.randn(32000).astype(np.float32)  # 1 second at 32kHz
        result = AudioProcessor._resample(audio, 32000, 16000)
        assert len(result) == 16000

    def test_resample_upsample(self):
        """Test upsampling from 8kHz to 16kHz"""
        audio = np.random.randn(8000).astype(np.float32)  # 1 second at 8kHz
        result = AudioProcessor._resample(audio, 8000, 16000)
        assert len(result) == 16000
